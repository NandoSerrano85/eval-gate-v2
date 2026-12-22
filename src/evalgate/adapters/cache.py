"""A content-addressed cache for model calls, so an unchanged input is never paid for twice.

Each entry is keyed by the SHA-256 of a *namespace* and the call's inputs. The namespace
holds everything that could change the answer: the system or judge name (which carries
the model id), the hash of its prompt or config file, the evalgate version, and the hash
of the adapter's source file. Change any of them and every key changes with it, so a
stale answer is never served; the old entries are simply never read again.

Repeats stay independent samples. The n-th time the same input is asked for in one run
is a different key from the first time, so ``--repeats 5`` stores and replays five
answers, not one answer five times. A cached run is therefore a replay of the runs that
filled the cache, with the same noise they had; it is not a fresh draw. That is why
``verify`` never reads the cache: its job is to ask the system again.

What is stored is what the run would have recorded: a prediction with its token counts
and the latency measured on the original call, or a verdict. An exception is never
stored, so a server error is retried on the next run rather than replayed forever. Nor
is an answer that took longer than the run's timeout: the run scored it as a timeout,
and a replay must not turn it into an answer that came in time.

One sqlite file holds both kinds of entry. Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from evalgate import __version__
from evalgate.domain.models import Prediction, Usage, Verdict, Winner
from evalgate.ports import Judge, TaskSystem


def source_hash(obj: object) -> str:
    """SHA-256 of the file that defines ``obj``'s class; empty when it has no file."""
    try:
        path = inspect.getsourcefile(type(obj))
    except TypeError:
        return ""
    if path is None:
        return ""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def namespace(name: str, config_sha256: str | None, adapter: object) -> str:
    """Everything outside the inputs that can change an answer, in one string."""
    return json.dumps(
        {
            "name": name,
            "config": config_sha256 or "",
            "evalgate": __version__,
            "adapter": source_hash(adapter),
        },
        sort_keys=True,
    )


def _key(*parts: str | int) -> str:
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()


class Cache:
    """A thread-safe key-value store in one sqlite file, with hit and miss counts."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS entries (key TEXT PRIMARY KEY, value TEXT)")
        self._db.commit()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        """The stored value, or ``None``; counts a hit or a miss."""
        with self._lock:
            row = self._db.execute("SELECT value FROM entries WHERE key = ?", (key,)).fetchone()
            if row is None:
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(row[0])

    def put(self, key: str, value: Any) -> None:
        """Store a JSON-serializable value under ``key``."""
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO entries (key, value) VALUES (?, ?)",
                (key, json.dumps(value, sort_keys=True)),
            )
            self._db.commit()

    def close(self) -> None:
        """Close the sqlite connection."""
        with self._lock:
            self._db.close()

    def summary(self) -> str:
        """One line for stderr: how many calls the cache answered."""
        total = self.hits + self.misses
        return f"cache: {self.hits} of {total} calls answered from the cache, {self.misses} made"


class _Occurrences:
    """Counts how many times each input has been asked for, under a lock."""

    def __init__(self) -> None:
        self._seen: Counter[str] = Counter()
        self._lock = threading.Lock()

    def next(self, key: str) -> int:
        with self._lock:
            n = self._seen[key]
            self._seen[key] = n + 1
            return n


def _prediction_from(raw: dict[str, Any]) -> Prediction:
    return Prediction(
        intent=raw["intent"],
        order_number=raw["order_number"],
        error=raw["error"],
        usage=Usage(**raw["usage"]),
    )


class CachingSystem:
    """A ``TaskSystem`` that answers from the cache when it can and fills it when not."""

    def __init__(
        self,
        inner: TaskSystem,
        cache: Cache,
        config_sha256: str | None,
        clock: Callable[[], float] = time.perf_counter,
        timeout_s: float | None = None,
    ) -> None:
        self._inner = inner
        self._timeout_s = timeout_s
        self._cache = cache
        self._namespace = namespace(inner.name, config_sha256, inner)
        self._occurrences = _Occurrences()
        self._clock = clock
        self.name = inner.name
        self.model: str | None = getattr(inner, "model", None)

    def predict(self, case_id: str, text: str) -> Prediction:
        """The stored prediction for this input's n-th call, or a fresh one, stored."""
        base = _key(self._namespace, "predict", case_id, text)
        key = _key(base, self._occurrences.next(base))
        stored = self._cache.get(key)
        if stored is not None:
            return _prediction_from(stored)
        start = self._clock()
        prediction = self._inner.predict(case_id, text)
        elapsed_ms = round((self._clock() - start) * 1000.0, 3)
        if self._timeout_s is not None and elapsed_ms >= self._timeout_s * 1000.0:
            return prediction  # the run discards it as late; so does the cache
        # Store the latency of the real call, so a replay reports what the call took.
        if prediction.usage.calls > 0 and prediction.usage.latency_ms == 0.0:
            prediction = replace(prediction, usage=replace(prediction.usage, latency_ms=elapsed_ms))
        self._cache.put(key, asdict(prediction))
        return prediction


class CachingJudge:
    """A ``Judge`` that answers from the cache when it can and fills it when not."""

    def __init__(self, inner: Judge, cache: Cache, prompts_sha256: str | None) -> None:
        self._inner = inner
        self._cache = cache
        self._namespace = namespace(inner.name, prompts_sha256, inner)
        self._occurrences = _Occurrences()
        self.name = inner.name
        self.model: str | None = getattr(inner, "model", None)

    def _cached(self, call: Callable[[], str], *parts: str) -> str:
        base = _key(self._namespace, *parts)
        key = _key(base, self._occurrences.next(base))
        stored = self._cache.get(key)
        if stored is not None:
            return str(stored)
        answer = call()
        self._cache.put(key, answer)
        return answer

    def grade(self, email: str, draft: str) -> Verdict:
        """The stored verdict for this draft's n-th grading, or a fresh one, stored."""
        answer = self._cached(lambda: self._inner.grade(email, draft), "grade", email, draft)
        return "pass" if answer == "pass" else "fail" if answer == "fail" else "unknown"

    def compare(self, email: str, first: str, second: str) -> Winner:
        """The stored winner for this ordered pair's n-th comparison, or a fresh one."""
        answer = self._cached(
            lambda: self._inner.compare(email, first, second), "compare", email, first, second
        )
        return "first" if answer == "first" else "second" if answer == "second" else "tie"
