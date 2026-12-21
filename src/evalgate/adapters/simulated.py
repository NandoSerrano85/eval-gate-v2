"""Fault injection: make a deterministic system behave like a noisy, crashy one.

The keyword-rules baseline gives the same answer every time and never fails, so on
its own it cannot exercise the repeat-run, flakiness and crash logic of the gate. This
wrapper adds two faults, both seeded so every run of the demo is reproducible:

- ``flip_rate``: with this probability a call returns a different, wrong intent, the
  way a sampling LLM sometimes does.
- ``crash_rate``: with this probability a call raises, the way a network call, a
  rate limit or a malformed response can.

Everything this wrapper produces is **simulated**. Reports built from it say so.
"""

from __future__ import annotations

import hashlib
import threading

from evalgate.domain.models import INTENTS, Prediction
from evalgate.ports import TaskSystem


class SimulatedCrashError(RuntimeError):
    """The injected failure. The run records it as a crash on the case."""


def _unit(*parts: object) -> float:
    """A deterministic number in [0, 1) from the given parts."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class FaultInjectingSystem:
    """Wrap a ``TaskSystem`` and inject seeded wrong answers and crashes."""

    def __init__(
        self, inner: TaskSystem, *, flip_rate: float = 0.0, crash_rate: float = 0.0, seed: int = 0
    ) -> None:
        for name, value in (("flip_rate", flip_rate), ("crash_rate", crash_rate)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self._inner = inner
        self._flip = flip_rate
        self._crash = crash_rate
        self._seed = seed
        self._calls: dict[str, int] = {}
        self._lock = threading.Lock()
        self.name = f"{inner.name}+simulated(flip={flip_rate:g},crash={crash_rate:g},seed={seed})"

    def predict(self, case_id: str, text: str) -> Prediction:
        """The inner prediction, possibly replaced by a wrong intent or a crash."""
        with self._lock:
            attempt = self._calls.get(case_id, 0)
            self._calls[case_id] = attempt + 1
        if _unit(self._seed, "crash", case_id, attempt) < self._crash:
            raise SimulatedCrashError(f"injected failure on {case_id} (attempt {attempt})")
        prediction = self._inner.predict(case_id, text)
        if (
            prediction.intent is not None
            and _unit(self._seed, "flip", case_id, attempt) < self._flip
        ):
            others = [i for i in INTENTS if i != prediction.intent]
            index = int(_unit(self._seed, "pick", case_id, attempt) * len(others))
            return Prediction(
                intent=others[index],
                order_number=prediction.order_number,
                error=prediction.error,
                usage=prediction.usage,
            )
        return prediction
