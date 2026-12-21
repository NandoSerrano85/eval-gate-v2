"""The content-hash cache: unchanged inputs are answered from disk, everything else is not."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from evalgate.adapters.cache import Cache, CachingJudge, CachingSystem, namespace, source_hash
from evalgate.app import run_eval
from evalgate.cli import EXIT_OK, main
from evalgate.domain.models import Case, Prediction, Usage, Verdict, Winner


@pytest.fixture
def in_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(root)
    return root


CASES = [Case(id=f"g{i}", text=f"email {i}", intent="refund", order_number=None) for i in range(4)]


class CountingSystem:
    """Answers alternate between right and wrong on each call, so repeats differ."""

    name = "counting"
    model = "fake-model"

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, case_id: str, text: str) -> Prediction:
        self.calls += 1
        intent = "refund" if self.calls % 2 else "other"
        return Prediction(intent, None, usage=Usage(calls=1, input_tokens=5, model=self.model))


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[Cache]:
    opened = Cache(tmp_path / "cache.sqlite")
    yield opened
    opened.close()


def test_second_run_makes_no_calls_and_replays_every_repeat(cache: Cache) -> None:
    first = CountingSystem()
    before = run_eval(CachingSystem(first, cache, "cfg"), CASES, repeats=3)
    assert first.calls == 12
    assert (cache.hits, cache.misses) == (0, 12)

    second = CountingSystem()
    after = run_eval(CachingSystem(second, cache, "cfg"), CASES, repeats=3)
    assert second.calls == 0
    assert cache.hits == 12
    # Each repeat was stored separately, so the replay keeps the run-to-run variation.
    assert [r.passed for r in after] == [r.passed for r in before]
    assert len({r.passed for r in after}) == 2
    assert "12 of 24 calls answered from the cache" in cache.summary()


def test_a_changed_config_or_adapter_name_misses(cache: Cache) -> None:
    run_eval(CachingSystem(CountingSystem(), cache, "cfg"), CASES)
    changed = CountingSystem()
    run_eval(CachingSystem(changed, cache, "cfg-edited"), CASES)
    assert changed.calls == len(CASES)
    renamed = CountingSystem()
    renamed.name = "counting-v2"
    run_eval(CachingSystem(renamed, cache, "cfg"), CASES)
    assert renamed.calls == len(CASES)


def test_namespace_carries_the_adapter_source() -> None:
    system = CountingSystem()
    assert source_hash(system)
    assert source_hash(system) in namespace("n", None, system)
    assert source_hash(1) == ""


def test_exceptions_are_not_stored(cache: Cache) -> None:
    class Broken(CountingSystem):
        def predict(self, case_id: str, text: str) -> Prediction:
            raise TimeoutError("slow")

    first = run_eval(CachingSystem(Broken(), cache, None), CASES[:1])
    assert (first[0].error or "").startswith("crash")
    working = CountingSystem()
    working.name = Broken.name  # same name, same source file: the same namespace
    second = run_eval(CachingSystem(working, cache, None), CASES[:1])
    assert working.calls == 1
    assert second[0].error is None
    assert cache.hits == 0


def test_stored_latency_is_the_latency_of_the_real_call(cache: Cache) -> None:
    ticks = iter([0.0, 0.25])
    system = CachingSystem(CountingSystem(), cache, None, clock=lambda: next(ticks))
    fresh = system.predict("g0", "text")
    assert fresh.usage.latency_ms == 250.0
    replayed = CachingSystem(CountingSystem(), cache, None).predict("g0", "text")
    assert replayed == fresh


def test_parallel_workers_share_the_cache(cache: Cache) -> None:
    run_eval(CachingSystem(CountingSystem(), cache, None), CASES, repeats=5, workers=4)
    second = CountingSystem()
    run_eval(CachingSystem(second, cache, None), CASES, repeats=5, workers=4)
    assert second.calls == 0


class CountingJudge:
    name = "counting-judge"

    def __init__(self, verdict: Verdict = "pass", winner: Winner = "first") -> None:
        self.calls = 0
        self.verdict: Verdict = verdict
        self.winner: Winner = winner

    def grade(self, email: str, draft: str) -> Verdict:
        self.calls += 1
        return self.verdict

    def compare(self, email: str, first: str, second: str) -> Winner:
        self.calls += 1
        return self.winner


@pytest.mark.parametrize(
    ("verdict", "winner"), [("pass", "first"), ("fail", "second"), ("unknown", "tie")]
)
def test_judge_answers_are_replayed(cache: Cache, verdict: Verdict, winner: Winner) -> None:
    judge = CachingJudge(CountingJudge(verdict, winner), cache, "prompts")
    answers = (judge.grade("e", "d"), judge.compare("e", "a", "b"), judge.compare("e", "b", "a"))
    replay_inner = CountingJudge("fail", "tie")
    replay = CachingJudge(replay_inner, cache, "prompts")
    assert (
        replay.grade("e", "d"),
        replay.compare("e", "a", "b"),
        replay.compare("e", "b", "a"),
    ) == answers
    assert replay_inner.calls == 0
    assert answers == (verdict, winner, winner)
    # Asking the same question a second time in one run is a new sample, not a replay.
    assert replay.grade("e", "d") == "fail"
    assert replay_inner.calls == 1


def test_cli_run_records_cached_predictions_in_the_manifest(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cached.jsonl"
    args = ["run", "--cache", str(tmp_path / "c.sqlite"), "--out", str(out)]
    assert main(args) == EXIT_OK
    assert "0 of 60 calls answered" in capsys.readouterr().err
    assert main(args) == EXIT_OK
    assert "60 of 60 calls answered" in capsys.readouterr().err
    saved = json.loads((tmp_path / "cached.manifest.json").read_text())
    assert saved["cached"] == 60


def test_an_answer_later_than_the_timeout_is_not_stored(cache: Cache) -> None:
    ticks = iter([0.0, 2.0, 10.0, 10.5])
    system = CachingSystem(CountingSystem(), cache, None, clock=lambda: next(ticks), timeout_s=1)
    system.predict("g0", "text")
    assert cache.misses == 1
    system.predict("g1", "text")
    replay = CountingSystem()
    CachingSystem(replay, cache, None).predict("g0", "text")
    CachingSystem(replay, cache, None).predict("g1", "text")
    assert replay.calls == 1  # g0 came late and was asked again; g1 was replayed


def test_verify_has_no_cache(in_repo: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["verify", "--results", "results/run.jsonl", "--cache", str(tmp_path / "c")])


def test_cli_calibrate_and_grade_replies_use_the_cache(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for command in (["calibrate"], ["grade-replies"]):
        args = [*command, "--cache", str(tmp_path / "c.sqlite")]
        assert main(args) == EXIT_OK
        first = capsys.readouterr()
        assert main(args) == EXIT_OK
        second = capsys.readouterr()
        assert second.out == first.out
        assert " 0 made" in second.err
