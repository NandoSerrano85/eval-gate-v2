from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.jsonl import load_calibration
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.app import CalibrationError, run_calibration, run_retest
from evalgate.domain.calibration import (
    MIN_LABELS_PER_CLASS,
    judge_agreement,
    judge_rates,
    position_swap,
    retest,
)
from evalgate.domain.models import CalibrationItem, Verdict, Winner


def test_agreement_counts_the_confusion_table() -> None:
    ids = ["a", "b", "c", "d", "e"]
    human: list[Verdict] = ["pass", "pass", "fail", "fail", "fail"]
    judge: list[Verdict] = ["pass", "fail", "pass", "fail", "fail"]
    result = judge_agreement(ids, human, judge)
    assert (result.pass_pass, result.pass_fail, result.fail_pass, result.fail_fail) == (1, 1, 1, 2)
    assert (result.agreement.successes, result.agreement.n) == (3, 5)
    assert result.disagreements == ("b", "c")


def test_unknown_counts_as_a_disagreement() -> None:
    result = judge_agreement(["a", "b"], ["pass", "fail"], ["unknown", "fail"])
    assert result.unknown == 1
    assert result.agreement.successes == 1
    assert result.disagreements == ("a",)


def test_a_judge_cannot_raise_its_score_by_abstaining() -> None:
    human: list[Verdict] = ["pass", "fail", "pass", "fail"]
    wrong = judge_agreement(list("abcd"), human, ["fail", "fail", "pass", "fail"])
    abstain = judge_agreement(list("abcd"), human, ["unknown", "fail", "pass", "fail"])
    assert abstain.agreement.successes == wrong.agreement.successes


def test_agreement_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        judge_agreement(["a"], ["pass", "fail"], ["pass"])
    with pytest.raises(ValueError, match="at least one"):
        judge_agreement([], [], [])
    with pytest.raises(ValueError, match="human labels"):
        judge_agreement(["a"], ["unknown"], ["pass"])


def test_swap_consistent_judge() -> None:
    result = position_swap(
        ["p1", "p2", "p3"], ["first", "second", "tie"], ["second", "first", "tie"]
    )
    assert result.consistency.successes == 3
    assert result.inconsistent == ()


def test_swap_flags_a_judge_that_always_picks_the_first_position() -> None:
    result = position_swap(["p1", "p2"], ["first", "first"], ["first", "first"])
    assert result.consistency.successes == 0
    assert result.first_both == 2
    assert result.second_both == 0
    assert result.inconsistent == ("p1", "p2")


def test_swap_counts_second_position_bias_and_other_flips() -> None:
    result = position_swap(["p1", "p2"], ["second", "first"], ["second", "tie"])
    assert result.second_both == 1
    assert result.first_both == 0
    assert result.inconsistent == ("p1", "p2")


def test_swap_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        position_swap(["p1"], ["first"], [])
    with pytest.raises(ValueError, match="at least one"):
        position_swap([], [], [])


class FirstPositionJudge:
    """A judge with total position bias: grades everything pass, always prefers the first draft."""

    name = "biased"

    def grade(self, email: str, draft: str) -> Verdict:
        return "pass"

    def compare(self, email: str, first: str, second: str) -> Winner:
        return "first"


def _items() -> list[CalibrationItem]:
    return [
        CalibrationItem("c1a", "c1", "email one", "good draft", "pass"),
        CalibrationItem("c1b", "c1", "email one", "bad draft", "fail"),
        CalibrationItem("c2a", "c2", "email two", "bad draft", "fail"),
        CalibrationItem("c2b", "c2", "email two", "good draft", "pass"),
    ]


def test_run_calibration_exposes_position_bias_end_to_end() -> None:
    report = run_calibration(FirstPositionJudge(), _items())
    assert report.judge_name == "biased"
    assert report.agreement.agreement.successes == 2
    assert report.swap.consistency.successes == 0
    assert report.swap.first_both == 2


def test_run_calibration_needs_complete_pairs() -> None:
    with pytest.raises(CalibrationError, match="c2"):
        run_calibration(FirstPositionJudge(), _items()[:3])


def test_rates_split_agreement_by_class() -> None:
    human: list[Verdict] = ["pass", "pass", "fail", "fail", "fail"]
    judge: list[Verdict] = ["pass", "unknown", "pass", "fail", "unknown"]
    rates = judge_rates(human, judge)
    assert (rates.tpr.successes, rates.tpr.n) == (1, 2)
    assert (rates.tnr.successes, rates.tnr.n) == (1, 3)
    assert (rates.coverage.successes, rates.coverage.n) == (3, 5)
    assert rates.thin


def test_rates_are_not_thin_with_enough_labels_in_each_class() -> None:
    n = MIN_LABELS_PER_CLASS
    human: list[Verdict] = ["pass"] * n + ["fail"] * n
    assert not judge_rates(human, human).thin
    assert judge_rates(human[1:], human[1:]).thin


def test_rates_reject_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        judge_rates(["pass"], [])


def test_operating_rates_count_only_drafts_that_pass_the_code_checks() -> None:
    def no_bad_word(email: str, draft: str) -> dict[str, bool]:
        return {"clean": "bad" not in draft}

    report = run_calibration(FirstPositionJudge(), _items(), code_checks=no_bad_word)
    assert (report.rates.tpr.successes, report.rates.tnr.successes) == (2, 0)
    assert report.rates.tnr.n == 2
    assert report.operating is not None
    assert report.operating_drafts == 2
    assert (report.operating.tpr.n, report.operating.tnr.n) == (2, 0)
    assert run_calibration(FirstPositionJudge(), _items()).operating is None


def test_unreviewed_labels_are_kept_apart_from_human_ones() -> None:
    items = [
        *_items(),
        CalibrationItem("c3a", "c3", "email three", "good draft", "pass", "ai-unreviewed"),
        CalibrationItem("c3b", "c3", "email three", "bad draft", "fail", "ai-unreviewed"),
    ]

    def everything_passes(email: str, draft: str) -> dict[str, bool]:
        return {"ok": True}

    report = run_calibration(FirstPositionJudge(), items, code_checks=everything_passes)
    assert report.unreviewed == 2
    assert report.operating is not None
    assert (report.operating.tpr.n, report.operating.tnr.n) == (3, 3)
    assert report.human_operating is not None
    assert report.human_operating_drafts == 4
    assert (report.human_operating.tpr.n, report.human_operating.tnr.n) == (2, 2)
    plain = run_calibration(FirstPositionJudge(), _items(), code_checks=everything_passes)
    assert (plain.unreviewed, plain.human_operating) == (0, None)


def test_parallel_calibration_matches_a_serial_one(root: Path) -> None:
    items = load_calibration(root / "data/calibration.jsonl")
    judge = StandInJudge()
    checks = HeuristicJudge().criteria
    serial = run_calibration(judge, items, code_checks=checks)
    assert run_calibration(judge, items, code_checks=checks, workers=4) == serial
    with pytest.raises(ValueError, match="workers"):
        run_calibration(judge, items, workers=0)


def test_probes_run_only_on_drafts_that_pass_the_code_checks(root: Path) -> None:
    items = load_calibration(root / "data/calibration.jsonl")
    checks = HeuristicJudge().criteria
    report = run_calibration(StandInJudge(), items, code_checks=checks)
    padding = next(p for p in report.probes if p.name == "padding")
    assert padding.drafts == report.operating_drafts < len(items)
    everything = run_calibration(StandInJudge(), items)
    assert next(p for p in everything.probes if p.name == "padding").drafts == len(items)


def test_retest_lists_drafts_whose_verdict_changed() -> None:
    report = retest(["a", "b", "c"], [["pass", "fail", "pass"], ["pass", "pass", "pass"]])
    assert report.unstable == ("b",)
    assert (report.share.successes, report.share.n, report.times) == (1, 3, 2)


def test_retest_rejects_one_grading_or_ragged_gradings() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        retest(["a"], [["pass"]])
    with pytest.raises(ValueError, match="every draft"):
        retest(["a", "b"], [["pass", "pass"], ["pass"]])


class Coin:
    """A judge that alternates its verdict on every call, like an unstable model."""

    name = "coin"

    def __init__(self) -> None:
        self.calls = 0

    def grade(self, email: str, draft: str) -> Verdict:
        self.calls += 1
        return "pass" if self.calls % 2 else "fail"

    def compare(self, email: str, first: str, second: str) -> Winner:
        return "tie"


def test_run_retest_grades_every_draft_afresh_each_time() -> None:
    judge = Coin()
    report = run_retest(judge, _items()[:3], times=2)
    assert judge.calls == 6
    assert report.unstable == tuple(item.id for item in _items()[:3])
    with pytest.raises(ValueError, match="times"):
        run_retest(judge, _items(), times=1)
    with pytest.raises(ValueError, match="workers"):
        run_retest(judge, _items(), workers=0)
