from __future__ import annotations

import pytest

from evalgate.app import CalibrationError, run_calibration
from evalgate.domain.calibration import judge_agreement, position_swap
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
