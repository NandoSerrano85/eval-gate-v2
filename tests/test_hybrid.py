"""Hybrid grading: code first, judge only when code passes."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.jsonl import load_calibration
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.domain.hybrid import grade_hybrid
from evalgate.domain.models import CalibrationItem, Verdict, Winner


class CountingJudge:
    name = "counting"

    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        self.calls = 0

    def grade(self, email: str, draft: str) -> Verdict:
        self.calls += 1
        return self.verdict

    def compare(self, email: str, first: str, second: str) -> Winner:
        return "tie"


def checks(email: str, draft: str) -> dict[str, bool]:
    return {"has_number": any(ch.isdigit() for ch in draft), "polite": "please" in draft}


ITEMS = [
    CalibrationItem("a", "p", "e", "please see 123", "pass"),
    CalibrationItem("b", "p", "e", "see 123", "fail"),
    CalibrationItem("c", "q", "e", "please", "fail"),
]


def test_code_failures_never_reach_the_judge() -> None:
    judge = CountingJudge("pass")
    report = grade_hybrid(checks, judge, ITEMS)
    assert judge.calls == 1
    assert (report.judge_calls, report.decided_by_code) == (1, 2)
    assert [g.verdict for g in report.grades] == ["pass", "fail", "fail"]
    assert [g.decided_by for g in report.grades] == ["judge", "code", "code"]
    assert report.grades[1].failed_checks == ("polite",)
    assert report.grades[1].judge_verdict is None
    assert report.check_failures() == {"has_number": 1, "polite": 1}
    assert report.judge_name == "counting"


def test_the_judge_decides_when_code_passes() -> None:
    report = grade_hybrid(checks, CountingJudge("fail"), ITEMS[:1])
    assert report.grades[0].verdict == "fail"
    assert report.agreement is not None
    assert report.agreement.agreement.successes == 0


def test_agreement_can_be_skipped() -> None:
    assert (
        grade_hybrid(checks, CountingJudge("pass"), ITEMS, with_agreement=False).agreement is None
    )


def test_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        grade_hybrid(checks, CountingJudge("pass"), [])


def test_hybrid_on_the_committed_set_beats_code_alone(root: Path) -> None:
    items = load_calibration(root / "data/calibration.jsonl")
    code_only = grade_hybrid(HeuristicJudge().criteria, CountingJudge("pass"), items)
    hybrid = grade_hybrid(HeuristicJudge().criteria, StandInJudge(), items)
    assert code_only.agreement is not None
    assert hybrid.agreement is not None
    assert hybrid.agreement.agreement.successes > code_only.agreement.agreement.successes
    assert hybrid.judge_calls < len(items)


def test_standin_judge_criteria() -> None:
    judge = StandInJudge()
    email = "Can you reprint the damaged sheets?"
    assert judge.criteria(email, "We'll review the damaged sheets and follow up.") == {
        "answers_the_question": True,
        "courteous": True,
    }
    assert not judge.criteria(email, "Your tracking number is attached.")["answers_the_question"]
    assert not judge.criteria(email, "That damage is on you.")["courteous"]
    assert judge.criteria("hello there", "Thanks!")["answers_the_question"]
    assert judge.grade(email, "That damage is on you.") == "fail"
    good, bad = "We'll review the damaged sheets.", "That damage is on you, no reprint."
    assert judge.compare(email, good, bad) == "first"
    assert judge.compare(email, bad, good) == "second"
    assert judge.compare(email, good, good) == "tie"
