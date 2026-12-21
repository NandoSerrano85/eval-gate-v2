"""Hybrid grading: code checks first, a judge only for what code cannot decide.

A rubric usually mixes criteria of two kinds. Some are checkable by code (is the order
number the one the customer gave? is there a forbidden promise?) and some are not
(does the reply answer what was asked? is the tone acceptable?). Sending everything to
a model judge is slower, costs more, adds noise, and hides which criterion failed.

The hybrid grader runs the code checks first. A draft that fails any of them fails,
and the judge is never called for it. Only drafts that pass every code check go to the
judge, which is asked about the open-ended criteria. Every result records which stage
decided it and which judge (by name and model) was used, so a report can say exactly
how much of the grade came from a model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from evalgate.domain.calibration import Agreement, judge_agreement
from evalgate.domain.models import CalibrationItem, Verdict
from evalgate.ports import Judge

DecidedBy = Literal["code", "judge"]


@dataclass(frozen=True, slots=True)
class HybridGrade:
    """One draft's grade with its provenance."""

    item_id: str
    code_checks: Mapping[str, bool]
    judge_verdict: Verdict | None
    verdict: Verdict
    decided_by: DecidedBy

    @property
    def failed_checks(self) -> tuple[str, ...]:
        """Names of the code checks this draft failed."""
        return tuple(name for name, ok in self.code_checks.items() if not ok)


@dataclass(frozen=True, slots=True)
class HybridReport:
    """All grades, the judge used, how many calls code saved, and agreement with humans."""

    judge_name: str
    grades: tuple[HybridGrade, ...]
    agreement: Agreement | None

    @property
    def judge_calls(self) -> int:
        """Drafts that needed the judge."""
        return sum(g.decided_by == "judge" for g in self.grades)

    @property
    def decided_by_code(self) -> int:
        """Drafts settled by code checks alone."""
        return sum(g.decided_by == "code" for g in self.grades)

    def check_failures(self) -> dict[str, int]:
        """How many drafts failed each code check (a draft can fail several)."""
        counts: dict[str, int] = {}
        for grade in self.grades:
            for name in grade.failed_checks:
                counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))


def grade_hybrid(
    code_checks: Callable[[str, str], Mapping[str, bool]],
    judge: Judge,
    items: Sequence[CalibrationItem],
    *,
    with_agreement: bool = True,
) -> HybridReport:
    """Grade every draft: code checks, then the judge only when code passes.

    Raises:
        ValueError: if ``items`` is empty.
    """
    if not items:
        raise ValueError("hybrid grading needs at least one draft")
    grades: list[HybridGrade] = []
    for item in items:
        checks = dict(code_checks(item.email, item.draft))
        if not all(checks.values()):
            grades.append(
                HybridGrade(item.id, checks, judge_verdict=None, verdict="fail", decided_by="code")
            )
            continue
        verdict = judge.grade(item.email, item.draft)
        grades.append(
            HybridGrade(item.id, checks, judge_verdict=verdict, verdict=verdict, decided_by="judge")
        )
    agreement = (
        judge_agreement(
            [item.id for item in items],
            [item.human_label for item in items],
            [g.verdict for g in grades],
        )
        if with_agreement
        else None
    )
    return HybridReport(judge_name=judge.name, grades=tuple(grades), agreement=agreement)
