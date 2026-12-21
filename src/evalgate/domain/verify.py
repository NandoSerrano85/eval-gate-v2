"""Replayable results: prove a committed results file is what the code produces.

A results file is a claim ("this system scored 87%"). Two checks make it checkable,
modeled on how benchmark organizers re-score submitted artifacts and re-run a sample:

1. **Regrade.** Every row's grader booleans are recomputed from its recorded
   prediction and the golden label. A file whose ``intent_ok`` was edited by hand, or
   whose expected labels no longer match the golden set, fails here.
2. **Re-run a sample.** A random, seeded sample of cases is run again through the
   system and graded. For a deterministic system every sampled verdict must match;
   for a sampling LLM a tolerance can be set, and the report says how many differed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.graders import grade_case
from evalgate.domain.models import Case, CaseResult, Prediction
from evalgate.domain.stats import Proportion, proportion


@dataclass(frozen=True, slots=True)
class RegradeReport:
    """Rows whose stored verdict or labels disagree with a fresh grading."""

    checked: int
    tampered: tuple[str, ...]
    label_mismatch: tuple[str, ...]
    unknown_cases: tuple[str, ...]
    missing_cases: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """True when every row regrades to what it claims and covers the golden set."""
        return not (
            self.tampered or self.label_mismatch or self.unknown_cases or self.missing_cases
        )


def regrade(results: Sequence[CaseResult], cases: Sequence[Case]) -> RegradeReport:
    """Recompute every grader from the recorded predictions and compare."""
    by_id = {case.id: case for case in cases}
    tampered: list[str] = []
    mismatch: list[str] = []
    unknown: list[str] = []
    seen: set[str] = set()
    for row in results:
        case = by_id.get(row.case_id)
        if case is None:
            unknown.append(row.case_id)
            continue
        seen.add(row.case_id)
        fresh = grade_case(
            case,
            Prediction(
                intent=row.predicted_intent,
                order_number=row.predicted_order_number,
                error=row.error,
            ),
        )
        if (fresh.expected_intent, fresh.expected_order_number) != (
            row.expected_intent,
            row.expected_order_number,
        ):
            mismatch.append(row.case_id)
        elif (fresh.intent_ok, fresh.order_number_ok) != (row.intent_ok, row.order_number_ok):
            tampered.append(row.case_id)
    missing = sorted(set(by_id) - seen)
    return RegradeReport(
        checked=len(results),
        tampered=tuple(dict.fromkeys(tampered)),
        label_mismatch=tuple(dict.fromkeys(mismatch)),
        unknown_cases=tuple(dict.fromkeys(unknown)),
        missing_cases=tuple(missing),
    )


@dataclass(frozen=True, slots=True)
class RerunReport:
    """How many sampled cases reproduced the verdict recorded in the results file."""

    sampled: tuple[str, ...]
    reproduced: Proportion
    differed: tuple[str, ...]
    min_match: float

    @property
    def ok(self) -> bool:
        """True when the share of matching verdicts reaches ``min_match``."""
        return self.reproduced.rate >= self.min_match


def compare_rerun(
    recorded: Sequence[CaseResult], rerun: Sequence[CaseResult], min_match: float = 1.0
) -> RerunReport:
    """Compare recorded verdicts (first run of each case) with a fresh run of a sample.

    A case reproduces when its pass/fail verdict and its predicted intent and order
    number all match. Matching the verdict alone would let a system that is right for
    a different reason slip through.

    Raises:
        ValueError: if a re-run case is not in the recorded file, or ``min_match`` is
            outside ``[0, 1]``.
    """
    if not 0.0 <= min_match <= 1.0:
        raise ValueError(f"min_match must be in [0, 1], got {min_match}")
    first: dict[str, CaseResult] = {}
    for row in recorded:
        first.setdefault(row.case_id, row)
    differed: list[str] = []
    for row in rerun:
        before = first.get(row.case_id)
        if before is None:
            raise ValueError(f"re-run case {row.case_id!r} is not in the recorded results")
        same = (
            before.passed == row.passed
            and before.predicted_intent == row.predicted_intent
            and before.predicted_order_number == row.predicted_order_number
        )
        if not same:
            differed.append(row.case_id)
    return RerunReport(
        sampled=tuple(r.case_id for r in rerun),
        reproduced=proportion(len(rerun) - len(differed), len(rerun)),
        differed=tuple(differed),
        min_match=min_match,
    )
