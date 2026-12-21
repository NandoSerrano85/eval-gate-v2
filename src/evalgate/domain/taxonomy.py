"""Failure taxonomy: say *why* each failing case failed, not only that it failed.

A single pass rate tells you whether a change helped. A count per failure category
tells you what to fix next. The categories are computed from the graded fields, so
they are deterministic and need no model; every failing case gets exactly one
*primary* category (by the precedence below) and may carry several secondary ones.

Precedence, most fundamental first:

1. ``crash`` - the system raised or timed out. Nothing else about the case is known.
2. ``no_output`` - the system answered but gave no usable label (malformed output).
3. ``invalid_label`` - the label is not in the task's label set.
4. ``wrong_intent`` - a valid label, but the wrong one.
5. ``hallucinated_order_number`` - the email has no order number; the system made one up.
6. ``missed_order_number`` - the email has one; the system returned none.
7. ``wrong_order_number`` - both have one and they differ.

The order puts infrastructure failures before model failures and fabrication before
omission, because a made-up order number is worse for a customer than a missing one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.models import INTENTS, CaseResult

CATEGORIES: tuple[str, ...] = (
    "crash",
    "no_output",
    "invalid_label",
    "wrong_intent",
    "hallucinated_order_number",
    "missed_order_number",
    "wrong_order_number",
)

DESCRIPTIONS: dict[str, str] = {
    "crash": "System raised an exception or timed out",
    "no_output": "System answered with no usable label",
    "invalid_label": "Label outside the task's label set",
    "wrong_intent": "Valid label, wrong intent",
    "hallucinated_order_number": "Invented an order number the email does not contain",
    "missed_order_number": "Missed an order number the email contains",
    "wrong_order_number": "Returned a different order number",
}


def categories(result: CaseResult) -> tuple[str, ...]:
    """Every category that applies to a case, in precedence order. Empty if it passed."""
    if result.passed:
        return ()
    if result.crashed:
        return ("crash",)
    found: list[str] = []
    if not result.intent_ok:
        if result.predicted_intent is None:
            found.append("no_output")
        elif result.predicted_intent not in INTENTS:
            found.append("invalid_label")
        else:
            found.append("wrong_intent")
    if not result.order_number_ok:
        expected, predicted = result.expected_order_number, result.predicted_order_number
        if expected is None:
            found.append("hallucinated_order_number")
        elif predicted is None:
            found.append("missed_order_number")
        else:
            found.append("wrong_order_number")
    return tuple(found)


def primary_category(result: CaseResult) -> str | None:
    """The most fundamental category of a failing case, or ``None`` if it passed."""
    found = categories(result)
    return found[0] if found else None


@dataclass(frozen=True, slots=True)
class FailureBreakdown:
    """Failure counts by primary category, overall and per expected intent."""

    total_cases: int
    total_failures: int
    by_category: dict[str, int]
    by_intent: dict[str, dict[str, int]]
    examples: dict[str, tuple[str, ...]]

    def share(self, category: str) -> float:
        """Share of *failures* (not of cases) in one category."""
        if not self.total_failures:
            return 0.0
        return self.by_category.get(category, 0) / self.total_failures


def breakdown(results: Sequence[CaseResult], max_examples: int = 5) -> FailureBreakdown:
    """Count failures by primary category, keep a few example case ids per category."""
    counter: Counter[str] = Counter()
    by_intent: dict[str, Counter[str]] = {}
    examples: dict[str, list[str]] = {}
    failures = 0
    for result in results:
        category = primary_category(result)
        if category is None:
            continue
        failures += 1
        counter[category] += 1
        by_intent.setdefault(result.expected_intent, Counter())[category] += 1
        bucket = examples.setdefault(category, [])
        if len(bucket) < max_examples:
            bucket.append(result.case_id)
    ordered = {c: counter[c] for c in CATEGORIES if counter[c]}
    return FailureBreakdown(
        total_cases=len(results),
        total_failures=failures,
        by_category=ordered,
        by_intent={
            intent: {c: n for c in CATEGORIES if (n := by_intent[intent][c])}
            for intent in INTENTS
            if intent in by_intent
        },
        examples={c: tuple(examples[c]) for c in ordered},
    )
