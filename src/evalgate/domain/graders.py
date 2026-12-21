"""Code graders: deterministic checks that need no model.

Code graders come first because they are cheap, objective and reproducible; a model-based
judge is added only for what code cannot decide (see ``calibration``).
"""

from __future__ import annotations

import re

from evalgate.domain.models import INTENTS, Case, CaseResult, Prediction, Usage

_NON_DIGITS = re.compile(r"\D")


def normalize_order_number(value: str | None) -> str | None:
    """Reduce an order number to its digits so ``#48213`` and ``48213`` compare equal.

    Returns ``None`` for ``None``, an empty string, or text with no digits.
    """
    if value is None:
        return None
    digits = _NON_DIGITS.sub("", value)
    return digits or None


def grade_intent(expected: str, predicted: str | None) -> bool:
    """Exact match on the intent label. An intent outside the label set never passes."""
    return predicted is not None and predicted in INTENTS and predicted == expected


def grade_order_number(expected: str | None, predicted: str | None) -> bool:
    """Exact match after normalization.

    ``None`` is a real label ("the customer gave no order number"), so a system that
    invents a number for such a case fails, and so does one that misses a number that
    was given.
    """
    return normalize_order_number(expected) == normalize_order_number(predicted)


def grade_case(
    case: Case, prediction: Prediction, *, run_index: int = 0, usage: Usage | None = None
) -> CaseResult:
    """Apply every code grader to one case.

    ``usage`` overrides ``prediction.usage`` when the run has filled in latency and cost.
    """
    return CaseResult(
        case_id=case.id,
        expected_intent=case.intent,
        predicted_intent=prediction.intent,
        expected_order_number=normalize_order_number(case.order_number),
        predicted_order_number=normalize_order_number(prediction.order_number),
        intent_ok=grade_intent(case.intent, prediction.intent),
        order_number_ok=grade_order_number(case.order_number, prediction.order_number),
        error=prediction.error,
        run_index=run_index,
        usage=usage if usage is not None else prediction.usage,
    )
