"""Failure taxonomy: every failing case gets exactly one primary category."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import make_result

from evalgate.domain.models import CaseResult
from evalgate.domain.taxonomy import (
    CATEGORIES,
    DESCRIPTIONS,
    breakdown,
    categories,
    primary_category,
)


def _r(**changes: object) -> CaseResult:
    return replace(make_result("x"), **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, None),
        ({"intent_ok": False, "predicted_intent": None, "error": "crash: Boom: x"}, "crash"),
        ({"intent_ok": False, "predicted_intent": None, "error": "timeout: 5s"}, "crash"),
        ({"intent_ok": False, "predicted_intent": None, "error": "not JSON"}, "no_output"),
        ({"intent_ok": False, "predicted_intent": "weather"}, "invalid_label"),
        ({"intent_ok": False, "predicted_intent": "other"}, "wrong_intent"),
        (
            {"order_number_ok": False, "expected_order_number": None},
            "hallucinated_order_number",
        ),
        ({"order_number_ok": False, "predicted_order_number": None}, "missed_order_number"),
        ({"order_number_ok": False, "predicted_order_number": "99999"}, "wrong_order_number"),
    ],
)
def test_primary_category(changes: dict[str, object], expected: str | None) -> None:
    assert primary_category(_r(**changes)) == expected


def test_a_case_can_carry_two_categories_in_precedence_order() -> None:
    result = _r(
        intent_ok=False,
        predicted_intent="other",
        order_number_ok=False,
        predicted_order_number=None,
    )
    assert categories(result) == ("wrong_intent", "missed_order_number")


def test_crash_hides_every_other_category() -> None:
    result = _r(
        intent_ok=False,
        order_number_ok=False,
        predicted_intent=None,
        predicted_order_number=None,
        error="crash: X: y",
    )
    assert categories(result) == ("crash",)


def test_every_category_is_described() -> None:
    assert set(DESCRIPTIONS) == set(CATEGORIES)


def test_breakdown_counts_shares_and_examples() -> None:
    results = [
        make_result("a"),
        _r(case_id="b", intent_ok=False, predicted_intent="other"),
        _r(case_id="c", intent_ok=False, predicted_intent="other"),
        _r(case_id="d", intent_ok=False, predicted_intent=None, error="crash: E: x"),
    ]
    b = breakdown(results, max_examples=1)
    assert (b.total_cases, b.total_failures) == (4, 3)
    assert b.by_category == {"crash": 1, "wrong_intent": 2}
    assert list(b.by_category) == ["crash", "wrong_intent"], "ordered by precedence"
    assert b.share("wrong_intent") == pytest.approx(2 / 3)
    assert b.examples["wrong_intent"] == ("b",)
    assert b.by_intent == {"refund": {"crash": 1, "wrong_intent": 2}}


def test_breakdown_of_a_clean_run() -> None:
    b = breakdown([make_result("a")])
    assert (b.total_failures, b.by_category, b.share("crash")) == (0, {}, 0.0)
