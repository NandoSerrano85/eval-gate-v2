from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from evalgate.domain.graders import (
    grade_case,
    grade_intent,
    grade_order_number,
    normalize_order_number,
)
from evalgate.domain.models import INTENTS, Case, Prediction


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("48213", "48213"),
        ("#48213", "48213"),
        (" order 48213 ", "48213"),
        ("", None),
        ("n/a", None),
    ],
)
def test_normalize_order_number(raw: str, expected: str | None) -> None:
    assert normalize_order_number(raw) == expected


def test_normalize_order_number_none() -> None:
    assert normalize_order_number(None) is None


@given(st.text())
def test_normalize_is_idempotent(raw: str) -> None:
    once = normalize_order_number(raw)
    assert normalize_order_number(once) == once


def test_intent_exact_match() -> None:
    assert grade_intent("refund", "refund")
    assert not grade_intent("refund", "other")


def test_intent_none_or_unknown_label_fails() -> None:
    assert not grade_intent("refund", None)
    assert not grade_intent("refund", "Refund")
    assert not grade_intent("made_up", "made_up")


def test_order_number_formats_compare_equal() -> None:
    assert grade_order_number("48213", "#48213")


def test_order_number_none_is_a_real_label() -> None:
    assert grade_order_number(None, None)
    assert not grade_order_number(None, "48213"), "inventing a number must fail"
    assert not grade_order_number("48213", None), "missing a given number must fail"


def test_grade_case_requires_every_grader() -> None:
    case = Case(id="g1", text="t", intent="refund", order_number="48213")
    assert grade_case(case, Prediction("refund", "#48213")).passed
    assert not grade_case(case, Prediction("refund", "11111")).passed
    assert not grade_case(case, Prediction("other", "48213")).passed


def test_grade_case_keeps_the_error_and_fails() -> None:
    case = Case(id="g1", text="t", intent="other", order_number=None)
    result = grade_case(case, Prediction(None, None, error="bad output"))
    assert not result.passed
    assert result.error == "bad output"


@given(st.sampled_from(INTENTS), st.sampled_from(INTENTS))
def test_intent_grader_matches_equality_on_valid_labels(expected: str, predicted: str) -> None:
    assert grade_intent(expected, predicted) == (expected == predicted)
