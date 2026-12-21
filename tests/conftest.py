"""Shared fixtures and builders."""

from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.domain.models import CaseResult

ROOT = Path(__file__).resolve().parent.parent


def make_result(case_id: str, *, intent_ok: bool = True, order_ok: bool = True) -> CaseResult:
    """Build a graded case with only the fields the gate reads set meaningfully."""
    return CaseResult(
        case_id=case_id,
        expected_intent="refund",
        predicted_intent="refund" if intent_ok else "other",
        expected_order_number="12345",
        predicted_order_number="12345" if order_ok else None,
        intent_ok=intent_ok,
        order_number_ok=order_ok,
    )


def make_run(passes: list[bool]) -> list[CaseResult]:
    """A run of len(passes) cases with ids c000, c001, ... passing where True."""
    return [make_result(f"c{i:03d}", intent_ok=ok) for i, ok in enumerate(passes)]


@pytest.fixture
def root() -> Path:
    """Repository root, for tests that read the committed data and config."""
    return ROOT
