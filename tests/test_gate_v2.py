"""The gate checks added in v2: crashes, flakiness, cost, categories of new failures."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import make_result, make_run

from evalgate.domain.gate import GateError, GatePolicy, decide
from evalgate.domain.models import CaseResult, Usage

POLICY = GatePolicy(min_pass_rate=0.0, max_drop=0.5, alpha=0.05)


def _priced(run: list[CaseResult], cost: float, calls: int = 1) -> list[CaseResult]:
    return [replace(r, usage=Usage(calls=calls, input_tokens=10, cost_usd=cost)) for r in run]


def _crash(result: CaseResult) -> CaseResult:
    return replace(result, intent_ok=False, predicted_intent=None, error="crash: Boom: x")


def test_crashes_above_the_limit_block() -> None:
    run = make_run([True] * 18)
    run += [_crash(make_result("c900")), _crash(make_result("c901"))]
    decision = decide(run, None, POLICY)
    assert not decision.passed
    assert "2 of 20 case runs crashed" in decision.reasons[0]


def test_a_few_crashes_warn_and_still_count_as_failures() -> None:
    run = [*make_run([True] * 39), _crash(make_result("c900"))]
    decision = decide(run, None, POLICY)
    assert decision.passed
    assert decision.candidate.successes == 39
    assert any("crashed" in w for w in decision.warnings)


def test_flaky_cases_above_the_limit_block() -> None:
    first = make_run([True] * 10)
    second = [replace(r, run_index=1, intent_ok=i >= 3) for i, r in enumerate(first)]
    third = [replace(r, run_index=2) for r in first]
    decision = decide(first + second + third, None, POLICY)
    assert not decision.passed
    assert "3 of 10 cases (30.0%) changed verdict" in decision.reasons[0]
    # Majority vote: every case passed in 2 of 3 runs.
    assert decision.candidate.successes == 10


def test_a_little_flakiness_warns() -> None:
    first = make_run([True] * 20)
    second = [replace(r, run_index=1, intent_ok=i != 0) for i, r in enumerate(first)]
    third = [replace(r, run_index=2) for r in first]
    decision = decide(first + second + third, None, POLICY)
    assert decision.passed
    assert any("1 flaky cases" in w for w in decision.warnings)


def test_cost_rise_without_a_quality_rise_blocks() -> None:
    base = _priced(make_run([True] * 20), 0.001)
    cand = _priced(make_run([True] * 20), 0.002)
    decision = decide(cand, base, POLICY)
    assert not decision.passed
    assert "mean cost per case rose 100%" in decision.reasons[0]


def test_cost_rise_with_a_significant_quality_rise_is_accepted() -> None:
    base = _priced(make_run([False] * 10 + [True] * 10), 0.001)
    cand = _priced(make_run([True] * 20), 0.002)
    decision = decide(cand, base, POLICY)
    assert decision.passed
    assert any("accepted because the pass rate rose significantly" in w for w in decision.warnings)


def test_cost_within_the_allowance_passes_quietly() -> None:
    base = _priced(make_run([True] * 20), 0.001)
    cand = _priced(make_run([True] * 20), 0.0012)
    decision = decide(cand, base, POLICY)
    assert decision.passed
    assert not decision.warnings


def test_free_to_paid_warns() -> None:
    base = make_run([True] * 20)
    cand = _priced(make_run([True] * 20), 0.001)
    decision = decide(cand, base, POLICY)
    assert decision.passed
    assert any("baseline cost nothing" in w for w in decision.warnings)


def test_cost_ceiling_blocks() -> None:
    policy = replace(POLICY, max_cost_per_case=0.0005)
    decision = decide(_priced(make_run([True] * 5), 0.001), None, policy)
    assert not decision.passed
    assert "above the ceiling" in decision.reasons[0]


def test_newly_failing_cases_are_grouped_by_category() -> None:
    base = make_run([True] * 4)
    cand = [
        base[0],
        replace(base[1], intent_ok=False, predicted_intent="other"),
        replace(base[2], order_number_ok=False, predicted_order_number=None),
        _crash(base[3]),
    ]
    decision = decide(cand, base, POLICY)
    assert decision.broken_by_category == {
        "crash": ("c003",),
        "missed_order_number": ("c002",),
        "wrong_intent": ("c001",),
    }
    assert decision.candidate_failures is not None
    assert decision.candidate_failures.total_failures == 3


def test_inconsistent_repeats_are_a_gate_error() -> None:
    run = [make_result("a"), replace(make_result("b"), run_index=1)]
    with pytest.raises(GateError, match="different cases"):
        decide(run, None, POLICY)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_crash_rate": 1.5},
        {"max_flaky_share": -0.1},
        {"max_cost_increase": -1.0},
        {"max_cost_per_case": -1.0},
    ],
)
def test_policy_rejects_out_of_range_v2_thresholds(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        GatePolicy(**kwargs)
