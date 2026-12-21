from __future__ import annotations

import pytest
from conftest import make_result, make_run
from hypothesis import given
from hypothesis import strategies as st

from evalgate.domain.gate import (
    GateError,
    GatePolicy,
    compare_paired,
    decide,
    format_p,
    pass_rate,
)

POLICY = GatePolicy(min_pass_rate=0.70, max_drop=0.05, alpha=0.05)


def test_pass_rate_counts_cases_passing_every_grader() -> None:
    run = [make_result("a"), make_result("b", order_ok=False), make_result("c", intent_ok=False)]
    rate = pass_rate(run)
    assert (rate.successes, rate.n) == (1, 3)


def test_compare_paired_counts_discordant_cases() -> None:
    baseline = make_run([True, True, False, False])
    candidate = make_run([True, False, True, False])
    comparison = compare_paired(baseline, candidate)
    assert (comparison.both_pass, comparison.both_fail) == (1, 1)
    assert comparison.broken == ("c001",)
    assert comparison.fixed == ("c002",)
    assert comparison.delta == 0.0
    assert comparison.p_value == 1.0


def test_compare_paired_rejects_different_case_sets() -> None:
    with pytest.raises(GateError, match="different cases"):
        compare_paired(make_run([True, True]), make_run([True]))


def test_compare_paired_rejects_duplicate_ids() -> None:
    duplicated = [make_result("a"), make_result("a")]
    with pytest.raises(GateError, match="duplicate"):
        compare_paired(duplicated, duplicated)


def test_identical_runs_pass() -> None:
    run = make_run([True] * 9 + [False])
    decision = decide(run, run, POLICY)
    assert decision.passed
    assert decision.reasons == ()
    assert decision.warnings == ()


def test_floor_blocks_without_a_baseline() -> None:
    decision = decide(make_run([True] * 6 + [False] * 4), None, POLICY)
    assert not decision.passed
    assert "below the floor" in decision.reasons[0]
    assert "no baseline" in decision.warnings[0]


def test_floor_is_inclusive() -> None:
    decision = decide(make_run([True] * 7 + [False] * 3), None, POLICY)
    assert decision.passed


def test_large_drop_blocks_even_when_above_the_floor() -> None:
    baseline = make_run([True] * 20)
    candidate = make_run([True] * 18 + [False] * 2)
    decision = decide(candidate, baseline, POLICY)
    assert not decision.passed
    assert "more than the allowed 5.0 points" in decision.reasons[0]


def test_small_significant_drop_blocks() -> None:
    # 8 of 200 cases break and none are fixed: a 4-point drop, under max_drop, p = 2/2^8.
    baseline = make_run([True] * 200)
    candidate = make_run([True] * 192 + [False] * 8)
    decision = decide(candidate, baseline, POLICY)
    assert not decision.passed
    assert "significant at alpha=0.05" in decision.reasons[0]


def test_small_insignificant_drop_warns_and_passes() -> None:
    baseline = make_run([True] * 100)
    candidate = make_run([True] * 98 + [False] * 2)
    decision = decide(candidate, baseline, POLICY)
    assert decision.passed
    assert "not significant" in decision.warnings[0]


def test_improvement_passes_cleanly() -> None:
    baseline = make_run([True] * 8 + [False] * 2)
    candidate = make_run([True] * 10)
    decision = decide(candidate, baseline, POLICY)
    assert decision.passed
    assert decision.comparison is not None
    assert decision.comparison.delta == pytest.approx(0.2)


def test_empty_candidate_is_an_error() -> None:
    with pytest.raises(GateError, match="empty"):
        decide([], None, POLICY)


@pytest.mark.parametrize(
    "kwargs", [{"min_pass_rate": 1.2}, {"max_drop": -0.1}, {"alpha": 0.0}, {"alpha": 1.0}]
)
def test_policy_rejects_out_of_range_thresholds(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be in"):
        GatePolicy(**kwargs)


def test_format_p_never_prints_zero() -> None:
    assert format_p(0.00001) == "p<0.001"
    assert format_p(0.0312) == "p=0.031"


outcomes = st.lists(st.tuples(st.booleans(), st.booleans()), min_size=1, max_size=120)


@given(outcomes)
def test_paired_counts_partition_the_cases(pairs: list[tuple[bool, bool]]) -> None:
    comparison = compare_paired(make_run([a for a, _ in pairs]), make_run([b for _, b in pairs]))
    total = (
        comparison.both_pass + comparison.both_fail + len(comparison.fixed) + len(comparison.broken)
    )
    assert total == comparison.n == len(pairs)


@given(outcomes)
def test_delta_equals_difference_of_pass_rates(pairs: list[tuple[bool, bool]]) -> None:
    baseline = make_run([a for a, _ in pairs])
    candidate = make_run([b for _, b in pairs])
    comparison = compare_paired(baseline, candidate)
    assert comparison.delta == pytest.approx(pass_rate(candidate).rate - pass_rate(baseline).rate)


@given(outcomes)
def test_a_candidate_that_only_fixes_cases_is_never_blocked_for_regression(
    pairs: list[tuple[bool, bool]],
) -> None:
    baseline = make_run([a for a, _ in pairs])
    candidate = make_run([a or b for a, b in pairs])
    decision = decide(candidate, baseline, GatePolicy(min_pass_rate=0.0))
    assert decision.passed


@given(outcomes)
def test_decision_is_deterministic(pairs: list[tuple[bool, bool]]) -> None:
    baseline = make_run([a for a, _ in pairs])
    candidate = make_run([b for _, b in pairs])
    assert decide(candidate, baseline, POLICY) == decide(candidate, baseline, POLICY)
