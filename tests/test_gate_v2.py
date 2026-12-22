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


def _infra(result: CaseResult) -> CaseResult:
    return replace(
        result, intent_ok=False, predicted_intent=None, error="infra: RateLimitError: 429"
    )


def test_provider_failures_above_the_crash_limit_make_the_run_invalid() -> None:
    run = make_run([True] * 18)
    run += [_infra(make_result("c900")), _infra(make_result("c901"))]
    decision = decide(run, None, POLICY)
    assert not decision.passed
    assert decision.invalid
    assert "the provider failed on 2 of 20 candidate case runs" in decision.invalid[0]


def test_provider_failures_in_the_baseline_also_invalidate_the_run() -> None:
    candidate = make_run([True] * 20)
    baseline = [*candidate[:18], *(_infra(r) for r in candidate[18:])]
    decision = decide(candidate, baseline, POLICY)
    assert "baseline case runs" in decision.invalid[0]


def test_a_few_provider_failures_only_warn_like_crashes() -> None:
    run = [*make_run([True] * 39), _infra(make_result("c900"))]
    decision = decide(run, None, POLICY)
    assert (decision.passed, decision.invalid) == (True, ())
    assert decision.candidate.successes == 39


def test_a_few_crashes_warn_and_still_count_as_failures() -> None:
    run = [*make_run([True] * 39), _crash(make_result("c900"))]
    decision = decide(run, None, POLICY)
    assert decision.passed
    assert decision.candidate.successes == 39
    assert any("crashed" in w for w in decision.warnings)


def _runs(*passes_by_run: list[bool]) -> list[CaseResult]:
    """Repeated runs over the same cases: one list of verdicts per run."""
    out: list[CaseResult] = []
    for index, passes in enumerate(passes_by_run):
        out += [replace(r, run_index=index) for r in make_run(passes)]
    return out


def _flaky_run(n: int, flaky: set[int], runs: int = 3) -> list[CaseResult]:
    """``n`` cases that pass every run, except ``flaky`` cases, which fail run 1 only."""
    return _runs(*([i not in flaky or r != 1 for i in range(n)] for r in range(runs)))


def test_flaky_share_without_a_baseline_only_warns() -> None:
    decision = decide(_flaky_run(10, {0, 1, 2}), None, POLICY)
    assert decision.passed
    assert any(
        "3 of 10 cases (30.0%) changed verdict across 3 runs, above the reference 10.0%" in w
        for w in decision.warnings
    )
    # Majority vote: every case passed in 2 of 3 runs.
    assert decision.candidate.successes == 10


def test_a_little_flakiness_without_a_baseline_warns() -> None:
    decision = decide(_flaky_run(20, {0}), None, POLICY)
    assert decision.passed
    assert any("1 of 20 cases (5.0%) changed verdict" in w for w in decision.warnings)


def test_a_rise_in_flakiness_over_the_baseline_blocks() -> None:
    # 6:0 is the smallest one-sided split with exact McNemar p < 0.05 (p = 0.031).
    decision = decide(_flaky_run(10, set(range(6))), _flaky_run(10, set()), POLICY)
    assert not decision.passed
    assert "flaky share rose 60.0 points" in decision.reasons[0]
    assert "6 newly flaky, 0 newly stable" in decision.reasons[0]
    assert "significant at alpha=0.05" in decision.reasons[0]
    assert decision.flaky_comparison is not None
    assert decision.flaky_comparison.newly_flaky == tuple(f"c{i:03d}" for i in range(6))


def test_an_insignificant_rise_in_flakiness_warns() -> None:
    # 5:0 gives p = 0.0625: a 50-point rise on 10 cases, and still not evidence.
    decision = decide(_flaky_run(10, set(range(5))), _flaky_run(10, set()), POLICY)
    assert decision.passed
    assert any(
        "flaky share rose 50.0 points" in w and "not significant" in w for w in decision.warnings
    )


def test_an_equally_flaky_system_is_not_blocked() -> None:
    # 30% of cases are flaky in both runs (different cases). The old absolute 10% limit
    # blocked this; the paired rule sees no change.
    decision = decide(_flaky_run(10, {3, 4, 5}), _flaky_run(10, {0, 1, 2}), POLICY)
    assert decision.passed
    assert decision.flaky_comparison is not None
    assert decision.flaky_comparison.rise == 0.0
    assert any("above the reference 10.0%" in w for w in decision.warnings)


def test_runs_with_different_repeat_counts_are_a_gate_error() -> None:
    with pytest.raises(GateError, match="same --repeats"):
        decide(_flaky_run(10, set(), runs=3), make_run([True] * 10), POLICY)


def test_sensitivity_uses_the_discordance_floor() -> None:
    run = make_run([True] * 60)
    decision = decide(run, run, POLICY)
    s = decision.sensitivity
    assert s is not None
    assert (s.n, s.observed_discordance, s.discordance) == (60, 0.0, 0.10)
    # (1.959964 + 0.841621) * sqrt(0.10 / 60)
    assert s.drop == pytest.approx(0.114374, abs=1e-6)


def test_sensitivity_uses_the_observed_discordance_above_the_floor() -> None:
    baseline = make_run([True] * 30 + [False] * 30)
    candidate = make_run([False] * 30 + [True] * 30)
    s = decide(candidate, baseline, POLICY).sensitivity
    assert s is not None
    assert s.discordance == 1.0
    assert s.drop == pytest.approx(2.801585 * (1 / 60) ** 0.5, abs=1e-6)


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


def test_repeats_compare_per_case_means_where_the_vote_sees_nothing() -> None:
    # Six of ten cases slip from 3 of 3 runs to 2 of 3. Every case still passes by
    # majority vote, so McNemar on the vote sees no change; the per-case means fell
    # 20 points and the sign-flip test gives p = 2 / 2^6 = 0.031.
    baseline = _runs(*([True] * 10 for _ in range(3)))
    candidate = _flaky_run(10, set(range(6)))
    policy = GatePolicy(min_pass_rate=0.0, max_drop=0.5, alpha=0.05)
    decision = decide(candidate, baseline, policy)
    assert decision.comparison is not None
    assert decision.comparison.broken == ()
    means = decision.mean_comparison
    assert means is not None
    assert means.delta == pytest.approx(-0.2)
    assert means.lower == tuple(f"c{i:03d}" for i in range(6))
    assert means.p_value == pytest.approx(2 / 64)
    assert not decision.passed
    assert any(
        "mean pass rate fell 20.0 points" in r and "significant at alpha=0.05" in r
        for r in decision.reasons
    )


def test_repeats_sensitivity_uses_the_second_moment_of_differences() -> None:
    baseline = _runs(*([True] * 10 for _ in range(3)))
    candidate = _flaky_run(10, set(range(6)))
    s = decide(candidate, baseline, POLICY).sensitivity
    assert s is not None
    # Six cases differ by 1/3 in pass rate: (6 * (1/3)^2) / 10 = 0.0667, under the floor.
    assert s.runs == 3
    assert s.observed_discordance == pytest.approx(6 / 9 / 10)
    assert s.discordance == 0.10


def test_a_significant_mean_rise_pays_for_a_cost_rise() -> None:
    baseline = _priced(_flaky_run(10, set(range(6))), cost=0.001)
    candidate = _priced(_runs(*([True] * 10 for _ in range(3))), cost=0.01)
    decision = decide(candidate, baseline, POLICY)
    assert decision.passed
    assert any("accepted because the pass rate rose significantly" in w for w in decision.warnings)
