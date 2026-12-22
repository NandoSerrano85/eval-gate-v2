"""Repeated runs: spread, flakiness, majority vote."""

from __future__ import annotations

import itertools
from dataclasses import replace

import pytest
from conftest import make_result
from hypothesis import given
from hypothesis import strategies as st

from evalgate.domain.models import CaseResult
from evalgate.domain.repeats import (
    RepeatError,
    RepeatSummary,
    majority_vote,
    split_runs,
    summarize_repeats,
)


def _runs(table: dict[str, list[bool]]) -> list[CaseResult]:
    """{case_id: [pass in run 0, pass in run 1, ...]} -> flat results."""
    k = len(next(iter(table.values())))
    return [
        replace(make_result(cid, intent_ok=outcomes[i]), run_index=i)
        for i in range(k)
        for cid, outcomes in table.items()
    ]


def test_summary_of_three_runs() -> None:
    results = _runs({"a": [True, True, True], "b": [True, False, True], "c": [False, False, False]})
    s = summarize_repeats(results)
    assert (s.runs, s.cases, s.flaky) == (3, 3, ("b",))
    assert s.pass_rates == pytest.approx((2 / 3, 1 / 3, 2 / 3))
    assert s.mean == pytest.approx(5 / 9)
    assert s.spread == pytest.approx(1 / 3)
    assert s.stdev > 0
    assert s.flaky_share == pytest.approx(1 / 3)


def test_single_run_has_no_spread() -> None:
    s = summarize_repeats([make_result("a")])
    assert (s.runs, s.stdev, s.spread, s.flaky) == (1, 0.0, 0.0, ())


def test_empty_summary() -> None:
    s = summarize_repeats([])
    assert (s.runs, s.mean, s.spread, s.flaky_share) == (0, 0.0, 0.0, 0.0)


def test_majority_vote() -> None:
    results = _runs({"a": [False, True, True], "b": [True, False, False], "c": [True, True, True]})
    voted = {r.case_id: r for r in majority_vote(results)}
    assert voted["a"].passed
    assert not voted["b"].passed
    assert voted["c"].passed
    # The record comes from a real run that agrees with the majority.
    assert voted["a"].run_index == 1
    assert voted["b"].run_index == 1


def test_a_tie_counts_as_a_failure() -> None:
    voted = majority_vote(_runs({"a": [True, False]}))
    assert not voted[0].passed


def test_single_run_passes_through() -> None:
    results = [make_result("a"), make_result("b", intent_ok=False)]
    assert majority_vote(results) == results


def test_runs_must_cover_the_same_cases() -> None:
    results = [make_result("a"), replace(make_result("b"), run_index=1)]
    with pytest.raises(RepeatError, match="different cases"):
        split_runs(results)


def test_a_run_may_not_repeat_a_case() -> None:
    with pytest.raises(RepeatError, match="repeats a case id"):
        split_runs([make_result("a"), make_result("a")])


def test_pass_hat_matches_the_unbiased_estimator() -> None:
    s = summarize_repeats(
        _runs({"a": [True, True, True, True, False], "b": [True] * 5, "c": [False] * 5})
    )
    assert s.passes_per_case == (4, 5, 0)
    # Case a: C(4, 3) / C(5, 3) = 0.4, not the plug-in 0.8^3 = 0.512.
    assert s.pass_hat(3) == pytest.approx((0.4 + 1.0 + 0.0) / 3)
    assert s.pass_hat(1) == pytest.approx(s.mean)
    assert s.pass_hat(5) == pytest.approx(1 / 3)  # share of cases that passed every run


def test_pass_hat_rejects_k_out_of_range() -> None:
    s = summarize_repeats(_runs({"a": [True, False]}))
    for k in (0, 3):
        with pytest.raises(ValueError, match="between 1 and 2"):
            s.pass_hat(k)


@given(st.lists(st.lists(st.booleans(), min_size=4, max_size=4), min_size=1, max_size=8))
def test_pass_hat_equals_the_all_pass_share_over_every_subset_of_runs(
    table: list[list[bool]],
) -> None:
    # pass^k is the chance k runs drawn without replacement all pass: averaging the
    # all-pass indicator over every k-subset of the 4 runs must give the same number.
    s = summarize_repeats(_runs({f"c{i}": row for i, row in enumerate(table)}))
    for k in range(1, 5):
        subsets = list(itertools.combinations(range(4), k))
        brute = sum(all(row[j] for j in subset) for row in table for subset in subsets) / (
            len(table) * len(subsets)
        )
        assert s.pass_hat(k) == pytest.approx(brute)
        if k > 1:
            assert s.pass_hat(k) <= s.pass_hat(k - 1) + 1e-12


def test_pass_hat_of_a_summary_with_no_cases_is_zero() -> None:
    s = RepeatSummary(runs=2, cases=0, pass_rates=(), flaky=())
    assert s.pass_hat(1) == 0.0
