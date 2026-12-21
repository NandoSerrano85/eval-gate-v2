"""Repeated runs: spread, flakiness, majority vote."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import make_result

from evalgate.domain.models import CaseResult
from evalgate.domain.repeats import RepeatError, majority_vote, split_runs, summarize_repeats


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
