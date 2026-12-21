"""Repeated runs: separate a real change from run-to-run noise.

An LLM system can answer the same case differently on two calls. A single run then
mixes the effect of a change with luck. Running every case ``k`` times gives three
things a single run cannot:

- the spread of the pass rate across runs (is a 2-point drop bigger than the noise?),
- per-case *flakiness* (cases that pass in some runs and fail in others), and
- a stable per-case verdict for the paired test, by majority vote across runs.

Results from repeated runs share case ids and differ in ``run_index``.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, replace

from evalgate.domain.models import CaseResult


class RepeatError(ValueError):
    """Repeated runs are inconsistent (a case missing from one run, a duplicate)."""


def split_runs(results: Sequence[CaseResult]) -> dict[int, list[CaseResult]]:
    """Group results by ``run_index`` and check every run covers the same case ids.

    Raises:
        RepeatError: if a run repeats a case id or the runs cover different cases.
    """
    runs: dict[int, list[CaseResult]] = {}
    for result in results:
        runs.setdefault(result.run_index, []).append(result)
    reference: set[str] | None = None
    for index in sorted(runs):
        ids = [r.case_id for r in runs[index]]
        if len(set(ids)) != len(ids):
            raise RepeatError(f"run {index} repeats a case id")
        if reference is None:
            reference = set(ids)
        elif set(ids) != reference:
            raise RepeatError(f"run {index} covers different cases from run {min(runs)}")
    return {index: runs[index] for index in sorted(runs)}


@dataclass(frozen=True, slots=True)
class RepeatSummary:
    """Pass-rate spread across runs and the cases whose verdict changed between runs."""

    runs: int
    cases: int
    pass_rates: tuple[float, ...]
    flaky: tuple[str, ...]

    @property
    def mean(self) -> float:
        """Mean pass rate across runs."""
        return statistics.fmean(self.pass_rates) if self.pass_rates else 0.0

    @property
    def stdev(self) -> float:
        """Sample standard deviation of the pass rate; 0.0 with one run."""
        return statistics.stdev(self.pass_rates) if len(self.pass_rates) > 1 else 0.0

    @property
    def spread(self) -> float:
        """Highest minus lowest pass rate across runs."""
        return max(self.pass_rates) - min(self.pass_rates) if self.pass_rates else 0.0

    @property
    def flaky_share(self) -> float:
        """Share of cases whose verdict was not the same in every run."""
        return len(self.flaky) / self.cases if self.cases else 0.0


def summarize_repeats(results: Sequence[CaseResult]) -> RepeatSummary:
    """Pass rate per run and the list of flaky cases."""
    runs = split_runs(results)
    if not runs:
        return RepeatSummary(runs=0, cases=0, pass_rates=(), flaky=())
    rates = tuple(sum(r.passed for r in run) / len(run) for run in runs.values())
    outcomes: dict[str, set[bool]] = {}
    for run in runs.values():
        for r in run:
            outcomes.setdefault(r.case_id, set()).add(r.passed)
    flaky = tuple(sorted(cid for cid, seen in outcomes.items() if len(seen) > 1))
    first = next(iter(runs.values()))
    return RepeatSummary(runs=len(runs), cases=len(first), pass_rates=rates, flaky=flaky)


def majority_vote(results: Sequence[CaseResult]) -> list[CaseResult]:
    """Collapse repeated runs to one result per case for the paired test.

    A case counts as passing when it passed in *more than half* of the runs; a tie
    (possible with an even number of runs) counts as failing, so noise can never be
    rounded up into a pass. The returned record is the first run's record for that
    case, or, when that run disagrees with the majority, the record of the first run that
    agrees with it.
    With a single run this returns the results unchanged.
    """
    runs = split_runs(results)
    if len(runs) <= 1:
        return [replace(r, run_index=0) for r in results]
    k = len(runs)
    passes: dict[str, int] = {}
    for run in runs.values():
        for r in run:
            passes[r.case_id] = passes.get(r.case_id, 0) + int(r.passed)
    first = next(iter(runs.values()))
    voted: list[CaseResult] = []
    for r in first:
        majority = passes[r.case_id] * 2 > k
        if majority == r.passed:
            voted.append(r)
            continue
        # Use a real record from a run that agrees with the majority, so the predicted
        # fields shown in reports are ones the system actually produced.
        agreeing = next(
            x
            for run in runs.values()
            for x in run
            if x.case_id == r.case_id and x.passed == majority
        )
        voted.append(agreeing)
    return voted
