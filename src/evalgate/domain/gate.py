"""The gate: turn graded results into a pass/fail decision with stated reasons."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.cost import CostSummary, relative_change, summarize_cost
from evalgate.domain.models import CaseResult
from evalgate.domain.repeats import RepeatError, RepeatSummary, majority_vote, summarize_repeats
from evalgate.domain.stats import Proportion, mcnemar_exact, proportion
from evalgate.domain.taxonomy import FailureBreakdown, breakdown, primary_category


class GateError(ValueError):
    """Raised when two runs cannot be compared (different case ids, empty run)."""


@dataclass(frozen=True, slots=True)
class GatePolicy:
    """Thresholds for the gate. Loaded from ``evalgate.toml`` so changes are reviewed."""

    min_pass_rate: float = 0.70
    max_drop: float = 0.05
    alpha: float = 0.05
    # Share of case runs that crashed or timed out. Infrastructure failures block on
    # their own: a system that falls over 10% of the time is not shippable even when
    # the cases it does answer are right.
    max_crash_rate: float = 0.05
    # Share of cases whose verdict differed between repeated runs. Only meaningful
    # with --repeats >= 2; a single run has no flakiness to measure.
    max_flaky_share: float = 0.10
    # Largest allowed relative rise in mean cost per case (0.25 = 25%). A larger rise
    # blocks unless the pass rate also rose with paired significance.
    max_cost_increase: float = 0.25
    # Optional hard ceiling on mean cost per case in US dollars. 0 disables it.
    max_cost_per_case: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_pass_rate <= 1.0:
            raise ValueError(f"min_pass_rate must be in [0, 1], got {self.min_pass_rate}")
        if not 0.0 <= self.max_drop <= 1.0:
            raise ValueError(f"max_drop must be in [0, 1], got {self.max_drop}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        for name in ("max_crash_rate", "max_flaky_share"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.max_cost_increase < 0:
            raise ValueError(f"max_cost_increase must be >= 0, got {self.max_cost_increase}")
        if self.max_cost_per_case < 0:
            raise ValueError(f"max_cost_per_case must be >= 0, got {self.max_cost_per_case}")


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Case-by-case comparison of a candidate run against a baseline run.

    ``broken`` and ``fixed`` are the discordant pairs: the only cases that carry
    information about which run is better. Comparing the two pass rates as if they
    were independent samples throws that pairing away and loses power.
    """

    n: int
    both_pass: int
    both_fail: int
    fixed: tuple[str, ...]
    broken: tuple[str, ...]
    p_value: float

    @property
    def delta(self) -> float:
        """Candidate pass rate minus baseline pass rate."""
        return (len(self.fixed) - len(self.broken)) / self.n if self.n else 0.0


@dataclass(frozen=True, slots=True)
class GateDecision:
    """The gate's verdict. ``reasons`` explain a block; ``warnings`` never block."""

    passed: bool
    candidate: Proportion
    baseline: Proportion | None
    comparison: PairedComparison | None
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    candidate_cost: CostSummary | None = None
    baseline_cost: CostSummary | None = None
    candidate_repeats: RepeatSummary | None = None
    baseline_repeats: RepeatSummary | None = None
    candidate_failures: FailureBreakdown | None = None
    baseline_failures: FailureBreakdown | None = None
    broken_by_category: dict[str, tuple[str, ...]] | None = None


def format_p(p_value: float) -> str:
    """Render a p-value without claiming it is exactly zero."""
    return "p<0.001" if p_value < 0.001 else f"p={p_value:.3f}"


def pass_rate(results: Sequence[CaseResult]) -> Proportion:
    """Share of cases that pass every code grader, with its Wilson interval."""
    return proportion(sum(r.passed for r in results), len(results))


def compare_paired(
    baseline: Sequence[CaseResult], candidate: Sequence[CaseResult]
) -> PairedComparison:
    """Pair two runs by case id and count where they disagree.

    Raises:
        GateError: if the runs do not cover exactly the same case ids, or a run
            repeats an id. A paired test on mismatched sets would be meaningless.
    """
    base_by_id = {r.case_id: r for r in baseline}
    cand_by_id = {r.case_id: r for r in candidate}
    if len(base_by_id) != len(baseline) or len(cand_by_id) != len(candidate):
        raise GateError("a run contains duplicate case ids")
    if base_by_id.keys() != cand_by_id.keys():
        only_base = sorted(base_by_id.keys() - cand_by_id.keys())
        only_cand = sorted(cand_by_id.keys() - base_by_id.keys())
        raise GateError(
            "runs cover different cases; "
            f"only in baseline: {only_base[:5]}, only in candidate: {only_cand[:5]}"
        )
    fixed: list[str] = []
    broken: list[str] = []
    both_pass = both_fail = 0
    for case_id in sorted(base_by_id):
        before, after = base_by_id[case_id].passed, cand_by_id[case_id].passed
        if before and after:
            both_pass += 1
        elif not before and not after:
            both_fail += 1
        elif after:
            fixed.append(case_id)
        else:
            broken.append(case_id)
    return PairedComparison(
        n=len(base_by_id),
        both_pass=both_pass,
        both_fail=both_fail,
        fixed=tuple(fixed),
        broken=tuple(broken),
        p_value=mcnemar_exact(len(broken), len(fixed)),
    )


def _crash_share(results: Sequence[CaseResult]) -> Proportion:
    return proportion(sum(r.crashed for r in results), len(results))


def decide(
    candidate: Sequence[CaseResult],
    baseline: Sequence[CaseResult] | None,
    policy: GatePolicy,
) -> GateDecision:
    """Apply the policy.

    Either run may hold several repeats of the same cases (``run_index`` 0..k-1). The
    floor and the paired test use one verdict per case, by majority vote across the
    repeats; crashes and cost are counted over every repeat.

    The gate blocks when any of these holds:

    1. the candidate pass rate is below ``min_pass_rate`` (absolute floor);
    2. the candidate dropped more than ``max_drop`` below the baseline;
    3. the candidate dropped by any amount and the paired exact McNemar test gives
       ``p < alpha``;
    4. more than ``max_crash_rate`` of the candidate's case runs crashed or timed out;
    5. with repeats, more than ``max_flaky_share`` of cases changed verdict between runs;
    6. mean cost per case rose more than ``max_cost_increase`` over the baseline and the
       pass rate did not rise with paired significance to pay for it;
    7. mean cost per case is above ``max_cost_per_case`` (when that is set).

    A drop that trips neither 2 nor 3 is reported as a warning: on a small golden set
    it cannot be told apart from noise, and the report says so instead of hiding it.

    Raises:
        GateError: if the candidate run is empty or the runs cannot be paired.
    """
    if not candidate:
        raise GateError("candidate run is empty")
    try:
        cand_repeats = summarize_repeats(candidate)
        cand_voted = majority_vote(candidate)
        base_repeats = summarize_repeats(baseline) if baseline else None
        base_voted = majority_vote(baseline) if baseline else None
    except RepeatError as exc:
        raise GateError(str(exc)) from exc

    cand = pass_rate(cand_voted)
    cand_cost = summarize_cost(candidate)
    base_cost = summarize_cost(baseline) if baseline else None
    reasons: list[str] = []
    warnings: list[str] = []

    if cand.rate < policy.min_pass_rate:
        reasons.append(
            f"pass rate {cand.rate:.1%} (n={cand.n}) is below the floor {policy.min_pass_rate:.1%}"
        )

    crashes = _crash_share(candidate)
    if crashes.successes:
        described = (
            f"{crashes.successes} of {crashes.n} case runs crashed or timed out "
            f"({crashes.rate:.1%}); each counts as a failed case"
        )
        if crashes.rate > policy.max_crash_rate:
            reasons.append(f"{described}, above the allowed {policy.max_crash_rate:.1%}")
        else:
            warnings.append(described)

    if cand_repeats.runs > 1:
        if cand_repeats.flaky_share > policy.max_flaky_share:
            reasons.append(
                f"{len(cand_repeats.flaky)} of {cand_repeats.cases} cases "
                f"({cand_repeats.flaky_share:.1%}) changed verdict across "
                f"{cand_repeats.runs} runs, above the allowed {policy.max_flaky_share:.1%}"
            )
        elif cand_repeats.flaky:
            warnings.append(
                f"{len(cand_repeats.flaky)} flaky cases across {cand_repeats.runs} runs "
                f"(pass rate spread {cand_repeats.spread * 100:.1f} points)"
            )

    if policy.max_cost_per_case and cand_cost.cost_per_case > policy.max_cost_per_case:
        reasons.append(
            f"mean cost per case ${cand_cost.cost_per_case:.5f} is above the ceiling "
            f"${policy.max_cost_per_case:.5f}"
        )

    base: Proportion | None = None
    comparison: PairedComparison | None = None
    broken_by_category: dict[str, tuple[str, ...]] | None = None
    if base_voted is None:
        warnings.append("no baseline run: only the absolute checks were applied")
    else:
        base = pass_rate(base_voted)
        comparison = compare_paired(base_voted, cand_voted)
        drop = -comparison.delta
        if drop > 0:
            described = (
                f"pass rate fell {drop * 100:.1f} points ({base.rate:.1%} to {cand.rate:.1%}, "
                f"n={cand.n}; {len(comparison.broken)} broken, {len(comparison.fixed)} fixed; "
                f"exact McNemar {format_p(comparison.p_value)})"
            )
            if drop > policy.max_drop:
                reasons.append(
                    f"{described}, more than the allowed {policy.max_drop * 100:.1f} points"
                )
            elif comparison.p_value < policy.alpha:
                reasons.append(f"{described}, significant at alpha={policy.alpha}")
            else:
                warnings.append(f"{described}: within the allowed drop and not significant")

        improved = comparison.delta > 0 and comparison.p_value < policy.alpha
        assert base_cost is not None
        change = relative_change(base_cost.cost_per_case, cand_cost.cost_per_case)
        if change is None and cand_cost.cost_per_case > 0:
            warnings.append(
                f"the baseline cost nothing and the candidate costs "
                f"${cand_cost.cost_per_case:.5f} per case; set max_cost_per_case to cap it"
            )
        elif change is not None and change > policy.max_cost_increase:
            described = (
                f"mean cost per case rose {change:.0%} "
                f"(${base_cost.cost_per_case:.5f} to ${cand_cost.cost_per_case:.5f})"
            )
            if improved:
                warnings.append(
                    f"{described}, above the allowed {policy.max_cost_increase:.0%}; accepted "
                    f"because the pass rate rose significantly "
                    f"({format_p(comparison.p_value)})"
                )
            else:
                reasons.append(
                    f"{described}, more than the allowed {policy.max_cost_increase:.0%}, "
                    f"without a significant rise in pass rate"
                )

        cand_by_id = {r.case_id: r for r in cand_voted}
        grouped: dict[str, list[str]] = {}
        for case_id in comparison.broken:
            category = primary_category(cand_by_id[case_id]) or "unknown"
            grouped.setdefault(category, []).append(case_id)
        broken_by_category = {k: tuple(v) for k, v in sorted(grouped.items())}

    return GateDecision(
        passed=not reasons,
        candidate=cand,
        baseline=base,
        comparison=comparison,
        reasons=tuple(reasons),
        warnings=tuple(warnings),
        candidate_cost=cand_cost,
        baseline_cost=base_cost,
        candidate_repeats=cand_repeats,
        baseline_repeats=base_repeats,
        candidate_failures=breakdown(cand_voted),
        baseline_failures=breakdown(base_voted) if base_voted is not None else None,
        broken_by_category=broken_by_category,
    )
