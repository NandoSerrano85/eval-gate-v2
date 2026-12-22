"""The gate: turn graded results into a pass/fail decision with stated reasons."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.cost import CostSummary, relative_change, summarize_cost
from evalgate.domain.models import CaseResult
from evalgate.domain.repeats import RepeatError, RepeatSummary, majority_vote, summarize_repeats
from evalgate.domain.stats import (
    Proportion,
    mcnemar_exact,
    min_detectable_drop,
    proportion,
    sign_flip_test,
)
from evalgate.domain.taxonomy import FailureBreakdown, breakdown, primary_category


class GateError(ValueError):
    """Raised when two runs cannot be compared (different cases or repeat counts, empty run)."""


# Floor on the share of discordant cases used for the sensitivity figure. Two runs of a
# deterministic system can agree on every case, which would make any drop look
# "detectable"; the floor keeps the figure a statement about a realistic change.
DISCORDANCE_FLOOR = 0.10
SENSITIVITY_POWER = 0.80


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
    # Share of cases whose verdict differed between repeated runs, above which the
    # report adds a note. It never blocks on its own: for an unchanged system the share
    # grows with the number of runs (a case passing with probability p looks flaky with
    # probability 1 - p^k - (1 - p)^k), so a fixed limit would block more as k rises.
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
class FlakyComparison:
    """Case-by-case comparison of flakiness between two runs with the same repeat count.

    A case is flaky in a run set when its verdict was not the same in every repeat.
    ``newly_flaky`` were stable in the baseline and flaky in the candidate;
    ``newly_stable`` the reverse. Comparing the two runs case by case at the same k is
    what makes the rule independent of k: both sides get the same chances to flip.
    """

    cases: int
    runs: int
    newly_flaky: tuple[str, ...]
    newly_stable: tuple[str, ...]
    p_value: float

    @property
    def rise(self) -> float:
        """Candidate flaky share minus baseline flaky share."""
        return (len(self.newly_flaky) - len(self.newly_stable)) / self.cases if self.cases else 0.0


def compare_flaky(baseline: RepeatSummary, candidate: RepeatSummary) -> FlakyComparison:
    """Pair two repeat summaries by case and count where flakiness changed."""
    base, cand = set(baseline.flaky), set(candidate.flaky)
    newly_flaky = tuple(sorted(cand - base))
    newly_stable = tuple(sorted(base - cand))
    return FlakyComparison(
        cases=candidate.cases,
        runs=candidate.runs,
        newly_flaky=newly_flaky,
        newly_stable=newly_stable,
        p_value=mcnemar_exact(len(newly_flaky), len(newly_stable)),
    )


@dataclass(frozen=True, slots=True)
class MeanComparison:
    """Per-case mean pass rates over ``runs`` repeats of each arm, compared case by case.

    Used instead of the majority vote for the regression rules when both runs have
    repeats: averaging the runs of a case keeps information the vote throws away, and
    the paired test on per-case differences is what Miller (2024) recommends.
    ``lower`` and ``higher`` list the cases that passed fewer or more runs in the
    candidate. ``p_value`` is the exact paired sign-flip test on the per-case
    differences in pass count.
    """

    n: int
    runs: int
    baseline_rate: float
    candidate_rate: float
    lower: tuple[str, ...]
    higher: tuple[str, ...]
    p_value: float
    # Mean squared per-case difference in pass rate. With one run per arm this is the
    # share of discordant cases; it sets the spread of the test statistic.
    second_moment: float

    @property
    def delta(self) -> float:
        """Candidate mean pass rate minus baseline mean pass rate."""
        return self.candidate_rate - self.baseline_rate


def _pass_counts(results: Sequence[CaseResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in results:
        counts[r.case_id] = counts.get(r.case_id, 0) + int(r.passed)
    return counts


def compare_means(
    baseline: Sequence[CaseResult], candidate: Sequence[CaseResult], runs: int
) -> MeanComparison:
    """Compare per-case pass counts of two runs with ``runs`` repeats each.

    The caller has already checked that both cover the same cases the same number of
    times.
    """
    base, cand = _pass_counts(baseline), _pass_counts(candidate)
    ids = sorted(base)
    differences = [cand[i] - base[i] for i in ids]
    n = len(ids)
    return MeanComparison(
        n=n,
        runs=runs,
        baseline_rate=sum(base.values()) / (n * runs),
        candidate_rate=sum(cand.values()) / (n * runs),
        lower=tuple(i for i, d in zip(ids, differences, strict=True) if d < 0),
        higher=tuple(i for i, d in zip(ids, differences, strict=True) if d > 0),
        p_value=sign_flip_test(differences),
        second_moment=sum(d * d for d in differences) / (n * runs * runs),
    )


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """How large a real drop would have to be for the paired test to catch it.

    ``drop`` is the approximate smallest drop detected with probability ``power`` at
    ``alpha``, given ``n`` cases and a per-case disagreement ``discordance`` between the
    runs: the mean squared per-case difference in pass rate, which with one run per
    case is the share of cases that differ. The observed value is raised to
    ``DISCORDANCE_FLOOR`` if lower.
    """

    n: int
    observed_discordance: float
    discordance: float
    alpha: float
    power: float
    drop: float
    runs: int = 1


def sensitivity(n: int, observed: float, alpha: float, runs: int = 1) -> Sensitivity:
    """The detectable-drop figure for a paired comparison of ``n`` cases."""
    used = max(observed, DISCORDANCE_FLOOR)
    return Sensitivity(
        n=n,
        observed_discordance=observed,
        discordance=used,
        alpha=alpha,
        power=SENSITIVITY_POWER,
        drop=min_detectable_drop(n, used, alpha, SENSITIVITY_POWER),
        runs=runs,
    )


@dataclass(frozen=True, slots=True)
class GateDecision:
    """The gate's verdict. ``reasons`` explain a block; ``warnings`` never block.

    ``invalid`` explains why the run cannot decide anything at all: too many case runs
    where the provider failed. Such a run is neither passed nor blocked; the CLI exits 2.
    """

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
    flaky_comparison: FlakyComparison | None = None
    sensitivity: Sensitivity | None = None
    mean_comparison: MeanComparison | None = None
    invalid: tuple[str, ...] = ()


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


def _infra_check(name: str, results: Sequence[CaseResult], limit: float) -> str | None:
    share = proportion(sum(r.infra for r in results), len(results))
    if share.successes and share.rate > limit:
        return (
            f"the provider failed on {share.successes} of {share.n} {name} case runs "
            f"({share.rate:.1%}; rate limits, dropped connections, server errors or replies "
            f"cut off at max_tokens), above the {limit:.1%} the crash limit allows"
        )
    return None


def decide(
    candidate: Sequence[CaseResult],
    baseline: Sequence[CaseResult] | None,
    policy: GatePolicy,
) -> GateDecision:
    """Apply the policy.

    Either run may hold several repeats of the same cases (``run_index`` 0..k-1), the
    same number in both. The floor uses one verdict per case, by majority vote across the
    repeats. With one run, the regression rules compare those verdicts with the exact
    McNemar test; with repeats, they compare per-case mean pass rates with the exact
    paired sign-flip test, which keeps what the vote throws away. Crashes and cost are
    counted over every repeat.

    The gate blocks when any of these holds:

    1. the candidate pass rate is below ``min_pass_rate`` (absolute floor);
    2. the candidate dropped more than ``max_drop`` below the baseline;
    3. the candidate dropped by any amount and the paired test gives ``p < alpha``;
    4. more than ``max_crash_rate`` of the candidate's case runs crashed or timed out;
       when the provider's own failures (``infra:``) alone exceed that share in either
       run, the run is instead marked invalid: an outage is not a regression;
    5. with repeats, more cases became flaky than became stable compared with a baseline
       run the same number of times, with paired exact McNemar ``p < alpha``;
    6. mean cost per case rose more than ``max_cost_increase`` over the baseline and the
       pass rate did not rise with paired significance to pay for it;
    7. mean cost per case is above ``max_cost_per_case`` (when that is set).

    A drop that trips neither 2 nor 3 is reported as a warning: on a small golden set
    it cannot be told apart from noise, and the report says so instead of hiding it.
    A flaky share above ``max_flaky_share`` is a warning too, never a block, because it
    grows with the number of runs for an unchanged system. Rule 5 has no fixed-size
    limit beside the test, unlike rule 2: flakiness exists only in a stochastic system,
    so its observed change is always partly noise. In simulation at 60 cases, a limit of
    5 or 10 points falsely blocked an unchanged noisy system 15-27% and 3-12% of the time;
    the paired test alone, 1-2%.

    Raises:
        GateError: if the candidate run is empty, the runs cannot be paired, or the two
            runs have different numbers of repeats (a majority of 5 and a single draw
            are not the same measurement).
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
    if base_repeats is not None and base_repeats.runs != cand_repeats.runs:
        raise GateError(
            f"the baseline has {base_repeats.runs} run(s) per case and the candidate "
            f"{cand_repeats.runs}; run both with the same --repeats so they are comparable"
        )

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

    flaky: FlakyComparison | None = None
    if cand_repeats.runs > 1:
        described = (
            f"{len(cand_repeats.flaky)} of {cand_repeats.cases} cases "
            f"({cand_repeats.flaky_share:.1%}) changed verdict across {cand_repeats.runs} runs"
        )
        if base_repeats is not None:
            flaky = compare_flaky(base_repeats, cand_repeats)
            rise_text = (
                f"the flaky share rose {flaky.rise * 100:.1f} points over the baseline "
                f"at the same {flaky.runs} runs ({len(flaky.newly_flaky)} newly flaky, "
                f"{len(flaky.newly_stable)} newly stable; exact McNemar "
                f"{format_p(flaky.p_value)})"
            )
            if flaky.rise > 0 and flaky.p_value < policy.alpha:
                reasons.append(f"{rise_text}, significant at alpha={policy.alpha}")
            elif flaky.rise > 0:
                warnings.append(f"{rise_text}: not significant")
        if cand_repeats.flaky_share > policy.max_flaky_share:
            warnings.append(
                f"{described}, above the reference {policy.max_flaky_share:.1%}; this share "
                "grows with the number of runs, so it blocks only as a rise over a baseline "
                "run the same number of times"
            )
        elif cand_repeats.flaky and base_repeats is None:
            warnings.append(
                f"{described} (pass rate spread {cand_repeats.spread * 100:.1f} points)"
            )

    if policy.max_cost_per_case and cand_cost.cost_per_case > policy.max_cost_per_case:
        reasons.append(
            f"mean cost per case ${cand_cost.cost_per_case:.5f} is above the ceiling "
            f"${policy.max_cost_per_case:.5f}"
        )

    base: Proportion | None = None
    comparison: PairedComparison | None = None
    sens: Sensitivity | None = None
    means: MeanComparison | None = None
    broken_by_category: dict[str, tuple[str, ...]] | None = None
    if base_voted is None:
        warnings.append("no baseline run: only the absolute checks were applied")
    else:
        base = pass_rate(base_voted)
        comparison = compare_paired(base_voted, cand_voted)
        if cand_repeats.runs > 1:
            assert baseline is not None
            means = compare_means(baseline, candidate, cand_repeats.runs)
            delta, p_value = means.delta, means.p_value
            sens = sensitivity(means.n, means.second_moment, policy.alpha, means.runs)
        else:
            delta, p_value = comparison.delta, comparison.p_value
            discordant = len(comparison.broken) + len(comparison.fixed)
            sens = sensitivity(comparison.n, discordant / comparison.n, policy.alpha)
        drop = -delta
        if drop > 0:
            if means is not None:
                described = (
                    f"mean pass rate fell {drop * 100:.1f} points ({means.baseline_rate:.1%} "
                    f"to {means.candidate_rate:.1%} over {means.runs} runs, n={means.n}; "
                    f"{len(means.lower)} cases passed fewer runs, {len(means.higher)} more; "
                    f"exact paired sign-flip test {format_p(means.p_value)})"
                )
            else:
                described = (
                    f"pass rate fell {drop * 100:.1f} points ({base.rate:.1%} to "
                    f"{cand.rate:.1%}, n={cand.n}; {len(comparison.broken)} broken, "
                    f"{len(comparison.fixed)} fixed; exact McNemar {format_p(p_value)})"
                )
            if drop > policy.max_drop:
                reasons.append(
                    f"{described}, more than the allowed {policy.max_drop * 100:.1f} points"
                )
            elif p_value < policy.alpha:
                reasons.append(f"{described}, significant at alpha={policy.alpha}")
            else:
                warnings.append(f"{described}: within the allowed drop and not significant")

        improved = delta > 0 and p_value < policy.alpha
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
                    f"because the pass rate rose significantly ({format_p(p_value)})"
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

    invalid = tuple(
        reason
        for reason in (
            _infra_check("candidate", candidate, policy.max_crash_rate),
            _infra_check("baseline", baseline, policy.max_crash_rate) if baseline else None,
        )
        if reason is not None
    )
    return GateDecision(
        invalid=invalid,
        passed=not reasons and not invalid,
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
        flaky_comparison=flaky,
        sensitivity=sens,
        mean_comparison=means,
    )
