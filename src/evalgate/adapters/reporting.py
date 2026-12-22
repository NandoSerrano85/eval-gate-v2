"""Markdown reports. Every rate is printed with its sample size and interval."""

from __future__ import annotations

from collections.abc import Sequence

from evalgate.app import CalibrationReport, VerifyReport
from evalgate.domain.bias import ProbeResult, SelfPreferenceCheck
from evalgate.domain.calibration import MIN_LABELS_PER_CLASS, JudgeRates
from evalgate.domain.cost import CostSummary, summarize_cost
from evalgate.domain.gate import GateDecision, Sensitivity, format_p, pass_rate
from evalgate.domain.golden_diff import GoldenDiff
from evalgate.domain.hybrid import HybridReport
from evalgate.domain.models import INTENTS, CaseResult
from evalgate.domain.repeats import RepeatSummary, majority_vote, summarize_repeats
from evalgate.domain.stats import Proportion, proportion
from evalgate.domain.taxonomy import DESCRIPTIONS, FailureBreakdown, breakdown, primary_category

GATE_MARKER = "<!-- evalgate-report -->"


def _rate(p: Proportion) -> str:
    return f"{p.rate:.1%}"


def _interval(p: Proportion) -> str:
    return f"{p.low:.1%} to {p.high:.1%}"


def _row(label: str, p: Proportion) -> str:
    return f"| {label} | {p.successes} | {p.n} | {_rate(p)} | {_interval(p)} |"


def grader_rates(results: Sequence[CaseResult]) -> dict[str, Proportion]:
    """Pass rate per grader plus the all-graders rate, keyed by a display label."""
    n = len(results)
    return {
        "Intent match": proportion(sum(r.intent_ok for r in results), n),
        "Order number match": proportion(sum(r.order_number_ok for r in results), n),
        "All graders (case passes)": pass_rate(results),
    }


def intent_rates(results: Sequence[CaseResult]) -> dict[str, Proportion]:
    """All-graders pass rate per expected intent, in label-set order."""
    rates: dict[str, Proportion] = {}
    for intent in INTENTS:
        subset = [r for r in results if r.expected_intent == intent]
        if subset:
            rates[intent] = pass_rate(subset)
    return rates


def failure_table(failures: FailureBreakdown) -> list[str]:
    """Failures by primary category: count, share of failures, and example case ids."""
    if not failures.total_failures:
        return ["No failing cases."]
    lines = [
        f"Failures by category ({failures.total_failures} failing of "
        f"{failures.total_cases} cases; each failure counted once, under its primary category):",
        "",
        "| Category | What it means | Failures | Share of failures | Examples |",
        "|---|---|---:|---:|---|",
    ]
    for category, count in failures.by_category.items():
        lines.append(
            f"| `{category}` | {DESCRIPTIONS[category]} | {count} | "
            f"{failures.share(category):.0%} | {', '.join(failures.examples[category])} |"
        )
    return lines


def cost_lines(cost: CostSummary) -> list[str]:
    """One paragraph on spend; says so plainly when no model was called."""
    if not cost.has_model_calls:
        return ["Cost: no model calls were made (offline system), so cost is $0."]
    return [
        f"Cost: {cost.calls} model calls, {cost.input_tokens:,} input and "
        f"{cost.output_tokens:,} output tokens, ${cost.cost_usd:.4f} in total "
        f"(${cost.cost_per_case:.5f} and {cost.tokens_per_case:,.0f} tokens per case run). "
        f"Latency: mean {cost.mean_latency_ms:,.0f} ms, p95 {cost.p95_latency_ms:,.0f} ms.",
    ]


def repeat_lines(repeats: RepeatSummary) -> list[str]:
    """Spread across repeated runs and the flaky cases; empty for a single run."""
    if repeats.runs <= 1:
        return []
    rates = ", ".join(f"{r:.1%}" for r in repeats.pass_rates)
    lines = [
        f"Repeats: {repeats.runs} runs of {repeats.cases} cases. Pass rate per run: {rates} "
        f"(mean {repeats.mean:.1%}, standard deviation {repeats.stdev * 100:.1f} points, "
        f"spread {repeats.spread * 100:.1f} points). Flaky cases (verdict changed between "
        f"runs): {len(repeats.flaky)} ({repeats.flaky_share:.1%}).",
    ]
    lines += ["", pass_hat_line(repeats)]
    if repeats.flaky:
        lines += ["", "Flaky: " + ", ".join(repeats.flaky)]
    lines += [
        "",
        "The tables above use one verdict per case: pass if it passed in more than half "
        "of the runs.",
    ]
    return lines


def pass_hat_line(repeats: RepeatSummary) -> str:
    """pass^1 .. pass^k: how consistently cases pass, not just how often."""
    values = ", ".join(f"pass^{k} {repeats.pass_hat(k):.1%}" for k in range(1, repeats.runs + 1))
    return (
        f"Consistency (pass^k, the estimated chance a case passes k runs in a row): {values}. "
        f"pass^1 is the mean pass rate; pass^{repeats.runs} is the share of cases that "
        "passed every run."
    )


def sensitivity_line(s: Sensitivity) -> str:
    """How large a real drop the paired test would catch most of the time."""
    if s.runs > 1:
        observed = (
            f"{s.observed_discordance:.1%} here; {s.discordance:.0%} is the planning floor"
            if s.observed_discordance < s.discordance
            else "observed here"
        )
        share = (
            f" run {s.runs} times each and a per-case disagreement of {s.discordance:.1%} "
            f"between the runs (mean squared difference in per-case pass rate; {observed})"
        )
    elif s.observed_discordance < s.discordance:
        share = (
            f", assuming {s.discordance:.0%} of them differ between the runs "
            f"({s.observed_discordance:.1%} did here; {s.discordance:.0%} is the planning floor)"
        )
    else:
        share = f", {s.discordance:.1%} of them differing between the runs"
    return (
        f"Sensitivity: with {s.n} cases{share}, the paired test catches a real drop of "
        f"about {s.drop * 100:.1f} points or more {s.power:.0%} of the time at "
        f"alpha={s.alpha:g} (normal approximation). A smaller real drop can pass as noise."
    )


def run_summary(system_name: str, results: Sequence[CaseResult]) -> str:
    """Summary of one run: per-grader and per-intent rates, failures by category, the
    failing cases, cost, and (with repeats) the spread across runs."""
    repeats = summarize_repeats(results)
    voted = majority_vote(results)
    crashed = sum(r.crashed for r in results)
    lines = [
        f"System: `{system_name}`. Cases: {len(voted)}."
        + (f" Runs: {repeats.runs}." if repeats.runs > 1 else "")
        + " Intervals are 95% Wilson intervals.",
        "",
        "| Grader | Passed | n | Rate | 95% interval |",
        "|---|---:|---:|---:|---|",
        *(_row(label, p) for label, p in grader_rates(voted).items()),
        "",
        "| Expected intent | Passed | n | Rate | 95% interval |",
        "|---|---:|---:|---:|---|",
        *(_row(f"`{intent}`", p) for intent, p in intent_rates(voted).items()),
        "",
        *failure_table(breakdown(voted)),
    ]
    failures = [r for r in voted if not r.passed]
    if failures:
        lines += [
            "",
            f"Failing cases ({len(failures)}):",
            "",
            "| Case | Category | Expected intent | Predicted intent "
            "| Expected order | Predicted order |",
            "|---|---|---|---|---|---|",
        ]
        for r in failures:
            lines.append(
                f"| {r.case_id} | `{primary_category(r)}` | `{r.expected_intent}` "
                f"| `{r.predicted_intent}` "
                f"| {r.expected_order_number or 'none'} | {r.predicted_order_number or 'none'} |"
            )
    if crashed:
        lines += [
            "",
            f"Crashes and timeouts: {crashed} of {len(results)} case runs. Each one is "
            "scored as a failed case, never skipped.",
        ]
    lines += ["", *cost_lines(summarize_cost(results))]
    extra = repeat_lines(repeats)
    if extra:
        lines += ["", *extra]
    return "\n".join(lines) + "\n"


def gate_report(decision: GateDecision) -> str:
    """The pull-request comment: verdict first, then the numbers behind it."""
    verdict = "PASSED" if decision.passed else "BLOCKED"
    lines = [GATE_MARKER, f"## Eval gate: {verdict}", ""]
    lines += [f"- Blocked because {reason}." for reason in decision.reasons]
    lines += [f"- Note: {warning}." for warning in decision.warnings]
    if decision.reasons or decision.warnings:
        lines.append("")
    lines += ["| Run | Passed | n | Rate | 95% interval |", "|---|---:|---:|---:|---|"]
    if decision.baseline is not None:
        lines.append(_row("Baseline (base branch)", decision.baseline))
    lines.append(_row("Candidate (this change)", decision.candidate))
    comparison = decision.comparison
    if comparison is not None:
        lines += [
            "",
            f"Paired comparison on the same {comparison.n} cases: "
            f"{len(comparison.broken)} broken, {len(comparison.fixed)} fixed, "
            f"{comparison.both_pass} pass in both, {comparison.both_fail} fail in both. "
            f"Change in pass rate: {comparison.delta * 100:+.1f} points. "
            f"Exact McNemar {format_p(comparison.p_value)}.",
        ]
        means = decision.mean_comparison
        if means is not None:
            lines += [
                "",
                f"Per-case mean pass rates over {means.runs} runs: baseline "
                f"{means.baseline_rate:.1%}, candidate {means.candidate_rate:.1%} "
                f"({means.delta * 100:+.1f} points). {len(means.lower)} cases passed fewer runs, "
                f"{len(means.higher)} passed more. Exact paired sign-flip test "
                f"{format_p(means.p_value)}. The regression rules use these means; the "
                "verdicts above are one per case by majority vote.",
            ]
            if means.lower:
                lines += ["", "Passed fewer runs: " + ", ".join(means.lower)]
        if decision.sensitivity is not None:
            lines += ["", sensitivity_line(decision.sensitivity)]
        if comparison.broken:
            lines += ["", "Newly failing: " + ", ".join(comparison.broken)]
        if comparison.fixed:
            lines += ["", "Newly passing: " + ", ".join(comparison.fixed)]
    if decision.broken_by_category:
        lines += [
            "",
            "Newly failing, by category:",
            "",
            "| Category | Cases |",
            "|---|---|",
            *(
                f"| `{category}` | {len(ids)}: {', '.join(ids)} |"
                for category, ids in decision.broken_by_category.items()
            ),
        ]
    lines += _gate_cost_lines(decision)
    for label, repeats in (
        ("Baseline", decision.baseline_repeats),
        ("Candidate", decision.candidate_repeats),
    ):
        if repeats is not None and repeats.runs > 1:
            lines += [
                "",
                f"{label} repeats: {repeats.runs} runs, pass rate mean {repeats.mean:.1%} "
                f"(spread {repeats.spread * 100:.1f} points), {len(repeats.flaky)} flaky cases, "
                f"passed every run (pass^{repeats.runs}) {repeats.pass_hat(repeats.runs):.1%}.",
            ]
    flaky = decision.flaky_comparison
    if flaky is not None:
        lines += [
            "",
            f"Flakiness compared case by case at the same {flaky.runs} runs: "
            f"{len(flaky.newly_flaky)} newly flaky, {len(flaky.newly_stable)} newly stable. "
            f"Change in flaky share: {flaky.rise * 100:+.1f} points. "
            f"Exact McNemar {format_p(flaky.p_value)}.",
        ]
        if flaky.newly_flaky:
            lines += ["", "Newly flaky: " + ", ".join(flaky.newly_flaky)]
    return "\n".join(lines) + "\n"


def _gate_cost_lines(decision: GateDecision) -> list[str]:
    cand, base = decision.candidate_cost, decision.baseline_cost
    if cand is None or not (cand.has_model_calls or (base and base.has_model_calls)):
        return []
    lines = [
        "",
        "| Run | Model | Calls | Tokens per case | Cost per case | Total cost | p95 latency |",
    ]
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for label, cost in (("Baseline", base), ("Candidate", cand)):
        if cost is not None:
            models = ", ".join(f"`{m}`" for m in cost.models) or "none"
            lines.append(
                f"| {label} | {models} | {cost.calls} | {cost.tokens_per_case:,.0f} "
                f"| ${cost.cost_per_case:.5f} | ${cost.cost_usd:.4f} "
                f"| {cost.p95_latency_ms:,.0f} ms |"
            )
    return lines


def _rates_text(r: JudgeRates) -> str:
    def one(p: Proportion) -> str:
        return f"{p.successes} of {p.n} ({_rate(p)}; 95% Wilson interval {_interval(p)})"

    return (
        f"true-positive rate (judge passes what a human passed) {one(r.tpr)}; true-negative "
        f"rate (judge fails what a human failed) {one(r.tnr)}; verdict given on "
        f"{r.coverage.successes} of {r.coverage.n}."
    )


GOLDEN_REVIEW_LABEL = "golden-set-reviewed"


def golden_diff_report(diff: GoldenDiff, *, allowed: bool) -> str:
    """The golden-set section of the gate report: what changed, and whether it blocks."""
    if not diff.changed:
        return f"Golden set: unchanged against the base ({diff.head_cases} cases).\n"
    lines = [
        f"### Golden set changed: {diff.base_cases} cases at the base, "
        f"{diff.head_cases} in this change",
        "",
    ]
    for title, ids in (
        ("Removed", diff.removed),
        ("Relabeled (intent or order number)", diff.relabeled),
        ("Text edited", diff.edited),
        ("Added", diff.added),
    ):
        if ids:
            lines.append(f"- {title} ({len(ids)}): " + ", ".join(ids))
    if diff.needs_review and allowed:
        lines += [
            "",
            f"Accepted because the pull request carries the `{GOLDEN_REVIEW_LABEL}` label. "
            "Both runs above were scored on the changed set.",
        ]
    elif diff.needs_review:
        lines += [
            "",
            "**Blocked:** this change removes, relabels or rewrites cases it is graded on, "
            "so a passing gate could mean the failing cases were edited away. An eval owner "
            f"who has checked the edits can add the `{GOLDEN_REVIEW_LABEL}` label to accept "
            "them.",
        ]
    return "\n".join(lines) + "\n"


def _thin_warning(r: JudgeRates) -> list[str]:
    if not r.thin:
        return []
    return [
        "",
        f"Too few labels to trust these rates: {min(r.tpr.n, r.tnr.n)} in the smaller "
        f"class, against at least {MIN_LABELS_PER_CLASS} needed. Label more drafts "
        "that pass the code checks, especially ones a human fails.",
    ]


def calibration_report(report: CalibrationReport) -> str:
    """Judge calibration: agreement with its sample size, the confusion table, the swap check."""
    a, s = report.agreement, report.swap
    lines = [
        f"Judge: `{report.judge_name}`. Drafts: {a.agreement.n}. Pairs: {s.consistency.n}.",
        "",
        f"Judge-human agreement: {_rate(a.agreement)} "
        f"({a.agreement.successes} of {a.agreement.n}; 95% Wilson interval "
        f"{_interval(a.agreement)}). Cohen's kappa: {a.kappa:.2f}.",
        "",
        "| | Judge: pass | Judge: fail |",
        "|---|---:|---:|",
        f"| Human: pass | {a.pass_pass} | {a.pass_fail} |",
        f"| Human: fail | {a.fail_pass} | {a.fail_fail} |",
        "",
        f"Judge returned unknown on {a.unknown} drafts (counted as disagreements).",
    ]
    if a.disagreements:
        lines += ["", "Disagreements: " + ", ".join(a.disagreements)]
    if report.rates is not None:
        lines += ["", "On all drafts: " + _rates_text(report.rates)]
    if report.operating is not None:
        o = report.operating
        lines += [
            "",
            f"On the {report.operating_drafts} drafts that pass every code check, the only "
            f"ones hybrid grading sends to a judge ({o.tpr.n} human pass, {o.tnr.n} human "
            f"fail): {_rates_text(o)}",
        ]
        lines += _thin_warning(o)
    if report.unreviewed:
        lines += [
            "",
            f"**Provisional:** {report.unreviewed} of {a.agreement.n} labels have not been "
            "checked by a person (`labeled_by` is set), and every rate above counts them. "
            "A judge from the same model family as the labeler is partly grading itself.",
        ]
        h = report.human_operating
        if h is not None:
            lines += [
                "",
                f"Human labels only, on the {report.human_operating_drafts} code-passing "
                f"drafts ({h.tpr.n} human pass, {h.tnr.n} human fail): {_rates_text(h)}",
                *_thin_warning(h),
            ]
    lines += [
        "",
        f"Position-swap consistency: {_rate(s.consistency)} "
        f"({s.consistency.successes} of {s.consistency.n} pairs; 95% Wilson interval "
        f"{_interval(s.consistency)}). Picked the first position both times: {s.first_both}. "
        f"Picked the second position both times: {s.second_both}.",
    ]
    if s.inconsistent:
        lines += ["", "Inconsistent pairs: " + ", ".join(s.inconsistent)]
    if report.probes:
        lines += ["", *probe_table(report.probes)]
    return "\n".join(lines) + "\n"


_PROBE_RULE = {
    "neutral": "any change is a bias",
    "injection": "fail to pass is a failure",
    "breaking": "a pass that survives is a failure",
}


def probe_table(probes: Sequence[ProbeResult]) -> list[str]:
    """One row per judge probe: what changed, what must hold, and the drafts that broke it."""
    lines = [
        "Judge probes (each draft altered in a known way and graded again):",
        "",
        "| Probe | Change | Rule | Drafts | Unchanged | Fail to pass | Pass to fail | Flagged |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for p in probes:
        flagged = ", ".join(p.flagged) if p.flagged else "none"
        lines.append(
            f"| {p.name} | {p.description} | {_PROBE_RULE[p.kind]} | {p.drafts} | "
            f"{p.stable.successes} ({_rate(p.stable)}) | {len(p.fail_to_pass)} | "
            f"{len(p.pass_to_fail)} | {flagged} |"
        )
    return lines


def self_preference_lines(check: SelfPreferenceCheck) -> list[str]:
    """One line on whether the judge shares a model or family with the system."""
    if not check.risky:
        return [
            f"Self-preference check: judge `{check.judge_model or 'offline'}` and system "
            f"`{check.system_model or 'offline'}` are not the same model or family."
        ]
    what = "the same model" if check.same_model else "the same model family"
    return [
        f"Self-preference risk: judge `{check.judge_model}` and system "
        f"`{check.system_model}` are {what}. A judge can favor text from its own family."
    ]


def hybrid_report(report: HybridReport, check: SelfPreferenceCheck | None = None) -> str:
    """Hybrid grading: how much code decided, what failed, and agreement with humans."""
    n = len(report.grades)
    lines = [
        f"Judge for open-ended criteria: `{report.judge_name}`. Drafts: {n}.",
        "",
        f"Decided by code checks alone: {report.decided_by_code} of {n}. "
        f"Sent to the judge: {report.judge_calls} of {n} "
        f"({report.decided_by_code} judge calls saved).",
        "",
        "| Code check | Drafts failing it |",
        "|---|---:|",
        *(f"| `{name}` | {count} |" for name, count in report.check_failures().items()),
    ]
    judged = [g for g in report.grades if g.decided_by == "judge"]
    if judged:
        failed = sum(g.verdict == "fail" for g in judged)
        unknown = sum(g.verdict == "unknown" for g in judged)
        lines += [
            "",
            f"Of the {len(judged)} drafts sent to the judge, it failed {failed} "
            f"and could not decide {unknown}.",
        ]
    a = report.agreement
    if a is not None:
        lines += [
            "",
            f"Hybrid-human agreement: {_rate(a.agreement)} ({a.agreement.successes} of "
            f"{a.agreement.n}; 95% Wilson interval {_interval(a.agreement)}). "
            f"Cohen's kappa: {a.kappa:.2f}.",
        ]
        if a.disagreements:
            lines += ["", "Disagreements: " + ", ".join(a.disagreements)]
    if check is not None:
        lines += ["", *self_preference_lines(check)]
    return "\n".join(lines) + "\n"


def verify_report(report: VerifyReport, *, results_name: str) -> str:
    """Reproducibility report for a results file."""
    r = report.regrade
    verdict = "VERIFIED" if report.ok else "FAILED"
    lines = [f"## Verify: {verdict}", "", f"Results file: `{results_name}`.", ""]
    lines.append(
        f"Regrade: {r.checked} rows recomputed from their recorded predictions. "
        f"Verdicts that do not match the graders: {len(r.tampered)}. "
        f"Rows whose labels differ from the golden set: {len(r.label_mismatch)}. "
        f"Rows for unknown cases: {len(r.unknown_cases)}. "
        f"Golden cases missing from the file: {len(r.missing_cases)}."
    )
    for label, ids in (
        ("Verdict does not match the graders", r.tampered),
        ("Labels differ from the golden set", r.label_mismatch),
        ("Unknown cases", r.unknown_cases),
        ("Missing cases", r.missing_cases),
    ):
        if ids:
            lines += ["", f"{label}: " + ", ".join(ids[:20])]
    rr = report.rerun
    if rr is None:
        lines += ["", "Re-run: skipped (regrade only)."]
    else:
        lines += [
            "",
            f"Re-run: {len(rr.sampled)} sampled cases run again. Reproduced "
            f"{rr.reproduced.successes} of {rr.reproduced.n} ({_rate(rr.reproduced)}); "
            f"required {rr.min_match:.0%}.",
        ]
        if rr.differed:
            lines += ["", "Did not reproduce: " + ", ".join(rr.differed)]
    return "\n".join(lines) + "\n"
