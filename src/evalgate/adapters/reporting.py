"""Markdown reports. Every rate is printed with its sample size and interval."""

from __future__ import annotations

from collections.abc import Sequence

from evalgate.app import CalibrationReport, VerifyReport
from evalgate.domain.bias import SelfPreferenceCheck
from evalgate.domain.cost import CostSummary, summarize_cost
from evalgate.domain.gate import GateDecision, format_p, pass_rate
from evalgate.domain.hybrid import HybridReport
from evalgate.domain.models import INTENTS, CaseResult
from evalgate.domain.repeats import RepeatSummary, majority_vote, summarize_repeats
from evalgate.domain.rubric import JudgeCalibration, Rubric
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
    if repeats.flaky:
        lines += ["", "Flaky: " + ", ".join(repeats.flaky)]
    lines += [
        "",
        "The tables above use one verdict per case: pass if it passed in more than half "
        "of the runs.",
    ]
    return lines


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
                f"(spread {repeats.spread * 100:.1f} points), {len(repeats.flaky)} flaky cases.",
            ]
    return "\n".join(lines) + "\n"


def _gate_cost_lines(decision: GateDecision) -> list[str]:
    cand, base = decision.candidate_cost, decision.baseline_cost
    if cand is None or not (cand.has_model_calls or (base and base.has_model_calls)):
        return []
    lines = ["", "| Run | Calls | Tokens per case | Cost per case | Total cost | p95 latency |"]
    lines.append("|---|---:|---:|---:|---:|---:|")
    for label, cost in (("Baseline", base), ("Candidate", cand)):
        if cost is not None:
            lines.append(
                f"| {label} | {cost.calls} | {cost.tokens_per_case:,.0f} "
                f"| ${cost.cost_per_case:.5f} | ${cost.cost_usd:.4f} "
                f"| {cost.p95_latency_ms:,.0f} ms |"
            )
    return lines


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
    lines += [
        "",
        f"Position-swap consistency: {_rate(s.consistency)} "
        f"({s.consistency.successes} of {s.consistency.n} pairs; 95% Wilson interval "
        f"{_interval(s.consistency)}). Picked the first position both times: {s.first_both}. "
        f"Picked the second position both times: {s.second_both}.",
    ]
    if s.inconsistent:
        lines += ["", "Inconsistent pairs: " + ", ".join(s.inconsistent)]
    v = report.verbosity
    if v is not None:
        lines += [
            "",
            f"Verbosity probe (each draft graded again with neutral filler appended): "
            f"{v.stable.successes} of {v.drafts} verdicts unchanged ({_rate(v.stable)}). "
            f"Fail to pass after padding: {len(v.fail_to_pass)}. "
            f"Pass to fail after padding: {len(v.pass_to_fail)}.",
        ]
        if v.fail_to_pass:
            lines += ["", "Rescued by padding alone: " + ", ".join(v.fail_to_pass)]
    return "\n".join(lines) + "\n"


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


def judge_calibration_report(calibration: JudgeCalibration, rubric: Rubric) -> str:
    """The calibration of a rubric judge: licence first, then held-out and in-sample quality."""
    c = calibration
    p = rubric.policy
    cv, ins = c.cross_validated, c.in_sample
    verdict = "LICENSED" if c.licensed else "NOT LICENSED"
    weights = ", ".join(f"`{cid}` {w:g}" for cid, w in c.params.weights.items())
    lines = [
        f"## Judge `{c.rubric_name}`: {verdict}",
        "",
        *(f"- Not licensed because {reason}." for reason in c.reasons),
    ]
    if c.reasons:
        lines.append("")
    lines += [
        f"Fitted: threshold {c.params.threshold:.3f}; weights {weights}. "
        f"Fit mode `{p.fit}`. Costs: false pass {p.cost_false_pass:g}, "
        f"false fail {p.cost_false_fail:g}.",
        "",
        "| Evaluation | Agreement | n | 95% interval | Kappa | False passes | False fails "
        "| Unknown | Cost |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
        f"| Held out ({p.folds} folds, grouped) | {_rate(cv.agreement)} | {cv.agreement.n} "
        f"| {_interval(cv.agreement)} | {cv.kappa:.2f} | {c.cv_outcome.false_pass} "
        f"| {c.cv_outcome.false_fail} | {c.cv_outcome.unknown} | {c.cv_outcome.cost:g} |",
        f"| In sample (optimistic) | {_rate(ins.agreement)} | {ins.agreement.n} "
        f"| {_interval(ins.agreement)} | {ins.kappa:.2f} | {c.in_sample_outcome.false_pass} "
        f"| {c.in_sample_outcome.false_fail} | {c.in_sample_outcome.unknown} "
        f"| {c.in_sample_outcome.cost:g} |",
        "",
        f"Licence requires, held out: kappa >= {p.min_cv_kappa:.2f}, agreement >= "
        f"{p.min_cv_agreement:.0%}, false-pass rate <= {p.max_cv_false_pass_rate:.0%}. "
        f"Held-out false-pass rate: {c.cv_false_pass_rate.successes} of "
        f"{c.cv_false_pass_rate.n} drafts a person failed ({_rate(c.cv_false_pass_rate)}).",
        "",
        "Threshold chosen in each fold: "
        + ", ".join(f"{t:.3f}" for t in c.fold_thresholds)
        + ". A threshold that moves between folds means the fit depends on which drafts "
        "it saw.",
    ]
    if cv.disagreements:
        lines += ["", "Held-out disagreements: " + ", ".join(cv.disagreements)]
    lines += [
        "",
        "Each criterion on its own (score of 0.5 or more counts as a pass):",
        "",
        "| Criterion | Agrees with human | Kappa | Drafts it fails | Of those, a person passed "
        "| Unscored |",
        "|---|---:|---:|---:|---:|---:|",
        *(
            f"| `{d.id}` | {d.agreement.successes} of {d.agreement.n} | {d.kappa:.2f} "
            f"| {d.fails} | {d.wrongly_fails} | {d.unscored} |"
            for d in c.criteria
        ),
    ]
    return "\n".join(lines) + "\n"


def rubric_grade_report(
    judge_name: str,
    rows: Sequence[tuple[str, float | None, str, str | None]],
    licensed: bool,
) -> str:
    """Per-draft verdicts of a rubric judge: id, score, verdict, human label if known."""
    lines = [
        f"Judge: `{judge_name}` ({'licensed' if licensed else 'NOT licensed'}). "
        f"Drafts: {len(rows)}.",
        "",
        "| Draft | Score | Verdict | Human label |",
        "|---|---:|---|---|",
    ]
    for item_id, score, verdict, human in rows:
        shown = "n/a" if score is None else f"{score:.3f}"
        lines.append(f"| {item_id} | {shown} | {verdict} | {human or ''} |")
    labeled = [(v, h) for _, _, v, h in rows if h is not None]
    if labeled:
        agreed = sum(v == h for v, h in labeled)
        p = proportion(agreed, len(labeled))
        lines += [
            "",
            f"Agreement with the labels in this file: {agreed} of {len(labeled)} "
            f"({_rate(p)}; 95% interval {_interval(p)}). If this is the calibration set, "
            "the number is in sample and optimistic.",
        ]
    return "\n".join(lines) + "\n"
