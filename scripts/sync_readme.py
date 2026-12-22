"""Regenerate the result blocks in README.md from real runs on the committed data.

    python scripts/sync_readme.py          rewrite the blocks
    python scripts/sync_readme.py --check  exit 1 if README.md is out of date

Every number in the README's result sections comes from this script, so the README
cannot drift from what the code produces. A test runs it with --check.
"""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

from evalgate.adapters import reporting
from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.jsonl import load_calibration, load_cases, load_predictions
from evalgate.adapters.recorded import RecordedSystem
from evalgate.adapters.rubric import build_scorers, load_spec, score_items
from evalgate.adapters.rules import RulesSystem, load_rules
from evalgate.adapters.simulated import FaultInjectingSystem
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.app import run_calibration, run_eval, run_verify
from evalgate.cli import load_policy, load_pricing
from evalgate.domain.bias import self_preference
from evalgate.domain.gate import decide
from evalgate.domain.hybrid import grade_hybrid
from evalgate.domain.rubric import calibrate

ROOT = Path(__file__).resolve().parent.parent


def _quote(report: str) -> str:
    return (
        "\n".join(
            f"> {line}".rstrip() for line in report.splitlines() if line != reporting.GATE_MARKER
        )
        + "\n"
    )


def blocks() -> dict[str, str]:
    """Compute every generated block. Every input is committed and every run is seeded."""
    policy = load_policy(ROOT / "evalgate.toml")
    pricing = load_pricing(ROOT / "evalgate.toml")
    cases = load_cases(ROOT / "data/golden.jsonl")
    items = load_calibration(ROOT / "data/calibration.jsonl")
    rules = RulesSystem(load_rules(ROOT / "systems/rules.toml"))
    baseline = run_eval(rules, cases)
    broken = run_eval(RulesSystem(load_rules(ROOT / "examples/broken_rules.toml")), cases)

    recorded = ROOT / "examples/recorded"
    small = run_eval(
        RecordedSystem(load_predictions(recorded / "small_model.jsonl")), cases, pricing=pricing
    )
    large = run_eval(
        RecordedSystem(load_predictions(recorded / "large_model.jsonl")), cases, pricing=pricing
    )

    noisy = FaultInjectingSystem(
        RulesSystem(load_rules(ROOT / "systems/rules.toml")),
        flip_rate=0.08,
        crash_rate=0.02,
        seed=7,
    )
    flaky = run_eval(noisy, cases, repeats=5)
    # The gate compares runs with the same number of repeats, so the baseline for the
    # flaky demo is the noise-free rules run five times.
    baseline_5 = run_eval(rules, cases, repeats=5)
    flaky_summary = reporting.run_summary(noisy.name, flaky)
    repeat_part = flaky_summary[flaky_summary.index("Crashes and timeouts:") :]

    honest = run_verify(baseline, cases, rules, sample=20, seed=0)
    first_failure = next(i for i, r in enumerate(baseline) if not r.passed)
    tampered_rows = list(baseline)
    tampered_rows[first_failure] = replace(tampered_rows[first_failure], intent_ok=True)
    tampered = run_verify(tampered_rows, cases, rules, sample=20, seed=0)

    hybrid = grade_hybrid(HeuristicJudge().criteria, StandInJudge(), items)
    calibration = run_calibration(HeuristicJudge(), items, code_checks=HeuristicJudge().criteria)
    judge_blocks = _judge_blocks(items)
    return {
        **judge_blocks,
        "baseline": reporting.run_summary("rules", baseline),
        "gate": _quote(reporting.gate_report(decide(broken, baseline, policy))),
        "cost": _quote(reporting.gate_report(decide(large, small, policy))),
        "repeats": repeat_part,
        "flaky-gate": _quote(reporting.gate_report(decide(flaky, baseline_5, policy))),
        "verify-honest": _quote(
            reporting.verify_report(honest, results_name="results/baseline.jsonl")
        ),
        "verify-tampered": _quote(
            reporting.verify_report(tampered, results_name="results/baseline-edited.jsonl")
        ),
        "hybrid": reporting.hybrid_report(hybrid, self_preference(None, None)),
        "calibration": reporting.calibration_report(calibration),
    }


def _judge_blocks(items: list) -> dict[str, str]:  # type: ignore[type-arg]
    spec = load_spec(ROOT / "judges/print_shop_replies.toml")
    scored = score_items(spec.rubric, build_scorers(spec, None), items)
    full = reporting.judge_calibration_report(calibrate(spec.rubric, scored), spec.rubric)

    code = load_spec(ROOT / "judges/print_shop_replies_code_only.toml")
    code_scored = score_items(code.rubric, build_scorers(code, None), items)
    code_report = reporting.judge_calibration_report(
        calibrate(code.rubric, code_scored), code.rubric
    )
    code_head = code_report[: code_report.index("Threshold chosen")].rstrip() + "\n"

    rows = [
        "| Costs (false pass : false fail) | Fit | In-sample agreement | Held-out agreement "
        "| Held-out false passes | Fold thresholds | Licensed |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for fp, ff in ((3.0, 1.0), (1.0, 1.0)):
        for mode in ("threshold", "threshold+weights"):
            rubric = replace(
                spec.rubric,
                policy=replace(
                    spec.rubric.policy, cost_false_pass=fp, cost_false_fail=ff, fit=mode
                ),
            )
            c = calibrate(rubric, scored)
            folds = ", ".join(f"{t:.2f}" for t in c.fold_thresholds)
            n = len(scored)
            rows.append(
                f"| {fp:g} : {ff:g} | `{mode}` | {c.in_sample.agreement.successes} of {n} "
                f"| {c.cross_validated.agreement.successes} of {n} | {c.cv_outcome.false_pass} "
                f"| {folds} | {'yes' if c.licensed else 'no'} |"
            )
    return {
        "judge": full,
        "judge-code-only": code_head,
        "judge-variants": "\n".join(rows) + "\n",
    }


def render(readme: str) -> str:
    """Return the README text with every generated block replaced."""
    for name, body in blocks().items():
        pattern = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(<!-- END:{name} -->)", flags=re.DOTALL)
        if not pattern.search(readme):
            raise SystemExit(f"README.md has no block named '{name}'")
        readme = pattern.sub(lambda m, body=body: m.group(1) + body + m.group(2), readme)
    return readme


def main() -> int:
    path = ROOT / "README.md"
    current = path.read_text(encoding="utf-8")
    updated = render(current)
    if "--check" in sys.argv:
        if current != updated:
            print("README.md is out of date; run: make readme", file=sys.stderr)
            return 1
        return 0
    path.write_text(updated, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
