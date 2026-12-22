"""Command line entry point and composition root: the only module that wires adapters to ports.

Exit codes: 0 success, 1 the gate blocked the change (or ``verify`` found a problem),
2 a usage, configuration or data error.
"""

from __future__ import annotations

import argparse
import os
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from evalgate.adapters import manifest, reporting, review_sheet
from evalgate.adapters.anthropic_llm import (
    DEFAULT_MODEL,
    EFFORTS,
    AnthropicJudge,
    AnthropicRater,
    AnthropicSystem,
)
from evalgate.adapters.cache import Cache, CachingJudge, CachingSystem
from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.jsonl import (
    DataError,
    load_calibration,
    load_cases,
    load_predictions,
    load_results,
    save_results,
)
from evalgate.adapters.recorded import RecordedSystem
from evalgate.adapters.rubric import (
    CalibrationFileError,
    RubricJudge,
    RubricSpec,
    build_scorers,
    load_calibration_file,
    load_spec,
    save_calibration,
    score_items,
)
from evalgate.adapters.rules import RulesConfigError, RulesSystem, load_rules
from evalgate.adapters.simulated import FaultInjectingSystem
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.app import CalibrationError, run_calibration, run_eval, run_retest, run_verify
from evalgate.domain.bias import self_preference
from evalgate.domain.cost import CostSummary, Price, PricingError, models_used, summarize_cost
from evalgate.domain.gate import GateError, GatePolicy, decide, pass_rate
from evalgate.domain.golden_diff import diff_golden
from evalgate.domain.hybrid import grade_hybrid
from evalgate.domain.repeats import RepeatError, majority_vote, summarize_repeats
from evalgate.domain.review import (
    HumanLabel,
    audit_golden,
    failing_cases,
    needs_review,
    score_review,
    shuffled,
    shuffled_cases,
)
from evalgate.domain.rubric import RubricError, calibrate
from evalgate.domain.taxonomy import CATEGORIES, breakdown
from evalgate.ports import FatalSystemError, InfraError, Judge, TaskSystem

EXIT_OK = 0
EXIT_BLOCKED = 1
EXIT_ERROR = 2

# Seconds an API request may take before the client gives up on that attempt.
CLIENT_TIMEOUT_S = 60.0


class CliError(Exception):
    """A problem the user can fix; printed without a traceback."""


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CliError(f"{path}: cannot read file ({exc.strerror})") from exc


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _anthropic_client() -> object:
    try:
        import anthropic
    except ImportError as exc:
        raise CliError("the LLM adapters need the 'llm' extra: pip install -e '.[llm]'") from exc
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise CliError(
            "ANTHROPIC_API_KEY is not set; online runs read the key from the environment"
        )
    # The SDK's default is 10 minutes per attempt with 2 retries, so one hung call could
    # stall a run for half an hour. These calls answer in seconds.
    return anthropic.Anthropic(timeout=CLIENT_TIMEOUT_S)


def _model(args: argparse.Namespace) -> str:
    return str(args.model or os.environ.get("EVALGATE_MODEL") or DEFAULT_MODEL)


def _effort(args: argparse.Namespace) -> str | None:
    """The requested effort level, or ``None`` for the model's default."""
    effort = getattr(args, "effort", None) or os.environ.get("EVALGATE_EFFORT") or None
    if effort is not None and effort not in EFFORTS:
        raise CliError(f"effort must be one of {', '.join(EFFORTS)}, got {effort!r}")
    return effort


def _base_system(args: argparse.Namespace) -> TaskSystem:
    if args.system == "rules":
        return RulesSystem(load_rules(Path(args.rules_config)))
    if args.system == "recorded":
        if not args.recorded:
            raise CliError("--system recorded needs --recorded PATH")
        return RecordedSystem(load_predictions(Path(args.recorded)))
    prompt = _read_text(Path(args.prompt))
    return AnthropicSystem(
        _anthropic_client(),  # type: ignore[arg-type]
        prompt,
        _model(args),
        _effort(args),
    )


def _build_system(args: argparse.Namespace) -> TaskSystem:
    system = _base_system(args)
    flip = getattr(args, "simulate_flip_rate", 0.0) or 0.0
    crash = getattr(args, "simulate_crash_rate", 0.0) or 0.0
    if flip or crash:
        try:
            system = FaultInjectingSystem(
                system, flip_rate=flip, crash_rate=crash, seed=getattr(args, "seed", 0)
            )
        except ValueError as exc:
            raise CliError(str(exc)) from exc
    return system


def _config_path(args: argparse.Namespace) -> Path | None:
    if args.system == "rules":
        return Path(args.rules_config)
    if args.system == "recorded":
        return Path(args.recorded) if args.recorded else None
    return Path(args.prompt)


def _system_model(args: argparse.Namespace) -> str | None:
    return _model(args) if args.system == "anthropic" else None


def _rater(args: argparse.Namespace, spec: RubricSpec) -> AnthropicRater | None:
    if not spec.needs_model:
        return None
    if getattr(args, "model_judge", None) != "anthropic":
        raise CliError(
            f"{spec.path} has model criteria; pass --model-judge anthropic "
            "(needs the 'llm' extra and ANTHROPIC_API_KEY)"
        )
    return AnthropicRater(
        _anthropic_client(),  # type: ignore[arg-type]
        _model(args),
        effort=_effort(args),
    )


def _rubric_judge(args: argparse.Namespace) -> tuple[RubricJudge, bool]:
    """Build a calibrated rubric judge; refuse a stale calibration and, unless allowed,
    an unlicensed one."""
    if not args.spec or not args.calibration:
        raise CliError("--judge rubric needs --spec RUBRIC.toml and --calibration FILE.json")
    spec = load_spec(Path(args.spec))
    saved = load_calibration_file(Path(args.calibration), spec)
    if not saved.licensed and not args.allow_unlicensed:
        raise CliError(
            f"{args.calibration}: this judge is not licensed (see its calibration report); "
            "pass --allow-unlicensed to use it anyway"
        )
    rater = _rater(args, spec)
    judge = RubricJudge(
        spec,
        build_scorers(spec, rater),
        saved.params,
        model=rater.model if rater else None,
    )
    return judge, saved.licensed


def _judge_provenance(args: argparse.Namespace) -> str:
    """For a model judge, the hashes of the prompts it was given; empty offline.

    A judge's agreement with humans holds only for the prompt and model it was measured
    with, so a report states both.
    """
    if args.judge != "anthropic":
        return ""
    prompts = Path(args.prompts_dir)
    hashes = ", ".join(
        f"`{name}` {manifest.sha256_file(prompts / name)[:12]}"
        for name in ("judge_grade.md", "judge_compare.md")
    )
    effort = _effort(args)
    model = _model(args) + (f"` at effort `{effort}" if effort else "")
    return f"\nJudge model: `{model}`. Judge prompt SHA-256 (first 12): {hashes}.\n"


def _build_judge(args: argparse.Namespace) -> Judge:
    if args.judge == "heuristic":
        return HeuristicJudge()
    if args.judge == "standin":
        return StandInJudge()
    if args.judge == "rubric":
        return _rubric_judge(args)[0]
    prompts = Path(args.prompts_dir)
    return AnthropicJudge(
        _anthropic_client(),  # type: ignore[arg-type]
        _read_text(prompts / "judge_grade.md"),
        _read_text(prompts / "judge_compare.md"),
        _model(args),
        effort=_effort(args),
    )


def load_policy(path: Path) -> GatePolicy:
    """Read the ``[gate]`` table of a policy file; a missing file means the defaults.

    Raises:
        CliError: if the file is not valid TOML or a threshold is out of range.
    """
    if not path.exists():
        return GatePolicy()
    try:
        table = tomllib.loads(_read_text(path)).get("gate", {})
        return GatePolicy(**table)
    except (tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        raise CliError(f"{path}: invalid gate policy ({exc})") from exc


def load_pricing(path: Path) -> dict[str, Price]:
    """Read the ``[pricing]`` table: ``[pricing."model-id"]`` with two prices each.

    Raises:
        CliError: if the table is malformed or a price is negative.
    """
    if not path.exists():
        return {}
    try:
        table = tomllib.loads(_read_text(path)).get("pricing", {})
        return {model: Price(**prices) for model, prices in table.items()}
    except (tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        raise CliError(f"{path}: invalid pricing table ({exc})") from exc


def _open_cache(args: argparse.Namespace) -> Cache | None:
    return Cache(Path(args.cache)) if getattr(args, "cache", None) else None


def _close_cache(cache: Cache | None) -> None:
    if cache is not None:
        print(cache.summary(), file=sys.stderr)
        cache.close()


def _prompts_sha256(args: argparse.Namespace) -> str:
    prompts = Path(args.prompts_dir)
    return "".join(
        manifest.sha256_file(prompts / name) for name in ("judge_grade.md", "judge_compare.md")
    )


def _cached_judge(args: argparse.Namespace, cache: Cache | None) -> Judge:
    judge = _build_judge(args)
    if cache is None:
        return judge
    prompts = _prompts_sha256(args) if args.judge == "anthropic" else None
    return CachingJudge(judge, cache, prompts)


def _cmd_run(args: argparse.Namespace) -> int:
    system = _build_system(args)
    golden = Path(args.golden)
    cases = load_cases(golden)
    config = _config_path(args)
    cache = _open_cache(args)
    if cache is not None:
        config_sha = manifest.sha256_file(config) if config else None
        system = CachingSystem(system, cache, config_sha, timeout_s=args.timeout_s)
    try:
        results = run_eval(
            system,
            cases,
            repeats=args.repeats,
            workers=args.workers,
            timeout_s=args.timeout_s,
            pricing=load_pricing(Path(args.policy)),
            strict_pricing=not args.allow_unpriced,
        )
    finally:
        _close_cache(cache)
    out = Path(args.out)
    save_results(out, results)
    manifest.save(
        manifest.manifest_path(out),
        manifest.build(
            system=system.name,
            golden=golden,
            config=config,
            repeats=args.repeats,
            cases=len(cases),
            models=models_used(results),
            cached=cache.hits if cache is not None else 0,
        ),
    )
    summary = reporting.run_summary(system.name, results)
    if args.summary:
        _write_text(Path(args.summary), summary)
    print(summary, end="")
    return EXIT_OK


def _cmd_holdout(args: argparse.Namespace) -> int:
    """Run a sealed holdout and print one aggregate line, never a per-case result.

    A holdout that reports which cases failed can be tuned against, one run at a time,
    until it is just another training set. So this writes no results file and names no
    case: the pass rate with its interval, and how many runs crashed, is all it gives.
    """
    path = Path(args.set)
    if not path.exists():
        raise CliError(
            f"{path} does not exist; put 20-50 real, de-identified emails there in the "
            "golden-set format (data/private/ is ignored by git)"
        )
    cases = load_cases(path)
    results = run_eval(
        _build_system(args),
        cases,
        repeats=args.repeats,
        workers=args.workers,
        timeout_s=args.timeout_s,
        pricing=load_pricing(Path(args.policy)),
        strict_pricing=not args.allow_unpriced,
    )
    rate = pass_rate(majority_vote(results))
    crashed = sum(r.crashed for r in results)
    infra = sum(r.infra for r in results)
    cost = summarize_cost(results)
    print(
        f"Sealed holdout ({len(cases)} cases, {args.repeats} run(s) each): passed "
        f"{rate.successes} of {rate.n} ({rate.rate:.1%}; 95% Wilson interval {rate.low:.1%} "
        f"to {rate.high:.1%}). Case runs that crashed or timed out: {crashed} of "
        f"{len(results)}, of them provider failures: {infra}. Cost ${cost.cost_usd:.4f}. "
        "Per-case results are not shown, so the holdout cannot be tuned against."
    )
    return EXIT_OK


def _check_same_golden(candidate: Path, baseline: Path) -> None:
    """Refuse two runs whose manifests show different golden sets.

    Case ids alone can match while the texts or labels behind them changed. Runs without
    a manifest (older results files) are compared by case id only.
    """
    cand_file, base_file = manifest.manifest_path(candidate), manifest.manifest_path(baseline)
    if cand_file.exists() and base_file.exists():
        manifest.check_same_golden(manifest.load(base_file), manifest.load(cand_file))


def _cmd_gate(args: argparse.Namespace) -> int:
    policy = load_policy(Path(args.policy))
    if args.baseline:
        _check_same_golden(Path(args.candidate), Path(args.baseline))
    candidate = load_results(Path(args.candidate))
    baseline = load_results(Path(args.baseline)) if args.baseline else None
    decision = decide(candidate, baseline, policy)
    report = reporting.gate_report(decision)
    if args.report:
        _write_text(Path(args.report), report)
    print(report, end="")
    if decision.invalid:
        return EXIT_ERROR
    return EXIT_OK if decision.passed else EXIT_BLOCKED


def _cmd_golden_diff(args: argparse.Namespace) -> int:
    diff = diff_golden(load_cases(Path(args.base)), load_cases(Path(args.head)))
    text = reporting.golden_diff_report(diff, allowed=args.allow_changes)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_BLOCKED if diff.needs_review and not args.allow_changes else EXIT_OK


def _cmd_summarize(args: argparse.Namespace) -> int:
    results = load_results(Path(args.results))
    text = reporting.run_summary(args.name or Path(args.results).stem, results)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_verify(args: argparse.Namespace) -> int:
    results_path = Path(args.results)
    golden = Path(args.golden)
    manifest_file = manifest.manifest_path(results_path)
    if manifest_file.exists():
        manifest.check_golden(manifest.load(manifest_file), golden)
    elif args.require_manifest:
        raise CliError(f"{manifest_file}: no manifest next to the results file")
    system = None if args.no_rerun else _build_system(args)
    report = run_verify(
        load_results(results_path),
        load_cases(golden),
        system,
        sample=args.sample,
        seed=args.seed,
        min_match=args.min_match,
    )
    text = reporting.verify_report(report, results_name=results_path.as_posix())
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK if report.ok else EXIT_BLOCKED


def _cmd_grade_replies(args: argparse.Namespace) -> int:
    # Check before building the judge, so a bad pairing fails without an API call.
    judge_model = _model(args) if args.judge == "anthropic" else None
    check = self_preference(args.system_model, judge_model)
    if check.risky and not args.allow_self_judging:
        raise CliError(
            f"judge {judge_model!r} and system {args.system_model!r} are the same model or "
            "family; use a judge from another family, or pass --allow-self-judging to accept "
            "the risk"
        )
    cache = _open_cache(args)
    try:
        report = grade_hybrid(
            HeuristicJudge().criteria, _cached_judge(args, cache), load_calibration(Path(args.set))
        )
    finally:
        _close_cache(cache)
    text = reporting.hybrid_report(report, check) + _judge_provenance(args)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_judge_calibrate(args: argparse.Namespace) -> int:
    spec = load_spec(Path(args.spec))
    if args.fit:
        policy = spec.rubric.policy
        from dataclasses import replace

        spec = replace(spec, rubric=replace(spec.rubric, policy=replace(policy, fit=args.fit)))
    rater = _rater(args, spec)
    labeled_set = Path(args.set)
    scored = score_items(spec.rubric, build_scorers(spec, rater), load_calibration(labeled_set))
    result = calibrate(spec.rubric, scored)
    text = reporting.judge_calibration_report(result, spec.rubric)
    if rater is not None:
        text += "\n" + reporting.cost_lines(_judge_cost(rater, args))[0] + "\n"
    if args.out:
        save_calibration(
            Path(args.out),
            spec,
            result,
            labeled_set=labeled_set,
            model=rater.model if rater else None,
        )
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK if result.licensed else EXIT_BLOCKED


def _judge_cost(rater: AnthropicRater, args: argparse.Namespace) -> CostSummary:
    from evalgate.domain.cost import price_usage

    usage = price_usage(rater.usage, load_pricing(Path(args.policy)), strict=False)
    return CostSummary(
        cases=1,
        calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=usage.cost_usd,
        mean_latency_ms=0.0,
        p95_latency_ms=0.0,
    )


def _cmd_judge_grade(args: argparse.Namespace) -> int:
    judge, licensed = _rubric_judge(args)
    rows = []
    for item in load_calibration(Path(args.set)):
        score = judge.score(item.email, item.draft)
        rows.append((item.id, score, judge.grade(item.email, item.draft), item.human_label))
    text = reporting.rubric_grade_report(judge.name, rows, licensed)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_calibrate(args: argparse.Namespace) -> int:
    cache = _open_cache(args)
    try:
        report = run_calibration(
            _cached_judge(args, cache),
            load_calibration(Path(args.set)),
            with_probes=not args.no_probes,
            code_checks=HeuristicJudge().criteria,
            workers=args.workers,
        )
    finally:
        _close_cache(cache)
    text = reporting.calibration_report(report) + _judge_provenance(args)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_judge_retest(args: argparse.Namespace) -> int:
    judge = _build_judge(args)  # never cached: a cache would replay the first verdict
    try:
        report = run_retest(
            judge, load_calibration(Path(args.set)), times=args.times, workers=args.workers
        )
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    text = reporting.retest_report(report, judge.name) + _judge_provenance(args)
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_review_sheet(args: argparse.Namespace) -> int:
    out = Path(args.out)
    if args.failing:
        runs = [load_results(Path(path)) for path in args.failing]
        cases = failing_cases(runs, load_cases(Path(args.golden)))
        review_sheet.write_golden_sheet(out, shuffled_cases(cases, args.seed))
        print(f"wrote {len(cases)} failed golden cases to {out}; fill in intent and reason")
        return EXIT_OK
    queue_path = Path(args.queue)
    queue = load_calibration(queue_path) if queue_path.exists() else []
    items = needs_review(load_calibration(Path(args.set)), queue)
    review_sheet.write_draft_sheet(out, shuffled(items, args.seed))
    print(f"wrote {len(items)} drafts to {out}; fill in label (pass or fail) and reason")
    return EXIT_OK


def _cmd_review_score(args: argparse.Namespace) -> int:
    sheet = Path(args.sheet)
    kind, labels, ids = review_sheet.read_sheet(sheet)
    if kind == "golden":
        audit = audit_golden(load_cases(Path(args.golden)), labels)  # type: ignore[arg-type]
        text = reporting.golden_audit_report(audit, sheet.name)
    else:
        set_path, queue_path = Path(args.set), Path(args.queue)
        calibration = load_calibration(set_path)
        queue = load_calibration(queue_path) if queue_path.exists() else []
        existing = {item.id: item.human_label for item in [*calibration, *queue]}
        human = [label for label in labels if isinstance(label, HumanLabel)]
        text = reporting.review_report(score_review(existing, human, ids), sheet.name)
        if args.apply:
            count, promoted = review_sheet.apply_to_files(
                set_path, queue_path, calibration, queue, human
            )
            text += (
                f"\nApplied: {count} drafts now carry a person's label; pairs moved from the "
                f"queue into the set: {', '.join(promoted) or 'none'}. Re-run `make readme`.\n"
            )
    if args.report:
        _write_text(Path(args.report), text)
    print(text, end="")
    return EXIT_OK


def _cmd_charts(args: argparse.Namespace) -> int:
    try:
        from evalgate.adapters import charts
    except ImportError as exc:  # pragma: no cover - import guard
        raise CliError("charts need the 'charts' extra: pip install -e '.[charts]'") from exc
    policy = load_policy(Path(args.policy))
    baseline = load_results(Path(args.baseline))
    candidate = load_results(Path(args.candidate))
    out = Path(args.outdir)
    n = len(baseline)
    by_intent = reporting.intent_rates(baseline)
    overall = reporting.grader_rates(baseline)["All graders (case passes)"]
    try:
        charts.pass_rate_chart(
            {**by_intent, "All cases": overall},
            policy.min_pass_rate,
            "Share of cases passing every code grader, by expected intent",
            f"SYNTHETIC golden set (n={n}), keyword-rules baseline. "
            "Dots are pass rates, lines are 95% Wilson intervals.",
            out / "pass-rate-by-intent.png",
        )
        charts.before_after_chart(
            reporting.grader_rates(baseline),
            reporting.grader_rates(candidate),
            "A deliberately broken change, before and after",
            f"SYNTHETIC golden set (n={n}). Pass rate per grader on the same cases; "
            "the gate blocked this change.",
            out / "blocked-change.png",
        )
        charts.interval_width_chart(
            overall.rate,
            [round(50 * (40 ** (i / 60))) for i in range(61)],
            [60, 200, 1000],
            "How much a larger golden set narrows the uncertainty",
            f"COMPUTED from the Wilson formula at a pass rate of {overall.rate:.0%}, not measured. "
            "Half-width of the 95% interval.",
            out / "interval-width.png",
        )
        charts.failure_category_chart(
            breakdown(baseline).by_category,
            breakdown(candidate).by_category,
            CATEGORIES,
            "Why cases fail, before and after the broken change",
            f"SYNTHETIC golden set (n={n}). Each failing case counted once, under its "
            "primary category.",
            out / "failure-categories.png",
        )
        written = 4
        if args.repeats_run:
            repeated = load_results(Path(args.repeats_run))
            summary = summarize_repeats(repeated)
            charts.repeats_chart(
                summary.pass_rates,
                pass_rate(majority_vote(repeated)).rate,
                policy.min_pass_rate,
                f"One system, {summary.runs} runs: single-run pass rates scatter",
                "SIMULATED noise on the rules baseline. Dots: single runs. "
                "Line: majority vote per case.",
                out / "repeat-spread.png",
            )
            written += 1
        if args.cost_runs:
            points = []
            for path in args.cost_runs:
                run = load_results(Path(path))
                points.append(
                    (Path(path).stem, summarize_cost(run).cost_per_case, pass_rate(run).rate)
                )
            charts.score_cost_chart(
                points,
                "Pass rate against cost per case",
                "SYNTHETIC recorded runs and PLACEHOLDER prices. The dearer run fixed 2 cases "
                "of 60; the gate blocked it.",
                out / "score-vs-cost.png",
            )
            written += 1
    except ImportError as exc:  # pragma: no cover - import guard
        raise CliError("charts need the 'charts' extra: pip install -e '.[charts]'") from exc
    print(f"wrote {written} charts to {out}")
    return EXIT_OK


_EFFORT_HELP = (
    "thinking effort for Anthropic calls (default: $EVALGATE_EFFORT or the model's own); "
    "part of the cache key"
)


def _judge_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-judge",
        choices=["anthropic"],
        help="backend for model criteria in the rubric (none needed for code-only rubrics)",
    )
    parser.add_argument("--model", help=f"model id for model criteria (default: {DEFAULT_MODEL})")
    parser.add_argument("--effort", choices=EFFORTS, help=_EFFORT_HELP)


def _rubric_args(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    parser.add_argument("--spec", required=required, help="rubric file")
    parser.add_argument("--calibration", required=required, help="saved calibration (JSON)")
    parser.add_argument(
        "--allow-unlicensed", action="store_true", help="use a judge that failed its licence"
    )
    if required:
        _judge_model_args(parser)
    else:
        parser.add_argument("--model-judge", choices=["anthropic"])


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {number}")
    return number


def _system_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--system", choices=["rules", "recorded", "anthropic"], default="rules")
    parser.add_argument("--golden", default="data/golden.jsonl")
    parser.add_argument("--rules-config", default="systems/rules.toml")
    parser.add_argument("--recorded", help="predictions to replay with --system recorded")
    parser.add_argument("--prompt", default="prompts/classify.md")
    parser.add_argument("--model", help=f"model id (default: $EVALGATE_MODEL or {DEFAULT_MODEL})")
    parser.add_argument("--effort", choices=EFFORTS, help=_EFFORT_HELP)
    parser.add_argument(
        "--simulate-flip-rate",
        type=float,
        default=0.0,
        help="SIMULATION: chance a call returns a wrong intent",
    )
    parser.add_argument(
        "--simulate-crash-rate",
        type=float,
        default=0.0,
        help="SIMULATION: chance a call raises",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for simulation and sampling")


_CACHE_HELP = "sqlite file of earlier answers; an unchanged input is not paid for again"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser; kept separate so tests can inspect it."""
    parser = argparse.ArgumentParser(prog="evalgate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the system over the golden set and grade it")
    _system_args(run)
    run.add_argument("--repeats", type=_positive_int, default=1, help="runs per case")
    run.add_argument("--workers", type=_positive_int, default=1, help="parallel calls")
    run.add_argument(
        "--timeout-s", type=float, help="seconds per case; a slower case scores as a timeout"
    )
    run.add_argument("--policy", default="evalgate.toml", help="file holding the [pricing] table")
    run.add_argument(
        "--allow-unpriced",
        action="store_true",
        help="record cost as 0 for a model with no price instead of stopping",
    )
    run.add_argument("--cache", help=_CACHE_HELP)
    run.add_argument("--out", default="results/run.jsonl")
    run.add_argument("--summary", help="also write the summary table to this Markdown file")
    run.set_defaults(handler=_cmd_run)

    holdout = sub.add_parser(
        "holdout", help="run a sealed holdout set and print only the aggregate pass rate"
    )
    _system_args(holdout)
    holdout.set_defaults(golden=None)
    holdout.add_argument("--set", default="data/private/holdout.jsonl")
    holdout.add_argument("--repeats", type=_positive_int, default=1, help="runs per case")
    holdout.add_argument("--workers", type=_positive_int, default=1, help="parallel calls")
    holdout.add_argument("--timeout-s", type=float, help="seconds per case")
    holdout.add_argument("--policy", default="evalgate.toml", help="file holding [pricing]")
    holdout.add_argument("--allow-unpriced", action="store_true")
    holdout.set_defaults(handler=_cmd_holdout)

    gate = sub.add_parser("gate", help="decide whether a candidate run may merge")
    gate.add_argument("--candidate", required=True)
    gate.add_argument("--baseline", help="omit to check the absolute floor only")
    gate.add_argument("--policy", default="evalgate.toml")
    gate.add_argument("--report", help="write the Markdown report here")
    gate.set_defaults(handler=_cmd_gate)

    golden = sub.add_parser(
        "golden-diff", help="list golden cases removed, relabeled or edited against a base"
    )
    golden.add_argument("--base", required=True, help="the golden set at the base revision")
    golden.add_argument("--head", default="data/golden.jsonl", help="the golden set to check")
    golden.add_argument(
        "--allow-changes", action="store_true", help="report the changes without blocking"
    )
    golden.add_argument("--report", help="write the Markdown section here")
    golden.set_defaults(handler=_cmd_golden_diff)

    summarize = sub.add_parser("summarize", help="print the summary of an existing results file")
    summarize.add_argument("--results", required=True)
    summarize.add_argument("--name", help="system name to print (default: the file name)")
    summarize.add_argument("--report", help="write the Markdown summary here")
    summarize.set_defaults(handler=_cmd_summarize)

    verify = sub.add_parser(
        "verify", help="regrade a results file and re-run a sample to check it reproduces"
    )
    _system_args(verify)
    verify.add_argument("--results", required=True)
    verify.add_argument("--sample", type=_positive_int, default=10)
    verify.add_argument(
        "--min-match", type=float, default=1.0, help="share of sampled cases that must reproduce"
    )
    verify.add_argument("--no-rerun", action="store_true", help="regrade only")
    verify.add_argument(
        "--require-manifest", action="store_true", help="fail if the run manifest is missing"
    )
    verify.add_argument("--report", help="write the Markdown report here")
    verify.set_defaults(handler=_cmd_verify)

    replies = sub.add_parser(
        "grade-replies", help="hybrid grading of reply drafts: code checks, then a judge"
    )
    replies.add_argument(
        "--judge", choices=["standin", "heuristic", "anthropic"], default="standin"
    )
    replies.add_argument("--set", default="data/calibration.jsonl")
    replies.add_argument("--prompts-dir", default="prompts")
    replies.add_argument("--model", help=f"judge model id (default: {DEFAULT_MODEL})")
    replies.add_argument("--effort", choices=EFFORTS, help=_EFFORT_HELP)
    replies.add_argument(
        "--system-model", help="model that wrote the drafts, for the self-preference check"
    )
    replies.add_argument("--allow-self-judging", action="store_true")
    replies.add_argument("--cache", help=_CACHE_HELP)
    replies.add_argument("--report", help="write the Markdown report here")
    replies.set_defaults(handler=_cmd_grade_replies)

    jcal = sub.add_parser(
        "judge-calibrate",
        help="fit a rubric judge to human labels, cross-validate it, and decide its licence",
    )
    jcal.add_argument(
        "--spec", required=True, help="rubric file, e.g. judges/print_shop_replies.toml"
    )
    jcal.add_argument("--set", default="data/calibration.jsonl", help="labeled drafts")
    jcal.add_argument("--fit", choices=["threshold", "threshold+weights"], help="override")
    _judge_model_args(jcal)
    jcal.add_argument("--policy", default="evalgate.toml", help="file holding [pricing]")
    jcal.add_argument("--out", help="write the fitted calibration (JSON) here")
    jcal.add_argument("--report", help="write the Markdown report here")
    jcal.set_defaults(handler=_cmd_judge_calibrate)

    jgrade = sub.add_parser("judge-grade", help="grade drafts with a calibrated rubric judge")
    jgrade.add_argument("--set", default="data/calibration.jsonl")
    jgrade.add_argument("--report", help="write the Markdown report here")
    _rubric_args(jgrade)
    jgrade.set_defaults(handler=_cmd_judge_grade)

    calibrate = sub.add_parser("calibrate", help="compare a judge with human labels")
    calibrate.add_argument(
        "--judge", choices=["heuristic", "standin", "rubric", "anthropic"], default="heuristic"
    )
    _rubric_args(calibrate, required=False)
    calibrate.add_argument(
        "--no-probes",
        "--no-verbosity-probe",
        dest="no_probes",
        action="store_true",
        help="skip the judge probes",
    )
    calibrate.add_argument(
        "--workers", type=int, default=1, help="judge calls to run at once (default 1)"
    )
    calibrate.add_argument("--set", default="data/calibration.jsonl")
    calibrate.add_argument("--prompts-dir", default="prompts")
    calibrate.add_argument(
        "--model", help=f"model id (default: $EVALGATE_MODEL or {DEFAULT_MODEL})"
    )
    calibrate.add_argument("--effort", choices=EFFORTS, help=_EFFORT_HELP)
    calibrate.add_argument("--cache", help=_CACHE_HELP)
    calibrate.add_argument("--report", help="write the Markdown report here")
    calibrate.set_defaults(handler=_cmd_calibrate)

    retest = sub.add_parser(
        "judge-retest", help="grade every draft several times, uncached; count changed verdicts"
    )
    retest.add_argument("--judge", choices=["heuristic", "standin", "anthropic"], default="standin")
    retest.add_argument("--times", type=int, default=3, help="gradings per draft (default 3)")
    retest.add_argument("--workers", type=int, default=1, help="judge calls to run at once")
    retest.add_argument("--set", default="data/calibration.jsonl")
    retest.add_argument("--prompts-dir", default="prompts")
    retest.add_argument("--model", help=f"model id (default: $EVALGATE_MODEL or {DEFAULT_MODEL})")
    retest.add_argument("--effort", choices=EFFORTS, help=_EFFORT_HELP)
    retest.add_argument("--report", help="write the Markdown report here")
    retest.set_defaults(handler=_cmd_judge_retest)

    sheet = sub.add_parser(
        "review-sheet", help="write a blind sheet of drafts (or failed golden cases) to label"
    )
    sheet.add_argument("--out", default="results/review/drafts.csv")
    sheet.add_argument("--set", default="data/calibration.jsonl")
    sheet.add_argument("--queue", default="data/calibration_queue.jsonl")
    sheet.add_argument("--seed", type=int, default=0, help="shuffle seed")
    sheet.add_argument(
        "--failing",
        nargs="+",
        metavar="RESULTS",
        help="instead: golden cases any of these runs failed, for a second reader",
    )
    sheet.add_argument("--golden", default="data/golden.jsonl")
    sheet.set_defaults(handler=_cmd_review_sheet)

    score = sub.add_parser(
        "review-score", help="compare a filled-in review sheet with the existing labels"
    )
    score.add_argument("--sheet", required=True)
    score.add_argument("--set", default="data/calibration.jsonl")
    score.add_argument("--queue", default="data/calibration_queue.jsonl")
    score.add_argument("--golden", default="data/golden.jsonl")
    score.add_argument(
        "--apply", action="store_true", help="write the person's draft labels into the set"
    )
    score.add_argument("--report", help="write the Markdown report here")
    score.set_defaults(handler=_cmd_review_score)

    charts = sub.add_parser("charts", help="render the README charts from two result files")
    charts.add_argument("--baseline", required=True)
    charts.add_argument("--candidate", required=True)
    charts.add_argument("--policy", default="evalgate.toml")
    charts.add_argument("--outdir", default="docs/images")
    charts.add_argument("--repeats-run", help="a results file with repeats, for the spread chart")
    charts.add_argument(
        "--cost-runs", nargs="+", help="results files to place on the score-vs-cost chart"
    )
    charts.set_defaults(handler=_cmd_charts)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except (
        CliError,
        DataError,
        RulesConfigError,
        GateError,
        CalibrationError,
        PricingError,
        RepeatError,
        manifest.ManifestError,
        RubricError,
        CalibrationFileError,
        FatalSystemError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except InfraError as exc:
        # A judge call the provider failed: the calibration or grading is incomplete.
        print(f"error: run invalid, the provider failed: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
