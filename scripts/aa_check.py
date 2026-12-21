"""Measure how often the gate blocks a system compared with itself (an A/A check).

    evalgate run --repeats 12 --out results/aa.jsonl        # one run, 12 repeats
    python scripts/aa_check.py --results results/aa.jsonl --arm-repeats 3

The script splits the repeats into groups of ``--arm-repeats`` runs (here 4 groups of 3),
treats each group as one arm, and applies the gate to every ordered pair of groups.
Nothing changed between the groups, so every block is a false block. The share blocked
is the false-block rate of the whole gate, all rules together, for this system at this
number of repeats and this golden-set size.

Pairs share groups, so they are not independent: read the interval as a rough guide,
and use more groups for a firmer figure. Run the system without ``--cache``, or every
group replays the same answers and the check measures nothing.

Exit code: 0 after printing the measurement, 2 on a usage or data error.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from evalgate.adapters.jsonl import DataError, load_results
from evalgate.cli import CliError, load_policy
from evalgate.domain.gate import GateError, GatePolicy, decide
from evalgate.domain.models import CaseResult
from evalgate.domain.repeats import RepeatError, split_runs
from evalgate.domain.stats import Proportion, proportion


@dataclass(frozen=True, slots=True)
class AAReport:
    """Every ordered pair of groups, and the reasons for each pair the gate blocked."""

    groups: int
    arm_repeats: int
    blocked: tuple[tuple[int, int, tuple[str, ...]], ...]
    rate: Proportion


def groups_of(results: Sequence[CaseResult], arm_repeats: int) -> list[list[CaseResult]]:
    """Split repeated runs into consecutive groups of ``arm_repeats``, re-indexed from 0.

    Raises:
        ValueError: if the runs do not split into at least two whole groups.
    """
    if arm_repeats < 1:
        raise ValueError(f"arm_repeats must be >= 1, got {arm_repeats}")
    runs = list(split_runs(results).values())
    if len(runs) < 2 * arm_repeats or len(runs) % arm_repeats:
        raise ValueError(
            f"{len(runs)} runs do not split into two or more groups of {arm_repeats}; "
            "run with --repeats set to a multiple of --arm-repeats"
        )
    return [
        [
            replace(r, run_index=offset)
            for offset, run in enumerate(runs[g : g + arm_repeats])
            for r in run
        ]
        for g in range(0, len(runs), arm_repeats)
    ]


def aa_check(results: Sequence[CaseResult], arm_repeats: int, policy: GatePolicy) -> AAReport:
    """Gate every ordered pair of groups and count the blocks."""
    groups = groups_of(results, arm_repeats)
    blocked: list[tuple[int, int, tuple[str, ...]]] = []
    pairs = 0
    for i, baseline in enumerate(groups):
        for j, candidate in enumerate(groups):
            if i == j:
                continue
            pairs += 1
            decision = decide(candidate, baseline, policy)
            if not decision.passed:
                blocked.append((i, j, decision.reasons))
    return AAReport(
        groups=len(groups),
        arm_repeats=arm_repeats,
        blocked=tuple(blocked),
        rate=proportion(len(blocked), pairs),
    )


def render(report: AAReport, results_name: str) -> str:
    """Markdown summary of the A/A check."""
    r = report.rate
    lines = [
        f"A/A check on `{results_name}`: {report.groups} groups of {report.arm_repeats} runs, "
        f"{r.n} ordered pairs gated against each other. Nothing changed between groups, so "
        "every block is a false block.",
        "",
        f"Blocked: {r.successes} of {r.n} ({r.rate:.1%}; 95% Wilson interval {r.low:.1%} to "
        f"{r.high:.1%}, treating pairs as independent, which they are not).",
    ]
    for i, j, reasons in report.blocked:
        lines += ["", f"- Group {j} against group {i}: " + "; ".join(reasons)]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", required=True, help="one results file with many repeats")
    parser.add_argument("--arm-repeats", type=int, required=True, help="runs per arm")
    parser.add_argument("--policy", default="evalgate.toml")
    args = parser.parse_args(argv)
    try:
        report = aa_check(
            load_results(Path(args.results)), args.arm_repeats, load_policy(Path(args.policy))
        )
    except (CliError, DataError, GateError, RepeatError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(render(report, args.results), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
