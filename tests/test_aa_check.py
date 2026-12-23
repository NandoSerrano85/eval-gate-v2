"""The A/A script: a system gated against itself, to measure the false-block rate."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest
from conftest import make_run

from evalgate.domain.gate import GatePolicy
from evalgate.domain.models import CaseResult


def _script(root: Path) -> ModuleType:
    """Import scripts/aa_check.py once; dataclasses need it registered in sys.modules."""
    if "aa_check" in sys.modules:
        return sys.modules["aa_check"]
    spec = importlib.util.spec_from_file_location("aa_check", root / "scripts/aa_check.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["aa_check"] = module
    spec.loader.exec_module(module)
    return module


def _repeated(passes_by_run: list[list[bool]]) -> list[CaseResult]:
    out: list[CaseResult] = []
    for index, passes in enumerate(passes_by_run):
        out += [replace(r, run_index=index) for r in make_run(passes)]
    return out


def test_a_stable_system_is_never_blocked_against_itself(root: Path) -> None:
    aa = _script(root)
    report = aa.aa_check(_repeated([[True] * 20] * 6), 2, GatePolicy())
    assert (report.groups, report.rate.n, report.rate.successes) == (3, 6, 0)


def test_a_drifting_system_shows_up_as_false_blocks(root: Path) -> None:
    # The last two runs fail half the cases. The gate blocks drops only, so the pairs
    # that block are the two with that group as the candidate.
    runs = [[True] * 20] * 4 + [[i % 2 == 0 for i in range(20)]] * 2
    aa = _script(root)
    report = aa.aa_check(_repeated(runs), 2, GatePolicy(min_pass_rate=0.0))
    assert report.rate.successes == 2
    assert all(j == 2 for _, j, _ in report.blocked)
    text = aa.render(report, "x.jsonl")
    assert "Blocked: 2 of 6" in text
    assert "Group 2 against group 0" in text
    assert report.by_rule["2 drop limit"].successes == 2
    assert "| 2 drop limit | 2 of 6 (33.3%) |" in text


def test_groups_must_divide_the_runs(root: Path) -> None:
    aa = _script(root)
    with pytest.raises(ValueError, match="do not split"):
        aa.groups_of(_repeated([[True] * 3] * 5), 2)
    with pytest.raises(ValueError, match="do not split"):
        aa.groups_of(_repeated([[True] * 3] * 3), 2)
    with pytest.raises(ValueError, match=">= 1"):
        aa.groups_of(_repeated([[True] * 3] * 2), 0)


def test_main_prints_the_rate_and_exits_2_on_errors(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from evalgate.adapters.jsonl import save_results

    aa = _script(root)
    path = tmp_path / "aa.jsonl"
    save_results(path, _repeated([[True] * 10] * 4))
    policy = str(root / "evalgate.toml")
    assert aa.main(["--results", str(path), "--arm-repeats", "2", "--policy", policy]) == 0
    assert "Blocked: 0 of 2" in capsys.readouterr().out
    assert aa.main(["--results", str(path), "--arm-repeats", "3", "--policy", policy]) == 2
    assert "do not split" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("reason", "rule"),
    [
        ("pass rate 70.0% (n=60) is below the floor 80.0%", "1 floor"),
        (
            "pass rate fell 8.3 points (...; exact McNemar p=0.200), more than the allowed "
            "5.0 points",
            "2 drop limit",
        ),
        (
            "pass rate fell 3.3 points (...; exact McNemar p=0.010), significant at alpha=0.05",
            "3 paired test",
        ),
        (
            "4 of 60 case runs crashed or timed out (6.7%); each counts as a failed case, "
            "above the allowed 5.0%",
            "4 crashes",
        ),
        (
            "the flaky share rose 10.0 points over the baseline (...), significant at alpha=0.05",
            "5 flaky rise",
        ),
        (
            "mean cost per case rose 400% ($0.1 to $0.5), more than the allowed 25%, without a "
            "significant rise in pass rate",
            "6 cost rise",
        ),
        ("mean cost per case $0.01000 is above the ceiling $0.00500", "7 cost ceiling"),
        ("the provider failed on 4 of 60 candidate case runs (6.7%; ...)", "invalid run"),
        ("something new", "other"),
    ],
)
def test_every_blocking_reason_is_traced_to_its_rule(root: Path, reason: str, rule: str) -> None:
    assert _script(root).rule_of(reason) == rule


def test_the_rule_phrases_match_what_the_gate_writes(root: Path) -> None:
    gate = (root / "src/evalgate/domain/gate.py").read_text()
    for _, phrase in _script(root).RULES:
        assert phrase in gate, phrase
