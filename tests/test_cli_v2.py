"""End-to-end tests of the v2 commands and flags, over the committed data."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evalgate.adapters.anthropic_llm import DEFAULT_MODEL
from evalgate.adapters.jsonl import load_results, save_results
from evalgate.cli import (
    CLIENT_TIMEOUT_S,
    EXIT_BLOCKED,
    EXIT_ERROR,
    EXIT_OK,
    load_pricing,
    main,
)
from evalgate.ports import InfraError


@pytest.fixture
def in_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(root)
    return root


def _run(tmp_path: Path, name: str, *extra: str) -> Path:
    out = tmp_path / f"{name}.jsonl"
    assert main(["run", "--out", str(out), *extra]) == EXIT_OK
    return out


def test_run_writes_a_manifest(in_repo: Path, tmp_path: Path) -> None:
    _run(tmp_path, "base")
    data = json.loads((tmp_path / "base.manifest.json").read_text())
    assert data["cases"] == 60
    assert data["system"] == "rules"
    assert len(data["golden_sha256"]) == 64
    assert data["models"] == []  # the keyword rules call no model
    if (in_repo / ".git").exists():
        assert len(data["git_commit"]) == 40
        assert isinstance(data["git_dirty"], bool)


def test_simulated_repeats_report_spread_and_crashes(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(
        tmp_path,
        "sim",
        "--repeats",
        "3",
        "--workers",
        "4",
        "--simulate-flip-rate",
        "0.1",
        "--simulate-crash-rate",
        "0.05",
        "--seed",
        "1",
    )
    assert len(out.read_text().splitlines()) == 180
    printed = capsys.readouterr().out
    assert "Runs: 3." in printed
    assert "Repeats: 3 runs of 60 cases" in printed
    assert "Crashes and timeouts:" in printed


def test_gate_blocks_flaky_simulated_candidate(in_repo: Path, tmp_path: Path) -> None:
    base = _run(tmp_path, "base", "--repeats", "3")
    cand = _run(tmp_path, "cand", "--repeats", "3", "--simulate-flip-rate", "0.2")
    assert main(["gate", "--baseline", str(base), "--candidate", str(cand)]) == EXIT_BLOCKED


def test_gate_passes_an_unchanged_flaky_system_run_five_times(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Two seeds of the same simulated system: about a third to a half of the cases are
    # flaky in each, far above the 10% reference that used to block on its own.
    sim = ("--repeats", "5", "--simulate-flip-rate", "0.08", "--simulate-crash-rate", "0.02")
    base = _run(tmp_path, "base", *sim, "--seed", "8")
    cand = _run(tmp_path, "cand", *sim, "--seed", "9")
    capsys.readouterr()
    assert main(["gate", "--baseline", str(base), "--candidate", str(cand)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Flakiness compared case by case at the same 5 runs" in out
    assert "above the reference 10.0%" in out


def test_gate_refuses_runs_with_different_repeat_counts(in_repo: Path, tmp_path: Path) -> None:
    base = _run(tmp_path, "base")
    cand = _run(tmp_path, "cand", "--repeats", "3")
    assert main(["gate", "--baseline", str(base), "--candidate", str(cand)]) == EXIT_ERROR


def test_gate_refuses_runs_over_different_golden_sets(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Same case ids, one email edited: only the manifests can tell the runs apart.
    lines = (in_repo / "data/golden.jsonl").read_text().splitlines()
    row = json.loads(lines[0])
    row["text"] += " Thanks."
    edited = tmp_path / "golden.jsonl"
    edited.write_text("\n".join([json.dumps(row), *lines[1:]]) + "\n")
    base = _run(tmp_path, "base")
    cand = _run(tmp_path, "cand", "--golden", str(edited))
    capsys.readouterr()
    assert main(["gate", "--baseline", str(base), "--candidate", str(cand)]) == EXIT_ERROR
    assert "different golden sets" in capsys.readouterr().err


def test_cost_demo_blocks(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    small = _run(
        tmp_path,
        "small",
        "--system",
        "recorded",
        "--recorded",
        "examples/recorded/small_model.jsonl",
    )
    large = _run(
        tmp_path,
        "large",
        "--system",
        "recorded",
        "--recorded",
        "examples/recorded/large_model.jsonl",
    )
    capsys.readouterr()
    assert main(["gate", "--baseline", str(small), "--candidate", str(large)]) == EXIT_BLOCKED
    out = capsys.readouterr().out
    assert "mean cost per case rose 400%" in out
    assert "| Candidate | `demo-large` | 60 |" in out
    assert json.loads((tmp_path / "large.manifest.json").read_text())["models"] == ["demo-large"]


def test_summarize_reprints_a_results_file(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(tmp_path, "base")
    capsys.readouterr()
    report = tmp_path / "s.md"
    assert main(["summarize", "--results", str(out), "--report", str(report)]) == EXIT_OK
    assert "Failures by category" in report.read_text()


def test_verify_passes_an_honest_file_and_blocks_a_tampered_one(
    in_repo: Path, tmp_path: Path
) -> None:
    out = _run(tmp_path, "base")
    assert main(["verify", "--results", str(out)]) == EXIT_OK
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    for row in rows:
        if not row["passed"]:
            row["intent_ok"] = True
            break
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    report = tmp_path / "verify.md"
    code = main(["verify", "--results", str(out), "--no-rerun", "--report", str(report)])
    assert code == EXIT_BLOCKED
    assert "## Verify: FAILED" in report.read_text()


def test_verify_blocks_when_the_system_changed(in_repo: Path, tmp_path: Path) -> None:
    out = _run(tmp_path, "base")
    code = main(
        [
            "verify",
            "--results",
            str(out),
            "--rules-config",
            "examples/broken_rules.toml",
            "--sample",
            "60",
        ]
    )
    assert code == EXIT_BLOCKED


def test_verify_refuses_a_changed_golden_set(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run(tmp_path, "base")
    golden = tmp_path / "golden.jsonl"
    golden.write_text((in_repo / "data/golden.jsonl").read_text() + "\n")
    assert main(["verify", "--results", str(out), "--golden", str(golden)]) == EXIT_ERROR
    assert "changed since this run" in capsys.readouterr().err


def test_verify_can_require_a_manifest(in_repo: Path, tmp_path: Path) -> None:
    out = _run(tmp_path, "base")
    (tmp_path / "base.manifest.json").unlink()
    assert main(["verify", "--results", str(out)]) == EXIT_OK
    assert main(["verify", "--results", str(out), "--require-manifest"]) == EXIT_ERROR


def test_grade_replies(in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report = tmp_path / "hybrid.md"
    assert main(["grade-replies", "--report", str(report)]) == EXIT_OK
    text = report.read_text()
    assert "Decided by code checks alone:" in text
    assert "Hybrid-human agreement:" in text


def test_grade_replies_refuses_a_same_family_judge(
    in_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "grade-replies",
            "--judge",
            "anthropic",
            "--model",
            "claude-haiku-5-5",
            "--system-model",
            "claude-opus-5-5",
        ]
    )
    assert code == EXIT_ERROR
    assert "same model or family" in capsys.readouterr().err


def test_calibrate_reports_the_judge_probes(
    in_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["calibrate"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Judge probes" in out
    for name in ("| padding |", "| reflow |", "| injection |", "| wrong email |"):
        assert name in out
    for flag in ("--no-probes", "--no-verbosity-probe"):
        assert main(["calibrate", flag]) == EXIT_OK
        assert "Judge probes" not in capsys.readouterr().out


def test_unpriced_model_is_a_clear_error(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy = tmp_path / "policy.toml"
    policy.write_text("[gate]\n")
    args = [
        "run",
        "--system",
        "recorded",
        "--recorded",
        "examples/recorded/small_model.jsonl",
        "--policy",
        str(policy),
        "--out",
        str(tmp_path / "x.jsonl"),
    ]
    assert main(args) == EXIT_ERROR
    assert "no price for model 'demo-small'" in capsys.readouterr().err
    assert main([*args, "--allow-unpriced"]) == EXIT_OK


def test_load_pricing(tmp_path: Path) -> None:
    assert load_pricing(tmp_path / "missing.toml") == {}
    bad = tmp_path / "bad.toml"
    bad.write_text('[pricing."m"]\ninput_per_mtok = -1\noutput_per_mtok = 1\n')
    with pytest.raises(Exception, match="invalid pricing"):
        load_pricing(bad)


def test_bad_simulation_rate_is_a_usage_error(in_repo: Path, tmp_path: Path) -> None:
    args = ["run", "--simulate-flip-rate", "2", "--out", str(tmp_path / "x.jsonl")]
    assert main(args) == EXIT_ERROR


def test_repeats_must_be_positive(in_repo: Path) -> None:
    with pytest.raises(SystemExit):
        main(["run", "--repeats", "0"])


def test_all_six_charts_render(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("matplotlib")
    base = _run(tmp_path, "base")
    cand = _run(tmp_path, "cand", "--rules-config", "examples/broken_rules.toml")
    flaky = _run(tmp_path, "flaky", "--repeats", "3", "--simulate-flip-rate", "0.1")
    small = _run(
        tmp_path,
        "small",
        "--system",
        "recorded",
        "--recorded",
        "examples/recorded/small_model.jsonl",
    )
    out = tmp_path / "img"
    code = main(
        [
            "charts",
            "--baseline",
            str(base),
            "--candidate",
            str(cand),
            "--outdir",
            str(out),
            "--repeats-run",
            str(flaky),
            "--cost-runs",
            str(base),
            str(small),
        ]
    )
    assert code == EXIT_OK
    assert "wrote 6 charts" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == [
        "blocked-change.png",
        "failure-categories.png",
        "interval-width.png",
        "pass-rate-by-intent.png",
        "repeat-spread.png",
        "score-vs-cost.png",
    ]


def test_judge_provenance_names_the_prompts_for_a_model_judge(in_repo: Path) -> None:
    from argparse import Namespace

    from evalgate.cli import _judge_provenance

    assert _judge_provenance(Namespace(judge="standin")) == ""
    text = _judge_provenance(Namespace(judge="anthropic", prompts_dir="prompts", model="m-1"))
    assert "Judge model: `m-1`" in text
    assert "`judge_grade.md`" in text
    assert "`judge_compare.md`" in text


def test_gate_exits_2_when_the_provider_failed_too_often(in_repo: Path, tmp_path: Path) -> None:
    baseline = _run(tmp_path, "base")
    rows = load_results(baseline)
    down = [
        replace(r, intent_ok=False, predicted_intent=None, error="infra: APIConnectionError: x")
        if i < 4
        else r
        for i, r in enumerate(rows)
    ]
    candidate = tmp_path / "down.jsonl"
    save_results(candidate, down)
    report = tmp_path / "gate.md"
    args = ["gate", "--candidate", str(candidate), "--baseline", str(baseline)]
    assert main([*args, "--report", str(report)]) == EXIT_ERROR
    text = report.read_text()
    assert "## Eval gate: INVALID RUN" in text
    assert "the provider failed on 4 of 60 candidate case runs" in text


def test_calibrate_in_parallel_prints_the_same_report(
    in_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["calibrate", "--judge", "standin"]) == EXIT_OK
    serial = capsys.readouterr().out
    assert main(["calibrate", "--judge", "standin", "--workers", "4"]) == EXIT_OK
    assert capsys.readouterr().out == serial
    assert "| boilerplate |" in serial


def test_a_provider_failure_during_calibration_exits_2(
    in_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from evalgate.adapters.standin_judge import StandInJudge

    def down(self: Any, email: str, draft: str) -> str:
        raise InfraError("RateLimitError: 429")

    monkeypatch.setattr(StandInJudge, "grade", down)
    assert main(["calibrate", "--judge", "standin"]) == EXIT_ERROR
    assert "run invalid, the provider failed: RateLimitError" in capsys.readouterr().err


def test_the_api_client_is_built_with_a_short_timeout(
    in_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[dict[str, Any]] = []

    def anthropic_client(**kwargs: Any) -> Any:
        built.append(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=anthropic_client))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    with pytest.raises(RuntimeError, match="stop here"):
        main(["run", "--system", "anthropic", "--out", str(tmp_path / "x.jsonl")])
    assert built == [{"timeout": CLIENT_TIMEOUT_S}]
    assert CLIENT_TIMEOUT_S <= 120


def test_the_default_online_model_has_a_price(root: Path) -> None:
    """Without a row the first online run stops as unpriced."""
    price = load_pricing(root / "evalgate.toml")[DEFAULT_MODEL]
    assert 0 < price.input_per_mtok < price.output_per_mtok


def test_effort_reaches_the_adapter_and_the_manifest(
    in_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict[str, Any]] = []

    class Messages:
        def create(self, **kwargs: Any) -> Any:
            sent.append(kwargs)
            reply = json.dumps({"intent": "other", "order_number": None})
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text=reply)],
                stop_reason="end_turn",
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )

    def anthropic_client(**kwargs: Any) -> Any:
        return SimpleNamespace(messages=Messages())

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=anthropic_client))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    out = tmp_path / "low.jsonl"
    args = ["run", "--system", "anthropic", "--effort", "low", "--out", str(out)]
    assert main(args) == EXIT_OK
    assert {call["output_config"]["effort"] for call in sent} == {"low"}
    manifest = json.loads((tmp_path / "low.manifest.json").read_text())
    assert manifest["system"] == f"anthropic:{DEFAULT_MODEL}@effort=low"


def test_a_bad_effort_from_the_environment_exits_2(
    in_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EVALGATE_EFFORT", "extreme")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=lambda **_: None))
    out = str(tmp_path / "x.jsonl")
    assert main(["run", "--system", "anthropic", "--out", out]) == EXIT_ERROR


def test_judge_retest_reports_a_deterministic_judge_as_stable(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "retest.md"
    assert main(["judge-retest", "--times", "2", "--workers", "2", "--report", str(report)]) == 0
    assert "Verdict changed on 0 of 54 drafts" in report.read_text()
    assert main(["judge-retest", "--times", "1"]) == EXIT_ERROR


def test_holdout_prints_one_aggregate_line_and_no_case_ids(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    holdout = tmp_path / "holdout.jsonl"
    holdout.write_text("".join((in_repo / "data/golden.jsonl").read_text().splitlines(True)[:20]))
    before = set(tmp_path.iterdir())
    assert main(["holdout", "--set", str(holdout)]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith("Sealed holdout (20 cases, 1 run(s) each): passed ")
    assert "95% Wilson interval" in out
    assert "g0" not in out, "a holdout must not name its cases"
    assert set(tmp_path.iterdir()) == before, "a holdout writes no per-case results"


def test_holdout_without_a_file_explains_where_it_goes(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["holdout", "--set", str(tmp_path / "missing.jsonl")]) == EXIT_ERROR
    assert "ignored by git" in capsys.readouterr().err
