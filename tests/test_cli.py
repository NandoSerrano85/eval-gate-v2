"""End-to-end tests: the real CLI over the committed data and config."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from evalgate.cli import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK, load_policy, main


@pytest.fixture
def in_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(root)
    return root


def _run(tmp_path: Path, name: str, *extra: str) -> Path:
    out = tmp_path / f"{name}.jsonl"
    assert main(["run", "--out", str(out), *extra]) == EXIT_OK
    return out


def test_run_writes_results_and_summary(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = tmp_path / "summary.md"
    out = _run(tmp_path, "baseline", "--summary", str(summary))
    assert len(out.read_text().splitlines()) == 60
    printed = capsys.readouterr().out
    assert printed == summary.read_text()
    assert "| All graders (case passes) |" in printed


def test_run_is_deterministic(in_repo: Path, tmp_path: Path) -> None:
    assert _run(tmp_path, "one").read_bytes() == _run(tmp_path, "two").read_bytes()


def test_recorded_replay_reproduces_the_run(in_repo: Path, tmp_path: Path) -> None:
    original = _run(tmp_path, "original")
    replay = _run(tmp_path, "replay", "--system", "recorded", "--recorded", str(original))
    assert replay.read_bytes() == original.read_bytes()


def test_gate_passes_an_unchanged_system(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _run(tmp_path, "baseline")
    code = main(["gate", "--candidate", str(baseline), "--baseline", str(baseline)])
    assert code == EXIT_OK
    assert "## Eval gate: PASSED" in capsys.readouterr().out


def test_gate_blocks_the_broken_change(in_repo: Path, tmp_path: Path) -> None:
    baseline = _run(tmp_path, "baseline")
    candidate = _run(tmp_path, "candidate", "--rules-config", "examples/broken_rules.toml")
    report = tmp_path / "report.md"
    code = main(
        [
            "gate",
            "--candidate",
            str(candidate),
            "--baseline",
            str(baseline),
            "--report",
            str(report),
        ]
    )
    assert code == EXIT_BLOCKED
    text = report.read_text()
    assert text.startswith("<!-- evalgate-report -->\n## Eval gate: BLOCKED")
    assert "Newly failing:" in text


def test_gate_without_a_baseline_checks_the_floor(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate = _run(tmp_path, "candidate", "--rules-config", "examples/broken_rules.toml")
    assert main(["gate", "--candidate", str(candidate)]) == EXIT_BLOCKED
    assert "no baseline run" in capsys.readouterr().out


def test_calibrate_writes_the_report(in_repo: Path, tmp_path: Path) -> None:
    report = tmp_path / "calibration.md"
    assert main(["calibrate", "--report", str(report)]) == EXIT_OK
    text = report.read_text()
    assert "Judge-human agreement:" in text
    assert "Position-swap consistency:" in text


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--golden", "missing.jsonl"],
        ["run", "--rules-config", "missing.toml"],
        ["run", "--system", "recorded"],
        ["gate", "--candidate", "missing.jsonl"],
        ["calibrate", "--set", "missing.jsonl"],
    ],
)
def test_user_errors_exit_2_without_a_traceback(
    in_repo: Path, tmp_path: Path, argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    if argv[0] == "run":
        argv = [*argv, "--out", str(tmp_path / "x.jsonl")]
    assert main(argv) == EXIT_ERROR
    assert capsys.readouterr().err.startswith("error: ")


def test_gate_refuses_runs_over_different_cases(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline = _run(tmp_path, "baseline")
    shorter = tmp_path / "shorter.jsonl"
    shorter.write_text("\n".join(baseline.read_text().splitlines()[:-1]) + "\n")
    assert main(["gate", "--candidate", str(shorter), "--baseline", str(baseline)]) == EXIT_ERROR
    assert "different cases" in capsys.readouterr().err


def test_online_run_without_a_key_explains_itself(
    in_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert main(["run", "--system", "anthropic", "--out", str(tmp_path / "x.jsonl")]) == EXIT_ERROR
    assert main(["calibrate", "--judge", "anthropic"]) == EXIT_ERROR
    err = capsys.readouterr().err
    assert "ANTHROPIC_API_KEY is not set" in err or "'llm' extra" in err


def test_policy_defaults_and_validation(tmp_path: Path) -> None:
    assert load_policy(tmp_path / "absent.toml").min_pass_rate == 0.70
    bad = tmp_path / "bad.toml"
    bad.write_text("[gate]\nmin_pass_rate = 7\n")
    assert main(["gate", "--candidate", "x", "--policy", str(bad)]) == EXIT_ERROR
    unknown = tmp_path / "unknown.toml"
    unknown.write_text("[gate]\nminimum = 0.5\n")
    assert main(["gate", "--candidate", "x", "--policy", str(unknown)]) == EXIT_ERROR


def test_python_dash_m_entry_point(in_repo: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "evalgate", "--help"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0
    assert "calibrate" in done.stdout


def test_charts_render(in_repo: Path, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    baseline = _run(tmp_path, "baseline")
    candidate = _run(tmp_path, "candidate", "--rules-config", "examples/broken_rules.toml")
    outdir = tmp_path / "images"
    code = main(
        [
            "charts",
            "--baseline",
            str(baseline),
            "--candidate",
            str(candidate),
            "--outdir",
            str(outdir),
        ]
    )
    assert code == EXIT_OK
    for name in ("pass-rate-by-intent.png", "blocked-change.png", "interval-width.png"):
        assert (outdir / name).stat().st_size > 10_000
        assert (outdir / name).read_bytes().startswith(b"\x89PNG")


# --- scripts/ci_gate.sh: what the pull-request workflow runs, simulated in a scratch repo ---


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def scratch_repo(root: Path, tmp_path: Path) -> Path:
    if shutil.which("git") is None or shutil.which("bash") is None:
        pytest.skip("needs git and bash")
    repo = tmp_path / "repo"
    for relative in (
        "data/golden.jsonl",
        "systems/rules.toml",
        "evalgate.toml",
        "scripts/ci_gate.sh",
    ):
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, target)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def _ci_gate(repo: Path, **extra_env: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        **extra_env,
    }
    return subprocess.run(
        ["bash", "scripts/ci_gate.sh", "HEAD"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ci_gate_passes_an_unchanged_tree(scratch_repo: Path) -> None:
    done = _ci_gate(scratch_repo)
    assert done.returncode == 0, done.stderr
    report = (scratch_repo / "results/ci/report.md").read_text()
    assert "## Eval gate: PASSED" in report
    assert "Golden set: unchanged against the base (60 cases)." in report


def test_ci_gate_blocks_a_broken_system_change(scratch_repo: Path, root: Path) -> None:
    shutil.copy2(root / "examples/broken_rules.toml", scratch_repo / "systems/rules.toml")
    done = _ci_gate(scratch_repo)
    assert done.returncode == 1, done.stderr
    report = (scratch_repo / "results/ci/report.md").read_text()
    assert "## Eval gate: BLOCKED" in report
    assert "Baseline (base branch)" in report


def test_ci_gate_ignores_a_threshold_loosened_in_the_same_change(
    scratch_repo: Path, root: Path
) -> None:
    shutil.copy2(root / "examples/broken_rules.toml", scratch_repo / "systems/rules.toml")
    (scratch_repo / "evalgate.toml").write_text(
        "[gate]\nmin_pass_rate = 0.0\nmax_drop = 1.0\nalpha = 0.000001\n"
    )
    assert _ci_gate(scratch_repo).returncode == 1, "the policy must come from the base revision"


def test_ci_gate_first_run_has_no_baseline(scratch_repo: Path) -> None:
    _git(scratch_repo, "rm", "-q", "--cached", "systems/rules.toml", "evalgate.toml")
    _git(scratch_repo, "commit", "-q", "-m", "base without a system or policy")
    done = _ci_gate(scratch_repo)
    assert done.returncode == 0, done.stderr
    assert "no baseline run" in (scratch_repo / "results/ci/report.md").read_text()


def test_ci_gate_blocks_a_change_that_deletes_or_rewrites_golden_cases(
    scratch_repo: Path,
) -> None:
    golden = scratch_repo / "data/golden.jsonl"
    rows = golden.read_text().splitlines(keepends=True)
    rows[1] = rows[1].replace("Where is my order?", "Where is my parcel?")
    golden.write_text("".join(rows[:-1]))  # rewrite one case, delete the last
    done = _ci_gate(scratch_repo)
    assert done.returncode == 1, done.stderr
    report = (scratch_repo / "results/ci/report.md").read_text()
    assert "## Eval gate: PASSED" in report, "the gate alone cannot see this"
    assert "- Removed (1): g060" in report
    assert "- Text edited (1): g002" in report
    assert "**Blocked:**" in report


def test_ci_gate_accepts_golden_edits_once_reviewed(scratch_repo: Path) -> None:
    golden = scratch_repo / "data/golden.jsonl"
    golden.write_text("".join(golden.read_text().splitlines(keepends=True)[:-1]))
    done = _ci_gate(scratch_repo, EVALGATE_GOLDEN_REVIEWED="1")
    assert done.returncode == 0, done.stderr
    assert "Accepted because" in (scratch_repo / "results/ci/report.md").read_text()


def test_ci_gate_says_when_the_check_was_re_run(scratch_repo: Path) -> None:
    done = _ci_gate(scratch_repo, GITHUB_RUN_ATTEMPT="3")
    assert done.returncode == 0, done.stderr
    lines = (scratch_repo / "results/ci/report.md").read_text().splitlines()
    assert lines[1] == "## Eval gate: PASSED"
    assert lines[3].startswith("- **Run attempt 3.** This check was re-run.")


def test_ci_gate_is_silent_on_a_first_attempt_that_leaves_the_harness_alone(
    scratch_repo: Path,
) -> None:
    done = _ci_gate(scratch_repo, GITHUB_RUN_ATTEMPT="1")
    assert done.returncode == 0, done.stderr
    report = (scratch_repo / "results/ci/report.md").read_text()
    assert "Run attempt" not in report
    assert "Harness changed" not in report


def test_ci_gate_warns_when_the_change_edits_its_own_grader(scratch_repo: Path) -> None:
    grader = scratch_repo / "src/evalgate/domain/graders.py"
    grader.parent.mkdir(parents=True)
    grader.write_text("# base\n")
    _git(scratch_repo, "add", "-A")
    _git(scratch_repo, "commit", "-q", "-m", "grader")
    grader.write_text("# every case passes now\n")
    done = _ci_gate(scratch_repo)
    assert done.returncode == 0, done.stderr
    report = (scratch_repo / "results/ci/report.md").read_text()
    assert "- **Harness changed in this change:** src/evalgate/domain/graders.py." in report
