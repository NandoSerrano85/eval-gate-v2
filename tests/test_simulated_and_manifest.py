"""Fault injection and run manifests."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evalgate.adapters import manifest
from evalgate.adapters.recorded import RecordedSystem
from evalgate.adapters.simulated import FaultInjectingSystem, SimulatedCrashError
from evalgate.app import run_eval
from evalgate.domain.models import Case, Prediction

CASES = [Case(f"c{i:03d}", "t", "refund", None) for i in range(200)]


class Always:
    name = "always"

    def predict(self, case_id: str, text: str) -> Prediction:
        return Prediction("refund", None)


def test_rates_are_roughly_honoured_and_seeded() -> None:
    def run(seed: int) -> list[bool]:
        system = FaultInjectingSystem(Always(), flip_rate=0.2, crash_rate=0.1, seed=seed)
        return [r.passed for r in run_eval(system, CASES)]

    first = run(1)
    assert first == run(1), "same seed, same faults"
    assert first != run(2)
    assert 0.6 <= sum(first) / len(first) <= 0.8


def test_crashes_raise_and_flips_change_the_label() -> None:
    crashy = FaultInjectingSystem(Always(), crash_rate=1.0)
    with pytest.raises(SimulatedCrashError):
        crashy.predict("a", "t")
    flippy = FaultInjectingSystem(Always(), flip_rate=1.0)
    assert flippy.predict("a", "t").intent != "refund"
    assert "simulated" in flippy.name


def test_repeats_get_different_draws() -> None:
    system = FaultInjectingSystem(Always(), flip_rate=0.5, seed=0)
    draws = {system.predict("a", "t").intent for _ in range(20)}
    assert len(draws) > 1


def test_rates_are_validated() -> None:
    with pytest.raises(ValueError, match="flip_rate"):
        FaultInjectingSystem(Always(), flip_rate=2.0)


def test_recorded_system_replays_runs_in_order() -> None:
    system = RecordedSystem(
        {("a", 0): Prediction("refund", None), ("a", 1): Prediction("other", None)}
    )
    assert [system.predict("a", "").intent for _ in range(3)] == ["refund", "other", "refund"]


def test_manifest_round_trip_and_golden_check(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text("one\n")
    config = tmp_path / "rules.toml"
    config.write_text("x = 1\n")
    built = manifest.build(system="rules", golden=golden, config=config, repeats=2, cases=1)
    path = manifest.manifest_path(tmp_path / "run.jsonl")
    assert path.name == "run.manifest.json"
    manifest.save(path, built)
    loaded = manifest.load(path)
    assert loaded == built
    manifest.check_golden(loaded, golden)
    golden.write_text("two\n")
    with pytest.raises(manifest.ManifestError, match="changed since this run"):
        manifest.check_golden(loaded, golden)


def test_manifest_errors(tmp_path: Path) -> None:
    with pytest.raises(manifest.ManifestError, match="cannot read"):
        manifest.load(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"nope": 1}')
    with pytest.raises(manifest.ManifestError, match="not a valid manifest"):
        manifest.load(bad)
    with pytest.raises(manifest.ManifestError, match="cannot read"):
        manifest.sha256_file(tmp_path / "missing")
    no_config = manifest.build(system="s", golden=bad, config=None, repeats=1, cases=0)
    assert no_config.config_sha256 is None


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_manifest_records_the_commit_and_uncommitted_changes(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("needs git")
    repo = tmp_path / "repo"
    repo.mkdir()
    golden = repo / "golden.jsonl"
    golden.write_text("one\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    clean = manifest.build(
        system="s",
        golden=golden,
        config=None,
        repeats=1,
        cases=1,
        repo=repo,
        models=["m-2", "m-1", "m-2"],
    )
    assert clean.git_commit is not None
    assert len(clean.git_commit) == 40
    assert clean.git_dirty is False
    assert clean.models == ("m-1", "m-2")
    (repo / "untracked.txt").write_text("results are usually untracked\n")
    assert manifest.git_state(repo) == (clean.git_commit, False)
    golden.write_text("two\n")
    assert manifest.git_state(repo) == (clean.git_commit, True)


def test_manifest_outside_a_repository_has_no_commit(tmp_path: Path) -> None:
    assert manifest.git_state(tmp_path) == (None, None)


def test_older_manifests_still_load(tmp_path: Path) -> None:
    old = {
        "cases": 1,
        "config_path": None,
        "config_sha256": None,
        "evalgate_version": "0.2.0",
        "golden_path": "g",
        "golden_sha256": "a" * 64,
        "repeats": 1,
        "system": "rules",
    }
    path = tmp_path / "old.manifest.json"
    path.write_text(json.dumps(old))
    loaded = manifest.load(path)
    assert (loaded.git_commit, loaded.git_dirty, loaded.models) == (None, None, ())


def test_manifests_from_different_golden_sets_are_refused(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text("one\n")
    first = manifest.build(system="s", golden=golden, config=None, repeats=1, cases=1)
    manifest.check_same_golden(first, first)
    golden.write_text("two\n")
    second = manifest.build(system="s", golden=golden, config=None, repeats=1, cases=1)
    with pytest.raises(manifest.ManifestError, match="different golden sets"):
        manifest.check_same_golden(first, second)
