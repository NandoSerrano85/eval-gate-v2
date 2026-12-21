"""Run manifests: record what produced a results file, so it can be checked later.

A manifest sits next to a results file (``run.jsonl`` -> ``run.manifest.json``) and
holds SHA-256 hashes of the golden set and the system configuration (the rules file or
the prompt), the system name, the number of repeats, the package version, the git commit
of the working tree and whether it had uncommitted changes, and the model ids that
actually answered. ``evalgate verify`` refuses a results file whose golden-set hash no
longer matches, and ``evalgate gate`` refuses to compare two runs measured on different
golden sets: a score measured on a different set of cases is not the score of this set.

Model ids are the ones the provider reported, so a moving alias that resolved to a new
snapshot shows up as a changed id even when the configuration did not change.

Timestamps are left out on purpose so that two runs of a deterministic system produce
byte-identical manifests.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from evalgate import __version__


class ManifestError(ValueError):
    """The manifest is missing, malformed, or does not match the files it describes."""


@dataclass(frozen=True, slots=True)
class Manifest:
    """What produced one results file."""

    evalgate_version: str
    system: str
    golden_path: str
    golden_sha256: str
    config_path: str | None
    config_sha256: str | None
    repeats: int
    cases: int
    # Added in manifest v3; absent from older manifests, which still load.
    git_commit: str | None = None
    git_dirty: bool | None = None
    models: tuple[str, ...] = ()
    # Predictions answered from the cache instead of the system; 0 for a fresh run.
    cached: int = 0


def git_state(directory: Path) -> tuple[str | None, bool | None]:
    """Commit and uncommitted-changes flag of the repository holding ``directory``.

    Untracked files are ignored (results files usually are). Returns ``(None, None)``
    outside a git repository or when git is not installed.
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None, None
    return commit or None, bool(status.strip())


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read file ({exc.strerror})") from exc


def manifest_path(results_path: Path) -> Path:
    """``results/run.jsonl`` -> ``results/run.manifest.json``."""
    return results_path.with_name(results_path.stem + ".manifest.json")


def build(
    *,
    system: str,
    golden: Path,
    config: Path | None,
    repeats: int,
    cases: int,
    models: Sequence[str] = (),
    repo: Path | None = None,
    cached: int = 0,
) -> Manifest:
    """Hash the inputs of a run and record the commit it ran at.

    ``repo`` is the directory whose git commit is recorded (default: the current
    directory). ``models`` are the model ids that answered during the run, and
    ``cached`` the predictions replayed from the cache.
    """
    commit, dirty = git_state(repo if repo is not None else Path.cwd())
    return Manifest(
        evalgate_version=__version__,
        system=system,
        golden_path=golden.as_posix(),
        golden_sha256=sha256_file(golden),
        config_path=config.as_posix() if config else None,
        config_sha256=sha256_file(config) if config else None,
        repeats=repeats,
        cases=cases,
        git_commit=commit,
        git_dirty=dirty,
        models=tuple(sorted(set(models))),
        cached=cached,
    )


def save(path: Path, manifest: Manifest) -> None:
    """Write a manifest as stable, sorted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n", "utf-8")


def load(path: Path) -> Manifest:
    """Read a manifest.

    Raises:
        ManifestError: if the file is missing or does not hold a manifest.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("models"), list):
            raw["models"] = tuple(raw["models"])
        return Manifest(**raw)
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read manifest ({exc.strerror})") from exc
    except (json.JSONDecodeError, TypeError) as exc:
        raise ManifestError(f"{path}: not a valid manifest ({exc})") from exc


def check_same_golden(baseline: Manifest, candidate: Manifest) -> None:
    """Raise if two runs were measured on different golden sets.

    Raises:
        ManifestError: on a hash mismatch.
    """
    if baseline.golden_sha256 != candidate.golden_sha256:
        raise ManifestError(
            "the baseline and candidate were run on different golden sets "
            f"(baseline {baseline.golden_sha256[:12]}, candidate "
            f"{candidate.golden_sha256[:12]}); re-run both on the same set"
        )


def check_golden(manifest: Manifest, golden: Path) -> None:
    """Raise if the golden set changed since the run.

    Raises:
        ManifestError: on a hash mismatch.
    """
    actual = sha256_file(golden)
    if actual != manifest.golden_sha256:
        raise ManifestError(
            f"golden set {golden} changed since this run "
            f"(manifest {manifest.golden_sha256[:12]}, now {actual[:12]}); re-run the eval"
        )
