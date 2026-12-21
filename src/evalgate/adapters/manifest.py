"""Run manifests: record what produced a results file, so it can be checked later.

A manifest sits next to a results file (``run.jsonl`` -> ``run.manifest.json``) and
holds SHA-256 hashes of the golden set and the system configuration, the system name,
the number of repeats, and the package version. ``evalgate verify`` refuses a results
file whose golden-set hash no longer matches: a score measured on a different set of
cases is not the score of this set.

Timestamps are left out on purpose so that two runs of a deterministic system produce
byte-identical manifests.
"""

from __future__ import annotations

import hashlib
import json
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


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read file ({exc.strerror})") from exc


def manifest_path(results_path: Path) -> Path:
    """``results/run.jsonl`` -> ``results/run.manifest.json``."""
    return results_path.with_name(results_path.stem + ".manifest.json")


def build(*, system: str, golden: Path, config: Path | None, repeats: int, cases: int) -> Manifest:
    """Hash the inputs of a run."""
    return Manifest(
        evalgate_version=__version__,
        system=system,
        golden_path=golden.as_posix(),
        golden_sha256=sha256_file(golden),
        config_path=config.as_posix() if config else None,
        config_sha256=sha256_file(config) if config else None,
        repeats=repeats,
        cases=cases,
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
        return Manifest(**raw)
    except OSError as exc:
        raise ManifestError(f"{path}: cannot read manifest ({exc.strerror})") from exc
    except (json.JSONDecodeError, TypeError) as exc:
        raise ManifestError(f"{path}: not a valid manifest ({exc})") from exc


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
