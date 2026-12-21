"""Replayable results: regrade and re-run a sample."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from evalgate.adapters.jsonl import load_cases
from evalgate.adapters.rules import RulesSystem, load_rules
from evalgate.app import run_eval, run_verify
from evalgate.domain.verify import compare_rerun, regrade


@pytest.fixture
def setup(root: Path) -> tuple[list, list, RulesSystem]:  # type: ignore[type-arg]
    cases = load_cases(root / "data/golden.jsonl")
    system = RulesSystem(load_rules(root / "systems/rules.toml"))
    return cases, run_eval(system, cases), system


def test_an_honest_file_regrades_cleanly(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, _ = setup
    report = regrade(results, cases)
    assert report.ok
    assert report.checked == 60


def test_a_hand_edited_verdict_is_caught(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, _ = setup
    failing = next(i for i, r in enumerate(results) if not r.passed)
    results[failing] = replace(results[failing], intent_ok=True)
    report = regrade(results, cases)
    assert not report.ok
    assert report.tampered == (results[failing].case_id,)


def test_changed_labels_unknown_and_missing_cases_are_caught(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, _ = setup
    edited = [replace(results[0], expected_intent="other"), replace(results[1], case_id="zzz")]
    report = regrade(edited + results[2:-1], cases)
    assert report.label_mismatch == (results[0].case_id,)
    assert report.unknown_cases == ("zzz",)
    assert set(report.missing_cases) == {results[1].case_id, results[-1].case_id}


def test_rerun_of_a_deterministic_system_reproduces(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, system = setup
    report = run_verify(results, cases, system, sample=15, seed=3)
    assert report.ok
    assert report.rerun is not None
    assert len(report.rerun.sampled) == 15
    assert report.rerun.reproduced.successes == 15


def test_rerun_with_a_different_system_does_not_reproduce(
    setup: tuple,  # type: ignore[type-arg]
    root: Path,
) -> None:
    cases, results, _ = setup
    broken = RulesSystem(load_rules(root / "examples/broken_rules.toml"))
    report = run_verify(results, cases, broken, sample=60)
    assert not report.ok
    assert report.rerun is not None
    assert report.rerun.differed


def test_the_sample_is_seeded(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, system = setup
    one = run_verify(results, cases, system, sample=5, seed=11).rerun
    two = run_verify(results, cases, system, sample=5, seed=11).rerun
    other = run_verify(results, cases, system, sample=5, seed=12).rerun
    assert one is not None
    assert two is not None
    assert other is not None
    assert one.sampled == two.sampled
    assert one.sampled != other.sampled


def test_regrade_only(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, _ = setup
    assert run_verify(results, cases, None).rerun is None


def test_tolerance_for_sampling_systems(setup: tuple) -> None:  # type: ignore[type-arg]
    _, results, _ = setup
    rerun = [replace(results[0], predicted_intent="other"), *results[1:4]]
    assert not compare_rerun(results, rerun).ok
    assert compare_rerun(results, rerun, min_match=0.75).ok


def test_bad_arguments(setup: tuple) -> None:  # type: ignore[type-arg]
    cases, results, system = setup
    with pytest.raises(ValueError, match="sample"):
        run_verify(results, cases, system, sample=0)
    with pytest.raises(ValueError, match="min_match"):
        compare_rerun(results, results, min_match=2.0)
    with pytest.raises(ValueError, match="not in the recorded"):
        compare_rerun(results[:1], results[1:2])
