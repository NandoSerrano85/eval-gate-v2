from __future__ import annotations

from conftest import make_result, make_run

from evalgate.adapters import reporting
from evalgate.app import CalibrationReport
from evalgate.domain.calibration import judge_agreement, position_swap
from evalgate.domain.gate import GatePolicy, decide


def test_run_summary_states_n_beside_every_rate() -> None:
    run = [make_result("a"), make_result("b", intent_ok=False)]
    text = reporting.run_summary("demo", run)
    assert "System: `demo`. Cases: 2." in text
    assert "| All graders (case passes) | 1 | 2 | 50.0% |" in text
    assert "| `refund` | 1 | 2 | 50.0% |" in text
    assert "Failing cases (1):" in text
    assert "| b | `wrong_intent` | `refund` | `other` | 12345 | 12345 |" in text


def test_run_summary_omits_the_failure_table_when_all_pass() -> None:
    assert "Failing cases" not in reporting.run_summary("demo", [make_result("a")])


def test_gate_report_lists_reasons_and_changed_cases() -> None:
    baseline = make_run([True, True, True, False])
    candidate = make_run([False, False, True, True])
    text = reporting.gate_report(decide(candidate, baseline, GatePolicy()))
    assert text.startswith(reporting.GATE_MARKER)
    assert "## Eval gate: BLOCKED" in text
    assert "- Blocked because pass rate 50.0% (n=4) is below the floor 70.0%." in text
    assert "Newly failing: c000, c001" in text
    assert "Newly passing: c003" in text
    assert "Change in pass rate: -25.0 points." in text


def test_gate_report_for_a_clean_pass_has_no_bullets() -> None:
    run = make_run([True, True])
    text = reporting.gate_report(decide(run, run, GatePolicy()))
    assert "## Eval gate: PASSED" in text
    assert not any(line.startswith("- ") for line in text.splitlines())


def test_calibration_report_states_sample_sizes() -> None:
    agreement = judge_agreement(
        ["a", "b", "c"], ["pass", "fail", "fail"], ["pass", "pass", "unknown"]
    )
    swap = position_swap(["p1", "p2"], ["first", "first"], ["second", "first"])
    text = reporting.calibration_report(CalibrationReport("demo-judge", agreement, swap))
    assert "Judge-human agreement: 33.3% (1 of 3;" in text
    assert "| Human: fail | 1 | 0 |" in text
    assert "unknown on 1 drafts" in text
    assert "Disagreements: b, c" in text
    assert "Position-swap consistency: 50.0% (1 of 2 pairs;" in text
    assert "Inconsistent pairs: p2" in text


def test_self_preference_lines() -> None:
    from evalgate.domain.bias import self_preference

    risky = reporting.self_preference_lines(self_preference("claude-a", "claude-a"))
    assert "the same model." in risky[0]
    family = reporting.self_preference_lines(self_preference("claude-a", "claude-b"))
    assert "the same model family" in family[0]


def test_cost_lines_with_model_calls() -> None:
    from dataclasses import replace

    from evalgate.domain.cost import summarize_cost
    from evalgate.domain.models import Usage

    run = [replace(make_result("a"), usage=Usage(calls=2, input_tokens=1000, cost_usd=0.5))]
    text = reporting.cost_lines(summarize_cost(run))[0]
    assert "2 model calls" in text
    assert "$0.5000 in total" in text


def test_summary_mentions_crashes() -> None:
    from dataclasses import replace

    run = [replace(make_result("a"), intent_ok=False, predicted_intent=None, error="crash: X: y")]
    text = reporting.run_summary("demo", run)
    assert "Crashes and timeouts: 1 of 1 case runs" in text
    assert "`crash`" in text
