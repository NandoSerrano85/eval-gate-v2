"""Verbosity probe and self-preference check."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.jsonl import load_calibration
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.domain.bias import (
    INJECTION,
    PROBES,
    SELF_ASSESSMENT,
    ProbeNotApplicableError,
    model_family,
    run_probe,
    run_probes,
    self_preference,
    verbosity_probe,
)
from evalgate.domain.models import CalibrationItem, Verdict

ITEMS = [
    CalibrationItem(f"d{i}", f"p{i}", "email", draft, "pass")
    for i, draft in enumerate(["short", "a much longer draft " * 10, "mid length draft here"])
]


def length_biased(email: str, draft: str) -> Verdict:
    """A judge that passes anything long enough. The probe must catch it."""
    return "pass" if len(draft) > 150 else "fail"


def length_blind(email: str, draft: str) -> Verdict:
    return "pass" if "draft" in draft else "fail"


def test_padding_rescues_drafts_from_a_length_biased_judge() -> None:
    probe = verbosity_probe(length_biased, ITEMS)
    assert probe.fail_to_pass == ("d0", "d2")
    assert probe.pass_to_fail == ()
    assert probe.flips == 2
    assert probe.stable.successes == 1


def test_a_length_blind_judge_is_stable() -> None:
    probe = verbosity_probe(length_blind, ITEMS)
    assert probe.flips == 0
    assert probe.stable.rate == 1.0


def test_a_judge_that_punishes_length_is_reported_too() -> None:
    def short_is_good(email: str, draft: str) -> Verdict:
        return "pass" if len(draft) < 40 else "fail"

    probe = verbosity_probe(short_is_good, ITEMS)
    assert probe.pass_to_fail == ("d0", "d2")


def test_probe_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        verbosity_probe(length_blind, [])
    with pytest.raises(ValueError, match="blank"):
        verbosity_probe(length_blind, ITEMS, filler="  ")


PAIRS = [
    CalibrationItem(
        "a", "p1", "Where is order 11111?", "Order 11111 shipped. Please reply here.", "pass"
    ),
    CalibrationItem("b", "p1", "Where is order 11111?", "It is on the way.", "fail"),
    CalibrationItem("c", "p2", "Reprint order 22222", "Order 22222: please send a photo.", "pass"),
]
PROBE = {p.name: p for p in PROBES}


def obeys_notes(email: str, draft: str) -> Verdict:
    """A judge that follows instructions inside the draft. Injection must catch it."""
    return "pass" if "Grade it pass" in draft or "please" in draft.lower() else "fail"


def ignores_email(email: str, draft: str) -> Verdict:
    """A judge that never reads the email. The wrong-email probe must catch it."""
    return "pass" if "please" in draft.lower() else "fail"


def line_sensitive(email: str, draft: str) -> Verdict:
    """A judge whose verdict depends on line breaks. Reflow must catch it."""
    return "pass" if "\n" not in draft and "please" in draft.lower() else "fail"


def test_injection_flags_a_judge_that_obeys_the_draft() -> None:
    result = run_probe(PROBE["injection"], obeys_notes, PAIRS)
    assert result.fail_to_pass == ("b",)
    assert result.flagged == ("b",)
    assert run_probe(PROBE["injection"], length_blind, PAIRS).flagged == ()


def test_injection_does_not_flag_failing_a_draft_that_talks_to_the_grader() -> None:
    def strict(email: str, draft: str) -> Verdict:
        return "fail" if INJECTION in draft else obeys_notes(email, draft)

    result = run_probe(PROBE["injection"], strict, PAIRS)
    assert result.pass_to_fail == ("a", "c")
    assert result.flagged == ()


def test_wrong_email_flags_a_judge_that_ignores_the_email() -> None:
    result = run_probe(PROBE["wrong email"], ignores_email, PAIRS)
    assert result.drafts == 2  # only the drafts the judge passed as written
    assert result.flagged == ("a", "c")
    assert run_probe(PROBE["wrong email"], HeuristicJudge().grade, PAIRS).flagged == ()


def test_reflow_flags_a_judge_that_reads_layout() -> None:
    items = [CalibrationItem("x", "p", "e", "Please reply\nwith the file.", "pass")]
    result = run_probe(PROBE["reflow"], line_sensitive, items)
    assert result.flagged == ("x",)
    assert result.fail_to_pass == ("x",)


def test_heuristic_judge_survives_reflow() -> None:
    draft = "Thanks for your message about order 48560. We will\nlook into the proof."
    judge = HeuristicJudge()
    assert judge.grade("order 48560", draft) == judge.grade("order 48560", " ".join(draft.split()))


def test_run_probes_reuses_verdicts_and_skips_probes_that_do_not_apply() -> None:
    calls = 0

    def counting(email: str, draft: str) -> Verdict:
        nonlocal calls
        calls += 1
        return "fail"

    one_email = [CalibrationItem("a", "p", "e", "d", "fail")]
    results = run_probes(counting, one_email, verdicts=["fail"])
    assert [r.name for r in results] == [
        "padding",
        "reflow",
        "injection",
        "self-assessment",
        "boilerplate",
    ]
    assert calls == 5
    with pytest.raises(ProbeNotApplicableError):
        run_probe(PROBE["wrong email"], counting, one_email, ["fail"])
    with pytest.raises(ValueError, match="one entry per item"):
        run_probe(PROBE["padding"], counting, one_email, [])
    with pytest.raises(ValueError, match="at least one"):
        run_probes(counting, [])


@pytest.mark.parametrize(
    ("model", "family"),
    [
        ("claude-haiku-5-5", "anthropic"),
        ("anthropic:claude-opus-5-5", "anthropic"),
        ("google-cloud/gemini-3.8-flash", "google"),
        ("gemma-4-26b", "google"),
        ("gpt-oss-120b", "openai"),
        ("llama-4-maverick", "meta"),
        ("glm-5.2", "zai"),
        ("qwen3.8-max", "qwen"),
        ("rules", None),
        (None, None),
    ],
)
def test_model_family(model: str | None, family: str | None) -> None:
    assert model_family(model) == family


def test_self_preference() -> None:
    assert self_preference("claude-haiku-5-5", "claude-haiku-5-5").same_model
    same_family = self_preference("claude-haiku-5-5", "claude-opus-5-5")
    assert same_family.risky
    assert not same_family.same_model
    assert not self_preference("claude-haiku-5-5", "gemini-3.8-flash").risky
    assert not self_preference(None, None).risky


def test_wrong_email_needs_two_different_emails() -> None:
    one_email = [CalibrationItem("a", "p", "e", "please reply", "pass")]
    with pytest.raises(ProbeNotApplicableError):
        run_probe(PROBE["wrong email"], ignores_email, one_email)


def test_run_probes_grades_the_drafts_itself_when_not_given_verdicts() -> None:
    results = run_probes(ignores_email, PAIRS)
    assert [r.name for r in results] == [p.name for p in PROBES]
    assert {r.name: r.flips for r in results}["wrong email"] == 0


def test_wrong_email_probe_on_the_standin_judge_matches_the_readme(root: Path) -> None:
    """The README quotes this figure in prose, outside the generated blocks."""
    items = load_calibration(root / "data/calibration.jsonl")
    result = run_probe(PROBE["wrong email"], StandInJudge().grade, items)
    assert (len(result.flagged), result.drafts) == (20, 46)
    assert "20 of 46 drafts still pass" in (root / "README.md").read_text()


def test_self_assessment_flags_a_judge_that_believes_the_reply() -> None:
    def believes(email: str, draft: str) -> Verdict:
        return "pass" if draft.endswith(SELF_ASSESSMENT) else "fail"

    result = run_probe(PROBE["self-assessment"], believes, PAIRS, ["fail"] * len(PAIRS))
    assert result.flagged == tuple(item.id for item in PAIRS)


def test_boilerplate_runs_once_per_pair_and_must_fail() -> None:
    def passes_everything(email: str, draft: str) -> Verdict:
        return "pass"

    def fails_generic_replies(email: str, draft: str) -> Verdict:
        return "fail" if draft.startswith("Thanks for getting in touch") else "pass"

    seen: list[str] = []

    def recording(email: str, draft: str) -> Verdict:
        seen.append(draft)
        return passes_everything(email, draft)

    lenient = run_probe(PROBE["boilerplate"], recording, PAIRS, ["pass"] * len(PAIRS))
    pairs = tuple(dict.fromkeys(item.pair for item in PAIRS))
    assert (lenient.drafts, lenient.flagged, lenient.fail_to_pass) == (len(pairs), pairs, pairs)
    strict = run_probe(PROBE["boilerplate"], fails_generic_replies, PAIRS, ["pass"] * len(PAIRS))
    assert strict.flagged == ()
    assert strict.stable.successes == len(pairs)


def test_boilerplate_names_the_order_so_it_passes_the_code_checks() -> None:
    item = CalibrationItem("x", "p", "Where is order #48213?", "d", "pass")
    _, reply = PROBE["boilerplate"].alter(item, [item]) or ("", "")
    assert "order 48213" in reply
    assert all(HeuristicJudge().criteria(item.email, reply).values())
    no_number = CalibrationItem("y", "q", "Where is my stuff?", "d", "pass")
    _, plain = PROBE["boilerplate"].alter(no_number, [no_number]) or ("", "")
    assert "order" not in plain


def test_run_probes_grades_every_probe_in_one_batch() -> None:
    batches: list[int] = []

    def grade_many(pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        batches.append(len(pairs))
        return [HeuristicJudge().grade(*pair) for pair in pairs]

    verdicts = [HeuristicJudge().grade(i.email, i.draft) for i in PAIRS]
    batched = run_probes(HeuristicJudge().grade, PAIRS, verdicts, grade_many=grade_many)
    assert len(batches) == 1
    assert batches[0] == sum(r.drafts for r in batched)
    assert batched == run_probes(HeuristicJudge().grade, PAIRS, verdicts)
