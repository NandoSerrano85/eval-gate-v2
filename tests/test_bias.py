"""Verbosity probe and self-preference check."""

from __future__ import annotations

import pytest

from evalgate.domain.bias import model_family, self_preference, verbosity_probe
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
