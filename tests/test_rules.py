from __future__ import annotations

from pathlib import Path

import pytest

from evalgate.adapters.recorded import RecordedSystem
from evalgate.adapters.rules import RulesConfigError, RulesSystem, load_rules
from evalgate.domain.models import Prediction

CONFIG = """
default_intent = "other"
priority = ["refund", "order_status"]
[order_number]
patterns = ['order\\s*#?(\\d{5})', '\\b(\\d{5})\\b']
[intents.refund]
keywords = ["refund", "money back"]
[intents.order_status]
keywords = ["tracking", "ship", "art"]
"""


def _system(tmp_path: Path, text: str = CONFIG) -> RulesSystem:
    path = tmp_path / "rules.toml"
    path.write_text(text)
    return RulesSystem(load_rules(path))


def test_most_keyword_hits_wins(tmp_path: Path) -> None:
    prediction = _system(tmp_path).predict(
        "x", "No tracking yet. Has it shipped? No refund needed."
    )
    assert prediction.intent == "order_status"


def test_ties_follow_priority(tmp_path: Path) -> None:
    assert _system(tmp_path).predict("x", "Refund or tracking?").intent == "refund"


def test_no_hits_means_default(tmp_path: Path) -> None:
    assert _system(tmp_path).predict("x", "Do you sell mugs?") == Prediction("other", None)


def test_keywords_match_at_word_start_only(tmp_path: Path) -> None:
    system = _system(tmp_path)
    assert system.predict("x", "Shipping question").intent == "order_status"
    assert system.predict("x", "When does the party start?").intent == "other"


def test_matching_is_case_insensitive(tmp_path: Path) -> None:
    assert _system(tmp_path).predict("x", "REFUND PLEASE").intent == "refund"


def test_first_order_pattern_wins_over_fallback(tmp_path: Path) -> None:
    prediction = _system(tmp_path).predict("x", "Zip 33065. Order #46689 is late.")
    assert prediction.order_number == "46689"


def test_fallback_pattern_and_no_number(tmp_path: Path) -> None:
    system = _system(tmp_path)
    assert system.predict("x", "About 47002, any news?").order_number == "47002"
    assert system.predict("x", "I ordered 25 wraps").order_number is None


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not = [toml", "invalid TOML"),
        ('default_intent = "complaint"', "unknown intent"),
        ('priority = []\n[intents.refund]\nkeywords = ["x"]', "missing from 'priority'"),
        ("[order_number]\npatterns = ['(']", "bad order-number pattern"),
        ("[order_number]\npatterns = ['\\d+']", "exactly one capture group"),
    ],
)
def test_load_rules_rejects_bad_config(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(RulesConfigError, match=message):
        _system(tmp_path, text)


def test_load_rules_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RulesConfigError, match="cannot read"):
        load_rules(tmp_path / "missing.toml")


def test_recorded_system_replays_and_reports_gaps() -> None:
    system = RecordedSystem({("a", 0): Prediction("refund", "48213")})
    assert system.predict("a", "ignored") == Prediction("refund", "48213")
    missing = system.predict("b", "ignored")
    assert missing.intent is None
    assert missing.error == "no recorded prediction"
