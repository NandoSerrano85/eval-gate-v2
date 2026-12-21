"""A keyword-rule classifier: the offline system under test.

It exists so the whole harness, including the CI gate, runs with no API key and gives
the same answer every time. It is a deliberately plain baseline, not a good classifier;
its configuration file plays the role a prompt plays for an LLM system, and a pull
request that edits it is what the gate evaluates.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from evalgate.domain.models import INTENTS, Prediction


class RulesConfigError(ValueError):
    """The rules file is missing, malformed, or names an unknown intent."""


@dataclass(frozen=True, slots=True)
class RulesConfig:
    """Parsed rules: keyword lists per intent, a tie-break order and order-number patterns."""

    keywords: dict[str, tuple[re.Pattern[str], ...]]
    priority: tuple[str, ...]
    default_intent: str
    order_patterns: tuple[re.Pattern[str], ...]


def _compile_keyword(keyword: str) -> re.Pattern[str]:
    # Match at a word start so "ship" finds "shipped" but "art" does not find "start".
    return re.compile(r"\b" + re.escape(keyword.lower()))


def load_rules(path: Path) -> RulesConfig:
    """Load and validate a rules file.

    Raises:
        RulesConfigError: if the file cannot be read or parsed, an intent is not in
            the label set, a pattern does not compile, or a pattern lacks exactly one
            capture group.
    """
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RulesConfigError(f"{path}: cannot read file ({exc.strerror})") from exc
    except tomllib.TOMLDecodeError as exc:
        raise RulesConfigError(f"{path}: invalid TOML ({exc})") from exc

    default_intent = raw.get("default_intent", "other")
    priority = tuple(raw.get("priority", ()))
    intents = raw.get("intents", {})
    for name in (default_intent, *priority, *intents):
        if name not in INTENTS:
            raise RulesConfigError(f"{path}: unknown intent '{name}'")
    missing = [name for name in intents if name not in priority]
    if missing:
        raise RulesConfigError(f"{path}: intents missing from 'priority': {missing}")

    keywords = {
        name: tuple(_compile_keyword(k) for k in section.get("keywords", ()))
        for name, section in intents.items()
    }
    order_patterns: list[re.Pattern[str]] = []
    for source in raw.get("order_number", {}).get("patterns", ()):
        try:
            pattern = re.compile(source, re.IGNORECASE)
        except re.error as exc:
            raise RulesConfigError(f"{path}: bad order-number pattern {source!r} ({exc})") from exc
        if pattern.groups != 1:
            raise RulesConfigError(
                f"{path}: order-number pattern {source!r} needs exactly one capture group"
            )
        order_patterns.append(pattern)
    return RulesConfig(
        keywords=keywords,
        priority=priority,
        default_intent=default_intent,
        order_patterns=tuple(order_patterns),
    )


class RulesSystem:
    """Classify by counting keyword hits; extract the order number by regular expression."""

    def __init__(self, config: RulesConfig, name: str = "rules") -> None:
        self._config = config
        self.name = name

    def predict(self, case_id: str, text: str) -> Prediction:
        """Return the intent with the most keyword hits, ties broken by ``priority``."""
        lowered = text.lower()
        best_intent = self._config.default_intent
        best_score = 0
        for intent in self._config.priority:
            score = sum(
                1 for pattern in self._config.keywords.get(intent, ()) if pattern.search(lowered)
            )
            if score > best_score:
                best_intent, best_score = intent, score
        order_number: str | None = None
        for pattern in self._config.order_patterns:
            match = pattern.search(text)
            if match:
                order_number = match.group(1)
                break
        return Prediction(intent=best_intent, order_number=order_number)
