"""A rule-based stand-in for the open-ended half of the rubric.

The hybrid grader sends a judge only the criteria code cannot check: does the reply
respond to what was asked (rubric item 1), and is it courteous without blaming the
customer (rubric item 5). In production that judge is a model. This stand-in exists so
the hybrid pipeline runs end to end offline with no API key. It approximates item 1 by
topic keywords and item 5 by a short list of blaming phrases, and it is a much weaker
judge than a model would be. Its numbers show the pipeline working, not judge quality.
"""

from __future__ import annotations

import re

from evalgate.domain.models import Verdict, Winner

# Topic groups for rubric item 1. An email can raise more than one topic; a reply must
# address at least one topic the email raised.
TOPICS: dict[str, tuple[str, ...]] = {
    "status": ("track", "ship", "deliver", "arriv", "transit", "carrier", "package", "usps"),
    "artwork": ("file", "png", "artwork", "design", "proof", "mirror", "blurry", "resolution"),
    "reprint": ("reprint", "damaged", "defect", "line", "crooked", "peel", "redo", "remake"),
    "refund": ("refund", "credit", "money back", "charge", "cancel"),
}

_BLAME = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bon you\b",
        r"\byour (?:own )?fault\b",
        r"\byou should have\b",
        r"\bif you really think\b",
        r"\buser error\b",
    )
)


def _topics(text: str) -> set[str]:
    lowered = text.lower()
    return {
        name
        for name, words in TOPICS.items()
        if any(re.search(rf"\b{re.escape(w)}", lowered) for w in words)
    }


class StandInJudge:
    """Approximates rubric items 1 (relevance) and 5 (courtesy) with keyword rules."""

    name = "standin-relevance-courtesy"
    model: str | None = None

    def criteria(self, email: str, draft: str) -> dict[str, bool]:
        """Evaluate the two open-ended criteria this stand-in approximates."""
        asked = _topics(email)
        answered = _topics(draft)
        relevant = not asked or bool(asked & answered)
        courteous = not any(p.search(draft) for p in _BLAME)
        return {"answers_the_question": relevant, "courteous": courteous}

    def grade(self, email: str, draft: str) -> Verdict:
        """Pass when both approximated criteria hold."""
        return "pass" if all(self.criteria(email, draft).values()) else "fail"

    def compare(self, email: str, first: str, second: str) -> Winner:
        """Prefer the draft meeting more criteria; equal counts tie. Order-independent."""
        a = sum(self.criteria(email, first).values())
        b = sum(self.criteria(email, second).values())
        if a == b:
            return "tie"
        return "first" if a > b else "second"
