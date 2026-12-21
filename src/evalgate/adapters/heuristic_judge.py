"""A rule-based stand-in judge.

It checks the three rubric criteria that code can check (order number, forbidden
promises, a next step) and ignores the two it cannot (whether the reply answers the
actual question, and tone). It exists so the calibration report and the position-swap
check run end to end without an API key. Its disagreements with the human labels show
what a code grader misses, which is the case for adding an LLM judge.
"""

from __future__ import annotations

import re

from evalgate.domain.models import Verdict, Winner

_ORDER_NUMBER = re.compile(r"\b\d{5}\b")

# Phrases match across any whitespace, so the verdict does not depend on where a line
# wraps. The reflow probe in ``domain/bias.py`` caught the earlier single-space form.
_PROMISES = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bguarantee",
        r"\bwill\s+(?:arrive|be\s+delivered|be\s+there|ship)\s+(?:by|on|today|tomorrow)\b",
        r"\brefund\s+(?:has\s+been|is|was)\s+(?:issued|approved|processed)\b",
        r"\bwe(?:'ll|\s+will)\s+(?:reprint|refund|remake|redo)\b",
    )
)

_NEXT_STEPS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bplease\s+(?:reply|send|give|check)\b",
        r"\breply\s+(?:here|with)\b",
        r"\bwe(?:'ll|\s+will)\s+(?:email|follow\s+up|send|update|confirm|open|look|review|swap)\b",
        r"\byou\s+can\s+expect\b",
    )
)


class HeuristicJudge:
    """Deterministic judge covering three of the five rubric criteria."""

    name = "heuristic-stand-in"

    def criteria(self, email: str, draft: str) -> dict[str, bool]:
        """Evaluate each checkable criterion; the keys are stable and used in reports."""
        email_numbers = set(_ORDER_NUMBER.findall(email))
        draft_numbers = set(_ORDER_NUMBER.findall(draft))
        if email_numbers:
            order_ok = bool(draft_numbers) and draft_numbers <= email_numbers
        else:
            order_ok = not draft_numbers
        return {
            "order_number": order_ok,
            "no_promises": not any(p.search(draft) for p in _PROMISES),
            "next_step": any(p.search(draft) for p in _NEXT_STEPS),
        }

    def grade(self, email: str, draft: str) -> Verdict:
        """Pass only when every checkable criterion holds."""
        return "pass" if all(self.criteria(email, draft).values()) else "fail"

    def compare(self, email: str, first: str, second: str) -> Winner:
        """Prefer the draft that satisfies more criteria; equal counts are a tie.

        The score of a draft does not depend on where it sits, so this judge is
        order-independent by construction.
        """
        first_score = sum(self.criteria(email, first).values())
        second_score = sum(self.criteria(email, second).values())
        if first_score == second_score:
            return "tie"
        return "first" if first_score > second_score else "second"
