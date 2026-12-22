"""What a change did to the golden set it is graded on.

The CI gate scores the candidate and the baseline on the pull request's own golden set,
so that a change to the cases is never mistaken for a change to the system. The cost
is that a pull request can delete, relabel or rewrite the cases it fails, and both arms
then look fine. This module lists those edits against the base revision so the gate
can refuse them until someone has looked. Added cases are listed but never blocked:
a larger set cannot hide a regression.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.models import Case


@dataclass(frozen=True, slots=True)
class GoldenDiff:
    """Case ids by kind of change, each in golden-set order.

    ``relabeled`` holds cases whose intent or order number changed (whether or not the
    text did too); ``edited`` holds cases whose text alone changed.
    """

    base_cases: int
    head_cases: int
    added: tuple[str, ...]
    removed: tuple[str, ...]
    relabeled: tuple[str, ...]
    edited: tuple[str, ...]

    @property
    def needs_review(self) -> bool:
        """True when an existing case was removed, relabeled or rewritten."""
        return bool(self.removed or self.relabeled or self.edited)

    @property
    def changed(self) -> bool:
        """True when anything differs from the base, additions included."""
        return self.needs_review or bool(self.added)


def diff_golden(base: Sequence[Case], head: Sequence[Case]) -> GoldenDiff:
    """Compare the base revision's golden set with the head's, case by case."""
    before = {case.id: case for case in base}
    after = {case.id: case for case in head}
    relabeled: list[str] = []
    edited: list[str] = []
    for case in base:
        new = after.get(case.id)
        if new is None:
            continue
        if (new.intent, new.order_number) != (case.intent, case.order_number):
            relabeled.append(case.id)
        elif new.text != case.text:
            edited.append(case.id)
    return GoldenDiff(
        base_cases=len(base),
        head_cases=len(head),
        added=tuple(case.id for case in head if case.id not in before),
        removed=tuple(case.id for case in base if case.id not in after),
        relabeled=tuple(relabeled),
        edited=tuple(edited),
    )
