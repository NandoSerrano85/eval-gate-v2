"""Blind human review: what a person should label, and how their labels compare.

Two reviews matter before any judge or gate verdict is trusted. Drafts labeled by an AI
need a person's label, given without seeing the AI's: a judge measured against an AI's
labels measures agreement with that AI. And golden cases a system fails need a second
reading, because on small curated sets a large share of remaining failures turn out to
be label errors (the "Platinum" audit).

The sheet a person fills in is shuffled with a fixed seed, so pair mates rarely sit side
by side and the sheet can be rebuilt exactly. It never shows the existing label.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from evalgate.domain.models import CalibrationItem, Case, CaseResult, Verdict
from evalgate.domain.stats import Proportion, cohen_kappa, proportion


class ReviewError(ValueError):
    """A filled-in review sheet that cannot be scored or applied."""


def needs_review(
    calibration: Sequence[CalibrationItem], queue: Sequence[CalibrationItem]
) -> list[CalibrationItem]:
    """Every draft whose label no person has given: unreviewed set rows, then the queue."""
    return [item for item in calibration if item.labeled_by is not None] + list(queue)


def shuffled(items: Sequence[CalibrationItem], seed: int) -> list[CalibrationItem]:
    """A seeded shuffle, so the same seed rebuilds the same sheet."""
    order = list(items)
    random.Random(seed).shuffle(order)
    return order


def shuffled_cases(cases: Sequence[Case], seed: int) -> list[Case]:
    """A seeded shuffle of golden cases, so a reader does not see them in set order."""
    order = list(cases)
    random.Random(seed).shuffle(order)
    return order


@dataclass(frozen=True, slots=True)
class HumanLabel:
    """One label a person wrote on the sheet, with their one-line reason."""

    id: str
    label: Literal["pass", "fail"]
    reason: str


@dataclass(frozen=True, slots=True)
class ReviewScore:
    """A person's labels against the labels the set already has.

    ``agreement`` counts matching labels over every draft the person labeled; ``kappa``
    corrects it for chance. ``disagreements`` holds (id, existing label, human label,
    reason). ``unlabeled`` lists drafts the person left blank.
    """

    agreement: Proportion
    kappa: float
    disagreements: tuple[tuple[str, str, str, str], ...]
    unlabeled: tuple[str, ...]
    missing_reasons: tuple[str, ...]


def score_review(
    existing: Mapping[str, Verdict], human: Sequence[HumanLabel], sheet_ids: Sequence[str]
) -> ReviewScore:
    """Compare a person's labels with the existing ones, draft by draft.

    Raises:
        ReviewError: if a label names a draft the set does not have, or no draft was labeled.
    """
    unknown = sorted(h.id for h in human if h.id not in existing)
    if unknown:
        raise ReviewError(f"labels for drafts the set does not have: {unknown[:5]}")
    if not human:
        raise ReviewError("the sheet has no labels yet; fill in the label column first")
    labeled = {h.id for h in human}
    theirs = [existing[h.id] for h in human]
    ours = [h.label for h in human]
    return ReviewScore(
        agreement=proportion(sum(a == b for a, b in zip(theirs, ours, strict=True)), len(human)),
        kappa=cohen_kappa(theirs, ours),
        disagreements=tuple(
            (h.id, existing[h.id], h.label, h.reason) for h in human if existing[h.id] != h.label
        ),
        unlabeled=tuple(i for i in sheet_ids if i not in labeled),
        missing_reasons=tuple(h.id for h in human if not h.reason.strip()),
    )


@dataclass(frozen=True, slots=True)
class Applied:
    """The calibration set and queue after a review is applied."""

    calibration: list[CalibrationItem]
    queue: list[CalibrationItem]
    reviewed: int
    promoted_pairs: tuple[str, ...]


def apply_review(
    calibration: Sequence[CalibrationItem],
    queue: Sequence[CalibrationItem],
    human: Sequence[HumanLabel],
) -> Applied:
    """Replace unreviewed labels with a person's, and promote fully labeled queue pairs.

    A queue pair joins the calibration set only once both of its drafts carry a person's
    label, because the position-swap check needs whole pairs. Every applied label must
    carry a reason: a label without one cannot be checked later, and criteria drift
    while a person grades.

    Raises:
        ReviewError: if any label to be applied has no reason.
    """
    missing = sorted(h.id for h in human if not h.reason.strip())
    if missing:
        raise ReviewError(f"every label needs a one-line reason; missing on {missing[:5]}")
    by_id = {h.id: h for h in human}

    def relabeled(item: CalibrationItem) -> CalibrationItem:
        h = by_id[item.id]
        return CalibrationItem(item.id, item.pair, item.email, item.draft, h.label, None)

    reviewed = 0
    out_calibration: list[CalibrationItem] = []
    for item in calibration:
        if item.labeled_by is not None and item.id in by_id:
            out_calibration.append(relabeled(item))
            reviewed += 1
        else:
            out_calibration.append(item)
    pairs: dict[str, list[CalibrationItem]] = {}
    for item in queue:
        pairs.setdefault(item.pair, []).append(item)
    done = tuple(p for p, members in pairs.items() if all(m.id in by_id for m in members))
    out_queue = [item for item in queue if item.pair not in done]
    for pair in done:
        out_calibration += [relabeled(item) for item in pairs[pair]]
        reviewed += len(pairs[pair])
    return Applied(out_calibration, out_queue, reviewed, done)


def failing_cases(runs: Sequence[Sequence[CaseResult]], cases: Sequence[Case]) -> list[Case]:
    """Golden cases that failed in any case run of any of the given runs, in set order.

    These are the cases worth a second reading: a wrong label penalises whichever system
    answers correctly, and on a 60-case paired gate one such case moves the rate by
    1.7 points.
    """
    failed = {r.case_id for run in runs for r in run if not r.passed}
    return [case for case in cases if case.id in failed]


@dataclass(frozen=True, slots=True)
class GoldenLabel:
    """A second reader's label for one golden case."""

    id: str
    intent: str
    order_number: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class GoldenAudit:
    """A second reader against the golden labels, on the cases a system failed.

    ``disagreements`` holds (id, field, golden value, second reader's value, reason).
    """

    intent_agreement: Proportion
    disagreements: tuple[tuple[str, str, str, str, str], ...]


def audit_golden(cases: Sequence[Case], labels: Sequence[GoldenLabel]) -> GoldenAudit:
    """Compare a second reader's labels with the golden set.

    A disagreement is a candidate label error, not a verdict: fixing it is a relabel,
    which the golden-set diff in CI blocks until a reviewer accepts it.

    Raises:
        ReviewError: if a label names a case the set does not have, or none was labeled.
    """
    by_id = {case.id: case for case in cases}
    unknown = sorted(label.id for label in labels if label.id not in by_id)
    if unknown:
        raise ReviewError(f"labels for cases the golden set does not have: {unknown[:5]}")
    if not labels:
        raise ReviewError("the sheet has no labels yet; fill in the intent column first")
    found: list[tuple[str, str, str, str, str]] = []
    for label in labels:
        case = by_id[label.id]
        if label.intent != case.intent:
            found.append((label.id, "intent", case.intent, label.intent, label.reason))
        if label.order_number != case.order_number:
            found.append(
                (
                    label.id,
                    "order_number",
                    str(case.order_number),
                    str(label.order_number),
                    label.reason,
                )
            )
    same = sum(label.intent == by_id[label.id].intent for label in labels)
    return GoldenAudit(proportion(same, len(labels)), tuple(found))
