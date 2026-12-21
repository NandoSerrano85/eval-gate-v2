"""Judge calibration: how far to trust a model-based grader.

A judge is only useful once it has been compared with human labels, and a pairwise
judge only once it has been shown not to favor a position. Both checks live here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evalgate.domain.models import Verdict, Winner
from evalgate.domain.stats import Proportion, cohen_kappa, proportion


@dataclass(frozen=True, slots=True)
class Agreement:
    """Judge-versus-human agreement on pass/fail labels.

    The confusion counts read "human label, judge verdict". ``unknown`` counts the
    drafts the judge declined to grade; they count as disagreements so that a judge
    cannot raise its score by abstaining.
    """

    agreement: Proportion
    kappa: float
    pass_pass: int
    pass_fail: int
    fail_pass: int
    fail_fail: int
    unknown: int
    disagreements: tuple[str, ...]


def judge_agreement(
    ids: Sequence[str], human: Sequence[Verdict], judge: Sequence[Verdict]
) -> Agreement:
    """Compare a judge's verdicts with human labels on the same drafts.

    Raises:
        ValueError: if the inputs differ in length, are empty, or a human label is
            ``unknown`` (a human label must be a decision).
    """
    if not (len(ids) == len(human) == len(judge)):
        raise ValueError("ids, human labels and judge verdicts must have the same length")
    if not ids:
        raise ValueError("calibration needs at least one labeled draft")
    if any(label == "unknown" for label in human):
        raise ValueError("human labels must be 'pass' or 'fail'")
    counts = {("pass", "pass"): 0, ("pass", "fail"): 0, ("fail", "pass"): 0, ("fail", "fail"): 0}
    unknown = 0
    disagreements: list[str] = []
    for item_id, h, j in zip(ids, human, judge, strict=True):
        if j == "unknown":
            unknown += 1
            disagreements.append(item_id)
            continue
        counts[(h, j)] += 1
        if h != j:
            disagreements.append(item_id)
    agreed = counts[("pass", "pass")] + counts[("fail", "fail")]
    return Agreement(
        agreement=proportion(agreed, len(ids)),
        kappa=cohen_kappa(list(human), list(judge)),
        pass_pass=counts[("pass", "pass")],
        pass_fail=counts[("pass", "fail")],
        fail_pass=counts[("fail", "pass")],
        fail_fail=counts[("fail", "fail")],
        unknown=unknown,
        disagreements=tuple(disagreements),
    )


@dataclass(frozen=True, slots=True)
class PositionSwap:
    """Result of asking a pairwise judge the same question in both orders.

    ``consistency`` is the share of pairs where the judge preferred the same draft
    both times. ``first_both`` and ``second_both`` count pairs where the judge picked
    whichever draft sat in that position both times: the signature of position bias.
    """

    consistency: Proportion
    first_both: int
    second_both: int
    inconsistent: tuple[str, ...]


def position_swap(
    pair_ids: Sequence[str], original: Sequence[Winner], swapped: Sequence[Winner]
) -> PositionSwap:
    """Score a position-swap check.

    ``original[i]`` is the judge's winner with drafts in order (A, B); ``swapped[i]``
    is its winner with the same drafts in order (B, A). A consistent judge names the
    opposite position after the swap, or calls a tie both times.

    Raises:
        ValueError: if the inputs differ in length or are empty.
    """
    if not (len(pair_ids) == len(original) == len(swapped)):
        raise ValueError("pair ids and both verdict lists must have the same length")
    if not pair_ids:
        raise ValueError("position-swap check needs at least one pair")
    flip: dict[Winner, Winner] = {"first": "second", "second": "first", "tie": "tie"}
    consistent = first_both = second_both = 0
    inconsistent: list[str] = []
    for pair_id, a, b in zip(pair_ids, original, swapped, strict=True):
        if flip[b] == a:
            consistent += 1
            continue
        inconsistent.append(pair_id)
        if a == b == "first":
            first_both += 1
        elif a == b == "second":
            second_both += 1
    return PositionSwap(
        consistency=proportion(consistent, len(pair_ids)),
        first_both=first_both,
        second_both=second_both,
        inconsistent=tuple(inconsistent),
    )
