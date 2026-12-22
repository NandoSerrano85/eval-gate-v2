"""A judge you configure per use case and calibrate against your own labels.

A rubric is a list of criteria. Each criterion scores a draft between 0 and 1 (a code
check scores 0 or 1; a model criterion can score anything in between). The judge then:

1. fails the draft if any **required** criterion scores below 0.5, otherwise
2. takes the **weighted mean** of the criterion scores, and
3. passes the draft if that mean reaches the **threshold**.

Calibration chooses the threshold (and, optionally, the weights) from drafts a person
has labeled, by minimizing the cost of the judge's mistakes. The two mistakes rarely
cost the same: passing a bad reply sends it to a customer, failing a good one costs a
second look. ``cost_false_pass`` and ``cost_false_fail`` say how much each one costs.

The fit is checked out of sample. Drafts are split into folds by *group* (drafts written
for the same email share a group), the judge is fitted on the other folds and scored on
the held-out one, and the held-out numbers decide whether the judge is **licensed** to
block anything. In-sample numbers are reported too, and are always at least as good.

This module is pure: criterion scores come in already computed, so a model criterion is
called once per draft however many fits the calibration runs.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from evalgate.domain.calibration import Agreement, judge_agreement
from evalgate.domain.models import Verdict
from evalgate.domain.stats import Proportion, proportion

FitMode = Literal["threshold", "threshold+weights"]

WEIGHT_GRID: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0)
MAX_CRITERIA_FOR_WEIGHT_FIT = 7
REQUIRED_BAR = 0.5


class RubricError(ValueError):
    """The rubric or the data cannot support what was asked of it."""


@dataclass(frozen=True, slots=True)
class CriterionSpec:
    """How one criterion takes part in the verdict. How it is *scored* lives in adapters."""

    id: str
    weight: float = 1.0
    required: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise RubricError("a criterion needs an id")
        if self.weight < 0:
            raise RubricError(f"criterion {self.id!r}: weight must be >= 0")


@dataclass(frozen=True, slots=True)
class CalibrationPolicy:
    """What a calibration optimizes and what it must reach to be licensed."""

    cost_false_pass: float = 3.0
    cost_false_fail: float = 1.0
    fit: FitMode = "threshold"
    folds: int = 5
    seed: int = 0
    min_cv_kappa: float = 0.6
    min_cv_agreement: float = 0.8
    max_cv_false_pass_rate: float = 1.0

    def __post_init__(self) -> None:
        if self.cost_false_pass < 0 or self.cost_false_fail < 0:
            raise RubricError("costs must be >= 0")
        if self.cost_false_pass == 0 and self.cost_false_fail == 0:
            raise RubricError("at least one cost must be positive")
        if self.fit not in ("threshold", "threshold+weights"):
            raise RubricError(f"fit must be 'threshold' or 'threshold+weights', got {self.fit!r}")
        if self.folds < 2:
            raise RubricError("folds must be >= 2")
        if not -1.0 <= self.min_cv_kappa <= 1.0:
            raise RubricError("min_cv_kappa must be in [-1, 1]")
        for name in ("min_cv_agreement", "max_cv_false_pass_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise RubricError(f"{name} must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class Rubric:
    """A named list of criteria plus the calibration policy for one use case."""

    name: str
    criteria: tuple[CriterionSpec, ...]
    policy: CalibrationPolicy = field(default_factory=CalibrationPolicy)

    def __post_init__(self) -> None:
        if not self.criteria:
            raise RubricError("a rubric needs at least one criterion")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise RubricError(f"duplicate criterion ids in {ids}")

    @property
    def ids(self) -> tuple[str, ...]:
        """Criterion ids in declaration order."""
        return tuple(c.id for c in self.criteria)

    def default_weights(self) -> dict[str, float]:
        """The weights written in the rubric."""
        return {c.id: c.weight for c in self.criteria}


@dataclass(frozen=True, slots=True)
class JudgeParams:
    """The fitted part of a judge: the threshold and the weights."""

    threshold: float
    weights: Mapping[str, float]


Scores = Mapping[str, float | None]


def combine(rubric: Rubric, scores: Scores, params: JudgeParams) -> tuple[float | None, Verdict]:
    """Turn criterion scores into a weighted score and a verdict.

    Returns ``(None, "unknown")`` when any criterion could not be scored (for example a
    model gave unusable output). An unknown is never rounded to a pass or a fail.

    Raises:
        RubricError: if a criterion of the rubric is missing from ``scores``.
    """
    missing = [cid for cid in rubric.ids if cid not in scores]
    if missing:
        raise RubricError(f"no score for criteria {missing}")
    if any(scores[cid] is None for cid in rubric.ids):
        return None, "unknown"
    values = {cid: float(scores[cid]) for cid in rubric.ids}  # type: ignore[arg-type]
    total_weight = sum(params.weights.get(cid, 0.0) for cid in rubric.ids)
    if total_weight > 0:
        score = sum(values[cid] * params.weights.get(cid, 0.0) for cid in rubric.ids) / total_weight
    else:
        score = 1.0
    if any(c.required and values[c.id] < REQUIRED_BAR for c in rubric.criteria):
        return score, "fail"
    return score, "pass" if score >= params.threshold else "fail"


@dataclass(frozen=True, slots=True)
class LabeledScores:
    """One labeled draft with its criterion scores, ready for calibration."""

    item_id: str
    group: str
    human_label: Literal["pass", "fail"]
    scores: Scores


@dataclass(frozen=True, slots=True)
class Outcome:
    """Confusion counts and the cost they add up to."""

    false_pass: int
    false_fail: int
    true_pass: int
    true_fail: int
    unknown: int
    cost: float

    @property
    def n(self) -> int:
        """Drafts counted."""
        return self.false_pass + self.false_fail + self.true_pass + self.true_fail + self.unknown


def _outcome(
    rubric: Rubric, items: Sequence[LabeledScores], params: JudgeParams
) -> tuple[Outcome, list[Verdict]]:
    p = rubric.policy
    fp = ff = tp = tf = unknown = 0
    verdicts: list[Verdict] = []
    for item in items:
        _, verdict = combine(rubric, item.scores, params)
        verdicts.append(verdict)
        if verdict == "unknown":
            unknown += 1
        elif verdict == "pass":
            if item.human_label == "pass":
                tp += 1
            else:
                fp += 1
        elif item.human_label == "pass":
            ff += 1
        else:
            tf += 1
    # An unknown is charged as the costlier mistake, so abstaining never pays.
    cost = (
        fp * p.cost_false_pass
        + ff * p.cost_false_fail
        + unknown * max(p.cost_false_pass, p.cost_false_fail)
    )
    return Outcome(fp, ff, tp, tf, unknown, cost), verdicts


def _weight_options(rubric: Rubric) -> list[dict[str, float]]:
    if rubric.policy.fit == "threshold":
        return [rubric.default_weights()]
    if len(rubric.criteria) > MAX_CRITERIA_FOR_WEIGHT_FIT:
        raise RubricError(
            f"weight fitting supports at most {MAX_CRITERIA_FOR_WEIGHT_FIT} criteria; "
            "fit the threshold only, or merge criteria"
        )
    options = []
    for combo in itertools.product(WEIGHT_GRID, repeat=len(rubric.criteria)):
        if sum(combo) == 0:
            continue
        options.append(dict(zip(rubric.ids, combo, strict=True)))
    return options


def fit(rubric: Rubric, items: Sequence[LabeledScores]) -> tuple[JudgeParams, Outcome]:
    """Choose the parameters with the lowest cost on ``items``.

    Ties are broken, in order, by higher kappa; then toward the *safer* threshold (the
    stricter one when a false pass costs more, the more lenient one when a false fail
    costs more, the one nearest 0.5 when they cost the same), because a threshold that
    fits the training drafts no worse should err on the side of the cheaper mistake on
    drafts it has not seen; then by the weights nearest the rubric's own. The result is
    deterministic and does not wander from what the author wrote without a reason.

    The search gives the same answer as calling :func:`combine` for every candidate, but
    precomputes what does not depend on the parameters, and computes kappa only for
    candidates that tie the best cost so far.

    Raises:
        RubricError: if ``items`` is empty or a draft is missing a criterion score.
    """
    if not items:
        raise RubricError("calibration needs at least one labeled draft")
    defaults = rubric.default_weights()
    p = rubric.policy
    worst = max(p.cost_false_pass, p.cost_false_fail)

    def lean(threshold: float) -> float:
        if p.cost_false_pass > p.cost_false_fail:
            return -threshold
        if p.cost_false_fail > p.cost_false_pass:
            return threshold
        return abs(threshold - 0.5)

    ids = rubric.ids
    required = [c.required for c in rubric.criteria]
    prepared: list[tuple[bool, bool, tuple[float, ...] | None]] = []
    for item in items:
        missing = [cid for cid in ids if cid not in item.scores]
        if missing:
            raise RubricError(f"no score for criteria {missing}")
        raw = [item.scores[cid] for cid in ids]
        if any(v is None for v in raw):
            prepared.append((item.human_label == "pass", False, None))
            continue
        values = tuple(float(v) for v in raw)  # type: ignore[arg-type]
        gated = any(r and v < REQUIRED_BAR for r, v in zip(required, values, strict=True))
        prepared.append((item.human_label == "pass", gated, values))

    best_key: tuple[float, float, float, float] | None = None
    best: tuple[JudgeParams, Outcome] | None = None
    for weights in _weight_options(rubric):
        w = [weights[cid] for cid in ids]
        total = sum(w)
        distance = sum(abs(weights[cid] - defaults[cid]) for cid in ids)
        scored: list[float | None] = []
        for _, _, vector in prepared:
            if vector is None:
                scored.append(None)
            elif total > 0:
                scored.append(sum(v * x for v, x in zip(vector, w, strict=True)) / total)
            else:
                scored.append(1.0)
        for threshold in _candidate_thresholds(scored):
            fp = ff = tp = tf = unknown = 0
            verdicts: list[Verdict] = []
            for (human_pass, gated, _), score in zip(prepared, scored, strict=True):
                if score is None:
                    unknown += 1
                    verdicts.append("unknown")
                    continue
                passed = not gated and score >= threshold
                verdicts.append("pass" if passed else "fail")
                if passed:
                    tp, fp = (tp + 1, fp) if human_pass else (tp, fp + 1)
                else:
                    ff, tf = (ff + 1, tf) if human_pass else (ff, tf + 1)
            cost = fp * p.cost_false_pass + ff * p.cost_false_fail + unknown * worst
            if best_key is not None and cost > best_key[0]:
                continue
            key = (cost, -_kappa(items, verdicts), lean(threshold), distance)
            if best_key is None or key < best_key:
                best_key = key
                best = (
                    JudgeParams(threshold=threshold, weights=weights),
                    Outcome(fp, ff, tp, tf, unknown, cost),
                )
    assert best is not None
    return best


def _candidate_thresholds(scores: Sequence[float | None]) -> list[float]:
    """Every threshold that can change a verdict: midpoints between distinct scores."""
    values = sorted({s for s in scores if s is not None})
    if not values:
        return [0.5]
    candidates = [values[0] - 1e-9]
    candidates += [(a + b) / 2 for a, b in itertools.pairwise(values)]
    candidates.append(values[-1] + 1e-9)
    return [min(1.0, max(0.0, t)) for t in candidates]


def _kappa(items: Sequence[LabeledScores], verdicts: Sequence[Verdict]) -> float:
    agreement = judge_agreement(
        [i.item_id for i in items], [i.human_label for i in items], list(verdicts)
    )
    return agreement.kappa


def grouped_folds(items: Sequence[LabeledScores], k: int, seed: int) -> list[list[int]]:
    """Split item indexes into ``k`` folds so that no group spans two folds.

    Raises:
        RubricError: if there are fewer groups than folds.
    """
    groups = sorted({item.group for item in items})
    if len(groups) < k:
        raise RubricError(f"{len(groups)} groups cannot fill {k} folds; lower 'folds'")
    random.Random(seed).shuffle(groups)
    fold_of = {group: i % k for i, group in enumerate(groups)}
    folds: list[list[int]] = [[] for _ in range(k)]
    for index, item in enumerate(items):
        folds[fold_of[item.group]].append(index)
    return folds


@dataclass(frozen=True, slots=True)
class CriterionDiagnostic:
    """How well one criterion on its own (score >= 0.5 means pass) matches the human label.

    A criterion that checks one narrow thing has low kappa on its own, because it catches
    only some of the bad drafts. What matters is ``wrongly_fails``: drafts a person
    passed that this criterion fails. A criterion with many of those is wrong or too
    strict, and no threshold can fix it.
    """

    id: str
    agreement: Proportion
    kappa: float
    fails: int
    wrongly_fails: int
    unscored: int


@dataclass(frozen=True, slots=True)
class JudgeCalibration:
    """Everything a calibration produces: parameters, in-sample and held-out quality, licence."""

    rubric_name: str
    params: JudgeParams
    in_sample: Agreement
    in_sample_outcome: Outcome
    cross_validated: Agreement
    cv_outcome: Outcome
    cv_false_pass_rate: Proportion
    fold_thresholds: tuple[float, ...]
    criteria: tuple[CriterionDiagnostic, ...]
    licensed: bool
    reasons: tuple[str, ...]


def calibrate(rubric: Rubric, items: Sequence[LabeledScores]) -> JudgeCalibration:
    """Fit on all items, cross-validate by group, diagnose each criterion, decide the licence.

    Raises:
        RubricError: if there are no items, too few groups for the folds, or a draft is
            missing a criterion score.
    """
    if not items:
        raise RubricError("calibration needs at least one labeled draft")
    policy = rubric.policy
    params, outcome = fit(rubric, items)
    _, verdicts = _outcome(rubric, items, params)
    ids = [i.item_id for i in items]
    human = [i.human_label for i in items]
    in_sample = judge_agreement(ids, human, verdicts)

    held_out: list[Verdict] = ["unknown"] * len(items)
    thresholds: list[float] = []
    for fold in grouped_folds(items, policy.folds, policy.seed):
        train = [items[i] for i in range(len(items)) if i not in set(fold)]
        fold_params, _ = fit(rubric, train)
        thresholds.append(fold_params.threshold)
        for i in fold:
            held_out[i] = combine(rubric, items[i].scores, fold_params)[1]
    cross = judge_agreement(ids, human, held_out)
    cv_outcome = _outcome_from_verdicts(rubric, items, held_out)
    human_fails = sum(label == "fail" for label in human)
    false_pass_rate = proportion(cv_outcome.false_pass, human_fails)

    reasons: list[str] = []
    if cross.kappa < policy.min_cv_kappa:
        reasons.append(
            f"held-out kappa {cross.kappa:.2f} is below the required {policy.min_cv_kappa:.2f}"
        )
    if cross.agreement.rate < policy.min_cv_agreement:
        reasons.append(
            f"held-out agreement {cross.agreement.rate:.1%} is below the required "
            f"{policy.min_cv_agreement:.1%}"
        )
    if human_fails and false_pass_rate.rate > policy.max_cv_false_pass_rate:
        reasons.append(
            f"held-out false-pass rate {false_pass_rate.rate:.1%} is above the allowed "
            f"{policy.max_cv_false_pass_rate:.1%}"
        )
    return JudgeCalibration(
        rubric_name=rubric.name,
        params=params,
        in_sample=in_sample,
        in_sample_outcome=outcome,
        cross_validated=cross,
        cv_outcome=cv_outcome,
        cv_false_pass_rate=false_pass_rate,
        fold_thresholds=tuple(thresholds),
        criteria=tuple(_diagnose(rubric, items)),
        licensed=not reasons,
        reasons=tuple(reasons),
    )


def _outcome_from_verdicts(
    rubric: Rubric, items: Sequence[LabeledScores], verdicts: Sequence[Verdict]
) -> Outcome:
    p = rubric.policy
    fp = sum(v == "pass" and i.human_label == "fail" for i, v in zip(items, verdicts, strict=True))
    ff = sum(v == "fail" and i.human_label == "pass" for i, v in zip(items, verdicts, strict=True))
    tp = sum(v == "pass" and i.human_label == "pass" for i, v in zip(items, verdicts, strict=True))
    tf = sum(v == "fail" and i.human_label == "fail" for i, v in zip(items, verdicts, strict=True))
    unknown = sum(v == "unknown" for v in verdicts)
    cost = (
        fp * p.cost_false_pass
        + ff * p.cost_false_fail
        + unknown * max(p.cost_false_pass, p.cost_false_fail)
    )
    return Outcome(fp, ff, tp, tf, unknown, cost)


def _diagnose(rubric: Rubric, items: Sequence[LabeledScores]) -> list[CriterionDiagnostic]:
    ids = [i.item_id for i in items]
    human = [i.human_label for i in items]
    diagnostics = []
    for cid in rubric.ids:
        verdicts: list[Verdict] = []
        for item in items:
            score = item.scores.get(cid)
            if score is None:
                verdicts.append("unknown")
            else:
                verdicts.append("pass" if score >= REQUIRED_BAR else "fail")
        agreement = judge_agreement(ids, human, verdicts)
        diagnostics.append(
            CriterionDiagnostic(
                id=cid,
                agreement=agreement.agreement,
                kappa=agreement.kappa,
                fails=sum(v == "fail" for v in verdicts),
                wrongly_fails=sum(
                    v == "fail" and h == "pass" for v, h in zip(verdicts, human, strict=True)
                ),
                unscored=sum(v == "unknown" for v in verdicts),
            )
        )
    return diagnostics
