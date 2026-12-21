"""The calibrated rubric judge: combining scores, fitting, grouped cross-validation, licence."""

from __future__ import annotations

from dataclasses import replace

import pytest

from evalgate.domain.rubric import (
    CalibrationPolicy,
    CriterionSpec,
    JudgeParams,
    LabeledScores,
    Rubric,
    RubricError,
    calibrate,
    combine,
    fit,
    grouped_folds,
)

RUBRIC = Rubric(
    name="t",
    criteria=(
        CriterionSpec("must", required=True),
        CriterionSpec("a", weight=1.0),
        CriterionSpec("b", weight=3.0),
    ),
    policy=CalibrationPolicy(folds=2),
)
EQUAL = JudgeParams(threshold=0.5, weights={"must": 1.0, "a": 1.0, "b": 3.0})


def _item(
    i: int, label: str, must: float, a: float, b: float, group: str | None = None
) -> LabeledScores:
    return LabeledScores(f"d{i}", group or f"g{i}", label, {"must": must, "a": a, "b": b})  # type: ignore[arg-type]


def test_weighted_mean_and_threshold() -> None:
    score, verdict = combine(RUBRIC, {"must": 1.0, "a": 0.0, "b": 1.0}, EQUAL)
    assert score == pytest.approx(4 / 5)
    assert verdict == "pass"
    assert combine(RUBRIC, {"must": 1.0, "a": 1.0, "b": 0.0}, EQUAL)[1] == "fail"


def test_a_failed_required_criterion_fails_whatever_the_score() -> None:
    score, verdict = combine(RUBRIC, {"must": 0.0, "a": 1.0, "b": 1.0}, EQUAL)
    assert score == pytest.approx(4 / 5)
    assert verdict == "fail"


def test_an_unscored_criterion_makes_the_verdict_unknown() -> None:
    assert combine(RUBRIC, {"must": 1.0, "a": None, "b": 1.0}, EQUAL) == (None, "unknown")


def test_missing_scores_and_zero_weights() -> None:
    with pytest.raises(RubricError, match="no score"):
        combine(RUBRIC, {"must": 1.0}, EQUAL)
    zero = JudgeParams(threshold=0.9, weights={"must": 0.0, "a": 0.0, "b": 0.0})
    assert combine(RUBRIC, {"must": 1.0, "a": 0.0, "b": 0.0}, zero) == (1.0, "pass")


SEPARABLE = [
    _item(0, "pass", 1, 1, 1),
    _item(1, "pass", 1, 0, 1),
    _item(2, "fail", 1, 1, 0),
    _item(3, "fail", 1, 0, 0),
    _item(4, "fail", 0, 1, 1),
    _item(5, "pass", 1, 1, 1),
]


def test_fit_finds_a_threshold_with_zero_cost() -> None:
    params, outcome = fit(RUBRIC, SEPARABLE)
    assert outcome.cost == 0
    assert 0.25 < params.threshold <= 0.75
    assert params.weights == RUBRIC.default_weights()


def test_ties_lean_to_the_cheaper_mistake() -> None:
    items = [_item(0, "pass", 1, 1, 1), _item(1, "fail", 1, 0, 0)]
    strict = fit(RUBRIC, items)[0].threshold
    lenient_rubric = replace(
        RUBRIC, policy=replace(RUBRIC.policy, cost_false_pass=1.0, cost_false_fail=3.0)
    )
    lenient = fit(lenient_rubric, items)[0].threshold
    assert strict > lenient
    equal = replace(RUBRIC, policy=replace(RUBRIC.policy, cost_false_pass=1.0))
    assert fit(equal, items)[0].threshold == pytest.approx(0.6)  # nearest 0.5
    assert strict == pytest.approx(1.0)


def test_costs_change_the_chosen_threshold() -> None:
    # One good draft scores low; one bad draft scores high. Which error is cheaper decides.
    items = [
        _item(0, "pass", 1, 1, 1),
        _item(1, "pass", 1, 1, 0),  # score 0.4
        _item(2, "fail", 1, 0, 1),  # score 0.8
        _item(3, "fail", 1, 0, 0),
    ]
    fp_costly = fit(RUBRIC, items)[0]
    assert combine(RUBRIC, items[2].scores, fp_costly)[1] == "fail"
    ff_costly = replace(RUBRIC, policy=replace(RUBRIC.policy, cost_false_pass=1, cost_false_fail=3))
    params = fit(ff_costly, items)[0]
    assert combine(ff_costly, items[1].scores, params)[1] == "pass"


def test_weight_fitting_can_beat_the_written_weights() -> None:
    items = [
        _item(0, "pass", 1, 1, 0),
        _item(1, "pass", 1, 1, 0),
        _item(2, "fail", 1, 0, 1),
        _item(3, "fail", 1, 0, 1),
    ]
    written = fit(RUBRIC, items)[1].cost
    weighted_rubric = replace(RUBRIC, policy=replace(RUBRIC.policy, fit="threshold+weights"))
    params, outcome = fit(weighted_rubric, items)
    assert written > 0
    assert outcome.cost == 0
    assert params.weights["a"] > params.weights["b"]


def test_too_many_criteria_for_weight_fitting() -> None:
    many = Rubric(
        name="m",
        criteria=tuple(CriterionSpec(f"c{i}") for i in range(8)),
        policy=CalibrationPolicy(fit="threshold+weights"),
    )
    item = LabeledScores("x", "g", "pass", {f"c{i}": 1.0 for i in range(8)})
    with pytest.raises(RubricError, match="at most 7"):
        fit(many, [item])


def test_grouped_folds_keep_groups_together_and_are_seeded() -> None:
    items = [_item(i, "pass", 1, 1, 1, group=f"g{i // 2}") for i in range(10)]
    folds = grouped_folds(items, 5, seed=1)
    assert sorted(i for fold in folds for i in fold) == list(range(10))
    for fold in folds:
        assert len({items[i].group for i in fold}) == 1
    assert folds == grouped_folds(items, 5, seed=1)
    assert folds != grouped_folds(items, 5, seed=2)
    with pytest.raises(RubricError, match="cannot fill"):
        grouped_folds(items, 6, seed=0)


def test_calibrate_licenses_a_good_judge() -> None:
    items = SEPARABLE * 2
    items = [
        replace(item, item_id=f"{item.item_id}-{k}", group=f"{item.group}-{k}")
        for k, item in enumerate(items)
    ]
    result = calibrate(RUBRIC, items)
    assert result.licensed
    assert result.reasons == ()
    assert result.cross_validated.agreement.rate == 1.0
    assert len(result.fold_thresholds) == 2
    diagnostics = {d.id: d for d in result.criteria}
    assert diagnostics["must"].fails == 2
    assert diagnostics["must"].wrongly_fails == 0
    assert diagnostics["a"].wrongly_fails == 2


def test_calibrate_refuses_a_judge_that_passes_bad_drafts() -> None:
    items = [
        _item(i, "pass" if i % 2 else "fail", 1, 1, 1) for i in range(8)
    ]  # the judge cannot tell them apart
    result = calibrate(RUBRIC, items)
    assert not result.licensed
    assert any("kappa" in r for r in result.reasons)


def test_unknowns_are_charged_as_the_costlier_mistake() -> None:
    items = [LabeledScores("u", "g", "pass", {"must": 1.0, "a": None, "b": 1.0})]
    _, outcome = fit(RUBRIC, items)
    assert outcome.unknown == 1
    assert outcome.cost == 3.0


def test_calibrate_needs_items() -> None:
    with pytest.raises(RubricError, match="at least one"):
        calibrate(RUBRIC, [])
    with pytest.raises(RubricError, match="at least one"):
        fit(RUBRIC, [])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cost_false_pass": -1}, "costs"),
        ({"cost_false_pass": 0, "cost_false_fail": 0}, "positive"),
        ({"fit": "everything"}, "fit must be"),
        ({"folds": 1}, "folds"),
        ({"min_cv_kappa": 2}, "min_cv_kappa"),
        ({"min_cv_agreement": 1.5}, "min_cv_agreement"),
    ],
)
def test_policy_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(RubricError, match=message):
        CalibrationPolicy(**kwargs)  # type: ignore[arg-type]


def test_rubric_validation() -> None:
    with pytest.raises(RubricError, match="at least one criterion"):
        Rubric("x", ())
    with pytest.raises(RubricError, match="duplicate"):
        Rubric("x", (CriterionSpec("a"), CriterionSpec("a")))
    with pytest.raises(RubricError, match="weight"):
        CriterionSpec("a", weight=-1)
    with pytest.raises(RubricError, match="id"):
        CriterionSpec("")
