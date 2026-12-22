"""Load a rubric file, score drafts against it, and save or load a calibration.

A rubric file is TOML. Each criterion has a ``kind`` that says how it is scored:

- ``check``: a named code check from :data:`CHECKS` (scores 0 or 1).
- ``pattern``: regular expressions. ``fail_if_any`` scores 0 when any matches the draft;
  ``pass_if_any`` scores 1 only when at least one matches. Both may be given.
- ``model``: a yes/no question put to an LLM, answered on a 1-5 scale and scored
  ``(rating - 1) / 4``. Unusable output scores ``None`` and the verdict is ``unknown``.

See ``judges/print_shop_replies.toml`` for a complete example and ``docs/JUDGES.md`` for
the method.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from evalgate import __version__
from evalgate.adapters.heuristic_judge import HeuristicJudge
from evalgate.adapters.standin_judge import StandInJudge
from evalgate.domain.models import CalibrationItem, Verdict, Winner
from evalgate.domain.rubric import (
    CalibrationPolicy,
    CriterionSpec,
    JudgeCalibration,
    JudgeParams,
    LabeledScores,
    Rubric,
    RubricError,
    Scores,
    combine,
)

_heuristic = HeuristicJudge()
_standin = StandInJudge()

CHECKS: dict[str, Callable[[str, str], bool]] = {
    "order_number_matches": lambda e, d: _heuristic.criteria(e, d)["order_number"],
    "no_premature_promise": lambda e, d: _heuristic.criteria(e, d)["no_promises"],
    "concrete_next_step": lambda e, d: _heuristic.criteria(e, d)["next_step"],
    "topic_overlap": lambda e, d: _standin.criteria(e, d)["answers_the_question"],
    "no_blame": lambda e, d: _standin.criteria(e, d)["courteous"],
}
"""Named code checks a rubric can use. Add your own here: ``(email, draft) -> bool``."""


class Scorer(Protocol):
    """Scores one criterion of one draft, between 0 and 1, or ``None`` if it cannot."""

    def score(self, email: str, draft: str) -> float | None:
        """Score the draft for this criterion."""
        ...


@dataclass(frozen=True, slots=True)
class CheckScorer:
    """A named code check: 1.0 when it holds, 0.0 when it does not."""

    check: Callable[[str, str], bool]

    def score(self, email: str, draft: str) -> float | None:
        """1.0 or 0.0."""
        return 1.0 if self.check(email, draft) else 0.0


@dataclass(frozen=True, slots=True)
class PatternScorer:
    """Regular expressions over the draft (case-insensitive)."""

    fail_if_any: tuple[re.Pattern[str], ...] = ()
    pass_if_any: tuple[re.Pattern[str], ...] = ()

    def score(self, email: str, draft: str) -> float | None:
        """0.0 if a fail pattern matches or no required pass pattern does, else 1.0."""
        if any(p.search(draft) for p in self.fail_if_any):
            return 0.0
        if self.pass_if_any and not any(p.search(draft) for p in self.pass_if_any):
            return 0.0
        return 1.0


class ModelAsker(Protocol):
    """Asks a model a yes/no question about a draft and returns a 1-5 rating or ``None``."""

    def rate(self, question: str, email: str, draft: str) -> int | None:
        """Rate how strongly the answer is yes, from 1 (clearly no) to 5 (clearly yes)."""
        ...


@dataclass(frozen=True, slots=True)
class ModelScorer:
    """A model criterion: the question is sent with the email and the draft."""

    question: str
    asker: ModelAsker

    def score(self, email: str, draft: str) -> float | None:
        """``(rating - 1) / 4``, or ``None`` when the model gave no usable rating."""
        rating = self.asker.rate(self.question, email, draft)
        if rating is None or not 1 <= rating <= 5:
            return None
        return (rating - 1) / 4


@dataclass(frozen=True, slots=True)
class RubricSpec:
    """A loaded rubric file: the domain rubric, how to score each criterion, and its hash."""

    rubric: Rubric
    kinds: Mapping[str, str]
    raw_criteria: Mapping[str, Mapping[str, Any]]
    sha256: str
    path: Path

    @property
    def needs_model(self) -> bool:
        """True when any criterion asks a model."""
        return "model" in self.kinds.values()


def _compile(path: Path, cid: str, sources: Any, key: str) -> tuple[re.Pattern[str], ...]:
    if sources is None:
        return ()
    if not isinstance(sources, list) or not all(isinstance(s, str) for s in sources):
        raise RubricError(f"{path}: criterion {cid!r}: {key} must be a list of strings")
    compiled = []
    for source in sources:
        try:
            compiled.append(re.compile(source, re.IGNORECASE))
        except re.error as exc:
            raise RubricError(f"{path}: criterion {cid!r}: bad pattern {source!r} ({exc})") from exc
    return tuple(compiled)


def load_spec(path: Path) -> RubricSpec:
    """Read and validate a rubric file.

    Raises:
        RubricError: on unreadable TOML, an unknown kind or check, a bad pattern, a
            model criterion without a question, or an invalid calibration setting.
    """
    try:
        data = path.read_bytes()
        raw = tomllib.loads(data.decode("utf-8"))
    except OSError as exc:
        raise RubricError(f"{path}: cannot read rubric ({exc.strerror})") from exc
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise RubricError(f"{path}: invalid TOML ({exc})") from exc
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise RubricError(f"{path}: 'name' must be a non-empty string")
    entries = raw.get("criteria")
    if not isinstance(entries, list) or not entries:
        raise RubricError(f"{path}: add at least one [[criteria]] table")
    criteria: list[CriterionSpec] = []
    kinds: dict[str, str] = {}
    raw_criteria: dict[str, Mapping[str, Any]] = {}
    for entry in entries:
        cid = entry.get("id")
        if not isinstance(cid, str) or not cid:
            raise RubricError(f"{path}: every criterion needs a string 'id'")
        kind = entry.get("kind")
        if kind == "check":
            if entry.get("check") not in CHECKS:
                raise RubricError(
                    f"{path}: criterion {cid!r}: unknown check {entry.get('check')!r}; "
                    f"known checks: {sorted(CHECKS)}"
                )
        elif kind == "pattern":
            fail = _compile(path, cid, entry.get("fail_if_any"), "fail_if_any")
            passing = _compile(path, cid, entry.get("pass_if_any"), "pass_if_any")
            if not fail and not passing:
                raise RubricError(
                    f"{path}: criterion {cid!r}: give fail_if_any, pass_if_any, or both"
                )
        elif kind == "model":
            question = entry.get("question")
            if not isinstance(question, str) or not question.strip():
                raise RubricError(f"{path}: criterion {cid!r}: a model criterion needs a question")
        else:
            raise RubricError(
                f"{path}: criterion {cid!r}: kind must be check, pattern or model, got {kind!r}"
            )
        try:
            criteria.append(
                CriterionSpec(
                    id=cid,
                    weight=float(entry.get("weight", 1.0)),
                    required=bool(entry.get("required", False)),
                    description=str(entry.get("description", "")),
                )
            )
        except (TypeError, ValueError) as exc:
            raise RubricError(f"{path}: criterion {cid!r}: {exc}") from exc
        kinds[cid] = kind
        raw_criteria[cid] = entry
    try:
        policy = CalibrationPolicy(**raw.get("calibration", {}))
        rubric = Rubric(name=name, criteria=tuple(criteria), policy=policy)
    except TypeError as exc:
        raise RubricError(f"{path}: invalid [calibration] table ({exc})") from exc
    return RubricSpec(
        rubric=rubric,
        kinds=kinds,
        raw_criteria=raw_criteria,
        sha256=hashlib.sha256(data).hexdigest(),
        path=path,
    )


def build_scorers(spec: RubricSpec, asker: ModelAsker | None) -> dict[str, Scorer]:
    """One scorer per criterion.

    Raises:
        RubricError: if the rubric has a model criterion and no ``asker`` was given.
    """
    scorers: dict[str, Scorer] = {}
    for cid, kind in spec.kinds.items():
        entry = spec.raw_criteria[cid]
        if kind == "check":
            scorers[cid] = CheckScorer(CHECKS[entry["check"]])
        elif kind == "pattern":
            scorers[cid] = PatternScorer(
                fail_if_any=_compile(spec.path, cid, entry.get("fail_if_any"), "fail_if_any"),
                pass_if_any=_compile(spec.path, cid, entry.get("pass_if_any"), "pass_if_any"),
            )
        else:
            if asker is None:
                raise RubricError(
                    f"criterion {cid!r} asks a model; run with --model-judge anthropic "
                    "(needs the 'llm' extra and ANTHROPIC_API_KEY)"
                )
            scorers[cid] = ModelScorer(question=entry["question"], asker=asker)
    return scorers


def score_draft(scorers: Mapping[str, Scorer], email: str, draft: str) -> dict[str, float | None]:
    """Score one draft on every criterion."""
    return {cid: scorer.score(email, draft) for cid, scorer in scorers.items()}


def score_items(
    rubric: Rubric, scorers: Mapping[str, Scorer], items: Sequence[CalibrationItem]
) -> list[LabeledScores]:
    """Score every labeled draft once. Calibration then reuses these scores for every fit."""
    return [
        LabeledScores(
            item_id=item.id,
            group=item.pair,
            human_label=item.human_label,
            scores=score_draft(scorers, item.email, item.draft),
        )
        for item in items
    ]


class RubricJudge:
    """A ``Judge`` built from a rubric, its scorers and calibrated parameters.

    ``compare`` scores each draft on its own and prefers the higher score, so it is
    order-independent by construction; the position-swap check confirms it.
    """

    def __init__(
        self,
        spec: RubricSpec,
        scorers: Mapping[str, Scorer],
        params: JudgeParams,
        model: str | None = None,
    ) -> None:
        self._rubric = spec.rubric
        self._scorers = scorers
        self.params = params
        self.model = model
        self.name = f"rubric:{spec.rubric.name}"

    def scores(self, email: str, draft: str) -> Scores:
        """Per-criterion scores for one draft."""
        return score_draft(self._scorers, email, draft)

    def score(self, email: str, draft: str) -> float | None:
        """Weighted score for one draft."""
        return combine(self._rubric, self.scores(email, draft), self.params)[0]

    def grade(self, email: str, draft: str) -> Verdict:
        """Pass, fail, or unknown when a criterion could not be scored."""
        return combine(self._rubric, self.scores(email, draft), self.params)[1]

    def compare(self, email: str, first: str, second: str) -> Winner:
        """Higher weighted score wins; equal or unscorable is a tie."""
        a, b = self.score(email, first), self.score(email, second)
        if a is None or b is None or abs(a - b) < 1e-9:
            return "tie"
        return "first" if a > b else "second"


class CalibrationFileError(ValueError):
    """A saved calibration is missing, malformed, or does not match the rubric file."""


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise CalibrationFileError(f"{path}: cannot read file ({exc.strerror})") from exc


def save_calibration(
    path: Path,
    spec: RubricSpec,
    calibration: JudgeCalibration,
    *,
    labeled_set: Path,
    model: str | None,
) -> None:
    """Write the fitted parameters with fingerprints of everything they depend on."""
    cv, ins = calibration.cross_validated, calibration.in_sample
    payload = {
        "evalgate_version": __version__,
        "rubric": spec.rubric.name,
        "rubric_path": spec.path.as_posix(),
        "rubric_sha256": spec.sha256,
        "labeled_set_path": labeled_set.as_posix(),
        "labeled_set_sha256": sha256_file(labeled_set),
        "model": model,
        "threshold": round(calibration.params.threshold, 6),
        "weights": dict(calibration.params.weights),
        "licensed": calibration.licensed,
        "reasons": list(calibration.reasons),
        "cross_validated": {
            "agreement": round(cv.agreement.rate, 6),
            "n": cv.agreement.n,
            "kappa": round(cv.kappa, 6),
            "false_pass_rate": round(calibration.cv_false_pass_rate.rate, 6),
        },
        "in_sample": {"agreement": round(ins.agreement.rate, 6), "kappa": round(ins.kappa, 6)},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataclass(frozen=True, slots=True)
class SavedCalibration:
    """A calibration read back from disk."""

    params: JudgeParams
    licensed: bool
    model: str | None
    rubric_sha256: str
    raw: Mapping[str, Any]


def load_calibration_file(path: Path, spec: RubricSpec) -> SavedCalibration:
    """Read a saved calibration and refuse it if the rubric file changed since.

    Raises:
        CalibrationFileError: if the file cannot be read, is malformed, belongs to
            another rubric, or the rubric file's hash differs.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CalibrationFileError(f"{path}: cannot read calibration ({exc.strerror})") from exc
    except json.JSONDecodeError as exc:
        raise CalibrationFileError(f"{path}: not valid JSON ({exc.msg})") from exc
    try:
        if raw["rubric"] != spec.rubric.name:
            raise CalibrationFileError(
                f"{path}: calibrated for rubric {raw['rubric']!r}, not {spec.rubric.name!r}"
            )
        if raw["rubric_sha256"] != spec.sha256:
            raise CalibrationFileError(
                f"{path}: the rubric file {spec.path} changed since this calibration; "
                "run judge-calibrate again"
            )
        weights = {str(k): float(v) for k, v in raw["weights"].items()}
        if set(weights) != set(spec.rubric.ids):
            raise CalibrationFileError(f"{path}: weights do not match the rubric's criteria")
        return SavedCalibration(
            params=JudgeParams(threshold=float(raw["threshold"]), weights=weights),
            licensed=bool(raw["licensed"]),
            model=raw.get("model"),
            rubric_sha256=str(raw["rubric_sha256"]),
            raw=raw,
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, CalibrationFileError):
            raise
        raise CalibrationFileError(f"{path}: malformed calibration ({exc})") from exc
