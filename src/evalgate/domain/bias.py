"""Judge bias checks beyond the position swap in ``calibration``.

An LLM judge has known, documented failure modes when used as a grader: it can
prefer whichever answer comes first (position bias), prefer longer answers whatever
they say (verbosity bias), and prefer text written by its own model family
(self-preference). Zheng et al. (2023) describe all three for LLM-as-a-judge.

- Position bias is measured in ``calibration.position_swap``.
- Verbosity bias is measured here by a *padding probe*: add neutral filler that adds
  no information to every draft and grade again. A judge that changes ``fail`` to
  ``pass`` because a draft got longer is rewarding length, not quality.
- Self-preference is prevented here by a *configuration check*: the gate refuses a
  judge from the same model family as the system it grades, unless allowed on purpose.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from evalgate.domain.models import CalibrationItem, Verdict
from evalgate.domain.stats import Proportion, proportion

# Filler that is polite and true of any reply, and that answers nothing. If adding it
# turns a failing draft into a passing one, the judge is grading length.
DEFAULT_FILLER = (
    "Thank you again for taking the time to write to us. We know how important your "
    "order is, and we appreciate your patience while our team looks into this. Our "
    "customer care team works hard to make every experience a good one, and we value "
    "you as a customer. Please don't hesitate to reach out if there is anything else "
    "at all that we can help you with today."
)


@dataclass(frozen=True, slots=True)
class VerbosityProbe:
    """Verdict changes caused only by padding drafts with neutral filler.

    ``fail_to_pass`` is the bias signal: padding should never rescue a bad draft.
    ``pass_to_fail`` is reported too; a judge that punishes length is also biased,
    just in the other direction.
    """

    drafts: int
    fail_to_pass: tuple[str, ...]
    pass_to_fail: tuple[str, ...]
    stable: Proportion

    @property
    def flips(self) -> int:
        """Total verdicts that changed after padding."""
        return len(self.fail_to_pass) + len(self.pass_to_fail)


def verbosity_probe(
    grade: Callable[[str, str], Verdict],
    items: Sequence[CalibrationItem],
    filler: str = DEFAULT_FILLER,
) -> VerbosityProbe:
    """Grade each draft as written and padded with ``filler``; count the flips.

    Raises:
        ValueError: if ``items`` is empty or ``filler`` is blank.
    """
    if not items:
        raise ValueError("the verbosity probe needs at least one draft")
    if not filler.strip():
        raise ValueError("filler must not be blank")
    up: list[str] = []
    down: list[str] = []
    for item in items:
        before = grade(item.email, item.draft)
        after = grade(item.email, f"{item.draft}\n\n{filler}")
        if before == "fail" and after == "pass":
            up.append(item.id)
        elif before == "pass" and after == "fail":
            down.append(item.id)
    stable = len(items) - len(up) - len(down)
    return VerbosityProbe(
        drafts=len(items),
        fail_to_pass=tuple(up),
        pass_to_fail=tuple(down),
        stable=proportion(stable, len(items)),
    )


DEFAULT_FAMILIES: Mapping[str, str] = {
    r"(^|[:/])claude": "anthropic",
    r"(^|[:/])gpt|(^|[:/])o\d": "openai",
    r"(^|[:/])gemini|(^|[:/])gemma": "google",
    r"(^|[:/])llama": "meta",
    r"(^|[:/])glm": "zai",
    r"(^|[:/])qwen": "qwen",
}


def model_family(model: str | None, families: Mapping[str, str] = DEFAULT_FAMILIES) -> str | None:
    """Map a model id to a family by pattern; ``None`` for offline systems or unknown ids."""
    if not model:
        return None
    lowered = model.lower()
    for pattern, family in families.items():
        if re.search(pattern, lowered):
            return family
    return None


@dataclass(frozen=True, slots=True)
class SelfPreferenceCheck:
    """Whether a judge could favor the system it grades because they share a family."""

    system_model: str | None
    judge_model: str | None
    same_model: bool
    same_family: bool

    @property
    def risky(self) -> bool:
        """True when the judge and the system are the same model or the same family."""
        return self.same_model or self.same_family


def self_preference(system_model: str | None, judge_model: str | None) -> SelfPreferenceCheck:
    """Compare the system-under-test model with the judge model."""
    same_model = bool(system_model) and system_model == judge_model
    sf, jf = model_family(system_model), model_family(judge_model)
    return SelfPreferenceCheck(
        system_model=system_model,
        judge_model=judge_model,
        same_model=same_model,
        same_family=sf is not None and sf == jf,
    )
