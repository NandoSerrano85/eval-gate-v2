"""Value objects shared by the graders, the gate and the adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

INTENTS: tuple[str, ...] = (
    "order_status",
    "artwork_problem",
    "reprint_request",
    "refund",
    "other",
)

# Errors with these prefixes mean the system did not answer at all, as opposed to
# answering wrongly. They still score zero.
# - ``crash:``: the system raised. - ``timeout:``: it did not answer in time.
# - ``infra:``: the provider failed (rate limit, connection, 5xx, truncated reply); a
#   run with too many of these is invalid rather than worse.
INFRA_PREFIX = "infra:"
CRASH_PREFIXES: tuple[str, ...] = ("crash:", "timeout:", INFRA_PREFIX)

Verdict = Literal["pass", "fail", "unknown"]
Winner = Literal["first", "second", "tie"]


@dataclass(frozen=True, slots=True)
class Case:
    """One labeled example in the golden set."""

    id: str
    text: str
    intent: str
    order_number: str | None


@dataclass(frozen=True, slots=True)
class Usage:
    """What one prediction cost: model calls, tokens, wall time and money.

    ``cost_usd`` is filled in by the run from the pricing table in ``evalgate.toml``, so
    an adapter only reports what it can observe (calls and tokens). ``latency_ms`` is
    measured by the run around each call.
    """

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    model: str | None = None

    def __post_init__(self) -> None:
        for name in ("calls", "input_tokens", "output_tokens"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.latency_ms < 0 or self.cost_usd < 0:
            raise ValueError("latency_ms and cost_usd must be non-negative")

    @property
    def tokens(self) -> int:
        """Input plus output tokens."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class Prediction:
    """What the system under test returned for one case.

    ``intent`` is ``None`` when the system produced no usable answer; the graders
    count that as a failure instead of raising, so one bad output cannot hide the rest.
    """

    intent: str | None
    order_number: str | None
    error: str | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True, slots=True)
class CaseResult:
    """A graded case: the label, the prediction and one boolean per code grader."""

    case_id: str
    expected_intent: str
    predicted_intent: str | None
    expected_order_number: str | None
    predicted_order_number: str | None
    intent_ok: bool
    order_number_ok: bool
    error: str | None = None
    run_index: int = 0
    usage: Usage = field(default_factory=Usage)

    @property
    def crashed(self) -> bool:
        """The system raised, timed out, or returned no usable output for this case."""
        return self.error is not None and self.error.startswith(CRASH_PREFIXES)

    @property
    def infra(self) -> bool:
        """The provider failed on this case run, so it says nothing about the system."""
        return self.error is not None and self.error.startswith(INFRA_PREFIX)

    @property
    def passed(self) -> bool:
        """A case passes only when every code grader passes."""
        return self.intent_ok and self.order_number_ok


@dataclass(frozen=True, slots=True)
class CalibrationItem:
    """One reply draft with a pass/fail label, used to calibrate a judge.

    ``labeled_by`` is ``None`` for a label a person assigned. Any other value marks a
    label no person has checked yet (``"ai-unreviewed"``), which the calibration report
    keeps apart from the human ones.
    """

    id: str
    pair: str
    email: str
    draft: str
    human_label: Literal["pass", "fail"]
    labeled_by: str | None = None
