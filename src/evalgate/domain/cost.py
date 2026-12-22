"""Cost beside score: a change that buys two points of accuracy for triple the spend is a
decision, not a free win, and the gate should make someone take it on purpose.

Prices are not built in. They come from the ``[pricing]`` table in ``evalgate.toml``,
because published prices change and differ by contract; the committed values are
placeholders for the demo and are labeled as such.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from evalgate.domain.models import CaseResult, Usage


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million input and output tokens for one model id."""

    input_per_mtok: float
    output_per_mtok: float

    def __post_init__(self) -> None:
        if self.input_per_mtok < 0 or self.output_per_mtok < 0:
            raise ValueError("prices must be non-negative")


class PricingError(ValueError):
    """A run used a model that has no price, so its cost cannot be stated."""


def price_usage(usage: Usage, pricing: Mapping[str, Price], *, strict: bool = True) -> Usage:
    """Return ``usage`` with ``cost_usd`` filled in from the pricing table.

    Usage with no calls costs nothing. Usage with calls but no model id, or a model id
    with no price, raises when ``strict`` (the default): an unknown cost must not be
    reported as zero. With ``strict=False`` the cost is left as recorded.

    Raises:
        PricingError: in strict mode, when the model has no price.
    """
    if usage.calls == 0 and usage.tokens == 0:
        return replace(usage, cost_usd=0.0)
    price = pricing.get(usage.model or "")
    if price is None:
        if strict:
            raise PricingError(
                f"no price for model {usage.model!r}; add it under [pricing] in evalgate.toml"
            )
        return usage
    cost = (
        usage.input_tokens * price.input_per_mtok + usage.output_tokens * price.output_per_mtok
    ) / 1_000_000
    return replace(usage, cost_usd=cost)


@dataclass(frozen=True, slots=True)
class CostSummary:
    """Totals and per-case means for one run (or one set of repeated runs)."""

    cases: int
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    mean_latency_ms: float
    p95_latency_ms: float
    # Model ids that answered, as the adapters reported them, sorted. Empty offline.
    models: tuple[str, ...] = ()

    @property
    def cost_per_case(self) -> float:
        """Mean dollars per graded case; 0.0 for an empty run."""
        return self.cost_usd / self.cases if self.cases else 0.0

    @property
    def tokens_per_case(self) -> float:
        """Mean tokens per graded case."""
        return (self.input_tokens + self.output_tokens) / self.cases if self.cases else 0.0

    @property
    def has_model_calls(self) -> bool:
        """False for a fully offline system such as the keyword rules."""
        return self.calls > 0


def _p95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=20, method="inclusive")[-1]


def summarize_cost(results: Sequence[CaseResult]) -> CostSummary:
    """Add up usage over every graded case, including every repeat."""
    latencies = [r.usage.latency_ms for r in results]
    return CostSummary(
        cases=len(results),
        calls=sum(r.usage.calls for r in results),
        input_tokens=sum(r.usage.input_tokens for r in results),
        output_tokens=sum(r.usage.output_tokens for r in results),
        cost_usd=sum(r.usage.cost_usd for r in results),
        mean_latency_ms=statistics.fmean(latencies) if latencies else 0.0,
        p95_latency_ms=_p95(sorted(latencies)),
        models=models_used(results),
    )


def models_used(results: Sequence[CaseResult]) -> tuple[str, ...]:
    """Distinct model ids that made at least one call in ``results``, sorted."""
    return tuple(sorted({r.usage.model for r in results if r.usage.calls and r.usage.model}))


def relative_change(before: float, after: float) -> float | None:
    """``(after - before) / before``, or ``None`` when ``before`` is zero.

    ``None`` is deliberate: going from free to paid has no finite relative change, and
    the gate treats it separately instead of dividing by zero.
    """
    if before == 0:
        return None
    return (after - before) / before
