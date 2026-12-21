"""Cost: pricing from token counts, summaries, relative change."""

from __future__ import annotations

from dataclasses import replace

import pytest
from conftest import make_result

from evalgate.domain.cost import Price, PricingError, price_usage, relative_change, summarize_cost
from evalgate.domain.models import Usage

PRICES = {"m": Price(input_per_mtok=2.0, output_per_mtok=10.0)}


def test_price_usage_multiplies_tokens_by_price() -> None:
    usage = price_usage(
        Usage(calls=1, input_tokens=1_000_000, output_tokens=100_000, model="m"), PRICES
    )
    assert usage.cost_usd == pytest.approx(2.0 + 1.0)


def test_no_calls_costs_nothing_even_without_a_price() -> None:
    assert price_usage(Usage(cost_usd=0.0), {}).cost_usd == 0.0


def test_unknown_model_stops_in_strict_mode() -> None:
    with pytest.raises(PricingError, match="no price for model 'other'"):
        price_usage(Usage(calls=1, input_tokens=5, model="other"), PRICES)


def test_unknown_model_keeps_recorded_cost_when_not_strict() -> None:
    usage = Usage(calls=1, input_tokens=5, model="other", cost_usd=0.5)
    assert price_usage(usage, PRICES, strict=False).cost_usd == 0.5


def test_negative_prices_and_usage_are_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        Price(-1.0, 1.0)
    with pytest.raises(ValueError, match="calls"):
        Usage(calls=-1)
    with pytest.raises(ValueError, match="latency_ms"):
        Usage(latency_ms=-1.0)


def test_summarize_cost_totals_and_means() -> None:
    results = [
        replace(
            make_result(f"c{i}"),
            usage=Usage(
                calls=1,
                input_tokens=100,
                output_tokens=10,
                latency_ms=float(100 * (i + 1)),
                cost_usd=0.01,
            ),
        )
        for i in range(20)
    ]
    cost = summarize_cost(results)
    assert (cost.cases, cost.calls, cost.input_tokens, cost.output_tokens) == (20, 20, 2000, 200)
    assert cost.cost_usd == pytest.approx(0.2)
    assert cost.cost_per_case == pytest.approx(0.01)
    assert cost.tokens_per_case == pytest.approx(110)
    assert cost.mean_latency_ms == pytest.approx(1050)
    assert 1900 <= cost.p95_latency_ms <= 2000
    assert cost.has_model_calls


def test_summarize_cost_of_empty_and_single_runs() -> None:
    empty = summarize_cost([])
    assert (empty.cost_per_case, empty.tokens_per_case, empty.p95_latency_ms) == (0.0, 0.0, 0.0)
    one = summarize_cost([replace(make_result("a"), usage=Usage(latency_ms=7.0))])
    assert one.p95_latency_ms == 7.0
    assert not one.has_model_calls


def test_relative_change() -> None:
    assert relative_change(2.0, 3.0) == pytest.approx(0.5)
    assert relative_change(0.0, 3.0) is None
