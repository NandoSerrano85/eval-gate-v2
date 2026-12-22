"""run_eval: crashes count as failures, fatal errors stop, timeouts, workers, pricing."""

from __future__ import annotations

import itertools
import threading
import time

import pytest

from evalgate.app import run_eval
from evalgate.domain.cost import Price, PricingError
from evalgate.domain.models import Case, Prediction, Usage
from evalgate.ports import FatalSystemError, InfraError

CASES = [Case(f"c{i}", f"text {i}", "refund", None) for i in range(6)]


class Echo:
    name = "echo"

    def __init__(self, usage: Usage | None = None) -> None:
        self.usage = usage or Usage()

    def predict(self, case_id: str, text: str) -> Prediction:
        return Prediction("refund", None, usage=self.usage)


class CrashOn:
    name = "crash-on"

    def __init__(self, bad: set[str], exc: Exception) -> None:
        self.bad, self.exc = bad, exc

    def predict(self, case_id: str, text: str) -> Prediction:
        if case_id in self.bad:
            raise self.exc
        return Prediction("refund", None)


def test_an_exception_becomes_a_failed_case_not_a_skip() -> None:
    results = run_eval(CrashOn({"c2"}, KeyError("boom")), CASES)
    assert len(results) == 6
    bad = results[2]
    assert not bad.passed
    assert bad.crashed
    assert bad.error == "crash: KeyError: 'boom'"
    assert sum(r.passed for r in results) == 5


def test_a_fatal_error_stops_the_run() -> None:
    with pytest.raises(FatalSystemError):
        run_eval(CrashOn({"c0"}, FatalSystemError("bad key")), CASES)


def test_a_fatal_error_stops_a_parallel_run_too() -> None:
    with pytest.raises(FatalSystemError):
        run_eval(CrashOn({"c3"}, FatalSystemError("bad key")), CASES, workers=3)


def test_repeats_and_order_are_stable_with_workers() -> None:
    results = run_eval(Echo(), CASES, repeats=3, workers=4)
    assert [(r.run_index, r.case_id) for r in results] == [
        (k, c.id) for k in range(3) for c in CASES
    ]


class Slow:
    name = "slow"

    def __init__(self) -> None:
        self.release = threading.Event()

    def predict(self, case_id: str, text: str) -> Prediction:
        if case_id == "c1":
            self.release.wait(5)
        return Prediction("refund", None)


def test_a_slow_case_times_out_and_fails() -> None:
    system = Slow()
    try:
        results = run_eval(system, CASES[:3], timeout_s=0.2)
    finally:
        system.release.set()
    assert [r.passed for r in results] == [True, False, True]
    assert results[1].error == "timeout: no answer within 0.2s"
    assert results[1].crashed


def test_latency_is_measured_only_for_model_calls() -> None:
    ticks = itertools.count(step=0.25)
    offline = run_eval(Echo(), CASES[:1], clock=lambda: next(ticks))
    assert offline[0].usage.latency_ms == 0.0
    ticks = itertools.count(step=0.25)
    online = run_eval(Echo(Usage(calls=1, model="m")), CASES[:1], clock=lambda: next(ticks))
    assert online[0].usage.latency_ms == 250.0


def test_recorded_latency_is_kept() -> None:
    usage = Usage(calls=1, latency_ms=42.0, model="m")
    assert run_eval(Echo(usage), CASES[:1])[0].usage.latency_ms == 42.0


def test_pricing_fills_in_cost() -> None:
    system = Echo(Usage(calls=1, input_tokens=1_000_000, model="m"))
    results = run_eval(system, CASES[:2], pricing={"m": Price(3.0, 0.0)})
    assert [r.usage.cost_usd for r in results] == [3.0, 3.0]


def test_unpriced_model_stops_unless_allowed() -> None:
    system = Echo(Usage(calls=1, input_tokens=5, model="unknown"))
    with pytest.raises(PricingError):
        run_eval(system, CASES[:1], pricing={})
    assert run_eval(system, CASES[:1], pricing={}, strict_pricing=False)[0].usage.cost_usd == 0.0


@pytest.mark.parametrize(
    "kwargs", [{"repeats": 0}, {"workers": 0}, {"timeout_s": 0.0}, {"timeout_s": -1.0}]
)
def test_bad_run_settings_are_rejected(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        run_eval(Echo(), CASES, **kwargs)  # type: ignore[arg-type]


def test_parallel_run_is_actually_parallel() -> None:
    class Sleepy:
        name = "sleepy"

        def predict(self, case_id: str, text: str) -> Prediction:
            time.sleep(0.1)
            return Prediction("refund", None)

    start = time.perf_counter()
    run_eval(Sleepy(), CASES, workers=6)
    assert time.perf_counter() - start < 0.45


class ProviderDown:
    name = "provider-down"

    def predict(self, case_id: str, text: str) -> Prediction:
        raise InfraError("RateLimitError: 429")


def test_a_provider_failure_is_recorded_apart_from_a_crash() -> None:
    (result,) = run_eval(ProviderDown(), [Case("c1", "text", "refund", None)])
    assert result.error == "infra: RateLimitError: 429"
    assert result.crashed
    assert result.infra
    assert not result.passed
