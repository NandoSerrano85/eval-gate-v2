"""Use cases: run an eval, verify a results file, calibrate a judge, grade replies.

They depend on ports and the domain, never on adapters.
"""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TypeVar

from evalgate.domain.bias import ProbeResult, run_probes
from evalgate.domain.calibration import (
    Agreement,
    JudgeRates,
    PositionSwap,
    Retest,
    judge_agreement,
    judge_rates,
    position_swap,
    retest,
)
from evalgate.domain.cost import Price, price_usage
from evalgate.domain.graders import grade_case
from evalgate.domain.models import CalibrationItem, Case, CaseResult, Prediction, Verdict, Winner
from evalgate.domain.verify import RegradeReport, RerunReport, compare_rerun, regrade
from evalgate.ports import FatalSystemError, InfraError, Judge, TaskSystem

Clock = Callable[[], float]
_T = TypeVar("_T")
_R = TypeVar("_R")


def _in_parallel(call: Callable[[_T], _R], args: Sequence[_T], workers: int) -> list[_R]:
    """``[call(a) for a in args]``, on up to ``workers`` threads, in input order.

    The first call runs alone: a model API compiles a new output schema on its first
    request, and paying that once beats paying it on every thread at the same time.
    """
    if workers == 1 or len(args) < 2:
        return [call(a) for a in args]
    first = call(args[0])
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evalgate") as pool:
        return [first, *pool.map(call, args[1:])]


def _call(system: TaskSystem, case: Case, clock: Clock) -> tuple[Prediction, float]:
    """Run one prediction; turn any non-fatal exception into a recorded crash."""
    start = clock()
    try:
        prediction = system.predict(case.id, case.text)
    except FatalSystemError:
        raise
    except InfraError as exc:
        prediction = Prediction(intent=None, order_number=None, error=f"infra: {exc}")
    except Exception as exc:
        prediction = Prediction(
            intent=None, order_number=None, error=f"crash: {type(exc).__name__}: {exc}"
        )
    return prediction, (clock() - start) * 1000.0


def _finish(
    case: Case,
    prediction: Prediction,
    measured_ms: float,
    run_index: int,
    pricing: Mapping[str, Price] | None,
    strict_pricing: bool,
) -> CaseResult:
    usage = prediction.usage
    # Latency is recorded only for predictions that called a model. Offline systems
    # get 0, which keeps their result files byte-for-byte reproducible. A replayed
    # prediction keeps the latency it was recorded with.
    if usage.latency_ms == 0.0 and usage.calls > 0:
        usage = replace(usage, latency_ms=round(measured_ms, 3))
    if pricing is not None:
        usage = price_usage(usage, pricing, strict=strict_pricing)
    return grade_case(case, prediction, run_index=run_index, usage=usage)


def run_eval(
    system: TaskSystem,
    cases: Sequence[Case],
    *,
    repeats: int = 1,
    workers: int = 1,
    timeout_s: float | None = None,
    pricing: Mapping[str, Price] | None = None,
    strict_pricing: bool = True,
    clock: Clock = time.perf_counter,
) -> list[CaseResult]:
    """Run the system over every case ``repeats`` times and grade each prediction.

    Results come back in a stable order: run 0's cases in input order, then run 1's,
    and so on, whatever ``workers`` is.

    - An exception from ``predict`` other than ``FatalSystemError`` is recorded as a
      ``crash:`` error (``infra:`` for an ``InfraError``) and the case fails. It is
      never skipped.
    - With ``timeout_s``, a case with no answer within ``timeout_s`` of its own start is
      recorded as ``timeout:`` and fails, and the cases behind it are not held up.
      (The thread is not killed; Python cannot stop a thread. Its late answer is
      discarded.)
    - With ``pricing``, each prediction's cost is computed from its token counts.

    Raises:
        ValueError: if ``repeats`` or ``workers`` is below 1 or ``timeout_s`` is not
            positive.
        FatalSystemError: as raised by the system, to stop the run.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if timeout_s is not None and timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    jobs = [(run_index, case) for run_index in range(repeats) for case in cases]
    if workers == 1 and timeout_s is None:
        return [
            _finish(case, *_call(system, case, clock), run_index, pricing, strict_pricing)
            for run_index, case in jobs
        ]

    if timeout_s is None:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evalgate") as pool:
            futures = [pool.submit(_call, system, case, clock) for _, case in jobs]
            outcomes = [future.result() for future in futures]
    else:
        outcomes = _call_with_deadlines(system, jobs, workers, timeout_s, clock)
    return [
        _finish(case, prediction, measured, run_index, pricing, strict_pricing)
        for (run_index, case), (prediction, measured) in zip(jobs, outcomes, strict=True)
    ]


def _call_with_deadlines(
    system: TaskSystem,
    jobs: Sequence[tuple[int, Case]],
    workers: int,
    timeout_s: float,
    clock: Clock,
) -> list[tuple[Prediction, float]]:
    """Run jobs in batches of ``workers`` daemon threads, each with its own deadline.

    Each call gets the full ``timeout_s`` from the moment it starts, and a call that
    hangs is abandoned at its deadline instead of holding up the cases behind it. An
    abandoned thread keeps running in the background (Python cannot kill a thread);
    its late answer is discarded.
    """
    outcomes: list[tuple[Prediction, float]] = []
    for offset in range(0, len(jobs), workers):
        batch = jobs[offset : offset + workers]
        slots: list[list[tuple[Prediction, float] | BaseException]] = [[] for _ in batch]

        def target(slot: list[tuple[Prediction, float] | BaseException], case: Case) -> None:
            try:
                slot.append(_call(system, case, clock))
            except BaseException as exc:
                slot.append(exc)

        threads = [
            threading.Thread(target=target, args=(slot, case), daemon=True, name="evalgate")
            for slot, (_, case) in zip(slots, batch, strict=True)
        ]
        deadline = time.monotonic() + timeout_s
        for thread in threads:
            thread.start()
        for thread, slot in zip(threads, slots, strict=True):
            thread.join(max(0.0, deadline - time.monotonic()))
            if not slot:
                outcomes.append(
                    (
                        Prediction(
                            intent=None,
                            order_number=None,
                            error=f"timeout: no answer within {timeout_s:g}s",
                        ),
                        timeout_s * 1000.0,
                    )
                )
                continue
            value = slot[0]
            if isinstance(value, BaseException):
                raise value
            outcomes.append(value)
    return outcomes


@dataclass(frozen=True, slots=True)
class VerifyReport:
    """Both reproducibility checks on a results file."""

    regrade: RegradeReport
    rerun: RerunReport | None

    @property
    def ok(self) -> bool:
        """True when the file regrades cleanly and (if run) the sample reproduces."""
        return self.regrade.ok and (self.rerun is None or self.rerun.ok)


def run_verify(
    results: Sequence[CaseResult],
    cases: Sequence[Case],
    system: TaskSystem | None,
    *,
    sample: int = 10,
    seed: int = 0,
    min_match: float = 1.0,
) -> VerifyReport:
    """Regrade a results file, then re-run a seeded random sample of its cases.

    Pass ``system=None`` to skip the re-run (regrade only).

    Raises:
        ValueError: if ``sample`` is below 1.
    """
    if sample < 1:
        raise ValueError(f"sample must be >= 1, got {sample}")
    regraded = regrade(results, cases)
    if system is None:
        return VerifyReport(regrade=regraded, rerun=None)
    recorded_ids = {r.case_id for r in results}
    pool = sorted((c for c in cases if c.id in recorded_ids), key=lambda c: c.id)
    chosen = random.Random(seed).sample(pool, min(sample, len(pool)))
    chosen.sort(key=lambda c: c.id)
    rerun = run_eval(system, chosen)
    return VerifyReport(regrade=regraded, rerun=compare_rerun(results, rerun, min_match=min_match))


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Everything the calibration report prints."""

    judge_name: str
    agreement: Agreement
    swap: PositionSwap
    probes: tuple[ProbeResult, ...] = ()
    rates: JudgeRates | None = None
    # Rates on the drafts that pass every code check: the only drafts hybrid grading
    # sends to a judge, and so the ones its rates must be measured on.
    operating: JudgeRates | None = None
    operating_drafts: int = 0
    # Labels no person has checked (``labeled_by`` set), and the operating rates on the
    # human labels alone. A judge validated on labels from its own model family is
    # partly grading itself, so the human-only figure is the one to trust.
    unreviewed: int = 0
    human_operating: JudgeRates | None = None
    human_operating_drafts: int = 0


class CalibrationError(ValueError):
    """The calibration set cannot support the position-swap check."""


def run_calibration(
    judge: Judge,
    items: Sequence[CalibrationItem],
    *,
    with_probes: bool = True,
    code_checks: Callable[[str, str], Mapping[str, bool]] | None = None,
    workers: int = 1,
) -> CalibrationReport:
    """Grade every draft, compare each pair in both orders, and run the judge probes.

    The probes reuse the verdicts on the drafts as written, so each costs one judge
    call per probed draft.

    With ``code_checks``, the judge's true-positive and true-negative rates are also
    reported on the drafts that pass every check, the judge's operating distribution in
    hybrid grading. Drafts that fail a code check never reach the judge there, so
    counting them flatters it, and the probes run on those drafts only: a bias on a
    draft the judge never sees cannot change a hybrid verdict.

    ``workers`` judge calls run at once; results are the same as with one.

    Raises:
        CalibrationError: if any pair does not hold exactly two drafts.
        ValueError: if ``workers`` is below 1.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    def grade(pair: tuple[str, str]) -> Verdict:
        return judge.grade(*pair)

    def grade_many(pairs: Sequence[tuple[str, str]]) -> list[Verdict]:
        return _in_parallel(grade, pairs, workers)

    verdicts = grade_many([(item.email, item.draft) for item in items])
    agreement = judge_agreement(
        [item.id for item in items], [item.human_label for item in items], verdicts
    )
    rates = judge_rates([item.human_label for item in items], verdicts)
    operating: JudgeRates | None = None
    human_operating: JudgeRates | None = None
    probe_items: Sequence[CalibrationItem] = items
    probe_verdicts: Sequence[Verdict] = verdicts
    seen = human_seen = 0
    unreviewed = sum(item.labeled_by is not None for item in items)
    if code_checks is not None:
        kept = [
            (item, verdict)
            for item, verdict in zip(items, verdicts, strict=True)
            if all(code_checks(item.email, item.draft).values())
        ]
        seen = len(kept)
        operating = judge_rates([i.human_label for i, _ in kept], [v for _, v in kept])
        probe_items = [i for i, _ in kept]
        probe_verdicts = [v for _, v in kept]
        if unreviewed:
            human = [(i, v) for i, v in kept if i.labeled_by is None]
            human_seen = len(human)
            human_operating = judge_rates([i.human_label for i, _ in human], [v for _, v in human])

    pairs: dict[str, list[CalibrationItem]] = {}
    for item in items:
        pairs.setdefault(item.pair, []).append(item)
    bad = sorted(pair for pair, members in pairs.items() if len(members) != 2)
    if bad:
        raise CalibrationError(f"pairs without exactly two drafts: {bad}")

    pair_ids = sorted(pairs)

    def compare(args: tuple[str, str, str]) -> Winner:
        return judge.compare(*args)

    orders = [
        (pairs[p][0].email, first.draft, second.draft)
        for p in pair_ids
        for first, second in ((pairs[p][0], pairs[p][1]), (pairs[p][1], pairs[p][0]))
    ]
    winners = _in_parallel(compare, orders, workers)
    probes: tuple[ProbeResult, ...] = ()
    if with_probes and probe_items:
        probes = run_probes(judge.grade, probe_items, probe_verdicts, grade_many=grade_many)
    return CalibrationReport(
        judge_name=judge.name,
        agreement=agreement,
        swap=position_swap(pair_ids, winners[0::2], winners[1::2]),
        probes=probes,
        rates=rates,
        operating=operating,
        operating_drafts=seen,
        unreviewed=unreviewed,
        human_operating=human_operating,
        human_operating_drafts=human_seen,
    )


def run_retest(
    judge: Judge, items: Sequence[CalibrationItem], *, times: int = 3, workers: int = 1
) -> Retest:
    """Grade every draft ``times`` times and count the drafts whose verdict changed.

    Pass a judge without a cache: a cached judge returns its first answer every time,
    so the retest would always report zero.

    Raises:
        ValueError: if ``times`` < 2 or ``workers`` < 1.
    """
    if times < 2:
        raise ValueError(f"times must be >= 2, got {times}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    pairs = [(item.email, item.draft) for item in items] * times
    flat = _in_parallel(lambda pair: judge.grade(*pair), pairs, workers)
    n = len(items)
    return retest([item.id for item in items], [flat[k * n : (k + 1) * n] for k in range(times)])
