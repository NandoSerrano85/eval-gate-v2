"""JSONL persistence with validation at the boundary.

Files are validated when they are loaded so that the domain code can trust its inputs:
a mislabeled golden set should fail here with a line number, not skew a pass rate.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evalgate.domain.graders import normalize_order_number
from evalgate.domain.models import INTENTS, CalibrationItem, Case, CaseResult, Prediction, Usage


class DataError(ValueError):
    """A data file is malformed. The message names the file and line."""


def _rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError(f"{path}: cannot read file ({exc.strerror})") from exc
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}:{number}: invalid JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise DataError(f"{path}:{number}: expected a JSON object")
        yield number, row


def _require_str(path: Path, number: int, row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataError(f"{path}:{number}: '{key}' must be a non-empty string")
    return value


def _optional_str(path: Path, number: int, row: dict[str, Any], key: str) -> str | None:
    value = row.get(key)
    if value is not None and not isinstance(value, str):
        raise DataError(f"{path}:{number}: '{key}' must be a string or null")
    return value


def _usage(path: Path, number: int, row: dict[str, Any]) -> Usage:
    """Read the optional ``usage`` object; a missing one means "no model calls"."""
    raw = row.get("usage")
    if raw is None:
        return Usage()
    if not isinstance(raw, dict):
        raise DataError(f"{path}:{number}: 'usage' must be an object")
    try:
        for key in ("calls", "input_tokens", "output_tokens"):
            value = raw.get(key, 0)
            if not isinstance(value, int) or isinstance(value, bool):
                raise DataError(f"{path}:{number}: usage.{key} must be an integer")
        for key in ("latency_ms", "cost_usd"):
            value = raw.get(key, 0.0)
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise DataError(f"{path}:{number}: usage.{key} must be a number")
        model = raw.get("model")
        if model is not None and not isinstance(model, str):
            raise DataError(f"{path}:{number}: usage.model must be a string or null")
        return Usage(
            calls=raw.get("calls", 0),
            input_tokens=raw.get("input_tokens", 0),
            output_tokens=raw.get("output_tokens", 0),
            latency_ms=float(raw.get("latency_ms", 0.0)),
            cost_usd=float(raw.get("cost_usd", 0.0)),
            model=model,
        )
    except ValueError as exc:
        if isinstance(exc, DataError):
            raise
        raise DataError(f"{path}:{number}: invalid usage ({exc})") from exc


def _run_index(path: Path, number: int, row: dict[str, Any]) -> int:
    value = row.get("run_index", 0)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DataError(f"{path}:{number}: 'run_index' must be a non-negative integer")
    return value


def load_cases(path: Path) -> list[Case]:
    """Load and validate a golden set.

    Raises:
        DataError: on a missing field, an unknown intent, an order number with no
            digits, a duplicate id, or an empty file.
    """
    cases: list[Case] = []
    seen: set[str] = set()
    for number, row in _rows(path):
        case_id = _require_str(path, number, row, "id")
        if case_id in seen:
            raise DataError(f"{path}:{number}: duplicate id '{case_id}'")
        seen.add(case_id)
        intent = _require_str(path, number, row, "intent")
        if intent not in INTENTS:
            raise DataError(f"{path}:{number}: unknown intent '{intent}'")
        order_number = _optional_str(path, number, row, "order_number")
        if order_number is not None and normalize_order_number(order_number) is None:
            raise DataError(f"{path}:{number}: order_number '{order_number}' has no digits")
        cases.append(
            Case(
                id=case_id,
                text=_require_str(path, number, row, "text"),
                intent=intent,
                order_number=order_number,
            )
        )
    if not cases:
        raise DataError(f"{path}: no cases found")
    return cases


def load_calibration(path: Path) -> list[CalibrationItem]:
    """Load and validate a judge-calibration set.

    Raises:
        DataError: on a missing field, a label other than pass/fail, a duplicate id,
            or an empty file.
    """
    items: list[CalibrationItem] = []
    seen: set[str] = set()
    for number, row in _rows(path):
        item_id = _require_str(path, number, row, "id")
        if item_id in seen:
            raise DataError(f"{path}:{number}: duplicate id '{item_id}'")
        seen.add(item_id)
        label = _require_str(path, number, row, "human_label")
        if label not in ("pass", "fail"):
            raise DataError(f"{path}:{number}: human_label must be 'pass' or 'fail'")
        items.append(
            CalibrationItem(
                id=item_id,
                pair=_require_str(path, number, row, "pair"),
                email=_require_str(path, number, row, "email"),
                draft=_require_str(path, number, row, "draft"),
                human_label="pass" if label == "pass" else "fail",
                labeled_by=_optional_str(path, number, row, "labeled_by"),
            )
        )
    if not items:
        raise DataError(f"{path}: no calibration items found")
    return items


def save_results(path: Path, results: Iterable[CaseResult]) -> None:
    """Write graded results, one JSON object per line, in a stable key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({**asdict(result), "passed": result.passed}, sort_keys=True)
        for result in results
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_results(path: Path) -> list[CaseResult]:
    """Load graded results written by :func:`save_results`.

    Raises:
        DataError: on a missing or mistyped field, or an empty file.
    """
    results: list[CaseResult] = []
    for number, row in _rows(path):
        for key in ("intent_ok", "order_number_ok"):
            if not isinstance(row.get(key), bool):
                raise DataError(f"{path}:{number}: '{key}' must be true or false")
        results.append(
            CaseResult(
                case_id=_require_str(path, number, row, "case_id"),
                expected_intent=_require_str(path, number, row, "expected_intent"),
                predicted_intent=_optional_str(path, number, row, "predicted_intent"),
                expected_order_number=_optional_str(path, number, row, "expected_order_number"),
                predicted_order_number=_optional_str(path, number, row, "predicted_order_number"),
                intent_ok=row["intent_ok"],
                order_number_ok=row["order_number_ok"],
                error=_optional_str(path, number, row, "error"),
                run_index=_run_index(path, number, row),
                usage=_usage(path, number, row),
            )
        )
    if not results:
        raise DataError(f"{path}: no results found")
    return results


def load_predictions(path: Path) -> dict[tuple[str, int], Prediction]:
    """Load recorded predictions keyed by ``(case id, run index)``, for replay.

    Accepts either a results file from :func:`save_results` or a plain file of
    ``{"case_id", "intent", "order_number"}`` rows (optionally with ``run_index`` and
    ``usage``). Usage is replayed as recorded, so a replay keeps the original tokens,
    latency and cost.

    Raises:
        DataError: on a missing case id, a mistyped field, or a repeated
            ``(case id, run index)``.
    """
    predictions: dict[tuple[str, int], Prediction] = {}
    for number, row in _rows(path):
        case_id = _require_str(path, number, row, "case_id")
        key = (case_id, _run_index(path, number, row))
        if key in predictions:
            raise DataError(f"{path}:{number}: duplicate prediction for {key}")
        intent_key = "predicted_intent" if "predicted_intent" in row else "intent"
        order_key = "predicted_order_number" if "predicted_order_number" in row else "order_number"
        predictions[key] = Prediction(
            intent=_optional_str(path, number, row, intent_key),
            order_number=_optional_str(path, number, row, order_key),
            error=_optional_str(path, number, row, "error"),
            usage=_usage(path, number, row),
        )
    return predictions
