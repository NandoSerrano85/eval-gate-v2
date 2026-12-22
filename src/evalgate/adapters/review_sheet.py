"""Review sheets as CSV files a person fills in with a spreadsheet, and applying them.

A drafts sheet has the columns ``id, email, draft, label, reason``; a golden sheet
``id, text, intent, order_number, reason``. Both are written with the label columns
empty, and nothing on them shows the label the set already has.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from evalgate.adapters.jsonl import DataError
from evalgate.domain.models import INTENTS, CalibrationItem, Case
from evalgate.domain.review import GoldenLabel, HumanLabel, apply_review

DRAFT_COLUMNS = ("id", "email", "draft", "label", "reason")
GOLDEN_COLUMNS = ("id", "text", "intent", "order_number", "reason")


def _write(path: Path, columns: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def write_draft_sheet(path: Path, items: Sequence[CalibrationItem]) -> None:
    """Write a blind drafts sheet: the email and draft, and empty label and reason."""
    _write(path, DRAFT_COLUMNS, [(i.id, i.email, i.draft, "", "") for i in items])


def write_golden_sheet(path: Path, cases: Sequence[Case]) -> None:
    """Write a blind golden sheet: the email, and empty intent, order number and reason."""
    _write(path, GOLDEN_COLUMNS, [(c.id, c.text, "", "", "") for c in cases])


def read_sheet(
    path: Path,
) -> (
    tuple[Literal["drafts"], list[HumanLabel], list[str]]
    | tuple[Literal["golden"], list[GoldenLabel], list[str]]
):
    """Read a filled-in sheet. Rows left blank are skipped, but their ids are returned.

    Raises:
        DataError: on a missing file, unknown columns, or a label that is not allowed.
    """
    if not path.exists():
        raise DataError(f"{path}: no such sheet; write one with review-sheet first")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
        columns = tuple(rows[0].keys()) if rows else ()
    ids = [row["id"] for row in rows]
    if columns == DRAFT_COLUMNS:
        drafts: list[HumanLabel] = []
        for number, row in enumerate(rows, start=2):
            label = row["label"].strip().lower()
            if not label:
                continue
            if label not in ("pass", "fail"):
                raise DataError(f"{path}:{number}: label must be pass or fail, got {label!r}")
            drafts.append(
                HumanLabel(row["id"], "pass" if label == "pass" else "fail", row["reason"].strip())
            )
        return "drafts", drafts, ids
    if columns == GOLDEN_COLUMNS:
        golden: list[GoldenLabel] = []
        for number, row in enumerate(rows, start=2):
            intent = row["intent"].strip()
            if not intent:
                continue
            if intent not in INTENTS:
                raise DataError(f"{path}:{number}: intent must be one of {', '.join(INTENTS)}")
            order = row["order_number"].strip().lstrip("#") or None
            if order is not None and order.lower() == "none":
                order = None
            if order is not None and not (order.isdigit() and len(order) == 5):
                raise DataError(f"{path}:{number}: order_number must be 5 digits or blank")
            golden.append(GoldenLabel(row["id"], intent, order, row["reason"].strip()))
        return "golden", golden, ids
    raise DataError(f"{path}: columns {columns} are neither a drafts nor a golden sheet")


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _dump(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def apply_to_files(
    calibration_path: Path,
    queue_path: Path,
    calibration: Sequence[CalibrationItem],
    queue: Sequence[CalibrationItem],
    labels: Sequence[HumanLabel],
) -> tuple[int, tuple[str, ...]]:
    """Write a person's labels into the calibration set and move finished queue pairs.

    Works on the raw JSON rows so fields the loader does not read survive. A reviewed
    row loses ``labeled_by`` (and the queue's ``broken`` note, which was the AI's
    intent) and gains the person's ``reason``.

    Returns:
        The number of drafts relabeled or promoted, and the promoted pair ids.

    Raises:
        ReviewError: if a label to apply has no reason (from ``apply_review``).
    """
    applied = apply_review(calibration, queue, labels)
    by_id = {label.id: label for label in labels}

    def reviewed(row: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in row.items() if k not in ("labeled_by", "broken", "reason")}
        out["human_label"] = by_id[row["id"]].label
        out["reason"] = by_id[row["id"]].reason
        return out

    cal_rows = [
        reviewed(row) if "labeled_by" in row and row["id"] in by_id else row
        for row in _rows(calibration_path)
    ]
    queue_rows = _rows(queue_path)
    promoted = set(applied.promoted_pairs)
    cal_rows += [reviewed(row) for row in queue_rows if row["pair"] in promoted]
    _dump(calibration_path, cal_rows)
    if queue_rows:
        _dump(queue_path, [row for row in queue_rows if row["pair"] not in promoted])
    return applied.reviewed, applied.promoted_pairs
