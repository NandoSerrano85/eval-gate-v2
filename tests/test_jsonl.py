from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import make_result

from evalgate.adapters.jsonl import (
    DataError,
    load_calibration,
    load_cases,
    load_predictions,
    load_results,
    save_results,
)


def _write(path: Path, *rows: object) -> Path:
    path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return path


GOOD_CASE = {
    "id": "g1",
    "text": "Where is order 48213?",
    "intent": "order_status",
    "order_number": "48213",
}


def test_load_cases_round_trip(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "g.jsonl", GOOD_CASE, "", {**GOOD_CASE, "id": "g2", "order_number": None}
    )
    cases = load_cases(path)
    assert [c.id for c in cases] == ["g1", "g2"]
    assert cases[1].order_number is None


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("{not json", "invalid JSON"),
        ("[1, 2]", "expected a JSON object"),
        ({**GOOD_CASE, "intent": "complaint"}, "unknown intent"),
        ({**GOOD_CASE, "text": "  "}, "'text' must be a non-empty string"),
        ({**GOOD_CASE, "order_number": "none"}, "has no digits"),
        ({**GOOD_CASE, "order_number": 48213}, "must be a string or null"),
        ({"text": "x", "intent": "other"}, "'id' must be a non-empty string"),
    ],
)
def test_load_cases_rejects_bad_rows_with_a_line_number(
    tmp_path: Path, row: object, message: str
) -> None:
    path = _write(tmp_path / "g.jsonl", GOOD_CASE | {"id": "g0"}, row)
    with pytest.raises(DataError, match=message) as excinfo:
        load_cases(path)
    assert "g.jsonl:2" in str(excinfo.value)


def test_load_cases_rejects_duplicates_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="duplicate id"):
        load_cases(_write(tmp_path / "dup.jsonl", GOOD_CASE, GOOD_CASE))
    with pytest.raises(DataError, match="no cases"):
        load_cases(_write(tmp_path / "empty.jsonl", ""))
    with pytest.raises(DataError, match="cannot read"):
        load_cases(tmp_path / "missing.jsonl")


GOOD_ITEM = {"id": "c1a", "pair": "c1", "email": "e", "draft": "d", "human_label": "pass"}


def test_load_calibration(tmp_path: Path) -> None:
    items = load_calibration(
        _write(tmp_path / "c.jsonl", GOOD_ITEM, {**GOOD_ITEM, "id": "c1b", "human_label": "fail"})
    )
    assert [i.human_label for i in items] == ["pass", "fail"]


def test_load_calibration_keeps_label_provenance(tmp_path: Path) -> None:
    marked = {**GOOD_ITEM, "id": "x2", "labeled_by": "ai-unreviewed"}
    items = load_calibration(_write(tmp_path / "p.jsonl", GOOD_ITEM, marked))
    assert [item.labeled_by for item in items] == [None, "ai-unreviewed"]


def test_load_calibration_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="'pass' or 'fail'"):
        load_calibration(_write(tmp_path / "a.jsonl", {**GOOD_ITEM, "human_label": "maybe"}))
    with pytest.raises(DataError, match="duplicate id"):
        load_calibration(_write(tmp_path / "b.jsonl", GOOD_ITEM, GOOD_ITEM))
    with pytest.raises(DataError, match="no calibration items"):
        load_calibration(_write(tmp_path / "c.jsonl", ""))


def test_results_round_trip(tmp_path: Path) -> None:
    results = [
        make_result("a"),
        make_result("b", intent_ok=False),
        make_result("c", order_ok=False),
    ]
    path = tmp_path / "nested" / "results.jsonl"
    save_results(path, results)
    assert load_results(path) == results
    assert json.loads(path.read_text().splitlines()[1])["passed"] is False


def test_load_results_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="'intent_ok' must be true or false"):
        load_results(_write(tmp_path / "a.jsonl", {"case_id": "a", "intent_ok": "yes"}))
    with pytest.raises(DataError, match="no results"):
        load_results(_write(tmp_path / "b.jsonl", ""))


def test_load_predictions_accepts_both_shapes(tmp_path: Path) -> None:
    save_results(tmp_path / "r.jsonl", [make_result("a")])
    assert load_predictions(tmp_path / "r.jsonl")[("a", 0)].intent == "refund"
    plain = _write(tmp_path / "p.jsonl", {"case_id": "b", "intent": "other", "order_number": None})
    assert load_predictions(plain)[("b", 0)].intent == "other"


def test_usage_and_run_index_round_trip(tmp_path: Path) -> None:
    from dataclasses import replace

    from evalgate.domain.models import Usage

    result = replace(
        make_result("a"),
        run_index=2,
        usage=Usage(
            calls=1, input_tokens=5, output_tokens=2, latency_ms=3.5, cost_usd=0.1, model="m"
        ),
    )
    save_results(tmp_path / "r.jsonl", [result])
    assert load_results(tmp_path / "r.jsonl") == [result]
    replayed = load_predictions(tmp_path / "r.jsonl")[("a", 2)]
    assert replayed.usage == result.usage


@pytest.mark.parametrize(
    ("usage", "message"),
    [
        ("nope", "'usage' must be an object"),
        ({"calls": "1"}, "usage.calls must be an integer"),
        ({"calls": True}, "usage.calls must be an integer"),
        ({"latency_ms": "x"}, "usage.latency_ms must be a number"),
        ({"model": 3}, "usage.model must be a string"),
        ({"calls": -1}, "invalid usage"),
    ],
)
def test_bad_usage_is_rejected(tmp_path: Path, usage: object, message: str) -> None:
    path = _write(tmp_path / "p.jsonl", {"case_id": "a", "intent": "other", "usage": usage})
    with pytest.raises(DataError, match=message):
        load_predictions(path)


def test_bad_run_index_and_duplicates(tmp_path: Path) -> None:
    path = _write(tmp_path / "p.jsonl", {"case_id": "a", "intent": "other", "run_index": -1})
    with pytest.raises(DataError, match="run_index"):
        load_predictions(path)
    dup = tmp_path / "d.jsonl"
    row = json.dumps({"case_id": "a", "intent": "other"})
    dup.write_text(f"{row}\n{row}\n")
    with pytest.raises(DataError, match="duplicate prediction"):
        load_predictions(dup)
