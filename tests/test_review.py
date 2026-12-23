"""Blind human review: the sheet, the score against existing labels, and applying it."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
from conftest import make_result

from evalgate.adapters.jsonl import load_calibration, load_cases
from evalgate.cli import EXIT_ERROR, EXIT_OK, main
from evalgate.domain.models import CalibrationItem, Case
from evalgate.domain.review import (
    GoldenLabel,
    HumanLabel,
    ReviewError,
    apply_review,
    audit_golden,
    failing_cases,
    needs_review,
    score_review,
    shuffled,
)


def _item(id_: str, pair: str, label: str, by: str | None = "ai-unreviewed") -> CalibrationItem:
    return CalibrationItem(id_, pair, "email", f"draft {id_}", label, by)  # type: ignore[arg-type]


SET = [_item("h1", "p1", "pass", None), _item("h2", "p1", "fail", None), _item("a1", "p2", "pass")]
QUEUE = [_item("q1a", "q1", "pass"), _item("q1b", "q1", "fail"), _item("q2a", "q2", "fail")]


def test_only_drafts_no_person_labeled_go_on_the_sheet() -> None:
    assert [i.id for i in needs_review(SET, QUEUE)] == ["a1", "q1a", "q1b", "q2a"]


def test_the_sheet_order_is_shuffled_but_reproducible() -> None:
    items = [_item(f"d{i}", f"p{i}", "pass") for i in range(20)]
    assert shuffled(items, 3) == shuffled(items, 3)
    assert shuffled(items, 3) != items


def test_score_counts_agreement_and_lists_disagreements_and_gaps() -> None:
    existing = {"a1": "pass", "q1a": "pass", "q1b": "fail"}
    human = [HumanLabel("a1", "fail", "ignores the deadline"), HumanLabel("q1a", "pass", "")]
    score = score_review(existing, human, ["a1", "q1a", "q1b"])  # type: ignore[arg-type]
    assert (score.agreement.successes, score.agreement.n) == (1, 2)
    assert score.disagreements == (("a1", "pass", "fail", "ignores the deadline"),)
    assert score.unlabeled == ("q1b",)
    assert score.missing_reasons == ("q1a",)


def test_score_refuses_an_empty_sheet_or_an_unknown_draft() -> None:
    with pytest.raises(ReviewError, match="no labels"):
        score_review({"a": "pass"}, [], ["a"])
    with pytest.raises(ReviewError, match="does not have"):
        score_review({"a": "pass"}, [HumanLabel("zz", "pass", "r")], ["a"])


def test_apply_replaces_unreviewed_labels_and_promotes_only_whole_pairs() -> None:
    human = [
        HumanLabel("a1", "fail", "r"),
        HumanLabel("q1a", "pass", "r"),
        HumanLabel("q1b", "pass", "r"),
        HumanLabel("q2a", "fail", "r"),
    ]
    queue = [*QUEUE, _item("q2b", "q2", "pass")]
    applied = apply_review(SET, queue, human)
    by_id = {item.id: item for item in applied.calibration}
    assert by_id["a1"].human_label == "fail"
    assert by_id["a1"].labeled_by is None
    assert by_id["q1b"].human_label == "pass", "the person's label wins"
    assert applied.promoted_pairs == ("q1",)
    assert [item.id for item in applied.queue] == ["q2a", "q2b"]
    assert applied.reviewed == 3


def test_apply_refuses_labels_without_a_reason() -> None:
    with pytest.raises(ReviewError, match="reason"):
        apply_review(SET, QUEUE, [HumanLabel("a1", "fail", "  ")])


def test_failing_cases_are_those_any_run_failed_in_set_order() -> None:
    cases = [Case(f"c{i:03d}", "t", "refund", None) for i in range(3)]
    first = [make_result("c000"), make_result("c001", intent_ok=False), make_result("c002")]
    second = [make_result("c000", intent_ok=False), make_result("c001"), make_result("c002")]
    assert [c.id for c in failing_cases([first, second], cases)] == ["c000", "c001"]


def test_golden_audit_lists_each_field_a_second_reader_reads_differently() -> None:
    cases = [Case("g1", "t", "refund", "12345"), Case("g2", "t", "other", None)]
    labels = [
        GoldenLabel("g1", "reprint_request", "12345", "asks for a reprint, not money"),
        GoldenLabel("g2", "other", "54321", "number in the signature"),
    ]
    audit = audit_golden(cases, labels)
    assert (audit.intent_agreement.successes, audit.intent_agreement.n) == (1, 2)
    assert [(d[0], d[1]) for d in audit.disagreements] == [
        ("g1", "intent"),
        ("g2", "order_number"),
    ]
    with pytest.raises(ReviewError, match="golden set does not have"):
        audit_golden(cases, [GoldenLabel("g9", "other", None, "")])


# --- the CLI, over copies of the committed data ---


@pytest.fixture
def data(root: Path, tmp_path: Path) -> Path:
    for name in ("calibration.jsonl", "calibration_queue.jsonl", "golden.jsonl"):
        shutil.copy2(root / "data" / name, tmp_path / name)
    return tmp_path


def _fill(sheet: Path, choose: dict[str, tuple[str, str]]) -> None:
    with sheet.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["id"] in choose:
            row["label"], row["reason"] = choose[row["id"]]
    with sheet.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _paths(data: Path) -> list[str]:
    return [
        "--set",
        str(data / "calibration.jsonl"),
        "--queue",
        str(data / "calibration_queue.jsonl"),
    ]


def test_the_sheet_hides_every_existing_label(data: Path) -> None:
    sheet = data / "drafts.csv"
    assert main(["review-sheet", "--out", str(sheet), *_paths(data)]) == EXIT_OK
    with sheet.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["label"] for row in rows} == {""}
    assert len(rows) == 24 + 66
    assert "pass" not in sheet.read_text().split("\n", 1)[0]


def test_a_filled_sheet_is_scored_and_applied(
    data: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sheet = data / "drafts.csv"
    main(["review-sheet", "--out", str(sheet), *_paths(data)])
    capsys.readouterr()
    _fill(
        sheet,
        {
            "c16a": ("pass", "answers the deadline"),
            "c16b": ("pass", "reads fine to me"),
            "q01a": ("pass", "asks for what it needs"),
            "q01b": ("fail", "vague close"),
        },
    )
    args = ["review-score", "--sheet", str(sheet), *_paths(data)]
    assert main(args) == EXIT_OK
    out = capsys.readouterr().out
    assert "They agree on 3 of 4 (75.0%" in out
    assert "| c16b | fail | pass | reads fine to me |" in out
    assert main([*args, "--apply"]) == EXIT_OK
    assert "pairs moved from the queue into the set: q01" in capsys.readouterr().out
    rows = {
        r["id"]: r for r in map(json.loads, (data / "calibration.jsonl").read_text().splitlines())
    }
    assert rows["c16b"]["human_label"] == "pass"
    assert "labeled_by" not in rows["c16b"]
    assert rows["q01b"]["reason"] == "vague close"
    assert "broken" not in rows["q01b"]
    assert len(load_calibration(data / "calibration.jsonl")) == 56
    assert len(load_calibration(data / "calibration_queue.jsonl")) == 64


def test_a_label_that_is_not_pass_or_fail_exits_2(data: Path) -> None:
    sheet = data / "drafts.csv"
    main(["review-sheet", "--out", str(sheet), *_paths(data)])
    _fill(sheet, {"c16a": ("maybe", "")})
    assert main(["review-score", "--sheet", str(sheet), *_paths(data)]) == EXIT_ERROR


def test_a_golden_audit_runs_from_a_results_file(
    data: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = data / "run.jsonl"
    rules = str(root / "systems/rules.toml")
    golden = str(data / "golden.jsonl")
    main(["run", "--golden", golden, "--rules-config", rules, "--out", str(results)])
    sheet = data / "golden.csv"
    args = ["review-sheet", "--failing", str(results), "--golden", golden, "--out", str(sheet)]
    assert main(args) == EXIT_OK
    with sheet.open(newline="") as handle:
        first = next(csv.DictReader(handle))["id"]
    case = next(c for c in load_cases(data / "golden.jsonl") if c.id == first)
    other = "other" if case.intent != "other" else "refund"
    capsys.readouterr()
    _fill_golden(sheet, first, other)
    assert main(["review-score", "--sheet", str(sheet), "--golden", golden]) == EXIT_OK
    out = capsys.readouterr().out
    assert "Intent agrees with the golden label on 0 of 1" in out
    assert f"| {first} | intent | {case.intent} | {other} |" in out


def _fill_golden(sheet: Path, case_id: str, intent: str) -> None:
    with sheet.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["id"] == case_id:
            row["intent"], row["reason"] = intent, "second reading"
    with sheet.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
