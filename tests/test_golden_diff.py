"""The golden-set diff: removals, relabels and edits need review; additions do not."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalgate.cli import EXIT_BLOCKED, EXIT_OK, main
from evalgate.domain.golden_diff import diff_golden
from evalgate.domain.models import Case

BASE = [
    Case("g1", "where is 11111", "order_status", "11111"),
    Case("g2", "refund 22222", "refund", "22222"),
    Case("g3", "bad file", "artwork_problem", None),
    Case("g4", "hello", "other", None),
]


def test_an_identical_set_has_no_changes() -> None:
    diff = diff_golden(BASE, list(BASE))
    assert not diff.changed
    assert not diff.needs_review


def test_each_kind_of_change_is_listed() -> None:
    head = [
        Case("g1", "where is 11111", "refund", "11111"),  # relabeled
        Case("g2", "refund 22222", "refund", "22223"),  # order number changed
        Case("g3", "bad file!", "artwork_problem", None),  # text edited
        Case("g5", "new", "other", None),  # added; g4 removed
    ]
    diff = diff_golden(BASE, head)
    assert diff.relabeled == ("g1", "g2")
    assert diff.edited == ("g3",)
    assert diff.removed == ("g4",)
    assert diff.added == ("g5",)
    assert diff.needs_review


def test_additions_alone_never_need_review() -> None:
    diff = diff_golden(BASE, [*BASE, Case("g5", "new", "other", None)])
    assert diff.changed
    assert not diff.needs_review


def _write(path: Path, cases: list[Case]) -> Path:
    path.write_text(
        "".join(
            json.dumps(
                {"id": c.id, "text": c.text, "intent": c.intent, "order_number": c.order_number}
            )
            + "\n"
            for c in cases
        )
    )
    return path


def test_cli_blocks_unreviewed_removals_and_accepts_reviewed_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _write(tmp_path / "base.jsonl", BASE)
    head = _write(tmp_path / "head.jsonl", BASE[:3])
    report = tmp_path / "golden.md"
    args = ["golden-diff", "--base", str(base), "--head", str(head), "--report", str(report)]
    assert main(args) == EXIT_BLOCKED
    assert "**Blocked:**" in report.read_text()
    assert main([*args, "--allow-changes"]) == EXIT_OK
    assert "Accepted because" in capsys.readouterr().out
    assert main(["golden-diff", "--base", str(base), "--head", str(base)]) == EXIT_OK
    assert "unchanged against the base (4 cases)" in capsys.readouterr().out


def test_cli_lists_additions_without_blocking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _write(tmp_path / "base.jsonl", BASE)
    head = _write(tmp_path / "head.jsonl", [*BASE, Case("g5", "new", "other", None)])
    assert main(["golden-diff", "--base", str(base), "--head", str(head)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "- Added (1): g5" in out
    assert "Blocked" not in out
