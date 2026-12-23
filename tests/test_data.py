"""Integrity checks on the committed data, prompts and README."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from evalgate.adapters.jsonl import load_calibration, load_cases
from evalgate.domain.models import INTENTS


def test_golden_set_shape(root: Path) -> None:
    cases = load_cases(root / "data/golden.jsonl")
    assert len(cases) == 60
    counts = Counter(case.intent for case in cases)
    assert set(counts) == set(INTENTS)
    assert min(counts.values()) >= 10, "every intent needs enough cases to say anything about it"
    assert len({case.text for case in cases}) == 60, "no duplicated emails"
    assert sum(case.order_number is None for case in cases) >= 10, (
        "'no order number' must be tested"
    )


def test_golden_order_numbers_appear_in_the_email(root: Path) -> None:
    for case in load_cases(root / "data/golden.jsonl"):
        if case.order_number is not None:
            assert re.fullmatch(r"\d{5}", case.order_number), case.id
            assert case.order_number in case.text, case.id


def test_calibration_set_shape(root: Path) -> None:
    items = load_calibration(root / "data/calibration.jsonl")
    assert len(items) == 54
    pairs = Counter(item.pair for item in items)
    assert len(pairs) == 27
    assert set(pairs.values()) == {2}
    for pair in pairs:
        labels = sorted(item.human_label for item in items if item.pair == pair)
        emails = {item.email for item in items if item.pair == pair}
        assert labels == ["fail", "pass"], pair
        assert len(emails) == 1, pair


def test_unreviewed_labels_are_marked_and_counted_in_the_readme(root: Path) -> None:
    rows = [json.loads(line) for line in (root / "data/calibration.jsonl").read_text().splitlines()]
    marks = [row["labeled_by"] for row in rows if "labeled_by" in row]
    assert set(marks) <= {"ai-unreviewed"}
    if marks:
        assert f"Unreviewed labels on {len(marks)} drafts" in (root / "README.md").read_text()


def test_calibration_emails_come_from_the_golden_set(root: Path) -> None:
    golden = {case.text for case in load_cases(root / "data/golden.jsonl")}
    assert {item.email for item in load_calibration(root / "data/calibration.jsonl")} <= golden


def test_no_contact_details_in_data(root: Path) -> None:
    # The data is synthetic. This guards against real customer text being pasted in later.
    email_address = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
    phone = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
    for name in ("golden.jsonl", "calibration.jsonl", "calibration_queue.jsonl"):
        text = (root / "data" / name).read_text()
        assert not email_address.search(text), name
        assert not phone.search(text), name


def test_judge_prompts_carry_the_rubric_verbatim(root: Path) -> None:
    rubric = (root / "prompts/rubric.md").read_text().split("\n", 2)[2].strip()
    for name in ("judge_grade.md", "judge_compare.md"):
        assert rubric in (root / "prompts" / name).read_text(), name


def test_classifier_prompt_names_every_intent(root: Path) -> None:
    prompt = (root / "prompts/classify.md").read_text()
    for intent in INTENTS:
        assert f"- {intent}:" in prompt


def test_readme_results_match_the_code(root: Path) -> None:
    done = subprocess.run(
        [sys.executable, "scripts/sync_readme.py", "--check"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_no_secrets_committed(root: Path) -> None:
    key_like = re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}")
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=False
    )
    for relative in tracked.stdout.split():
        path = root / relative
        if path.suffix in {".png"} or not path.is_file():
            continue
        assert not key_like.search(path.read_text(errors="ignore")), relative


def test_ci_script_is_executable_in_git(root: Path) -> None:
    # The workflow runs `scripts/ci_gate.sh` directly, so git must store it as 100755.
    # The tests below call it through `bash`, which would not notice a missing bit.
    staged = subprocess.run(
        ["git", "ls-files", "-s", "scripts/ci_gate.sh"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    if not staged:
        return  # not a git checkout (e.g. an sdist)
    assert staged.startswith("100755 "), staged


def test_workflow_actions_are_pinned_to_commits(root: Path) -> None:
    """A tag can be moved to malicious code (tj-actions, 2025); a commit SHA cannot."""
    for workflow in (root / ".github/workflows").glob("*.yml"):
        for line in workflow.read_text().splitlines():
            if "uses:" in line:
                ref = line.split("uses:", 1)[1].split("#", 1)[0].strip()
                assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), (workflow.name, ref)


def test_the_api_key_is_only_in_the_scheduled_workflow_on_main(root: Path) -> None:
    """Anyone who can open a pull request can change the harness, so a workflow that runs
    on one must never hold the key; the live run is scheduled on main instead."""
    for workflow in (root / ".github/workflows").glob("*.yml"):
        text = workflow.read_text()
        triggers = set(re.findall(r"^  (\w+):", text.split("\npermissions:")[0], re.MULTILINE))
        assert "pull_request_target" not in triggers, workflow.name
        if "secrets." in text:
            assert workflow.name == "live-eval.yml", workflow.name
            assert triggers == {"schedule", "workflow_dispatch"}, triggers
            assert "if: github.ref == 'refs/heads/main'" in text


def test_the_review_queue_holds_whole_pairs_no_person_has_labeled(root: Path) -> None:
    """Queued drafts count in no rate until a person labels them (review-score --apply)."""
    queue = load_calibration(root / "data/calibration_queue.jsonl")
    assert {item.labeled_by for item in queue} == {"ai-unreviewed"}
    pairs = Counter(item.pair for item in queue)
    assert set(pairs.values()) == {2}
    for pair in pairs:
        labels = sorted(item.human_label for item in queue if item.pair == pair)
        assert labels == ["fail", "pass"], pair
    golden = {case.text for case in load_cases(root / "data/golden.jsonl")}
    in_set = {item.email for item in load_calibration(root / "data/calibration.jsonl")}
    assert {item.email for item in queue} <= golden - in_set


def test_every_queued_draft_passes_the_code_checks(root: Path) -> None:
    """Only a judge can catch the failing ones: that is what they are there to measure."""
    from evalgate.adapters.heuristic_judge import HeuristicJudge

    checks = HeuristicJudge().criteria
    for item in load_calibration(root / "data/calibration_queue.jsonl"):
        assert all(checks(item.email, item.draft).values()), item.id
