"""Rubric files, scorers, the RubricJudge, saved calibrations, and the CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from evalgate.adapters.anthropic_llm import AnthropicRater
from evalgate.adapters.jsonl import load_calibration
from evalgate.adapters.rubric import (
    CalibrationFileError,
    ModelScorer,
    PatternScorer,
    RubricJudge,
    build_scorers,
    load_calibration_file,
    load_spec,
    save_calibration,
    score_items,
)
from evalgate.cli import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK, main
from evalgate.domain.rubric import JudgeParams, RubricError, calibrate

SPEC = "judges/print_shop_replies.toml"


@pytest.fixture
def in_repo(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(root)
    return root


def _write(tmp_path: Path, body: str, name: str = "r.toml") -> Path:
    path = tmp_path / name
    path.write_text(body)
    return path


def test_committed_rubrics_load(root: Path) -> None:
    for name in ("print_shop_replies", "print_shop_replies_code_only", "print_shop_replies_llm"):
        spec = load_spec(root / f"judges/{name}.toml")
        assert spec.rubric.criteria
        assert len(spec.sha256) == 64
    assert load_spec(root / "judges/print_shop_replies_llm.toml").needs_model
    assert not load_spec(root / SPEC).needs_model


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("name = ", "invalid TOML"),
        ("x = 1", "'name'"),
        ('name = "n"', "at least one"),
        ('name = "n"\n[[criteria]]\nkind = "check"', "string 'id'"),
        ('name = "n"\n[[criteria]]\nid = "a"\nkind = "magic"', "kind must be"),
        ('name = "n"\n[[criteria]]\nid = "a"\nkind = "check"\ncheck = "nope"', "unknown check"),
        ('name = "n"\n[[criteria]]\nid = "a"\nkind = "pattern"', "give fail_if_any"),
        (
            'name = "n"\n[[criteria]]\nid = "a"\nkind = "pattern"\nfail_if_any = ["("]',
            "bad pattern",
        ),
        (
            'name = "n"\n[[criteria]]\nid = "a"\nkind = "pattern"\nfail_if_any = "x"',
            "list of strings",
        ),
        ('name = "n"\n[[criteria]]\nid = "a"\nkind = "model"', "needs a question"),
        (
            'name = "n"\n[[criteria]]\nid = "a"\nkind = "check"\ncheck = "no_blame"\nweight = "x"',
            "criterion 'a'",
        ),
        (
            'name = "n"\n[calibration]\nbogus = 1\n[[criteria]]\nid = "a"\nkind = "check"\n'
            'check = "no_blame"',
            "invalid \\[calibration\\]",
        ),
    ],
)
def test_bad_rubric_files(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(RubricError, match=message):
        load_spec(_write(tmp_path, body))


def test_missing_rubric_file(tmp_path: Path) -> None:
    with pytest.raises(RubricError, match="cannot read"):
        load_spec(tmp_path / "nope.toml")


def test_pattern_scorer() -> None:
    import re

    scorer = PatternScorer(
        fail_if_any=(re.compile("bad", re.I),), pass_if_any=(re.compile("good", re.I),)
    )
    assert scorer.score("", "Good reply") == 1.0
    assert scorer.score("", "good but BAD") == 0.0
    assert scorer.score("", "neutral") == 0.0


class FakeAsker:
    def __init__(self, rating: int | None) -> None:
        self.rating = rating
        self.questions: list[str] = []

    def rate(self, question: str, email: str, draft: str) -> int | None:
        self.questions.append(question)
        return self.rating


def test_model_scorer_maps_ratings() -> None:
    assert ModelScorer("q", FakeAsker(5)).score("e", "d") == 1.0
    assert ModelScorer("q", FakeAsker(3)).score("e", "d") == 0.5
    assert ModelScorer("q", FakeAsker(1)).score("e", "d") == 0.0
    assert ModelScorer("q", FakeAsker(None)).score("e", "d") is None
    assert ModelScorer("q", FakeAsker(9)).score("e", "d") is None


def test_model_rubric_needs_an_asker(root: Path) -> None:
    spec = load_spec(root / "judges/print_shop_replies_llm.toml")
    with pytest.raises(RubricError, match="asks a model"):
        build_scorers(spec, None)
    asker = FakeAsker(4)
    scorers = build_scorers(spec, asker)
    judge = RubricJudge(spec, scorers, JudgeParams(0.5, spec.rubric.default_weights()), "m")
    assert judge.grade("order 12345?", "About order 12345, please reply with a photo.") == "pass"
    assert len(asker.questions) == 3


def test_rubric_judge_compare_is_order_independent(root: Path) -> None:
    spec = load_spec(root / SPEC)
    judge = RubricJudge(
        spec, build_scorers(spec, None), JudgeParams(1.0, spec.rubric.default_weights())
    )
    email = "Can you reprint the damaged sheets? Order 51266."
    good = (
        "Sorry about the damaged sheets in order #51266. Please send a photo and we'll review it."
    )
    bad = "That damage is on you."
    assert judge.compare(email, good, bad) == "first"
    assert judge.compare(email, bad, good) == "second"
    assert judge.compare(email, good, good) == "tie"
    assert judge.name == "rubric:print-shop-replies"


def test_unscorable_drafts_tie_in_compare(root: Path) -> None:
    spec = load_spec(root / "judges/print_shop_replies_llm.toml")
    judge = RubricJudge(
        spec, build_scorers(spec, FakeAsker(None)), JudgeParams(0.5, spec.rubric.default_weights())
    )
    assert judge.grade("e", "d") == "unknown"
    assert judge.compare("e", "a", "b") == "tie"


def _person_labeled(root: Path, tmp_path: Path) -> Path:
    """The drafts a person labeled (no ``labeled_by``): the set the full rubric passes.

    The committed set also holds AI-labeled drafts the offline rubric cannot see through,
    so the licensed path is exercised on this subset.
    """
    rows = (root / "data/calibration.jsonl").read_text().splitlines(keepends=True)
    subset = tmp_path / "person_labeled.jsonl"
    subset.write_text("".join(r for r in rows if r.strip() and "labeled_by" not in json.loads(r)))
    return subset


def _calibrated(root: Path, tmp_path: Path) -> tuple[Any, Path]:
    spec = load_spec(root / SPEC)
    labeled = _person_labeled(root, tmp_path)
    result = calibrate(
        spec.rubric, score_items(spec.rubric, build_scorers(spec, None), load_calibration(labeled))
    )
    out = tmp_path / "cal.json"
    save_calibration(out, spec, result, labeled_set=labeled, model=None)
    return spec, out


def test_save_and_load_calibration(root: Path, tmp_path: Path) -> None:
    spec, out = _calibrated(root, tmp_path)
    saved = load_calibration_file(out, spec)
    assert saved.licensed
    assert set(saved.params.weights) == set(spec.rubric.ids)
    data = json.loads(out.read_text())
    assert data["rubric_sha256"] == spec.sha256
    assert len(data["labeled_set_sha256"]) == 64


def test_a_changed_rubric_refuses_its_old_calibration(root: Path, tmp_path: Path) -> None:
    _, out = _calibrated(root, tmp_path)
    edited = _write(tmp_path, (root / SPEC).read_text() + "\n# a comment\n", "edited.toml")
    with pytest.raises(CalibrationFileError, match="changed since this calibration"):
        load_calibration_file(out, load_spec(edited))


def test_calibration_file_errors(root: Path, tmp_path: Path) -> None:
    spec, out = _calibrated(root, tmp_path)
    with pytest.raises(CalibrationFileError, match="cannot read"):
        load_calibration_file(tmp_path / "missing.json", spec)
    bad = _write(tmp_path, "{", "bad.json")
    with pytest.raises(CalibrationFileError, match="not valid JSON"):
        load_calibration_file(bad, spec)
    other = json.loads(out.read_text())
    other["rubric"] = "other"
    with pytest.raises(CalibrationFileError, match="calibrated for rubric"):
        load_calibration_file(_write(tmp_path, json.dumps(other), "o.json"), spec)
    broken = json.loads(out.read_text())
    broken["weights"] = {"x": 1}
    with pytest.raises(CalibrationFileError, match="do not match"):
        load_calibration_file(_write(tmp_path, json.dumps(broken), "w.json"), spec)
    broken = json.loads(out.read_text())
    del broken["threshold"]
    with pytest.raises(CalibrationFileError, match="malformed"):
        load_calibration_file(_write(tmp_path, json.dumps(broken), "m.json"), spec)


class RateMessages:
    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )


def test_anthropic_rater() -> None:
    client = SimpleNamespace(messages=RateMessages({"reasoning": "r", "rating": 4}))
    rater = AnthropicRater(client, model="m")
    assert rater.rate("Is it polite?", "email", "draft") == 4
    user = client.messages.calls[0]["messages"][0]["content"]
    assert "<question>\nIs it polite?\n</question>" in user
    assert rater.usage.calls == 1
    bad = AnthropicRater(SimpleNamespace(messages=RateMessages("nope")), model="m")
    assert bad.rate("q", "e", "d") is None
    assert bad.usage.input_tokens == 100
    weird = AnthropicRater(SimpleNamespace(messages=RateMessages({"reasoning": "", "rating": 9})))
    assert weird.rate("q", "e", "d") is None


def test_cli_judge_calibrate_licenses_and_writes(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cal.json"
    report = tmp_path / "cal.md"
    labeled = str(_person_labeled(in_repo, tmp_path))
    args = ["judge-calibrate", "--spec", SPEC, "--set", labeled]
    assert main([*args, "--out", str(out), "--report", str(report)]) == EXIT_OK
    assert "## Judge `print-shop-replies`: LICENSED" in report.read_text()
    assert json.loads(out.read_text())["licensed"] is True


def test_cli_full_rubric_is_not_licensed_on_the_committed_set(
    in_repo: Path, tmp_path: Path
) -> None:
    out = tmp_path / "cal.json"
    assert main(["judge-calibrate", "--spec", SPEC, "--out", str(out)]) == EXIT_BLOCKED
    assert json.loads(out.read_text())["licensed"] is False, "written even when not licensed"


def test_cli_code_only_rubric_is_not_licensed(in_repo: Path) -> None:
    code = main(["judge-calibrate", "--spec", "judges/print_shop_replies_code_only.toml"])
    assert code == EXIT_BLOCKED


def test_cli_fit_override(in_repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["judge-calibrate", "--spec", SPEC, "--fit", "threshold+weights"])
    assert "Fit mode `threshold+weights`" in capsys.readouterr().out


def test_cli_model_rubric_needs_a_backend(
    in_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["judge-calibrate", "--spec", "judges/print_shop_replies_llm.toml"])
    assert code == EXIT_ERROR
    assert "--model-judge anthropic" in capsys.readouterr().err


def test_cli_judge_grade_and_calibrate_with_rubric(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cal.json"
    labeled = str(_person_labeled(in_repo, tmp_path))
    main(["judge-calibrate", "--spec", SPEC, "--set", labeled, "--out", str(out)])
    capsys.readouterr()
    report = tmp_path / "grade.md"
    args = ["--spec", SPEC, "--calibration", str(out)]
    assert main(["judge-grade", *args, "--set", labeled, "--report", str(report)]) == EXIT_OK
    assert "Agreement with the labels in this file: 28 of 30" in report.read_text()
    assert main(["calibrate", "--judge", "rubric", *args]) == EXIT_OK
    printed = capsys.readouterr().out
    assert "Judge: `rubric:print-shop-replies`" in printed
    assert "Judge probes" in printed


def test_cli_refuses_unlicensed_unless_allowed(
    in_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = "judges/print_shop_replies_code_only.toml"
    out = tmp_path / "cal.json"
    main(["judge-calibrate", "--spec", spec, "--out", str(out)])
    args = ["judge-grade", "--spec", spec, "--calibration", str(out)]
    assert main(args) == EXIT_ERROR
    assert "not licensed" in capsys.readouterr().err
    assert main([*args, "--allow-unlicensed"]) == EXIT_OK


def test_cli_rubric_judge_needs_its_files(
    in_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["calibrate", "--judge", "rubric"]) == EXIT_ERROR
    assert "needs --spec" in capsys.readouterr().err


def test_committed_calibration_matches_the_committed_rubric(root: Path) -> None:
    spec = load_spec(root / SPEC)
    saved = load_calibration_file(root / "judges/print_shop_replies.calibration.json", spec)
    items = load_calibration(root / "data/calibration.jsonl")
    fresh = calibrate(spec.rubric, score_items(spec.rubric, build_scorers(spec, None), items))
    assert saved.params.threshold == pytest.approx(fresh.params.threshold, abs=1e-6)
    assert dict(saved.params.weights) == dict(fresh.params.weights)
    assert saved.licensed == fresh.licensed
