from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from evalgate.adapters.heuristic_judge import HeuristicJudge

JUDGE = HeuristicJudge()
EMAIL = "Where is order 48213?"


def test_passes_a_draft_meeting_all_checkable_criteria() -> None:
    draft = (
        "Order #48213 is with the carrier. Please reply here if tracking has not moved by Friday."
    )
    assert JUDGE.grade(EMAIL, draft) == "pass"


def test_fails_a_missing_order_number() -> None:
    assert JUDGE.grade(EMAIL, "It is on the way. Please reply here if it is late.") == "fail"


def test_fails_an_invented_order_number() -> None:
    assert not JUDGE.criteria("No number given.", "Order 48213 is fine. Please reply here.")[
        "order_number"
    ]


def test_fails_a_wrong_order_number() -> None:
    assert not JUDGE.criteria(EMAIL, "Order 11111 shipped. Please reply here.")["order_number"]


def test_fails_a_promise() -> None:
    criteria = JUDGE.criteria(EMAIL, "Order 48213 will arrive by Friday, guaranteed.")
    assert not criteria["no_promises"]


def test_fails_without_a_next_step() -> None:
    assert not JUDGE.criteria(EMAIL, "Order 48213 is in production.")["next_step"]


def test_cannot_see_tone_or_relevance() -> None:
    # Documented blind spot: rude and off-topic, yet every checkable criterion holds.
    rude = "Order 48213: that is your own fault. Please send a photo anyway."
    assert JUDGE.grade(EMAIL, rude) == "pass"


def test_compare_prefers_the_draft_meeting_more_criteria() -> None:
    good = "Order #48213 is with the carrier. Please reply here if it has not moved."
    bad = "It will arrive by Friday, guaranteed."
    assert JUDGE.compare(EMAIL, good, bad) == "first"
    assert JUDGE.compare(EMAIL, bad, good) == "second"
    assert JUDGE.compare(EMAIL, good, good) == "tie"


@given(st.text(max_size=200), st.text(max_size=200), st.text(max_size=200))
def test_compare_is_order_independent(email: str, a: str, b: str) -> None:
    flip = {"first": "second", "second": "first", "tie": "tie"}
    assert JUDGE.compare(email, a, b) == flip[JUDGE.compare(email, b, a)]
