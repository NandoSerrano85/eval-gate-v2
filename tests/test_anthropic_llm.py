"""The LLM adapters, exercised against a fake client. No network, no API key.

These tests pin the request shape and the handling of bad model output. They do not
show that a real model follows the prompt; only an online run can.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from evalgate.adapters.anthropic_llm import AnthropicJudge, AnthropicSystem


class FakeMessages:
    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


class FakeClient:
    def __init__(self, reply: Any) -> None:
        self.messages = FakeMessages(reply)


def test_classify_sends_schema_prompt_and_wrapped_email() -> None:
    client = FakeClient({"intent": "refund", "order_number": "48213"})
    system = AnthropicSystem(client, "SYSTEM PROMPT", model="some-model")
    prediction = system.predict("g1", "I want my money back for 48213")
    assert (prediction.intent, prediction.order_number, prediction.error) == (
        "refund",
        "48213",
        None,
    )
    call = client.messages.calls[0]
    assert call["model"] == "some-model"
    assert call["system"] == "SYSTEM PROMPT"
    assert call["messages"] == [
        {"role": "user", "content": "<email>\nI want my money back for 48213\n</email>"}
    ]
    schema = call["output_config"]["format"]
    assert schema["type"] == "json_schema"
    assert "refund" in schema["schema"]["properties"]["intent"]["enum"]
    assert system.name == "anthropic:some-model"


def test_classify_accepts_a_null_order_number() -> None:
    system = AnthropicSystem(FakeClient({"intent": "other", "order_number": None}), "p")
    assert system.predict("g1", "hello").order_number is None


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        ("not json at all", "not JSON"),
        ("[1, 2]", "not an object"),
        ({"intent": "complaint", "order_number": None}, "unknown intent"),
    ],
)
def test_classify_turns_bad_output_into_a_failed_prediction(reply: Any, error: str) -> None:
    prediction = AnthropicSystem(FakeClient(reply), "p").predict("g1", "hello")
    assert prediction.intent is None
    assert prediction.error is not None
    assert error in prediction.error


def test_classify_rejects_a_non_text_order_number() -> None:
    prediction = AnthropicSystem(
        FakeClient({"intent": "refund", "order_number": 48213}), "p"
    ).predict("g1", "x")
    assert prediction.intent == "refund"
    assert prediction.order_number is None
    assert prediction.error == "order_number is not text"


def test_classify_handles_a_response_with_no_text_block() -> None:
    client = FakeClient("unused")
    client.messages.create = lambda **_: SimpleNamespace(content=[SimpleNamespace(type="tool_use")])  # type: ignore[method-assign]
    assert AnthropicSystem(client, "p").predict("g1", "x").error == "response has no text block"


def test_transport_errors_propagate() -> None:
    # A wrong key or an outage must stop the run, not be scored as failed cases.
    system = AnthropicSystem(FakeClient(ConnectionError("down")), "p")
    with pytest.raises(ConnectionError):
        system.predict("g1", "hello")


def _judge(reply: Any) -> tuple[AnthropicJudge, FakeClient]:
    client = FakeClient(reply)
    return AnthropicJudge(client, "GRADE", "COMPARE", model="m"), client


@pytest.mark.parametrize("verdict", ["pass", "fail", "unknown"])
def test_judge_grade_returns_the_verdict(verdict: str) -> None:
    judge, client = _judge({"reasoning": "r", "verdict": verdict})
    assert judge.grade("email", "draft") == verdict
    call = client.messages.calls[0]
    assert call["system"] == "GRADE"
    assert "<email>\nemail\n</email>" in call["messages"][0]["content"]
    assert "<draft>\ndraft\n</draft>" in call["messages"][0]["content"]


def test_judge_grade_maps_bad_output_to_unknown() -> None:
    assert _judge("garbage")[0].grade("e", "d") == "unknown"
    assert _judge({"reasoning": "r", "verdict": "maybe"})[0].grade("e", "d") == "unknown"


@pytest.mark.parametrize("winner", ["first", "second", "tie"])
def test_judge_compare_returns_the_winner(winner: str) -> None:
    judge, client = _judge({"reasoning": "r", "winner": winner})
    assert judge.compare("email", "A", "B") == winner
    content = client.messages.calls[0]["messages"][0]["content"]
    assert content.index("<first_draft>\nA") < content.index("<second_draft>\nB")
    assert client.messages.calls[0]["system"] == "COMPARE"


def test_judge_compare_maps_bad_output_to_tie() -> None:
    assert _judge("garbage")[0].compare("e", "a", "b") == "tie"
    assert _judge({"reasoning": "r", "winner": "both"})[0].compare("e", "a", "b") == "tie"


class UsageMessages(FakeMessages):
    def create(self, **kwargs: Any) -> Any:
        response = super().create(**kwargs)
        response.usage = SimpleNamespace(input_tokens=321, output_tokens=17)
        return response


class UsageClient:
    def __init__(self, reply: Any) -> None:
        self.messages = UsageMessages(reply)


def test_classify_reports_token_usage() -> None:
    system = AnthropicSystem(UsageClient({"intent": "refund", "order_number": None}), "p", "m")
    usage = system.predict("g1", "refund please").usage
    assert (usage.calls, usage.input_tokens, usage.output_tokens, usage.model) == (1, 321, 17, "m")


def test_malformed_output_still_reports_usage() -> None:
    system = AnthropicSystem(UsageClient("not json"), "p", "m")
    prediction = system.predict("g1", "x")
    assert prediction.intent is None
    assert prediction.usage.input_tokens == 321


def test_unknown_intent_keeps_usage() -> None:
    system = AnthropicSystem(UsageClient({"intent": "weather", "order_number": None}), "p", "m")
    assert system.predict("g1", "x").usage.calls == 1


def test_judge_accumulates_usage_across_calls() -> None:
    judge = AnthropicJudge(UsageClient({"reasoning": "r", "verdict": "pass"}), "g", "c", "m")
    judge.grade("e", "d")
    judge.grade("e", "d")
    assert (judge.usage.calls, judge.usage.input_tokens) == (2, 642)


def test_judge_counts_usage_of_unusable_output() -> None:
    judge = AnthropicJudge(UsageClient("garbage"), "g", "c", "m")
    assert judge.grade("e", "d") == "unknown"
    assert judge.compare("e", "a", "b") == "tie"
    assert judge.usage.calls == 2


class AuthenticationError(Exception):
    """Stands in for anthropic.AuthenticationError; matched by class name."""


def test_authentication_error_is_fatal() -> None:
    from evalgate.ports import FatalSystemError

    system = AnthropicSystem(FakeClient(AuthenticationError("bad key")), "p")
    with pytest.raises(FatalSystemError, match="AuthenticationError"):
        system.predict("g1", "x")


def test_other_transport_errors_propagate_as_themselves() -> None:
    system = AnthropicSystem(FakeClient(TimeoutError("slow")), "p")
    with pytest.raises(TimeoutError):
        system.predict("g1", "x")
