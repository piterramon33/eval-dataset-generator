"""ClaudeLLM against a fake HTTP transport: real SDK code paths, no network, no billing."""

import json

import anthropic
import httpx2
import pytest

from evalgen.llm import JUDGE_CONTEXT_RULE, JUDGE_SYSTEM, MAX_RETRIES, ClaudeLLM, LLMError
from evalgen.models import DraftedExpectation, JudgeVerdict


def message(text: str | None, stop_reason: str = "end_turn") -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [] if text is None else [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    }


def make_llm(status: int, body: dict):
    """A ClaudeLLM whose HTTP calls are answered locally. Returns it with the captured requests."""
    seen: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        return httpx2.Response(status, json=body)

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeLLM(client=client), seen


def test_judge_sends_schema_and_effort_and_parses_verdict():
    llm, seen = make_llm(200, message(json.dumps({"rationale": "meets all criteria", "score": 4})))
    verdict = llm.judge("the prompt", "the reference", ["criterion one"], "the candidate")

    assert verdict == JudgeVerdict(rationale="meets all criteria", score=4)
    request = seen[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"]["effort"] == "medium"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in request and "thinking" not in request
    user = request["messages"][0]["content"]
    text = user if isinstance(user, str) else user[0]["text"]
    for part in ("the prompt", "the reference", "- criterion one", "the candidate"):
        assert part in text


def _system_text(request) -> str:
    system = request["system"]
    return system if isinstance(system, str) else "".join(b["text"] for b in system)


def test_judge_reads_the_app_context_only_when_given():
    verdict = message(json.dumps({"rationale": "ok", "score": 5}))
    llm, seen = make_llm(200, verdict)
    llm.judge("p", "e", ["c"], "o")
    llm.judge("p", "e", ["c"], "o", context="Reset links are valid for 1 hour.")
    plain, with_context = seen

    assert _system_text(plain) == JUDGE_SYSTEM  # a run without context is judged as before
    assert "application_context" not in plain["messages"][0]["content"]
    assert _system_text(with_context) == JUDGE_SYSTEM + JUDGE_CONTEXT_RULE
    text = with_context["messages"][0]["content"]
    assert "<application_context>\nReset links are valid for 1 hour.\n</application_context>" in text
    assert text.index("application_context") < text.index("candidate_output")


def test_draft_parses_expectation():
    payload = {
        "expected_output": "ideal answer",
        "grading_criteria": ["a", "b"],
        "observed_response_ok": False,
        "notes": "confirm the refund window",
    }
    llm, _ = make_llm(200, message(json.dumps(payload)))
    assert llm.draft_expectation("p", "r") == DraftedExpectation(**payload)


def test_generate_returns_text_and_sends_system_prompt():
    llm, seen = make_llm(200, message("candidate answer"))
    assert llm.generate("claude-sonnet-5-5", "question", system="be brief") == "candidate answer"
    assert seen[0]["model"] == "claude-sonnet-5-5" and seen[0]["system"] == "be brief"
    assert "output_config" not in seen[0]


def test_candidate_refusal_is_graded_not_raised():
    llm, _ = make_llm(200, message(None, stop_reason="refusal"))
    assert "declined" in llm.generate("some-model", "question")


def test_judge_refusal_and_truncation_raise():
    llm, _ = make_llm(200, message(None, stop_reason="refusal"))
    with pytest.raises(LLMError, match="declined"):
        llm.judge("p", "e", ["c"], "o")
    llm, _ = make_llm(200, message('{"rationale": "cut', stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="not valid structured output"):
        llm.judge("p", "e", ["c"], "o")
    llm, _ = make_llm(200, message("half an ans", stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="max_tokens"):
        llm.generate("claude-opus-5-5", "question")


@pytest.mark.parametrize(
    "status, error_type, expected",
    [
        (401, "authentication_error", "authentication failed"),
        (404, "not_found_error", "model not found"),
        (429, "rate_limit_error", "rate limited"),
        (500, "api_error", "API error 500"),
    ],
)
def test_api_errors_become_llm_errors(status, error_type, expected):
    body = {"type": "error", "error": {"type": error_type, "message": "nope"}}
    llm, _ = make_llm(status, body)
    with pytest.raises(LLMError, match=expected):
        llm.generate("claude-opus-5-5", "question")


def test_usage_counts_every_billed_call_including_cache_and_refusals():
    body = message("hello")
    body["usage"] = {"input_tokens": 7, "output_tokens": 3,
                     "cache_creation_input_tokens": 100, "cache_read_input_tokens": 20}
    llm, _ = make_llm(200, body)
    assert llm.usage() == (0, 0)
    llm.generate("claude-haiku-5-5", "q")
    llm.generate("claude-haiku-5-5", "q")
    assert llm.usage() == (254, 6)

    refused, _ = make_llm(200, message(None, stop_reason="refusal"))
    refused.generate("claude-haiku-5-5", "q")  # a refusal is still billed
    assert refused.usage() == (10, 10)


def test_default_client_retries_more_than_the_sdk_default(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert ClaudeLLM().client.max_retries == MAX_RETRIES > 2
