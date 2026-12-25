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


# --- Message Batches -----------------------------------------------------------


def batch_object(batch_id: str, status: str) -> dict:
    return {
        "id": batch_id, "type": "message_batch", "processing_status": status,
        "request_counts": {"processing": 0, "succeeded": 0, "errored": 0, "canceled": 0,
                           "expired": 0},
        "ended_at": None, "created_at": "2026-12-25T00:00:00Z",
        "expires_at": "2026-12-26T00:00:00Z", "archived_at": None,
        "cancel_initiated_at": None,
        "results_url": (f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results"
                        if status == "ended" else None),
    }


def make_batch_llm(results: list[dict], status: str = "ended", create_error=None):
    """A ClaudeLLM whose batch endpoints are answered locally, routed by method and path."""
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, path, body))
        if request.method == "POST" and path == "/v1/messages/batches":
            if create_error:
                raise create_error
            return httpx2.Response(200, json=batch_object("msgbatch_1", "in_progress"))
        if path.endswith("/results"):
            text = "\n".join(json.dumps(r) for r in results) + "\n"
            return httpx2.Response(200, text=text, headers={"content-type": "application/binary"})
        if request.method == "GET" and path.startswith("/v1/messages/batches/"):
            return httpx2.Response(200, json=batch_object(path.rsplit("/", 1)[1], status))
        if request.method == "POST" and path == "/v1/messages":
            return httpx2.Response(200, json=message(json.dumps({"rationale": "ok", "score": 5})))
        return httpx2.Response(404, json={"type": "error", "error": {"type": "not_found_error",
                                                                     "message": path}})

    client = anthropic.Anthropic(
        api_key="test-key", max_retries=MAX_RETRIES,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return ClaudeLLM(client=client), seen


def test_batch_requests_match_the_direct_calls_exactly():
    llm, seen = make_llm(200, message(json.dumps({"rationale": "ok", "score": 5})))
    llm.judge("p", "e", ["c1", "c2"], "o", context="Links last 1 hour.")
    llm.judge("p", "e", ["c1"], "o")
    llm.generate("claude-haiku-5-5", "q", system="FACTS")
    llm.generate("claude-haiku-5-5", "q")
    batch = [
        llm.judge_request("p", "e", ["c1", "c2"], "o", context="Links last 1 hour."),
        llm.judge_request("p", "e", ["c1"], "o"),
        llm.generate_request("claude-haiku-5-5", "q", system="FACTS"),
        llm.generate_request("claude-haiku-5-5", "q"),
    ]
    # What the batch endpoint receives, serialized the way the SDK serializes it.
    batch_llm, batch_seen = make_batch_llm([])
    batch_llm.submit_batch([(f"case_{i}", params) for i, params in enumerate(batch)])
    sent = [r["params"] for r in batch_seen[0][2]["requests"]]
    assert sent == seen


def test_batch_results_become_outputs_verdicts_and_errors():
    def ok(cid, text, stop="end_turn"):
        return {"custom_id": cid, "result": {"type": "succeeded", "message": message(text, stop)}}

    results = [
        ok("gen_ok", "an answer"),
        ok("gen_refused", None, "refusal"),
        ok("judge_ok", json.dumps({"rationale": "fine", "score": 4})),
        ok("judge_cut", '{"rationale": "fi', "max_tokens"),
        ok("judge_bad", "not json"),
        {"custom_id": "failed", "result": {"type": "errored", "error": {
            "type": "error", "error": {"type": "api_error", "message": "Internal server error"}}}},
        {"custom_id": "late", "result": {"type": "expired"}},
        {"custom_id": "stopped", "result": {"type": "canceled"}},
    ]
    llm, seen = make_batch_llm(results)
    assert llm.batch_ended("msgbatch_1")
    out = llm.batch_results("msgbatch_1")

    assert llm.output_from(out["gen_ok"]) == "an answer"
    assert "declined" in llm.output_from(out["gen_refused"])  # graded, as in a direct call
    assert llm.verdict_from(out["judge_ok"]) == JudgeVerdict(rationale="fine", score=4)
    for cid, match in (("judge_cut", "cut off"), ("judge_bad", "not valid structured output")):
        with pytest.raises(LLMError, match=match):
            llm.verdict_from(out[cid])
    assert "Internal server error" in str(out["failed"])
    assert "expired" in str(out["late"]) and "canceled" in str(out["stopped"])
    assert llm.message_tokens(out["gen_ok"]) == (10, 10)


def test_a_batch_is_created_once_even_if_the_connection_drops():
    llm, seen = make_batch_llm([], create_error=httpx2.ConnectError("connection reset"))
    with pytest.raises(LLMError, match="check the Batches page in the Claude Console"):
        llm.submit_batch([("case_1", llm.generate_request("claude-haiku-5-5", "q"))])
    posts = [s for s in seen if s[0] == "POST"]
    assert len(posts) == 1  # no automatic retry that could bill a second batch


def test_a_batch_still_processing_is_reported_as_not_ended():
    llm, _ = make_batch_llm([], status="in_progress")
    assert not llm.batch_ended("msgbatch_1")
