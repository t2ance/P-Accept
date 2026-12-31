"""JSON failures must produce a corrective retry without altering the evaluation."""
import json
import traceback

import httpx
import pytest
from openai import NotFoundError, OpenAI

from p_accept.evaluators.openai_compat import OpenAICompatOfflineEvaluator
from p_accept.ranking import _validated_stage_c
from p_accept.rubric import validate_v41_prosecutor_payload, validate_v41_defender_payload


def make_evaluator(monkeypatch, outputs, provider="custom"):
    monkeypatch.setattr("p_accept.evaluators.openai_compat.time.sleep", lambda _: None)
    requests = []
    responses = iter(outputs)

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        output = next(responses)
        if isinstance(output, httpx.Response):
            return output
        content, finish_reason = output
        return httpx.Response(200, json={
            "id": "mock", "object": "chat.completion", "created": 0,
            "model": "gpt-6.3-astra",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    evaluator = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider=provider, api_key="mock-only",
        base_url="https://example.invalid/v1",
    )
    assert evaluator._client.max_retries == 0
    evaluator._client.close()
    evaluator._client = OpenAI(
        api_key="mock-only", base_url="https://example.invalid/v1", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return evaluator, requests


def error(status, message, **headers):
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers)


def test_transient_errors_retry_without_exposing_manuscript(monkeypatch, tmp_path):
    progress_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("P_ACCEPT_PROGRESS_FILE", str(progress_file))
    ev, calls = make_evaluator(monkeypatch, [
        error(503, "private text", **{"x-request-id": "trace-123"}),
        error(503, "private text"),
        ('{"charges":[]}', "stop"),
    ])
    delays = []
    monkeypatch.setattr("p_accept.evaluators.openai_compat.time.sleep", delays.append)
    with ev._client:
        parsed, _ = _validated_stage_c(ev, "stage_c1", "JSON", "private text", 700, validate_v41_prosecutor_payload)
    assert parsed == {"charges": []}
    assert calls[0] == calls[1] == calls[2]
    assert delays == [2, 4]
    events = [json.loads(line) for line in progress_file.read_text().splitlines()]
    assert [e["stage"] for e in events] == ["stage_c1", "stage_c1"]
    assert "trace-123" in events[0]["message"]
    assert "private text" not in str(events)


@pytest.mark.parametrize("code", [400, 422])
def test_specific_client_errors_stop_without_reissuing(monkeypatch, code):
    ev, calls = make_evaluator(monkeypatch, [error(code, "Invalid model")])
    with ev._client, pytest.raises(RuntimeError, match=f"HTTP {code}"):
        ev.complete_json("JSON", "prompt")
    assert len(calls) == 1


def test_stage_c_shares_retry_limit_across_http_parse_and_schema(monkeypatch, tmp_path):
    progress_file = tmp_path / "progress.jsonl"
    monkeypatch.setenv("P_ACCEPT_PROGRESS_FILE", str(progress_file))
    ev, calls = make_evaluator(monkeypatch, [
        error(503, "Service unavailable"), ("## Assessment", "stop"), ('{"wrong":[]}', "stop"),
    ])
    with ev._client, pytest.raises(RuntimeError, match="stage_c2.*after 3 attempts"):
        _validated_stage_c(ev, "stage_c2", "JSON", "text", 800, validate_v41_defender_payload)
    assert len(calls) == 3
    events = [json.loads(line) for line in progress_file.read_text().splitlines()]
    assert [(e["stage"], e["state"]) for e in events] == [
        ("stage_c2", "running"), ("stage_c2", "running"), ("stage_c2", "failed"),
    ]


@pytest.mark.parametrize("field", ["code", "type"])
def test_rate_limit_then_quota_stops_without_echoing_response(monkeypatch, field):
    ev, calls = make_evaluator(monkeypatch, [
        error(429, "Rate limited", **{"retry-after": "17"}),
        httpx.Response(429, json={"error": {"message": "private manuscript", field: "insufficient_quota"}}),
    ])
    delays = []
    monkeypatch.setattr("p_accept.evaluators.openai_compat.time.sleep", delays.append)
    prompt = "private manuscript"
    with ev._client, pytest.raises(RuntimeError, match="quota exhausted") as err:
        ev.complete_json("JSON", prompt)
    assert len(calls) == 2 and delays == [15]
    assert "private manuscript" not in "".join(traceback.format_exception(err.value))


@pytest.mark.parametrize("response", [
    error(400, "Upstream rejected the request.", **{"x-request-id": "trace-last"}),
    httpx.Response(400, text="Upstream rejected the request.", headers={"x-request-id": "trace-last"}),
])
def test_generic_gateway_400_stops_immediately(monkeypatch, response):
    ev, calls = make_evaluator(monkeypatch, [response])
    delays = []
    monkeypatch.setattr("p_accept.evaluators.openai_compat.time.sleep", delays.append)
    with ev._client, pytest.raises(RuntimeError, match="HTTP 400.*trace-last"):
        ev.complete_json("JSON", "text")
    assert len(calls) == 1 and not delays


@pytest.mark.parametrize("status, exception", [(400, RuntimeError), (404, NotFoundError)])
def test_http_diagnostics_keep_identifiers_only(monkeypatch, status, exception):
    body = {"message": "private manuscript", "code": "model_not_found", "type": "invalid_request_error"}
    ev, calls = make_evaluator(monkeypatch, [httpx.Response(status, json={"error": body})])
    with ev._client, pytest.raises(exception, match="code=model_not_found type=invalid_request_error") as err:
        ev.complete_json("JSON", body["message"])
    assert "private manuscript" not in "".join(traceback.format_exception(err.value))
    assert len(calls) == 1


@pytest.mark.parametrize("reply, expected", [
    (("{}", "length"), "finish_reason=length"),
    (("private text", "stop"), "Invalid JSON"),
    (('{"wrong":"private text"}', "stop"), "must include 'resolutions'"),
    (('{"resolutions":[{"charge_id":"Q1","verification_status":"private text"}]}', "stop"),
     "invalid verification_status"),
])
def test_output_diagnostic_is_specific_and_safe(monkeypatch, capsys, reply, expected):
    ev, calls = make_evaluator(monkeypatch, [reply, reply])
    with ev._client, pytest.raises(RuntimeError, match=expected) as err:
        ev.complete_json("JSON", "prompt", retries=2, validate=validate_v41_defender_payload)
    log = capsys.readouterr().err
    assert expected in log
    assert "private text" not in log + str(calls) + "".join(traceback.format_exception(err.value))


def test_content_filter_stops_immediately(monkeypatch):
    ev, calls = make_evaluator(monkeypatch, [("", "content_filter")])
    with ev._client, pytest.raises(RuntimeError, match="declined"):
        ev.complete_json("JSON", "text")
    assert len(calls) == 1


def test_schema_correction_preserves_request_and_never_echoes_bad_response(monkeypatch):
    ev, calls = make_evaluator(monkeypatch, [
        ('{"wrong":"raw model response"}', "stop"), ('{"charges":[]}', "stop"),
    ])
    with ev._client:
        result, _ = _validated_stage_c(ev, "stage_c1", "JSON", "paper", 700, validate_v41_prosecutor_payload)
    assert result == {"charges": []}
    assert "OUTPUT FORMAT REMINDER" in calls[1]["messages"][1]["content"]
    assert "charges array" in calls[1]["messages"][1]["content"]
    assert "raw model response" not in str(calls)


def test_markdown_response_triggers_corrective_json_reminder(monkeypatch):
    ev, requests = make_evaluator(monkeypatch, [
        ("## Assessment\nAll three charges require verification.", "stop"),
        ('{"resolutions": []}', "stop"),
    ])
    try:
        result = ev.complete_json("Return JSON with resolutions", "ORIGINAL MANUSCRIPT")
        assert result.parsed == {"resolutions": []}
        assert len(requests) == 2
        assert requests[0]["messages"][1]["content"] == "ORIGINAL MANUSCRIPT"
        retry = requests[1]
        assert retry["messages"][0] == requests[0]["messages"][0]
        assert retry["messages"][1]["content"].startswith("ORIGINAL MANUSCRIPT")
        assert "OUTPUT FORMAT REMINDER" in retry["messages"][1]["content"]
        assert "All three charges" not in retry["messages"][1]["content"]
        assert retry["response_format"] == {"type": "json_object"}
    finally:
        ev._client.close()


@pytest.mark.parametrize("provider, token_field", [
    ("custom", "max_tokens"), ("openai", "max_completion_tokens"),
])
def test_truncated_output_increases_budget_and_rejects_partial_json(monkeypatch, provider, token_field):
    ev, requests = make_evaluator(monkeypatch, [
        ('{"resolutions": []}', "length"),
        ('{"resolutions": [], "complete": true}', "stop"),
    ], provider)
    try:
        result = ev.complete_json("Return JSON", "manuscript", max_tokens=800)
        assert result.parsed["complete"] is True
        assert [r[token_field] for r in requests] == [800, 1600]
    finally:
        ev._client.close()


def test_invalid_output_is_not_replaced_with_fabricated_json(monkeypatch):
    ev, requests = make_evaluator(monkeypatch, [("Markdown only", "stop")] * 3)
    try:
        with pytest.raises(RuntimeError, match="failed after 3 attempts"):
            ev.complete_json("Return JSON", "manuscript")
        assert len(requests) == 3
    finally:
        ev._client.close()


def test_retry_preserves_image_input(monkeypatch, tmp_path):
    image = tmp_path / "page.png"
    image.write_bytes(b"mock image bytes")
    ev, requests = make_evaluator(monkeypatch, [
        ("## prose", "stop"), ('{"ok": true}', "stop"),
    ])
    try:
        ev.complete_json("Return JSON", "manuscript", image_paths=[image])
        first = requests[0]["messages"][1]["content"]
        retry = requests[1]["messages"][1]["content"]
        assert first[1:] == retry[1:]
        assert "OUTPUT FORMAT REMINDER" in retry[0]["text"]
    finally:
        ev._client.close()
