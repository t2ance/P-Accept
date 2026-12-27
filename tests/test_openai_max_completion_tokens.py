"""Direct OpenAI requests use max_completion_tokens, which o-series and gpt-5 models require."""

from __future__ import annotations

import json

import httpx
import pytest
from openai import OpenAI

from p_accept.evaluators.openai_compat import OpenAICompatOfflineEvaluator


def _request_body(provider: str, model: str, *, max_tokens: int = 777) -> dict:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        message = {"role": "assistant", "content": '{"ok": 1}'}
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    ev = OpenAICompatOfflineEvaluator(model=model, provider=provider, api_key="test-key")
    ev._client = OpenAI(
        api_key="test-key",
        base_url=str(ev._client.base_url),
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert ev.complete_json("sys", "usr", temperature=0.0, max_tokens=max_tokens).parsed == {"ok": 1}
    return bodies[0]


@pytest.mark.parametrize("model", ["o3", "o4-mini", "gpt-5"])
def test_openai_reasoning_models_get_max_completion_tokens_and_no_temperature(model):
    body = _request_body("openai", model)
    assert body["max_completion_tokens"] == 4096
    assert "max_tokens" not in body
    assert "temperature" not in body

    higher = _request_body("openai", model, max_tokens=5000)
    assert higher["max_completion_tokens"] == 5000
    assert "max_tokens" not in higher
    assert "temperature" not in higher


def test_openai_chat_model_keeps_temperature():
    body = _request_body("openai", "gpt-4.1")
    assert body["max_completion_tokens"] == 777
    assert "max_tokens" not in body
    assert body["temperature"] == 0.0


def test_openrouter_keeps_max_tokens():
    body = _request_body("openrouter", "openai/gpt-4.1-mini")
    assert body["max_tokens"] == 777
    assert "max_completion_tokens" not in body
    assert body["temperature"] == 0.0
