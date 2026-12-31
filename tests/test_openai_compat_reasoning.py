"""Regression tests for #163 (OpenRouter reasoning fallback, cache keys, and reasoning token floors)."""

from __future__ import annotations

import json

import httpx
import pytest
from openai import OpenAI

from p_accept import ranking
from p_accept.evaluators import openai_compat
from p_accept.evaluators.base import CheckpointStore, EvalResponse
from p_accept.evaluators.openai_compat import (
    MAX_RETRY_OUTPUT_TOKENS,
    REASONING_MIN_OUTPUT_TOKENS,
    OpenAICompatOfflineEvaluator,
    _is_reasoning_model,
)


def _ok_completion(model: str, content: str = '{"ok": 1}', finish_reason: str = "stop") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [
                {"index": 0, "finish_reason": finish_reason, "message": {"role": "assistant", "content": content}}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


def _make_evaluator(
    provider: str,
    model: str,
    handler,
    *,
    reasoning_effort: str | None = None,
) -> OpenAICompatOfflineEvaluator:
    ev = OpenAICompatOfflineEvaluator(
        model=model,
        provider=provider,
        api_key="test-key",
        reasoning_effort=reasoning_effort,
    )
    ev._client = OpenAI(
        api_key="test-key",
        base_url=str(ev._client.base_url),
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return ev


@pytest.mark.parametrize("model", ["openai/gpt-5", "google/gemini-3-pro"])
def test_openrouter_reasoning_fallback_omits_reasoning_on_retry(monkeypatch, model):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: reasoning"}})
        return _ok_completion(model)

    ev = _make_evaluator("openrouter", model, handler, reasoning_effort=None)
    resp = ev.complete_json("sys", "usr", retries=3)

    assert resp.parsed == {"ok": 1}
    assert len(bodies) == 2
    assert "reasoning" in bodies[0]
    assert "reasoning" not in bodies[1]


def test_openrouter_reasoning_fallback_works_after_response_format_retry(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(400, json={"error": {"message": "response_format json_object unsupported"}})
        if len(bodies) == 2:
            return httpx.Response(400, json={"error": {"message": "invalid reasoning configuration"}})
        return _ok_completion("openai/gpt-5")

    ev = _make_evaluator("openrouter", "openai/gpt-5", handler, reasoning_effort=None)
    resp = ev.complete_json("sys", "usr", retries=3)

    assert resp.parsed == {"ok": 1}
    assert len(bodies) == 3
    assert "response_format" in bodies[0] and "reasoning" in bodies[0]
    assert "response_format" not in bodies[1] and "reasoning" in bodies[1]
    assert "response_format" not in bodies[2] and "reasoning" not in bodies[2]

    ev.complete_json("sys", "next paper", retries=1)
    assert len(bodies) == 4
    assert "response_format" not in bodies[3] and "reasoning" not in bodies[3]


def test_cache_options_include_explicit_reasoning_effort_only():
    default_ev = OpenAICompatOfflineEvaluator(model="gpt-5", provider="openai", api_key="k")
    low_ev = OpenAICompatOfflineEvaluator(model="gpt-5", provider="openai", api_key="k", reasoning_effort="low")
    high_ev = OpenAICompatOfflineEvaluator(model="gpt-5", provider="openai", api_key="k", reasoning_effort="high")

    assert default_ev.cache_options == ()
    assert low_ev.cache_options != default_ev.cache_options
    assert low_ev.cache_options != high_ev.cache_options
    assert CheckpointStore.evaluator_key_parts(low_ev) != CheckpointStore.evaluator_key_parts(high_ev)


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("o3", True),
        ("o4-mini", True),
        ("openai/o3-mini", True),
        ("gpt-5", True),
        ("openai/gpt-5", True),
        ("gemini-2.5-pro", True),
        ("google/gemini-2.5-flash", True),
        ("gemini-3-pro", True),
        ("deepseek-reasoner", True),
        ("deepseek/deepseek-r1", True),
        ("deepseek/deepseek-r1:free", True),
        ("qwq-32b", True),
        ("gpt-4.1", False),
        ("gpt-4o", False),
        ("deepseek-chat", False),
        ("gemini-2.0-flash", False),
        ("llama-3.1-70b", False),
        ("claude-3.5-sonnet", False),
        ("command-r", False),
    ],
)
def test_is_reasoning_model_delimiter_aware(model, expected):
    assert _is_reasoning_model(model) is expected


@pytest.mark.parametrize(
    ("provider", "model", "token_key", "expected"),
    [
        ("gemini", "gemini-2.5-pro", "max_tokens", REASONING_MIN_OUTPUT_TOKENS),
        ("openai", "o3", "max_completion_tokens", REASONING_MIN_OUTPUT_TOKENS),
        ("deepseek", "deepseek-reasoner", "max_tokens", REASONING_MIN_OUTPUT_TOKENS),
        ("openai", "gpt-4.1", "max_completion_tokens", 400),
        ("deepseek", "deepseek-chat", "max_tokens", 400),
        ("gemini", "gemini-2.0-flash", "max_tokens", 400),
    ],
)
def test_reasoning_models_get_output_token_floor(provider, model, token_key, expected):
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _ok_completion(model)

    ev = _make_evaluator(provider, model, handler)
    ev.complete_json("sys", "usr", max_tokens=400, retries=1)
    assert bodies[0][token_key] == expected


def test_truncated_length_response_doubles_max_tokens_on_retry(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return _ok_completion("gpt-4.1", content='{"ok":', finish_reason="length")
        if len(bodies) == 2:
            return _ok_completion("gpt-4.1", content='{"still_cut":', finish_reason="length")
        return _ok_completion("gpt-4.1", content='{"ok": 1}', finish_reason="stop")

    ev = _make_evaluator("openai", "gpt-4.1", handler)
    resp = ev.complete_json("sys", "usr", max_tokens=10000, retries=3)

    assert resp.parsed == {"ok": 1}
    assert [b["max_completion_tokens"] for b in bodies] == [10000, MAX_RETRY_OUTPUT_TOKENS, MAX_RETRY_OUTPUT_TOKENS]


def test_truncated_length_response_never_shrinks_above_retry_cap(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return _ok_completion("gpt-4.1", content='{"ok":', finish_reason="length")
        return _ok_completion("gpt-4.1", content='{"ok": 1}', finish_reason="stop")

    ev = _make_evaluator("openai", "gpt-4.1", handler)
    resp = ev.complete_json("sys", "usr", max_tokens=20000, retries=2)

    assert resp.parsed == {"ok": 1}
    assert [b["max_completion_tokens"] for b in bodies] == [20000, 20000]


@pytest.mark.parametrize("prompt_version", [ranking.V41_PROMPT_VERSION, ranking.RULER_PROMPT_VERSION])
@pytest.mark.parametrize(("n_items", "expected_max_tokens"), [(9, 650), (10, 1000), (12, 1000)])
def test_stage_b_overall_scales_max_tokens_for_large_slates(monkeypatch, prompt_version, n_items, expected_max_tokens):
    seen_max_tokens: list[int] = []
    anon_ids = [f"P{i + 1}" for i in range(n_items)]
    payload = {"ranking": anon_ids, "overall_ranking": anon_ids, "notes": "ok"}

    class FakeEvaluator:
        provider = "fake"
        model = "fake-model"
        is_host_subagent = False

        def complete_json(self, sys_prompt, user_prompt, *, temperature=0.0, max_tokens=2048, **kwargs):
            seen_max_tokens.append(max_tokens)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text=json.dumps(payload),
                parsed=payload,
            )

    monkeypatch.setattr(ranking, "_validate_stage_b_fork_payload", lambda *args, **kwargs: None)
    monkeypatch.setattr(ranking, "_render_v41_aspect_prefix", lambda spec, dim, n: ("prefix", "sha"))

    spec = {
        "perm_idx": 0,
        "anon_ids": anon_ids,
        "idx_to_anon": {i: aid for i, aid in enumerate(anon_ids)},
        "shared_prefix": "prefix",
        "block_sha": "sha",
    }
    ranking._run_dim_fork(
        (spec, "overall"),
        n_items=n_items,
        cand_key="cand",
        prompt_version=prompt_version,
        evaluator=FakeEvaluator(),
        checkpoint=None,
    )
    assert seen_max_tokens == [expected_max_tokens]
