"""Regression tests for #162 (OpenAI SDK retry hygiene and permanent 4xx fast-fail)."""

from __future__ import annotations

import subprocess

import httpx
import pytest
from openai import AuthenticationError, NotFoundError, OpenAI, PermissionDeniedError

from p_accept.evaluators import cli_adapters, openai_compat
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator, CodexCLIOfflineEvaluator
from p_accept.evaluators.openai_compat import OpenAICompatOfflineEvaluator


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


def _make_evaluator(provider: str, model: str, handler) -> OpenAICompatOfflineEvaluator:
    ev = OpenAICompatOfflineEvaluator(model=model, provider=provider, api_key="test-key")
    ev._client = OpenAI(
        api_key="test-key",
        base_url=str(ev._client.base_url),
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return ev


def test_openai_client_disables_sdk_retries(monkeypatch):
    captured: dict = {}
    real_openai = openai_compat.OpenAI

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return real_openai(**kwargs)

    monkeypatch.setattr(openai_compat, "OpenAI", fake_openai)
    ev = OpenAICompatOfflineEvaluator(model="gpt-4.1", provider="openai", api_key="test-key")
    assert captured["max_retries"] == 0
    assert ev._client.max_retries == 0


@pytest.mark.parametrize(
    ("status_code", "exc_cls"),
    [
        (401, AuthenticationError),
        (403, PermissionDeniedError),
        (404, NotFoundError),
    ],
)
def test_permanent_4xx_fails_immediately_without_retry_or_sleep(monkeypatch, status_code, exc_cls):
    sleeps: list[float] = []
    calls = 0
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, json={"error": {"message": f"http {status_code}"}})

    ev = _make_evaluator("openai", "gpt-4.1", handler)
    with pytest.raises(exc_cls):
        ev.complete_json("sys", "usr", retries=3)

    assert calls == 1
    assert sleeps == []


@pytest.mark.parametrize("retries", [1, 3])
def test_openai_compat_does_not_sleep_after_final_failure(monkeypatch, retries):
    sleeps: list[float] = []
    calls = 0
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500, json={"error": {"message": "server error"}})

    ev = _make_evaluator("openai", "gpt-4.1", handler)
    with pytest.raises(RuntimeError, match="failed after"):
        ev.complete_json("sys", "usr", retries=retries)

    assert calls == retries
    assert len(sleeps) == retries - 1


@pytest.mark.parametrize("retries", [1, 3])
def test_cli_evaluators_do_not_sleep_after_final_failure(monkeypatch, retries):
    for ev_cls in (CodexCLIOfflineEvaluator, ClaudeCLIOfflineEvaluator):
        sleeps: list[float] = []
        calls = 0
        monkeypatch.setattr(cli_adapters.time, "sleep", sleeps.append)

        def fake_run(*args, **kwargs):
            nonlocal calls
            calls += 1
            return subprocess.CompletedProcess(args[0], returncode=1, stdout="", stderr="boom")

        monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
        ev = ev_cls(model="m")
        with pytest.raises(RuntimeError, match="failed"):
            ev.complete_json("sys", "usr", retries=retries)

        assert calls == retries
        assert len(sleeps) == retries - 1


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("7.5", 7.5),
        ("0", 2.0),
        ("999", 15.0),
        ("not-a-number", 2.0),
        (None, 2.0),
    ],
)
def test_rate_limit_respects_bounded_retry_after(monkeypatch, header, expected):
    sleeps: list[float] = []
    calls = 0
    monkeypatch.setattr(openai_compat.time, "sleep", sleeps.append)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            headers = {"Retry-After": header} if header is not None else {}
            return httpx.Response(429, headers=headers, json={"error": {"message": "rate limited"}})
        return _ok_completion("gpt-4.1")

    ev = _make_evaluator("openai", "gpt-4.1", handler)
    resp = ev.complete_json("sys", "usr", retries=2)
    assert resp.parsed == {"ok": 1}
    assert sleeps == [expected]
