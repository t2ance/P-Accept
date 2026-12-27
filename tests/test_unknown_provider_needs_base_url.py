"""An unknown provider prefix needs a base URL instead of silently using api.openai.com."""

from __future__ import annotations

import json

import httpx
import pytest

from p_accept.dossier import extract_dossier
from p_accept.evaluators import create_evaluator, openai_compat
from p_accept.evaluators.base import CheckpointStore
from p_accept.evaluators.openai_compat import PROVIDER_DEFAULTS


@pytest.fixture
def sent(monkeypatch, tmp_path):
    # Clean keys, a temp HOME (no opencode auth.json), and every client routed through a recording MockTransport.
    for var in ("OPENAI_BASE_URL", "ANTHROPIC_API_KEY", *(cfg["env_var"] for cfg in PROVIDER_DEFAULTS.values())):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content = json.dumps({
            "research_area": request.url.host,
            "fatal_flaw_severity": "minor",
            "champion_strength": "solid",
        })
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    real_openai = openai_compat.OpenAI
    monkeypatch.setattr(
        openai_compat,
        "OpenAI",
        lambda **kw: real_openai(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **kw),
    )
    return requests


def test_unknown_provider_with_opencode_key_raises_and_sends_nothing(sent, tmp_path):
    auth = tmp_path / ".local" / "share" / "opencode" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text(json.dumps({"anthropic": {"type": "api", "key": "sk-ant-test"}}))
    with pytest.raises(ValueError, match="'anthropic'"):
        create_evaluator("anthropic:claude-x").complete_json("s", "BLINDED MANUSCRIPT", retries=1)
    assert sent == []


def test_unknown_provider_with_openai_key_raises(sent, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test")
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        create_evaluator("anthropic:claude-x").complete_json("s", "BLINDED MANUSCRIPT", retries=1)
    assert sent == []


@pytest.mark.parametrize("how", ["env", "arg"])
def test_custom_provider_with_base_url_still_works(sent, monkeypatch, how):
    url = "http://127.0.0.1:8000/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
    if how == "env":
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        ev = create_evaluator("vllm:qwen2.5-72b")
    else:
        ev = create_evaluator("vllm:qwen2.5-72b", base_url=url)
    assert ev.complete_json("s", "u", retries=1).parsed["research_area"] == "127.0.0.1"
    assert str(sent[0].url) == f"{url}/chat/completions"
    assert sent[0].headers["authorization"] == "Bearer sk-local"


@pytest.mark.parametrize("provider", sorted(PROVIDER_DEFAULTS))
def test_known_providers_keep_their_base_url(sent, monkeypatch, provider):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    ev = create_evaluator(f"{provider}:m", api_key="k")
    assert str(ev._client.base_url).rstrip("/") == PROVIDER_DEFAULTS[provider]["base_url"].rstrip("/")
    assert CheckpointStore.evaluator_key_parts(ev) == (provider, "m")
    custom = create_evaluator(f"{provider}:m", api_key="k", base_url="https://local.invalid/v1")
    assert CheckpointStore.evaluator_key_parts(custom) != (provider, "m")


def test_checkpoint_distinguishes_endpoints_for_the_same_model(sent, monkeypatch):
    first = "http://127.0.0.1:8000/v1"
    second = "http://127.0.0.1:8001/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", first)
    ev = create_evaluator("vllm:m", api_key="k")
    monkeypatch.setenv("OPENAI_BASE_URL", second)
    other = create_evaluator("vllm:m", api_key="k")
    same = create_evaluator("vllm:m", api_key="rotated", base_url=first + "/")
    distinct_path = create_evaluator("vllm:m", api_key="k", base_url=first + "//")
    parts = CheckpointStore.evaluator_key_parts(ev)
    assert first not in repr(parts)
    assert parts != CheckpointStore.evaluator_key_parts(other)
    assert parts != CheckpointStore.evaluator_key_parts(distinct_path)
    assert parts == CheckpointStore.evaluator_key_parts(same)
    assert sent == []


def test_checkpoint_preserves_a_slash_in_the_endpoint_query(sent):
    url = "https://local.invalid/v1?target=one"
    first = create_evaluator("vllm:m", api_key="k", base_url=url)
    second = create_evaluator("vllm:m", api_key="k", base_url=url + "/")
    assert CheckpointStore.evaluator_key_parts(first) != CheckpointStore.evaluator_key_parts(second)


def test_checkpoint_normalizes_only_the_root_slash(sent):
    def parts(suffix):
        ev = create_evaluator("vllm:m", api_key="k", base_url="https://local.invalid" + suffix)
        return CheckpointStore.evaluator_key_parts(ev)

    assert parts("") == parts("/") != parts("//")
    assert parts("?target=one") == parts("/?target=one")
    assert parts("?target=one") != parts("?target=two")
    assert parts("/a%2Fb") != parts("/a/b")


def test_dossier_checkpoint_reopens_across_endpoints(sent, tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    results = []
    for url in ("https://a.invalid", "https://b.invalid", "https://b.invalid/"):
        ev = create_evaluator("vllm:m", api_key="k", base_url=url)
        dossier = extract_dossier("paper", "Synthetic paper", ev, checkpoint=CheckpointStore(path), strict=False)
        results.append(dossier.dossier["research_area"])

    assert results == ["a.invalid", "b.invalid", "b.invalid"]
    assert [request.url.host for request in sent] == ["a.invalid", "b.invalid"]
