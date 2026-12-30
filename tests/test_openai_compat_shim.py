"""Regression tests for native llm-shim timeout decoupling, quiesce gating, supervised routing, and retrieval caching."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from openai import OpenAI, Timeout as OpenAITimeout

from p_accept import cli as cli_mod
from p_accept import presets as presets_mod
from p_accept.evaluators import (
    CheckpointStore,
    OpenAICompatOfflineEvaluator,
    ShimQuiesceError,
    create_evaluator,
    resolve_evaluator_spec,
)
from p_accept.evaluators import openai_compat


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
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _make_shim_evaluator(
    monkeypatch,
    handler,
    *,
    model: str = "gpt-6.3-astra",
    base_url: str = "http://127.0.0.1:18870/v1",
) -> OpenAICompatOfflineEvaluator:
    monkeypatch.delenv("P_ACCEPT_OPENAI_TIMEOUT", raising=False)
    monkeypatch.delenv("LLM_SHIM_LIVE_WEB_SEARCH", raising=False)
    ev = OpenAICompatOfflineEvaluator(
        model=model,
        provider="shim",
        api_key="shim-key",
        base_url=base_url,
    )
    ev._client = OpenAI(
        api_key="shim-key",
        base_url=base_url,
        timeout=ev.timeout,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    return ev


def test_shim_uses_openai_timeout_with_unbounded_read_and_validates_env(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_OPENAI_TIMEOUT", raising=False)
    monkeypatch.delenv("LLM_SHIM_LIVE_WEB_SEARCH", raising=False)

    ev = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra",
        provider="shim",
        api_key="shim-key",
        base_url="http://127.0.0.1:18870/v1",
    )
    assert isinstance(ev.timeout, OpenAITimeout)
    assert ev.timeout.read is None
    assert ev.timeout.connect == 30.0
    assert ev.timeout.write == 120.0
    assert ev.timeout.pool == 60.0

    # Explicit small finite timeout scales connect/write/pool safely.
    monkeypatch.setenv("P_ACCEPT_OPENAI_TIMEOUT", "0.7")
    ev_fast = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra",
        provider="shim",
        api_key="shim-key",
        base_url="http://127.0.0.1:18870/v1",
    )
    assert isinstance(ev_fast.timeout, OpenAITimeout)
    assert ev_fast.timeout.read == pytest.approx(0.7)
    assert ev_fast.timeout.connect == pytest.approx(0.7)

    # Reject inf, nan, negative.
    for bad in ("inf", "nan", "-5", "abc"):
        monkeypatch.setenv("P_ACCEPT_OPENAI_TIMEOUT", bad)
        with pytest.raises(ValueError, match="P_ACCEPT_OPENAI_TIMEOUT"):
            OpenAICompatOfflineEvaluator(
                model="gpt-6.3-astra",
                provider="shim",
                api_key="shim-key",
                base_url="http://127.0.0.1:18870/v1",
            )


def test_shim_quiesce_gate_allows_confirmed_retry_and_aborts_unconfirmed(monkeypatch):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    users_seen: list[str] = []
    releases: list[str] = []

    def handler_retry_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        users_seen.append(body.get("user"))
        if len(users_seen) == 1:
            return httpx.Response(504, json={"error": {"message": "gateway timeout"}})
        return _ok_completion("gpt-6.3-astra")

    def fake_release_ok(base_url, api_key, attempt_user, **kwargs):
        releases.append(attempt_user)
        return True, True, "http=200 quiesced=True"

    monkeypatch.setattr(openai_compat, "_release_shim_attempt", fake_release_ok)
    ev = _make_shim_evaluator(monkeypatch, handler_retry_ok)
    resp = ev.complete_json("sys", "usr", retries=3)
    assert resp.parsed == {"ok": 1}
    assert len(users_seen) == 2
    assert users_seen[0] != users_seen[1]
    assert releases == [users_seen[0]]

    # Unconfirmed cancellation MUST abort via ShimQuiesceError(BaseException) with zero blind retry.
    calls_unconfirmed = 0

    def handler_504(request: httpx.Request) -> httpx.Response:
        nonlocal calls_unconfirmed
        calls_unconfirmed += 1
        return httpx.Response(504, json={"error": {"message": "gateway timeout"}})

    monkeypatch.setattr(
        openai_compat,
        "_release_shim_attempt",
        lambda base_url, api_key, attempt_user, **kwargs: (True, False, "http=200 quiesced=False"),
    )
    ev2 = _make_shim_evaluator(monkeypatch, handler_504)
    with pytest.raises(ShimQuiesceError, match="Unconfirmed cancellation"):
        ev2.complete_json("sys", "usr", retries=3)
    assert calls_unconfirmed == 1
    assert not issubclass(ShimQuiesceError, Exception)

    # Final attempt (retries=1) MUST ALSO raise ShimQuiesceError on unconfirmed release
    # so callers like presets.py cannot swallow it into silent lexical fallback.
    calls_final = 0

    def handler_504_final(request: httpx.Request) -> httpx.Response:
        nonlocal calls_final
        calls_final += 1
        return httpx.Response(504, json={"error": {"message": "gateway timeout"}})

    ev3 = _make_shim_evaluator(monkeypatch, handler_504_final)
    with pytest.raises(ShimQuiesceError, match="Unconfirmed cancellation"):
        ev3.complete_json("sys", "usr", retries=1)
    assert calls_final == 1

    # String "false" in JSON body must NOT be treated as truthy quiesced=True.
    import http.server
    import threading

    class _StrFalseRelease(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = b'{"quiesced": "false"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _StrFalseRelease)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ok, quiesced, _ = openai_compat._release_shim_attempt(f"http://127.0.0.1:{port}/v1", "k", "u-1")
        assert ok is True
        assert quiesced is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_5xx_image_error_preserves_vision_while_400_disables_it(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(openai_compat.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        openai_compat,
        "_release_shim_attempt",
        lambda base_url, api_key, attempt_user, **kwargs: (True, True, "ok"),
    )
    img = tmp_path / "m.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

    has_image_flags: list[bool] = []

    def handler_502(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][1]["content"]
        has_image_flags.append(isinstance(content, list) and any(p.get("type") == "image_url" for p in content))
        if len(has_image_flags) == 1:
            return httpx.Response(502, json={"error": {"message": "502 image upload timeout"}})
        return _ok_completion("gpt-6.3-astra")

    ev = _make_shim_evaluator(monkeypatch, handler_502)
    ev.complete_json("sys", "usr", image_paths=[img], retries=2)
    ev.complete_json("sys", "usr", image_paths=[img], retries=1)
    assert has_image_flags == [True, True, True]
    assert ev.supports_vision is True

    # Explicit 400 unsupported vision still falls back cleanly.
    flags_400: list[bool] = []

    def handler_400(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        content = body["messages"][1]["content"]
        flags_400.append(isinstance(content, list))
        if len(flags_400) == 1:
            return httpx.Response(400, json={"error": {"message": "model does not support image vision inputs"}})
        return _ok_completion("gpt-6.3-astra")

    ev_400 = _make_shim_evaluator(monkeypatch, handler_400)
    ev_400.complete_json("sys", "usr", image_paths=[img], retries=2)
    assert flags_400 == [True, False]
    assert ev_400.supports_vision is False


def test_supervised_llm_shim_discovery_and_provider_guards(monkeypatch):
    env = {
        "LLM_SHIM_URL": "http://127.0.0.1:18870",
        "LLM_SHIM_MODEL": "gpt-6.3-astra",
        "OPENAI_API_KEY": "shim-bearer",
        "P_ACCEPT_HOST_MODEL": "claude-opus",
    }
    spec, reason = resolve_evaluator_spec("auto", env=env)
    assert spec == "shim:gpt-6.3-astra"
    assert "llm-shim" in reason

    monkeypatch.setenv("LLM_SHIM_URL", "http://127.0.0.1:18870")
    monkeypatch.setenv("LLM_SHIM_MODEL", "gpt-6.3-astra")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:18870/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "shim-bearer")
    monkeypatch.delenv("LLM_SHIM_LIVE_WEB_SEARCH", raising=False)

    with pytest.raises(ValueError, match="Refusing bare 'codex:'"):
        create_evaluator("codex:gpt-6.3-astra")

    with pytest.raises(ValueError, match="Refusing provider 'openai'"):
        create_evaluator("openai:gpt-4.1")

    with pytest.raises(ValueError, match="Refusing provider 'local'"):
        create_evaluator("local:gpt-6.3-astra")

    with pytest.raises(ValueError, match="Refusing provider 'local'"):
        create_evaluator("local:gpt-6.3-astra", base_url="http://127.0.0.1:18870/v1")

    # Outside supervised llm-shim run, custom alias providers remain allowed unchanged.
    monkeypatch.delenv("LLM_SHIM_URL", raising=False)
    ev_unsupervised = create_evaluator("local:gpt-6.3-astra", api_key="k", base_url="http://127.0.0.1:18870/v1")
    assert ev_unsupervised.provider == "local"

    monkeypatch.setenv("LLM_SHIM_URL", "http://127.0.0.1:18870")
    monkeypatch.setenv("LLM_SHIM_LIVE_WEB_SEARCH", "1")
    with pytest.raises(ValueError, match="live web search"):
        create_evaluator("shim:gpt-6.3-astra")


def test_shim_cache_identity_stable_across_ports_and_separates_modes(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_CACHE_ENDPOINT", raising=False)
    monkeypatch.delenv("LLM_SHIM_LIVE_WEB_SEARCH", raising=False)
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/raw")

    ev_p1 = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider="shim", api_key="k", base_url="http://127.0.0.1:18870/v1"
    )
    ev_p2 = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider="shim", api_key="k", base_url="http://127.0.0.1:19999/v1"
    )
    assert CheckpointStore.evaluator_key_parts(ev_p1) == CheckpointStore.evaluator_key_parts(ev_p2)

    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/wrapped")
    ev_wrapped = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider="shim", api_key="k", base_url="http://127.0.0.1:18870/v1"
    )
    assert CheckpointStore.evaluator_key_parts(ev_p1) != CheckpointStore.evaluator_key_parts(ev_wrapped)

    # Even when P_ACCEPT_CACHE_ENDPOINT override is set, supervised LLM_SHIM_CACHE_IDENTITY
    # MUST still separate high/medium and raw/wrapped modes.
    monkeypatch.setenv("P_ACCEPT_CACHE_ENDPOINT", "custom-ns")
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/raw")
    ev_ov_raw = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider="shim", api_key="k", base_url="http://127.0.0.1:18870/v1"
    )
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/wrapped")
    ev_ov_wrap = OpenAICompatOfflineEvaluator(
        model="gpt-6.3-astra", provider="shim", api_key="k", base_url="http://127.0.0.1:18870/v1"
    )
    assert CheckpointStore.evaluator_key_parts(ev_ov_raw) != CheckpointStore.evaluator_key_parts(ev_ov_wrap)


def test_retrieval_cache_respects_top_k_catalog_and_shim_identity_and_propagates_quiesce(monkeypatch, tmp_path: Path):
    cache_path = tmp_path / "retrieval_cache.json"
    monkeypatch.setattr(presets_mod, "_retrieval_cache_path", lambda: cache_path)
    monkeypatch.delenv("P_ACCEPT_CACHE_ENDPOINT", raising=False)
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/raw")

    papers = [
        {"id": f"p{i}", "title": f"Test-time scaling paper {i}", "area": "NLP", "tier": "Main", "keywords": "verifier"}
        for i in range(50)
    ]
    preset = {"venue": "ACL", "year": 2026}
    active_papers = list(papers)
    monkeypatch.setattr(presets_mod, "resolve_preset", lambda *a, **kw: preset)
    monkeypatch.setattr(presets_mod, "load_preset_papers", lambda *a, **kw: active_papers)

    requested_n: list[int] = []

    class _FakeEv:
        def complete_json(self, sys_p, usr_p, **kwargs):
            if "selecting the" in usr_p:
                import re
                m = re.search(r"selecting the (\d+) MOST RELEVANT", usr_p)
                want = int(m.group(1))
                requested_n.append(want)
                prefix = active_papers[0]["id"][0]
                return type("R", (), {
                    "parsed": {
                        "candidate_contribution_type": "algorithm_method",
                        "selected": [
                            {"id": f"{prefix}{i}", "topic": 5, "problem": 5, "method": 5, "contribution": 5, "contribution_type": "algorithm_method"}
                            for i in range(want)
                        ],
                    }
                })()
            return type("R", (), {"parsed": {"expanded_terms": ["verifier"], "target_areas": ["NLP"]}})()

    monkeypatch.setattr("p_accept.evaluators.create_evaluator", lambda spec, **kw: _FakeEv())

    _, res10 = presets_mod.search_preset_peers(
        "candidate abstract", "ACL", candidate_title="candidate title", top_k=10, rerank_model="shim:gpt-6.3-astra"
    )
    _, res40 = presets_mod.search_preset_peers(
        "candidate abstract", "ACL", candidate_title="candidate title", top_k=40, rerank_model="shim:gpt-6.3-astra"
    )
    assert requested_n == [25, 40]
    assert len(res10) == 10
    assert len(res40) == 40
    assert all(r.get("relevance_4d_score") is not None for r in res40)

    # Changing shim identity must miss the previous retrieval cache.
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/high/wrapped")
    presets_mod.search_preset_peers(
        "candidate abstract", "ACL", candidate_title="candidate title", top_k=10, rerank_model="shim:gpt-6.3-astra"
    )
    assert requested_n == [25, 40, 25]

    # Changing catalog contents (same length) must also miss the retrieval cache.
    active_papers = [
        {"id": f"q{i}", "title": f"Different benchmark paper {i}", "area": "NLP", "tier": "Main", "keywords": "verifier"}
        for i in range(50)
    ]
    presets_mod.search_preset_peers(
        "candidate abstract", "ACL", candidate_title="candidate title", top_k=10, rerank_model="shim:gpt-6.3-astra"
    )
    assert requested_n == [25, 40, 25, 25]

    # ShimQuiesceError MUST NOT be swallowed into silent lexical fallback.
    class _QuiesceEv:
        def complete_json(self, *a, **kw):
            raise ShimQuiesceError("unconfirmed release")

    monkeypatch.setattr("p_accept.evaluators.create_evaluator", lambda spec, **kw: _QuiesceEv())
    monkeypatch.setenv("LLM_SHIM_CACHE_IDENTITY", "shim://codex/gpt-6.3-astra/medium/raw")
    with pytest.raises(ShimQuiesceError, match="unconfirmed release"):
        presets_mod.search_preset_peers(
            "candidate abstract", "ACL", candidate_title="candidate title", top_k=10, rerank_model="shim:gpt-6.3-astra"
        )

    # Under LLM_SHIM_URL, non-shim retrieval aliases (like local:) must fail closed in BOTH
    # search_preset_peers (no silent lexical fallback) and _semantic_rerank_papers (before cache lookup).
    monkeypatch.setenv("LLM_SHIM_URL", "http://127.0.0.1:18870")
    with pytest.raises(ValueError, match="Refusing retrieval model 'local:gpt-6.3-astra'"):
        presets_mod.search_preset_peers(
            "candidate abstract", "ACL", candidate_title="candidate title", top_k=10, rerank_model="local:gpt-6.3-astra"
        )
    with pytest.raises(ValueError, match="Refusing retrieval model 'local:gpt-6.3-astra'"):
        presets_mod._semantic_rerank_papers(
            active_papers,
            "candidate abstract",
            "candidate title",
            venue="ACL",
            ref_year=2026,
            top_k=10,
            rerank_model="local:gpt-6.3-astra",
            allowed_tiers=None,
        )


def test_cli_workers_default_is_16():
    parser = cli_mod.build_parser()
    args = parser.parse_args(["evaluate", "--candidate", "paper.pdf", "--venue", "ACL"])
    assert args.workers == 16


def test_raw_reply_dump_preserves_oversized_and_never_retries_on_local_disk_error(monkeypatch, tmp_path: Path):
    dump_dir = tmp_path / "raw_replies"
    monkeypatch.setenv("P_ACCEPT_RAW_REPLY_DIR", str(dump_dir))
    calls = 0
    big_payload = json.dumps({"ok": 1, "pad": "x" * 13000})

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ok_completion("gpt-6.3-astra", content=big_payload)

    ev = _make_shim_evaluator(monkeypatch, handler)
    resp = ev.complete_json("sys", "usr", retries=3)
    assert resp.parsed["ok"] == 1
    assert calls == 1
    saved = list(dump_dir.glob("raw_*.json"))
    assert len(saved) == 1
    assert (dump_dir.stat().st_mode & 0o777) == 0o700
    assert (saved[0].stat().st_mode & 0o777) == 0o600
    rec = json.loads(saved[0].read_text(encoding="utf-8"))
    assert rec["reason"] == "oversized_reply" and rec["raw_chars"] == len(big_payload)

    # Even if raw reply directory is unwritable, valid 200 reply must NOT trigger a retry.
    blocked = tmp_path / "blocked_file"
    blocked.write_text("not a dir", encoding="utf-8")
    monkeypatch.setenv("P_ACCEPT_RAW_REPLY_DIR", str(blocked / "nested"))
    calls = 0
    ev2 = _make_shim_evaluator(monkeypatch, handler)
    resp2 = ev2.complete_json("sys", "usr", retries=3)
    assert resp2.parsed["ok"] == 1
    assert calls == 1

