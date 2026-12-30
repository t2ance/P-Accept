"""Automatic detection of strict-offline evaluator backends with host-subagent fallback."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

# Markers set on agent-run commands. Installed CLIs, IDE terminals and API keys
# alone do not identify the agent that invoked us.
NON_CODEX_HOST_MARKERS = (
    "CLAUDECODE", "CLAUDE_CODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_ENTRYPOINT",
    "GEMINI_CLI",
    "ANTIGRAVITY_AGENT", "ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_CLI_ALIAS",
    "CURSOR_AGENT", "CURSOR_TRACE_ID",
)

# Ordered API-key backends checked when no authenticated Codex CLI is available.
API_BACKEND_DEFAULTS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini", "GEMINI_API_KEY", "gemini:gemini-2.5-pro", "P_ACCEPT_GEMINI_MODEL"),
    ("openai", "OPENAI_API_KEY", "openai:gpt-4.1", "P_ACCEPT_OPENAI_MODEL"),
    ("openrouter", "OPENROUTER_API_KEY", "openrouter:openai/gpt-4.1", "P_ACCEPT_OPENROUTER_MODEL"),
    ("deepseek", "DEEPSEEK_API_KEY", "deepseek:deepseek-chat", "P_ACCEPT_DEEPSEEK_MODEL"),
)


def _has_opencode_key(provider: str, home: Path | None = None) -> bool:
    auth_path = (home or Path.home()) / ".local" / "share" / "opencode" / "auth.json"
    if not auth_path.exists():
        return False
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
        entry = data.get(provider)
        return isinstance(entry, dict) and bool(entry.get("key"))
    except Exception:
        return False


def probe_ollama_model(base_url: str = "http://127.0.0.1:11434", timeout: float = 0.8) -> str | None:
    """Return a local Ollama chat model tag if a daemon is reachable, else None.

    Embedding models are skipped, and the first tag the capability gate allows wins.
    If every chat tag is blocked, the first one is returned so the gate can explain why.
    """
    from p_accept.sanity import classify_evaluator_model

    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = payload.get("models") or []
        names = [str(item["name"]) for item in models if isinstance(item, dict) and item.get("name")]
        chat = [n for n in names if "embed" not in n.lower()]
        for name in chat:
            if not classify_evaluator_model(f"ollama:{name}")["blocked"]:
                return name
        if names:
            return (chat or names)[0]
    except Exception:
        return None
    return None


def resolve_evaluator_spec(
    spec: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
    ollama_probe_fn: Callable[[], str | None] = probe_ollama_model,
    home: Path | None = None,
) -> tuple[str, str]:
    """Resolve `--model` into a concrete evaluator spec and a human-readable selection reason.

    A configured P_ACCEPT_HOST_MODEL or recognized non-Codex agent session
    uses isolated host subagents before any discovery. Otherwise auto tries:
      1. Authenticated `codex` CLI (`codex login status`) -> `codex:gpt-6.2-sol`
      2. Configured API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`)
      3. Installed `claude` CLI (`claude --version`) -> `claude:default`
      4. Running local Ollama daemon -> `ollama:<first chat model the gate allows>`
      5. Host-subagent fallback -> `host:subagent` (uses the host agent's built-in model via isolated subagents)
    """
    eff_env = os.environ if env is None else env
    raw = (spec or "auto").strip()
    low = raw.lower()
    host_model = (eff_env.get("P_ACCEPT_HOST_MODEL") or "").strip()

    if low in ("host", "host:auto", "subagent", "subagent:auto"):
        return f"host:{host_model or 'subagent'}", "explicit host subagent mode"

    if low != "auto":
        return raw, "explicit model spec"

    # 0. Supervised `llm-shim run` environment takes precedence over host markers, bare CLIs, and public keys.
    shim_url = (eff_env.get("LLM_SHIM_URL") or "").strip()
    shim_model = (eff_env.get("LLM_SHIM_MODEL") or "").strip()
    if shim_url and shim_model:
        return f"shim:{shim_model}", "supervised llm-shim environment detected"

    if host_model:
        return f"host:{host_model}", "host model selected by P_ACCEPT_HOST_MODEL"
    for marker in NON_CODEX_HOST_MARKERS:
        if (eff_env.get(marker) or "").strip().lower() not in ("", "0", "false", "no", "off"):
            return "host:subagent", f"{marker} detected, using isolated host subagents"
    if eff_env.get("CURSOR_EXTENSION_HOST_ROLE") == "agent-exec":
        return "host:subagent", "CURSOR_EXTENSION_HOST_ROLE=agent-exec, using isolated host subagents"

    # 1. Authenticated Codex CLI
    if which_fn("codex"):
        try:
            proc = run_fn(
                ["codex", "login", "status"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if getattr(proc, "returncode", 1) == 0:
                codex_model = (eff_env.get("P_ACCEPT_CODEX_MODEL") or "").strip() or "gpt-6.2-sol"
                return f"codex:{codex_model}", "authenticated Codex CLI detected"
        except Exception:
            pass

    # 2. Configured API-key backends
    for provider, env_var, default_spec, model_override_var in API_BACKEND_DEFAULTS:
        if (eff_env.get(env_var) or "").strip() or _has_opencode_key(provider, home=home):
            override_m = (eff_env.get(model_override_var) or "").strip()
            resolved = f"{provider}:{override_m}" if override_m else default_spec
            return resolved, f"{env_var} credentials detected"

    # 3. Claude Code CLI
    if which_fn("claude"):
        try:
            proc = run_fn(
                ["claude", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if getattr(proc, "returncode", 1) == 0:
                return "claude:default", "Claude Code CLI detected"
        except Exception:
            pass

    # 4. Running local Ollama server
    ollama_tag = ollama_probe_fn()
    if ollama_tag:
        return f"ollama:{ollama_tag}", "running local Ollama server detected"

    # 5. Seamless fallback to host agent's built-in model via isolated subagents
    return (
        "host:subagent",
        "no local CLI or API key backend detected; falling back to isolated host subagent mode",
    )
