"""Safety and large-prompt regression tests for ClaudeCLIOfflineEvaluator."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from p_accept.evaluators import cli_adapters
from p_accept.evaluators.cli_adapters import CLAUDE_ARGV_MAX_BYTES, ClaudeCLIOfflineEvaluator


def _capture_run(monkeypatch, stdout: str):
    calls: list[tuple[list[str], dict]] = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(cli_adapters.subprocess, "run", fake_run)
    monkeypatch.setattr(cli_adapters.time, "sleep", lambda _: None)
    return calls


@pytest.mark.parametrize("user_prompt", ["-model opus", "---"])
def test_short_prompt_uses_double_dash_and_devnull(monkeypatch, user_prompt):
    calls = _capture_run(monkeypatch, json.dumps({"result": '{"ok": 1}'}))

    resp = ClaudeCLIOfflineEvaluator(model="sonnet").complete_json("sys", user_prompt)

    assert resp.parsed == {"ok": 1}
    cmd, kwargs = calls[0]
    sep_idx = cmd.index("--")
    assert cmd[sep_idx + 1].startswith(user_prompt)
    assert sep_idx + 2 == len(cmd)
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert "input" not in kwargs
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"


def test_long_prompt_uses_stdin_pipe_not_argv(monkeypatch):
    calls = _capture_run(monkeypatch, json.dumps({"result": '{"ok": 1}'}))
    long_prompt = "x" * 75_000

    resp = ClaudeCLIOfflineEvaluator().complete_json("sys", long_prompt)

    assert resp.parsed == {"ok": 1}
    cmd, kwargs = calls[0]
    assert "--" not in cmd
    assert all(len(arg) < CLAUDE_ARGV_MAX_BYTES for arg in cmd)
    assert kwargs.get("stdin") is not subprocess.DEVNULL
    assert kwargs["input"].startswith(long_prompt)
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"


def test_utf8_byte_length_triggers_stdin_threshold(monkeypatch):
    calls = _capture_run(monkeypatch, json.dumps({"result": '{"ok": 1}'}))
    suffix = "\n\nReturn ONLY a single valid JSON object."
    # Under 30_000 chars, over 30_000 UTF-8 bytes (3 bytes per char).
    multibyte_prompt = "中" * 10_500
    assert len(multibyte_prompt + suffix) < CLAUDE_ARGV_MAX_BYTES
    assert len((multibyte_prompt + suffix).encode("utf-8")) > CLAUDE_ARGV_MAX_BYTES

    ClaudeCLIOfflineEvaluator().complete_json("sys", multibyte_prompt)

    cmd, kwargs = calls[0]
    assert "--" not in cmd
    assert kwargs["input"] == multibyte_prompt + suffix


def test_exact_argv_byte_limit_stays_on_argv(monkeypatch):
    calls = _capture_run(monkeypatch, json.dumps({"result": '{"ok": 1}'}))
    suffix = "\n\nReturn ONLY a single valid JSON object."
    exact_prompt = "a" * (CLAUDE_ARGV_MAX_BYTES - len(suffix.encode("utf-8")))

    ClaudeCLIOfflineEvaluator().complete_json("sys", exact_prompt)

    cmd, kwargs = calls[0]
    assert "--" in cmd
    assert cmd[-1] == exact_prompt + suffix
    assert kwargs["stdin"] is subprocess.DEVNULL


def test_nul_bytes_are_stripped_from_system_and_user_prompts(monkeypatch):
    calls = _capture_run(monkeypatch, json.dumps({"result": '{"ok": 1}'}))

    ClaudeCLIOfflineEvaluator().complete_json("sys\x00prompt", "user\x00prompt")

    cmd, _ = calls[0]
    sys_val = cmd[cmd.index("--system-prompt") + 1]
    user_val = cmd[cmd.index("--") + 1]
    assert "\x00" not in sys_val
    assert sys_val == "sysprompt"
    assert "\x00" not in user_val
    assert user_val.startswith("userprompt\n\n")


def test_error_envelope_raises_and_retries(monkeypatch):
    calls = _capture_run(
        monkeypatch,
        json.dumps({"is_error": True, "result": "rate limit exceeded"}),
    )

    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        ClaudeCLIOfflineEvaluator().complete_json("sys", "user", retries=2)

    assert len(calls) == 2


@pytest.mark.parametrize(
    "payload",
    [
        json.dumps({"result": None}),
        json.dumps({"result": ""}),
        json.dumps({"result": "   "}),
        json.dumps({"result": 42}),
        json.dumps(["not", "a", "dict"]),
        json.dumps("plain string"),
    ],
)
def test_invalid_envelope_raises_runtime_error(monkeypatch, payload):
    _capture_run(monkeypatch, payload)

    with pytest.raises(RuntimeError):
        ClaudeCLIOfflineEvaluator().complete_json("sys", "user", retries=1)
