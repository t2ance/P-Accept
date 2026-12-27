"""Strict-offline CLI evaluator adapters (Codex CLI, Claude Code CLI).

Runs CLI tools inside a fresh empty temporary working directory with web search
and external tools explicitly disabled so the evaluator cannot read local files
or browse the internet.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse, extract_json_object

DEFAULT_CODEX_EFFORT = "medium"
CODEX_REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max", "ultra")
# Stay below the Windows CreateProcess ~32 KiB command-line limit when passing prompts via argv.
CLAUDE_ARGV_MAX_BYTES = 30_000


def _parse_claude_envelope(stdout: str) -> str:
    envelope = json.loads(stdout)
    if not isinstance(envelope, dict):
        raise RuntimeError(f"claude envelope must be a JSON object, got {type(envelope).__name__}")
    if envelope.get("is_error"):
        detail = str(envelope.get("result") or stdout)[-500:]
        raise RuntimeError(f"claude returned error envelope: {detail}")
    raw_text = envelope.get("result")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError(f"claude envelope missing non-empty string result: {stdout[-500:]}")
    return raw_text


class CodexCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `codex exec` in strict offline, read-only, empty-dir mode."""

    provider = "codex-cli"
    supports_vision: bool = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        timeout: float = 600.0,
        *,
        reasoning_effort: str | None = None,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort if reasoning_effort is not None else DEFAULT_CODEX_EFFORT
        if self.reasoning_effort not in CODEX_REASONING_EFFORTS:
            raise ValueError(f"Invalid Codex reasoning effort: {self.reasoning_effort!r}")

    @property
    def cache_options(self) -> tuple[str, ...]:
        # Keep existing checkpoints usable by default. Opt-in efforts get separate entries.
        return () if self.reasoning_effort == DEFAULT_CODEX_EFFORT else (self.reasoning_effort,)

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        full_prompt = (
            f"SYSTEM INSTRUCTIONS:\n{system_prompt}\n\n"
            f"USER TASK:\n{user_prompt}\n\n"
            "Return ONLY a single valid JSON object with no surrounding markdown."
        ).replace("\x00", "")
        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_codex_") as tmpdir:
                out_file = Path(tmpdir) / "last_msg.txt"
                cmd = [
                    "codex",
                    "exec",
                    "--ephemeral",
                    "--ignore-user-config",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "read-only",
                    "-m",
                    self.model,
                    "-c",
                    'web_search="disabled"',
                    "-c",
                    f'model_reasoning_effort="{self.reasoning_effort}"',
                    "-o",
                    str(out_file),
                ]
                for feature in ("apps", "plugins", "shell_tool", "unified_exec", "multi_agent"):
                    cmd.extend(["--disable", feature])
                if image_paths:
                    for img in image_paths:
                        img_p = Path(img)
                        if img_p.exists():
                            cmd.extend(["-i", str(img_p.resolve())])
                cmd.append("-")
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=tmpdir,
                        input=full_prompt,
                        capture_output=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout,
                        check=False,
                    )
                    latency = time.perf_counter() - t0
                    raw_text = out_file.read_text(encoding="utf-8") if out_file.exists() else proc.stdout
                    if proc.returncode != 0 and not raw_text.strip():
                        err_msg = proc.stderr[-600:]
                        raise RuntimeError(f"codex exec rc={proc.returncode}: {err_msg}")
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    if attempt + 1 < retries:
                        msg_l = str(exc).lower()
                        # Fast-fail if Codex usage/quota limit is hit so caller can pause cleanly
                        if any(k in msg_l for k in ("usage limit", "quota", "rate limit", "too many requests", "429")):
                            time.sleep(5.0)
                        else:
                            time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"CodexCLIOfflineEvaluator failed: {last_err}") from last_err


class ClaudeCLIOfflineEvaluator(BaseOfflineEvaluator):
    """Wraps `claude -p --tools ""` in strict zero-tools offline mode."""

    provider = "claude-cli"
    supports_vision: bool = False

    def __init__(self, model: str | None = None, timeout: float = 180.0) -> None:
        self.model = model or "default"
        self.timeout = timeout

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        clean_system = system_prompt.replace("\x00", "")
        clean_user = user_prompt.replace("\x00", "")
        full_user_prompt = clean_user + "\n\nReturn ONLY a single valid JSON object."
        use_stdin = len(full_user_prompt.encode("utf-8")) > CLAUDE_ARGV_MAX_BYTES

        last_err: Exception | None = None
        for attempt in range(retries):
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="p_accept_claude_") as tmpdir:
                cmd = [
                    "claude",
                    "-p",
                    "--tools",
                    "",
                    "--strict-mcp-config",
                    "--no-session-persistence",
                    "--system-prompt",
                    clean_system,
                    "--output-format",
                    "json",
                ]
                if self.model != "default":
                    cmd.extend(["--model", self.model])
                run_kwargs: dict[str, Any] = {
                    "cwd": tmpdir,
                    "capture_output": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "timeout": self.timeout,
                    "check": False,
                }
                if use_stdin:
                    run_kwargs["input"] = full_user_prompt
                else:
                    # Terminate option parsing so prompts starting with '-' are never read as flags.
                    cmd.extend(["--", full_user_prompt])
                    run_kwargs["stdin"] = subprocess.DEVNULL
                try:
                    proc = subprocess.run(cmd, **run_kwargs)
                    latency = time.perf_counter() - t0
                    if proc.returncode != 0:
                        raise RuntimeError(f"claude rc={proc.returncode}: {proc.stderr[-500:]}")
                    raw_text = _parse_claude_envelope(proc.stdout)
                    parsed = extract_json_object(raw_text)
                    return EvalResponse(
                        model=self.model,
                        provider=self.provider,
                        raw_text=raw_text,
                        parsed=parsed,
                        latency_s=round(latency, 3),
                        offline_verified=True,
                    )
                except Exception as exc:
                    last_err = exc
                    if attempt + 1 < retries:
                        time.sleep(2.0 ** (attempt + 1))

        raise RuntimeError(f"ClaudeCLIOfflineEvaluator failed: {last_err}") from last_err
