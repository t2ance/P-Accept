"""Factory for pluggable strict-offline LLM evaluators."""

from __future__ import annotations

import os

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.cli_adapters import ClaudeCLIOfflineEvaluator, CodexCLIOfflineEvaluator
from p_accept.evaluators.discovery import probe_ollama_model, resolve_evaluator_spec
from p_accept.evaluators.openai_compat import OpenAICompatOfflineEvaluator, ShimQuiesceError
from p_accept.evaluators.subagent import (
    EXIT_SUBAGENT_PENDING,
    HostSubagentOfflineEvaluator,
    SubagentTasksPending,
    export_subagent_tasks,
    submit_subagent_results,
)


class CachedOfflineEvaluator(BaseOfflineEvaluator):
    """Read-only evaluator backed by precomputed strict-offline workflow checkpoints (e.g., Antigravity Gemini)."""

    supports_vision: bool = True

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict | None = None,
        image_paths: list | None = None,
        retries: int = 1,
    ) -> EvalResponse:
        raise RuntimeError(
            f"Cache miss for workflow-backed evaluator {self.provider}:{self.model}. "
            "Run the corresponding workflow script to populate its JSONL checkpoint first."
        )


def create_evaluator(
    spec: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    reasoning_effort: str | None = None,
) -> BaseOfflineEvaluator:
    """Create an offline evaluator from a spec string like:
    - 'codex:gpt-6.2-sol'
    - 'codex:gpt-6.2-astra'
    - 'antigravity:gemini-4-neon'
    - 'antigravity:gemini-carbon'
    - 'deepseek:deepseek-v4-pro'
    - 'openai:gpt-4.1-mini'
    - 'claude:default'
    """
    if ":" in spec:
        provider, model = spec.split(":", 1)
    else:
        provider, model = "openrouter", spec

    provider = provider.strip().lower()
    model = model.strip()

    if provider in ("codex", "codex-cli"):
        if (os.environ.get("LLM_SHIM_URL") or "").strip():
            raise ValueError(
                f"Refusing bare '{provider}:' evaluator inside a supervised `llm-shim run` environment; "
                f"use 'shim:{model}' so calls route through the metered shim."
            )
        return CodexCLIOfflineEvaluator(model=model, reasoning_effort=reasoning_effort)
    if provider in ("claude", "claude-cli"):
        return ClaudeCLIOfflineEvaluator(model=model)
    if provider in ("antigravity", "workflow-cache"):
        return CachedOfflineEvaluator(provider=provider, model=model)
    if provider in ("host", "host-subagent", "subagent"):
        return HostSubagentOfflineEvaluator(model=model)
    return OpenAICompatOfflineEvaluator(
        model=model,
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        reasoning_effort=reasoning_effort,
    )


__all__ = [
    "BaseOfflineEvaluator",
    "CheckpointStore",
    "EvalResponse",
    "OpenAICompatOfflineEvaluator",
    "ShimQuiesceError",
    "CodexCLIOfflineEvaluator",
    "ClaudeCLIOfflineEvaluator",
    "HostSubagentOfflineEvaluator",
    "SubagentTasksPending",
    "EXIT_SUBAGENT_PENDING",
    "export_subagent_tasks",
    "submit_subagent_results",
    "resolve_evaluator_spec",
    "probe_ollama_model",
    "create_evaluator",
]
