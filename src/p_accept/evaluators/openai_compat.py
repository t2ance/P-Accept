"""Strict-offline OpenAI-compatible evaluator (OpenRouter, OpenAI, DeepSeek, local vLLM/Ollama).

Guarantees offline isolation during inference by:
1. Passing zero tools / zero function-calling schemas.
2. Explicitly rejecting web-search suffixes (e.g., OpenRouter ':online') and disabling plugins.
3. Sending pure stateless chat completions with no external state or network plugins.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from openai import (
    AuthenticationError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse, extract_json_object

REASONING_MIN_OUTPUT_TOKENS = 4096
MAX_RETRY_OUTPUT_TOKENS = 16384

_REASONING_MODEL_RE = re.compile(
    r"(?:^|[/:_-])(?:o[134](?:$|[-._:])|r1(?:$|[-._:])|gpt-5|gemini-2\.5|gemini-3|deepseek-reasoner|qwq)",
    re.IGNORECASE,
)
_FIXED_TEMPERATURE_MODEL_RE = re.compile(
    r"(?:^|[/:_-])(?:o[134](?:$|[-._:])|r1(?:$|[-._:])|gpt-5)",
    re.IGNORECASE,
)


def _is_reasoning_model(model: str) -> bool:
    """Return True for reasoning/thinking models that spend output tokens before replying."""
    return bool(_REASONING_MODEL_RE.search(model))


def _rejects_custom_temperature(model: str) -> bool:
    """Return True for models that reject non-default temperature values."""
    return bool(_FIXED_TEMPERATURE_MODEL_RE.search(model))


def _retry_delay_s(attempt: int, exc: Exception) -> float:
    """Compute bounded retry backoff, honoring numeric Retry-After headers on 429s."""
    sleep_s = min(2.0 ** (attempt + 1), 15.0)
    if isinstance(exc, RateLimitError):
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is not None:
            raw = headers.get("retry-after") or headers.get("Retry-After")
            if raw is not None:
                try:
                    parsed = float(raw)
                except (TypeError, ValueError):
                    parsed = None
                if parsed is not None and math.isfinite(parsed):
                    return min(max(parsed, sleep_s), 15.0)
    return sleep_s

PROVIDER_DEFAULTS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_var": "OPENROUTER_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_var": "OPENAI_API_KEY",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "env_var": "DEEPSEEK_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_var": "GEMINI_API_KEY",
    },
    "ollama": {
        "base_url": "http://127.0.0.1:11434/v1",
        "env_var": "OLLAMA_API_KEY",
    },
}


def _resolve_api_key(provider: str, api_key: str | None = None) -> str:
    """Resolve API key from explicit arg, env var, or local opencode config (never logged)."""
    if api_key:
        return api_key
    cfg = PROVIDER_DEFAULTS.get(provider, {})
    env_var = cfg.get("env_var", "OPENAI_API_KEY")
    if os.environ.get(env_var):
        return os.environ[env_var]
    if provider == "ollama":
        return "ollama"

    # Fallback: check local opencode CLI auth store if user configured credentials there
    opencode_auth = Path.home() / ".local" / "share" / "opencode" / "auth.json"
    if opencode_auth.exists():
        try:
            data = json.loads(opencode_auth.read_text(encoding="utf-8"))
            entry = data.get(provider)
            if isinstance(entry, dict) and entry.get("key"):
                return str(entry["key"])
        except Exception:
            pass

    raise RuntimeError(
        f"No API key found for provider '{provider}'. "
        f"Set environment variable {env_var} or configure credentials."
    )


class OpenAICompatOfflineEvaluator(BaseOfflineEvaluator):
    """Pure chat-completion evaluator with zero tools and web search disabled."""

    supports_vision: bool = True

    @staticmethod
    def _guess_image_mime(path: Path) -> str:
        ext = path.suffix.lower()
        return {
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }.get(ext, "image/jpeg")

    def __init__(
        self,
        model: str,
        provider: str = "openrouter",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
        use_response_format: bool = True,
    ) -> None:
        if ":online" in model.lower():
            raise ValueError(
                f"Refusing model '{model}': ':online' web-search suffix violates strict offline isolation!"
            )
        self.provider = provider
        self.model = model
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.use_response_format = use_response_format
        self._state_lock = threading.Lock()
        self._send_reasoning = True

        cfg = PROVIDER_DEFAULTS.get(provider, {})
        resolved_base = base_url or cfg.get("base_url")
        # The OpenAI client falls back to api.openai.com, so an unknown prefix needs an explicit endpoint.
        if not resolved_base and not os.environ.get("OPENAI_BASE_URL"):
            raise ValueError(
                f"Unknown evaluator provider '{provider}'. Use a supported prefix "
                f"(codex, claude, host, {', '.join(PROVIDER_DEFAULTS)}), or set OPENAI_BASE_URL "
                "(or pass base_url) to an OpenAI-compatible endpoint for a custom provider."
            )
        resolved_key = _resolve_api_key(provider, api_key)

        default_headers: dict[str, str] = {}
        if provider == "openrouter":
            default_headers["X-Title"] = "P-Accept Offline Evaluator"

        # Disable SDK-level retries so complete_json is the single owner of retry attempts.
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=0,
            default_headers=default_headers or None,
        )
        # Keep default-provider checkpoints usable while separating custom deployments of the same model.
        url = self._client.base_url
        # raw_path supplies the implicit root slash without decoding escaped paths or changing the query.
        endpoint = str(url.copy_with(raw_path=url.raw_path))
        options: list[str] = []
        if endpoint.removesuffix("/") != cfg.get("base_url", "").removesuffix("/"):
            options.append(CheckpointStore.make_key("endpoint", endpoint))
        if reasoning_effort is not None:
            options.append(CheckpointStore.make_key("reasoning", reasoning_effort))
        self.cache_options: tuple[str, ...] = tuple(options)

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
        last_err: Exception | None = None
        valid_imgs = [Path(p) for p in (image_paths or []) if Path(p).exists()]
        is_reasoning = _is_reasoning_model(self.model) or self.reasoning_effort is not None
        effective_max_tokens = (
            max(max_tokens, REASONING_MIN_OUTPUT_TOKENS) if is_reasoning else max_tokens
        )
        for attempt in range(retries):
            t0 = time.perf_counter()
            finish_reason: str | None = None
            with self._state_lock:
                use_response_format = self.use_response_format
                supports_vision = self.supports_vision
                send_reasoning = self._send_reasoning
            send_images = bool(valid_imgs and supports_vision)
            sent_reasoning = False
            try:
                if send_images and valid_imgs:
                    user_content: str | list[dict[str, Any]] = [
                        {"type": "text", "text": user_prompt},
                        *[
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        f"data:{self._guess_image_mime(img_p)};base64,"
                                        f"{base64.b64encode(img_p.read_bytes()).decode('ascii')}"
                                    )
                                },
                            }
                            for img_p in valid_imgs
                        ],
                    ]
                else:
                    user_content = user_prompt

                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
                # Some reasoning models reject non-default temperature; only pass temperature if compatible
                if not _rejects_custom_temperature(self.model):
                    kwargs["temperature"] = temperature

                if use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}

                extra_body: dict[str, Any] = {}
                if self.provider == "openai":
                    # api.openai.com deprecates max_tokens and o-series models reject it. Sent via extra_body
                    # because older openai SDKs allowed by pyproject (>=1.30) have no max_completion_tokens keyword.
                    extra_body["max_completion_tokens"] = effective_max_tokens
                else:
                    kwargs["max_tokens"] = effective_max_tokens
                if self.provider == "openrouter":
                    # Explicitly disable any OpenRouter web-search plugins
                    extra_body["plugins"] = []
                    if send_reasoning:
                        if self.reasoning_effort is not None:
                            extra_body["reasoning"] = {"effort": self.reasoning_effort}
                            sent_reasoning = True
                        elif "gemini-3" in self.model.lower():
                            # Minimal reasoning avoids thinking-token truncation while staying fast & crisp
                            extra_body["reasoning"] = {"effort": "minimal"}
                            sent_reasoning = True
                        elif "gpt-5" in self.model.lower():
                            extra_body["reasoning"] = {"effort": "low"}
                            sent_reasoning = True

                if extra_body:
                    kwargs["extra_body"] = extra_body

                resp = self._client.chat.completions.create(**kwargs)
                latency = time.perf_counter() - t0
                choice = resp.choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                msg = choice.message
                raw_text = msg.content or ""
                usage = resp.usage
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)

                parsed = extract_json_object(raw_text)
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text=raw_text,
                    parsed=parsed,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_s=round(latency, 3),
                    offline_verified=True,
                    metadata={"vision_used": bool(send_images and valid_imgs)},
                )
            except (AuthenticationError, PermissionDeniedError, NotFoundError):
                raise
            except Exception as exc:
                last_err = exc
                if isinstance(exc, ValueError) and finish_reason == "length":
                    effective_max_tokens = max(
                        effective_max_tokens,
                        min(effective_max_tokens * 2, MAX_RETRY_OUTPUT_TOKENS),
                    )
                # extract_json_object raises ValueError quoting the model reply; only API errors drive the fallbacks
                err_str = "" if isinstance(exc, ValueError) else str(exc).lower()
                if err_str:
                    with self._state_lock:
                        # If response_format caused a 400 on a provider/model, fall back cleanly on next retry
                        if "response_format" in err_str or "json_object" in err_str:
                            self.use_response_format = False
                        if send_images and any(
                            tok in err_str for tok in ("image", "vision", "multimodal", "content type")
                        ):
                            self.supports_vision = False
                        if sent_reasoning and "reasoning" in err_str:
                            self._send_reasoning = False
                if attempt + 1 < retries:
                    time.sleep(_retry_delay_s(attempt, exc))

        raise RuntimeError(
            f"Offline evaluator ({self.provider}/{self.model}) failed after {retries} attempts: {last_err}"
        ) from last_err
