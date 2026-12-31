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
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    Timeout as OpenAITimeout,
    UnprocessableEntityError,
)

from p_accept import progress
from p_accept.evaluators.base import (
    BaseOfflineEvaluator, CheckpointStore, EvalResponse, ResponseSchemaError, extract_json_object,
)

REASONING_MIN_OUTPUT_TOKENS = 4096
MAX_RETRY_OUTPUT_TOKENS = 16384
RAW_REPLY_DUMP_THRESHOLD_CHARS = 12000


class ShimQuiesceError(BaseException):
    """Unconfirmed shim cancellation abort.

    Inherits from BaseException so neither retry loops (`openai_compat.complete_json`)
    nor retrieval fallbacks (`presets.search_preset_peers`) swallow it into blind retries
    or silent lexical degradation.
    """


def _is_loopback_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _build_client_timeout(
    *,
    provider: str,
    resolved_base: str | None,
    timeout: float,
    env_timeout: str,
) -> float | OpenAITimeout:
    """Resolve client HTTP timeout: decoupled read=None for shim/loopback, validated overrides otherwise."""
    if env_timeout:
        low = env_timeout.lower()
        if low in ("none", "0", "0.0"):
            return OpenAITimeout(connect=30.0, write=120.0, pool=60.0, read=None)
        try:
            parsed = float(env_timeout)
        except ValueError as exc:
            raise ValueError(
                f"Invalid P_ACCEPT_OPENAI_TIMEOUT={env_timeout!r}: expected positive finite seconds, '0', or 'none'."
            ) from exc
        if not math.isfinite(parsed) or parsed < 0:
            raise ValueError(
                f"Invalid P_ACCEPT_OPENAI_TIMEOUT={env_timeout!r}: must be finite and >= 0 (use '0' or 'none' for unbounded read)."
            )
        if parsed == 0:
            return OpenAITimeout(connect=30.0, write=120.0, pool=60.0, read=None)
        return OpenAITimeout(
            connect=min(30.0, parsed),
            write=min(120.0, parsed),
            pool=min(60.0, parsed),
            read=parsed,
        )

    eff_base = resolved_base or os.environ.get("OPENAI_BASE_URL")
    if provider == "shim" or _is_loopback_url(eff_base):
        return OpenAITimeout(connect=30.0, write=120.0, pool=60.0, read=None)

    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError(f"Invalid timeout={timeout!r}: must be finite and >= 0.")
    if timeout == 0:
        return OpenAITimeout(connect=30.0, write=120.0, pool=60.0, read=None)
    return timeout


def _control_origin(base_url: str) -> str:
    s = base_url.rstrip("/")
    if s.endswith("/v1"):
        return s[:-3]
    return s


def _release_shim_attempt(
    base_url: str,
    api_key: str,
    attempt_user: str,
    *,
    timeout_s: float = 30.0,
) -> tuple[bool, bool, str]:
    """Send terminal cancellation to llm-shim over a fresh control connection."""
    url = f"{_control_origin(base_url)}/v1/attempts/release"
    payload = json.dumps({"user": attempt_user, "terminal": True}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Connection": "close",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body_bytes = resp.read()
            status = getattr(resp, "status", 200)
        body = json.loads(body_bytes.decode("utf-8", errors="replace"))
        quiesced = body.get("quiesced") is True
        return status == 200, quiesced, f"http={status} quiesced={quiesced}"
    except Exception as exc:
        return False, False, f"{type(exc).__name__}: {exc}"


def _is_unsupported_param_error(exc: Exception) -> bool:
    """Return True only for client-side 400/422 errors indicating an unsupported parameter or modality."""
    if isinstance(exc, (BadRequestError, UnprocessableEntityError)):
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
    return status in (400, 422)


def resolve_shim_cache_identity(provider: str, *, fallback_endpoint: str = "") -> str:
    """Resolve canonical cache identity so supervised `LLM_SHIM_CACHE_IDENTITY` is never erased by overrides."""
    supervised = (os.environ.get("LLM_SHIM_CACHE_IDENTITY") or "").strip() if provider == "shim" else ""
    override = (os.environ.get("P_ACCEPT_CACHE_ENDPOINT") or "").strip()
    if supervised and override:
        return f"{supervised}|override={override}"
    if supervised:
        return supervised
    if override:
        return override
    return fallback_endpoint.strip()


def _save_raw_reply_diagnostic(
    dump_dir: Path,
    *,
    model: str,
    reason: str,
    raw_text: str,
    attempt_user: str | None,
) -> None:
    """Atomically write oversized or unparseable raw replies (0700 dir, 0600 file) without triggering retries."""
    tmp_path: str | None = None
    try:
        dump_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(dump_dir, 0o700)
        fname = f"raw_{int(time.time())}_{uuid.uuid4().hex[:8]}.json"
        target = dump_dir / fname
        payload = {
            "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model": model,
            "reason": reason,
            "attempt_user": attempt_user,
            "raw_chars": len(raw_text),
            "raw_text": raw_text,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        fd, tmp_path = tempfile.mkstemp(dir=str(dump_dir), prefix=f".{fname}.", suffix=".tmp")
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
        except Exception:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
        os.replace(tmp_path, target)
        tmp_path = None
    except OSError as exc:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        print(
            f"[p-accept] warning: failed to save raw reply diagnostic in {dump_dir}: {exc}",
            file=sys.stderr,
        )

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


def _http_diagnostic(exc: APIStatusError) -> tuple[str, set[str]]:
    """Report identifiers only. Free-form provider messages can echo the request."""
    body = exc.body if isinstance(exc.body, dict) else {}
    reason = f"HTTP {exc.status_code}"
    tags = set()
    for name in ("code", "type"):
        value = body.get(name)
        if isinstance(value, str) and re.fullmatch(r"[\w.-]{1,64}", value, re.ASCII):
            tags.add(value)
            reason += f" {name}={value}"
    request_id = getattr(exc, "request_id", None)
    if request_id and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", request_id):
        reason += f" (request ID {request_id})"
    return reason, tags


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
        supervised_shim_url = (os.environ.get("LLM_SHIM_URL") or "").strip()
        if supervised_shim_url or provider == "shim":
            if (os.environ.get("LLM_SHIM_LIVE_WEB_SEARCH") or "").strip().lower() in ("1", "true", "yes"):
                raise ValueError(
                    "Refusing llm-shim with live web search enabled (LLM_SHIM_LIVE_WEB_SEARCH=1): "
                    "violates strict offline isolation!"
                )
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.use_response_format = use_response_format
        self._state_lock = threading.Lock()
        self._send_reasoning = True
        env_mt_floor = os.environ.get("P_ACCEPT_OPENAI_MAX_TOKENS_FLOOR", "").strip()
        if env_mt_floor:
            mt_val = int(env_mt_floor)
            if mt_val < 0:
                raise ValueError(f"P_ACCEPT_OPENAI_MAX_TOKENS_FLOOR must be >= 0 (got {mt_val}).")
            self._max_tokens_floor = mt_val
        else:
            self._max_tokens_floor = 0
        raw_dir = (os.environ.get("P_ACCEPT_RAW_REPLY_DIR") or "").strip()
        self._raw_reply_dir: Path | None = Path(raw_dir) if raw_dir else None

        cfg = PROVIDER_DEFAULTS.get(provider, {})
        if supervised_shim_url and provider != "shim":
            eff_target = (base_url or cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "").strip()
            if base_url is None or _control_origin(eff_target) == _control_origin(supervised_shim_url):
                raise ValueError(
                    f"Refusing provider '{provider}' inside a supervised `llm-shim run` environment; "
                    f"use 'shim:{model}' so cache identity and attempt cancellation fencing remain enforced."
                )
        resolved_base = base_url or cfg.get("base_url")
        # The OpenAI client falls back to api.openai.com, so an unknown prefix needs an explicit endpoint.
        if not resolved_base and not os.environ.get("OPENAI_BASE_URL"):
            raise ValueError(
                f"Unknown evaluator provider '{provider}'. Use a supported prefix "
                f"(codex, claude, host, {', '.join(PROVIDER_DEFAULTS)}), or set OPENAI_BASE_URL "
                "(or pass base_url) to an OpenAI-compatible endpoint for a custom provider."
            )
        env_timeout = os.environ.get("P_ACCEPT_OPENAI_TIMEOUT", "").strip()
        self.timeout = _build_client_timeout(
            provider=provider,
            resolved_base=resolved_base,
            timeout=timeout,
            env_timeout=env_timeout,
        )
        resolved_key = _resolve_api_key(provider, api_key)
        self._api_key = resolved_key

        default_headers: dict[str, str] = {}
        if provider == "openrouter":
            default_headers["X-Title"] = "P-Accept Offline Evaluator"

        # Disable SDK-level retries so complete_json is the single owner of retry attempts.
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=self.timeout,
            max_retries=0,
            default_headers=default_headers or None,
        )
        # Keep default-provider checkpoints usable while separating custom deployments of the same model.
        url = self._client.base_url
        # raw_path supplies the implicit root slash without decoding escaped paths or changing the query.
        endpoint = str(url.copy_with(raw_path=url.raw_path))
        canonical_ep = resolve_shim_cache_identity(provider)
        options: list[str] = []
        if canonical_ep:
            options.append(CheckpointStore.make_key("endpoint", canonical_ep))
        elif endpoint.removesuffix("/") != cfg.get("base_url", "").removesuffix("/"):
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
        validate: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        stage: str | None = None,
    ) -> EvalResponse:
        if retries < 1:
            raise ValueError("retries must be positive")
        valid_imgs = [Path(p) for p in (image_paths or []) if Path(p).exists()]
        is_reasoning = _is_reasoning_model(self.model) or self.reasoning_effort is not None
        effective_max_tokens = (
            max(max_tokens, REASONING_MIN_OUTPUT_TOKENS) if is_reasoning else max_tokens
        )
        needs_json_reminder = False
        for attempt in range(retries):
            t0 = time.perf_counter()
            finish_reason: str | None = None
            http_completed = False
            attempt_user: str | None = f"p-accept-{uuid.uuid4().hex[:16]}" if self.provider == "shim" else None
            with self._state_lock:
                use_response_format = self.use_response_format
                supports_vision = self.supports_vision
                send_reasoning = self._send_reasoning
            send_images = bool(valid_imgs and supports_vision)
            reason = "Invalid completion response"
            try:
                request_user_prompt = user_prompt
                if needs_json_reminder:
                    request_user_prompt += (
                        "\n\nOUTPUT FORMAT REMINDER: Return ONLY one complete valid JSON object "
                        "using the exact schema requested in the system instructions. "
                        "Do not return Markdown headings, code fences, or prose outside JSON. "
                        "Keep field values concise so the full object fits the output budget."
                    )
                    if stage == "stage_c1":
                        request_user_prompt += " Include a charges array with unique charge_id values."
                    elif stage == "stage_c2":
                        request_user_prompt += " Include a resolutions array covering each supplied charge_id exactly once."
                if send_images:
                    user_content: str | list[dict[str, Any]] = [
                        {"type": "text", "text": request_user_prompt},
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
                    user_content = request_user_prompt

                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_content},
                    ],
                }
                if attempt_user is not None:
                    kwargs["user"] = attempt_user
                # Some reasoning models reject non-default temperature; only pass temperature if compatible
                if not _rejects_custom_temperature(self.model):
                    kwargs["temperature"] = temperature

                if use_response_format:
                    kwargs["response_format"] = {"type": "json_object"}

                eff_max_tokens = max(effective_max_tokens, self._max_tokens_floor) if self._max_tokens_floor > 0 else effective_max_tokens
                extra_body: dict[str, Any] = {}
                if self.provider == "openai":
                    # api.openai.com deprecates max_tokens and o-series models reject it. Sent via extra_body
                    # because older openai SDKs allowed by pyproject (>=1.30) have no max_completion_tokens keyword.
                    extra_body["max_completion_tokens"] = eff_max_tokens
                else:
                    kwargs["max_tokens"] = eff_max_tokens
                if self.provider == "openrouter":
                    # Explicitly disable any OpenRouter web-search plugins
                    extra_body["plugins"] = []
                    if send_reasoning:
                        if self.reasoning_effort is not None:
                            extra_body["reasoning"] = {"effort": self.reasoning_effort}
                        elif "gemini-3" in self.model.lower():
                            # Minimal reasoning avoids thinking-token truncation while staying fast & crisp
                            extra_body["reasoning"] = {"effort": "minimal"}
                        elif "gpt-5" in self.model.lower():
                            extra_body["reasoning"] = {"effort": "low"}

                if extra_body:
                    kwargs["extra_body"] = extra_body

                resp = self._client.chat.completions.create(**kwargs)
                http_completed = True
                latency = time.perf_counter() - t0
                if not resp.choices:
                    reason = "No completion choices"
                    raise ValueError(reason)
                msg = resp.choices[0].message
                finish_reason = getattr(resp.choices[0], "finish_reason", None)
                if finish_reason == "content_filter" or getattr(msg, "refusal", None):
                    raise RuntimeError("Provider declined the evaluation request")
                raw_text = msg.content or ""
                if finish_reason == "length":
                    effective_max_tokens = max(
                        effective_max_tokens, min(effective_max_tokens * 2, MAX_RETRY_OUTPUT_TOKENS),
                    )
                    reason = "Output truncated (finish_reason=length)"
                    raise ValueError(reason)
                usage = resp.usage
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)

                if self._raw_reply_dir is not None and len(raw_text) >= RAW_REPLY_DUMP_THRESHOLD_CHARS:
                    _save_raw_reply_diagnostic(
                        self._raw_reply_dir,
                        model=self.model,
                        reason="oversized_reply",
                        raw_text=raw_text,
                        attempt_user=attempt_user,
                    )

                try:
                    reason = "Invalid JSON in model output"
                    parsed = extract_json_object(raw_text)
                    if validate is not None:
                        reason = "Invalid response schema"
                        parsed = validate(parsed)
                except ValueError:
                    if self._raw_reply_dir is not None:
                        _save_raw_reply_diagnostic(
                            self._raw_reply_dir,
                            model=self.model,
                            reason=(
                                "json_parse_error"
                                if reason == "Invalid JSON in model output"
                                else "schema_validation_error"
                            ),
                            raw_text=raw_text,
                            attempt_user=attempt_user,
                        )
                    raise
                return EvalResponse(
                    model=self.model,
                    provider=self.provider,
                    raw_text=raw_text,
                    parsed=parsed,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_s=round(latency, 3),
                    offline_verified=True,
                    metadata={"vision_used": send_images},
                )
            except (AuthenticationError, PermissionDeniedError, NotFoundError) as exc:
                reason, _ = _http_diagnostic(exc)
                raise type(exc)(reason, response=exc.response, body=None) from None
            except (ValueError, APIStatusError, APIConnectionError) as exc:
                if self.provider == "shim" and attempt_user is not None and not http_completed:
                    ok, quiesced, detail = _release_shim_attempt(
                        str(self._client.base_url),
                        self._api_key,
                        attempt_user,
                    )
                    if not (ok and quiesced):
                        raise ShimQuiesceError(
                            f"Unconfirmed cancellation on shim attempt {attempt_user} "
                            f"({detail}); prior error: {exc}"
                        ) from exc
                if isinstance(exc, APIStatusError):
                    status = exc.status_code
                    reason, tags = _http_diagnostic(exc)
                    if tags & {"insufficient_quota", "billing_hard_limit_reached"}:
                        reason += " (quota exhausted)"
                        break
                    if tags & {"content_filter", "content_policy_violation", "context_length_exceeded"}:
                        break
                    if status in (400, 422):
                        message = exc.body.get("message") if isinstance(exc.body, dict) else exc.body
                        detail = str(message).lower()
                        with self._state_lock:
                            if use_response_format and ("response_format" in detail or "json_object" in detail):
                                self.use_response_format = False
                                needs_json_reminder = True
                            elif send_images and any(
                                tok in detail for tok in ("image", "vision", "multimodal", "content type")
                            ):
                                self.supports_vision = False
                            elif "reasoning" in extra_body and "reasoning" in detail:
                                self._send_reasoning = False
                            else:
                                break
                    elif status not in (408, 409, 429) and status < 500:
                        break
                elif isinstance(exc, APIConnectionError):
                    reason = "Connection error"
                else:
                    needs_json_reminder = True
                    if isinstance(exc, ResponseSchemaError):
                        reason = f"Invalid response schema: {exc.diagnostic}"
                if attempt + 1 >= retries:
                    break
                delay = _retry_delay_s(attempt, exc)
                note = f"{reason}. Retrying {attempt + 2}/{retries} in {delay}s."
                print(f"[{stage or 'model'}] {note}", file=sys.stderr, flush=True)
                if stage:
                    progress.emit_stage(stage, "running", note)
                time.sleep(delay)
            except Exception as exc:
                if self.provider == "shim" and attempt_user is not None and not http_completed:
                    ok, quiesced, detail = _release_shim_attempt(
                        str(self._client.base_url),
                        self._api_key,
                        attempt_user,
                    )
                    if not (ok and quiesced):
                        raise ShimQuiesceError(
                            f"Unconfirmed cancellation on shim attempt {attempt_user} "
                            f"({detail}); prior error: {exc}"
                        ) from exc
                raise

        raise RuntimeError(
            f"{stage or 'Evaluation'} ({self.provider}/{self.model}) failed after {attempt + 1} attempts: {reason}"
        ) from None  # SDK exception bodies can include the original request.
