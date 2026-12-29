"""Reusable LLM client helpers for harness authors.

The client is intentionally small: provider adapters do the API-specific call,
while LLMClient owns retry/backoff and common response extraction.
"""
from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING, Any, Callable, Protocol

import openai

if TYPE_CHECKING:
    from harness.config import HarnessConfig


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 4
    initial_delay_s: float = 5.0
    max_delay_s: float = 60.0
    backoff_factor: float = 2.0
    jitter_s: float = 0.25


@dataclass(frozen=True)
class LLMProviderConfig:
    name: str
    base_url: str | None
    api_key_env: str
    default_model: str


# Approximate cost per 1M tokens (input, output) for common OpenRouter models.
# Used for spend tracking — not billing-accurate, just a safety guard.
# Prices checked against the OpenRouter models API on 2026-06-12.
_COST_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-5-nano":             (0.05, 0.40),
    "openai/gpt-5-mini":             (0.25, 2.00),
    "openai/gpt-4.1-nano":           (0.10, 0.40),
    "openai/gpt-4o-mini":            (0.15, 0.60),
    "qwen/qwen3.5-flash-02-23":      (0.065, 0.26),
    "qwen/qwen3.6-flash":            (0.188, 1.12),
    "google/gemini-2.5-flash-lite":  (0.10, 0.40),
    "google/gemini-2.5-flash":       (0.30, 2.50),
    "google/gemini-3.1-flash-lite":  (0.25, 1.50),
    "mistralai/mistral-small-3.2-24b-instruct": (0.075, 0.20),
    "anthropic/claude-haiku-4.5":    (1.00, 5.00),
    # Official Mistral 5 Flash API prices, checked 2026-12-23:
    # https://docs.mistral.ai/models/mistral-5-flash
    # $0.21 / M input, $0.60 / M output. Cached input is $0.025 / M; estimates
    # use the uncached input rate.
    "mistral-5-flash":               (0.21, 0.60),
    "mistral-5-0-flash":             (0.21, 0.60),
}


def published_cost_per_1m(model: str) -> tuple[float, float] | None:
    return _COST_PER_1M.get(model)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = published_cost_per_1m(model)
    if rates is None:
        # Unknown models have no guessed fallback. Callers disable the USD budget.
        return 0.0
    input_per_1m, output_per_1m = rates
    return (prompt_tokens * input_per_1m + completion_tokens * output_per_1m) / 1_000_000


PROVIDER_PRESETS: dict[str, LLMProviderConfig] = {
    "openrouter": LLMProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_model="qwen/qwen3.6-flash",
    ),
    "openai": LLMProviderConfig(
        name="openai",
        base_url=None,
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4.1-mini",
    ),
    # Gemini exposes an OpenAI-compatible endpoint. If that drifts, callers can
    # pass their own LLMProviderConfig without changing LLMClient.
    "gemini": LLMProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key_env="GEMINI_API_KEY",
        default_model="gemini-2.5-flash",
    ),
    "mistral": LLMProviderConfig(
        name="mistral",
        base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
        default_model="mistral-5-flash",
    ),
}


class LLMProvider(Protocol):
    name: str
    default_model: str

    def complete(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Return the provider SDK's raw chat completion response."""
        ...


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str
    reasoning: str | None
    usage: dict[str, int | None]
    latency_ms: int
    attempts: int
    raw_response: Any
    cost_usd: float = 0.0
    finish_reason: str | None = None


class LLMCancelledError(RuntimeError):
    """Raised when a caller aborts an in-flight wait, retry, or completion."""


class LLMResponseParseError(RuntimeError):
    """Raised when a billed completion cannot be parsed into text/reasoning."""

    def __init__(self, message: str, *, provider: str, model: str, raw: str | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.raw = raw

    def to_payload(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "message": str(self),
            "raw": self.raw,
            "kind": "parse",
        }


class LLMCallError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        attempts: int,
        retryable: bool,
        status_code: int | None = None,
        raw: str | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.attempts = attempts
        self.retryable = retryable
        self.status_code = status_code
        self.raw = raw

    def to_payload(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "attempts": self.attempts,
            "retryable": self.retryable,
            "status_code": self.status_code,
            "message": str(self),
            "raw": self.raw,
        }


class OpenAIChatProvider:
    """Provider adapter for OpenAI-compatible chat completions APIs."""

    def __init__(
        self,
        *,
        name: str,
        default_model: str,
        api_key: str,
        base_url: str | None = None,
        timeout_s: float | None = None,
        client: Any | None = None,
    ) -> None:
        self.name = name
        self.default_model = default_model
        if client is not None:
            self._client = client
        else:
            # LLMClient owns retries, Retry-After, and cross-turn 429 backoff.
            kwargs: dict[str, Any] = {"api_key": api_key, "max_retries": 0}
            if base_url:
                kwargs["base_url"] = base_url
            if timeout_s is not None:
                kwargs["timeout"] = timeout_s
            self._client = openai.OpenAI(**kwargs)

    @classmethod
    def from_env(
        cls,
        config: LLMProviderConfig,
        *,
        timeout_s: float | None = None,
    ) -> OpenAIChatProvider:
        resolved_timeout = (
            float(timeout_s)
            if timeout_s is not None
            else float(os.environ.get("POKEMON_LLM_TIMEOUT_S", "60"))
        )
        api_key = os.environ.get(config.api_key_env) or ""
        if not api_key and config.api_key_env == "MISTRAL_API_KEY":
            api_key = os.environ.get("MISTRAL_AI_API_KEY") or ""
        if not api_key:
            raise KeyError(config.api_key_env)
        return cls(
            name=config.name,
            default_model=config.default_model,
            api_key=api_key,
            base_url=config.base_url,
            timeout_s=resolved_timeout,
        )

    def complete(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        create: Any = self._client.chat.completions.create
        return create(model=model, messages=messages, **kwargs)


def llm_provider_name_from_env() -> str:
    return os.environ.get("POKEMON_LLM_PROVIDER", "openrouter").strip().lower()


def provider_from_env(
    name: str | None = None,
    *,
    config: HarnessConfig | None = None,
) -> OpenAIChatProvider:
    if name is not None:
        preset_name = name
    elif config is not None:
        preset_name = config.resolved_provider()
    else:
        preset_name = llm_provider_name_from_env()
    try:
        provider_config = PROVIDER_PRESETS[preset_name]
    except KeyError as exc:
        known = ", ".join(sorted(PROVIDER_PRESETS))
        raise ValueError(f"Unknown provider preset {preset_name!r}. Known presets: {known}") from exc
    timeout_s = config.llm_timeout_s if config is not None else None
    return OpenAIChatProvider.from_env(provider_config, timeout_s=timeout_s)


DEFAULT_MAX_COMPLETION_TOKENS = 1024


def max_completion_tokens_from_env(config: HarnessConfig | None = None) -> int:
    """Per-call completion cap. New name first, then the older env alias."""
    if config is not None:
        return config.resolved_max_tokens()
    raw = (
        os.environ.get("POKEMON_MAX_COMPLETION_TOKENS")
        or os.environ.get("POKEMON_LLM_MAX_TOKENS")
        or str(DEFAULT_MAX_COMPLETION_TOKENS)
    )
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_MAX_COMPLETION_TOKENS
    return value if value > 0 else DEFAULT_MAX_COMPLETION_TOKENS


def chat_completion_caps_from_env(config: HarnessConfig | None = None) -> dict[str, Any]:
    """Sane per-call caps for long-running agents (override via env)."""
    return {"max_tokens": max_completion_tokens_from_env(config)}


def completion_hit_cap(response: LLMResponse, max_tokens: int | None = None) -> bool:
    """True when the provider stopped because the completion cap was reached."""
    cap = max_tokens if isinstance(max_tokens, int) and max_tokens > 0 else max_completion_tokens_from_env()
    reason = (response.finish_reason or "").strip().lower()
    if reason in {"length", "max_tokens"}:
        return True
    tokens = response.usage.get("completion_tokens") if isinstance(response.usage, dict) else None
    return isinstance(tokens, int) and tokens >= cap


def resolve_agent_model(
    explicit: str | None = None,
    *,
    config: HarnessConfig | None = None,
) -> str:
    chosen = (explicit or "").strip()
    if chosen:
        return chosen
    if config is not None:
        return config.resolved_model()
    env_chosen = (os.environ.get("POKEMON_AGENT_MODEL") or "").strip()
    if env_chosen:
        return env_chosen
    provider = llm_provider_name_from_env()
    preset = PROVIDER_PRESETS.get(provider)
    if preset is not None and provider != "openrouter":
        return preset.default_model
    return "openai/gpt-5-nano"


def mistral_accepts_reasoning_effort(model: str) -> bool:
    return model in {"mistral-5-flash", "mistral-5-0-flash", "mistral-5-nano", "mistral-5-0-nano"}


def gym_completion_kwargs(
    model: str,
    *,
    config: HarnessConfig | None = None,
) -> dict[str, Any]:
    """Provider-safe kwargs for one gym-agent completion."""
    kwargs = chat_completion_caps_from_env(config)
    provider = config.resolved_provider() if config is not None else llm_provider_name_from_env()
    effort = (config.reasoning_effort or "low") if config is not None else "low"
    if config is not None and config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if provider == "mistral":
        if mistral_accepts_reasoning_effort(model):
            kwargs["reasoning_effort"] = effort
        return kwargs
    kwargs["extra_body"] = {"reasoning": {"effort": effort}}
    return kwargs


def gym_system_message(
    text: str,
    *,
    config: HarnessConfig | None = None,
) -> dict[str, Any]:
    provider = config.resolved_provider() if config is not None else llm_provider_name_from_env()
    if provider == "mistral":
        return {"role": "system", "content": text}
    return {"role": "system", "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]}


def gym_history_assistant_message(
    text: str,
    *,
    config: HarnessConfig | None = None,
) -> dict[str, Any]:
    provider = config.resolved_provider() if config is not None else llm_provider_name_from_env()
    if provider == "mistral":
        return {"role": "assistant", "content": text}
    return {
        "role": "assistant",
        "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}],
    }


def assistant_content_present(content: Any) -> bool:
    """True when assistant content is non-empty enough for providers such as Mistral."""
    if content is None:
        return False
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(_assistant_content_chunk_present(chunk) for chunk in content)
    if isinstance(content, dict):
        return _assistant_content_chunk_present(content)
    text = getattr(content, "text", None)
    if isinstance(text, str) and text.strip():
        return True
    thinking = getattr(content, "thinking", None)
    if thinking:
        return assistant_content_present(thinking)
    dump = getattr(content, "model_dump", None)
    if callable(dump):
        return assistant_content_present(dump())
    return bool(str(content).strip())


def _assistant_content_chunk_present(chunk: Any) -> bool:
    if chunk is None:
        return False
    if isinstance(chunk, str):
        return bool(chunk.strip())
    if isinstance(chunk, dict):
        kind = chunk.get("type")
        if kind == "thinking":
            return assistant_content_present(chunk.get("thinking"))
        if "text" in chunk or kind in {None, "text"}:
            return assistant_content_present(chunk.get("text"))
        return bool(chunk)
    return assistant_content_present(chunk)


def _tool_call_id(tool_call: Any) -> str | None:
    if isinstance(tool_call, dict):
        value = tool_call.get("id")
    else:
        value = getattr(tool_call, "id", None)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def assistant_tool_calls(message: dict[str, Any]) -> list[Any]:
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        return tool_calls
    return []


def assistant_message_is_sendable(message: dict[str, Any]) -> bool:
    return bool(assistant_tool_calls(message)) or assistant_content_present(message.get("content"))


def sanitize_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop assistant turns with neither content nor tool_calls, and orphan tool results.

    Mistral rejects those assistant payloads with HTTP 400. Dropping them must not
    leave a tool result whose assistant tool_call is gone.
    """
    cleaned: list[dict[str, Any]] = []
    pending_tool_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            pending_tool_ids = set()
            if not assistant_message_is_sendable(message):
                continue
            cleaned.append(message)
            pending_tool_ids = {
                tool_id
                for tool_id in (_tool_call_id(tool_call) for tool_call in assistant_tool_calls(message))
                if tool_id
            }
            continue
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            if tool_call_id is None or str(tool_call_id) not in pending_tool_ids:
                continue
            pending_tool_ids.discard(str(tool_call_id))
            cleaned.append(message)
            continue
        pending_tool_ids = set()
        cleaned.append(message)
    return cleaned


def _explicit_budget_usd() -> float | None:
    raw = os.environ.get("POKEMON_BUDGET_USD")
    if raw is None or not raw.strip():
        return None
    return float(raw)


_UNSET_BUDGET: Any = object()


def budget_usd_for_models(
    *models: str,
    explicit_budget: Any = _UNSET_BUDGET,
    provider: str | None = None,
) -> float:
    """USD ceiling for a run. Unknown prices disable the ceiling instead of guessing.

    An explicit POKEMON_BUDGET_USD cannot be enforced for an unpriced model, so
    that combination fails closed instead of silently running uncapped.
    """
    names = tuple(model for model in models if model)
    if not names:
        names = ("",)
    explicit: float | None = (
        _explicit_budget_usd() if explicit_budget is _UNSET_BUDGET else explicit_budget
    )
    unpriced = [model for model in names if published_cost_per_1m(model) is None]
    if unpriced:
        if explicit is not None:
            listed = ", ".join(unpriced)
            raise ValueError(
                f"Cannot enforce POKEMON_BUDGET_USD={explicit} for unpriced model(s): {listed}"
            )
        return float("inf")
    if explicit is not None:
        return explicit
    resolved_provider = provider if provider is not None else llm_provider_name_from_env()
    if resolved_provider == "mistral":
        return 100.0
    return 2.0


def budget_usd_for_model(model: str) -> float:
    """USD ceiling for a run. Unknown prices disable the ceiling instead of guessing."""
    return budget_usd_for_models(model)


def gym_agent_llm_turn_budget(config: HarnessConfig | None = None) -> dict[str, Any]:
    """Document what the bundled gym agent sends on a typical overworld turn."""
    provider = config.resolved_provider() if config is not None else llm_provider_name_from_env()
    effort = (config.reasoning_effort or "low") if config is not None else "low"
    return {
        "history_turns_cap": config.history_turns if config is not None else 10,
        "images_per_turn": 1,
        "tools_in_request": True,
        "tool_choice": "auto",
        "max_tool_calls_per_turn": 6,
        "max_tokens": max_completion_tokens_from_env(config),
        "reasoning": (
            {"reasoning_effort": effort}
            if provider == "mistral"
            else {"extra_body_reasoning_effort": effort}
        ),
        "model": resolve_agent_model(config=config),
    }


class LLMClient:
    def __init__(
        self,
        provider: LLMProvider | None = None,
        *,
        config: HarnessConfig | None = None,
        retry_policy: RetryPolicy | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.perf_counter,
        cancel_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.provider: LLMProvider = (
            provider if provider is not None else provider_from_env(config=config)
        )
        self.retry_policy = retry_policy or RetryPolicy()
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._cancel_fn = cancel_fn
        self._cooldown_until = 0.0
        self._rate_limit_delay_s = retry_policy.initial_delay_s if retry_policy else RetryPolicy().initial_delay_s

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        selected_model = (
            model
            or (self.config.resolved_model() if self.config is not None else None)
            or self.provider.default_model
        )
        attempts = 0
        started_at = self._monotonic()
        self._wait_out_cooldown()
        messages = sanitize_chat_messages(messages)

        while True:
            self._raise_if_cancelled()
            attempts += 1
            try:
                raw_response = self.provider.complete(model=selected_model, messages=messages, **kwargs)
            except Exception as exc:
                retryable = is_retryable_exception(exc)
                status_code = status_code_from_exception(exc)
                retry_limit = 1 if status_code == 429 else self.retry_policy.max_retries
                delay = self._delay_for(attempts, exc)
                if status_code == 429:
                    self._arm_cooldown(delay)
                if not retryable or attempts > retry_limit:
                    raise self._call_error(exc, selected_model, attempts, retryable) from exc
                self._sleep_or_cancel(delay)
                continue

            latency_ms = int((self._monotonic() - started_at) * 1000)
            usage = usage_payload(raw_response)
            cost = estimate_cost_usd(
                selected_model,
                usage.get("prompt_tokens") or 0,
                usage.get("completion_tokens") or 0,
            )
            try:
                content = extract_text(raw_response)
                reasoning = extract_reasoning(raw_response)
                finish_reason = finish_reason_from(raw_response)
            except Exception as exc:
                raise LLMResponseParseError(
                    f"{self.provider.name} response parse failed: {exc}",
                    provider=self.provider.name,
                    model=selected_model,
                    raw=str(getattr(raw_response, "choices", None)),
                ) from exc
            self._cooldown_until = 0.0
            self._rate_limit_delay_s = self.retry_policy.initial_delay_s
            return LLMResponse(
                provider=self.provider.name,
                model=selected_model,
                content=content,
                reasoning=reasoning,
                usage=usage,
                latency_ms=latency_ms,
                attempts=attempts,
                raw_response=raw_response,
                cost_usd=cost,
                finish_reason=finish_reason,
            )

    def _raise_if_cancelled(self) -> None:
        if self._cancel_fn is not None and self._cancel_fn():
            raise LLMCancelledError("LLM call cancelled")

    def _sleep_or_cancel(self, seconds: float) -> None:
        self._raise_if_cancelled()
        if seconds <= 0:
            return
        if self._cancel_fn is None:
            self._sleep(seconds)
            return
        remaining = seconds
        while remaining > 0:
            self._raise_if_cancelled()
            step = min(0.25, remaining)
            self._sleep(step)
            remaining -= step
        self._raise_if_cancelled()

    def _wait_out_cooldown(self) -> None:
        remaining = self._cooldown_until - self._monotonic()
        if remaining > 0:
            self._sleep_or_cancel(remaining)
        else:
            self._raise_if_cancelled()

    def _arm_cooldown(self, delay_s: float) -> None:
        self._rate_limit_delay_s = min(
            max(delay_s, self.retry_policy.initial_delay_s) * self.retry_policy.backoff_factor,
            self.retry_policy.max_delay_s,
        )
        self._cooldown_until = self._monotonic() + delay_s

    def _delay_for(self, attempt: int, exc: BaseException | None = None) -> float:
        retry_after = retry_after_seconds(exc) if exc is not None else None
        if retry_after is not None:
            return retry_after
        policy = self.retry_policy
        if exc is not None and status_code_from_exception(exc) == 429:
            delay = min(self._rate_limit_delay_s, policy.max_delay_s)
        else:
            delay = policy.initial_delay_s * (policy.backoff_factor ** max(attempt - 1, 0))
            delay = min(delay, policy.max_delay_s)
        if policy.jitter_s > 0:
            delay += random.uniform(0, policy.jitter_s)
        return delay

    def _call_error(self, exc: BaseException, model: str, attempts: int, retryable: bool) -> LLMCallError:
        status_code = status_code_from_exception(exc)
        raw = raw_error_from_exception(exc)
        message = f"{self.provider.name} LLM call failed after {attempts} attempt(s)"
        if status_code is not None:
            message += f" with HTTP {status_code}"
        message += f": {exc}"
        return LLMCallError(
            message,
            provider=self.provider.name,
            model=model,
            attempts=attempts,
            retryable=retryable,
            status_code=status_code,
            raw=raw,
        )


def extract_reasoning(response: Any) -> str | None:
    msg = response.choices[0].message
    reasoning = getattr(msg, "reasoning", None)
    if not reasoning and hasattr(msg, "model_extra") and msg.model_extra:
        reasoning = msg.model_extra.get("reasoning")
    if reasoning:
        text = _coerce_text(reasoning)
        return text or None
    thinking = _thinking_from_content(getattr(msg, "content", None))
    if thinking:
        return thinking
    content = getattr(msg, "content", None)
    if isinstance(content, str):
        match = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
        if match:
            return match.group(1).strip()
    return None


def finish_reason_from(response: Any) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    reason = getattr(choices[0], "finish_reason", None)
    if reason is None:
        return None
    text = str(reason).strip()
    return text or None


def extract_text(response: Any) -> str:
    return _text_from_content(getattr(response.choices[0].message, "content", None))


def _chunk_type(chunk: Any) -> str | None:
    if isinstance(chunk, dict):
        value = chunk.get("type")
        return str(value) if value is not None else None
    value = getattr(chunk, "type", None)
    return str(value) if value is not None else None


def _chunk_field(chunk: Any, name: str) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(name)
    return getattr(chunk, name, None)


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_coerce_text(_chunk_field(item, "text") if not isinstance(item, str) else item) for item in value]
        return "".join(part for part in parts if part).strip()
    text = getattr(value, "text", None)
    if isinstance(text, str):
        return text.strip()
    return str(value).strip()


def _text_from_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for chunk in content:
            if isinstance(chunk, str):
                parts.append(chunk)
                continue
            kind = _chunk_type(chunk)
            if kind in {None, "text"}:
                text = _chunk_field(chunk, "text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts).strip()
    return _coerce_text(content)


def _thinking_from_content(content: Any) -> str | None:
    if not isinstance(content, list):
        return None
    parts: list[str] = []
    for chunk in content:
        if _chunk_type(chunk) != "thinking":
            continue
        thinking = _chunk_field(chunk, "thinking")
        text = _coerce_text(thinking)
        if text:
            parts.append(text)
    joined = "\n".join(parts).strip()
    return joined or None


def strip_think_tags(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def usage_payload(response: Any) -> dict[str, int | None]:
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None),
    }


def is_retryable_exception(exc: BaseException) -> bool:
    status_code = status_code_from_exception(exc)
    if status_code == 429 or (status_code is not None and 500 <= status_code <= 599):
        return True
    name = exc.__class__.__name__.lower()
    return "timeout" in name or "connection" in name


def status_code_from_exception(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    if isinstance(response_status, int):
        return response_status
    match = re.search(r"\b(?:error code|status code):\s*(\d{3})\b", str(exc), re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def retry_after_seconds(exc: BaseException | None) -> float | None:
    if exc is None:
        return None
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if not headers:
        return None
    raw = None
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except Exception:
        raw = None
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(float(text), 0.0)
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    delay = when.timestamp() - time.time()
    return max(delay, 0.0)


def raw_error_from_exception(exc: BaseException) -> str | None:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            data = response.json()
            raw = data.get("error", {}).get("metadata", {}).get("raw")
            if raw:
                return str(raw)
        except Exception:
            pass
        text = getattr(response, "text", None)
        if text:
            return str(text)
    return None
