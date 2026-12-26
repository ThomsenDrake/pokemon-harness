from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from harness.llm import (
    LLMCallError,
    LLMCancelledError,
    LLMClient,
    LLMProviderConfig,
    LLMResponse,
    LLMResponseParseError,
    OpenAIChatProvider,
    RetryPolicy,
    budget_usd_for_model,
    estimate_cost_usd,
    extract_reasoning,
    extract_text,
    completion_hit_cap,
    gym_completion_kwargs,
    gym_system_message,
    max_completion_tokens_from_env,
)


class FakeProvider:
    name = "fake"
    default_model = "fake-model"

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"model": model, "messages": messages, "kwargs": kwargs})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class StatusError(RuntimeError):
    def __init__(self, status_code: int, message: str = "provider error") -> None:
        super().__init__(message)
        self.status_code = status_code


def _response(content: str = "UP") -> Any:
    msg = SimpleNamespace(content=content, model_extra={})
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=1, total_tokens=11)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def _retry_policy() -> RetryPolicy:
    return RetryPolicy(max_retries=2, initial_delay_s=1, max_delay_s=5, jitter_s=0)


def test_llm_client_retries_rate_limit_then_returns_response() -> None:
    provider = FakeProvider([StatusError(429), _response("DOWN")])
    sleeps: list[float] = []
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=sleeps.append)

    response = client.chat([{"role": "user", "content": "next?"}])

    assert response.provider == "fake"
    assert response.model == "fake-model"
    assert response.content == "DOWN"
    assert response.attempts == 2
    assert response.usage == {
        "prompt_tokens": 10,
        "completion_tokens": 1,
        "total_tokens": 11,
        "cached_tokens": None,
    }
    assert sleeps == [1]
    assert len(provider.calls) == 2


def test_llm_client_raises_payload_after_retry_exhaustion() -> None:
    provider = FakeProvider([StatusError(429), StatusError(429), StatusError(429)])
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=lambda _: None)

    with pytest.raises(LLMCallError) as raised:
        client.chat([{"role": "user", "content": "next?"}], model="chosen-model")

    err = raised.value
    assert err.provider == "fake"
    assert err.model == "chosen-model"
    assert err.attempts == 2
    assert err.retryable is True
    assert err.status_code == 429
    assert err.to_payload()["status_code"] == 429


def test_llm_client_does_not_retry_non_retryable_error() -> None:
    provider = FakeProvider([StatusError(400)])
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=lambda _: None)

    with pytest.raises(LLMCallError) as raised:
        client.chat([{"role": "user", "content": "next?"}])

    assert raised.value.attempts == 1
    assert raised.value.retryable is False
    assert len(provider.calls) == 1


def test_openai_provider_uses_env_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("harness.llm.openai.OpenAI", FakeOpenAI)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("POKEMON_LLM_TIMEOUT_S", "12.5")

    OpenAIChatProvider.from_env(
        LLMProviderConfig(
            name="openrouter",
            base_url="https://example.test/api",
            api_key_env="OPENROUTER_API_KEY",
            default_model="test-model",
        )
    )

    assert captured["api_key"] == "test-key"
    assert captured["base_url"] == "https://example.test/api"
    assert captured["timeout"] == 12.5
    assert captured["max_retries"] == 0


def _list_content_response() -> Any:
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "Need to press A on the title screen."}]},
        {"type": "text", "text": "press A"},
    ]
    msg = SimpleNamespace(content=content, model_extra={})
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=8, total_tokens=18)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)


def test_extract_text_joins_mistral_list_chunks() -> None:
    response = _list_content_response()
    assert extract_text(response) == "press A"
    assert extract_reasoning(response) == "Need to press A on the title screen."


def test_llm_client_parses_list_content_instead_of_failing() -> None:
    provider = FakeProvider([_list_content_response()])
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=lambda _: None)
    response = client.chat([{"role": "user", "content": "next?"}])
    assert response.content == "press A"
    assert response.reasoning == "Need to press A on the title screen."


def test_parse_error_is_not_reported_as_provider_failure() -> None:
    broken = SimpleNamespace(choices=[])
    provider = FakeProvider([broken])
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=lambda _: None)
    with pytest.raises(LLMResponseParseError) as raised:
        client.chat([{"role": "user", "content": "next?"}], model="chosen-model")
    assert raised.value.model == "chosen-model"
    assert not isinstance(raised.value, LLMCallError)
    assert len(provider.calls) == 1


class RetryAfterError(RuntimeError):
    def __init__(self, retry_after: str) -> None:
        super().__init__("rate limited")
        self.status_code = 429
        self.response = SimpleNamespace(headers={"Retry-After": retry_after}, status_code=429)


def test_llm_client_honors_retry_after_header() -> None:
    provider = FakeProvider([RetryAfterError("7"), _response("DOWN")])
    sleeps: list[float] = []
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=sleeps.append)
    response = client.chat([{"role": "user", "content": "next?"}])
    assert response.content == "DOWN"
    assert sleeps == [7.0]


def test_llm_client_backs_off_across_rate_limited_turns() -> None:
    provider = FakeProvider([
        RetryAfterError("5"),
        RetryAfterError("5"),
        _response("UP"),
    ])
    sleeps: list[float] = []
    clock = {"now": 0.0}

    def monotonic() -> float:
        return clock["now"]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["now"] += seconds

    client = LLMClient(
        provider,
        retry_policy=_retry_policy(),
        sleep_fn=sleep,
        monotonic_fn=monotonic,
    )
    with pytest.raises(LLMCallError):
        client.chat([{"role": "user", "content": "turn-1"}])
    assert len(provider.calls) == 2
    response = client.chat([{"role": "user", "content": "turn-2"}])
    assert response.content == "UP"
    assert sleeps[0] == 5.0
    assert sleeps[-1] == 5.0
    assert len(provider.calls) == 3


def test_completion_cap_defaults_to_1024_and_honors_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POKEMON_MAX_COMPLETION_TOKENS", raising=False)
    monkeypatch.delenv("POKEMON_LLM_MAX_TOKENS", raising=False)
    assert max_completion_tokens_from_env() == 1024
    assert gym_completion_kwargs("mistral-5-flash")["max_tokens"] == 1024
    monkeypatch.setenv("POKEMON_LLM_MAX_TOKENS", "768")
    assert max_completion_tokens_from_env() == 768
    monkeypatch.setenv("POKEMON_MAX_COMPLETION_TOKENS", "1536")
    assert max_completion_tokens_from_env() == 1536


def test_completion_hit_cap_reads_finish_reason_and_usage() -> None:
    capped = LLMResponse(
        provider="fake",
        model="fake-model",
        content="...",
        reasoning=None,
        usage={"prompt_tokens": 10, "completion_tokens": 1024, "total_tokens": 1034},
        latency_ms=1,
        attempts=1,
        raw_response=None,
        finish_reason="length",
    )
    assert completion_hit_cap(capped, 1024) is True
    short = LLMResponse(
        provider="fake",
        model="fake-model",
        content="goto",
        reasoning=None,
        usage={"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22},
        latency_ms=1,
        attempts=1,
        raw_response=None,
        finish_reason="stop",
    )
    assert completion_hit_cap(short, 1024) is False


def test_mistral_gym_payload_uses_plain_system_and_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    message = gym_system_message("play")
    assert message == {"role": "system", "content": "play"}
    kwargs = gym_completion_kwargs("mistral-5-flash")
    assert kwargs["reasoning_effort"] == "low"
    assert "extra_body" not in kwargs
    assert "cache_control" not in str(message)


def test_openrouter_gym_payload_keeps_cache_control_and_extra_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    message = gym_system_message("play")
    assert message["content"][0]["cache_control"] == {"type": "ephemeral"}
    kwargs = gym_completion_kwargs("openai/gpt-5-nano")
    assert kwargs["extra_body"] == {"reasoning": {"effort": "low"}}
    assert "reasoning_effort" not in kwargs


def test_mistral_5_flash_cost_uses_published_rates() -> None:
    # $0.21 / M input, $0.60 / M output.
    assert estimate_cost_usd("mistral-5-flash", 1_000_000, 1_000_000) == pytest.approx(0.81)


def test_unknown_model_disables_usd_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POKEMON_BUDGET_USD", raising=False)
    assert estimate_cost_usd("totally-unknown-model", 1000, 1000) == 0.0
    assert budget_usd_for_model("totally-unknown-model") == float("inf")


def test_explicit_budget_rejects_unpriced_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_BUDGET_USD", "0.50")
    with pytest.raises(ValueError, match="unpriced model"):
        budget_usd_for_model("totally-unknown-model")


def test_llm_client_cancels_rate_limit_wait_before_next_request() -> None:
    provider = FakeProvider([
        RetryAfterError("5"),
        RetryAfterError("5"),
        _response("UP"),
    ])
    clock = {"now": 0.0}
    stop = {"armed": False, "stop": False}

    def monotonic() -> float:
        return clock["now"]

    def sleep(seconds: float) -> None:
        clock["now"] += seconds
        if stop["armed"]:
            stop["stop"] = True

    client = LLMClient(
        provider,
        retry_policy=_retry_policy(),
        sleep_fn=sleep,
        monotonic_fn=monotonic,
        cancel_fn=lambda: stop["stop"],
    )
    with pytest.raises(LLMCallError):
        client.chat([{"role": "user", "content": "turn-1"}])
    calls_after_first = len(provider.calls)
    stop["armed"] = True
    with pytest.raises(LLMCancelledError):
        client.chat([{"role": "user", "content": "turn-2"}])
    assert len(provider.calls) == calls_after_first


def test_mistral_default_budget_covers_multi_day_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    monkeypatch.delenv("POKEMON_BUDGET_USD", raising=False)
    assert budget_usd_for_model("mistral-5-flash") == 100.0


def test_llm_client_drops_empty_assistant_messages_before_send() -> None:
    provider = FakeProvider([_response("goto(3,7)")])
    client = LLMClient(provider, retry_policy=_retry_policy(), sleep_fn=lambda _: None)
    original = [
        {"role": "system", "content": "play"},
        {"role": "user", "content": "observe"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Nothing happened — you must call exactly one tool."},
        {"role": "assistant", "content": None},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "goto", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "{}"},
        {"role": "tool", "tool_call_id": "orphan", "content": "{}"},
    ]

    client.chat(original)

    sent = provider.calls[0]["messages"]
    assert sent == [
        {"role": "system", "content": "play"},
        {"role": "user", "content": "observe"},
        {"role": "user", "content": "Nothing happened — you must call exactly one tool."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "goto", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "{}"},
    ]
    assert original[2]["content"] == ""
    assert len(provider.calls) == 1
