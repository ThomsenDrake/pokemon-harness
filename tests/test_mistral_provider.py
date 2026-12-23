from __future__ import annotations

import os
from typing import Any

import pytest

from harness.llm import (
    LLMClient,
    PROVIDER_PRESETS,
    OpenAIChatProvider,
    gym_completion_kwargs,
    gym_system_message,
    llm_provider_name_from_env,
    provider_from_env,
)


def test_mistral_preset_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    monkeypatch.setattr("harness.llm.openai.OpenAI", FakeOpenAI)
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-test-key")
    monkeypatch.delenv("POKEMON_LLM_TIMEOUT_S", raising=False)

    config = PROVIDER_PRESETS["mistral"]
    provider = OpenAIChatProvider.from_env(config)

    assert captured["api_key"] == "mistral-test-key"
    assert captured["base_url"] == "https://api.mistral.ai/v1"
    assert captured["max_retries"] == 0
    assert provider.name == "mistral"
    assert provider.default_model == "mistral-5-flash"


def test_provider_from_env_respects_pokemon_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    monkeypatch.setattr(
        "harness.llm.openai.OpenAI",
        lambda **_: type("C", (), {})(),
    )
    provider = provider_from_env()
    assert provider.name == "mistral"
    assert llm_provider_name_from_env() == "mistral"


@pytest.mark.skipif(not os.environ.get("MISTRAL_API_KEY") and not os.environ.get("MISTRAL_AI_API_KEY"), reason="no Mistral API key")
def test_live_mistral_5_flash_request(monkeypatch: pytest.MonkeyPatch) -> None:
    if not os.environ.get("MISTRAL_API_KEY") and os.environ.get("MISTRAL_AI_API_KEY"):
        monkeypatch.setenv("MISTRAL_API_KEY", os.environ["MISTRAL_AI_API_KEY"])
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    provider = provider_from_env("mistral")
    client = LLMClient(provider)
    messages = [
        gym_system_message("Reply with the single word OK."),
        {"role": "user", "content": "Say OK"},
    ]
    response = client.chat(
        messages,
        model="mistral-5-flash",
        **gym_completion_kwargs("mistral-5-flash"),
    )
    assert response.content
    assert response.usage.get("prompt_tokens")
    assert response.usage.get("completion_tokens")
    assert response.cost_usd > 0