from __future__ import annotations

from typing import Any

import pytest

from harness.llm import PROVIDER_PRESETS, OpenAIChatProvider, llm_provider_name_from_env, provider_from_env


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
    assert provider.name == "mistral"
    assert provider.default_model == "mistral-small-latest"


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