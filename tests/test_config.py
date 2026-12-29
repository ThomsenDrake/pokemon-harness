from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import harness.examples.gym_agent as gym_agent_module
from harness.agent import PokemonAgent
from harness.bench.isolate import build_bench_config
from harness.config import (
    MANIFEST_SCHEMA_VERSION,
    HarnessConfig,
    build_run_manifest,
    file_sha256,
)
from harness.durable_memory import memory_path_for_config, memory_path_from_env
from harness.eval.replay import build_eval_config
from harness.examples.gym_agent import GymAgent, SYSTEM_PROMPT, TOOLS
from harness.llm import (
    LLMClient,
    gym_completion_kwargs,
    gym_history_assistant_message,
    gym_system_message,
)
from harness.meta import MetaHarness


def test_stream_preset_defaults_and_overrides() -> None:
    cfg = HarnessConfig.stream_preset()
    assert cfg.preset == "stream"
    assert cfg.model is None
    assert cfg.provider is None
    assert cfg.reasoning_effort is None
    assert cfg.temperature is None
    assert cfg.max_tokens is None
    assert cfg.budget_usd == 5.0
    assert cfg.rom_oracle_nav is True
    assert cfg.strategy_prompt is True
    assert cfg.guidance_mode == "walkthrough"
    assert cfg.auto_rollback is True
    assert cfg.escalation_model == "openai/gpt-5-mini"
    assert cfg.legacy_skips is True
    assert cfg.allow_human_steer is True
    assert cfg.battery_save_autoplay is True
    assert cfg.durable_memory is True
    assert cfg.memory_dir is None
    assert cfg.stop_after_badge is None
    assert cfg.history_turns == 10
    assert cfg.free_memory_turn is False
    assert cfg.factual_journal is False
    assert cfg.destructive_breaker_wipe is True

    mistral = HarnessConfig.stream_preset(provider="mistral", model="mistral-5-flash", history_turns=6)
    assert mistral.provider == "mistral"
    assert mistral.model == "mistral-5-flash"
    assert mistral.escalation_model == "mistral-5-flash"
    assert mistral.history_turns == 6


def test_eval_preset_defaults_and_overrides() -> None:
    cfg = HarnessConfig.eval_preset()
    assert cfg.preset == "eval"
    assert cfg.rom_oracle_nav is False
    assert cfg.strategy_prompt is False
    assert cfg.guidance_mode == "none"
    assert cfg.auto_rollback is False
    assert cfg.escalation_model is None
    assert cfg.legacy_skips is False
    assert cfg.allow_human_steer is False
    assert cfg.battery_save_autoplay is False
    assert cfg.durable_memory is False
    assert cfg.memory_dir is None
    assert cfg.stop_after_badge is None
    assert cfg.history_turns == 18
    assert cfg.free_memory_turn is True
    assert cfg.factual_journal is True
    assert cfg.destructive_breaker_wipe is False
    assert cfg.budget_usd == 5.0

    custom = HarnessConfig.eval_preset(model="openai/gpt-5-nano", stop_after_badge=1, budget_usd=1.25)
    assert custom.model == "openai/gpt-5-nano"
    assert custom.stop_after_badge == 1
    assert custom.budget_usd == 1.25
    assert custom.escalation_model is None


def test_from_env_defaults_and_parsing() -> None:
    default_cfg = HarnessConfig.from_env({})
    assert default_cfg.preset == "stream"
    assert default_cfg.provider == "openrouter"
    assert default_cfg.model == "openai/gpt-5-nano"
    assert default_cfg.escalation_model == "openai/gpt-5-mini"
    assert default_cfg.max_tokens == 1024
    assert default_cfg.budget_usd == 2.0
    assert default_cfg.history_turns == 10
    assert default_cfg.stop_after_badge is None
    assert default_cfg.steer_max_turns == 20
    assert default_cfg.ingame_save_interval_sec == 1800.0
    assert default_cfg.llm_timeout_s == 60.0

    mistral_cfg = HarnessConfig.from_env({"POKEMON_LLM_PROVIDER": "mistral"})
    assert mistral_cfg.provider == "mistral"
    assert mistral_cfg.model == "mistral-5-flash"
    assert mistral_cfg.escalation_model == "mistral-5-flash"
    assert mistral_cfg.budget_usd == 100.0

    full_cfg = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "eval",
            "POKEMON_LLM_PROVIDER": "mistral",
            "POKEMON_AGENT_MODEL": "mistral-5-flash",
            "POKEMON_BUDGET_USD": "12.5",
            "POKEMON_MAX_COMPLETION_TOKENS": "2048",
            "POKEMON_LLM_MAX_TOKENS": "512",
            "POKEMON_LLM_TIMEOUT_S": "30.5",
            "POKEMON_LLM_TEMPERATURE": "0.2",
            "POKEMON_REASONING_EFFORT": "medium",
            "POKEMON_STOP_AFTER_BADGE": "3",
            "POKEMON_HISTORY_TURNS": "6",
            "POKEMON_MAX_TURNS": "120",
            "POKEMON_STALL_TURNS": "40",
            "POKEMON_STEER_MAX_TURNS": "8",
            "POKEMON_INGAME_SAVE_INTERVAL_SEC": "0",
            "POKEMON_AGENT_MEMORY_DIR": "/tmp/memdir",
            "POKEMON_AGENT_MEMORY_PATH": "/tmp/mem.json",
            "POKEMON_SAV_PATH": "/tmp/pokeblue.sav",
            "POKEMON_SAV_WRITEBACK_PATH": "/tmp/pokeblue.sav.live",
            "POKEMON_STREAM_STATUS_PATH": "/tmp/status.json",
            "POKEMON_AGENT_KEY": "gym_agent",
        }
    )
    assert full_cfg.preset == "eval"
    assert full_cfg.rom_oracle_nav is False
    assert full_cfg.escalation_model is None
    assert full_cfg.budget_usd == 12.5
    assert full_cfg.max_tokens == 2048
    assert full_cfg.llm_timeout_s == 30.5
    assert full_cfg.temperature == 0.2
    assert full_cfg.reasoning_effort == "medium"
    assert full_cfg.stop_after_badge == 3
    assert full_cfg.history_turns == 6
    assert full_cfg.max_turns == 120
    assert full_cfg.stall_turns == 40
    assert full_cfg.steer_max_turns == 8
    assert full_cfg.ingame_save_interval_sec == 0.0
    assert full_cfg.memory_dir == "/tmp/memdir"
    assert full_cfg.memory_path == "/tmp/mem.json"
    assert full_cfg.sav_path == "/tmp/pokeblue.sav"
    assert full_cfg.sav_writeback_path == "/tmp/pokeblue.sav.live"
    assert full_cfg.stream_status_path == "/tmp/status.json"
    assert full_cfg.agent_key == "gym_agent"

    assert HarnessConfig.from_env({"POKEMON_STOP_AFTER_BADGE": "true"}).stop_after_badge == 1
    assert HarnessConfig.from_env({"POKEMON_STOP_AFTER_BADGE": "0"}).stop_after_badge is None
    assert HarnessConfig.from_env({"POKEMON_LLM_MAX_TOKENS": "768"}).max_tokens == 768


def test_from_env_unpriced_model_budget_and_json_dict() -> None:
    uncapped = HarnessConfig.from_env({"POKEMON_AGENT_MODEL": "unpriced/custom-model"})
    assert math.isinf(uncapped.budget_usd)
    serialized = uncapped.to_dict()
    assert serialized["budget_usd"] == "inf"
    json.dumps(serialized, allow_nan=False)

    with pytest.raises(ValueError, match="Cannot enforce POKEMON_BUDGET_USD"):
        HarnessConfig.from_env(
            {
                "POKEMON_AGENT_MODEL": "unpriced/custom-model",
                "POKEMON_BUDGET_USD": "1.0",
            }
        )


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="preset"):
        HarnessConfig(preset="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="guidance_mode"):
        HarnessConfig(guidance_mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="history_turns"):
        HarnessConfig(history_turns=0)
    with pytest.raises(ValueError, match="budget_usd"):
        HarnessConfig(budget_usd=-1.0)
    with pytest.raises(ValueError, match="max_tokens"):
        HarnessConfig(max_tokens=0)


def test_build_run_manifest_and_comparability_hash_stability(tmp_path: Path) -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano", provider="openrouter")
    tools_a = [{"type": "function", "function": {"name": "move", "parameters": {"b": 2, "a": 1}}}]
    tools_b = [{"function": {"parameters": {"a": 1, "b": 2}, "name": "move"}, "type": "function"}]

    m1 = build_run_manifest(
        cfg,
        system_prompt="Play Pokemon.",
        tool_schemas=tools_a,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash1",
        start_state_sha256="statehash1",
        git_sha="aaaa1111",
        git_dirty=False,
    )
    m2 = build_run_manifest(
        cfg,
        system_prompt="Play Pokemon.",
        tool_schemas=tools_b,
        resolved_model="openai/gpt-5-mini",
        rom_sha256="romhash1",
        start_state_sha256="statehash1",
        git_sha="bbbb2222",
        git_dirty=True,
    )

    assert m1["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert m1["config"] == cfg.to_dict()
    assert m1["rom_sha256"] == "romhash1"
    assert m1["start_state_sha256"] == "statehash1"
    assert m1["runtime"] == {
        "git_sha": "aaaa1111",
        "git_dirty": False,
        "resolved_model": "openai/gpt-5-nano",
    }
    assert m2["runtime"] == {
        "git_sha": "bbbb2222",
        "git_dirty": True,
        "resolved_model": "openai/gpt-5-mini",
    }
    assert m1["tool_schemas_sha256"] == m2["tool_schemas_sha256"]
    assert m1["comparability_hash"] == m2["comparability_hash"]
    json.dumps(m1, allow_nan=False)

    changed_config = build_run_manifest(
        cfg.with_overrides(rom_oracle_nav=True),
        system_prompt="Play Pokemon.",
        tool_schemas=tools_a,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash1",
        start_state_sha256="statehash1",
        git_sha="aaaa1111",
        git_dirty=False,
    )
    assert changed_config["comparability_hash"] != m1["comparability_hash"]

    changed_prompt = build_run_manifest(
        cfg,
        system_prompt="Play Pokemon differently.",
        tool_schemas=tools_a,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash1",
        start_state_sha256="statehash1",
        git_sha="aaaa1111",
        git_dirty=False,
    )
    assert changed_prompt["system_prompt_sha256"] != m1["system_prompt_sha256"]
    assert changed_prompt["comparability_hash"] != m1["comparability_hash"]

    changed_tools = build_run_manifest(
        cfg,
        system_prompt="Play Pokemon.",
        tool_schemas=[{"type": "function", "function": {"name": "press"}}],
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash1",
        start_state_sha256="statehash1",
        git_sha="aaaa1111",
        git_dirty=False,
    )
    assert changed_tools["tool_schemas_sha256"] != m1["tool_schemas_sha256"]
    assert changed_tools["comparability_hash"] != m1["comparability_hash"]

    changed_rom = build_run_manifest(
        cfg,
        system_prompt="Play Pokemon.",
        tool_schemas=tools_a,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash2",
        start_state_sha256="statehash1",
        git_sha="aaaa1111",
        git_dirty=False,
    )
    assert changed_rom["comparability_hash"] != m1["comparability_hash"]

    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"pokemon")
    assert file_sha256(sample) is not None
    assert len(file_sha256(sample) or "") == 64
    assert file_sha256(tmp_path / "missing.bin") is None


def test_two_gym_agents_coexist_with_isolated_configs_and_no_env_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("POKEMON_AGENT_MODEL", "openai/gpt-5-nano")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(tmp_path / "env.sav"))
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(tmp_path / "env.memory.json"))
    monkeypatch.setenv("POKEMON_MAX_TURNS", "999")
    monkeypatch.setenv("POKEMON_STOP_AFTER_BADGE", "1")
    env_before = dict(os.environ)

    cfg_a = HarnessConfig.stream_preset(
        provider="mistral",
        model="mistral-5-flash",
        escalation_model="mistral-5-flash",
        budget_usd=42.0,
        max_tokens=512,
        history_turns=4,
        max_turns=15,
        stop_after_badge=None,
        memory_path=str(tmp_path / "a.memory.json"),
        sav_path=str(tmp_path / "pokeblue.sav"),
        stream_status_path=str(tmp_path / "a-status.json"),
        steer_max_turns=5,
        ingame_save_interval_sec=120.0,
        temperature=0.1,
    )
    cfg_b = HarnessConfig.eval_preset(
        provider="openrouter",
        model="openai/gpt-5-nano",
        budget_usd=1.5,
        max_tokens=2048,
        history_turns=12,
        max_turns=30,
        stop_after_badge=2,
        memory_dir=str(tmp_path / "mem-b"),
        sav_path=None,
        stream_status_path=None,
        steer_max_turns=25,
        ingame_save_interval_sec=0.0,
    )

    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ) as mock_provider:
        agent_a = GymAgent(config=cfg_a)
        agent_b = GymAgent(config=cfg_b)

    assert dict(os.environ) == env_before
    assert mock_provider.call_count == 2
    assert mock_provider.call_args_list[0].kwargs["config"] is cfg_a
    assert mock_provider.call_args_list[1].kwargs["config"] is cfg_b

    assert agent_a.model == "mistral-5-flash"
    assert agent_b.model == "openai/gpt-5-nano"
    assert agent_a._meta.config.budget_usd == 42.0
    assert agent_b._meta.config.budget_usd == 1.5
    assert agent_a._meta.config.escalation_model == "mistral-5-flash"
    assert agent_b._meta.config.escalation_model is None
    assert agent_a._meta.config.auto_rollback is True
    assert agent_b._meta.config.auto_rollback is False
    assert agent_a._max_turns == 15
    assert agent_b._max_turns == 30
    assert agent_a._committed_memory_path("pokeblue.gb") == tmp_path / "a.memory.json"
    assert agent_b._committed_memory_path("pokeblue.gb") == tmp_path / "mem-b" / "agent-memory-pokeblue.json"
    assert agent_a._battery_save_configured() is True
    assert agent_b._battery_save_configured() is False
    assert agent_a._ingame_save_interval_sec() == 120.0
    assert agent_b._ingame_save_interval_sec() == 0.0

    assert gym_system_message("hi", config=cfg_a) == {"role": "system", "content": "hi"}
    assert isinstance(gym_system_message("hi", config=cfg_b)["content"], list)
    assert gym_history_assistant_message("ok", config=cfg_a) == {"role": "assistant", "content": "ok"}
    assert isinstance(gym_history_assistant_message("ok", config=cfg_b)["content"], list)
    kwargs_a = gym_completion_kwargs("mistral-5-flash", config=cfg_a)
    kwargs_b = gym_completion_kwargs("openai/gpt-5-nano", config=cfg_b)
    assert kwargs_a["max_tokens"] == 512
    assert kwargs_a["reasoning_effort"] == "low"
    assert kwargs_a["temperature"] == 0.1
    assert kwargs_b["max_tokens"] == 2048
    assert kwargs_b["extra_body"] == {"reasoning": {"effort": "low"}}

    agent_b._meta.state.turns_since_progress = 999
    assert agent_b._meta.model() == "openai/gpt-5-nano"


def test_gym_agent_emits_manifest_with_active_escalated_model(tmp_path: Path) -> None:
    rom_file = tmp_path / "pokeblue.gb"
    rom_file.write_bytes(b"fake-rom-bytes")
    cfg = HarnessConfig.stream_preset(
        provider="openrouter",
        model="openai/gpt-5-nano",
        escalation_model="openai/gpt-5-mini",
        memory_path=str(tmp_path / "nonexistent.memory.json"),
    )
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent(config=cfg)

    agent._meta.state.turns_since_progress = agent._meta.config.escalate_after_turns
    assert agent._meta.model() == "openai/gpt-5-mini"

    emitted: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent,
        "state",
        return_value={"rom": {"filename": "pokeblue.gb", "path": str(rom_file)}, "status": {}},
    ), patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: emitted.append((kind, payload))
    ), patch.object(agent, "should_stop", return_value=True):
        agent.run()

    manifests = [payload for kind, payload in emitted if kind == "run_manifest"]
    assert len(manifests) == 1
    manifest = manifests[0]
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["runtime"]["resolved_model"] == "openai/gpt-5-mini"
    assert manifest["rom_sha256"] == file_sha256(rom_file)
    expected = build_run_manifest(
        cfg,
        system_prompt=SYSTEM_PROMPT,
        tool_schemas=TOOLS,
        resolved_model="openai/gpt-5-mini",
        rom_sha256=file_sha256(rom_file),
        git_sha=manifest["runtime"]["git_sha"],
        git_dirty=manifest["runtime"]["git_dirty"],
    )
    assert manifest["comparability_hash"] == expected["comparability_hash"]


def test_bench_and_eval_config_builders_do_not_mutate_os_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", str(tmp_path / "live.sav"))
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(tmp_path / "live.memory.json"))
    monkeypatch.setenv("POKEMON_STREAM_STATUS_PATH", str(tmp_path / "live-status.json"))
    monkeypatch.setenv("POKEMON_STALL_TURNS", "15")
    monkeypatch.setenv("POKEMON_STOP_AFTER_BADGE", "1")
    before = dict(os.environ)

    bench_cfg = build_bench_config(
        memory_path=tmp_path / "trial" / "memory.json",
        sav_path=tmp_path / "trial" / "pokeblue.sav",
        sav_writeback=tmp_path / "trial" / "pokeblue.sav.live",
        model="mistral-5-flash",
        turns=25,
    )
    eval_cfg = build_eval_config(
        memory_path=tmp_path / "eval" / "memory.json",
        model="openai/gpt-5-nano",
        turns=40,
    )

    assert dict(os.environ) == before
    assert bench_cfg.memory_path == str(tmp_path / "trial" / "memory.json")
    assert bench_cfg.sav_path == str(tmp_path / "trial" / "pokeblue.sav")
    assert bench_cfg.stream_status_path is None
    assert bench_cfg.max_turns == 25
    assert bench_cfg.stall_turns is None
    assert bench_cfg.stop_after_badge is None
    assert bench_cfg.ingame_save_interval_sec == 0.0
    assert bench_cfg.model == "mistral-5-flash"

    assert eval_cfg.memory_path == str(tmp_path / "eval" / "memory.json")
    assert eval_cfg.sav_path is None
    assert eval_cfg.stream_status_path is None
    assert eval_cfg.max_turns == 40
    assert eval_cfg.stall_turns is None
    assert eval_cfg.model == "openai/gpt-5-nano"


def test_dynamic_compat_symbols_and_helpers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    monkeypatch.setenv("POKEMON_AGENT_MODEL", "mistral-5-flash")
    monkeypatch.setenv("POKEMON_BUDGET_USD", "77.0")
    assert GymAgent.model == "mistral-5-flash"
    assert gym_agent_module.BUDGET_USD == 77.0

    cfg = HarnessConfig.stream_preset(
        model="openai/gpt-5-nano",
        memory_dir=str(tmp_path / "mem"),
        agent_key="custom_key",
    )
    assert memory_path_for_config(cfg, "pokered.gb") == tmp_path / "mem" / "agent-memory-pokered.json"
    assert memory_path_from_env("pokered.gb", config=cfg) == tmp_path / "mem" / "agent-memory-pokered.json"

    meta = MetaHarness(
        emit=lambda _t, _p: None,
        save_checkpoint=lambda _n: None,
        load_checkpoint=lambda _n: None,
        config=HarnessConfig.eval_preset(model="openai/gpt-5-nano", budget_usd=3.25),
    )
    assert meta.config.overworld_model == "openai/gpt-5-nano"
    assert meta.config.escalation_model is None
    assert meta.config.budget_usd == 3.25
    assert meta.config.auto_rollback is False

    base_agent = PokemonAgent(config=cfg)
    assert base_agent._config is cfg

    class _DummyProvider:
        name = "dummy"
        default_model = "dummy-default"

        def complete(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            raise AssertionError("not called")

    llm_client = LLMClient(_DummyProvider(), config=cfg)
    assert llm_client.config is cfg


def test_comparability_hash_excludes_per_trial_paths_and_plumbing(tmp_path: Path) -> None:
    cfg_trial_1 = HarnessConfig.stream_preset(
        provider="openrouter",
        model="openai/gpt-5-nano",
        memory_path=str(tmp_path / "trial-001" / "memory.json"),
        memory_dir=str(tmp_path / "trial-001"),
        sav_path=str(tmp_path / "trial-001" / "pokeblue.sav"),
        sav_writeback_path=str(tmp_path / "trial-001" / "pokeblue.sav.live"),
        stream_status_path=str(tmp_path / "trial-001" / "status.json"),
        agent_key="gym_agent_1",
        llm_timeout_s=30.0,
    )
    cfg_trial_2 = HarnessConfig.stream_preset(
        provider="openrouter",
        model="openai/gpt-5-nano",
        memory_path=str(tmp_path / "trial-002" / "memory.json"),
        memory_dir=str(tmp_path / "trial-002"),
        sav_path=str(tmp_path / "trial-002" / "pokeblue.sav"),
        sav_writeback_path=str(tmp_path / "trial-002" / "pokeblue.sav.live"),
        stream_status_path=str(tmp_path / "trial-002" / "status.json"),
        agent_key="gym_agent_2",
        llm_timeout_s=120.0,
    )

    m1 = build_run_manifest(
        cfg_trial_1,
        system_prompt="Play Pokemon.",
        tool_schemas=TOOLS,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash",
        start_state_sha256="statehash",
        git_sha="abc123",
        git_dirty=False,
    )
    m2 = build_run_manifest(
        cfg_trial_2,
        system_prompt="Play Pokemon.",
        tool_schemas=TOOLS,
        resolved_model="openai/gpt-5-nano",
        rom_sha256="romhash",
        start_state_sha256="statehash",
        git_sha="abc123",
        git_dirty=False,
    )

    assert m1["config"]["memory_path"] != m2["config"]["memory_path"]
    assert m1["config"]["agent_key"] == "gym_agent_1"
    assert m2["config"]["agent_key"] == "gym_agent_2"
    assert m1["comparability_hash"] == m2["comparability_hash"]


def test_memory_seed_sha256_distinguishes_different_seeds_across_trial_dirs(
    tmp_path: Path,
) -> None:
    rom_file = tmp_path / "pokeblue.gb"
    rom_file.write_bytes(b"fake-rom")

    trial_1 = tmp_path / "trial-001"
    trial_2 = tmp_path / "trial-002"
    trial_3 = tmp_path / "trial-003"
    trial_1.mkdir()
    trial_2.mkdir()
    trial_3.mkdir()

    seed_1 = trial_1 / "memory.json"
    seed_2 = trial_2 / "memory.json"
    seed_3 = trial_3 / "memory.json"
    seed_1.write_text('{"notes":"go north"}\n', encoding="utf-8")
    seed_2.write_text('{"notes":"go north"}\n', encoding="utf-8")
    seed_3.write_text('{"notes":"heal first"}\n', encoding="utf-8")

    def _run_manifest(seed_path: Path) -> dict[str, Any]:
        cfg = HarnessConfig.stream_preset(
            provider="openrouter",
            model="openai/gpt-5-nano",
            memory_path=str(seed_path),
        )
        with patch("harness.examples.gym_agent.LLMClient"), patch(
            "harness.examples.gym_agent.provider_from_env"
        ):
            agent = GymAgent(config=cfg)
        emitted: list[tuple[str, dict[str, Any]]] = []
        with patch.object(
            agent,
            "state",
            return_value={"rom": {"filename": "pokeblue.gb", "path": str(rom_file)}, "status": {}},
        ), patch.object(
            agent, "emit", side_effect=lambda kind, payload, **_: emitted.append((kind, payload))
        ), patch.object(agent, "should_stop", return_value=True):
            agent.run()
        manifests = [payload for kind, payload in emitted if kind == "run_manifest"]
        assert len(manifests) == 1
        return manifests[0]

    m1 = _run_manifest(seed_1)
    m2 = _run_manifest(seed_2)
    m3 = _run_manifest(seed_3)

    assert m1["memory_seed_sha256"] == file_sha256(seed_1)
    assert m1["memory_seed_sha256"] == m2["memory_seed_sha256"]
    assert m1["comparability_hash"] == m2["comparability_hash"]
    assert m1["memory_seed_sha256"] != m3["memory_seed_sha256"]
    assert m1["comparability_hash"] != m3["comparability_hash"]


def test_pokemon_agent_init_does_not_fail_with_unpriced_escalation_and_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_BUDGET_USD", "2")
    monkeypatch.setenv("POKEMON_ESCALATION_MODEL", "custom/unpriced-escalation-model")
    monkeypatch.setenv("POKEMON_AGENT_KEY", "first_agent")

    agent = PokemonAgent()
    assert agent._config is None


def test_non_finite_floats_rejected_and_manifest_stays_json_safe() -> None:
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="llm_timeout_s"):
            HarnessConfig(llm_timeout_s=bad)
        with pytest.raises(ValueError, match="ingame_save_interval_sec"):
            HarnessConfig(ingame_save_interval_sec=bad)
        with pytest.raises(ValueError, match="temperature"):
            HarnessConfig(temperature=bad)

    with pytest.raises(ValueError, match="budget_usd"):
        HarnessConfig(budget_usd=float("nan"))
    with pytest.raises(ValueError, match="budget_usd"):
        HarnessConfig(budget_usd=float("-inf"))

    for env_val in ("nan", "inf", "-inf", "NaN", "Infinity"):
        cfg = HarnessConfig.from_env(
            {
                "POKEMON_LLM_TIMEOUT_S": env_val,
                "POKEMON_INGAME_SAVE_INTERVAL_SEC": env_val,
                "POKEMON_LLM_TEMPERATURE": env_val,
            }
        )
        assert math.isfinite(cfg.llm_timeout_s)
        assert math.isfinite(cfg.ingame_save_interval_sec)
        assert cfg.temperature is None
        manifest = build_run_manifest(
            cfg,
            system_prompt="Play Pokemon.",
            tool_schemas=TOOLS,
            resolved_model=cfg.resolved_model(),
            git_sha="abc123",
            git_dirty=False,
        )
        json.dumps(manifest, allow_nan=False)

    inf_budget_cfg = HarnessConfig(budget_usd=float("inf"))
    inf_manifest = build_run_manifest(
        inf_budget_cfg,
        system_prompt="Play Pokemon.",
        tool_schemas=TOOLS,
        resolved_model=inf_budget_cfg.resolved_model(),
        git_sha="abc123",
        git_dirty=False,
    )
    assert inf_manifest["config"]["budget_usd"] == "inf"
    json.dumps(inf_manifest, allow_nan=False)


def test_host_memory_dir_does_not_leak_into_isolated_bench_or_eval_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_DIR", str(tmp_path / "host-memory-dir"))
    before = dict(os.environ)

    bench_cfg = build_bench_config(
        memory_path=tmp_path / "trial" / "memory.json",
        sav_path=None,
        sav_writeback=None,
        model="openai/gpt-5-nano",
        turns=10,
    )
    eval_cfg = build_eval_config(
        memory_path=tmp_path / "eval" / "memory.json",
        model="openai/gpt-5-nano",
        turns=10,
    )

    assert dict(os.environ) == before
    assert bench_cfg.memory_dir is None
    assert eval_cfg.memory_dir is None

