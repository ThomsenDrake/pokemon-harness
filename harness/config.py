from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Mapping

from env.paths import PROJECT_ROOT
from harness.llm import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    PROVIDER_PRESETS,
    budget_usd_for_models,
)

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_HISTORY_TURNS = 10
DEFAULT_EVAL_HISTORY_TURNS = 18
DEFAULT_STEER_MAX_TURNS = 20
DEFAULT_INGAME_SAVE_INTERVAL_SEC = 1800.0
DEFAULT_LLM_TIMEOUT_S = 60.0
DEFAULT_BUDGET_USD = 5.0
DEFAULT_OPENROUTER_MODEL = "openai/gpt-5-nano"
DEFAULT_OPENROUTER_ESCALATION_MODEL = "openai/gpt-5-mini"

PresetName = Literal["stream", "eval"]
GuidanceMode = Literal["none", "chapter", "walkthrough"]

_VALID_PRESETS = frozenset({"stream", "eval"})
_VALID_GUIDANCE_MODES = frozenset({"none", "chapter", "walkthrough"})
_NON_COMPARABILITY_CONFIG_FIELDS = frozenset(
    {
        "memory_path",
        "memory_dir",
        "sav_path",
        "sav_writeback_path",
        "stream_status_path",
        "agent_key",
        "llm_timeout_s",
    }
)


def _parse_positive_int(raw: str, default: int) -> int:
    text = raw.strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        return default
    return value if value > 0 else default


def _parse_optional_positive_int(raw: str) -> int | None:
    text = raw.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def _parse_non_negative_float(raw: str, default: float) -> float:
    text = raw.strip()
    if not text:
        return default
    try:
        value = float(text)
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return value if value > 0 else 0.0


def _parse_bool(raw: str, default: bool) -> bool:
    text = raw.strip().lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_stop_after_badge(raw: str) -> int | None:
    text = raw.strip().lower()
    if not text or text in {"0", "false", "no", "off"}:
        return None
    if text in {"1", "true", "yes", "on"}:
        return 1
    try:
        value = int(text)
    except ValueError:
        return None
    return value if value > 0 else None


def _resolve_default_model(provider_name: str, explicit: str | None) -> str:
    chosen = (explicit or "").strip()
    if chosen:
        return chosen
    preset = PROVIDER_PRESETS.get(provider_name)
    if preset is not None and provider_name != "openrouter":
        return preset.default_model
    return DEFAULT_OPENROUTER_MODEL


@dataclass(frozen=True)
class HarnessConfig:
    preset: PresetName = "stream"

    model: str | None = None
    provider: str | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    budget_usd: float = DEFAULT_BUDGET_USD

    rom_oracle_nav: bool = True
    strategy_prompt: bool = True
    guidance_mode: GuidanceMode = "walkthrough"
    eval_goal: str | None = None
    auto_rollback: bool = True
    escalation_model: str | None = DEFAULT_OPENROUTER_ESCALATION_MODEL
    legacy_skips: bool = True
    allow_human_steer: bool = True
    battery_save_autoplay: bool = True
    durable_memory: bool = True
    memory_dir: str | None = None
    stop_after_badge: int | None = None
    history_turns: int = DEFAULT_HISTORY_TURNS
    free_memory_turn: bool = False
    factual_journal: bool = False
    destructive_breaker_wipe: bool = True
    semantic_actions: bool = False
    puzzle_state: bool = False

    memory_path: str | None = None
    sav_path: str | None = None
    sav_writeback_path: str | None = None
    stream_status_path: str | None = None
    max_turns: int | None = None
    stall_turns: int | None = None
    steer_max_turns: int = DEFAULT_STEER_MAX_TURNS
    ingame_save_interval_sec: float = DEFAULT_INGAME_SAVE_INTERVAL_SEC
    llm_timeout_s: float = DEFAULT_LLM_TIMEOUT_S
    agent_key: str | None = None

    def __post_init__(self) -> None:
        if self.preset not in _VALID_PRESETS:
            raise ValueError(f"Unknown harness preset: {self.preset!r}")
        if self.guidance_mode not in _VALID_GUIDANCE_MODES:
            raise ValueError(f"Unknown guidance_mode: {self.guidance_mode!r}")
        if self.history_turns < 1:
            raise ValueError("history_turns must be >= 1")
        if self.steer_max_turns < 1:
            raise ValueError("steer_max_turns must be >= 1")
        if self.max_tokens is not None and self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.stop_after_badge is not None and self.stop_after_badge < 1:
            raise ValueError("stop_after_badge must be >= 1")
        if self.max_turns is not None and self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.stall_turns is not None and self.stall_turns < 1:
            raise ValueError("stall_turns must be >= 1")
        if math.isnan(self.budget_usd) or self.budget_usd < 0:
            raise ValueError("budget_usd must be >= 0")
        if not math.isfinite(self.ingame_save_interval_sec) or self.ingame_save_interval_sec < 0:
            raise ValueError("ingame_save_interval_sec must be finite and >= 0")
        if not math.isfinite(self.llm_timeout_s) or self.llm_timeout_s <= 0:
            raise ValueError("llm_timeout_s must be finite and > 0")
        if self.temperature is not None and not math.isfinite(self.temperature):
            raise ValueError("temperature must be finite")

    def resolved_provider(self) -> str:
        return (self.provider or "openrouter").strip().lower() or "openrouter"

    def resolved_model(self) -> str:
        return _resolve_default_model(self.resolved_provider(), self.model)

    def resolved_max_tokens(self) -> int:
        if self.max_tokens is not None and self.max_tokens > 0:
            return self.max_tokens
        return DEFAULT_MAX_COMPLETION_TOKENS

    def resolved_escalation_model(self) -> str | None:
        if self.escalation_model is None:
            return None
        cleaned = self.escalation_model.strip()
        return cleaned or None

    def with_overrides(self, **overrides: Any) -> HarnessConfig:
        return replace(self, **overrides)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        budget = data.get("budget_usd")
        if isinstance(budget, float) and math.isinf(budget):
            data["budget_usd"] = "inf"
        return data

    def comparability_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.to_dict().items()
            if key not in _NON_COMPARABILITY_CONFIG_FIELDS
        }

    @classmethod
    def stream_preset(cls, **overrides: Any) -> HarnessConfig:
        base: dict[str, Any] = {
            "preset": "stream",
            "rom_oracle_nav": True,
            "strategy_prompt": True,
            "guidance_mode": "walkthrough",
            "auto_rollback": True,
            "legacy_skips": True,
            "allow_human_steer": True,
            "battery_save_autoplay": True,
            "durable_memory": True,
            "memory_dir": None,
            "stop_after_badge": None,
            "history_turns": DEFAULT_HISTORY_TURNS,
            "free_memory_turn": False,
            "factual_journal": False,
            "destructive_breaker_wipe": True,
            "semantic_actions": False,
            "puzzle_state": False,
            "budget_usd": DEFAULT_BUDGET_USD,
        }
        provider_override = overrides.get("provider")
        provider_name = (
            provider_override.strip().lower()
            if isinstance(provider_override, str) and provider_override.strip()
            else "openrouter"
        )
        if "escalation_model" not in overrides:
            if provider_name == "openrouter":
                base["escalation_model"] = DEFAULT_OPENROUTER_ESCALATION_MODEL
            else:
                explicit_model = overrides.get("model")
                base["escalation_model"] = _resolve_default_model(
                    provider_name,
                    explicit_model if isinstance(explicit_model, str) else None,
                )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def eval_preset(cls, **overrides: Any) -> HarnessConfig:
        base: dict[str, Any] = {
            "preset": "eval",
            "rom_oracle_nav": False,
            "strategy_prompt": False,
            "guidance_mode": "none",
            "auto_rollback": False,
            "escalation_model": None,
            "legacy_skips": False,
            "allow_human_steer": False,
            "battery_save_autoplay": False,
            "durable_memory": False,
            "memory_dir": None,
            "stop_after_badge": None,
            "history_turns": DEFAULT_EVAL_HISTORY_TURNS,
            "free_memory_turn": True,
            "factual_journal": True,
            "destructive_breaker_wipe": False,
            "semantic_actions": True,
            "puzzle_state": True,
            "budget_usd": DEFAULT_BUDGET_USD,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        **overrides: Any,
    ) -> HarnessConfig:
        source = os.environ if environ is None else environ

        preset_raw = overrides.get("preset")
        if preset_raw is None:
            preset_raw = (source.get("POKEMON_HARNESS_PRESET") or "stream").strip().lower() or "stream"
        if preset_raw == "eval":
            base = cls.eval_preset()
        elif preset_raw == "stream":
            base = cls.stream_preset()
        else:
            raise ValueError(f"Unknown harness preset: {preset_raw!r}")

        if "provider" in overrides:
            provider = overrides["provider"]
            provider_name = (
                provider.strip().lower()
                if isinstance(provider, str) and provider.strip()
                else "openrouter"
            )
        else:
            provider_name = (source.get("POKEMON_LLM_PROVIDER") or "openrouter").strip().lower() or "openrouter"
            provider = provider_name

        if "model" in overrides:
            model_override = overrides["model"]
            resolved_model = _resolve_default_model(
                provider_name,
                model_override if isinstance(model_override, str) else None,
            )
            model = model_override
        else:
            env_model = (source.get("POKEMON_AGENT_MODEL") or "").strip() or None
            resolved_model = _resolve_default_model(provider_name, env_model)
            model = resolved_model

        if "escalation_model" in overrides:
            escalation_model = overrides["escalation_model"]
        else:
            env_escalation = (source.get("POKEMON_ESCALATION_MODEL") or "").strip()
            if env_escalation:
                escalation_model = env_escalation
            elif preset_raw == "eval":
                escalation_model = None
            elif provider_name == "openrouter":
                escalation_model = DEFAULT_OPENROUTER_ESCALATION_MODEL
            else:
                escalation_model = resolved_model

        if "max_tokens" in overrides:
            max_tokens = overrides["max_tokens"]
        else:
            raw_tokens = (
                source.get("POKEMON_MAX_COMPLETION_TOKENS")
                or source.get("POKEMON_LLM_MAX_TOKENS")
                or ""
            )
            max_tokens = _parse_positive_int(raw_tokens, DEFAULT_MAX_COMPLETION_TOKENS)

        if "budget_usd" in overrides:
            budget_usd = float(overrides["budget_usd"])
        else:
            raw_budget = (source.get("POKEMON_BUDGET_USD") or "").strip()
            explicit_budget = float(raw_budget) if raw_budget else None
            budget_models = tuple(
                m for m in (resolved_model, escalation_model) if isinstance(m, str) and m.strip()
            )
            budget_usd = budget_usd_for_models(
                *budget_models,
                explicit_budget=explicit_budget,
                provider=provider_name,
            )

        raw_timeout = (source.get("POKEMON_LLM_TIMEOUT_S") or "").strip()
        llm_timeout_s = DEFAULT_LLM_TIMEOUT_S
        if raw_timeout:
            try:
                parsed_timeout = float(raw_timeout)
            except ValueError:
                parsed_timeout = DEFAULT_LLM_TIMEOUT_S
            if math.isfinite(parsed_timeout) and parsed_timeout > 0:
                llm_timeout_s = parsed_timeout

        raw_temp = (source.get("POKEMON_LLM_TEMPERATURE") or "").strip()
        temperature: float | None = None
        if raw_temp:
            try:
                parsed_temp = float(raw_temp)
            except ValueError:
                parsed_temp = None
            if parsed_temp is not None and math.isfinite(parsed_temp):
                temperature = parsed_temp

        reasoning_effort = (source.get("POKEMON_REASONING_EFFORT") or "").strip() or None
        memory_dir = (source.get("POKEMON_AGENT_MEMORY_DIR") or "").strip() or None
        memory_path = (source.get("POKEMON_AGENT_MEMORY_PATH") or "").strip() or None
        sav_path = (source.get("POKEMON_SAV_PATH") or "").strip() or None
        sav_writeback_path = (source.get("POKEMON_SAV_WRITEBACK_PATH") or "").strip() or None
        stream_status_path = (source.get("POKEMON_STREAM_STATUS_PATH") or "").strip() or None
        agent_key = (source.get("POKEMON_AGENT_KEY") or "").strip() or None

        values: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "escalation_model": escalation_model,
            "max_tokens": max_tokens,
            "budget_usd": budget_usd,
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "memory_dir": memory_dir,
            "memory_path": memory_path,
            "sav_path": sav_path,
            "sav_writeback_path": sav_writeback_path,
            "stream_status_path": stream_status_path,
            "stop_after_badge": _parse_stop_after_badge(source.get("POKEMON_STOP_AFTER_BADGE", "")),
            "history_turns": _parse_positive_int(
                source.get("POKEMON_HISTORY_TURNS", ""),
                base.history_turns,
            ),
            "battery_save_autoplay": _parse_bool(
                source.get("POKEMON_BATTERY_SAVE_AUTOPLAY", ""),
                base.battery_save_autoplay,
            ),
            "durable_memory": _parse_bool(
                source.get("POKEMON_DURABLE_MEMORY", ""),
                base.durable_memory,
            ),
            "semantic_actions": _parse_bool(
                source.get("POKEMON_SEMANTIC_ACTIONS", ""),
                base.semantic_actions,
            ),
            "puzzle_state": _parse_bool(
                source.get("POKEMON_PUZZLE_STATE", ""),
                base.puzzle_state,
            ),
            "max_turns": _parse_optional_positive_int(source.get("POKEMON_MAX_TURNS", "")),
            "stall_turns": _parse_optional_positive_int(source.get("POKEMON_STALL_TURNS", "")),
            "steer_max_turns": _parse_positive_int(
                source.get("POKEMON_STEER_MAX_TURNS", ""),
                DEFAULT_STEER_MAX_TURNS,
            ),
            "ingame_save_interval_sec": _parse_non_negative_float(
                source.get("POKEMON_INGAME_SAVE_INTERVAL_SEC", ""),
                DEFAULT_INGAME_SAVE_INTERVAL_SEC,
            ),
            "llm_timeout_s": llm_timeout_s,
            "agent_key": agent_key,
        }
        values.update(overrides)
        return replace(base, **values)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_canonical_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def file_sha256(path: Path | str | None) -> str | None:
    if path is None:
        return None
    candidate = Path(path)
    if not candidate.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _git_runtime_info(repo_root: Path = PROJECT_ROOT) -> tuple[str | None, bool | None]:
    try:
        sha_proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        git_sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 and sha_proc.stdout.strip() else None
        dirty_proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        git_dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else None
        return git_sha, git_dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def build_run_manifest(
    config: HarnessConfig,
    *,
    system_prompt: str | None = None,
    tool_schemas: Any = None,
    resolved_model: str,
    rom_sha256: str | None = None,
    start_state_sha256: str | None = None,
    memory_seed_sha256: str | None = None,
    scenario_success: dict[str, Any] | None = None,
    git_sha: str | None = None,
    git_dirty: bool | None = None,
) -> dict[str, Any]:
    if system_prompt is None or tool_schemas is None:
        from harness.actions.registry import (
            system_prompt_for_config,
            tool_schemas_for_config,
        )

        resolved_prompt = (
            system_prompt_for_config(config) if system_prompt is None else system_prompt
        )
        resolved_schemas = (
            tool_schemas_for_config(config) if tool_schemas is None else tool_schemas
        )
    else:
        resolved_prompt = system_prompt
        resolved_schemas = tool_schemas
    config_dict = config.to_dict()
    system_prompt_sha256 = _sha256_bytes(resolved_prompt.encode("utf-8"))
    tool_schemas_sha256 = _sha256_canonical_json(resolved_schemas)
    comparability_payload: dict[str, Any] = {
        "config": config.comparability_dict(),
        "system_prompt_sha256": system_prompt_sha256,
        "tool_schemas_sha256": tool_schemas_sha256,
        "rom_sha256": rom_sha256,
        "start_state_sha256": start_state_sha256,
        "memory_seed_sha256": memory_seed_sha256,
    }
    if scenario_success is not None:
        comparability_payload["scenario_success"] = scenario_success
    comparability_hash = _sha256_canonical_json(comparability_payload)

    if git_sha is None or git_dirty is None:
        detected_sha, detected_dirty = _git_runtime_info()
        resolved_git_sha = detected_sha if git_sha is None else git_sha
        resolved_git_dirty = detected_dirty if git_dirty is None else git_dirty
    else:
        resolved_git_sha = git_sha
        resolved_git_dirty = git_dirty

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "config": config_dict,
        "system_prompt_sha256": system_prompt_sha256,
        "tool_schemas_sha256": tool_schemas_sha256,
        "rom_sha256": rom_sha256,
        "start_state_sha256": start_state_sha256,
        "memory_seed_sha256": memory_seed_sha256,
        "comparability_hash": comparability_hash,
        "runtime": {
            "git_sha": resolved_git_sha,
            "git_dirty": resolved_git_dirty,
            "resolved_model": resolved_model,
        },
    }
