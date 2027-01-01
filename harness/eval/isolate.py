"""Trial isolation guards and zero-env-mutation HarnessConfig builders."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Mapping

from env.paths import PROJECT_ROOT
from harness.config import GuidanceMode, HarnessConfig, PresetName

LIVE_PATH_ENV = (
    "POKEMON_SAV_PATH",
    "POKEMON_SAV_WRITEBACK_PATH",
    "POKEMON_AGENT_MEMORY_PATH",
    "POKEMON_AGENT_MEMORY_DIR",
    "POKEMON_STREAM_STATUS_PATH",
    "POKEMON_FRAME_SINK",
)
STREAM_ENV_PREFIXES = (
    "POKEMON_FRAME_",
    "POKEMON_STREAM_",
    "POKEMON_RTMP_",
    "X_RTMP_",
    "X_STREAM_",
)


def _resolved(path: Path) -> Path:
    try:
        return path.expanduser().resolve()
    except OSError:
        return path.expanduser()


def live_paths_from_env(env: Mapping[str, str] | None = None) -> list[Path]:
    source = env if env is not None else os.environ
    paths: list[Path] = []
    sav = (source.get("POKEMON_SAV_PATH") or "").strip()
    if sav:
        sav_path = Path(sav)
        paths.extend(
            [
                sav_path,
                Path(str(sav_path) + ".live"),
                Path(sav_path.with_suffix(sav_path.suffix + ".live")),
                Path(str(sav_path) + ".memory.json"),
                Path(str(sav_path) + ".memory.json.live"),
            ]
        )
    writeback = (source.get("POKEMON_SAV_WRITEBACK_PATH") or "").strip()
    if writeback:
        paths.append(Path(writeback))
    memory = (source.get("POKEMON_AGENT_MEMORY_PATH") or "").strip()
    if memory:
        memory_path = Path(memory)
        paths.extend([memory_path, Path(str(memory_path) + ".live")])
    overlay = (source.get("POKEMON_STREAM_STATUS_PATH") or "").strip()
    if overlay:
        paths.append(Path(overlay))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = _resolved(path)
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def refuse_live_writes(targets: list[Path], live_paths: list[Path]) -> None:
    live = {_resolved(path) for path in live_paths}
    for target in targets:
        resolved = _resolved(target)
        if resolved in live:
            raise SystemExit(
                f"refusing to write live save/memory path: {resolved}"
            )
        for live_path in live:
            if resolved == live_path.parent and live_path.name == resolved.name:
                raise SystemExit(
                    f"refusing to write live save/memory path: {resolved}"
                )


def refuse_live_out_dir(out_dir: Path, live_paths: list[Path]) -> None:
    resolved = _resolved(out_dir)
    refuse_live_writes([resolved], live_paths)
    live_roots = [
        _resolved(PROJECT_ROOT / "runs"),
        _resolved(PROJECT_ROOT / "states"),
    ]
    for root in live_roots:
        if resolved == root or root in resolved.parents:
            raise SystemExit(f"--out must not be inside {root}")
    for live_path in live_paths:
        live_resolved = _resolved(live_path)
        if resolved == live_resolved or live_resolved in resolved.parents:
            raise SystemExit(f"--out must not be a live save/memory path: {live_resolved}")


def copy_if_file(source: Path, dest: Path) -> bool:
    if not source.is_file():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    return True


def snapshot_live_files(trial_dir: Path, live_paths: list[Path]) -> dict[str, Path]:
    copied: dict[str, Path] = {}
    live_dir = trial_dir / "live-copies"
    live_dir.mkdir(parents=True, exist_ok=True)
    for path in live_paths:
        if not path.is_file():
            continue
        dest = live_dir / path.name
        if dest.exists():
            dest = live_dir / f"{path.parent.name}-{path.name}"
        shutil.copy2(path, dest)
        copied[str(path)] = dest
    return copied


def build_trial_config(
    *,
    memory_path: Path,
    preset: PresetName = "eval",
    sav_path: Path | None = None,
    sav_writeback: Path | None = None,
    model: str | None = None,
    provider: str | None = None,
    max_turns: int | None = None,
    budget_usd: float | None = None,
    eval_goal: str | None = None,
    guidance_mode: GuidanceMode | None = None,
    rom_oracle_nav: bool | None = None,
    semantic_actions: bool | None = None,
    puzzle_state: bool | None = None,
    strategy_prompt: bool | None = None,
    factual_journal: bool | None = None,
    free_memory_turn: bool | None = None,
    environ: Mapping[str, str] | None = None,
) -> HarnessConfig:
    source = os.environ if environ is None else environ
    filtered = {
        key: value
        for key, value in source.items()
        if key not in LIVE_PATH_ENV
        and not key.startswith(STREAM_ENV_PREFIXES)
        and key
        not in {
            "POKEMON_STALL_TURNS",
            "POKEMON_STOP_AFTER_BADGE",
            "POKEMON_HARNESS_PRESET",
            "POKEMON_BATTERY_SAVE_AUTOPLAY",
            "POKEMON_DURABLE_MEMORY",
        }
    }
    overrides: dict[str, Any] = {
        "preset": preset,
        "memory_path": str(memory_path),
        "memory_dir": None,
        "sav_path": str(sav_path) if sav_path is not None else None,
        "sav_writeback_path": str(sav_writeback) if sav_writeback is not None else None,
        "stream_status_path": None,
        "stall_turns": None,
        "ingame_save_interval_sec": 0.0,
        "stop_after_badge": None,
    }
    if max_turns is not None:
        overrides["max_turns"] = max_turns
    if budget_usd is not None:
        overrides["budget_usd"] = budget_usd
    if provider:
        overrides["provider"] = provider
    if model:
        overrides["model"] = model
    if eval_goal:
        overrides["eval_goal"] = eval_goal
    if guidance_mode is not None:
        overrides["guidance_mode"] = guidance_mode
    if rom_oracle_nav is not None:
        overrides["rom_oracle_nav"] = rom_oracle_nav
    if semantic_actions is not None:
        overrides["semantic_actions"] = semantic_actions
    if puzzle_state is not None:
        overrides["puzzle_state"] = puzzle_state
    if strategy_prompt is not None:
        overrides["strategy_prompt"] = strategy_prompt
    if factual_journal is not None:
        overrides["factual_journal"] = factual_journal
    if free_memory_turn is not None:
        overrides["free_memory_turn"] = free_memory_turn
    return HarnessConfig.from_env(filtered, **overrides)


def build_eval_config(
    *,
    memory_path: Path,
    model: str | None,
    turns: int,
    preset: PresetName | None = None,
    environ: Mapping[str, str] | None = None,
) -> HarnessConfig:
    source = os.environ if environ is None else environ
    resolved_preset: PresetName
    if preset is not None:
        resolved_preset = preset
    else:
        raw = (source.get("POKEMON_HARNESS_PRESET") or "stream").strip().lower()
        resolved_preset = "eval" if raw == "eval" else "stream"
    return build_trial_config(
        memory_path=memory_path,
        preset=resolved_preset,
        sav_path=None,
        sav_writeback=None,
        model=model,
        max_turns=turns,
        environ=source,
    )
