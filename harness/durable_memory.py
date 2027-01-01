"""Save-keyed Gym Agent memory that survives process restarts.

The live game resumes from the battery save; this file keeps notes, stamped
note records, an aged human steer hint, recent interaction records, walls,
visited maps, stood-on tiles, failed goto targets, the last interrupted goto,
the scoped circuit-breaker observation, recent factual events, learned warp
transitions, the rolling map-transition history, and milestone progress beside
that save instead of under a run_id. The payload is game memory only —
conversation history and process environment never go on disk.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from env.paths import STATES_DIR

if TYPE_CHECKING:
    from harness.config import HarnessConfig

MEMORY_VERSION = 1
MEMORY_WRITE_MODE = 0o600
DURABLE_KEYS = (
    "version",
    "player_name",
    "player_id",
    "play_time",
    "play_minutes",
    "rom",
    "notes",
    "plan",
    "factual_journal",
    "note_records",
    "notes_objective_key",
    "last_completed_objective",
    "steer_hint",
    "memory_turn",
    "breaker_evidence",
    "walls",
    "object_blockers",
    "world",
    "warps",
    "crossed_connections",
    "map_components",
    "tiles",
    "failed_gotos",
    "pending_goto",
    "circuit_breaker",
    "map_transitions",
    "route_loop",
    "macro_progress",
    "recent_events",
    "wild_battles",
    "recent_interactions",
    "open_interaction",
    "interaction_empty_streaks",
    "interaction_totals",
    "interaction_repeat",
    "last_ingame_save_unix",
    "meta",
    "goal",
)
TITLE_DEBUG_PLAYER_NAME = "NINTEN"
DEFAULT_MEMORY_INTERVAL_SEC = 30.0


def last_ingame_save_unix(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    stamp = float(value)
    return stamp if stamp > 0 else None


def play_time_minutes(value: Any) -> int | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    hours_text, minutes_text = value.split(":", 1)
    try:
        hours = int(hours_text)
        minutes = int(minutes_text)
    except ValueError:
        return None
    if hours < 0 or minutes < 0:
        return None
    return hours * 60 + minutes


def rom_stem(filename: str | None) -> str | None:
    if not filename:
        return None
    return Path(str(filename)).stem or None


def memory_path_for_config(
    config: HarnessConfig,
    rom_filename: str | None = None,
) -> Path:
    override = (config.memory_path or "").strip()
    sav = (config.sav_path or "").strip()
    memory_dir = (config.memory_dir or "").strip()
    loaded_stem = rom_stem(rom_filename)
    base_dir = Path(memory_dir) if memory_dir else (STATES_DIR / "shared")
    if sav and loaded_stem and Path(sav).stem != loaded_stem:
        return base_dir / f"agent-memory-{loaded_stem}.json"
    if override:
        return Path(override)
    if sav:
        return Path(sav + ".memory.json")
    if loaded_stem:
        return base_dir / f"agent-memory-{loaded_stem}.json"
    return base_dir / "agent-memory.json"


def memory_path_from_env(
    rom_filename: str | None = None,
    *,
    config: HarnessConfig | None = None,
) -> Path:
    """Configurable path; default next to the battery save, else states/shared/.

    When a battery save is configured but the loaded ROM stem does not match,
    keep that save's memory untouched and use a ROM-scoped shared file instead.
    """
    if config is not None:
        return memory_path_for_config(config, rom_filename)
    override = os.environ.get("POKEMON_AGENT_MEMORY_PATH", "").strip()
    sav = os.environ.get("POKEMON_SAV_PATH", "").strip()
    loaded_stem = rom_stem(rom_filename)
    if sav and loaded_stem and Path(sav).stem != loaded_stem:
        return STATES_DIR / "shared" / f"agent-memory-{loaded_stem}.json"
    if override:
        return Path(override)
    if sav:
        return Path(sav + ".memory.json")
    if loaded_stem:
        return STATES_DIR / "shared" / f"agent-memory-{loaded_stem}.json"
    return STATES_DIR / "shared" / "agent-memory.json"


def live_memory_path(committed: Path) -> Path:
    """Sidecar for in-session notes that may be ahead of the cartridge save."""
    return Path(str(committed) + ".live")


def identity_from_status(status: dict[str, Any], rom_filename: str | None = None) -> dict[str, Any]:
    name = status.get("player_name")
    player_id = status.get("player_id")
    play_time = status.get("play_time")
    return {
        "player_name": name if isinstance(name, str) and name else None,
        "player_id": player_id if isinstance(player_id, int) else None,
        "play_time": play_time if isinstance(play_time, str) and play_time else None,
        "play_minutes": play_time_minutes(play_time),
        "rom": rom_stem(rom_filename),
    }


def identity_ready(identity: dict[str, Any]) -> bool:
    """True once WRAM holds a real save identity, not the title debug name."""
    name = identity.get("player_name")
    if isinstance(name, str) and name and name != TITLE_DEBUG_PLAYER_NAME:
        return True
    play_minutes = identity.get("play_minutes")
    if isinstance(play_minutes, int) and play_minutes > 0:
        return True
    player_id = identity.get("player_id")
    return isinstance(player_id, int) and player_id > 0


def memory_mismatch_reason(stored: dict[str, Any], current: dict[str, Any]) -> str | None:
    """Why loaded memory must not be applied to the current save, or None."""
    stored_rom = stored.get("rom")
    current_rom = current.get("rom")
    if (
        isinstance(stored_rom, str)
        and stored_rom
        and isinstance(current_rom, str)
        and current_rom
        and stored_rom != current_rom
    ):
        return f"rom {stored_rom!r} != {current_rom!r}"

    stored_id = stored.get("player_id")
    current_id = current.get("player_id")
    if (
        isinstance(stored_id, int)
        and isinstance(current_id, int)
        and stored_id != current_id
    ):
        return f"player_id {stored_id} != {current_id}"

    stored_name = stored.get("player_name")
    current_name = current.get("player_name")
    if (
        isinstance(stored_name, str)
        and stored_name
        and stored_name != TITLE_DEBUG_PLAYER_NAME
        and isinstance(current_name, str)
        and current_name
        and current_name != TITLE_DEBUG_PLAYER_NAME
        and stored_name != current_name
    ):
        return f"player_name {stored_name!r} != {current_name!r}"

    stored_minutes = stored.get("play_minutes")
    if stored_minutes is None:
        stored_minutes = play_time_minutes(stored.get("play_time"))
    current_minutes = current.get("play_minutes")
    if current_minutes is None:
        current_minutes = play_time_minutes(current.get("play_time"))
    if (
        isinstance(stored_minutes, int)
        and isinstance(current_minutes, int)
        and stored_minutes > current_minutes
    ):
        return (
            f"play_time {stored.get('play_time')!r} is ahead of save "
            f"{current.get('play_time')!r}"
        )
    return None


def geography_mismatch_reason(stored: dict[str, Any], current: dict[str, Any]) -> str | None:
    """Why live geography must not be merged. Play time may be ahead of the save.

    Learned warps are ROM facts. A `.live` snapshot written after the last
    in-game save is expected to carry a later clock, and Continue may roll
    WRAM back to that save. Trainer and ROM identity still have to match.
    """
    stored_copy = dict(stored)
    current_copy = dict(current)
    for payload in (stored_copy, current_copy):
        payload.pop("play_time", None)
        payload.pop("play_minutes", None)
    return memory_mismatch_reason(stored_copy, current_copy)


def merge_learned_warps(
    committed: dict[str, Any],
    live: dict[str, Any],
) -> tuple[dict[str, Any], int]:
    """Keep committed warps and add keys that exist only in the live snapshot."""
    merged = dict(committed)
    added = 0
    for key, value in live.items():
        existing = merged.get(key)
        if existing is None:
            merged[key] = value
            added += 1
        elif (
            isinstance(existing, dict)
            and existing.get("inferred_return") is True
            and isinstance(value, dict)
            and not value.get("inferred_return")
        ):
            merged[key] = value
            added += 1
    return merged, added


def _dedupe_connection_tiles(raw: Any, max_tiles: int) -> list[list[int]]:
    if not isinstance(raw, list):
        return []
    tiles: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for item in raw:
        if (
            isinstance(item, (list, tuple))
            and len(item) >= 2
            and isinstance(item[0], int)
            and isinstance(item[1], int)
            and not isinstance(item[0], bool)
            and not isinstance(item[1], bool)
            and item[0] >= 0
            and item[1] >= 0
        ):
            coord = (item[0], item[1])
            if coord not in seen:
                seen.add(coord)
                tiles.append([coord[0], coord[1]])
                if len(tiles) >= max_tiles:
                    break
    return tiles


def merge_learned_connections(
    committed: dict[str, Any],
    live: dict[str, Any],
    *,
    max_tiles: int = 8,
) -> tuple[dict[str, Any], int]:
    """Keep committed crossed connections, add live-only keys, and merge new live tiles."""
    merged = {key: dict(val) if isinstance(val, dict) else val for key, val in committed.items()}
    added = 0
    for key, value in live.items():
        if key not in merged:
            if isinstance(value, dict):
                row = dict(value)
                live_tiles = _dedupe_connection_tiles(row.get("tiles"), max_tiles)
                if live_tiles:
                    row["tiles"] = live_tiles
                else:
                    row.pop("tiles", None)
                merged[key] = row
            else:
                merged[key] = value
            added += 1
            continue
        committed_entry = merged[key]
        if not (isinstance(committed_entry, dict) and isinstance(value, dict)):
            continue
        if committed_entry.get("map_id") != value.get("map_id"):
            continue
        existing_tiles = _dedupe_connection_tiles(committed_entry.get("tiles"), max_tiles)
        live_tiles = _dedupe_connection_tiles(value.get("tiles"), max_tiles)
        if not live_tiles:
            continue
        seen = {(t[0], t[1]) for t in existing_tiles}
        combined = list(existing_tiles)
        for tile in live_tiles:
            if len(combined) >= max_tiles:
                break
            coord = (tile[0], tile[1])
            if coord not in seen:
                seen.add(coord)
                combined.append(tile)
        if len(combined) > len(existing_tiles):
            updated = dict(committed_entry)
            updated["tiles"] = combined
            merged[key] = updated
            added += 1
    return merged, added


def _non_negative_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def durable_payload(
    history: dict[str, Any],
    *,
    identity: dict[str, Any],
    goal: str | None,
) -> dict[str, Any]:
    """Whitelist serialize_history fields that are safe to keep across restarts."""
    payload = {
        "version": MEMORY_VERSION,
        "player_name": identity.get("player_name"),
        "player_id": identity.get("player_id"),
        "play_time": identity.get("play_time"),
        "play_minutes": identity.get("play_minutes"),
        "rom": identity.get("rom"),
        "notes": str(history.get("notes") or ""),
        "plan": str(history.get("plan") or ""),
        "factual_journal": (
            history.get("factual_journal")
            if isinstance(history.get("factual_journal"), dict)
            else {}
        ),
        "note_records": (
            history.get("note_records")
            if isinstance(history.get("note_records"), list)
            else []
        ),
        "notes_objective_key": (
            history.get("notes_objective_key")
            if isinstance(history.get("notes_objective_key"), str)
            else ""
        ),
        "last_completed_objective": (
            history.get("last_completed_objective")
            if isinstance(history.get("last_completed_objective"), str)
            else ""
        ),
        "steer_hint": (
            history.get("steer_hint")
            if isinstance(history.get("steer_hint"), dict)
            else None
        ),
        "memory_turn": _non_negative_int(history.get("memory_turn")),
        "breaker_evidence": (
            history.get("breaker_evidence")
            if isinstance(history.get("breaker_evidence"), str)
            else ""
        ),
        "walls": history.get("walls") if isinstance(history.get("walls"), dict) else {},
        "object_blockers": (
            history.get("object_blockers")
            if isinstance(history.get("object_blockers"), dict)
            else {}
        ),
        "world": history.get("world") if isinstance(history.get("world"), dict) else {},
        "warps": history.get("warps") if isinstance(history.get("warps"), dict) else {},
        "crossed_connections": (
            history.get("crossed_connections")
            if isinstance(history.get("crossed_connections"), dict)
            else {}
        ),
        "map_components": (
            history.get("map_components")
            if isinstance(history.get("map_components"), dict)
            else {}
        ),
        "tiles": history.get("tiles") if isinstance(history.get("tiles"), dict) else {},
        "failed_gotos": (
            history.get("failed_gotos") if isinstance(history.get("failed_gotos"), list) else []
        ),
        "pending_goto": (
            history.get("pending_goto") if isinstance(history.get("pending_goto"), dict) else None
        ),
        "circuit_breaker": (
            history.get("circuit_breaker")
            if isinstance(history.get("circuit_breaker"), dict)
            else None
        ),
        "map_transitions": (
            history.get("map_transitions")
            if isinstance(history.get("map_transitions"), list)
            else []
        ),
        "route_loop": (
            history.get("route_loop") if isinstance(history.get("route_loop"), dict) else None
        ),
        "macro_progress": (
            history.get("macro_progress")
            if isinstance(history.get("macro_progress"), dict)
            else None
        ),
        "recent_events": (
            history.get("recent_events") if isinstance(history.get("recent_events"), list) else []
        ),
        "wild_battles": (
            history.get("wild_battles") if isinstance(history.get("wild_battles"), dict) else {}
        ),
        "recent_interactions": (
            history.get("recent_interactions")
            if isinstance(history.get("recent_interactions"), list)
            else []
        ),
        "open_interaction": (
            history.get("open_interaction")
            if isinstance(history.get("open_interaction"), dict)
            else None
        ),
        "interaction_empty_streaks": (
            history.get("interaction_empty_streaks")
            if isinstance(history.get("interaction_empty_streaks"), dict)
            else {}
        ),
        "interaction_totals": (
            history.get("interaction_totals")
            if isinstance(history.get("interaction_totals"), dict)
            else {}
        ),
        "interaction_repeat": (
            history.get("interaction_repeat")
            if isinstance(history.get("interaction_repeat"), dict)
            else None
        ),
        "last_ingame_save_unix": last_ingame_save_unix(history.get("last_ingame_save_unix")),
        "meta": history.get("meta") if isinstance(history.get("meta"), dict) else {},
        "goal": goal or "",
    }
    return {key: payload[key] for key in DURABLE_KEYS}


def history_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Subset restore_history understands. Conversation history is omitted."""
    return {
        "notes": str(payload.get("notes") or ""),
        "plan": str(payload.get("plan") or ""),
        "factual_journal": (
            payload.get("factual_journal")
            if isinstance(payload.get("factual_journal"), dict)
            else {}
        ),
        "note_records": (
            payload.get("note_records")
            if isinstance(payload.get("note_records"), list)
            else []
        ),
        "notes_objective_key": (
            payload.get("notes_objective_key")
            if isinstance(payload.get("notes_objective_key"), str)
            else ""
        ),
        "last_completed_objective": (
            payload.get("last_completed_objective")
            if isinstance(payload.get("last_completed_objective"), str)
            else ""
        ),
        "steer_hint": (
            payload.get("steer_hint")
            if isinstance(payload.get("steer_hint"), dict)
            else None
        ),
        "memory_turn": _non_negative_int(payload.get("memory_turn")),
        "breaker_evidence": (
            payload.get("breaker_evidence")
            if isinstance(payload.get("breaker_evidence"), str)
            else ""
        ),
        "walls": payload.get("walls") if isinstance(payload.get("walls"), dict) else {},
        "object_blockers": (
            payload.get("object_blockers")
            if isinstance(payload.get("object_blockers"), dict)
            else {}
        ),
        "world": payload.get("world") if isinstance(payload.get("world"), dict) else {},
        "warps": payload.get("warps") if isinstance(payload.get("warps"), dict) else {},
        "crossed_connections": (
            payload.get("crossed_connections")
            if isinstance(payload.get("crossed_connections"), dict)
            else {}
        ),
        "map_components": (
            payload.get("map_components")
            if isinstance(payload.get("map_components"), dict)
            else {}
        ),
        "tiles": payload.get("tiles") if isinstance(payload.get("tiles"), dict) else {},
        "failed_gotos": (
            payload.get("failed_gotos") if isinstance(payload.get("failed_gotos"), list) else []
        ),
        "pending_goto": (
            payload.get("pending_goto") if isinstance(payload.get("pending_goto"), dict) else None
        ),
        "circuit_breaker": (
            payload.get("circuit_breaker")
            if isinstance(payload.get("circuit_breaker"), dict)
            else None
        ),
        "map_transitions": (
            payload.get("map_transitions")
            if isinstance(payload.get("map_transitions"), list)
            else []
        ),
        "route_loop": (
            payload.get("route_loop") if isinstance(payload.get("route_loop"), dict) else None
        ),
        "macro_progress": (
            payload.get("macro_progress")
            if isinstance(payload.get("macro_progress"), dict)
            else None
        ),
        "recent_events": (
            payload.get("recent_events") if isinstance(payload.get("recent_events"), list) else []
        ),
        "wild_battles": (
            payload.get("wild_battles") if isinstance(payload.get("wild_battles"), dict) else {}
        ),
        "recent_interactions": (
            payload.get("recent_interactions")
            if isinstance(payload.get("recent_interactions"), list)
            else []
        ),
        "open_interaction": (
            payload.get("open_interaction")
            if isinstance(payload.get("open_interaction"), dict)
            else None
        ),
        "interaction_empty_streaks": (
            payload.get("interaction_empty_streaks")
            if isinstance(payload.get("interaction_empty_streaks"), dict)
            else {}
        ),
        "interaction_totals": (
            payload.get("interaction_totals")
            if isinstance(payload.get("interaction_totals"), dict)
            else {}
        ),
        "interaction_repeat": (
            payload.get("interaction_repeat")
            if isinstance(payload.get("interaction_repeat"), dict)
            else None
        ),
        "last_ingame_save_unix": last_ingame_save_unix(payload.get("last_ingame_save_unix")),
        "meta": payload.get("meta") if isinstance(payload.get("meta"), dict) else {},
    }


def load_memory_file(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return {key: raw[key] for key in DURABLE_KEYS if key in raw}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace `path` with JSON using a same-dir temp file, fsync, and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, MEMORY_WRITE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, MEMORY_WRITE_MODE)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
