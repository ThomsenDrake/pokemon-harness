"""Observation assembly, prompt text helpers, and read-only state inspection."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from env.sprites_gen1 import MAX_VISIBLE_OBJECTS, adjacent_direction, sprite_label
from env.text_gen1 import (
    classify_control,
    facing_name,
    in_front_target,
    text_box_open,
    two_option_menu_ready,
)
from harness.actions.navigation import (
    script_holds_movement,
    text_box_holds_control,
    warp_in_progress,
)
from harness.actions.pathfinding import (
    DELTA,
    MAX_VISIBLE_CUT_TREES,
    cut_tree_tile,
    object_on_tile,
    visible_cut_trees,
    warp_tiles,
)
from harness.actions.registry import (
    _BUTTON_RE,
    _NOTE_CALL_RE,
    _NOTE_KW_RE,
    _TEXT_TOOL_RE,
    _paren_args_at,
    _parse_note_text_args,
    parse_text_tool_call,
)
from harness.perception.events import (
    bag_counts,
    goto_history_outcome,
    interaction_held,
    overworld_control,
    target_identity,
)


_KNOWN_ROM_TITLES: dict[str, str] = {
    "pokemon blue": "Pokemon Blue",
    "pokeblue": "Pokemon Blue",
    "pokemon red": "Pokemon Red",
    "pokered": "Pokemon Red",
    "pokemon yellow": "Pokemon Yellow",
    "pokeyellow": "Pokemon Yellow",
    "pokemon fire": "Pokemon FireRed",
    "pokemon firered": "Pokemon FireRed",
    "pokefirered": "Pokemon FireRed",
    "pokemon leaf": "Pokemon LeafGreen",
    "pokemon leafgreen": "Pokemon LeafGreen",
    "pokeleafgreen": "Pokemon LeafGreen",
}


def format_rom_game_title(rom: Mapping[str, Any] | None) -> str | None:
    if not isinstance(rom, Mapping):
        return None
    raw_title = rom.get("title")
    if isinstance(raw_title, str):
        cleaned = " ".join(raw_title.strip().split())
        if cleaned:
            mapped = _KNOWN_ROM_TITLES.get(cleaned.lower())
            return mapped if mapped is not None else cleaned
    for key in ("filename", "path"):
        raw_name = rom.get(key)
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        stem = Path(raw_name.strip()).stem.lower()
        normalized = " ".join(stem.replace("-", " ").replace("_", " ").split())
        compact = normalized.replace(" ", "")
        mapped = _KNOWN_ROM_TITLES.get(normalized) or _KNOWN_ROM_TITLES.get(compact)
        if mapped is not None:
            return mapped
    return None


def strip_image_urls(value: Any) -> Any:
    if isinstance(value, list):
        return [strip_image_urls(item) for item in value]
    if isinstance(value, dict):
        return {
            k: (
                "<image>"
                if k == "url" and isinstance(v, str) and v.startswith("data:image/")
                else strip_image_urls(v)
            )
            for k, v in value.items()
        }
    return value


def story_progress_line(status: Mapping[str, Any]) -> str | None:
    story = status.get("story")
    if not isinstance(story, dict):
        return None
    starter = "yes" if story.get("got_starter") else "no"
    parcel = story.get("oaks_parcel") or "none"
    pokedex = "yes" if story.get("got_pokedex") else "no"
    gyms = story.get("gyms_beaten") or status.get("badges") or []
    gym_text = ", ".join(str(name) for name in gyms) if gyms else "none"
    return (
        f"STORY: starter {starter}; parcel {parcel}; pokedex {pokedex}; "
        f"gyms {gym_text}"
    )


def _is_ghost_party_entry(mon: Any) -> bool:
    if not isinstance(mon, Mapping):
        return True
    level = mon.get("level")
    max_hp = mon.get("max_hp")
    if (level or 0) != 0 or (max_hp or 0) != 0:
        return False
    species = mon.get("species")
    if species is None:
        nick = mon.get("nickname")
        return (
            nick is None
            or nick == 0
            or (isinstance(nick, str) and nick.strip() in {"", "#0", "0"})
        )
    return species == 0 or (
        isinstance(species, str) and species.strip() in {"", "#0", "0"}
    )


def format_moves(moves: list[Any]) -> str:
    parts: list[str] = []
    for move in moves:
        if not isinstance(move, dict):
            continue
        slot = move.get("slot")
        name = move.get("name")
        pp = move.get("pp")
        max_pp = move.get("max_pp")
        if isinstance(max_pp, int):
            parts.append(f"slot {slot}: {name} {pp}/{max_pp} PP")
        else:
            parts.append(f"slot {slot}: {name} {pp} PP")
    return ", ".join(parts)


def format_bag_line(status: Mapping[str, Any]) -> str | None:
    pc_count = status.get("pc_item_count")
    pc_suffix = f"PC items: {pc_count}" if isinstance(pc_count, int) else None
    if status.get("bag_readable") is False:
        return pc_suffix
    bag = status.get("bag")
    if not isinstance(bag, list):
        key_items = status.get("key_items") or []
        if key_items:
            return "KEY ITEMS: " + ", ".join(str(name) for name in key_items)
        return pc_suffix
    parts: list[str] = []
    for item in bag:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "?")
        quantity = item.get("quantity")
        qty = quantity if isinstance(quantity, int) else 1
        if item.get("key_item"):
            parts.append(f"{name} (key)" if qty == 1 else f"{name} x{qty} (key)")
        else:
            parts.append(f"{name} x{qty}")
    line = "BAG: " + (", ".join(parts) if parts else "empty")
    if pc_suffix:
        line += f" | {pc_suffix}"
    return line


def sprite_observation_label(obj: Mapping[str, Any]) -> str:
    name = obj.get("sprite_name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    sprite_id = obj.get("sprite_id")
    if isinstance(sprite_id, int):
        return sprite_label(sprite_id)
    return "object"


def _active_battle_mon_alive(status: Mapping[str, Any]) -> bool:
    battle = status.get("battle")
    if not isinstance(battle, Mapping):
        return False
    mine = battle.get("my")
    if not isinstance(mine, Mapping):
        return False
    hp = mine.get("hp")
    return isinstance(hp, int) and hp > 0


def format_active_menu_line(
    menu: Mapping[str, Any] | None,
    *,
    in_battle: bool = False,
    active_battle_mon_alive: bool | None = None,
) -> str | None:
    if not isinstance(menu, Mapping):
        return None
    kind = str(menu.get("kind") or "menu").strip() or "menu"
    raw_cursor = menu.get("cursor")
    cursor = raw_cursor if isinstance(raw_cursor, int) else 0
    selected = str(menu.get("selected") or "").strip()
    raw_items = menu.get("items")
    items = (
        [str(item).strip() for item in raw_items if isinstance(item, str) and item.strip()]
        if isinstance(raw_items, list)
        else []
    )
    scroll = menu.get("scroll_offset")
    cursor_part = f'cursor={cursor} ("{selected}")' if selected else f"cursor={cursor}"
    parts = [cursor_part]
    if isinstance(scroll, int):
        parts.append(f"scroll={scroll}")
    if items:
        shown = ", ".join(items[:8])
        if len(items) > 8:
            shown += ", ..."
        parts.append(f"items: {shown}")
    if kind == "yes_no":
        return (
            "ACTIVE MENU (yes_no, awaiting choice): "
            + " | ".join(parts)
            + " — UP/DOWN moves cursor, A confirms highlighted, B cancels"
        )
    if kind == "party" and in_battle and active_battle_mon_alive is True:
        return (
            "ACTIVE MENU (party): "
            + " | ".join(parts)
            + " — B cancels and keeps active Pokemon"
        )
    return f"ACTIVE MENU ({kind}): " + " | ".join(parts)


def _object_reachable(
    ox: int,
    oy: int,
    reachable: set[tuple[int, int]] | frozenset[tuple[int, int]] | None,
) -> bool:
    if reachable is None:
        return True
    if (ox, oy) in reachable:
        return True
    return any((ox + dx, oy + dy) in reachable for dx, dy in DELTA.values())


def format_visible_objects(
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    *,
    include_cut_trees: bool = False,
    reachable: set[tuple[int, int]] | frozenset[tuple[int, int]] | None = None,
) -> list[str]:
    lines: list[str] = []
    seen_tiles: set[tuple[int, int]] = set()
    raw = status.get("objects")
    objects: list[dict[str, Any]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            ox, oy = item.get("x"), item.get("y")
            if isinstance(ox, int) and isinstance(oy, int):
                objects.append(item)
    if isinstance(x, int) and isinstance(y, int):
        objects.sort(
            key=lambda obj: (
                0 if _object_reachable(int(obj["x"]), int(obj["y"]), reachable) else 1,
                abs(int(obj["x"]) - x) + abs(int(obj["y"]) - y),
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    else:
        objects.sort(
            key=lambda obj: (
                0 if _object_reachable(int(obj["x"]), int(obj["y"]), reachable) else 1,
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    for obj in objects[:MAX_VISIBLE_OBJECTS]:
        motion = "stationary" if obj.get("stationary") else "moving"
        ox, oy = int(obj["x"]), int(obj["y"])
        seen_tiles.add((ox, oy))
        line = f"- {sprite_observation_label(obj)} at ({ox},{oy}), {motion}"
        direction = adjacent_direction(x, y, ox, oy)
        if direction:
            line += f", adjacent {direction}"
        if not _object_reachable(ox, oy, reachable):
            line += ", not reachable from here"
        lines.append(line)
    raw_bg = status.get("bg_objects")
    bg_objects: list[dict[str, Any]] = []
    if isinstance(raw_bg, list):
        for item in raw_bg:
            if not isinstance(item, dict):
                continue
            bx, by = item.get("x"), item.get("y")
            if isinstance(bx, int) and isinstance(by, int):
                if include_cut_trees and item.get("kind") in {"cut_tree", "bush"}:
                    continue
                bg_objects.append(item)
    if isinstance(x, int) and isinstance(y, int):
        bg_objects.sort(
            key=lambda obj: (
                0 if _object_reachable(int(obj["x"]), int(obj["y"]), reachable) else 1,
                abs(int(obj["x"]) - x) + abs(int(obj["y"]) - y),
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    else:
        bg_objects.sort(
            key=lambda obj: (
                0 if _object_reachable(int(obj["x"]), int(obj["y"]), reachable) else 1,
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    for obj in bg_objects[:MAX_VISIBLE_OBJECTS]:
        kind = obj.get("kind")
        if kind not in {"sign", "PC/computer", "bookshelf", "interactable", "exit"}:
            kind = "interactable"
        bx, by = int(obj["x"]), int(obj["y"])
        seen_tiles.add((bx, by))
        line = f"- {kind} at ({bx},{by})"
        direction = adjacent_direction(x, y, bx, by)
        if direction:
            line += f", adjacent {direction}"
        if not _object_reachable(bx, by, reachable):
            line += ", not reachable from here"
        lines.append(line)
    if include_cut_trees:
        warps = warp_tiles(status)
        if reachable is not None:
            raw_trees = visible_cut_trees(status, x, y, cap=64)
            trees = sorted(
                raw_trees,
                key=lambda tile: (0 if _object_reachable(tile[0], tile[1], reachable) else 1),
            )[:MAX_VISIBLE_CUT_TREES]
        else:
            trees = visible_cut_trees(status, x, y)
        for tx, ty in trees:
            if (tx, ty) in seen_tiles or (tx, ty) in warps:
                continue
            seen_tiles.add((tx, ty))
            line = f"- cuttable tree at ({tx},{ty})"
            direction = adjacent_direction(x, y, tx, ty)
            if direction:
                line += f", adjacent {direction}"
            if not _object_reachable(tx, ty, reachable):
                line += ", not reachable from here"
            lines.append(line)
    return lines


def format_observation_brief(
    state: Mapping[str, Any], status: Mapping[str, Any] | None = None
) -> str:
    live = state.get("status") or status or {}
    pokemon = state.get("pokemon") or {}
    battle = live.get("battle")
    battle_part = f" BATTLE vs {battle.get('enemy_species')}" if battle else ""
    map_name = live.get("map_name") or (status or {}).get("map_name")
    return f"{map_name} ({pokemon.get('x')},{pokemon.get('y')}){battle_part}"


def format_history_action_summary(
    actions: list[dict[str, Any]],
    *,
    goto_outcome_fn: Callable[[dict[str, Any]], str] = goto_history_outcome,
) -> str:
    parts: list[str] = []
    for action in actions:
        call = (
            f"{action['tool']}({json.dumps(action['args'], separators=(',', ':'))[1:-1]})"
        )
        result = action.get("result") or {}
        if result.get("error") is not None:
            parts.append(f"{call} ERROR:{result['error']}")
            continue
        if result.get("status") == "in_transition":
            phase = result.get("phase") or "battle"
            parts.append(f"{call} -> in_transition({phase})")
            continue
        if result.get("status") == "yes_no" or result.get("phase") == "yes_no":
            parts.append(f"{call} -> yes_no")
            continue
        pos = result.get("position") or result.get("to") or {}
        bits: list[str] = []
        if action.get("tool") == "goto":
            outcome = goto_outcome_fn(result)
            if outcome:
                bits.append(outcome)
        if pos:
            bits.append(f"{pos.get('map_name')} ({pos.get('x')},{pos.get('y')})")
        if action.get("tool") != "goto" and result.get("entered_new_map"):
            bits.append("map changed")
        if result.get("moved") is False:
            bits.append("blocked")
        outcome = result.get("outcome")
        if isinstance(outcome, str) and outcome:
            bits.append(outcome)
        elif action.get("tool") == "run_away" and result.get("escaped") is True:
            bits.append("escaped")
        elif action.get("tool") == "run_away" and result.get("escaped") is False:
            bits.append("not escaped")
        elif result.get("battle_over"):
            bits.append("battle over")
        parts.append(f"{call} -> {', '.join(bits)}" if bits else call)
    return "; ".join(parts) or "(no action)"


def resolve_control(
    status: Mapping[str, Any], pokemon: Mapping[str, Any]
) -> str | None:
    raw = status.get("control")
    if isinstance(raw, str) and raw:
        return raw
    return classify_control(dict(pokemon), dict(status))


def _non_cut_bg_object_on_tile(
    status: Mapping[str, Any], tx: int, ty: int
) -> bool:
    raw_bg = status.get("bg_objects")
    if not isinstance(raw_bg, list):
        return False
    for item in raw_bg:
        if not isinstance(item, dict):
            continue
        if item.get("x") == tx and item.get("y") == ty:
            if item.get("kind") not in {"cut_tree", "bush"}:
                return True
    return False


def resolve_in_front(
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    facing: str | None,
    *,
    include_cut_trees: bool = False,
) -> str | None:
    raw = status.get("in_front")
    if isinstance(raw, str) and raw:
        front: str | None = raw
    else:
        objects = status.get("objects") if isinstance(status.get("objects"), list) else []
        bg_objects = (
            status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else []
        )
        front = in_front_target(
            x=x,
            y=y,
            facing=facing,
            objects=objects,
            bg_objects=bg_objects,
        )
    if (
        include_cut_trees
        and isinstance(x, int)
        and isinstance(y, int)
        and facing in DELTA
    ):
        dx, dy = DELTA[facing]
        fx, fy = x + dx, y + dy
        if (
            front
            in {
                f"tile ({fx},{fy})",
                f"cut_tree at ({fx},{fy})",
                f"bush at ({fx},{fy})",
            }
            and object_on_tile(status, (fx, fy)) is None
            and not _non_cut_bg_object_on_tile(status, fx, fy)
            and (fx, fy) not in warp_tiles(status)
            and cut_tree_tile(status, fx, fy)
        ):
            return f"cuttable tree at ({fx},{fy})"
    return front


def build_perception_log_fields(
    state: Mapping[str, Any],
    status: Mapping[str, Any],
    last_input_line: str | None = None,
    *,
    include_cut_trees: bool = False,
) -> dict[str, Any]:
    pokemon = state.get("pokemon") or {}
    live = state.get("status") or status
    control = resolve_control(live, pokemon)
    facing = facing_name(pokemon.get("facing"))
    fields: dict[str, Any] = {}
    if control:
        fields["control"] = control
    if facing:
        fields["facing"] = facing
    front = live.get("in_front")
    if include_cut_trees and isinstance(front, str) and front:
        resolved = resolve_in_front(
            live,
            pokemon.get("x"),
            pokemon.get("y"),
            facing,
            include_cut_trees=True,
        )
        if isinstance(resolved, str) and resolved:
            front = resolved
    if isinstance(front, str) and front:
        fields["in_front"] = front
    screen_text = live.get("screen_text")
    if isinstance(screen_text, str) and screen_text:
        fields["screen_text"] = screen_text
    menu = live.get("menu")
    if isinstance(menu, Mapping) and menu:
        fields["menu"] = dict(menu)
    if last_input_line:
        fields["last_input"] = last_input_line
    return fields


def build_perception_snapshot(
    state: Mapping[str, Any],
    *,
    objective: Any = None,
    fallback_objective_key: str = "",
    include_cut_trees: bool = False,
) -> dict[str, Any]:
    status = state.get("status") or {}
    pokemon = state.get("pokemon") or {}
    control = resolve_control(status, pokemon)
    text = status.get("screen_text")
    raw_battle = status.get("battle")
    battle: dict[str, Any] = raw_battle if isinstance(raw_battle, dict) else {}
    raw_mine = battle.get("my")
    mine: dict[str, Any] = raw_mine if isinstance(raw_mine, dict) else {}
    raw_moves = mine.get("moves")
    moves: list[Any] = raw_moves if isinstance(raw_moves, list) else []
    move_pp = tuple(
        (entry.get("slot"), entry.get("pp"))
        for entry in moves
        if isinstance(entry, dict)
    )
    facing = facing_name(pokemon.get("facing"))
    objects = status.get("objects") if isinstance(status.get("objects"), list) else []
    bg_objects = (
        status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else []
    )
    front = resolve_in_front(
        status,
        pokemon.get("x"),
        pokemon.get("y"),
        facing,
        include_cut_trees=include_cut_trees,
    )
    front_id = (
        status.get("in_front_id") if isinstance(status.get("in_front_id"), str) else ""
    )
    if not front_id:
        front_id = target_identity(front, objects, bg_objects)
    objective_key = ""
    objective_bits = 0
    if objective is not None:
        objective_key = str(getattr(objective, "key", "") or "")
        bits = getattr(objective, "bits", 0)
        objective_bits = bits if isinstance(bits, int) else 0
    elif fallback_objective_key:
        objective_key = fallback_objective_key
    event_bits = status.get("event_bits")
    return {
        "map_id": status.get("map_id", pokemon.get("map_id")),
        "map_name": status.get("map_name"),
        "x": pokemon.get("x"),
        "y": pokemon.get("y"),
        "facing": facing,
        "in_front": front if isinstance(front, str) else "",
        "in_front_id": front_id,
        "control": control,
        "dialogue": (control == "DIALOGUE") if control else text_box_open(pokemon),
        "menu": control == "MENU",
        "battle": bool(
            status.get("battle") or pokemon.get("in_battle") or control == "BATTLE"
        ),
        "screen_text": text.strip() if isinstance(text, str) else "",
        "enemy_hp": battle.get("enemy_hp"),
        "my_hp": mine.get("hp"),
        "move_pp": move_pp,
        "bag": bag_counts(status),
        "event_bits": event_bits if isinstance(event_bits, str) else "",
        "objective_key": objective_key,
        "objective_bits": objective_bits,
    }


@dataclass(frozen=True)
class ObserverEnv:
    state: Callable[[], dict[str, Any]] = lambda: {}
    sync_object_blockers: Callable[[dict[str, Any]], None] = lambda _status: None
    record_recent_events: Callable[[dict[str, Any], Any, Any], None] = (
        lambda _status, _x, _y: None
    )
    perception_lines: (
        Callable[[dict[str, Any], dict[str, Any], Any, Any], list[str]] | None
    ) = None
    objective: Callable[[dict[str, Any]], Any] = lambda _status: None
    select_objective: Callable[[dict[str, Any]], Any] = lambda _status: None
    guidance_mode: Callable[[], str] = lambda: "walkthrough"
    current_objective_key: Callable[[dict[str, Any]], str] = lambda _status: "goal"
    notes_objective_key: Callable[[], str] = lambda: ""
    sync_memory_lifecycle: Callable[[str, dict[str, Any], Any], None] = (
        lambda _key, _status, _obj: None
    )
    format_steer_observation: Callable[[list[str] | None], str] = lambda _steer: ""
    observation_save_hints: Callable[[dict[str, Any]], list[str]] = lambda _state: []
    input_locked: Callable[[], bool] = lambda: False
    two_option_menu_ready: Callable[[dict[str, Any]], bool] = lambda _pokemon: False
    nav_result: Callable[[dict[str, Any], Any, Any], dict[str, Any] | None] = (
        lambda _status, _x, _y: None
    )
    observe_current_component: Callable[
        [dict[str, Any], Any, Any, Mapping[str, Any] | None], Any
    ] = lambda _status, _x, _y, _pokemon=None: None
    format_exits: Callable[
        [dict[str, Any], Any, Any, list[dict[str, Any]]], list[str]
    ] = lambda _status, _x, _y, _exits: []
    format_area_exits: Callable[
        [dict[str, Any], Any, Any, list[dict[str, Any]], dict[str, str]], str
    ] = lambda _status, _x, _y, _exits, _conns: ""
    format_connections: Callable[
        [dict[str, Any], Any, Any, dict[str, str]], list[str]
    ] = lambda _status, _x, _y, _conns: []
    format_tall_grass: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    reachability_event: Callable[
        [dict[str, Any], Any, Any, dict[str, Any]], dict[str, Any]
    ] = lambda _status, _x, _y, _nav: {}
    emit_safe: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    format_visible_objects: (
        Callable[[dict[str, Any], Any, Any], list[str]] | None
    ) = None
    format_puzzle_state: Callable[[dict[str, Any], dict[str, Any]], str | None] = (
        lambda _state, _status: None
    )
    format_failed_gotos: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    format_pending_goto: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    format_visited_maps: Callable[[dict[str, Any]], str] = lambda _status: ""
    format_explored: Callable[[dict[str, Any], Any, Any], list[str]] = (
        lambda _status, _x, _y: []
    )
    nearby_walls: Callable[[dict[str, Any], Any, Any, Any], list[str]] = (
        lambda _status, _map_id, _x, _y: []
    )
    loop_count_paused: Callable[[dict[str, Any]], bool] = lambda _status: False
    is_looping: Callable[[Any, Any, Any], bool] = lambda _map_id, _x, _y: False
    increment_loop_streak: Callable[[], None] = lambda: None
    reset_loop_streak: Callable[[], None] = lambda: None
    format_stall_telemetry: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    update_unchanged_map_stall: Callable[[dict[str, Any]], int] = (
        lambda _status: 0
    )
    is_unchanged_map_stalled: Callable[[], bool] = lambda: False
    format_unchanged_map_stall_telemetry: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    update_macro_progress: Callable[[dict[str, Any]], int] = (
        lambda _status: 0
    )
    is_macro_progress_stalled: Callable[[], bool] = lambda: False
    format_macro_progress_stall_telemetry: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    format_circuit_breaker: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    breaker_evidence: Callable[[], str] = lambda: ""
    format_route_loop: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    format_recent_events: Callable[[dict[str, Any]], list[str]] = lambda _status: []
    observe_factual_journal: Callable[[dict[str, Any], dict[str, Any]], Any] = (
        lambda _status, _pokemon: None
    )
    format_factual_journal: Callable[[], str] = lambda: ""
    format_plan: Callable[[], str] = lambda: ""
    format_notes: Callable[[], str] = lambda: ""
    render_guidance: Callable[[dict[str, Any], Any], str] = (
        lambda _status, _obj: ""
    )
    last_input_line: Callable[[], str | None] = lambda: None
    format_interaction_lines: Callable[[], list[str]] = lambda: []
    format_interaction_lines_for_map: Callable[[Any], list[str]] | None = None
    goto_history_outcome: Callable[[dict[str, Any]], str] = goto_history_outcome
    include_cut_trees: Callable[[], bool] = lambda: False


class ObservationBuilder:
    """Assembles Gym Agent text observations, perception snapshots, and history lines."""

    def __init__(self, env: ObserverEnv | None = None) -> None:
        self._env = env if env is not None else ObserverEnv()

    def status(self) -> dict[str, Any]:
        return self._env.state().get("status") or {}

    def position(
        self, status: dict[str, Any] | None = None
    ) -> tuple[int | None, int | None]:
        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        return pokemon.get("x"), pokemon.get("y")

    def pokemon_labels(
        self, snapshot: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return snapshot if snapshot is not None else (self._env.state().get("pokemon") or {})

    def perception_lines(
        self,
        status: dict[str, Any],
        pokemon: dict[str, Any],
        x: Any,
        y: Any,
    ) -> list[str]:
        lines: list[str] = []
        control = resolve_control(status, pokemon)
        if control:
            lines.append(f"CONTROL: {control}")
        facing = facing_name(pokemon.get("facing"))
        if facing:
            front = resolve_in_front(
                status,
                x,
                y,
                facing,
                include_cut_trees=self._env.include_cut_trees(),
            )
            if front:
                lines.append(f"FACING: {facing} | IN FRONT: {front}")
            else:
                lines.append(f"FACING: {facing}")
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text.strip():
            lines.append(f'ON-SCREEN TEXT: "{screen_text.strip()}"')
        menu = status.get("menu")
        if isinstance(menu, Mapping) and (
            control in {"MENU", "BATTLE"}
            or menu.get("kind") == "yes_no"
            or two_option_menu_ready(dict(pokemon))
        ):
            in_battle = (
                control == "BATTLE"
                or bool(status.get("battle"))
                or bool(pokemon.get("in_battle"))
            )
            menu_line = format_active_menu_line(
                menu,
                in_battle=in_battle,
                active_battle_mon_alive=_active_battle_mon_alive(status)
                if in_battle
                else None,
            )
            if menu_line:
                lines.append(menu_line)
        last_input = self._env.last_input_line()
        if last_input:
            lines.append(last_input)
        if self._env.format_interaction_lines_for_map is not None:
            lines.extend(
                self._env.format_interaction_lines_for_map(status.get("map_id"))
            )
        else:
            lines.extend(self._env.format_interaction_lines())
        return lines

    def perception_log_fields(self, status: dict[str, Any]) -> dict[str, Any]:
        return build_perception_log_fields(
            self._env.state(),
            status,
            self._env.last_input_line(),
            include_cut_trees=self._env.include_cut_trees(),
        )

    def perception_snapshot(self) -> dict[str, Any]:
        state = self._env.state()
        status = state.get("status") or {}
        try:
            objective = self._env.objective(status)
        except Exception:
            objective = None
        return build_perception_snapshot(
            state,
            objective=objective,
            fallback_objective_key=self._env.notes_objective_key(),
            include_cut_trees=self._env.include_cut_trees(),
        )

    def observation_text(
        self, status: dict[str, Any], steer: list[str] | None = None
    ) -> str:
        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        map_id = status.get("map_id")
        x, y = pokemon.get("x"), pokemon.get("y")
        self._env.sync_object_blockers(status)
        self._env.record_recent_events(status, x, y)
        self._env.observe_factual_journal(status, pokemon)
        guidance_mode = self._env.guidance_mode()
        lines: list[str] = []
        if guidance_mode == "none":
            game_title = format_rom_game_title(
                state.get("rom") if isinstance(state.get("rom"), Mapping) else None
            )
            if game_title:
                lines.append(f"GAME: {game_title}")
        lines.append(
            f"LOCATION: {status.get('map_name') or f'map {map_id}'} (map {map_id}), position ({x},{y})"
        )
        perception_fn = self._env.perception_lines or self.perception_lines
        lines.extend(perception_fn(status, pokemon, x, y))
        current_objective = self._env.objective(status)
        lifecycle_objective: Any = current_objective
        if lifecycle_objective is None and guidance_mode != "walkthrough":
            lifecycle_objective = self._env.select_objective(status)
        lifecycle_key = (
            getattr(lifecycle_objective, "key", None)
            if lifecycle_objective is not None
            else None
        )
        objective_key = (
            str(lifecycle_key)
            if isinstance(lifecycle_key, str) and lifecycle_key
            else self._env.current_objective_key(status)
        )
        self._env.sync_memory_lifecycle(objective_key, status, lifecycle_objective)
        steer_line = self._env.format_steer_observation(steer)
        if steer_line:
            lines.append(steer_line)
        party = status.get("party") or []
        visible_party = [mon for mon in party if not _is_ghost_party_entry(mon)]
        if visible_party:
            for mon in visible_party:
                moves = format_moves(mon.get("moves") or [])
                flag = f" [{mon['status']}]" if mon.get("status") else ""
                lines.append(
                    f"PARTY {mon['slot']}: {mon['nickname']} Lv{mon['level']} "
                    f"{mon['hp']}/{mon['max_hp']}HP{flag} — {moves or 'no moves'}"
                )
        else:
            lines.append("PARTY: none yet")
        lines.append(
            f"MONEY: ₽{status.get('money')} | BADGES: {', '.join(status.get('badges') or []) or 'none'}"
        )
        story_line = story_progress_line(status)
        if story_line:
            lines.append(story_line)
        bag_line = format_bag_line(status)
        if bag_line:
            lines.append(bag_line)
        if guidance_mode != "none":
            lines.extend(self._env.observation_save_hints(state))
        if self._env.input_locked():
            if guidance_mode == "none":
                lines.append(
                    "INPUT LOCKED: game script currently holds movement control."
                )
            else:
                lines.append(
                    "!! CUTSCENE / SCRIPTED SCENE ACTIVE: movement is locked by the game. "
                    'Use press(["A","A","A"]) to advance — do NOT try to move.'
                )
        battle = status.get("battle")
        if battle:
            enemy = (
                f"{battle.get('enemy_species')} Lv{battle.get('enemy_level')} "
                f"{battle.get('enemy_hp')}/{battle.get('enemy_max_hp')}HP"
            )
            battle_kind = str(battle.get("kind") or "wild").upper()
            raw_mine = battle.get("my")
            mine = raw_mine if isinstance(raw_mine, Mapping) else {}
            my_species = mine.get("species")
            my_hp = mine.get("hp")
            my_max_hp = mine.get("max_hp")
            if my_species is not None and my_hp is not None and my_max_hp is not None:
                my_moves = format_moves(mine.get("moves") or [])
                lines.append(
                    f"** IN {battle_kind} BATTLE ** enemy {enemy} | "
                    f"your {my_species} {my_hp}/{my_max_hp}HP — moves: {my_moves}"
                )
            else:
                lead = next(
                    (
                        mon
                        for mon in party
                        if isinstance(mon, Mapping)
                        and (mon.get("level") or 0) >= 1
                        and (mon.get("hp") or 0) > 0
                    ),
                    None,
                )
                if lead is not None:
                    lead_name = lead.get("nickname") or lead.get("species") or "lead"
                    lead_level = lead.get("level")
                    lead_hp = lead.get("hp")
                    lead_max_hp = lead.get("max_hp")
                    if (
                        lead_level is not None
                        and lead_hp is not None
                        and lead_max_hp is not None
                    ):
                        lead_desc = (
                            f"{lead_name} Lv{lead_level} {lead_hp}/{lead_max_hp}HP"
                        )
                    else:
                        lead_desc = str(lead_name)
                    lines.append(
                        f"** IN {battle_kind} BATTLE ** enemy {enemy} | "
                        f"your (sending out lead: {lead_desc})"
                    )
                else:
                    lines.append(f"** IN {battle_kind} BATTLE ** enemy {enemy}")
        if self._env.two_option_menu_ready(pokemon):
            lines.append("MENU: yes_no")
        exits = status.get("exits") or []
        conns = status.get("connections") or {}
        if exits or conns:
            self._env.observe_current_component(status, x, y, pokemon)
        nav = self._env.nav_result(status, x, y)
        if exits:
            lines.append(
                "EXITS on this map: "
                + "; ".join(self._env.format_exits(status, x, y, exits))
            )
            area_exits = self._env.format_area_exits(status, x, y, exits, conns)
            if area_exits:
                lines.append(area_exits)
        if conns:
            lines.append(
                "CONNECTIONS: "
                + ", ".join(self._env.format_connections(status, x, y, conns))
            )
        control = resolve_control(status, pokemon)
        if (
            guidance_mode == "none"
            and control == "OVERWORLD"
            and not battle
            and not pokemon.get("in_battle")
        ):
            tall_grass_line = self._env.format_tall_grass(status, x, y)
            if tall_grass_line:
                lines.append(tall_grass_line)
        if nav is not None:
            self._env.emit_safe(
                "reachability", self._env.reachability_event(status, x, y, nav)
            )
        if self._env.format_visible_objects is not None:
            object_lines = self._env.format_visible_objects(status, x, y)
        else:
            object_lines = format_visible_objects(
                status, x, y, include_cut_trees=self._env.include_cut_trees()
            )
        if object_lines:
            lines.append("VISIBLE OBJECTS:")
            lines.extend(object_lines)
        puzzle_line = self._env.format_puzzle_state(state, status)
        if puzzle_line:
            lines.append(puzzle_line)
        failed_gotos = self._env.format_failed_gotos(status, x, y)
        if failed_gotos:
            lines.append(failed_gotos)
        pending_goto = self._env.format_pending_goto(status, x, y)
        if pending_goto:
            lines.append(pending_goto)
        visited_line = self._env.format_visited_maps(status)
        if visited_line:
            lines.append(visited_line)
        lines.extend(self._env.format_explored(status, x, y))
        walls = self._env.nearby_walls(status, map_id, x, y)
        if walls:
            lines.append(f"KNOWN WALLS (from failed moves): {'; '.join(walls)}")
        if guidance_mode == "none":
            self._env.update_unchanged_map_stall(status)
            self._env.update_macro_progress(status)
        emitted_stall_telemetry = False
        if not self._env.loop_count_paused(status):
            if self._env.is_looping(map_id, x, y):
                self._env.increment_loop_streak()
                if guidance_mode == "none":
                    stall_line = self._env.format_stall_telemetry(status, x, y)
                    if not stall_line:
                        place = status.get("map_name") or f"map {map_id}"
                        stall_line = (
                            f"STALL TELEMETRY: {place} (map {map_id}) at ({x},{y}) | "
                            "position remained within 2 tiles over recent turns"
                        )
                    lines.append(stall_line)
                    emitted_stall_telemetry = True
                else:
                    lines.append(
                        "!! LOOP DETECTED: you have hovered around this spot for many turns. "
                        "Stop oscillating. Pick a direction toward the current objective, "
                        "commit to 4+ steps, and do not re-enter a door you just left."
                    )
            else:
                self._env.reset_loop_streak()
        breaker_line = self._env.format_circuit_breaker(status, x, y)
        if breaker_line:
            if guidance_mode == "none" and not emitted_stall_telemetry:
                stall_line = self._env.format_stall_telemetry(status, x, y)
                if stall_line:
                    lines.append(stall_line)
                    emitted_stall_telemetry = True
            lines.append(breaker_line)
            evidence = self._env.breaker_evidence()
            if evidence:
                lines.append(evidence)
        if (
            guidance_mode == "none"
            and not emitted_stall_telemetry
            and not status.get("battle")
            and self._env.is_unchanged_map_stalled()
        ):
            unchanged_stall = self._env.format_unchanged_map_stall_telemetry(
                status, x, y
            )
            if unchanged_stall:
                lines.append(unchanged_stall)
                emitted_stall_telemetry = True
        if (
            guidance_mode == "none"
            and not emitted_stall_telemetry
            and not status.get("battle")
            and self._env.is_macro_progress_stalled()
        ):
            macro_stall = self._env.format_macro_progress_stall_telemetry(
                status, x, y
            )
            if macro_stall:
                lines.append(macro_stall)
                emitted_stall_telemetry = True
        route_loop_line = self._env.format_route_loop(status, x, y)
        if route_loop_line:
            lines.append(route_loop_line)
        event_lines = self._env.format_recent_events(status)
        if event_lines:
            lines.append("RECENT EVENTS:")
            lines.extend(event_lines)
        facts_block = self._env.format_factual_journal()
        if facts_block:
            lines.append(facts_block)
        plan_line = self._env.format_plan()
        if plan_line:
            lines.append(plan_line)
        notes_block = self._env.format_notes()
        if notes_block:
            lines.append(notes_block)
        guidance_text = self._env.render_guidance(status, current_objective)
        if guidance_text:
            lines.append(guidance_text)
        return "\n".join(lines)

    def observation_brief(self, status: dict[str, Any] | None = None) -> str:
        return format_observation_brief(self._env.state(), status)

    def history_action_summary(self, actions: list[dict[str, Any]]) -> str:
        return format_history_action_summary(
            actions,
            goto_outcome_fn=self._env.goto_history_outcome,
        )


__all__ = [
    "ObservationBuilder",
    "ObserverEnv",
    "build_perception_log_fields",
    "build_perception_snapshot",
    "format_active_menu_line",
    "format_bag_line",
    "format_history_action_summary",
    "format_moves",
    "format_observation_brief",
    "format_rom_game_title",
    "format_visible_objects",
    "goto_history_outcome",
    "interaction_held",
    "overworld_control",
    "parse_text_tool_call",
    "resolve_control",
    "resolve_in_front",
    "script_holds_movement",
    "sprite_observation_label",
    "story_progress_line",
    "strip_image_urls",
    "text_box_holds_control",
    "warp_in_progress",
]
