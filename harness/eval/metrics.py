"""Stuck-loop metrics computed from per-turn replay snapshots.

Definitions follow the Bill's House diagnosis:
- single-A: a press whose buttons list is exactly ["A"]
- identical-action streak: same tool and arguments on consecutive turns
- dialogue: CONTROL: DIALOGUE when the snapshot has it, otherwise the Gen 1 text-box detector
- voluntary restart: dialogue starts again for the same target at the same tile
- exit/goto: goto calls, split by whether a text box held control
"""
from __future__ import annotations

import json
from typing import Any

WINDOW_HIDDEN_Y = 0x90
BIT_FONT_LOADED = 1 << 0
FACING_NAMES = {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}
FACING_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

COMPARE_KEYS = (
    "turns",
    "single_a_presses",
    "longest_identical_action_streak",
    "distinct_tiles",
    "map_changes",
    "objective_changes",
    "dialogue_turns",
    "overworld_turns",
    "voluntary_interaction_restarts",
    "goto_attempts_dialogue",
    "goto_attempts_free",
    "exit_attempts_dialogue",
    "exit_attempts_free",
    "target_reached",
    "target_reached_turn",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


def text_box_holds_control(pokemon: dict[str, Any] | None) -> bool:
    pokemon = pokemon or {}
    font_loaded = pokemon.get("font_loaded")
    window_y = pokemon.get("window_y")
    if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
        return True
    return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y


def turn_in_dialogue(turn: dict[str, Any]) -> bool:
    """Prefer CONTROL: DIALOGUE when the replay snapshot recorded it.

    MENU and BATTLE also open a text box, so the font/window detector over-counts
    those turns as dialogue. Older snapshots without CONTROL keep the previous
    in_dialogue flag.
    """
    control = turn.get("control")
    if isinstance(control, str) and control:
        return control == "DIALOGUE"
    return bool(turn.get("in_dialogue"))


def facing_name(pokemon: dict[str, Any] | None) -> str | None:
    facing = (pokemon or {}).get("facing")
    if isinstance(facing, int):
        return FACING_NAMES.get(facing)
    return None


def interaction_target(
    *,
    x: Any,
    y: Any,
    facing: str | None,
    objects: list[dict[str, Any]] | None,
    bg_objects: list[dict[str, Any]] | None,
) -> str | None:
    if not (isinstance(x, int) and isinstance(y, int) and facing in FACING_DELTA):
        return None
    dx, dy = FACING_DELTA[facing]
    tx, ty = x + dx, y + dy
    for obj in objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            slot = obj.get("slot")
            if isinstance(slot, int):
                return f"slot:{slot}"
            return f"tile:{tx},{ty}"
    for obj in bg_objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            kind = obj.get("kind") or "bg"
            return f"{kind}:{tx},{ty}"
    return f"tile:{tx},{ty}"


def action_key(tool: str | None, args: Any) -> str:
    payload = args if isinstance(args, dict) else {}
    return json.dumps({"tool": tool, "args": payload}, sort_keys=True, separators=(",", ":"))


def turn_actions(turn: dict[str, Any]) -> list[dict[str, Any]]:
    raw = turn.get("actions")
    if isinstance(raw, list) and raw:
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict) and item.get("tool"):
                args = item.get("args")
                out.append({"tool": item.get("tool"), "args": args if isinstance(args, dict) else {}})
        if out:
            return out
    tool = turn.get("action_tool")
    if isinstance(tool, str) and tool:
        args = turn.get("action_args")
        return [{"tool": tool, "args": args if isinstance(args, dict) else {}}]
    return []


def turn_action_key(turn: dict[str, Any]) -> str | None:
    actions = turn_actions(turn)
    if not actions:
        return None
    return json.dumps(actions, sort_keys=True, separators=(",", ":"))


def is_single_a(tool: str | None, args: Any) -> bool:
    if tool != "press" or not isinstance(args, dict):
        return False
    buttons = args.get("buttons")
    return buttons == ["A"]


def _exit_tiles(exits: Any) -> set[tuple[int, int]]:
    tiles: set[tuple[int, int]] = set()
    if not isinstance(exits, list):
        return tiles
    for item in exits:
        if not isinstance(item, dict):
            continue
        x, y = item.get("x"), item.get("y")
        if isinstance(x, int) and isinstance(y, int):
            tiles.add((x, y))
    return tiles


def compute_metrics(
    turns: list[dict[str, Any]],
    *,
    until_map: int | None = None,
    until_objective: str | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
) -> dict[str, Any]:
    tiles: set[tuple[Any, Any, Any]] = set()
    map_changes = 0
    objective_changes = 0
    dialogue_turns = 0
    overworld_turns = 0
    single_a = 0
    longest_streak = 0
    current_streak = 0
    last_action: str | None = None
    goto_dialogue = 0
    goto_free = 0
    exit_dialogue = 0
    exit_free = 0
    restarts = 0
    prev_map: Any = None
    prev_objective: Any = None
    in_interaction = False
    last_completed: tuple[Any, Any, Any, Any] | None = None
    interaction_key: tuple[Any, Any, Any, Any] | None = None
    target_reached = False
    target_reached_turn: int | None = None

    for index, turn in enumerate(turns, start=1):
        turn_no = int(turn.get("turn") or index)
        map_id = turn.get("map_id")
        x, y = turn.get("x"), turn.get("y")
        tiles.add((map_id, x, y))
        in_dialogue = turn_in_dialogue(turn)
        if in_dialogue:
            dialogue_turns += 1
        else:
            overworld_turns += 1

        if prev_map is not None and map_id != prev_map:
            map_changes += 1
        prev_map = map_id

        objective = turn.get("objective")
        if prev_objective is not None and objective != prev_objective:
            objective_changes += 1
        prev_objective = objective

        actions = turn_actions(turn)
        key = turn_action_key(turn)
        if len(actions) == 1 and is_single_a(actions[0].get("tool"), actions[0].get("args")):
            single_a += 1
        if last_action is not None and key is not None and key == last_action:
            current_streak += 1
        else:
            current_streak = 1 if key else 0
        longest_streak = max(longest_streak, current_streak)
        last_action = key

        for action in actions:
            if action.get("tool") != "goto":
                continue
            args = action.get("args")
            if in_dialogue:
                goto_dialogue += 1
            else:
                goto_free += 1
            gx = args.get("x") if isinstance(args, dict) else None
            gy = args.get("y") if isinstance(args, dict) else None
            if isinstance(gx, int) and isinstance(gy, int) and (gx, gy) in _exit_tiles(turn.get("exits")):
                if in_dialogue:
                    exit_dialogue += 1
                else:
                    exit_free += 1

        pos_key = (map_id, x, y, turn.get("target"))
        if in_dialogue:
            if not in_interaction:
                if last_completed is not None and pos_key == last_completed:
                    restarts += 1
                in_interaction = True
                interaction_key = pos_key
        elif in_interaction:
            last_completed = interaction_key
            in_interaction = False
            interaction_key = None

        after_map = turn.get("after_map_id", map_id)
        after_x = turn.get("after_x", x)
        after_y = turn.get("after_y", y)
        after_objective = turn.get("after_objective", objective)
        if "after_map_id" in turn or "after_x" in turn or "after_y" in turn:
            tiles.add((after_map, after_x, after_y))
        if after_map != map_id:
            map_changes += 1
            prev_map = after_map
        if after_objective != objective:
            objective_changes += 1
            prev_objective = after_objective

        if not target_reached:
            if until_map is not None and (map_id == until_map or after_map == until_map):
                target_reached = True
                target_reached_turn = turn_no
            elif until_objective is not None and (
                objective == until_objective or after_objective == until_objective
            ):
                target_reached = True
                target_reached_turn = turn_no

    target: dict[str, Any] | None = None
    if until_map is not None or until_objective is not None:
        target = {
            "kind": "map" if until_map is not None else "objective",
            "value": until_map if until_map is not None else until_objective,
            "reached": target_reached,
            "turn": target_reached_turn,
        }

    return {
        "turns": len(turns),
        "single_a_presses": single_a,
        "longest_identical_action_streak": longest_streak,
        "distinct_tiles": len(tiles),
        "map_changes": map_changes,
        "objective_changes": objective_changes,
        "dialogue_turns": dialogue_turns,
        "overworld_turns": overworld_turns,
        "voluntary_interaction_restarts": restarts,
        "goto_attempts_dialogue": goto_dialogue,
        "goto_attempts_free": goto_free,
        "exit_attempts_dialogue": exit_dialogue,
        "exit_attempts_free": exit_free,
        "target": target,
        "target_reached": target_reached if target is not None else None,
        "target_reached_turn": target_reached_turn,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def format_compare_table(left: dict[str, Any], right: dict[str, Any]) -> str:
    rows = [("metric", "a", "b")]
    for key in COMPARE_KEYS:
        rows.append((key, _cell(left.get(key)), _cell(right.get(key))))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    lines = []
    for i, row in enumerate(rows):
        lines.append("  ".join(row[j].ljust(widths[j]) for j in range(3)))
        if i == 0:
            lines.append("  ".join("-" * widths[j] for j in range(3)))
    return "\n".join(lines)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return str(value)
