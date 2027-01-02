"""Transition-diff event tracking (RECENT EVENTS) and overworld interaction tracking."""
from __future__ import annotations

import json
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ContextManager, Mapping

from harness.actions.battle import (
    money_halved,
    party_fully_healed,
    real_party,
)

MAX_RECENT_EVENTS = 8
MAX_RECENT_EVENT_CHARS = 160
MAX_LAST_INPUT_DIALOGUE_CHARS = 600
RECENT_EVENT_RECENT_COUNT = 3
MAX_RECENT_INTERACTIONS = 8
MAX_SHOWN_INTERACTIONS = 4
INTERACTION_REPEAT_TIERS = (2, 3, 5, 8)
TILE_IN_FRONT = re.compile(r"^tile \(\d+,\d+\)$")
IN_FRONT_AT = re.compile(r"^(.*) at \((-?\d+),(-?\d+)\)$")
_RECENT_EVENT_LINE_RE = re.compile(r"^(\d{2}:\d{2})(?:\s+\[T(\d+)\])?\s+(.*)$")
_HEAL_EVENT_RE = re.compile(r"^Party HP( and PP)? fully restored\b")


def _split_recent_event_line(line: str) -> tuple[str | None, int | None, str]:
    match = _RECENT_EVENT_LINE_RE.match(line)
    if not match:
        return None, None, line
    clock = match.group(1)
    turn_raw = match.group(2)
    turn = int(turn_raw) if turn_raw is not None else None
    return clock, turn, match.group(3)


def _party_hp_pp_full_status(
    status: Mapping[str, Any] | None,
) -> tuple[bool | None, bool | None]:
    if not isinstance(status, Mapping) or "party" not in status:
        return None, None
    party = real_party(status)
    if not party:
        return None, None
    hp_full = True
    pp_full = True
    for mon in party:
        hp = mon.get("hp")
        max_hp = mon.get("max_hp")
        if isinstance(hp, int) and isinstance(max_hp, int) and max_hp > 0:
            if hp < max_hp:
                hp_full = False
        for move in mon.get("moves") or []:
            if not isinstance(move, Mapping):
                continue
            pp = move.get("pp")
            max_pp = move.get("max_pp")
            if isinstance(pp, int):
                if isinstance(max_pp, int) and max_pp > 0 and pp < max_pp:
                    pp_full = False
                elif pp == 0:
                    pp_full = False
    return hp_full, pp_full


def _is_stale_heal_event(
    line: str,
    hp_full: bool | None,
    pp_full: bool | None,
) -> bool:
    if hp_full is None and pp_full is None:
        return False
    _clock, _turn, body = _split_recent_event_line(line)
    match = _HEAL_EVENT_RE.match(body)
    if not match:
        return False
    includes_pp = bool(match.group(1))
    if hp_full is False:
        return True
    if includes_pp and pp_full is False:
        return True
    return False


def _format_recent_event_for_display(line: str, current_turn: int) -> str:
    clock, event_turn, body = _split_recent_event_line(line)
    if clock is None or event_turn is None:
        return line
    if current_turn > 0 and current_turn >= event_turn:
        age = current_turn - event_turn
        return f"{clock} [T{event_turn}, {age}t ago] {body}"
    return f"{clock} [T{event_turn}] {body}"


def bag_counts(status: Mapping[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    bag = status.get("bag")
    if isinstance(bag, list):
        for item in bag:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("id") or "?")
            quantity = item.get("quantity")
            qty = quantity if isinstance(quantity, int) else 1
            counts[name] = counts.get(name, 0) + qty
        return counts
    for name in status.get("key_items") or []:
        counts[str(name)] = counts.get(str(name), 0) + 1
    return counts


def named_in_front(label: Any) -> str | None:
    if not isinstance(label, str):
        return None
    text = label.strip()
    if not text or TILE_IN_FRONT.match(text):
        return None
    return text


def in_front_tile(label: str) -> tuple[int | None, int | None]:
    match = IN_FRONT_AT.match(label)
    if not match:
        return None, None
    return int(match.group(2)), int(match.group(3))


def target_identity(
    label: Any,
    objects: list[dict[str, Any]] | None = None,
    bg_objects: list[dict[str, Any]] | None = None,
) -> str:
    named = named_in_front(label)
    if named is None:
        return ""
    tx, ty = in_front_tile(named)
    if tx is None or ty is None:
        return named
    for obj in objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            slot = obj.get("slot")
            if isinstance(slot, int):
                return f"slot:{slot}"
            return f"tile:{tx},{ty}"
    for obj in bg_objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            kind = obj.get("kind") if isinstance(obj.get("kind"), str) else "bg"
            return f"{kind}:{tx},{ty}"
    return f"tile:{tx},{ty}"


def interaction_key(map_id: Any, target: str) -> str:
    return f"{map_id}|{target}"


def overworld_control(snapshot: Mapping[str, Any]) -> bool:
    control = snapshot.get("control")
    if control:
        return control == "OVERWORLD"
    return not (
        snapshot.get("dialogue") or snapshot.get("menu") or snapshot.get("battle")
    )


def interaction_held(snapshot: Mapping[str, Any]) -> bool:
    control = snapshot.get("control")
    if control in {"DIALOGUE", "MENU"}:
        return True
    return bool(snapshot.get("dialogue") or snapshot.get("menu"))


def parse_recent_events(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip()[:MAX_RECENT_EVENT_CHARS])
    return out[-MAX_RECENT_EVENTS:]


def parse_wild_battles(raw: Any) -> dict[str, int]:
    won = fled = 0
    if isinstance(raw, dict):
        if isinstance(raw.get("won"), int) and raw["won"] >= 0:
            won = raw["won"]
        if isinstance(raw.get("fled"), int) and raw["fled"] >= 0:
            fled = raw["fled"]
    return {"won": won, "fled": fled}


def event_mentions_map(line: str, status: Mapping[str, Any]) -> bool:
    map_id = status.get("map_id")
    if isinstance(map_id, int) and re.search(rf"\bmap {map_id}\b", line):
        return True
    map_name = status.get("map_name")
    return isinstance(map_name, str) and bool(map_name) and map_name in line


def event_snapshot(status: Mapping[str, Any], x: Any, y: Any) -> dict[str, Any]:
    raw_battle = status.get("battle")
    battle = raw_battle if isinstance(raw_battle, dict) else None
    party: list[dict[str, Any]] = []
    for mon in real_party(status):
        party.append(
            {
                "nickname": mon.get("nickname") or mon.get("species") or "?",
                "species": mon.get("species"),
                "level": mon.get("level"),
                "hp": mon.get("hp"),
                "max_hp": mon.get("max_hp"),
                "moves": [
                    {
                        "name": move.get("name"),
                        "pp": move.get("pp"),
                        "slot": move.get("slot"),
                    }
                    for move in (mon.get("moves") or [])
                    if isinstance(move, dict)
                ],
            }
        )
    return {
        "map_id": status.get("map_id"),
        "map_name": status.get("map_name"),
        "x": x,
        "y": y,
        "money": status.get("money"),
        "badges": [str(name) for name in (status.get("badges") or [])],
        "battle_kind": battle.get("kind") if battle else None,
        "enemy_hp": battle.get("enemy_hp") if battle else None,
        "enemy_species": battle.get("enemy_species") if battle else None,
        "battle_result": status.get("battle_result"),
        "party": party,
    }


def event_place(snapshot: Mapping[str, Any]) -> str:
    map_id = snapshot.get("map_id")
    x, y = snapshot.get("x"), snapshot.get("y")
    if isinstance(x, int) and isinstance(y, int):
        return f"map {map_id} ({x},{y})"
    return f"map {map_id}"


def trainer_battle_won(prev: Mapping[str, Any], curr: Mapping[str, Any]) -> bool:
    if curr.get("battle_result") == 1:
        return False
    if prev.get("enemy_hp") == 0:
        return True
    before_money, after_money = prev.get("money"), curr.get("money")
    if (
        isinstance(before_money, int)
        and isinstance(after_money, int)
        and after_money > before_money
    ):
        return True
    return curr.get("battle_result") == 0 and prev.get("enemy_hp") == 0


def newly_fainted_names(prev: Mapping[str, Any], curr: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    prev_party = prev.get("party") or []
    curr_party = curr.get("party") or []
    for index, mon in enumerate(curr_party):
        before = prev_party[index] if index < len(prev_party) else None
        before_hp = (before or {}).get("hp")
        hp = mon.get("hp")
        if isinstance(before_hp, int) and before_hp > 0 and hp == 0:
            names.append(str(mon.get("nickname") or mon.get("species") or "?"))
    if not names and curr_party and all((mon.get("hp") or 0) == 0 for mon in curr_party):
        names = [
            str(mon.get("nickname") or mon.get("species") or "?")
            for mon in curr_party
            if (mon.get("hp") or 0) == 0
        ]
        prev_alive = any((mon.get("hp") or 0) > 0 for mon in prev_party)
        if not prev_alive:
            names = []
    return names


def transition_blackout(prev: Mapping[str, Any], curr: Mapping[str, Any]) -> bool:
    if curr.get("battle_kind"):
        return False
    prev_party = prev.get("party") or []
    curr_party = curr.get("party") or []
    if not curr_party:
        return False
    prev_wiped = bool(prev_party) and all((mon.get("hp") or 0) == 0 for mon in prev_party)
    curr_alive = any((mon.get("hp") or 0) > 0 for mon in curr_party)
    halved = money_halved(prev.get("money"), curr.get("money"))
    map_changed = prev.get("map_id") != curr.get("map_id")
    if prev_wiped and curr_alive and not map_changed and prev.get("money") == curr.get("money"):
        return False
    if prev_wiped and curr_alive and (map_changed or halved):
        return True
    if halved and (map_changed or prev.get("battle_kind") or prev_wiped):
        return True
    before_money, after_money = prev.get("money"), curr.get("money")
    if (
        prev.get("battle_kind")
        and map_changed
        and curr_alive
        and party_fully_healed(curr_party)
        and not party_fully_healed(prev_party)
        and isinstance(before_money, int)
        and isinstance(after_money, int)
        and after_money < before_money
    ):
        return True
    return False


def blackout_event_text(
    prev: Mapping[str, Any], curr: Mapping[str, Any], fainted: list[str]
) -> str:
    bits: list[str] = []
    place = event_place(prev)
    if prev.get("battle_kind") == "trainer":
        bits.append(f"Lost trainer battle at {place}")
    elif prev.get("battle_kind") == "wild":
        bits.append(f"Lost wild battle at {place}")
    else:
        bits.append(f"Party wiped at {place}")
    wiped_names = fainted or [
        str(mon.get("nickname") or mon.get("species") or "?")
        for mon in (prev.get("party") or [])
        if (mon.get("hp") or 0) == 0
    ]
    if wiped_names:
        bits.append(", ".join(f"{name} fainted" for name in wiped_names))
    returned = curr.get("map_name") or f"map {curr.get('map_id')}"
    bits.append(f"blacked out, returned to {returned}")
    if (
        isinstance(prev.get("money"), int)
        and isinstance(curr.get("money"), int)
        and prev.get("money") != curr.get("money")
    ):
        bits.append(f"money {prev['money']}->{curr['money']}")
    return "; ".join(bits) + "."


def heal_event_text(prev: Mapping[str, Any], curr: Mapping[str, Any]) -> str | None:
    prev_party = prev.get("party") or []
    curr_party = curr.get("party") or []
    if not party_fully_healed(curr_party):
        return None
    hp_up = False
    pp_up = False
    for index, mon in enumerate(curr_party):
        before = prev_party[index] if index < len(prev_party) else None
        if before is None:
            continue
        if isinstance(before.get("hp"), int) and isinstance(mon.get("hp"), int):
            if mon["hp"] > before["hp"]:
                hp_up = True
        prev_moves = {
            (move.get("slot"), move.get("name")): move.get("pp")
            for move in (before.get("moves") or [])
        }
        for move in mon.get("moves") or []:
            old_pp = prev_moves.get((move.get("slot"), move.get("name")))
            if isinstance(old_pp, int) and isinstance(move.get("pp"), int) and move["pp"] > old_pp:
                pp_up = True
    if not hp_up and not pp_up:
        return None
    where = curr.get("map_name") or f"map {curr.get('map_id')}"
    map_id = curr.get("map_id")
    if pp_up:
        return f"Party HP and PP fully restored at {where} (map {map_id})."
    return f"Party HP fully restored at {where} (map {map_id})."


def party_change_events(prev: Mapping[str, Any], curr: Mapping[str, Any]) -> list[str]:
    events: list[str] = []
    prev_party = prev.get("party") or []
    curr_party = curr.get("party") or []
    for index, mon in enumerate(curr_party):
        if index >= len(prev_party):
            continue
        before = prev_party[index]
        name = str(mon.get("nickname") or mon.get("species") or "?")
        before_species = before.get("species")
        species = mon.get("species")
        if (
            isinstance(before_species, str)
            and isinstance(species, str)
            and before_species
            and species
            and before_species != species
        ):
            events.append(f"{before_species} evolved into {species}.")
        before_level, level = before.get("level"), mon.get("level")
        if (
            isinstance(before_level, int)
            and isinstance(level, int)
            and level > before_level
        ):
            events.append(f"{name} grew to Lv{level}.")
        prev_moves = {
            (move.get("slot"), move.get("name")): move.get("pp")
            for move in (before.get("moves") or [])
        }
        for move in mon.get("moves") or []:
            old_pp = prev_moves.get((move.get("slot"), move.get("name")))
            if isinstance(old_pp, int) and old_pp > 0 and move.get("pp") == 0:
                move_name = move.get("name") or "move"
                events.append(f"{name}'s {move_name} PP reached 0.")
    return events


def parse_count_map(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, int] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, int) and value >= 0:
            parsed[key] = value
    return parsed


def parse_interaction_record(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    target = raw.get("target")
    if not isinstance(target, str) or not target.strip():
        return None
    inventory = raw.get("inventory")
    target_id = raw.get("target_id")
    return {
        "target": target.strip(),
        "target_id": (
            target_id.strip()
            if isinstance(target_id, str) and target_id.strip()
            else target.strip()
        ),
        "map_id": raw.get("map_id"),
        "map_name": raw.get("map_name") if isinstance(raw.get("map_name"), str) else "",
        "tx": raw.get("tx") if isinstance(raw.get("tx"), int) else None,
        "ty": raw.get("ty") if isinstance(raw.get("ty"), int) else None,
        "start_turn": raw.get("start_turn") if isinstance(raw.get("start_turn"), int) else 0,
        "end_turn": raw.get("end_turn") if isinstance(raw.get("end_turn"), int) else 0,
        "inventory": [str(item) for item in inventory] if isinstance(inventory, list) else [],
        "objective": raw.get("objective") if isinstance(raw.get("objective"), str) else "",
        "events": bool(raw.get("events")),
        "empty": bool(raw.get("empty")),
    }


def parse_recent_interactions(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    parsed: list[dict[str, Any]] = []
    for item in raw:
        record = parse_interaction_record(item)
        if record is not None:
            parsed.append(record)
    return parsed[-MAX_RECENT_INTERACTIONS:]


def parse_open_interaction(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    target = raw.get("target")
    if not isinstance(target, str) or not target.strip():
        return None
    bag = raw.get("start_bag")
    target_id = raw.get("target_id")
    return {
        "target": target.strip(),
        "target_id": (
            target_id.strip()
            if isinstance(target_id, str) and target_id.strip()
            else target.strip()
        ),
        "map_id": raw.get("map_id"),
        "map_name": raw.get("map_name") if isinstance(raw.get("map_name"), str) else "",
        "tx": raw.get("tx") if isinstance(raw.get("tx"), int) else None,
        "ty": raw.get("ty") if isinstance(raw.get("ty"), int) else None,
        "start_turn": raw.get("start_turn") if isinstance(raw.get("start_turn"), int) else 0,
        "start_bag": dict(bag) if isinstance(bag, dict) else {},
        "start_events": (
            raw.get("start_events") if isinstance(raw.get("start_events"), str) else ""
        ),
        "start_objective": (
            raw.get("start_objective") if isinstance(raw.get("start_objective"), str) else ""
        ),
        "start_bits": raw.get("start_bits") if isinstance(raw.get("start_bits"), int) else 0,
        "bag": dict(raw["bag"]) if isinstance(raw.get("bag"), dict) else {},
        "events": raw.get("events") if isinstance(raw.get("events"), str) else "",
        "objective": raw.get("objective") if isinstance(raw.get("objective"), str) else "",
        "bits": raw.get("bits") if isinstance(raw.get("bits"), int) else 0,
    }


def parse_interaction_repeat(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    target = raw.get("target")
    streak = raw.get("streak")
    total = raw.get("total")
    if not isinstance(target, str) or not target.strip():
        return None
    if not isinstance(streak, int) or streak < 2:
        return None
    target_id = raw.get("target_id")
    return {
        "target": target.strip(),
        "target_id": (
            target_id.strip()
            if isinstance(target_id, str) and target_id.strip()
            else target.strip()
        ),
        "map_id": raw.get("map_id"),
        "streak": streak,
        "total": total if isinstance(total, int) and total >= streak else streak,
    }


def inventory_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    start = before if isinstance(before, Mapping) else {}
    end = after if isinstance(after, Mapping) else {}
    names = sorted(set(start) | set(end))
    changed: list[str] = []
    for name in names:
        old = start.get(name, 0) if isinstance(start.get(name, 0), int) else 0
        new = end.get(name, 0) if isinstance(end.get(name, 0), int) else 0
        if new > old:
            changed.append(str(name) if new - old == 1 else f"{name} x{new - old}")
        elif new < old:
            lost = old - new
            changed.append(f"-{name}" if lost == 1 else f"-{name} x{lost}")
    return changed


def objective_delta(opened: Mapping[str, Any]) -> str:
    start_key = str(opened.get("start_objective") or "")
    end_key = str(opened.get("objective") or "")
    start_bits = opened.get("start_bits") if isinstance(opened.get("start_bits"), int) else 0
    end_bits = opened.get("bits") if isinstance(opened.get("bits"), int) else 0
    if start_key and end_key and start_key != end_key:
        return f"{start_key} -> {end_key}"
    if start_bits != end_bits:
        return "bits changed"
    return ""


def identity_at_tile(status: Mapping[str, Any], tx: int, ty: int) -> str:
    raw_objects = status.get("objects")
    objects: list[Any] = raw_objects if isinstance(raw_objects, list) else []
    raw_bg_objects = status.get("bg_objects")
    bg_objects: list[Any] = raw_bg_objects if isinstance(raw_bg_objects, list) else []
    for obj in objects:
        if obj.get("x") == tx and obj.get("y") == ty:
            slot = obj.get("slot")
            if isinstance(slot, int):
                return f"slot:{slot}"
            return f"tile:{tx},{ty}"
    for obj in bg_objects:
        if obj.get("x") == tx and obj.get("y") == ty:
            kind = obj.get("kind") if isinstance(obj.get("kind"), str) else "bg"
            return f"{kind}:{tx},{ty}"
    return f"tile:{tx},{ty}"


def format_interaction_record(record: Mapping[str, Any]) -> str:
    where = record.get("map_name") or f"map {record.get('map_id')}"
    inventory = record.get("inventory") or []
    inv = ", ".join(str(item) for item in inventory) if inventory else "none"
    objective = record.get("objective") or "none"
    events = "changed" if record.get("events") else "none"
    return (
        f"- {record.get('target')} {where} turns {record.get('start_turn')}-"
        f"{record.get('end_turn')}; inventory: {inv}; objective: {objective}; "
        f"events: {events}"
    )


def format_interaction_repeat(
    note: Mapping[str, Any] | None,
    *,
    current_map_id: Any = None,
) -> str:
    if not note:
        return ""
    if current_map_id is not None and note.get("map_id") != current_map_id:
        return ""
    streak = int(note.get("streak") or 0)
    total = int(note.get("total") or streak)
    target = note.get("target")
    line = (
        f"INTERACTION REPEAT: You have interacted with {target} {total} times; "
        f"last {streak} produced no inventory/objective/event change."
    )
    if streak >= 3:
        line += " Last outcome: inventory none, objective none, events none."
    if streak >= 5:
        line += " This interaction has repeated without a new recorded outcome."
    if streak >= 8:
        line += f" Repeated {streak} times with no inventory, objective, or event change."
    return line


def goto_history_outcome(result: dict[str, Any]) -> str:
    if result.get("arrived"):
        return "arrived"
    if result.get("arrived_adjacent"):
        return "arrived adjacent"
    if result.get("no_path"):
        if result.get("behind_cut_tree"):
            tree = result.get("blocking_cut_tree")
            if (
                isinstance(tree, Mapping)
                and isinstance(tree.get("x"), int)
                and not isinstance(tree.get("x"), bool)
                and isinstance(tree.get("y"), int)
                and not isinstance(tree.get("y"), bool)
            ):
                return f"no_path (blocked by cuttable tree at ({tree['x']},{tree['y']}))"
            return "no_path (blocked by cuttable tree)"
        return "no_path"
    interrupted = result.get("interrupted")
    if isinstance(interrupted, str) and interrupted.startswith("interrupted by "):
        return f"interrupted({interrupted.removeprefix('interrupted by ')})"
    if result.get("in_battle"):
        return "interrupted(battle)"
    if result.get("entered_new_map"):
        return "entered new map"
    return ""


def _format_dialogue_seen_bit(
    raw: Any, *, max_chars: int = MAX_LAST_INPUT_DIALOGUE_CHARS
) -> str:
    if not isinstance(raw, list):
        return ""
    boxes = [
        " ".join(item.split()).replace('"', "'")
        for item in raw
        if isinstance(item, str) and item.strip()
    ]
    if not boxes:
        return ""
    prefix = "saw dialogue: "
    sep = " -> "
    parts: list[str] = []
    used = len(prefix)
    for idx, box in enumerate(boxes):
        quoted = f'"{box}"'
        addition = (len(sep) if idx > 0 else 0) + len(quoted)
        if used + addition <= max_chars:
            parts.append(quoted)
            used += addition
        else:
            remaining = max_chars - used - (len(sep) if idx > 0 else 0) - 2
            if remaining >= 16:
                parts.append(f'"{box[: remaining - 3].rstrip()}..."')
            break
    if not parts:
        return ""
    return prefix + sep.join(parts)


def last_input_result_bits(
    name: str,
    result: dict[str, Any] | None,
    *,
    goto_outcome_fn: Callable[[dict[str, Any]], str] = goto_history_outcome,
) -> list[str]:
    if not isinstance(result, dict):
        return []
    bits: list[str] = []
    error = result.get("error")
    if isinstance(error, str) and error.strip():
        bits.append(error.strip())
        return bits
    if name == "goto":
        outcome = goto_outcome_fn(result)
        if outcome:
            bits.append(outcome)
        message = result.get("message")
        if isinstance(message, str) and message.strip() and message.strip() not in bits:
            bits.append(message.strip())
        blocked = result.get("blocked_by_object")
        if blocked is not None:
            bits.append(f"blocked by object {blocked}")
    elif name == "move":
        if result.get("slid_on_spinner"):
            landed = result.get("landed")
            if (
                isinstance(landed, (list, tuple))
                and len(landed) >= 2
                and isinstance(landed[0], int)
                and isinstance(landed[1], int)
            ):
                bits.append(f"slid on spinner to ({landed[0]},{landed[1]})")
            else:
                bits.append("slid on spinner")
        elif result.get("moved") is False:
            bits.append("blocked")
    elif name == "press":
        dialogue_bit = _format_dialogue_seen_bit(result.get("dialogue_seen"))
        if dialogue_bit:
            bits.append(dialogue_bit)
    interrupted = result.get("interrupted")
    if (
        isinstance(interrupted, str)
        and interrupted.strip()
        and interrupted.strip() not in bits
        and not any(interrupted.strip() in bit for bit in bits)
    ):
        bits.append(interrupted.strip())
    return bits


def format_last_input(
    name: str,
    args: dict[str, Any],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    result: dict[str, Any] | None = None,
    *,
    goto_outcome_fn: Callable[[dict[str, Any]], str] = goto_history_outcome,
) -> str:
    call = f"{name}({json.dumps(args, separators=(',', ':'))[1:-1]})"
    effects: list[str] = []
    if before.get("map_id") != after.get("map_id"):
        dest = after.get("map_name") or f"map {after.get('map_id')}"
        effects.append(f"map changed to {dest}")
    elif (before.get("x"), before.get("y")) != (after.get("x"), after.get("y")):
        effects.append(
            f"position ({before.get('x')},{before.get('y')})->"
            f"({after.get('x')},{after.get('y')})"
        )
    before_dialogue = bool(before.get("dialogue"))
    after_dialogue = bool(after.get("dialogue"))
    if not before_dialogue and after_dialogue:
        effects.append("dialogue opened")
    elif before_dialogue and not after_dialogue:
        effects.append("dialogue closed")
    elif (
        before_dialogue
        and after_dialogue
        and before.get("screen_text") != after.get("screen_text")
    ):
        effects.append("dialogue advanced")
    if not before.get("menu") and after.get("menu"):
        effects.append("menu opened")
    elif before.get("menu") and not after.get("menu"):
        effects.append("menu closed")
    if (
        before.get("screen_text") != after.get("screen_text")
        and "dialogue advanced" not in effects
        and "dialogue opened" not in effects
        and "dialogue closed" not in effects
    ):
        effects.append("text changed")
    if not before.get("battle") and after.get("battle"):
        effects.append("battle started")
    elif before.get("battle") and not after.get("battle"):
        effects.append("battle ended")
    if isinstance(before.get("enemy_hp"), int) and isinstance(after.get("enemy_hp"), int):
        if before.get("enemy_hp") != after.get("enemy_hp"):
            effects.append(
                f"enemy HP {before.get('enemy_hp')}->{after.get('enemy_hp')}"
            )
    if isinstance(before.get("my_hp"), int) and isinstance(after.get("my_hp"), int):
        if before.get("my_hp") != after.get("my_hp"):
            effects.append(f"player HP {before.get('my_hp')}->{after.get('my_hp')}")
    before_pp = dict(before.get("move_pp") or ())
    after_pp = dict(after.get("move_pp") or ())
    for slot, pp in after_pp.items():
        old = before_pp.get(slot)
        if isinstance(old, int) and isinstance(pp, int) and old != pp:
            effects.append(f"PP {old}->{pp}")
    if before.get("facing") != after.get("facing") and before.get("facing") and after.get("facing"):
        if (before.get("x"), before.get("y")) == (after.get("x"), after.get("y")):
            effects.append(f"facing {after.get('facing')}")
    result_bits = last_input_result_bits(name, result, goto_outcome_fn=goto_outcome_fn)
    if result_bits:
        if not effects:
            effects = list(result_bits)
        else:
            for bit in result_bits:
                if bit not in effects:
                    effects.append(bit)
    elif not effects:
        effects.append("nothing changed")
    return f"LAST INPUT: {call} -> {', '.join(effects)}"


@dataclass(frozen=True)
class EventTrackerEnv:
    run_confirmed: Callable[[], bool] = lambda: False
    clear_run_confirmed: Callable[[], None] = lambda: None
    on_dirty: Callable[[], None] = lambda: None
    clock_hm: Callable[[], str] = lambda: time.strftime("%H:%M")
    turn_counter: Callable[[], int] = lambda: 0
    lock: ContextManager[Any] | None = None


class EventTracker:
    """Bounded factual RAM-transition event log and wild-battle tally."""

    def __init__(self, env: EventTrackerEnv | None = None) -> None:
        self._env = env if env is not None else EventTrackerEnv()
        self.recent_events: list[str] = []
        self.wild_battles: dict[str, int] = {"won": 0, "fled": 0}
        self.event_prev: dict[str, Any] | None = None

    def clear(self) -> None:
        self.recent_events = []
        self.wild_battles = {"won": 0, "fled": 0}
        self.event_prev = None

    def serialize(self) -> dict[str, Any]:
        return {
            "recent_events": list(self.recent_events),
            "wild_battles": dict(self.wild_battles),
        }

    def restore(self, data: Mapping[str, Any]) -> None:
        self.recent_events = parse_recent_events(data.get("recent_events"))
        self.wild_battles = parse_wild_battles(data.get("wild_battles"))
        self.event_prev = None

    def _current_turn(self) -> int:
        raw_turn = self._env.turn_counter()
        if isinstance(raw_turn, int) and not isinstance(raw_turn, bool) and raw_turn > 0:
            return raw_turn
        return 0

    def append_recent_event(self, text: str) -> None:
        clock = self._env.clock_hm()
        turn = self._current_turn()
        prefix = f"{clock} [T{turn}] " if turn > 0 else f"{clock} "
        body = text.strip()[: max(1, MAX_RECENT_EVENT_CHARS - len(prefix))]
        line = f"{prefix}{body}"
        if self.recent_events:
            _prev_clock, _prev_turn, prev_body = _split_recent_event_line(
                self.recent_events[-1]
            )
            if prev_body == body:
                if self.recent_events[-1] == line:
                    return
                self.recent_events[-1] = line
                self._env.on_dirty()
                return
        self.recent_events.append(line)
        self.recent_events = self.recent_events[-MAX_RECENT_EVENTS:]
        self._env.on_dirty()

    def events_from_transition(
        self, prev: Mapping[str, Any], curr: Mapping[str, Any]
    ) -> tuple[list[str], bool]:
        events: list[str] = []
        wild_changed = False
        fainted = newly_fainted_names(prev, curr)
        blackout = transition_blackout(prev, curr)
        prev_kind = prev.get("battle_kind")
        curr_kind = curr.get("battle_kind")

        if prev_kind != "trainer" and curr_kind == "trainer":
            enemy = curr.get("enemy_species")
            vs = f" vs {enemy}" if enemy else ""
            events.append(f"Trainer battle started at {event_place(curr)}{vs}.")

        if prev_kind and not curr_kind:
            if blackout:
                events.append(blackout_event_text(prev, curr, fainted))
            elif prev_kind == "trainer":
                if trainer_battle_won(prev, curr):
                    events.append(f"Won trainer battle at {event_place(prev)}.")
                else:
                    events.append(f"Lost trainer battle at {event_place(prev)}.")
            elif prev_kind == "wild":
                if prev.get("enemy_hp") == 0:
                    self.wild_battles["won"] = int(self.wild_battles.get("won") or 0) + 1
                    wild_changed = True
                elif curr.get("battle_result") == 2 and self._env.run_confirmed():
                    self.wild_battles["fled"] = int(self.wild_battles.get("fled") or 0) + 1
                    wild_changed = True
            self._env.clear_run_confirmed()
        elif blackout:
            events.append(blackout_event_text(prev, curr, fainted))

        if not blackout:
            place = event_place(curr)
            for name in fainted:
                events.append(f"{name} fainted at {place}.")
            heal = heal_event_text(prev, curr)
            if heal:
                events.append(heal)

        events.extend(party_change_events(prev, curr))
        prev_badges = set(prev.get("badges") or [])
        for badge in curr.get("badges") or []:
            if badge not in prev_badges:
                events.append(f"Obtained {badge} badge.")
        return events, wild_changed

    def record_recent_events(
        self, status: Mapping[str, Any], x: Any, y: Any
    ) -> None:
        current = event_snapshot(status, x, y)
        previous = self.event_prev
        self.event_prev = current
        hp_full, pp_full = _party_hp_pp_full_status(status)
        stale_present = any(
            _is_stale_heal_event(line, hp_full, pp_full)
            for line in self.recent_events
        )
        events: list[str] = []
        wild_changed = False
        if previous is not None:
            events, wild_changed = self.events_from_transition(previous, current)
        if not events and not wild_changed and not stale_present:
            return
        lock_ctx = self._env.lock if self._env.lock is not None else nullcontext()
        with lock_ctx:
            if stale_present:
                self.recent_events = [
                    line
                    for line in self.recent_events
                    if not _is_stale_heal_event(line, hp_full, pp_full)
                ]
                self._env.on_dirty()
            for text in events:
                self.append_recent_event(text)
            if wild_changed:
                self._env.on_dirty()

    def format_recent_events(
        self, status: Mapping[str, Any] | None = None
    ) -> list[str]:
        status = status or {}
        hp_full, pp_full = _party_hp_pp_full_status(status)
        events = [
            line
            for line in self.recent_events[-MAX_RECENT_EVENTS:]
            if not _is_stale_heal_event(line, hp_full, pp_full)
        ]
        if not events:
            return []
        recent = events[-RECENT_EVENT_RECENT_COUNT:]
        older = [
            line
            for line in events[:-RECENT_EVENT_RECENT_COUNT]
            if event_mentions_map(line, status)
        ]
        current_turn = self._current_turn()
        shown: list[str] = []
        for line in older + recent:
            formatted = _format_recent_event_for_display(line, current_turn)
            if formatted not in shown:
                shown.append(formatted)
        return shown


@dataclass(frozen=True)
class InteractionTrackerEnv:
    turn_counter: Callable[[], int] = lambda: 0
    emit_safe: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    on_dirty: Callable[[], None] = lambda: None
    goto_history_outcome: Callable[[dict[str, Any]], str] = goto_history_outcome


class InteractionTracker:
    """Tracks LAST INPUT outcomes and overworld interaction lifecycle / repeat tiers."""

    def __init__(self, env: InteractionTrackerEnv | None = None) -> None:
        self._env = env if env is not None else InteractionTrackerEnv()
        self.last_input_line: str | None = None
        self.open_interaction: dict[str, Any] | None = None
        self.recent_interactions: list[dict[str, Any]] = []
        self.interaction_empty_streaks: dict[str, int] = {}
        self.interaction_totals: dict[str, int] = {}
        self.interaction_repeat_note: dict[str, Any] | None = None
        self._interaction_repeat_by_map: dict[Any, dict[str, Any]] = {}

    def clear(self) -> None:
        self.last_input_line = None
        self.open_interaction = None
        self.recent_interactions = []
        self.interaction_empty_streaks = {}
        self.interaction_totals = {}
        self.interaction_repeat_note = None
        self._interaction_repeat_by_map = {}

    def serialize(self) -> dict[str, Any]:
        return {
            "recent_interactions": [dict(item) for item in self.recent_interactions],
            "open_interaction": (
                dict(self.open_interaction) if self.open_interaction else None
            ),
            "interaction_empty_streaks": dict(self.interaction_empty_streaks),
            "interaction_totals": dict(self.interaction_totals),
            "interaction_repeat": (
                dict(self.interaction_repeat_note)
                if self.interaction_repeat_note
                else None
            ),
        }

    def restore(self, data: Mapping[str, Any]) -> None:
        self.last_input_line = None
        self.recent_interactions = parse_recent_interactions(
            data.get("recent_interactions")
        )
        self.open_interaction = parse_open_interaction(data.get("open_interaction"))
        self.interaction_empty_streaks = parse_count_map(
            data.get("interaction_empty_streaks")
        )
        self.interaction_totals = parse_count_map(data.get("interaction_totals"))
        self.interaction_repeat_note = parse_interaction_repeat(
            data.get("interaction_repeat")
        )
        self._interaction_repeat_by_map = {}
        for record in self.recent_interactions:
            map_id = record.get("map_id")
            if map_id is None:
                continue
            ident = str(record.get("target_id") or record.get("target") or "")
            key = interaction_key(map_id, ident)
            streak = int(self.interaction_empty_streaks.get(key, 0))
            if streak >= 2:
                total = int(self.interaction_totals.get(key, streak))
                self._interaction_repeat_by_map[map_id] = {
                    "target": record["target"],
                    "target_id": ident,
                    "map_id": map_id,
                    "streak": streak,
                    "total": total if total >= streak else streak,
                }
        if (
            self.interaction_repeat_note is not None
            and self.interaction_repeat_note.get("map_id") is not None
        ):
            self._interaction_repeat_by_map[self.interaction_repeat_note["map_id"]] = dict(
                self.interaction_repeat_note
            )

    def last_input_result_bits(
        self, name: str, result: dict[str, Any] | None
    ) -> list[str]:
        return last_input_result_bits(
            name,
            result,
            goto_outcome_fn=self._env.goto_history_outcome,
        )

    def record_last_input(
        self,
        name: str,
        args: dict[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        result: dict[str, Any] | None = None,
    ) -> str:
        line = format_last_input(
            name,
            args,
            before,
            after,
            result,
            goto_outcome_fn=self._env.goto_history_outcome,
        )
        self.last_input_line = line
        return line

    def refresh_open_interaction(self, snapshot: Mapping[str, Any]) -> None:
        opened = self.open_interaction
        if opened is None:
            return
        bag = snapshot.get("bag")
        if isinstance(bag, dict):
            opened["bag"] = dict(bag)
        events = snapshot.get("event_bits")
        if isinstance(events, str):
            opened["events"] = events
        objective = snapshot.get("objective_key")
        if isinstance(objective, str) and objective:
            opened["objective"] = objective
        bits = snapshot.get("objective_bits")
        if isinstance(bits, int):
            opened["bits"] = bits

    def complete_open_interaction(self) -> None:
        opened = self.open_interaction
        if opened is None:
            return
        inventory = inventory_delta(opened.get("start_bag") or {}, opened.get("bag") or {})
        objective = objective_delta(opened)
        events = (opened.get("start_events") or "") != (opened.get("events") or "")
        empty = not inventory and not objective and not events
        record = {
            "target": opened["target"],
            "target_id": opened.get("target_id") or opened["target"],
            "map_id": opened.get("map_id"),
            "map_name": opened.get("map_name") or "",
            "tx": opened.get("tx"),
            "ty": opened.get("ty"),
            "start_turn": opened.get("start_turn") or 0,
            "end_turn": int(self._env.turn_counter() or 0),
            "inventory": inventory,
            "objective": objective,
            "events": events,
            "empty": empty,
        }
        self.recent_interactions.append(record)
        self.recent_interactions = self.recent_interactions[-MAX_RECENT_INTERACTIONS:]
        self.open_interaction = None
        self._env.on_dirty()
        self.note_interaction_repeat(record)

    def note_interaction_repeat(self, record: Mapping[str, Any]) -> None:
        map_id = record.get("map_id")
        ident = str(record.get("target_id") or record.get("target") or "")
        key = interaction_key(map_id, ident)
        total = int(self.interaction_totals.get(key, 0)) + 1
        self.interaction_totals[key] = total
        if record.get("empty"):
            streak = int(self.interaction_empty_streaks.get(key, 0)) + 1
            self.interaction_empty_streaks[key] = streak
            if streak >= 2:
                repeat_note = {
                    "target": record["target"],
                    "target_id": ident,
                    "map_id": map_id,
                    "streak": streak,
                    "total": total,
                }
                self.interaction_repeat_note = repeat_note
                if map_id is not None:
                    self._interaction_repeat_by_map[map_id] = dict(repeat_note)
                if streak in INTERACTION_REPEAT_TIERS or streak > 8:
                    self._env.emit_safe(
                        "interaction_repeat",
                        {
                            "target": record["target"],
                            "map_id": map_id,
                            "tx": record.get("tx"),
                            "ty": record.get("ty"),
                            "streak": streak,
                            "total": total,
                            "tier": max(
                                tier for tier in INTERACTION_REPEAT_TIERS if streak >= tier
                            ),
                        },
                    )
            return
        self.interaction_empty_streaks[key] = 0
        note = self.interaction_repeat_note
        note_id = ""
        if note:
            note_id = str(note.get("target_id") or note.get("target") or "")
        if note and note_id == ident and note.get("map_id") == map_id:
            self.interaction_repeat_note = None
        map_note = self._interaction_repeat_by_map.get(map_id) if map_id is not None else None
        if map_note is not None:
            map_note_id = str(map_note.get("target_id") or map_note.get("target") or "")
            if map_note_id == ident:
                self._interaction_repeat_by_map.pop(map_id, None)

    def update_interaction(
        self,
        name: str,
        args: Mapping[str, Any],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
    ) -> None:
        if self.open_interaction is not None:
            self.refresh_open_interaction(after)
            held = interaction_held(after)
            battle = bool(after.get("battle"))
            map_changed = before.get("map_id") != after.get("map_id")
            if not held or battle or map_changed:
                self.complete_open_interaction()
            return
        buttons = args.get("buttons") if isinstance(args, Mapping) else None
        pressed_a = name == "press" and isinstance(buttons, list) and "A" in buttons
        if not pressed_a or not overworld_control(before):
            return
        target = named_in_front(before.get("in_front"))
        if target is None:
            return
        opened = interaction_held(after) or (
            bool(after.get("screen_text")) and not bool(before.get("screen_text"))
        )
        if not opened:
            return
        tx, ty = in_front_tile(target)
        target_id = before.get("in_front_id")
        if not isinstance(target_id, str) or not target_id.strip():
            target_id = target_identity(target)
        raw_before_bag = before.get("bag")
        bag: dict[str, Any] = raw_before_bag if isinstance(raw_before_bag, dict) else {}
        raw_after_bag = after.get("bag")
        after_bag: dict[str, Any] = raw_after_bag if isinstance(raw_after_bag, dict) else bag
        self.open_interaction = {
            "target": target,
            "target_id": target_id,
            "map_id": before.get("map_id"),
            "map_name": before.get("map_name") if isinstance(before.get("map_name"), str) else "",
            "tx": tx,
            "ty": ty,
            "start_turn": int(self._env.turn_counter() or 0),
            "start_bag": dict(bag),
            "start_events": (
                before.get("event_bits") if isinstance(before.get("event_bits"), str) else ""
            ),
            "start_objective": (
                before.get("objective_key")
                if isinstance(before.get("objective_key"), str)
                else ""
            ),
            "start_bits": (
                before.get("objective_bits")
                if isinstance(before.get("objective_bits"), int)
                else 0
            ),
            "bag": dict(after_bag),
            "events": (
                after.get("event_bits") if isinstance(after.get("event_bits"), str) else ""
            ),
            "objective": (
                after.get("objective_key")
                if isinstance(after.get("objective_key"), str)
                else ""
            ),
            "bits": (
                after.get("objective_bits")
                if isinstance(after.get("objective_bits"), int)
                else 0
            ),
        }
        self._env.on_dirty()
        if not interaction_held(after) and not after.get("battle"):
            self.complete_open_interaction()

    def format_interaction_repeat(self, current_map_id: Any = None) -> str:
        if current_map_id is None:
            return format_interaction_repeat(self.interaction_repeat_note)
        note = self.interaction_repeat_note
        if note is not None and note.get("map_id") == current_map_id:
            return format_interaction_repeat(note, current_map_id=current_map_id)
        map_note = self._interaction_repeat_by_map.get(current_map_id)
        if map_note is not None:
            ident = str(map_note.get("target_id") or map_note.get("target") or "")
            key = interaction_key(current_map_id, ident)
            if int(self.interaction_empty_streaks.get(key, 0)) >= 2:
                return format_interaction_repeat(
                    map_note, current_map_id=current_map_id
                )
        return ""

    def format_interaction_lines(self, current_map_id: Any = None) -> list[str]:
        lines: list[str] = []
        recent = self.recent_interactions[-MAX_SHOWN_INTERACTIONS:]
        if recent:
            lines.append("RECENT INTERACTIONS:")
            lines.extend(format_interaction_record(item) for item in recent)
        repeat = self.format_interaction_repeat(current_map_id=current_map_id)
        if repeat:
            lines.append(repeat)
        return lines

    def last_empty_interaction_matches(
        self, map_id: Any, tx: int, ty: int, target_id: str = ""
    ) -> bool:
        for record in reversed(self.recent_interactions):
            if record.get("map_id") != map_id:
                continue
            record_id = record.get("target_id")
            same_id = bool(target_id) and record_id == target_id
            same_tile = record.get("tx") == tx and record.get("ty") == ty
            if same_id or same_tile:
                return bool(record.get("empty"))
        return False
