"""Observation assembly, prompt text helpers, and read-only state inspection."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.sprites_gen1 import MAX_VISIBLE_OBJECTS, adjacent_direction, sprite_label
from env.text_gen1 import (
    classify_control,
    facing_name,
    in_front_target,
    text_box_open,
)
from harness.actions.navigation import (
    script_holds_movement,
    text_box_holds_control,
    warp_in_progress,
)
from harness.perception.events import (
    bag_counts,
    goto_history_outcome,
    interaction_held,
    overworld_control,
    target_identity,
)

_TEXT_TOOL_RE = re.compile(
    r"\b(move|goto|press|battle_move|run_away|note|take_starter)\s*\(([^)]*)\)",
    re.IGNORECASE,
)
_NOTE_CALL_RE = re.compile(r"\bnote\s*\(", re.IGNORECASE)
_NOTE_KW_RE = re.compile(
    r"""(?P<key>op|index|text)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|add|append|replace|delete))""",
    re.IGNORECASE,
)
_BUTTON_RE = re.compile(r"START|SELECT|UP|DOWN|LEFT|RIGHT|A|B", re.IGNORECASE)


def _paren_args_at(content: str, open_idx: int) -> str | None:
    depth = 0
    quote: str | None = None
    escape = False
    for i in range(open_idx, len(content)):
        ch = content[i]
        if quote is not None:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return content[open_idx + 1 : i]
    return None


def _parse_note_text_args(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    parsed: dict[str, Any] = {}
    for match in _NOTE_KW_RE.finditer(raw):
        key = match.group("key").lower()
        if match.group("dq") is not None:
            value: Any = match.group("dq")
        elif match.group("sq") is not None:
            value = match.group("sq")
        else:
            value = match.group("bare")
        if key == "index" and isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            value = int(value)
        parsed[key] = value
    if parsed:
        return parsed
    if re.search(r"\bop\b", raw, re.IGNORECASE):
        return {"op": "invalid"}
    return {"text": raw.strip("\"'")}


def parse_text_tool_call(content: str | None) -> tuple[str, dict[str, Any]] | None:
    if not content:
        return None
    matches = _TEXT_TOOL_RE.findall(content)
    if not matches:
        return None
    name, raw = matches[-1]
    name = name.lower()
    raw = raw.strip()
    if name == "note":
        last_note = None
        for match in _NOTE_CALL_RE.finditer(content):
            last_note = match
        if last_note is not None:
            extracted = _paren_args_at(content, last_note.end() - 1)
            if extracted is not None:
                raw = extracted.strip()
        return name, _parse_note_text_args(raw)
    if name in ("run_away", "take_starter"):
        return name, {}
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return name, obj
    except (json.JSONDecodeError, ValueError):
        pass
    if name == "goto":
        nums = re.findall(r"-?\d+", raw)
        if len(nums) >= 2:
            return name, {"x": int(nums[0]), "y": int(nums[1])}
    elif name == "battle_move":
        nums = re.findall(r"-?\d+", raw)
        if nums:
            return name, {"slot": int(nums[0])}
    elif name == "move":
        direction = re.search(r"UP|DOWN|LEFT|RIGHT", raw, re.IGNORECASE)
        steps = re.search(r"\d+", raw)
        if direction:
            return name, {
                "direction": direction.group().upper(),
                "steps": int(steps.group()) if steps else 1,
            }
    elif name == "press":
        buttons = [b.upper() for b in _BUTTON_RE.findall(raw)]
        if buttons:
            return name, {"buttons": buttons}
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


def format_visible_objects(
    status: Mapping[str, Any], x: Any, y: Any
) -> list[str]:
    lines: list[str] = []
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
                abs(int(obj["x"]) - x) + abs(int(obj["y"]) - y),
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    else:
        objects.sort(key=lambda obj: (int(obj["y"]), int(obj["x"])))
    for obj in objects[:MAX_VISIBLE_OBJECTS]:
        motion = "stationary" if obj.get("stationary") else "moving"
        line = f"- {sprite_observation_label(obj)} at ({obj['x']},{obj['y']}), {motion}"
        direction = adjacent_direction(x, y, int(obj["x"]), int(obj["y"]))
        if direction:
            line += f", adjacent {direction}"
        lines.append(line)
    raw_bg = status.get("bg_objects")
    bg_objects: list[dict[str, Any]] = []
    if isinstance(raw_bg, list):
        for item in raw_bg:
            if not isinstance(item, dict):
                continue
            bx, by = item.get("x"), item.get("y")
            if isinstance(bx, int) and isinstance(by, int):
                bg_objects.append(item)
    if isinstance(x, int) and isinstance(y, int):
        bg_objects.sort(
            key=lambda obj: (
                abs(int(obj["x"]) - x) + abs(int(obj["y"]) - y),
                int(obj["y"]),
                int(obj["x"]),
            )
        )
    else:
        bg_objects.sort(key=lambda obj: (int(obj["y"]), int(obj["x"])))
    for obj in bg_objects[:MAX_VISIBLE_OBJECTS]:
        kind = obj.get("kind")
        if kind not in {"sign", "PC/computer", "bookshelf", "interactable", "exit"}:
            kind = "interactable"
        line = f"- {kind} at ({obj['x']},{obj['y']})"
        direction = adjacent_direction(x, y, int(obj["x"]), int(obj["y"]))
        if direction:
            line += f", adjacent {direction}"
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


def resolve_in_front(
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    facing: str | None,
) -> str | None:
    raw = status.get("in_front")
    if isinstance(raw, str) and raw:
        return raw
    objects = status.get("objects") if isinstance(status.get("objects"), list) else []
    bg_objects = (
        status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else []
    )
    return in_front_target(
        x=x,
        y=y,
        facing=facing,
        objects=objects,
        bg_objects=bg_objects,
    )


def build_perception_log_fields(
    state: Mapping[str, Any],
    status: Mapping[str, Any],
    last_input_line: str | None = None,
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
    if isinstance(front, str) and front:
        fields["in_front"] = front
    screen_text = live.get("screen_text")
    if isinstance(screen_text, str) and screen_text:
        fields["screen_text"] = screen_text
    if last_input_line:
        fields["last_input"] = last_input_line
    return fields


def build_perception_snapshot(
    state: Mapping[str, Any],
    *,
    objective: Any = None,
    fallback_objective_key: str = "",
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
    front = resolve_in_front(status, pokemon.get("x"), pokemon.get("y"), facing)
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
    format_exits: Callable[
        [dict[str, Any], Any, Any, list[dict[str, Any]]], list[str]
    ] = lambda _status, _x, _y, _exits: []
    format_connections: Callable[
        [dict[str, Any], Any, Any, dict[str, str]], list[str]
    ] = lambda _status, _x, _y, _conns: []
    reachability_event: Callable[
        [dict[str, Any], Any, Any, dict[str, Any]], dict[str, Any]
    ] = lambda _status, _x, _y, _nav: {}
    emit_safe: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    format_visible_objects: (
        Callable[[dict[str, Any], Any, Any], list[str]] | None
    ) = None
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
    format_circuit_breaker: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    breaker_evidence: Callable[[], str] = lambda: ""
    format_route_loop: Callable[[dict[str, Any], Any, Any], str] = (
        lambda _status, _x, _y: ""
    )
    format_recent_events: Callable[[dict[str, Any]], list[str]] = lambda _status: []
    format_notes: Callable[[], str] = lambda: ""
    render_guidance: Callable[[dict[str, Any], Any], str] = (
        lambda _status, _obj: ""
    )
    last_input_line: Callable[[], str | None] = lambda: None
    format_interaction_lines: Callable[[], list[str]] = lambda: []
    goto_history_outcome: Callable[[dict[str, Any]], str] = goto_history_outcome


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
            front = resolve_in_front(status, x, y, facing)
            if front:
                lines.append(f"FACING: {facing} | IN FRONT: {front}")
            else:
                lines.append(f"FACING: {facing}")
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text.strip():
            lines.append(f'ON-SCREEN TEXT: "{screen_text.strip()}"')
        last_input = self._env.last_input_line()
        if last_input:
            lines.append(last_input)
        lines.extend(self._env.format_interaction_lines())
        return lines

    def perception_log_fields(self, status: dict[str, Any]) -> dict[str, Any]:
        return build_perception_log_fields(
            self._env.state(),
            status,
            self._env.last_input_line(),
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
        lines = [
            f"LOCATION: {status.get('map_name') or f'map {map_id}'} (map {map_id}), position ({x},{y})",
        ]
        perception_fn = self._env.perception_lines or self.perception_lines
        lines.extend(perception_fn(status, pokemon, x, y))
        current_objective = self._env.objective(status)
        lifecycle_objective: Any = current_objective
        if lifecycle_objective is None and self._env.guidance_mode() != "walkthrough":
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
        if party:
            for mon in party:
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
        lines.extend(self._env.observation_save_hints(state))
        if self._env.input_locked():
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
            mine = battle.get("my") or {}
            my_moves = format_moves(mine.get("moves") or [])
            lines.append(
                f"** IN {battle.get('kind', 'wild').upper()} BATTLE ** enemy {enemy} | "
                f"your {mine.get('species')} {mine.get('hp')}/{mine.get('max_hp')}HP — moves: {my_moves}"
            )
        if self._env.two_option_menu_ready(pokemon):
            lines.append("MENU: yes_no")
        exits = status.get("exits") or []
        nav = self._env.nav_result(status, x, y)
        if exits:
            lines.append(
                "EXITS on this map: "
                + "; ".join(self._env.format_exits(status, x, y, exits))
            )
        conns = status.get("connections") or {}
        if conns:
            lines.append(
                "CONNECTIONS: "
                + ", ".join(self._env.format_connections(status, x, y, conns))
            )
        if nav is not None:
            self._env.emit_safe(
                "reachability", self._env.reachability_event(status, x, y, nav)
            )
        visible_fn = self._env.format_visible_objects or format_visible_objects
        object_lines = visible_fn(status, x, y)
        if object_lines:
            lines.append("VISIBLE OBJECTS:")
            lines.extend(object_lines)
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
        if not self._env.loop_count_paused(status):
            if self._env.is_looping(map_id, x, y):
                self._env.increment_loop_streak()
                lines.append(
                    "!! LOOP DETECTED: you have hovered around this spot for many turns. "
                    "Stop oscillating. Pick a direction toward the current objective, "
                    "commit to 4+ steps, and do not re-enter a door you just left."
                )
            else:
                self._env.reset_loop_streak()
        breaker_line = self._env.format_circuit_breaker(status, x, y)
        if breaker_line:
            lines.append(breaker_line)
            evidence = self._env.breaker_evidence()
            if evidence:
                lines.append(evidence)
        route_loop_line = self._env.format_route_loop(status, x, y)
        if route_loop_line:
            lines.append(route_loop_line)
        event_lines = self._env.format_recent_events(status)
        if event_lines:
            lines.append("RECENT EVENTS:")
            lines.extend(event_lines)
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
    "format_bag_line",
    "format_history_action_summary",
    "format_moves",
    "format_observation_brief",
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
