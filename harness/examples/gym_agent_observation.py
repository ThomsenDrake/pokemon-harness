"""Observation/prompt text builders for the Gym Agent.

Split from gym_agent.py (piece 1 of the planned module split): the pure
formatting helpers plus the cross-turn history line builders. Helpers that
read agent state keep their original signatures and are re-attached to
GymAgent as class attributes in gym_agent.py.
"""
from __future__ import annotations

import json
import re
from typing import Any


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
    """Return the argument text inside a parenthesized call, respecting quotes."""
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
    """Parse a text-form note() call, including replace/delete kwargs."""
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
    """Recover a tool call from an assistant's *text* when it returned no structured one.

    Some OpenRouter models (e.g. qwen) ignore the tool-call protocol and instead write the
    call into the message content as text — `move("direction":"DOWN","steps":1)`,
    `press(["A"])`, `goto(7,4)`, `battle_move(1)`. Without this the harness sees "no tool
    call" and burns the whole turn. We take the LAST recognizable call (the model's final
    decision) and normalize its args to what `_execute_tool` expects.
    """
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
    # Named-arg object first: move("direction":"UP","steps":2) -> {"direction":...}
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
            return name, {"direction": direction.group().upper(), "steps": int(steps.group()) if steps else 1}
    elif name == "press":
        buttons = [b.upper() for b in _BUTTON_RE.findall(raw)]
        if buttons:
            return name, {"buttons": buttons}
    return None


def _strip_image_urls(value: Any) -> Any:
    if isinstance(value, list):
        return [_strip_image_urls(item) for item in value]
    if isinstance(value, dict):
        return {
            k: "<image>" if k == "url" and isinstance(v, str) and v.startswith("data:image/") else _strip_image_urls(v)
            for k, v in value.items()
        }
    return value


def _story_progress_line(status: dict[str, Any]) -> str | None:
    """Compact Gen 1 story flags for the prompt. Empty when unlabeled/pregame."""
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


def _format_moves(moves: list[Any]) -> str:
    """Occupied slots only: `slot N: NAME cur/max PP`."""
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


def _format_bag_line(status: dict[str, Any]) -> str | None:
    """Full bag with quantities; key items marked. None when bag is unlabeled."""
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


def _observation_brief(self, status: dict[str, Any] | None = None) -> str:
    """Compact location line from one live snapshot.

    Callers used to pass the pre-action status while this read post-action
    x/y from RAM, so a Pokecenter exit was remembered as
    `Viridian Pokecenter (23,26)`.
    """
    state = self.state()
    live = state.get("status") or status or {}
    pokemon = state.get("pokemon") or {}
    battle = live.get("battle")
    battle_part = f" BATTLE vs {battle.get('enemy_species')}" if battle else ""
    map_name = live.get("map_name") or (status or {}).get("map_name")
    return (
        f"{map_name} ({pokemon.get('x')},{pokemon.get('y')}){battle_part}"
    )


def _history_action_summary(self, actions: list[dict[str, Any]]) -> str:
    """Keep the tool outcome in cross-turn memory. Next turn only sees this line."""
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
            outcome = self._goto_history_outcome(result)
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


def _goto_history_outcome(result: dict[str, Any]) -> str:
    if result.get("arrived"):
        return "arrived"
    if result.get("arrived_adjacent"):
        return "arrived adjacent"
    if result.get("no_path"):
        return "no_path"
    interrupted = result.get("interrupted")
    if isinstance(interrupted, str) and interrupted.startswith("interrupted by "):
        return f"interrupted({interrupted.removeprefix('interrupted by ')})"
    if result.get("in_battle"):
        return "interrupted(battle)"
    if result.get("entered_new_map"):
        return "entered new map"
    return ""
