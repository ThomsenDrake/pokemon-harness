"""Tool schemas, system prompt, text-tool-call recovery, and tool dispatch."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping, Sequence

if TYPE_CHECKING:
    from harness.config import HarnessConfig

TRUNCATION_RETRY_PROMPT = "The previous reply hit the length cap. Call exactly one tool now."
MEMORY_TOOL_NAMES = frozenset({"note", "update_memory"})
SEMANTIC_TOOL_NAMES = frozenset(
    {
        "interact",
        "travel_to",
        "battle_switch",
        "battle_use_item",
        "use_item",
        "party_action",
        "shop",
        "pc_pokemon",
    }
)

SYSTEM_PROMPT = """\
You are playing a Pokemon game through an emulator. The current ROM may be Pokemon \
Red/Blue or Pokemon Fire Red; trust the LOCATION, EXITS, CONNECTIONS, battle state, \
and CURRENT OBJECTIVE (or GOAL) in each observation. Prefer it over outdated NOTES. \
NOTES show the turn and objective they were written for; archived notes are omitted.

How the world works:
- The overworld is a tile grid; (x,y) has y increasing DOWNWARD (UP decreases y).
- EXITS lists this map's door/stair/mat tiles and where they lead — walk ONTO an exit \
tile to use it. Use goto(x,y) to reach any exact tile: exits, pokeballs, NPCs, doors.
- An EXIT or CONNECTION is `reachable` when it can be walked from here, `reachable via` \
a warp chain when the walk goes through a door or another map, or `not reachable from here` \
with the known reason.
- VISIBLE OBJECTS lists sprites (with appearance) and background interactables on this map and their tiles.
- CONNECTIONS lists neighbouring outdoor maps — walk past the map edge in that \
direction to cross (goto a tile on that edge, then move once more in that direction).
- Buildings are entered through their door at the bottom-front.
- goto() is precise; use move() only for short freestyle exploration.
- When text/dialogue is on screen, advance it with press(["A"]). Choose YES/NO with \
the cursor (UP/DOWN) then A. B cancels/backs out of menus.
- CONTROL is OVERWORLD, DIALOGUE, MENU, or BATTLE. LAST INPUT is what the previous \
action changed.
- KNOWN WALLS lists terrain directions that failed before from nearby tiles — do not retry them. Object-occupied tiles are listed under VISIBLE OBJECTS.
- To pick up a pokeball on a table (e.g. your starter in Oak's lab), goto the tile next \
to it, move INTO it to face it, then call take_starter() — it handles the "Do you want \
X?" and nickname prompts for you. Do not mash A through that dialogue.
- If a HUMAN STEER line is present, a person is actively watching: do exactly what it \
says THIS turn, even if it differs from the GOAL.
- A HUMAN HINT is earlier steering with its age. Weigh it against the current \
objective; it expires when the objective changes or after a bounded number of turns.
- In battle, use battle_move(slot). Pick the strongest damaging move (Bubble/Water Gun \
vs Rock; Tackle/Scratch otherwise). Status moves like Tail Whip/Growl are usually a \
waste. After "X fainted!" keep pressing A through the messages.

Rules:
- ALWAYS call exactly one tool per response. Plain text does nothing.
- Movement that doesn't change (x,y) means a wall or closed dialog — try another \
direction or press A.
- If the same approach failed twice, do something different.
- Use note() to record discoveries worth remembering (exits found, NPC hints, plans).
"""

EVAL_SYSTEM_PROMPT_BASE = """\
You are playing Pokemon through an emulator. Base every action on the screenshot \
and structured observation provided each turn.

World and observation format:
- The overworld is a tile grid with coordinates (x,y); y increases DOWNWARD (UP decreases y).
- LOCATION reports the current map and player tile (x,y).
- CONTROL is OVERWORLD, DIALOGUE, MENU, or BATTLE.
- FACING and IN FRONT identify the player's direction and adjacent tile or object.
- ON-SCREEN TEXT shows decoded text currently drawn in an open box.
- ACTIVE MENU shows the active menu kind, 0-based cursor index, selected item, and visible entries.
- LAST INPUT reports the measured state change from the previous tool call.
- EXITS lists warp tiles on the current map and their known destinations (`unknown` until traversed).
- CONNECTIONS lists outdoor map edges and their known neighbors (`unknown` until crossed).
- VISIBLE OBJECTS lists nearby sprites and interactable fixtures on the current map.
- KNOWN WALLS lists directions from nearby tiles that previously did not move.
- KNOWN FACTS lists auto-recorded game facts that invalidate when state changes.
- PLAN and NOTES are your persistent working memory across turns.

Tools and turn contract:
- Call one game tool per turn; plain text alone takes no action. You may call update_memory in the same turn alongside one game tool without spending a turn.
- move(direction, steps): walk 1-10 tiles in one direction; stops automatically on battle, warp, or collision (use multi-step sweeps instead of 1-step calls for open ground or wild encounters).
- goto(x, y): pathfind to tile (x,y) on the current map (or adjacent facing it if solid).
- press(buttons): send 1-6 Game Boy button presses (A, B, UP, DOWN, LEFT, RIGHT, START, SELECT).
- battle_move(slot): select move slot 1-4 during battle.
- run_away(): attempt to flee a wild battle.
- update_memory(plan, note_op, note_index, note_text): update PLAN and/or edit NOTES at 0 game frames.
- note(text, op, index): add, replace, or delete entries in your NOTES scratchpad.
"""

EVAL_SYSTEM_PROMPT = """\
You are playing Pokemon through an emulator. Base every action on the screenshot \
and structured observation provided each turn.

World and observation format:
- The overworld is a tile grid with coordinates (x,y); y increases DOWNWARD (UP decreases y).
- LOCATION reports the current map and player tile (x,y).
- CONTROL is OVERWORLD, DIALOGUE, MENU, or BATTLE.
- FACING and IN FRONT identify the player's direction and adjacent tile or object.
- ON-SCREEN TEXT shows decoded text currently drawn in an open box.
- ACTIVE MENU shows the active menu kind, 0-based cursor index, selected item, and visible entries.
- LAST INPUT reports the measured state change from the previous tool call.
- EXITS lists warp tiles on the current map and their known destinations (`unknown` until traversed).
- CONNECTIONS lists outdoor map edges and their known neighbors (`unknown` until crossed).
- VISIBLE OBJECTS lists nearby sprites and interactable fixtures on the current map.
- KNOWN WALLS lists directions from nearby tiles that previously did not move.
- KNOWN FACTS lists auto-recorded game facts that invalidate when state changes.
- PLAN and NOTES are your persistent working memory across turns.

Tools and turn contract:
- Call one game tool per turn; plain text alone takes no action. You may call update_memory in the same turn alongside one game tool without spending a turn.
- move(direction, steps): walk 1-10 tiles in one direction; stops automatically on battle, warp, or collision (use multi-step sweeps instead of 1-step calls for open ground or wild encounters).
- goto(x, y) / travel_to(destination): pathfind to tile (x,y) on the current map (or adjacent facing it if solid), or travel across previously traversed warps and connections to a discovered map.
- interact(x?, y?): optionally walk adjacent and face (x,y), then press A once in overworld or dialogue.
- press(buttons): send 1-6 Game Boy button presses (A, B, UP, DOWN, LEFT, RIGHT, START, SELECT).
- battle_move(slot) / run_away(): select move slot 1-4 or attempt to flee a wild battle.
- battle_switch(party_slot) / battle_use_item(item_name, target_slot?): switch to party slot 1-6 or use a bag item in battle.
- use_item(item_name, target_slot?) / party_action(action, slot, second_slot?, move_name?, fly_destination?): use an overworld bag item or switch/use a party field move.
- shop(action, item_name?, quantity?) / pc_pokemon(action, slot?, box?): list/buy/sell at a Mart or list/withdraw/deposit/change_box at a PC.
- update_memory(plan, note_op, note_index, note_text) / note(text, op, index): update PLAN and/or edit NOTES.
"""


def _use_eval_surface(config: HarnessConfig | None) -> bool:
    if config is None:
        return False
    return (not config.strategy_prompt) or (config.guidance_mode == "none")


def system_prompt_for_config(config: HarnessConfig | None = None) -> str:
    if _use_eval_surface(config):
        if config is not None and not config.semantic_actions:
            return EVAL_SYSTEM_PROMPT_BASE
        return EVAL_SYSTEM_PROMPT
    return SYSTEM_PROMPT

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "Walk up to 8 tiles in one direction. Returns new position and whether you actually moved (false = wall/obstacle).",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["UP", "DOWN", "LEFT", "RIGHT"]},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "required": ["direction", "steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goto",
            "description": "Walk toward an exact tile (x,y) on the CURRENT map. Handles obstacles using known walls; stops on arrival, on a map change, or if truly blocked. Use this to reach exits, pokeballs, NPCs, and doors precisely. If (x,y) is a solid object, stops on a reachable neighbouring tile facing it; press A to interact.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0, "maximum": 255},
                    "y": {"type": "integer", "minimum": 0, "maximum": 255},
                },
                "required": ["x", "y"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "press",
            "description": "Press a short sequence of buttons (for dialogue, menus, signs). A=confirm/advance text, B=cancel/back, START=main menu, arrows=cursor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "buttons": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["A", "B", "UP", "DOWN", "LEFT", "RIGHT", "START", "SELECT"]},
                        "minItems": 1,
                        "maxItems": 6,
                    }
                },
                "required": ["buttons"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "battle_move",
            "description": "In battle: use the move in the given slot (1-4, matching the observation). Handles the FIGHT menu automatically and reports the move that was actually used plus HP on both sides.",
            "parameters": {
                "type": "object",
                "properties": {"slot": {"type": "integer", "minimum": 1, "maximum": 4}},
                "required": ["slot"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "take_starter",
            "description": "In Oak's lab, when standing next to a pokeball and FACING it (goto the tile below/beside it and move into it first): pick it up. Confirms the 'Do you want X?' prompt with YES and declines the nickname prompt automatically, without overshooting into the naming screen. Use this instead of pressing A through the pickup.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_away",
            "description": "In a WILD battle: try to flee. Does not work against trainers.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note",
            "description": "Save a short note to your persistent scratchpad (shown every turn, survives checkpoints). Use for discoveries, plans, and reminders. Notes are stamped with the current turn and objective. Notes are yours; replace or delete ones that are wrong or outdated. Indexes refer to the active NOTES list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": 300},
                    "op": {"type": "string", "enum": ["add", "replace", "delete"]},
                    "index": {"type": "integer", "minimum": 1},
                },
                "required": [],
            },
        },
    },
]

SEMANTIC_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "interact",
            "description": "In overworld or dialogue, optionally walk adjacent and face tile (x,y), then press A once. Aborts without pressing A if walking is interrupted or blocked.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0, "maximum": 255},
                    "y": {"type": "integer", "minimum": 0, "maximum": 255},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "battle_switch",
            "description": "In battle, switch to party slot 1-6 (matching the observation). Works during a normal battle turn or a forced switch prompt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "party_slot": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": ["party_slot"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "battle_use_item",
            "description": "In battle, use an item from your bag by name (e.g. Poke Ball, Potion). Supply 1-based target_slot for items that target a party member.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name": {"type": "string", "minLength": 1, "maxLength": 64},
                    "target_slot": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": ["item_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "use_item",
            "description": "In the overworld, open the bag and use an item by name (medicine, field items, or TMs/HMs). Supply 1-based target_slot for items targeting a party member.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_name": {"type": "string", "minLength": 1, "maxLength": 64},
                    "target_slot": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": ["item_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "party_action",
            "description": "In the overworld, open the party menu to swap two party slots (action='switch', slot + second_slot) or use a known field move (action='field_move', slot, optional move_name and fly_destination).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["switch", "field_move"]},
                    "slot": {"type": "integer", "minimum": 1, "maximum": 6},
                    "second_slot": {"type": "integer", "minimum": 1, "maximum": 6},
                    "move_name": {"type": "string", "minLength": 1, "maxLength": 32},
                    "fly_destination": {"type": "string", "minLength": 1, "maxLength": 48},
                },
                "required": ["action", "slot"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "shop",
            "description": "At a Mart clerk, list available stock (action='list'), buy an item (action='buy', item_name, quantity), or sell a bag item (action='sell', item_name, quantity).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "buy", "sell"]},
                    "item_name": {"type": "string", "minLength": 1, "maxLength": 64},
                    "quantity": {"type": "integer", "minimum": 1, "maximum": 99},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "pc_pokemon",
            "description": "At a Pokemon Storage System PC, list the current box (action='list'), withdraw a boxed Pokemon (action='withdraw', slot), deposit a party member (action='deposit', slot), or switch boxes (action='change_box', box 1-12).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "withdraw", "deposit", "change_box"],
                    },
                    "slot": {"type": "integer", "minimum": 1, "maximum": 20},
                    "box": {"type": "integer", "minimum": 1, "maximum": 12},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "travel_to",
            "description": "Navigate across previously traversed warps and outdoor connections to a discovered map name. Stops immediately on battle, dialogue, menu, or blocked path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "destination": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 64,
                    },
                },
                "required": ["destination"],
            },
        },
    },
]

EVAL_SEMANTIC_TOOLS: list[dict[str, Any]] = SEMANTIC_TOOLS

EVAL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "move",
            "description": "Walk 1-10 tiles in one direction; stops automatically on battle, warp, or collision. Use multi-step sweeps instead of 1-step calls when crossing open ground or searching for wild encounters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["UP", "DOWN", "LEFT", "RIGHT"]},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["direction", "steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "goto",
            "description": "Pathfind to tile (x,y) on the current map using known walls and collision; stops on arrival, map change, interruption, or when blocked. If (x,y) is solid, stops on a reachable adjacent tile facing it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0, "maximum": 255},
                    "y": {"type": "integer", "minimum": 0, "maximum": 255},
                },
                "required": ["x", "y"],
            },
        },
    },
    SEMANTIC_TOOLS[0],
    SEMANTIC_TOOLS[7],
    {
        "type": "function",
        "function": {
            "name": "press",
            "description": "Send 1-6 Game Boy button presses (A, B, UP, DOWN, LEFT, RIGHT, START, SELECT).",
            "parameters": {
                "type": "object",
                "properties": {
                    "buttons": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["A", "B", "UP", "DOWN", "LEFT", "RIGHT", "START", "SELECT"]},
                        "minItems": 1,
                        "maxItems": 6,
                    }
                },
                "required": ["buttons"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "battle_move",
            "description": "In battle, select move slot 1-4 (matching the observation) and report the resulting move and HP.",
            "parameters": {
                "type": "object",
                "properties": {"slot": {"type": "integer", "minimum": 1, "maximum": 4}},
                "required": ["slot"],
            },
        },
    },
    SEMANTIC_TOOLS[1],
    SEMANTIC_TOOLS[2],
    {
        "type": "function",
        "function": {
            "name": "run_away",
            "description": "In a wild battle, attempt to flee.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    SEMANTIC_TOOLS[3],
    SEMANTIC_TOOLS[4],
    SEMANTIC_TOOLS[5],
    SEMANTIC_TOOLS[6],
    {
        "type": "function",
        "function": {
            "name": "update_memory",
            "description": "Update your current PLAN and/or add, replace, or delete an entry in NOTES without spending a game turn. May be called in the same turn alongside one game tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "plan": {
                        "type": "string",
                        "maxLength": 400,
                        "description": "Concise current plan (empty string clears PLAN).",
                    },
                    "note_op": {
                        "type": "string",
                        "enum": ["add", "replace", "delete"],
                    },
                    "note_index": {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "note_text": {
                        "type": "string",
                        "maxLength": 300,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "note",
            "description": "Add, replace, or delete an entry in your persistent NOTES scratchpad (shown each turn). Indexes refer to the 1-based active NOTES list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "maxLength": 300},
                    "op": {"type": "string", "enum": ["add", "replace", "delete"]},
                    "index": {"type": "integer", "minimum": 1},
                },
                "required": [],
            },
        },
    },
]

_TEXT_TOOL_RE = re.compile(
    r"\b(move|goto|travel_to|interact|press|battle_move|battle_switch|battle_use_item|use_item|party_action|shop|pc_pokemon|run_away|note|update_memory|take_starter)\s*\(([^)]*)\)",
    re.IGNORECASE,
)
_TEXT_TOOL_HEAD_RE = re.compile(
    r"\b(move|goto|travel_to|interact|press|battle_move|battle_switch|battle_use_item|use_item|party_action|shop|pc_pokemon|run_away|note|update_memory|take_starter)\s*\(",
    re.IGNORECASE,
)
_TRAVEL_TO_KW_RE = re.compile(
    r"""(?P<key>destination)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>[A-Za-z0-9 .'\-éÉ]+))""",
    re.IGNORECASE,
)
_BATTLE_USE_ITEM_KW_RE = re.compile(
    r"""(?P<key>item_name|target_slot)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|[A-Za-z0-9 .'\-éÉ]+))""",
    re.IGNORECASE,
)
_PARTY_ACTION_KW_RE = re.compile(
    r"""(?P<key>action|slot|second_slot|move_name|fly_destination)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|[A-Za-z0-9_ .'\-éÉ]+))""",
    re.IGNORECASE,
)
_SHOP_KW_RE = re.compile(
    r"""(?P<key>action|item_name|quantity)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|[A-Za-z0-9_ .'\-éÉ]+))""",
    re.IGNORECASE,
)
_PC_POKEMON_KW_RE = re.compile(
    r"""(?P<key>action|slot|box)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|[A-Za-z0-9_]+))""",
    re.IGNORECASE,
)
_XY_KW_RE = re.compile(r"\b(?P<key>[xy])\s*[:=]\s*(?P<val>-?\d+)\b", re.IGNORECASE)
_NOTE_CALL_RE = re.compile(r"\bnote\s*\(", re.IGNORECASE)
_UPDATE_MEMORY_CALL_RE = re.compile(r"\bupdate_memory\s*\(", re.IGNORECASE)
_NOTE_KW_RE = re.compile(
    r"""(?P<key>op|index|text)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|add|append|replace|delete))""",
    re.IGNORECASE,
)
_UPDATE_MEMORY_KW_RE = re.compile(
    r"""(?P<key>plan|note_op|note_index|note_text)\s*[:=]\s*(?:"""
    r""""(?P<dq>(?:\\.|[^"\\])*)"|"""
    r"""'(?P<sq>(?:\\.|[^'\\])*)'|"""
    r"""(?P<bare>-?\d+|add|append|replace|delete))""",
    re.IGNORECASE,
)
_BUTTON_RE = re.compile(r"START|SELECT|UP|DOWN|LEFT|RIGHT|A|B", re.IGNORECASE)


def _paren_span_at(content: str, open_idx: int) -> tuple[str, int] | None:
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
                return content[open_idx + 1 : i], i + 1
    return None


def _paren_args_at(content: str, open_idx: int) -> str | None:
    span = _paren_span_at(content, open_idx)
    return span[0] if span is not None else None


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


def _parse_update_memory_text_args(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    parsed: dict[str, Any] = {}
    for match in _UPDATE_MEMORY_KW_RE.finditer(raw):
        key = match.group("key").lower()
        if match.group("dq") is not None:
            value: Any = match.group("dq")
        elif match.group("sq") is not None:
            value = match.group("sq")
        else:
            value = match.group("bare")
        if key == "note_index" and isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            value = int(value)
        parsed[key] = value
    if parsed:
        return parsed
    if raw:
        return {"plan": raw.strip("\"'")}
    return {}


def _parse_battle_use_item_text_args(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj:
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    parsed: dict[str, Any] = {}
    for match in _BATTLE_USE_ITEM_KW_RE.finditer(raw):
        key = match.group("key").lower()
        if match.group("dq") is not None:
            value: Any = match.group("dq")
        elif match.group("sq") is not None:
            value = match.group("sq")
        else:
            value = match.group("bare").strip()
        if key == "target_slot" and isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            value = int(value)
        parsed[key] = value
    if "item_name" in parsed:
        return parsed
    parts = [part.strip() for part in raw.split(",", 1)]
    item = parts[0].strip("\"'").strip()
    if not item:
        return None
    out: dict[str, Any] = {"item_name": item}
    if len(parts) > 1:
        num = re.search(r"-?\d+", parts[1])
        if num:
            out["target_slot"] = int(num.group())
    return out


def _parse_xy_text_args(raw: str) -> dict[str, Any] | None:
    named: dict[str, int] = {}
    for match in _XY_KW_RE.finditer(raw):
        named[match.group("key").lower()] = int(match.group("val"))
    if "x" in named and "y" in named:
        return {"x": named["x"], "y": named["y"]}
    if named:
        return dict(named)
    nums = re.findall(r"-?\d+", raw)
    if len(nums) >= 2:
        return {"x": int(nums[0]), "y": int(nums[1])}
    return None


def _parse_kw_regex_args(
    raw: str, pattern: re.Pattern[str], int_keys: frozenset[str]
) -> dict[str, Any] | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj:
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    parsed: dict[str, Any] = {}
    for match in pattern.finditer(raw):
        key = match.group("key").lower()
        if match.group("dq") is not None:
            value: Any = match.group("dq")
        elif match.group("sq") is not None:
            value = match.group("sq")
        else:
            value = match.group("bare").strip()
        if key in int_keys and isinstance(value, str) and re.fullmatch(r"-?\d+", value):
            value = int(value)
        parsed[key] = value
    return parsed or None


def _parse_party_action_text_args(raw: str) -> dict[str, Any] | None:
    parsed = _parse_kw_regex_args(raw, _PARTY_ACTION_KW_RE, frozenset({"slot", "second_slot"}))
    if parsed and "action" in parsed:
        return parsed
    parts = [part.strip().strip("\"'").strip() for part in raw.split(",") if part.strip()]
    if len(parts) >= 2 and parts[0].lower() in {"switch", "field_move"}:
        out: dict[str, Any] = {"action": parts[0].lower()}
        if re.fullmatch(r"-?\d+", parts[1]):
            out["slot"] = int(parts[1])
        if len(parts) >= 3:
            if out["action"] == "switch" and re.fullmatch(r"-?\d+", parts[2]):
                out["second_slot"] = int(parts[2])
            elif out["action"] == "field_move":
                out["move_name"] = parts[2]
        if len(parts) >= 4 and out["action"] == "field_move":
            out["fly_destination"] = parts[3]
        return out
    return parsed


def _parse_shop_text_args(raw: str) -> dict[str, Any] | None:
    parsed = _parse_kw_regex_args(raw, _SHOP_KW_RE, frozenset({"quantity"}))
    if parsed and "action" in parsed:
        return parsed
    parts = [part.strip().strip("\"'").strip() for part in raw.split(",") if part.strip()]
    if parts and parts[0].lower() in {"list", "buy", "sell"}:
        out: dict[str, Any] = {"action": parts[0].lower()}
        if len(parts) >= 2:
            out["item_name"] = parts[1]
        if len(parts) >= 3 and re.fullmatch(r"-?\d+", parts[2]):
            out["quantity"] = int(parts[2])
        return out
    return parsed


def _parse_pc_pokemon_text_args(raw: str) -> dict[str, Any] | None:
    parsed = _parse_kw_regex_args(raw, _PC_POKEMON_KW_RE, frozenset({"slot", "box"}))
    if parsed and "action" in parsed:
        return parsed
    parts = [part.strip().strip("\"'").strip() for part in raw.split(",") if part.strip()]
    if parts and parts[0].lower() in {"list", "withdraw", "deposit", "change_box"}:
        out: dict[str, Any] = {"action": parts[0].lower()}
        if len(parts) >= 2 and re.fullmatch(r"-?\d+", parts[1]):
            key = "box" if out["action"] == "change_box" else "slot"
            out[key] = int(parts[1])
        return out
    return parsed


def _parse_travel_to_text_args(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and isinstance(obj.get("destination"), str) and obj["destination"].strip():
                return {"destination": obj["destination"].strip()}
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and isinstance(obj.get("destination"), str) and obj["destination"].strip():
            return {"destination": obj["destination"].strip()}
    except (json.JSONDecodeError, ValueError):
        pass
    match = _TRAVEL_TO_KW_RE.search(raw)
    if match is not None:
        if match.group("dq") is not None:
            dest = match.group("dq").strip()
        elif match.group("sq") is not None:
            dest = match.group("sq").strip()
        else:
            dest = match.group("bare").strip()
        if dest:
            return {"destination": dest}
    stripped = raw.strip("\"'").strip()
    return {"destination": stripped} if stripped else None


def _parse_single_text_tool_args(name: str, raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if name == "note":
        return _parse_note_text_args(raw)
    if name == "update_memory":
        return _parse_update_memory_text_args(raw)
    if name == "travel_to":
        return _parse_travel_to_text_args(raw)
    if name in ("battle_use_item", "use_item"):
        return _parse_battle_use_item_text_args(raw)
    if name == "party_action":
        return _parse_party_action_text_args(raw)
    if name == "shop":
        return _parse_shop_text_args(raw)
    if name == "pc_pokemon":
        return _parse_pc_pokemon_text_args(raw)
    if name in ("run_away", "take_starter"):
        return {}
    if name == "interact" and not raw:
        return {}
    if raw.startswith("{") and raw.endswith("}"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj:
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    try:
        obj = json.loads("{" + raw + "}")
        if isinstance(obj, dict) and obj:
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    if name == "goto":
        parsed_xy = _parse_xy_text_args(raw)
        if parsed_xy is not None and "x" in parsed_xy and "y" in parsed_xy:
            return parsed_xy
    elif name == "interact":
        return _parse_xy_text_args(raw)
    elif name == "battle_move":
        nums = re.findall(r"-?\d+", raw)
        if nums:
            return {"slot": int(nums[0])}
    elif name == "battle_switch":
        nums = re.findall(r"-?\d+", raw)
        if nums:
            return {"party_slot": int(nums[0])}
    elif name == "move":
        direction = re.search(r"UP|DOWN|LEFT|RIGHT", raw, re.IGNORECASE)
        steps = re.search(r"\d+", raw)
        if direction:
            return {
                "direction": direction.group().upper(),
                "steps": int(steps.group()) if steps else 1,
            }
    elif name == "press":
        buttons = [b.upper() for b in _BUTTON_RE.findall(raw)]
        if buttons:
            return {"buttons": buttons}
    return None


def parse_text_tool_calls(content: str | None) -> list[tuple[str, dict[str, Any]]]:
    if not content:
        return []
    calls: list[tuple[str, dict[str, Any]]] = []
    cursor = 0
    while cursor < len(content):
        match = _TEXT_TOOL_HEAD_RE.search(content, cursor)
        if match is None:
            break
        name = match.group(1).lower()
        open_idx = match.end() - 1
        span = _paren_span_at(content, open_idx)
        if span is None:
            cursor = match.end()
            continue
        raw, next_cursor = span
        cursor = next_cursor
        args = _parse_single_text_tool_args(name, raw)
        if args is not None:
            calls.append((name, args))
    return calls


def parse_text_tool_call(content: str | None) -> tuple[str, dict[str, Any]] | None:
    calls = parse_text_tool_calls(content)
    return calls[-1] if calls else None


def _schema_name(schema: Mapping[str, Any]) -> str:
    fn = schema.get("function")
    if isinstance(fn, Mapping):
        name = fn.get("name")
        if isinstance(name, str):
            return name
    return ""


def tool_names(schemas: Sequence[Mapping[str, Any]] = TOOLS) -> tuple[str, ...]:
    return tuple(name for schema in schemas if (name := _schema_name(schema)))


def filter_tool_schemas(
    schemas: Sequence[Mapping[str, Any]] = TOOLS,
    *,
    include: Collection[str] | None = None,
    exclude: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    include_set = set(include) if include is not None else None
    exclude_set = set(exclude) if exclude is not None else set()
    out: list[dict[str, Any]] = []
    for schema in schemas:
        name = _schema_name(schema)
        if include_set is not None and name not in include_set:
            continue
        if name in exclude_set:
            continue
        out.append(dict(schema))
    return out


def tool_schemas_for_config(config: HarnessConfig | None = None) -> list[dict[str, Any]]:
    source = EVAL_TOOLS if _use_eval_surface(config) else TOOLS
    schemas = [dict(schema) for schema in source]
    if config is None:
        return schemas
    if not config.semantic_actions:
        return [
            schema
            for schema in schemas
            if _schema_name(schema) not in SEMANTIC_TOOL_NAMES
        ]
    existing = set(tool_names(schemas))
    for schema in SEMANTIC_TOOLS:
        if _schema_name(schema) not in existing:
            schemas.append(dict(schema))
    return schemas


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return dict(raw), None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, f"invalid tool arguments: malformed JSON ({exc.msg})"
        if not isinstance(parsed, dict):
            return None, "invalid tool arguments: expected JSON object"
        return parsed, None
    return None, "invalid tool arguments: expected JSON object"


@dataclass(frozen=True)
class ToolRegistryEnv:
    tool_move: Callable[[str, int], dict[str, Any]]
    tool_goto: Callable[[int, int], dict[str, Any]]
    tool_press: Callable[[list[str]], dict[str, Any]]
    tool_battle_move: Callable[[int], dict[str, Any]]
    tool_take_starter: Callable[[], dict[str, Any]]
    tool_run_away: Callable[[], dict[str, Any]]
    tool_note: Callable[[dict[str, Any] | str], dict[str, Any]]
    perception_snapshot: Callable[[], dict[str, Any]]
    record_last_input: Callable[
        [str, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any] | None],
        None,
    ]
    update_interaction: Callable[[str, dict[str, Any], dict[str, Any], dict[str, Any]], None]
    history_action_summary: Callable[[list[dict[str, Any]]], str]
    set_last_tool: Callable[[dict[str, Any]], None]
    append_recent_action: Callable[[str], None]
    sync_breaker_after_action: Callable[[dict[str, Any]], None]
    tool_update_memory: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    tool_interact: Callable[[int | None, int | None], dict[str, Any]] | None = None
    tool_travel_to: Callable[[str], dict[str, Any]] | None = None
    tool_battle_switch: Callable[[int], dict[str, Any]] | None = None
    tool_battle_use_item: Callable[[str, int | None], dict[str, Any]] | None = None
    tool_use_item: Callable[[str, int | None], dict[str, Any]] | None = None
    tool_party_action: Callable[[str, int, int | None, str | None, str | None], dict[str, Any]] | None = None
    tool_shop: Callable[[str, str | None, int], dict[str, Any]] | None = None
    tool_pc_pokemon: Callable[[str, int | None, int | None], dict[str, Any]] | None = None
    dispatch_tool: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None


class ToolRegistry:
    def __init__(
        self,
        env: ToolRegistryEnv,
        *,
        schemas: Sequence[Mapping[str, Any]] | None = None,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self._env = env
        self._schemas: list[dict[str, Any]] = (
            [dict(schema) for schema in schemas] if schemas is not None else list(TOOLS)
        )
        self._allowed_names: frozenset[str] = frozenset(tool_names(self._schemas))
        self._system_prompt = system_prompt

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return self._schemas

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def parse_text_call(self, content: str | None) -> tuple[str, dict[str, Any]] | None:
        parsed = parse_text_tool_call(content)
        if parsed is not None and parsed[0] not in self._allowed_names:
            return None
        return parsed

    def parse_text_calls(self, content: str | None) -> list[tuple[str, dict[str, Any]]]:
        return [
            (name, args)
            for name, args in parse_text_tool_calls(content)
            if name in self._allowed_names
        ]

    def dispatch_tool(self, name: str, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {"error": "invalid tool arguments: expected JSON object"}
        if name not in self._allowed_names:
            return {"error": f"unknown tool: {name}"}
        if name == "move":
            return self._env.tool_move(
                args.get("direction", "UP"),
                args.get("steps", 1),
            )
        if name == "goto":
            return self._env.tool_goto(
                int(args.get("x", 0)),
                int(args.get("y", 0)),
            )
        if name == "interact":
            if self._env.tool_interact is None:
                return {"error": "unknown tool: interact"}
            return self._env.tool_interact(args.get("x"), args.get("y"))
        if name == "travel_to":
            if self._env.tool_travel_to is None:
                return {"error": "unknown tool: travel_to"}
            dest = args.get("destination")
            if not isinstance(dest, str):
                return {"ok": False, "arrived": False, "error": "destination must be a string"}
            return self._env.tool_travel_to(dest)
        if name == "press":
            return self._env.tool_press(list(args.get("buttons") or ["A"]))
        if name == "battle_move":
            return self._env.tool_battle_move(args.get("slot", 1))
        if name == "battle_switch":
            if self._env.tool_battle_switch is None:
                return {"error": "unknown tool: battle_switch"}
            raw_slot = args.get("party_slot")
            if isinstance(raw_slot, bool) or raw_slot is None:
                return {"ok": False, "error": "party_slot must be an integer between 1 and 6"}
            try:
                slot = int(raw_slot)
            except (TypeError, ValueError):
                return {"ok": False, "error": "party_slot must be an integer between 1 and 6"}
            return self._env.tool_battle_switch(slot)
        if name == "battle_use_item":
            if self._env.tool_battle_use_item is None:
                return {"error": "unknown tool: battle_use_item"}
            return self._env.tool_battle_use_item(
                args.get("item_name", ""),
                args.get("target_slot"),
            )
        if name == "use_item":
            if self._env.tool_use_item is None:
                return {"error": "unknown tool: use_item"}
            return self._env.tool_use_item(
                args.get("item_name", ""),
                args.get("target_slot"),
            )
        if name == "party_action":
            if self._env.tool_party_action is None:
                return {"error": "unknown tool: party_action"}
            raw_slot = args.get("slot")
            if isinstance(raw_slot, bool) or raw_slot is None:
                return {"ok": False, "error": "slot must be an integer between 1 and 6"}
            try:
                slot = int(raw_slot)
            except (TypeError, ValueError):
                return {"ok": False, "error": "slot must be an integer between 1 and 6"}
            return self._env.tool_party_action(
                args.get("action", ""),
                slot,
                args.get("second_slot"),
                args.get("move_name"),
                args.get("fly_destination"),
            )
        if name == "shop":
            if self._env.tool_shop is None:
                return {"error": "unknown tool: shop"}
            raw_qty = args.get("quantity", 1)
            if isinstance(raw_qty, bool):
                return {"ok": False, "error": "quantity must be an integer between 1 and 99"}
            try:
                qty = int(raw_qty) if raw_qty is not None else 1
            except (TypeError, ValueError):
                return {"ok": False, "error": "quantity must be an integer between 1 and 99"}
            return self._env.tool_shop(
                args.get("action", ""),
                args.get("item_name"),
                qty,
            )
        if name == "pc_pokemon":
            if self._env.tool_pc_pokemon is None:
                return {"error": "unknown tool: pc_pokemon"}
            return self._env.tool_pc_pokemon(
                args.get("action", ""),
                args.get("slot"),
                args.get("box"),
            )
        if name == "take_starter":
            return self._env.tool_take_starter()
        if name == "run_away":
            return self._env.tool_run_away()
        if name == "note":
            return self._env.tool_note(args)
        if name == "update_memory":
            if self._env.tool_update_memory is None:
                return {"error": "unknown tool: update_memory"}
            return self._env.tool_update_memory(args)
        return {"error": f"unknown tool: {name}"}

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        is_memory = name in MEMORY_TOOL_NAMES
        before = None
        if not is_memory:
            try:
                before = self._env.perception_snapshot()
            except Exception:
                before = None
        dispatcher = self._env.dispatch_tool or self.dispatch_tool
        result = dispatcher(name, args)
        if not is_memory:
            safe_args = dict(args) if isinstance(args, dict) else {}
            self._env.set_last_tool(
                {
                    "name": name,
                    "args": safe_args,
                    "result": result,
                }
            )
            if before is not None:
                try:
                    after = self._env.perception_snapshot()
                    self._env.record_last_input(
                        name,
                        safe_args,
                        before,
                        after,
                        result if isinstance(result, dict) else None,
                    )
                    if name != "press":
                        self._env.update_interaction(name, safe_args, before, after)
                except Exception:
                    pass
            summary = self._env.history_action_summary(
                [{"tool": name, "args": safe_args, "result": result}]
            )
            if summary:
                self._env.append_recent_action(summary)
        self._env.sync_breaker_after_action(result)
        return result
