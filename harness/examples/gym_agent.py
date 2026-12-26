"""
Gym Agent — a harness built to actually reach and beat the first gym.

What makes it stronger than the earlier examples:
- Rich text observation from RAM every turn (location, party with moves/PP,
  battle state with both sides' HP) alongside the screenshot, so even a very
  cheap model has the facts it needs.
- Deterministic battle macros: `battle_move(slot)` navigates the FIGHT menu
  using live 1-based cursor reads (Gen 1 remembers the last move) instead of
  hoping the LLM presses the right buttons.
- Learned wall map: failed moves are remembered per map and replayed into the
  observation, so the agent stops bumping into the same furniture.
- Persistent scratchpad notes that survive checkpoints and rollbacks.
- A MetaHarness supervisor (harness/meta.py): milestone curriculum with goal
  prompts, auto-checkpoint per milestone, blackout/stuck rollback, model
  escalation, and a hard budget.

Model defaults to openai/gpt-5-nano (see harness/meta.py); override with
POKEMON_AGENT_MODEL / POKEMON_ESCALATION_MODEL.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from typing import Any

from dotenv import load_dotenv

from env.nav_graph import (
    describe_outside_warp,
    door_for_tile,
    format_label,
    format_outside_warp,
    query_reachability,
)
from env.pokered_names import MOVE_NAMES
from env.sprites_gen1 import MAX_VISIBLE_OBJECTS, adjacent_direction, sprite_label
from env.text_gen1 import (
    classify_control,
    facing_name,
    in_front_target,
    text_box_open,
)
from harness import PokemonAgent
from harness.durable_memory import (
    DEFAULT_MEMORY_INTERVAL_SEC,
    atomic_write_json,
    durable_payload,
    geography_mismatch_reason,
    history_from_payload,
    identity_from_status,
    identity_ready,
    live_memory_path,
    load_memory_file,
    memory_mismatch_reason,
    memory_path_from_env,
    merge_learned_warps,
    play_time_minutes,
    rom_stem,
)
from harness.llm import (
    LLMCallError,
    LLMCancelledError,
    LLMClient,
    LLMResponseParseError,
    budget_usd_for_models,
    assistant_content_present,
    completion_hit_cap,
    gym_completion_kwargs,
    gym_history_assistant_message,
    gym_system_message,
    max_completion_tokens_from_env,
    provider_from_env,
    resolve_agent_model,
    sanitize_chat_messages,
)
from harness.meta import (
    FRLG_MILESTONES,
    POST_BOULDER_KEYS,
    MetaConfig,
    MetaHarness,
    default_escalation_model,
)
from harness.objectives import STEPS

load_dotenv()

MAX_TOOL_CALLS_PER_TURN = 6
MAX_HISTORY_TURNS = 10


def _gym_budget_usd() -> float:
    start = resolve_agent_model()
    return budget_usd_for_models(start, default_escalation_model(start))


BUDGET_USD = _gym_budget_usd()


def _stop_after_badge_enabled() -> bool:
    raw = os.environ.get("POKEMON_STOP_AFTER_BADGE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _steer_max_turns() -> int:
    raw = os.environ.get("POKEMON_STEER_MAX_TURNS", "").strip()
    if not raw:
        return DEFAULT_STEER_MAX_TURNS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_STEER_MAX_TURNS
    return value if value > 0 else DEFAULT_STEER_MAX_TURNS
# A Gen 1 step takes ~16 frames AFTER the input registers, and pressing a
# direction you are not facing spends ~8 frames just turning. Read position
# only after the step animation has fully committed.
MOVE_SETTLE_FRAMES = 24
# Turn in place without the 16-frame walk hold, which can hop a ledge after the turn.
TURN_FRAMES = 8
MAX_NOTES_CHARS = 1200
DEFAULT_STEER_MAX_TURNS = 20
MAX_RECENT_ACTIONS = 20
HUMAN_NOTE_PREFIX = "[HUMAN]"
MAX_WALLS_PER_MAP = 200
MAX_UNEXPLORED_EDGES = 8
MAX_FAILED_GOTOS = 32
MAX_FAILED_GOTO_LINES = 6
MAX_RECENT_EVENTS = 8
MAX_RECENT_EVENT_CHARS = 160
RECENT_EVENT_RECENT_COUNT = 3
TRUNCATION_RETRY_PROMPT = "The previous reply hit the length cap. Call exactly one tool now."
MAX_RECENT_INTERACTIONS = 8
MAX_SHOWN_INTERACTIONS = 4
INTERACTION_REPEAT_TIERS = (2, 3, 5, 8)
_TILE_IN_FRONT = re.compile(r"^tile \(\d+,\d+\)$")
_IN_FRONT_AT = re.compile(r"^(.*) at \((-?\d+),(-?\d+)\)$")
_OBJECTIVE_KEY_ORDER = tuple(STEPS)
_OBJECTIVE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "and",
        "or",
        "to",
        "of",
        "from",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "into",
        "through",
        "past",
    }
)
_OBJECTIVE_GENERIC_WORDS = frozenset(
    {
        "route",
        "city",
        "town",
        "gym",
        "pokemon",
        "badge",
        "island",
        "reach",
        "beat",
        "enter",
        "obtain",
        "teach",
        "find",
        "pass",
        "return",
        "open",
        "free",
        "rescue",
        "leave",
        "step",
        "get",
        "deliver",
        "take",
        "help",
        "party",
        "member",
        "path",
        "house",
        "outside",
        "bedroom",
        "current",
        "objective",
    }
)
CIRCUIT_BREAKER_PREFIX = "CIRCUIT BREAKER:"
# Same Manhattan radius `_is_looping` uses for "still at this spot".
CIRCUIT_BREAKER_NEIGHBORHOOD = 2
# Settled overworld observations near the recorded tile without a local hover
# loop. Longer than the 8-position loop window so a load can re-detect a live
# stall before the note expires. Battle/menu/dialogue/warp turns do not count.
CIRCUIT_BREAKER_IDLE_TURNS = 24
ROUTE_LOOP_PREFIX = "ROUTE LOOP:"
# Rolling map-transition window used to spot cross-map cycles.
ROUTE_LOOP_HISTORY = 40
ROUTE_LOOP_WINDOW = 30
# Same two maps crossed both ways this many times inside the window.
ROUTE_LOOP_PINGPONG_TRIPS = 4
ROUTE_LOOP_CYCLE_MIN = 2
ROUTE_LOOP_CYCLE_MAX = 6
ROUTE_LOOP_CYCLE_REPEATS = 3
# Settled overworld observations with no new cycle crossing. Battle/menu/
# dialogue/warp turns hold the line so it does not flap between crossings.
ROUTE_LOOP_IDLE_TURNS = 24
_LEGACY_BREAKER_AT = re.compile(
    r"at \((\d+),(\d+)\)(?: on (.+?) for many turns)?"
)
# After a map-id change, fade/walk-out can still hold the pre-warp tile.
WARP_SETTLE_POLL_FRAMES = 8
MAX_WARP_SETTLE_POLLS = 24
WARP_SETTLE_STABLE_READS = 2
# Fire Red exposes no warp/door flags. Door exits hold the landing tile for
# ~25 frames before the forced walk-out, so require a longer stable window.
WARP_SETTLE_STABLE_READS_NO_FLAGS = 10
# Title/copyright need ~1700 frames before START/A is accepted (scripts/setup.py).
CONTINUE_TITLE_READY_FRAMES = 1700
CONTINUE_TITLE_SETTLE_FRAMES = 240
CONTINUE_MENU_SETTLE_FRAMES = 60
CONTINUE_OVERWORLD_SETTLE_FRAMES = 120
CONTINUE_TITLE_ANIMATION_FRAMES = 210
MAX_CONTINUE_TITLE_PRESSES = 8
MAX_CONTINUE_MENU_PRESSES = 16
# PrepareTitleScreen copies this debug name into wPlayerName; a real save replaces it.
TITLE_DEBUG_PLAYER_NAME = "NINTEN"
SAVE_MENU_HINT = (
    "SAVE: a saved game exists. On the main menu, always choose CONTINUE, never NEW GAME."
)
AUTO_SAVE_HINT = (
    "SAVE: progress is saved automatically. Do not open START to save."
)
DEFAULT_INGAME_SAVE_INTERVAL_SEC = 1800.0
INGAME_SAVE_MENU_SETTLE_FRAMES = 60
INGAME_SAVE_WRITE_WAIT_FRAMES = 240
MAX_INGAME_SAVE_MENU_STEPS = 10
MAX_INGAME_SAVE_BACKOUT_PRESSES = 12
MAX_INGAME_SAVE_POLLS = 8
MAX_INGAME_SAVE_FLUSH_ROUNDS = 8
MAX_INGAME_SAVE_READY_POLLS = 10
MAX_INGAME_SAVE_START_PRESSES = 3
MAX_INGAME_SAVE_FAILURES = 3
INGAME_SAVE_READY_WAIT_FRAMES = 30
# pret DrawStartMenu: first item at (11,2). wMaxMenuItem is the item COUNT
# (6 without the Pokédex, 7 with it), not the last index. SAVE is cursor 3 or 4.
START_MENU_TOP_X = 0x0B
START_MENU_TOP_Y = 0x02
START_MENU_MAX_NO_DEX = 6
START_MENU_MAX_DEX = 7
START_MENU_SAVE_NO_DEX = 3
START_MENU_SAVE_DEX = 4
# pret SaveTheGame_YesOrNo: hlcoord 0,7 / lb bc, 8, 1 → first item at (1,8).
YES_NO_TOP_X = 0x01
YES_NO_TOP_Y = 0x08
YES_NO_MAX_MENU_ITEM = 1
YES_MENU_ITEM = 0
WINDOW_HIDDEN_Y = 0x90
# pret constants/ram_constants.asm
BIT_SCRIPTED_NPC_MOVEMENT = 1 << 0
BIT_DISABLE_JOYPAD = 1 << 5
BIT_SCRIPTED_MOVEMENT_STATE = 1 << 7
BIT_WARP_FROM_CUR_SCRIPT = 1 << 3
BIT_ON_DUNGEON_WARP = 1 << 4
BIT_LINK_CONNECTED = 1 << 6
BIT_FLY_OR_DUNGEON_WARP = 1 << 2
BIT_FLY_WARP = 1 << 3
BIT_DUNGEON_WARP = 1 << 4
BIT_ESCAPE_WARP = 1 << 6
BIT_FORCED_WARP = 1 << 2
# pret constants/ram_constants.asm wStatusFlags7. CheckFightingMapTrainers sets
# this when a trainer spots the player, before DisplayTextID and wIsInBattle.
BIT_TRAINER_BATTLE = 1 << 3
BIT_STANDING_ON_DOOR = 1 << 0
BIT_EXITING_DOOR = 1 << 1
BIT_FONT_LOADED = 1 << 0
WARP_STATUS_FLAGS6 = (
    BIT_FLY_OR_DUNGEON_WARP | BIT_FLY_WARP | BIT_DUNGEON_WARP | BIT_ESCAPE_WARP
)
# pret DisplayBattleMenu / MoveSelectionMenu. The FIGHT list cursor is 1-based:
# wCurrentMenuItem = wPlayerMoveListIndex+1, wMaxMenuItem = num_moves+1.
# pokeblue.sym: wTopMenuItemY cc24, wTopMenuItemX cc25, wCurrentMenuItem cc26,
# wMaxMenuItem cc28, wPlayerMoveListIndex cc2e, wPlayerSelectedMove ccdc.
BATTLE_ACTION_MENU_Y = 0x0E
BATTLE_ACTION_MENU_RIGHT_X = 0x0F
# pret DisplayBattleMenu safari columns: left X=1, right X=$0d. BALL is the
# top-left item. Safari encounters never load wBattleMon.
BATTLE_SAFARI_MENU_LEFT_X = 0x01
BATTLE_SAFARI_MENU_RIGHT_X = 0x0D
BATTLE_MOVE_MENU_Y = 0x0C
BATTLE_MOVE_MENU_X = 0x05
# pret PartyMenuInit / DisplayListMenuID / MoveSelectionMenu .relearnmenu
BATTLE_PARTY_MENU_Y = 0x01
BATTLE_PARTY_MENU_X = 0x00
BATTLE_ITEM_MENU_Y = 0x04
BATTLE_ITEM_MENU_X = 0x05
BATTLE_LEARN_MENU_Y = 0x07
BATTLE_LEARN_MENU_X = 0x05
# pret TryingToLearn forget list: Y=8, X=5, 0-based cursor, max=wNumMovesMinusOne.
BATTLE_FORGET_MENU_Y = 0x08
BATTLE_FORGET_MENU_X = 0x05
# pret constants/menu_constants.asm. PrintText writes MESSAGE_BOX; DisplayBattleMenu
# writes BATTLE_MENU_TEMPLATE. Gen 1 keeps hWY=0 for the whole battle, so window_y
# cannot tell dialogue from the next input menu. The forget list leaves MESSAGE_BOX
# set, so learn-move coordinates still count as an input prompt.
# DisplayTwoOptionMenu writes TWO_OPTION_MENU and waits on A/B.
TEXT_BOX_MESSAGE = 0x01
TEXT_BOX_TWO_OPTION = 0x14
PAD_A = 0x01
PAD_B = 0x02
# pret constants/menu_constants.asm two-option exit methods. DisplayTwoOptionMenu
# zeros wMenuExitMethod before HandleMenuInput and writes 1/2 after the choice.
TWO_OPTION_CHOSE_FIRST = 1
TWO_OPTION_CHOSE_SECOND = 2
BATTLE_MENU_SETTLE_FRAMES = 20
MAX_BATTLE_MENU_POLLS = 48
MAX_BATTLE_MOVE_CURSOR_STEPS = 8
MAX_BATTLE_MOVE_ATTEMPTS = 2
MAX_BATTLE_RESOLVE_POLLS = 32
BATTLE_CHOICE_PHASES = frozenset({"faint_switch", "yes_no", "learn_move", "safari_menu"})
BATTLE_BACK_OUT_PHASES = frozenset({"party_menu", "item_menu"})
BATTLE_TRANSITIONAL_PHASES = frozenset(
    {
        "intro",
        "text",
        "resolving",
        "faint_switch",
        "party_menu",
        "item_menu",
        "yes_no",
        "learn_move",
        "safari_menu",
        "blackout",
    }
)
# pret constants/move_constants.asm: STRUGGLE is move 165. AnyMoveToSelect writes
# it to wPlayerSelectedMove and skips the FIGHT list when every move is unusable.
STRUGGLE_MOVE_ID = 165
INGAME_SAVE_REQUIRED_LABELS = (
    "joy_ignore",
    "status_flags5",
    "in_battle",
    "font_loaded",
    "walk_counter",
    "sprites_enabled",
    "status_flags3",
    "status_flags4",
    "status_flags6",
    "status_flags7",
    "movement_flags",
    "window_y",
    "menu_state",
    "max_menu_item",
    "top_menu_x",
    "top_menu_y",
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


_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
_CONNECTION_OUT = {"north": "UP", "south": "DOWN", "west": "LEFT", "east": "RIGHT"}


def _search_box(
    start: tuple[int, int],
    targets: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    bounds: tuple[int, int] | None,
    pad: int,
) -> tuple[int, int, int, int]:
    """Inclusive `(lo_x, hi_x, lo_y, hi_y)` used by A* and reachability BFS."""
    if bounds is not None:
        return 0, bounds[0] - 1, 0, bounds[1] - 1
    xs = [start[0], *(t[0] for t in targets)]
    ys = [start[1], *(t[1] for t in targets)]
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


def _walk_steps(
    x: int,
    y: int,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    box: tuple[int, int, int, int],
) -> list[tuple[str, int, int]]:
    """Legal steps from `(x, y)` under the same walls, hops, and bounds goto uses."""
    lo_x, hi_x, lo_y, hi_y = box
    steps: list[tuple[str, int, int]] = []
    for direction, (dx, dy) in _DELTA.items():
        if f"{x},{y},{direction}" in walls:
            continue
        hop_land = hops.get((x, y, direction))
        if hop_land is not None:
            nx, ny = hop_land
        else:
            nx, ny = x + dx, y + dy
        if not (lo_x <= nx <= hi_x and lo_y <= ny <= hi_y) or nx < 0 or ny < 0:
            continue
        steps.append((direction, nx, ny))
    return steps


def reachable_tiles(
    start: tuple[int, int],
    walls: set[str],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    extra_points: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
) -> set[tuple[int, int]]:
    """Tiles reachable from `start` in one BFS over goto's walk grid.

    Warp tiles in `avoid` can be stepped onto but not walked through, matching
    A*'s rule that a path may only *end* on a warp. The start tile is always
    included, even when the player is standing on a warp.
    """
    from collections import deque

    hop_map = hops or {}
    box = _search_box(start, extra_points, bounds, pad)
    seen: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        x, y = queue.popleft()
        if (x, y) != start and (x, y) in avoid:
            continue
        for _direction, nx, ny in _walk_steps(x, y, walls, hop_map, box):
            if (nx, ny) in seen:
                continue
            seen.add((nx, ny))
            queue.append((nx, ny))
    return seen


def unexplored_edges(
    reachable: set[tuple[int, int]],
    visited: set[tuple[int, int]],
    start: tuple[int, int],
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    pad: int = 8,
    cap: int = MAX_UNEXPLORED_EDGES,
    avoid: frozenset[tuple[int, int]] = frozenset(),
) -> list[tuple[int, int]]:
    """Reachable unvisited tiles one walk-step from a visited reachable tile.

    Neighbours use the same walk grid as `reachable_tiles` (walls, hops, bounds).
    Warp tiles in `avoid` can be destinations, but they are not expanded unless
    the player is standing on one — matching the flood fill. Results are nearest
    to `start` first, then capped. Tiles outside `reachable` are omitted, so a
    disconnected pocket is not listed.
    """
    hop_map = hops or {}
    box = _search_box(start, (), bounds, pad)
    found: set[tuple[int, int]] = set()
    for vx, vy in visited:
        if (vx, vy) not in reachable:
            continue
        if (vx, vy) != start and (vx, vy) in avoid:
            continue
        for _direction, nx, ny in _walk_steps(vx, vy, walls, hop_map, box):
            if (nx, ny) in reachable and (nx, ny) not in visited:
                found.add((nx, ny))
    ordered = sorted(
        found,
        key=lambda tile: (
            abs(tile[0] - start[0]) + abs(tile[1] - start[1]),
            tile[1],
            tile[0],
        ),
    )
    if cap < 0:
        return ordered
    return ordered[:cap]


def astar(
    start: tuple[int, int],
    target: tuple[int, int],
    walls: set[str],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
) -> list[str] | None:
    """Shortest path of directions from start to target, routing around known walls.

    `walls` holds directed blockers "x,y,DIR" (from a tile you can't step DIR). `avoid` is
    a set of tiles the path must not pass *through* — used for warp tiles (doors/stairs),
    which teleport you, so A* must only ever *end* on one (the target), never route across
    it. Unknown edges are treated as walkable (optimistic); the caller re-plans when a step
    reveals a new wall. Bounded to a box around start/target so it stays cheap. Replaces
    the old greedy stepper that gave up the moment its first two choices were blocked.
    `hops` maps a ledge takeoff `(x, y, DIR)` to the landing tile two steps away.
    `bounds` is the current map's `(width, height)` when collision data is known.
    """
    import heapq

    tx, ty = target
    hop_map = hops or {}
    box = _search_box(start, (target,), bounds, pad)

    def h(x: int, y: int) -> int:
        dist = abs(x - tx) + abs(y - ty)
        # A ledge hop costs one press but covers two tiles, so Manhattan
        # overestimates remaining presses and can make A* return a longer route.
        if hop_map:
            return (dist + 1) // 2
        return dist

    open_heap: list[tuple[int, int, tuple[int, int]]] = [(h(start[0], start[1]), 0, start)]
    came: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
    g: dict[tuple[int, int], int] = {start: 0}
    while open_heap:
        _, cost, (x, y) = heapq.heappop(open_heap)
        if (x, y) == (tx, ty):
            path: list[str] = []
            cur = (x, y)
            while cur in came:
                cur, d = came[cur]
                path.append(d)
            return list(reversed(path))
        if cost > g.get((x, y), 1 << 30):
            continue
        for direction, nx, ny in _walk_steps(x, y, walls, hop_map, box):
            if (nx, ny) in avoid and (nx, ny) != (tx, ty):
                continue  # warp tile — only ever step onto it if it's the destination
            ng = cost + 1
            if ng < g.get((nx, ny), 1 << 30):
                g[(nx, ny)] = ng
                came[(nx, ny)] = ((x, y), direction)
                heapq.heappush(open_heap, (ng + h(nx, ny), ng, (nx, ny)))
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


def _cached(text: str) -> dict[str, Any]:
    return gym_system_message(text)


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


def _sprite_observation_label(obj: dict[str, Any]) -> str:
    name = obj.get("sprite_name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    sprite_id = obj.get("sprite_id")
    if isinstance(sprite_id, int):
        return sprite_label(sprite_id)
    return "object"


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


def _bag_counts(status: dict[str, Any]) -> dict[str, int]:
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


def _named_in_front(label: Any) -> str | None:
    if not isinstance(label, str):
        return None
    text = label.strip()
    if not text or _TILE_IN_FRONT.match(text):
        return None
    return text


def _in_front_tile(label: str) -> tuple[int | None, int | None]:
    match = _IN_FRONT_AT.match(label)
    if not match:
        return None, None
    return int(match.group(2)), int(match.group(3))


def _target_identity(
    label: Any,
    objects: list[dict[str, Any]] | None = None,
    bg_objects: list[dict[str, Any]] | None = None,
) -> str:
    named = _named_in_front(label)
    if named is None:
        return ""
    tx, ty = _in_front_tile(named)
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


def _interaction_key(map_id: Any, target: str) -> str:
    return f"{map_id}|{target}"


def _normalize_objective_text(text: str) -> str:
    blob = str(text or "").lower().replace("pokémon", "pokemon").replace("poké", "poke")
    blob = re.sub(r"[^a-z0-9]+", " ", blob)
    words = [word for word in blob.split() if word not in _OBJECTIVE_STOPWORDS]
    return " ".join(words)


def _objective_text_has_phrase(haystack: str, phrase: str) -> bool:
    if not haystack or not phrase:
        return False
    return f" {phrase} " in f" {haystack} "


def _overworld_control(snapshot: dict[str, Any]) -> bool:
    control = snapshot.get("control")
    if control:
        return control == "OVERWORLD"
    return not (
        snapshot.get("dialogue") or snapshot.get("menu") or snapshot.get("battle")
    )


def _interaction_held(snapshot: dict[str, Any]) -> bool:
    control = snapshot.get("control")
    if control in {"DIALOGUE", "MENU"}:
        return True
    return bool(snapshot.get("dialogue") or snapshot.get("menu"))


def _replay_assistant_content(content: Any) -> Any:
    """Keep Mistral thinking chunks replayable; coerce SDK objects to plain data."""
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        out: list[Any] = []
        for chunk in content:
            if isinstance(chunk, dict):
                out.append(chunk)
            elif hasattr(chunk, "model_dump"):
                out.append(chunk.model_dump())
            else:
                out.append(chunk)
        return out
    if hasattr(content, "model_dump"):
        return content.model_dump()
    return content


class GymAgent(PokemonAgent):
    name = "Gym Agent"
    model = resolve_agent_model()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._llm = LLMClient(provider_from_env(), cancel_fn=self.should_stop)
        self._lock = threading.Lock()
        self._history: list[dict[str, Any]] = []
        self._notes: str = ""
        # Structured note records (text, turn, objective, archived). `_notes` stays
        # the joined text blob so old memory files keep loading.
        self._note_records: list[dict[str, Any]] = []
        self._notes_objective_key: str = ""
        self._last_completed_objective: str = ""
        # Active human steer/hint. Not copied into NOTES.
        self._steer_hint: dict[str, Any] | None = None
        # Rewindable clock for note/steer ages. Independent of the run turn
        # counter, which resets on Play and checkpoint resume.
        self._memory_turn: int = 0
        self._recent_actions: list[str] = []
        self._breaker_evidence: str = ""
        # walls[map_id] = set of "x,y,DIR" strings that failed to move.
        self._walls: dict[int, set[str]] = {}
        # object_blockers[map_id] = tiles occupied by a live sprite when a step
        # failed. Revalidated against current sprite RAM; not terrain walls.
        self._object_blockers: dict[int, list[dict[str, Any]]] = {}
        # Structured, checkpointed world map: every map_id the agent has actually
        # set foot on, with its name, when it was first seen, a visit count, and
        # the outdoor connections observed from it. Inspectable (emitted as
        # `world_update` on discovery) and rides along in checkpoints.
        self._world: dict[int, dict[str, Any]] = {}
        # Warp tiles the player actually used: "src_map,src_x,src_y" -> dest.
        # Reverse links are not inferred; only observed transitions are stored.
        self._warps: dict[str, dict[str, Any]] = {}
        # Tiles the player has stood on, per map. Unique coords only, so the
        # record saturates at the walkable tiles actually visited.
        self._tiles: dict[int, set[tuple[int, int]]] = {}
        # goto no_path results: map, pocket seed, target, count, last turn.
        self._failed_gotos: list[dict[str, int]] = []
        # Last goto that stopped short of its tile because of a battle or
        # another observed interrupt. Factual only; never auto-resumed.
        self._pending_goto: dict[str, Any] | None = None
        # Scoped same-spot stall observation. Factual; expires from live state.
        self._circuit_breaker_note: dict[str, Any] | None = None
        self._last_tool: dict[str, Any] | None = None
        # Compact outcome of the previous game action, shown as LAST INPUT.
        self._last_input_line: str | None = None
        # Open and recently completed overworld interactions (A on a faced target).
        self._open_interaction: dict[str, Any] | None = None
        self._recent_interactions: list[dict[str, Any]] = []
        self._interaction_empty_streaks: dict[str, int] = {}
        self._interaction_totals: dict[str, int] = {}
        self._interaction_repeat_note: dict[str, Any] | None = None
        # Bounded factual RAM-transition log shown as RECENT EVENTS.
        self._recent_events: list[str] = []
        self._wild_battles: dict[str, int] = {"won": 0, "fled": 0}
        self._event_prev: dict[str, Any] | None = None
        # Set while a battle tool sees the whole party at 0 HP.
        self._battle_wipe_seen = False
        self._last_enemy_hp: int | None = None
        # Cached multi-map reachability for the current observation/goto.
        self._nav_cache_key: tuple[Any, ...] | None = None
        self._nav_cache: dict[str, Any] | None = None
        self._run_confirmed = False
        # Rolling (map,x,y) of recent turn-starts for micro-loop detection.
        self._recent_positions: list[tuple[Any, Any, Any]] = []
        self._loop_streak = 0
        # Cross-map warp/connection history and the latched ROUTE LOOP fact.
        self._map_transitions: list[dict[str, Any]] = []
        self._route_loop_note: dict[str, Any] | None = None
        self._route_epoch = 0
        self._route_tick = 0
        self._last_settled_pose: tuple[int, int, int] | None = None
        self._pending_warp_transition: dict[str, int] | None = None
        self._route_crossed = False
        self._run_cost = 0.0
        # Optional hard turn cap for benchmarking (scripts/bench.py). 0/unset = no cap.
        self._max_turns = int(os.environ.get("POKEMON_MAX_TURNS", "0")) or None
        # Optional stall abort: stop the run if no NEW milestone is reached for this many
        # turns (so a benchmark never waits out a hopelessly stuck agent). 0/unset = off.
        self._stall_turns = int(os.environ.get("POKEMON_STALL_TURNS", "0")) or None
        self._last_ms_count = 0
        self._stall_base_turn = 0
        # Set after Continue (or an already-started overworld) so later in-game
        # menus that disable sprites cannot retrigger the boot sequence.
        self._continue_boot_done = False
        # Monotonic clock for the in-process save interval. None until a
        # matching Gen 1 battery-save session is live.
        self._ingame_save_clock: float | None = None
        # Unix time of the last successful in-game save. Survives restarts.
        self._last_ingame_save_unix: float | None = None
        self._ingame_save_schedule_logged = False
        self._last_save_badges: tuple[str, ...] | None = None
        self._last_save_map_id: int | None = None
        self._pending_event_save = False
        self._unsafe_save_logged = False
        self._ingame_save_failures = 0
        # Softlock recovery: track how long the player has been frozen on one tile, to
        # escape the known-hard Oak's-lab rival cutscene via the post-starter checkpoint.
        self._frozen_xy: tuple[Any, Any, Any] | None = None
        self._frozen_turns = 0
        self._meta = MetaHarness(
            emit=self.emit,
            save_checkpoint=self.save_state,
            load_checkpoint=self.load_state,
            config=MetaConfig(
                budget_usd=_gym_budget_usd(),
                overworld_model=resolve_agent_model(),
            ),
        )
        # Save-keyed durable memory (notes/walls/world/milestones). Loaded from
        # disk at Play; applied only after WRAM identity matches the file.
        self._durable_memory_pending: dict[str, Any] | None = None
        self._durable_memory_applied = False
        self._durable_memory_dirty = False
        self._durable_memory_last_write = 0.0
        self._durable_memory_fingerprint: str | None = None
        self._durable_memory_rom: str | None = None
        # Play time of the cartridge save / Continue point this committed
        # snapshot belongs to. Live WRAM time may run ahead until the next save.
        self._durable_anchor_play_time: str | None = None
        self._durable_anchor_play_minutes: int | None = None
        self._durable_boot_committed = False
        # In-process owner of notes/walls/world. Used to keep live memory when
        # Play rejoins the same emulator session, and to drop it on a ROM switch.
        self._durable_owner_rom: str | None = None
        self._durable_owner_name: str | None = None
        self._durable_owner_id: int | None = None
        self._durable_live_play_minutes: int | None = None
        # Resume/load_state sidecars already restored checkpoint memory.
        self._checkpoint_sidecar_applied = False

    # ── checkpoint round-trip (includes meta progress + notes + walls) ──

    def serialize_history(self) -> dict[str, Any]:
        with self._lock:
            self._sync_records_from_notes()
            return {
                "history": sanitize_chat_messages(list(self._history)),
                "notes": self._notes,
                "note_records": [dict(item) for item in self._note_records],
                "notes_objective_key": self._notes_objective_key,
                "last_completed_objective": self._last_completed_objective,
                "steer_hint": dict(self._steer_hint) if self._steer_hint else None,
                "memory_turn": int(self._memory_turn or 0),
                "breaker_evidence": self._breaker_evidence,
                "walls": {str(k): sorted(v) for k, v in self._walls.items()},
                "object_blockers": self._encode_object_blockers(self._object_blockers),
                "world": {str(k): v for k, v in self._world.items()},
                "warps": {k: dict(v) for k, v in sorted(self._warps.items())},
                "tiles": self._encode_tiles(self._tiles),
                "failed_gotos": self._encode_failed_gotos(self._failed_gotos),
                "pending_goto": dict(self._pending_goto) if self._pending_goto else None,
                "circuit_breaker": (
                    dict(self._circuit_breaker_note) if self._circuit_breaker_note else None
                ),
                "map_transitions": [dict(item) for item in self._map_transitions],
                "route_loop": self._encode_route_loop(),
                "recent_events": list(self._recent_events),
                "wild_battles": dict(self._wild_battles),
                "recent_interactions": [
                    dict(item) for item in self._recent_interactions
                ],
                "open_interaction": (
                    dict(self._open_interaction) if self._open_interaction else None
                ),
                "interaction_empty_streaks": dict(self._interaction_empty_streaks),
                "interaction_totals": dict(self._interaction_totals),
                "interaction_repeat": (
                    dict(self._interaction_repeat_note)
                    if self._interaction_repeat_note
                    else None
                ),
                "last_ingame_save_unix": self._last_ingame_save_unix,
                "meta": self._meta.serialize(),
            }

    def restore_history(self, data: dict[str, Any]) -> None:
        if not isinstance(data, dict):
            return
        with self._lock:
            history = data.get("history")
            if isinstance(history, list):
                self._history = sanitize_chat_messages(list(history))
            self._notes = str(data.get("notes") or "")
            self._note_records = self._parse_note_records(
                data.get("note_records"), self._notes
            )
            # Legacy CIRCUIT BREAKER lines live in the notes blob. Migrate them
            # before rewriting the blob from records, which skip those lines.
            self._circuit_breaker_note = self._parse_circuit_breaker(
                data.get("circuit_breaker")
            )
            self._migrate_legacy_breaker_notes()
            self._repair_fabricated_legacy_stamps()
            if self._note_records:
                self._commit_note_records()
            else:
                self._sync_records_from_notes()
            key = data.get("notes_objective_key")
            self._notes_objective_key = key if isinstance(key, str) else ""
            completed = data.get("last_completed_objective")
            self._last_completed_objective = (
                completed if isinstance(completed, str) else ""
            )
            self._steer_hint = self._parse_steer_hint(data.get("steer_hint"))
            memory_turn = data.get("memory_turn")
            self._memory_turn = (
                memory_turn if isinstance(memory_turn, int) and memory_turn >= 0 else 0
            )
            evidence = data.get("breaker_evidence")
            self._breaker_evidence = evidence if isinstance(evidence, str) else ""
            self._recent_actions = []
            walls = data.get("walls")
            if isinstance(walls, dict):
                self._walls = {
                    int(k): set(v) for k, v in walls.items() if isinstance(v, list)
                }
                # Drop tiles claiming to be boxed in on all four sides — those
                # came from moves attempted while the game ignored input.
                for wall_set in self._walls.values():
                    for entry in list(wall_set):
                        try:
                            x, y, _ = entry.split(",")
                            self._purge_boxed_tiles(wall_set, int(x), int(y))
                        except ValueError:
                            continue
            self._object_blockers = self._parse_object_blockers(data.get("object_blockers"))
            world = data.get("world")
            if isinstance(world, dict):
                self._world = {
                    int(k): v for k, v in world.items() if isinstance(v, dict)
                }
            self._warps = self._parse_warps(data.get("warps"))
            self._tiles = self._parse_tiles(data.get("tiles"))
            self._failed_gotos = self._parse_failed_gotos(data.get("failed_gotos"))
            self._pending_goto = self._parse_pending_goto(data.get("pending_goto"))
            self._map_transitions = self._parse_map_transitions(
                data.get("map_transitions")
            )
            self._restore_route_loop(data.get("route_loop"))
            # Loop streak, recent tiles, last pose, and last tool are
            # process-local. A rewind must not invent a transition from the
            # discarded branch or reuse it to re-fire the breaker.
            self._recent_positions = []
            self._loop_streak = 0
            self._last_tool = None
            self._last_input_line = None
            self._last_settled_pose = None
            self._pending_warp_transition = None
            self._route_crossed = False
            self._recent_events = self._parse_recent_events(data.get("recent_events"))
            self._wild_battles = self._parse_wild_battles(data.get("wild_battles"))
            self._recent_interactions = self._parse_recent_interactions(
                data.get("recent_interactions")
            )
            self._open_interaction = self._parse_open_interaction(
                data.get("open_interaction")
            )
            self._interaction_empty_streaks = self._parse_count_map(
                data.get("interaction_empty_streaks")
            )
            self._interaction_totals = self._parse_count_map(
                data.get("interaction_totals")
            )
            self._interaction_repeat_note = self._parse_interaction_repeat(
                data.get("interaction_repeat")
            )
            saved_at = data.get("last_ingame_save_unix")
            self._last_ingame_save_unix = (
                float(saved_at)
                if isinstance(saved_at, (int, float)) and saved_at > 0
                else None
            )
            self._ingame_save_clock = None
            self._ingame_save_schedule_logged = False
            self._event_prev = None
            self._meta.restore(data.get("meta") or {})
            self._durable_memory_dirty = True
            if isinstance(data.get("history"), list):
                # Checkpoint sidecars carry conversation history; durable disk
                # payloads deliberately omit it.
                self._checkpoint_sidecar_applied = True

    def serialize_durable_memory(
        self,
        status: dict[str, Any] | None = None,
        rom_filename: str | None = None,
        *,
        anchored: bool = False,
    ) -> dict[str, Any]:
        status = status if status is not None else {}
        identity = identity_from_status(status, rom_filename)
        if anchored and self._durable_anchor_play_time:
            identity["play_time"] = self._durable_anchor_play_time
            identity["play_minutes"] = self._durable_anchor_play_minutes
        history = self.serialize_history()
        goal = None
        try:
            goal = self._meta.goal(status) if status else None
        except Exception:
            goal = None
        return durable_payload(history, identity=identity, goal=goal)

    def _durable_rom_filename(self, state: dict[str, Any] | None = None) -> str | None:
        if state is None:
            try:
                state = self.state()
            except Exception:
                state = {}
        rom = str((state.get("rom") or {}).get("filename") or "") or None
        if rom:
            self._durable_memory_rom = rom
        return rom or self._durable_memory_rom

    def _committed_memory_path(self, rom_filename: str | None = None):
        return memory_path_from_env(rom_filename or self._durable_memory_rom)

    def _set_durable_anchor(self, status: dict[str, Any]) -> None:
        play_time = status.get("play_time")
        if isinstance(play_time, str) and play_time:
            self._durable_anchor_play_time = play_time
            self._durable_anchor_play_minutes = play_time_minutes(play_time)

    def _remember_durable_owner(
        self,
        status: dict[str, Any],
        rom_filename: str | None,
    ) -> None:
        stem = rom_stem(rom_filename)
        if stem:
            self._durable_owner_rom = stem
        name = status.get("player_name")
        if isinstance(name, str) and name:
            self._durable_owner_name = name
        player_id = status.get("player_id")
        if isinstance(player_id, int):
            self._durable_owner_id = player_id
        minutes = play_time_minutes(status.get("play_time"))
        if isinstance(minutes, int):
            self._durable_live_play_minutes = minutes

    def _can_keep_live_memory(self, state: dict[str, Any]) -> bool:
        """True when Play is rejoining the same still-running overworld session."""
        if not self._durable_owner_rom:
            return False
        status = state.get("status") or {}
        if status.get("game_started") is not True:
            return False
        rom = str((state.get("rom") or {}).get("filename") or "") or None
        if rom_stem(rom) != self._durable_owner_rom:
            return False
        identity = identity_from_status(status, rom)
        if not identity_ready(identity):
            return False
        name = identity.get("player_name")
        if (
            isinstance(self._durable_owner_name, str)
            and isinstance(name, str)
            and name
            and name != self._durable_owner_name
        ):
            return False
        player_id = identity.get("player_id")
        if (
            isinstance(self._durable_owner_id, int)
            and isinstance(player_id, int)
            and player_id != self._durable_owner_id
        ):
            return False
        current_minutes = identity.get("play_minutes")
        if (
            isinstance(self._durable_live_play_minutes, int)
            and isinstance(current_minutes, int)
            and current_minutes < self._durable_live_play_minutes
        ):
            return False
        return True

    def _ensure_resume_checkpoint(self) -> None:
        """Give blackout/stall rollback a run-local target after Continue."""
        if self._meta.state.last_checkpoint:
            return
        name = "resume-durable-memory"
        try:
            self.save_state(name)
        except Exception as exc:
            self._emit_safe(
                "warning",
                {"message": f"resume memory checkpoint failed: {exc}"},
            )
            return
        self._meta.state.last_checkpoint = name

    def _clear_durable_fields(self) -> None:
        with self._lock:
            self._notes = ""
            self._note_records = []
            self._notes_objective_key = ""
            self._last_completed_objective = ""
            self._steer_hint = None
            self._memory_turn = 0
            self._recent_actions = []
            self._breaker_evidence = ""
            self._walls = {}
            self._object_blockers = {}
            self._world = {}
            self._warps = {}
            self._tiles = {}
            self._failed_gotos = []
            self._pending_goto = None
            self._circuit_breaker_note = None
            self._last_tool = None
            self._last_input_line = None
            self._open_interaction = None
            self._recent_interactions = []
            self._interaction_empty_streaks = {}
            self._interaction_totals = {}
            self._interaction_repeat_note = None
            self._last_ingame_save_unix = None
            self._ingame_save_clock = None
            self._ingame_save_schedule_logged = False
            self._recent_positions = []
            self._loop_streak = 0
            self._map_transitions = []
            self._route_loop_note = None
            self._route_epoch = 0
            self._route_tick = 0
            self._last_settled_pose = None
            self._pending_warp_transition = None
            self._route_crossed = False
            self._recent_events = []
            self._wild_battles = {"won": 0, "fled": 0}
            self._event_prev = None
        self._meta.restore({})

    def _prepare_durable_memory(self) -> None:
        """Read the save-keyed file at Play. Apply later, once identity is known."""
        self._durable_memory_pending = None
        self._durable_memory_applied = False
        self._durable_memory_dirty = False
        self._durable_boot_committed = False
        if self._checkpoint_sidecar_applied:
            # Resume/load_state already restored the checkpoint sidecar.
            self._durable_memory_applied = True
            return
        state: dict[str, Any] = {}
        try:
            state = self.state()
        except Exception:
            state = {}
        if state and self._can_keep_live_memory(state):
            # Same emulator session is still ahead of the cartridge save.
            self._durable_memory_applied = True
            return
        previous_rom = self._durable_owner_rom
        if previous_rom:
            # Drop leftover notes from a previous game or a rewound cartridge
            # before loading the save-keyed file. A fresh process has no owner.
            self._clear_durable_fields()
        rom = self._durable_rom_filename(state or None)
        if previous_rom and rom_stem(rom) and rom_stem(rom) != previous_rom:
            with self._lock:
                self._history = []
        path = self._committed_memory_path(rom)
        loaded = load_memory_file(path)
        if loaded is None:
            self._durable_memory_applied = True
            return
        self._durable_memory_pending = loaded
        self._emit_safe(
            "lifecycle",
            {"status": "durable_memory_loaded", "path": str(path)},
        )

    def _durable_memory_mismatch_reason(
        self, stored: dict[str, Any], current: dict[str, Any]
    ) -> str | None:
        """Live Continue/restart guard. Replay may override the play_time check."""
        return memory_mismatch_reason(stored, current)

    def _maybe_restore_durable_memory(self, state: dict[str, Any] | None = None) -> None:
        if self._durable_memory_applied:
            return
        pending = self._durable_memory_pending
        if pending is None:
            self._durable_memory_applied = True
            return
        state = state if state is not None else self.state()
        status = state.get("status") or {}
        rom = str((state.get("rom") or {}).get("filename") or "") or None
        identity = identity_from_status(status, rom)
        if not identity_ready(identity) and status.get("game_started") is not True:
            return
        if not identity_ready(identity):
            return
        reason = self._durable_memory_mismatch_reason(pending, identity)
        path = self._committed_memory_path(rom)
        if reason:
            self._clear_durable_fields()
            self._durable_memory_pending = None
            self._durable_memory_applied = True
            self._set_durable_anchor(status)
            self._remember_durable_owner(status, rom)
            self._emit_safe(
                "warning",
                {
                    "message": (
                        f"Ignoring durable memory at {path}: {reason}. "
                        "Starting from empty notes/walls for this save."
                    )
                },
            )
            return
        self.restore_history(history_from_payload(pending))
        pokemon = state.get("pokemon") or {}
        self._sync_object_blockers(status)
        self._sync_circuit_breaker(
            status, pokemon.get("x"), pokemon.get("y"), count_idle=False
        )
        self._durable_memory_pending = None
        self._durable_memory_applied = True
        loaded_notes = str(pending.get("notes") or "")
        loaded_breaker = pending.get("circuit_breaker")
        had_breaker = isinstance(loaded_breaker, dict) or CIRCUIT_BREAKER_PREFIX in loaded_notes
        cleaned = CIRCUIT_BREAKER_PREFIX in loaded_notes or (
            had_breaker and self._circuit_breaker_note is None
        )
        self._durable_memory_dirty = cleaned
        self._merge_live_learned_warps(pending, identity, rom)
        self._set_durable_anchor(status)
        self._remember_durable_owner(status, rom)
        # Disk memory can claim deliver-parcel after a lab visit that never
        # set Oak-got-parcel. Live flags win before the first GOAL is chosen.
        self._meta.reconcile_story_milestones(status)
        if status.get("game_started") is True:
            self._ensure_resume_checkpoint()
        self._emit_safe(
            "lifecycle",
            {"status": "durable_memory_restored", "path": str(path)},
        )

    def _merge_live_learned_warps(
        self,
        committed: dict[str, Any],
        identity: dict[str, Any],
        rom: str | None,
    ) -> None:
        """Keep warps learned after the last in-game save.

        Notes and other progress-tied fields stay on the committed snapshot so
        Continue can roll the cartridge back. Warp destinations are ROM facts,
        so `.live`-only keys are merged even when that file is ahead of WRAM.
        """
        committed_raw = committed.get("warps") if isinstance(committed.get("warps"), dict) else {}
        committed_kept = len(self._warps)
        dropped = max(0, len(committed_raw) - committed_kept)

        live_path = live_memory_path(self._committed_memory_path(rom))
        live = load_memory_file(live_path)
        live_raw = (
            live.get("warps")
            if isinstance(live, dict) and isinstance(live.get("warps"), dict)
            else {}
        )
        live_parsed = self._parse_warps(live_raw)
        dropped += max(0, len(live_raw) - len(live_parsed))

        added = 0
        live_skip = None
        if live is None:
            live_skip = "missing"
        else:
            live_skip = geography_mismatch_reason(live, identity)
            if live_skip is None:
                self._warps, added = merge_learned_warps(self._warps, live_parsed)
            else:
                dropped += sum(1 for key in live_parsed if key not in self._warps)

        if added:
            self._durable_memory_dirty = True
        payload: dict[str, Any] = {
            "status": "durable_warps_merged",
            "committed": committed_kept,
            "live": len(live_parsed),
            "kept": len(self._warps),
            "added_from_live": added,
            "dropped": dropped,
        }
        if live_skip:
            payload["live_skip"] = live_skip
        self._emit_safe("lifecycle", payload)

    def _maybe_commit_boot_snapshot(self, state: dict[str, Any] | None = None) -> None:
        """Anchor the restart file to Continue play time without rewriting a later snapshot."""
        if (
            not self._durable_memory_applied
            or self._durable_boot_committed
            or self._checkpoint_sidecar_applied
        ):
            return
        if state is None:
            try:
                state = self.state()
            except Exception:
                return
        status = state.get("status") or {}
        if status.get("game_started") is not True:
            return
        rom = self._durable_rom_filename(state)
        identity = identity_from_status(status, rom)
        if not identity_ready(identity):
            return
        path = self._committed_memory_path(rom)
        if path.is_file():
            self._set_durable_anchor(status)
            self._durable_boot_committed = True
            return
        self._commit_durable_memory(status)
        self._durable_boot_committed = True

    def _persist_durable_memory(self, *, force: bool = False, commit: bool = False) -> None:
        if not self._durable_memory_applied:
            return
        try:
            state = self.state()
        except Exception:
            return
        status = state.get("status") or {}
        if status.get("game_started") is False:
            return
        rom = self._durable_rom_filename(state)
        identity = identity_from_status(status, rom)
        if not identity_ready(identity):
            return
        self._remember_durable_owner(status, rom)
        if self._durable_anchor_play_time is None:
            self._set_durable_anchor(status)
        # Live writes keep the current WRAM clock. Only a verified save/Continue
        # commit stamps the snapshot with the cartridge play time.
        payload = self.serialize_durable_memory(status, rom, anchored=commit)
        fingerprint = json.dumps(payload, sort_keys=True)
        now = time.monotonic()
        due = (now - self._durable_memory_last_write) >= DEFAULT_MEMORY_INTERVAL_SEC
        changed = fingerprint != self._durable_memory_fingerprint
        if not force and not commit and not changed and not (self._durable_memory_dirty and due):
            return
        committed = self._committed_memory_path(rom)
        path = committed if commit else live_memory_path(committed)
        try:
            atomic_write_json(path, payload)
            if commit:
                atomic_write_json(live_memory_path(committed), payload)
        except OSError as exc:
            self._emit_safe("warning", {"message": f"durable memory write failed: {exc}"})
            return
        self._durable_memory_fingerprint = fingerprint
        self._durable_memory_last_write = now
        self._durable_memory_dirty = False

    def _commit_durable_memory(self, status: dict[str, Any] | None = None) -> None:
        """Write the restart snapshot against the cartridge save just verified."""
        if status is not None:
            self._set_durable_anchor(status)
        else:
            try:
                self._set_durable_anchor(self._status())
            except Exception:
                pass
        self._persist_durable_memory(force=True, commit=True)

    # ── observation ────────────────────────────────────────────────────

    def _status(self) -> dict[str, Any]:
        return self.state().get("status") or {}

    def _position(self, status: dict[str, Any]) -> tuple[int | None, int | None]:
        state = self.state()
        pokemon = state.get("pokemon") or {}
        return pokemon.get("x"), pokemon.get("y")

    def _pokemon_labels(self, snapshot: dict[str, Any] | None) -> dict[str, Any]:
        """Use the decision snapshot when checking several input locks together."""
        return snapshot if snapshot is not None else (self.state().get("pokemon") or {})

    def _input_locked(self, pokemon: dict[str, Any] | None = None) -> bool:
        """True while the game runs a scripted scene (player not controllable).

        Covers both wJoyIgnore and wStatusFlags5 bit 6 (simulated movement),
        which together catch the Oak-walks-you-to-the-lab style cutscenes that
        wJoyIgnore alone misses.
        """
        pokemon = self._pokemon_labels(pokemon)
        if pokemon.get("joy_ignore"):
            return True
        flags5 = pokemon.get("status_flags5")
        return bool(isinstance(flags5, int) and flags5 & 0x40)

    def _observation_text(self, status: dict[str, Any], steer: list[str] | None = None) -> str:
        state = self.state()
        pokemon = state.get("pokemon") or {}
        map_id = status.get("map_id")
        x, y = pokemon.get("x"), pokemon.get("y")
        self._sync_object_blockers(status)
        self._record_recent_events(status, x, y)
        lines = [
            f"LOCATION: {status.get('map_name') or f'map {map_id}'} (map {map_id}), position ({x},{y})",
        ]
        lines.extend(self._perception_lines(status, pokemon, x, y))
        current_objective = self._meta.objective(status, set(self._world))
        objective_key = (
            current_objective.key
            if current_objective is not None
            else self._current_objective_key(status)
        )
        self._sync_memory_lifecycle(objective_key, status, current_objective)
        steer_line = self._format_steer_observation(steer)
        if steer_line:
            lines.append(steer_line)
        party = status.get("party") or []
        if party:
            for mon in party:
                moves = _format_moves(mon.get("moves") or [])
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
        story_line = _story_progress_line(status)
        if story_line:
            lines.append(story_line)
        bag_line = _format_bag_line(status)
        if bag_line:
            lines.append(bag_line)
        if self._battery_save_for_run(state):
            lines.append(SAVE_MENU_HINT)
            if (
                self._ingame_save_interval_sec() > 0
                and self._gen1_rom_loaded(state)
            ):
                lines.append(AUTO_SAVE_HINT)
        if self._input_locked():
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
            my_moves = _format_moves(mine.get("moves") or [])
            lines.append(
                f"** IN {battle.get('kind', 'wild').upper()} BATTLE ** enemy {enemy} | "
                f"your {mine.get('species')} {mine.get('hp')}/{mine.get('max_hp')}HP — moves: {my_moves}"
            )
        if self._two_option_menu_ready(pokemon):
            lines.append("MENU: yes_no")
        exits = status.get("exits") or []
        nav = self._nav_result(status, x, y)
        if exits:
            lines.append("EXITS on this map: " + "; ".join(self._format_exits(status, x, y, exits)))
        conns = status.get("connections") or {}
        if conns:
            lines.append(
                "CONNECTIONS: " + ", ".join(self._format_connections(status, x, y, conns))
            )
        if nav is not None:
            self._emit_safe("reachability", self._reachability_event(status, x, y, nav))
        object_lines = self._format_visible_objects(status, x, y)
        if object_lines:
            lines.append("VISIBLE OBJECTS:")
            lines.extend(object_lines)
        failed_gotos = self._format_failed_gotos(status, x, y)
        if failed_gotos:
            lines.append(failed_gotos)
        pending_goto = self._format_pending_goto(status, x, y)
        if pending_goto:
            lines.append(pending_goto)
        visited_line = self._format_visited_maps(status)
        if visited_line:
            lines.append(visited_line)
        lines.extend(self._format_explored(status, x, y))
        walls = self._nearby_walls(status, map_id, x, y)
        if walls:
            lines.append(f"KNOWN WALLS (from failed moves): {'; '.join(walls)}")
        if not self._loop_count_paused(status):
            if self._is_looping(map_id, x, y):
                self._loop_streak += 1
                lines.append(
                    "!! LOOP DETECTED: you have hovered around this spot for many turns. "
                    "Stop oscillating. Pick a direction toward the current objective, "
                    "commit to 4+ steps, and do not re-enter a door you just left."
                )
            else:
                self._loop_streak = 0
        breaker_line = self._format_circuit_breaker(status, x, y)
        if breaker_line:
            lines.append(breaker_line)
            if self._breaker_evidence:
                lines.append(self._breaker_evidence)
        route_loop_line = self._format_route_loop(status, x, y)
        if route_loop_line:
            lines.append(route_loop_line)
        event_lines = self._format_recent_events(status)
        if event_lines:
            lines.append("RECENT EVENTS:")
            lines.extend(event_lines)
        notes_block = self._format_notes()
        if notes_block:
            lines.append(notes_block)
        objective = current_objective
        guidance = self._meta.guidance
        if objective is None:
            goal = "Beat the Champion" if guidance.error else self._meta.goal(status)
            lines.append(f"GOAL: {goal}")
        else:
            lines.append(objective.render(guidance.tier if guidance.key == objective.key else 0))
        return "\n".join(lines)

    def _perception_lines(
        self,
        status: dict[str, Any],
        pokemon: dict[str, Any],
        x: Any,
        y: Any,
    ) -> list[str]:
        lines: list[str] = []
        control = status.get("control") if isinstance(status.get("control"), str) else None
        if not control:
            control = classify_control(pokemon, status)
        if control:
            lines.append(f"CONTROL: {control}")
        facing = facing_name(pokemon.get("facing"))
        if facing:
            front = status.get("in_front") if isinstance(status.get("in_front"), str) else None
            if not front:
                front = in_front_target(
                    x=x,
                    y=y,
                    facing=facing,
                    objects=status.get("objects") if isinstance(status.get("objects"), list) else [],
                    bg_objects=status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else [],
                )
            if front:
                lines.append(f"FACING: {facing} | IN FRONT: {front}")
            else:
                lines.append(f"FACING: {facing}")
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text.strip():
            lines.append(f'ON-SCREEN TEXT: "{screen_text.strip()}"')
        if self._last_input_line:
            lines.append(self._last_input_line)
        lines.extend(self._format_interaction_lines())
        return lines

    def _perception_log_fields(self, status: dict[str, Any]) -> dict[str, Any]:
        state = self.state()
        pokemon = state.get("pokemon") or {}
        live = state.get("status") or status
        control = live.get("control") if isinstance(live.get("control"), str) else None
        if not control:
            control = classify_control(pokemon, live)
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
        if self._last_input_line:
            fields["last_input"] = self._last_input_line
        return fields

    def _perception_snapshot(self) -> dict[str, Any]:
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        control = status.get("control") if isinstance(status.get("control"), str) else None
        if not control:
            control = classify_control(pokemon, status)
        text = status.get("screen_text")
        battle = status.get("battle") if isinstance(status.get("battle"), dict) else {}
        mine = battle.get("my") if isinstance(battle.get("my"), dict) else {}
        moves = mine.get("moves") if isinstance(mine.get("moves"), list) else []
        move_pp = tuple(
            (entry.get("slot"), entry.get("pp"))
            for entry in moves
            if isinstance(entry, dict)
        )
        facing = facing_name(pokemon.get("facing"))
        front = status.get("in_front") if isinstance(status.get("in_front"), str) else None
        objects = status.get("objects") if isinstance(status.get("objects"), list) else []
        bg_objects = status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else []
        if not front:
            front = in_front_target(
                x=pokemon.get("x"),
                y=pokemon.get("y"),
                facing=facing,
                objects=objects,
                bg_objects=bg_objects,
            )
        front_id = status.get("in_front_id") if isinstance(status.get("in_front_id"), str) else ""
        if not front_id:
            front_id = _target_identity(front, objects, bg_objects)
        objective_key = ""
        objective_bits = 0
        try:
            objective = self._meta.objective(status, set(self._world))
        except Exception:
            objective = None
        if objective is not None:
            objective_key = str(getattr(objective, "key", "") or "")
            bits = getattr(objective, "bits", 0)
            objective_bits = bits if isinstance(bits, int) else 0
        elif self._notes_objective_key:
            objective_key = self._notes_objective_key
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
            "battle": bool(status.get("battle") or pokemon.get("in_battle") or control == "BATTLE"),
            "screen_text": text.strip() if isinstance(text, str) else "",
            "enemy_hp": battle.get("enemy_hp"),
            "my_hp": mine.get("hp"),
            "move_pp": move_pp,
            "bag": _bag_counts(status),
            "event_bits": event_bits if isinstance(event_bits, str) else "",
            "objective_key": objective_key,
            "objective_bits": objective_bits,
        }

    def _last_input_result_bits(
        self, name: str, result: dict[str, Any] | None
    ) -> list[str]:
        if not isinstance(result, dict):
            return []
        bits: list[str] = []
        error = result.get("error")
        if isinstance(error, str) and error.strip():
            bits.append(error.strip())
            return bits
        if name == "goto":
            outcome = self._goto_history_outcome(result)
            if outcome:
                bits.append(outcome)
            message = result.get("message")
            if isinstance(message, str) and message.strip() and message.strip() not in bits:
                bits.append(message.strip())
            blocked = result.get("blocked_by_object")
            if blocked is not None:
                bits.append(f"blocked by object {blocked}")
        elif name == "move" and result.get("moved") is False:
            bits.append("blocked")
        interrupted = result.get("interrupted")
        if (
            isinstance(interrupted, str)
            and interrupted.strip()
            and interrupted.strip() not in bits
            and not any(interrupted.strip() in bit for bit in bits)
        ):
            bits.append(interrupted.strip())
        return bits

    def _record_last_input(
        self,
        name: str,
        args: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        result: dict[str, Any] | None = None,
    ) -> None:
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
        result_bits = self._last_input_result_bits(name, result)
        if result_bits:
            if not effects:
                effects = list(result_bits)
            else:
                for bit in result_bits:
                    if bit not in effects:
                        effects.append(bit)
        elif not effects:
            effects.append("nothing changed")
        self._last_input_line = f"LAST INPUT: {call} -> {', '.join(effects)}"

    def _parse_count_map(self, raw: Any) -> dict[str, int]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, int] = {}
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, int) and value >= 0:
                parsed[key] = value
        return parsed

    def _parse_recent_interactions(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        parsed: list[dict[str, Any]] = []
        for item in raw:
            record = self._parse_interaction_record(item)
            if record is not None:
                parsed.append(record)
        return parsed[-MAX_RECENT_INTERACTIONS:]

    def _parse_interaction_record(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        target = raw.get("target")
        if not isinstance(target, str) or not target.strip():
            return None
        inventory = raw.get("inventory")
        target_id = raw.get("target_id")
        return {
            "target": target.strip(),
            "target_id": target_id.strip() if isinstance(target_id, str) and target_id.strip() else target.strip(),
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

    def _parse_open_interaction(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        target = raw.get("target")
        if not isinstance(target, str) or not target.strip():
            return None
        bag = raw.get("start_bag")
        target_id = raw.get("target_id")
        return {
            "target": target.strip(),
            "target_id": target_id.strip() if isinstance(target_id, str) and target_id.strip() else target.strip(),
            "map_id": raw.get("map_id"),
            "map_name": raw.get("map_name") if isinstance(raw.get("map_name"), str) else "",
            "tx": raw.get("tx") if isinstance(raw.get("tx"), int) else None,
            "ty": raw.get("ty") if isinstance(raw.get("ty"), int) else None,
            "start_turn": raw.get("start_turn") if isinstance(raw.get("start_turn"), int) else 0,
            "start_bag": dict(bag) if isinstance(bag, dict) else {},
            "start_events": raw.get("start_events") if isinstance(raw.get("start_events"), str) else "",
            "start_objective": (
                raw.get("start_objective") if isinstance(raw.get("start_objective"), str) else ""
            ),
            "start_bits": raw.get("start_bits") if isinstance(raw.get("start_bits"), int) else 0,
            "bag": dict(raw["bag"]) if isinstance(raw.get("bag"), dict) else {},
            "events": raw.get("events") if isinstance(raw.get("events"), str) else "",
            "objective": raw.get("objective") if isinstance(raw.get("objective"), str) else "",
            "bits": raw.get("bits") if isinstance(raw.get("bits"), int) else 0,
        }

    def _parse_interaction_repeat(self, raw: Any) -> dict[str, Any] | None:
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

    def _inventory_delta(self, before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        start = before if isinstance(before, dict) else {}
        end = after if isinstance(after, dict) else {}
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

    def _objective_delta(self, opened: dict[str, Any]) -> str:
        start_key = str(opened.get("start_objective") or "")
        end_key = str(opened.get("objective") or "")
        start_bits = opened.get("start_bits") if isinstance(opened.get("start_bits"), int) else 0
        end_bits = opened.get("bits") if isinstance(opened.get("bits"), int) else 0
        if start_key and end_key and start_key != end_key:
            return f"{start_key} -> {end_key}"
        if start_bits != end_bits:
            return "bits changed"
        return ""

    def _refresh_open_interaction(self, snapshot: dict[str, Any]) -> None:
        opened = self._open_interaction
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

    def _complete_open_interaction(self) -> None:
        opened = self._open_interaction
        if opened is None:
            return
        inventory = self._inventory_delta(opened.get("start_bag") or {}, opened.get("bag") or {})
        objective = self._objective_delta(opened)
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
            "end_turn": int(self._turn_counter or 0),
            "inventory": inventory,
            "objective": objective,
            "events": events,
            "empty": empty,
        }
        self._recent_interactions.append(record)
        self._recent_interactions = self._recent_interactions[-MAX_RECENT_INTERACTIONS:]
        self._open_interaction = None
        self._durable_memory_dirty = True
        self._note_interaction_repeat(record)

    def _note_interaction_repeat(self, record: dict[str, Any]) -> None:
        ident = str(record.get("target_id") or record.get("target") or "")
        key = _interaction_key(record.get("map_id"), ident)
        total = int(self._interaction_totals.get(key, 0)) + 1
        self._interaction_totals[key] = total
        if record.get("empty"):
            streak = int(self._interaction_empty_streaks.get(key, 0)) + 1
            self._interaction_empty_streaks[key] = streak
            if streak >= 2:
                self._interaction_repeat_note = {
                    "target": record["target"],
                    "target_id": ident,
                    "map_id": record.get("map_id"),
                    "streak": streak,
                    "total": total,
                }
                if streak in INTERACTION_REPEAT_TIERS or streak > 8:
                    self._emit_safe(
                        "interaction_repeat",
                        {
                            "target": record["target"],
                            "map_id": record.get("map_id"),
                            "tx": record.get("tx"),
                            "ty": record.get("ty"),
                            "streak": streak,
                            "total": total,
                            "tier": max(tier for tier in INTERACTION_REPEAT_TIERS if streak >= tier),
                        },
                    )
            return
        self._interaction_empty_streaks[key] = 0
        note = self._interaction_repeat_note
        note_id = ""
        if note:
            note_id = str(note.get("target_id") or note.get("target") or "")
        if note and note_id == ident and note.get("map_id") == record.get("map_id"):
            self._interaction_repeat_note = None

    def _update_interaction(
        self,
        name: str,
        args: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> None:
        if self._open_interaction is not None:
            self._refresh_open_interaction(after)
            held = _interaction_held(after)
            battle = bool(after.get("battle"))
            map_changed = before.get("map_id") != after.get("map_id")
            if not held or battle or map_changed:
                self._complete_open_interaction()
            return
        buttons = args.get("buttons") if isinstance(args, dict) else None
        pressed_a = name == "press" and isinstance(buttons, list) and "A" in buttons
        if not pressed_a or not _overworld_control(before):
            return
        target = _named_in_front(before.get("in_front"))
        if target is None:
            return
        opened = _interaction_held(after) or (
            bool(after.get("screen_text")) and not bool(before.get("screen_text"))
        )
        if not opened:
            return
        tx, ty = _in_front_tile(target)
        target_id = before.get("in_front_id")
        if not isinstance(target_id, str) or not target_id.strip():
            target_id = _target_identity(target)
        bag = before.get("bag") if isinstance(before.get("bag"), dict) else {}
        self._open_interaction = {
            "target": target,
            "target_id": target_id,
            "map_id": before.get("map_id"),
            "map_name": before.get("map_name") if isinstance(before.get("map_name"), str) else "",
            "tx": tx,
            "ty": ty,
            "start_turn": int(self._turn_counter or 0),
            "start_bag": dict(bag),
            "start_events": before.get("event_bits") if isinstance(before.get("event_bits"), str) else "",
            "start_objective": (
                before.get("objective_key") if isinstance(before.get("objective_key"), str) else ""
            ),
            "start_bits": before.get("objective_bits") if isinstance(before.get("objective_bits"), int) else 0,
            "bag": dict(after.get("bag") if isinstance(after.get("bag"), dict) else bag),
            "events": after.get("event_bits") if isinstance(after.get("event_bits"), str) else "",
            "objective": (
                after.get("objective_key") if isinstance(after.get("objective_key"), str) else ""
            ),
            "bits": after.get("objective_bits") if isinstance(after.get("objective_bits"), int) else 0,
        }
        self._durable_memory_dirty = True
        if not _interaction_held(after) and not after.get("battle"):
            self._complete_open_interaction()

    def _format_interaction_record(self, record: dict[str, Any]) -> str:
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

    def _format_interaction_repeat(self) -> str:
        note = self._interaction_repeat_note
        if not note:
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

    def _format_interaction_lines(self) -> list[str]:
        lines: list[str] = []
        recent = self._recent_interactions[-MAX_SHOWN_INTERACTIONS:]
        if recent:
            lines.append("RECENT INTERACTIONS:")
            lines.extend(self._format_interaction_record(item) for item in recent)
        repeat = self._format_interaction_repeat()
        if repeat:
            lines.append(repeat)
        return lines

    def _identity_at_tile(self, status: dict[str, Any], tx: int, ty: int) -> str:
        objects = status.get("objects") if isinstance(status.get("objects"), list) else []
        bg_objects = (
            status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else []
        )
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

    def _last_empty_interaction_matches(
        self, map_id: Any, tx: int, ty: int, target_id: str = ""
    ) -> bool:
        for record in reversed(self._recent_interactions):
            if record.get("map_id") != map_id:
                continue
            record_id = record.get("target_id")
            same_id = bool(target_id) and record_id == target_id
            same_tile = record.get("tx") == tx and record.get("ty") == ty
            if same_id or same_tile:
                return bool(record.get("empty"))
        return False

    def _format_visible_objects(
        self, status: dict[str, Any], x: Any, y: Any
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
            line = f"- {_sprite_observation_label(obj)} at ({obj['x']},{obj['y']}), {motion}"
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

    def _event_mentions_map(self, line: str, status: dict[str, Any]) -> bool:
        map_id = status.get("map_id")
        if isinstance(map_id, int) and re.search(rf"\bmap {map_id}\b", line):
            return True
        map_name = status.get("map_name")
        return isinstance(map_name, str) and bool(map_name) and map_name in line

    def _format_recent_events(self, status: dict[str, Any] | None = None) -> list[str]:
        status = status or {}
        events = list(self._recent_events[-MAX_RECENT_EVENTS:])
        if not events:
            return []
        recent = events[-RECENT_EVENT_RECENT_COUNT:]
        older = [
            line
            for line in events[:-RECENT_EVENT_RECENT_COUNT]
            if self._event_mentions_map(line, status)
        ]
        shown: list[str] = []
        for line in older + recent:
            if line not in shown:
                shown.append(line)
        return shown

    @staticmethod
    def _parse_recent_events(raw: Any) -> list[str]:
        if not isinstance(raw, list):
            return []
        out: list[str] = []
        for item in raw:
            if isinstance(item, str) and item.strip():
                out.append(item.strip()[:MAX_RECENT_EVENT_CHARS])
        return out[-MAX_RECENT_EVENTS:]

    @staticmethod
    def _parse_wild_battles(raw: Any) -> dict[str, int]:
        won = fled = 0
        if isinstance(raw, dict):
            if isinstance(raw.get("won"), int) and raw["won"] >= 0:
                won = raw["won"]
            if isinstance(raw.get("fled"), int) and raw["fled"] >= 0:
                fled = raw["fled"]
        return {"won": won, "fled": fled}

    @staticmethod
    def _real_party(status: dict[str, Any] | None) -> list[dict[str, Any]]:
        party = (status or {}).get("party") or []
        return [mon for mon in party if isinstance(mon, dict) and (mon.get("level") or 0) >= 1]

    @classmethod
    def _party_all_fainted(cls, status: dict[str, Any] | None) -> bool:
        party = cls._real_party(status)
        return bool(party) and all((mon.get("hp") or 0) == 0 for mon in party)

    @classmethod
    def _party_has_living(cls, status: dict[str, Any] | None) -> bool:
        return any((mon.get("hp") or 0) > 0 for mon in cls._real_party(status))

    @staticmethod
    def _party_fully_healed(party: list[dict[str, Any]]) -> bool:
        if not party:
            return False
        return all(
            isinstance(mon.get("hp"), int)
            and isinstance(mon.get("max_hp"), int)
            and mon["max_hp"] > 0
            and mon["hp"] == mon["max_hp"]
            for mon in party
        )

    def _note_battle_wipe(self, status: dict[str, Any] | None) -> None:
        if self._party_all_fainted(status):
            self._battle_wipe_seen = True

    @staticmethod
    def _money_halved(before: Any, after: Any) -> bool:
        return (
            isinstance(before, int)
            and isinstance(after, int)
            and before > 0
            and after == before // 2
        )

    def _blackout_after_battle(self, before: dict[str, Any], after: dict[str, Any]) -> bool:
        wiped = (
            self._battle_wipe_seen
            or self._party_all_fainted(before)
            or self._party_all_fainted(after)
        )
        money_halved = self._money_halved(before.get("money"), after.get("money"))
        map_changed = (
            before.get("map_id") != after.get("map_id") and after.get("map_id") is not None
        )
        # Oak's Lab rival loss heals the starter in place with no money drop.
        if (
            wiped
            and self._party_has_living(after)
            and not money_halved
            and not map_changed
            and before.get("money") == after.get("money")
        ):
            return False
        if wiped or self._party_all_fainted(after):
            return True
        after_party = self._real_party(after)
        before_party = self._real_party(before)
        if money_halved and (map_changed or self._party_fully_healed(after_party)):
            return True
        before_money, after_money = before.get("money"), after.get("money")
        if (
            map_changed
            and self._party_fully_healed(after_party)
            and not self._party_fully_healed(before_party)
            and isinstance(before_money, int)
            and isinstance(after_money, int)
            and after_money < before_money
        ):
            return True
        return False

    def _battle_end_outcome(
        self,
        before: dict[str, Any],
        after: dict[str, Any],
        *,
        via_run: bool,
        last_enemy_hp: Any = None,
        run_confirmed: bool = False,
    ) -> str:
        if after.get("battle"):
            return "ended"
        if self._blackout_after_battle(before, after):
            return "blackout"
        result = after.get("battle_result")
        alive = self._party_has_living(after) or (
            not self._real_party(after) and self._party_has_living(before)
        )
        if result == 1:
            return "ended"
        if via_run:
            # Wild Teleport leaves wBattleResult unchanged, so a leftover 2
            # from an earlier run or catch is not evidence of this escape.
            newly_ran = result == 2 and before.get("battle_result") != 2
            if alive and (run_confirmed or newly_ran):
                return "escaped"
            return "ended"
        if result == 0 and (last_enemy_hp == 0 or last_enemy_hp is None):
            return "won" if alive else "ended"
        if last_enemy_hp == 0 and alive:
            return "won"
        if alive and result is None and last_enemy_hp in (0, None):
            return "won"
        return "ended"

    def _event_snapshot(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any]:
        battle = status.get("battle") if isinstance(status.get("battle"), dict) else None
        party = []
        for mon in self._real_party(status):
            party.append(
                {
                    "nickname": mon.get("nickname") or mon.get("species") or "?",
                    "species": mon.get("species"),
                    "level": mon.get("level"),
                    "hp": mon.get("hp"),
                    "max_hp": mon.get("max_hp"),
                    "moves": [
                        {"name": move.get("name"), "pp": move.get("pp"), "slot": move.get("slot")}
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

    @staticmethod
    def _event_place(snapshot: dict[str, Any]) -> str:
        map_id = snapshot.get("map_id")
        x, y = snapshot.get("x"), snapshot.get("y")
        if isinstance(x, int) and isinstance(y, int):
            return f"map {map_id} ({x},{y})"
        return f"map {map_id}"

    def _append_recent_event(self, text: str) -> None:
        clock = time.strftime("%H:%M")
        body = text.strip()[: MAX_RECENT_EVENT_CHARS - 6]
        line = f"{clock} {body}"
        if self._recent_events and self._recent_events[-1].split(" ", 1)[-1] == body:
            return
        self._recent_events.append(line)
        self._recent_events = self._recent_events[-MAX_RECENT_EVENTS:]
        self._durable_memory_dirty = True

    def _record_recent_events(self, status: dict[str, Any], x: Any, y: Any) -> None:
        current = self._event_snapshot(status, x, y)
        previous = self._event_prev
        self._event_prev = current
        if previous is None:
            return
        events, wild_changed = self._events_from_transition(previous, current)
        if not events and not wild_changed:
            return
        with self._lock:
            for text in events:
                self._append_recent_event(text)
            if wild_changed:
                self._durable_memory_dirty = True

    def _events_from_transition(
        self, prev: dict[str, Any], curr: dict[str, Any]
    ) -> tuple[list[str], bool]:
        events: list[str] = []
        wild_changed = False
        fainted = self._newly_fainted_names(prev, curr)
        blackout = self._transition_blackout(prev, curr)
        prev_kind = prev.get("battle_kind")
        curr_kind = curr.get("battle_kind")

        if prev_kind != "trainer" and curr_kind == "trainer":
            enemy = curr.get("enemy_species")
            vs = f" vs {enemy}" if enemy else ""
            events.append(f"Trainer battle started at {self._event_place(curr)}{vs}.")

        if prev_kind and not curr_kind:
            if blackout:
                events.append(self._blackout_event_text(prev, curr, fainted))
            elif prev_kind == "trainer":
                if self._trainer_battle_won(prev, curr):
                    events.append(f"Won trainer battle at {self._event_place(prev)}.")
                else:
                    events.append(f"Lost trainer battle at {self._event_place(prev)}.")
            elif prev_kind == "wild":
                if prev.get("enemy_hp") == 0:
                    self._wild_battles["won"] = int(self._wild_battles.get("won") or 0) + 1
                    wild_changed = True
                elif curr.get("battle_result") == 2 and self._run_confirmed:
                    self._wild_battles["fled"] = int(self._wild_battles.get("fled") or 0) + 1
                    wild_changed = True
            self._run_confirmed = False
        elif blackout:
            events.append(self._blackout_event_text(prev, curr, fainted))

        if not blackout:
            place = self._event_place(curr)
            for name in fainted:
                events.append(f"{name} fainted at {place}.")
            heal = self._heal_event_text(prev, curr)
            if heal:
                events.append(heal)

        events.extend(self._party_change_events(prev, curr))
        prev_badges = set(prev.get("badges") or [])
        for badge in curr.get("badges") or []:
            if badge not in prev_badges:
                events.append(f"Obtained {badge} badge.")
        return events, wild_changed

    @staticmethod
    def _trainer_battle_won(prev: dict[str, Any], curr: dict[str, Any]) -> bool:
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

    @staticmethod
    def _newly_fainted_names(prev: dict[str, Any], curr: dict[str, Any]) -> list[str]:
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

    def _transition_blackout(self, prev: dict[str, Any], curr: dict[str, Any]) -> bool:
        if curr.get("battle_kind"):
            return False
        prev_party = prev.get("party") or []
        curr_party = curr.get("party") or []
        if not curr_party:
            return False
        prev_wiped = bool(prev_party) and all((mon.get("hp") or 0) == 0 for mon in prev_party)
        curr_alive = any((mon.get("hp") or 0) > 0 for mon in curr_party)
        money_halved = self._money_halved(prev.get("money"), curr.get("money"))
        map_changed = prev.get("map_id") != curr.get("map_id")
        # Lab rival losses heal in place; a wipe alone is not a blackout.
        if prev_wiped and curr_alive and not map_changed and prev.get("money") == curr.get("money"):
            return False
        if prev_wiped and curr_alive and (map_changed or money_halved):
            return True
        if money_halved and (map_changed or prev.get("battle_kind") or prev_wiped):
            return True
        before_money, after_money = prev.get("money"), curr.get("money")
        if (
            prev.get("battle_kind")
            and map_changed
            and curr_alive
            and self._party_fully_healed(curr_party)
            and not self._party_fully_healed(prev_party)
            and isinstance(before_money, int)
            and isinstance(after_money, int)
            and after_money < before_money
        ):
            return True
        return False

    def _blackout_event_text(
        self, prev: dict[str, Any], curr: dict[str, Any], fainted: list[str]
    ) -> str:
        bits: list[str] = []
        place = self._event_place(prev)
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

    def _heal_event_text(self, prev: dict[str, Any], curr: dict[str, Any]) -> str | None:
        prev_party = prev.get("party") or []
        curr_party = curr.get("party") or []
        if not self._party_fully_healed(curr_party):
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

    def _party_change_events(
        self, prev: dict[str, Any], curr: dict[str, Any]
    ) -> list[str]:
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

    def _loop_count_paused(self, status: dict[str, Any], pokemon: dict[str, Any] | None = None) -> bool:
        """Battle, dialogue, and menus are not overworld movement turns."""
        if status.get("battle"):
            return True
        return self._script_holds_movement(pokemon) or self._text_box_holds_control(pokemon)

    def _is_looping(self, map_id: Any, x: Any, y: Any) -> bool:
        self._recent_positions.append((map_id, x, y))
        self._recent_positions = self._recent_positions[-10:]
        if len(self._recent_positions) < 8 or not isinstance(x, int) or not isinstance(y, int):
            return False
        recent = self._recent_positions[-8:]
        return all(
            m == map_id and isinstance(px, int) and isinstance(py, int)
            and abs(px - x) + abs(py - y) <= 2
            for m, px, py in recent
        )

    def _mark_route_discovery(self) -> None:
        """A new tile, warp, or map ends the current no-progress cycle."""
        self._route_epoch += 1
        self._clear_route_loop()

    def _clear_route_loop(self) -> None:
        if self._route_loop_note is None:
            return
        self._route_loop_note = None
        self._durable_memory_dirty = True

    def _encode_route_loop(self) -> dict[str, Any]:
        return {
            "epoch": int(self._route_epoch),
            "tick": int(self._route_tick),
            "note": dict(self._route_loop_note) if self._route_loop_note else None,
        }

    def _parse_map_transitions(self, raw: Any) -> list[dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        parsed: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            keys = ("from_map", "from_x", "from_y", "to_map", "to_x", "to_y")
            if not all(isinstance(item.get(key), int) for key in keys):
                continue
            turn = item.get("turn")
            tick = item.get("tick")
            epoch = item.get("epoch")
            parsed.append(
                {
                    "from_map": item["from_map"],
                    "from_x": item["from_x"],
                    "from_y": item["from_y"],
                    "to_map": item["to_map"],
                    "to_x": item["to_x"],
                    "to_y": item["to_y"],
                    "turn": turn if isinstance(turn, int) and turn >= 0 else 0,
                    "tick": tick if isinstance(tick, int) and tick >= 0 else 0,
                    "epoch": epoch if isinstance(epoch, int) and epoch >= 0 else 0,
                }
            )
        return parsed[-ROUTE_LOOP_HISTORY:]

    def _parse_route_loop_note(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        line = raw.get("line")
        maps = raw.get("maps")
        if not isinstance(line, str) or not line.startswith(ROUTE_LOOP_PREFIX):
            return None
        if not isinstance(maps, list) or not maps:
            return None
        parsed_maps = [m for m in maps if isinstance(m, int)]
        if not parsed_maps:
            return None
        idle = raw.get("idle")
        count = raw.get("count")
        return {
            "line": line[:240],
            "maps": parsed_maps,
            "count": count if isinstance(count, int) and count > 0 else 1,
            "idle": idle if isinstance(idle, int) and idle >= 0 else 0,
        }

    def _restore_route_loop(self, raw: Any) -> None:
        self._route_loop_note = None
        self._route_epoch = 0
        self._route_tick = 0
        if self._map_transitions:
            last = self._map_transitions[-1]
            self._route_epoch = int(last.get("epoch") or 0)
            self._route_tick = int(last.get("tick") or 0)
        if not isinstance(raw, dict):
            return
        epoch = raw.get("epoch")
        tick = raw.get("tick")
        if isinstance(epoch, int) and epoch >= 0:
            self._route_epoch = epoch
        if isinstance(tick, int) and tick >= 0:
            self._route_tick = tick
        note = raw.get("note") if "note" in raw else raw
        self._route_loop_note = self._parse_route_loop_note(note)

    def _append_map_transition(
        self,
        from_map: int,
        from_x: int,
        from_y: int,
        to_map: int,
        to_x: int,
        to_y: int,
    ) -> None:
        if from_map == to_map:
            return
        self._map_transitions.append(
            {
                "from_map": from_map,
                "from_x": from_x,
                "from_y": from_y,
                "to_map": to_map,
                "to_x": to_x,
                "to_y": to_y,
                "turn": int(self._turn_counter or 0),
                "tick": int(self._route_tick),
                "epoch": int(self._route_epoch),
            }
        )
        self._map_transitions = self._map_transitions[-ROUTE_LOOP_HISTORY:]
        self._route_crossed = True
        self._durable_memory_dirty = True

    def _record_settled_transition(self, map_id: int, x: int, y: int) -> None:
        prev = self._last_settled_pose
        self._last_settled_pose = (map_id, x, y)
        self._pending_warp_transition = None
        if prev is None or prev[0] == map_id:
            return
        # Warp crossings are recorded when they settle. This catches outdoor
        # connections and any other map change the warp recorder did not see.
        self._append_map_transition(prev[0], prev[1], prev[2], map_id, x, y)

    def _segment_clean(self, segment: list[dict[str, Any]]) -> bool:
        if not segment:
            return False
        return all(item.get("epoch") == self._route_epoch for item in segment)

    def _turn_span(self, segment: list[dict[str, Any]]) -> int:
        first = int(segment[0].get("turn") or 0)
        last = int(segment[-1].get("turn") or 0)
        span = last - first
        return span if span > 0 else len(segment)

    def _detect_pingpong(
        self, window: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for item in window:
            a, b = item["from_map"], item["to_map"]
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            groups.setdefault(key, []).append(item)
        best: dict[str, Any] | None = None
        for (lo, hi), items in groups.items():
            forward = [item for item in items if item["from_map"] == lo]
            back = [item for item in items if item["from_map"] == hi]
            trips = min(len(forward), len(back))
            if trips < ROUTE_LOOP_PINGPONG_TRIPS:
                continue
            if not self._segment_clean(items):
                continue
            forward_tiles = {(item["from_x"], item["from_y"]) for item in forward}
            back_tiles = {(item["from_x"], item["from_y"]) for item in back}
            via = ""
            if len(forward_tiles) == 1 and len(back_tiles) == 1:
                fx, fy = next(iter(forward_tiles))
                bx, by = next(iter(back_tiles))
                via = f" via ({fx},{fy})/({bx},{by})"
            span = self._turn_span(items)
            line = (
                f"{ROUTE_LOOP_PREFIX} visited maps {lo}<->{hi}{via} "
                f"{trips} times in last {span} turns; no new tiles or exits "
                f"found during it."
            )
            candidate = {
                "line": line,
                "maps": [lo, hi],
                "count": trips,
                "idle": 0,
            }
            if best is None or trips > int(best["count"]):
                best = candidate
        return best

    def _detect_cycle(self, window: list[dict[str, Any]]) -> dict[str, Any] | None:
        for period in range(ROUTE_LOOP_CYCLE_MIN, ROUTE_LOOP_CYCLE_MAX + 1):
            max_repeats = len(window) // period
            if max_repeats < ROUTE_LOOP_CYCLE_REPEATS:
                continue
            for repeats in range(max_repeats, ROUTE_LOOP_CYCLE_REPEATS - 1, -1):
                tail = window[-(period * repeats) :]
                pattern = [
                    (item["from_map"], item["to_map"]) for item in tail[:period]
                ]
                if len(set(pattern)) < 2:
                    continue
                if any(
                    (item["from_map"], item["to_map"]) != pattern[index % period]
                    for index, item in enumerate(tail)
                ):
                    continue
                if not self._segment_clean(tail):
                    continue
                maps: list[int] = [pattern[0][0]]
                for _src, dst in pattern:
                    maps.append(dst)
                seq = ">".join(str(map_id) for map_id in maps)
                span = self._turn_span(tail)
                unique_maps: list[int] = []
                for map_id in maps:
                    if map_id not in unique_maps:
                        unique_maps.append(map_id)
                line = (
                    f"{ROUTE_LOOP_PREFIX} visited maps {seq} repeated {repeats} "
                    f"times in last {span} turns; no new tiles or exits found "
                    f"during it."
                )
                return {
                    "line": line,
                    "maps": unique_maps,
                    "count": repeats,
                    "idle": 0,
                }
        return None

    def _detect_route_loop(self, map_id: int | None = None) -> dict[str, Any] | None:
        window = self._map_transitions[-ROUTE_LOOP_WINDOW:]
        pingpong = self._detect_pingpong(window)
        cycle = self._detect_cycle(window)
        chosen: dict[str, Any] | None = None
        for candidate in (pingpong, cycle):
            if candidate is None:
                continue
            maps = candidate.get("maps") or []
            if isinstance(map_id, int) and map_id not in maps:
                continue
            if chosen is None or len(maps) > len(chosen.get("maps") or []):
                chosen = candidate
        return chosen

    def _sync_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        """Latch a cross-map cycle fact; hold it through pauses so it cannot flap."""
        note = self._route_loop_note
        if status.get("battle") or self._loop_count_paused(status) or self._warp_in_progress():
            return note
        if status.get("game_started") is False:
            return note
        map_id = status.get("map_id")
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return note
        self._route_tick += 1
        self._record_settled_transition(map_id, x, y)
        crossed = self._route_crossed
        self._route_crossed = False
        if crossed:
            detected = self._detect_route_loop(map_id)
            if detected is not None:
                self._route_loop_note = detected
                self._durable_memory_dirty = True
                return detected
        if note is None:
            return None
        maps = note.get("maps") or []
        if map_id not in maps:
            self._clear_route_loop()
            return None
        idle = int(note.get("idle") or 0) + 1
        note["idle"] = idle
        self._durable_memory_dirty = True
        if idle >= ROUTE_LOOP_IDLE_TURNS:
            self._clear_route_loop()
            return None
        return note

    def _format_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        note = self._sync_route_loop(status, x, y)
        if note is None:
            return ""
        return str(note.get("line") or "")

    def _nearby_walls(
        self, status: dict[str, Any], map_id: Any, x: Any, y: Any
    ) -> list[str]:
        if not isinstance(map_id, int) or not isinstance(x, int) or not isinstance(y, int):
            return []
        occupied = self._occupied_object_tiles(status)
        out = []
        for entry in sorted(self._walls.get(map_id, ())):
            try:
                ex, ey, direction = entry.split(",")
                dest = self._move_destination(status, int(ex), int(ey), direction)
                if occupied is not None and dest is not None and dest in occupied:
                    continue
                if abs(int(ex) - x) + abs(int(ey) - y) <= 5:
                    out.append(f"({ex},{ey})->{direction}")
            except ValueError:
                continue
        return out[:12]

    def _update_world(self, status: dict[str, Any]) -> None:
        """Record the current map in the structured world memory.

        First visit to a map emits a `world_update` trace event so the discovery
        is observable in the UI; subsequent visits just bump the count and fold in
        any newly observed outdoor connections.
        """
        map_id = status.get("map_id")
        if not isinstance(map_id, int):
            return
        # Title/menu RAM reports map 0; recording that visit would pin Pallet
        # Town's name to "title screen" for the rest of the run.
        if status.get("game_started") is False:
            return
        entry = self._world.get(map_id)
        if entry is None:
            entry = {
                "name": status.get("map_name") or f"map {map_id}",
                # _turn_counter is the 1-based current turn (incremented on turn()
                # entry); meta.state.turns isn't bumped until the end-of-turn
                # observe(), so it would record a turn too low here.
                "first_turn": self._turn_counter,
                "visits": 0,
                "connections": {},
            }
            self._world[map_id] = entry
            self._mark_route_discovery()
            self.emit(
                "world_update",
                {
                    "map_id": map_id,
                    "name": entry["name"],
                    "discovered_turn": entry["first_turn"],
                    "known_maps": len(self._world),
                },
            )
        entry["visits"] += 1
        conns = status.get("connections") or {}
        if conns:
            entry["connections"].update(conns)
        self._durable_memory_dirty = True

    def _format_visited_maps(self, status: dict[str, Any]) -> str:
        if not self._world:
            return ""
        visited_names = {
            str(entry.get("name") or "")
            for entry in self._world.values()
            if entry.get("name")
        }
        nearby: list[str] = []

        def add(name: Any) -> None:
            if isinstance(name, str) and name and name in visited_names and name not in nearby:
                nearby.append(name)

        add(status.get("map_name"))
        map_id = status.get("map_id")
        if isinstance(map_id, int) and map_id in self._world:
            add(self._world[map_id].get("name"))
            for dest in (self._world[map_id].get("connections") or {}).values():
                add(dest)
        for dest in (status.get("connections") or {}).values():
            add(dest)
        for exit_tile in status.get("exits") or []:
            if isinstance(exit_tile, dict):
                add(exit_tile.get("to"))
        count = len(self._world)
        noun = "map" if count == 1 else "maps"
        if nearby:
            return f"VISITED MAPS: {count} {noun}; nearby: {', '.join(nearby)}"
        return f"VISITED MAPS: {count} {noun}"

    @staticmethod
    def _encode_tiles(tiles: dict[int, set[tuple[int, int]]]) -> dict[str, list[list[int]]]:
        encoded: dict[str, list[list[int]]] = {}
        for map_id, coords in tiles.items():
            encoded[str(map_id)] = [
                [x, y] for x, y in sorted(coords, key=lambda tile: (tile[1], tile[0]))
            ]
        return encoded

    @staticmethod
    def _parse_tiles(raw: Any) -> dict[int, set[tuple[int, int]]]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[int, set[tuple[int, int]]] = {}
        for key, value in raw.items():
            try:
                map_id = int(key)
            except (TypeError, ValueError):
                continue
            if not isinstance(value, list):
                continue
            coords: set[tuple[int, int]] = set()
            for item in value:
                tile = GymAgent._parse_tile_coord(item)
                if tile is not None:
                    coords.add(tile)
            if coords:
                parsed[map_id] = coords
        return parsed

    @staticmethod
    def _parse_tile_coord(item: Any) -> tuple[int, int] | None:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
            if isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0:
                return x, y
            return None
        if isinstance(item, str) and "," in item:
            left, right = item.split(",", 1)
            try:
                x, y = int(left), int(right)
            except ValueError:
                return None
            if x >= 0 and y >= 0:
                return x, y
        return None

    @staticmethod
    def _encode_failed_gotos(entries: list[dict[str, int]]) -> list[list[int]]:
        encoded: list[list[int]] = []
        for entry in entries:
            encoded.append(
                [
                    entry["map_id"],
                    entry["seed_x"],
                    entry["seed_y"],
                    entry["tx"],
                    entry["ty"],
                    entry["count"],
                    entry["last_turn"],
                ]
            )
        return encoded

    @staticmethod
    def _parse_failed_gotos(raw: Any) -> list[dict[str, int]]:
        if not isinstance(raw, list):
            return []
        parsed: list[dict[str, int]] = []
        for item in raw:
            values: tuple[Any, ...] | None = None
            if isinstance(item, (list, tuple)) and len(item) >= 7:
                values = tuple(item[:7])
            elif isinstance(item, dict):
                values = (
                    item.get("map_id"),
                    item.get("seed_x"),
                    item.get("seed_y"),
                    item.get("tx"),
                    item.get("ty"),
                    item.get("count"),
                    item.get("last_turn"),
                )
            if values is None or not all(isinstance(v, int) for v in values):
                continue
            map_id, seed_x, seed_y, tx, ty, count, last_turn = values
            if min(seed_x, seed_y, tx, ty) < 0 or count <= 0:
                continue
            parsed.append(
                {
                    "map_id": map_id,
                    "seed_x": seed_x,
                    "seed_y": seed_y,
                    "tx": tx,
                    "ty": ty,
                    "count": count,
                    "last_turn": last_turn,
                }
            )
        if len(parsed) > MAX_FAILED_GOTOS:
            parsed = parsed[-MAX_FAILED_GOTOS:]
        return parsed

    def _reachable_from(
        self, status: dict[str, Any], x: int, y: int
    ) -> set[tuple[int, int]]:
        walls, hops, bounds = self._pathing_walls(status, status.get("map_id"))
        return reachable_tiles(
            (x, y),
            walls,
            avoid=self._warp_tiles(status),
            hops=hops,
            bounds=bounds,
        )

    def _same_pocket(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        seed_x: int,
        seed_y: int,
    ) -> bool:
        """True when both tiles can walk to each other on goto's directed grid."""
        if (x, y) == (seed_x, seed_y):
            return True
        if (seed_x, seed_y) not in self._reachable_from(status, x, y):
            return False
        return (x, y) in self._reachable_from(status, seed_x, seed_y)

    def _goto_planner_succeeds(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        tx: int,
        ty: int,
    ) -> bool:
        """True when goto can stand on the target or face it from a neighbour."""
        warp_tiles = self._warp_tiles(status)
        map_id = status.get("map_id")
        path_tx, path_ty = tx, ty
        if self._solid_goto_tile(status, tx, ty):
            approach = self._goto_approach_tile(
                status, map_id, x, y, tx, ty, warp_tiles
            )
            if approach is None:
                return False
            path_tx, path_ty = approach
        walls, hops, bounds = self._pathing_walls(status, map_id)
        return (path_tx, path_ty) in reachable_tiles(
            (x, y),
            walls,
            avoid=warp_tiles,
            hops=hops,
            bounds=bounds,
            extra_points=((path_tx, path_ty),),
        )

    def _cap_failed_gotos(self) -> None:
        if len(self._failed_gotos) <= MAX_FAILED_GOTOS:
            return
        # Oldest-to-newest insertion order, not last_turn: resume resets the
        # turn counter, so a new failure can have a smaller turn number.
        self._failed_gotos = self._failed_gotos[-MAX_FAILED_GOTOS:]

    def _failed_goto_clock(self) -> int:
        memory = int(self._memory_turn or 0)
        if memory > 0:
            return memory
        return int(self._turn_counter or 0)

    def _failed_goto_age(self, last_turn: int) -> str:
        clock = self._failed_goto_clock()
        if last_turn <= 0 or clock <= 0 or last_turn > clock:
            return "earlier"
        age = clock - last_turn
        if age <= 0:
            return "this turn"
        unit = "turn" if age == 1 else "turns"
        return f"{age} {unit} ago"

    def _record_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
            and x >= 0
            and y >= 0
        ):
            return
        turn = self._failed_goto_clock()
        for index, entry in enumerate(self._failed_gotos):
            if (
                entry["map_id"] == map_id
                and entry["tx"] == tx
                and entry["ty"] == ty
                and self._same_pocket(status, x, y, entry["seed_x"], entry["seed_y"])
            ):
                entry["count"] += 1
                entry["last_turn"] = turn
                self._failed_gotos.append(self._failed_gotos.pop(index))
                self._durable_memory_dirty = True
                return
        self._failed_gotos.append(
            {
                "map_id": map_id,
                "seed_x": x,
                "seed_y": y,
                "tx": tx,
                "ty": ty,
                "count": 1,
                "last_turn": turn,
            }
        )
        self._cap_failed_gotos()
        self._durable_memory_dirty = True

    def _forget_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
        ):
            return
        kept = [
            entry
            for entry in self._failed_gotos
            if not (
                entry["map_id"] == map_id
                and entry["tx"] == tx
                and entry["ty"] == ty
                and self._same_pocket(status, x, y, entry["seed_x"], entry["seed_y"])
            )
        ]
        if len(kept) != len(self._failed_gotos):
            self._failed_gotos = kept
            self._durable_memory_dirty = True

    def _area_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> list[dict[str, int]]:
        map_id = status.get("map_id")
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
        ):
            return []
        kept: list[dict[str, int]] = []
        visible: list[dict[str, int]] = []
        changed = False
        for entry in self._failed_gotos:
            same_area = entry["map_id"] == map_id and self._same_pocket(
                status, x, y, entry["seed_x"], entry["seed_y"]
            )
            if same_area and self._goto_planner_succeeds(
                status, x, y, entry["tx"], entry["ty"]
            ):
                changed = True
                continue
            kept.append(entry)
            if same_area:
                visible.append(entry)
        if changed:
            self._failed_gotos = kept
            self._durable_memory_dirty = True
        return visible

    def _failed_goto_tag(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> str:
        count = 0
        for entry in self._area_failed_gotos(status, x, y):
            if entry["tx"] == tx and entry["ty"] == ty:
                count += entry["count"]
        if count <= 0:
            return ""
        return f"; goto failed {count}x from this area"

    def _format_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        listed = {
            (exit_tile["x"], exit_tile["y"])
            for exit_tile in (status.get("exits") or [])[:10]
            if isinstance(exit_tile.get("x"), int) and isinstance(exit_tile.get("y"), int)
        }
        others = [
            entry
            for entry in self._area_failed_gotos(status, x, y)
            if (entry["tx"], entry["ty"]) not in listed
        ]
        if not others:
            return ""
        others.sort(key=lambda entry: (-entry["count"], -entry["last_turn"], entry["ty"], entry["tx"]))
        parts = [
            f"({entry['tx']},{entry['ty']}) failed {entry['count']}x "
            f"({self._failed_goto_age(entry['last_turn'])})"
            for entry in others[:MAX_FAILED_GOTO_LINES]
        ]
        return "FAILED GOTOS: " + ", ".join(parts)

    @staticmethod
    def _parse_pending_goto(raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        map_id = raw.get("map_id")
        tx, ty = raw.get("tx"), raw.get("ty")
        x, y = raw.get("x"), raw.get("y")
        result = raw.get("result")
        if not (
            isinstance(map_id, int)
            and isinstance(tx, int)
            and isinstance(ty, int)
            and isinstance(x, int)
            and isinstance(y, int)
        ):
            return None
        if min(tx, ty, x, y) < 0:
            return None
        if not isinstance(result, str) or not result:
            return None
        return {
            "map_id": map_id,
            "tx": tx,
            "ty": ty,
            "x": x,
            "y": y,
            "result": result,
        }

    def _clear_pending_goto(self) -> None:
        if self._pending_goto is None:
            return
        self._pending_goto = None
        self._durable_memory_dirty = True

    def _set_pending_goto(
        self,
        map_id: int,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: str,
    ) -> None:
        if not (isinstance(x, int) and isinstance(y, int)):
            return
        self._pending_goto = {
            "map_id": map_id,
            "tx": tx,
            "ty": ty,
            "x": x,
            "y": y,
            "result": result,
        }
        self._durable_memory_dirty = True

    def _replace_pending_goto_if_new_target(self, map_id: Any, tx: int, ty: int) -> None:
        pending = self._pending_goto
        if pending is None:
            return
        if pending["map_id"] == map_id and pending["tx"] == tx and pending["ty"] == ty:
            return
        self._clear_pending_goto()

    def _goto_interrupt_label(self, after: dict[str, Any]) -> str | None:
        """Cause of a stopped goto, taken from observed battle/dialogue/script state."""
        battle = after.get("battle")
        if battle:
            kind = battle.get("kind") if isinstance(battle, dict) else None
            if kind == "wild":
                return "interrupted by wild battle"
            if kind == "trainer":
                return "interrupted by trainer battle"
            return "interrupted by battle"
        pokemon = self.state().get("pokemon") or {}
        flags7 = pokemon.get("status_flags7")
        if isinstance(flags7, int) and flags7 & BIT_TRAINER_BATTLE:
            return "interrupted by trainer battle"
        if self._text_box_holds_control():
            return "interrupted by dialogue"
        if self._script_holds_movement():
            return "interrupted by script"
        return None

    def _update_pending_goto(
        self,
        map_id: Any,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: dict[str, Any],
    ) -> None:
        if not isinstance(map_id, int):
            return
        pending = self._pending_goto
        same_target = (
            pending is not None
            and pending["map_id"] == map_id
            and pending["tx"] == tx
            and pending["ty"] == ty
        )
        if result.get("arrived") or result.get("arrived_adjacent"):
            if same_target:
                self._clear_pending_goto()
            return
        if result.get("entered_new_map"):
            # A goto target is a tile on the map where the call started.
            self._clear_pending_goto()
            return
        if result.get("no_path"):
            if same_target:
                self._set_pending_goto(map_id, tx, ty, x, y, "no_path")
            return
        interrupted = result.get("interrupted")
        if isinstance(interrupted, str) and interrupted:
            self._set_pending_goto(map_id, tx, ty, x, y, interrupted)

    def _sync_pending_goto(self, status: dict[str, Any], x: Any, y: Any) -> dict[str, Any] | None:
        """Drop a pending goto that the live map or position has made obsolete.

        Obsolete when the player is no longer on the map where the goto was
        issued, or is standing on the target tile. A map change makes the
        stored coordinate meaningless; standing on the tile means it was reached.
        """
        pending = self._pending_goto
        if pending is None:
            return None
        map_id = status.get("map_id")
        if map_id != pending["map_id"]:
            self._clear_pending_goto()
            return None
        if isinstance(x, int) and isinstance(y, int) and (x, y) == (pending["tx"], pending["ty"]):
            self._clear_pending_goto()
            return None
        return pending

    def _format_pending_goto(self, status: dict[str, Any], x: Any, y: Any) -> str:
        pending = self._sync_pending_goto(status, x, y)
        if pending is None:
            return ""
        return (
            f"PREVIOUS NAVIGATION: target map {pending['map_id']} "
            f"({pending['tx']},{pending['ty']}) | result: {pending['result']} | "
            f"last position ({pending['x']},{pending['y']}) | reached: no"
        )

    def _record_tile_visit(self, status: dict[str, Any] | None = None) -> None:
        """Remember the tile the player is standing on, if the position is settled."""
        if status is None:
            status = self._status()
        if status.get("game_started") is False:
            return
        if self._warp_in_progress():
            return
        map_id = status.get("map_id")
        x, y = self._position(status)
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        if x < 0 or y < 0:
            return
        # A multi-step move can cross the pending tile and stop past it.
        # Reconcile on every settled visit, not only the final observation.
        self._sync_pending_goto(status, x, y)
        if self._circuit_breaker_note is not None:
            # A goto/press route can leave the stall neighborhood and return
            # in one tool call. Expire from the settled intermediate tile.
            self._sync_circuit_breaker(status, x, y, count_idle=False)
        self._remember_tile(map_id, x, y)

    def _remember_tile(self, map_id: int, x: int, y: int) -> None:
        tiles = self._tiles.setdefault(map_id, set())
        if (x, y) in tiles:
            return
        tiles.add((x, y))
        self._durable_memory_dirty = True
        self._mark_route_discovery()

    def _used_warp_sources(self, map_id: int) -> set[tuple[int, int]]:
        sources: set[tuple[int, int]] = set()
        prefix = f"{map_id},"
        for key in self._warps:
            if not key.startswith(prefix):
                continue
            parts = key.split(",")
            if len(parts) != 3:
                continue
            try:
                sources.add((int(parts[1]), int(parts[2])))
            except ValueError:
                continue
        return sources

    def _format_explored(self, status: dict[str, Any], x: Any, y: Any) -> list[str]:
        """Factual coverage of tiles reachable from here. No routing advice."""
        map_id = status.get("map_id")
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return []
        walls, hops, bounds = self._pathing_walls(status, map_id)
        # Without live collision bounds the flood fill is an optimistic pad
        # around the player, not the tiles that can actually be reached.
        if bounds is None:
            return []
        warps = self._warp_tiles(status)
        reachable = reachable_tiles(
            (x, y), walls, avoid=warps, hops=hops, bounds=bounds,
        )
        if not reachable:
            return []
        visited = set(self._tiles.get(map_id, ()))
        visited.add((x, y))
        # A confirmed warp means the player stood on that source tile.
        visited.update(self._used_warp_sources(map_id))
        stood = len(visited & reachable)
        lines = [
            f"EXPLORED: you have stood on {stood} of {len(reachable)} tiles you can reach on this map"
        ]
        edges = unexplored_edges(
            reachable, visited, (x, y), walls, hops=hops, bounds=bounds, avoid=warps,
        )
        if edges:
            listed = ", ".join(f"({ex},{ey})" for ex, ey in edges)
            lines.append(f"UNEXPLORED EDGES: {listed}")
        return lines

    @staticmethod
    def _parse_warps(raw: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[str, dict[str, Any]] = {}
        for key, value in raw.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            dst_map, dst_x, dst_y = value.get("map_id"), value.get("x"), value.get("y")
            if not all(isinstance(v, int) for v in (dst_map, dst_x, dst_y)):
                continue
            name = value.get("name")
            parsed[key] = {
                "map_id": dst_map,
                "x": dst_x,
                "y": dst_y,
                "name": name if isinstance(name, str) and name else f"map {dst_map}",
            }
        return parsed

    def _listed_exit_tiles(self, status: dict[str, Any]) -> list[tuple[int, int]]:
        tiles: list[tuple[int, int]] = []
        for exit_tile in status.get("exits") or []:
            x, y = exit_tile.get("x"), exit_tile.get("y")
            if isinstance(x, int) and isinstance(y, int):
                tiles.append((x, y))
        return tiles

    def _source_warp_tile(
        self, status: dict[str, Any], x: Any, y: Any, direction: str | None
    ) -> tuple[int, int] | None:
        """Exit tile the player used, or None when this map change was not a listed warp."""
        if not isinstance(x, int) or not isinstance(y, int):
            return None
        exits = self._listed_exit_tiles(status)
        if not exits:
            return None
        # Prefer the tile stepped onto. After a warp the player often lands on a
        # different exit; checking the start tile first would credit that landing
        # to the stairs they just left.
        stepped: tuple[int, int] | None = None
        if direction in _DELTA:
            dx, dy = _DELTA[direction]
            stepped = (x + dx, y + dy)
            if stepped in exits:
                return stepped
        if (x, y) in exits:
            return (x, y)
        # Fire Red mined warp coords can sit one tile off the tile the player used.
        near: list[tuple[int, int]] = []
        for cx, cy in ([stepped] if stepped is not None else []) + [(x, y)]:
            for exit_tile in exits:
                if abs(exit_tile[0] - cx) + abs(exit_tile[1] - cy) <= 1 and exit_tile not in near:
                    near.append(exit_tile)
        if len(near) == 1:
            return near[0]
        return None

    def _has_warp_control_labels(self) -> bool:
        pokemon = self.state().get("pokemon") or {}
        return isinstance(pokemon.get("status_flags3"), int) or isinstance(
            pokemon.get("movement_flags"), int
        )

    def _warp_in_progress(self, pokemon: dict[str, Any] | None = None) -> bool:
        """True while fade, door walk-out, or warp flags still own the player."""
        pokemon = self._pokemon_labels(pokemon)
        walk_counter = pokemon.get("walk_counter")
        if isinstance(walk_counter, int) and walk_counter:
            return True
        if pokemon.get("joy_ignore"):
            return True
        flags3 = pokemon.get("status_flags3")
        if isinstance(flags3, int) and flags3 & (BIT_WARP_FROM_CUR_SCRIPT | BIT_ON_DUNGEON_WARP):
            return True
        flags6 = pokemon.get("status_flags6")
        if isinstance(flags6, int) and flags6 & WARP_STATUS_FLAGS6:
            return True
        flags7 = pokemon.get("status_flags7")
        if isinstance(flags7, int) and flags7 & BIT_FORCED_WARP:
            return True
        movement = pokemon.get("movement_flags")
        return bool(
            isinstance(movement, int) and movement & (BIT_STANDING_ON_DOOR | BIT_EXITING_DOOR)
        )

    def _wait_warp_settle(self, src_map: int) -> tuple[int, int, int, str] | None:
        """Wait until the destination map and landing tile stop changing."""
        last: tuple[Any, Any, Any] | None = None
        stable = 0
        needed = (
            WARP_SETTLE_STABLE_READS
            if self._has_warp_control_labels()
            else WARP_SETTLE_STABLE_READS_NO_FLAGS
        )
        for _ in range(MAX_WARP_SETTLE_POLLS):
            if self.should_stop():
                return None
            self.sequence([{"type": "wait", "frames": WARP_SETTLE_POLL_FRAMES}])
            state = self.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            map_id, x, y = status.get("map_id"), pokemon.get("x"), pokemon.get("y")
            snap = (map_id, x, y)
            idle = (
                isinstance(map_id, int)
                and map_id != src_map
                and isinstance(x, int)
                and isinstance(y, int)
                and not status.get("battle")
                and not self._warp_in_progress()
            )
            if idle and snap == last:
                stable += 1
                if stable >= needed:
                    name = status.get("map_name") or f"map {map_id}"
                    return map_id, x, y, str(name)
            elif idle:
                last = snap
                stable = 1
            else:
                last = None
                stable = 0
        return None

    def _snapshot_status(self) -> dict[str, Any]:
        """Copy the current status so a later in-place map mutation cannot rewrite it."""
        status = dict(self._status())
        exits = status.get("exits")
        if isinstance(exits, list):
            status["exits"] = [
                dict(exit_tile) if isinstance(exit_tile, dict) else exit_tile
                for exit_tile in exits
            ]
        return status

    def _record_taken_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> None:
        """Remember a warp the player just walked through, after the landing settles."""
        src_map = src_status.get("map_id")
        if not isinstance(src_map, int):
            return
        src_tile = self._source_warp_tile(src_status, src_xy[0], src_xy[1], direction)
        if src_tile is None:
            return
        if self._status().get("map_id") == src_map:
            if not self._should_wait_for_pending_warp(src_status, src_xy, direction):
                return
            if not self._wait_for_map_change(src_map):
                return
        settled = self._wait_warp_settle(src_map)
        if settled is None:
            return
        dst_map, dst_x, dst_y, dst_name = settled
        key = f"{src_map},{src_tile[0]},{src_tile[1]}"
        if key not in self._warps:
            self._mark_route_discovery()
        self._warps[key] = {
            "map_id": dst_map,
            "x": dst_x,
            "y": dst_y,
            "name": dst_name,
        }
        self._append_map_transition(
            src_map,
            int(src_tile[0]),
            int(src_tile[1]),
            dst_map,
            int(dst_x),
            int(dst_y),
        )
        self._last_settled_pose = (dst_map, int(dst_x), int(dst_y))
        self._pending_warp_transition = None
        self._remember_tile(src_map, src_tile[0], src_tile[1])
        self._durable_memory_dirty = True

    def _should_wait_for_pending_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> bool:
        """True when a warp animation may still be running on the source map."""
        if self._warp_in_progress():
            return True
        if self._has_warp_control_labels():
            return False
        if self._source_warp_tile(src_status, src_xy[0], src_xy[1], direction) is not None:
            return True
        after = self._status()
        ax, ay = self._position(after)
        return self._source_warp_tile(after, ax, ay, None) is not None

    def _wait_for_map_change(self, src_map: int) -> bool:
        for _ in range(MAX_WARP_SETTLE_POLLS):
            if self.should_stop():
                return False
            if self._status().get("map_id") != src_map:
                return True
            self.sequence([{"type": "wait", "frames": WARP_SETTLE_POLL_FRAMES}])
        return self._status().get("map_id") != src_map

    def _warp_memory_tag(
        self, map_id: Any, x: Any, y: Any, *, suppress_untaken: bool = False
    ) -> str:
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return ""
        learned = self._warps.get(f"{map_id},{x},{y}")
        if not learned:
            return "" if suppress_untaken else " not taken yet"
        name = learned.get("name") or f"map {learned.get('map_id')}"
        return f" used, leads to {name} ({learned['x']},{learned['y']})"

    def _objective_targets_current_map(self, status: dict[str, Any]) -> bool:
        here = status.get("map_id")
        if not isinstance(here, int):
            return False
        objective = self._meta.objective(status, set(self._world))
        if objective is None or objective.key == "complete":
            return False
        return here in objective.maps

    # ── tools ──────────────────────────────────────────────────────────

    def _wait_move_settle(self) -> None:
        """Wait out a walk or ledge hop. Hops set wJoyIgnore and take two tiles."""
        self.sequence([{"type": "wait", "frames": MOVE_SETTLE_FRAMES}])
        for _ in range(12):
            pokemon = self.state().get("pokemon") or {}
            if not pokemon.get("walk_counter") and not pokemon.get("joy_ignore"):
                return
            self.sequence([{"type": "wait", "frames": 8}])

    def _single_step(self, direction: str, before_map: Any) -> bool:
        """One tile in `direction`. Returns True if position or map changed."""
        src_status = self._snapshot_status()
        px, py = self._position(src_status)
        self.press(direction)
        self._wait_move_settle()
        status = self._status()
        nx, ny = self._position(status)
        if (nx, ny) == (px, py) and status.get("map_id") == before_map:
            # The first press may have only TURNED the player to face this
            # direction. Try once more before calling it a wall.
            src_status = self._snapshot_status()
            px, py = self._position(src_status)
            self.press(direction)
            self._wait_move_settle()
            status = self._status()
            nx, ny = self._position(status)
        if (nx, ny) == (px, py) and status.get("map_id") == before_map:
            self._record_wall(before_map, px, py, direction, before_status=src_status)
            return False
        self._forget_wall(before_map, px, py, direction)
        self._record_taken_warp(src_status, (px, py), direction)
        self._record_tile_visit()
        return True

    def _is_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> bool:
        return f"{x},{y},{direction}" in self._walls.get(map_id, set())

    def _tool_move(self, direction: str, steps: int) -> dict[str, Any]:
        steps = max(1, min(8, int(steps)))
        status = self._status()
        before_map = status.get("map_id")
        bx, by = self._position(status)
        if status.get("battle"):
            return {
                "error": "in battle — use run_away or battle_move before moving",
                "requested": steps,
                "walked": 0,
                "moved": False,
                "from": {"x": bx, "y": by, "map": before_map},
                "to": {"x": bx, "y": by, "map": before_map, "map_name": status.get("map_name")},
                "entered_new_map": False,
                "in_battle": True,
            }
        walked = 0
        for _ in range(steps):
            if not self._single_step(direction, before_map):
                break
            walked += 1
            if self._status().get("map_id") != before_map:
                break  # entered a door / new map
        after = self._status()
        ax, ay = self._position(after)
        return {
            "requested": steps,
            "walked": walked,
            "moved": walked > 0,
            "from": {"x": bx, "y": by, "map": before_map},
            "to": {"x": ax, "y": ay, "map": after.get("map_id"), "map_name": after.get("map_name")},
            "entered_new_map": after.get("map_id") != before_map,
            "in_battle": bool(after.get("battle")),
        }

    def _tool_goto(self, tx: int, ty: int) -> dict[str, Any]:
        """A* navigation to (tx,ty) on the current map, routing around collision and learned walls.

        Plans a path with `astar` over tileset passability, directional ledge hops, and
        edges learned from failed steps. Re-plans when a step reveals a new blocker such
        as an NPC. If collision already shows the target is unreachable, returns `no_path`
        without walking. If the target is an exit and arriving there didn't change the
        map, it nudges onto neighbouring tiles to trigger the warp — this also absorbs the
        ~1-tile coordinate offset in the mined Fire Red warp tiles. A solid object tile
        is approached from a reachable neighbour and faced; A is not pressed.
        """
        status = self._status()
        before_map = status.get("map_id")
        start_status = status
        start_x, start_y = self._position(status)
        if status.get("battle"):
            x, y = self._position(status)
            return {
                "error": "in battle — use run_away or battle_move before moving",
                "target": {"x": tx, "y": ty},
                "arrived": False,
                "position": {"x": x, "y": y, "map": before_map, "map_name": status.get("map_name")},
                "entered_new_map": False,
                "in_battle": True,
            }
        # A different overworld goto replaces any unfinished destination.
        self._replace_pending_goto_if_new_target(before_map, tx, ty)
        # Warp tiles to route around: stepping onto a door/stair teleports you, so A* must
        # never path *through* one en route to an unreachable target (that's how the agent
        # accidentally bounced upstairs while heading for a Pallet/Route coordinate).
        warp_tiles = self._warp_tiles(status)
        path_tx, path_ty = tx, ty
        approach: tuple[int, int] | None = None
        if self._solid_goto_tile(status, tx, ty):
            approach = self._goto_approach_tile(
                status, before_map, start_x, start_y, tx, ty, warp_tiles
            )
            if approach is not None:
                path_tx, path_ty = approach
        no_path = False
        seen_plans: set[tuple[Any, ...]] = set()
        for _ in range(64):  # replan cap; progress is enforced by seen_plans
            status = self._status()
            if status.get("map_id") != before_map:
                break
            x, y = self._position(status)
            if not isinstance(x, int) or not isinstance(y, int):
                break
            if (x, y) == (path_tx, path_ty):
                break
            map_walls, hops, bounds = self._pathing_walls(status, before_map)
            plan_key = (x, y, frozenset(map_walls))
            if plan_key in seen_plans:
                no_path = True
                break
            seen_plans.add(plan_key)
            if (path_tx, path_ty) not in reachable_tiles(
                (x, y), map_walls, avoid=warp_tiles, hops=hops, bounds=bounds,
                extra_points=((path_tx, path_ty),),
            ):
                no_path = True
                break
            path = astar((x, y), (path_tx, path_ty), map_walls, avoid=warp_tiles, hops=hops, bounds=bounds)
            if not path:
                no_path = True
                break
            # Walk the planned path until a step fails (new wall) or the map changes,
            # then the outer loop re-plans from the new position.
            walls_before = self._learned_block_count(before_map)
            for direction in path:
                if self._position(self._status()) == (path_tx, path_ty):
                    break
                if self._single_step(direction, before_map):
                    if self._status().get("map_id") != before_map:
                        break
                else:
                    break  # hit an unknown wall; _single_step recorded it -> re-plan
            if self._status().get("map_id") != before_map:
                break
            if self._position(self._status()) == (path_tx, path_ty):
                break
            if (
                self._position(self._status()) == (x, y)
                and self._learned_block_count(before_map) == walls_before
            ):
                # Step failed without learning a new edge (input lock / battle).
                break

        after = self._status()
        ax, ay = self._position(after)
        arrived = (ax, ay) == (tx, ty) and after.get("map_id") == before_map
        # Exit-nudge: if we reached the target exit tile but didn't warp, the warp tile is
        # within ~1 tile (Fire Red's mined coords are slightly offset) — step onto each
        # neighbour to trigger it, returning to the spot between tries.
        if arrived and after.get("map_id") == before_map and self._is_exit_near(after, tx, ty):
            for direction in ("DOWN", "LEFT", "RIGHT", "UP"):
                if self._single_step(direction, before_map):
                    if self._status().get("map_id") != before_map:
                        break  # warped!
                    # moved but no warp — step back to keep trying from the exit tile
                    opp = {"DOWN": "UP", "UP": "DOWN", "LEFT": "RIGHT", "RIGHT": "LEFT"}[direction]
                    self._single_step(opp, before_map)
            after = self._status()
            ax, ay = self._position(after)

        arrived = (ax, ay) == (tx, ty) and after.get("map_id") == before_map
        entered_new_map = after.get("map_id") != before_map
        in_battle = bool(after.get("battle"))
        arrived_adjacent = False
        facing_target = False
        if (
            approach is not None
            and not arrived
            and not entered_new_map
            and not in_battle
            and (ax, ay) == approach
        ):
            facing_target = self._face_tile(tx, ty)
            after = self._status()
            ax, ay = self._position(after)
            arrived_adjacent = (
                (ax, ay) == approach and after.get("map_id") == before_map
            )
        result = {
            "target": {"x": tx, "y": ty},
            "arrived": arrived,
            "position": {"x": ax, "y": ay, "map": after.get("map_id"), "map_name": after.get("map_name")},
            "entered_new_map": entered_new_map,
            "in_battle": in_battle,
        }
        if arrived_adjacent:
            result["arrived_adjacent"] = True
            result["facing_target"] = facing_target
            drop_nudge = self._last_empty_interaction_matches(
                before_map, tx, ty, self._identity_at_tile(after, tx, ty)
            )
            if drop_nudge:
                result["message"] = (
                    "arrived adjacent and facing the target"
                    if facing_target
                    else "arrived adjacent to the target"
                )
            else:
                result["message"] = (
                    "arrived adjacent and facing the target; press A to interact"
                    if facing_target
                    else "arrived adjacent to the target; face it and press A to interact"
                )
        if not arrived and not arrived_adjacent and not entered_new_map and not in_battle:
            if not no_path:
                # Re-check with the latest learned walls so a blocked approach
                # that exhausted retries still reports a clear no-path result.
                map_walls, hops, bounds = self._pathing_walls(after, before_map)
                if isinstance(ax, int) and isinstance(ay, int):
                    no_path = (path_tx, path_ty) not in reachable_tiles(
                        (ax, ay), map_walls, avoid=warp_tiles, hops=hops, bounds=bounds,
                        extra_points=((path_tx, path_ty),),
                    )
            if no_path:
                result["no_path"] = True
                result["blocked_at"] = {"x": ax, "y": ay}
                door = self._goto_via_door(after, ax, ay, tx, ty)
                if door is not None:
                    result["use_door"] = door["door"]
                    result["message"] = (
                        f"use door ({door['door']['x']},{door['door']['y']}) first"
                        + (f": reachable via {door['chain']}" if door.get("chain") else "")
                    )
                    self._emit_safe(
                        "reachability",
                        {
                            "map_id": before_map,
                            "x": ax,
                            "y": ay,
                            "goto": {"x": tx, "y": ty},
                            "decision": "use_door",
                            "door": door["door"],
                            "chain": door.get("chain") or "",
                        },
                    )
                else:
                    self._record_failed_goto(before_map, ax, ay, tx, ty, after)
        if not arrived and not arrived_adjacent and not entered_new_map and not in_battle:
            blocked_by_object = self._blocked_by_object(after, ax, ay, tx, ty)
            if blocked_by_object is not None:
                result["blocked_by_object"] = blocked_by_object
        elif arrived or arrived_adjacent or entered_new_map:
            pocket_x, pocket_y = (ax, ay) if (arrived or arrived_adjacent) else (start_x, start_y)
            pocket_status = after if (arrived or arrived_adjacent) else start_status
            self._forget_failed_goto(before_map, pocket_x, pocket_y, tx, ty, pocket_status)
        if not arrived and not arrived_adjacent and not entered_new_map and not result.get("no_path"):
            interrupted = self._goto_interrupt_label(after)
            if interrupted:
                result["interrupted"] = interrupted
        self._update_pending_goto(before_map, tx, ty, ax, ay, result)
        return result

    @staticmethod
    def _bg_pc_tile(status: dict[str, Any], tx: int, ty: int) -> bool:
        raw = status.get("bg_objects")
        if not isinstance(raw, list):
            return False
        for item in raw:
            if not isinstance(item, dict):
                continue
            if item.get("x") == tx and item.get("y") == ty and item.get("kind") == "PC/computer":
                return True
        return False

    def _solid_goto_tile(self, status: dict[str, Any], tx: int, ty: int) -> bool:
        """True when (tx, ty) is a sprite, object, or impassable background tile."""
        occupied = self._occupied_object_tiles(status)
        if occupied is not None and (tx, ty) in occupied:
            return True
        collision = status.get("collision")
        if not isinstance(collision, dict):
            return False
        width, height = collision.get("width"), collision.get("height")
        if isinstance(width, int) and isinstance(height, int):
            if not (0 <= tx < width and 0 <= ty < height):
                return False
        return (tx, ty) in {
            (int(tile[0]), int(tile[1]))
            for tile in (collision.get("impassable") or [])
            if isinstance(tile, (list, tuple)) and len(tile) >= 2
        }

    def _goto_approach_tile(
        self,
        status: dict[str, Any],
        map_id: Any,
        start_x: Any,
        start_y: Any,
        tx: int,
        ty: int,
        warp_tiles: frozenset[tuple[int, int]],
    ) -> tuple[int, int] | None:
        """Nearest reachable tile adjacent to a solid goto target, or None."""
        if not isinstance(start_x, int) or not isinstance(start_y, int):
            return None
        walls, hops, bounds = self._pathing_walls(status, map_id)
        reachable = reachable_tiles(
            (start_x, start_y), walls, avoid=warp_tiles, hops=hops, bounds=bounds,
            extra_points=((tx, ty),),
        )
        candidates: list[tuple[int, int, int, int, int]] = []
        pc_target = self._bg_pc_tile(status, tx, ty)
        for dx, dy in _DELTA.values():
            nx, ny = tx + dx, ty + dy
            # PC handlers open only when the player faces up, so stand south.
            if pc_target and (nx, ny) != (tx, ty + 1):
                continue
            if (nx, ny) not in reachable or self._solid_goto_tile(status, nx, ny):
                continue
            # A warp is a legal goto destination, but standing on one to face a
            # solid tile would leave the map. Keep it only if already there.
            if (nx, ny) in warp_tiles and (nx, ny) != (start_x, start_y):
                continue
            if (nx, ny) == (start_x, start_y):
                path_len = 0
            else:
                path = astar(
                    (start_x, start_y), (nx, ny), walls, avoid=warp_tiles, hops=hops, bounds=bounds
                )
                if path is None:
                    continue
                path_len = len(path)
            candidates.append((path_len, abs(nx - start_x) + abs(ny - start_y), ny, nx))
        if not candidates:
            return None
        _plen, _dist, ny, nx = min(candidates)
        return (nx, ny)

    def _turn_toward(self, direction: str) -> None:
        """Face `direction` without walking or hopping a ledge."""
        # Tests replace press and have no frame control. Live play uses a
        # turn-length hold so the input cannot start a step after turning.
        if getattr(self.press, "__func__", None) is PokemonAgent.press:
            self._client.press_button(direction, TURN_FRAMES)
        else:
            self.press(direction)

    def _face_tile(self, tx: int, ty: int) -> bool:
        """Turn to face (tx, ty) from an adjacent tile. Does not press A or step."""
        before = self._status()
        x, y = self._position(before)
        direction = adjacent_direction(x, y, tx, ty)
        if direction is None:
            return False
        if self._facing_direction() != direction:
            self._turn_toward(direction)
            self._wait_move_settle()
        after = self._status()
        ax, ay = self._position(after)
        return (
            (ax, ay) == (x, y)
            and after.get("map_id") == before.get("map_id")
            and self._facing_direction() == direction
        )

    def _collision_constraints(
        self, status: dict[str, Any]
    ) -> tuple[set[str], dict[tuple[int, int, str], tuple[int, int]], tuple[int, int] | None]:
        """Turn live collision tiles, ledge hops, and tile-pair edges into A* walls."""
        collision = status.get("collision")
        if not isinstance(collision, dict):
            return set(), {}, None
        width, height = collision.get("width"), collision.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            return set(), {}, None
        impassable = {
            (int(tile[0]), int(tile[1]))
            for tile in (collision.get("impassable") or [])
            if isinstance(tile, (list, tuple)) and len(tile) >= 2
        }
        hops: dict[tuple[int, int, str], tuple[int, int]] = {}
        for hop in collision.get("hops") or []:
            if not isinstance(hop, dict):
                continue
            direction = hop.get("dir")
            hx, hy, land_x, land_y = hop.get("x"), hop.get("y"), hop.get("land_x"), hop.get("land_y")
            if (
                direction not in _DELTA
                or not isinstance(hx, int)
                or not isinstance(hy, int)
                or not isinstance(land_x, int)
                or not isinstance(land_y, int)
            ):
                continue
            hops[(hx, hy, direction)] = (land_x, land_y)
        walls: set[str] = set()
        for y in range(height):
            for x in range(width):
                if (x, y) in impassable:
                    continue
                for direction, (dx, dy) in _DELTA.items():
                    if (x, y, direction) in hops:
                        continue
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < width and 0 <= ny < height) or (nx, ny) in impassable:
                        walls.add(f"{x},{y},{direction}")
        for edge in collision.get("pair_edges") or []:
            if not isinstance(edge, dict):
                continue
            direction = edge.get("dir")
            ex, ey = edge.get("x"), edge.get("y")
            if (
                direction not in _DELTA
                or not isinstance(ex, int)
                or not isinstance(ey, int)
                or (ex, ey, direction) in hops
            ):
                continue
            walls.add(f"{ex},{ey},{direction}")
        return walls, hops, (width, height)

    def _warp_tiles(self, status: dict[str, Any]) -> frozenset[tuple[int, int]]:
        return frozenset(
            (e["x"], e["y"]) for e in (status.get("exits") or [])
            if isinstance(e.get("x"), int) and isinstance(e.get("y"), int)
        )

    def _pathing_walls(
        self, status: dict[str, Any], map_id: Any
    ) -> tuple[set[str], dict[tuple[int, int, str], tuple[int, int]], tuple[int, int] | None]:
        """Learned walls plus live collision, matching goto's planner inputs."""
        self._sync_object_blockers(status)
        learned = self._walls.get(map_id, set()) if isinstance(map_id, int) else set()
        terrain_walls, hops, bounds = self._collision_constraints(status)
        object_walls = self._object_blocker_edges(status, map_id, hops)
        return set(learned) | terrain_walls | object_walls, hops, bounds

    def _nav_result(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        """Multi-map labels when ROM geography is present. Cached per pose/walls."""
        geography = status.get("geography")
        map_id = status.get("map_id")
        if (
            not isinstance(geography, dict)
            or not isinstance(map_id, int)
            or not isinstance(x, int)
            or not isinstance(y, int)
        ):
            return None
        walls, hops, bounds = self._pathing_walls(status, map_id)
        if bounds is None:
            return None
        terrain, _hops, _bounds = self._collision_constraints(status)
        learned = self._walls.get(map_id, set())
        static_walls = set(learned) | terrain
        occupied = self._occupied_object_tiles(status) or set()
        # Live sprites occupy tiles even before a failed step records a blocker.
        for ox, oy in occupied:
            for direction, (dx, dy) in _DELTA.items():
                walls.add(f"{ox - dx},{oy - dy},{direction}")
                walls.add(f"{ox},{oy},{direction}")
        key = (
            map_id,
            x,
            y,
            frozenset(walls),
            frozenset(hops.items()),
            bounds,
            frozenset(occupied),
            frozenset(learned),
            len(geography.get("maps") or {}),
        )
        if self._nav_cache_key == key and self._nav_cache is not None:
            return self._nav_cache
        crossings = None
        collision = status.get("collision")
        raw_crossings = collision.get("crossings") if isinstance(collision, dict) else None
        if isinstance(raw_crossings, dict):
            crossings = {
                direction: [
                    (int(tile[0]), int(tile[1]))
                    for tile in (tiles or [])
                    if isinstance(tile, (list, tuple)) and len(tile) >= 2
                ]
                for direction, tiles in raw_crossings.items()
            }
        blocked = {tile for tile in occupied if tile not in {(x, y)}}
        result = query_reachability(
            geography,
            map_id=map_id,
            x=x,
            y=y,
            live_walls=walls,
            live_hops=hops,
            live_bounds=bounds,
            live_exits=list(status.get("exits") or []),
            live_connections=dict(status.get("connections") or {}),
            live_crossings=crossings,
            static_walls=static_walls if static_walls != walls else None,
            blocked_tiles=blocked if static_walls != walls else None,
            learned_walls=learned,
        )
        self._nav_cache_key = key
        self._nav_cache = result
        return result

    def _reachability_event(
        self, status: dict[str, Any], x: Any, y: Any, nav: dict[str, Any]
    ) -> dict[str, Any]:
        exits = []
        for tile, decision in (nav.get("exits") or {}).items():
            exits.append(
                {
                    "x": tile[0],
                    "y": tile[1],
                    "kind": decision.get("kind"),
                    "chain": decision.get("chain") or "",
                    "reason": decision.get("reason"),
                }
            )
        connections = []
        for direction, decision in (nav.get("connections") or {}).items():
            connections.append(
                {
                    "dir": direction,
                    "kind": decision.get("kind"),
                    "chain": decision.get("chain") or "",
                    "reason": decision.get("reason"),
                }
            )
        return {
            "map_id": status.get("map_id"),
            "x": x,
            "y": y,
            "exits": exits,
            "connections": connections,
        }

    def _goto_via_door(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> dict[str, Any] | None:
        nav = self._nav_result(status, x, y)
        if nav is None:
            return None
        return door_for_tile(nav, tx, ty)

    def _format_exits(
        self, status: dict[str, Any], x: Any, y: Any, exits: list[dict[str, Any]]
    ) -> list[str]:
        """Keep listed exit order; append whether goto can reach each tile from here."""
        reachable: set[tuple[int, int]] | None = None
        unbounded_reach: dict[tuple[int, int], bool] | None = None
        nav = self._nav_result(status, x, y)
        if nav is None and isinstance(x, int) and isinstance(y, int):
            walls, hops, bounds = self._pathing_walls(status, status.get("map_id"))
            warps = self._warp_tiles(status)
            points = [
                (e["x"], e["y"])
                for e in exits
                if isinstance(e.get("x"), int) and isinstance(e.get("y"), int)
            ]
            if bounds is not None:
                # Shared map bounds: one flood fill covers every exit.
                reachable = reachable_tiles(
                    (x, y), walls, avoid=warps, hops=hops, bounds=bounds,
                    extra_points=points,
                )
            else:
                # Without collision, goto pads a box around start and that one
                # target. A union box over every exit would admit detours goto
                # still rejects, so each displayed exit uses goto's own box.
                unbounded_reach = {}
                for exit_tile in exits[:10]:
                    ex, ey = exit_tile.get("x"), exit_tile.get("y")
                    if isinstance(ex, int) and isinstance(ey, int):
                        unbounded_reach[(ex, ey)] = (ex, ey) in reachable_tiles(
                            (x, y), walls, avoid=warps, hops=hops, bounds=None,
                            extra_points=((ex, ey),),
                        )
        parts: list[str] = []
        suppress_untaken = self._objective_targets_current_map(status)
        map_id = status.get("map_id")
        geography = status.get("geography")
        entry = self._outside_entry(map_id)
        for exit_tile in exits[:10]:
            dest = exit_tile["to"]
            ex, ey = exit_tile.get("x"), exit_tile.get("y")
            described = None
            learned = (
                self._warps.get(f"{map_id},{ex},{ey}")
                if isinstance(map_id, int) and isinstance(ex, int) and isinstance(ey, int)
                else None
            )
            # Used warps keep the recorded landing. Unused LAST_MAP exits take
            # the ROM destination so a back door is not just "outside".
            if (
                dest == "outside"
                and not learned
                and isinstance(geography, dict)
                and isinstance(map_id, int)
                and isinstance(ex, int)
                and isinstance(ey, int)
            ):
                described = describe_outside_warp(
                    geography, map_id=map_id, x=ex, y=ey, entry=entry
                )
                dest = format_outside_warp(described)
            item = f"({exit_tile['x']},{exit_tile['y']}) -> {dest}"
            if isinstance(ex, int) and isinstance(ey, int):
                if nav is not None and (ex, ey) in (nav.get("exits") or {}):
                    item += format_label(nav["exits"][(ex, ey)])
                elif reachable is not None:
                    item += " reachable" if (ex, ey) in reachable else " not reachable from here"
                elif unbounded_reach is not None:
                    item += (
                        " reachable" if unbounded_reach.get((ex, ey)) else " not reachable from here"
                    )
                item += self._failed_goto_tag(status, x, y, ex, ey)
                item += self._warp_memory_tag(
                    map_id, ex, ey, suppress_untaken=suppress_untaken
                )
                from_there = (described or {}).get("from_there") if described else ""
                if from_there:
                    item += f"; from there: {from_there}"
            parts.append(item)
        return parts

    def _outside_entry(self, map_id: Any) -> tuple[int, int, int] | None:
        if not isinstance(map_id, int):
            return None
        for item in reversed(self._map_transitions):
            if item.get("to_map") != map_id:
                continue
            from_map, from_x, from_y = item.get("from_map"), item.get("from_x"), item.get("from_y")
            if isinstance(from_map, int) and isinstance(from_x, int) and isinstance(from_y, int):
                return from_map, from_x, from_y
            return None
        return None

    def _connection_edge_tiles(
        self,
        status: dict[str, Any],
        direction: str,
        bounds: tuple[int, int],
        learned: set[str] | None = None,
    ) -> list[tuple[int, int]]:
        """Walkable edge tiles whose outward step can enter the neighboring map."""
        width, height = bounds
        collision = status.get("collision")
        impassable: set[tuple[int, int]] = set()
        crossings: dict[str, Any] | None = None
        if isinstance(collision, dict):
            impassable = {
                (int(tile[0]), int(tile[1]))
                for tile in (collision.get("impassable") or [])
                if isinstance(tile, (list, tuple)) and len(tile) >= 2
            }
            raw_crossings = collision.get("crossings")
            if isinstance(raw_crossings, dict):
                crossings = raw_crossings
        if direction == "north":
            coords = [(x, 0) for x in range(width)]
        elif direction == "south":
            coords = [(x, height - 1) for x in range(width)]
        elif direction == "west":
            coords = [(0, y) for y in range(height)]
        elif direction == "east":
            coords = [(width - 1, y) for y in range(height)]
        else:
            return []
        tiles = [tile for tile in coords if tile not in impassable]
        if crossings is not None and direction in crossings:
            allowed = {
                (int(tile[0]), int(tile[1]))
                for tile in (crossings.get(direction) or [])
                if isinstance(tile, (list, tuple)) and len(tile) >= 2
            }
            tiles = [tile for tile in tiles if tile in allowed]
        outward = _CONNECTION_OUT.get(direction)
        if learned and outward:
            tiles = [
                tile for tile in tiles if f"{tile[0]},{tile[1]},{outward}" not in learned
            ]
        return tiles

    def _format_connections(
        self, status: dict[str, Any], x: Any, y: Any, conns: dict[str, str]
    ) -> list[str]:
        """Keep listed connection order; tag whether any walkable edge tile is reachable."""
        reachable: set[tuple[int, int]] | None = None
        edge_tiles: dict[str, list[tuple[int, int]]] = {}
        nav = self._nav_result(status, x, y)
        if nav is None and isinstance(x, int) and isinstance(y, int):
            walls, hops, bounds = self._pathing_walls(status, status.get("map_id"))
            if bounds is not None:
                warps = self._warp_tiles(status)
                map_id = status.get("map_id")
                learned = self._walls.get(map_id, set()) if isinstance(map_id, int) else set()
                for direction in conns:
                    edge_tiles[direction] = self._connection_edge_tiles(
                        status, direction, bounds, learned
                    )
                points = [tile for tiles in edge_tiles.values() for tile in tiles]
                reachable = reachable_tiles(
                    (x, y), walls, avoid=warps, hops=hops, bounds=bounds,
                    extra_points=points,
                )
        parts: list[str] = []
        for direction, name in conns.items():
            item = f"{direction} -> {name}"
            if nav is not None and direction in (nav.get("connections") or {}):
                item += format_label(nav["connections"][direction], connection=True)
            elif reachable is not None:
                tiles = edge_tiles.get(direction) or []
                item += (
                    " (reachable)"
                    if any(tile in reachable for tile in tiles)
                    else " (not reachable from here)"
                )
            parts.append(item)
        return parts

    def _is_exit_near(self, status: dict[str, Any], tx: int, ty: int) -> bool:
        for e in status.get("exits") or []:
            ex, ey = e.get("x"), e.get("y")
            if isinstance(ex, int) and isinstance(ey, int) and abs(ex - tx) + abs(ey - ty) <= 1:
                return True
        return False

    def _text_box_holds_control(self, pokemon: dict[str, Any] | None = None) -> bool:
        """True when Gen 1 wFontLoaded / hWY show a text box or menu.

        Same labels press() already uses before learning a wall. Missing labels
        are not treated as a text box, so Fire Red move/goto can still record.
        """
        pokemon = self._pokemon_labels(pokemon)
        font_loaded = pokemon.get("font_loaded")
        window_y = pokemon.get("window_y")
        if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
            return True
        return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y

    def _script_holds_movement(self, pokemon: dict[str, Any] | None = None) -> bool:
        """True when a script, trainer sight, or joypad lock owns movement.

        pret CheckFightingMapTrainers writes PAD_CTRL_PAD to wJoyIgnore, then
        DisplayEnemyTrainerTextAndStartBattle clears it before DisplayTextID
        and before wIsInBattle. wStatusFlags7 BIT_TRAINER_BATTLE stays set for
        that whole engage. wStatusFlags5 script bits match the in-game save gate.
        """
        pokemon = self._pokemon_labels(pokemon)
        if self._input_locked(pokemon):
            return True
        flags5 = pokemon.get("status_flags5")
        if isinstance(flags5, int) and flags5 & (
            BIT_SCRIPTED_NPC_MOVEMENT | BIT_DISABLE_JOYPAD | BIT_SCRIPTED_MOVEMENT_STATE
        ):
            return True
        flags7 = pokemon.get("status_flags7")
        return bool(isinstance(flags7, int) and flags7 & BIT_TRAINER_BATTLE)

    def _record_wall(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        direction: str,
        before_status: dict[str, Any] | None = None,
    ) -> None:
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        # Battle menus also ignore overworld movement. This can happen when a wild
        # encounter interrupts goto mid-path; recording those failed directions
        # poisons A* with fake walls around grass tiles.
        if self._status().get("battle"):
            return
        # A failed move while a text box, trainer-sight script, or input lock
        # holds control says nothing about walls.
        if self._script_holds_movement() or self._text_box_holds_control():
            return
        after = self._status()
        dest = self._move_destination(after, x, y, direction)
        occupant = self._object_on_tile(after, dest)
        if occupant is not None and dest is not None:
            self._record_object_blocker(map_id, dest[0], dest[1], occupant)
            return
        # The sprite may have blocked the input, then left during the settle wait.
        if before_status is not None and dest is not None:
            if self._object_on_tile(before_status, dest) is not None:
                return
        walls = self._walls.setdefault(map_id, set())
        if len(walls) < MAX_WALLS_PER_MAP:
            walls.add(f"{x},{y},{direction}")
        self._purge_boxed_tiles(walls, x, y)
        self._durable_memory_dirty = True

    def _forget_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> None:
        """Drop a learned edge after a later step from that tile succeeds."""
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        walls = self._walls.get(map_id)
        key = f"{x},{y},{direction}"
        if walls and key in walls:
            walls.discard(key)
            self._durable_memory_dirty = True
        dest = self._move_destination(self._status(), x, y, direction)
        if dest is not None:
            self._forget_object_blocker(map_id, dest[0], dest[1])

    def _learned_block_count(self, map_id: Any) -> int:
        if not isinstance(map_id, int):
            return 0
        return len(self._walls.get(map_id, ())) + len(self._object_blockers.get(map_id, ()))

    @staticmethod
    def _step_destination(x: int, y: int, direction: str) -> tuple[int, int] | None:
        delta = _DELTA.get(direction)
        if delta is None:
            return None
        return x + delta[0], y + delta[1]

    @staticmethod
    def _destination_from_hops(
        hops: dict[tuple[int, int, str], tuple[int, int]],
        x: int,
        y: int,
        direction: str,
    ) -> tuple[int, int] | None:
        """Tile a directional step would enter, including a ledge-hop landing."""
        land = hops.get((x, y, direction))
        if land is not None:
            return land
        return GymAgent._step_destination(x, y, direction)

    def _move_destination(
        self, status: dict[str, Any], x: int, y: int, direction: str
    ) -> tuple[int, int] | None:
        """Tile a directional step would enter, including a ledge-hop landing."""
        _walls, hops, _bounds = self._collision_constraints(status)
        return self._destination_from_hops(hops, x, y, direction)

    def _live_objects(self, status: dict[str, Any]) -> list[dict[str, Any]] | None:
        raw = status.get("objects")
        if not isinstance(raw, list):
            return None
        objects: list[dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            ox, oy = item.get("x"), item.get("y")
            if isinstance(ox, int) and isinstance(oy, int):
                objects.append(item)
        return objects

    def _occupied_object_tiles(
        self, status: dict[str, Any]
    ) -> set[tuple[int, int]] | None:
        objects = self._live_objects(status)
        if objects is None:
            return None
        return {(int(obj["x"]), int(obj["y"])) for obj in objects}

    def _object_on_tile(
        self, status: dict[str, Any], tile: tuple[int, int] | None
    ) -> dict[str, Any] | None:
        if tile is None:
            return None
        objects = self._live_objects(status)
        if not objects:
            return None
        for obj in objects:
            if (int(obj["x"]), int(obj["y"])) == tile:
                return obj
        return None

    def _record_object_blocker(
        self, map_id: int, x: int, y: int, occupant: dict[str, Any]
    ) -> None:
        blockers = self._object_blockers.setdefault(map_id, [])
        slot = occupant.get("slot")
        for entry in blockers:
            if entry.get("x") == x and entry.get("y") == y:
                if isinstance(slot, int) and entry.get("slot") != slot:
                    entry["slot"] = slot
                    self._durable_memory_dirty = True
                return
            if isinstance(slot, int) and entry.get("slot") == slot:
                entry["x"] = x
                entry["y"] = y
                self._durable_memory_dirty = True
                return
        if len(blockers) >= MAX_WALLS_PER_MAP:
            return
        record: dict[str, Any] = {"x": x, "y": y}
        if isinstance(slot, int):
            record["slot"] = slot
        blockers.append(record)
        self._durable_memory_dirty = True

    def _forget_object_blocker(self, map_id: int, x: int, y: int) -> None:
        blockers = self._object_blockers.get(map_id)
        if not blockers:
            return
        kept = [entry for entry in blockers if not (entry.get("x") == x and entry.get("y") == y)]
        if len(kept) != len(blockers):
            if kept:
                self._object_blockers[map_id] = kept
            else:
                self._object_blockers.pop(map_id, None)
            self._durable_memory_dirty = True

    def _sync_object_blockers(self, status: dict[str, Any]) -> None:
        """Revalidate object blockers against live sprites and migrate stale walls."""
        objects = self._live_objects(status)
        if objects is None:
            return
        map_id = status.get("map_id")
        if not isinstance(map_id, int):
            return
        self._migrate_object_walls(status, map_id, objects)
        self._revalidate_object_blockers(map_id, objects)

    def _migrate_object_walls(
        self, status: dict[str, Any], map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        walls = self._walls.get(map_id)
        if not walls:
            return
        occupied = {
            (int(obj["x"]), int(obj["y"])): obj
            for obj in objects
        }
        _terrain, hops, _bounds = self._collision_constraints(status)
        changed = False
        for entry in list(walls):
            try:
                ex, ey, direction = entry.split(",")
                dest = self._destination_from_hops(hops, int(ex), int(ey), direction)
            except ValueError:
                continue
            occupant = occupied.get(dest) if dest is not None else None
            if occupant is None or dest is None:
                continue
            walls.discard(entry)
            self._record_object_blocker(map_id, dest[0], dest[1], occupant)
            changed = True
        if changed:
            if not walls:
                self._walls.pop(map_id, None)
            self._durable_memory_dirty = True

    def _revalidate_object_blockers(
        self, map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        blockers = self._object_blockers.get(map_id)
        if not blockers:
            return
        by_slot = {
            obj["slot"]: obj
            for obj in objects
            if isinstance(obj.get("slot"), int)
        }
        by_tile = {(int(obj["x"]), int(obj["y"])): obj for obj in objects}
        kept: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()
        changed = False
        for entry in blockers:
            slot = entry.get("slot")
            live = by_slot.get(slot) if isinstance(slot, int) else None
            if live is None:
                live = by_tile.get((entry.get("x"), entry.get("y")))
            if live is None:
                changed = True
                continue
            tile = (int(live["x"]), int(live["y"]))
            if tile in seen:
                changed = True
                continue
            seen.add(tile)
            updated: dict[str, Any] = {"x": tile[0], "y": tile[1]}
            live_slot = live.get("slot")
            if isinstance(live_slot, int):
                updated["slot"] = live_slot
            elif isinstance(slot, int):
                updated["slot"] = slot
            if updated != entry:
                changed = True
            kept.append(updated)
        if not changed and kept == blockers:
            return
        if kept:
            self._object_blockers[map_id] = kept
        else:
            self._object_blockers.pop(map_id, None)
        self._durable_memory_dirty = True

    def _object_blocker_edges(
        self,
        status: dict[str, Any],
        map_id: Any,
        hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    ) -> set[str]:
        if not isinstance(map_id, int):
            return set()
        objects = self._live_objects(status)
        blockers = self._object_blockers.get(map_id) or []
        tiles: set[tuple[int, int]] = set()
        if objects is None:
            tiles = {
                (int(entry["x"]), int(entry["y"]))
                for entry in blockers
                if isinstance(entry.get("x"), int) and isinstance(entry.get("y"), int)
            }
        else:
            occupied = {(int(obj["x"]), int(obj["y"])) for obj in objects}
            for entry in blockers:
                ex, ey = entry.get("x"), entry.get("y")
                if isinstance(ex, int) and isinstance(ey, int) and (ex, ey) in occupied:
                    tiles.add((ex, ey))
        walls: set[str] = set()
        for ox, oy in tiles:
            for direction, (dx, dy) in _DELTA.items():
                walls.add(f"{ox - dx},{oy - dy},{direction}")
                walls.add(f"{ox},{oy},{direction}")
        for (hx, hy, direction), land in (hops or {}).items():
            if land in tiles:
                walls.add(f"{hx},{hy},{direction}")
        return walls

    def _blocked_by_object(
        self, status: dict[str, Any], ax: Any, ay: Any, tx: int, ty: int
    ) -> dict[str, int] | None:
        objects = self._live_objects(status)
        if not objects or not isinstance(ax, int) or not isinstance(ay, int):
            return None
        candidates: list[tuple[int, int, int]] = []
        for obj in objects:
            ox, oy = int(obj["x"]), int(obj["y"])
            dist = abs(ox - ax) + abs(oy - ay)
            if (ox, oy) in {(ax, ay), (tx, ty)} or dist <= 1:
                candidates.append((dist, oy, ox))
        if not candidates:
            return None
        _, oy, ox = min(candidates)
        return {"x": ox, "y": oy}

    @staticmethod
    def _encode_object_blockers(
        blockers: dict[int, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        encoded: dict[str, list[dict[str, Any]]] = {}
        for map_id, entries in blockers.items():
            rows: list[dict[str, Any]] = []
            for entry in entries:
                x, y = entry.get("x"), entry.get("y")
                if not (isinstance(x, int) and isinstance(y, int)):
                    continue
                row: dict[str, Any] = {"x": x, "y": y}
                slot = entry.get("slot")
                if isinstance(slot, int):
                    row["slot"] = slot
                rows.append(row)
            if rows:
                encoded[str(map_id)] = rows
        return encoded

    @staticmethod
    def _parse_object_blockers(raw: Any) -> dict[int, list[dict[str, Any]]]:
        if not isinstance(raw, dict):
            return {}
        parsed: dict[int, list[dict[str, Any]]] = {}
        for key, entries in raw.items():
            try:
                map_id = int(key)
            except (TypeError, ValueError):
                continue
            if not isinstance(entries, list):
                continue
            rows: list[dict[str, Any]] = []
            seen: set[tuple[int, int]] = set()
            for item in entries:
                if not isinstance(item, dict):
                    continue
                x, y = item.get("x"), item.get("y")
                if not (isinstance(x, int) and isinstance(y, int)):
                    continue
                if (x, y) in seen:
                    continue
                seen.add((x, y))
                row: dict[str, Any] = {"x": x, "y": y}
                slot = item.get("slot")
                if isinstance(slot, int):
                    row["slot"] = slot
                rows.append(row)
            if rows:
                parsed[map_id] = rows
        return parsed

    @staticmethod
    def _purge_boxed_tiles(walls: set[str], x: int, y: int) -> None:
        """All four directions 'blocked' from one tile means the inputs were
        being ignored, not that walls exist — drop the bogus entries."""
        directions = ("UP", "DOWN", "LEFT", "RIGHT")
        if all(f"{x},{y},{d}" in walls for d in directions):
            for d in directions:
                walls.discard(f"{x},{y},{d}")

    def _facing_direction(self) -> str | None:
        facing = (self.state().get("pokemon") or {}).get("facing")
        return {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}.get(facing) if isinstance(facing, int) else None

    def _overworld_movement_attempt(self) -> bool:
        """True only when a directional press is an overworld step, not a menu move."""
        state = self.state()
        pokemon = state.get("pokemon") or {}
        if (state.get("status") or {}).get("battle") or self._script_holds_movement(pokemon):
            return False
        font_loaded = pokemon.get("font_loaded")
        window_y = pokemon.get("window_y")
        if not isinstance(font_loaded, int) or not isinstance(window_y, int):
            return False
        return not self._text_box_holds_control(pokemon)

    def _tool_press(self, buttons: list[str]) -> dict[str, Any]:
        start_map = self._status().get("map_id")
        for button in buttons[:6]:
            before_snap = None
            try:
                before_snap = self._perception_snapshot()
            except Exception:
                before_snap = None
            try:
                status_before = self._snapshot_status()
                before_map = status_before.get("map_id")
                before_xy = self._position(status_before)
                facing_before = self._facing_direction()
                learn_wall = button in _DELTA and self._overworld_movement_attempt()
                talking = button == "A" and self._overworld_movement_attempt()
                self.press(button)
                self.sequence([{"type": "wait", "frames": 30}])
                after_status = self._status()
                after_map = after_status.get("map_id")
                x, y = before_xy
                if (talking and before_map == after_map and facing_before in _DELTA
                        and x is not None and y is not None and self._text_box_holds_control()):
                    # Identify moving NPCs by slot and signs by their tile.
                    dx, dy = _DELTA[facing_before]
                    target = next((
                        obj["slot"] for obj in status_before.get("objects") or []
                        if "slot" in obj and (obj.get("x"), obj.get("y")) == (x + dx, y + dy)
                    ), (x + dx, y + dy))
                    self._meta.guidance.interaction((before_map, target))
                direction = button if button in _DELTA else None
                if after_map != before_map:
                    if learn_wall:
                        self._forget_wall(before_map, before_xy[0], before_xy[1], button)
                    self._record_taken_warp(status_before, before_xy, direction)
                    continue
                self._record_taken_warp(status_before, before_xy, direction)
                if self._status().get("map_id") != before_map:
                    if learn_wall:
                        self._forget_wall(before_map, before_xy[0], before_xy[1], button)
                    continue
                if not learn_wall:
                    continue
                after_xy = self._position(after_status)
                if after_xy != before_xy:
                    self._forget_wall(before_map, before_xy[0], before_xy[1], button)
                    continue
                # A first press that only turns the player is not a wall. Record the
                # edge only when the player was already facing that direction.
                if facing_before == button:
                    self._record_wall(
                        before_map,
                        before_xy[0],
                        before_xy[1],
                        button,
                        before_status=status_before,
                    )
            finally:
                self._record_tile_visit()
                if before_snap is not None:
                    try:
                        self._update_interaction(
                            "press",
                            {"buttons": [button]},
                            before_snap,
                            self._perception_snapshot(),
                        )
                    except Exception:
                        pass
        after = self._status()
        self._record_tile_visit(after)
        x, y = self._position(after)
        return {
            "pressed": buttons[:6],
            "position": {"x": x, "y": y, "map": after.get("map_id"), "map_name": after.get("map_name")},
            "entered_new_map": after.get("map_id") != start_map,
            "in_battle": bool(after.get("battle")),
        }

    def _menu_cursor(self) -> int | None:
        return (self.state().get("pokemon") or {}).get("menu_state")

    def _party_count(self) -> int:
        """Raw wPartyCount byte (not the level-gated 'real' count).

        This is the signal that increments the *instant* a Pokemon is added to
        the party, which is exactly what take_starter uses to stop pressing A.
        """
        value = (self.state().get("pokemon") or {}).get("party_count")
        return value if isinstance(value, int) else 0

    def _tool_take_starter(self) -> dict[str, Any]:
        """Pick up the pokeball the player is FACING in Oak's lab (advance with A only).

        Pokemon Red's starter pickup is a plain "Do you want it?" YES/NO whose cursor
        defaults to YES — so pressing A confirms it; there is NO nickname prompt (that's
        Yellow). The previous macro pressed UP/DOWN to "pin YES" and "decline a nickname",
        which on RED instead fought the immediately-following rival cutscene and left the
        script half-run — sealing the player in the lab. So: just advance dialogue with A
        until the party gains the mon, then a couple of trailing A. The rival cutscene that
        follows is input-locked and handled by the agent's cutscene autoplay; if that
        softlocks, run() recovers via the post-starter checkpoint.
        """
        if self._status().get("battle"):
            return {"error": "in battle — finish the fight before picking up a ball"}
        is_frlg = self._status().get("map_id") == 1027
        attempts = 40 if is_frlg else 16
        wait_frames = 300 if is_frlg else 50
        start_count = self._party_count()

        acquired = False
        for _ in range(attempts):
            if self._party_count() > start_count:
                acquired = True
                break
            self.press("A")  # advance pickup dialogue / confirm the default YES
            self.sequence([{"type": "wait", "frames": wait_frames}])

        if acquired:
            # Advance the "<NAME> received X!" line; do NOT press any direction (that's
            # what corrupted the rival cutscene). Leave the rest to cutscene autoplay.
            for _ in range(2):
                self.press("A")
                self.sequence([{"type": "wait", "frames": wait_frames}])

        status = self._status()
        party = status.get("party") or []
        real = [m for m in party if (m.get("level") or 0) >= 1]
        return {
            "acquired": bool(real),
            "party": [f"{m['nickname']} Lv{m['level']}" for m in real],
            "phantom_slot": len(party) > len(real),
            "in_battle": bool(status.get("battle")),
        }

    def _battle_menu_labels_ready(self, pokemon: dict[str, Any]) -> bool:
        return all(
            self._label_int(pokemon, key) is not None
            for key in ("menu_state", "max_menu_item", "top_menu_x", "top_menu_y")
        )

    def _active_battle_mon(self, status: dict[str, Any] | None) -> dict[str, Any] | None:
        battle = (status or {}).get("battle")
        if not isinstance(battle, dict):
            return None
        mine = battle.get("my")
        return mine if isinstance(mine, dict) else None

    def _active_battle_mon_loaded(self, state: dict[str, Any] | None = None) -> bool:
        status = (state or self.state()).get("status") or {}
        mine = self._active_battle_mon(status)
        if mine is None:
            return False
        return bool(mine.get("species") or mine.get("moves") or mine.get("hp") is not None)

    def _battle_text_box_up(self, pokemon: dict[str, Any]) -> bool:
        font_loaded = self._label_int(pokemon, "font_loaded")
        window_y = self._label_int(pokemon, "window_y")
        if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
            return True
        return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y

    def _battle_input_menu_bytes(self, pokemon: dict[str, Any]) -> bool:
        top_y = self._label_int(pokemon, "top_menu_y")
        top_x = self._label_int(pokemon, "top_menu_x")
        max_item = self._label_int(pokemon, "max_menu_item")
        if self._battle_action_menu_open(pokemon) or self._battle_move_menu_open(pokemon):
            return True
        if top_x == BATTLE_LEARN_MENU_X and top_y in {BATTLE_LEARN_MENU_Y, BATTLE_FORGET_MENU_Y}:
            return True
        if top_y == BATTLE_PARTY_MENU_Y and top_x == BATTLE_PARTY_MENU_X:
            return True
        if top_y == BATTLE_ITEM_MENU_Y and top_x == BATTLE_ITEM_MENU_X:
            return True
        return self._two_option_menu_ready(pokemon)

    def _battle_message_box_up(self, pokemon: dict[str, Any]) -> bool:
        """True when pret PrintText owns the battle dialogue box.

        Live battles keep hWY at 0, so the window stays visible at the next
        menu. wTextBoxID is MESSAGE_BOX during PrintText. Snapshots without
        that label fall back to font/window only when no input menu is up.
        """
        text_state = self._label_int(pokemon, "text_state")
        if isinstance(text_state, int):
            return text_state == TEXT_BOX_MESSAGE
        if self._battle_input_menu_bytes(pokemon):
            return False
        return self._battle_text_box_up(pokemon)

    def _battle_phase(self, state: dict[str, Any] | None = None) -> str:
        """Classify the live Gen 1 battle from RAM/menu bytes.

        Phases: intro, text, action_menu, move_select, party_menu, item_menu,
        resolving, faint_switch, yes_no, learn_move, safari_menu, ended, blackout.
        """
        state = state if state is not None else self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        battle = status.get("battle") if isinstance(status.get("battle"), dict) else None
        in_battle = bool(battle) or bool(self._label_int(pokemon, "in_battle"))
        if not in_battle:
            if self._party_all_fainted(status) or self._battle_wipe_seen:
                return "blackout"
            return "ended"

        top_y = self._label_int(pokemon, "top_menu_y")
        top_x = self._label_int(pokemon, "top_menu_x")
        max_item = self._label_int(pokemon, "max_menu_item")
        mine = self._active_battle_mon(status)
        my_hp = mine.get("hp") if isinstance(mine, dict) else None
        my_loaded = self._active_battle_mon_loaded(state)
        # Safari Zone never loads wBattleMon. The live BALL/BAIT/ROCK/RUN menu
        # must not be classified as intro, or battle_move would confirm BALL.
        if self._safari_battle_menu_open(pokemon) and not self._battle_message_box_up(pokemon):
            return "safari_menu"
        # TWO_OPTION_MENU is input-ready even after a faint ("Use next POKéMON?")
        # and after a catch nickname prompt. Classify it before intro/faint text.
        if self._two_option_menu_ready(pokemon):
            return "yes_no"
        # pret sets wIsInBattle before wBattleMon. Leftover FIGHT bytes from the
        # previous encounter are not a live menu until the active mon is loaded.
        if not my_loaded:
            return "intro"

        if (
            top_x == BATTLE_LEARN_MENU_X
            and top_y in {BATTLE_LEARN_MENU_Y, BATTLE_FORGET_MENU_Y}
            and isinstance(max_item, int)
            and max_item >= 2
        ):
            return "learn_move"
        if self._battle_move_menu_open(pokemon):
            if self._label_int(pokemon, "move_menu_type") == 2:
                return "learn_move"
            return "move_select"
        if self._battle_action_menu_open(pokemon):
            return "action_menu"
        if top_y == BATTLE_PARTY_MENU_Y and top_x == BATTLE_PARTY_MENU_X:
            if (not my_loaded) or my_hp == 0:
                return "faint_switch"
            return "party_menu"
        if top_y == BATTLE_ITEM_MENU_Y and top_x == BATTLE_ITEM_MENU_X:
            return "item_menu"

        if my_hp == 0:
            return "faint_switch" if top_y == BATTLE_PARTY_MENU_Y else "text"
        enemy_hp = battle.get("enemy_hp") if isinstance(battle, dict) else None
        if enemy_hp == 0:
            return "text"
        if self._battle_text_box_up(pokemon):
            return "text"
        if (max_item or 0) == 0 and (top_y or 0) == 0:
            # Live RAM always exposes font/window labels. Cleared menus with
            # those labels idle are mid-animation; missing labels are text.
            if (
                self._label_int(pokemon, "font_loaded") is None
                and self._label_int(pokemon, "window_y") is None
            ):
                return "text"
            return "resolving"
        return "text"

    def _slot_pp(self, battle: dict[str, Any] | None, slot: int) -> int | None:
        entry = self._battle_move_entry(battle or {}, slot)
        if not entry:
            return None
        pp = entry.get("pp")
        return pp if isinstance(pp, int) else None

    def _battle_pp_dropped(self, slot: int, before_pp: int | None) -> bool:
        if not isinstance(before_pp, int):
            return False
        after_pp = self._slot_pp(self._status().get("battle") or {}, slot)
        return isinstance(after_pp, int) and after_pp < before_pp

    def _battle_turn_resolved(
        self,
        *,
        slot: int,
        before_pp: int | None,
        before_enemy: Any,
        before_mine: Any,
        committed: bool,
    ) -> bool:
        """True when the selected move's PP dropped or the turn otherwise finished."""
        if self._battle_pp_dropped(slot, before_pp):
            return True
        state = self.state()
        status = state.get("status") or {}
        phase = self._battle_phase(state)
        if phase in {"ended", "blackout"}:
            return committed
        if not committed:
            return False
        if phase in {"action_menu", "faint_switch", "yes_no", "learn_move"}:
            return True
        battle = status.get("battle") or {}
        enemy_hp = battle.get("enemy_hp")
        my_hp = (battle.get("my") or {}).get("hp")
        if isinstance(before_enemy, int) and isinstance(enemy_hp, int) and enemy_hp != before_enemy:
            return True
        if isinstance(before_mine, int) and isinstance(my_hp, int) and my_hp != before_mine:
            return True
        return False

    def _battle_transition_result(self, slot: int, phase: str) -> dict[str, Any]:
        return {
            "status": "in_transition",
            "phase": phase,
            "used_slot": slot,
            "battle_over": False,
        }

    def _battle_yes_no_result(self, slot: int) -> dict[str, Any]:
        """Factual result when a YES/NO box is waiting. Does not answer it."""
        return {
            "status": "yes_no",
            "phase": "yes_no",
            "used_slot": slot,
            "battle_over": False,
        }

    def _battle_choice_or_transition_result(self, slot: int, phase: str) -> dict[str, Any]:
        if phase == "yes_no":
            return self._battle_yes_no_result(slot)
        return self._battle_transition_result(slot, phase)

    def _battle_move_menu_open(self, pokemon: dict[str, Any]) -> bool:
        cursor = self._label_int(pokemon, "menu_state")
        max_item = self._label_int(pokemon, "max_menu_item")
        return (
            self._label_int(pokemon, "top_menu_y") == BATTLE_MOVE_MENU_Y
            and self._label_int(pokemon, "top_menu_x") == BATTLE_MOVE_MENU_X
            and isinstance(cursor, int)
            and cursor >= 1
            and isinstance(max_item, int)
            and max_item >= 2
        )

    def _battle_action_menu_open(self, pokemon: dict[str, Any]) -> bool:
        return (
            bool(self._label_int(pokemon, "in_battle"))
            and self._label_int(pokemon, "top_menu_y") == BATTLE_ACTION_MENU_Y
            and self._label_int(pokemon, "max_menu_item") == 1
            and not self._safari_battle_menu_open(pokemon)
        )

    def _safari_battle_menu_open(self, pokemon: dict[str, Any]) -> bool:
        return (
            bool(self._label_int(pokemon, "in_battle"))
            and self._label_int(pokemon, "top_menu_y") == BATTLE_ACTION_MENU_Y
            and self._label_int(pokemon, "max_menu_item") == 1
            and self._label_int(pokemon, "top_menu_x")
            in {BATTLE_SAFARI_MENU_LEFT_X, BATTLE_SAFARI_MENU_RIGHT_X}
        )

    def _press_battle(self, button: str, frames: int = BATTLE_MENU_SETTLE_FRAMES) -> None:
        self.press(button)
        self.sequence([{"type": "wait", "frames": frames}])

    def _battle_move_entry(self, battle: dict[str, Any], slot: int) -> dict[str, Any] | None:
        for move in (battle.get("my") or {}).get("moves") or []:
            if move.get("slot") == slot:
                return move
        return None

    def _read_selected_battle_move(self, pokemon: dict[str, Any]) -> tuple[int | None, int | None, str | None]:
        move_id = self._label_int(pokemon, "player_selected_move")
        if not move_id:
            move_id = self._label_int(pokemon, "player_move_num") or None
        index = self._label_int(pokemon, "player_move_list_index")
        slot = index + 1 if isinstance(index, int) and index >= 0 else None
        if move_id == STRUGGLE_MOVE_ID:
            # Struggle is not a FIGHT-list slot; the remembered index is stale.
            slot = None
        name = MOVE_NAMES.get(move_id) if isinstance(move_id, int) and move_id else None
        return move_id, slot, name

    def _fight_committed_struggle(self, pokemon: dict[str, Any], battle: dict[str, Any]) -> bool:
        if self._label_int(pokemon, "player_selected_move") == STRUGGLE_MOVE_ID:
            return True
        moves = (battle.get("my") or {}).get("moves") or []
        return bool(moves) and all(not move.get("pp") for move in moves)

    def _open_gen1_fight_menu(self) -> str:
        """Drive the battle to the FIGHT list from the live phase.

        Returns ``moves`` when the 1-based list is up, ``struggle`` when FIGHT
        already committed Struggle, ``transition`` when a choice/intro phase
        still owns the screen, ``ended`` if the battle flag cleared, or
        ``failed`` if the list never appeared.
        """
        fight_opened = False
        for _ in range(MAX_BATTLE_MENU_POLLS):
            if self.should_stop():
                return "failed"
            state = self.state()
            pokemon = state.get("pokemon") or {}
            battle = (state.get("status") or {}).get("battle") or {}
            phase = self._battle_phase(state)
            loaded = self._active_battle_mon_loaded(state)
            if phase in {"ended", "blackout"}:
                return "ended"
            if loaded and (phase == "move_select" or self._battle_move_menu_open(pokemon)):
                return "moves"
            if fight_opened:
                # FIGHT was confirmed. Struggle never opens the list; waiting
                # is the only safe action until the turn resolves.
                if self._fight_committed_struggle(pokemon, battle):
                    return "struggle"
                self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if loaded and (phase == "action_menu" or self._battle_action_menu_open(pokemon)):
                if self._label_int(pokemon, "top_menu_x") == BATTLE_ACTION_MENU_RIGHT_X:
                    self._press_battle("LEFT")
                    continue
                cursor = self._label_int(pokemon, "menu_state")
                if cursor == 1:
                    self._press_battle("UP")
                    continue
                if cursor == 0:
                    self._press_battle("A")
                    fight_opened = True
                    continue
                self._press_battle("UP")
                continue
            if phase in BATTLE_CHOICE_PHASES:
                return "transition"
            if phase in BATTLE_BACK_OUT_PHASES:
                # Living-mon PKMN/ITEM menus can be closed; faint-switch cannot.
                self._press_battle("B")
                continue
            if phase in {"intro", "text", "resolving"}:
                # A advances intro/faint/level-up text. After FIGHT is confirmed
                # the fight_opened branch waits instead, so A cannot re-select.
                self._press_battle("A")
                continue
            self._press_battle("A")
        state = self.state()
        pokemon = state.get("pokemon") or {}
        battle = (state.get("status") or {}).get("battle") or {}
        phase = self._battle_phase(state)
        if self._active_battle_mon_loaded(state) and (
            phase == "move_select" or self._battle_move_menu_open(pokemon)
        ):
            return "moves"
        if fight_opened and self._fight_committed_struggle(pokemon, battle):
            return "struggle"
        if phase in {"ended", "blackout"}:
            return "ended"
        if phase in BATTLE_TRANSITIONAL_PHASES or not self._active_battle_mon_loaded(state):
            return "transition"
        return "failed"

    def _move_fight_cursor(self, slot: int) -> bool:
        for _ in range(MAX_BATTLE_MOVE_CURSOR_STEPS):
            pokemon = self.state().get("pokemon") or {}
            if not self._battle_move_menu_open(pokemon):
                return False
            cursor = self._label_int(pokemon, "menu_state")
            if cursor == slot:
                return True
            if not isinstance(cursor, int):
                return False
            self._press_battle("DOWN" if cursor < slot else "UP", frames=15)
        pokemon = self.state().get("pokemon") or {}
        return (
            self._battle_move_menu_open(pokemon)
            and self._label_int(pokemon, "menu_state") == slot
        )

    def _tool_battle_move_legacy(self, slot: int) -> dict[str, Any]:
        """Fire Red / unlabeled fallback: previous open-loop FIGHT presses."""
        status = self._status()
        battle = status.get("battle") or {}
        before_enemy = battle.get("enemy_hp")
        before_mine = (battle.get("my") or {}).get("hp")
        self._battle_wipe_seen = False
        self._run_confirmed = False
        self._last_enemy_hp = before_enemy if isinstance(before_enemy, int) else None
        self._note_battle_wipe(status)
        for button in ("B", "UP", "LEFT"):
            self.press(button)
            self.sequence([{"type": "wait", "frames": 20}])
        self.press("A")
        self.sequence([{"type": "wait", "frames": 30}])
        cursor = self._menu_cursor()
        target = slot - 1
        if isinstance(cursor, int) and 0 <= cursor <= 3:
            delta = target - cursor
            button = "DOWN" if delta > 0 else "UP"
            for _ in range(abs(delta)):
                self.press(button)
                self.sequence([{"type": "wait", "frames": 15}])
        self.press("A")
        self.sequence([{"type": "wait", "frames": 300}])
        self.press("A")
        self.sequence([{"type": "wait", "frames": 120}])
        after = self._status()
        self._note_battle_wipe(after)
        if after.get("battle"):
            enemy_hp = (after.get("battle") or {}).get("enemy_hp")
            if isinstance(enemy_hp, int):
                self._last_enemy_hp = enemy_hp
        if not after.get("battle"):
            for _ in range(3):
                self.press("A")
                self.sequence([{"type": "wait", "frames": 60}])
            after = self._status()
            self._note_battle_wipe(after)
        after_battle = after.get("battle") or {}
        result = {
            "used_slot": slot,
            "battle_over": not after.get("battle"),
            "enemy_hp": after_battle.get("enemy_hp"),
            "enemy_hp_before": before_enemy,
            "my_hp": (after_battle.get("my") or {}).get("hp"),
            "my_hp_before": before_mine,
        }
        if result["battle_over"]:
            result["outcome"] = self._battle_end_outcome(
                status, after, via_run=False, last_enemy_hp=self._last_enemy_hp
            )
            result["hint"] = "battle ended — press A a few times to clear messages, then continue"
        return result

    def _live_battle_move(self, slot: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
        battle = self._status().get("battle") or {}
        return battle, self._battle_move_entry(battle, slot)

    def _reject_open_fight_list(self, slot: int, error: str, wanted: dict[str, Any] | None) -> dict[str, Any]:
        self._press_battle("B")
        pokemon = self.state().get("pokemon") or {}
        move_id, selected_slot, selected_name = self._read_selected_battle_move(pokemon)
        result = {
            "error": error,
            "used_slot": slot,
            "selected_slot": selected_slot,
            "selected_move": selected_name or (wanted or {}).get("name"),
            "selected_move_id": move_id,
        }
        return result

    def _note_live_enemy_hp(self, status: dict[str, Any] | None) -> None:
        battle = (status or {}).get("battle") or {}
        enemy_hp = battle.get("enemy_hp")
        if isinstance(enemy_hp, int):
            self._last_enemy_hp = enemy_hp

    def _flush_battle_turn(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Wait out the committed turn from live phase, without a second FIGHT."""
        after_state = self.state()
        left_stale_menu = False
        for _ in range(MAX_BATTLE_RESOLVE_POLLS):
            if self.should_stop():
                break
            after_state = self.state()
            after = after_state.get("status") or {}
            pokemon = after_state.get("pokemon") or {}
            self._note_battle_wipe(after)
            self._note_live_enemy_hp(after)
            phase = self._battle_phase(after_state)
            dialogue = self._battle_message_box_up(pokemon)
            party_wiped = self._party_all_fainted(after)
            leftover_fight = phase in {"action_menu", "move_select"}
            choice_prompt = phase in BATTLE_CHOICE_PHASES or phase in BATTLE_BACK_OUT_PHASES
            if dialogue or party_wiped or not leftover_fight:
                left_stale_menu = True
            if phase == "ended" or (phase == "blackout" and not after.get("battle")):
                break
            # Shared FIGHT/action bytes linger after confirm. PrintText then
            # sets wTextBoxID to MESSAGE_BOX while those bytes are still stale.
            if leftover_fight and dialogue:
                self.press("A")
                self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if leftover_fight and not left_stale_menu:
                # Struggle / slot-confirm pause: wait; do not treat as the next menu.
                self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            if left_stale_menu and leftover_fight and not dialogue:
                # Next live action menu. The battle window stays visible here.
                break
            if choice_prompt:
                # Faint/switch, learn-move, YES/NO, PKMN/ITEM stay for the model.
                # The forget list keeps wTextBoxID=MESSAGE_BOX, so this wins over A.
                break
            if (
                dialogue
                or party_wiped
                or phase in {"text", "resolving", "intro"}
                or (
                    not self._battle_action_menu_open(pokemon)
                    and not self._battle_move_menu_open(pokemon)
                )
            ):
                self.press("A")
                self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
                continue
            self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
        after = after_state.get("status") or {}
        self._note_battle_wipe(after)
        self._note_live_enemy_hp(after)
        if not after.get("battle"):
            for _ in range(3):
                after_state = self.state()
                if self._two_option_menu_ready(after_state.get("pokemon") or {}):
                    break
                self.press("A")
                self.sequence([{"type": "wait", "frames": 60}])
            after_state = self.state()
            after = after_state.get("status") or {}
            self._note_battle_wipe(after)
            self._note_live_enemy_hp(after)
        return after_state, after

    def _battle_move_result(
        self,
        *,
        slot: int,
        wanted: dict[str, Any] | None,
        before_enemy: Any,
        before_mine: Any,
        after_state: dict[str, Any],
        after: dict[str, Any],
        struggle: bool = False,
        before_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        after_battle = after.get("battle") or {}
        move_id, selected_slot, selected_name = self._read_selected_battle_move(
            after_state.get("pokemon") or {}
        )
        if struggle:
            move_id = move_id or STRUGGLE_MOVE_ID
            selected_name = selected_name or "Struggle"
            selected_slot = None
        result = {
            "used_slot": slot,
            "selected_slot": selected_slot,
            "selected_move": selected_name,
            "selected_move_id": move_id,
            "battle_over": not after.get("battle"),
            "enemy_hp": after_battle.get("enemy_hp"),
            "enemy_hp_before": before_enemy,
            "my_hp": (after_battle.get("my") or {}).get("hp"),
            "my_hp_before": before_mine,
        }
        if struggle:
            result["struggle"] = True
        elif selected_slot != slot or (
            wanted and wanted.get("name") and selected_name and selected_name != wanted.get("name")
        ):
            result["mismatch"] = True
        if result["battle_over"]:
            result["outcome"] = self._battle_end_outcome(
                before_status or {},
                after,
                via_run=False,
                last_enemy_hp=self._last_enemy_hp,
            )
            result["hint"] = "battle ended — press A a few times to clear messages, then continue"
        return result

    def _tool_battle_move(self, slot: int) -> dict[str, Any]:
        slot = max(1, min(4, int(slot)))
        status = self._status()
        battle = status.get("battle")
        if not battle:
            return {"error": "not in battle"}
        before_enemy = battle.get("enemy_hp")
        before_mine = (battle.get("my") or {}).get("hp")
        before_pp = self._slot_pp(battle, slot)
        self._battle_wipe_seen = False
        self._run_confirmed = False
        self._last_enemy_hp = before_enemy if isinstance(before_enemy, int) else None
        self._note_battle_wipe(status)

        state = self.state()
        pokemon = state.get("pokemon") or {}
        if not self._gen1_rom_loaded(state) or not self._battle_menu_labels_ready(pokemon):
            return self._tool_battle_move_legacy(slot)

        phase = self._battle_phase(state)
        if phase == "yes_no" or self._two_option_menu_ready(pokemon):
            return self._battle_yes_no_result(slot)
        if phase in BATTLE_CHOICE_PHASES:
            return self._battle_transition_result(slot, phase)

        last_error = "fight menu did not open"
        wanted: dict[str, Any] | None = None
        committed_struggle = False
        committed = False

        def _already_used() -> bool:
            return self._battle_turn_resolved(
                slot=slot,
                before_pp=before_pp,
                before_enemy=before_enemy,
                before_mine=before_mine,
                committed=committed,
            )

        for _ in range(MAX_BATTLE_MOVE_ATTEMPTS):
            if committed or _already_used():
                committed = True
                break
            outcome = self._open_gen1_fight_menu()
            if outcome == "struggle":
                committed_struggle = True
                committed = True
                break
            if outcome == "ended":
                committed = committed or _already_used()
                break
            if outcome == "transition":
                if committed or _already_used():
                    committed = True
                    break
                return self._battle_choice_or_transition_result(slot, self._battle_phase())
            if outcome != "moves":
                if committed or _already_used():
                    committed = True
                    break
                last_error = "fight menu did not open"
                if not self._active_battle_mon_loaded():
                    return self._battle_choice_or_transition_result(slot, self._battle_phase())
                continue
            # Intro sets wIsInBattle before wBattleMon is loaded. Leftover FIGHT
            # bytes must not stall the tool; retry so intro text can advance.
            if not self._active_battle_mon_loaded():
                continue
            battle, wanted = self._live_battle_move(slot)
            if before_pp is None:
                before_pp = self._slot_pp(battle, slot)
                if before_enemy is None:
                    before_enemy = battle.get("enemy_hp")
                if before_mine is None:
                    before_mine = (battle.get("my") or {}).get("hp")
            if wanted is None:
                return self._reject_open_fight_list(slot, f"no move in slot {slot}", None)
            if not wanted.get("pp"):
                name = wanted.get("name") or "move"
                return self._reject_open_fight_list(slot, f"{name} has no PP left", wanted)
            if not self._move_fight_cursor(slot):
                if _already_used():
                    committed = True
                    break
                last_error = "could not move cursor to requested slot"
                self._press_battle("B")
                continue
            pokemon = self.state().get("pokemon") or {}
            cursor = self._label_int(pokemon, "menu_state")
            hovered_id = self._label_int(pokemon, "player_selected_move")
            if cursor != slot or not self._battle_move_menu_open(pokemon):
                if _already_used():
                    committed = True
                    break
                last_error = "cursor did not match requested slot"
                self._press_battle("B")
                continue
            expected_name = wanted.get("name")
            hovered_name = MOVE_NAMES.get(hovered_id) if hovered_id else None
            if hovered_name and expected_name and hovered_name != expected_name:
                if _already_used():
                    committed = True
                    break
                last_error = "highlighted move did not match requested slot"
                self._press_battle("B")
                continue
            battle, wanted = self._live_battle_move(slot)
            if wanted is None or not wanted.get("pp"):
                name = (wanted or {}).get("name") or "move"
                return self._reject_open_fight_list(slot, f"{name} has no PP left", wanted)
            self._press_battle("A")  # use the verified move
            committed = True
            for _settle in range(MAX_BATTLE_MOVE_CURSOR_STEPS):
                pokemon = self.state().get("pokemon") or {}
                cursor = self._label_int(pokemon, "menu_state")
                if _already_used() or not self._battle_move_menu_open(pokemon):
                    break
                # pret SelectMenuItem decrements to a 0-based index on confirm.
                # A live FIGHT list stays 1-based on the requested slot.
                if cursor != slot:
                    break
                self.sequence([{"type": "wait", "frames": BATTLE_MENU_SETTLE_FRAMES}])
            pokemon = self.state().get("pokemon") or {}
            cursor = self._label_int(pokemon, "menu_state")
            if (
                self._battle_move_menu_open(pokemon)
                and cursor == slot
                and not _already_used()
            ):
                # SelectMenuItem saved the slot, then rejected 0 PP / disabled
                # and reopened MoveSelectionMenu. Do not report the move as used.
                committed = False
                last_error = "move selection was rejected"
                continue
            break
        else:
            if committed or _already_used():
                committed = True
            elif not self._active_battle_mon_loaded() or self._battle_phase() in BATTLE_TRANSITIONAL_PHASES:
                return self._battle_choice_or_transition_result(slot, self._battle_phase())
            else:
                pokemon = self.state().get("pokemon") or {}
                move_id, selected_slot, selected_name = self._read_selected_battle_move(pokemon)
                return {
                    "error": last_error,
                    "used_slot": slot,
                    "selected_slot": selected_slot,
                    "selected_move": selected_name,
                    "selected_move_id": move_id,
                }

        after_state, after = self._flush_battle_turn()
        after_pokemon = after_state.get("pokemon") or {}
        used = committed_struggle or _already_used() or self._battle_pp_dropped(slot, before_pp)
        if (
            not used
            and after.get("battle")
            and self._battle_move_menu_open(after_pokemon)
        ):
            move_id, selected_slot, selected_name = self._read_selected_battle_move(after_pokemon)
            return {
                "error": "move selection was rejected",
                "used_slot": slot,
                "selected_slot": selected_slot,
                "selected_move": selected_name,
                "selected_move_id": move_id,
            }
        if not used and after.get("battle") and not committed:
            phase = self._battle_phase(after_state)
            if phase in BATTLE_TRANSITIONAL_PHASES:
                return self._battle_choice_or_transition_result(slot, phase)
        return self._battle_move_result(
            slot=slot,
            wanted=wanted,
            before_enemy=before_enemy,
            before_mine=before_mine,
            after_state=after_state,
            after=after,
            struggle=committed_struggle,
            before_status=status,
        )

    def _tool_run_away(self) -> dict[str, Any]:
        status = self._status()
        battle = status.get("battle")
        if not battle:
            return {"error": "not in battle"}
        if battle.get("kind") == "trainer":
            return {"error": "cannot run from a trainer battle — fight with battle_move"}
        pokemon = self.state().get("pokemon") or {}
        if self._two_option_menu_ready(pokemon) or self._battle_phase() == "yes_no":
            # B would choose NO on a live YES/NO box. Leave the prompt for the model.
            return {
                "status": "yes_no",
                "phase": "yes_no",
                "escaped": False,
                "battle_over": False,
            }
        before = status
        self._battle_wipe_seen = False
        self._run_confirmed = False
        self._last_enemy_hp = battle.get("enemy_hp") if isinstance(battle.get("enemy_hp"), int) else None
        self._note_battle_wipe(status)
        attempts = 0
        while attempts < 3 and self._status().get("battle"):
            attempts += 1
            for button in ("B", "UP", "LEFT"):  # park on FIGHT
                self.press(button)
                self.sequence([{"type": "wait", "frames": 20}])
            for button in ("DOWN", "RIGHT", "A"):  # RUN is bottom-right
                self.press(button)
                self.sequence([{"type": "wait", "frames": 30}])
            # A successful RUN ends the battle before the enemy acts.
            for _ in range(8):
                mid = self._status()
                self._note_battle_wipe(mid)
                if not mid.get("battle"):
                    self._run_confirmed = True
                    break
                self.sequence([{"type": "wait", "frames": 15}])
            if self._run_confirmed:
                break
            self.sequence([{"type": "wait", "frames": 180}])
            mid = self._status()
            self._note_battle_wipe(mid)
            if mid.get("battle"):
                enemy_hp = (mid.get("battle") or {}).get("enemy_hp")
                if isinstance(enemy_hp, int):
                    self._last_enemy_hp = enemy_hp
        after = self._status()
        self._note_battle_wipe(after)
        if not after.get("battle"):
            for _ in range(2):
                if self._two_option_menu_ready(self.state().get("pokemon") or {}):
                    break
                self.press("A")
                self.sequence([{"type": "wait", "frames": 45}])
            after = self._status()
            self._note_battle_wipe(after)
        if after.get("battle"):
            return {"attempts": attempts, "escaped": False}
        outcome = self._battle_end_outcome(
            before,
            after,
            via_run=True,
            last_enemy_hp=self._last_enemy_hp,
            run_confirmed=self._run_confirmed,
        )
        return {
            "attempts": attempts,
            "escaped": outcome == "escaped",
            "outcome": outcome,
        }

    def _current_objective_key(self, status: dict[str, Any] | None = None) -> str:
        if self._meta.guidance.error and self._notes_objective_key:
            return self._notes_objective_key
        key = str(getattr(self._meta.guidance, "key", "") or "")
        if key:
            return key
        last = self._meta.guidance.last_objective
        last_key = getattr(last, "key", None) if last is not None else None
        if isinstance(last_key, str) and last_key:
            return last_key
        try:
            milestone = self._meta.current_milestone(status)
        except Exception:
            milestone = None
        if milestone is not None and getattr(milestone, "key", None):
            return str(milestone.key)
        return self._notes_objective_key or "goal"

    def _normalize_note_text(self, text: str) -> str:
        return " ".join(str(text or "").split())

    def _record_is_archived(self, item: dict[str, Any]) -> bool:
        return bool(item.get("archived") or item.get("source") == "human")

    def _parse_note_records(self, raw: Any, blob: str) -> list[dict[str, Any]]:
        parsed: list[dict[str, Any]] = []
        if isinstance(raw, list):
            for item in raw:
                record = self._parse_one_note_record(item)
                if record is not None:
                    parsed.append(record)
        if parsed:
            return parsed
        return self._records_from_notes_blob(blob)

    def _parse_one_note_record(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        text = self._normalize_note_text(str(raw.get("text") or ""))
        if not text:
            return None
        turn = raw.get("turn")
        objective = raw.get("objective")
        source = raw.get("source")
        if source not in {"agent", "human", "legacy"}:
            # Agent notes store source. A missing source is a legacy record,
            # including PR 53 restamps that kept a fabricated turn/objective.
            source = "human" if text.startswith(HUMAN_NOTE_PREFIX) else "legacy"
        archived = bool(raw.get("archived")) or source == "human"
        return {
            "text": text,
            "turn": turn if isinstance(turn, int) and turn >= 0 else None,
            "objective": objective if isinstance(objective, str) and objective else None,
            "archived": archived,
            "source": source,
        }

    def _records_from_notes_blob(self, blob: str) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for line in str(blob or "").splitlines():
            text = line.strip()
            if not text or text.startswith(CIRCUIT_BREAKER_PREFIX):
                continue
            human = text.startswith(HUMAN_NOTE_PREFIX)
            records.append(
                {
                    "text": text,
                    "turn": None,
                    "objective": None,
                    "archived": human,
                    "source": "human" if human else "legacy",
                }
            )
        return records

    def _record_texts(self) -> list[str]:
        return [str(item.get("text") or "") for item in self._note_records]

    def _sync_records_from_notes(self) -> None:
        blob = str(self._notes or "").strip()
        committed = "\n".join(self._record_texts()).strip()
        if blob == committed:
            return
        self._note_records = self._records_from_notes_blob(self._notes)

    def _commit_note_records(self) -> None:
        self._notes = "\n".join(self._record_texts()).strip()

    def _realign_active_records(
        self, blob: str, previous: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        lines = [line.strip() for line in str(blob or "").splitlines() if line.strip()]
        unused = list(previous)
        aligned: list[dict[str, Any]] = []
        for line in lines:
            match_at = next(
                (i for i, item in enumerate(unused) if item.get("text") == line),
                None,
            )
            if match_at is None:
                aligned.append(
                    {
                        "text": line,
                        "turn": None,
                        "objective": None,
                        "archived": False,
                        "source": "legacy",
                    }
                )
                continue
            aligned.append(unused.pop(match_at))
        return aligned

    def _replace_active_records(self, active: list[dict[str, Any]]) -> None:
        rebuilt: list[dict[str, Any]] = []
        remaining = list(active)
        for item in self._note_records:
            if self._record_is_archived(item):
                rebuilt.append(item)
                continue
            if remaining:
                rebuilt.append(remaining.pop(0))
        rebuilt.extend(remaining)
        self._note_records = rebuilt

    def _enforce_active_note_cap(self) -> None:
        active = [
            item for item in self._note_records if not self._record_is_archived(item)
        ]
        blob = "\n".join(str(item.get("text") or "") for item in active)
        if len(blob) <= MAX_NOTES_CHARS:
            return
        truncated = blob[-MAX_NOTES_CHARS:]
        self._replace_active_records(self._realign_active_records(truncated, active))

    def _active_note_records(self) -> list[dict[str, Any]]:
        self._sync_records_from_notes()
        return [
            item
            for item in self._note_records
            if not self._record_is_archived(item)
        ]

    def _archived_note_count(self) -> int:
        self._sync_records_from_notes()
        return sum(1 for item in self._note_records if self._record_is_archived(item))

    def _note_age_label(self, record: dict[str, Any]) -> str:
        turn = record.get("turn")
        objective = record.get("objective")
        if not isinstance(turn, int) or not objective:
            return "(legacy, age unknown)"
        age = max(0, int(self._memory_turn or 0) - turn)
        unit = "turn" if age == 1 else "turns"
        return f"(turn {turn}, obj {objective}, {age} {unit} ago)"

    def _note_entries(self) -> list[str]:
        return [str(item.get("text") or "") for item in self._active_note_records()]

    def _format_notes(self) -> str:
        active = self._active_note_records()
        archived = self._archived_note_count()
        if not active and not archived:
            return ""
        lines: list[str] = []
        if active:
            numbered = "\n".join(
                f"{i}. {self._note_age_label(item)} {item['text']}"
                for i, item in enumerate(active, start=1)
            )
            lines.append("NOTES:\n" + numbered)
        if archived:
            noun = "note" if archived == 1 else "notes"
            lines.append(f"ARCHIVED NOTES: {archived} {noun}")
        return "\n".join(lines)

    def _new_note_record(self, text: str) -> dict[str, Any]:
        return {
            "text": text,
            "turn": int(self._memory_turn or 0),
            "objective": self._notes_objective_key or self._current_objective_key(),
            "archived": False,
            "source": "agent",
        }

    def _objective_key_order(self) -> tuple[str, ...]:
        milestones = getattr(self._meta, "milestones", None)
        if milestones is FRLG_MILESTONES:
            return tuple(str(item.key) for item in milestones)
        return _OBJECTIVE_KEY_ORDER

    def _completed_objective_keys(self, current_key: str) -> set[str]:
        order = self._objective_key_order()
        if current_key not in order:
            return set()
        return set(order[: order.index(current_key)])

    def _objective_fields(self, key: str) -> tuple[str, ...]:
        step = STEPS.get(key)
        if step is not None:
            return (step.title, step.context, step.landmark, step.blocker, step.navigation)
        for item in getattr(self._meta, "milestones", None) or []:
            if str(getattr(item, "key", "") or "") == key:
                label = str(getattr(item, "label", "") or "")
                goal = str(getattr(item, "goal", "") or "")
                return tuple(part for part in (label, goal) if part)
        return (key,)

    def _objective_corpus(self, key: str) -> str:
        return _normalize_objective_text(" ".join((key, *self._objective_fields(key))))

    def _objective_reference_phrases(self, key: str) -> set[str]:
        phrases: set[str] = set()
        if "-" in key:
            phrases.add(_normalize_objective_text(key))
            phrases.add(_normalize_objective_text(key.replace("-", " ")))
        fields = self._objective_fields(key)
        title = fields[0] if fields else ""
        title_norm = _normalize_objective_text(title)
        if title_norm:
            phrases.add(title_norm)
        words = title_norm.split()
        for size in range(2, len(words) + 1):
            for index in range(0, len(words) - size + 1):
                gram = words[index : index + size]
                if all(word in _OBJECTIVE_GENERIC_WORDS for word in gram):
                    continue
                phrases.add(" ".join(gram))
        for raw in re.findall(r"[A-Za-z0-9]+", title):
            token = _normalize_objective_text(raw)
            if (
                token
                and raw[:1].isupper()
                and token not in _OBJECTIVE_GENERIC_WORDS
                and (len(token) >= 4 or any(ch.isdigit() for ch in token))
            ):
                phrases.add(token)
        return {phrase for phrase in phrases if phrase}

    def _later_objective_corpus(self, current_key: str) -> str:
        order = self._objective_key_order()
        if current_key not in order:
            return self._objective_corpus(current_key) if current_key else ""
        return " ".join(self._objective_corpus(key) for key in order[order.index(current_key) :])

    def _phrase_still_needed(self, phrase: str, later_corpus: str) -> bool:
        if not later_corpus or not phrase:
            return False
        if _objective_text_has_phrase(later_corpus, phrase):
            return True
        words = [
            word
            for word in phrase.split()
            if word not in _OBJECTIVE_GENERIC_WORDS
            and (len(word) >= 4 or any(ch.isdigit() for ch in word))
        ]
        return bool(words) and all(
            _objective_text_has_phrase(later_corpus, word) for word in words
        )

    def _legacy_note_mentions_completed(
        self, text: str, completed_keys: set[str], current_key: str
    ) -> bool:
        blob = str(text or "")
        note = _normalize_objective_text(blob)
        if not completed_keys:
            return False
        for key in completed_keys:
            # Hyphenated keys are exact identifiers. Later place-name mentions
            # such as "Route 1" must not hide a completed `route-1` tag.
            if "-" in key and re.search(rf"\b{re.escape(key)}\b", blob, re.IGNORECASE):
                return True
        if not note:
            return False
        later_corpus = self._later_objective_corpus(current_key)
        for key in completed_keys:
            for phrase in self._objective_reference_phrases(key):
                if self._phrase_still_needed(phrase, later_corpus):
                    continue
                if _objective_text_has_phrase(note, phrase):
                    return True
        return False

    def _record_is_legacy(self, item: dict[str, Any]) -> bool:
        if item.get("source") == "human":
            return False
        if item.get("source") == "legacy":
            return True
        return not isinstance(item.get("turn"), int) or not item.get("objective")

    def _record_has_stamp(self, item: dict[str, Any]) -> bool:
        return isinstance(item.get("turn"), int) and bool(item.get("objective"))

    def _repair_fabricated_legacy_stamps(self) -> int:
        """Undo PR 53 restamps. Legacy notes keep unknown age; text is preserved."""
        self._sync_records_from_notes()
        groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for item in self._note_records:
            if item.get("source") == "human" or not self._record_has_stamp(item):
                continue
            key = (int(item["turn"]), str(item["objective"]))
            groups.setdefault(key, []).append(item)
        reverted = 0
        for item in self._note_records:
            if item.get("source") == "human":
                continue
            stamped = self._record_has_stamp(item)
            source = item.get("source")
            fabricated = source == "legacy" and (
                stamped
                or isinstance(item.get("turn"), int)
                or bool(item.get("objective"))
            )
            if not fabricated and stamped and source != "agent":
                siblings = groups.get((int(item["turn"]), str(item["objective"])), [])
                fabricated = len(siblings) >= 2 and all(
                    sibling.get("source") != "agent" for sibling in siblings
                )
            if not fabricated:
                continue
            item["turn"] = None
            item["objective"] = None
            item["source"] = "legacy"
            # PR 53 archived restamped notes on the next objective change.
            # Reopen them so the text-based archive pass can decide.
            item["archived"] = False
            reverted += 1
        if reverted:
            self._durable_memory_dirty = True
            self._emit_safe(
                "lifecycle",
                {"status": "notes_legacy_repaired", "count": reverted},
            )
        return reverted

    def _archive_legacy_notes(self, objective_key: str, completed_keys: set[str]) -> None:
        if not objective_key and not completed_keys:
            return
        self._repair_fabricated_legacy_stamps()
        self._sync_records_from_notes()
        archived = 0
        for item in self._note_records:
            if self._record_is_archived(item):
                continue
            stamped = isinstance(item.get("objective"), str) and bool(item.get("objective"))
            if stamped and item.get("source") != "legacy":
                if item.get("objective") in completed_keys:
                    item["archived"] = True
                    archived += 1
                continue
            if self._record_is_legacy(item) and completed_keys and self._legacy_note_mentions_completed(
                str(item.get("text") or ""), completed_keys, objective_key
            ):
                item["archived"] = True
                item["source"] = "legacy"
                item["turn"] = None
                item["objective"] = None
                archived += 1
        if archived:
            self._durable_memory_dirty = True
            self._emit_safe(
                "lifecycle",
                {
                    "status": "notes_archived",
                    "count": archived,
                    "objective": objective_key,
                    "reason": "legacy",
                },
            )

    def _archive_notes_for_objective(self, old_key: str, new_key: str) -> int:
        self._sync_records_from_notes()
        archived = 0
        for item in self._note_records:
            if self._record_is_archived(item):
                continue
            objective = item.get("objective")
            if item.get("source") == "legacy" or not objective:
                continue
            if objective == old_key:
                item["archived"] = True
                archived += 1
        if archived:
            self._durable_memory_dirty = True
            self._emit_safe(
                "lifecycle",
                {
                    "status": "notes_archived",
                    "count": archived,
                    "objective": old_key,
                    "next_objective": new_key,
                },
            )
        return archived

    def _parse_steer_hint(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        text = self._normalize_note_text(str(raw.get("text") or ""))
        if not text:
            return None
        turn = raw.get("turn")
        objective = raw.get("objective")
        return {
            "text": text,
            "turn": turn if isinstance(turn, int) and turn >= 0 else 0,
            "objective": objective if isinstance(objective, str) else "",
            "urgent": False,
        }

    def _steer_age(self, hint: dict[str, Any]) -> int:
        created = hint.get("turn")
        if not isinstance(created, int):
            created = 0
        return max(0, int(self._memory_turn or 0) - created)

    def _expire_steer(self, reason: str) -> None:
        hint = self._steer_hint
        if hint is None:
            return
        self._emit_safe(
            "lifecycle",
            {
                "status": "steer_expired",
                "reason": reason,
                "age": self._steer_age(hint),
                "text": str(hint.get("text") or "")[:160],
            },
        )
        self._steer_hint = None
        self._durable_memory_dirty = True

    def _accept_steer(self, messages: list[str], objective_key: str) -> None:
        text = " | ".join(item.strip() for item in messages if str(item).strip())
        if not text:
            return
        if self._steer_hint is not None:
            self._expire_steer("replaced")
        self._steer_hint = {
            "text": text,
            "turn": int(self._memory_turn or 0),
            "objective": objective_key,
            "urgent": True,
        }
        self._durable_memory_dirty = True

    def _sync_memory_lifecycle(
        self,
        objective_key: str,
        status: dict[str, Any] | None = None,
        objective: Any = None,
    ) -> None:
        key = objective_key or self._current_objective_key()
        previous = self._notes_objective_key
        if previous and key and key != previous:
            self._last_completed_objective = previous
            self._archive_notes_for_objective(previous, key)
            if self._steer_hint is not None:
                self._expire_steer("objective")
        if key:
            self._notes_objective_key = key
        self._archive_legacy_notes(key, self._completed_objective_keys(key))
        hint = self._steer_hint
        if hint is None:
            return
        hint_key = str(hint.get("objective") or "")
        if hint_key and key and hint_key != key:
            self._expire_steer("objective")
            return
        if self._steer_age(hint) >= _steer_max_turns():
            self._expire_steer("turns")

    def _format_steer_observation(self, steer: list[str] | None) -> str:
        if steer:
            return (
                "!! HUMAN STEER (a person is watching — follow this instruction NOW, "
                "above the GOAL): " + " | ".join(steer)
            )
        hint = self._steer_hint
        if hint is None:
            return ""
        text = str(hint.get("text") or "")
        age = self._steer_age(hint)
        if hint.get("urgent"):
            hint["urgent"] = False
            return (
                "!! HUMAN STEER (a person is watching — follow this instruction NOW, "
                "above the GOAL): " + text
            )
        unit = "turn" if age == 1 else "turns"
        return f"HUMAN HINT ({age} {unit} ago, human steer): {text}"

    def _note_index(self, raw: Any, count: int) -> tuple[int | None, dict[str, Any] | None]:
        if raw is None:
            return None, {"error": "note index is required"}
        if type(raw) is not int:
            return None, {"error": "note index must be an integer"}
        index = raw
        if index < 1 or index > count:
            noun = "note" if count == 1 else "notes"
            return None, {
                "error": f"note index {index} is out of range; there are {count} {noun}"
            }
        return index, None

    def _tool_note(self, args: dict[str, Any] | str) -> dict[str, Any]:
        if isinstance(args, str):
            args = {"text": args}
        if not isinstance(args, dict):
            args = {}
        op = str(args.get("op") or "add").strip().lower()
        if op == "append":
            op = "add"
        text = self._normalize_note_text(str(args.get("text") or ""))
        with self._lock:
            self._sync_records_from_notes()
            if op == "add":
                if text:
                    self._note_records.append(self._new_note_record(text))
                self._enforce_active_note_cap()
                self._commit_note_records()
                self._durable_memory_dirty = True
                return {"saved": True}
            if op not in {"replace", "delete"}:
                return {"error": f"unknown note op: {op}"}
            active = self._active_note_records()
            index, error = self._note_index(args.get("index"), len(active))
            if error is not None or index is None:
                return error or {"error": "note index is required"}
            target = active[index - 1]
            record_at = next(
                i for i, item in enumerate(self._note_records) if item is target
            )
            if op == "replace":
                if not text:
                    return {"error": "replace requires text"}
                updated = [dict(item) for item in self._note_records]
                updated[record_at] = self._new_note_record(text)
                active_joined = "\n".join(
                    item["text"]
                    for item in updated
                    if not self._record_is_archived(item)
                ).strip()
                if len(active_joined) > MAX_NOTES_CHARS:
                    return {
                        "error": (
                            f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"
                        )
                    }
                self._note_records = updated
                self._commit_note_records()
                self._durable_memory_dirty = True
                return {"replaced": index}
            del self._note_records[record_at]
            self._commit_note_records()
            self._durable_memory_dirty = True
            return {"deleted": index}

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        before = None
        if name != "note":
            try:
                before = self._perception_snapshot()
            except Exception:
                before = None
        result = self._dispatch_tool(name, args)
        if name != "note":
            # Scratchpad writes are not the stall action.
            self._last_tool = {
                "name": name,
                "args": dict(args) if isinstance(args, dict) else {},
                "result": result,
            }
            if before is not None:
                try:
                    after = self._perception_snapshot()
                    self._record_last_input(
                        name,
                        args if isinstance(args, dict) else {},
                        before,
                        after,
                        result if isinstance(result, dict) else None,
                    )
                    # Press sequences are tracked per button in `_tool_press`.
                    if name != "press":
                        self._update_interaction(
                            name,
                            args if isinstance(args, dict) else {},
                            before,
                            after,
                        )
                except Exception:
                    pass
            summary = self._history_action_summary(
                [{"tool": name, "args": args if isinstance(args, dict) else {}, "result": result}]
            )
            if summary:
                self._recent_actions.append(summary)
                self._recent_actions = self._recent_actions[-MAX_RECENT_ACTIONS:]
        self._sync_breaker_after_action(result)
        return result

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "move":
            return self._tool_move(args.get("direction", "UP"), args.get("steps", 1))
        if name == "goto":
            return self._tool_goto(int(args.get("x", 0)), int(args.get("y", 0)))
        if name == "press":
            return self._tool_press(list(args.get("buttons") or ["A"]))
        if name == "battle_move":
            return self._tool_battle_move(args.get("slot", 1))
        if name == "take_starter":
            return self._tool_take_starter()
        if name == "run_away":
            return self._tool_run_away()
        if name == "note":
            return self._tool_note(args if isinstance(args, dict) else {})
        return {"error": f"unknown tool: {name}"}

    # ── main loop ──────────────────────────────────────────────────────

    def run(self) -> None:
        with self._lock:
            if not self._history:
                self._history = [_cached(SYSTEM_PROMPT)]
        self._run_cost = 0.0
        self._continue_boot_done = False
        self._prepare_durable_memory()

        # Pick the milestone journey for the loaded game: Fire Red (.gba) uses FRLG map ids.
        try:
            rom = (self.state().get("rom") or {}).get("filename", "") or ""
            if rom.lower().endswith(".gba"):
                self._meta.milestones = FRLG_MILESTONES
                self.emit("lifecycle", {"status": "frlg_milestones", "rom": rom})
        except Exception:
            pass

        try:
            self._run_loop()
        finally:
            # Live notes may be ahead of the cartridge save; keep the committed
            # snapshot keyed to the last Continue/save play time.
            self._persist_durable_memory(force=True)
            self._checkpoint_sidecar_applied = False

    def _run_loop(self) -> None:
        while not self.should_stop():
            # Headless benchmark stop conditions (scripts/bench.py): a turn cap and
            # "journey complete". The budget stop is handled inside the turn below.
            # Use _turn_counter (true count, never reset) — NOT meta.state.turns, which
            # rollback restores backwards (meta.serialize carries `turns`), so a model
            # that keeps rolling back would otherwise never hit either cap.
            if self._max_turns and self._turn_counter >= self._max_turns:
                self._flush_ingame_save_before_exit()
                self.emit("lifecycle", {"status": "max_turns_reached", "turns": self._turn_counter})
                return
            self._maybe_restore_durable_memory()
            self._maybe_commit_boot_snapshot()
            status_now = self._status()
            self._meta.note_status(status_now)
            # Default is keep playing after a badge (and even after Champion).
            # Benchmarks opt in with POKEMON_STOP_AFTER_BADGE=1.
            if _stop_after_badge_enabled() and (
                status_now.get("badges") or status_now.get("champion")
            ):
                # Flush leftover reward dialogue and write the badge before exit.
                self._flush_ingame_save_before_exit()
                self.emit("lifecycle", {"status": "all_milestones_complete"})
                return
            milestone = self._meta.current_milestone(status_now)
            goal_label = milestone.label if milestone is not None else "Champion"
            # Stall abort: reset the clock whenever a new milestone lands; bail if it's
            # been silent too long (stuck looping past the rollback budget).
            reached = len(self._meta.state.reached)
            if reached > self._last_ms_count:
                self._last_ms_count = reached
                self._stall_base_turn = self._turn_counter
            elif self._stall_turns and (self._turn_counter - self._stall_base_turn) >= self._stall_turns:
                self._flush_ingame_save_before_exit()
                self.emit("lifecycle", {
                    "status": "stalled",
                    "turns_since_milestone": self._turn_counter - self._stall_base_turn,
                })
                return
            with self.turn(goal=goal_label):
                restore_speed: str | None = None
                state = self.state()
                current_speed = state.get("speed_mode")
                if isinstance(current_speed, str) and current_speed != "paused":
                    restore_speed = current_speed
                    self._client.set_speed("paused")

                try:
                    counted_turn = self._play_one_turn()
                    # Catch a badge or Pokécenter entered during this turn.
                    # Start-of-turn save cannot see progress the model just made.
                    self._autoplay_ingame_save()
                    # Meta supervision: milestones, rollback, budget.
                    if counted_turn:
                        verdict = self._meta.observe(self._status(), self._run_cost)
                    else:
                        verdict = {
                            "rolled_back": False,
                            "over_budget": self._run_cost >= self._meta.config.budget_usd,
                        }
                finally:
                    if restore_speed is not None:
                        self._client.set_speed(restore_speed)

                if verdict["over_budget"]:
                    self._flush_ingame_save_before_exit()
                    self.emit("budget_exceeded", {
                        "run_cost_usd": self._run_cost,
                        "limit_usd": self._meta.config.budget_usd,
                    })
                    return
                if verdict["rolled_back"]:
                    self._persist_durable_memory(force=True)
                    continue  # state (and our history/notes) were restored
                self._persist_durable_memory()

    def _battery_save_configured(self) -> bool:
        return bool(os.environ.get("POKEMON_SAV_PATH", "").strip())

    def _battery_save_for_run(self, state: dict[str, Any] | None = None) -> bool:
        """True when POKEMON_SAV_PATH is set and its stem matches the loaded ROM.

        The emulator ignores a mismatched save (pokeblue.sav with pokered.gb),
        so Continue must not run and the model must still be allowed to start
        a new game.
        """
        raw = os.environ.get("POKEMON_SAV_PATH", "").strip()
        if not raw:
            return False
        state = state if state is not None else self.state()
        rom = str((state.get("rom") or {}).get("filename") or "")
        if not rom:
            return True
        sav_stem = os.path.splitext(os.path.basename(raw))[0]
        rom_stem = os.path.splitext(os.path.basename(rom))[0]
        return sav_stem == rom_stem

    def _gen1_rom_loaded(self, state: dict[str, Any]) -> bool:
        rom = str((state.get("rom") or {}).get("filename") or "")
        return not rom.lower().endswith(".gba")

    def _save_restored_to_wram(self, state: dict[str, Any]) -> bool:
        """True after MainMenu has copied a cartridge save into WRAM.

        Title leaves the debug name NINTEN in wPlayerName, so a non-empty name
        is not enough. A real save restores the trainer name, party, money,
        play time, or Pokédex count.
        """
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        name = str(status.get("player_name") or "")
        if name and name != TITLE_DEBUG_PLAYER_NAME:
            return True
        party_count = pokemon.get("party_count")
        if isinstance(party_count, int) and party_count > 0:
            return True
        money = status.get("money")
        if isinstance(money, int) and money > 0:
            return True
        play_time = status.get("play_time")
        if isinstance(play_time, str) and play_time not in {"", "0:00"}:
            return True
        owned = status.get("pokedex_owned")
        return isinstance(owned, int) and owned > 0

    def _screen_hash(self, state: dict[str, Any]) -> str | None:
        value = (state.get("screen") or {}).get("sha256")
        return value if isinstance(value, str) and value else None

    def _title_screen_animating(self) -> bool:
        """Title mons scroll; the main menu and continue info screen stay still."""
        before = self._screen_hash(self.state())
        if before is None:
            return True
        self.sequence([{"type": "wait", "frames": CONTINUE_TITLE_ANIMATION_FRAMES}])
        after = self._screen_hash(self.state())
        if after is None:
            return True
        return before != after

    def _autoplay_continue_save(self) -> int:
        """Continue a Gen 1 battery save without spending LLM calls.

        Runs on every Play / process start while POKEMON_SAV_PATH is set.
        START/A leave the title screen; A is sent on the main menu only when
        WRAM shows a restored save and the cursor is on CONTINUE (item 0).
        DOWN is never pressed. Already-started sessions (savestate / overworld)
        are left alone.
        """
        if self._continue_boot_done:
            return 0
        if not self._battery_save_configured():
            return 0
        state = self.state()
        if not self._battery_save_for_run(state):
            return 0
        if not self._gen1_rom_loaded(state):
            return 0
        status = state.get("status") or {}
        if status.get("game_started") is True:
            self._continue_boot_done = True
            return 0
        if status.get("game_started") is not False:
            return 0

        rounds = 0
        frame = state.get("frame")
        if isinstance(frame, int) and frame < CONTINUE_TITLE_READY_FRAMES:
            self.sequence(
                [{"type": "wait", "frames": CONTINUE_TITLE_READY_FRAMES - frame}]
            )

        for _ in range(MAX_CONTINUE_TITLE_PRESSES):
            if self.should_stop():
                break
            state = self.state()
            status = state.get("status") or {}
            if status.get("game_started") is True:
                break
            if self._save_restored_to_wram(state):
                break
            # A still title keeps scrolling mons. A static pre-game screen with
            # no restored save is the NEW GAME menu — do not confirm it.
            if not self._title_screen_animating():
                break
            self.press("START")
            self.sequence([{"type": "wait", "frames": CONTINUE_TITLE_SETTLE_FRAMES}])
            rounds += 1

        for _ in range(MAX_CONTINUE_MENU_PRESSES):
            if self.should_stop():
                break
            state = self.state()
            status = state.get("status") or {}
            if status.get("game_started") is True:
                break
            if not self._save_restored_to_wram(state):
                break
            cursor = (state.get("pokemon") or {}).get("menu_state")
            if cursor == 0:
                # CONTINUE on the main menu, then A through the continue info
                # screen (name / badges / Pokédex / time). START is ignored there.
                self.press("A")
            elif isinstance(cursor, int) and cursor > 0:
                # Move toward CONTINUE. DOWN would walk onto NEW GAME.
                self.press("UP")
            else:
                break
            self.sequence([{"type": "wait", "frames": CONTINUE_MENU_SETTLE_FRAMES}])
            rounds += 1

        if self._status().get("game_started") is True:
            self._continue_boot_done = True
            self.sequence(
                [{"type": "wait", "frames": CONTINUE_OVERWORLD_SETTLE_FRAMES}]
            )
        if rounds:
            self.emit(
                "lifecycle",
                {
                    "status": "continue_save_autoplay",
                    "rounds": rounds,
                    "entered": self._status().get("game_started") is True,
                },
            )
        return rounds

    def _ingame_save_interval_sec(self) -> float:
        raw = os.environ.get("POKEMON_INGAME_SAVE_INTERVAL_SEC", "").strip()
        if not raw:
            return DEFAULT_INGAME_SAVE_INTERVAL_SEC
        try:
            value = float(raw)
        except ValueError:
            return DEFAULT_INGAME_SAVE_INTERVAL_SEC
        return value if value > 0 else 0.0

    def _battery_sav_mtime(self) -> float | None:
        """Source `.sav` mtime. `.live` writeback mtime is not an in-game save."""
        raw = os.environ.get("POKEMON_SAV_PATH", "").strip()
        if not raw:
            return None
        try:
            stamp = os.path.getmtime(raw)
        except OSError:
            return None
        return stamp if stamp > 0 else None

    def _known_last_ingame_save_unix(self) -> tuple[float | None, str]:
        if isinstance(self._last_ingame_save_unix, (int, float)) and self._last_ingame_save_unix > 0:
            return float(self._last_ingame_save_unix), "memory"
        mtime = self._battery_sav_mtime()
        if mtime is not None:
            return mtime, "sav_mtime"
        return None, "none"

    def _log_ingame_save_schedule(
        self, reason: str, elapsed: float, interval: float, source: str
    ) -> None:
        if self._ingame_save_schedule_logged:
            return
        self._ingame_save_schedule_logged = True
        self._emit_safe(
            "lifecycle",
            {
                "status": "ingame_save",
                "result": "scheduled",
                "reason": reason,
                "elapsed_sec": round(elapsed, 3),
                "interval_sec": interval,
                "source": source,
            },
        )

    def _label_int(self, pokemon: dict[str, Any], key: str) -> int | None:
        value = pokemon.get(key)
        return value if isinstance(value, int) else None

    def _sram_fingerprint(self, state: dict[str, Any]) -> str | None:
        sram = state.get("sram")
        if not isinstance(sram, dict):
            return None
        fingerprint = sram.get("fingerprint")
        return fingerprint if isinstance(fingerprint, str) and fingerprint else None

    def _sram_valid(self, state: dict[str, Any]) -> bool:
        sram = state.get("sram")
        return isinstance(sram, dict) and sram.get("valid") is True

    def _update_ingame_save_triggers(self, status: dict[str, Any]) -> None:
        badges = tuple(str(name) for name in (status.get("badges") or []))
        if self._last_save_badges is None:
            self._last_save_badges = badges
        elif set(badges) - set(self._last_save_badges):
            self._pending_event_save = True
            self._last_save_badges = badges
        else:
            self._last_save_badges = badges

        map_id = status.get("map_id")
        map_name = str(status.get("map_name") or "")
        if isinstance(map_id, int):
            if self._last_save_map_id is None:
                self._last_save_map_id = map_id
            elif map_id != self._last_save_map_id:
                if "pokecenter" in map_name.lower():
                    self._pending_event_save = True
                self._last_save_map_id = map_id

    def _safe_to_ingame_save(self, state: dict[str, Any]) -> tuple[bool, str]:
        """True when the overworld can accept START → SAVE without stealing a scene.

        Gating uses pret labels already resolved through the harness .sym:
        - game_started / wUpdateSpritesEnabled: a map is entered, not the title
        - wIsInBattle: never save mid-battle
        - wJoyIgnore, wStatusFlags5 BIT_DISABLE_JOYPAD / scripted-movement bits
        - wWalkCounter, wMovementFlags BIT_STANDING_ON_DOOR / BIT_EXITING_DOOR,
          warp bits on wStatusFlags3/6/7: not mid-step, mid-warp, or still
          walking out of a door. wIgnoreInputCounter is not a gate: pret
          CountDownIgnoreInputBitReset decrements it every frame and wraps
          0 to $FF during free roam. Input lock is BIT_DISABLE_JOYPAD.
        - wFontLoaded and hWY: no text box or menu on screen
        - wStatusFlags4 BIT_LINK_CONNECTED: SAVE is RESET in link rooms
        Missing labels fail closed so an incomplete .sym cannot open the menu.
        WarpFound2 writes wCurMap before EnterMap and the door walk-out, so a
        Pokecenter map-id change is not by itself a safe moment to press START.
        """
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        if status.get("game_started") is not True:
            return False, "not_in_overworld"
        if status.get("battle"):
            return False, "in_battle"
        missing = [key for key in INGAME_SAVE_REQUIRED_LABELS if self._label_int(pokemon, key) is None]
        if missing:
            return False, "missing_ram_labels"
        if self._label_int(pokemon, "in_battle"):
            return False, "in_battle"
        if self._label_int(pokemon, "joy_ignore"):
            return False, "joy_ignore"
        flags5 = self._label_int(pokemon, "status_flags5") or 0
        if flags5 & (BIT_SCRIPTED_NPC_MOVEMENT | BIT_DISABLE_JOYPAD | BIT_SCRIPTED_MOVEMENT_STATE):
            return False, "scripted_movement"
        if self._label_int(pokemon, "walk_counter"):
            return False, "mid_step"
        if self._label_int(pokemon, "sprites_enabled") != 1:
            return False, "sprites_disabled"
        if (self._label_int(pokemon, "font_loaded") or 0) & BIT_FONT_LOADED:
            return False, "text_or_menu"
        if self._label_int(pokemon, "window_y") != WINDOW_HIDDEN_Y:
            return False, "text_or_menu"
        flags3 = self._label_int(pokemon, "status_flags3") or 0
        if flags3 & (BIT_WARP_FROM_CUR_SCRIPT | BIT_ON_DUNGEON_WARP):
            return False, "mid_warp"
        flags4 = self._label_int(pokemon, "status_flags4") or 0
        if flags4 & BIT_LINK_CONNECTED:
            return False, "link_connected"
        flags6 = self._label_int(pokemon, "status_flags6") or 0
        if flags6 & WARP_STATUS_FLAGS6:
            return False, "mid_warp"
        flags7 = self._label_int(pokemon, "status_flags7") or 0
        if flags7 & BIT_FORCED_WARP:
            return False, "mid_warp"
        movement = self._label_int(pokemon, "movement_flags") or 0
        if movement & (BIT_STANDING_ON_DOOR | BIT_EXITING_DOOR):
            return False, "mid_warp"
        return True, "ok"

    def _start_menu_save_index(self, pokemon: dict[str, Any]) -> int | None:
        if self._label_int(pokemon, "top_menu_x") != START_MENU_TOP_X:
            return None
        if self._label_int(pokemon, "top_menu_y") != START_MENU_TOP_Y:
            return None
        max_item = self._label_int(pokemon, "max_menu_item")
        if max_item == START_MENU_MAX_NO_DEX:
            return START_MENU_SAVE_NO_DEX
        if max_item == START_MENU_MAX_DEX:
            return START_MENU_SAVE_DEX
        return None

    def _yes_no_menu_open(self, pokemon: dict[str, Any]) -> bool:
        return (
            self._label_int(pokemon, "max_menu_item") == YES_NO_MAX_MENU_ITEM
            and self._label_int(pokemon, "top_menu_x") == YES_NO_TOP_X
            and self._label_int(pokemon, "top_menu_y") == YES_NO_TOP_Y
        )

    def _two_option_menu_ready(self, pokemon: dict[str, Any]) -> bool:
        """True when a Gen 1 YES/NO box is drawn and waiting for A/B.

        pret DisplayTwoOptionMenu writes wTextBoxID=TWO_OPTION_MENU, wMaxMenuItem=1,
        the cursor in wCurrentMenuItem, and wMenuWatchedKeys=A|B before
        HandleMenuInput. Battle prompts do not share one (Y, X): trainer switch
        and SAVE use (8, 1), nickname uses (8, 15), wild "Use next POKéMON?"
        uses (10, 14). When wTextBoxID is readable it is authoritative so leftover
        YES/NO bytes during MESSAGE_BOX dialogue are not treated as a live prompt.
        Snapshots without wTextBoxID fall back to the two-option menu bytes.
        After the choice, pret leaves those bytes and wTextBoxID in place;
        wMenuExitMethod 1/2 is the completed-menu signal when that label exists.
        """
        text_state = self._label_int(pokemon, "text_state")
        max_item = self._label_int(pokemon, "max_menu_item")
        cursor = self._label_int(pokemon, "menu_state")
        watched = self._label_int(pokemon, "menu_watched_keys")
        exit_method = self._label_int(pokemon, "menu_exit_method")
        top_y = self._label_int(pokemon, "top_menu_y")
        if isinstance(exit_method, int) and exit_method in {
            TWO_OPTION_CHOSE_FIRST,
            TWO_OPTION_CHOSE_SECOND,
        }:
            return False
        if isinstance(watched, int) and (watched & (PAD_A | PAD_B)) == 0:
            return False
        if isinstance(cursor, int) and cursor not in {0, 1}:
            return False
        if isinstance(text_state, int):
            if text_state != TEXT_BOX_TWO_OPTION:
                return False
            return max_item in {None, YES_NO_MAX_MENU_ITEM}
        return (
            max_item == YES_NO_MAX_MENU_ITEM
            and isinstance(top_y, int)
            and top_y not in {0, BATTLE_ACTION_MENU_Y}
        )

    def _overworld_has_control(self, state: dict[str, Any]) -> bool:
        safe, _ = self._safe_to_ingame_save(state)
        return safe

    def _menu_ram_snapshot(self, state: dict[str, Any] | None = None) -> dict[str, int | None]:
        pokemon = (state or self.state()).get("pokemon") or {}
        return {
            "top_menu_x": self._label_int(pokemon, "top_menu_x"),
            "top_menu_y": self._label_int(pokemon, "top_menu_y"),
            "max_menu_item": self._label_int(pokemon, "max_menu_item"),
        }

    def _wait_for_overworld_control(self) -> bool:
        """Tick until the player is idle in the overworld, or the wait budget ends."""
        for _ in range(MAX_INGAME_SAVE_READY_POLLS):
            if self.should_stop():
                return False
            if self._overworld_has_control(self.state()):
                return True
            self.sequence([{"type": "wait", "frames": INGAME_SAVE_READY_WAIT_FRAMES}])
        return self._overworld_has_control(self.state())

    def _press_and_wait(self, button: str, frames: int = INGAME_SAVE_MENU_SETTLE_FRAMES) -> None:
        self.press(button)
        self.sequence([{"type": "wait", "frames": frames}])

    def _back_out_to_overworld(self) -> bool:
        """Close leftover menus with B. Never leave START/SAVE open for the model."""
        for _ in range(MAX_INGAME_SAVE_BACKOUT_PRESSES):
            if self.should_stop():
                break
            if self._overworld_has_control(self.state()):
                return True
            self._press_and_wait("B")
        return self._overworld_has_control(self.state())

    def _wait_for_start_menu(self) -> int | None:
        for _ in range(MAX_INGAME_SAVE_POLLS):
            pokemon = self.state().get("pokemon") or {}
            save_index = self._start_menu_save_index(pokemon)
            if save_index is not None:
                return save_index
            self.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])
        return None

    def _move_start_menu_cursor(self, save_index: int) -> bool:
        for _ in range(MAX_INGAME_SAVE_MENU_STEPS):
            pokemon = self.state().get("pokemon") or {}
            if self._start_menu_save_index(pokemon) != save_index:
                return False
            cursor = self._label_int(pokemon, "menu_state")
            if cursor is None:
                return False
            if cursor == save_index:
                return True
            self._press_and_wait("DOWN" if cursor < save_index else "UP")
        pokemon = self.state().get("pokemon") or {}
        return (
            self._start_menu_save_index(pokemon) == save_index
            and self._label_int(pokemon, "menu_state") == save_index
        )

    def _confirm_yes_prompt(self) -> bool:
        for _ in range(MAX_INGAME_SAVE_POLLS):
            pokemon = self.state().get("pokemon") or {}
            if self._yes_no_menu_open(pokemon):
                break
            self.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])
        else:
            return False
        for _ in range(MAX_INGAME_SAVE_MENU_STEPS):
            pokemon = self.state().get("pokemon") or {}
            if not self._yes_no_menu_open(pokemon):
                return False
            cursor = self._label_int(pokemon, "menu_state")
            if cursor == YES_MENU_ITEM:
                self._press_and_wait("A")
                return True
            if cursor is None:
                return False
            self._press_and_wait("UP")
        return False

    def _finish_save_text(self) -> None:
        self.sequence([{"type": "wait", "frames": INGAME_SAVE_WRITE_WAIT_FRAMES}])
        # GameSavedText waits for a button; A dismisses it, then CloseTextDisplay
        # hides the window. A second A is harmless if the first already closed it
        # only when a text box is still up — otherwise skip so we do not talk to
        # an NPC. B is the back-out path if the overworld is not restored.
        state = self.state()
        pokemon = state.get("pokemon") or {}
        if not self._overworld_has_control(state):
            if (self._label_int(pokemon, "font_loaded") or 0) & BIT_FONT_LOADED:
                self._press_and_wait("A", INGAME_SAVE_WRITE_WAIT_FRAMES)
            if not self._overworld_has_control(self.state()):
                self._back_out_to_overworld()

    def _run_ingame_save(self, trigger: str) -> str:
        self.emit("lifecycle", {"status": "ingame_save", "result": "attempt", "trigger": trigger})
        before_state = self.state()
        before_fp = self._sram_fingerprint(before_state)
        observed = self._menu_ram_snapshot(before_state)
        try:
            if not self._wait_for_overworld_control():
                observed = self._menu_ram_snapshot()
                raise RuntimeError("overworld_not_ready")
            save_index = None
            for _ in range(MAX_INGAME_SAVE_START_PRESSES):
                if self.should_stop():
                    raise RuntimeError("stopped")
                if not self._wait_for_overworld_control():
                    observed = self._menu_ram_snapshot()
                    raise RuntimeError("overworld_not_ready")
                self._press_and_wait("START")
                save_index = self._wait_for_start_menu()
                # Capture menu RAM before any back-out so a miss still reports
                # the values the detector actually saw.
                observed = self._menu_ram_snapshot()
                if save_index is not None:
                    break
                # START can land during a door walk or ignore-input window and
                # never open the menu. Close anything that did open, then retry.
                self._back_out_to_overworld()
            if save_index is None:
                raise RuntimeError("start_menu_not_found")
            if not self._move_start_menu_cursor(save_index):
                raise RuntimeError("save_cursor_not_verified")
            pokemon = self.state().get("pokemon") or {}
            if self._label_int(pokemon, "menu_state") != save_index:
                raise RuntimeError("save_item_mismatch")
            self._press_and_wait("A")
            if not self._confirm_yes_prompt():
                raise RuntimeError("yes_prompt_failed")
            # A different-trainer save asks a second YES/NO before writing.
            pokemon = self.state().get("pokemon") or {}
            if self._yes_no_menu_open(pokemon):
                if not self._confirm_yes_prompt():
                    raise RuntimeError("overwrite_prompt_failed")
            self._finish_save_text()
            after = self.state()
            if not self._overworld_has_control(after):
                raise RuntimeError("overworld_not_restored")
            after_fp = self._sram_fingerprint(after)
            if before_fp is None or after_fp is None:
                raise RuntimeError("sram_fingerprint_missing")
            if after_fp == before_fp or not self._sram_valid(after):
                raise RuntimeError("sram_unchanged")
        except Exception as exc:
            if str(exc) != "start_menu_not_found":
                observed = self._menu_ram_snapshot()
            restored = self._back_out_to_overworld()
            result = "failed"
            self.emit(
                "lifecycle",
                {
                    "status": "ingame_save",
                    "result": result,
                    "trigger": trigger,
                    "reason": str(exc),
                    "control_restored": restored,
                    "top_menu_x": observed["top_menu_x"],
                    "top_menu_y": observed["top_menu_y"],
                    "max_menu_item": observed["max_menu_item"],
                },
            )
            return result
        self.emit(
            "lifecycle",
            {"status": "ingame_save", "result": "saved", "trigger": trigger},
        )
        return "saved"

    def _autoplay_ingame_save(self) -> bool:
        """Save Gen 1 progress without an LLM call when a matching battery save is loaded.

        Runs between turns. Interval 0 disables the step. Badge pickups and
        Pokémon Center entries request a save as soon as the overworld is safe.
        """
        interval = self._ingame_save_interval_sec()
        if interval <= 0:
            return False
        if not self._battery_save_configured():
            return False
        state = self.state()
        if not self._battery_save_for_run(state) or not self._gen1_rom_loaded(state):
            return False
        # A shared checkpoint can restore blank cartridge RAM. Saving then would
        # make SRAM valid and let writeback replace the live battery file.
        if not self._sram_valid(state):
            if not self._unsafe_save_logged:
                self.emit(
                    "lifecycle",
                    {"status": "ingame_save", "result": "skipped", "reason": "sram_invalid"},
                )
                self._unsafe_save_logged = True
            return False
        status = state.get("status") or {}
        self._update_ingame_save_triggers(status)
        now = time.monotonic()
        if self._ingame_save_clock is None:
            last, source = self._known_last_ingame_save_unix()
            if last is not None:
                elapsed = max(0.0, time.time() - last)
                self._ingame_save_clock = now - elapsed
                reason = "overdue" if elapsed >= interval else "resume"
                self._log_ingame_save_schedule(reason, elapsed, interval, source)
                if elapsed < interval and not self._pending_event_save:
                    return False
            else:
                self._ingame_save_clock = now
                self._log_ingame_save_schedule("fresh", 0.0, interval, source)
                if not self._pending_event_save:
                    return False
        due = self._pending_event_save or (now - self._ingame_save_clock) >= interval
        if not due:
            return False
        safe, reason = self._safe_to_ingame_save(state)
        if not safe:
            # Door warps and step tails clear within a few dozen frames. Wait
            # here so a Pokecenter entry is not saved on the map-change frame.
            if self._wait_for_overworld_control():
                safe, reason = True, "ok"
            else:
                if not self._unsafe_save_logged:
                    self.emit(
                        "lifecycle",
                        {"status": "ingame_save", "result": "skipped", "reason": reason},
                    )
                    self._unsafe_save_logged = True
                return False
        self._unsafe_save_logged = False
        trigger = "event" if self._pending_event_save else "interval"
        result = self._run_ingame_save(trigger)
        if result == "saved":
            self._ingame_save_clock = time.monotonic()
            self._last_ingame_save_unix = time.time()
            self._pending_event_save = False
            self._commit_durable_memory()
            self._ingame_save_failures = 0
            return True
        # Keep the event/interval due so a mistimed START is retried later,
        # but bound the retries so a stuck menu cannot START every turn.
        self._ingame_save_failures += 1
        if self._ingame_save_failures >= MAX_INGAME_SAVE_FAILURES:
            self._ingame_save_clock = time.monotonic()
            self._pending_event_save = False
            self._ingame_save_failures = 0
        return False

    def _flush_ingame_save_before_exit(self) -> None:
        """Finish a pending badge/center save after the last model turn.

        Journey completion, the turn cap, a stall, and the budget stop all
        return without another `_play_one_turn`. Leftover reward dialogue is
        flushed with the same A-tap cutscene helper, then START→SAVE runs if
        the overworld is safe.
        """
        if self._ingame_save_interval_sec() <= 0 or not self._battery_save_configured():
            return
        for _ in range(MAX_INGAME_SAVE_FLUSH_ROUNDS):
            if self.should_stop():
                return
            self._autoplay_cutscene()
            if self._autoplay_ingame_save():
                return
            safe, _reason = self._safe_to_ingame_save(self.state())
            if safe and not self._pending_event_save:
                return
            self.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])

    def _autoplay_cutscene(self) -> int:
        """Advance scripted scenes without spending LLM calls.

        The agent pauses the emulator while it thinks and turns run back to
        back, so scripted sequences (Oak walking you to the lab, etc.) never
        get frames unless we grant them. While the game holds the input lock
        (wJoyIgnore), tick time forward and tap A to flush dialogue.
        """
        rounds = 0
        for _ in range(20):
            if not self._input_locked():
                break
            self.press("A")
            self.sequence([{"type": "wait", "frames": 180}])
            rounds += 1
        if rounds:
            self.emit("lifecycle", {"status": "cutscene_autoplay", "rounds": rounds})
        return rounds

    def _parse_circuit_breaker(self, raw: Any) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        x, y = raw.get("x"), raw.get("y")
        if not (isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0):
            return None
        map_id = raw.get("map_id")
        if map_id is not None and not isinstance(map_id, int):
            return None
        tx, ty = raw.get("tx"), raw.get("ty")
        if tx is not None and not isinstance(tx, int):
            tx = None
        if ty is not None and not isinstance(ty, int):
            ty = None
        action = raw.get("action")
        if not isinstance(action, str) or not action.strip():
            action = "repeated overworld actions"
        count = raw.get("count")
        if not isinstance(count, int) or count < 1:
            count = 1
        idle = raw.get("idle")
        if not isinstance(idle, int) or idle < 0:
            idle = 0
        map_name = raw.get("map_name")
        return {
            "map_id": map_id if isinstance(map_id, int) else None,
            "map_name": map_name if isinstance(map_name, str) and map_name else None,
            "x": x,
            "y": y,
            "tx": tx if isinstance(tx, int) and tx >= 0 else None,
            "ty": ty if isinstance(ty, int) and ty >= 0 else None,
            "action": action.strip()[:160],
            "count": count,
            "idle": idle,
        }

    def _parse_legacy_breaker_line(self, line: str) -> dict[str, Any] | None:
        match = _LEGACY_BREAKER_AT.search(line)
        if match is None:
            return None
        map_name = match.group(3).strip() if match.group(3) else None
        return {
            "map_id": None,
            "map_name": map_name,
            "x": int(match.group(1)),
            "y": int(match.group(2)),
            "tx": None,
            "ty": None,
            "action": "repeated overworld actions",
            "count": 10,
            "idle": 0,
        }

    def _migrate_legacy_breaker_notes(self) -> None:
        kept: list[str] = []
        found: list[str] = []
        for line in self._notes.splitlines():
            if line.startswith(CIRCUIT_BREAKER_PREFIX):
                found.append(line)
            else:
                kept.append(line)
        if not found:
            return
        self._notes = "\n".join(kept).strip()
        self._note_records = [
            item
            for item in self._note_records
            if not str(item.get("text") or "").startswith(CIRCUIT_BREAKER_PREFIX)
        ]
        self._sync_records_from_notes()
        self._durable_memory_dirty = True
        if self._circuit_breaker_note is not None:
            return
        for line in reversed(found):
            parsed = self._parse_legacy_breaker_line(line)
            if parsed is not None:
                self._circuit_breaker_note = parsed
                return

    def _clear_circuit_breaker(self) -> None:
        if self._circuit_breaker_note is None and not self._breaker_evidence:
            return
        self._circuit_breaker_note = None
        self._breaker_evidence = ""
        self._durable_memory_dirty = True

    def _breaker_map_matches(
        self, breaker: dict[str, Any], map_id: Any, map_name: Any
    ) -> bool:
        recorded_id = breaker.get("map_id")
        if isinstance(recorded_id, int) and isinstance(map_id, int):
            return recorded_id == map_id
        recorded_name = breaker.get("map_name")
        if isinstance(recorded_name, str) and recorded_name and isinstance(map_name, str):
            return recorded_name == map_name
        return True

    def _breaker_in_neighborhood(
        self, breaker: dict[str, Any], x: Any, y: Any
    ) -> bool:
        if not (isinstance(x, int) and isinstance(y, int)):
            return True
        return (
            abs(x - int(breaker["x"])) + abs(y - int(breaker["y"]))
            <= CIRCUIT_BREAKER_NEIGHBORHOOD
        )

    def _last_breaker_action(self) -> tuple[str, int | None, int | None]:
        last = self._last_tool
        if not last:
            return "repeated overworld actions", None, None
        name = str(last.get("name") or "")
        args = last.get("args") if isinstance(last.get("args"), dict) else {}
        result = last.get("result") if isinstance(last.get("result"), dict) else {}
        summary = self._history_action_summary(
            [{"tool": name, "args": args, "result": result}]
        )
        tx = ty = None
        if name == "goto":
            raw_x, raw_y = args.get("x"), args.get("y")
            if isinstance(raw_x, int) and isinstance(raw_y, int):
                tx, ty = raw_x, raw_y
        if name == "note":
            return "repeated overworld actions", None, None
        if result.get("moved") is True or result.get("arrived") is True:
            # A successful step is not the stall. Keep the target if this was goto.
            return "repeated overworld actions", tx, ty
        return (summary or name or "repeated overworld actions"), tx, ty

    def _sync_circuit_breaker(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        *,
        count_idle: bool = True,
    ) -> dict[str, Any] | None:
        """Drop a breaker observation that live game state has made obsolete.

        Hold through battle, dialogue, menus, cutscenes, and warps so the note
        cannot flap off and on while the same stall is still in progress. Clear
        when the player leaves the recorded map, walks outside the loop
        neighborhood, or spends CIRCUIT_BREAKER_IDLE_TURNS settled overworld
        observations nearby without that hover loop still being active.
        """
        self._migrate_legacy_breaker_notes()
        breaker = self._circuit_breaker_note
        if breaker is None:
            return None
        map_id = status.get("map_id")
        map_name = status.get("map_name")
        if not self._breaker_map_matches(breaker, map_id, map_name):
            self._clear_circuit_breaker()
            return None
        warping = self._warp_in_progress()
        if (
            not warping
            and isinstance(x, int)
            and isinstance(y, int)
            and not self._breaker_in_neighborhood(breaker, x, y)
        ):
            self._clear_circuit_breaker()
            return None
        if warping or status.get("battle") or self._loop_count_paused(status):
            return breaker
        if self._loop_streak > 0 and self._breaker_in_neighborhood(breaker, x, y):
            if breaker.get("idle"):
                breaker["idle"] = 0
                self._durable_memory_dirty = True
            return breaker
        if not count_idle:
            return breaker
        idle = int(breaker.get("idle") or 0) + 1
        breaker["idle"] = idle
        self._durable_memory_dirty = True
        if idle >= CIRCUIT_BREAKER_IDLE_TURNS:
            self._clear_circuit_breaker()
            return None
        return breaker

    def _format_circuit_breaker(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        breaker = self._sync_circuit_breaker(status, x, y)
        if breaker is None:
            return ""
        place = (
            f"map {breaker['map_id']}"
            if isinstance(breaker.get("map_id"), int)
            else (breaker.get("map_name") or "unknown map")
        )
        line = (
            f"{CIRCUIT_BREAKER_PREFIX} {place} ({breaker['x']},{breaker['y']})"
        )
        if isinstance(breaker.get("tx"), int) and isinstance(breaker.get("ty"), int):
            line += f" target ({breaker['tx']},{breaker['ty']})"
        action = breaker.get("action") or "repeated overworld actions"
        count = int(breaker.get("count") or 1)
        return f"{line} | action: {action} | count: {count}"

    def _sync_breaker_after_action(self, result: dict[str, Any]) -> None:
        if self._circuit_breaker_note is None:
            return
        if result.get("entered_new_map"):
            self._clear_circuit_breaker()
            return
        status = self._status()
        x, y = self._position(status)
        self._sync_circuit_breaker(status, x, y, count_idle=False)

    def _circuit_breaker(self, status: dict[str, Any]) -> bool:
        """When the agent has looped for a long stretch, wipe parroting history
        and keep a scoped factual observation plus a deterministic evidence summary."""
        if self._loop_streak < 10:
            return False
        if status.get("battle") or self._loop_count_paused(status):
            return False
        state = self.state()
        pokemon = state.get("pokemon") or {}
        x, y = pokemon.get("x"), pokemon.get("y")
        position = f"({x},{y}) on {status.get('map_name')}"
        action, tx, ty = self._last_breaker_action()
        streak = max(int(self._loop_streak), 1)
        existing = self._circuit_breaker_note
        count = streak
        if (
            existing is not None
            and self._breaker_map_matches(
                existing, status.get("map_id"), status.get("map_name")
            )
            and self._breaker_in_neighborhood(existing, x, y)
            and existing.get("action") == action
            and existing.get("tx") == tx
            and existing.get("ty") == ty
        ):
            count = int(existing.get("count") or 0) + streak
        record = {
            "map_id": status.get("map_id") if isinstance(status.get("map_id"), int) else None,
            "map_name": status.get("map_name")
            if isinstance(status.get("map_name"), str)
            else None,
            "x": x if isinstance(x, int) else 0,
            "y": y if isinstance(y, int) else 0,
            "tx": tx,
            "ty": ty,
            "action": action,
            "count": count,
            "idle": 0,
        }
        if not (isinstance(x, int) and isinstance(y, int)):
            record = None
        evidence = self._breaker_evidence_summary(status)
        with self._lock:
            self._history = [self._history[0]] if self._history else []
            self._migrate_legacy_breaker_notes()
            # Keep every unrelated note. The breaker observation is separate
            # from the scratchpad so note() cannot truncate or revive it.
            self._circuit_breaker_note = record
            self._breaker_evidence = evidence
            self._durable_memory_dirty = True
        self._loop_streak = 0
        self.emit("lifecycle", {"status": "circuit_breaker", "position": position})
        return True

    def _breaker_evidence_summary(self, status: dict[str, Any]) -> str:
        current = self._current_objective_key(status)
        completed = self._last_completed_objective or (
            self._meta.state.reached[-1] if self._meta.state.reached else "none"
        )
        counts: dict[str, int] = {}
        for action in self._recent_actions:
            counts[action] = counts.get(action, 0) + 1
        if counts:
            ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            pattern = "; ".join(f"{name} x{count}" for name, count in ranked[:4])
        else:
            action, _, _ = self._last_breaker_action()
            pattern = f"{action} x{max(int(self._loop_streak), 1)}"
        coords = [
            (px, py)
            for _map, px, py in self._recent_positions
            if isinstance(px, int) and isinstance(py, int)
        ]
        if coords:
            unique = len(set(coords))
            xs = [item[0] for item in coords]
            ys = [item[1] for item in coords]
            spread = (
                f"{unique} tiles, x {min(xs)}-{max(xs)}, y {min(ys)}-{max(ys)}"
            )
        else:
            spread = "unknown"
        archived = self._archived_note_count()
        archived_bit = (
            f"stale notes archived: {archived}"
            if archived
            else "stale notes archived: none"
        )
        map_name = status.get("map_name") or status.get("map_id") or "unknown"
        return (
            "BREAKER EVIDENCE: "
            f"current objective: {current}; "
            f"last completed objective: {completed}; "
            f"repeated actions: {pattern}; "
            f"position spread: {spread} on {map_name}; "
            f"{archived_bit}"
        )

    def _recover_lab_softlock(self) -> bool:
        """Escape Oak's-lab rival-cutscene softlocks via clean post-starter states.

        Starter pickup can leave the player frozen in Oak's lab with NO standard lock
        flag set (so cutscene autoplay can't see it) — the player is sealed in and no
        move/A helps. When we've been frozen on one tile in Oak's lab with a starter for
        several turns, jump to that ROM's shared post-starter checkpoint.
        """
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        xy = (status.get("map_id"), pokemon.get("x"), pokemon.get("y"))
        if xy == self._frozen_xy:
            self._frozen_turns += 1
        else:
            self._frozen_xy = xy
            self._frozen_turns = 0
        # Only the first starter/rival sequence. A later Oak visit (parcel, National
        # Dex, Champion) can sit still in the same lab; reloading the shared
        # post-starter state would replace the live campaign.
        if status.get("badges") or status.get("champion"):
            return False
        past_starter = {
            "viridian-city",
            "deliver-parcel",
            "route-2",
            "viridian-forest",
            "pewter-city",
            "ready-for-gym",
            "pewter-gym",
            "boulder-badge",
        }
        if any(key in past_starter or key in POST_BOULDER_KEYS for key in self._meta.state.reached):
            return False
        map_id = status.get("map_id")
        state_name_by_lab = {
            40: "post-starter",  # Gen 1 Oak's Lab
            1027: "post-starter-pokefirered",  # FRLG Oak's Lab
        }
        state_name = state_name_by_lab.get(map_id) if isinstance(map_id, int) else None
        has_starter = any((m.get("level") or 0) >= 1 for m in (status.get("party") or []))
        if self._frozen_turns >= 6 and state_name and has_starter:
            try:
                self.load_state(state_name)
                if isinstance(map_id, int):
                    self._walls.pop(map_id, None)  # stale walls from the sealed state
                    self._object_blockers.pop(map_id, None)
                self._frozen_turns = 0
                self._frozen_xy = None
                self.emit("lifecycle", {"status": "lab_softlock_skip", "via": state_name})
                return True
            except Exception as exc:
                self.emit("warning", {"message": f"lab softlock skip failed: {exc}"})
        return False

    def _advance_frlg_oak_scene(self) -> bool:
        """Deterministically trigger FRLG Oak's route-block scene from Pallet.

        At Pallet's north approach the game wants A/dialogue advancement before
        transferring the player to Oak's lab. Weak models often keep trying movement
        from the blocked tile, so handle this scripted transition without spending more
        turns on navigation guesses.
        """
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        if status.get("map_id") != 768 or (pokemon.get("x"), pokemon.get("y")) != (12, 1):
            return False
        if any((m.get("level") or 0) >= 1 for m in (status.get("party") or [])):
            return False

        for presses in range(1, 41):
            self.press("A")
            self.sequence([{"type": "wait", "frames": 240}])
            if self._status().get("map_id") == 1027:
                try:
                    self.load_state("post-starter-pokefirered")
                    self.emit(
                        "lifecycle",
                        {
                            "status": "frlg_oak_scene_autoplay",
                            "presses": presses,
                            "via": "post-starter-pokefirered",
                        },
                    )
                except Exception as exc:
                    self.emit("warning", {"message": f"FRLG post-starter skip failed: {exc}"})
                return True
        return False

    def _step_off_frlg_pallet_door(self) -> bool:
        """Move off FRLG's exterior player-house warp before planning across Pallet."""
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        if status.get("map_id") != 768 or (pokemon.get("x"), pokemon.get("y")) != (6, 7):
            return False
        if any((m.get("level") or 0) >= 1 for m in (status.get("party") or [])):
            return False
        self.press("RIGHT")
        self.sequence([{"type": "wait", "frames": MOVE_SETTLE_FRAMES}])
        self.emit("lifecycle", {"status": "frlg_step_off_pallet_door"})
        return True

    def _finish_frlg_lab_departure(self) -> bool:
        """Clear FRLG's rival scene and leave Oak's lab after the starter.

        The post-starter checkpoint exists specifically to skip the fragile Oak/starter
        sequence. Older/local copies can still land inside the lab before Blue's rival
        battle has fully resolved: the player has Squirtle, but walking toward the exit
        triggers dialogue that is not exposed as a battle/lock flag. Only run this while
        the route-1 milestone is active, so later parcel delivery visits to Oak's lab stay
        under model control.
        """
        current = self._meta.current_milestone()
        if current is None or current.key != "route-1":
            return False
        status = self._status()
        if status.get("map_id") != 1027:
            return False
        if not any((m.get("level") or 0) >= 1 for m in (status.get("party") or [])):
            return False

        before_map = status.get("map_id")
        self._tool_goto(6, 12)
        status = self._status()
        if status.get("map_id") == before_map:
            # If Blue intercepted us at (6,8), A-only clears the dialogue and starter
            # fight. FRLG battle status is not reliably visible during this scripted
            # sequence, so use the same deterministic input that live probing confirmed.
            for _ in range(120):
                self.press("A")
                self.sequence([{"type": "wait", "frames": 240}])

            for _ in range(6):
                if self._status().get("map_id") != before_map:
                    break
                self._single_step("DOWN", before_map)

        after = self._status()
        if after.get("map_id") != before_map:
            if isinstance(before_map, int):
                self._walls.pop(before_map, None)
                self._object_blockers.pop(before_map, None)
            self.emit(
                "lifecycle",
                {
                    "status": "frlg_lab_departure",
                    "from": before_map,
                    "to": after.get("map_id"),
                },
            )
            return True
        return False

    def _enter_frlg_route1_from_pallet(self) -> bool:
        """Handle FRLG Pallet's scripted north edge after the starter.

        The north approach has a one-time Sign Lady coordinate script at (13,2). It can
        leave the player with dialogue open but no exposed battle/lock flag, which makes
        movement attempts look like walls. Route this fixed transition deterministically
        while the route-1 milestone is active.
        """
        current = self._meta.current_milestone()
        if current is None or current.key != "route-1":
            return False
        status = self._status()
        if status.get("map_id") != 768:
            return False
        if not any((m.get("level") or 0) >= 1 for m in (status.get("party") or [])):
            return False

        before_map = status.get("map_id")
        self._tool_goto(12, 1)
        if self._status().get("map_id") == before_map:
            for _ in range(20):
                self.press("A")
                self.sequence([{"type": "wait", "frames": 160}])
            for _ in range(5):
                if self._status().get("map_id") != before_map:
                    break
                self._single_step("UP", before_map)

        after = self._status()
        if after.get("map_id") != before_map:
            if isinstance(before_map, int):
                self._walls.pop(before_map, None)
                self._object_blockers.pop(before_map, None)
            self.emit(
                "lifecycle",
                {
                    "status": "frlg_route1_entry",
                    "from": before_map,
                    "to": after.get("map_id"),
                },
            )
            return True
        return False

    def _note_objective_error(self, objective: Any) -> None:
        guidance = self._meta.guidance
        error = guidance.error or "objective_error"
        if guidance.logged_error == error:
            return
        guidance.logged_error = error
        self._emit_safe("objective_error", {
            "error": error, "objective": objective.key if objective else None,
            "tier": guidance.tier, "objective_turns": guidance.objective_turns,
            "exploration_turns": guidance.exploration_turns,
        })

    def _tick_objective(self, status: dict[str, Any], pokemon: dict[str, Any]) -> None:
        guidance = self._meta.guidance
        hint = (
            guidance.key, guidance.exploration_turns, guidance.objective_turns, guidance.tier,
            guidance.last_objective, guidance._epoch, guidance._seen_bits, set(guidance._advances),
        )
        try:
            objective = self._meta.objective(status, set(self._world))
            if guidance.error:
                self._note_objective_error(objective)
                return
            guidance.logged_error = None
            if objective is not None:
                # Battle wipes and the healing animation can precede other input locks.
                paused = (
                    self._loop_count_paused(status, pokemon) or self._warp_in_progress(pokemon)
                    or pokemon.get("sprites_enabled") == 0xFF
                )
                self.emit("objective", guidance.tick(objective, objective.bits, self._route_epoch, paused))
        except Exception as exc:
            (
                guidance.key, guidance.exploration_turns, guidance.objective_turns, guidance.tier,
                guidance.last_objective, guidance._epoch, guidance._seen_bits, advances,
            ) = hint
            guidance._advances = advances
            guidance.error = type(exc).__name__
            self._note_objective_error(guidance.last_objective)

    def _play_one_turn(self) -> bool:
        """Run one agent turn. False when an LLM failure skipped the decision (not gameplay)."""
        if self._recover_lab_softlock():
            return True
        if self._step_off_frlg_pallet_door():
            return True
        if self._advance_frlg_oak_scene():
            return True
        if self._finish_frlg_lab_departure():
            return True
        if self._enter_frlg_route1_from_pallet():
            return True
        self._autoplay_continue_save()
        self._maybe_restore_durable_memory()
        self._maybe_commit_boot_snapshot()
        # Keep the model off the title/main menu while a battery save is waiting
        # to Continue. A DOWN here would highlight NEW GAME.
        if (
            not self._continue_boot_done
            and self._battery_save_for_run()
            and self._status().get("game_started") is False
        ):
            return True
        self._autoplay_cutscene()
        # Deterministic START→SAVE between turns. Never runs inside a model
        # tool call, so a multi-step goto/move/battle_move is not interrupted.
        self._autoplay_ingame_save()
        # Let any in-flight overworld transition (a map-change fade, the tail of a
        # step animation) finish before we screenshot. Otherwise the agent pauses
        # mid-fade and both the model's observation image AND the live spectator
        # view catch a black transition frame. Skipped in battle so we don't tick
        # past attack/HP animations the agent needs to read.
        if not self._status().get("battle"):
            self.sequence([{"type": "wait", "frames": 12}])
        # Human-in-the-loop: show a POSTed steer on this decision, then keep it
        # as an aged hint until the objective changes or the turn budget expires.
        steer = self.take_steering()
        if steer:
            self.emit("steering", {"message": " | ".join(steer)})
        self._memory_turn = int(self._memory_turn or 0) + 1
        state = self.state()
        status = state.get("status") or {}
        self._update_world(status)
        self._record_tile_visit(status)
        self._tick_objective(status, state.get("pokemon") or {})
        objective_key = self._current_objective_key(status)
        self._sync_memory_lifecycle(objective_key, status)
        if steer:
            self._accept_steer(steer, objective_key)
        observation = self._observation_text(status, steer=steer)
        if self._circuit_breaker(status):
            # Context was wiped — rebuild the observation with the fresh notes.
            observation = self._observation_text(status, steer=steer)
        png = self.screenshot_bytes()
        observation_payload = {"text": observation}
        observation_payload.update(self._perception_log_fields(status))
        self.emit("observation", observation_payload)

        user_msg: dict[str, Any] = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(png).decode()}"}},
                {"type": "text", "text": observation + "\n\nCall exactly one tool."},
            ],
        }
        with self._lock:
            messages: list[dict[str, Any]] = sanitize_chat_messages(self._history + [user_msg])

        model = self._meta.model()
        actions: list[dict[str, Any]] = []
        last_response = None
        llm_failed = False
        truncation_retried = False
        completion_cap = max_completion_tokens_from_env()
        for _ in range(MAX_TOOL_CALLS_PER_TURN):
            if self.should_stop():
                break
            try:
                response = self._llm.chat(
                    messages,
                    model=model,
                    tools=TOOLS,
                    tool_choice="auto",
                    **gym_completion_kwargs(model),
                )
            except LLMCancelledError:
                llm_failed = True
                break
            except LLMResponseParseError as exc:
                self.emit("llm_parse_error", exc.to_payload())
                llm_failed = True
                break
            except LLMCallError as exc:
                self.emit("llm_error", exc.to_payload())
                # Keep the agent loop alive for long streams (e.g. Mistral): skip the turn.
                llm_failed = True
                break
            last_response = response
            self._run_cost += response.cost_usd
            raw_msg = response.raw_response.choices[0].message
            tool_calls = raw_msg.tool_calls or []
            self.emit("llm_call", {
                "provider": response.provider,
                "model": response.model,
                "messages": _strip_image_urls(messages[-2:]),
                "response": {
                    "content": response.content,
                    "tool_calls": [
                        {"name": tc.function.name, "arguments": tc.function.arguments}
                        for tc in tool_calls
                    ],
                    "reasoning": response.reasoning,
                },
                "usage": {
                    **response.usage,
                    "latency_ms": response.latency_ms,
                    "cost_usd": response.cost_usd,
                    "run_cost_usd": self._run_cost,
                },
            })
            if not tool_calls:
                # Some models emit the call as text instead of a structured tool_call.
                # Recover it so the turn isn't wasted (the qwen failure mode).
                parsed = parse_text_tool_call(response.content)
                if parsed is not None:
                    name, args = parsed
                    result = self._execute_tool(name, args)
                    actions.append({"tool": name, "args": args, "result": result, "via": "text"})
                    break
                if actions:
                    break
                # Mistral 400s if an assistant message has neither content nor tool_calls.
                raw_content = getattr(raw_msg, "content", None)
                if assistant_content_present(raw_content):
                    messages.append({
                        "role": "assistant",
                        "content": _replay_assistant_content(raw_content),
                    })
                elif assistant_content_present(response.content):
                    messages.append({"role": "assistant", "content": response.content})
                hit_cap = completion_hit_cap(response, completion_cap)
                if hit_cap:
                    self.emit(
                        "llm_truncated",
                        {
                            "finish_reason": response.finish_reason,
                            "completion_tokens": response.usage.get("completion_tokens"),
                            "max_tokens": completion_cap,
                            "had_tool_call": False,
                        },
                    )
                if hit_cap and not truncation_retried:
                    truncation_retried = True
                    messages.append({
                        "role": "user",
                        "content": TRUNCATION_RETRY_PROMPT,
                    })
                    messages = sanitize_chat_messages(messages)
                    self.emit(
                        "llm_truncation_retry",
                        {
                            "max_tokens": completion_cap,
                            "prompt": TRUNCATION_RETRY_PROMPT,
                        },
                    )
                    continue
                messages.append({
                    "role": "user",
                    "content": "Nothing happened — you must call exactly one tool.",
                })
                messages = sanitize_chat_messages(messages)
                continue

            messages.append({
                "role": "assistant",
                "content": _replay_assistant_content(raw_msg.content),
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ],
            })
            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._execute_tool(tc.function.name, args)
                actions.append({"tool": tc.function.name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
            # One tool round per turn is the contract; stop after executing them.
            break

        summary = self._history_action_summary(actions)
        self.emit("actions", {"tool_calls": actions, "summary": summary})
        overlay_reasoning = None
        if llm_failed:
            overlay_reasoning = "chonk is thinking..."
        elif last_response is not None:
            overlay_reasoning = getattr(last_response, "reasoning", None)
        # History and the HUD must describe where the turn ended, not where it started.
        after_status = self._status()
        after_xy = self.state().get("pokemon") or {}
        # Record before milestone checkpoints and cartridge autosave serialize.
        self._record_recent_events(after_status, after_xy.get("x"), after_xy.get("y"))
        self._write_overlay_status(after_status, last_response, summary, reasoning=overlay_reasoning)

        # Cross-turn history: live post-action location + action outcome.
        # Tool results are not replayed next turn, so the summary has to keep
        # the map change; the brief has to use one snapshot, not a stale map
        # name with the post-warp tile.
        with self._lock:
            if len(self._history) >= 2 and isinstance(self._history[-1].get("content"), list):
                self._history[-1]["content"] = [
                    {k: v for k, v in b.items() if k != "cache_control"}
                    for b in self._history[-1]["content"]
                    if isinstance(b, dict)
                ]
            self._history.append({"role": "user", "content": self._observation_brief(after_status)})
            self._history.append(gym_history_assistant_message(summary))
            max_msgs = 1 + MAX_HISTORY_TURNS * 2
            if len(self._history) > max_msgs:
                self._history = [self._history[0]] + self._history[-(MAX_HISTORY_TURNS * 2):]
            self._history = sanitize_chat_messages(self._history)

        return not llm_failed

    def _write_overlay_status(
        self,
        status: dict[str, Any],
        response: Any,
        summary: str,
        reasoning: str | None = None,
    ) -> None:
        from pathlib import Path

        from env.frame_sink import write_stream_status

        path_raw = os.environ.get("POKEMON_STREAM_STATUS_PATH", "").strip()
        if not path_raw:
            return
        party = status.get("party") or []
        write_stream_status(
            Path(path_raw),
            {
                "location": status.get("map_name"),
                "map_id": status.get("map_id"),
                "badges": status.get("badges") or [],
                "party_hp": [
                    {
                        "name": mon.get("nickname"),
                        "hp": mon.get("hp"),
                        "max_hp": mon.get("max_hp"),
                        "level": mon.get("level"),
                    }
                    for mon in party
                ],
                "action": summary,
                "reasoning": reasoning
                if reasoning is not None
                else (getattr(response, "reasoning", None) if response else None),
                "goal": self._overlay_goal(status),
                "model": getattr(response, "model", None) if response else self._meta.model(),
            },
        )

    def _overlay_goal(self, status: dict[str, Any]) -> str:
        objective = self._meta.objective(status, set(self._world))
        if objective is not None:
            return objective.step.title
        if self._meta.guidance.error:
            return "Beat the Champion"
        milestone = self._meta.current_milestone(status)
        if milestone is None:
            return "Champion"
        return milestone.label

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

    @staticmethod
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


if __name__ == "__main__":
    GymAgent().serve()
