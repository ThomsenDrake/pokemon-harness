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
import re
import threading
import time
from typing import Any, Mapping

from dotenv import load_dotenv

from env.sprites_gen1 import MAX_VISIBLE_OBJECTS, adjacent_direction, sprite_label
from env.text_gen1 import (
    classify_control,
    facing_name,
    in_front_target,
    text_box_open,
)
from harness import PokemonAgent
from harness.actions.navigation import (
    BIT_TRAINER_BATTLE,
    MAX_WARP_SETTLE_POLLS,
    MOVE_SETTLE_FRAMES,
    TURN_FRAMES,
    WARP_SETTLE_POLL_FRAMES,
    WARP_SETTLE_STABLE_READS,
    WARP_SETTLE_STABLE_READS_NO_FLAGS,
    NavigationController,
    NavigationEnv,
)
from harness.actions.pathfinding import (
    CONNECTION_OUT as _CONNECTION_OUT,
    MAX_UNEXPLORED_EDGES,
    astar,
    bg_pc_tile,
    blocked_by_object,
    collision_constraints,
    connection_edge_tiles,
    is_exit_near,
    listed_exit_tiles,
    live_objects,
    object_on_tile,
    occupied_object_tiles,
    reachable_tiles,
    search_box as _search_box,
    solid_goto_tile,
    source_warp_tile,
    unexplored_edges,
    walk_steps as _walk_steps,
    warp_tiles,
)
from harness.actions.battle import (
    BATTLE_ACTION_MENU_RIGHT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_BACK_OUT_PHASES,
    BATTLE_CHOICE_PHASES,
    BATTLE_FORGET_MENU_X,
    BATTLE_FORGET_MENU_Y,
    BATTLE_ITEM_MENU_X,
    BATTLE_ITEM_MENU_Y,
    BATTLE_LEARN_MENU_X,
    BATTLE_LEARN_MENU_Y,
    BATTLE_MENU_SETTLE_FRAMES,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_PARTY_MENU_X,
    BATTLE_PARTY_MENU_Y,
    BATTLE_SAFARI_MENU_LEFT_X,
    BATTLE_SAFARI_MENU_RIGHT_X,
    BATTLE_TRANSITIONAL_PHASES,
    MAX_BATTLE_MENU_POLLS,
    MAX_BATTLE_MOVE_ATTEMPTS,
    MAX_BATTLE_MOVE_CURSOR_STEPS,
    MAX_BATTLE_RESOLVE_POLLS,
    PAD_A,
    PAD_B,
    STRUGGLE_MOVE_ID,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
    TWO_OPTION_CHOSE_FIRST,
    TWO_OPTION_CHOSE_SECOND,
    BattleController,
    BattleEnv,
    money_halved,
    party_all_fainted,
    party_fully_healed,
    party_has_living,
    real_party,
    two_option_menu_ready,
)
from harness.config import HarnessConfig, build_run_manifest, file_sha256
from harness.durable_memory import (
    DEFAULT_MEMORY_INTERVAL_SEC,
    atomic_write_json,
    durable_payload,
    history_from_payload,
    identity_from_status,
    identity_ready,
    live_memory_path,
    load_memory_file,
    memory_mismatch_reason,
    memory_path_for_config,
    play_time_minutes,
    rom_stem,
)
from harness.memory.diagnostics import (
    CIRCUIT_BREAKER_IDLE_TURNS,
    CIRCUIT_BREAKER_NEIGHBORHOOD,
    CIRCUIT_BREAKER_PREFIX,
    LEGACY_BREAKER_AT as _LEGACY_BREAKER_AT,
    MAX_RECENT_ACTIONS,
    ROUTE_LOOP_CYCLE_MAX,
    ROUTE_LOOP_CYCLE_MIN,
    ROUTE_LOOP_CYCLE_REPEATS,
    ROUTE_LOOP_HISTORY,
    ROUTE_LOOP_IDLE_TURNS,
    ROUTE_LOOP_PINGPONG_TRIPS,
    ROUTE_LOOP_PREFIX,
    ROUTE_LOOP_WINDOW,
    DiagnosticsEnv,
    LoopDiagnostics,
    breaker_in_neighborhood,
    breaker_map_matches,
    parse_circuit_breaker,
    parse_legacy_breaker_line,
    parse_map_transitions,
    parse_route_loop_note,
    turn_span,
)
from harness.memory.working import (
    DEFAULT_STEER_MAX_TURNS,
    HUMAN_NOTE_PREFIX,
    MAX_NOTES_CHARS,
    OBJECTIVE_GENERIC_WORDS as _OBJECTIVE_GENERIC_WORDS,
    OBJECTIVE_KEY_ORDER as _OBJECTIVE_KEY_ORDER,
    OBJECTIVE_STOPWORDS as _OBJECTIVE_STOPWORDS,
    WorkingMemory,
    WorkingMemoryEnv,
    normalize_note_text,
    normalize_objective_text as _normalize_objective_text,
    objective_text_has_phrase as _objective_text_has_phrase,
    parse_note_records,
    parse_one_note_record,
    parse_steer_hint,
    realign_active_records,
    record_has_stamp,
    record_is_archived,
    record_is_legacy,
    records_from_notes_blob,
    validate_note_index,
)
from harness.memory.world import (
    DELTA as _DELTA,
    MAX_FAILED_GOTO_LINES,
    MAX_FAILED_GOTOS,
    MAX_WALLS_PER_MAP,
    WorldMemory,
    destination_from_hops,
    encode_failed_gotos,
    encode_object_blockers,
    encode_tiles,
    failed_goto_age,
    parse_failed_gotos,
    parse_object_blockers,
    parse_pending_goto,
    parse_tile_coord,
    parse_tiles,
    parse_warps,
    purge_boxed_tiles,
    step_destination,
)
from harness.examples.gym_agent_observation import (
    _format_bag_line,
    _format_moves,
    _story_progress_line,
    _strip_image_urls,
    parse_text_tool_call,
)
from harness.examples.gym_agent_observation import (
    _goto_history_outcome as _goto_history_outcome_impl,
    _history_action_summary as _history_action_summary_impl,
    _observation_brief as _observation_brief_impl,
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
    provider_from_env,
    resolve_agent_model,
    sanitize_chat_messages,
)
from harness.meta import (
    FRLG_MILESTONES,
    MetaConfig,
    MetaHarness,
    default_escalation_model,
)
from harness.runtime.autoplay import (
    AUTO_SAVE_HINT,
    BIT_DISABLE_JOYPAD,
    BIT_EXITING_DOOR,
    BIT_FONT_LOADED,
    BIT_FORCED_WARP,
    BIT_ON_DUNGEON_WARP,
    BIT_SCRIPTED_MOVEMENT_STATE,
    BIT_SCRIPTED_NPC_MOVEMENT,
    BIT_STANDING_ON_DOOR,
    BIT_WARP_FROM_CUR_SCRIPT,
    DEFAULT_INGAME_SAVE_INTERVAL_SEC,
    SAVE_MENU_HINT,
    START_MENU_MAX_DEX,
    START_MENU_MAX_NO_DEX,
    START_MENU_SAVE_DEX,
    START_MENU_SAVE_NO_DEX,
    START_MENU_TOP_X,
    START_MENU_TOP_Y,
    WARP_STATUS_FLAGS6,
    WINDOW_HIDDEN_Y,
    YES_NO_MAX_MENU_ITEM,
    YES_NO_TOP_X,
    YES_NO_TOP_Y,
    AutoplayController,
    AutoplayEnv,
    gen1_rom_loaded,
    label_int,
    safe_to_ingame_save,
    start_menu_save_index,
    yes_no_menu_open,
)
from harness.runtime.legacy_skips import LegacySkips, LegacySkipsEnv

load_dotenv()

MAX_TOOL_CALLS_PER_TURN = 6
MAX_HISTORY_TURNS = 10


def _gym_budget_usd() -> float:
    start = resolve_agent_model()
    return budget_usd_for_models(start, default_escalation_model(start))


def __getattr__(name: str) -> Any:
    if name == "BUDGET_USD":
        return _gym_budget_usd()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MAX_RECENT_EVENTS = 8
MAX_RECENT_EVENT_CHARS = 160
RECENT_EVENT_RECENT_COUNT = 3
TRUNCATION_RETRY_PROMPT = "The previous reply hit the length cap. Call exactly one tool now."
MAX_RECENT_INTERACTIONS = 8
MAX_SHOWN_INTERACTIONS = 4
INTERACTION_REPEAT_TIERS = (2, 3, 5, 8)
_TILE_IN_FRONT = re.compile(r"^tile \(\d+,\d+\)$")
_IN_FRONT_AT = re.compile(r"^(.*) at \((-?\d+),(-?\d+)\)$")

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


def _cached(text: str) -> dict[str, Any]:
    return gym_system_message(text)


def _sprite_observation_label(obj: dict[str, Any]) -> str:
    name = obj.get("sprite_name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    sprite_id = obj.get("sprite_id")
    if isinstance(sprite_id, int):
        return sprite_label(sprite_id)
    return "object"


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


class _GymModelDescriptor:
    def __get__(self, instance: GymAgent | None, owner: type[GymAgent]) -> str:
        if instance is None:
            return resolve_agent_model()
        return instance._config.resolved_model()


class GymAgent(PokemonAgent):
    name = "Gym Agent"
    model: Any = _GymModelDescriptor()

    def __init__(self, *, config: HarnessConfig | None = None, **kwargs: Any) -> None:
        resolved_config = config if config is not None else HarnessConfig.from_env()
        super().__init__(config=resolved_config, **kwargs)
        self._config: HarnessConfig = resolved_config
        self._llm = LLMClient(
            provider_from_env(config=resolved_config),
            config=resolved_config,
            cancel_fn=self.should_stop,
        )
        self._lock = threading.Lock()
        self._history: list[dict[str, Any]] = []
        self._working_memory = WorkingMemory(
            WorkingMemoryEnv(
                current_objective_key=self._current_objective_key,
                guidance_mode=lambda: getattr(self._meta.config, "guidance_mode", "walkthrough"),
                milestone_definitions=lambda: getattr(
                    getattr(self._meta, "milestones", None),
                    "definitions",
                    getattr(self._meta, "milestones", None),
                ),
                steer_max_turns=lambda: self._config.steer_max_turns,
                allow_human_steer=lambda: self._config.allow_human_steer,
                emit_safe=lambda event_type, payload: self._emit_safe(event_type, payload),
                on_dirty=self._mark_durable_dirty,
                steer_age=lambda hint: self._steer_age(hint),
            )
        )
        self._world_memory = WorldMemory(on_dirty=self._mark_durable_dirty)
        self._diagnostics = LoopDiagnostics(
            DiagnosticsEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                position=lambda st: self._position(st),
                turn_counter=lambda: int(self._turn_counter or 0),
                script_holds_movement=lambda pokemon=None: self._script_holds_movement(pokemon),
                text_box_holds_control=lambda pokemon=None: self._text_box_holds_control(pokemon),
                warp_in_progress=lambda pokemon=None: self._warp_in_progress(pokemon),
                history_action_summary=lambda actions: self._history_action_summary(actions),
                current_objective_key=self._current_objective_key,
                last_completed_objective=lambda: self._working_memory.last_completed_objective,
                reached_milestones=lambda: list(self._meta.state.reached),
                archived_note_count=lambda: self._archived_note_count(),
                guidance_mode=lambda: getattr(self._meta.config, "guidance_mode", "walkthrough"),
                migrate_legacy_notes=lambda: self._working_memory.strip_prefixed_notes(
                    CIRCUIT_BREAKER_PREFIX
                ),
                on_breaker_commit=self._commit_circuit_breaker,
                emit=lambda event_type, payload: self.emit(event_type, payload),
                on_dirty=self._mark_durable_dirty,
            )
        )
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
        self._run_cost = 0.0
        self._max_turns = resolved_config.max_turns
        self._stall_turns = resolved_config.stall_turns
        self._last_ms_count = 0
        self._stall_base_turn = 0
        self._nav = NavigationController(
            self._world_memory,
            NavigationEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                position=lambda st: self._position(st),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                should_stop=lambda: self.should_stop(),
                turn_toward=lambda direction: self._turn_toward(direction),
                emit_safe=lambda event_type, payload: self._emit_safe(event_type, payload),
                input_locked=lambda pokemon=None: self._input_locked(pokemon),
                failed_goto_clock=lambda: self._failed_goto_clock(),
                on_discovery=lambda: self._mark_route_discovery(),
                on_warp_recorded=self._on_warp_recorded,
                on_tile_visited=self._on_tile_visited,
                map_transitions=lambda: self._map_transitions,
                objective_targets_current_map=lambda st: self._objective_targets_current_map(st),
                suppress_interact_nudge=lambda after, map_id, tx, ty: self._last_empty_interaction_matches(
                    map_id, tx, ty, self._identity_at_tile(after, tx, ty)
                ),
                collision_constraints=lambda st: self._collision_constraints(st),
                migrate_object_walls=lambda st, map_id, objs: self._migrate_object_walls(
                    st, map_id, objs
                ),
                single_step=lambda direction, before_map: self._single_step(
                    direction, before_map
                ),
                snapshot_status=lambda: self._snapshot_status(),
                source_warp_tile=lambda st, x, y, direction: self._source_warp_tile(
                    st, x, y, direction
                ),
                wait_warp_settle=lambda src_map: self._wait_warp_settle(src_map),
                record_taken_warp=lambda st, xy, direction: self._record_taken_warp(
                    st, xy, direction
                ),
                record_tile_visit=lambda st=None: self._record_tile_visit(st),
                facing_direction=lambda: self._facing_direction(),
                text_box_holds_control=lambda pokemon=None: self._text_box_holds_control(
                    pokemon
                ),
            ),
        )
        self._battle = BattleController(
            BattleEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                should_stop=lambda: self.should_stop(),
                two_option_menu_ready=lambda pokemon: self._two_option_menu_ready(pokemon),
            )
        )
        self._autoplay = AutoplayController(
            resolved_config,
            AutoplayEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                emit=lambda event_type, payload: self.emit(event_type, payload),
                emit_safe=lambda event_type, payload: self._emit_safe(event_type, payload),
                should_stop=lambda: self.should_stop(),
                commit_durable_memory=lambda: self._commit_durable_memory(),
            ),
        )
        self._legacy_skips = LegacySkips(
            resolved_config,
            LegacySkipsEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                load_state=lambda name: self.load_state(name),
                emit=lambda event_type, payload: self.emit(event_type, payload),
                current_milestone_key=self._current_milestone_key,
                reached_milestones=lambda: self._meta.state.reached,
                goto_tile=lambda x, y: self._tool_goto(x, y),
                single_step=lambda direction, before_map: self._single_step(direction, before_map),
                clear_map_blockers=self._clear_map_blockers,
            ),
        )
        self._meta = MetaHarness(
            emit=self.emit,
            save_checkpoint=self.save_state,
            load_checkpoint=self.load_state,
            config=MetaConfig.from_harness_config(resolved_config),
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

    def _mark_durable_dirty(self) -> None:
        self._durable_memory_dirty = True

    def _commit_circuit_breaker(
        self, record: dict[str, Any] | None, evidence: str
    ) -> None:
        with self._lock:
            self._history = [self._history[0]] if self._history else []
            self._diagnostics.migrate_legacy_breaker_notes()
            self._diagnostics.circuit_breaker_note = record
            self._diagnostics.breaker_evidence = evidence
            self._durable_memory_dirty = True

    @property
    def _notes(self) -> str:
        return self._working_memory.notes

    @_notes.setter
    def _notes(self, value: str) -> None:
        self._working_memory.notes = value

    @property
    def _note_records(self) -> list[dict[str, Any]]:
        return self._working_memory.note_records

    @_note_records.setter
    def _note_records(self, value: list[dict[str, Any]]) -> None:
        self._working_memory.note_records = value

    @property
    def _notes_objective_key(self) -> str:
        return self._working_memory.notes_objective_key

    @_notes_objective_key.setter
    def _notes_objective_key(self, value: str) -> None:
        self._working_memory.notes_objective_key = value

    @property
    def _last_completed_objective(self) -> str:
        return self._working_memory.last_completed_objective

    @_last_completed_objective.setter
    def _last_completed_objective(self, value: str) -> None:
        self._working_memory.last_completed_objective = value

    @property
    def _steer_hint(self) -> dict[str, Any] | None:
        return self._working_memory.steer_hint

    @_steer_hint.setter
    def _steer_hint(self, value: dict[str, Any] | None) -> None:
        self._working_memory.steer_hint = value

    @property
    def _memory_turn(self) -> int:
        return self._working_memory.memory_turn

    @_memory_turn.setter
    def _memory_turn(self, value: int) -> None:
        self._working_memory.memory_turn = value

    @property
    def _recent_actions(self) -> list[str]:
        return self._diagnostics.recent_actions

    @_recent_actions.setter
    def _recent_actions(self, value: list[str]) -> None:
        self._diagnostics.recent_actions = value

    @property
    def _breaker_evidence(self) -> str:
        return self._diagnostics.breaker_evidence

    @_breaker_evidence.setter
    def _breaker_evidence(self, value: str) -> None:
        self._diagnostics.breaker_evidence = value

    @property
    def _circuit_breaker_note(self) -> dict[str, Any] | None:
        return self._diagnostics.circuit_breaker_note

    @_circuit_breaker_note.setter
    def _circuit_breaker_note(self, value: dict[str, Any] | None) -> None:
        self._diagnostics.circuit_breaker_note = value

    @property
    def _last_tool(self) -> dict[str, Any] | None:
        return self._diagnostics.last_tool

    @_last_tool.setter
    def _last_tool(self, value: dict[str, Any] | None) -> None:
        self._diagnostics.last_tool = value

    @property
    def _recent_positions(self) -> list[tuple[Any, Any, Any]]:
        return self._diagnostics.recent_positions

    @_recent_positions.setter
    def _recent_positions(self, value: list[tuple[Any, Any, Any]]) -> None:
        self._diagnostics.recent_positions = value

    @property
    def _loop_streak(self) -> int:
        return self._diagnostics.loop_streak

    @_loop_streak.setter
    def _loop_streak(self, value: int) -> None:
        self._diagnostics.loop_streak = value

    @property
    def _map_transitions(self) -> list[dict[str, Any]]:
        return self._diagnostics.map_transitions

    @_map_transitions.setter
    def _map_transitions(self, value: list[dict[str, Any]]) -> None:
        self._diagnostics.map_transitions = value

    @property
    def _route_loop_note(self) -> dict[str, Any] | None:
        return self._diagnostics.route_loop_note

    @_route_loop_note.setter
    def _route_loop_note(self, value: dict[str, Any] | None) -> None:
        self._diagnostics.route_loop_note = value

    @property
    def _route_epoch(self) -> int:
        return self._diagnostics.route_epoch

    @_route_epoch.setter
    def _route_epoch(self, value: int) -> None:
        self._diagnostics.route_epoch = value

    @property
    def _route_tick(self) -> int:
        return self._diagnostics.route_tick

    @_route_tick.setter
    def _route_tick(self, value: int) -> None:
        self._diagnostics.route_tick = value

    @property
    def _last_settled_pose(self) -> tuple[int, int, int] | None:
        return self._diagnostics.last_settled_pose

    @_last_settled_pose.setter
    def _last_settled_pose(self, value: tuple[int, int, int] | None) -> None:
        self._diagnostics.last_settled_pose = value

    @property
    def _pending_warp_transition(self) -> dict[str, int] | None:
        return self._diagnostics.pending_warp_transition

    @_pending_warp_transition.setter
    def _pending_warp_transition(self, value: dict[str, int] | None) -> None:
        self._diagnostics.pending_warp_transition = value

    @property
    def _route_crossed(self) -> bool:
        return self._diagnostics.route_crossed

    @_route_crossed.setter
    def _route_crossed(self, value: bool) -> None:
        self._diagnostics.route_crossed = value

    @property
    def _walls(self) -> dict[int, set[str]]:
        return self._world_memory.walls

    @_walls.setter
    def _walls(self, value: dict[int, set[str]]) -> None:
        self._world_memory.walls = value

    @property
    def _object_blockers(self) -> dict[int, list[dict[str, Any]]]:
        return self._world_memory.object_blockers

    @_object_blockers.setter
    def _object_blockers(self, value: dict[int, list[dict[str, Any]]]) -> None:
        self._world_memory.object_blockers = value

    @property
    def _world(self) -> dict[int, dict[str, Any]]:
        return self._world_memory.world

    @_world.setter
    def _world(self, value: dict[int, dict[str, Any]]) -> None:
        self._world_memory.world = value

    @property
    def _warps(self) -> dict[str, dict[str, Any]]:
        return self._world_memory.warps

    @_warps.setter
    def _warps(self, value: dict[str, dict[str, Any]]) -> None:
        self._world_memory.warps = value

    @property
    def _tiles(self) -> dict[int, set[tuple[int, int]]]:
        return self._world_memory.tiles

    @_tiles.setter
    def _tiles(self, value: dict[int, set[tuple[int, int]]]) -> None:
        self._world_memory.tiles = value

    @property
    def _failed_gotos(self) -> list[dict[str, int]]:
        return self._world_memory.failed_gotos

    @_failed_gotos.setter
    def _failed_gotos(self, value: list[dict[str, int]]) -> None:
        self._world_memory.failed_gotos = value

    @property
    def _pending_goto(self) -> dict[str, Any] | None:
        return self._world_memory.pending_goto

    @_pending_goto.setter
    def _pending_goto(self, value: dict[str, Any] | None) -> None:
        self._world_memory.pending_goto = value

    @property
    def _nav_cache_key(self) -> tuple[Any, ...] | None:
        return self._nav.nav_cache_key

    @_nav_cache_key.setter
    def _nav_cache_key(self, value: tuple[Any, ...] | None) -> None:
        self._nav.nav_cache_key = value

    @property
    def _nav_cache(self) -> dict[str, Any] | None:
        return self._nav.nav_cache

    @_nav_cache.setter
    def _nav_cache(self, value: dict[str, Any] | None) -> None:
        self._nav.nav_cache = value

    def _on_warp_recorded(
        self,
        src_map: int,
        src_x: int,
        src_y: int,
        dst_map: int,
        dst_x: int,
        dst_y: int,
    ) -> None:
        self._diagnostics.on_warp_recorded(src_map, src_x, src_y, dst_map, dst_x, dst_y)

    def _on_tile_visited(self, status: dict[str, Any], x: int, y: int) -> None:
        if self._circuit_breaker_note is not None:
            self._sync_circuit_breaker(status, x, y, count_idle=False)

    # ── checkpoint round-trip (includes meta progress + notes + walls) ──

    def serialize_history(self) -> dict[str, Any]:
        with self._lock:
            return {
                "history": sanitize_chat_messages(list(self._history)),
                **self._working_memory.serialize(),
                **self._world_memory.serialize(),
                **self._diagnostics.serialize(),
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
            self._diagnostics.restore(data)
            self._working_memory.restore(
                data,
                on_before_commit=self._migrate_legacy_breaker_notes,
            )
            self._world_memory.restore(data)
            self._last_input_line = None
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
            self._autoplay.restore_last_save_timestamp(data.get("last_ingame_save_unix"))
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
        return memory_path_for_config(self._config, rom_filename or self._durable_memory_rom)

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
        if not getattr(self._meta.config, "auto_rollback", True):
            return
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
            self._working_memory.clear()
            self._world_memory.clear()
            self._diagnostics.clear()
            self._last_input_line = None
            self._open_interaction = None
            self._recent_interactions = []
            self._interaction_empty_streaks = {}
            self._interaction_totals = {}
            self._interaction_repeat_note = None
            self._autoplay.clear_save_history()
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
        payload = self._world_memory.merge_live_warps(
            committed,
            identity,
            self._committed_memory_path(rom),
        )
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
        return self._autoplay.input_locked(pokemon)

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
        lifecycle_objective: Any = current_objective
        if (
            lifecycle_objective is None
            and getattr(self._meta.config, "guidance_mode", "walkthrough") != "walkthrough"
        ):
            select_fn = getattr(self._meta, "select_objective", None)
            if callable(select_fn):
                lifecycle_objective = select_fn(status, set(self._world))
        lifecycle_key = getattr(lifecycle_objective, "key", None) if lifecycle_objective is not None else None
        objective_key = (
            str(lifecycle_key)
            if isinstance(lifecycle_key, str) and lifecycle_key
            else self._current_objective_key(status)
        )
        self._sync_memory_lifecycle(objective_key, status, lifecycle_objective)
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
        lines.extend(self._autoplay.observation_save_hints(state))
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
        guidance_text = self._meta.render_guidance(status, objective=current_objective)
        if guidance_text:
            lines.append(guidance_text)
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
        raw_before_bag = before.get("bag")
        bag: dict[str, Any] = raw_before_bag if isinstance(raw_before_bag, dict) else {}
        raw_after_bag = after.get("bag")
        after_bag: dict[str, Any] = raw_after_bag if isinstance(raw_after_bag, dict) else bag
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
            "bag": dict(after_bag),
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
        return real_party(status)

    @classmethod
    def _party_all_fainted(cls, status: dict[str, Any] | None) -> bool:
        return party_all_fainted(status)

    @classmethod
    def _party_has_living(cls, status: dict[str, Any] | None) -> bool:
        return party_has_living(status)

    @staticmethod
    def _party_fully_healed(party: list[dict[str, Any]]) -> bool:
        return party_fully_healed(party)

    def _note_battle_wipe(self, status: dict[str, Any] | None) -> None:
        self._battle.note_battle_wipe(status)

    @staticmethod
    def _money_halved(before: Any, after: Any) -> bool:
        return money_halved(before, after)

    def _blackout_after_battle(self, before: dict[str, Any], after: dict[str, Any]) -> bool:
        return self._battle.blackout_after_battle(before, after)

    def _battle_end_outcome(
        self,
        before: dict[str, Any],
        after: dict[str, Any],
        *,
        via_run: bool,
        last_enemy_hp: Any = None,
        run_confirmed: bool = False,
    ) -> str:
        return self._battle.battle_end_outcome(
            before,
            after,
            via_run=via_run,
            last_enemy_hp=last_enemy_hp,
            run_confirmed=run_confirmed,
        )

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
        return self._diagnostics.loop_count_paused(status, pokemon)

    def _is_looping(self, map_id: Any, x: Any, y: Any) -> bool:
        return self._diagnostics.is_looping(map_id, x, y)

    def _mark_route_discovery(self) -> None:
        self._diagnostics.mark_route_discovery()

    def _clear_route_loop(self) -> None:
        self._diagnostics.clear_route_loop()

    def _encode_route_loop(self) -> dict[str, Any]:
        return self._diagnostics.encode_route_loop()

    def _parse_map_transitions(self, raw: Any) -> list[dict[str, Any]]:
        return parse_map_transitions(raw)

    def _parse_route_loop_note(self, raw: Any) -> dict[str, Any] | None:
        return parse_route_loop_note(raw)

    def _restore_route_loop(self, raw: Any) -> None:
        self._diagnostics.restore_route_loop(raw)

    def _append_map_transition(
        self,
        from_map: int,
        from_x: int,
        from_y: int,
        to_map: int,
        to_x: int,
        to_y: int,
    ) -> None:
        self._diagnostics.append_map_transition(
            from_map, from_x, from_y, to_map, to_x, to_y
        )

    def _record_settled_transition(self, map_id: int, x: int, y: int) -> None:
        self._diagnostics.record_settled_transition(map_id, x, y)

    def _segment_clean(self, segment: list[dict[str, Any]]) -> bool:
        return self._diagnostics.segment_clean(segment)

    def _turn_span(self, segment: list[dict[str, Any]]) -> int:
        return turn_span(segment)

    def _detect_pingpong(
        self, window: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        return self._diagnostics.detect_pingpong(window)

    def _detect_cycle(self, window: list[dict[str, Any]]) -> dict[str, Any] | None:
        return self._diagnostics.detect_cycle(window)

    def _detect_route_loop(self, map_id: int | None = None) -> dict[str, Any] | None:
        return self._diagnostics.detect_route_loop(map_id)

    def _sync_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        return self._diagnostics.sync_route_loop(status, x, y)

    def _format_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        return self._diagnostics.format_route_loop(status, x, y)

    def _nearby_walls(
        self, status: dict[str, Any], map_id: Any, x: Any, y: Any
    ) -> list[str]:
        return self._nav.nearby_walls(status, map_id, x, y)

    def _update_world(self, status: dict[str, Any]) -> None:
        self._world_memory.update_world(
            status,
            turn_counter=self._turn_counter,
            on_discovery=self._mark_route_discovery,
            emit=self.emit,
        )

    def _format_visited_maps(self, status: dict[str, Any]) -> str:
        return self._world_memory.format_visited_maps(status)

    @staticmethod
    def _encode_tiles(tiles: dict[int, set[tuple[int, int]]]) -> dict[str, list[list[int]]]:
        return encode_tiles(tiles)

    @staticmethod
    def _parse_tiles(raw: Any) -> dict[int, set[tuple[int, int]]]:
        return parse_tiles(raw)

    @staticmethod
    def _parse_tile_coord(item: Any) -> tuple[int, int] | None:
        return parse_tile_coord(item)

    @staticmethod
    def _encode_failed_gotos(entries: list[dict[str, int]]) -> list[list[int]]:
        return encode_failed_gotos(entries)

    @staticmethod
    def _parse_failed_gotos(raw: Any) -> list[dict[str, int]]:
        return parse_failed_gotos(raw)

    def _reachable_from(
        self, status: dict[str, Any], x: int, y: int
    ) -> set[tuple[int, int]]:
        return self._nav.reachable_from(status, x, y)

    def _same_pocket(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        seed_x: int,
        seed_y: int,
    ) -> bool:
        return self._nav.same_pocket(status, x, y, seed_x, seed_y)

    def _goto_planner_succeeds(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        tx: int,
        ty: int,
    ) -> bool:
        return self._nav.goto_planner_succeeds(status, x, y, tx, ty)

    def _cap_failed_gotos(self) -> None:
        self._world_memory.cap_failed_gotos()

    def _failed_goto_clock(self) -> int:
        memory = int(self._memory_turn or 0)
        if memory > 0:
            return memory
        return int(self._turn_counter or 0)

    def _failed_goto_age(self, last_turn: int) -> str:
        return failed_goto_age(last_turn, self._failed_goto_clock())

    def _record_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        self._nav.record_failed_goto(map_id, x, y, tx, ty, status)

    def _forget_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        self._nav.forget_failed_goto(map_id, x, y, tx, ty, status)

    def _area_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> list[dict[str, int]]:
        return self._nav.area_failed_gotos(status, x, y)

    def _failed_goto_tag(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> str:
        return self._nav.failed_goto_tag(status, x, y, tx, ty)

    def _format_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        return self._nav.format_failed_gotos(status, x, y)

    @staticmethod
    def _parse_pending_goto(raw: Any) -> dict[str, Any] | None:
        return parse_pending_goto(raw)

    def _clear_pending_goto(self) -> None:
        self._world_memory.clear_pending_goto()

    def _set_pending_goto(
        self,
        map_id: int,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: str,
    ) -> None:
        self._world_memory.set_pending_goto(map_id, tx, ty, x, y, result)

    def _replace_pending_goto_if_new_target(self, map_id: Any, tx: int, ty: int) -> None:
        self._world_memory.replace_pending_goto_if_new_target(map_id, tx, ty)

    def _goto_interrupt_label(self, after: dict[str, Any]) -> str | None:
        return self._nav.goto_interrupt_label(after)

    def _update_pending_goto(
        self,
        map_id: Any,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: dict[str, Any],
    ) -> None:
        self._world_memory.update_pending_goto(map_id, tx, ty, x, y, result)

    def _sync_pending_goto(self, status: dict[str, Any], x: Any, y: Any) -> dict[str, Any] | None:
        return self._world_memory.sync_pending_goto(status.get("map_id"), x, y)

    def _format_pending_goto(self, status: dict[str, Any], x: Any, y: Any) -> str:
        return self._world_memory.format_pending_goto(status.get("map_id"), x, y)

    def _record_tile_visit(self, status: dict[str, Any] | None = None) -> None:
        self._nav.record_tile_visit(status)

    def _remember_tile(self, map_id: int, x: int, y: int) -> None:
        self._world_memory.remember_tile(
            map_id, x, y, on_discovery=self._mark_route_discovery
        )

    def _used_warp_sources(self, map_id: int) -> set[tuple[int, int]]:
        return self._world_memory.used_warp_sources(map_id)

    def _format_explored(self, status: dict[str, Any], x: Any, y: Any) -> list[str]:
        return self._nav.format_explored(status, x, y)

    @staticmethod
    def _parse_warps(raw: Any) -> dict[str, dict[str, Any]]:
        return parse_warps(raw)

    def _listed_exit_tiles(self, status: dict[str, Any]) -> list[tuple[int, int]]:
        return listed_exit_tiles(status)

    def _source_warp_tile(
        self, status: dict[str, Any], x: Any, y: Any, direction: str | None
    ) -> tuple[int, int] | None:
        return source_warp_tile(status, x, y, direction)

    def _has_warp_control_labels(self) -> bool:
        return self._nav.has_warp_control_labels()

    def _warp_in_progress(self, pokemon: dict[str, Any] | None = None) -> bool:
        return self._nav.warp_in_progress(pokemon)

    def _wait_warp_settle(self, src_map: int) -> tuple[int, int, int, str] | None:
        return self._nav.wait_warp_settle(src_map)

    def _snapshot_status(self) -> dict[str, Any]:
        return self._nav.snapshot_status()

    def _record_taken_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> None:
        self._nav.record_taken_warp(src_status, src_xy, direction)

    def _should_wait_for_pending_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> bool:
        return self._nav.should_wait_for_pending_warp(src_status, src_xy, direction)

    def _wait_for_map_change(self, src_map: int) -> bool:
        return self._nav.wait_for_map_change(src_map)

    def _warp_memory_tag(
        self, map_id: Any, x: Any, y: Any, *, suppress_untaken: bool = False
    ) -> str:
        return self._world_memory.warp_memory_tag(
            map_id, x, y, suppress_untaken=suppress_untaken
        )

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
        self._nav.wait_move_settle()

    def _single_step(self, direction: str, before_map: Any) -> bool:
        return self._nav.single_step(direction, before_map)

    def _is_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> bool:
        return self._world_memory.is_wall(map_id, x, y, direction)

    def _tool_move(self, direction: str, steps: int) -> dict[str, Any]:
        return self._nav.tool_move(direction, steps)

    def _tool_goto(self, tx: int, ty: int) -> dict[str, Any]:
        return self._nav.tool_goto(tx, ty)

    @staticmethod
    def _bg_pc_tile(status: dict[str, Any], tx: int, ty: int) -> bool:
        return bg_pc_tile(status, tx, ty)

    def _solid_goto_tile(self, status: dict[str, Any], tx: int, ty: int) -> bool:
        return solid_goto_tile(status, tx, ty)

    def _goto_approach_tile(
        self,
        status: dict[str, Any],
        map_id: Any,
        start_x: Any,
        start_y: Any,
        tx: int,
        ty: int,
        warp_tiles_set: frozenset[tuple[int, int]],
    ) -> tuple[int, int] | None:
        return self._nav.goto_approach_tile(
            status, map_id, start_x, start_y, tx, ty, warp_tiles_set
        )

    def _turn_toward(self, direction: str) -> None:
        if getattr(self.press, "__func__", None) is PokemonAgent.press:
            self._client.press_button(direction, TURN_FRAMES)
        else:
            self.press(direction)

    def _face_tile(self, tx: int, ty: int) -> bool:
        return self._nav.face_tile(tx, ty)

    def _collision_constraints(
        self, status: dict[str, Any]
    ) -> tuple[set[str], dict[tuple[int, int, str], tuple[int, int]], tuple[int, int] | None]:
        return collision_constraints(status)

    def _warp_tiles(self, status: dict[str, Any]) -> frozenset[tuple[int, int]]:
        return warp_tiles(status)

    def _pathing_walls(
        self, status: dict[str, Any], map_id: Any
    ) -> tuple[set[str], dict[tuple[int, int, str], tuple[int, int]], tuple[int, int] | None]:
        return self._nav.pathing_walls(status, map_id)

    def _nav_result(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        return self._nav.nav_result(status, x, y)

    def _reachability_event(
        self, status: dict[str, Any], x: Any, y: Any, nav: dict[str, Any]
    ) -> dict[str, Any]:
        return self._nav.reachability_event(status, x, y, nav)

    def _goto_via_door(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> dict[str, Any] | None:
        return self._nav.goto_via_door(status, x, y, tx, ty)

    def _format_exits(
        self, status: dict[str, Any], x: Any, y: Any, exits: list[dict[str, Any]]
    ) -> list[str]:
        return self._nav.format_exits(status, x, y, exits)

    def _outside_entry(self, map_id: Any) -> tuple[int, int, int] | None:
        return self._nav.outside_entry(map_id)

    def _connection_edge_tiles(
        self,
        status: dict[str, Any],
        direction: str,
        bounds: tuple[int, int],
        learned: set[str] | None = None,
    ) -> list[tuple[int, int]]:
        return connection_edge_tiles(status, direction, bounds, learned)

    def _format_connections(
        self, status: dict[str, Any], x: Any, y: Any, conns: dict[str, str]
    ) -> list[str]:
        return self._nav.format_connections(status, x, y, conns)

    def _is_exit_near(self, status: dict[str, Any], tx: int, ty: int) -> bool:
        return is_exit_near(status, tx, ty)

    def _text_box_holds_control(self, pokemon: dict[str, Any] | None = None) -> bool:
        return self._nav.text_box_holds_control(pokemon)

    def _script_holds_movement(self, pokemon: dict[str, Any] | None = None) -> bool:
        return self._nav.script_holds_movement(pokemon)

    def _record_wall(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        direction: str,
        before_status: dict[str, Any] | None = None,
    ) -> None:
        self._nav.record_wall(map_id, x, y, direction, before_status=before_status)

    def _forget_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> None:
        self._nav.forget_wall(map_id, x, y, direction)

    def _learned_block_count(self, map_id: Any) -> int:
        return self._world_memory.learned_block_count(map_id)

    @staticmethod
    def _step_destination(x: int, y: int, direction: str) -> tuple[int, int] | None:
        return step_destination(x, y, direction)

    @staticmethod
    def _destination_from_hops(
        hops: dict[tuple[int, int, str], tuple[int, int]],
        x: int,
        y: int,
        direction: str,
    ) -> tuple[int, int] | None:
        return destination_from_hops(hops, x, y, direction)

    def _move_destination(
        self, status: dict[str, Any], x: int, y: int, direction: str
    ) -> tuple[int, int] | None:
        return self._nav.move_destination(status, x, y, direction)

    def _live_objects(self, status: dict[str, Any]) -> list[dict[str, Any]] | None:
        return live_objects(status)

    def _occupied_object_tiles(
        self, status: dict[str, Any]
    ) -> set[tuple[int, int]] | None:
        return occupied_object_tiles(status)

    def _object_on_tile(
        self, status: dict[str, Any], tile: tuple[int, int] | None
    ) -> dict[str, Any] | None:
        return object_on_tile(status, tile)

    def _record_object_blocker(
        self, map_id: int, x: int, y: int, occupant: dict[str, Any]
    ) -> None:
        self._world_memory.record_object_blocker(map_id, x, y, occupant)

    def _forget_object_blocker(self, map_id: int, x: int, y: int) -> None:
        self._world_memory.forget_object_blocker(map_id, x, y)

    def _sync_object_blockers(self, status: dict[str, Any]) -> None:
        self._nav.sync_object_blockers(status)

    def _migrate_object_walls(
        self, status: dict[str, Any], map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        self._nav.migrate_object_walls(status, map_id, objects)

    def _revalidate_object_blockers(
        self, map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        self._world_memory.revalidate_object_blockers(map_id, objects)

    def _object_blocker_edges(
        self,
        status: dict[str, Any],
        map_id: Any,
        hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    ) -> set[str]:
        return self._nav.object_blocker_edges(status, map_id, hops)

    def _blocked_by_object(
        self, status: dict[str, Any], ax: Any, ay: Any, tx: int, ty: int
    ) -> dict[str, int] | None:
        return blocked_by_object(status, ax, ay, tx, ty)

    @staticmethod
    def _encode_object_blockers(
        blockers: dict[int, list[dict[str, Any]]],
    ) -> dict[str, list[dict[str, Any]]]:
        return encode_object_blockers(blockers)

    @staticmethod
    def _parse_object_blockers(raw: Any) -> dict[int, list[dict[str, Any]]]:
        return parse_object_blockers(raw)

    @staticmethod
    def _purge_boxed_tiles(walls: set[str], x: int, y: int) -> None:
        purge_boxed_tiles(walls, x, y)

    def _facing_direction(self) -> str | None:
        return self._nav.facing_direction()

    def _overworld_movement_attempt(self) -> bool:
        return self._nav.overworld_movement_attempt()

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

    @property
    def _battle_wipe_seen(self) -> bool:
        return self._battle.battle_wipe_seen

    @_battle_wipe_seen.setter
    def _battle_wipe_seen(self, value: bool) -> None:
        self._battle.battle_wipe_seen = value

    @property
    def _last_enemy_hp(self) -> int | None:
        return self._battle.last_enemy_hp

    @_last_enemy_hp.setter
    def _last_enemy_hp(self, value: int | None) -> None:
        self._battle.last_enemy_hp = value

    @property
    def _run_confirmed(self) -> bool:
        return self._battle.run_confirmed

    @_run_confirmed.setter
    def _run_confirmed(self, value: bool) -> None:
        self._battle.run_confirmed = value

    def _battle_phase(self, state: dict[str, Any] | None = None) -> str:
        return self._battle.battle_phase(state)

    def _tool_battle_move(self, slot: int) -> dict[str, Any]:
        return self._battle.battle_move(slot)

    def _tool_run_away(self) -> dict[str, Any]:
        return self._battle.run_away()

    def _current_objective_key(self, status: dict[str, Any] | None = None) -> str:
        if self._meta.guidance.error and self._notes_objective_key:
            return self._notes_objective_key
        key = str(getattr(self._meta.guidance, "key", "") or "")
        if key:
            return key
        if status is not None and getattr(self._meta.config, "guidance_mode", "walkthrough") != "walkthrough":
            select_fn = getattr(self._meta, "select_objective", None)
            if callable(select_fn):
                try:
                    selected = select_fn(status, set(self._world))
                except Exception:
                    selected = None
                selected_key = getattr(selected, "key", None) if selected is not None else None
                if isinstance(selected_key, str) and selected_key:
                    return selected_key
        last = self._meta.guidance.last_objective or getattr(
            self._meta, "last_selected_objective", None
        )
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
        return normalize_note_text(text)

    def _record_is_archived(self, item: dict[str, Any]) -> bool:
        return record_is_archived(item)

    def _parse_note_records(self, raw: Any, blob: str) -> list[dict[str, Any]]:
        return parse_note_records(raw, blob)

    def _parse_one_note_record(self, raw: Any) -> dict[str, Any] | None:
        return parse_one_note_record(raw)

    def _records_from_notes_blob(self, blob: str) -> list[dict[str, Any]]:
        return records_from_notes_blob(blob)

    def _record_texts(self) -> list[str]:
        return self._working_memory.record_texts()

    def _sync_records_from_notes(self) -> None:
        self._working_memory.sync_records_from_notes()

    def _commit_note_records(self) -> None:
        self._working_memory.commit_note_records()

    def _realign_active_records(
        self, blob: str, previous: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return realign_active_records(blob, previous)

    def _replace_active_records(self, active: list[dict[str, Any]]) -> None:
        self._working_memory.replace_active_records(active)

    def _enforce_active_note_cap(self) -> None:
        self._working_memory.enforce_active_note_cap()

    def _active_note_records(self) -> list[dict[str, Any]]:
        return self._working_memory.active_note_records()

    def _archived_note_count(self) -> int:
        return self._working_memory.archived_note_count()

    def _note_age_label(self, record: dict[str, Any]) -> str:
        return self._working_memory.note_age_label(record)

    def _note_entries(self) -> list[str]:
        return self._working_memory.note_entries()

    def _format_notes(self) -> str:
        return self._working_memory.format_notes()

    def _new_note_record(self, text: str) -> dict[str, Any]:
        return self._working_memory.new_note_record(text)

    def _objective_key_order(self) -> tuple[str, ...]:
        return self._working_memory.objective_key_order()

    def _completed_objective_keys(self, current_key: str) -> set[str]:
        return self._working_memory.completed_objective_keys(current_key)

    def _objective_fields(self, key: str) -> tuple[str, ...]:
        return self._working_memory.objective_fields(key)

    def _objective_corpus(self, key: str) -> str:
        return self._working_memory.objective_corpus(key)

    def _objective_reference_phrases(self, key: str) -> set[str]:
        return self._working_memory.objective_reference_phrases(key)

    def _later_objective_corpus(self, current_key: str) -> str:
        return self._working_memory.later_objective_corpus(current_key)

    def _phrase_still_needed(self, phrase: str, later_corpus: str) -> bool:
        return self._working_memory.phrase_still_needed(phrase, later_corpus)

    def _legacy_note_mentions_completed(
        self, text: str, completed_keys: set[str], current_key: str
    ) -> bool:
        return self._working_memory.legacy_note_mentions_completed(
            text, completed_keys, current_key
        )

    def _record_is_legacy(self, item: dict[str, Any]) -> bool:
        return record_is_legacy(item)

    def _record_has_stamp(self, item: dict[str, Any]) -> bool:
        return record_has_stamp(item)

    def _repair_fabricated_legacy_stamps(self) -> int:
        return self._working_memory.repair_fabricated_legacy_stamps()

    def _archive_legacy_notes(self, objective_key: str, completed_keys: set[str]) -> None:
        self._working_memory.archive_legacy_notes(objective_key, completed_keys)

    def _archive_notes_for_objective(self, old_key: str, new_key: str) -> int:
        return self._working_memory.archive_notes_for_objective(old_key, new_key)

    def _parse_steer_hint(self, raw: Any) -> dict[str, Any] | None:
        return parse_steer_hint(raw)

    def _steer_age(self, hint: dict[str, Any]) -> int:
        return self._working_memory.steer_age(hint)

    def _expire_steer(self, reason: str) -> None:
        self._working_memory.expire_steer(reason)

    def _accept_steer(self, messages: list[str], objective_key: str) -> None:
        self._working_memory.accept_steer(messages, objective_key)

    def _sync_memory_lifecycle(
        self,
        objective_key: str,
        status: dict[str, Any] | None = None,
        objective: Any = None,
    ) -> None:
        self._working_memory.sync_memory_lifecycle(objective_key, status, objective)

    def _format_steer_observation(self, steer: list[str] | None) -> str:
        return self._working_memory.format_steer_observation(steer)

    def _note_index(self, raw: Any, count: int) -> tuple[int | None, dict[str, Any] | None]:
        return validate_note_index(raw, count)

    def _tool_note(self, args: dict[str, Any] | str) -> dict[str, Any]:
        with self._lock:
            return self._working_memory.tool_note(args)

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

    def _active_system_prompt(self) -> str:
        with self._lock:
            first = self._history[0] if self._history else None
        if isinstance(first, dict) and first.get("role") == "system":
            content = first.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [
                    str(block.get("text") or "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                ]
                joined = "".join(parts)
                if joined:
                    return joined
        return SYSTEM_PROMPT

    def _active_model(self) -> str:
        model_fn = getattr(self._meta, "model", None)
        if callable(model_fn):
            active = model_fn()
            if isinstance(active, str) and active:
                return active
        return self._config.resolved_model()

    def _emit_run_manifest(self, state: dict[str, Any] | None = None) -> dict[str, Any]:
        rom_info = (state.get("rom") if isinstance(state, dict) else None) or {}
        rom_path = rom_info.get("path") if isinstance(rom_info, dict) else None
        rom_filename = rom_info.get("filename") if isinstance(rom_info, dict) else None
        start_state_path = getattr(self._client, "start_state_path", None)
        memory_seed_sha256 = (
            file_sha256(
                self._committed_memory_path(
                    rom_filename if isinstance(rom_filename, str) else None
                )
            )
            if self._config.durable_memory
            else None
        )
        manifest = build_run_manifest(
            self._config,
            system_prompt=self._active_system_prompt(),
            tool_schemas=TOOLS,
            resolved_model=self._active_model(),
            rom_sha256=file_sha256(rom_path) if isinstance(rom_path, str) else None,
            start_state_sha256=file_sha256(start_state_path),
            memory_seed_sha256=memory_seed_sha256,
        )
        self._emit_safe("run_manifest", manifest)
        return manifest

    def run(self) -> None:
        with self._lock:
            if not self._history:
                self._history = [gym_system_message(SYSTEM_PROMPT, config=self._config)]
        self._run_cost = 0.0
        self._autoplay.reset_for_run()
        self._prepare_durable_memory()

        initial_state: dict[str, Any] | None = None
        try:
            initial_state = self.state()
            rom = (initial_state.get("rom") or {}).get("filename", "") or ""
            if rom.lower().endswith(".gba"):
                self._meta.milestones = FRLG_MILESTONES
                self.emit("lifecycle", {"status": "frlg_milestones", "rom": rom})
        except Exception:
            pass

        self._emit_run_manifest(initial_state)

        try:
            self._run_loop()
        finally:
            self._persist_durable_memory(force=True)
            self._checkpoint_sidecar_applied = False

    def _run_loop(self) -> None:
        while not self.should_stop():
            if self._max_turns and self._turn_counter >= self._max_turns:
                self._flush_ingame_save_before_exit()
                self.emit("lifecycle", {"status": "max_turns_reached", "turns": self._turn_counter})
                return
            self._maybe_restore_durable_memory()
            self._maybe_commit_boot_snapshot()
            status_now = self._status()
            self._meta.note_status(status_now)
            stop_fn = getattr(self._meta, "should_stop_after_badge", None)
            if callable(stop_fn):
                stop_reached = bool(stop_fn(status_now))
            else:
                stop_badge = self._config.stop_after_badge
                badges_now = status_now.get("badges") or []
                stop_reached = stop_badge is not None and (
                    len(badges_now) >= stop_badge or bool(status_now.get("champion"))
                )
            if stop_reached:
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

    @property
    def _continue_boot_done(self) -> bool:
        return self._autoplay.continue_boot_done

    @_continue_boot_done.setter
    def _continue_boot_done(self, value: bool) -> None:
        self._autoplay.continue_boot_done = value

    @property
    def _ingame_save_clock(self) -> float | None:
        return self._autoplay.ingame_save_clock

    @_ingame_save_clock.setter
    def _ingame_save_clock(self, value: float | None) -> None:
        self._autoplay.ingame_save_clock = value

    @property
    def _last_ingame_save_unix(self) -> float | None:
        return self._autoplay.last_ingame_save_unix

    @_last_ingame_save_unix.setter
    def _last_ingame_save_unix(self, value: float | None) -> None:
        self._autoplay.last_ingame_save_unix = value

    @property
    def _last_save_badges(self) -> tuple[str, ...] | None:
        return self._autoplay.last_save_badges

    @_last_save_badges.setter
    def _last_save_badges(self, value: tuple[str, ...] | None) -> None:
        self._autoplay.last_save_badges = value

    @property
    def _last_save_map_id(self) -> int | None:
        return self._autoplay.last_save_map_id

    @_last_save_map_id.setter
    def _last_save_map_id(self, value: int | None) -> None:
        self._autoplay.last_save_map_id = value

    @property
    def _pending_event_save(self) -> bool:
        return self._autoplay.pending_event_save

    @_pending_event_save.setter
    def _pending_event_save(self, value: bool) -> None:
        self._autoplay.pending_event_save = value

    @property
    def _frozen_xy(self) -> tuple[Any, Any, Any] | None:
        return self._legacy_skips.frozen_xy

    @_frozen_xy.setter
    def _frozen_xy(self, value: tuple[Any, Any, Any] | None) -> None:
        self._legacy_skips.frozen_xy = value

    @property
    def _frozen_turns(self) -> int:
        return self._legacy_skips.frozen_turns

    @_frozen_turns.setter
    def _frozen_turns(self, value: int) -> None:
        self._legacy_skips.frozen_turns = value

    def _battery_save_configured(self) -> bool:
        return self._autoplay.battery_save_configured()

    def _battery_save_for_run(self, state: dict[str, Any] | None = None) -> bool:
        return self._autoplay.battery_save_for_run(state)

    def _gen1_rom_loaded(self, state: dict[str, Any]) -> bool:
        return gen1_rom_loaded(state)

    def _autoplay_continue_save(self) -> int:
        return self._autoplay.autoplay_continue_save()

    def _ingame_save_interval_sec(self) -> float:
        return self._autoplay.ingame_save_interval_sec()

    def _label_int(self, pokemon: dict[str, Any], key: str) -> int | None:
        return label_int(pokemon, key)

    def _update_ingame_save_triggers(self, status: dict[str, Any]) -> None:
        self._autoplay.update_ingame_save_triggers(status)

    def _safe_to_ingame_save(self, state: dict[str, Any]) -> tuple[bool, str]:
        return safe_to_ingame_save(state)

    def _start_menu_save_index(self, pokemon: dict[str, Any]) -> int | None:
        return start_menu_save_index(pokemon)

    def _yes_no_menu_open(self, pokemon: dict[str, Any]) -> bool:
        return yes_no_menu_open(pokemon)

    def _two_option_menu_ready(self, pokemon: Mapping[str, Any]) -> bool:
        return two_option_menu_ready(pokemon)

    def _run_ingame_save(self, trigger: str) -> str:
        return self._autoplay.run_ingame_save(trigger)

    def _autoplay_ingame_save(self) -> bool:
        return self._autoplay.autoplay_ingame_save()

    def _flush_ingame_save_before_exit(self) -> None:
        self._autoplay.flush_ingame_save_before_exit()

    def _autoplay_cutscene(self) -> int:
        return self._autoplay.autoplay_cutscene()

    def _parse_circuit_breaker(self, raw: Any) -> dict[str, Any] | None:
        return parse_circuit_breaker(raw)

    def _parse_legacy_breaker_line(self, line: str) -> dict[str, Any] | None:
        return parse_legacy_breaker_line(line)

    def _migrate_legacy_breaker_notes(self) -> None:
        self._diagnostics.migrate_legacy_breaker_notes()

    def _clear_circuit_breaker(self) -> None:
        self._diagnostics.clear_circuit_breaker()

    def _breaker_map_matches(
        self, breaker: dict[str, Any], map_id: Any, map_name: Any
    ) -> bool:
        return breaker_map_matches(breaker, map_id, map_name)

    def _breaker_in_neighborhood(
        self, breaker: dict[str, Any], x: Any, y: Any
    ) -> bool:
        return breaker_in_neighborhood(breaker, x, y)

    def _last_breaker_action(self) -> tuple[str, int | None, int | None]:
        return self._diagnostics.last_breaker_action()

    def _sync_circuit_breaker(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        *,
        count_idle: bool = True,
    ) -> dict[str, Any] | None:
        return self._diagnostics.sync_circuit_breaker(
            status, x, y, count_idle=count_idle
        )

    def _format_circuit_breaker(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        return self._diagnostics.format_circuit_breaker(status, x, y)

    def _sync_breaker_after_action(self, result: dict[str, Any]) -> None:
        self._diagnostics.sync_breaker_after_action(result)

    def _circuit_breaker(self, status: dict[str, Any]) -> bool:
        return self._diagnostics.trigger_circuit_breaker(status)

    def _breaker_evidence_summary(self, status: dict[str, Any]) -> str:
        return self._diagnostics.breaker_evidence_summary(status)

    def _current_milestone_key(self) -> str | None:
        current = self._meta.current_milestone()
        return current.key if current is not None else None

    def _clear_map_blockers(self, map_id: int) -> None:
        self._world_memory.clear_map_blockers(map_id)

    def _recover_lab_softlock(self) -> bool:
        return self._legacy_skips.recover_lab_softlock()

    def _advance_frlg_oak_scene(self) -> bool:
        return self._legacy_skips.advance_frlg_oak_scene()

    def _step_off_frlg_pallet_door(self) -> bool:
        return self._legacy_skips.step_off_frlg_pallet_door()

    def _finish_frlg_lab_departure(self) -> bool:
        return self._legacy_skips.finish_frlg_lab_departure()

    def _enter_frlg_route1_from_pallet(self) -> bool:
        return self._legacy_skips.enter_frlg_route1_from_pallet()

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
        if getattr(self._meta.config, "guidance_mode", "walkthrough") != "walkthrough":
            return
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
        if self._autoplay.should_hold_for_continue_boot():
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
        if not self._config.allow_human_steer:
            steer = []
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
        completion_cap = self._config.resolved_max_tokens()
        for _ in range(MAX_TOOL_CALLS_PER_TURN):
            if self.should_stop():
                break
            try:
                response = self._llm.chat(
                    messages,
                    model=model,
                    tools=TOOLS,
                    tool_choice="auto",
                    **gym_completion_kwargs(model, config=self._config),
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
            self._history.append(gym_history_assistant_message(summary, config=self._config))
            history_turns = self._config.history_turns
            max_msgs = 1 + history_turns * 2
            if len(self._history) > max_msgs:
                self._history = [self._history[0]] + self._history[-(history_turns * 2):]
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

        path_raw = (self._config.stream_status_path or "").strip()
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

    _observation_brief = _observation_brief_impl
    _history_action_summary = _history_action_summary_impl
    _goto_history_outcome = staticmethod(_goto_history_outcome_impl)


if __name__ == "__main__":
    GymAgent().serve()
