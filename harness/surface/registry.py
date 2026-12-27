"""Declarative registry of the current model-facing surface.

PR 1a of the model-surface plan: this module *describes* the surface as it
exists at ca8a5f7 (package O3-A2-P4). It changes no runtime behavior — nothing
here is imported by the agent, the environment, or the UI, and importing this
module has no emulator, network, filesystem-write, or model-facing side
effects. Manifest emission, packages, and gating arrive in later PRs.

Entry IDs and grouping mirror the accepted model-surface inventory
(research-model-surface §2): O1-O29 observation lines plus S1-S5 out-of-band
channels. Source refs are ``{file, line, symbol}`` triples: ``file`` is
relative to the repository root, ``line`` is the 1-based line the ref was
verified against, and ``symbol`` is an anchor string that must appear in the
file near the cited line. Refs are meant to survive ordinary line drift; the
tests resolve them with a generous window rather than exact line content.
"""
from __future__ import annotations

from typing import TypedDict


class SourceRef(TypedDict):
    file: str
    line: int
    symbol: str


class ObservationField(TypedDict):
    id: str
    name: str
    source: SourceRef
    cadence: str
    enabled: bool
    provenance: str
    notes: str


class ToolEntry(TypedDict):
    id: str
    name: str
    schema: SourceRef
    implementation: SourceRef
    knowledge_embedded: bool
    knowledge_source: str
    notes: str


class HarnessControl(TypedDict):
    id: str
    name: str
    klass: str
    model_facing: bool
    source: SourceRef
    notes: str


class BehaviorMetadata(TypedDict):
    value: bool | int
    source: SourceRef


PROVENANCE_ENUM = (
    "screen-visible",
    "ram-only",
    "rom-derived",
    "harness-inferred",
    "harness-authored",
    "human-provided",
    "previous-run-memory",
)

CADENCE_ENUM = ("every_turn", "conditional", "once_per_run")

GYM_AGENT = "harness/examples/gym_agent.py"
GYM_OBSERVATION = "harness/examples/gym_agent_observation.py"


def _ref(file: str, line: int, symbol: str) -> SourceRef:
    return {"file": file, "line": line, "symbol": symbol}


# ── Observation surface: 29 prompt lines (O1-O29) + 5 out-of-band channels (S1-S5) ──
#
# O-entries mirror the lines _observation_text / _perception_lines emit into the
# per-turn observation text (IDs and grouping per the accepted inventory).
# S-entries are channels that reach the model outside that text. All entries are
# enabled=true: they mirror current behavior.

OBSERVATION_FIELDS: list[ObservationField] = [
    {
        "id": "O1",
        "name": "location",
        "source": _ref(GYM_AGENT, 1526, "LOCATION:"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "map_id/x/y are raw WRAM reads; map_name is a ROM-symbol lookup (env/pokered_names.py).",
    },
    {
        "id": "O2",
        "name": "control",
        "source": _ref(GYM_AGENT, 1659, "CONTROL:"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "OVERWORLD/DIALOGUE/MENU/BATTLE classified from RAM flags by classify_control (env/text_gen1.py:214).",
    },
    {
        "id": "O3",
        "name": "facing_in_front",
        "source": _ref(GYM_AGENT, 1672, "FACING:"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "facing is a raw RAM byte (facing_name, env/text_gen1.py:126); IN FRONT is computed from object lists (in_front_target, env/text_gen1.py:456). Tagged derived per the conservative rule.",
    },
    {
        "id": "O4",
        "name": "on_screen_text",
        "source": _ref(GYM_AGENT, 1677, "ON-SCREEN TEXT:"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Decoded from screen-tile RAM (env/text_gen1.py), not from the screenshot; only S1 is screen-visible.",
    },
    {
        "id": "O5",
        "name": "last_input",
        "source": _ref(GYM_AGENT, 1876, "_last_input_line = "),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Harness summary of what the previous tool call changed; appended at gym_agent.py:1678.",
    },
    {
        "id": "O6",
        "name": "recent_interactions",
        "source": _ref(GYM_AGENT, 2168, "_format_interaction_lines"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "previous-run-memory",
        "notes": "Harness-recorded interaction records; ride in serialize_history and the save-keyed durable memory file.",
    },
    {
        "id": "O7",
        "name": "party",
        "source": _ref(GYM_AGENT, 1544, "PARTY"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Party WRAM reads (species, level, HP, status, moves); move names are ROM-derived lookups.",
    },
    {
        "id": "O8",
        "name": "money_badges",
        "source": _ref(GYM_AGENT, 1550, "MONEY:"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Money and badge flags from WRAM; badge names are ROM-derived lookups.",
    },
    {
        "id": "O9",
        "name": "story_progress",
        "source": _ref(GYM_OBSERVATION, 151, "_story_progress_line"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Gen 1 story event flags (starter, parcel, pokedex, gyms) read from WRAM.",
    },
    {
        "id": "O10",
        "name": "bag_key_items",
        "source": _ref(GYM_OBSERVATION, 184, "_format_bag_line"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Bag/key-item WRAM reads; item names are ROM-derived lookups.",
    },
    {
        "id": "O11",
        "name": "save_hints",
        "source": _ref(GYM_AGENT, 250, "SAVE_MENU_HINT"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "Prescriptive SAVE_MENU_HINT/AUTO_SAVE_HINT text (gym_agent.py:250-256); the battery-save condition is harness-inferred.",
    },
    {
        "id": "O12",
        "name": "cutscene_notice",
        "source": _ref(GYM_AGENT, 1567, "CUTSCENE / SCRIPTED SCENE ACTIVE"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "Prescriptive advance-with-A text; the trigger (_input_locked, gym_agent.py:1505) is inferred from RAM lock flags.",
    },
    {
        "id": "O13",
        "name": "battle_state",
        "source": _ref(GYM_AGENT, 1573, 'status.get("battle")'),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Battle WRAM state (enemy/own species, levels, HP, moves); species names are ROM-derived lookups.",
    },
    {
        "id": "O14",
        "name": "menu_yes_no",
        "source": _ref(GYM_AGENT, 1584, "MENU: yes_no"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Two-option menu detected from RAM menu state by _two_option_menu_ready.",
    },
    {
        "id": "O15",
        "name": "exits",
        "source": _ref(GYM_AGENT, 4418, "_format_exits"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "rom-derived",
        "notes": "Exit lists mined from ROM map headers (MAP_WARPS, env/pokered_names.py:739); learned warp landings are previous-run memory and reachability labels are harness-inferred.",
    },
    {
        "id": "O16",
        "name": "connections",
        "source": _ref(GYM_AGENT, 4567, "_format_connections"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "rom-derived",
        "notes": "Neighboring-map lists from ROM map headers (MAP_CONNECTIONS, env/pokered_names.py:954); reachability tags are harness-inferred.",
    },
    {
        "id": "O17",
        "name": "visible_objects",
        "source": _ref(GYM_AGENT, 2209, "_format_visible_objects"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "ram-only",
        "notes": "Sprite positions from WRAM (also screen-visible via S1); background interactable kinds are ROM-derived (env/bg_events_gen1.py).",
    },
    {
        "id": "O18",
        "name": "navigation_memory",
        "source": _ref(GYM_AGENT, 3388, "_format_failed_gotos"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "previous-run-memory",
        "notes": "Groups the FAILED GOTOS line (_format_failed_gotos, gym_agent.py:3388) and the PREVIOUS NAVIGATION pending-goto line (_format_pending_goto, gym_agent.py:3548); both ride serialize_history and the save-keyed durable file. A pending goto is never auto-resumed.",
    },
    {
        "id": "O19",
        "name": "visited_maps",
        "source": _ref(GYM_AGENT, 3061, "_format_visited_maps"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "previous-run-memory",
        "notes": "Structured world memory (_world) of maps actually visited; durable across runs.",
    },
    {
        "id": "O20",
        "name": "explored_coverage",
        "source": _ref(GYM_AGENT, 3604, "_format_explored"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "EXPLORED/UNEXPLORED EDGES computed by a harness BFS over ROM-derived collision (read_collision_gen1, env/collision_gen1.py:61) plus previous-run tile memory (_tiles, durable).",
    },
    {
        "id": "O21",
        "name": "known_walls",
        "source": _ref(GYM_AGENT, 3000, "_nearby_walls"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "previous-run-memory",
        "notes": "Terrain directions that failed before, learned from failed moves and persisted in durable memory.",
    },
    {
        "id": "O22",
        "name": "loop_detected",
        "source": _ref(GYM_AGENT, 1616, "LOOP DETECTED"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Loop trigger inferred from position history; the line text itself is prescriptive harness-authored advice.",
    },
    {
        "id": "O23",
        "name": "circuit_breaker",
        "source": _ref(GYM_AGENT, 7462, "_format_circuit_breaker"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Breaker record (map, tile, action, count) is harness-synced and persists in durable memory; the evidence line is a harness-computed summary.",
    },
    {
        "id": "O24",
        "name": "route_loop",
        "source": _ref(GYM_AGENT, 2992, "_format_route_loop"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Latched fact about repeated map crossings, harness-synced from map-transition history; persists in durable memory.",
    },
    {
        "id": "O25",
        "name": "recent_events",
        "source": _ref(GYM_AGENT, 2276, "_format_recent_events"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Harness-recorded factual events (_recent_events, _wild_battles); persist in durable memory.",
    },
    {
        "id": "O26",
        "name": "notes",
        "source": _ref(GYM_AGENT, 6081, "_format_notes"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "previous-run-memory",
        "notes": "Model-authored via the note() tool, stamped with turn/objective; persists via checkpoints and the save-keyed durable file — not run-local. Archived notes surface only as a count.",
    },
    {
        "id": "O27",
        "name": "human_steer",
        "source": _ref(GYM_AGENT, 6394, "_format_steer_observation"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "human-provided",
        "notes": "HUMAN STEER text originates from a person via POST /api/harness/{id}/steer; HUMAN HINT is its aged form.",
    },
    {
        "id": "O28",
        "name": "goal_objective",
        "source": _ref(GYM_AGENT, 1639, "GOAL:"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "GOAL/CURRENT OBJECTIVE text rendered from harness/objectives.py and harness/meta.py — the assistance (P) surface.",
    },
    {
        "id": "O29",
        "name": "tool_call_suffix",
        "source": _ref(GYM_AGENT, 7891, "Call exactly one tool."),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "The per-turn 'Call exactly one tool.' suffix appended to the observation user message; prescriptive harness text, registered separately from S5 per the accepted inventory.",
    },
    {
        "id": "S1",
        "name": "screenshot",
        "source": _ref(GYM_AGENT, 7882, "screenshot_bytes"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "screen-visible",
        "notes": "PNG of the emulator screen attached to the per-turn user message as an image_url (gym_agent.py:7890).",
    },
    {
        "id": "S2",
        "name": "system_prompt",
        "source": _ref(GYM_AGENT, 380, "SYSTEM_PROMPT"),
        "cadence": "once_per_run",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "Static prompt text; cached as history[0] at gym_agent.py:6546 and sent with every call.",
    },
    {
        "id": "S3",
        "name": "history",
        "source": _ref(GYM_AGENT, 7894, "sanitize_chat_messages"),
        "cadence": "every_turn",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "Prior turns' observation/assistant/tool messages assembled by the harness; trimmed to MAX_HISTORY_TURNS (gym_agent.py:8051), wiped by the circuit breaker (gym_agent.py:7535) and on ROM change (gym_agent.py:1283).",
    },
    {
        "id": "S4",
        "name": "tool_result_payloads",
        "source": _ref(GYM_AGENT, 8018, '"role": "tool"'),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-inferred",
        "notes": "JSON results of _execute_tool (gym_agent.py:6480) appended as role:tool messages; content mixes RAM reads and harness memory.",
    },
    {
        "id": "S5",
        "name": "injected_nudges",
        "source": _ref(GYM_AGENT, 147, "TRUNCATION_RETRY_PROMPT"),
        "cadence": "conditional",
        "enabled": True,
        "provenance": "harness-authored",
        "notes": "Prescriptive harness text injected into the conversation: the 'Nothing happened — you must call exactly one tool.' nudge (gym_agent.py:7997) and the truncation-retry prompt. The per-turn 'Call exactly one tool.' suffix is registered separately as O29.",
    },
]

# ── Action surface: the seven model-facing tools ──

TOOL_REGISTRY: list[ToolEntry] = [
    {
        "id": "tool:move",
        "name": "move",
        "schema": _ref(GYM_AGENT, 426, '"name": "move"'),
        "implementation": _ref(GYM_AGENT, 3901, "_tool_move"),
        "knowledge_embedded": False,
        "knowledge_source": "none",
        "notes": "Walks up to 8 tiles via _single_step (gym_agent.py:3873); walls are learned from failed moves, no ROM nav data embedded.",
    },
    {
        "id": "tool:goto",
        "name": "goto",
        "schema": _ref(GYM_AGENT, 441, '"name": "goto"'),
        "implementation": _ref(GYM_AGENT, 3936, "_tool_goto"),
        "knowledge_embedded": True,
        "knowledge_source": "rom-derived collision + nav graph (read_collision_gen1, env/collision_gen1.py:61; query_reachability, env/nav_graph.py:51)",
        "notes": "A* over ROM-derived collision with learned walls/hops; cross-component targets return 'use door X first'.",
    },
    {
        "id": "tool:press",
        "name": "press",
        "schema": _ref(GYM_AGENT, 456, '"name": "press"'),
        "implementation": _ref(GYM_AGENT, 5005, "_tool_press"),
        "knowledge_embedded": False,
        "knowledge_source": "none",
        "notes": "Raw button sequences (A/B/START/SELECT/arrows); no game knowledge embedded.",
    },
    {
        "id": "tool:battle_move",
        "name": "battle_move",
        "schema": _ref(GYM_AGENT, 475, '"name": "battle_move"'),
        "implementation": _ref(GYM_AGENT, 5668, "_tool_battle_move"),
        "knowledge_embedded": True,
        "knowledge_source": "scripted menu macro (fixed battle-menu coordinates, gym_agent.py:300-360; RAM menu-state polling)",
        "notes": "Drives the FIGHT menu with scripted cursor movement and reports the move actually used.",
    },
    {
        "id": "tool:take_starter",
        "name": "take_starter",
        "schema": _ref(GYM_AGENT, 487, '"name": "take_starter"'),
        "implementation": _ref(GYM_AGENT, 5095, "_tool_take_starter"),
        "knowledge_embedded": True,
        "knowledge_source": "Oak-lab script (scripted dialogue macro keyed off the raw wPartyCount byte)",
        "notes": "Confirms the starter prompt and declines the nickname prompt without overshooting into the naming screen.",
    },
    {
        "id": "tool:run_away",
        "name": "run_away",
        "schema": _ref(GYM_AGENT, 495, '"name": "run_away"'),
        "implementation": _ref(GYM_AGENT, 5850, "_tool_run_away"),
        "knowledge_embedded": False,
        "knowledge_source": "none",
        "notes": "Flee attempt in wild battles; no game knowledge embedded (accepted plan §0-A2).",
    },
    {
        "id": "tool:note",
        "name": "note",
        "schema": _ref(GYM_AGENT, 503, '"name": "note"'),
        "implementation": _ref(GYM_AGENT, 6427, "_tool_note"),
        "knowledge_embedded": False,
        "knowledge_source": "none",
        "notes": "Model-authored scratchpad (add/replace/delete); feeds O26.",
    },
]

# ── Resolved tool-loop behavior metadata (recorded, not changed) ──

RESOLVED_BEHAVIOR: dict[str, BehaviorMetadata] = {
    "max_tool_rounds": {
        "value": 6,
        "source": _ref(GYM_AGENT, 104, "MAX_TOOL_CALLS_PER_TURN"),
    },
    "one_tool_round_contract": {
        "value": True,
        "source": _ref(GYM_AGENT, 8019, "One tool round per turn"),
    },
    "text_call_recovery": {
        "value": True,
        "source": _ref(GYM_OBSERVATION, 85, "parse_text_tool_call"),
    },
}

# ── Harness-only controls: reachable by the operator/UI, never model-facing ──

HARNESS_CONTROLS: list[HarnessControl] = [
    {
        "id": "control:save_load",
        "name": "save_load",
        "klass": "environment-control",
        "model_facing": False,
        "source": _ref("harness/agent.py", 93, "def save_state"),
        "notes": "save_state/load_state (harness/agent.py:93,103) via HTTP routes env/app.py:160-165 and env/runtime.py:701,730. Not exposed as a model tool.",
    },
    {
        "id": "control:speed",
        "name": "speed",
        "klass": "environment-control",
        "model_facing": False,
        "source": _ref("env/app.py", 155, "/api/speed"),
        "notes": "POST /api/speed sets SpeedMode paused/1x/5x/max (env/models.py:11) via env/runtime.py:695. Operator/UI control.",
    },
    {
        "id": "control:rng_seed",
        "name": "rng_seed",
        "klass": "environment-control",
        "model_facing": False,
        "source": _ref("harness/eval/replay.py", 257, "--seed"),
        "notes": "RNG seeding exists only for eval replay (harness/eval/replay.py:257) and bench (harness/bench/cli.py:33); no live-run RNG API was found in env/ or harness/.",
    },
    {
        "id": "control:autopilot_cutscene",
        "name": "autopilot_cutscene",
        "klass": "autopilot-operational",
        "model_facing": False,
        "source": _ref(GYM_AGENT, 7263, "_autoplay_cutscene"),
        "notes": "Taps A through input-locked scripted scenes without spending LLM calls.",
    },
    {
        "id": "control:autopilot_continue",
        "name": "autopilot_continue",
        "klass": "autopilot-operational",
        "model_facing": False,
        "source": _ref(GYM_AGENT, 6708, "_autoplay_continue_save"),
        "notes": "Continues a Gen 1 battery save on Play/process start without LLM calls.",
    },
    {
        "id": "control:autopilot_ingame_save",
        "name": "autopilot_ingame_save",
        "klass": "autopilot-operational",
        "model_facing": False,
        "source": _ref(GYM_AGENT, 7165, "_autoplay_ingame_save"),
        "notes": "Periodic in-game SAVE menu macro (interval DEFAULT_INGAME_SAVE_INTERVAL_SEC, gym_agent.py:256).",
    },
    {
        "id": "control:autopilot_checkpoint_jumps",
        "name": "autopilot_checkpoint_jumps",
        "klass": "autopilot-progress",
        "model_facing": False,
        "source": _ref("env/runtime.py", 507, "resume_from_checkpoint"),
        "notes": "Checkpoint resume; _recover_lab_softlock (gym_agent.py:7591) also jumps to shared post-starter states to escape Oak's-lab softlocks.",
    },
    {
        "id": "control:autopilot_scripted_scene_completion",
        "name": "autopilot_scripted_scene_completion",
        "klass": "autopilot-progress",
        "model_facing": False,
        "source": _ref(GYM_AGENT, 7645, "_advance_frlg_oak_scene"),
        "notes": "Deterministic scripted transitions that complete fixed scenes without LLM turns (_advance_frlg_oak_scene:7645, _enter_frlg_route1_from_pallet:7745).",
    },
    {
        "id": "control:autopilot_rollback",
        "name": "autopilot_rollback",
        "klass": "autopilot-progress",
        "model_facing": False,
        "source": _ref("harness/meta.py", 813, "_rollback"),
        "notes": "Blackout/no-progress rollback to the milestone checkpoint (MetaConfig.auto_rollback, harness/meta.py:586).",
    },
    {
        "id": "control:history_wipe",
        "name": "history_wipe",
        "klass": "history-management",
        "model_facing": False,
        "source": _ref(GYM_AGENT, 7535, "self._history = [self._history[0]]"),
        "notes": "Circuit-breaker wipe keeps only the system prompt (gym_agent.py:7535); ROM-change wipe (gym_agent.py:1283); trimming to MAX_HISTORY_TURNS (gym_agent.py:8051).",
    },
    {
        "id": "control:model_switching",
        "name": "model_switching",
        "klass": "model-management",
        "model_facing": False,
        "source": _ref("harness/meta.py", 578, "POKEMON_AGENT_MODEL"),
        "notes": "POKEMON_AGENT_MODEL / POKEMON_ESCALATION_MODEL (harness/meta.py:563); resolved per call via MetaHarness.model() (harness/meta.py:946) and resolve_agent_model (harness/llm.py:276).",
    },
    {
        "id": "control:durable_memory_restore",
        "name": "durable_memory_restore",
        "klass": "memory-management",
        "model_facing": False,
        "source": _ref("harness/durable_memory.py", 432, "load_memory_file"),
        "notes": "Save-keyed file restore applied via _durable_memory_pending (gym_agent.py:1304); checkpoint sidecars via restore_history (gym_agent.py:997).",
    },
    {
        "id": "control:steer_injection",
        "name": "steer_injection",
        "klass": "human-input",
        "model_facing": False,
        "source": _ref("env/app.py", 310, "harness_steer"),
        "notes": "POST /api/harness/{id}/steer enqueues steer:<message>, drained by PokemonAgent.take_steering (harness/agent.py:133); reaches the model only as the O27 observation line.",
    },
]

# ── Package identity (descriptive metadata only; no gating in PR 1a) ──

SURFACE_PACKAGE = {
    "id": "O3-A2-P4",
    "observation_version": 3,
    "action_version": 2,
    "assistance_version": 4,
    "status": "descriptive only — no manifest emission, packages, or gating in PR 1a",
}
