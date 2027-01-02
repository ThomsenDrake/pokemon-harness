"""Core Pokemon gameplay turn loop and controller composition (`PokemonRunner`)."""
from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any, Callable, Mapping

from harness import PokemonAgent
from harness.actions.battle import (
    BattleController,
    BattleEnv,
    money_halved,
    party_all_fainted,
    party_fully_healed,
    party_has_living,
    real_party,
    two_option_menu_ready,
)
from harness.actions.menus import MenuActionController, MenuActionEnv
from harness.actions.navigation import (
    TURN_FRAMES,
    NavigationController,
    NavigationEnv,
)
from harness.actions.pathfinding import (
    bg_pc_tile,
    blocked_by_object,
    collision_constraints,
    connection_edge_tiles,
    is_exit_near,
    listed_exit_tiles,
    live_objects,
    object_on_tile,
    occupied_object_tiles,
    solid_goto_tile,
    source_warp_tile,
    warp_tiles,
)
from harness.actions.raw import (
    DEFAULT_WAIT_FRAMES,
    RawActionController,
    RawActionEnv,
    raw_party_count,
)
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    MEMORY_TOOL_NAMES,
    SYSTEM_PROMPT,
    TOOLS,
    TRUNCATION_RETRY_PROMPT,
    ToolRegistry,
    ToolRegistryEnv,
    parse_tool_arguments,
    system_prompt_for_config,
    tool_schemas_for_config,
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
from harness.llm import (
    LLMCallError,
    LLMCancelledError,
    LLMClient,
    LLMResponseParseError,
    assistant_content_present,
    completion_hit_cap,
    gym_completion_kwargs,
    gym_history_assistant_message,
    gym_system_message,
    provider_from_env,
    resolve_agent_model,
    sanitize_chat_messages,
)
from harness.memory.diagnostics import (
    CIRCUIT_BREAKER_PREFIX,
    MAX_RECENT_ACTIONS,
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
    WorkingMemory,
    WorkingMemoryEnv,
    normalize_note_text,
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
    ObservedComponent,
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
from harness.meta import FRLG_MILESTONES, MetaConfig, MetaHarness
from harness.perception import (
    EventTracker,
    EventTrackerEnv,
    InteractionTracker,
    InteractionTrackerEnv,
    ObservationBuilder,
    ObserverEnv,
    blackout_event_text,
    event_mentions_map,
    event_place,
    event_snapshot,
    extract_puzzle_state,
    format_interaction_record,
    format_puzzle_state,
    format_visible_objects,
    goto_history_outcome as _goto_history_outcome_impl,
    heal_event_text,
    identity_at_tile,
    inventory_delta,
    newly_fainted_names,
    objective_delta,
    parse_count_map,
    parse_interaction_record,
    parse_interaction_repeat,
    parse_open_interaction,
    parse_recent_events,
    parse_recent_interactions,
    parse_wild_battles,
    party_change_events,
    strip_image_urls as _strip_image_urls,
    trainer_battle_won,
    transition_blackout,
)
from harness.runtime.autoplay import (
    AutoplayController,
    AutoplayEnv,
    gen1_rom_loaded,
    label_int,
    safe_to_ingame_save,
    start_menu_save_index,
    yes_no_menu_open,
)
from harness.runtime.legacy_skips import LegacySkips, LegacySkipsEnv

MAX_TOOL_CALLS_PER_TURN = 6
MAX_HISTORY_TURNS = 10


def _cached(text: str) -> dict[str, Any]:
    return gym_system_message(text)


def replay_assistant_content(content: Any) -> Any:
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


_replay_assistant_content = replay_assistant_content


class _RunnerModelDescriptor:
    def __get__(self, instance: PokemonRunner | None, owner: type[PokemonRunner]) -> str:
        if instance is None:
            return resolve_agent_model()
        return instance._config.resolved_model()


class PokemonRunner(PokemonAgent):
    name = "Pokemon Runner"
    model: Any = _RunnerModelDescriptor()

    def _build_llm_client(self, config: HarnessConfig) -> Any:
        return LLMClient(
            provider_from_env(config=config),
            config=config,
            cancel_fn=self.should_stop,
        )

    def __init__(
        self,
        *,
        config: HarnessConfig | None = None,
        llm: Any | None = None,
        on_emit: Callable[[str, dict[str, Any]], None] | None = None,
        on_run_start: Callable[[], None] | None = None,
        on_turn_start: Callable[[], None] | None = None,
        on_turn_end: Callable[[int, bool], None] | None = None,
        on_post_observe: Callable[[int, bool], None] | None = None,
        **kwargs: Any,
    ) -> None:
        resolved_config = config if config is not None else HarnessConfig.from_env()
        super().__init__(config=resolved_config, **kwargs)
        self._config: HarnessConfig = resolved_config
        self._llm = llm if llm is not None else self._build_llm_client(resolved_config)
        self._on_emit = on_emit
        self._on_run_start = on_run_start
        self._on_turn_start = on_turn_start
        self._on_turn_end = on_turn_end
        self._on_post_observe = on_post_observe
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
                factual_journal=lambda: self._config.factual_journal,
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
                macro_clock=self._failed_goto_clock,
                discovered_map_ids=self._world_memory.visited_map_ids,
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
                world_state_counts=self._world_state_counts,
                nearby_untried_exits=self._nearby_untried_discovered_exits,
            )
        )
        self._events = EventTracker(
            EventTrackerEnv(
                run_confirmed=lambda: bool(self._run_confirmed),
                clear_run_confirmed=self._clear_run_confirmed,
                on_dirty=self._mark_durable_dirty,
                clock_hm=lambda: time.strftime("%H:%M"),
                turn_counter=lambda: self._failed_goto_clock(),
                lock=self._lock,
            )
        )
        self._interactions = InteractionTracker(
            InteractionTrackerEnv(
                turn_counter=lambda: int(self._turn_counter or 0),
                emit_safe=lambda event_type, payload: self._emit_safe(event_type, payload),
                on_dirty=self._mark_durable_dirty,
                goto_history_outcome=lambda result: self._goto_history_outcome(result),
            )
        )
        self._observer = ObservationBuilder(
            ObserverEnv(
                state=lambda: self.state(),
                sync_object_blockers=lambda st: self._sync_object_blockers(st),
                record_recent_events=lambda st, x, y: self._record_recent_events(st, x, y),
                perception_lines=lambda st, pk, x, y: self._perception_lines(st, pk, x, y),
                objective=lambda st: self._meta.objective(st, set(self._world)),
                select_objective=self._select_lifecycle_objective,
                guidance_mode=lambda: getattr(
                    self._meta.config, "guidance_mode", "walkthrough"
                ),
                current_objective_key=lambda st: self._current_objective_key(st),
                notes_objective_key=lambda: self._notes_objective_key,
                sync_memory_lifecycle=lambda key, st, obj: self._sync_memory_lifecycle(
                    key, st, obj
                ),
                format_steer_observation=lambda steer: self._format_steer_observation(steer),
                observation_save_hints=lambda state: self._autoplay.observation_save_hints(
                    state
                ),
                input_locked=lambda: self._input_locked(),
                two_option_menu_ready=lambda pk: self._two_option_menu_ready(pk),
                nav_result=lambda st, x, y: self._nav_result(st, x, y),
                observe_current_component=lambda st, x, y, pk=None: self._nav.observe_current_component(
                    st, x, y, pokemon=pk
                ),
                format_exits=lambda st, x, y, exits: self._format_exits(st, x, y, exits),
                format_area_exits=lambda st, x, y, exits, conns: self._format_area_exits(
                    st, x, y, exits, conns
                ),
                format_connections=lambda st, x, y, conns: self._format_connections(
                    st, x, y, conns
                ),
                format_tall_grass=lambda st, x, y: self._nav.format_tall_grass(
                    st, x, y
                ),
                reachability_event=lambda st, x, y, nav: self._reachability_event(
                    st, x, y, nav
                ),
                emit_safe=lambda event_type, payload: self._emit_safe(event_type, payload),
                format_visible_objects=lambda st, x, y: self._format_visible_objects(
                    st, x, y
                ),
                format_puzzle_state=lambda state, st: self._format_puzzle_state(
                    state, st
                ),
                format_failed_gotos=lambda st, x, y: self._format_failed_gotos(st, x, y),
                format_pending_goto=lambda st, x, y: self._format_pending_goto(st, x, y),
                format_visited_maps=lambda st: self._format_visited_maps(st),
                format_explored=lambda st, x, y: self._format_explored(st, x, y),
                nearby_walls=lambda st, map_id, x, y: self._nearby_walls(
                    st, map_id, x, y
                ),
                loop_count_paused=lambda st: self._loop_count_paused(st),
                is_looping=lambda map_id, x, y: self._is_looping(map_id, x, y),
                increment_loop_streak=self._increment_loop_streak,
                reset_loop_streak=self._reset_loop_streak,
                format_stall_telemetry=lambda st, x, y: self._diagnostics.format_stall_telemetry(
                    st, x, y
                ),
                update_unchanged_map_stall=lambda st: self._diagnostics.update_unchanged_map_stall(
                    st
                ),
                is_unchanged_map_stalled=lambda: self._diagnostics.is_unchanged_map_stalled(),
                format_unchanged_map_stall_telemetry=lambda st, x, y: self._diagnostics.format_unchanged_map_stall_telemetry(
                    st, x, y
                ),
                update_macro_progress=lambda st: self._diagnostics.update_macro_progress(
                    st
                ),
                is_macro_progress_stalled=lambda: self._diagnostics.is_macro_progress_stalled(),
                format_macro_progress_stall_telemetry=lambda st, x, y: self._diagnostics.format_macro_progress_stall_telemetry(
                    st, x, y
                ),
                format_circuit_breaker=lambda st, x, y: self._format_circuit_breaker(
                    st, x, y
                ),
                breaker_evidence=lambda: self._breaker_evidence,
                format_route_loop=lambda st, x, y: self._format_route_loop(st, x, y),
                format_recent_events=lambda st: self._format_recent_events(st),
                observe_factual_journal=lambda st, pk: self._observe_factual_journal(
                    st, pk
                ),
                format_factual_journal=lambda: self._format_factual_journal(),
                format_plan=lambda: self._format_plan(),
                format_notes=lambda: self._format_notes(),
                render_guidance=lambda st, obj: self._meta.render_guidance(
                    st, objective=obj
                ),
                last_input_line=lambda: self._last_input_line,
                format_interaction_lines=lambda: self._format_interaction_lines(),
                format_interaction_lines_for_map=lambda map_id: self._format_interaction_lines(
                    map_id
                ),
                goto_history_outcome=lambda result: self._goto_history_outcome(result),
                include_cut_trees=self._include_cut_trees,
            )
        )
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
                rom_oracle_nav=lambda: self._config.rom_oracle_nav,
                eval_mode=self._eval_raw_mode,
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
                eval_mode=self._eval_raw_mode,
            )
        )
        self._menus = MenuActionController(
            MenuActionEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                should_stop=lambda: self.should_stop(),
                two_option_menu_ready=lambda pokemon: self._two_option_menu_ready(pokemon),
                on_screen_observed=lambda status, pokemon: self._observe_factual_journal(
                    status, pokemon
                ),
            )
        )
        self._raw_actions = RawActionController(
            RawActionEnv(
                state=lambda: self.state(),
                status=lambda: self._status(),
                snapshot_status=lambda: self._snapshot_status(),
                position=lambda st: self._position(st),
                press=lambda button: self.press(button),
                sequence=lambda steps: self.sequence(steps),
                facing_direction=lambda: self._facing_direction(),
                overworld_movement_attempt=lambda: self._overworld_movement_attempt(),
                text_box_holds_control=lambda: self._text_box_holds_control(),
                forget_wall=lambda map_id, x, y, direction: self._forget_wall(
                    map_id, x, y, direction
                ),
                record_wall=lambda map_id, x, y, direction, before_status: self._record_wall(
                    map_id, x, y, direction, before_status=before_status
                ),
                record_taken_warp=lambda src_status, src_xy, direction: self._record_taken_warp(
                    src_status, src_xy, direction
                ),
                record_tile_visit=lambda st=None: self._record_tile_visit(st),
                perception_snapshot=lambda: self._perception_snapshot(),
                update_interaction=lambda name, args, before, after: self._update_interaction(
                    name, args, before, after
                ),
                on_guidance_interaction=lambda key: self._meta.guidance.interaction(key),
                party_count=lambda: self._party_count(),
                tool_goto=lambda tx, ty: self._tool_goto(tx, ty),
                tool_goto_adjacent=lambda tx, ty: self._nav.tool_goto(
                    tx, ty, approach_adjacent=True
                ),
                should_stop=lambda: self.should_stop(),
                eval_mode=self._eval_raw_mode,
            )
        )
        self._tools = ToolRegistry(
            ToolRegistryEnv(
                tool_move=lambda direction, steps: self._tool_move(direction, steps),
                tool_goto=lambda tx, ty: self._tool_goto(tx, ty),
                tool_press=lambda buttons: self._tool_press(buttons),
                tool_battle_move=lambda slot: self._tool_battle_move(slot),
                tool_take_starter=lambda: self._tool_take_starter(),
                tool_run_away=lambda: self._tool_run_away(),
                tool_note=lambda args: self._tool_note(args),
                tool_update_memory=lambda args: self._tool_update_memory(args),
                tool_interact=lambda x, y: self._tool_interact(x, y),
                tool_travel_to=lambda destination: self._tool_travel_to(destination),
                tool_battle_switch=lambda party_slot: self._tool_battle_switch(party_slot),
                tool_battle_use_item=lambda item_name, target_slot: self._tool_battle_use_item(
                    item_name, target_slot
                ),
                tool_use_item=lambda item_name, target_slot: self._tool_use_item(
                    item_name, target_slot
                ),
                tool_party_action=lambda action, slot, second_slot, move_name, fly_destination: self._tool_party_action(
                    action, slot, second_slot, move_name, fly_destination
                ),
                tool_shop=lambda action, item_name, quantity: self._tool_shop(
                    action, item_name, quantity
                ),
                tool_pc_pokemon=lambda action, slot, box: self._tool_pc_pokemon(
                    action, slot, box
                ),
                dispatch_tool=lambda name, args: self._dispatch_tool(name, args),
                perception_snapshot=lambda: self._perception_snapshot(),
                record_last_input=lambda name, args, before, after, result: self._record_last_input(
                    name, args, before, after, result
                ),
                update_interaction=lambda name, args, before, after: self._update_interaction(
                    name, args, before, after
                ),
                history_action_summary=lambda actions: self._history_action_summary(actions),
                set_last_tool=self._set_last_tool,
                append_recent_action=self._append_recent_action,
                sync_breaker_after_action=lambda result: self._sync_breaker_after_action(result),
            ),
            schemas=tool_schemas_for_config(resolved_config),
            system_prompt=system_prompt_for_config(resolved_config),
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
        self.force_memory_seed = False
        self.memory_seed_applied = False
        self.memory_seed_rejected_reason: str | None = None
        self.memory_play_time_bypass: str | None = None
        self.memory_seed_notes_active_start: int | None = None
        self.memory_seed_notes_archived_start: int | None = None
        self._memory_seed_logged = False
        self.stop_reason: str | None = None
        self.last_run_manifest: dict[str, Any] | None = None

    def screenshot_bytes(self) -> bytes:
        getter = getattr(self._client, "get_screenshot_bytes", None)
        if callable(getter):
            png = getter()
            if isinstance(png, bytes):
                return png
        return super().screenshot_bytes()

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        turn_id: str | None = None,
    ) -> None:
        super().emit(event_type, payload, turn_id=turn_id)
        if self._on_emit is not None:
            self._on_emit(event_type, payload)

    def _mark_durable_dirty(self) -> None:
        self._durable_memory_dirty = True

    def _clear_run_confirmed(self) -> None:
        self._run_confirmed = False

    def _increment_loop_streak(self) -> None:
        self._loop_streak += 1

    def _reset_loop_streak(self) -> None:
        self._loop_streak = 0

    def _set_last_tool(self, payload: dict[str, Any]) -> None:
        self._last_tool = payload

    def _append_recent_action(self, summary: str) -> None:
        self._recent_actions.append(summary)
        self._recent_actions = self._recent_actions[-MAX_RECENT_ACTIONS:]

    def _select_lifecycle_objective(self, status: dict[str, Any]) -> Any:
        select_fn = getattr(self._meta, "select_objective", None)
        if callable(select_fn):
            return select_fn(status, set(self._world))
        return None

    def _commit_circuit_breaker(
        self, record: dict[str, Any] | None, evidence: str
    ) -> None:
        with self._lock:
            if self._config.destructive_breaker_wipe:
                self._history = [self._history[0]] if self._history else []
            self._diagnostics.migrate_legacy_breaker_notes()
            self._diagnostics.circuit_breaker_note = record
            self._diagnostics.breaker_evidence = evidence
            self._durable_memory_dirty = True

    @property
    def _plan(self) -> str:
        return self._working_memory.plan

    @_plan.setter
    def _plan(self, value: str) -> None:
        self._working_memory.plan = value

    @property
    def _factual_journal(self):
        return self._working_memory.factual_journal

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
    def _map_components(self) -> dict[int, list[ObservedComponent]]:
        return self._world_memory.map_components

    @_map_components.setter
    def _map_components(self, value: dict[int, list[ObservedComponent]]) -> None:
        self._world_memory.map_components = value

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

    @property
    def _last_input_line(self) -> str | None:
        return self._interactions.last_input_line

    @_last_input_line.setter
    def _last_input_line(self, value: str | None) -> None:
        self._interactions.last_input_line = value

    @property
    def _open_interaction(self) -> dict[str, Any] | None:
        return self._interactions.open_interaction

    @_open_interaction.setter
    def _open_interaction(self, value: dict[str, Any] | None) -> None:
        self._interactions.open_interaction = value

    @property
    def _recent_interactions(self) -> list[dict[str, Any]]:
        return self._interactions.recent_interactions

    @_recent_interactions.setter
    def _recent_interactions(self, value: list[dict[str, Any]]) -> None:
        self._interactions.recent_interactions = value

    @property
    def _interaction_empty_streaks(self) -> dict[str, int]:
        return self._interactions.interaction_empty_streaks

    @_interaction_empty_streaks.setter
    def _interaction_empty_streaks(self, value: dict[str, int]) -> None:
        self._interactions.interaction_empty_streaks = value

    @property
    def _interaction_totals(self) -> dict[str, int]:
        return self._interactions.interaction_totals

    @_interaction_totals.setter
    def _interaction_totals(self, value: dict[str, int]) -> None:
        self._interactions.interaction_totals = value

    @property
    def _interaction_repeat_note(self) -> dict[str, Any] | None:
        return self._interactions.interaction_repeat_note

    @_interaction_repeat_note.setter
    def _interaction_repeat_note(self, value: dict[str, Any] | None) -> None:
        self._interactions.interaction_repeat_note = value

    @property
    def _recent_events(self) -> list[str]:
        return self._events.recent_events

    @_recent_events.setter
    def _recent_events(self, value: list[str]) -> None:
        self._events.recent_events = value

    @property
    def _wild_battles(self) -> dict[str, int]:
        return self._events.wild_battles

    @_wild_battles.setter
    def _wild_battles(self, value: dict[str, int]) -> None:
        self._events.wild_battles = value

    @property
    def _event_prev(self) -> dict[str, Any] | None:
        return self._events.event_prev

    @_event_prev.setter
    def _event_prev(self, value: dict[str, Any] | None) -> None:
        self._events.event_prev = value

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
                **self._events.serialize(),
                **self._interactions.serialize(),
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
            self._events.restore(data)
            self._interactions.restore(data)
            self._autoplay.restore_last_save_timestamp(data.get("last_ingame_save_unix"))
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
            self._events.clear()
            self._interactions.clear()
            self._autoplay.clear_save_history()
        self._meta.restore({})

    def _prepare_durable_memory(self) -> None:
        """Read the save-keyed file at Play. Apply later, once identity is known."""
        if self._durable_memory_applied and self.force_memory_seed:
            return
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
        reason = memory_mismatch_reason(stored, current)
        if (
            self.force_memory_seed
            and isinstance(reason, str)
            and "ahead of save" in reason
        ):
            self.memory_play_time_bypass = reason
            return None
        if self.force_memory_seed and reason:
            self.memory_seed_rejected_reason = reason
        return reason

    def _log_forced_memory_seed(self) -> None:
        active = self.memory_seed_notes_active_start or 0
        archived = self.memory_seed_notes_archived_start or 0
        bypass = self.memory_play_time_bypass
        detail = f" ({bypass}; live play_time guard bypassed)" if bypass else ""
        message = (
            f"FORCE-LOADED replay memory seed: {active} active notes, "
            f"{archived} archived notes{detail}"
        )
        print(message, flush=True)
        self._emit_safe(
            "lifecycle",
            {
                "status": "eval_memory_seed_force_loaded",
                "notes_active": active,
                "notes_archived": archived,
                "play_time_bypass": bypass,
                "message": message,
            },
        )
        self._memory_seed_logged = True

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
        self.memory_seed_applied = True
        if self.memory_seed_notes_active_start is None:
            self.memory_seed_notes_active_start = len(self._active_note_records())
            self.memory_seed_notes_archived_start = self._archived_note_count()
        if self.force_memory_seed and not self._memory_seed_logged:
            self._log_forced_memory_seed()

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
        return self._observer.status()

    def _position(self, status: dict[str, Any]) -> tuple[int | None, int | None]:
        return self._observer.position(status)

    def _pokemon_labels(self, snapshot: dict[str, Any] | None) -> dict[str, Any]:
        return self._observer.pokemon_labels(snapshot)

    def _input_locked(self, pokemon: dict[str, Any] | None = None) -> bool:
        return self._autoplay.input_locked(pokemon)

    def _observation_text(self, status: dict[str, Any], steer: list[str] | None = None) -> str:
        return self._observer.observation_text(status, steer=steer)

    def _perception_lines(
        self,
        status: dict[str, Any],
        pokemon: dict[str, Any],
        x: Any,
        y: Any,
    ) -> list[str]:
        return self._observer.perception_lines(status, pokemon, x, y)

    def _perception_log_fields(self, status: dict[str, Any]) -> dict[str, Any]:
        return self._observer.perception_log_fields(status)

    def _perception_snapshot(self) -> dict[str, Any]:
        return self._observer.perception_snapshot()

    def _last_input_result_bits(
        self, name: str, result: dict[str, Any] | None
    ) -> list[str]:
        return self._interactions.last_input_result_bits(name, result)

    def _record_last_input(
        self,
        name: str,
        args: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        result: dict[str, Any] | None = None,
    ) -> None:
        self._interactions.record_last_input(name, args, before, after, result)

    def _parse_count_map(self, raw: Any) -> dict[str, int]:
        return parse_count_map(raw)

    def _parse_recent_interactions(self, raw: Any) -> list[dict[str, Any]]:
        return parse_recent_interactions(raw)

    def _parse_interaction_record(self, raw: Any) -> dict[str, Any] | None:
        return parse_interaction_record(raw)

    def _parse_open_interaction(self, raw: Any) -> dict[str, Any] | None:
        return parse_open_interaction(raw)

    def _parse_interaction_repeat(self, raw: Any) -> dict[str, Any] | None:
        return parse_interaction_repeat(raw)

    def _inventory_delta(self, before: dict[str, Any], after: dict[str, Any]) -> list[str]:
        return inventory_delta(before, after)

    def _objective_delta(self, opened: dict[str, Any]) -> str:
        return objective_delta(opened)

    def _refresh_open_interaction(self, snapshot: dict[str, Any]) -> None:
        self._interactions.refresh_open_interaction(snapshot)

    def _complete_open_interaction(self) -> None:
        self._interactions.complete_open_interaction()

    def _note_interaction_repeat(self, record: dict[str, Any]) -> None:
        self._interactions.note_interaction_repeat(record)

    def _update_interaction(
        self,
        name: str,
        args: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
    ) -> None:
        self._interactions.update_interaction(name, args, before, after)

    def _format_interaction_record(self, record: dict[str, Any]) -> str:
        return format_interaction_record(record)

    def _format_interaction_repeat(self, current_map_id: Any = None) -> str:
        return self._interactions.format_interaction_repeat(current_map_id)

    def _format_interaction_lines(self, current_map_id: Any = None) -> list[str]:
        return self._interactions.format_interaction_lines(current_map_id)

    def _identity_at_tile(self, status: dict[str, Any], tx: int, ty: int) -> str:
        return identity_at_tile(status, tx, ty)

    def _last_empty_interaction_matches(
        self, map_id: Any, tx: int, ty: int, target_id: str = ""
    ) -> bool:
        return self._interactions.last_empty_interaction_matches(
            map_id, tx, ty, target_id
        )

    def _include_cut_trees(self) -> bool:
        return bool(self._config.semantic_actions or not self._config.rom_oracle_nav)

    def _eval_raw_mode(self) -> bool:
        return bool(self._config.semantic_actions or not self._config.rom_oracle_nav)

    def _world_state_counts(self, map_id: Any) -> tuple[int, int, int]:
        visited_count = (
            len(self._world_memory.tiles.get(map_id, ()))
            if isinstance(map_id, int)
            else 0
        )
        return (
            visited_count,
            len(self._world_memory.warps),
            len(self._world_memory.crossed_connections),
        )

    def _nearby_untried_discovered_exits(
        self, status: Mapping[str, Any], x: Any, y: Any
    ) -> list[str]:
        map_id = status.get("map_id")
        if not isinstance(map_id, int):
            return []
        st_dict = dict(status)
        reachable_warps: set[tuple[int, int]] | None = None
        reachable_conns: set[str] | None = None
        reachable = self._nav.current_reachable_tiles(st_dict, x, y)
        if reachable is not None:
            reachable_warps = set()
            for exit_tile in st_dict.get("exits") or []:
                if not isinstance(exit_tile, Mapping):
                    continue
                ex, ey = exit_tile.get("x"), exit_tile.get("y")
                if isinstance(ex, int) and isinstance(ey, int) and (ex, ey) in reachable:
                    reachable_warps.add((ex, ey))
            reachable_conns = set()
            conns = st_dict.get("connections") or {}
            if isinstance(conns, Mapping) and conns:
                _walls, _hops, bounds = self._nav.pathing_walls(st_dict, map_id)
                if bounds is not None:
                    learned = self._world_memory.walls.get(map_id, set())
                    for direction in conns:
                        if not isinstance(direction, str):
                            continue
                        cardinal = direction.strip().lower()
                        edge_tiles = connection_edge_tiles(
                            st_dict, cardinal, bounds, learned
                        )
                        if any(tile in reachable for tile in edge_tiles):
                            reachable_conns.add(cardinal)
        return self._world_memory.nearby_untried_discovered_exits(
            map_id,
            reachable_warps=reachable_warps,
            reachable_connections=reachable_conns,
        )

    def _format_visible_objects(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> list[str]:
        return format_visible_objects(
            status,
            x,
            y,
            include_cut_trees=self._include_cut_trees(),
            reachable=self._nav.current_reachable_tiles(status, x, y),
        )

    def _format_puzzle_state(
        self, state: dict[str, Any], status: dict[str, Any]
    ) -> str | None:
        if not self._config.puzzle_state:
            return None
        return format_puzzle_state(extract_puzzle_state(state, status))

    def _event_mentions_map(self, line: str, status: dict[str, Any]) -> bool:
        return event_mentions_map(line, status)

    def _format_recent_events(self, status: dict[str, Any] | None = None) -> list[str]:
        return self._events.format_recent_events(status)

    @staticmethod
    def _parse_recent_events(raw: Any) -> list[str]:
        return parse_recent_events(raw)

    @staticmethod
    def _parse_wild_battles(raw: Any) -> dict[str, int]:
        return parse_wild_battles(raw)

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
        return event_snapshot(status, x, y)

    @staticmethod
    def _event_place(snapshot: dict[str, Any]) -> str:
        return event_place(snapshot)

    def _append_recent_event(self, text: str) -> None:
        self._events.append_recent_event(text)

    def _record_recent_events(self, status: dict[str, Any], x: Any, y: Any) -> None:
        self._events.record_recent_events(status, x, y)

    def _events_from_transition(
        self, prev: dict[str, Any], curr: dict[str, Any]
    ) -> tuple[list[str], bool]:
        return self._events.events_from_transition(prev, curr)

    @staticmethod
    def _trainer_battle_won(prev: dict[str, Any], curr: dict[str, Any]) -> bool:
        return trainer_battle_won(prev, curr)

    @staticmethod
    def _newly_fainted_names(prev: dict[str, Any], curr: dict[str, Any]) -> list[str]:
        return newly_fainted_names(prev, curr)

    def _transition_blackout(self, prev: dict[str, Any], curr: dict[str, Any]) -> bool:
        return transition_blackout(prev, curr)

    def _blackout_event_text(
        self, prev: dict[str, Any], curr: dict[str, Any], fainted: list[str]
    ) -> str:
        return blackout_event_text(prev, curr, fainted)

    def _heal_event_text(self, prev: dict[str, Any], curr: dict[str, Any]) -> str | None:
        return heal_event_text(prev, curr)

    def _party_change_events(
        self, prev: dict[str, Any], curr: dict[str, Any]
    ) -> list[str]:
        return party_change_events(prev, curr)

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
            rom_oracle_nav=self._config.rom_oracle_nav,
        )

    def _format_visited_maps(self, status: dict[str, Any]) -> str:
        return self._world_memory.format_visited_maps(
            status,
            rom_oracle_nav=self._config.rom_oracle_nav,
        )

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
        self._world_memory.remember_tile(map_id, x, y)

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

    def _wait_move_settle(self) -> bool:
        return self._nav.wait_move_settle()

    def _single_step(self, direction: str, before_map: Any) -> bool:
        return self._nav.single_step(direction, before_map)

    def _is_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> bool:
        return self._world_memory.is_wall(map_id, x, y, direction)

    def _tool_move(self, direction: str, steps: int) -> dict[str, Any]:
        return self._nav.tool_move(direction, steps)

    def _tool_goto(self, tx: int, ty: int) -> dict[str, Any]:
        return self._nav.tool_goto(tx, ty)

    def _tool_travel_to(self, destination: str) -> dict[str, Any]:
        return self._nav.tool_travel_to(destination)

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

    def _format_area_exits(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        exits: list[dict[str, Any]],
        conns: dict[str, str],
    ) -> str:
        return self._nav.format_area_exits(status, x, y, exits, conns)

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
        return self._raw_actions.tool_press(buttons)

    def _tool_interact(
        self, x: int | None = None, y: int | None = None
    ) -> dict[str, Any]:
        return self._raw_actions.tool_interact(x=x, y=y)

    def _tool_wait(self, frames: int = DEFAULT_WAIT_FRAMES) -> dict[str, Any]:
        return self._raw_actions.tool_wait(frames)

    def _party_count(self) -> int:
        return raw_party_count(self.state())

    def _tool_take_starter(self) -> dict[str, Any]:
        return self._raw_actions.tool_take_starter()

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

    def _tool_battle_switch(self, party_slot: int) -> dict[str, Any]:
        return self._battle.battle_switch(party_slot)

    def _tool_battle_use_item(
        self, item_name: str, target_slot: int | None = None
    ) -> dict[str, Any]:
        return self._battle.battle_use_item(item_name, target_slot=target_slot)

    def _tool_use_item(
        self, item_name: str, target_slot: int | None = None
    ) -> dict[str, Any]:
        return self._menus.tool_use_item(item_name, target_slot=target_slot)

    def _tool_party_action(
        self,
        action: str,
        slot: int,
        second_slot: int | None = None,
        move_name: str | None = None,
        fly_destination: str | None = None,
    ) -> dict[str, Any]:
        return self._menus.tool_party_action(
            action,
            slot,
            second_slot=second_slot,
            move_name=move_name,
            fly_destination=fly_destination,
        )

    def _tool_shop(
        self, action: str, item_name: str | None = None, quantity: int = 1
    ) -> dict[str, Any]:
        return self._menus.tool_shop(action, item_name=item_name, quantity=quantity)

    def _tool_pc_pokemon(
        self, action: str, slot: int | None = None, box: int | None = None
    ) -> dict[str, Any]:
        result = self._menus.tool_pc_pokemon(action, slot=slot, box=box)
        if result.get("ok") and str(action).strip().lower() == "change_box":
            self._commit_durable_memory()
        return result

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
        prev_key = self._working_memory.notes_objective_key
        self._working_memory.sync_memory_lifecycle(objective_key, status, objective)
        if prev_key and self._working_memory.notes_objective_key != prev_key:
            self._mark_route_discovery()

    def _format_steer_observation(self, steer: list[str] | None) -> str:
        return self._working_memory.format_steer_observation(steer)

    def _note_index(self, raw: Any, count: int) -> tuple[int | None, dict[str, Any] | None]:
        return validate_note_index(raw, count)

    def _format_plan(self) -> str:
        return self._working_memory.format_plan()

    def _format_factual_journal(self) -> str:
        return self._working_memory.format_factual_journal()

    def _observe_factual_journal(
        self,
        status: dict[str, Any],
        pokemon: dict[str, Any] | None = None,
    ) -> bool:
        with self._lock:
            return self._working_memory.observe_state(status, pokemon)

    def _tool_note(self, args: dict[str, Any] | str) -> dict[str, Any]:
        with self._lock:
            return self._working_memory.tool_note(args)

    def _tool_update_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {"error": "invalid tool arguments: expected JSON object"}
        with self._lock:
            return self._working_memory.tool_update_memory(
                plan=args.get("plan"),
                note_op=args.get("note_op"),
                note_index=args.get("note_index"),
                note_text=args.get("note_text"),
            )

    def _execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._tools.execute_tool(name, args)

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        return self._tools.dispatch_tool(name, args)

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
        tools_reg = getattr(self, "_tools", None)
        if tools_reg is not None:
            return tools_reg.system_prompt
        return system_prompt_for_config(getattr(self, "_config", None))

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
            if (self._config.durable_memory or self.force_memory_seed)
            else None
        )
        tools_reg = getattr(self, "_tools", None)
        tool_schemas = (
            tools_reg.schemas
            if tools_reg is not None
            else tool_schemas_for_config(self._config)
        )
        manifest = build_run_manifest(
            self._config,
            system_prompt=self._active_system_prompt(),
            tool_schemas=tool_schemas,
            resolved_model=self._active_model(),
            rom_sha256=file_sha256(rom_path) if isinstance(rom_path, str) else None,
            start_state_sha256=file_sha256(start_state_path),
            memory_seed_sha256=memory_seed_sha256,
        )
        self.last_run_manifest = manifest
        self._emit_safe("run_manifest", manifest)
        return manifest

    def run(self) -> None:
        with self._lock:
            if not self._history:
                self._history = [
                    gym_system_message(self._tools.system_prompt, config=self._config)
                ]
        self._run_cost = 0.0
        self.stop_reason = None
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

        if self._on_run_start is not None:
            self._on_run_start()

        try:
            self._run_loop()
        finally:
            self._persist_durable_memory(force=True)
            self._checkpoint_sidecar_applied = False

    def _run_loop(self) -> None:
        while not self.should_stop():
            if self._max_turns and self._turn_counter >= self._max_turns:
                self._flush_ingame_save_before_exit()
                self.stop_reason = "max_turns_reached"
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
                self.stop_reason = "all_milestones_complete"
                self.emit("lifecycle", {"status": "all_milestones_complete"})
                return
            milestone = self._meta.current_milestone(status_now)
            goal_label = milestone.label if milestone is not None else "Champion"
            reached = len(self._meta.state.reached)
            if reached > self._last_ms_count:
                self._last_ms_count = reached
                self._stall_base_turn = self._turn_counter
            elif self._stall_turns and (self._turn_counter - self._stall_base_turn) >= self._stall_turns:
                self._flush_ingame_save_before_exit()
                self.stop_reason = "stalled"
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
                    self._autoplay_ingame_save()
                    if counted_turn:
                        prev_reached = len(self._meta.state.reached)
                        verdict = self._meta.observe(self._status(), self._run_cost)
                        if len(self._meta.state.reached) > prev_reached:
                            self._mark_route_discovery()
                    else:
                        verdict = {
                            "rolled_back": False,
                            "over_budget": self._run_cost >= self._meta.config.budget_usd,
                        }
                    if self._on_post_observe is not None:
                        self._on_post_observe(int(self._turn_counter or 0), counted_turn)
                finally:
                    if restore_speed is not None:
                        self._client.set_speed(restore_speed)

                if verdict["over_budget"]:
                    self._flush_ingame_save_before_exit()
                    self.stop_reason = "budget_exceeded"
                    self.emit("budget_exceeded", {
                        "run_cost_usd": self._run_cost,
                        "limit_usd": self._meta.config.budget_usd,
                    })
                    return
                if verdict["rolled_back"]:
                    self._persist_durable_memory(force=True)
                    continue
                self._persist_durable_memory()
        if self.stop_reason is None:
            self.stop_reason = "stopped"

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
                exploration_epoch = self._route_epoch + sum(
                    len(tiles) for tiles in self._world_memory.tiles.values()
                )
                self.emit("objective", guidance.tick(objective, objective.bits, exploration_epoch, paused))
        except Exception as exc:
            (
                guidance.key, guidance.exploration_turns, guidance.objective_turns, guidance.tier,
                guidance.last_objective, guidance._epoch, guidance._seen_bits, advances,
            ) = hint
            guidance._advances = advances
            guidance.error = type(exc).__name__
            self._note_objective_error(guidance.last_objective)

    def _execute_structured_tool_calls(
        self,
        tool_calls: list[Any],
        raw_content: Any,
        messages: list[dict[str, Any]],
        actions: list[dict[str, Any]],
        *,
        memory_already_used: bool = False,
    ) -> tuple[bool, bool]:
        messages.append({
            "role": "assistant",
            "content": _replay_assistant_content(raw_content),
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ],
        })
        if not self._config.free_memory_turn:
            for tc in tool_calls:
                args, args_error = parse_tool_arguments(tc.function.arguments)
                if args is None:
                    result: dict[str, Any] = {
                        "error": args_error or "invalid tool arguments: expected JSON object"
                    }
                    actions.append({"tool": tc.function.name, "args": {}, "result": result})
                else:
                    result = self._execute_tool(tc.function.name, args)
                    actions.append({"tool": tc.function.name, "args": args, "result": result})
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)}
                )
            return False, True

        memory_call: tuple[int, Any, dict[str, Any]] | None = None
        game_call: tuple[int, Any, dict[str, Any]] | None = None
        results_by_idx: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}

        for idx, tc in enumerate(tool_calls):
            name = tc.function.name
            args, args_error = parse_tool_arguments(tc.function.arguments)
            if args is None:
                results_by_idx[idx] = (
                    {},
                    {"error": args_error or "invalid tool arguments: expected JSON object"},
                )
                continue
            if name in MEMORY_TOOL_NAMES:
                if memory_call is None and not memory_already_used:
                    memory_call = (idx, tc, args)
                else:
                    results_by_idx[idx] = (
                        args,
                        {
                            "error": (
                                "at most one memory tool (update_memory/note) may be called per turn"
                            )
                        },
                    )
            else:
                if game_call is None:
                    game_call = (idx, tc, args)
                else:
                    results_by_idx[idx] = (
                        args,
                        {"error": "at most one game tool may be called per turn"},
                    )

        executed_indices: set[int] = set()
        if memory_call is not None:
            idx, tc, args = memory_call
            result = self._execute_tool(tc.function.name, args)
            results_by_idx[idx] = (args, result)
            executed_indices.add(idx)
            actions.append({"tool": tc.function.name, "args": args, "result": result})
        if game_call is not None:
            idx, tc, args = game_call
            result = self._execute_tool(tc.function.name, args)
            results_by_idx[idx] = (args, result)
            executed_indices.add(idx)
            actions.append({"tool": tc.function.name, "args": args, "result": result})

        for idx, tc in enumerate(tool_calls):
            args_rec, res_rec = results_by_idx[idx]
            if idx not in executed_indices:
                actions.append({"tool": tc.function.name, "args": args_rec, "result": res_rec})
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res_rec)}
            )
        return memory_call is not None, game_call is not None

    def _execute_text_tool_calls(
        self,
        parsed_calls: list[tuple[str, dict[str, Any]]],
        actions: list[dict[str, Any]],
        *,
        memory_already_used: bool = False,
    ) -> tuple[bool, bool]:
        memory_call: tuple[int, str, dict[str, Any]] | None = None
        game_call: tuple[int, str, dict[str, Any]] | None = None
        rejected: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

        for idx, (name, args) in enumerate(parsed_calls):
            if name in MEMORY_TOOL_NAMES:
                if memory_call is None and not memory_already_used:
                    memory_call = (idx, name, args)
                else:
                    rejected.append(
                        (
                            name,
                            args,
                            {
                                "error": (
                                    "at most one memory tool (update_memory/note) may be called per turn"
                                )
                            },
                        )
                    )
            else:
                if game_call is None:
                    game_call = (idx, name, args)
                else:
                    rejected.append(
                        (
                            name,
                            args,
                            {"error": "at most one game tool may be called per turn"},
                        )
                    )

        if memory_call is not None:
            _idx, name, args = memory_call
            result = self._execute_tool(name, args)
            actions.append({"tool": name, "args": args, "result": result, "via": "text"})
        if game_call is not None:
            _idx, name, args = game_call
            result = self._execute_tool(name, args)
            actions.append({"tool": name, "args": args, "result": result, "via": "text"})
        for name, args, err_result in rejected:
            actions.append({"tool": name, "args": args, "result": err_result, "via": "text"})
        return memory_call is not None, game_call is not None

    def _play_one_turn(self) -> bool:
        if self._on_turn_start is not None:
            self._on_turn_start()
        counted = self._play_one_turn_body()
        if self._on_turn_end is not None:
            self._on_turn_end(int(self._turn_counter or 0), counted)
        return counted

    def _play_one_turn_body(self) -> bool:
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

        turn_prompt = (
            "\n\nCall one game tool (optionally paired with update_memory in the same turn)."
            if self._config.free_memory_turn
            else "\n\nCall exactly one tool."
        )
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(png).decode()}"}},
                {"type": "text", "text": observation + turn_prompt},
            ],
        }
        with self._lock:
            messages: list[dict[str, Any]] = sanitize_chat_messages(self._history + [user_msg])

        model = self._meta.model()
        actions: list[dict[str, Any]] = []
        last_response = None
        llm_failed = False
        truncation_retried = False
        memory_used_this_turn = False
        game_used_this_turn = False
        completion_cap = self._config.resolved_max_tokens()
        for _ in range(MAX_TOOL_CALLS_PER_TURN):
            if self.should_stop():
                break
            try:
                response = self._llm.chat(
                    messages,
                    model=model,
                    tools=self._tools.schemas,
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
                if self._config.free_memory_turn:
                    parsed_calls = self._tools.parse_text_calls(response.content)
                    if parsed_calls:
                        did_mem, did_game = self._execute_text_tool_calls(
                            parsed_calls,
                            actions,
                            memory_already_used=memory_used_this_turn,
                        )
                        if did_mem:
                            memory_used_this_turn = True
                        if did_game:
                            game_used_this_turn = True
                        if game_used_this_turn:
                            break
                        if memory_used_this_turn:
                            raw_content = getattr(raw_msg, "content", None)
                            if assistant_content_present(raw_content):
                                messages.append({
                                    "role": "assistant",
                                    "content": _replay_assistant_content(raw_content),
                                })
                            elif assistant_content_present(response.content):
                                messages.append(
                                    {"role": "assistant", "content": response.content}
                                )
                            messages.append({
                                "role": "user",
                                "content": "Memory updated — now call one game tool.",
                            })
                            messages = sanitize_chat_messages(messages)
                            continue
                        break
                else:
                    parsed = self._tools.parse_text_call(response.content)
                    if parsed is not None:
                        name, args = parsed
                        result = self._execute_tool(name, args)
                        actions.append(
                            {"tool": name, "args": args, "result": result, "via": "text"}
                        )
                        break
                if game_used_this_turn or (not self._config.free_memory_turn and actions):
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
                follow_up = (
                    "Memory updated — now call one game tool."
                    if (self._config.free_memory_turn and memory_used_this_turn)
                    else "Nothing happened — you must call exactly one tool."
                )
                messages.append({
                    "role": "user",
                    "content": follow_up,
                })
                messages = sanitize_chat_messages(messages)
                continue

            did_mem, did_game = self._execute_structured_tool_calls(
                tool_calls,
                raw_msg.content,
                messages,
                actions,
                memory_already_used=memory_used_this_turn,
            )
            if did_mem:
                memory_used_this_turn = True
            if did_game:
                game_used_this_turn = True
            if not self._config.free_memory_turn or game_used_this_turn:
                break
            if memory_used_this_turn:
                messages = sanitize_chat_messages(messages)
                continue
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
        self._observe_factual_journal(after_status, after_xy)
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

    def _observation_brief(self, status: dict[str, Any] | None = None) -> str:
        return self._observer.observation_brief(status)

    def _history_action_summary(self, actions: list[dict[str, Any]]) -> str:
        return self._observer.history_action_summary(actions)

    _goto_history_outcome = staticmethod(_goto_history_outcome_impl)
