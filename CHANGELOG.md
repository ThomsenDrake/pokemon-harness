# Changelog

## 2027-01-01

### Fixed
- `env/symbols.py`, `env/collision_gen1.py`, `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/runtime/loop.py`, `harness/perception/events.py`, `tests/test_gen1_spin_tiles.py` — added general Gen 1 spin-tile / conveyor support verified against `pret/pokered` and `pokeblue.sym` (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, `comparability_hash`, `env/geography_gen1.py`, and `stream_preset()` untouched): preserved ROM banks on `SymbolMap` (`bank_addr()`, `rom_offset()`) and exposed `wSimulatedJoypadStatesIndex` (`simulated_joypad_index`); decoded current-map `ArrowTilePlayerMovement` ROM RLE tables in `read_collision_gen1()` for Viridian Gym (`45`), Rocket Hideout B2F (`200`), and Rocket Hideout B3F (`201`) into bounded directed `kind="spinner"` hops with zero hardcoded coordinates; made `astar()` heuristic admissible for multi-tile spinner hops (`(dist + max_hop_span - 1) // max_hop_span`), enforced live dynamic NPC/object blocking on spinner trigger and landing tiles in `collision_constraints()`, and guarded `cut_tree_first_blockers()` against treating any hop edge as stepping through a cuttable tree while keeping `WorldMemory.map_components` spinner-only exits in `one_way_tokens`; extended `script_holds_movement()` (`BIT_SPINNING` / `simulated_joypad_index > 0`) and `wait_move_settle()` (up to `64×16f` wait-only polling, `1048f` total budget covering real Gen 1 48f/tile 17-tile slides, with battle/dialogue/map-change/frozen-state early exit) so 12–17 tile slides settle cleanly across `goto()` and `move()`; and updated `tool_move()` + `format_last_input()` to stop remaining steps after a slide and report `slid_on_spinner: True`, `landed: [lx, ly]`, and `slid on spinner to (lx,ly)` instead of `"nothing changed"` even when flung back to the starting tile.
- `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/memory/world.py`, `harness/perception/events.py`, `tests/test_celadon_exits_cut_tree_fix.py`, `tests/test_eval_loop_iter1.py`, `tests/test_dungeon_routing_fixes.py` — shipped 2 fair eval-gated Gen 1 perception fixes verified from live Celadon City traces (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, `comparability_hash`, `VISIBLE_CUT_TREE_RADIUS`, and `stream_preset()` untouched): raised the eval `NavigationController.format_exits()` display cap from `10` to `24` (`EVAL_MAX_DISPLAY_EXITS`, preserving reachable-first sorting and matching `WorldMemory.format_failed_gotos(exit_cap=...)`) so large maps like Celadon City never drop unreachable doors past the 10th exit while keeping `stream_preset()` at `10`; and added `cut_tree_first_blockers()` (lexicographic `(trees_crossed, steps)` Dijkstra over cut-tree-cleared collision) plus `_target_cut_tree_block()` / `_blocking_cut_tree_for_target()` (keeping `_target_behind_cut_tree()` bool-compatible) so `EXITS on this map:`, failed eval `goto()` (`blocking_cut_tree: {"x": cx, "y": cy}`), and `goto_history_outcome()` report the exact first reachable blocking cuttable tree `(cx,cy)` on the shortest minimum-tree path (distinguishing unrelated map trees and multi-tree chains, with clean fallback when no coordinate is determinable).
- `harness/perception/observer.py`, `harness/actions/battle.py`, `harness/memory/working.py`, `harness/actions/raw.py`, `tests/test_shift_yesno_notes_fix.py`, `tests/test_pokecenter_stale_events_fix.py`, `tests/test_eval_surface_and_menus.py` — shipped 3 fair Gen 1 UX/mechanical fixes verified from live eval traces (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, `comparability_hash`, and `stream_preset()` untouched): added vertical cursor guidance (`UP/DOWN moves cursor, A confirms highlighted, B cancels`) to `yes_no` lines in `format_active_menu_line()` and noted `B cancels and keeps active Pokemon` on battle `party` menus only when the active Pokemon is alive (`hp > 0`, omitted on forced faint switches and overworld menus); updated `BattleController.battle_switch()` so targeting the already-active slot while in an optional battle `party_menu` (including inner `SWITCH/STATS/CANCEL` submenus and `"already out"` text boxes, strictly requiring `active_hp > 0` and never on forced faint switches or `action_menu`) cleanly cancels via bounded `B` presses (up to 3, 0 `A` presses after `wIsInBattle == 0`) and returns `ok: True, switched: False, kept_active: True, via: "cancel_party_menu"`; updated `WorkingMemory.tool_update_memory()` `replace` to auto-archive the oldest other active note(s) (never archiving the target note, rejecting single replacement notes `> 1200` chars) instead of failing when existing active notes are near the 1,200-char cap; and updated `RawActionController.tool_interact()` to report a truthful walkable-floor-tile error when `interact(x, y)` leaves the player standing on walkable `(x, y)` instead of the misleading `"could not reach an adjacent tile facing target"`.
- `env/symbols.py`, `harness/perception/events.py`, `harness/perception/observer.py`, `harness/runtime/loop.py`, `harness/actions/raw.py`, `tests/test_pokecenter_stale_events_fix.py`, `tests/test_eval_surface_and_menus.py`, `tests/test_symbols.py` — shipped 3 fair Gen 1 perception/timing fixes (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, `comparability_hash`, and `stream_preset()` untouched): stamped `EventTracker` `RECENT EVENTS:` with turn/relative age (`[T<turn>, <age>t ago]`, backward-compatible with legacy strings), refreshed timestamp/turn on consecutive duplicate event bodies, and pruned/suppressed stale `"Party HP (and PP) fully restored ..."` events whenever any party member is below max HP or any move is below max PP (or at 0 PP); scoped `InteractionTracker` `INTERACTION REPEAT:` warnings strictly to the current `map_id` with clean per-map tracking across map transitions; clarified `format_active_menu_line()` for `yes_no` prompts as `ACTIVE MENU (yes_no, awaiting choice): ... — A confirms highlighted, B cancels`; and added an eval-gated wait-only scripted-dialogue/heal-jingle drain (`_drain_scripted_dialogue_fn`, up to `25×20f`, 0 extra button presses, `should_stop()` and stalled-frame guarded) for non-`▼` overworld `DIALOGUE` boxes while `script_holds_movement(pk)` is true or `AnimateHealingMachine` is corroborated by both `sprites_enabled == 0xFF` and on-screen `wShadowOAMSprite33` monitor OAM (`0 < heal_oam_y < 0xA0` and `heal_oam_tile == 0x7C`, exposed in `env/symbols.py` with `wShadowOAM`/`wOAMBuffer` offset fallback), avoiding any stall on Pokémon STATS screens, Overworld Medicine prompts, or normal non-scripted dialogue boxes.

### Added
- `harness/memory/diagnostics.py`, `harness/memory/__init__.py`, `harness/durable_memory.py`, `harness/perception/observer.py`, `harness/runtime/loop.py`, `tests/test_macro_progress_telemetry.py` — added eval-only, zero-spoiler macro-progress stall telemetry (`MacroProgressTracker`, `MACRO_PROGRESS_STALL_TURNS = 80`) wired into `LoopDiagnostics` and `ObservationBuilder`: tracks discovered maps (`WorldMemory.visited_map_ids()`), earned badges, bag key items (gain and delivery/consumption), non-volatile story/event flags (masking `VOLATILE_EVENT_FLAG_BITS` `{353, 591, 632}`, checking newly set bits only, and ignoring volatile Pokécenter/blackout/battle keys), and monotonic `pokedex_owned` increases alongside `macro_progress_turn`, `macro_baseline_max_level`, and per-battle-entry `macro_wild_battles`/`macro_trainer_battles` counts; emits a factual `Macro progress:` line inside `STALL TELEMETRY:` (surfacing up to 3 observed `Nearby untried discovered exits:` even when `unchanged_map_turns < 6`) in `guidance_mode == "none"` only, with backward-compatible checkpoint and durable-memory persistence while leaving `stream_preset()`, `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, and `comparability_hash` unchanged.
- `deploy/chonk-harness-start.sh`, `harness/config.py`, `harness/eval/isolate.py`, `tests/test_live_eval_deploy_config.py` — added opt-in `POKEMON_HOLD_AT_TITLE` (`0` default; `1`/`true`/`yes`/`on` case-insensitive) to `deploy/chonk-harness-start.sh` so startup registers `Gym Agent`, boots the emulator at `1x` speed via `POST /api/run/start` + `POST /api/speed` onto the Title Screen with `0` LLM calls, and waits for `POST /api/harness/<id>/play` to adopt the running session; added opt-in `POKEMON_BATTERY_SAVE_AUTOPLAY` and `POKEMON_DURABLE_MEMORY` boolean env overrides in `HarnessConfig.from_env()` (defaulting to the selected preset's values) while stripping both env vars in `harness/eval/isolate.py` (`build_trial_config`) so offline eval benchmarks always preserve `eval_preset()` defaults and `comparability_hash` verbatim.

## 2026-12-31

### Fixed
- `harness/actions/raw.py`, `harness/perception/events.py`, `harness/actions/battle.py`, `harness/perception/observer.py`, `tests/test_eval_loop_iter4.py` — shipped 3 fair Gen 1 perception/mechanical fixes (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_SYSTEM_PROMPT_BASE`, `EVAL_TOOLS`, `comparability_hash`, and `stream_preset()` untouched): captured distinct, non-menu intermediate dialogue boxes during eval-gated multi-button `press()` calls without extra emulator frames/presses (deduplicating unchanged/whitespace-equivalent/prefix boxes, excluding the final on-screen box, bounded to 8 boxes / 1,000 chars in `dialogue_seen`) and surfaced them compactly as `saw dialogue:` in `LAST INPUT:` via `last_input_result_bits()`; handled Gen 1 locked multi-turn moves (Bide / Thrash / Petal Dance / Rage / 2-turn / recharge) in `BattleController._open_gen1_fight_menu()` / `battle_move()` by detecting forced battle turns after pressing `A` on `▶FIGHT`, routing directly through `_flush_battle_turn()` (with `left_stale_menu=True` when already settled back to `▶FIGHT` and 0 `A` presses once `wIsInBattle == 0`), returning `locked_move: True, via: "locked_move"`, and capping static no-op FIGHT waits (`MAX_FIGHT_OPEN_STATIC_POLLS = 8`) while preserving `"fight menu did not open"` for genuine failures; and strictly gated `TALL GRASS:` emission in `ObservationBuilder.observation_text()` to `resolve_control(status, pokemon) == "OVERWORLD"`.
- `env/collision_gen1.py`, `harness/actions/battle.py`, `harness/actions/raw.py`, `harness/actions/navigation.py`, `harness/actions/pathfinding.py`, `harness/perception/observer.py`, `harness/runtime/loop.py`, `tests/test_eval_loop_iter3.py` — shipped 3 fair, eval-gated Gen 1 fixes (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_TOOLS`, `comparability_hash`, and `stream_preset()` untouched): added bounded post-KO multi-box draining (`_drain_eval_post_ko_boxes`, up to 8 `A` presses) in `BattleController._flush_battle_turn()` while strictly `wIsInBattle != 0` to advance non-choice KO/EXP/level-up/stat-box/send-out boxes with zero `A` presses after `wIsInBattle == 0` (routing to wait-only `_drain_run_exit_wait_only()`) and immediate stop on corroborated `▶FIGHT`, Shift `YES/NO`, move-learn, or faint-switch menus; added a 20f (2×10f) wait-only `_settle_post_dialogue_close` check in `RawActionController._press_buttons()` on `DIALOGUE -> OVERWORLD` transitions to catch delayed trainer battle wipes (`stopped_reason="battle_started"`) and reused shared wait-only `drain_and_settle_wait_only` in `NavigationController.tool_goto()` / `tool_move()` to settle scripted dialogue and battle-start interrupts; and decoded walkable tall grass tiles from live `wGrassTile` (matching the Gen 1 bottom-left 8×8 sub-tile `(2x, 2y+1)` in `read_collision_gen1`) to emit a factual `TALL GRASS:` overworld line in eval observations (omitted on maps without grass, during `BATTLE`, and in `stream_preset()`).
- `env/text_gen1.py`, `harness/actions/raw.py`, `harness/actions/battle.py`, `harness/actions/navigation.py`, `harness/actions/menus.py`, `harness/perception/observer.py`, `tests/test_eval_loop_iter2.py` — shipped 4 general Gen 1 I/O-settling and false-positive fixes (keeping `EVAL_SYSTEM_PROMPT`, `EVAL_TOOLS`, `comparability_hash`, and `stream_preset()` untouched): added eval-gated per-button wait-only text/transition settling inside multi-button `press()` for `A`/`B` text advancement with `menu_opened`, `dialogue_closed`, `battle_started`, and `battle_ended` early-stop guards; corroborated `two_option_menu_ready` against the live tilemap in `env/text_gen1.py` (`classify_control` / `decode_menu_state`) and added defense-in-depth in `harness/actions/raw.py` so stale `two_option_menu_ready` WRAM bytes on empty-screen wipes never misclassify as `MENU` or cut `_drain_empty_transition` short, and extended eval `battle_move()` wait-only draining through KO/faint/EXP/empty-screen sequences with zero `A` presses once `wIsInBattle == 0`; removed transient warp-tile `BIT_DISABLE_JOYPAD` from `script_holds_movement()` (avoiding spurious `"cannot travel_to while script is active"` on idle interior warp tiles) and returned `ok: True, arrived: True` cleanly in `tool_travel_to()` when already on the destination map; and added wait-only post-catch nickname/overworld settling in `battle_use_item()`, wait-only confirmation-text settling in `MenuActionController._finish_shop_transaction()` with zero overworld `A` leaks, and ghost `#0 Lv0 0/0HP` party-slot filtering in `ObservationBuilder.observation_text()`.
- `harness/actions/raw.py`, `harness/actions/battle.py`, `harness/actions/navigation.py`, `harness/actions/registry.py`, `harness/perception/observer.py`, `harness/perception/events.py`, `harness/memory/world.py`, `harness/memory/diagnostics.py`, `harness/runtime/loop.py`, `tests/test_eval_loop_iter1.py` — shipped 4 fair, eval-gated Gen 1 mechanical fixes (keeping `stream_preset()` untouched): extended `RawActionController._is_empty_transition` / `_is_free_overworld` to treat script-locked/text-box transitions cleanly and raised `EMPTY_TRANSITION_MAX_POLLS` to 30 (600f wait-only cap) so post-dialogue trainer battle-start wipes drain in one `press()` turn, and added eval-only wait-only `_settle_eval_battle_text` at the end of `BattleController._flush_battle_turn` so `battle_move()` finishes mid-scroll level-up text without extra presses; tagged unreachable `EXITS:` behind `cut_tree_tiles` as `not reachable from here (behind cuttable tree)` and added `behind_cut_tree: True` / `blocked by cuttable tree` to failed eval `goto()` results and history summaries; fixed turn-1 wild battle intro formatting in `ObservationBuilder.observation_text` so missing `battle.my` fields never print `your None None/NoneHP`, surfaced the loaded ROM header/filename game title as `GAME:` in eval observations (`format_rom_game_title`), and updated eval `move` schema/prompt/cap to 1–10 steps noting automatic stops on battle, warp, or collision; and added general `WorldMemory.nearby_untried_discovered_exits` + `LoopDiagnostics` unchanged-state map stall tracking (`UNCHANGED_MAP_STALL_TURNS = 6`, checkpoint-serialized) appending up to 3 nearby untried discovered exits to eval `STALL TELEMETRY:`.

## 2026-12-30

### Added
- `bench/suites/full-game-blue-12.json`, `bench/scenarios/01-pallet-starter.json` .. `bench/scenarios/12-victory-road-e4.json`, `harness/eval/validate.py`, `docs/bench/full-game-blue-12.md`, `tests/test_full_game_suite.py` — Phase 3 PR 13: curated the 12-slice full-game Pokemon Blue benchmark suite (Pallet Town -> Indigo Plateau Champion) with strategy-free goals, verified `MilestoneTracker` / Gen 1 RAM success predicates, and preserved PR #70 HM01/PC diagnostic matchers on `06-vermilion-cut.json` (keeping `bench/scenarios/vermilion-cut.json` intact); added deterministic preflight validation (`python -m harness.eval validate` with `--require-assets`, `--json`, and schema vs missing-asset separation) plus path-contained `--states-dir` override support on `validate` and `run`; added the 12-slice A/B runbook and report template in `docs/bench/full-game-blue-12.md` (linked from `docs/bench/README.md`) and full 12-slice offline `stream` vs `eval` A/B verification tests.

### Changed
- `harness/eval/scenario.py`, `harness/eval/runner.py`, `harness/eval/__main__.py`, `harness/eval/__init__.py`, `docs/bench/README.md` — wired `override_scenario_states_dir` / `override_suite_states_dir` (`--states-dir`), `validate_scenario` / `validate_suite` / `validate_paths` / `render_validation_report`, and the `validate` CLI subcommand into `harness.eval`.

### Fixed
- `harness/actions/raw.py`, `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/actions/battle.py`, `tests/test_battle_press_area_exits_run_away.py` — fixed 3 fair Gen 1 benchmark mechanics caught on `40bcf7cb` traces: extended eval-gated wait-only text/transition settle on `RawActionController.tool_press` to `BATTLE`/`DIALOGUE` text-advancing presses (`A`/`B`) with corroborated live-menu cursor and stale-WRAM guards, zero extra waits on directional menu navigation, preserved `stopped_reason: "dialogue_closed"`, and `stream_preset()` untouched; gated `NavigationController.format_area_exits` to settled `OVERWORLD` and checked static-terrain reachability (ignoring live object blockers, learned walls, and `cut_tree_tiles`) before emitting `AREA EXITS:` dead-end warnings so fossil/object/tree-blocked corridors are not mislabeled as statically disconnected while true rock-separated pockets still warn; and updated `BattleController.run_away` to navigate Gen 1 wild battle menus cleanly, wait for `"Got away safely!"` / `"Can't escape!"` to finish printing, dismiss `"Got away safely!"` with `A` and drain the battle-exit fade back to `OVERWORLD` in one turn (`escaped=True`), and handle failed-escape enemy turns while keeping out-of-battle, trainer-battle, and `yes_no` guards intact.
- `harness/memory/world.py`, `harness/memory/__init__.py`, `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/perception/observer.py`, `harness/runtime/loop.py`, `harness/durable_memory.py`, `tests/test_dungeon_components.py`, `tests/test_world_memory.py` — PR B fair Gen 1 dungeon routing fix (H5): tracked observed per-map walkable exit/connection components (`ObservedComponent`, `WorldMemory.map_components`) separating undirected pocket endpoints from one-way ledge targets (`one_way_tokens`) via live local `reachable_tiles` BFS with optional `max_nodes` truncation detection, union-merging only overlapping undirected pockets with conservative completeness tracking, durable JSON persistence, backwards-compatible legacy restore, and `.live` restart merging; enforced intermediate-map component connectivity (including `src_map` re-entry with `cur_pos is None`) in `WorldMemory.find_discovered_route()` and `reachable_discovered_maps()` (for both warp landings and connection arrivals, preserving PR #89's two-pass verified-first BFS and legacy fallback when no component contains the arrival token); and added eval-only (`not rom_oracle_nav`) factual downstream branch untried-exit annotations (`[N untried exit(s) in that branch]` / `[0 untried exits found in that branch]`) on verified `EXITS:` entries with one-way ledge downward traversal, asymmetric different-pocket return traversal, and a soundness guard against truncated or unobserved downstream components while keeping `stream_preset()` output untouched.
- `harness/memory/world.py`, `harness/durable_memory.py`, `harness/actions/navigation.py`, `harness/perception/observer.py`, `harness/memory/diagnostics.py`, `harness/actions/battle.py`, `harness/runtime/loop.py`, `tests/test_dungeon_routing_fixes.py`, `tests/test_route_loop.py` — PR A fair Gen 1 dungeon/overworld routing fixes: recorded reciprocal `inferred_return` warps when landing on a listed exit tile (promoted on outbound walk without clobbering verified warps, traversable by `find_discovered_route`/`travel_to`, backwards-compatible in durable JSON and `.live` warp merges) and prioritized reachable exits before the 10-exit display cap in eval mode (H1); included the nearest reachable crossing coordinate `(reachable at (cx,cy))` in eval `CONNECTIONS:` lines (H2); cached the per-turn bounded `reachable_tiles` BFS on `NavigationController`, tagged and sorted unreachable `VISIBLE OBJECTS:` after reachable ones before display caps, and emitted a factual `AREA EXITS:` line in disconnected single-exit return/taken pockets (H3); stopped single floor-tile steps from resetting `route_epoch` (preserving walkthrough `guidance.tick` tile exploration tracking separately), scanned the clean `route_epoch` suffix in `detect_pingpong` at `>= 3` round-trips, and bumped `route_epoch` on genuine map/warp/connection/inventory/objective/milestone progress (H4); and gated every button press in `BattleController.run_away` on the live `battle` flag so mid-sequence escapes stop leaking directional presses onto the overworld (H6).
- `harness/actions/pathfinding.py`, `harness/perception/observer.py`, `harness/actions/raw.py`, `harness/actions/__init__.py`, `harness/runtime/loop.py`, `tests/test_eval_dialogue_drain_cut_visibility.py` — labeled on-screen Gen 1 cuttable trees (`0x3D` OVERWORLD, `0x50` GYM) as `cuttable tree at (x,y)` in `IN FRONT:` and strictly-on-screen (`±4` tile viewport, capped at 6 nearest) `VISIBLE OBJECTS:` in eval/semantic mode; raised `RawActionController._settle_interact_dialogue` cap from 60f to 150f (`15×10f`), added a bounded 400f (`20×20f`) wait-only `_drain_empty_transition` helper with static-frame mock safety for empty-screen `DIALOGUE`/`BATTLE` animations, applied both to eval-mode `tool_press` and `tool_interact` without double-settling; and stopped eval-mode `tool_press` batches with `stopped_reason: "dialogue_closed"` before a trailing `A` when `A`/`B` closes `DIALOGUE` back to `OVERWORLD`/`FREE`, while keeping `stream_preset()` behavior-identical.
- `env/text_gen1.py`, `harness/actions/menus.py`, `tests/test_eval_surface_and_menus.py`, `tests/test_semantic_menus.py` — `decode_menu_state` now recognizes active framed `DisplayListMenuID` scrolling lists (such as the Gen 1 Mart BUY priced-item list) even when the solid `▶` cursor is absent on blinking-off/settling frames, clamping `wCurrentMenuItem` to visible entries while guarding against stale `wListMenuID`, quantity pickers, and suspended hollow-cursor lists behind waiting dialogue; `MenuActionController.tool_shop` now waits for the Mart BUY list to settle after pressing `A` on `BUY` instead of backing out on a transient frame.
- `harness/actions/battle.py`, `tests/test_battle_move.py` — `battle_phase` and `_open_gen1_fight_menu` now require `not battle_message_box_up(pokemon)` before treating `battle_action_menu_open` / `phase == "action_menu"` as live (and guard stale `move_select` / back-out RAM during battle dialogue), so `battle_move` dismisses trainer `"No! There's no running from a trainer battle! ▼"` dialogue with `A` instead of looping on `LEFT`.
- `harness/actions/raw.py`, `tests/test_semantic_battle_interact.py` — `RawActionController.tool_interact` now settles active printing dialogue via short `wait` ticks (zero extra button presses, capped at 60 extra frames, stopping early on 2 consecutive stable reads, `▼`, menu, battle, or overworld) so full sentences are returned instead of mid-scroll fragments.
- `harness/eval/matchers.py`, `bench/scenarios/06-vermilion-cut.json`, `tests/test_full_game_suite.py` — `first_screen_text` now also scans mid-turn `actions` tool-call `result.screen_text` payloads in chronological order (without touching `result.error` or `_screen_events` rising-edge matchers), and `06-vermilion-cut.json`'s `cant_learn_turn` matches Gen 1's `"NOT ABLE"` / `"cannot learn"` party-screen incompatibility while leaving `bench/scenarios/vermilion-cut.json` untouched.

## 2026-12-29

### Added
- `harness/eval/scenario.py`, `harness/eval/isolate.py`, `harness/eval/matchers.py`, `harness/eval/replay_metrics.py`, `harness/eval/metrics.py`, `harness/eval/report.py`, `harness/eval/runner.py`, `harness/eval/__main__.py`, `harness/eval/__init__.py`, `tests/test_unified_eval.py` — Phase 3 PR 12: consolidated `harness/bench/*`, `harness/eval/*`, and `scripts/bench.py` into a single parallel-safe `harness/eval/` package and `python -m harness.eval <run|report|compare|replay>` CLI built directly on `PokemonRunner` + `HarnessConfig` with zero `os.environ` mutation. Added typed JSON/YAML `Scenario` and `Suite` loaders with validation (preserving `bench/scenarios/vermilion-cut.json` and PR #70 HM rejection attribution), `ThreadPoolExecutor`-based parallel trial execution with per-trial isolated `<run_dir>/<scenario_id>/trial_<k>/` artifacts (`manifest.json`, `metrics.json`, `harness.jsonl`), standardized trial/suite metrics (progression, tool counts, `update_memory` rate, factual journal entries, stall count, repeat-error diagnostics), suite `report.md`, and A/B `compare_runs` Markdown/JSON diff with comparability hash diffing.
- `harness/memory/world.py`, `harness/memory/__init__.py`, `harness/actions/navigation.py`, `harness/actions/registry.py`, `harness/actions/__init__.py`, `harness/perception/puzzles.py`, `harness/perception/__init__.py`, `harness/perception/observer.py`, `harness/config.py`, `harness/runtime/loop.py`, `env/symbols.py`, `env/gamestate.py`, `tests/test_travel_and_puzzles.py` — Phase 2 PR 11: added discovered-only `WorldMemory` graph resolution/BFS routing (`resolve_discovered_map`, `find_discovered_route`, `reachable_discovered_maps`, optional observed crossing tiles on `crossed_connections` with backward-compatible checkpoint restore) and real-input multi-hop `NavigationController.tool_travel_to(destination)` with upfront zero-press guards and immediate clean abort on battle, dialogue/menu, block, or unexpected map (zero ROM shortcuts), wired into `SEMANTIC_TOOLS` / `EVAL_SEMANTIC_TOOLS` / `EVAL_TOOLS` (gated on `HarnessConfig.semantic_actions`), `ToolRegistry`, text-call recovery, `EVAL_SYSTEM_PROMPT`, and `PokemonRunner`; added fair locally-observable Gen 1 puzzle state (`harness/perception/puzzles.py`, `extract_puzzle_state`, `format_puzzle_state`) gated on `HarnessConfig.puzzle_state` (`True` in `eval_preset()`, `False` in `stream_preset()`, wired into `from_env()` / `POKEMON_PUZZLE_STATE` and manifest comparability hash) covering Safari Zone (`wSafariSteps` 16-bit big-endian + `wNumSafariBalls`), Vermilion Gym lock count (`0/2`, `1/2`, `2/2` without ever reading trash-can indices), Cinnabar Mansion statue switch (`EVENT_MANSION_SWITCH_ON`), visible `SPRITE_BOULDER` coords + `STRENGTH` active bit (`wStatusFlags1` / `wd728` bit 0), and Silph Co. current floor / Card Key / current-floor-only doors while keeping `stream_preset()` behavior-identical.
- `env/symbols.py`, `env/gamestate.py`, `env/text_gen1.py`, `harness/memory/working.py`, `harness/actions/menus.py`, `harness/actions/registry.py`, `harness/actions/__init__.py`, `harness/runtime/loop.py`, `tests/test_semantic_menus.py` — Phase 2 PR 10b: added real-input Gen 1 overworld semantic menu drivers (`MenuActionController`, `MenuActionEnv`) for `use_item` (medicine/field items and TM/HM teach flow with wrapped-text incompatibility detection and non-guessing 4-move forget abort), `party_action` (`switch`, `SOFTBOILED` recipient selection, and Gen 1 `field_move` with Fly Town Map row-0 header decoding via `fly_map_destination` / `kind="fly_map"`), `shop` (`list` with scroll-reset rewind, `buy` via `kind == "quantity"` picker with affordability guard, and `sell`), and `pc_pokemon` (`list` preserving duplicate species+level rows, `withdraw`, `deposit` with immediate Box-full detection, and `change_box` with save `yes_no` handling, durable-memory commit, and `wCurrentBoxNum` active-box tracking in `FactualJournal`), wired into `SEMANTIC_TOOLS` / `EVAL_SEMANTIC_TOOLS` / `EVAL_TOOLS` (gated on `HarnessConfig.semantic_actions`), `ToolRegistry`, named-kwarg text-call recovery, `EVAL_SYSTEM_PROMPT`, and `PokemonRunner` with a mid-macro `FactualJournal` screen hook while keeping `stream_preset()` behavior-identical.
- `harness/config.py`, `env/symbols.py`, `env/gamestate.py`, `env/collision_gen1.py`, `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/actions/raw.py`, `harness/actions/battle.py`, `harness/actions/registry.py`, `harness/actions/__init__.py`, `harness/runtime/loop.py`, `tests/test_semantic_battle_interact.py` — Phase 2 PR 10a: added `HarnessConfig.semantic_actions` (`True` in `eval_preset()`, `False` in `stream_preset()`, wired into `from_env()` / `POKEMON_SEMANTIC_ACTIONS`, `comparability_dict()`, `build_run_manifest()`, and `tool_schemas_for_config()`), added Gen 1 Cut-tree tile detection (`0x3D` in `OVERWORLD`, `0x50` in `GYM`) in `read_collision_gen1` / `cut_tree_tile()` and fixed `goto(x, y)` to report cuttable trees factually (`requires CUT from party menu`) instead of falsely saying `press A to interact`, added real-input semantic actions `interact(x?, y?)` (with clean abort without pressing `A` on `goto` interruption/block/warp and battle rejection), `battle_switch(party_slot)` (supporting normal turn switches via `PKMN`, forced faint-switches, and switch `yes_no` prompts, plus `wPlayerMonNumber` active-slot detection), and `battle_use_item(item_name, target_slot?)` (bag scrolling via `read_menu_state`, Poké Ball wild-battle catches with trainer-battle guard, party-target healing/status items, and clean `B` bailout when `target_slot` is omitted), and wired schemas, `EVAL_SYSTEM_PROMPT`, text-call recovery, and `PokemonRunner` dispatch while keeping `stream_preset()` behavior-identical.
- `harness/config.py`, `harness/memory/working.py`, `harness/actions/registry.py`, `harness/perception/observer.py`, `harness/runtime/loop.py`, `harness/memory/diagnostics.py`, `harness/durable_memory.py`, `tests/test_working_memory_journal.py` — Phase 2 PR 9: added explicit `HarnessConfig` flags (`free_memory_turn`, `factual_journal`, `destructive_breaker_wipe`, and `history_turns=18` in `eval_preset()` vs `10` in `stream_preset()`, included in `comparability_dict()` / run manifest), extended `WorkingMemory` with a persistent `plan` field (max 400 chars, rendered as `PLAN:` above `NOTES:`) and `update_memory` tool (`EVAL_TOOLS`, `ToolRegistry`, `parse_text_tool_call`, `EVAL_SYSTEM_PROMPT`) supporting same-turn `[update_memory, <game_tool>]` execution at 0 emulator frames with valid paired `tool_call_id` responses and excess-call rejection in `eval_preset()`, added `FactualJournal` auto-recording and state-based invalidation for Gen 1 TM/HM incompatibility, PC box observations, Mart stock across scrolled pages, and locked/Cut/badge interactions rendered as `KNOWN FACTS:` only when `factual_journal=True`, and made circuit-breaker stall recovery non-destructive in `eval_preset()` (`destructive_breaker_wipe=False`) while keeping `stream_preset()` behavior-identical.
- `env/symbols.py`, `env/text_gen1.py`, `env/gamestate.py`, `harness/perception/observer.py`, `tests/test_eval_surface_and_menus.py` — Phase 2 PR 8: added Gen 1 scrolling-list RAM labels (`wListScrollOffset`, `wListMenuID`, `wPartyMenuTypeOrMessageID`), screen-faithful menu decoder (`decode_menu_state`, `read_menu_state`) covering Start, Bag, Party, Mart, quantity picker, PC, YES/NO, battle action, battle move, and fallback menus without ROM spoilers (folding secondary level/price/quantity rows, ignoring scroll down arrows, and guarding fixed submenus from stale `wListMenuID`), exposed `status["menu"]` on Gen 1 snapshots, and rendered concise `ACTIVE MENU (<kind>): cursor=...` observation lines during MENU, BATTLE, and YES/NO prompts.
- `harness/actions/registry.py`, `harness/memory/world.py`, `harness/actions/navigation.py`, `harness/memory/diagnostics.py`, `harness/meta.py`, `harness/config.py`, `harness/durable_memory.py` — added strategy-free `EVAL_SYSTEM_PROMPT`, `EVAL_TOOLS` (excluding `take_starter` and walkthrough wording), `system_prompt_for_config(config)` and `tool_schemas_for_config(config)` gated on `not config.strategy_prompt or config.guidance_mode == "none"` and wired into `PokemonRunner` and `build_run_manifest()`, discovered outdoor connection tracking (`WorldMemory.crossed_connections` persisted across save/restore and merged from `.live` snapshots on Continue/restart), `rom_oracle_nav=False` gating that hides unseen warp/connection destinations as `unknown` (including seeded uncrossed neighbors in `VISITED MAPS`) and disables multi-map ROM `reachable via` chains while keeping local single-map reachability, factual `STALL TELEMETRY:` replacing prescriptive loop coaching, suppressed `SAVE_MENU_HINT`/cutscene advice in `guidance_mode == "none"`, and a fair `GOAL:` line (`DEFAULT_EVAL_GOAL` or configured `eval_goal`/scenario `goal`), keeping `stream_preset()` behavior-identical.
- `harness/actions/raw.py`, `harness/actions/registry.py`, `harness/runtime/loop.py`, `tests/test_runtime_loop_and_registry.py` — completed Phase 1 decomposition of `harness/examples/gym_agent.py` by extracting raw button/wait/starter actions (`RawActionController`, `RawActionEnv`), tool schemas/prompt/text-call recovery/dispatch (`SYSTEM_PROMPT`, `TOOLS`, `ToolRegistry`, `ToolRegistryEnv`, `parse_text_tool_call`, schema filters), and the core turn runner (`PokemonRunner`, lazily re-exported via `harness/runtime/__init__.py` to prevent circular imports) with standalone unit tests.
- `harness/perception/events.py`, `harness/perception/observer.py`, `harness/perception/__init__.py`, `tests/test_perception.py` — extracted transition-diff event tracking (`EventTracker`, `EventTrackerEnv`, `RECENT EVENTS`, wild-battle tallies), overworld interaction tracking (`InteractionTracker`, `InteractionTrackerEnv`, `LAST INPUT`, `RECENT INTERACTIONS`, repeat-tier escalation), and observation assembly (`ObservationBuilder`, `ObserverEnv`, absorbing `harness/examples/gym_agent_observation.py` and pure perception/prompt helpers) out of `harness/examples/gym_agent.py` with standalone unit tests.
- `harness/memory/working.py`, `harness/memory/diagnostics.py`, `harness/memory/__init__.py`, `tests/test_memory_diagnostics.py` — extracted notes and human-steering lifecycle (`WorkingMemory`, `WorkingMemoryEnv`, structured note parsing/serialization/normalization, PR 53 legacy stamp repair, objective-based archiving, `guidance_mode == "none"` objective-key omission, human-steer aging/expiry gated by `allow_human_steer`, and `tool_note`) and loop diagnostics (`LoopDiagnostics`, `DiagnosticsEnv`, cross-map route-loop ping-pong/cycle detection, overworld hover-loop circuit breaker, legacy breaker migration, and `guidance_mode == "none"` evidence summary) out of `harness/examples/gym_agent.py` with standalone unit tests.
- `harness/actions/pathfinding.py`, `harness/actions/navigation.py`, `harness/actions/__init__.py`, `tests/test_actions_navigation.py` — extracted pure pathfinding/collision/geometry helpers (`astar`, `reachable_tiles`, `unexplored_edges`, ROM collision constraints, sprite occupancy/blocker helpers, exit/connection geometry) and `NavigationController` + `NavigationEnv` (`move`, `goto`, approach-adjacent/facing, warp-settle polling, and exit/connection/reachability formatting) out of `harness/examples/gym_agent.py` with standalone unit tests.
- `harness/memory/__init__.py`, `harness/memory/world.py`, `tests/test_world_memory.py` — extracted spatial/world memory (`WorldMemory` owning visited maps, discovered warps + `.live` warp merge, explored tiles, static terrain walls, dynamic object blockers, failed gotos, pending goto, serialization/restore parity, and ROM-free discovered-only topology queries) out of `harness/examples/gym_agent.py` with standalone unit tests.
- `harness/actions/__init__.py`, `harness/actions/battle.py`, `tests/test_actions_battle.py` — extracted the Gen 1 battle state machine (`BattleController`, `BattleEnv`, battle menu RAM/cursor constants, pure phase/YES-NO/outcome helpers, FIGHT menu driver, `battle_move`, and `run_away`) out of `harness/examples/gym_agent.py` with standalone unit tests.
- `harness/runtime/__init__.py`, `harness/runtime/autoplay.py`, `harness/runtime/legacy_skips.py`, `tests/test_runtime_autoplay.py` — extracted operational autoplay (`AutoplayController`: battery-save Continue boot, periodic/event-driven `START -> SAVE` with exit flush, and cutscene input-lock `A`-tapper preserving PR #68's `wStatusFlags5` bit-7 lock vs bit-6 ignore fix) into `harness/runtime/autoplay.py` and quarantined lab softlock recovery plus Fire Red (`.gba`) Oak/Pallet skips (`LegacySkips`) into `harness/runtime/legacy_skips.py`, gated on `HarnessConfig.battery_save_autoplay` and `HarnessConfig.legacy_skips`.
- `harness/meta.py`, `tests/test_meta_split.py` — split `harness/meta.py` into read-only `MilestoneTracker` (Gen 1 + FRLG milestone definitions, ordered progression, RAM catch-up, story-flag reconciliation, blackout detection, `stop_after_badge` detection, and read-only `milestone` trace emission) and opt-in `RollbackSupervisor` (savestate checkpointing, blackout/stagnation auto-rollback gated by `auto_rollback`, and turn-threshold model escalation gated by `escalation_model`), composed behind backward-compatible `MetaHarness` (exposing `.milestones` and `.supervisor`). Added `guidance_mode` (`"none"`, `"chapter"`, `"walkthrough"`) and `stop_after_badge` plumbing on `MetaConfig` and `MetaHarness.render_guidance()`.
- `harness/config.py`, `harness/__init__.py` — frozen `HarnessConfig` dataclass with `stream_preset()`, `eval_preset()`, `from_env()`, `to_dict()`, and compact config-driven `build_run_manifest()` computing deterministic `comparability_hash` over behavior-affecting fields (`config`, `system_prompt_sha256`, `tool_schemas_sha256`, `rom_sha256`, `start_state_sha256`) separate from runtime metadata (`git_sha`, `git_dirty`, `resolved_model`). `GymAgent.run()` emits `run_manifest` once at run start using the live active model (`self._meta.model()`).
- `tests/test_config.py` — tests for `stream_preset()`, `eval_preset()`, `from_env()` parsing/defaults, `build_run_manifest()` and `comparability_hash` stability, `run_manifest` emission with escalated model, headless bench/eval config isolation without `os.environ` mutation, and multi-instance `GymAgent` coexistence.

### Changed
- `harness/runtime/loop.py`, `harness/eval/local_env.py`, `harness/eval/replay.py`, `scripts/bench.py`, `tests/test_bench.py`, `tests/test_bench_scoring_characterization.py`, `tests/test_harness_bench.py`, `tests/test_config.py`, `tests/test_meta_split.py` — Phase 3 PR 12: added lightweight `LocalEnvClient` screenshot/memory-seed/observer hooks (`llm`, `on_emit`, `on_run_start`, `on_turn_start`, `on_turn_end`) on `PokemonRunner`, deleted redundant `BenchGymAgent` and `EvalGymAgent` subclasses and obsolete `harness/bench/*`, refactored `harness/eval/replay.py` to compose `ReplayRecorder` with `PokemonRunner` directly, replaced `scripts/bench.py` with a thin compatibility shim delegating to `harness.eval`, and migrated internal eval/bench tests to `harness.eval`.
- `harness/examples/gym_agent.py`, `harness/actions/__init__.py`, `harness/runtime/__init__.py`, `harness/perception/observer.py` — slimmed `harness/examples/gym_agent.py` from 3,175 lines to a 155-line compatibility facade (`class GymAgent(PokemonRunner)` + backward-compatible re-exports and `_build_llm_client` hook preserving test patch targets), re-exported `raw.py`/`registry.py` from `harness/actions/__init__.py` and `PokemonRunner` from `harness/runtime/__init__.py`, and kept `SYSTEM_PROMPT`, `TOOLS`, and `stream_preset()`/`eval_preset()` behavior identical.
- `harness/examples/gym_agent.py`, `harness/examples/gym_agent_observation.py` — composed `EventTracker`, `InteractionTracker`, and `ObservationBuilder` onto `GymAgent` with synced `@property` delegates, thin method delegates, and `serialize_history()`/`restore_history()`/`_clear_durable_fields()` parity, and turned `gym_agent_observation.py` into a backward-compatible re-export shim while keeping both `stream_preset()` and `eval_preset()` observation formatting behavior-identical.
- `harness/examples/gym_agent.py` — composed `WorkingMemory` and `LoopDiagnostics` onto `GymAgent` with synced `@property` delegates, thin method delegates, and re-exported notes/steering/route-loop/circuit-breaker constants and helpers, preserving existing `stream_preset()` behavior, checkpoint/durable-memory parity, and test compatibility while honoring `config.allow_human_steer`.
- `harness/examples/gym_agent.py` — composed `NavigationController` onto `GymAgent` with thin method delegates, synced `_nav_cache_key`/`_nav_cache` properties, and re-exported pathfinding/navigation constants and helpers, preserving existing behavior and test compatibility.
- `harness/examples/gym_agent.py` — composed `WorldMemory` onto `GymAgent` with synced `@property` delegates (`_world`, `_warps`, `_tiles`, `_walls`, `_object_blockers`, `_failed_gotos`, `_pending_goto`), thin method delegates, and re-exported spatial constants, preserving existing checkpoint/durable-memory parity and test compatibility.
- `harness/examples/gym_agent.py` — composed `BattleController` onto `GymAgent` with thin delegates (`_battle_phase`, `_tool_battle_move`, `_tool_run_away`, `_two_option_menu_ready`, `_note_battle_wipe`, `_blackout_after_battle`, `_battle_end_outcome`), synced `_battle_wipe_seen`/`_last_enemy_hp`/`_run_confirmed` properties, and re-exported battle constants, preserving existing behavior and test compatibility.
- `harness/examples/gym_agent.py` — composed `AutoplayController` and `LegacySkips` onto `GymAgent` with thin delegating methods/properties and re-exported menu/bit constants, removing extracted autoplay and legacy-skip implementations while keeping `HarnessConfig.stream_preset()` behavior-identical and disabling battery-save autoplay and legacy skips under `HarnessConfig.eval_preset()`.
- `harness/examples/gym_agent.py` — routed observation guidance rendering through `self._meta.render_guidance()`, gated `_tick_objective()` on `guidance_mode == "walkthrough"`, gated `_ensure_resume_checkpoint()` on `auto_rollback`, and delegated `stop_after_badge` checks to `self._meta.should_stop_after_badge()` so `HarnessConfig.eval_preset()` emits zero walkthrough hints, zero rollback checkpoints/rewinds, and zero model escalations while `stream_preset()` stays behavior-identical.
- `harness/examples/gym_agent.py`, `harness/agent.py`, `harness/meta.py`, `harness/llm.py`, `harness/durable_memory.py` — threaded optional `HarnessConfig` through `GymAgent`, `PokemonAgent`, `MetaHarness`, `LLMClient`, and durable memory path resolution, defaulting to `HarnessConfig.from_env()`. Removed import-time `BUDGET_USD` binding and class-level `GymAgent.model` env binding while keeping dynamic backward-compat module/class access.
- `harness/bench/isolate.py`, `harness/bench/runner.py`, `harness/eval/replay.py`, `harness/eval/local_env.py`, `env/emulator.py` — replaced global `os.environ` save/clear/restore mutation hacks with explicit `HarnessConfig` builders (`build_bench_config`, `build_eval_config`) and explicit `PyBoyEmulator` save-path arguments.
- `.github/workflows/ci.yml` — removed `continue-on-error: true` from the `pyright` CI job so typechecking is blocking.

### Fixed
- `env/emulator.py`, `env/nav_graph.py`, `harness/durable_memory.py`, `harness/meta.py`, `harness/examples/gym_agent.py` — resolved all 35 pre-existing `pyright` errors (typed PyBoy kwargs, narrowed `dict`/`list`/`int` lookups, fixed 4-tuple vs 5-tuple candidate annotation in `gym_agent.py`, and guarded `MetaHarness.model()` when `escalation_model` is `None`). `uv run pyright env harness` now exits 0 with 0 errors and 0 warnings.

## 2026-12-27

### Changed
- `harness/examples/gym_agent_observation.py` (new), `harness/examples/gym_agent.py` — piece 1 of the gym_agent.py module split: the pure observation/prompt text helpers moved out unchanged (`parse_text_tool_call` and its regex/parse helpers, `_strip_image_urls`, `_story_progress_line`, `_format_moves`, `_format_bag_line`, plus the cross-turn history builders `_observation_brief`, `_history_action_summary`, `_goto_history_outcome`). gym_agent.py re-exports the module-level names and re-attaches the three state-reading helpers as class attributes, so every call site and import keeps working. No behavior change: full suite 828 passed / 67 skipped before and after, characterization tests untouched, pyright error set identical (35 pre-existing).

### Fixed
- `harness/objectives.py`, `tests/test_objectives.py` — Cut, Surf, and Strength teach objectives now check party species against a static table generated from [pret/pokered base stats](https://github.com/pret/pokered/tree/fb444ff0ae97dd6f020243b053e8ac42eb5878a5/data/pokemon/base_stats) at `fb444ff`. A party with no compatible member gets a `cut-user`, `surf-user`, or `strength-user` objective with sourced catch or PC-swap directions instead of an uncompletable teach loop. HM observations now include the ITEM-menu teach route, and the Cut tier-4 hint no longer misdirects the agent to PC storage. Full suite: 835 passed / 67 skipped (828 baseline plus 7 tests); pyright remains at 35 pre-existing errors.
- `harness/bench/metrics.py`, `bench/scenarios/vermilion-cut.json` — `hm01_same_member_retries` attributed HM rejections to the wrong party member (or none) on real game text. The Gen 1 rejection is two boxes: `"<NAME> is not / compatible with"` (names the member) then `"It can't learn / <MOVE>"` (names nothing), and the harness joins box lines with `" / "`. The old after-regex only matched the second box and captured `It` as the member; its `not compatible` alternative never matched the joined first box, so trials where only the first box was sampled scored 0 via `after_turn=None`. The after-regex now captures the member from the first box, `_capture_party_member` returns the first capture-group match (no more first-token fallback, so `It` is never attributed), and a `same_party_member` metric with no captured member scores 0 (unattributed) instead of counting every rejection. `cant_learn_turn` also recognizes the first box. The vermilion-success fixture now uses the real two-box text; all pre-existing pins still pass unchanged.
- `tests/test_bench_scoring_characterization.py`, `tests/test_harness_bench.py` — pins for the corrected attribution: member captured from the `is not / compatible with` box, `It can't learn` never attributed, same-member retries counted on real text, other members ignored, box-2-only streams unattributed (0).

## 2026-12-26

### Added
- `harness/bench/`, `bench/scenarios/vermilion-cut.json`, `bench/README.md` — headless Gym Agent A/B runner. `python -m harness.bench run` loads a scenario savestate and memory copy, plays variant A (the current harness) for a turn cap or until the success condition, and writes per-trial jsonl plus a markdown/JSON report. Trials copy live save and memory files into the trial directory and refuse to write the configured live paths. Metrics are generic matchers over `harness.jsonl` and RAM snapshots. The live harness, stream, overlay, system prompt, and save formats are unchanged.
- `tests/test_harness_bench.py` — scenario parsing, each metric matcher against fixture jsonl, report aggregation with max-turn censoring, a live-path write guard, and a two-turn stubbed-LLM smoke trial on a fake emulator. Also covers trial-local memory with a ROM-matched save stem, staged reruns, leftover-trial reports, rising-edge Cut retries, PC reuse that requires a new A press, and first-screen matching across observation and RAM phases.
- `env/nav_graph.py`, `harness/examples/gym_agent.py` — unused interior LAST_MAP exits are labeled with the ROM destination map and landing tile. If that landing is in a different outdoor component than the entry, the line names the connections that landing reaches and the entry does not. Ambiguous or unknown landings say so. Used warps still keep the recorded landing.
- `tests/test_multimap_reachability.py` — Cerulean Trashed House back exit names Cerulean City (27,9) and Route 5; unused front-door tile (3,7) names (27,11); Badge House back exit; Route 22 Gate ambiguous LAST_MAP; unknown LAST_MAP.
- `env/geography_gen1.py`, `env/nav_graph.py`, `env/runtime.py`, `harness/examples/gym_agent.py` — EXITS and CONNECTIONS now account for doors, warps, and map-edge connections, not only walking on the current map. Geography is decoded once per ROM load from map headers, warp tables, connections, and tileset collision, including unvisited interiors. Labels distinguish a direct walk, a short warp chain such as `reachable via (27,11) -> Cerulean Trashed House -> exit (27,9)`, and `not reachable from here` with a known reason (blocked, ledge is one-way). The current map uses live collision, learned walls, and sprites; other maps use the cached static graph. `goto` stays on the current map and, when the target is only reachable through a door, returns `use door (x,y) first` instead of walking the fence. Decisions are logged as `reachability` events. Save, memory, notes, and history formats are unchanged.

- `tests/test_multimap_reachability.py` — Cerulean City from ROM data, a one-way warp, a ledge, an NPC-blocked corridor, and the Cerulean `goto` door message.

### Fixed
- `harness/bench/` — trial battery saves are named after the ROM stem so durable memory stays in the trial directory and the scenario seed loads. A failed rerun stages the replacement and keeps the previous trial. Reports read the latest batch and drop leftover higher-numbered trials. HM01 retries count a new failure after the error clears. PC repeats require a new A press. First-screen metrics inspect observation and RAM text in order. Timeouts censor only first-turn metrics that never fired.
- `env/nav_graph.py` — unused LAST_MAP exits stay `outside (ambiguous)` when ROM landings sit on more than one map. Entry no longer picks a destination: Route 22 Gate's script sets LAST_MAP from the exit half, so the far door is not the route the player entered from.
- `env/bg_events_gen1.py`, `harness/examples/gym_agent.py` — a bg event on a warp tile is listed as `exit` instead of `sign`. Cerulean Trashed House (3,0) is a real wall-hole bg event on the back-exit warp; VISIBLE OBJECTS no longer calls it a sign.
- `tests/test_bg_events_gen1.py` — synthetic and ROM coverage that a bg event overlapping a warp is an exit, while ordinary signs stay signs.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — harness restart restores the save-aligned memory file and used to drop warps learned after the last in-game save. Those `.live`-only warp keys are now merged back in, because destinations are ROM facts. Notes and other progress-tied fields still restore from the committed snapshot so Continue can roll the cartridge back. Startup logs a `durable_warps_merged` lifecycle event with committed, live, kept, added, and dropped counts.
- `env/text_gen1.py` — `decode_tilemap` now reads only drawn text-box interiors. Battle HUD digits and black-bordered transitions no longer appear as ON-SCREEN TEXT. Overworld and battle dialogue, including partially drawn lines, still decode from the box.
- `env/text_gen1.py` — the regular Fight list and the party-selection roster decode again. Fight joins the TYPE/PP box to the move list, so the move names and cursor were dropped. The party cursor sits above the message box, so a cursor move could report `nothing changed`. Both regions are gated on the live menu layout. HUD and transition screens still emit no text.
- `harness/examples/gym_agent.py` — LAST INPUT reports `goto` outcomes (`no_path`, interrupted, blocked by an object) and keeps the `use door (x,y) first` hint instead of `nothing changed`.
- `harness/llm.py`, `harness/examples/gym_agent.py` — completion cap defaults to 1024 and is set by `POKEMON_MAX_COMPLETION_TOKENS` (`POKEMON_LLM_MAX_TOKENS` still works). A capped reply with no tool call is logged as `llm_truncated` and retried once with a short tool-call instruction (`llm_truncation_retry`).
- `harness/examples/gym_agent.py` — VISITED MAPS is a count plus nearby visited maps. RECENT EVENTS keeps the last few entries and older entries for the current map, and omits the lifetime wild-battle tally. FAILED GOTOS ages are `this turn` / `N turns ago` / `earlier` instead of a turn number from a previous run.
- `tests/test_text_gen1.py`, `tests/test_llm_client.py`, `tests/test_gym_agent.py`, `tests/test_recent_events.py`, `tests/test_failed_goto_memory.py`, `tests/test_durable_memory.py` — fixtures and assertions for the four perception and prompt fixes.
- `tests/test_text_gen1.py` — ROM-layout Fight and party-menu fixtures, including cursor movement, plus a check that leftover party-menu bytes do not decode the battle HUD.
- `env/geography_gen1.py`, `env/nav_graph.py`, `harness/examples/gym_agent.py`, `harness/eval/local_env.py` — LAST_MAP exits land only on outdoor maps, so Red's house no longer offers the upstairs stairs. Door hints and via labels use the forward walk from a warp landing, so a ledge above that landing is not treated as reachable. A blocked exit names the person who actually seals the route. Learned outward walls still seal a connection when geography is present. Offline replay attaches the same cached ROM geography as the live backend.
- `harness/examples/gym_agent.py` — legacy notes stay `(legacy, age unknown)` instead of being restamped with the current turn and objective. Completed-objective archive matches titles and distinctive title phrases from `STEPS` / milestone labels, so a note such as "help Bill and obtain S.S. Ticket" archives after that step. Exact hyphenated keys still archive even when a later objective mentions the same place name. Title phrases that a current or later objective still needs, such as the S.S. Ticket before boarding, stay active. PR 53 restamps (`source=legacy` with a fabricated stamp) are reverted on load, including notes PR 53 archived after that restamp, then the archive rule runs. Note text is preserved.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — the in-game save interval no longer resets on harness restart. Last successful save unix time is stored in the memory file; if that field is missing, the source `.sav` mtime is used. After restart the next save is due at last_save + interval, including soon after start when overdue. `.live` writeback mtime is ignored because SRAM persist updates it every minute.
- `harness/examples/gym_agent.py` — `_migrate_object_walls` now builds `_collision_constraints` once per call and looks up ledge hops through the same helper `_move_destination` uses, instead of rebuilding the 40x36 collision grid for every learned wall. Observation text and migrated walls/blockers stay the same; Cerulean-sized maps no longer spend tens of seconds in that rebuild during `_pathing_walls`.

### Changed
- `README.md`, `docs/streaming.md` — document the 1024 completion-token default and `POKEMON_MAX_COMPLETION_TOKENS`.
- `tests/test_memory_lifecycle.py`, `tests/test_notes.py`, `AGENTS.md` — legacy notes render as `(legacy, age unknown)` again. Added repair coverage for a PR 53-damaged memory file, same-turn agent/HUMAN stamps, archived restamp recovery, later-objective ticket notes, exact `route-1` keys, and restart save-interval tests.

### Added
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — Gym Agent records each overworld interaction that starts by pressing A on a faced NPC, object, or sign (`FACING` / `IN FRONT` + `CONTROL`). Tracking runs per button inside `press`, so `RIGHT` then `A` uses the post-turn target and `A A` can open and close in one call. Repeat counts key NPCs by sprite slot and background targets by map tile. The record keeps target label and tile, map, start/end turn, and inventory, objective, and event-flag deltas when dialogue closes. The last 8 persist with checkpoint and save-keyed memory; old memory files still load. Repeating the same target with no meaningful delta adds escalating factual `INTERACTION REPEAT` lines at 2/3/5/8 completions and logs `interaction_repeat` to `harness.jsonl`. Advancing dialogue inside one open interaction is not counted. `goto` omits the `press A to interact` nudge when the previous identical interaction produced nothing. Unstamped legacy notes are stamped with the current objective so they age and archive on objective change. Early archive requires a full objective title or a hyphenated key, so ordinary words such as "house" stay active. `[HUMAN]` lines stay archived.
- `tests/test_interactions.py`, `tests/test_memory_lifecycle.py`, `tests/test_notes.py` — interaction records and deltas, dialogue-advance is not a repeat, escalating repeat feedback and jsonl events, per-button press tracking, moving-NPC repeat identity, goto nudge drop, memory round-trip and old-file load, and legacy-note archive.
- `env/text_gen1.py`, `env/runtime.py`, `harness/eval/local_env.py`, `harness/examples/gym_agent.py` — Gen 1 observations now include compact RAM facts the model was missing in dialogue loops: `CONTROL: OVERWORLD|DIALOGUE|MENU|BATTLE` from `wFontLoaded`/`hWY`/battle/menu bytes, `FACING` plus the labeled tile or object in front, and `ON-SCREEN TEXT` decoded from `wTileMap` through the pret charmap while a text box is open. After each game action the next observation adds `LAST INPUT:` with the call and the measured effect (position/map change, dialogue opened/advanced/closed, text/menu/battle change, facing, or nothing changed). The same fields are logged on the `observation` event in `harness.jsonl`. Fire Red snapshots without those labels omit the new lines. Battle-strategy prompt text is unchanged.
- `tests/test_text_gen1.py` — charmap decode of a fixture text box, closed-box skip, control classification (overworld/dialogue/YES-NO/START/shop/battle/unlabeled), leftover START bytes after close and during later dialogue, `$54` scenery vs drawn `POKé` letters, facing and in-front labels, observation rendering, LAST INPUT transitions including shop cursor and battle HP/PP, and replay metrics that treat `CONTROL: MENU` as not dialogue.
- `harness/eval/metrics.py`, `harness/eval/replay.py` — stuck-loop dialogue counts prefer `CONTROL: DIALOGUE` when the snapshot has it, so START/YES-NO menus and battles are not scored as dialogue. Older turns without `control` still use `in_dialogue`.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — Gym Agent memory now has a lifecycle. A POSTed steer is shown as `HUMAN STEER` on the next decision, then as an aged `HUMAN HINT` until the objective key changes or `POKEMON_STEER_MAX_TURNS` turns pass (default 20). Steers are no longer appended to NOTES. New notes are stamped with creation turn and objective; when the objective changes, notes tied to the old key move to an archived store that stays on disk and appears only as `ARCHIVED NOTES: N`. Unstamped notes from old saves render as `(legacy, age unknown)` and are kept. Legacy `[HUMAN]` lines stay on disk and leave the active prompt. `note` replace/delete still address active indexes. When the circuit breaker fires it still wipes conversational history, and the next prompt keeps a deterministic `BREAKER EVIDENCE` summary: current and last completed objective, repeated action counts, recent position spread, and whether stale notes were archived. Archive and expiry events are logged to `harness.jsonl`. Structured note records are authoritative: the active 1200-character cap does not drop archived notes, multiline note text is stored as one stamped entry, Fire Red uses the live milestone key, and note/steer ages use a rewindable memory clock so a restored hint does not regain urgent `HUMAN STEER` status.
- `tests/test_memory_lifecycle.py` — steer lifetime and expiry, objective-change archiving, legacy-note rendering, replace/delete against active indexes, breaker evidence summary, and loading an old-format notes file. Also covers archive survival across the active cap, restored hints after a turn-counter reset, Fire Red milestone rotation, and multiline note stamps.
- `harness/eval/replay.py`, `harness/eval/local_env.py`, `harness/eval/metrics.py` — offline Gym Agent replay from a PyBoy save-state. The CLI loads a fresh headless emulator, runs the production agent loop for a capped number of turns, and writes harness-style jsonl plus `metrics.json` (single-A presses, identical-action streaks, tiles, map/objective changes, dialogue vs overworld turns, voluntary interaction restarts, dialogue vs free goto/exit attempts, optional `--until-map` / `--until-objective`). `--memory` seeds a private notes copy; live save, memory, and `runs/` stay untouched. `--compare` prints a small metrics table. `--turns` defaults to 150 with a hard max of 500.
- `tests/test_eval_replay.py` — metrics definitions, CLI arg handling, and a fake-LLM / fake-emulator replay that does not touch live files or the network.

### Changed
- `tests/test_notes.py`, `tests/test_circuit_breaker.py`, `tests/test_durable_memory.py` — NOTES assertions follow the stamped/legacy rendering and archived `[HUMAN]` lines.

### Fixed
- `env/text_gen1.py` — START is MENU only while the window is open and the drawn START box is on the tilemap, so leftover cursor bytes after B no longer report MENU while walking or during later NPC dialogue. A live mart Buy/Sell/Quit prompt (`wTextBoxID=$15`) is MENU. Tile `$54` is treated as map graphics, not the `POKé` script command.
- `harness/examples/gym_agent.py` — LAST INPUT now reports enemy HP, player HP, and move PP changes, so a resolved `battle_move` that returns to the same FIGHT menu is not summarized as nothing changed.
- `harness/eval/replay.py`, `harness/eval/metrics.py` — replay now refuses a missing or incomplete `.sym` file, writes into a staging directory so a failed rerun cannot erase previous results, records every tool call in a turn, classifies dialogue from the observation the model saw, and counts post-action tile/map/objective progress on the last turn.
- `harness/eval/replay.py`, `harness/examples/gym_agent.py` — an explicit replay `--memory` seed is force-loaded even when its play_time is ahead of the savestate. The live Continue guard is unchanged. Replay restores the seed before the turn-zero target check, logs the seed note counts, writes `notes_active` / `notes_archived` at start into `metrics.json`, and exits non-zero before any model call if the seed is rejected or its notes never load.

## 2026-12-25

### Added
- `tests/test_notes.py` — replace and delete by index, an out-of-range index returns an error and changes nothing, numbering appears in the observation, and old memory json still loads.
- `env/sprites_gen1.py`, `harness/examples/gym_agent.py` — Gen 1 map objects now carry the slot picture id (`wSpriteStateData1 + slot*$10 + SPRITESTATEDATA1_PICTUREID`) and a ROM-faithful sprite label from pret `sprite_constants.asm`. VISIBLE OBJECTS lines are `- <label> at (x,y), stationary|moving[, adjacent DIR]`. Labels describe the sprite sheet (`super nerd`, `nurse`, `item ball`, `boulder`); unique sheets keep their pret names (`Oak`, `Koga`). Unknown walking ids fall back to `person`, unknown still ids to `object`. No per-map names.
- `tests/test_sprites_gen1.py` — fake WRAM covers picture-id reading, pokered constant labels, unknown-id fallback, and labeled observation lines.
- `env/bg_events_gen1.py`, `env/runtime.py`, `env/gamestate.py`, `harness/examples/gym_agent.py` — Gen 1 VISIBLE OBJECTS now lists background interactables derived from the current map: signs from map bg events (`wNumSigns` / object data), tileset interactions from `BookshelfTileIDs`, and visible hidden events keyed by map (PCs/computers, bookcases, other fixtures). Hidden items and coins are omitted. Each line is a generic kind plus tile (`sign`, `PC/computer`, `bookshelf`, or `interactable`) and the same `adjacent DIR` hint sprites use. The list is nearest-first and capped at 8. Fire Red is unchanged.
- `tests/test_bg_events_gen1.py` — Bill's house and a Pokecenter list the PC at the ROM coords, an outdoor sign is listed, a map with none adds nothing, hidden items stay hidden, and `goto` to a listed PC tile returns `arrived_adjacent` / `facing_target`.

### Changed
- `harness/examples/gym_agent.py` — NOTES are numbered in the observation. The `note` tool keeps append and the 1200-character cap, and accepts `op` (`add`, `replace`, `delete`) plus `index` so a wrong or outdated note can be replaced or removed. Notes still persist as the existing memory-json string, so old saved notes load unchanged.

### Fixed
- `harness/examples/gym_agent.py` — a `note` replace that would exceed the 1200-character cap is rejected without changing saved notes. Text-form `note(op=..., index=...)` calls, including replacement text with parentheses, are parsed as edits instead of being appended. Replace/delete indexes must be integers.
- `env/bg_events_gen1.py` — leftover PC hidden events on walkable floor, such as Celadon Hotel `(13,3)`, are omitted. Drawn PCs on impassable tiles stay listed.
- `harness/examples/gym_agent.py` — `goto` to a listed PC stands on the tile south of it and faces up, because the PC handlers open only from that side.
- `harness/examples/gym_agent.py` — FAILED GOTOS entries are re-checked against the current `goto` planner when the observation is built. A record whose target is now reachable, including a solid object/sprite/impassable tile with a reachable adjacent approach, is dropped from the observation and from persisted memory. Entries that still have no path stay. `arrived_adjacent` / `facing_target` still clear the matching record and do not record a failure. Old memory files with the same `failed_gotos` tuples still load.
- `harness/examples/gym_agent.py` — `goto` to a non-walkable object, sprite, or impassable background tile now paths to the nearest reachable adjacent tile and faces the target instead of returning `no_path`. The result tells the model it arrived adjacent and should press A; A is not pressed automatically. If no adjacent tile is reachable, `goto` still returns `no_path`. Facing uses a turn-length press so a ledge takeoff does not hop, and approach tiles skip warps unless the player is already standing on one. The `goto` tool description notes this in one line.
- `harness/objectives.py`, `harness/examples/gym_agent.py` — campaign objectives now carry the map ids where that objective is carried out. While the current objective is unfinished and those maps include the current map, EXITS still lists each warp factually but omits the `not taken yet` lure. Other maps keep the unused-exit label.

### Added
- `tests/test_failed_goto_memory.py` — a stale failed-goto record for a solid tile with a reachable neighbour is dropped from the observation and memory, a genuinely unreachable tile stays, old-format memory json with those records still loads, and `arrived_adjacent` clears the matching record without recording a failure.
- `tests/test_goto_interact.py` — `goto` to a solid tile ends adjacent and facing it without pressing A, an unreachable solid tile still returns `no_path`, and the EXITS line drops `not taken yet` only when the objective's maps include the current map. Also covers turning on a ledge takeoff without hopping, and refusing a solid-target approach that would step onto a warp.

### Fixed
- `harness/objectives.py`, `harness/meta.py`, `harness/examples/gym_agent.py` — malformed or missing campaign snapshot fields (`event_bits`, party `moves`) and exceptions during objective selection no longer escape the Gym Agent turn. Evaluation keeps the previous objective and hint counters, logs one `objective_error` per occurrence, and the turn continues. `_tick_objective` also swallows later guidance failures so a bad tick cannot idle the live loop.
- `env/gamestate.py` preserves the main game snapshot when an optional campaign read fails. `harness/meta.py` and the Gym Agent keep the last valid objective, pause hint counters and log `objective_error` until evaluation succeeds. Tests cover recovery during play, town visits and the Saffron gate.

### Added
- Red/Blue campaign objectives through the Champion in `harness/objectives.py` and `harness/meta.py`. The Gym Agent presents one immediate goal and logs its progress and hint tier. The status reader supplies native event, town, guard and gate state so Continue can resume without a new save format.

### Fixed
- `harness/examples/gym_agent.py`, `env/symbols.py` — a live Gen 1 YES/NO box is classified as `yes_no` from pret `wTextBoxID=TWO_OPTION_MENU`, `wMaxMenuItem=1`, the menu cursor, and `wMenuWatchedKeys` A/B wait, including trainer switch `(Y=8,X=1)`, catch nickname `(Y=8,X=15)`, and wild `Use next POKéMON?` `(Y=10,X=14)` after a faint. `wMenuExitMethod` 1/2 rejects a completed box whose leftover bytes survive CloseTextDisplay, so declining Save does not leave a phantom `MENU: yes_no`. `battle_move` and `run_away` return `{status: yes_no, phase: yes_no}` and send no buttons, so the model can answer with `press`. Post-battle A cleanup stops if that box is still up. The observation adds one factual `MENU: yes_no` line while the prompt is waiting. Intro, text, and attack-animation `resolving` still report `in_transition`. The battle-strategy paragraph and GOAL text are unchanged.

### Added
- `tests/test_battle_move.py` — trainer-switch, fainted use-next, nickname, and leftover MESSAGE_BOX bytes; `battle_move`/`run_away` leave the prompt unanswered; `press` A/B/DOWN work; a move that ends on YES/NO does not confirm it; post-battle nickname stays visible after the battle flag clears; leftover YES/NO bytes with `wMenuExitMethod=2` are not a live prompt; stuck resolving still returns `in_transition`.

### Added
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — the Gym Agent records a rolling history of map transitions (from/to map and tiles, turn, tick) and adds one factual `ROUTE LOOP:` observation line when the same warp pair is crossed back and forth 4 or more times in the last 30 transitions, or a map/warp cycle of length 2–6 repeats 3 or more times, with no new tile, warp, or map during that stretch. Crossings are recorded when a warp settles, so a press batch that leaves and returns still counts. A longer repeating cycle is preferred over a two-map pair that is only part of it. The via-tiles clause is omitted when the counted trips used different exits. The line holds through battle/dialogue/menu/warp so it does not flap between crossings, refreshes only on a new cycle crossing, and clears on a new tile, warp, or map, leaving the cycle maps, or 24 settled overworld turns without another cycle crossing. History and the latched line persist in checkpoints and save-keyed memory; old files without those fields still load.
- `tests/test_route_loop.py` — ping-pong across two maps fires, a multi-map cycle fires, a single Pokecenter round trip does not, discovering a new tile/warp/map clears the line, battle holds it, a production-like 167-bounce and 60-lap commute replay fires, durable round-trip, and old memory without the new fields loads. Also covers batched same-map press round trips, mixed staircases, mid-cycle observations, and expiry on the 24th idle turn.

### Fixed
- `harness/examples/gym_agent.py`, `harness/durable_memory.py`, `env/sprites_gen1.py`, `env/gamestate.py` — a failed overworld step whose destination tile holds a live map object is stored as an object blocker keyed to that tile (and sprite slot when known), not as a permanent learned terrain wall. The pathfinder treats those tiles as blocked only while a live object is still there; each observation revalidates against sprite RAM so a moved or removed object reopens the route. Existing learned walls on the current map whose target tile is occupied by a live object are converted on load and whenever that map is observed. KNOWN WALLS lists only terrain edges. `goto` adds a factual `blocked_by_object: {x,y}` when the last tile is occupied by or next to a visible object. Classification uses the pre-input sprite snapshot so a sprite that leaves during settle is not learned as terrain, and ledge-hop takeoff edges are blocked when the landing tile holds a live object. Old memory files without `object_blockers` still load. Status carries every live object for occupancy; the observation still shows the nearest 8.

### Added
- `tests/test_object_blockers.py` — object bump records a blocker not a wall, removing or moving the object reopens the old tile, terrain bumps still learn walls, map-61 learned edges migrate from fake sprite RAM and the pathfinder reaches past them once one object is gone, old memory files load, `goto` reports `blocked_by_object`, KNOWN WALLS omits object edges, a sprite that leaves during settle does not become a terrain wall, and a ledge hop cannot land on an object-blocked tile.
- `tests/test_sprites_gen1.py` — uncapped `read_map_objects` returns every on-map object and includes the sprite slot.

### Added
- `env/sprites_gen1.py`, `env/gamestate.py`, `harness/examples/gym_agent.py` — the Gym Agent observation lists a `VISIBLE OBJECTS:` section from live Gen 1 sprite WRAM (`wSpriteStateData1` `$C100`, `wSpriteStateData2` `$C200`, 16 slots of `$10` bytes, slot 0 = player). Each line is a map tile in the same `(x,y)` system as the player, walls, and exits (`MapY`/`MapX` minus pret's `+4` bias), plus `stationary` or `moving` from movement byte 1 (`$FF` = STAY) and `adjacent UP/DOWN/LEFT/RIGHT` when the object is one tile from the player. Empty slots (picture ID 0), missable/toggleable objects whose hide bit is set, and off-map coordinates are omitted. The list is nearest-first and capped at 8. Status JSON carries only `{x, y, stationary}` — no picture IDs or object identities. Fire Red / missing sprite labels omit the section. Pathfinding and learned walls are unchanged.
- `tests/test_sprites_gen1.py` — fake WRAM covers empty-slot skip, coordinate offset, stationary vs moving, missable/toggleable hide flags, off-map skip, the 8-object cap, player-slot skip, observation rendering (including adjacency), and `read_game_status` attaching `objects`.

### Fixed
- `harness/examples/gym_agent.py`, `harness/llm.py` — empty assistant turns (content `''`/`None`, no `tool_calls`) are no longer appended to the in-turn conversation or sent on the next request. History restore, trim, and `LLMClient.chat` drop those messages and any tool results whose assistant tool_call is gone, so Mistral does not 400 with "Assistant message must have either content or tool_calls". Valid tool-call assistants with empty content are kept.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — the same-spot circuit breaker now records a scoped fact (map, tile, last action, optional goto target, nearby-turn count) instead of lasting advice in NOTES. The observation line expires when the player leaves that map, walks outside the 2-tile loop neighborhood, or spends 24 settled overworld turns nearby without the hover loop still active. Intermediate `goto`/`move`/`press` tiles also expire it, so a detour that leaves and returns cannot keep a stale stall. Battle, dialogue, menus, cutscenes, and in-progress warps hold the line so it does not flap off while the stall is unchanged. `note()` is not recorded as the stall action, and a rewind resets the loop streak so a discarded branch cannot re-fire the breaker. Legacy `CIRCUIT BREAKER:` notes, including a stale `(25,10)` line, are stripped from the scratchpad on load and then follow the same rules. PREVIOUS NAVIGATION, RECENT EVENTS, BAG/PP, and battle-phase lines are unchanged.

### Added
- `tests/test_gym_agent.py`, `tests/test_llm_client.py` — empty and `None` assistant replies are not resent on the tool-call reprompt; restore drops empty assistants and orphaned tool results; leftover history after durable restore is sanitized before the next request; `LLMClient.chat` strips the same payloads before the provider call.
- `tests/test_circuit_breaker.py` — factual scoped firing, last-action/target recording, repeated-loop persistence, no flap inside the neighborhood, expiry on neighborhood/map/blackout/surf/successful move, hold across battle/dialogue/menu/cutscene/warp, idle expiry versus an active loop, legacy stale-note load, unparseable legacy drop, durable round-trip, and old-file load.
- `env/gamestate.py`, `env/runtime.py` — Gen 1 bag items now resolve to pret display names (Potion, Poke Ball, Ether, TMs, …) instead of `#14`-style ids. Status includes `pc_item_count` from `wNumBoxItems` when that label is present. Party and battle moves include `max_pp`, computed from the loaded ROM's Moves table (bank `0x0E`, `0x4000`, PP byte) plus PP Ups in the top two bits of the PP byte (each Up adds `min(base/5, 7)`, max 3 Ups). Empty move slots stay omitted.
- `harness/examples/gym_agent.py` — the observation lists the full bag with quantities and marks key items, and prints each occupied move as `slot N: NAME cur/max PP` so missing slots 3/4 are obvious. PREVIOUS NAVIGATION, RECENT EVENTS, and battle-phase lines are unchanged.
- `tests/test_gamestate.py`, `tests/test_gym_agent.py` — bag name decoding, ROM Moves PP reads, max PP with 0–3 PP Ups, empty-slot omission, and observation rendering of the bag and move list.

### Fixed
- `env/gamestate.py`, `harness/examples/gym_agent.py` — bag contents are decoded whenever `wNumBagItems`/`wBagItems` are labeled, even if `wEventFlags` is missing. Status now includes `bag_readable` so a missing inventory label is not shown as `BAG: empty`. A known PC count still appears when the bag itself is unreadable.
- `harness/examples/gym_agent.py` — Gen 1 `battle_move` now classifies the live battle phase from RAM and menu bytes (intro, text, action menu, move select, party/item menus, resolving, faint/switch, YES/NO, learn-move, ended, blackout) and drives FIGHT from that phase. A missing active mon or a choice prompt returns `{status: in_transition, phase}` instead of a slot or "fight menu did not open" error. Before a retry or failure, the tool checks whether the selected move's PP dropped or the turn otherwise resolved; a consumed turn is reported as success and is never executed twice. The forget-move list is recognized at pret `TryingToLearn` coordinates `(Y=8, X=5)`. After FIGHT or a later-slot confirm, leftover menu bytes are treated as stale until text or a new prompt appears, so the turn still flushes. An in-battle party wipe stays on loss text until the battle flag clears. `_last_enemy_hp` is updated from each live snapshot so a knockout reports `outcome: won`. Battle cleanup uses `wTextBoxID` (`MESSAGE_BOX` vs the battle menu) instead of `hWY`, because pret leaves the battle window visible for the whole fight; the next action, faint/switch, or learn-move prompt is left for the model. An unloaded `wBattleMon` is intro even when leftover FIGHT-list bytes remain, so a new encounter still advances. The Safari Zone BALL/BAIT/ROCK/RUN menu is `safari_menu` even though Safari never loads `wBattleMon`, so `battle_move` returns `in_transition` instead of confirming BALL. PR 33 `outcome` fields and `RECENT EVENTS` are unchanged.

### Added
- `tests/test_battle_move.py` — phase detection, intro with `wBattleMon` still empty, leftover FIGHT cursor during intro, faint/switch prompt, PP-drop overriding a scrambled menu read, no second move confirm after PP drops, forget-list coordinates, leftover Struggle/slot-2 menu bytes, in-battle wipe text, knockout `outcome: won`, cleanup that stops at the next action/faint/learn prompt while the battle window stays visible, and a Safari menu that sends no buttons.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — the Gym Agent records a bounded list of factual RAM-transition events (heal, faint, blackout, evolution, level-up, PP reaching 0, trainer battle start/win/loss, badge) and keeps wild-battle won/fled counts. The observation shows up to 8 `RECENT EVENTS:` lines. Events persist in checkpoint sidecars and the save-keyed memory file; old files without `recent_events` still load.
- `tests/test_recent_events.py` — heal/faint/blackout/evolution/PP/badge detection, wild-battle aggregation, the 8-event cap, durable round-trip, old-file load, `_clear_durable_fields`, `run_away`/`battle_move` outcomes, compact-history labels, Oak's Lab rival losses, catches, Teleport after a failed run, and badge events surviving checkpoint restore.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — when `goto` stops short of its tile because of a battle, trainer-sight script, dialogue, or other observed movement lock, the Gym Agent stores that target, the interrupt cause from the tool result, and the last position. The observation adds one `PREVIOUS NAVIGATION:` line while that record is set. The record is cleared when the player stands on or walks across the tile, issues a different overworld `goto`, or leaves the map; a later `no_path` on the same target replaces the stored result. Compact history now labels `goto` outcomes as `arrived`, `interrupted(...)`, `no_path`, or `entered new map`. Old memory files without `pending_goto` still load. The stored destination is never auto-resumed.
- `tests/test_interrupted_goto.py` — wild/trainer/dialogue interrupts, refused in-battle `goto`, same-target retry, reach/map-change/replace/no_path clearing, crossing the target in one `move`, history labels, durable round-trip, old-file load, and `_clear_durable_fields`.

### Fixed
- `harness/examples/gym_agent.py` — `run_away` and `battle_move` report `escaped` only when the battle ends with a living party after a run. A wipe is `outcome: blackout` with `escaped: false`, including the case where blackout text has already restored HP and halved money. Compact history now keeps that outcome (`run_away() -> blackout`). Oak's Lab rival losses, enemy Teleport, and catches are `ended` rather than a win, escape, or flee. A leftover `wBattleResult` of 2 from an earlier run is not treated as a new escape.
- `env/gamestate.py` — Gen 1 status includes `wBattleResult` (`0` win, `1` lose, `2` draw/ran) so battle tools can tell a confirmed run from another battle end.
- `harness/examples/gym_agent.py` — recent events are recorded after the turn's action and before milestone checkpoints or cartridge autosave, so a badge earned on that turn is in the sidecar.

## 2026-12-24

### Fixed
- `harness/examples/gym_agent.py` — failed-goto pockets now require mutual reachability, so a one-way ledge does not merge or erase the lower side's `no_path` records. The 32-entry cap evicts oldest-to-newest instead of by turn number, so a checkpoint resume cannot drop a fresh failure. The circuit breaker appends its line without trimming unrelated NOTES.

### Added
- `harness/examples/gym_agent.py` — the same-spot circuit breaker ignores battle and dialogue/menu turns, does not fire or rewrite notes during battle, and replaces only its own prior `CIRCUIT BREAKER:` line so other notes stay. Overworld loop firing is unchanged.
- `tests/test_circuit_breaker.py` — long battle stays silent, dialogue turns do not raise the streak, an overworld loop still fires, unrelated notes survive, and a full scratchpad is kept.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — when `goto` returns `no_path`, the Gym Agent records the map, a seed tile of the reachable pocket, the target, a count, and the last turn. EXITS appends `goto failed Nx from this area` on that target, and other targets in the current pocket appear on a capped `FAILED GOTOS:` line. Entries are ignored or cleared once the target is reachable or a later `goto` succeeds, and they persist with visited tiles. Old memory files without `failed_gotos` still load.
- `tests/test_failed_goto_memory.py` — no_path recording, pocket scoping, success clearing, rendering cap, store cap, durable round-trip, loading an old memory file without `failed_gotos`, one-way ledge pockets, and resume eviction order.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — the Gym Agent records each tile the player has stood on, per map, and persists the unique coordinates in checkpoint sidecars and the save-keyed memory file. Old memory files with no `tiles` field still load. The current-map observation adds `EXPLORED: you have stood on N of M tiles you can reach on this map` and up to 8 nearest `UNEXPLORED EDGES` that are reachable now and one walk-step from a visited reachable tile. Counts use the same flood fill as EXITS and omit tiles the player cannot currently reach. The section is omitted when live collision bounds are missing, so an optimistic search box is not reported as map coverage. Confirmed warp sources are stored as stood-on tiles, and frontier expansion does not walk through a visited warp.
- `tests/test_tile_memory.py` — visit recording, goto path coverage, durable round-trip, loading an old memory file without `tiles`, frontier edges on a synthetic grid, unreachable-pocket omission, the 8-edge cap, Fire Red observations without collision, warp-tile frontier expansion, and used-ladder sources.

### Fixed
- `env/collision_gen1.py`, `harness/examples/gym_agent.py` — a CONNECTIONS edge counts as reachable only when the player can walk to a source-edge tile and the outward step is legal. The neighbor map's aligned landing tile is read from ROM map headers, connection alignments, tileset collision, and land tile-pair rules. Learned walls in the outward direction on those edge tiles also block the tag. Pallet Town south to Route 21 no longer reads reachable on foot.
- `tests/test_collision_gen1.py`, `tests/test_exit_reachability.py` — water landings, land-pair seams, a reachable edge whose crossing is blocked, learned outward walls, plus the Route 4 split and open-map cases.
- `harness/examples/gym_agent.py` — CONNECTIONS now tags each outdoor edge `reachable` or `not reachable from here`. A connection is reachable when any walkable tile on that map edge is in the same flood fill EXITS uses (collision, learned walls, ledge hops, tile-pair edges, warp avoidance). Split maps such as Route 4's west pocket no longer list an unreachable far edge as if it could be walked. Goal and milestone text are unchanged.
- `tests/test_exit_reachability.py` — split-map connections, an open map with both edges reachable, a fully blocked edge, and the existing map-edge listing checks.
- `harness/examples/gym_agent.py` — EXITS now labels a warp the agent has used as `used, leads to <map> (x,y)` instead of `leads to <map> (x,y), been there`. The old wording treated a recorded landing as proof the destination was covered. Unused warps still say `not taken yet`; reachable / not-reachable-from-here tags are unchanged.
- `harness/examples/gym_agent.py` — VISITED MAPS lists maps the agent has entered, without claiming they are already explored or telling the agent not to backtrack. `_world` records map visits, not seen tiles.
- `tests/test_warp_memory.py`, `tests/test_gym_agent.py` — assert the new EXITS and VISITED MAPS strings.

### Added
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — after the player walks through a warp, the Gym Agent records the settled source tile and landing tile. Those observed transitions persist in the save-keyed memory file with walls and notes, and EXITS annotates each listed warp as `not taken yet` or `leads to <map> (x,y), been there`. Reverse links are not inferred. Reachability tags are unchanged.
- `tests/test_warp_memory.py` — recording a taken ladder, ignoring mid-fade coordinates, durable round-trip, loading an old memory file without `warps`, EXITS rendering, and no reverse-link inference.
- `harness/examples/gym_agent.py` — warp recording prefers the tile stepped onto when two exits are adjacent, waits for a delayed Fire Red map change after a door step, and holds Fire Red landings until the post-door walk-out finishes.
- `tests/test_warp_memory.py` — adjacent Celadon Mansion stairs, delayed Fire Red door entry, and Fire Red door-exit walk-out.

### Fixed
- `env/collision_gen1.py`, `harness/examples/gym_agent.py` — Gen 1 collision now reads `TilePairCollisionsLand` from the loaded ROM (pret symbol, or bank-0 `0x0c7e` after a terminator and tileset-id check) and blocks steps between adjacent walkable tiles whose bottom-left 8x8 ids match a pair for the current tileset, in either order. Those directed edges join the same terrain-wall set `goto` and EXITS already share, so cave elevation seams are visible without bumping into them. Water pairs are unchanged.
- `tests/test_collision_gen1.py`, `tests/test_goto_collision.py`, `tests/test_exit_reachability.py` — synthetic pair tables cover both tile orders, tileset matching, bidirectional edges, ROM fallback lookup, and `goto`/`EXITS` treating a pair seam as unreachable.
- `harness/examples/gym_agent.py` — each EXITS entry now says `reachable` or `not reachable from here`, using one BFS over the same walls, learned edges, ledge hops, and warp-avoidance `goto` uses. Disconnected cave pockets no longer look like usable ladders. Exit order is unchanged.
- `tests/test_exit_reachability.py` — split-map warps, learned-wall seals, map-edge exits/connections, BFS/A* agreement, and the no-collision search box matching `goto`.
- `harness/examples/gym_agent.py` — `move`/`goto` no longer record learned walls when a text box, trainer-sight script, or joypad lock is ignoring movement. `press()` already skipped wall learning from `wFontLoaded`/`hWY`; `_record_wall` now uses that same check, plus pret `wJoyIgnore`, `wStatusFlags5` script bits, and `wStatusFlags7` `BIT_TRAINER_BATTLE` (set when a trainer spots the player, before `wIsInBattle`). A later successful step from tile T in direction D drops any learned wall `(T, D)`, so a stale false edge cannot seal a route forever.
- `tests/test_goto_collision.py` — failed `move` during dialogue or trainer engage records no wall; a successful step clears the matching learned wall; a normal blocked overworld step still records.
- `harness/examples/gym_agent.py` — `press` snapshots the current map before each button, so a warp followed by another step forgets or records walls on the map where that step happened.
- `tests/test_gym_agent.py` — Pokécenter exit then LEFT clears the Viridian City wall and leaves a same-coordinate wall on the Pokécenter map.
- `env/collision_gen1.py`, `env/runtime.py`, `harness/examples/gym_agent.py` — Gen 1 `goto` now plans over live tileset collision and directional ledge hops instead of treating unknown tiles as walkable. A blocked `move`/`press`/`goto` step records that edge, and an unreachable target returns `no_path` immediately instead of repathing until the step budget expires.
- `env/frame_sink_emulator.py`, `env/collision_gen1.py` — streamed sessions forward banked ROM reads, and collision decoding refuses switchable-bank tileset data when no banked read is available.
- `harness/examples/gym_agent.py`, `env/symbols.py` — blocked `press` learning uses sprite facing, and START-menu cursor moves no longer record overworld walls. A* uses a hop-aware heuristic so ledge routes stay shortest.
- `tests/test_goto_collision.py`, `tests/test_collision_gen1.py`, `tests/test_frame_sink.py` — synthetic maps cover a south ledge hop, a blocked climb, a sealed unreachable tile, learned NPC edges, menu presses, idle sprite facing, hop path cost, and banked reads through the frame sink.
- `env/gamestate.py` — Gen 1 session detection no longer treats `wUpdateSpritesEnabled` as proof the overworld has started. BattleTransition and AnimateHealingMachine write `$ff` while `wIsInBattle` is still 0, which blanked location, party, badges, and bag during trainer wipes and Pokecenter heals. A session is running when `BIT_GAME_TIMER_COUNTING` is set, `BIT_NO_PREVIOUS_MAP` is clear, and `wCurMapHeight` is non-zero; the timer bit still ends the session on title prepare and soft reset, the tileset bit keeps a save-loaded menu from looking in-game, and a zero map height keeps Oak's speech pre-game when New Game preserves a loaded save's timer bit. If `wCurMapTileset` is unlabeled, sprite and battle labels still keep that menu from looking in-game.
- `tests/test_gamestate.py` — synthetic WRAM for trainer battle transition, Pokecenter heal, title screen, soft reset, Oak speech, Oak speech after a loaded save, a save-loaded menu, and a save-loaded menu whose `.sym` omits `wCurMapTileset`.
- `harness/examples/gym_agent.py` — cross-turn history now records one live snapshot after the action. The brief previously paired the pre-warp map name with post-warp coordinates (`Viridian Pokecenter (23,26)`), and the action line dropped the tool result, so the next turn could not see that the map had changed. `press` now reports `entered_new_map` like `move`/`goto`.
- `tests/test_gym_agent.py` — recorded Pokécenter exit-mat warp: brief stays on Viridian City, `press(DOWN)` reports the map change, and history keeps the live map plus `map changed`.

### Added
- `harness/durable_memory.py`, `harness/examples/gym_agent.py` — Gym Agent notes, known walls, visited maps, milestones, and the current goal persist to a save-keyed JSON file across harness restarts. Default path is `<POKEMON_SAV_PATH>.memory.json`, or `states/shared/agent-memory.json` when no battery save is set; `POKEMON_AGENT_MEMORY_PATH` overrides it. Writes are atomic and happen on change (and at least every 30s while dirty). Load waits until WRAM identity is readable, then ignores the file when player name, trainer ID, ROM stem, or play time show it belongs to a different or later save. The file stores game memory only — no conversation history and no environment secrets.
- `env/gamestate.py` — Gen 1 `wEventFlags` story bits (starter, Oak's Parcel received/delivered, Pokédex, gym leaders) and `wNumBagItems`/`wBagItems` key items, using pret labels. pokeblue.sym: `wEventFlags` `d747`, `wNumBagItems` `d31d`, `wBagItems` `d31e`, `wPlayerID` `d359`. Observations add compact `STORY:` and `KEY ITEMS:` lines.
- `tests/test_durable_memory.py`, `tests/test_gamestate.py`, `tests/test_gym_agent.py` — memory round-trip across a simulated restart, mismatch guard, payload whitelist, and flag/bag decoding from recorded RAM bytes.
- `deploy/chonk.env.example` — commented `POKEMON_AGENT_MEMORY_PATH`.

### Fixed
- `harness/meta.py`, `harness/examples/gym_agent.py` — Gen 1 deliver-parcel now completes only when Oak-got-parcel (`wEventFlags` `0x38`) or the Pokédex is set. Entering Oak's lab no longer marks the milestone reached. The goal picker uses starter/parcel/Pokédex flags and badge bits, and durable memory that claims a contradicted milestone is unmarked with a warning. The deliver-parcel prompt tells the agent to go to Oak's Lab in Pallet Town and talk to Oak while holding the parcel.
- `tests/test_meta.py`, `tests/test_gym_agent.py` — recorded RAM with the parcel in the bag and `0x38` unset keeps the deliver-parcel goal even if memory says reached; `0x38` plus the Pokédex selects Route 2 / Viridian Forest.
- `harness/meta.py` — badge milestone catch-up and the goal picker use `wObtainedBadges` only. Brock's defeat event can be set during the TM reward dialogue before the Boulder bit is awarded, so treating gym flags as badges saved the Boulder checkpoint too early.
- `harness/examples/gym_agent.py`, `harness/durable_memory.py` — durable memory now keeps a committed snapshot keyed to the last Continue/in-game save play time, and writes newer live notes to `<memory>.live` so a restart after unsaved turns still restores the save-aligned file. Resume/load_state checkpoint sidecars stay authoritative and skip disk restore. A ROM whose stem does not match `POKEMON_SAV_PATH` writes `states/shared/agent-memory-<rom>.json` instead of replacing the battery-save memory. After a durable Continue restore, the agent writes run-local `resume-durable-memory` and sets it as the rollback target.
- `tests/test_durable_memory.py` — unsaved play-time restart, checkpoint sidecar authority, ROM/save stem mismatch, and Continue rollback checkpoint.
- `harness/examples/gym_agent.py` — Play rejoining a still-running overworld session keeps live notes instead of reloading the older cartridge snapshot. Switching ROMs clears the previous game's notes, walls, maps, milestones, and conversation before a missing memory file can commit them under the new game.
- `tests/test_durable_memory.py` — Play rejoin keeps live notes; ROM switch with no new memory file starts empty.
- `harness/examples/gym_agent.py` — Gen 1 `battle_move(slot)` now treats the FIGHT list cursor as 1-based (`wCurrentMenuItem` = `wPlayerMoveListIndex+1`; pokeblue.sym `cc26`/`cc2e`). The old 0-based target made slot 1 press UP and wrap onto Tail Whip. The tool waits until the move list is actually open, steps UP/DOWN to the requested slot, verifies the cursor, then reports the move read back from `wPlayerSelectedMove` (`ccdc`).
- `harness/examples/gym_agent.py` — `battle_move` waits for the live FIGHT list before checking the requested slot, so a Gen 1 battle intro (`wIsInBattle` set, `wBattleMon` still empty) still advances. A 0 PP move is rejected instead of reported as used. Automatic Struggle (`wPlayerSelectedMove` 165) is treated as a committed turn and FIGHT is not confirmed again.
- `harness/examples/gym_agent.py` — in-game START→SAVE waits until the overworld is idle (including `BIT_STANDING_ON_DOOR`) before pressing START, retries a missed START a bounded number of times, and keeps a failed Pokécenter/interval save pending for a later retry instead of dropping it. Failed lifecycle events now include the observed `top_menu_x`, `top_menu_y`, and `max_menu_item`. pret `DrawStartMenu` values are unchanged: top `(0x0B, 0x02)`, `wMaxMenuItem` 6 without the Pokédex and 7 with it. The save gate does not treat `wIgnoreInputCounter` as an input lock: pret wraps that byte during free roam, and `BIT_DISABLE_JOYPAD` is the actual joypad disable.
- `tests/test_gym_agent.py` — Pokécenter door-entry save with the Pokédex menu, ignored-START retry, pret RAM label detection, failure payload WRAM, later retry after a failed event save, and a Pokécenter save that still succeeds while `wIgnoreInputCounter` wraps after the door unlocks.
- `harness/meta.py` — pre-badge milestone selection uses the party and current map, so a Continue on Route 1 with a starter and no badges sets the goal to Viridian City instead of leaving the bedroom. Catch-up still writes one resume checkpoint rather than early milestone saves.

### Added
- `env/symbols.py` — expose `wPlayerMoveListIndex`, `wPlayerSelectedMove`, `wPlayerMoveNum`, `wNumMovesMinusOne`, and `wMoveMenuType` on `/api/state` so the Gym Agent can read the FIGHT cursor and the move that was actually used.
- `tests/test_battle_move.py` — RAM-driven Gen 1 FIGHT menu: remembered Tail Whip cursor, slot 1 must use Tackle, delayed menu open, battle intro before `wBattleMon` loads, 0 PP rejection, automatic Struggle, and the previous 0-based navigation selecting Tail Whip.
- `harness/examples/gym_agent.py`, `env/stream_privacy.py`, `env/stream_overlay.py` — overlay status includes the current goal label. The field is allowlisted and sanitized before it can reach the HUD.

## 2026-12-23

### Added
- `harness/meta.py` — after the Boulder Badge the journey continues through Cascade, Thunder, Rainbow, Soul, Marsh, Volcano, Earth, Elite Four, and Champion. Current post-Boulder milestone is selected from badge flags (and Champion/Hall of Fame state) so a Continue resume is correct. Goals stay one coarse hint plus `End goal: beat the Elite Four.`
- `harness/examples/gym_agent.py` — the run no longer ends when a badge is earned. `POKEMON_STOP_AFTER_BADGE=1` restores the old stop (and still flushes the post-badge in-game save). Unset/`0` keeps playing, including after Champion.
- `env/gamestate.py`, `env/gamestate_gen3.py` — expose `champion` from the Gen 1 Elite Four beat flag / Hall of Fame map and the Fire Red game-clear flag / Hall of Fame map.
- `tests/test_meta.py`, `tests/test_gym_agent.py` — milestone selection from badge flags, resume catch-up as a single resume checkpoint, continue-after-Boulder with Cascade as the next goal, opt-in stop, and a later Oak's Lab visit that does not reload the post-starter save.
- `deploy/chonk.env.example`, `docs/streaming.md`, `README.md` — document `POKEMON_STOP_AFTER_BADGE`.
- `ui/src/journey/JourneyPanel.tsx` — journey dots continue through Champion. The tracker scrolls horizontally when the track is wider than the panel.
- `agents.yaml` — gym agent description now says it plays toward the Elite Four.
- `env/stream_feeder.py` — stream-side hold-last feeder. Opens harness RGB/PCM FIFOs `O_RDWR`, repeats the last frame at a constant rate with silent audio when the writer disappears, and resumes when the harness returns.
- `env/stream_privacy.py` — allowlist and redact overlay/status text so paths, hosts, URLs, keys, and tracebacks cannot reach the HUD.
- `tests/test_stream_feeder.py` — feeder keeps emitting after the writer exits and resumes; audio still flows when the video pipe is full; local compose file output stays continuous across a producer restart at 60 fps; FIFO file recordings still end on producer EOF.
- `tests/test_stream_privacy.py` — sanitizer redacts paths/hosts/URLs/keys/tracebacks; error dumps become `chonk is thinking...`; overlay shows `chonk is rebooting` while the source is down.
- `tests/test_stream_rtmp.py` — ffmpeg stderr redacts a dummy stream key; native RTMP publish stays up across a producer restart.

### Changed
- `deploy/systemd/chonk-stream.service`, `deploy/systemd/chonk-harness.service` — stream is `Wants=`/`After=` the harness only. Restarting `chonk-harness` no longer stops the RTMP push. The stream unit owns `/run/chonk`.
- `deploy/chonk-stream-start.sh` — creates runtime FIFOs immediately, does not wait for the harness, and reads RTMP credentials without printing them.
- `deploy/systemd/chonk-stream.service` — `ProtectProc=invisible` and `ProcSubset=pid` so other users cannot read ffmpeg argv.
- `scripts/stream_compose.sh` — live RTMP FIFO inputs go through the feeder; ffmpeg reads feeder outputs instead of the harness pipes. File recordings keep EOF-driven capture unless `POKEMON_STREAM_HOLD_LAST=1`. RTMP uses 60 fps only when the feeder is producing frames.
- `env/stream_rtmp.py` — native ffmpeg RTMP/RTMPS publish (`-f flv`, `-rw_timeout`, `-tls_verify 1`). The joined URL is built in-process; stderr is redacted before logging.
- `env/frame_sink.py`, `env/stream_overlay.py`, `harness/examples/gym_agent.py` — sanitize status at write and parse; LLM failures write `chonk is thinking...`.
- `deploy/README.md`, `docs/streaming.md` — document the independent stream unit, one-time switchover (`daemon-reload` + one stream restart), and hold-last behavior.
- `env/stream_feeder.py` — video and audio writers run independently so a full pipe on one input cannot stall the other during ffmpeg probe/startup.

### Removed
- `env/rtmp_client.py` — hand-rolled RTMP publisher. ffmpeg pushes RTMP/RTMPS natively.

### Added
- `harness/examples/gym_agent.py` — deterministic Gen 1 START→SAVE between turns while a matching `POKEMON_SAV_PATH` is loaded. Interval `POKEMON_INGAME_SAVE_INTERVAL_SEC` defaults to 1800s (`0` disables). Also saves after a new badge or a map change into a Pokécenter. Safe-gate uses pret labels (`wIsInBattle`, `wJoyIgnore`, `wStatusFlags3/4/5/6/7`, `wWalkCounter`, `wFontLoaded`, `hWY`, warp/door bits). START menu SAVE is found from `wCurrentMenuItem` and `wMaxMenuItem` (6 without the Pokédex, 7 with it). YES is confirmed from the two-option cursor. SRAM fingerprint change verifies the write; failures back out with B. Observations tell the model saving is automatic.
- `env/symbols.py`, `env/runtime.py`, `env/emulator.py` — expose the save-gate RAM labels and a Gen 1 SRAM checksum/fingerprint on `/api/state` so the agent can verify a write without dumping cartridge RAM.
- `tests/test_gym_agent.py` — safe-gating, both START menu layouts, YES confirm, SRAM verification, B back-out, 1800s default interval, disable at 0, skip without a matching save, skip when cartridge SRAM is invalid, and a Boulder Badge save before journey completion.
- `deploy/chonk.env.example`, `docs/streaming.md`, `README.md` — document `POKEMON_INGAME_SAVE_INTERVAL_SEC`.
- `env/emulator.py` — on boot, load `POKEMON_SAV_WRITEBACK_PATH` (default `<sav>.live`) when it is a newer valid Gen 1 save (32 KiB, main checksum at `0x3523`); otherwise load `POKEMON_SAV_PATH`. Cartridge RAM is written back atomically (temp file, `fsync`, rename, mode `0600`) every `POKEMON_SAV_WRITEBACK_INTERVAL_SEC` seconds (default 60) and on emulator stop. Unchanged RAM is not rewritten. The source `.sav` is never written.
- `env/app.py` — FastAPI shutdown stops the active emulator session so a clean process exit persists SRAM.
- `env/runtime.py` — a wall-clock persist loop writes SRAM even while playback is paused, so an in-game save is not stuck in cartridge RAM until the next tick.
- `tests/test_battery_save.py` — writeback selection (valid/invalid/older), atomic write, unchanged-skip, interval persist, boot load of `.live`, app-shutdown persist, persist without ticks, paused runtime persist, and refusal to overwrite a valid `.live` with invalid restored SRAM.
- `harness/examples/gym_agent.py` — when `POKEMON_SAV_PATH` is set, a deterministic boot step Continues the Gen 1 save before the model's first turn: START through the title screen, A only while WRAM shows the restored save and the menu cursor is on CONTINUE, then A through the continue info screen until the overworld. DOWN is never pressed. The step is skipped if the session is already in the overworld. Observations include one line telling the model to choose CONTINUE, never NEW GAME.
- `tests/test_gym_agent.py` — continue-boot coverage for title→CONTINUE→overworld, skipping when already in-game or when no save is configured, refusing to confirm a NEW GAME menu, moving UP onto CONTINUE, holding the model off the menu, ignoring a mismatched ROM stem, and leaving an in-game party menu alone after Continue.
- `env/emulator.py` — optional `POKEMON_SAV_PATH` loads a 32 KiB Gen 1 battery save into cartridge RAM through PyBoy `ram_file` before boot when the save stem matches the ROM stem. The source file is read into a buffer and never opened for writing. In-game SRAM is written on stop to `POKEMON_SAV_WRITEBACK_PATH`, default `<sav>.live`. Writeback is checked before boot; if it later fails, the emulator still stops so Reset can start a new session.
- `tests/test_battery_save.py` — a known SRAM blob lands in cartridge RAM, the original `.sav` is unchanged, writeback goes to the live path, a boot savestate replaces cartridge RAM, startup skips `load_state` while `POKEMON_SAV_PATH` is set, a mismatched ROM stem leaves the save unused, and an unwritable writeback still stops the emulator.
- `deploy/chonk.env.example`, `deploy/README.md`, `deploy/chonk-harness-start.sh` — set `POKEMON_SAV_PATH` to the host `pokeblue.sav`. If the env file omits it and `~/chonk/roms/pokeblue.sav` exists, the start script uses that file.

### Fixed
- `harness/examples/gym_agent.py` — Oak's lab softlock skip ignores later lab visits once a badge, Champion, or a post-starter milestone is already reached, so a stationary conversation cannot reload the shared post-starter save.
- `harness/meta.py` — badge catch-up records inferred milestones without saving the live campaign under early milestone names, then writes one `resume-<milestone>` checkpoint.
- `harness/examples/gym_agent.py` — skip START→SAVE when cartridge SRAM is not a valid Gen 1 save, so a blank shared checkpoint cannot be written over a live battery file. Badge and Pokécenter saves also run after the turn and again before journey completion, so Boulder is written even when that fight ends the run.
- Battery saves named `.sav` never reached cartridge RAM. `PyBoyEmulator` constructed PyBoy without `ram_file`, and PyBoy 2.7 only auto-loads `<rom>.ram` (`pokeblue.gb.ram`), not `pokeblue.sav`. A later `/api/load-state` also replaces cartridge RAM, so a startup savestate could hide CONTINUE even after SRAM was present.

### Changed
- `harness/agent.py`, `deploy/chonk_gym_agent.py` — when `POKEMON_SAV_PATH` is set, Play does not load the startup savestate, because that restore would overwrite the battery save. Reset still starts a new emulator, which now uses writeback boot selection.
- `env/runtime.py` — `stop_run` clears the active session even if emulator stop raises, so a writeback error cannot leave Reset stuck on the old game.
- `README.md`, `docs/architecture.md`, `docs/streaming.md`, `deploy/README.md`, `deploy/chonk.env.example` — document writeback boot selection, periodic persist, and that Reset reloads the newer valid `.live` file rather than always the original `.sav`.
- `env/emulator.py` — skip writeback when cartridge RAM is not a valid Gen 1 save and the existing `.live` file is valid, so a savestate restore that wipes SRAM cannot destroy the last good battery save.
- `README.md`, `docs/architecture.md`, `docs/streaming.md` — document battery-save load, writeback, and savestate interaction.

### Added
- `deploy/` — systemd units `chonk-harness.service` and `chonk-stream.service`, start scripts, `install.sh`, and README so the harness and RTMP stream run as `dt-admin` on Debian 13, survive reboot, and load `MISTRAL_API_KEY` / `X_RTMP_URL` / `X_STREAM_KEY` from `LoadCredentialEncrypted`. Default `POKEMON_BUDGET_USD=500` lives in non-secret `~/chonk/chonk.env`. <!-- pragma: allowlist secret -->

### Fixed
- `scripts/stream_compose.sh` — open each live raw FIFO with `-probesize 32 -analyzeduration 0`. ffmpeg's default audio probe read ~5s of PCM before encoding, then the wall-clock sink stalled and the RTMP publisher froze after a couple of seconds.
- `deploy/chonk-harness-start.sh`, `deploy/chonk-stream-start.sh` — refuse to replace a non-FIFO path when creating the frame, audio, or HUD pipe, so a leftover capture file is left intact.
- `scripts/stream_compose.sh`, `scripts/stream_rtmp.sh`, `env/stream_rtmp.py` — publish the 720p compositor to RTMP using `X_RTMP_URL` and `X_STREAM_KEY`. Output is 60 fps H.264 veryfast, 4000 kbps, AAC 48 kHz, FLV, keyframe every 2 s. The key and joined URL are redacted; missing vars fail by name only. File-output mode is unchanged.
- `tests/test_stream_rtmp.py` — URL join, missing-env messages, print-args, `bash -x` redaction, a failed local push that must not leak the dummy key, publisher cancel before frames, and a stalled RTMP handshake that must time out.
- `tests/test_stream_overlay.py` — overlay writer reopens the HUD FIFO after the reader disconnects so an RTMP reconnect can attach again.

### Changed
- `docs/streaming.md` — RTMP publish usage, 60 fps / 4000 kbps rationale, reconnect and nonzero-exit behavior.
- `env/stream_overlay.py` — HUD FIFO writer reopens after the reader goes away instead of exiting, so a dropped RTMP publisher can resume without restarting the overlay process.

### Fixed
- `scripts/stream_compose.sh`, `env/stream_rtmp.py` — RTMP publisher shutdown reaps the ffmpeg child even when it is blocked on FIFO open; stalled ingest sockets time out after 8s; the reconnect loop counts those timeouts as failures (reset only after a 20s stay-up); `rtmps://` publish enables TLS peer verification.
- `env/gamestate.py` — boot and title leave `wCurMap` at 0, which the reader named Pallet Town. Location stays `title screen` until `wStatusFlags6` bit 0 (`BIT_GAME_TIMER_COUNTING`, pokeblue.sym `00:d732`) is set and a map is actually entered (`wUpdateSpritesEnabled` is 1, or `wIsInBattle` is set). Cartridge saves restore the timer bit on the main menu, so the timer bit alone is not enough. Pre-game party, badges, and battle are blanked.
- `harness/examples/gym_agent.py` — skip world-map discovery while `game_started` is false so a title-screen turn cannot rename Pallet Town to `title screen`.
- `env/frame_sink.py` — idle ticks drain queued game PCM instead of clearing it; audio packets wait under backpressure while video may shed held frames; FIFO writes are interruptible so `stop()` returns with a stuck reader; a lost reader drops the in-flight remainder and unread FIFO bytes so the next reader starts on a packet boundary; no-reader opens back off; unexpected open/write errors are logged and retried. FIFO capacity is raised above one RGB24 frame so a paused reader does not leave a partial frame in the pipe.
- `env/frame_sink.py` — video keeps every distinct frame in a backlog and sheds only held-frame repeats when the writer queue is full. Distinct gameplay frames are no longer dropped to make room. FIFO open skips `F_SETPIPE_SZ` when the platform lacks it. File-sink retries reopen with append so a failed write does not truncate the capture. Audio `submit` does not wait on a full queue when the FIFO has no reader, so video keeps its clock rate.
- `scripts/frame_sink_rom_proof.py` — live proof prints shed-held vs shed-distinct video counts, including the split while ffmpeg is reading.

### Added
- `tests/test_gamestate.py` — pre-game (`wStatusFlags6` bit 0 clear, `wCurMap` 0) reports `title screen` with empty party/badges; a save-loaded menu with the timer bit restored stays pre-game; in-game and in-battle keep the real map name, including Pallet Town when a session is running.
- `tests/test_gym_agent.py` — pre-game map 0 is not recorded, so a later Pallet Town visit keeps the real name.
- `tests/test_frame_sink_transport.py` — live-FIFO coverage for idle PCM drain, audio backpressure, reconnect alignment, stuck-reader `stop()`, no-reader CPU, and directory-open retry. Also covers held-only video shedding, distinct-frame delivery with a fast reader, FIFO open without `F_SETPIPE_SZ`, file-sink append retry, and video cadence with no audio reader.
- `scripts/frame_sink_rom_proof.py` — live dual-FIFO ROM proof with think pauses, ffmpeg restart, and transport metrics.
- `env/stream_overlay.py` — parse overlay status JSON, wrap/truncate HUD text, render a 1280×720 (or 1920×1080) RGBA overlay, and stream hold-last RGBA frames on a FIFO.
- `scripts/stream_compose.sh` — nearest-neighbor integer scale of the Game Boy frame, ffmpeg overlay of the HUD, AAC mux; local file output structured for a later RTMP swap.
- `scripts/stream_compose_rom_proof.py` — pokeblue compose proof that scripts the intro into the bedroom and writes HUD status from live RAM.
- `tests/test_stream_overlay.py` — status parsing/robustness, wrapping, overlay render, short A/V compose, video-only EOF, UTF-8 last-good, startup cancel, default/override FPS, and private HUD FIFO mode.

### Fixed
- `harness/llm.py` — parse Mistral 5 Flash list content (thinking + text chunks), keep thinking text on `LLMResponse.reasoning`, honor `Retry-After`, and back off across later turns after HTTP 429. Parse failures raise `LLMResponseParseError` instead of looking like a provider outage.
- `harness/examples/gym_agent.py` — Mistral requests send plain string system/history content and `reasoning_effort=low` for `mistral-5-flash`. OpenRouter `cache_control` and `extra_body.reasoning` are omitted on that path.
- `harness/llm.py` — `mistral-5-flash` spend uses published $0.21/$0.60 per million tokens ([Mistral 5 Flash pricing](https://docs.mistral.ai/models/mistral-5-flash)). Unknown model ids disable the USD budget instead of the old $1/$3 fallback. Unset `POKEMON_BUDGET_USD` on the Mistral preset defaults to $100 so a multi-day stream is not stopped by the old $2 ceiling.
- `harness/llm.py` — an explicit `POKEMON_BUDGET_USD` on an unpriced model now fails closed instead of silently running uncapped. The OpenAI SDK client sets `max_retries=0` so `LLMClient` owns 429/`Retry-After` handling. Rate-limit waits abort when the gym run is stopped.

### Changed
- `env/frame_sink.py` — `write_stream_status()` now uses a unique temp file, `fsync`, and `os.replace`.
- `env/frame_sink.py` — per-FIFO writer threads with whole-packet writes, nonblocking FIFO open, blocking completion without tearing, and independent A/V transport from one wall-clock thread.
- `harness/examples/gym_agent.py` — overlay `party_hp` entries include `level` when RAM provides it.
- `docs/streaming.md` — compositor usage, status schema, 720p default rationale; real-RAM proof notes; default compose FPS is `GB_CGB_FPS`.
- `scripts/stream_compose.sh` — default FPS comes from `env.frame_sink.GB_CGB_FPS`; overlay `shortest=1` so video-only encodes finish; HUD FIFO is `0600` inside a private `mkdtemp` dir; cancel reaps ffmpeg/HUD writer and removes the FIFO.
- `env/stream_overlay.py` — invalid UTF-8 keeps last-good HUD; overlay FIFO open is nonblocking so cancel during startup can exit.
- `scripts/stream_compose_rom_proof.py` — proof HUD is driven by live `pokeblue` RAM instead of a timed stub script.
- `harness/llm.py` — Mistral preset default model is `mistral-5-flash`.

### Added
- `harness/llm.py` — `mistral` provider preset (`MISTRAL_API_KEY`), `POKEMON_LLM_PROVIDER`, `POKEMON_LLM_MAX_TOKENS`, and `gym_agent_llm_turn_budget()` helpers.
- `env/frame_sink.py`, `env/frame_sink_emulator.py` — opt-in RGB24 frame sink (`POKEMON_FRAME_SINK`) and signed-8 stereo PCM (`POKEMON_AUDIO_SINK`) on one wall-clock thread (video hold-last-frame, audio silence while idle, bounded PCM drop-on-overflow).
- `scripts/stream_preview.sh`, `scripts/frame_sink_proof.py`, `scripts/frame_sink_rom_proof.py` — ffmpeg H.264 preview and H.264+AAC when audio sink is set; proofs (fake + real ROM).
- `docs/streaming.md` — ROM/sym checksum notes, Mistral and sink env vars.
- `tests/test_mistral_provider.py`, `tests/test_frame_sink.py`.

### Changed
- `harness/examples/gym_agent.py` — honors `POKEMON_LLM_PROVIDER`, applies `max_tokens` cap, writes `POKEMON_STREAM_STATUS_PATH` JSON for overlays.
- `env/paths.py` — `POKEMON_ROM_PATH`, `resolve_sym_path()` / `POKEMON_SYM_PATH`.
- `env/emulator.py` — `screen_rgb24()`, `sound_pcm_s8()` (PyBoy), and optional frame-sink wrap in `create_emulator()`.

### Fixed
- `harness/meta.py` — non-OpenRouter providers keep the starting model on meta escalation unless `POKEMON_ESCALATION_MODEL` is set; OpenRouter still defaults to `openai/gpt-5-mini`.
- `harness/examples/gym_agent.py` — LLM failures emit `llm_error` and skip the turn instead of crashing the agent loop; skipped turns do not advance meta rollback/escalation counters.
- `env/paths.py`, `env/app.py`, `ui/` — configured `POKEMON_ROM_PATH` appears in the ROM catalog (`@configured`), resolves server-side, and wins when play omits `rom`; duplicate basenames use `local:<name>`.
- `env/paths.py` — `POKEMON_SYM_PATH` applies only to the configured ROM; other games use per-ROM sym discovery; resume resolves ROM by stored selection/path/checksum; symlinked `roms/` entries work.
- `env/runtime.py` — run `meta.json` records ROM `selection` and `path` for resume.
- `docs/streaming.md` — headless gym play via `POST /api/harness/{id}/play` with an empty body.

### Added
- `tests/test_configured_rom.py`, `tests/test_meta.py` (Mistral escalation), `tests/test_sym_path.py` (sym scoping).

## 2026-06-15 (Fire Red leaderboard enablement)

### Added
- `scripts/setup.py` — Fire Red `post-starter` shared checkpoint generation for FRLG lab
  recovery.
- `harness/examples/gym_agent.py` — FRLG lab/post-starter automation, lab departure, and
  Pallet-to-Route-1 handling so Fire Red runs can clear the starter sequence.
- `env/gamestate_gen3.py` — Gen 3 battle-state observation, including battle type,
  enemy HP/level/species, player HP, moves, and stale/resolved battle filtering.
- `docs/bench/fire-red-post-analysis.md` — post-analysis for the Fire Red leaderboard.
- `bench-results-fire-red.json` / `bench-results-fire-red.md` — Fire Red leaderboard
  results from the valid run traces.

### Changed
- `README.md`, `docs/bench/README.md`, and `TODO.md` — refreshed project framing for a
  portfolio/CV audience: the next step is generic map/collision planning and provider
  robustness, not model-specific prompt overfitting.
- `docs/assets/demo-page.png` and `docs/assets/demo-page-2.png` — refreshed screenshots
  from the current Fire Red Watch/Runs UI.
- `harness/examples/gym_agent.py` — system prompt is now ROM-neutral instead of saying
  every run is Pokemon Red.
- `harness/examples/gym_agent.py` — battle tools now flush battle-end text, `run_away()`
  retries failed flee attempts, overworld movement refuses to run while in battle, and
  learned-wall recording ignores battle-menu input.
- `harness/meta.py` — Fire Red Route 1/Viridian prompts now prefer fleeing wild battles
  and give explicit Route 1 waypoints.
- `scripts/bench.py` — live benchmark rows now hard-stop backend env sessions between
  models, pin `POKEMON_ESCALATION_MODEL` to the measured row model, and treat disappeared
  or fast-error harness records as completed rows instead of hanging.
- `harness/llm.py` — OpenAI-compatible providers now use an explicit request timeout via
  `POKEMON_LLM_TIMEOUT_S` (default 60 seconds).
- `ui/pokemon-harness-smoke.spec.js`, `ui/src/App.tsx`, and
  `ui/src/checkpoints/ReplayBar.tsx` — aligned the smoke test and lint-sensitive state
  updates with the current tabbed UI.

### Fixed
- Fire Red starter/lab runs no longer stall in Oak's lab before the leaderboard can test
  Route 1 navigation.
- Wild battles no longer poison Route 1 A* wall memory with fake blocked moves.
- Live benchmark runs no longer silently resume a stale backend env session from a prior
  row.

### Verified
- Focused suites: `uv run pytest tests/test_bench.py tests/test_llm_client.py
  tests/test_gym_agent.py tests/test_gamestate_gen3.py tests/test_meta.py` (53 passed).
- Fire Red leaderboard: `gpt-5-nano` and `gemini-2.5-flash-lite` reached 4/12 milestones
  (Route 1); `qwen/qwen3.5-flash-02-23` and `gpt-5-mini` were blocked by OpenRouter 401
  before gameplay.

## 2026-06-14 (failure-mode forensics + harness bug fixes)

Deep trace analysis to separate **harness/agent bugs** from **model-capability** limits.
Findings (with evidence) and fixes:

### Diagnosis — why agents stalled (not the model's fault)
- **Oak's Lab seal (Gen-1, the real wall).** nano got the starter, then spent 91 turns
  pinned on one tile, 95/112 moves blocked. Frame was rendered fine (brightness 255),
  position/exits in the observation were correct, and the LLM's reasoning was sound — so
  it was **not** a screenshot, data, or model-understanding failure. Flood-fill proved the
  exit was **physically unreachable** (39 reachable tiles, y≤6) whereas the clean
  `post-starter` state reaches the exit (79 tiles, y=11). Root cause: the starter pickup
  **corrupted the rival-battle cutscene**, sealing the player in the lab. The cutscene
  locks the player with `wJoyIgnore` (which clears mid-sequence), leaving a frozen state
  no lock flag reports — so the agent move-spammed and broke the script.
- **Fire Red warp offset.** The mined `map.json` warp tiles are ~1 tile off from the live
  SaveBlock1 coordinates (the agent stood next to the staircase, not on it) — confirmed by
  stepping one tile over and warping.
- **Greedy `goto`.** The pather stepped toward the target and gave up the moment its first
  choices were walls — it couldn't route around furniture, which is how it got pinned.

### Fixed
- `harness/examples/gym_agent.py` — **A\* navigation**: `goto` now plans with A\* over the
  learned wall map and re-plans when a step reveals a new wall, instead of greedy-give-up
  (`astar()` is a pure, unit-tested helper).
- **Exit-nudge**: on reaching a target exit without a map change, `goto` steps onto the
  neighbouring tiles to trigger the warp — fixing the Fire Red ~1-tile warp offset and
  flaky doors generally.
- **`take_starter` rewritten to A-only**: it previously pressed UP/DOWN to "pin YES" and
  "decline a nickname", but RED's starter has no nickname prompt and those presses fought
  the rival cutscene and corrupted it. Now it just advances with A until the party gains
  the mon, leaving the cutscene to autoplay.
- **Oak's-lab softlock recovery**: if the player is frozen on one tile in the Gen-1 lab
  (map 40) with a starter for ~6 turns, the agent jumps to the shared `post-starter`
  checkpoint (the documented skip past this known-hard scripted section).
- **A\* must not path *through* warp tiles** (added `avoid` set): a first live run regressed
  with the agent bouncing between floors because A\*, heading to an unreachable target,
  stepped onto the stairs warp. It now routes around warp tiles and only ends on one when
  it's the destination.
- Tests: `tests/test_gym_agent.py` — A\* (straight / around-a-wall / boxed-in /
  warp-avoidance) and the A-only `take_starter` choreography.

### Verified (live)
Before these fixes, every model capped at "Get a starter" / "Step outside" (sealed in the
lab). After: a live `gpt-5-nano` run reached **4/12 milestones including "Reach Route 1"**
in 90 turns ($0.027), with the lab softlock-skip firing — the first time any run got past
Oak's lab. Remaining distance (Route 1 → Viridian → Pewter) is now bounded by model
navigation quality rather than the harness wall.

### Known remaining (not Gen-1 harness bugs)
- Fire Red still needs its own `post-starter` checkpoint + lab softlock handling (the skip
  is Gen-1/map-40 only), so FRLG runs still stall at the lab.
- A\* plans over *learned* walls (optimistic); reading true RAM collision would be better.

## 2026-06-13 (Fire Red default + FRLG journey + replay sync)

### Added
- **FRLG navigation aids**: `scripts/generate_firered_names.py` now mines warp tiles and
  outdoor connections from `pret/pokefirered` `data/maps/*/map.json` into
  `env/pokefirered_names.py` (`FIRERED_MAP_WARPS`, `FIRERED_MAP_CONNECTIONS`), and
  `env/gamestate_gen3.py` surfaces them as `exits`/`connections` — the same EXITS hint that
  makes Gen-1 navigation fast (e.g. the FRLG bedroom staircase at (10,2)). `scripts/bench.py`
  gained `--rom` so a leaderboard can pin a game without relying on the backend default.
- **Fire Red milestone journey** (`harness/meta.py` `FRLG_MILESTONES`): same keys/labels as
  the Gen-1 list (so the UI journey tracker is unchanged) but with FRLG map-id checks and
  generation-appropriate prompts. `MetaHarness` now holds an instance `milestones` list;
  the Gym Agent swaps to `FRLG_MILESTONES` at run start when the loaded ROM is `.gba`.

### Changed
- **Fire Red is now the default game**: `default_rom_path()` prefers `pokefirered.gba`
  (falls back to the Gen-1 ROMs), so the UI ROM picker and a fresh run default to Fire Red.

### Fixed
- **Replay conversation didn't follow the scrubber**: it stayed pinned at turn 1 while you
  scrubbed. The Conversation now scrolls the turn at the scrubbed frame into view, so it
  tracks the playhead.

## 2026-06-13 (first leaderboard + bench robustness)

### Added
- **First model leaderboard** in `docs/bench/` — 5 models from the bedroom state, 150-turn
  cap, stall-abort 100, scored on milestones reached / furthest / turns / cost. Results in
  `results.json`/`results.md`, write-up + findings + replay instructions in `README.md`,
  and a self-contained HTML trace per run (`<model>.html`). Headline: the three cheapest
  models (`gpt-5-nano`, `qwen3.5-flash`, `gemini-2.5-flash-lite`) reached the starter;
  `gpt-5-mini` and `claude-haiku-4.5` stalled a step earlier; Route 1 was the wall for all.
  (n=1 per model — a smoke test, not a definitive ranking.)

### Changed
- `scripts/bench.py` — registration wait raised 30s → 60s; a slow cold-start agent was
  occasionally recorded as "never registered" (it happened once to gemini, which scored a
  spurious 0 until re-run).

## 2026-06-13 (conversation transcript + bigger screen)

### Added
- **Conversation transcript** (`ui/src/watch/Conversation.tsx`) — a first-class chat view
  of the agent↔model exchange per turn: what the agent **sent** the model (the exact
  screenshot the model saw, labelled, plus the observation text) and what the model
  **replied** (its reasoning and tool calls, with a short result blurb and a "text" tag
  when a call was recovered from text). Collapsible system prompt at the top.
- It's now the primary right-hand pane in **Watch**, and a third pane in **Runs** synced
  to the scrubbed replay frame (shows what the agent saw/decided at that point).

### Changed
- The game screen is much larger in both Watch and Runs (was a small fixed box). Watch is
  now a two-pane layout (screen + game context | conversation); Runs is a three-pane
  replay workspace (picker/checkpoints | large screen + scrubber | conversation).

## 2026-06-13 (model-compat: recover text-emitted tool calls)

### Fixed
- **Agent wasted every turn on models that emit tool calls as text.** Some OpenRouter
  models (observed: `qwen/qwen3.5-flash-02-23`) ignore the structured tool-call protocol
  and write the call into the message content (`move("direction":"DOWN","steps":1)`,
  `press(["A"])`, `goto(7,4)`). The Gym Agent saw no `tool_calls` and emitted "(no action)"
  turn after turn until the no-progress rollback fired — effectively stuck. Added
  `parse_text_tool_call()` to recover the call from the content (last recognizable call
  wins; args normalized per tool) and execute it. Verified live: qwen went from 0 progress
  to reaching milestones, with 0 "(no action)" turns and calls recovered from text.
  Tests in `tests/test_gym_agent.py`.

## 2026-06-13 (UI polish + black-frame fix)

### Fixed
- **Black observation/spectator frames**: the agent pauses the emulator at turn start,
  so if the previous action ended mid-transition (a map-change fade), both the model's
  observation screenshot and the live spectator screen caught a black frame. `GymAgent`
  now lets the overworld settle (a short wait, skipped in battle) before screenshotting.
  Measured black-frame rate dropped from ~11% to ~4% on a fresh run. (The screenshot
  pipeline itself was correct — verified loading a save state renders fine; the remaining
  black frames are genuine boot/fade moments.)
- **Inspect filter row**: the toolbar's filter chips now claim their own row so the event
  count and Reload button stay cleanly right-aligned when filters wrap.

## 2026-06-13 (UI rewrite — tabbed workspace + spectator view)

### Added
- **Tabbed workspace UI** (`ui/src/App.tsx` render rewrite, data/WebSocket logic kept):
  a persistent control rail (brand, connection, agent rows, ROM, Start/Stop/Reset) plus
  three tabs:
  - **Watch** (`ui/src/watch/WatchView.tsx`, `watch/thought.ts`) — a clean spectator view
    in the spirit of "Claude Plays Pokemon": large game screen, a live **agent narration**
    stream that surfaces the model's reasoning + the action it took per turn (with
    milestone/rollback/steer banners and a "what it saw" toggle), current objective,
    journey dots, party, key stats, and an inline steer box. No raw JSON.
  - **Inspect** — the full turn-by-turn trace (filters, LLM calls, frame thumbnails, raw
    payloads) for deep observability.
  - **Runs** — frame-scrubber replay, run picker, and checkpoints (rewind/branch).
- New design-system layer in `ui/src/styles.css` (CSS variables, refined dark theme,
  rounded surfaces, pill tabs).

### Fixed
- **Stale "running" turn indicator**: a turn with no `turn_finished` (agent killed/stopped
  mid-turn, or any past run) showed a perpetual green "running" pulse. `TurnCard` now only
  renders "running" for the genuinely-live last turn of a currently-running agent;
  otherwise it shows "interrupted". `TraceList` passes `isLastTurn`/`liveRunning`, and the
  live-running flag is false whenever a past run is being viewed.
- **`world_update` off-by-one**: `GymAgent._update_world` recorded `discovered_turn` from
  `meta.state.turns` (not yet incremented for the current turn); now uses the 1-based
  `_turn_counter`.

## 2026-06-13

### Added
- **Benchmark/eval runner** (`scripts/bench.py`): scores a run against the meta-harness
  milestones (milestones reached, furthest label, turns, cumulative cost) and renders a
  markdown leaderboard ranked by milestones-then-cost. `score <run_dirs…>` works on any
  past run with no backend; `run --models a,b,c` spawns capped Gym Agent subprocesses for
  a live head-to-head and writes `bench-results.json`/`.md`. Tests: `tests/test_bench.py`.
- **Shareable static trace export** (`scripts/generate_trace_html.py`): now renders
  `milestone`/`rollback`/`steering` events as inline banners, opens those turns by default,
  flags them in the turn header, and adds Milestones / Furthest / Rollbacks to the summary
  strip — turning a run into a self-contained HTML artifact you can link in a writeup.
- **Human-in-the-loop steering.** `POST /api/harness/{id}/steer` (`HarnessSteerRequest`,
  newlines collapsed) enqueues a `steer:<message>` control command; `PokemonAgent` buffers
  it on the control thread and exposes `take_steering()`. The Gym Agent folds pending
  guidance into the next turn's observation as a prominent `HUMAN STEER` line (above the
  GOAL), persists it to notes, and emits a `steering` trace event. UI: a steer input in the
  control band (`api.steerHarness`, enabled while the selected agent is running) plus trace
  summaries/category for `steering`. Tests: base-class drain, API enqueue + 404, observation
  injection.
- **`take_starter` macro** (`harness/examples/gym_agent.py`): deterministic Oak's-lab
  pickup that pins the cursor on YES and stops pressing A the instant `wPartyCount`
  increments (so it can't overshoot into the naming screen / leave a phantom level-0 slot),
  then declines the nickname via the live menu cursor. Registered as a tool; the
  `get-starter` milestone prompt now points at it. Test simulates the lab dialogue.
- **Structured world memory** (`GymAgent._world`): every map the agent sets foot on, with
  name, first-seen turn, visit count, and observed connections. Surfaced as a `VISITED MAPS`
  observation line, emitted as a `world_update` trace event on first discovery, and
  round-tripped through checkpoints via `serialize_history`/`restore_history`. UI gets a
  `world_update` trace summary. Tests: round-trip + emit-once-per-map.
- Headless run caps for benchmarking: `GymAgent` honors `POKEMON_MAX_TURNS` and stops when
  the journey is complete.

### Changed
- `README.md` — rewrote for a first-time reader/portfolio audience: leads with a one-line
  hook and a "Why it's interesting" section that foregrounds the harness-engineering depth
  (meta-harness supervision, RAM-mined observations, game-state/LLM-context split,
  deterministic macros, checkpoint+rollback of agent state, dual-emulator API). Folded the
  setup steps into a single Quick start block and trimmed the feature list to summaries.

## 2026-06-12 (Gym Agent + meta-harness: mission "Boulder Badge")

### Added
- `harness/examples/gym_agent.py` — **Gym Agent**, a harness built to make real progress:
  rich RAM-derived text observations (location, party with moves/PP, both sides' battle HP),
  deterministic `battle_move(slot)`/`run_away()` macros driven by live menu-cursor reads,
  a learned per-map wall memory from failed moves, a persistent `note()` scratchpad, and
  tool-calling with one action round per turn. Defaults to `openai/gpt-5-nano` with
  low reasoning effort (fast + cheap); override via `POKEMON_AGENT_MODEL`.
- `harness/meta.py` — **meta-harness** supervisor: a 12-milestone journey
  (bedroom → ... → Boulder Badge) checked against RAM each turn, with per-milestone goal
  prompts (curriculum), auto-checkpoint on every milestone, blackout (party-wipe) and
  no-progress rollback to the last milestone checkpoint (bounded), model escalation when
  stuck, and a hard budget. Emits `milestone`/`rollback` trace events.
- **Static map knowledge mined from the disassembly**: `MAP_WARPS` (every door/stair/mat
  tile and destination) and `MAP_CONNECTIONS` (outdoor edges) generated from
  pret/pokered map headers/objects into `env/pokered_names.py`; surfaced as
  `exits`/`connections` in `/api/state` status and fed to the agent — cut
  leave-the-bedroom from 11 turns to 4.
- `env/gamestate.py` — party moves with names + PP (`MOVE_NAMES` table) and full battle
  block: enemy HP/max HP plus your active battle mon with moves/PP.
- UI: dark "mission control" theme (full re-palette) and a `JourneyPanel` milestone
  tracker (per-milestone dots with turn/cost tooltips, current-objective caption, spend).
  `milestone`/`rollback`/`budget_exceeded`/`observation` events get trace summaries.
- `harness/llm.py` — cost table refreshed against the OpenRouter models API (2026-06-12);
  `qwen3.6-flash` had tripled in price; default workhorse is now `gpt-5-nano`
  ($0.05/$0.40 per M) with `gpt-5-mini` as the escalation model.
- Tests: `tests/test_meta.py` (milestone ordering, blackout rollback precedence over
  milestone scanning, bounded rollbacks, escalation, budget, serialize round-trip).

### Fixed (during live runs)
- `env/symbols.py` + Gym Agent — detect Pokemon Red's scripted-movement lock via
  `wStatusFlags5` bit 6, not just `wJoyIgnore`. The Oak-walks-you-to-the-lab cutscene
  only sets the former, so the agent had been fighting a frozen player and saving
  corrupted mid-cutscene auto-resume checkpoints. With the fix the agent clears the
  lab and obtains its starter autonomously (turn 19, ~$0.005 with gpt-5-nano).
- Gym Agent — `goto(x,y)` greedy pathing tool; `move()` re-issues a press after a
  no-op (Gen 1 often spends the first press just turning to face a direction); learned
  walls are dropped when a tile reports all four sides blocked (an input-lock artifact,
  not real geometry).
- `harness/meta.py` — `get-starter` milestone gated on a real (level >= 1) Pokemon, not
  the raw `wPartyCount` byte which flickers to 1 mid-acquisition; and in-battle fainting
  is no longer treated as a blackout (Gen 1 only blacks out in the overworld), so losing
  the rival fight recovers to "have starter" instead of rolling back past the lab.

### Observed live (gpt-5-nano, ~$0.05/M in)
Across runs the agent autonomously leaves the bedroom (turn 1-4), exits to Pallet Town
(turn 3-8), and obtains its starter from Oak's lab (turn ~19, ~$0.005). The meta-harness
fires milestone checkpoints, recovers from navigation loops via rollback, and the battle
macro beats the rival's Bulbasaur. Reaching Brock unattended in a single run is not
reliable at this model tier — the harness is built for steady, observable, recoverable
progress and easy model swaps (`POKEMON_AGENT_MODEL`) rather than a guaranteed clear.

## 2026-06-12 (Pokemon Fire Red, agent launcher, game status panel, replay)

### Added
- **Pokemon Fire Red (GBA) support.** `scripts/setup_firered.sh` builds the ROM from pret/pokefirered with agbcc (byte-matches retail via `make compare`), extracts RAM symbols from the ELF into `roms/pokefirered.sym`, and builds the mGBA 0.10.5 Python bindings from source into `third_party/mgba/build/python/`. `env/emulator.py` gains `MGBAEmulator` and a `create_emulator` factory that dispatches by ROM suffix (`.gba` → mGBA, else PyBoy). `scripts/patches/mgba-ereader-ffmpeg-guard.patch` guards mGBA's e-Reader scan API behind `USE_FFMPEG` so the cffi bindings link without FFmpeg.
- `env/gamestate.py` — rich Gen 1 status reader (player name, money, badges, pokedex counts, play time, party with species/nickname/level/HP/status, in-battle enemy info), surfaced as `status` in `/api/state`. Names come from `env/pokered_names.py`, generated from the pret/pokered constants by `scripts/generate_pokered_names.py`.
- `env/gamestate_gen3.py` — Fire Red status reader: dereferences `gSaveBlock1Ptr`/`gSaveBlock2Ptr`, decrypts the money field and the party Growth substructure (species), decodes Gen 3 text, reads badges from the flags array. Map names from `env/pokefirered_names.py` (`scripts/generate_firered_names.py`).
- **Agent launcher.** `env/agent_manager.py` + `GET /api/agents`, `POST /api/agents/{name}/launch|terminate` spawn/stop agent processes defined in `agents.yaml` from the UI. Launched agents carry `POKEMON_AGENT_KEY` so registrations map back to definitions, and honor a `POKEMON_AGENT_MODEL` override. `scripts/dev.sh` no longer pre-spawns agents.
- **ROM selection.** `GET /api/roms` lists `roms/`; the UI's Play request can pin a ROM per run (`pending_rom` on the harness record, consumed by `/api/run/start`). Shared start states are ROM-scoped: `load_state("bedroom")` resolves `states/shared/bedroom-<romstem>.state` first. Created `bedroom-pokeblue` and `bedroom-pokefirered` shared states (`scripts/setup.py --create-bedroom-state --rom <file>` for GB ROMs).
- **UI redesign** (`ui/src/`): `AgentPanel` (agent rows with live status dots, Launch/shutdown, ROM picker, Start/Resume/Stop/Reset), `StatusPanel` (location, money, pokedex, play time, badge dots, party cards with HP bars and status chips, battle banner), `ReplayBar` (frame timeline with play/step/scrub replay of captured frames, rewind-to-checkpoint), checkpoint thumbnails, past-run screen preview (shows the viewed run's last frame instead of a blank screen).
- Tests: `tests/test_gamestate.py`, `tests/test_gamestate_gen3.py` (including substructure decryption against offsets verified in the pret source); new Playwright smoke tests for the agent panel and metric strip.

### Fixed
- `env/runtime.py` — `resume_from_checkpoint` resolved the source run's ROM with a bare `Path(filename)` that never exists, silently falling back to the default ROM; now resolves against `roms/`.
- `ui/src/App.tsx` — live `playback_frame` events no longer pollute the replay timeline with frames that have no saved thumbnail.
- `harness/agent.py` — `serve()` converts SIGTERM into a clean exit so launcher-stopped agents unregister instead of leaving stale registry records.
- `env/emulator.py` — `rom_title` reads the GBA header (0xA0) for `.gba` files instead of the Game Boy header.
- AGENTS.md teardown now includes `pkill -9` for uvicorn: graceful shutdown can hang forever on open WebSockets, and the half-dead process keeps overwriting `runs/registry.json` with stale records.

### Changed
- `pyproject.toml` — added `pyyaml`, `cffi`, `cached-property` (runtime deps of the agent manager and mGBA bindings).
- `env/symbols.py` — `parse_sym_file` also accepts GBA-style `XXXXXXXX label` lines (from `arm-none-eabi-nm`).

## 2026-05-22 (Tool Agent bedroom loop fixes)

### Fixed
- `harness/examples/tool_agent.py` — plain-text LLM responses such as `move LEFT` no longer silently become successful no-op turns. The agent now injects a current-turn user reminder that plain text is ignored and retries for an actual tool call without writing that reminder or failed text into the cached cross-turn history.
- `harness/examples/tool_agent.py` — `move()` tool results now include `before`, `after`, and boolean `moved` fields after a short settle wait, reducing false "blocked" feedback from reading state too soon after a direction press.
- `harness/examples/tool_agent.py` — agent turns temporarily pause emulator playback and restore the previous speed afterward, so LLM thinking and tool execution do not race the background playback loop.

### Added
- `harness/examples/tool_agent.py` — lightweight stuck-loop detection for repeated no-action turns, unchanged positions, and repeated failed directions; reminders are added only to the fresh user message for that turn.
- `tests/test_tool_agent.py` — regression tests for settled move results, current-turn-only tool-call reminders, speed pause/restore, and repeated failed-direction reminders.

## 2026-05-21 (run_stopped UI race)

### Fixed
- `ui/src/App.tsx` — WebSocket `run_stopped` handler now returns early after clearing state. Previously it fell through to the "new-run-detected" block, which re-anchored `eventRunIdRef.current` to the just-stopped run id. Combined with the race below, this left the View Run picker showing "Active – <stopped-id>" for several seconds after Stop until the next reload.
- `ui/src/App.tsx` — `refreshState` now captures `eventRunIdRef.current` at fetch-start and drops the result if `run_stopped` cleared it during the await. Without this guard, a late-resolving `getState()` from the `state_saved` event (emitted just before `run_stopped` while writing `_auto_resume`) repopulated state with the just-stopped run's data, because the backend leaves `self.session` set until after `emit_env("run_stopped")` returns.

## 2026-05-21 (Start/Resume label fix)

### Fixed
- `ui/src/App.tsx` — Dropping an agent in the dropdown no longer flips the primary action to "Resume agent". The label is now driven solely by the View Run picker: dropdown selection → "Start agent" (fresh run from `bedroom`); past run picked in View Run → "Resume agent" (branches from that run's checkpoint). The previous `resumableRun` auto-detection (any past stopped run with `_auto_resume` matching the selected agent's name) was silently hijacking new-run intent when an old snapshot for the same agent name still existed.

### Changed
- `ui/src/App.tsx` — `handleHarnessResume` now requires `viewedRunId`; the resume-after-Stop shortcut goes through the View Run picker instead. Stop still writes `_auto_resume` so the run remains resumable from the picker.

## 2026-05-21 (verification-feedback fixes)

### Fixed
- `ui/src/App.tsx` — On page reload, auto-select the harness whose `name` matches the active run's recorded agent (one-shot, via `autoSelectAttemptedRef`). Resolves the issue where Stop was disabled after reload because the dropdown defaulted to the first agent instead of the running one. Per AGENTS.md, Stop only targets the dropdown selection.
- `ui/src/App.tsx` — WebSocket handler treats `run_stopped` as an explicit teardown: clears local state, image version, and event run id directly. Eliminates the post-Stop `GET /api/state` and `GET /api/screenshot.png` 404s that previously appeared in the browser console after the env session closed.

### Changed
- `verify.md` — Updated wording: button labels no longer require literal `▶`/`↺` glyphs (UI uses lucide-react SVG icons); the post-resume run picker label is correctly `View run: Active – <id>`. Added a triage section labelling each item from the manual-verification feedback as FIXED / DOCS-UPDATED / WONT-FIX.

## 2026-05-21 (verification notes)

### Added
- `verify.md` — recorded local UI verification results for the resume/start/stop/reset checklist, including passing flows, incomplete checks, and follow-up issues found during browser testing.

## 2026-05-21 (resume-from-run polish)

### Added
- `env/runtime.py` — `list_runs()` now emits `has_auto_resume` (specifically tracks the Stop snapshot, not any save state). Drives the UI's Start↔Resume label so stray user-saved checkpoints don't change the primary action.
- `harness/agent.py` — Tracks `_active_turn_id` so the control thread can synthesize a `turn_finished` event if Stop fires while the run thread is mid-turn (UI no longer leaves the turn stuck on "running").
- `harness/client.py` — `delete_run_state()` (best-effort) and `list_runs()` helpers used by Reset.

### Changed
- `harness/agent.py` — Stop join timeout raised from 10 s to 30 s so a typical mid-flight LLM call has time to finish, the `turn()` block runs its `finally`, and `turn_finished` reaches the env while the session is still alive.
- `harness/agent.py` — `_run_wrapped()` suppresses error emission when `_stop_event` is already set; the resulting 404 from a press after `stop_run()` is an expected shutdown signal, not a user-visible error.
- `harness/agent.py` — Reset now wipes `_auto_resume` for every past run belonging to this agent's name (not just the current run id), so the UI primary action flips back to "Start agent".
- `ui/src/App.tsx` — Primary action button now reads "Start agent" (no resumable state) or "Resume agent" (selected agent has a stopped run with `has_auto_resume`); resume defaults to the auto-snapshot of that most-recent run. Stop and Reset re-fetch run history so the label updates immediately.
- `ui/src/trace/TurnCard.tsx` — Thumbnail uses the turn's start frame (not finish frame) so the image stays stable instead of switching when the turn transitions from running→ok.

## 2026-05-21 (resume from a previous run)

### Added
- `env/app.py` — `POST /api/harness/{id}/resume_run` endpoint that branches a fresh run from a saved checkpoint of a past run; validates that the selected harness's agent name matches the source run's recorded agent.
- `env/runtime.py` — `RuntimeManager.resume_from_checkpoint()` opens a new session under a fresh `run_id`, loads the source run's `.state` directly, and writes `parent_run_id` + `parent_checkpoint` into the new meta.
- `env/runtime.py` — `list_runs()` now emits `has_checkpoints`, `parent_run_id`, and `parent_checkpoint` for each entry.
- `env/models.py` — `HarnessResumeRequest` Pydantic model.
- `harness/agent.py` — Control-loop handler for the new `resume_run:<new>:<source>:<checkpoint>` command; restores agent history from the source's `.agent.json` sidecar before spawning the run thread.
- `ui/src/api.ts` — `resumeHarness()` client + `has_checkpoints`/`parent_run_id`/`parent_checkpoint` fields on `RunSummary`.
- `ui/src/App.tsx` — When viewing a past run, the Play button re-labels to **Resume agent** and disables with a tooltip until the dropdown selects the matching agent; clicking it branches a new run from `_auto_resume` (or the newest checkpoint if no auto-snapshot exists).
- `ui/src/run-picker/RunPicker.tsx` + `styles.css` — `↺` badge on past runs that have saved checkpoints.

### Changed
- `harness/agent.py` — Stop command now writes an `_auto_resume` snapshot (emulator + agent history) and calls `stop_run()` (was `pause_run()`). This terminates the env session so switching harnesses no longer lets the new agent silently inherit the previous session's state.
- `ui/src/App.tsx` — `handleSelectRun` now refreshes checkpoints and frames when a past run is selected, so the Checkpoints sidebar reflects the viewed run instead of staying empty.

## 2026-05-19 (abstract frames from agent API)

### Changed
- `harness/agent.py` — `PokemonAgent.press(button)` no longer takes a `frames` parameter. Direction buttons automatically hold for 16 frames (full tile animation); action buttons hold for 8. Screenshots taken immediately after a move now always show the character settled on the new tile.
- `harness/agent.py` — Removed `PokemonAgent.wait()`. It was frame-based and not needed in agent code.
- `harness/client.py` — Module-level `press(button, frames=None)` auto-selects frame duration when called without `frames`; explicit frames still accepted for `scripts/setup.py` and sequence builders.
- `harness/__init__.py` — `wait` removed from public exports; still importable from `harness.client` for low-level use.
- `harness/examples/tool_agent.py` — `get_state` tool response no longer includes the `frame` counter.
- `README.md`, `AGENTS.md` — Updated agent API reference to reflect removed `frames`/`wait` surface.

## 2026-05-19 (fix Stop/Play lifecycle)

### Added
- `env/runtime.py` — `pause_run()` pauses the emulator playback loop without destroying the session; `resume_run()` restarts it. Keeps run ID and game state intact across Stop/Play cycles.
- `env/app.py` — `POST /api/run/pause` and `POST /api/run/resume` endpoints.
- `harness/client.py` — `pause_run()` and `resume_run()` client methods.

### Fixed
- `harness/agent.py` — Stop command now calls `pause_run()` instead of `stop_run()`. The emulator session stays alive so the next Play resumes the same run (same run_id, continuing trace) instead of creating a new one.
- `env/runtime.py` — `harness_event()` no longer returns 404 when there's no active session; lifecycle events emitted after stop are silently accepted.
- `ui/src/App.tsx` — Clicking "Play agent" now switches the trace view to the live run, so the user is never left watching a past run while the agent is active.

## 2026-05-19 (fix stale Running status)

### Fixed
- `env/runtime.py` — `RuntimeManager.__init__` now calls `_heal_stale_runs()` on startup, marking any runs left as `"running"` from a previous server process as `"stopped"`. Prevents ghost "Running" entries after a crash or kill.
- `harness/agent.py` — `_control_loop` "stop" command now calls `self._client.stop_run()` after the run thread finishes, so `meta.json` is written with `status: "stopped"` and `ended_at`. Previously only "reset" did this.
- `env/harness_registry.py` — `register()` now reuses an existing `idle` or `disconnected` entry with the same name instead of always creating a new one. Prevents duplicate agent entries accumulating in the UI dropdown when the harness restarts.

## 2026-05-19 (docs gardening)

### Changed
- `TODO.md` — restored it to an open-work list and moved the remaining future-work notes into it.
- `AGENTS.md` — updated stale setup, reset/run lifecycle, and model-string notes.
- `README.md` — documented agent `model` metadata and checkpoint sidecar hooks for agent history.
- `docs/architecture.md` — refreshed runtime artifact notes and the current API endpoint list.

### Removed
- `IDEA.md` — removed the duplicate future-work scratch file now that open items live in `TODO.md`.

## 2026-05-19 (Reset button)

### Added
- `env/app.py` — `POST /api/harness/{id}/reset` endpoint; enqueues a "reset" command to the harness.
- `harness/agent.py` — handles "reset" command in `_control_loop`: stops agent loop, calls `stop_run()` to close the env session, resets turn counter and run ID so the next Play starts fresh from the bedroom save state.
- `ui/src/api.ts` — `resetHarness()` API function.
- `ui/src/App.tsx` — "Reset" button (with RotateCcw icon) in the agent controls; enabled whenever a harness is connected and not disconnected.

## 2026-05-19 (README screenshot)

### Added
- `.gitignore` — allowed committed PNG assets under `docs/assets/` while keeping ad hoc development screenshots ignored.
- `docs/assets/demo-page.png` — added the current UI screenshot for README display; replace this file when the UI demo image needs refreshing.
- `README.md` — embedded the demo screenshot near the top of the page so visitors can see the gameplay and trace UI before setup.

## 2026-05-19 (rename my_agent → first_agent)

### Changed
- `harness/examples/my_agent.py` → `harness/examples/first_agent.py`; class `MyAgent` → `FirstAgent`; `name = "First Agent"`.
- `tests/test_my_agent.py` → `tests/test_first_agent.py`; removed tests for `_extract_reasoning` / `_strip_think_tags` (those are `harness.llm` internals, not part of the agent interface).
- `README.md`, `AGENTS.md` — updated all references.

## 2026-05-19 (trace cleanup and harness simplification)

### Fixed
- `ui/src/styles.css` — turn cards were crushed to 2px height by the flex algorithm (`.trace-list` is a flex column; `.turn-card` lacked `flex-shrink: 0` so all cards compressed to just their 1px border on each side). Added `flex-shrink: 0` to make cards their natural height.
- `harness/examples/my_agent.py` — agent was manually constructing `turn_id` strings and passing them to `emit()` directly instead of using `with self.turn()`. This meant no `turn_started`/`turn_finished` events were emitted (all turns showed "running" forever), and `press()` was called outside the turn context so `button_press` env events had no `turn_id` and landed in the Session group. Rewrote `run()` to use `with self.turn(goal=...)` so all three are fixed: proper status, elapsed time, goal text, and button_press events grouped inside their turn cards.

### Removed
- `harness/agent.py` — removed `_http_poll_loop()` and the 404-fallback logic from `_ws_loop()` that existed for older backends without WebSocket support.
- `runs/` — deleted all accumulated trace runs; start fresh.

## 2026-05-19 (one-command setup)

### Added
- `scripts/setup.sh` — added a first-time setup wrapper that installs Python/UI dependencies, builds local ROM artifacts, starts a temporary backend if needed, and creates the default `bedroom` save state.
- `scripts/setup.py` — moved the bedroom-state automation behind the setup command as an internal helper.

### Changed
- `README.md` — replaced the separate dependency, ROM build, backend start, and bedroom setup steps with `scripts/setup.sh`.
- `harness/examples/my_agent.py` — updated the usage comment to point first-time users at `scripts/setup.sh`.

### Removed
- `scripts/setup_bedroom.py` — removed the standalone bedroom setup entry point so first-time setup has one public command.

## 2026-05-19 (README visibility cleanup)

### Added
- `docs/architecture.md` — moved repository layout and provider-neutral API endpoint notes out of the README so public setup instructions stay focused.

### Changed
- `README.md` — rewrote the README around the developer evaluation path: concise project description, features, requirements, setup, launch, custom-agent example, LLM providers, useful commands, legal boundary, and license.
- `README.md` — removed Codex-specific `UV_CACHE_DIR=/private/tmp/uv-cache` from public setup commands.
- `README.md` — clarified platform expectations as macOS/Linux/WSL, with native Windows currently unverified.

## 2026-05-19 (UI cleanup: remove emulator controls, fix LLM filter, add screenshot toggle)

### Changed
- `ui/src/App.tsx` — removed emulator "Reset run" / "Stop run" buttons from header (runs are started by the agent harness process); removed ROM and Symbols from status bar; added "Emulator speed" label with tooltip on "paused"; added `showImages` state passed to trace components.
- `ui/src/trace/TraceFilters.tsx` — added "screenshots" toggle to show/hide thumbnails in the trace.
- `ui/src/trace/TraceList.tsx` — passes `filters` and `showImages` to `TurnCard`; `TraceItem` and `SessionGroup` respect `showImages` for thumbnail display.
- `ui/src/trace/TurnCard.tsx` — applies event filters to the expandable raw-events list (fixes LLM filter not affecting turn events); respects `showImages` toggle for turn thumbnails.
- `ui/src/styles.css` — added `.speed-label` for the speed controls label; `.trace-filter-divider` for the screenshots toggle separator.

### Fixed
- LLM filter checkbox now hides/shows `llm_call` events inside expanded TurnCard raw event lists (previously only affected session-level events).

## 2026-05-19 (turn-context observability + run metadata)

### Added
- `harness/client.py` — `_current_turn_id` ContextVar + `get_current_turn_id()` shared helper; `press_button`, `wait`, `press_sequence`, `emit` automatically inherit the active turn ID without caller plumbing.
- `harness/agent.py` — `turn()` context manager: auto-generates `turn-001`/`turn-002` IDs, emits `turn_started`/`turn_finished` boundary events with goal, frame, elapsed_ms, status; guards nested turns with RuntimeError; resets ContextVar on exit.
- `harness/agent.py` — `model` class attribute for agent authors; `name`/`model` forwarded to harness register request.
- `env/models.py` — `turn_id` field on `PressAction`, `SequenceAction`, `StepRequest`; `harness_id`/`start_state` on `StartRunRequest`; `model`/`metadata` on `HarnessRegisterRequest`.
- `env/runtime.py` — `Session.emit_env` accepts `turn_id`; `press`, `sequence`, `step` propagate request's `turn_id` into env trace rows. `_write_meta`, `_patch_meta`, `_load_meta` helpers; `start_run` writes `meta.json`; `stop_run` updates status/ended_at; `harness_event` increments turns/last_turn_summary on `turn_finished`; `list_runs` merges meta.json fields.
- `env/harness_registry.py` — `register` now stores `model` and `metadata`.
- `env/app.py` — `/api/run/start` resolves harness record and passes agent_info to start_run; `/api/harness/register` forwards model/metadata.
- `ui/src/trace/TurnCard.tsx` — new turn-summary card component with status badge, elapsed time, goal, thumbnail, decision/action summary, position delta, LLM usage, reasoning, expandable raw events, and checkpoint affordances (load near this turn / save checkpoint here).
- `ui/src/styles.css` — styles for active-run pill, turn cards, run comparison table.

### Changed
- `ui/src/trace/TraceList.tsx` — turn-first rendering: events grouped into turn cards + Session group for unturn'd events.
- `ui/src/run-picker/RunPicker.tsx` — replaced dropdown with collapsible comparison table showing status, agent, model, turns, last turn summary, started time, and size.
- `ui/src/api.ts` — `RunSummary` extended with meta.json fields (status, started_at, ended_at, turns, last_turn_summary, agent, rom, start_state).
- `ui/src/App.tsx` — active run shows read-only pill instead of editable input; "Reset run" uses `state.run_id` so it cannot drift; passes checkpoint props to TraceList for turn-card affordances.
- `AGENTS.md` — documented turn context API and meta.json lifecycle.

### Fixed
- `harness/agent.py` — `_count_existing_turns` now validates the harness-trace response shape before counting `turn_finished` events, keeping active-run resume typed and tolerant of unexpected API responses.

### Tests
- `tests/test_harness_base.py` — added FakeClient `start_run` signature update; added 7 turn-context unit tests (started/finished events, ID increment, explicit ID, nested turn error, exception status, context reset, turn-ID inheritance by press).
- `tests/test_api.py` — added tests: press/step/sequence with turn_id write to env trace; meta.json written on start, updated on stop, turns increment on turn_finished, list_runs includes meta fields; harness register stores model/metadata.

## 2026-05-19 (turn-context observability plan)

### Added
- `TODO.md` — added a detailed implementation plan for turn-context observability, backend-owned run metadata, turn summary cards, active-run UX cleanup, run comparison, and branch/rewind affordances. The plan explicitly keeps the agent-author API high-level so harness users do not need to manage WebSockets, streaming, playback frames, trace merging, or metadata files.

### Changed
- `TODO.md` — expanded each planned implementation area with concrete verification gates so future implementation can prove when the feature is successfully built.

## 2026-05-17 (agent play resume)

### Changed
- `harness/agent.py` — agent Play now resumes an active emulator run instead of always creating a fresh run and reloading the configured starting save state.
- `ui/src/App.tsx` — the emulator start control now reads `Reset run` while a run is active, making the explicit restart path clearer.

### Added
- `tests/test_harness_base.py` — regression coverage for agent Play resuming an active run and only starting/loading the initial state when no emulator run exists.

## 2026-05-17 (LLM client retry layer)

### Added
- `harness/llm.py` — added a reusable LLM client with provider presets, OpenAI-compatible provider adapter, retry/backoff for 429/5xx/network failures, normalized response metadata, and structured `LLMCallError` payloads.
- `tests/test_llm_client.py` — added regression coverage for retry success, retry exhaustion, and non-retryable provider errors.
- `README.md` — documented the reusable LLM client and provider extension points for future OpenAI-compatible or custom adapters.

### Changed
- `harness/examples/my_agent.py` — replaced the direct OpenRouter SDK call with `LLMClient`, and now emits provider name plus retry attempt count in `llm_call` traces.
- `harness/__init__.py` — exported the reusable LLM client helpers for future harnesses.
- `tests/test_my_agent.py` — updated the example-agent tests around the reusable client and added coverage that exhausted LLM failures emit `llm_error` before surfacing.
- `ui/pokemon-harness-smoke.spec.js` — changed the initial page wait from `networkidle` to `domcontentloaded`, removed the stale RIGHT-button click now that the UI is observation-only, and aligned the screen-size assertion with the wider trace pane.

## 2026-05-17 (UI refinements)

### Changed
- `ui/src/App.tsx`, `ui/src/styles.css` — removed manual D-pad, A/B/START/SELECT game buttons, and 30-frame step button; the UI is observation-only now.
- `ui/src/styles.css` — widened trace pane to 60% of viewport (was a fixed ~430px cap) to give more room for event inspection.
- `ui/src/App.tsx` — changed default trace filters: `state` and `lifecycle` now off by default; `decision`, `llm`, `action`, `warning`, `error` remain on.

## 2026-05-17 (post-review followups)

### Fixed
- `scripts/verify.sh` — removed the leftover hard-coded `UV_CACHE_DIR=/private/tmp/uv-cache` prefix that the 2026-05-17 correctness pass missed when it cleaned up `scripts/dev.sh`.
- `harness/examples/my_agent.py` — guard `self._history` with a `threading.Lock` so `restore_history` (control-loop thread, WS-triggered) cannot interleave with `run()`'s appends/rolling-window resize on the run thread. Snapshot the history before each LLM call so an in-flight `chat.completions` request can't trip over a concurrent rewind either.

### Changed
- `harness/agent.py` — comment the implicit `self._run_id` ↔ env `session.run_id` coupling that makes the WS-load sidecar lookup correct, so it stays load-bearing if anyone ever decouples them.
- `env/trace.py` — annotate `now_iso()` and the `since_timestamp` compare in `TraceStore.read()` to spell out that lexicographic ordering is only safe because every timestamp on disk comes from `now_iso()` (fixed-width UTC ISO 8601 with `+00:00`).
- `env/app.py` — note in the control WS loop that the 50 ms `asyncio.sleep` is a deliberate choice; switching to a per-harness `asyncio.Event` signalled from `enqueue()` is the eventual upgrade path but isn't worth the cross-thread plumbing yet.

## 2026-05-17 (TODO completion sweep)

### Added
- `env/runtime.py`, `env/app.py`, `ui/src/api.ts`, `ui/src/checkpoints/FrameScrubber.tsx`, `ui/src/styles.css` - added frame listing plus a frame scrubber under the emulator screen. Scrubbing previews persisted thumbnails without mutating emulator state; rewind loads the nearest prior checkpoint so visual preview and actual rollback stay honest.
- `harness/examples/my_agent.py`, `ui/src/trace/TraceList.tsx`, `ui/src/trace/helpers.ts` - added sanitized `llm_call` trace events with prompt messages, response, token usage, and latency, plus a filterable trace category and expandable call details.
- `env/harness_registry.py`, `env/app.py`, `env/models.py`, `harness/agent.py`, `harness/client.py` - added registry `last_seen_at`, stale-disconnect pruning, `runs/registry.json` persistence, startup hydration with live statuses downgraded to `disconnected`, and UI status display for disconnected agents.
- `env/trace.py`, `env/runtime.py`, `env/app.py`, `ui/src/api.ts` - added `since_timestamp` / `limit` trace reads and incremental UI reloads for larger traces.
- `pyproject.toml`, `ui/eslint.config.js`, `ui/.prettierrc.json`, `ui/package.json`, `scripts/verify.sh` - added Pyright, ESLint, Prettier config, and verification wiring.
- `ui/src/trace/`, `ui/src/checkpoints/`, `ui/src/run-picker/` - split trace rendering, checkpoint controls, the frame scrubber, and the run picker out of `ui/src/App.tsx`.
- `tests/test_api.py`, `tests/test_my_agent.py` - regression coverage for frame lists, paginated trace reads, registry stale/persistence behavior, and sanitized LLM telemetry.

### Changed
- `ui/src/App.tsx` - reduced to the composition/root state owner after moving repeated UI surfaces into focused modules.
- `TODO.md` - removed completed work items; the file now records no open TODOs.

## 2026-05-17 (correctness and DX cleanup)

### Added
- `scripts/clean-runs.sh` — dry-run capable cleanup script for removing `runs/<id>/` and matching `states/<id>/` directories older than a configurable age, skipping `shared`.
- `ui/playwright.config.ts`, `ui/package.json`, `scripts/verify.sh` — wired `npm run test:smoke` through Playwright with backend/frontend web servers, and added it after the production build in full verification.
- `tests/test_replay.py` — replay regression coverage that `replay_marker` events are emitted before replayed actions.

### Changed
- `env/models.py`, `env/runtime.py` — safe-name validation now uses `env.trace.ensure_safe_name` consistently. State and agent-side state paths resolve under `states_dir` before use for defense-in-depth against traversal.
- `harness/agent.py`, `tests/test_harness_base.py`, `tests/test_my_agent.py` — `PokemonAgent` accepts an optional `client_factory`, so tests inject fake clients without assigning to private `_client`.
- `harness/replay.py` — emits a `replay_marker` harness event before each replayed env action, carrying the source run id, source frame, and source event type.
- `scripts/dev.sh` — no longer hard-codes `UV_CACHE_DIR=/private/tmp/uv-cache`; it now respects the caller's environment.
- `README.md`, `harness/examples/my_agent.py` — document module-form example-agent invocation (`python -m harness.examples.my_agent`) and correct the README agent base-class import.
- `harness/__init__.py`, `README.md` — export and document the `press()` / `wait()` helper builders for `sequence()` payloads.
- `env/runtime.py`, `ui/src/api.ts`, `ui/src/App.tsx` — run summaries now include on-disk byte size and the run picker displays it.
- `ui/src/styles.css` — compacted the desktop state grid and checkpoint panel so the emulator screen keeps priority on the 1440×900 smoke viewport.
- `ui/pokemon-harness-smoke.spec.js` — cleans up its temporary run/state directories after execution.

## 2026-05-17 (agent-history-aware checkpoints — true rewind)

### Added
- `harness/agent.py` — `PokemonAgent.serialize_history() -> dict` and `restore_history(data: dict)` hooks. Default to `{}` / no-op so existing subclasses keep working unchanged. `PokemonAgent.save_state(name)` now calls `serialize_history` and ships the result as `agent_state`; `PokemonAgent.load_state(name)` reads the sidecar from the response and applies it synchronously. UI-initiated loads fan out via the control WS (`load_state:<name>` command); the agent fetches the sidecar via `GET /api/runs/<id>/states/<name>/agent` and calls `restore_history` automatically. Echo dedup via `_last_local_load` (5 s window) keeps the agent from restoring twice when it triggered the load itself.
- `harness/examples/my_agent.py` — overrides `serialize_history` / `restore_history` to round-trip `self._history`, so a UI Load now rewinds the LLM message window along with the emulator.
- `env/models.py` — optional `agent_state: dict | None` field on `SaveStateRequest`.
- `env/runtime.py` — `RuntimeManager.save_state` writes `<name>.agent.json` next to `<name>.state` when `agent_state` is supplied. `load_state` reads the sidecar (or its shared-states counterpart), returns it in the response and includes it in the `state_loaded` event payload. New `read_agent_state(run_id, name)` helper for the GET endpoint.
- `env/app.py` — `GET /api/runs/<run_id>/states/<name>/agent` serves the JSON sidecar. The `/api/load-state` route, after the env load completes, enqueues `load_state:<name>` for every running harness so each agent can restore its own history through the control WS.
- `tests/test_harness_base.py` — coverage for `serialize_history` round-trip and history restoration from a load_state response.
- `tests/test_api.py` — coverage for the sidecar write/read round-trip, null sidecar on plain saves, and the registry fanout on UI-initiated load.

## 2026-05-17 (websocket control loop + registry extraction)

### Added
- `env/harness_registry.py` — `HarnessRegistry` lifted out of `env/app.py`. Same shape, plus a small `has(harness_id) -> bool` helper. `env/app.py` re-imports it (callers `from env.app import HarnessRegistry` keep working).
- `env/app.py` — new `WS /api/harness/{harness_id}/control` endpoint. On connect, the WS drains queued commands and then pushes new ones as they're enqueued via the existing `/play` / `/stop` HTTP routes. Server-side polls the FIFO queue every 50 ms (cheap, no client traffic). Closes with code 4404 for unknown harness ids.
- `harness/agent.py` — `PokemonAgent.serve()` starts a daemon thread (`_ws_loop`) that holds the control WebSocket open and pushes commands onto an in-process queue (`_cmd_queue`). The control loop now blocks on `_cmd_queue.get(timeout=1.0)` instead of polling HTTP. If the WS endpoint isn't supported (404 from older backends), the agent falls back to the previous HTTP poll loop automatically.
- `tests/test_api.py` — three new tests for the control WS (drain-on-connect FIFO ordering, push-after-connect, 4404 close for unknown id).

### Changed
- `tests/test_api.py` — `HarnessRegistry` import now comes from `env.harness_registry` directly instead of via `env.app`.
- Removes the `GET /api/harness/<id>/poll 200 OK` log spam that filled every dev session, and drops Stop-button latency from ~500 ms (worst-case poll interval) to ~5 ms WS dispatch + whatever the agent's own loop slack is.

## 2026-05-17 (run picker + history browser)

### Added
- `env/runtime.py` and `env/app.py` — `GET /api/runs` returning all on-disk runs `[{run_id, modified_at, has_env, has_harness, active}]`, newest first.
- `ui/src/App.tsx`, `ui/src/api.ts`, `ui/src/styles.css` — "View run" dropdown in the trace pane header. Default is the live run; selecting a past run-id loads its env + harness traces from disk and shows them read-only (the dropdown also marks the count line with `viewing <run_id>`). Live WS events continue to drive checkpoint refresh + the active game screen, but are not appended to the trace list while a past run is being inspected.
- `tests/test_api.py` — two new tests for `/api/runs` (active flag, newest-first ordering).

## 2026-05-17 (checkpoint UI + dedup action/button_press)

### Added
- `env/runtime.py` and `env/app.py` — `GET /api/runs/{run_id}/states`, `GET /api/states/shared`, and `DELETE /api/runs/{run_id}/states/{name}` for listing and removing save states. Run-local listings include the `frame` each state was captured at (read from the env trace).
- `ui/src/App.tsx`, `ui/src/api.ts`, `ui/src/styles.css` — Checkpoints panel below the state grid: lists run-local checkpoints (with Load + delete) and shared checkpoints (Load only), one-click Save with auto-named `chkpt-<frame>` default, optional custom name. The panel auto-refreshes on `state_saved` / `state_loaded` WebSocket events.
- `tests/test_api.py` — five new tests for the state listing endpoints (frame enrichment, newest-first ordering, shared listing, delete, path-traversal rejection).

### Changed
- `env/runtime.py` — `button_press` and `button_sequence` env payloads now include `before` and `after` position snapshots `{frame, map_id, x, y}`. The harness no longer needs to emit its own `action` event; one ground-truth env event per press is the new contract.
- `harness/agent.py` — `PokemonAgent.press()` no longer round-trips state twice and emits a duplicate `action` event; it just delegates to the client. Saves two HTTP calls per agent press.
- `ui/src/App.tsx` — `button_press` and `button_sequence` summaries now render the position diff (`map 38 (3,6) → map 38 (3,7)`); the legacy `action` formatter is kept as a fallback for older traces.
- `ui/src/App.tsx` — removed the manual save-state form (input + Save + Load); its functionality is now covered by the Checkpoints panel.

### Removed
- `harness/agent.py` — `_safe_state` and `_position_payload` helpers (only used by the old duplicate action emit, now obsolete).

## 2026-05-17 (per-turn screenshots)

### Added
- `env/runtime.py` and `env/app.py` — per-frame thumbnails persisted to `runs/<run_id>/frames/<frame>.png` whenever an event is appended to the trace; served via `GET /api/runs/<run_id>/frames/<frame>.png`. Disk usage is bounded by dedup-by-frame: multiple events at the same emulator frame share one PNG.
- `env/runtime.py` — `Session.cached_screen_png()` caches the PNG bytes alongside the SHA-256, so thumbnail saves, the live `/api/screenshot.png` endpoint, and `state_payload()`'s screen hash all share a single render per frame (closes review item 2.F).
- `ui/src/App.tsx` and `ui/src/styles.css` — every trace event with a `frame` value renders a small pixel-perfect game thumbnail under its summary; click to toggle between 128px and 256px sizes. This is the missing link between an agent decision and what the agent actually saw.
- `ui/src/api.ts` — `frameThumbnailUrl(runId, frame)` helper.
- `tests/test_api.py` — coverage for the thumbnail endpoint (200 path, 404 path, dedup-by-frame, reset-run clears the frames directory).

### Changed
- `env/trace.py` — `TraceStore.reset_run` now also removes the `frames/` directory for the run, keeping run resets clean.

## 2026-05-17 (unified trace view)

### Added
- `AGENTS.md` — "Project north star" section at the top: optimal UI for observing agent gameplay + debuggability/tracing/checkpoint/rollback as the framing for all future work.
- `TODO.md` — codebase review plan (Tier-1 UI gaps, Tier-2 cross-cutting, Tier-3 hygiene) with detailed suggested actions.
- `ui/src/App.tsx` — env events (button_press, button_sequence, step, state_saved, state_loaded, speed_changed, run_started, run_stopped) are now rendered alongside harness events in the right pane; previously they were silently dropped, leaving no UI window onto ground-truth env actions.
- `ui/src/App.tsx` — `eventCategory()` helper classifies events into six filterable categories: decision, action, state, lifecycle, warning, error.
- `ui/src/App.tsx` and `ui/src/styles.css` — per-row "env" / "agent" source badge and color tones for the new `state` and `error` categories.
- `ui/src/App.tsx` — `refreshTraces` now fetches both env and harness traces from disk and merges them by timestamp (Reload button + initial restore).

### Changed
- `ui/src/App.tsx` — `harnessEvents` state renamed to `events`; trace pane header renamed from "Agent" to "Trace"; ring buffer bumped from 200 to 500 events so faster runs do not truncate the timeline.
- `ui/src/App.tsx` — `playback_frame` events still bump the image version but are skipped from the timeline list (they were already excluded before; now the rule is centralised in `NOISY_EVENT_TYPES`).

## 2026-05-17 (docs gardening)

### Added
- `LICENSE` — MIT license.
- `README.md` — License section linking to LICENSE file.
- `README.md` — Harness API table now includes `wait()`, `sequence()`, `save_state()`, `load_state()`, and the `turn_id` parameter on `emit()`.
- `README.md` — documented `harness/replay.py` under a new "Other utilities" subsection.

### Removed
- `harness/examples/starter_route.py` — unused standalone script that bypassed the `Harness` base class; moved nothing, just deleted.

## 2026-05-16 (session 3)

### Added
- `harness/harness.py` — public `wait()`, `sequence()`, `save_state()`, and `load_state()` helpers so harness authors do not need to reach into `self._client`.
- `env/app.py` — `HarnessRegistry` class with FIFO command queues, allowing rapid Play then Stop commands to be polled in order.
- `ui/src/App.tsx` and `ui/src/styles.css` — trace event filters, turn/session grouping, trace event count, reload-from-disk button, inter-event delta times, and expandable trace rows.
- `tests/test_harness_base.py` and `tests/test_api.py` — regression coverage for the new harness helpers, full traceback emission, FIFO command polling, and cached screen hashes.

### Changed
- `harness/harness.py` — each Play command now creates a fresh harness run id, so UI trace state resets between replays.
- `ui/src/App.tsx` and `ui/src/styles.css` — Emulator Start/Stop controls are visually/textually separated from Agent Play/Stop controls; the WebSocket indicator now has an explicit label.
- `ui/src/App.tsx` and `ui/src/styles.css` — trace item expansion is limited to the header row and reasoning is collapsed to two lines by default with its own toggle.
- `TODO.md` — removed completed TODO entries; the completed work is now recorded in this changelog.

### Fixed
- `harness/harness.py` — `_run_wrapped()` now captures the full traceback, prints it to stderr, and emits it as a harness `error` trace event before returning to idle.
- `env/runtime.py` — `screen.sha256` is cached by frame and invalidated after emulator mutations, avoiding redundant screenshot rendering on repeated `GET /api/state` calls.
- `ui/src/App.tsx` — state-grid metric values now expose full values via `title` tooltips when truncated.
- `ui/src/api.ts` and `ui/src/App.tsx` — startup now checks `/api/health` before fetching `/api/state`, avoiding expected 404 console noise when no run exists.
- `ui/pokemon-harness-smoke.spec.js` — updated the smoke test selector to match the clearer `Start run` control label.

## 2026-05-16 (session 2)

### Added
- `harness/examples/my_agent.py` — rolling conversation history (last 5 turns) passed to the LLM each turn so the model retains context across steps.
- `harness/examples/my_agent.py` — reasoning token extraction: tries `message.reasoning` attribute, `model_extra["reasoning"]`, then `<think>...</think>` tags in content. Emits extracted reasoning under `payload.reasoning` key.
- `harness/examples/my_agent.py` — `_extract_reasoning()` and `_strip_think_tags()` helper functions; structured system prompt + per-turn user messages with just the latest screenshot.
- `tests/test_my_agent.py` — 14 unit tests covering reasoning extraction (3 methods + edge cases), think-tag stripping, history growth, history cap at `MAX_HISTORY_TURNS`, multi-turn message ordering, reasoning in emit payload, and user message format.

### Changed
- `ui/src/App.tsx` — `eventLabel()`: removed `f####` frame number prefix; labels now show `turn-001 decision` instead of `f1234 turn-001 decision`.
- `ui/src/App.tsx` — `summarizeEvent()` for `decision`: removed x/y location string; now just "Chose UP".
- `ui/src/App.tsx` — `summarizeEvent()` for `action`: reformatted to tool-call style `press_button(UP, frames=8) — map 38 (3,6) → map 38 (3,5)`.
- `ui/src/App.tsx` — `formatPosition()`: removed frame number from position display; shows `map N (x,y)` instead of `fN map N x/y X/Y`.
- `ui/src/App.tsx` — `TraceItem`: reasoning now keyed on `reasoning`/`thought`/`thinking`/`raw_thought` (removed `raw_response` fallback to avoid showing the button name as a thought).
- `harness/examples/my_agent.py` — `emit("decision")` payload no longer includes `map_id`, `x`, `y` (those are state data, not agent output); includes `reasoning` and `raw_response` (think-tags stripped).

## 2026-05-16

### Added
- `ui/pokemon-harness-smoke.spec.js` and `ui/package.json` — Playwright browser smoke test for starting a run, pressing RIGHT, checking console errors, and verifying the enlarged game screen dimensions.
- `tests/test_harness_base.py` — regression coverage that `Harness.press()` emits a structured `action` event with before/after position data.
- `harness/harness.py` — `Harness` base class: `run()` override, `screenshot_bytes()`, `state()`, `press()`, `emit()`, `should_stop()`, `serve()`. Handles register/poll/play/stop lifecycle with the backend automatically.
- `harness/examples/my_agent.py` — minimal vision agent using qwen3.6-flash via OpenRouter. Captures screenshot, asks LLM for next button, presses it, emits decision event.
- `scripts/setup_bedroom.py` — one-time script to boot the game at max speed, navigate the full intro (13 Oak boxes, player name RED, 6 post-naming boxes, rival name BLUE), verify free-roaming movement in all 4 directions, and save `states/shared/bedroom.state`.
- `AGENTS.md` — non-obvious domain knowledge for AI agents: Pokemon Red timing, bedroom state facts, LLM prompting gotchas, harness lifecycle quirks.
- `CLAUDE.md` — links to AGENTS.md.
- `.env.example` — documents required env vars (`OPENROUTER_API_KEY`).
- README Quick Start section at top.

### Changed
- `AGENTS.md` — documented the TODO convention: `TODO.md` should contain only open work; completed items are removed and recorded here instead of being struck through.
- `TODO.md` — removed completed items now that the corresponding work is recorded in this changelog.
- **Harness logs** (`harness/harness.py`, `harness/examples/my_agent.py`, `ui/src/App.tsx`): harness lifecycle and button presses now emit visible events; model responses are preserved in decision payloads; the UI renders chronological chat-style rows with summaries, payload expansion, and a running/waiting indicator.
- **Backend** (`env/app.py`, `env/models.py`, `env/runtime.py`): harness registry now tracks timestamps, accepts the `starting` status, validates status values, and writes structured env/harness events to backend logs for debugging.
- **UI layout** (`ui/src/styles.css`): widened the game pane, fixed the trace pane width, and let the emulator image fill the available left-panel space.
- **Backend** (`env/app.py`): harness registry endpoints — `POST /api/harness/register`, `GET /api/harness/list`, `POST /api/harness/{id}/play`, `POST /api/harness/{id}/stop`, `GET /api/harness/{id}/poll`, `POST /api/harness/{id}/status`, `POST /api/harness/{id}/error`, `POST /api/harness/{id}/unregister`.
- **UI** (`ui/src/App.tsx`): replaced env log panel with harness event panel; added harness dropdown, Play/Stop buttons, status badge, error display; WebSocket auto-reconnect; state auto-restore on page load.
- **UI** (`ui/src/styles.css`): fixed-height viewport layout (no page scroll); game screen grows to fill space.
- `.gitignore`: added `.playwright-mcp/` and `*.png`.

### Fixed
- `ui/src/App.tsx` — added explicit accessible labels to D-pad icon buttons after browser testing showed RIGHT/LEFT/UP/DOWN could not be targeted by role/name.
- `setup_bedroom.py`: corrected Oak intro count (was 10, needs 13) and rival advance count (was 5, needs 6) — old states were saved mid-intro and blocked all player movement.
- `my_agent.py`: guard `response.choices[0].message.content or ""` — some model responses return `None` content and would crash the agent loop.
