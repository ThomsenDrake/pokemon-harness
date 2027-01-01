from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from env.gamestate import EVENT_BEAT_BROCK, EVENT_OAK_GOT_PARCEL
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.durable_memory import (
    atomic_write_json,
    durable_payload,
    history_from_payload,
    identity_from_status,
    load_memory_file,
)
from harness.examples.gym_agent import GymAgent
from harness.memory.diagnostics import (
    MACRO_PROGRESS_STALL_TURNS,
    UNCHANGED_MAP_STALL_TURNS,
    VOLATILE_EVENT_FLAG_BITS,
    LoopDiagnostics,
    MacroProgressTracker,
)
from harness.memory.world import ObservedComponent
from harness.perception.puzzles import (
    EVENT_1ST_LOCK_OPENED,
    EVENT_IN_SAFARI_ZONE,
    EVENT_MANSION_SWITCH_ON,
)

ROUTE_2 = 13
VIRIDIAN_FOREST = 51
PEWTER_POKECENTER = 58
PEWTER_CITY = 2
PEWTER_GYM = 54


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _bit_hex(*bit_indices: int) -> str:
    mask = 0
    for idx in bit_indices:
        mask |= 1 << idx
    if mask == 0:
        return ""
    byte_len = (mask.bit_length() + 7) // 8
    return mask.to_bytes(byte_len, "little").hex()


def _base_status(
    *,
    map_id: int = ROUTE_2,
    map_name: str = "Route 2",
    level: int = 7,
    hp: int = 24,
    max_hp: int = 24,
    pp: int = 35,
    money: int = 1200,
    badges: list[str] | None = None,
    key_items: list[str] | None = None,
    bag: list[dict[str, Any]] | None = None,
    bag_readable: bool = True,
    story: dict[str, Any] | None = None,
    event_bits: str = "",
    pokedex_owned: int | None = 1,
    battle: dict[str, Any] | None = None,
    game_started: bool = True,
) -> dict[str, Any]:
    resolved_keys = list(key_items) if key_items is not None else []
    resolved_bag = (
        list(bag)
        if bag is not None
        else [
            {"id": 0x14, "name": "Potion", "quantity": 2, "key_item": False},
            *[
                {"id": 0x46, "name": name, "quantity": 1, "key_item": True}
                for name in resolved_keys
            ],
        ]
    )
    resolved_story = (
        dict(story)
        if story is not None
        else {
            "got_starter": True,
            "oaks_parcel": "delivered",
            "got_pokedex": True,
            "gyms_beaten": [],
        }
    )
    return {
        "game_started": game_started,
        "player_name": "RED",
        "player_id": 1234,
        "play_time": "1:30",
        "map_id": map_id,
        "map_name": map_name,
        "party": [
            {
                "slot": 1,
                "species": "Bulbasaur",
                "nickname": "Bulbasaur",
                "level": level,
                "hp": hp,
                "max_hp": max_hp,
                "status": None,
                "moves": [
                    {"slot": 1, "name": "Tackle", "pp": pp, "max_pp": 35},
                    {"slot": 2, "name": "Vine Whip", "pp": 10, "max_pp": 10},
                ],
            }
        ],
        "badges": list(badges) if badges is not None else [],
        "money": money,
        "bag_readable": bag_readable,
        "bag": resolved_bag,
        "key_items": resolved_keys,
        "story": resolved_story,
        "event_bits": event_bits,
        "pokedex_owned": pokedex_owned,
        "battle": battle,
        "exits": [],
        "connections": {},
    }


def _wrap_state(status: dict[str, Any], x: int = 8, y: int = 14) -> dict[str, Any]:
    return {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "facing": 0x04,
            "font_loaded": 0,
            "window_y": 0x90,
            "joy_ignore": 0,
            "in_battle": 1 if status.get("battle") else 0,
        },
        "status": status,
    }


def _seed_grinding_world(agent: GymAgent) -> None:
    agent._world_memory.world = {
        ROUTE_2: {
            "name": "Route 2",
            "first_turn": 10,
            "visits": 5,
            "connections": {},
        },
        VIRIDIAN_FOREST: {
            "name": "Viridian Forest",
            "first_turn": 12,
            "visits": 5,
            "connections": {},
        },
        PEWTER_POKECENTER: {
            "name": "Pewter Pokecenter",
            "first_turn": 20,
            "visits": 3,
            "connections": {},
        },
        PEWTER_CITY: {
            "name": "Pewter City",
            "first_turn": 18,
            "visits": 4,
            "connections": {},
        },
    }
    agent._world_memory.map_components = {
        ROUTE_2: [
            ObservedComponent(
                warps={(3, 43)},
                connections={"north"},
                complete=True,
            )
        ],
        VIRIDIAN_FOREST: [
            ObservedComponent(
                warps={(1, 1), (16, 47)},
                connections=set(),
                complete=True,
            )
        ],
        PEWTER_CITY: [
            ObservedComponent(
                warps={(13, 25), (16, 17), (14, 7)},
                connections={"east", "south"},
                complete=True,
            )
        ],
        PEWTER_POKECENTER: [
            ObservedComponent(
                warps={(3, 7)},
                connections=set(),
                complete=True,
            )
        ],
    }
    agent._world_memory.record_warp(
        ROUTE_2, 3, 43, VIRIDIAN_FOREST, 16, 47, "Viridian Forest"
    )
    agent._world_memory.record_warp(
        VIRIDIAN_FOREST, 1, 1, PEWTER_CITY, 13, 25, "Pewter City"
    )
    agent._world_memory.record_warp(
        PEWTER_POKECENTER, 3, 7, PEWTER_CITY, 13, 25, "Pewter City"
    )
    agent._world_memory.record_connection(ROUTE_2, "north", PEWTER_CITY, "Pewter City")
    agent._world_memory.record_connection(PEWTER_CITY, "south", ROUTE_2, "Route 2")


def test_grinding_loop_85_turns_triggers_factual_macro_progress_telemetry_and_untried_exits() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    _seed_grinding_world(agent)

    baseline = _base_status(
        map_id=ROUTE_2,
        map_name="Route 2",
        level=7,
        hp=24,
        max_hp=24,
        pp=35,
    )
    agent._memory_turn = 461
    with patch.object(agent, "state", return_value=_wrap_state(baseline, 8, 14)):
        first_obs = agent._observation_text(baseline)
    assert "Macro progress:" not in first_obs
    assert agent._diagnostics.macro_progress.macro_progress_turn == 461
    assert agent._diagnostics.macro_progress.macro_baseline_max_level == 7

    wild_battle_payload = {
        "kind": "wild",
        "enemy_species": "Caterpie",
        "enemy_level": 4,
        "enemy_hp": 14,
        "enemy_max_hp": 14,
        "my": {
            "species": "Bulbasaur",
            "level": 7,
            "hp": 20,
            "max_hp": 24,
            "moves": [{"slot": 1, "name": "Tackle", "pp": 30, "max_pp": 35}],
        },
    }

    expected_wild_battles = 0
    obs = ""
    for step in range(1, 86):
        agent._memory_turn = 461 + step
        level = min(14, 7 + (step * 7) // 80)
        max_hp = 24 + (level - 7) * 2
        cycle_pos = step % 5
        if cycle_pos in (1, 2):
            if cycle_pos == 1:
                expected_wild_battles += 1
            st = _base_status(
                map_id=VIRIDIAN_FOREST,
                map_name="Viridian Forest",
                level=level,
                hp=max(1, max_hp - cycle_pos * 3),
                max_hp=max_hp,
                pp=max(1, 35 - (step % 15)),
                battle={
                    **wild_battle_payload,
                    "enemy_hp": 14 if cycle_pos == 1 else 5,
                    "my": {
                        **wild_battle_payload["my"],
                        "level": level,
                        "hp": max(1, max_hp - cycle_pos * 3),
                        "max_hp": max_hp,
                    },
                },
            )
            px, py = 4 + (step % 6), 10 + (step % 6)
        elif cycle_pos == 3:
            st = _base_status(
                map_id=PEWTER_POKECENTER,
                map_name="Pewter Pokecenter",
                level=level,
                hp=max_hp,
                max_hp=max_hp,
                pp=35,
            )
            px, py = 3, 4
        elif cycle_pos == 4:
            st = _base_status(
                map_id=ROUTE_2,
                map_name="Route 2",
                level=level,
                hp=max_hp,
                max_hp=max_hp,
                pp=35,
            )
            px, py = 2 + (step % 7), 8 + (step % 7)
        else:
            st = _base_status(
                map_id=PEWTER_CITY,
                map_name="Pewter City",
                level=level,
                hp=max_hp - 2,
                max_hp=max_hp,
                pp=33,
            )
            px, py = 10 + (step % 5), 20 + (step % 5)

        with patch.object(agent, "state", return_value=_wrap_state(st, px, py)):
            obs = agent._observation_text(st)

        if step < MACRO_PROGRESS_STALL_TURNS:
            assert "Macro progress:" not in obs

    assert expected_wild_battles == 17
    assert agent._diagnostics.unchanged_map_turns < UNCHANGED_MAP_STALL_TURNS
    assert agent._diagnostics.macro_progress.macro_turns_elapsed == 85
    assert agent._diagnostics.macro_progress.macro_wild_battles == expected_wild_battles
    assert agent._diagnostics.macro_progress.macro_trainer_battles == 0
    assert "STALL TELEMETRY:" in obs
    assert (
        "Macro progress: 85 turns since last new map, badge, key item, story flag, "
        "or new species (party max Lv7 -> Lv14 [+7]; 17 wild battles, 0 trainer battles since then)."
        in obs
    )
    assert "Nearby untried discovered exits:" in obs
    assert "Pewter City east connection (not yet crossed)" in obs
    assert "Pewter City exit (16,17) (not yet taken)" in obs
    for forbidden in ("Brock", "Gym", "advice", "should", "recommended", "try going"):
        macro_lines = [ln for ln in obs.splitlines() if ln.startswith("Macro progress:")]
        assert len(macro_lines) == 1
        assert forbidden.lower() not in macro_lines[0].lower()


def test_macro_progress_formatting_without_level_gain_and_with_trainer_battles() -> None:
    tracker = MacroProgressTracker()
    base = _base_status(level=14, hp=38, max_hp=38)
    tracker.update(base, {ROUTE_2}, clock=1)

    trainer_battle = {
        "kind": "trainer",
        "enemy_species": "Geodude",
        "enemy_level": 12,
        "enemy_hp": 30,
        "enemy_max_hp": 30,
    }
    wild_battle = {
        "kind": "wild",
        "enemy_species": "Pidgey",
        "enemy_level": 5,
        "enemy_hp": 16,
        "enemy_max_hp": 16,
    }
    for t in range(2, 82):
        if t in (10, 11, 12):
            st = _base_status(level=14, battle=trainer_battle)
        elif t in (20, 21):
            st = _base_status(level=14, battle=wild_battle)
        else:
            st = _base_status(level=14)
        tracker.update(st, {ROUTE_2}, clock=t)

    assert tracker.macro_turns_elapsed == 80
    assert tracker.macro_wild_battles == 1
    assert tracker.macro_trainer_battles == 1
    line = tracker.format_line(_base_status(level=14))
    assert (
        line
        == "Macro progress: 80 turns since last new map, badge, key item, story flag, "
        "or new species (party max Lv14 [+0]; 1 wild battle, 1 trainer battle since then)."
    )

    empty_tracker = MacroProgressTracker()
    empty_status = {**_base_status(), "party": []}
    empty_tracker.update(empty_status, {ROUTE_2}, clock=0)
    for _ in range(MACRO_PROGRESS_STALL_TURNS):
        empty_tracker.update(empty_status, {ROUTE_2}, clock=0)
    assert (
        empty_tracker.format_line(empty_status)
        == "Macro progress: 80 turns since last new map, badge, key item, story flag, "
        "or new species (0 wild battles, 0 trainer battles since then)."
    )


def test_macro_progress_line_included_alongside_hover_and_unchanged_map_stalls() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    _seed_grinding_world(agent)
    st = _base_status(map_id=PEWTER_CITY, map_name="Pewter City", level=7)
    for step in range(MACRO_PROGRESS_STALL_TURNS + 1):
        agent._memory_turn = step + 1
        with patch.object(agent, "state", return_value=_wrap_state(st, 10, 20)):
            obs = agent._observation_text(st)
    assert "STALL TELEMETRY:" in obs
    assert "unique tiles over last" in obs
    assert "Macro progress: 80 turns since last new map" in obs
    assert "Nearby untried discovered exits:" in obs


def _advance_to_stall(
    tracker: MacroProgressTracker,
    status: dict[str, Any],
    discovered_maps: set[int],
    *,
    start_clock: int = 1,
    turns: int = MACRO_PROGRESS_STALL_TURNS,
) -> int:
    tracker.update(status, discovered_maps, clock=start_clock)
    for offset in range(1, turns + 1):
        tracker.update(status, discovered_maps, clock=start_clock + offset)
    assert tracker.is_stalled()
    return start_clock + turns


def test_every_genuine_macro_progress_event_resets_counter_and_baseline() -> None:
    base_maps = {ROUTE_2, VIRIDIAN_FOREST}

    t_map = MacroProgressTracker()
    base = _base_status(level=7, key_items=["Oak's Parcel"], story={"got_starter": True, "oaks_parcel": "received", "got_pokedex": False, "gyms_beaten": []}, pokedex_owned=1)
    c = _advance_to_stall(t_map, base, base_maps)
    t_map.update(_base_status(map_id=PEWTER_GYM, map_name="Pewter Gym", level=14, key_items=["Oak's Parcel"], story={"got_starter": True, "oaks_parcel": "received", "got_pokedex": False, "gyms_beaten": []}, pokedex_owned=1), base_maps | {PEWTER_GYM}, clock=c + 1)
    assert t_map.macro_turns_elapsed == 0
    assert t_map.macro_progress_turn == c + 1
    assert t_map.macro_baseline_max_level == 14
    assert not t_map.is_stalled()

    t_badge = MacroProgressTracker()
    c = _advance_to_stall(t_badge, base, base_maps)
    t_badge.update({**base, "badges": ["Boulder"], "party": [{**base["party"][0], "level": 12}]}, base_maps, clock=c + 1)
    assert t_badge.macro_turns_elapsed == 0
    assert t_badge.macro_baseline_max_level == 12

    t_gain_key = MacroProgressTracker()
    no_key = _base_status(level=7, key_items=[])
    c = _advance_to_stall(t_gain_key, no_key, base_maps)
    t_gain_key.update(_base_status(level=9, key_items=["Oak's Parcel"]), base_maps, clock=c + 1)
    assert t_gain_key.macro_turns_elapsed == 0
    assert t_gain_key.macro_baseline_max_level == 9

    t_deliver_key = MacroProgressTracker()
    with_parcel = _base_status(level=7, key_items=["Oak's Parcel"])
    c = _advance_to_stall(t_deliver_key, with_parcel, base_maps)
    t_deliver_key.update(_base_status(level=7, key_items=[]), base_maps, clock=c + 1)
    assert t_deliver_key.macro_turns_elapsed == 0

    t_story = MacroProgressTracker()
    c = _advance_to_stall(t_story, base, base_maps)
    t_story.update(
        {
            **base,
            "story": {
                "got_starter": True,
                "oaks_parcel": "delivered",
                "got_pokedex": True,
                "gyms_beaten": [],
            },
        },
        base_maps,
        clock=c + 1,
    )
    assert t_story.macro_turns_elapsed == 0

    t_event_bit = MacroProgressTracker()
    c = _advance_to_stall(t_event_bit, base, base_maps)
    t_event_bit.update(
        {**base, "event_bits": _bit_hex(EVENT_OAK_GOT_PARCEL)},
        base_maps,
        clock=c + 1,
    )
    assert t_event_bit.macro_turns_elapsed == 0

    t_brock_bit = MacroProgressTracker()
    c = _advance_to_stall(t_brock_bit, base, base_maps)
    t_brock_bit.update(
        {**base, "event_bits": _bit_hex(EVENT_BEAT_BROCK)},
        base_maps,
        clock=c + 1,
    )
    assert t_brock_bit.macro_turns_elapsed == 0

    t_species = MacroProgressTracker()
    c = _advance_to_stall(t_species, base, base_maps)
    t_species.update({**base, "pokedex_owned": 2}, base_maps, clock=c + 1)
    assert t_species.macro_turns_elapsed == 0


def test_volatile_and_non_progress_changes_never_reset_macro_stall() -> None:
    tracker = MacroProgressTracker()
    base_maps = {ROUTE_2, VIRIDIAN_FOREST, PEWTER_POKECENTER}
    initial_bits = _bit_hex(EVENT_OAK_GOT_PARCEL)
    base = _base_status(
        map_id=ROUTE_2,
        level=7,
        hp=24,
        max_hp=24,
        pp=35,
        money=1000,
        event_bits=initial_bits,
        pokedex_owned=2,
    )
    c = _advance_to_stall(tracker, base, base_maps, turns=MACRO_PROGRESS_STALL_TURNS)

    non_progress_frames: list[dict[str, Any]] = [
        _base_status(map_id=ROUTE_2, level=10, hp=12, max_hp=30, pp=20, money=1000, event_bits=initial_bits, pokedex_owned=2),
        _base_status(
            map_id=PEWTER_POKECENTER,
            map_name="Pewter Pokecenter",
            level=10,
            hp=30,
            max_hp=30,
            pp=35,
            money=1000,
            story={
                "got_starter": True,
                "oaks_parcel": "delivered",
                "got_pokedex": True,
                "gyms_beaten": [],
                "used_pokecenter": True,
            },
            event_bits=initial_bits,
            pokedex_owned=2,
        ),
        _base_status(map_id=VIRIDIAN_FOREST, map_name="Viridian Forest", level=11, hp=25, max_hp=32, pp=31, money=1500, event_bits=initial_bits, pokedex_owned=2),
        _base_status(
            map_id=ROUTE_2,
            level=11,
            hp=25,
            max_hp=32,
            pp=31,
            money=700,
            bag=[
                {"id": 0x14, "name": "Potion", "quantity": 5, "key_item": False},
                {"id": 0x04, "name": "Poke Ball", "quantity": 10, "key_item": False},
            ],
            event_bits=initial_bits,
            pokedex_owned=2,
        ),
        _base_status(
            map_id=ROUTE_2,
            level=11,
            hp=25,
            max_hp=32,
            pp=31,
            money=700,
            event_bits=_bit_hex(
                EVENT_OAK_GOT_PARCEL,
                EVENT_1ST_LOCK_OPENED,
                EVENT_IN_SAFARI_ZONE,
                EVENT_MANSION_SWITCH_ON,
            ),
            pokedex_owned=2,
        ),
        _base_status(
            map_id=PEWTER_POKECENTER,
            map_name="Pewter Pokecenter",
            level=11,
            hp=32,
            max_hp=32,
            pp=35,
            money=350,
            story={
                "got_starter": True,
                "oaks_parcel": "delivered",
                "got_pokedex": True,
                "gyms_beaten": [],
                "blackout": True,
            },
            event_bits="",
            pokedex_owned=2,
        ),
        _base_status(
            map_id=ROUTE_2,
            level=12,
            hp=34,
            max_hp=34,
            pp=35,
            money=350,
            bag_readable=False,
            bag=[],
            key_items=[],
            event_bits=initial_bits,
            pokedex_owned=2,
        ),
    ]

    assert VOLATILE_EVENT_FLAG_BITS == frozenset(
        {EVENT_1ST_LOCK_OPENED, EVENT_IN_SAFARI_ZONE, EVENT_MANSION_SWITCH_ON}
    )
    for idx, frame in enumerate(non_progress_frames, start=1):
        turns, _ = tracker.update(frame, base_maps, clock=c + idx)
        assert turns == MACRO_PROGRESS_STALL_TURNS + idx
        assert tracker.is_stalled()

    pregame = _base_status(map_id=0, map_name="title screen", game_started=False)
    turns_before = tracker.macro_turns_elapsed
    turns_after, dirty = tracker.update(pregame, base_maps, clock=c + 99)
    assert turns_after == turns_before
    assert dirty is False


def test_same_turn_duplicate_observation_does_not_double_count() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    _seed_grinding_world(agent)

    ow = _base_status(map_id=ROUTE_2, level=7)
    agent._memory_turn = 10
    with patch.object(agent, "state", return_value=_wrap_state(ow)):
        agent._observation_text(ow)

    battle_st = _base_status(
        map_id=ROUTE_2,
        level=7,
        battle={"kind": "wild", "enemy_species": "Caterpie", "enemy_level": 3, "enemy_hp": 12, "enemy_max_hp": 12},
    )
    agent._memory_turn = 11
    with patch.object(agent, "state", return_value=_wrap_state(battle_st)):
        agent._observation_text(battle_st)
        agent._observation_text(battle_st)

    assert agent._diagnostics.macro_progress.macro_turns_elapsed == 1
    assert agent._diagnostics.macro_progress.macro_wild_battles == 1


def test_checkpoint_and_durable_memory_round_trip_and_legacy_compat(tmp_path: Path) -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    _seed_grinding_world(agent)

    base = _base_status(map_id=ROUTE_2, level=7, event_bits=_bit_hex(EVENT_OAK_GOT_PARCEL))
    agent._memory_turn = 100
    with patch.object(agent, "state", return_value=_wrap_state(base)):
        agent._observation_text(base)

    for step in range(1, 82):
        agent._memory_turn = 100 + step
        in_wild = step in (10, 11, 20)
        st = _base_status(
            map_id=ROUTE_2 if step % 2 == 0 else VIRIDIAN_FOREST,
            map_name="Route 2" if step % 2 == 0 else "Viridian Forest",
            level=12,
            event_bits=_bit_hex(EVENT_OAK_GOT_PARCEL),
            battle=(
                {"kind": "wild", "enemy_species": "Weedle", "enemy_level": 4, "enemy_hp": 12, "enemy_max_hp": 12}
                if in_wild
                else None
            ),
        )
        with patch.object(agent, "state", return_value=_wrap_state(st)):
            agent._observation_text(st)

    assert agent._diagnostics.macro_progress.macro_progress_turn == 100
    assert agent._diagnostics.macro_progress.macro_turns_elapsed == 81
    assert agent._diagnostics.macro_progress.macro_baseline_max_level == 7
    assert agent._diagnostics.macro_progress.macro_wild_battles == 2

    saved_checkpoint = agent.serialize_history()
    assert isinstance(saved_checkpoint.get("macro_progress"), dict)
    json.dumps(saved_checkpoint["macro_progress"])

    restored_cp = _make_agent(HarnessConfig.eval_preset())
    restored_cp.restore_history(saved_checkpoint)
    assert restored_cp._diagnostics.macro_progress.macro_progress_turn == 100
    assert restored_cp._diagnostics.macro_progress.macro_turns_elapsed == 81
    assert restored_cp._diagnostics.macro_progress.macro_baseline_max_level == 7
    assert restored_cp._diagnostics.macro_progress.macro_wild_battles == 2
    assert restored_cp._diagnostics.is_macro_progress_stalled()

    restored_cp._memory_turn = 182
    next_st = _base_status(map_id=ROUTE_2, level=12, event_bits=_bit_hex(EVENT_OAK_GOT_PARCEL))
    with patch.object(restored_cp, "state", return_value=_wrap_state(next_st)):
        obs_after_cp = restored_cp._observation_text(next_st)
    assert "Macro progress: 82 turns since last new map" in obs_after_cp
    assert "party max Lv7 -> Lv12 [+5]; 2 wild battles, 0 trainer battles since then" in obs_after_cp

    mem_path = tmp_path / "pokeblue.sav.memory.json"
    disk_payload = durable_payload(
        saved_checkpoint,
        identity=identity_from_status(next_st, "pokeblue.gb"),
        goal="Explore",
    )
    atomic_write_json(mem_path, disk_payload)
    loaded = load_memory_file(mem_path)
    assert loaded is not None
    restored_disk = _make_agent(HarnessConfig.eval_preset())
    restored_disk.restore_history(history_from_payload(loaded))
    assert restored_disk._diagnostics.macro_progress.macro_progress_turn == 100
    assert restored_disk._diagnostics.macro_progress.macro_turns_elapsed == 81
    assert restored_disk._diagnostics.macro_progress.macro_wild_battles == 2

    legacy_json = {
        "notes": "old save note",
        "memory_turn": 460,
        "world": {
            str(ROUTE_2): {"name": "Route 2", "first_turn": 10, "visits": 5, "connections": {}},
            str(VIRIDIAN_FOREST): {"name": "Viridian Forest", "first_turn": 12, "visits": 5, "connections": {}},
        },
    }
    legacy_agent = _make_agent(HarnessConfig.eval_preset())
    legacy_agent.restore_history(legacy_json)
    assert legacy_agent._diagnostics.macro_progress.macro_progress_turn is None
    assert legacy_agent._diagnostics.macro_progress.macro_turns_elapsed == 0
    assert not legacy_agent._diagnostics.is_macro_progress_stalled()

    legacy_agent._memory_turn = 461
    with patch.object(legacy_agent, "state", return_value=_wrap_state(base)):
        legacy_obs = legacy_agent._observation_text(base)
    assert "Macro progress:" not in legacy_obs
    assert legacy_agent._diagnostics.macro_progress.macro_progress_turn == 461
    assert legacy_agent._diagnostics.macro_progress.macro_turns_elapsed == 0

    legacy_agent._memory_turn = 462
    revisit = _base_status(map_id=VIRIDIAN_FOREST, map_name="Viridian Forest", level=7, event_bits=_bit_hex(EVENT_OAK_GOT_PARCEL))
    with patch.object(legacy_agent, "state", return_value=_wrap_state(revisit)):
        legacy_agent._observation_text(revisit)
    assert legacy_agent._diagnostics.macro_progress.macro_turns_elapsed == 1

    diag = LoopDiagnostics()
    diag.restore({"macro_progress": {"macro_progress_turn": True, "macro_turns_elapsed": -5}})
    assert diag.macro_progress.macro_progress_turn is None


def test_stream_preset_never_emits_macro_progress_telemetry() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    _seed_grinding_world(stream_agent)

    for step in range(MACRO_PROGRESS_STALL_TURNS + 10):
        stream_agent._memory_turn = step + 1
        st = _base_status(
            map_id=ROUTE_2 if step % 2 == 0 else VIRIDIAN_FOREST,
            map_name="Route 2" if step % 2 == 0 else "Viridian Forest",
            level=7 + min(7, step // 10),
        )
        with patch.object(stream_agent, "state", return_value=_wrap_state(st, 2 + (step % 6), 8 + (step % 6))):
            obs = stream_agent._observation_text(st)
        assert "Macro progress:" not in obs
        assert "STALL TELEMETRY:" not in obs
        assert "Nearby untried discovered exits:" not in obs

    assert stream_agent._diagnostics.macro_progress.macro_progress_turn is None


def test_invariant_eval_prompt_tools_and_comparability_hash_unchanged() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="3ec477ce",
        git_dirty=False,
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT_BASE.encode("utf-8")).hexdigest()
        == "5ba754d892b8c7b735cb0c50dd9d26c92b3d24ac4170778b493f10300491fd50"
    )
    assert len(EVAL_TOOLS) == 15
    assert (
        manifest["system_prompt_sha256"]
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        manifest["tool_schemas_sha256"]
        == "cd5e74265a62d2056c73af99469b5646c14677f849ea6982b375b661116b2b0a"
    )
    assert (
        manifest["comparability_hash"]
        == "ab2e9d6186052397aa39cc8753186e284fc034bfbf0c470843cf9d4290e4d888"
    )
