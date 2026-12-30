"""Cross-map route-loop detection: ping-pong, cycles, expiry, persistence."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import (
    ROUTE_LOOP_IDLE_TURNS,
    ROUTE_LOOP_PINGPONG_TRIPS,
    ROUTE_LOOP_PREFIX,
)
from tests.test_gym_agent import make_agent


MAP_A = 60
MAP_B = 61
TILE_A = (16, 11)
TILE_B = (25, 9)
TOWN = 2
CENTER = 41


def _state(
    map_id: int,
    x: int,
    y: int,
    *,
    battle: dict[str, Any] | None = None,
    map_name: str | None = None,
) -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "font_loaded": 0,
            "window_y": 0x90,
            "joy_ignore": 0,
            "walk_counter": 0,
            "status_flags3": 0,
            "status_flags5": 0,
            "status_flags6": 0,
            "status_flags7": 0,
            "movement_flags": 0,
        },
        "status": {
            "game_started": True,
            "battle": battle,
            "map_id": map_id,
            "map_name": map_name or f"map {map_id}",
            "party": [],
            "badges": [],
            "money": 0,
            "exits": [],
            "connections": {},
        },
    }


def _observe(agent, map_id: int, x: int, y: int, **kwargs: Any) -> str:
    state = _state(map_id, x, y, **kwargs)
    with patch.object(agent, "state", return_value=state):
        return agent._observation_text(state["status"])


def _route_line(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith(ROUTE_LOOP_PREFIX):
            return line
    return None


def _cross(agent, map_id: int, tile: tuple[int, int]) -> str:
    agent._turn_counter = int(agent._turn_counter or 0) + 1
    return _observe(agent, map_id, tile[0], tile[1])


def _pingpong(agent, trips: int, *, start: bool = True) -> str:
    text = ""
    if start:
        text = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    for _ in range(trips):
        text = _cross(agent, MAP_B, TILE_B)
        text = _cross(agent, MAP_A, TILE_A)
    return text


def test_pingpong_across_two_maps_fires() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    line = _route_line(text)
    assert line is not None
    assert f"{MAP_A}<->{MAP_B}" in line
    assert f"({TILE_A[0]},{TILE_A[1]})/({TILE_B[0]},{TILE_B[1]})" in line
    assert "no new tiles or exits found during it." in line
    assert "Stop" not in line
    assert "Pick" not in line
    assert len(line.split()) <= 40
    assert agent._route_loop_note is not None
    assert agent._route_loop_note["count"] >= ROUTE_LOOP_PINGPONG_TRIPS


def test_multimap_cycle_fires() -> None:
    agent = make_agent()
    route = [
        (15, (10, 8)),
        (59, (5, 5)),
        (60, (16, 11)),
        (61, (25, 9)),
        (60, (25, 9)),
        (59, (17, 11)),
    ]
    text = _observe(agent, route[0][0], route[0][1][0], route[0][1][1])
    for _ in range(3):
        for map_id, tile in route[1:] + route[:1]:
            text = _cross(agent, map_id, tile)
    line = _route_line(text)
    assert line is not None
    assert "repeated" in line
    assert "15>" in line or "59>" in line
    assert "no new tiles or exits found during it." in line
    assert len(line.split()) <= 40


def test_single_pokecenter_round_trip_does_not_fire() -> None:
    agent = make_agent()
    _observe(agent, TOWN, 23, 25)
    _cross(agent, CENTER, (3, 6))
    text = _cross(agent, TOWN, (23, 25))
    assert _route_line(text) is None
    assert agent._route_loop_note is None
    # A second ordinary visit still stays below the ping-pong threshold.
    _cross(agent, CENTER, (3, 6))
    text = _cross(agent, TOWN, (23, 25))
    assert _route_line(text) is None


def test_stray_floor_tile_does_not_clear_the_route_loop() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    epoch_before = agent._route_epoch
    agent._remember_tile(MAP_A, 4, 4)
    assert agent._route_epoch == epoch_before
    text = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    assert _route_line(text) is not None
    assert agent._route_loop_note is not None


def test_new_map_clears_the_route_loop() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    with patch.object(agent, "emit"):
        agent._update_world({"map_id": 15, "map_name": "Route 4", "game_started": True})
    text = _observe(agent, 15, 10, 8)
    assert _route_line(text) is None
    assert agent._route_loop_note is None


def test_new_warp_clears_the_route_loop() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    src_status = {
        "map_id": MAP_A,
        "exits": [{"x": 3, "y": 3, "to": "elsewhere"}],
    }
    with patch.object(agent, "_status", return_value={"map_id": 99}), patch.object(
        agent, "_wait_warp_settle", return_value=(99, 1, 1, "elsewhere")
    ), patch.object(agent, "_source_warp_tile", return_value=(3, 3)):
        agent._record_taken_warp(src_status, (3, 3), None)
    text = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    assert _route_line(text) is None
    assert agent._route_loop_note is None
    assert f"{MAP_A},3,3" in agent._warps


def test_battle_holds_the_route_loop_line() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    battle = {
        "kind": "wild",
        "enemy_species": "ZUBAT",
        "enemy_level": 8,
        "enemy_hp": 16,
        "enemy_max_hp": 16,
        "my": {"species": "SQUIRTLE", "hp": 18, "max_hp": 18, "moves": []},
    }
    held = [
        _observe(agent, MAP_A, TILE_A[0], TILE_A[1], battle=battle) for _ in range(8)
    ]
    assert all(_route_line(item) is not None for item in held)
    assert agent._route_loop_note is not None
    assert agent._route_loop_note["idle"] == 0


def test_leaving_the_cycle_maps_clears_the_line() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    # Seed the destination as already visited so this is a leave, not a discovery.
    agent._world[15] = {"name": "Route 4", "first_turn": 1, "visits": 1, "connections": {}}
    agent._tiles[15] = {(10, 8)}
    text = _cross(agent, 15, (10, 8))
    assert _route_line(text) is None
    assert agent._route_loop_note is None


def test_idle_settled_turns_expire_the_line() -> None:
    agent = make_agent()
    text = _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    for i in range(ROUTE_LOOP_IDLE_TURNS - 1):
        held = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
        assert _route_line(held) is not None, i
        assert agent._route_loop_note is not None
        assert agent._route_loop_note["idle"] == i + 1
    last = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    assert _route_line(last) is None
    assert agent._route_loop_note is None
    # Old crossings must not revive the line without a new cycle crossing.
    revived = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    assert _route_line(revived) is None


def test_replay_production_like_bounce_and_commute() -> None:
    bounce = make_agent()
    text = _observe(bounce, MAP_A, TILE_A[0], TILE_A[1])
    fired_at = None
    crossings = 0
    for i in range(167):
        text = _cross(bounce, MAP_B, TILE_B)
        crossings += 1
        text = _cross(bounce, MAP_A, TILE_A)
        crossings += 1
        if fired_at is None and _route_line(text) is not None:
            fired_at = crossings
    assert fired_at is not None
    assert fired_at <= 8
    assert _route_line(text) is not None
    assert bounce._route_loop_note is not None
    assert bounce._route_loop_note["count"] >= 4

    commute = make_agent()
    path = [
        (15, (20, 4)),
        (59, (14, 34)),
        (60, (5, 5)),
        (61, (23, 7)),
        (60, (23, 7)),
        (59, (5, 5)),
        (15, (20, 4)),
    ]
    text = _observe(commute, path[0][0], path[0][1][0], path[0][1][1])
    fired_at = None
    mid_cycle_missing = 0
    for lap in range(60):
        for map_id, tile in path[1:]:
            text = _cross(commute, map_id, tile)
            if fired_at is None and _route_line(text) is not None:
                fired_at = lap + 1
            elif fired_at is not None and _route_line(text) is None:
                mid_cycle_missing += 1
    assert fired_at is not None
    assert fired_at <= 3
    assert mid_cycle_missing == 0
    line = _route_line(text)
    assert line is not None
    assert "no new tiles or exits found during it." in line


def test_route_loop_round_trips_and_old_file_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    text = _pingpong(first, ROUTE_LOOP_PINGPONG_TRIPS)
    assert _route_line(text) is not None
    snapshot = first.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._map_transitions == first._map_transitions
    assert restored._route_loop_note == first._route_loop_note
    assert restored._route_epoch == first._route_epoch

    first._durable_memory_applied = True
    state = _state(MAP_A, TILE_A[0], TILE_A[1])
    state["status"].update(
        {
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
        }
    )
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])
    saved = load_memory_file(path)
    assert saved is not None
    assert saved["map_transitions"]
    assert saved["route_loop"]["note"]["line"].startswith(ROUTE_LOOP_PREFIX)

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._map_transitions == first._map_transitions
    assert restarted._route_loop_note is not None

    old_path = tmp_path / "old.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(old_path))
    atomic_write_json(
        old_path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "ladders in Mt Moon",
            "walls": {},
            "world": {},
            "warps": {},
            "tiles": {},
            "failed_gotos": [],
            "meta": {},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(old_path)
    assert loaded is not None
    assert "map_transitions" not in loaded
    assert "route_loop" not in loaded

    old = make_agent()
    old._prepare_durable_memory()
    with patch.object(old, "state", return_value=state), patch.object(
        old, "emit"
    ), patch.object(old, "save_state", return_value={}):
        old._maybe_restore_durable_memory(state)
    assert old._notes == "ladders in Mt Moon"
    assert old._map_transitions == []
    assert old._route_loop_note is None
    text = _observe(old, MAP_A, TILE_A[0], TILE_A[1])
    assert _route_line(text) is None


def _seed_known_warp(
    agent, src_map: int, src_tile: tuple[int, int], dst_map: int, dst_tile: tuple[int, int]
) -> None:
    agent._warps[f"{src_map},{src_tile[0]},{src_tile[1]}"] = {
        "map_id": dst_map,
        "x": dst_tile[0],
        "y": dst_tile[1],
        "name": f"map {dst_map}",
    }
    agent._tiles.setdefault(src_map, set()).add(src_tile)
    agent._tiles.setdefault(dst_map, set()).add(dst_tile)
    agent._world.setdefault(
        src_map, {"name": f"map {src_map}", "first_turn": 1, "visits": 1, "connections": {}}
    )
    agent._world.setdefault(
        dst_map, {"name": f"map {dst_map}", "first_turn": 1, "visits": 1, "connections": {}}
    )


def _settle_warp(
    agent, src_map: int, src_tile: tuple[int, int], dst_map: int, dst_tile: tuple[int, int]
) -> None:
    _seed_known_warp(agent, src_map, src_tile, dst_map, dst_tile)
    src_status = {"map_id": src_map, "exits": [{"x": src_tile[0], "y": src_tile[1]}]}
    with patch.object(agent, "_status", return_value={"map_id": dst_map}), patch.object(
        agent, "_wait_warp_settle", return_value=(dst_map, dst_tile[0], dst_tile[1], f"map {dst_map}")
    ), patch.object(agent, "_source_warp_tile", return_value=src_tile):
        agent._record_taken_warp(src_status, src_tile, None)


def test_batched_press_round_trip_records_both_crossings() -> None:
    agent = make_agent()
    _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    text = ""
    for _ in range(ROUTE_LOOP_PINGPONG_TRIPS):
        _settle_warp(agent, MAP_A, TILE_A, MAP_B, TILE_B)
        _settle_warp(agent, MAP_B, TILE_B, MAP_A, TILE_A)
        # One press batch can leave the player on the original map.
        text = _observe(agent, MAP_A, TILE_A[0], TILE_A[1])
    assert len(agent._map_transitions) >= ROUTE_LOOP_PINGPONG_TRIPS * 2
    line = _route_line(text)
    assert line is not None
    assert f"{MAP_A}<->{MAP_B}" in line


def test_mixed_stairs_do_not_attribute_the_combined_count_to_one_exit() -> None:
    agent = make_agent()
    stair_a = ((16, 11), (25, 9))
    stair_b = ((5, 5), (7, 7))
    _observe(agent, MAP_A, stair_a[0][0], stair_a[0][1])
    text = ""
    for src, dst in (stair_a, stair_a, stair_b, stair_b):
        _settle_warp(agent, MAP_A, src, MAP_B, dst)
        text = _observe(agent, MAP_B, dst[0], dst[1])
        _settle_warp(agent, MAP_B, dst, MAP_A, src)
        text = _observe(agent, MAP_A, src[0], src[1])
    line = _route_line(text)
    assert line is not None
    assert f"{MAP_A}<->{MAP_B}" in line
    assert "via" not in line
    assert "(16,11)/(25,9)" not in line
    assert "(5,5)/(7,7)" not in line


def test_clear_durable_fields_drops_route_loop() -> None:
    agent = make_agent()
    _pingpong(agent, ROUTE_LOOP_PINGPONG_TRIPS)
    assert agent._map_transitions
    agent._clear_durable_fields()
    assert agent._map_transitions == []
    assert agent._route_loop_note is None
    assert agent._route_epoch == 0
