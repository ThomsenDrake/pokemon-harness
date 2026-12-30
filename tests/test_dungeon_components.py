"""Unit tests for observed map component routing and branch untried-exit summaries (H5)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.actions import NavigationController, NavigationEnv
from harness.actions.pathfinding import reachable_tiles_with_status
from harness.config import HarnessConfig
from harness.durable_memory import (
    atomic_write_json,
    durable_payload,
    history_from_payload,
    live_memory_path,
    load_memory_file,
)
from harness.examples.gym_agent import GymAgent
from harness.memory import ObservedComponent, WorldMemory, parse_map_components
from harness.runtime.autoplay import WINDOW_HIDDEN_Y


def _make_agent(config: HarnessConfig | None = None) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _dungeon_status(
    map_id: int,
    map_name: str,
    *,
    width: int = 12,
    height: int = 8,
    impassable: list[list[int]] | None = None,
    exits: list[dict[str, Any]] | None = None,
    connections: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "game_started": True,
        "battle": None,
        "map_id": map_id,
        "map_name": map_name,
        "party": [],
        "badges": [],
        "money": 0,
        "exits": exits or [],
        "connections": connections or {},
        "collision": {
            "width": width,
            "height": height,
            "impassable": impassable or [],
            "hops": [],
            "pair_edges": [],
        },
        "objects": [],
        "bg_objects": [],
    }


def _state_for(status: dict[str, Any], x: int, y: int) -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "facing": 0x00,
            "walk_counter": 0,
            "joy_ignore": 0,
            "status_flags3": 0,
            "status_flags5": 0,
            "status_flags6": 0,
            "status_flags7": 0,
            "movement_flags": 0,
            "font_loaded": 0,
            "window_y": WINDOW_HIDDEN_Y,
        },
        "status": status,
    }


def test_disconnected_dungeon_pockets_block_impossible_intermediate_routes_and_find_valid_multifloor_route() -> None:
    world = WorldMemory()
    world.world[59] = {"name": "Mt Moon 1F", "first_turn": 1, "visits": 2, "connections": {}}
    world.world[60] = {"name": "Mt Moon B1F", "first_turn": 2, "visits": 2, "connections": {}}
    world.world[61] = {"name": "Mt Moon B2F", "first_turn": 3, "visits": 2, "connections": {}}
    world.world[65] = {"name": "Route 4", "first_turn": 4, "visits": 1, "connections": {}}

    world.record_component(59, warps={(17, 11), (23, 3)}, complete=True)
    world.record_component(60, warps={(17, 11), (13, 27)}, complete=True)
    world.record_component(60, warps={(23, 3), (21, 17)}, complete=True)
    world.record_component(61, warps={(15, 27)}, complete=True)
    world.record_component(61, warps={(21, 17), (27, 3)}, complete=True)

    assert len(world.map_components[60]) == 2
    assert len(world.map_components[61]) == 2

    world.record_warp(61, 15, 27, 60, 13, 27, "Mt Moon B1F")
    world.record_warp(60, 13, 27, 61, 15, 27, "Mt Moon B2F")
    world.record_warp(60, 17, 11, 59, 17, 11, "Mt Moon 1F")
    world.record_warp(59, 17, 11, 60, 17, 11, "Mt Moon B1F")
    world.record_warp(59, 23, 3, 60, 23, 3, "Mt Moon B1F")
    world.record_warp(60, 23, 3, 59, 23, 3, "Mt Moon 1F")
    world.record_warp(60, 21, 17, 61, 21, 17, "Mt Moon B2F")
    world.record_warp(61, 21, 17, 60, 21, 17, "Mt Moon B1F")
    world.record_warp(61, 27, 3, 65, 18, 5, "Route 4")

    route = world.find_discovered_route(61, 65, start_pos=(15, 27))
    assert route is not None
    assert [(h["from_map"], h["x"], h["y"], h["to_map"]) for h in route] == [
        (61, 15, 27, 60),
        (60, 17, 11, 59),
        (59, 23, 3, 60),
        (60, 21, 17, 61),
        (61, 27, 3, 65),
    ]

    del world.warps["59,23,3"]
    assert world.find_discovered_route(61, 65, start_pos=(15, 27)) is None
    reachable = {mid for mid, _ in world.reachable_discovered_maps(61, start_pos=(15, 27))}
    assert 65 not in reachable
    assert {59, 60, 61} <= reachable


def test_disconnected_outdoor_route_connection_arrival_enforces_component() -> None:
    world = WorldMemory()
    world.record_connection(1, "north", 13, "Route 2", src_name="Viridian City")
    world.record_connection(13, "north", 2, "Pewter City", src_name="Route 2")
    world.record_warp(13, 15, 9, 197, 2, 7, "Digletts Cave")

    world.record_component(13, warps={(3, 11)}, connections={"south", "north"}, complete=True)
    world.record_component(13, warps={(15, 9)}, connections=set(), complete=True)

    assert world.find_discovered_route(1, 2) is not None
    assert world.find_discovered_route(1, 197) is None


def test_observe_current_component_records_separate_pockets_and_merges_when_opened() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    wall_col = [[5, y] for y in range(8)]
    exits = [
        {"x": 1, "y": 1, "to": "Mt Moon 1F"},
        {"x": 3, "y": 6, "to": "Mt Moon B2F"},
        {"x": 8, "y": 1, "to": "Mt Moon 1F"},
        {"x": 10, "y": 6, "to": "Mt Moon B2F"},
    ]
    split_status = _dungeon_status(60, "Mt Moon B1F", impassable=wall_col, exits=exits)

    with patch.object(agent, "state", return_value=_state_for(split_status, 1, 2)):
        agent._observation_text(split_status)
    with patch.object(agent, "state", return_value=_state_for(split_status, 8, 2)):
        agent._observation_text(split_status)

    comps = agent._map_components[60]
    assert len(comps) == 2
    assert {frozenset(c.warps) for c in comps} == {
        frozenset({(1, 1), (3, 6)}),
        frozenset({(8, 1), (10, 6)}),
    }
    assert all(c.complete for c in comps)

    opened_wall = [[5, y] for y in range(8) if y != 3]
    opened_status = _dungeon_status(60, "Mt Moon B1F", impassable=opened_wall, exits=exits)
    with patch.object(agent, "state", return_value=_state_for(opened_status, 1, 2)):
        agent._observation_text(opened_status)

    merged = agent._map_components[60]
    assert len(merged) == 1
    assert merged[0].warps == {(1, 1), (3, 6), (8, 1), (10, 6)}
    assert merged[0].complete is True


def test_component_union_merge_completeness_semantics() -> None:
    world = WorldMemory()
    assert world.record_component(60, warps={(1, 1), (2, 2)}, complete=False) is True
    assert world.record_component(60, warps={(2, 2), (3, 3)}, complete=False) is True
    assert len(world.map_components[60]) == 1
    assert world.map_components[60][0].warps == {(1, 1), (2, 2), (3, 3)}
    assert world.map_components[60][0].complete is False

    assert world.record_component(60, warps={(1, 1), (2, 2), (3, 3)}, complete=True) is True
    assert world.map_components[60][0].complete is True

    assert world.record_component(60, warps={(1, 1)}, complete=False) is False
    assert world.map_components[60][0].complete is True

    assert world.record_component(60, warps={(3, 3), (4, 4)}, complete=False) is True
    assert world.map_components[60][0].warps == {(1, 1), (2, 2), (3, 3), (4, 4)}
    assert world.map_components[60][0].complete is False


def test_legacy_fallback_when_intermediate_map_has_no_component_data() -> None:
    world = WorldMemory()
    world.record_warp(59, 17, 11, 60, 17, 11, "Mt Moon B1F")
    world.record_warp(60, 21, 17, 61, 21, 17, "Mt Moon B2F")

    route = world.find_discovered_route(59, 61, start_pos=(17, 11))
    assert route is not None
    assert [h["to_map"] for h in route] == [60, 61]

    world.record_component(60, warps={(1, 1), (2, 2)}, complete=True)
    route_unrecorded_landing = world.find_discovered_route(59, 61, start_pos=(17, 11))
    assert route_unrecorded_landing is not None
    assert [h["to_map"] for h in route_unrecorded_landing] == [60, 61]


def test_two_pass_bfs_verified_first_preserved_with_component_filtering() -> None:
    world = WorldMemory()
    world.record_component(60, warps={(17, 11), (13, 27)}, complete=True)
    world.record_component(60, warps={(23, 3)}, complete=True)
    world.record_component(61, warps={(15, 27), (25, 9)}, complete=True)

    world.record_warp(60, 17, 11, 59, 17, 11, "Mt Moon 1F", inferred_return=True)
    world.record_warp(60, 23, 3, 59, 23, 3, "Mt Moon 1F")

    fallback = world.find_discovered_route(60, 59, start_pos=(17, 11))
    assert fallback is not None
    assert len(fallback) == 1
    assert (fallback[0]["x"], fallback[0]["y"]) == (17, 11)

    world.record_warp(60, 13, 27, 61, 15, 27, "Mt Moon B2F")
    world.record_warp(61, 25, 9, 59, 5, 5, "Mt Moon 1F")

    verified = world.find_discovered_route(60, 59, start_pos=(17, 11))
    assert verified is not None
    assert [(h["from_map"], h["x"], h["y"], h["to_map"]) for h in verified] == [
        (60, 13, 27, 61),
        (61, 25, 9, 59),
    ]


def test_branch_untried_exit_annotations_dead_end_untried_soundness_and_stream_gate() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    world = agent._world_memory

    world.record_warp(59, 1, 1, 60, 17, 11, "Mt Moon B1F")
    world.record_warp(60, 17, 11, 59, 1, 1, "Mt Moon 1F")
    world.record_warp(60, 13, 27, 61, 15, 27, "Mt Moon B2F")
    world.record_warp(61, 15, 27, 60, 13, 27, "Mt Moon B1F", inferred_return=True)

    world.record_warp(59, 3, 1, 60, 23, 3, "Mt Moon B1F")
    world.record_warp(60, 23, 3, 59, 3, 1, "Mt Moon 1F", inferred_return=True)

    world.record_warp(59, 5, 1, 60, 5, 5, "Mt Moon B1F")
    world.record_warp(60, 5, 5, 59, 5, 1, "Mt Moon 1F")

    world.record_warp(59, 7, 1, 60, 9, 5, "Mt Moon B1F")
    world.record_warp(60, 9, 5, 59, 7, 1, "Mt Moon 1F")
    world.record_warp(60, 9, 7, 62, 2, 2, "Mt Moon B2F Secret")

    world.record_warp(59, 9, 1, 4, 18, 5, "Route 4", inferred_return=True)

    world.record_component(60, warps={(17, 11), (13, 27)}, complete=True)
    world.record_component(61, warps={(15, 27)}, complete=True)
    world.record_component(60, warps={(23, 3), (21, 17)}, connections={"east"}, complete=True)
    world.record_component(60, warps={(5, 5)}, complete=False)
    world.record_component(60, warps={(9, 5), (9, 7)}, complete=True)

    exits = [
        {"x": 1, "y": 1, "to": "Mt Moon B1F"},
        {"x": 3, "y": 1, "to": "Mt Moon B1F"},
        {"x": 5, "y": 1, "to": "Mt Moon B1F"},
        {"x": 7, "y": 1, "to": "Mt Moon B1F"},
        {"x": 9, "y": 1, "to": "Route 4"},
    ]
    status = _dungeon_status(59, "Mt Moon 1F", width=12, height=6, exits=exits)
    with patch.object(agent, "state", return_value=_state_for(status, 2, 3)):
        obs = agent._observation_text(status)

    exits_line = obs.split("EXITS on this map: ", 1)[1].splitlines()[0]
    assert (
        "(1,1) -> Mt Moon B1F reachable used, leads to Mt Moon B1F (17,11) "
        "[0 untried exits found in that branch]"
    ) in exits_line
    assert (
        "(3,1) -> Mt Moon B1F reachable used, leads to Mt Moon B1F (23,3) "
        "[2 untried exits in that branch]"
    ) in exits_line
    assert "(5,1) -> Mt Moon B1F reachable used, leads to Mt Moon B1F (5,5);" in exits_line
    assert "(7,1) -> Mt Moon B1F reachable used, leads to Mt Moon B1F (9,5);" in exits_line
    assert (
        "(9,1) -> Route 4 reachable leads back to Route 4 (18,5) [arrived from here]"
    ) in exits_line
    assert "[arrived from here] [" not in exits_line

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    stream_agent._world_memory.restore(world.serialize())
    with patch.object(stream_agent, "state", return_value=_state_for(status, 2, 3)):
        stream_obs = stream_agent._observation_text(status)
    assert "untried exit" not in stream_obs


def test_truncated_bfs_marks_component_incomplete_and_suppresses_zero_untried_tag() -> None:
    tiles, complete = reachable_tiles_with_status(
        (0, 0), set(), bounds=(10, 10), max_nodes=5
    )
    assert len(tiles) == 5
    assert complete is False

    full_tiles, full_complete = reachable_tiles_with_status(
        (0, 0), set(), bounds=(3, 3), max_nodes=9
    )
    assert len(full_tiles) == 9
    assert full_complete is True

    agent = _make_agent(HarnessConfig.eval_preset())
    agent._nav._reach_max_nodes = 4
    b1f = _dungeon_status(
        60,
        "Mt Moon B1F",
        width=10,
        height=10,
        exits=[{"x": 1, "y": 1, "to": "Mt Moon 1F"}, {"x": 8, "y": 8, "to": "Mt Moon B2F"}],
    )
    with patch.object(agent, "state", return_value=_state_for(b1f, 1, 1)):
        agent._observation_text(b1f)

    assert len(agent._map_components[60]) == 1
    assert agent._map_components[60][0].warps == {(1, 1)}
    assert agent._map_components[60][0].complete is False

    agent._world_memory.record_warp(59, 1, 1, 60, 1, 1, "Mt Moon B1F")
    agent._world_memory.record_warp(60, 1, 1, 59, 1, 1, "Mt Moon 1F")
    assert agent._world_memory.branch_untried_tag(59, 1, 1) == ""


def test_branch_summary_counts_singular_exit_and_ignores_loopback_to_current_component() -> None:
    world = WorldMemory()
    world.record_component(59, warps={(1, 1), (2, 1), (9, 9)}, complete=True)
    world.record_component(60, warps={(1, 1), (2, 1)}, complete=True)
    world.record_warp(59, 1, 1, 60, 1, 1, "Mt Moon B1F")
    world.record_warp(60, 1, 1, 59, 1, 1, "Mt Moon 1F")
    world.record_warp(60, 2, 1, 59, 2, 1, "Mt Moon 1F")

    assert world.branch_untried_tag(59, 1, 1) == " [0 untried exits found in that branch]"

    world.record_component(60, warps={(1, 1), (2, 1), (4, 4)}, complete=True)
    assert world.branch_untried_tag(59, 1, 1) == " [1 untried exit in that branch]"


def test_durable_memory_round_trip_legacy_load_and_live_component_merge(
    tmp_path: Path,
) -> None:
    identity = {
        "player_name": "RED",
        "player_id": 77,
        "play_time": "2:00",
        "play_minutes": 120,
        "rom": "pokeblue",
    }
    mem = WorldMemory()
    mem.record_component(60, warps={(17, 11), (13, 27)}, complete=True)
    mem.record_component(60, warps={(23, 3)}, connections={"south"}, complete=False)

    payload = durable_payload(mem.serialize(), identity=identity, goal="Clear Mt Moon")
    path = tmp_path / "pokeblue.sav.memory.json"
    atomic_write_json(path, payload)

    loaded = load_memory_file(path)
    assert loaded is not None
    restored = WorldMemory()
    restored.restore(history_from_payload(loaded))
    assert restored.map_components == mem.map_components

    legacy_payload = dict(loaded)
    legacy_payload.pop("map_components", None)
    legacy_mem = WorldMemory()
    legacy_mem.restore(history_from_payload(legacy_payload))
    assert legacy_mem.map_components == {}

    live_payload = dict(payload)
    live_payload["play_time"] = "2:15"
    live_payload["play_minutes"] = 135
    live_payload["map_components"] = {
        "60": [
            {"warps": [[23, 3], [21, 17]], "connections": ["south"], "complete": True},
        ],
        "61": [
            {"warps": [[15, 27]], "connections": [], "complete": True},
        ],
    }
    atomic_write_json(live_memory_path(path), live_payload)

    report = restored.merge_live_warps(loaded, identity, path)
    assert report["components_added_from_live"] == 2
    assert len(restored.map_components[60]) == 2
    pocket_b = restored.component_for_token(60, ("warp", 23, 3))
    assert pocket_b == ObservedComponent(
        warps={(23, 3), (21, 17)}, connections={"south"}, complete=True
    )
    assert restored.component_for_token(61, ("warp", 15, 27)) == ObservedComponent(
        warps={(15, 27)}, connections=set(), complete=True
    )

    assert parse_map_components(
        {
            "bad": [],
            "60": [
                {"warps": [[True, 1], [-1, 2], [4, 5]], "connections": ["NORTH", "bogus"], "complete": True},
                {"warps": [], "connections": []},
            ],
        }
    ) == {60: [ObservedComponent(warps={(4, 5)}, connections={"north"}, complete=True)]}


def test_tool_travel_to_uses_intermediate_observed_components() -> None:
    world = WorldMemory()
    world.world[59] = {"name": "Mt Moon 1F", "first_turn": 1, "visits": 1, "connections": {}}
    world.world[60] = {"name": "Mt Moon B1F", "first_turn": 2, "visits": 2, "connections": {}}
    world.world[61] = {"name": "Mt Moon B2F", "first_turn": 3, "visits": 1, "connections": {}}
    world.record_warp(59, 1, 1, 60, 1, 1, "Mt Moon B1F")
    world.record_warp(60, 9, 1, 61, 1, 1, "Mt Moon B2F")
    world.record_component(60, warps={(1, 1)}, complete=True)
    world.record_component(60, warps={(9, 1)}, complete=True)

    status = _dungeon_status(
        59, "Mt Moon 1F", width=6, height=6, exits=[{"x": 1, "y": 1, "to": "Mt Moon B1F"}]
    )
    state = _state_for(status, 2, 2)
    nav = NavigationController(
        world,
        NavigationEnv(
            state=lambda: state,
            status=lambda: status,
            press=lambda _b: None,
            sequence=lambda _s: None,
            should_stop=lambda: False,
            rom_oracle_nav=lambda: False,
        ),
    )

    res = nav.tool_travel_to("Mt Moon B2F")
    assert res["ok"] is False
    assert "no discovered route" in res["error"]
    assert "Mt Moon B2F" not in res["discovered_maps"]


def test_one_way_ledge_separates_upper_and_lower_pockets_for_routing_and_branch_summary() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    ledge_row = [[x, 3] for x in range(8)] + [[7, y] for y in range(3)]
    hops = [{"x": 2, "y": 2, "dir": "DOWN", "land_x": 2, "land_y": 4}]
    route4_status = _dungeon_status(
        15,
        "Route 4",
        width=8,
        height=7,
        impassable=ledge_row,
        exits=[
            {"x": 1, "y": 1, "to": "Mt Moon B2F"},
            {"x": 5, "y": 1, "to": "Mt Moon Side Cave"},
            {"x": 1, "y": 5, "to": "Lower Shack"},
        ],
        connections={"east": "Cerulean City"},
    )
    route4_status["collision"]["hops"] = hops

    with patch.object(agent, "state", return_value=_state_for(route4_status, 1, 2)):
        agent._observation_text(route4_status)
    with patch.object(agent, "state", return_value=_state_for(route4_status, 4, 5)):
        agent._observation_text(route4_status)

    comps = agent._map_components[15]
    assert len(comps) == 2
    upper = agent._world_memory.component_for_token(15, ("warp", 1, 1))
    lower = agent._world_memory.component_for_token(15, ("conn", "east"))
    assert upper is not None and lower is not None and upper is not lower
    assert upper.warps == {(1, 1), (5, 1)}
    assert upper.connections == set()
    assert upper.one_way_tokens == frozenset({("conn", "east"), ("warp", 1, 5)})
    assert upper.complete is True
    assert lower.warps == {(1, 5)}
    assert lower.connections == {"east"}
    assert lower.one_way_tokens == frozenset()
    assert lower.complete is True

    world = agent._world_memory
    world.record_warp(61, 27, 3, 15, 1, 1, "Route 4")
    world.record_warp(15, 1, 1, 61, 27, 3, "Mt Moon B2F")
    world.record_connection(15, "east", 3, "Cerulean City", src_name="Route 4")
    world.record_warp(70, 2, 2, 15, 1, 5, "Route 4")
    world.record_warp(15, 1, 5, 70, 2, 2, "Lower Shack")
    world.record_component(3, connections={"west"}, complete=True)
    world.record_component(70, warps={(2, 2)}, complete=True)

    down_route = world.find_discovered_route(61, 3, start_pos=(27, 3))
    assert down_route is not None
    assert [(h["kind"], h["from_map"], h["to_map"]) for h in down_route] == [
        ("warp", 61, 15),
        ("connection", 15, 3),
    ]

    assert world.find_discovered_route(3, 61) is None

    assert world.branch_untried_tag(70, 2, 2) == " [0 untried exits found in that branch]"
    assert world.branch_untried_tag(61, 27, 3) == " [1 untried exit in that branch]"


def test_durable_memory_round_trip_and_live_merge_with_one_way_tokens(
    tmp_path: Path,
) -> None:
    identity = {
        "player_name": "RED",
        "player_id": 77,
        "play_time": "2:00",
        "play_minutes": 120,
        "rom": "pokeblue",
    }
    mem = WorldMemory()
    mem.record_component(
        15,
        warps={(1, 1)},
        one_way_tokens={("conn", "east"), ("warp", 1, 5)},
        complete=True,
    )
    mem.record_component(15, warps={(1, 5)}, connections={"east"}, complete=True)

    payload = durable_payload(mem.serialize(), identity=identity, goal="Reach Cerulean")
    path = tmp_path / "pokeblue.sav.memory.json"
    atomic_write_json(path, payload)

    loaded = load_memory_file(path)
    assert loaded is not None
    restored = WorldMemory()
    restored.restore(history_from_payload(loaded))
    assert restored.map_components == mem.map_components

    legacy_loaded = json.loads(json.dumps(loaded))
    for row in legacy_loaded["map_components"]["15"]:
        row.pop("one_way_tokens", None)
    legacy_restored = WorldMemory()
    legacy_restored.restore(history_from_payload(legacy_loaded))
    upper_legacy = legacy_restored.component_for_token(15, ("warp", 1, 1))
    assert upper_legacy is not None
    assert upper_legacy.one_way_tokens == frozenset()

    live_payload = json.loads(json.dumps(legacy_loaded))
    live_payload["play_time"] = "2:15"
    live_payload["play_minutes"] = 135
    live_payload["map_components"]["15"] = [
        {
            "warps": [[1, 1]],
            "connections": [],
            "one_way_tokens": [["conn", "east"], ["warp", True, 2], ["bad", 1]],
            "complete": True,
        }
    ]
    atomic_write_json(live_memory_path(path), live_payload)
    report = legacy_restored.merge_live_warps(legacy_loaded, identity, path)
    assert report["components_added_from_live"] == 1
    merged_upper = legacy_restored.component_for_token(15, ("warp", 1, 1))
    assert merged_upper == ObservedComponent(
        warps={(1, 1)},
        connections=set(),
        complete=True,
        one_way_tokens=frozenset({("conn", "east")}),
    )


def test_reentering_src_map_via_connection_without_land_tile_enforces_component() -> None:
    world = WorldMemory()
    world.record_connection(13, "north", 2, "Pewter City", src_name="Route 2")
    world.record_warp(13, 15, 9, 197, 2, 7, "Digletts Cave")
    world.record_component(13, warps={(3, 11)}, connections={"north"}, complete=True)
    world.record_component(13, warps={(15, 9)}, connections=set(), complete=True)
    world.record_component(2, connections={"south"}, complete=True)

    status = _dungeon_status(
        13,
        "Route 2",
        width=20,
        height=12,
        impassable=[[10, y] for y in range(12)],
        exits=[{"x": 3, "y": 11, "to": "Forest"}, {"x": 15, "y": 9, "to": "Digletts Cave"}],
        connections={"north": "Pewter City"},
    )
    state = _state_for(status, 3, 5)
    nav = NavigationController(
        world,
        NavigationEnv(
            state=lambda: state,
            status=lambda: status,
            press=lambda _b: None,
            sequence=lambda _s: None,
            should_stop=lambda: False,
            rom_oracle_nav=lambda: False,
        ),
    )
    can_reach = nav._current_map_reachability_filter(status, 13)
    assert world.find_discovered_route(13, 197, start_pos=(3, 5), can_reach_exit=can_reach) is None
    reachable = {
        mid
        for mid, _ in world.reachable_discovered_maps(
            13, start_pos=(3, 5), can_reach_exit=can_reach
        )
    }
    assert 197 not in reachable


def test_branch_summary_explores_asymmetric_return_warp_into_different_pocket_of_src_map() -> None:
    world = WorldMemory()
    world.record_component(3, warps={(27, 11)}, complete=True)
    world.record_component(3, warps={(27, 9)}, connections={"south"}, complete=True)
    world.record_component(62, warps={(2, 7)}, complete=True)

    world.record_warp(3, 27, 11, 62, 2, 7, "Cerulean Trashed House")
    world.record_warp(62, 2, 7, 3, 27, 9, "Cerulean City")
    world.record_warp(3, 27, 9, 62, 2, 7, "Cerulean Trashed House", inferred_return=True)

    assert world.branch_untried_tag(3, 27, 11) == " [1 untried exit in that branch]"
