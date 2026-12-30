"""Standalone unit tests for harness/memory/world.py (WorldMemory)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, live_memory_path
from harness.examples.gym_agent import GymAgent
from harness.memory import (
    MAX_FAILED_GOTOS,
    WorldMemory,
    destination_from_hops,
    encode_failed_gotos,
    encode_object_blockers,
    encode_tiles,
    failed_goto_age,
    parse_failed_gotos,
    parse_object_blockers,
    parse_pending_goto,
    parse_tiles,
    parse_walls,
    parse_warps,
    purge_boxed_tiles,
)


def test_update_world_discovers_maps_emits_and_skips_pregame() -> None:
    emitted: list[tuple[str, dict[str, Any]]] = []
    discoveries = 0
    dirty = 0

    def on_discovery() -> None:
        nonlocal discoveries
        discoveries += 1

    def on_dirty() -> None:
        nonlocal dirty
        dirty += 1

    mem = WorldMemory(on_dirty=on_dirty)

    assert not mem.update_world(
        {"map_id": 0, "map_name": "Title", "game_started": False},
        turn_counter=1,
        on_discovery=on_discovery,
        emit=lambda kind, payload: emitted.append((kind, payload)),
    )
    assert mem.world == {}
    assert emitted == []
    assert discoveries == 0
    assert dirty == 0

    assert mem.update_world(
        {
            "map_id": 0,
            "map_name": "Pallet Town",
            "game_started": True,
            "connections": {"north": "Route 1"},
        },
        turn_counter=3,
        on_discovery=on_discovery,
        emit=lambda kind, payload: emitted.append((kind, payload)),
    )
    assert not mem.update_world(
        {
            "map_id": 0,
            "map_name": "Pallet Town",
            "game_started": True,
            "connections": {"south": "Route 21"},
        },
        turn_counter=4,
        on_discovery=on_discovery,
        emit=lambda kind, payload: emitted.append((kind, payload)),
    )
    assert discoveries == 1
    assert dirty == 2
    assert len(emitted) == 1
    assert emitted[0] == (
        "world_update",
        {
            "map_id": 0,
            "name": "Pallet Town",
            "discovered_turn": 3,
            "known_maps": 1,
        },
    )
    assert mem.world[0]["visits"] == 2
    assert mem.world[0]["connections"] == {"north": "Route 1", "south": "Route 21"}


def test_discovered_topology_stays_strictly_observed() -> None:
    mem = WorldMemory()
    mem.update_world(
        {
            "map_id": 0,
            "map_name": "Pallet Town",
            "connections": {"north": "Route 1"},
        },
        turn_counter=1,
    )
    mem.update_world(
        {"map_id": 37, "map_name": "Reds House 1F"},
        turn_counter=2,
    )
    mem.remember_tile(0, 5, 6)
    mem.remember_tile(0, 5, 7)
    mem.record_warp(0, 5, 5, 37, 2, 7, "Reds House 1F")
    mem.record_warp(37, 2, 7, 0, 5, 6, "Pallet Town")

    assert mem.visited_map_ids() == {0, 37}
    assert mem.discovered_connections(0) == {"north": "Route 1"}
    assert mem.discovered_connections(99) == {}
    assert mem.discovered_warps_from(0) == {
        (5, 5): {"map_id": 37, "x": 2, "y": 7, "name": "Reds House 1F"}
    }

    topo = mem.discovered_topology()
    assert set(topo["maps"]) == {0, 37}
    assert topo["maps"][0]["explored_tiles"] == 2
    assert topo["maps"][0]["connections"] == {"north": "Route 1"}
    assert (5, 5) in topo["maps"][0]["warps"]
    assert "0,5,5" in topo["warps"]

    formatted = mem.format_visited_maps(
        {
            "map_id": 0,
            "map_name": "Pallet Town",
            "connections": {"north": "Route 1"},
            "exits": [{"x": 5, "y": 5, "to": "Reds House 1F"}],
        }
    )
    assert formatted == "VISITED MAPS: 2 maps; nearby: Pallet Town, Reds House 1F"


def test_tile_memory_and_parsing() -> None:
    discoveries = 0
    mem = WorldMemory()
    assert mem.remember_tile(12, 4, 5, on_discovery=lambda: None) is True
    assert mem.remember_tile(12, 4, 5) is False

    def bump() -> None:
        nonlocal discoveries
        discoveries += 1

    assert mem.remember_tile(12, 4, 6, on_discovery=bump) is True
    assert discoveries == 1
    assert encode_tiles(mem.tiles) == {"12": [[4, 5], [4, 6]]}

    parsed = parse_tiles(
        {
            "12": [[4, 5], "7,8", [-1, 2], "bad"],
            "not-an-int": [[1, 1]],
        }
    )
    assert parsed == {12: {(4, 5), (7, 8)}}


def test_warp_memory_tag_and_live_warp_merge(tmp_path: Path) -> None:
    dirty = 0
    mem = WorldMemory(on_dirty=lambda: None)
    assert mem.warp_memory_tag(1, 2, 3) == " not taken yet"
    assert mem.warp_memory_tag(1, 2, 3, suppress_untaken=True) == ""

    assert mem.record_warp(1, 2, 3, 40, 4, 7, "Oak's Lab") is True
    assert mem.record_warp(1, 2, 3, 40, 4, 7, "Oak's Lab") is False
    assert mem.used_warp_sources(1) == {(2, 3)}
    assert mem.warp_memory_tag(1, 2, 3) == " used, leads to Oak's Lab (4,7)"

    committed_path = tmp_path / "pokered.sav.memory.json"
    live_path = live_memory_path(committed_path)
    identity = {
        "rom": "pokered",
        "player_name": "RED",
        "player_id": 12345,
        "play_time": "01:00",
        "play_minutes": 60,
    }
    atomic_write_json(
        live_path,
        {
            "rom": "pokered",
            "player_name": "RED",
            "player_id": 12345,
            "play_time": "01:25",
            "play_minutes": 85,
            "warps": {
                "1,2,3": {"map_id": 99, "x": 0, "y": 0, "name": "Ignored Overwrite"},
                "1,8,9": {"map_id": 41, "x": 3, "y": 7, "name": "Viridian Mart"},
                "bad": {"map_id": "nope"},
            },
        },
    )

    def mark() -> None:
        nonlocal dirty
        dirty += 1

    mem_with_dirty = WorldMemory(on_dirty=mark)
    mem_with_dirty.warps = dict(mem.warps)
    report = mem_with_dirty.merge_live_warps(
        {"warps": {"1,2,3": mem.warps["1,2,3"], "corrupt": "bad"}},
        identity,
        committed_path,
    )
    assert report["status"] == "durable_warps_merged"
    assert report["committed"] == 1
    assert report["live"] == 2
    assert report["kept"] == 2
    assert report["added_from_live"] == 1
    assert report["dropped"] == 2
    assert "live_skip" not in report
    assert mem_with_dirty.warps["1,2,3"]["name"] == "Oak's Lab"
    assert mem_with_dirty.warps["1,8,9"]["name"] == "Viridian Mart"
    assert dirty == 1

    other_identity = dict(identity, player_name="BLUE")
    other_mem = WorldMemory()
    skipped = other_mem.merge_live_warps({"warps": {}}, other_identity, committed_path)
    assert skipped["added_from_live"] == 0
    assert skipped["kept"] == 0
    assert "live_skip" in skipped


def test_walls_and_dynamic_object_blockers_stay_distinct() -> None:
    mem = WorldMemory()
    for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
        mem.add_wall(5, 2, 2, direction)
    assert mem.walls[5] == set()

    mem.add_wall(5, 3, 2, "DOWN")
    mem.add_wall(5, 4, 2, "RIGHT")
    mem.add_wall(5, 1, 1, "UP")
    assert mem.is_wall(5, 1, 1, "UP")

    hops = {(3, 2, "DOWN"): (3, 4)}
    assert destination_from_hops(hops, 3, 2, "DOWN") == (3, 4)
    assert destination_from_hops(hops, 4, 2, "RIGHT") == (5, 2)

    objects = [
        {"x": 3, "y": 4, "slot": 1},
        {"x": 5, "y": 2, "slot": 2},
    ]
    mem.migrate_object_walls(5, objects, hops)
    assert mem.walls[5] == {"1,1,UP"}
    assert {(b["x"], b["y"]) for b in mem.object_blockers[5]} == {(3, 4), (5, 2)}
    assert mem.learned_block_count(5) == 3

    edges = mem.object_blocker_edges(5, objects, hops)
    assert "3,2,DOWN" in edges
    assert "4,2,RIGHT" in edges

    moved_objects = [{"x": 3, "y": 5, "slot": 1}]
    mem.revalidate_object_blockers(5, moved_objects)
    assert mem.object_blockers[5] == [{"x": 3, "y": 5, "slot": 1}]

    assert mem.discard_wall(5, 1, 1, "UP") is True
    assert mem.discard_wall(5, 1, 1, "UP") is False
    mem.clear_map_blockers(5)
    assert mem.learned_block_count(5) == 0


def test_failed_gotos_record_revalidate_cap_and_format() -> None:
    mem = WorldMemory()
    same = lambda ax, ay, sx, sy: True

    mem.record_failed_goto(1, 2, 2, 5, 5, turn=10, same_pocket=same)
    mem.record_failed_goto(1, 2, 2, 7, 7, turn=11, same_pocket=same)
    mem.record_failed_goto(1, 2, 2, 5, 5, turn=12, same_pocket=same)
    assert len(mem.failed_gotos) == 2
    assert mem.failed_gotos[-1]["tx"] == 5
    assert mem.failed_gotos[-1]["count"] == 2

    tag = mem.failed_goto_tag(
        1,
        2,
        2,
        5,
        5,
        same_pocket=same,
        planner_succeeds=lambda ax, ay, tx, ty: False,
    )
    assert tag == "; goto failed 2x from this area"

    line = mem.format_failed_gotos(
        {"map_id": 1, "exits": [{"x": 7, "y": 7}]},
        2,
        2,
        clock=15,
        same_pocket=same,
        planner_succeeds=lambda ax, ay, tx, ty: False,
    )
    assert line == "FAILED GOTOS: (5,5) failed 2x (3 turns ago)"
    assert failed_goto_age(15, 15) == "this turn"
    assert failed_goto_age(14, 15) == "1 turn ago"
    assert failed_goto_age(20, 15) == "earlier"

    visible = mem.area_failed_gotos(
        1,
        2,
        2,
        same_pocket=same,
        planner_succeeds=lambda ax, ay, tx, ty: (tx, ty) == (5, 5),
    )
    assert [(e["tx"], e["ty"]) for e in visible] == [(7, 7)]
    assert [(e["tx"], e["ty"]) for e in mem.failed_gotos] == [(7, 7)]

    for idx in range(MAX_FAILED_GOTOS + 5):
        mem.record_failed_goto(2, 1, 1, idx, 1, turn=idx + 1, same_pocket=same)
    assert len(mem.failed_gotos) == MAX_FAILED_GOTOS


def test_pending_goto_lifecycle() -> None:
    mem = WorldMemory()
    mem.update_pending_goto(
        10, 8, 9, 4, 5, {"interrupted": "interrupted by wild battle"}
    )
    assert mem.pending_goto == {
        "map_id": 10,
        "tx": 8,
        "ty": 9,
        "x": 4,
        "y": 5,
        "result": "interrupted by wild battle",
    }
    assert mem.format_pending_goto(10, 4, 5) == (
        "PREVIOUS NAVIGATION: target map 10 (8,9) | result: interrupted by wild battle | "
        "last position (4,5) | reached: no"
    )

    mem.update_pending_goto(10, 8, 9, 4, 5, {"no_path": True})
    assert mem.pending_goto is not None
    assert mem.pending_goto["result"] == "no_path"

    mem.replace_pending_goto_if_new_target(10, 8, 9)
    assert mem.pending_goto is not None
    mem.replace_pending_goto_if_new_target(10, 1, 1)
    assert mem.pending_goto is None

    mem.set_pending_goto(10, 8, 9, 4, 5, "interrupted by dialogue")
    assert mem.sync_pending_goto(10, 8, 9) is None
    assert mem.pending_goto is None

    mem.set_pending_goto(10, 8, 9, 4, 5, "interrupted by dialogue")
    assert mem.sync_pending_goto(11, 4, 5) is None
    assert mem.pending_goto is None


def test_serialize_restore_parity_and_gym_agent_property_sync() -> None:
    mem = WorldMemory()
    mem.walls = {1: {"2,3,UP"}}
    mem.object_blockers = {1: [{"x": 4, "y": 5, "slot": 2}]}
    mem.world = {
        1: {"name": "Viridian City", "first_turn": 5, "visits": 2, "connections": {"south": "Route 1"}}
    }
    mem.warps = {"1,4,4": {"map_id": 41, "x": 3, "y": 7, "name": "Viridian Mart"}}
    mem.tiles = {1: {(2, 3), (2, 4)}}
    mem.failed_gotos = [
        {"map_id": 1, "seed_x": 2, "seed_y": 3, "tx": 9, "ty": 9, "count": 2, "last_turn": 6}
    ]
    mem.pending_goto = {
        "map_id": 1,
        "tx": 8,
        "ty": 8,
        "x": 2,
        "y": 3,
        "result": "interrupted by wild battle",
    }

    payload = mem.serialize()
    assert payload["walls"] == {"1": ["2,3,UP"]}
    assert payload["object_blockers"] == encode_object_blockers(mem.object_blockers)
    assert payload["tiles"] == encode_tiles(mem.tiles)
    assert payload["failed_gotos"] == encode_failed_gotos(mem.failed_gotos)

    restored = WorldMemory()
    restored.restore(payload)
    assert restored.walls == mem.walls
    assert restored.object_blockers == mem.object_blockers
    assert restored.world == mem.world
    assert restored.warps == mem.warps
    assert restored.tiles == mem.tiles
    assert restored.failed_gotos == mem.failed_gotos
    assert restored.pending_goto == mem.pending_goto

    raw_boxed = {"1": ["5,5,UP", "5,5,DOWN", "5,5,LEFT", "5,5,RIGHT", "6,6,UP"]}
    assert parse_walls(raw_boxed) == {1: {"6,6,UP"}}
    walls = {"5,5,UP", "5,5,DOWN", "5,5,LEFT", "5,5,RIGHT"}
    purge_boxed_tiles(walls, 5, 5)
    assert walls == set()
    assert parse_object_blockers({"1": [{"x": 1, "y": 2, "slot": 3}, {"x": 1, "y": 2}]}) == {
        1: [{"x": 1, "y": 2, "slot": 3}]
    }
    assert parse_warps({"1,2,3": {"map_id": 2, "x": 4, "y": 5}}) == {
        "1,2,3": {"map_id": 2, "x": 4, "y": 5, "name": "map 2"}
    }
    assert parse_failed_gotos([[1, 2, 3, 4, 5, 1, 9], [1, -1, 0, 0, 0, 1, 1]]) == [
        {"map_id": 1, "seed_x": 2, "seed_y": 3, "tx": 4, "ty": 5, "count": 1, "last_turn": 9}
    ]
    assert parse_pending_goto({"map_id": 1, "tx": 2, "ty": 3, "x": 4, "y": 5, "result": ""}) is None

    restored.clear()
    assert restored.serialize() == {
        "walls": {},
        "object_blockers": {},
        "world": {},
        "warps": {},
        "crossed_connections": {},
        "map_components": {},
        "tiles": {},
        "failed_gotos": [],
        "pending_goto": None,
    }

    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent()
    agent._walls = {1: {"2,3,UP"}}
    agent._object_blockers = {1: [{"x": 4, "y": 5, "slot": 2}]}
    agent._world = {1: {"name": "Viridian City", "first_turn": 1, "visits": 1, "connections": {}}}
    agent._warps = {"1,4,4": {"map_id": 41, "x": 3, "y": 7, "name": "Viridian Mart"}}
    agent._tiles = {1: {(2, 3)}}
    agent._failed_gotos = [
        {"map_id": 1, "seed_x": 2, "seed_y": 3, "tx": 9, "ty": 9, "count": 1, "last_turn": 1}
    ]
    agent._pending_goto = {
        "map_id": 1,
        "tx": 8,
        "ty": 8,
        "x": 2,
        "y": 3,
        "result": "interrupted by dialogue",
    }
    assert agent._world_memory.walls is agent._walls
    assert agent._world_memory.object_blockers is agent._object_blockers
    assert agent._world_memory.world is agent._world
    assert agent._world_memory.warps is agent._warps
    assert agent._world_memory.tiles is agent._tiles
    assert agent._world_memory.failed_gotos is agent._failed_gotos
    assert agent._world_memory.pending_goto is agent._pending_goto
