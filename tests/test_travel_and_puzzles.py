from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from env.gamestate import read_game_status
from env.symbols import POKEMON_LABEL_CANDIDATES, SymbolMap, read_pokemon_labels
from harness.actions import (
    EVAL_SEMANTIC_TOOLS,
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
    MAX_TRAVEL_HOPS,
    SEMANTIC_TOOL_NAMES,
    SYSTEM_PROMPT,
    TOOLS,
    NavigationController,
    NavigationEnv,
    parse_text_tool_call,
    parse_text_tool_calls,
    system_prompt_for_config,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.durable_memory import live_memory_path
from harness.llm import LLMResponse
from harness.memory.world import MAX_CONNECTION_TILES, WorldMemory
from harness.perception.puzzles import (
    EVENT_1ST_LOCK_OPENED,
    EVENT_2ND_LOCK_OPENED,
    EVENT_IN_SAFARI_ZONE,
    EVENT_MANSION_SWITCH_ON,
    SILPH_CO_FLOORS,
    SPRITE_BOULDER,
    VERMILION_GYM_MAP_ID,
    extract_puzzle_state,
    format_puzzle_state,
)
from harness.runtime.loop import PokemonRunner


def _event_bits_hex(*flags: int) -> str:
    if not flags:
        return ""
    size = max(flags) // 8 + 1
    buf = bytearray(size)
    for flag in flags:
        buf[flag // 8] |= 1 << (flag % 8)
    return bytes(buf).rstrip(b"\0").hex()


class _FakeWorldSim:
    def __init__(
        self,
        *,
        maps: dict[int, dict[str, Any]],
        start_map: int,
        start_xy: tuple[int, int],
        control: str = "OVERWORLD",
        in_battle: bool = False,
        screen_text: str = "",
        battle_on_step: int | None = None,
        dialogue_on_step: int | None = None,
        menu_on_step: int | None = None,
        unexpected_warp_dest: tuple[int, int, int] | None = None,
    ) -> None:
        self.maps = maps
        self.map_id = start_map
        self.x, self.y = start_xy
        self.facing = 0x00
        self.control = control
        self.in_battle = in_battle
        self.screen_text = screen_text
        self.battle_on_step = battle_on_step
        self.dialogue_on_step = dialogue_on_step
        self.menu_on_step = menu_on_step
        self.unexpected_warp_dest = unexpected_warp_dest
        self.presses: list[str] = []
        self.step_count = 0

    def status(self) -> dict[str, Any]:
        spec = self.maps[self.map_id]
        width, height = spec["size"]
        impassable = list(spec.get("impassable") or [])
        exits = [
            {"x": wx, "y": wy, "to": self.maps[dst]["name"]}
            for (wx, wy), (dst, _lx, _ly) in (spec.get("warps") or {}).items()
        ]
        conns = {
            direction: self.maps[dst]["name"]
            for direction, (dst, _land) in (spec.get("connections") or {}).items()
        }
        return {
            "game_started": True,
            "map_id": self.map_id,
            "map_name": spec["name"],
            "exits": exits,
            "connections": conns,
            "collision": {
                "width": width,
                "height": height,
                "impassable": impassable,
                "hops": [],
                "pair_edges": [],
            },
            "objects": list(spec.get("objects") or []),
            "bg_objects": [],
            "battle": {"kind": "wild", "enemy_species": "Pidgey"} if self.in_battle else None,
            "control": "BATTLE" if self.in_battle else self.control,
            "screen_text": self.screen_text,
            "party": [],
            "bag": [],
            "badges": [],
            "money": 1000,
        }

    def state(self) -> dict[str, Any]:
        return {
            "status": self.status(),
            "pokemon": {
                "map_id": self.map_id,
                "x": self.x,
                "y": self.y,
                "facing": self.facing,
                "in_battle": 1 if self.in_battle else 0,
                "font_loaded": 1 if self.control in {"DIALOGUE", "MENU"} else 0,
                "window_y": 0 if self.control in {"DIALOGUE", "MENU"} else 144,
                "walk_counter": 0,
                "joy_ignore": 0,
                "status_flags3": 0,
                "status_flags5": 0,
                "status_flags6": 1,
                "status_flags7": 0,
                "movement_flags": 0,
            },
            "rom": {"filename": "pokered.gb"},
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.in_battle or self.control in {"DIALOGUE", "MENU"}:
            return
        deltas = {"UP": (0, -1, 0x04), "DOWN": (0, 1, 0x00), "LEFT": (-1, 0, 0x08), "RIGHT": (1, 0, 0x0C)}
        if button not in deltas:
            return
        dx, dy, face = deltas[button]
        self.facing = face
        spec = self.maps[self.map_id]
        width, height = spec["size"]
        nx, ny = self.x + dx, self.y + dy
        impassable = {tuple(t) for t in (spec.get("impassable") or [])}
        obj_tiles = {(o["x"], o["y"]) for o in (spec.get("objects") or [])}

        dir_to_cardinal = {"UP": "north", "DOWN": "south", "LEFT": "west", "RIGHT": "east"}
        if not (0 <= nx < width and 0 <= ny < height):
            cardinal = dir_to_cardinal[button]
            conn = (spec.get("connections") or {}).get(cardinal)
            if conn is not None:
                dst_map, (lx, ly) = conn
                self.map_id = dst_map
                self.x, self.y = lx, ly
                self.step_count += 1
                self._maybe_trigger_interrupt()
            return

        if (nx, ny) in impassable or (nx, ny) in obj_tiles:
            return

        self.x, self.y = nx, ny
        self.step_count += 1
        warp = (spec.get("warps") or {}).get((nx, ny))
        if warp is not None:
            if self.unexpected_warp_dest is not None:
                self.map_id, self.x, self.y = self.unexpected_warp_dest
            else:
                self.map_id, self.x, self.y = warp
        self._maybe_trigger_interrupt()

    def _maybe_trigger_interrupt(self) -> None:
        if self.battle_on_step is not None and self.step_count >= self.battle_on_step:
            self.in_battle = True
            self.control = "BATTLE"
            self.screen_text = "Wild PIDGEY appeared!"
        elif self.dialogue_on_step is not None and self.step_count >= self.dialogue_on_step:
            self.control = "DIALOGUE"
            self.screen_text = "Hey! Wait! Don't go out!"
        elif self.menu_on_step is not None and self.step_count >= self.menu_on_step:
            self.control = "MENU"
            self.screen_text = "POKéDEX ITEM SAVE"

    def sequence(self, _steps: list[dict[str, Any]]) -> None:
        return None


def _sample_maps() -> dict[int, dict[str, Any]]:
    return {
        37: {
            "name": "Reds House 1F",
            "size": (6, 6),
            "warps": {(2, 5): (0, 3, 4)},
            "connections": {},
        },
        0: {
            "name": "Pallet Town",
            "size": (6, 6),
            "warps": {(3, 4): (37, 2, 4)},
            "connections": {"north": (12, (3, 5))},
        },
        12: {
            "name": "Route 1",
            "size": (6, 6),
            "warps": {},
            "connections": {
                "south": (0, (3, 0)),
                "north": (1, (2, 5)),
            },
        },
        1: {
            "name": "Viridian City",
            "size": (6, 6),
            "warps": {},
            "connections": {
                "south": (12, (2, 0)),
                "north": (13, (2, 5)),
            },
        },
        13: {
            "name": "Route 2",
            "size": (6, 6),
            "warps": {},
            "connections": {"south": (1, (2, 0))},
        },
        99: {
            "name": "Unexpected Cave",
            "size": (6, 6),
            "warps": {},
            "connections": {},
        },
    }


def _make_nav(sim: _FakeWorldSim, world: WorldMemory) -> NavigationController:
    return NavigationController(
        world,
        NavigationEnv(
            state=sim.state,
            status=sim.status,
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
            rom_oracle_nav=lambda: False,
        ),
    )


def _seed_discovered_route(world: WorldMemory) -> None:
    world.world[37] = {"name": "Reds House 1F", "first_turn": 1, "visits": 1, "connections": {}}
    world.world[0] = {"name": "Pallet Town", "first_turn": 2, "visits": 1, "connections": {}}
    world.world[12] = {"name": "Route 1", "first_turn": 3, "visits": 1, "connections": {}}
    world.world[1] = {"name": "Viridian City", "first_turn": 4, "visits": 1, "connections": {}}
    world.record_warp(37, 2, 5, 0, 3, 4, "Pallet Town")
    world.record_connection(
        0, "north", 12, "Route 1", src_name="Pallet Town", src_tile=(3, 0), dst_tile=(3, 5)
    )
    world.record_connection(
        12, "north", 1, "Viridian City", src_name="Route 1", src_tile=(2, 0), dst_tile=(2, 5)
    )


def test_travel_to_multihop_warp_and_connections_succeeds() -> None:
    sim = _FakeWorldSim(maps=_sample_maps(), start_map=37, start_xy=(2, 2))
    world = WorldMemory()
    _seed_discovered_route(world)
    nav = _make_nav(sim, world)

    result = nav.tool_travel_to("viridian city")

    assert result["ok"] is True
    assert result["arrived"] is True
    assert result["current_map"] == "Viridian City"
    assert result["destination"] == "Viridian City"
    assert result["hops_completed"] == 3
    assert result["planned_route"] == [
        "Reds House 1F",
        "Pallet Town",
        "Route 1",
        "Viridian City",
    ]
    assert sim.map_id == 1
    assert len(sim.presses) > 0


def test_travel_to_old_checkpoint_connection_without_tiles_falls_back_to_edge() -> None:
    sim = _FakeWorldSim(maps=_sample_maps(), start_map=0, start_xy=(3, 3))
    world = WorldMemory()
    world.restore(
        {
            "world": {
                "0": {"name": "Pallet Town", "first_turn": 1, "visits": 1, "connections": {}},
                "12": {"name": "Route 1", "first_turn": 2, "visits": 1, "connections": {}},
            },
            "crossed_connections": {
                "0,north": {"map_id": 12, "name": "Route 1"},
            },
        }
    )
    assert world.crossed_connections["0,north"] == {"map_id": 12, "name": "Route 1"}
    nav = _make_nav(sim, world)

    result = nav.tool_travel_to("Route 1")

    assert result["ok"] is True
    assert result["arrived"] is True
    assert result["hops_completed"] == 1
    assert sim.map_id == 12


def test_travel_to_refuses_unvisited_destination_and_rom_shortcut_zero_presses() -> None:
    maps = _sample_maps()
    sim = _FakeWorldSim(maps=maps, start_map=1, start_xy=(2, 3))
    world = WorldMemory()
    _seed_discovered_route(world)
    nav = _make_nav(sim, world)

    res_unvisited = nav.tool_travel_to("Route 2")
    assert res_unvisited["ok"] is False
    assert res_unvisited["arrived"] is False
    assert "discovered_maps" in res_unvisited
    assert "Pallet Town" in res_unvisited["discovered_maps"]
    assert sim.presses == []

    world.world[13] = {"name": "Route 2", "first_turn": 5, "visits": 1, "connections": {}}
    res_shortcut = nav.tool_travel_to("Route 2")
    assert res_shortcut["ok"] is False
    assert res_shortcut["arrived"] is False
    assert "no discovered route" in res_shortcut["error"]
    assert sim.presses == []


def test_travel_to_already_on_destination_zero_presses() -> None:
    sim = _FakeWorldSim(maps=_sample_maps(), start_map=12, start_xy=(2, 2))
    world = WorldMemory()
    _seed_discovered_route(world)
    nav = _make_nav(sim, world)

    result = nav.tool_travel_to("Route 1")

    assert result["ok"] is True
    assert result["arrived"] is True
    assert result["hops_completed"] == 0
    assert result["current_map"] == "Route 1"
    assert sim.presses == []


def test_travel_to_upfront_guards_zero_presses() -> None:
    world = WorldMemory()
    _seed_discovered_route(world)

    for kwargs, expected_interrupt in [
        ({"in_battle": True, "control": "BATTLE"}, "battle"),
        ({"control": "MENU"}, "menu"),
        ({"control": "DIALOGUE", "screen_text": "Hello!"}, "dialogue"),
    ]:
        sim = _FakeWorldSim(maps=_sample_maps(), start_map=0, start_xy=(3, 3), **kwargs)
        nav = _make_nav(sim, world)
        res = nav.tool_travel_to("Route 1")
        assert res["ok"] is False
        assert res["arrived"] is False
        assert res["interrupted_by"] == expected_interrupt
        assert res["hops_completed"] == 0
        assert sim.presses == []

    sim_empty = _FakeWorldSim(maps=_sample_maps(), start_map=0, start_xy=(3, 3))
    nav_empty = _make_nav(sim_empty, world)
    res_empty = nav_empty.tool_travel_to("   ")
    assert res_empty["ok"] is False
    assert sim_empty.presses == []


def test_travel_to_aborts_immediately_on_battle_dialogue_blocked_and_unexpected_map() -> None:
    world = WorldMemory()
    _seed_discovered_route(world)

    sim_battle = _FakeWorldSim(
        maps=_sample_maps(), start_map=37, start_xy=(2, 2), battle_on_step=2
    )
    res_battle = _make_nav(sim_battle, world).tool_travel_to("Viridian City")
    assert res_battle["ok"] is False
    assert res_battle["arrived"] is False
    assert res_battle["interrupted_by"] == "battle"
    assert res_battle["screen_text"] == "Wild PIDGEY appeared!"
    assert sim_battle.step_count == 2
    assert len(sim_battle.presses) == 2
    assert world.walls == {}

    sim_dialogue = _FakeWorldSim(
        maps=_sample_maps(), start_map=37, start_xy=(2, 2), dialogue_on_step=2
    )
    res_dialogue = _make_nav(sim_dialogue, world).tool_travel_to("Viridian City")
    assert res_dialogue["ok"] is False
    assert res_dialogue["interrupted_by"] == "dialogue"
    assert "Wait" in res_dialogue["screen_text"]
    assert sim_dialogue.step_count == 2
    assert len(sim_dialogue.presses) == 2

    sim_menu = _FakeWorldSim(
        maps=_sample_maps(), start_map=37, start_xy=(2, 2), menu_on_step=2
    )
    res_menu = _make_nav(sim_menu, world).tool_travel_to("Viridian City")
    assert res_menu["ok"] is False
    assert res_menu["interrupted_by"] == "menu"
    assert sim_menu.step_count == 2
    assert len(sim_menu.presses) == 2

    sim_conn_battle = _FakeWorldSim(
        maps=_sample_maps(), start_map=0, start_xy=(3, 0), battle_on_step=1
    )
    res_conn_battle = _make_nav(sim_conn_battle, world).tool_travel_to("Viridian City")
    assert res_conn_battle["ok"] is False
    assert res_conn_battle["interrupted_by"] == "battle"
    assert len(sim_conn_battle.presses) == 1

    maps_blocked = _sample_maps()
    maps_blocked[0]["impassable"] = [(x, 0) for x in range(6)]
    sim_blocked = _FakeWorldSim(maps=maps_blocked, start_map=0, start_xy=(3, 3))
    res_blocked = _make_nav(sim_blocked, world).tool_travel_to("Route 1")
    assert res_blocked["ok"] is False
    assert res_blocked["interrupted_by"] == "blocked"
    assert sim_blocked.presses == []

    sim_unexp = _FakeWorldSim(
        maps=_sample_maps(),
        start_map=37,
        start_xy=(2, 4),
        unexpected_warp_dest=(99, 1, 1),
    )
    res_unexp = _make_nav(sim_unexp, world).tool_travel_to("Route 1")
    assert res_unexp["ok"] is False
    assert res_unexp["interrupted_by"] == "unexpected_map"
    assert res_unexp["current_map"] == "Unexpected Cave"


def test_travel_to_divided_map_routes_through_trashed_house() -> None:
    divided_maps: dict[int, dict[str, Any]] = {
        3: {
            "name": "Cerulean City",
            "size": (6, 6),
            "impassable": [(x, 3) for x in range(6)],
            "warps": {(4, 2): (62, 2, 3)},
            "connections": {"south": (16, (4, 0))},
        },
        62: {
            "name": "Cerulean Trashed House",
            "size": (5, 5),
            "impassable": [],
            "warps": {
                (2, 4): (3, 4, 1),
                (2, 0): (3, 4, 4),
            },
            "connections": {},
        },
        16: {
            "name": "Route 5",
            "size": (6, 6),
            "impassable": [],
            "warps": {},
            "connections": {"north": (3, (4, 5))},
        },
    }
    world = WorldMemory()
    world.world[3] = {"name": "Cerulean City", "first_turn": 1, "visits": 2, "connections": {}}
    world.world[62] = {"name": "Cerulean Trashed House", "first_turn": 2, "visits": 1, "connections": {}}
    world.world[16] = {"name": "Route 5", "first_turn": 3, "visits": 1, "connections": {}}
    world.record_warp(3, 4, 2, 62, 2, 3, "Cerulean Trashed House")
    world.record_warp(62, 2, 4, 3, 4, 1, "Cerulean City")
    world.record_warp(62, 2, 0, 3, 4, 4, "Cerulean City")
    world.record_connection(
        3, "south", 16, "Route 5", src_name="Cerulean City", src_tile=(4, 5), dst_tile=(4, 0)
    )

    sim = _FakeWorldSim(maps=divided_maps, start_map=3, start_xy=(1, 1))
    nav = _make_nav(sim, world)

    can_reach = nav._current_map_reachability_filter(sim.status(), 3)
    planned = world.find_discovered_route(
        3, 16, start_pos=(1, 1), can_reach_exit=can_reach
    )
    assert planned is not None
    assert [(h["kind"], h["from_map"], h["to_map"]) for h in planned] == [
        ("warp", 3, 62),
        ("warp", 62, 3),
        ("connection", 3, 16),
    ]
    assert (planned[1]["x"], planned[1]["y"]) == (2, 0)

    res = nav.tool_travel_to("Route 5")
    assert res["ok"] is True
    assert res["arrived"] is True
    assert res["hops_completed"] == 3
    assert res["planned_route"] == [
        "Cerulean City",
        "Cerulean Trashed House",
        "Cerulean City",
        "Route 5",
    ]
    assert sim.map_id == 16


def test_merge_live_connections_adds_new_tiles_to_existing_key_on_restart(
    tmp_path: Path,
) -> None:
    identity = {
        "player_name": "RED",
        "player_id": 1234,
        "play_time": "1:00",
        "play_minutes": 60,
        "rom": "pokered",
    }
    committed = {
        "player_name": "RED",
        "player_id": 1234,
        "play_time": "1:00",
        "play_minutes": 60,
        "rom": "pokered",
        "warps": {},
        "crossed_connections": {
            "12,south": {"map_id": 0, "name": "Pallet Town"},
            "0,north": {"map_id": 12, "name": "Route 1", "tiles": [[3, 0]]},
            "1,north": {"map_id": 13, "name": "Route 2", "tiles": [[2, 0]]},
        },
    }
    live = {
        "player_name": "RED",
        "player_id": 1234,
        "play_time": "1:20",
        "play_minutes": 80,
        "rom": "pokered",
        "warps": {},
        "crossed_connections": {
            "12,south": {"map_id": 0, "name": "Pallet Town", "tiles": [[3, 5], [4, 5]]},
            "0,north": {
                "map_id": 12,
                "name": "Route 1",
                "tiles": [[x, 0] for x in range(12)],
            },
            "1,north": {"map_id": 99, "name": "Wrong Map", "tiles": [[9, 9]]},
        },
    }
    committed_path = tmp_path / "pokered.sav.memory.json"
    committed_path.write_text(json.dumps(committed), encoding="utf-8")
    live_memory_path(committed_path).write_text(json.dumps(live), encoding="utf-8")

    dirty_calls = 0

    def _on_dirty() -> None:
        nonlocal dirty_calls
        dirty_calls += 1

    mem = WorldMemory(on_dirty=_on_dirty)
    mem.restore(committed)
    dirty_calls = 0

    report = mem.merge_live_warps(committed, identity, committed_path)
    assert report["connections_added_from_live"] == 2
    assert dirty_calls == 1
    assert mem.crossed_connections["12,south"] == {
        "map_id": 0,
        "name": "Pallet Town",
        "tiles": [[3, 5], [4, 5]],
    }
    merged_north_tiles = mem.crossed_connections["0,north"]["tiles"]
    assert merged_north_tiles[0] == [3, 0]
    assert len(merged_north_tiles) == MAX_CONNECTION_TILES
    assert len({tuple(t) for t in merged_north_tiles}) == MAX_CONNECTION_TILES
    assert mem.crossed_connections["1,north"] == {
        "map_id": 13,
        "name": "Route 2",
        "tiles": [[2, 0]],
    }


def test_travel_to_rejects_route_exceeding_max_hops() -> None:
    world = WorldMemory()
    maps: dict[int, dict[str, Any]] = {}
    for mid in range(MAX_TRAVEL_HOPS + 2):
        maps[mid] = {"name": f"Zone {mid}", "size": (4, 4), "warps": {}, "connections": {}}
        world.world[mid] = {"name": f"Zone {mid}", "first_turn": 1, "visits": 1, "connections": {}}
        if mid > 0:
            world.record_connection(
                mid - 1, "north", mid, f"Zone {mid}", src_name=f"Zone {mid - 1}"
            )
    sim = _FakeWorldSim(maps=maps, start_map=0, start_xy=(1, 1))
    res = _make_nav(sim, world).tool_travel_to(f"Zone {MAX_TRAVEL_HOPS + 1}")
    assert res["ok"] is False
    assert "max hops" in res["error"]
    assert sim.presses == []


def test_travel_to_schema_prompt_manifest_gating_and_text_recovery() -> None:
    assert "travel_to" in SEMANTIC_TOOL_NAMES
    assert "travel_to" in tool_names(EVAL_SEMANTIC_TOOLS)
    assert "travel_to" in tool_names(EVAL_TOOLS)
    assert "travel_to" not in tool_names(TOOLS)

    eval_cfg = HarnessConfig.eval_preset()
    eval_no_sem = HarnessConfig.eval_preset(semantic_actions=False)
    stream_cfg = HarnessConfig.stream_preset()

    assert "travel_to" in tool_names(tool_schemas_for_config(eval_cfg))
    assert "travel_to" not in tool_names(tool_schemas_for_config(eval_no_sem))
    assert "travel_to" not in tool_names(tool_schemas_for_config(stream_cfg))

    assert "travel_to" in system_prompt_for_config(eval_cfg)
    assert system_prompt_for_config(eval_cfg) == EVAL_SYSTEM_PROMPT
    assert "travel_to" not in system_prompt_for_config(eval_no_sem)
    assert system_prompt_for_config(eval_no_sem) == EVAL_SYSTEM_PROMPT_BASE
    assert "travel_to" not in system_prompt_for_config(stream_cfg)
    assert system_prompt_for_config(stream_cfg) == SYSTEM_PROMPT

    m_eval = build_run_manifest(eval_cfg, resolved_model="test/model")
    m_no_puzzle = build_run_manifest(
        HarnessConfig.eval_preset(puzzle_state=False), resolved_model="test/model"
    )
    m_no_sem = build_run_manifest(eval_no_sem, resolved_model="test/model")
    assert m_eval["comparability_hash"] != m_no_puzzle["comparability_hash"]
    assert m_eval["comparability_hash"] != m_no_sem["comparability_hash"]

    assert parse_text_tool_call('travel_to(destination="Cerulean City")') == (
        "travel_to",
        {"destination": "Cerulean City"},
    )
    assert parse_text_tool_call("travel_to(destination='Pallet Town')") == (
        "travel_to",
        {"destination": "Pallet Town"},
    )
    assert parse_text_tool_call('travel_to("Cerulean City")') == (
        "travel_to",
        {"destination": "Cerulean City"},
    )
    assert parse_text_tool_call('travel_to({"destination": "Route 1"})') == (
        "travel_to",
        {"destination": "Route 1"},
    )
    paired = parse_text_tool_calls(
        'update_memory(plan="Head north") then travel_to("Viridian City")'
    )
    assert paired == [
        ("update_memory", {"plan": "Head north"}),
        ("travel_to", {"destination": "Viridian City"}),
    ]


def test_runner_same_turn_update_memory_and_travel_to() -> None:
    sim = _FakeWorldSim(maps=_sample_maps(), start_map=0, start_xy=(3, 3))
    cfg = HarnessConfig.eval_preset()
    with patch.object(PokemonRunner, "_build_llm_client", return_value=SimpleNamespace()):
        runner = PokemonRunner(config=cfg)
    _seed_discovered_route(runner._world_memory)

    runner.state = sim.state  # type: ignore[method-assign]
    runner.press = sim.press  # type: ignore[method-assign]
    runner.sequence = sim.sequence  # type: ignore[method-assign]
    runner.screenshot_bytes = lambda: b"\x89PNG\r\n\x1a\n"  # type: ignore[method-assign]
    runner.emit = lambda *_a, **_kw: None  # type: ignore[method-assign]

    tc_mem = SimpleNamespace(
        id="call_mem_1",
        function=SimpleNamespace(
            name="update_memory",
            arguments=json.dumps({"plan": "Travel to Route 1"}),
        ),
    )
    tc_travel = SimpleNamespace(
        id="call_travel_1",
        function=SimpleNamespace(
            name="travel_to",
            arguments=json.dumps({"destination": "Route 1"}),
        ),
    )
    raw_msg = SimpleNamespace(content="", tool_calls=[tc_mem, tc_travel])
    raw_resp = SimpleNamespace(choices=[SimpleNamespace(message=raw_msg)])
    llm_resp = LLMResponse(
        provider="test",
        model="test/model",
        content="",
        reasoning=None,
        usage={},
        latency_ms=1,
        attempts=1,
        raw_response=raw_resp,
        cost_usd=0.0,
    )
    runner._llm = SimpleNamespace(chat=lambda *_a, **_kw: llm_resp)
    runner._history = [{"role": "system", "content": runner._tools.system_prompt}]

    emitted_actions: list[dict[str, Any]] = []
    runner.emit = lambda kind, payload, **_kw: (  # type: ignore[method-assign]
        emitted_actions.append(payload) if kind == "actions" else None
    )

    with runner.turn(goal="travel"):
        runner._play_one_turn()

    assert runner._plan == "Travel to Route 1"
    assert sim.map_id == 12
    assert runner._last_tool is not None
    assert runner._last_tool["name"] == "travel_to"
    assert runner._last_tool["result"]["arrived"] is True
    assert len(emitted_actions) == 1
    assert [c["tool"] for c in emitted_actions[0]["tool_calls"]] == [
        "update_memory",
        "travel_to",
    ]


def test_safari_zone_big_endian_steps_and_balls_from_gamestate_and_puzzles() -> None:
    memory: dict[int, int] = {
        0xD35E: 220,
        0xD368: 10,
        0xD732: 0x01,
        0xCFCB: 1,
        0xD70D: 0x01,
        0xD70E: 0xF4,
        0xDA47: 30,
    }
    symbols = SymbolMap(
        labels={
            "wCurMap": 0xD35E,
            "wCurMapHeight": 0xD368,
            "wStatusFlags6": 0xD732,
            "wUpdateSpritesEnabled": 0xCFCB,
            "wSafariSteps": 0xD70D,
            "wNumSafariBalls": 0xDA47,
        }
    )
    status = read_game_status(symbols, lambda addr: memory.get(addr, 0))
    assert status["safari_steps"] == 500
    assert status["safari_balls"] == 30

    puzzle = extract_puzzle_state({"status": status, "pokemon": {}}, status)
    assert puzzle == {"safari": {"steps_remaining": 500, "safari_balls": 30}}
    line = format_puzzle_state(puzzle)
    assert line == "PUZZLE STATE: Safari Zone: 500 steps remaining, 30 Safari Balls"

    active_elsewhere = {
        "map_id": 156,
        "event_bits": _event_bits_hex(EVENT_IN_SAFARI_ZONE),
        "safari_steps": 120,
        "safari_balls": 14,
    }
    p2 = extract_puzzle_state({"status": active_elsewhere, "pokemon": {}}, active_elsewhere)
    assert p2 == {"safari": {"steps_remaining": 120, "safari_balls": 14}}


def test_vermilion_gym_locks_and_strict_no_trash_can_leak() -> None:
    all_label_candidates = {
        label for names in POKEMON_LABEL_CANDIDATES.values() for label in names
    }
    assert "wFirstLockTrashCanIndex" not in all_label_candidates
    assert "wSecondLockTrashCanIndex" not in all_label_candidates

    read_addresses: list[int] = []
    memory: dict[int, int] = {
        0xD35E: VERMILION_GYM_MAP_ID,
        0xD368: 9,
        0xD732: 0x01,
        0xCFCB: 1,
        0xD773: 7,
        0xD774: 11,
    }
    symbols = SymbolMap(
        labels={
            "wCurMap": 0xD35E,
            "wCurMapHeight": 0xD368,
            "wStatusFlags6": 0xD732,
            "wUpdateSpritesEnabled": 0xCFCB,
            "wEventFlags": 0xD747,
            "wFirstLockTrashCanIndex": 0xD773,
            "wSecondLockTrashCanIndex": 0xD774,
        }
    )

    def tracked_read(addr: int) -> int:
        read_addresses.append(addr)
        return memory.get(addr, 0)

    _ = read_pokemon_labels(symbols, tracked_read)
    assert 0xD773 not in read_addresses
    assert 0xD774 not in read_addresses

    for flags, expected_count, expected_substr in [
        ((), 0, "locks opened 0/2"),
        ((EVENT_1ST_LOCK_OPENED,), 1, "locks opened 1/2"),
        ((EVENT_1ST_LOCK_OPENED, EVENT_2ND_LOCK_OPENED), 2, "locks opened 2/2 (barrier open)"),
    ]:
        st = {
            "map_id": VERMILION_GYM_MAP_ID,
            "event_bits": _event_bits_hex(*flags),
        }
        puzzle = extract_puzzle_state({"status": st, "pokemon": {}}, st)
        assert puzzle is not None
        assert puzzle["vermilion_gym"]["locks_opened"] == expected_count
        assert puzzle["vermilion_gym"]["barrier_open"] is (expected_count == 2)
        formatted = format_puzzle_state(puzzle) or ""
        assert expected_substr in formatted
        assert "trash" not in formatted.lower()
        assert "can" not in formatted.lower()


def test_cinnabar_mansion_statue_switch() -> None:
    for map_id in (165, 214, 215, 216):
        st_off = {"map_id": map_id, "event_bits": _event_bits_hex()}
        p_off = extract_puzzle_state({"status": st_off, "pokemon": {}}, st_off)
        assert p_off == {"cinnabar_mansion": {"switch_on": False, "gates": "default"}}
        assert format_puzzle_state(p_off) == (
            "PUZZLE STATE: Pokemon Mansion: statue switch OFF (gates default)"
        )

        st_on = {"map_id": map_id, "event_bits": _event_bits_hex(EVENT_MANSION_SWITCH_ON)}
        p_on = extract_puzzle_state({"status": st_on, "pokemon": {}}, st_on)
        assert p_on == {"cinnabar_mansion": {"switch_on": True, "gates": "toggled"}}
        assert format_puzzle_state(p_on) == (
            "PUZZLE STATE: Pokemon Mansion: statue switch ON (gates toggled)"
        )


def test_strength_boulders_and_wd728_flag() -> None:
    symbols = SymbolMap(
        labels={
            "wCurMap": 0xD35E,
            "wCurMapHeight": 0xD368,
            "wStatusFlags6": 0xD732,
            "wUpdateSpritesEnabled": 0xCFCB,
            "wd728": 0xD728,
        }
    )
    mem = {0xD35E: 108, 0xD368: 9, 0xD732: 0x01, 0xCFCB: 1, 0xD728: 0x01}
    st = read_game_status(symbols, lambda a: mem.get(a, 0))
    pk = read_pokemon_labels(symbols, lambda a: mem.get(a, 0))
    assert st["strength_active"] is True
    assert pk["status_flags1"] == 0x01

    st["objects"] = [
        {"x": 9, "y": 5, "sprite_id": SPRITE_BOULDER, "sprite_name": "boulder", "stationary": True},
        {"x": 4, "y": 2, "sprite_id": SPRITE_BOULDER, "sprite_name": "boulder", "stationary": True},
        {"x": 6, "y": 3, "sprite_id": 0x0E, "sprite_name": "hiker", "stationary": True},
    ]
    puzzle_on = extract_puzzle_state({"status": st, "pokemon": pk}, st)
    assert puzzle_on == {
        "boulders": {"boulders": [[4, 2], [9, 5]], "strength_active": True}
    }
    assert format_puzzle_state(puzzle_on) == (
        "PUZZLE STATE: Strength boulders at (4,2), (9,5); STRENGTH active"
    )

    st_off = {
        "map_id": 159,
        "objects": [{"x": 7, "y": 8, "sprite_id": SPRITE_BOULDER, "sprite_name": "boulder"}],
    }
    puzzle_off = extract_puzzle_state(
        {"status": st_off, "pokemon": {"status_flags1": 0x00}}, st_off
    )
    assert format_puzzle_state(puzzle_off) == (
        "PUZZLE STATE: Strength boulders at (7,8); STRENGTH inactive"
    )


def test_silph_co_current_floor_only_no_other_floor_leaks() -> None:
    floor_2_flags = SILPH_CO_FLOORS[207][1]
    floor_5_flags = SILPH_CO_FLOORS[210][1]
    floor_11_flags = SILPH_CO_FLOORS[235][1]

    st_5f = {
        "map_id": 210,
        "bag": [{"id": 0x30, "name": "Card Key", "quantity": 1, "key_item": True}],
        "event_bits": _event_bits_hex(floor_2_flags[0], floor_5_flags[1], floor_11_flags[0]),
    }
    puzzle = extract_puzzle_state({"status": st_5f, "pokemon": {}}, st_5f)
    assert puzzle == {
        "silph_co": {
            "floor": "5F",
            "has_card_key": True,
            "unlocked_doors": 1,
            "total_doors": 3,
        }
    }
    formatted = format_puzzle_state(puzzle) or ""
    assert formatted == "PUZZLE STATE: Silph Co. 5F: Card Key in bag, doors unlocked 1/3"
    assert "2F" not in formatted
    assert "11F" not in formatted

    st_1f = {"map_id": 181, "bag": [], "event_bits": _event_bits_hex(floor_5_flags[0])}
    puzzle_1f = extract_puzzle_state({"status": st_1f, "pokemon": {}}, st_1f)
    assert format_puzzle_state(puzzle_1f) == "PUZZLE STATE: Silph Co. 1F: no Card Key"

    st_unreadable = {
        "map_id": 210,
        "bag_readable": False,
        "bag": [],
        "key_items": [],
        "event_bits": _event_bits_hex(floor_5_flags[0]),
    }
    puzzle_unreadable = extract_puzzle_state(
        {"status": st_unreadable, "pokemon": {}}, st_unreadable
    )
    assert puzzle_unreadable == {
        "silph_co": {
            "floor": "5F",
            "has_card_key": None,
            "unlocked_doors": 1,
            "total_doors": 3,
        }
    }
    formatted_unreadable = format_puzzle_state(puzzle_unreadable) or ""
    assert "no Card Key" not in formatted_unreadable
    assert formatted_unreadable == (
        "PUZZLE STATE: Silph Co. 5F: Card Key unknown, doors unlocked 1/3"
    )

    st_unreadable_but_present = {
        "map_id": 210,
        "bag_readable": False,
        "bag": [],
        "key_items": ["Card Key"],
        "event_bits": _event_bits_hex(floor_5_flags[0]),
    }
    puzzle_present = extract_puzzle_state(
        {"status": st_unreadable_but_present, "pokemon": {}}, st_unreadable_but_present
    )
    assert puzzle_present is not None
    assert puzzle_present["silph_co"]["has_card_key"] is True


def test_non_puzzle_map_and_stream_preset_emit_no_puzzle_state() -> None:
    non_puzzle = {"map_id": 0, "map_name": "Pallet Town", "objects": [], "event_bits": ""}
    assert extract_puzzle_state({"status": non_puzzle, "pokemon": {}}, non_puzzle) is None
    assert format_puzzle_state(None) is None

    vermilion_status = {
        "game_started": True,
        "map_id": VERMILION_GYM_MAP_ID,
        "map_name": "Vermilion Gym",
        "event_bits": _event_bits_hex(EVENT_1ST_LOCK_OPENED),
        "party": [],
        "bag": [],
        "badges": [],
        "money": 1000,
        "exits": [],
        "connections": {},
        "objects": [],
        "bg_objects": [],
    }
    vermilion_state = {
        "status": vermilion_status,
        "pokemon": {"map_id": VERMILION_GYM_MAP_ID, "x": 4, "y": 10, "facing": 0x04},
        "rom": {"filename": "pokered.gb"},
    }

    with patch.object(PokemonRunner, "_build_llm_client", return_value=SimpleNamespace()):
        eval_runner = PokemonRunner(config=HarnessConfig.eval_preset())
        stream_runner = PokemonRunner(config=HarnessConfig.stream_preset())

    eval_runner.state = lambda: vermilion_state  # type: ignore[method-assign]
    stream_runner.state = lambda: vermilion_state  # type: ignore[method-assign]

    eval_obs = eval_runner._observation_text(vermilion_status)
    stream_obs = stream_runner._observation_text(vermilion_status)

    assert "PUZZLE STATE: Vermilion Gym: locks opened 1/2" in eval_obs
    assert "PUZZLE STATE:" not in stream_obs

    assert HarnessConfig.eval_preset().puzzle_state is True
    assert HarnessConfig.stream_preset().puzzle_state is False
    assert HarnessConfig.from_env({"POKEMON_PUZZLE_STATE": "1"}).puzzle_state is True
    assert HarnessConfig.from_env({"POKEMON_HARNESS_PRESET": "eval", "POKEMON_PUZZLE_STATE": "0"}).puzzle_state is False

