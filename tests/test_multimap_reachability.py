"""Multi-map reachability: warps, ledges, and live blockers. ROM used when present."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from env.collision_gen1 import _read_land_pair_table
from env.geography_gen1 import _read_map, build_geography_gen1, file_rom_reader
from env.paths import PROJECT_ROOT
from env.pokered_names import MAP_CONNECTIONS, MAP_NAMES, MAP_WARPS
from env.symbols import parse_sym_file
from tests.test_goto_collision import GridGame, _ledge_map, _run_goto
from tests.test_gym_agent import make_agent
from tests.test_object_blockers import SpriteGrid

ROM_PATH = PROJECT_ROOT / "roms" / "pokered.gbc"
SYM_PATH = PROJECT_ROOT / "roms" / "pokered.sym"


def _observe(agent, status: dict[str, Any], x: int, y: int) -> str:
    state = {
        "pokemon": {"x": x, "y": y, "joy_ignore": 0, "status_flags5": 0},
        "status": status,
        "rom": {"filename": "pokered.gbc"},
    }
    with patch.object(agent, "state", return_value=state):
        return agent._observation_text(status)


def _line(text: str, prefix: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(prefix))


def _fixture_geography(maps: dict[int, dict[str, Any]]) -> dict[str, Any]:
    packed = {}
    for map_id, raw in maps.items():
        packed[str(map_id)] = {
            "id": map_id,
            "name": raw["name"],
            "width": raw["width"],
            "height": raw["height"],
            "warps": raw.get("warps") or [],
            "connections": raw.get("connections") or {},
            "links": raw.get("links") or {},
        }
    return {"maps": packed}


def _rom_status(map_id: int) -> tuple[dict[str, Any], dict[str, Any]]:
    rom = ROM_PATH.read_bytes()
    symbols = parse_sym_file(SYM_PATH)
    reader = file_rom_reader(rom)
    geography = build_geography_gen1(symbols, reader)
    assert geography is not None
    pair = _read_land_pair_table(symbols, lambda addr: reader(0, addr))
    raw = _read_map(symbols, reader, map_id, pair)
    assert raw is not None
    cached = geography["maps"][str(map_id)]
    collision = {
        "width": raw["width"],
        "height": raw["height"],
        "impassable": [[x, y] for x, y in sorted(raw["impassable"])],
        "hops": raw["hops"],
        "pair_edges": raw["pair_edges"],
        "crossings": {
            direction: [[edge["x"], edge["y"]] for edge in spec.get("edges") or []]
            for direction, spec in (cached.get("connections") or {}).items()
        },
    }
    exits = [
        {
            "x": x,
            "y": y,
            "to": MAP_NAMES.get(dest, f"map {dest}") if dest is not None else "outside",
        }
        for x, y, dest in (MAP_WARPS.get(map_id) or [])
    ]
    connections = {
        direction: MAP_NAMES.get(dest, f"map {dest}")
        for direction, dest in (MAP_CONNECTIONS.get(map_id) or {}).items()
    }
    status = {
        "game_started": True,
        "battle": None,
        "map_id": map_id,
        "map_name": MAP_NAMES.get(map_id),
        "party": [],
        "badges": [],
        "money": 0,
        "exits": exits,
        "connections": connections,
        "collision": collision,
        "geography": geography,
    }
    return status, geography


@pytest.mark.skipif(not ROM_PATH.exists() or not SYM_PATH.exists(), reason="roms/pokered.gbc is built locally")
def test_cerulean_back_door_and_route_5_are_reachable_through_the_trashed_house() -> None:
    status, _geography = _rom_status(3)
    agent = make_agent()
    text = _observe(agent, status, 20, 12)
    exits = _line(text, "EXITS on this map:")
    conns = _line(text, "CONNECTIONS:")
    assert "(27,11) -> Cerulean Trashed House reachable" in exits
    assert (
        "(27,9) -> Cerulean Trashed House reachable via "
        "(27,11) -> Cerulean Trashed House -> exit (27,9)"
    ) in exits
    assert (
        "south -> Route 5 (reachable via (27,11) -> Cerulean Trashed House -> exit (27,9))"
        in conns
    )
    assert "south -> Route 5 (not reachable from here)" not in conns

    game = GridGame(40, 36, start=(20, 12), blocked={
        (int(x), int(y)) for x, y in status["collision"]["impassable"]
    })
    game.map_id = 3

    def state() -> dict[str, Any]:
        payload = game.state()
        payload["status"].update(
            {
                "map_id": 3,
                "map_name": "Cerulean City",
                "exits": status["exits"],
                "connections": status["connections"],
                "collision": status["collision"],
                "geography": status["geography"],
            }
        )
        return payload

    with patch.object(agent, "state", side_effect=state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        result = agent._tool_goto(27, 9)
    assert result.get("no_path") is True
    assert result.get("use_door") == {"x": 27, "y": 11}
    assert "use door (27,11) first" in str(result.get("message") or "")
    assert (game.x, game.y) == (20, 12)


@pytest.mark.skipif(not ROM_PATH.exists() or not SYM_PATH.exists(), reason="roms/pokered.gbc is built locally")
def test_last_map_exit_lands_outdoors_not_on_the_upstairs_stairs() -> None:
    _status, geography = _rom_status(37)
    for warp in geography["maps"]["37"]["warps"]:
        if warp["y"] == 7:
            assert warp["landings"] == [{"map_id": 0, "x": 5, "y": 5}]


def test_one_way_warp_does_not_open_the_return_pocket() -> None:
    # Pocket A on map 10 leaves through a warp and comes back in pocket B.
    # Pocket B has no warp into the house, so A stays unreachable from B.
    geography = _fixture_geography(
        {
            10: {
                "name": "Split Yard",
                "width": 7,
                "height": 3,
                "warps": [
                    {
                        "x": 1,
                        "y": 1,
                        "landings": [{"map_id": 11, "x": 1, "y": 1}],
                    },
                    {
                        "x": 5,
                        "y": 1,
                        "landings": [],
                    },
                ],
                "links": {"0": [0], "1": [1]},
            },
            11: {
                "name": "Drop House",
                "width": 3,
                "height": 3,
                "warps": [
                    {
                        "x": 1,
                        "y": 1,
                        "landings": [{"map_id": 10, "x": 5, "y": 1}],
                    }
                ],
                "links": {"0": [0]},
            },
        }
    )
    blocked = {(3, y) for y in range(3)}
    collision = {
        "width": 7,
        "height": 3,
        "impassable": [[x, y] for x, y in sorted(blocked)],
        "hops": [],
        "pair_edges": [],
    }
    exits = [{"x": 1, "y": 1, "to": "Drop House"}]
    agent = make_agent()
    from_a = {
        "game_started": True,
        "map_id": 10,
        "map_name": "Split Yard",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": exits + [{"x": 5, "y": 1, "to": "outside"}],
        "connections": {},
        "collision": collision,
        "geography": geography,
    }
    text_a = _observe(agent, from_a, 1, 1)
    exits_a = _line(text_a, "EXITS on this map:")
    assert "(1,1) -> Drop House reachable" in exits_a
    assert "(5,1) -> outside reachable via (1,1) -> Drop House -> exit (5,1)" in exits_a

    from_b = dict(from_a)
    text_b = _observe(make_agent(), from_b, 5, 1)
    exits_b = _line(text_b, "EXITS on this map:")
    assert "(5,1) -> outside reachable" in exits_b
    assert "(1,1) -> Drop House not reachable from here" in exits_b


def test_ledge_makes_the_upper_exit_one_way() -> None:
    geography = _fixture_geography(
        {
            14: {
                "name": "Route 3",
                "width": 5,
                "height": 6,
                "warps": [],
                "links": {},
            }
        }
    )
    down = _ledge_map(start=(2, 1))
    down_status = down.state()["status"]
    down_status["exits"] = [
        {"x": 2, "y": 1, "to": "upper pocket"},
        {"x": 2, "y": 3, "to": "lower pocket"},
    ]
    down_status["geography"] = geography
    down_text = _observe(make_agent(), down_status, 2, 1)
    assert "(2,3) -> lower pocket reachable" in down_text

    up = _ledge_map(start=(2, 3))
    up_status = up.state()["status"]
    up_status["exits"] = [
        {"x": 2, "y": 1, "to": "upper pocket"},
        {"x": 2, "y": 3, "to": "lower pocket"},
    ]
    up_status["geography"] = geography
    up_text = _observe(make_agent(), up_status, 2, 3)
    assert "(2,1) -> upper pocket not reachable from here (ledge is one-way)" in up_text
    up_goto = _run_goto(make_agent(), up, 2, 1)
    assert up_goto.get("no_path") is True


def test_door_hint_does_not_climb_a_ledge() -> None:
    # Start pocket warps into Drop House, which returns below a one-way ledge.
    # (5,1) can hop down to the landing, but the landing cannot reach (5,1).
    width, height = 7, 5
    walkable = {(1, 3), (5, 3), (5, 1)}
    blocked = {
        (x, y)
        for x in range(width)
        for y in range(height)
        if (x, y) not in walkable
    }
    collision = {
        "width": width,
        "height": height,
        "impassable": [[x, y] for x, y in sorted(blocked)],
        "hops": [{"x": 5, "y": 1, "dir": "DOWN", "land_x": 5, "land_y": 3}],
        "pair_edges": [],
    }
    geography = _fixture_geography(
        {
            20: {
                "name": "Ledge Yard",
                "width": width,
                "height": height,
                "warps": [
                    {"x": 1, "y": 3, "landings": [{"map_id": 21, "x": 1, "y": 1}]},
                    {"x": 5, "y": 3, "landings": []},
                ],
                "links": {"0": [0], "1": [1]},
            },
            21: {
                "name": "Drop House",
                "width": 3,
                "height": 3,
                "warps": [
                    {"x": 1, "y": 1, "landings": [{"map_id": 20, "x": 5, "y": 3}]}
                ],
                "links": {"0": [0]},
            },
        }
    )
    game = GridGame(
        width,
        height,
        start=(1, 3),
        blocked=blocked - {(5, 2)},
        ledges={(5, 2): "DOWN"},
    )
    game.map_id = 20

    def state() -> dict[str, Any]:
        payload = game.state()
        payload["status"].update(
            {
                "map_id": 20,
                "map_name": "Ledge Yard",
                "exits": [
                    {"x": 1, "y": 3, "to": "Drop House"},
                    {"x": 5, "y": 3, "to": "outside"},
                ],
                "collision": collision,
                "geography": geography,
            }
        )
        return payload

    agent = make_agent()
    with patch.object(agent, "state", side_effect=state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        below = agent._tool_goto(5, 3)
        above = agent._tool_goto(5, 1)
    assert below.get("use_door") == {"x": 1, "y": 3}
    assert above.get("no_path") is True
    assert above.get("use_door") is None


def test_npc_blocks_a_statically_open_exit() -> None:
    geography = _fixture_geography(
        {
            14: {
                "name": "Route 3",
                "width": 5,
                "height": 3,
                "warps": [
                    {"x": 4, "y": 1, "landings": [{"map_id": 15, "x": 1, "y": 1}]}
                ],
                "links": {"0": [0]},
            },
            15: {
                "name": "Inside",
                "width": 3,
                "height": 3,
                "warps": [],
                "links": {},
            },
        }
    )
    blocked = {
        (x, y)
        for x in range(5)
        for y in range(4)
        if y != 1 and (x, y) != (0, 3)
    }
    geography["maps"]["14"]["height"] = 4
    open_game = SpriteGrid(5, 4, start=(0, 1), blocked=blocked, objects=[])
    open_status = open_game.state()["status"]
    open_status["exits"] = [{"x": 4, "y": 1, "to": "Inside"}]
    open_status["geography"] = geography
    open_status["objects"] = []
    open_text = _observe(make_agent(), open_status, 0, 1)
    assert "(4,1) -> Inside reachable" in open_text

    npc = SpriteGrid(
        5,
        4,
        start=(0, 1),
        blocked=blocked,
        objects=[
            {"slot": 1, "x": 2, "y": 1, "sprite": "person"},
            {"slot": 2, "x": 0, "y": 3, "sprite": "person"},
        ],
    )
    npc_status = npc.state()["status"]
    npc_status["exits"] = [{"x": 4, "y": 1, "to": "Inside"}]
    npc_status["geography"] = geography
    npc_text = _observe(make_agent(), npc_status, 0, 1)
    exits_line = _line(npc_text, "EXITS on this map:")
    assert "(4,1) -> Inside not reachable from here (blocked by person at (2,1))" in exits_line
    assert "(0,3)" not in exits_line


def test_learned_outward_wall_seals_a_connection_when_geography_is_present() -> None:
    geography = _fixture_geography(
        {
            14: {
                "name": "Route 3",
                "width": 6,
                "height": 6,
                "warps": [],
                "connections": {
                    "south": {
                        "dest": 21,
                        "edges": [
                            {"x": x, "y": 5, "land_x": x, "land_y": 0} for x in range(6)
                        ],
                    }
                },
                "links": {str(i): list(range(6)) for i in range(6)},
            },
            21: {
                "name": "Route 21",
                "width": 6,
                "height": 6,
                "warps": [],
                "connections": {
                    "north": {
                        "dest": 14,
                        "edges": [
                            {"x": x, "y": 0, "land_x": x, "land_y": 5} for x in range(6)
                        ],
                    }
                },
                "links": {str(i): list(range(6)) for i in range(6)},
            },
        }
    )
    game = GridGame(6, 6, start=(3, 3))
    status = game.state()["status"]
    status["connections"] = {"south": "Route 21"}
    status["collision"]["crossings"] = {"south": [[x, 5] for x in range(6)]}
    status["geography"] = geography
    agent = make_agent()
    open_text = _observe(agent, status, 3, 3)
    assert "south -> Route 21 (reachable)" in open_text

    agent._walls[14] = {f"{x},5,DOWN" for x in range(6)}
    sealed = _observe(agent, status, 3, 3)
    assert "south -> Route 21 (not reachable from here)" in sealed


@pytest.mark.skipif(not ROM_PATH.exists() or not SYM_PATH.exists(), reason="roms/pokered.gbc is built locally")
def test_replay_client_attaches_cached_rom_geography(tmp_path) -> None:
    from harness.eval.local_env import LocalEnvClient

    class RomEmu:
        frame = 0

        def __init__(self) -> None:
            self._rom = ROM_PATH.read_bytes()

        def read_rom_byte(self, bank: int, address: int) -> int:
            if address < 0x4000:
                return self._rom[address]
            return self._rom[bank * 0x4000 + (address - 0x4000)]

        def read_memory_byte(self, _address: int) -> int:
            return 0

    client = LocalEnvClient(
        emulator=RomEmu(),  # type: ignore[arg-type]
        rom_path=ROM_PATH,
        symbols=parse_sym_file(SYM_PATH),
        out_dir=tmp_path,
        sym_path=SYM_PATH,
    )
    geography = client._cached_geography()
    assert geography is not None
    assert geography["maps"]["37"]["warps"][0]["landings"] == [
        {"map_id": 0, "x": 5, "y": 5}
    ]
    assert client._cached_geography() is geography
