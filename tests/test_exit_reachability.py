"""EXITS reachability uses the same walk grid as goto. No ROM required."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.examples.gym_agent import astar, reachable_tiles
from tests.test_goto_collision import GridGame, _MAP_ID, _ledge_map, _run_goto
from tests.test_gym_agent import make_agent


def _observe(
    agent,
    game: GridGame,
    exits: list[dict[str, Any]],
    connections: dict[str, str] | None = None,
    crossings: dict[str, list[list[int]]] | None = None,
) -> str:
    def state() -> dict[str, Any]:
        payload = game.state()
        payload["status"]["exits"] = exits
        if connections is not None:
            payload["status"]["connections"] = connections
        if crossings is not None:
            payload["status"]["collision"]["crossings"] = crossings
        return payload

    with patch.object(agent, "state", side_effect=state):
        return agent._observation_text(state()["status"])


def _split_map(start: tuple[int, int]) -> GridGame:
    # Solid wall down x=3 splits the map into two pockets.
    blocked = {(3, y) for y in range(5)}
    return GridGame(7, 5, start, blocked=blocked)


def test_disconnected_region_marks_only_the_local_warp_reachable() -> None:
    agent = make_agent()
    game = _split_map(start=(1, 2))
    exits = [
        {"x": 5, "y": 1, "to": "Mt Moon B1F"},
        {"x": 1, "y": 1, "to": "Mt Moon 1F"},
    ]
    text = _observe(agent, game, exits)
    exits_line = next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))
    # Listed order is unchanged; the far warp stays visible and is marked unreachable.
    assert exits_line == (
        "EXITS on this map: (5,1) -> Mt Moon B1F not reachable from here not taken yet; "
        "(1,1) -> Mt Moon 1F reachable not taken yet"
    )
    far = _run_goto(agent, game, 5, 1)
    assert far.get("no_path") is True
    local = _run_goto(make_agent(), _split_map(start=(1, 2)), 1, 1)
    assert local["arrived"] is True


def test_learned_walls_can_make_a_listed_exit_unreachable() -> None:
    agent = make_agent()
    # Corridor: only (1,2)-(2,2)-(3,2) are open.
    blocked = {(x, y) for x in range(5) for y in range(5) if y != 2 or x in (0, 4)}
    game = GridGame(5, 5, start=(1, 2), blocked=blocked)
    exits = [{"x": 3, "y": 2, "to": "outside"}]
    open_text = _observe(agent, game, exits)
    assert "(3,2) -> outside reachable" in open_text

    agent._walls[_MAP_ID] = {"2,2,RIGHT"}
    sealed = _observe(agent, game, exits)
    assert "(3,2) -> outside not reachable from here" in sealed
    result = _run_goto(agent, game, 3, 2)
    assert result.get("no_path") is True
    assert (game.x, game.y) == (1, 2)


def test_map_edge_exits_and_connections_stay_listed() -> None:
    agent = make_agent()
    game = GridGame(6, 6, start=(3, 3))
    exits = [
        {"x": 0, "y": 2, "to": "outside"},
        {"x": 5, "y": 0, "to": "Route 4"},
        {"x": 3, "y": 5, "to": "outside"},
    ]
    text = _observe(agent, game, exits, connections={"north": "Route 4", "east": "Route 3"})
    exits_line = next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))
    assert exits_line == (
        "EXITS on this map: (0,2) -> outside reachable not taken yet; "
        "(5,0) -> Route 4 reachable not taken yet; "
        "(3,5) -> outside reachable not taken yet"
    )
    assert "CONNECTIONS: north -> Route 4 (reachable), east -> Route 3 (reachable)" in text
    # An edge warp is a standable tile; goto must still be able to walk onto it.
    arrived = _run_goto(make_agent(), GridGame(6, 6, start=(3, 3)), 0, 2)
    assert arrived["arrived"] is True

    # Seal the west edge; the listed exit stays in place and is marked unreachable.
    blocked = {(1, y) for y in range(6)}
    sealed_game = GridGame(6, 6, start=(3, 3), blocked=blocked)
    sealed = _observe(make_agent(), sealed_game, exits, connections={"north": "Route 4"})
    sealed_line = next(line for line in sealed.splitlines() if line.startswith("EXITS on this map:"))
    assert sealed_line.startswith(
        "EXITS on this map: (0,2) -> outside not reachable from here not taken yet;"
    )
    assert "(5,0) -> Route 4 reachable not taken yet" in sealed_line
    assert "CONNECTIONS: north -> Route 4 (reachable)" in sealed


def test_without_collision_bounds_matches_goto_target_box() -> None:
    """A distant second exit must not widen the no-collision search past goto."""
    agent = make_agent()
    # Fire Red has exits but no live collision grid. Learned walls seal UP
    # along y=4 for x=0..11, so (3,3) is only reachable by detouring to x=12.
    walls = {f"{x},4,UP" for x in range(12)}
    agent._walls[1] = set(walls)
    exits = [
        {"x": 3, "y": 3, "to": "Digletts Cave"},
        {"x": 82, "y": 71, "to": "Digletts Cave"},
    ]
    state = {
        "rom": {"filename": "pokefirered.gba"},
        "pokemon": {"x": 3, "y": 4, "joy_ignore": 0, "status_flags5": 0},
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 1,
            "map_name": "Digletts Cave",
            "party": [],
            "badges": [],
            "money": 0,
            "exits": exits,
            "connections": {},
        },
    }
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(state["status"])
        goto_near = agent._tool_goto(3, 3)
    exits_line = next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))
    assert "(3,3) -> Digletts Cave not reachable from here" in exits_line
    assert goto_near.get("no_path") is True
    # The far exit is outside this check; it must not change the near exit's box.
    union = reachable_tiles(
        (3, 4), walls, avoid=frozenset({(3, 3), (82, 71)}), extra_points=[(3, 3), (82, 71)]
    )
    goto_box = reachable_tiles(
        (3, 4), walls, avoid=frozenset({(3, 3), (82, 71)}), extra_points=[(3, 3)]
    )
    assert (3, 3) in union
    assert (3, 3) not in goto_box


def test_reachable_tiles_agrees_with_astar_including_warps_and_ledges() -> None:
    walls = {"2,1,RIGHT", "2,2,RIGHT"}
    warps = frozenset({(1, 1), (3, 1)})
    reachable = reachable_tiles((1, 2), walls, avoid=warps, bounds=(5, 4), extra_points=list(warps))
    for target in ((1, 1), (3, 1), (3, 2), (0, 0)):
        path = astar((1, 2), target, walls, avoid=warps, bounds=(5, 4))
        assert (target in reachable) == (path is not None)

    down = _ledge_map(start=(2, 1))
    down_exits = [{"x": 2, "y": 3, "to": "lower pocket"}]
    down_text = _observe(make_agent(), down, down_exits)
    assert "(2,3) -> lower pocket reachable" in down_text

    up = _ledge_map(start=(2, 3))
    up_exits = [{"x": 2, "y": 1, "to": "upper pocket"}]
    up_text = _observe(make_agent(), up, up_exits)
    assert "(2,1) -> upper pocket not reachable from here" in up_text
    up_goto = _run_goto(make_agent(), up, 2, 1)
    assert up_goto.get("no_path") is True


def _route4_like_map(start: tuple[int, int]) -> GridGame:
    # Solid wall down x=3 splits the map; the west pocket can walk the south
    # edge but not the east edge.
    blocked = {(3, y) for y in range(5)}
    return GridGame(7, 5, start, blocked=blocked)


def test_split_map_marks_only_the_local_connection_reachable() -> None:
    game = _route4_like_map(start=(1, 2))
    text = _observe(
        make_agent(),
        game,
        exits=[],
        connections={"south": "Route 3", "east": "Cerulean City"},
    )
    assert (
        "CONNECTIONS: south -> Route 3 (reachable), east -> Cerulean City (not reachable from here)"
        in text
    )
    south = _run_goto(make_agent(), _route4_like_map(start=(1, 2)), 1, 4)
    assert south["arrived"] is True
    east = _run_goto(make_agent(), _route4_like_map(start=(1, 2)), 6, 2)
    assert east.get("no_path") is True


def test_open_map_marks_both_connections_reachable() -> None:
    game = GridGame(6, 6, start=(3, 3))
    text = _observe(
        make_agent(),
        game,
        exits=[],
        connections={"north": "Route 4", "east": "Route 3"},
    )
    assert "CONNECTIONS: north -> Route 4 (reachable), east -> Route 3 (reachable)" in text
    north = _run_goto(make_agent(), GridGame(6, 6, start=(3, 3)), 3, 0)
    assert north["arrived"] is True
    east = _run_goto(make_agent(), GridGame(6, 6, start=(3, 3)), 5, 3)
    assert east["arrived"] is True


def test_reachable_edge_with_blocked_crossing_is_not_reachable() -> None:
    game = GridGame(6, 6, start=(3, 3))
    text = _observe(
        make_agent(),
        game,
        exits=[],
        connections={"south": "Route 21", "north": "Route 1"},
        crossings={
            "south": [],
            "north": [[x, 0] for x in range(6)],
        },
    )
    assert (
        "CONNECTIONS: south -> Route 21 (not reachable from here), north -> Route 1 (reachable)"
        in text
    )
    south_edge = _run_goto(make_agent(), GridGame(6, 6, start=(3, 3)), 3, 5)
    assert south_edge["arrived"] is True


def test_learned_outward_walls_make_a_connection_unreachable() -> None:
    agent = make_agent()
    game = GridGame(6, 6, start=(3, 3))
    open_text = _observe(agent, game, exits=[], connections={"south": "Route 21"})
    assert "CONNECTIONS: south -> Route 21 (reachable)" in open_text

    agent._walls[_MAP_ID] = {f"{x},5,DOWN" for x in range(6)}
    sealed = _observe(agent, game, exits=[], connections={"south": "Route 21"})
    assert "CONNECTIONS: south -> Route 21 (not reachable from here)" in sealed


def test_connection_with_no_walkable_edge_tiles_is_not_reachable() -> None:
    blocked = {(5, y) for y in range(6)}
    game = GridGame(6, 6, start=(3, 3), blocked=blocked)
    text = _observe(
        make_agent(),
        game,
        exits=[],
        connections={"east": "Cerulean City", "south": "Route 3"},
    )
    assert (
        "CONNECTIONS: east -> Cerulean City (not reachable from here), south -> Route 3 (reachable)"
        in text
    )


def test_pair_edges_mark_a_listed_exit_unreachable() -> None:
    game = GridGame(
        3,
        1,
        start=(0, 0),
        pair_edges=[
            {"x": 0, "y": 0, "dir": "RIGHT"},
            {"x": 1, "y": 0, "dir": "LEFT"},
        ],
    )
    exits = [{"x": 2, "y": 0, "to": "Mt Moon B1F"}]
    text = _observe(make_agent(), game, exits)
    assert "(2,0) -> Mt Moon B1F not reachable from here" in text
