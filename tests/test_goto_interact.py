"""Goto onto solid tiles faces them; objective-map exits drop the unused lure."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from env.sprites_gen1 import adjacent_direction
from harness.objectives import OBJECTIVE_MAPS, select
from tests.test_goto_collision import GridGame, _ledge_map, _run_goto
from tests.test_gym_agent import make_agent
from tests.test_object_blockers import SpriteGrid


_FACING = {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}
_CASCADE = ["Boulder", "Cascade"]


def _facing_name(game: GridGame) -> str | None:
    return _FACING.get(game.facing)


def _run_goto_buttons(agent, game: GridGame, tx: int, ty: int) -> tuple[dict[str, Any], list[str]]:
    pressed: list[str] = []

    def press(button: str) -> None:
        pressed.append(button)
        game.press(button)

    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        result = agent._tool_goto(tx, ty)
    return result, pressed


def test_goto_solid_object_arrives_adjacent_and_faces() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 4), blocked={(2, 2)})
    game.facing = 0x00  # DOWN, away from the solid tile
    result, pressed = _run_goto_buttons(agent, game, 2, 2)
    assert result.get("no_path") is not True
    assert result.get("arrived") is False
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert result.get("message") == "arrived adjacent and facing the target; press A to interact"
    assert abs(game.x - 2) + abs(game.y - 2) == 1
    assert (game.x, game.y) != (2, 2)
    assert adjacent_direction(game.x, game.y, 2, 2) == _facing_name(game)
    assert "A" not in pressed

    # Already beside the object but facing the wrong way: turn in place.
    beside = GridGame(5, 5, start=(2, 3), blocked={(2, 2)})
    beside.facing = 0x00
    beside_result, beside_pressed = _run_goto_buttons(make_agent(), beside, 2, 2)
    assert (beside.x, beside.y) == (2, 3)
    assert _facing_name(beside) == "UP"
    assert beside_result.get("arrived_adjacent") is True
    assert "A" not in beside_pressed

    npc = SpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 3, "y": 2, "stationary": True, "slot": 1}],
    )
    npc.facing = 0x08
    npc_result = _run_goto(make_agent(), npc, 3, 2)
    assert npc_result.get("arrived_adjacent") is True
    assert abs(npc.x - 3) + abs(npc.y - 2) == 1
    assert adjacent_direction(npc.x, npc.y, 3, 2) == _facing_name(npc)


def test_goto_unreachable_object_returns_no_path() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(7) for y in range(7) if x in (0, 6) or y in (0, 6)}
    # Solid object sealed behind walls; no adjacent tile is reachable.
    blocked |= {(4, 4), (4, 5), (4, 6), (5, 4), (5, 5), (5, 6), (6, 4), (6, 5)}
    game = GridGame(7, 7, start=(1, 1), blocked=blocked)
    result = _run_goto(agent, game, 5, 5)
    assert result["arrived"] is False
    assert result.get("arrived_adjacent") is not True
    assert result.get("no_path") is True
    assert (game.x, game.y) == (1, 1)


def _observe_exits(
    agent,
    game: GridGame,
    *,
    map_id: int,
    badges: list[str],
    exits: list[dict[str, Any]],
) -> str:
    def state() -> dict[str, Any]:
        payload = game.state()
        payload["status"]["map_id"] = map_id
        payload["status"]["badges"] = badges
        payload["status"]["exits"] = exits
        payload["status"]["map_name"] = "Bills House" if map_id == 88 else "Route 25"
        return payload

    with patch.object(agent, "state", side_effect=state):
        text = agent._observation_text(state()["status"])
    return next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))


def test_exits_drop_untaken_lure_when_objective_targets_current_map() -> None:
    exits = [{"x": 2, "y": 4, "to": "outside"}]
    game = GridGame(5, 5, start=(2, 2))
    cottage = _observe_exits(make_agent(), game, map_id=88, badges=_CASCADE, exits=exits)
    assert cottage == "EXITS on this map: (2,4) -> outside reachable"
    assert "not taken yet" not in cottage

    route = _observe_exits(make_agent(), game, map_id=36, badges=_CASCADE, exits=exits)
    assert route == "EXITS on this map: (2,4) -> outside reachable not taken yet"

    bill = select({"map_id": 88, "badges": _CASCADE, "bag": []}, "thunder-badge", set())
    assert bill.key == "bill"
    assert bill.maps == OBJECTIVE_MAPS["bill"] == (88,)
    away = select({"map_id": 36, "badges": _CASCADE, "bag": []}, "thunder-badge", set())
    assert away.key == "bill"
    assert 36 not in away.maps


def test_goto_ledge_from_takeoff_turns_without_hopping() -> None:
    game = _ledge_map(start=(2, 1))
    game.facing = 0x0C  # RIGHT, away from the south ledge
    result, pressed = _run_goto_buttons(make_agent(), game, 2, 2)
    assert (game.x, game.y) == (2, 1)
    assert (2, 3) not in game.visited
    assert _facing_name(game) == "DOWN"
    assert result.get("arrived_adjacent") is True
    assert result.get("facing_target") is True
    assert result.get("no_path") is not True
    assert "A" not in pressed


class _WarpApproachGame(GridGame):
    """Solid tile whose only open neighbour is a warp."""

    def __init__(self, start: tuple[int, int]) -> None:
        blocked = {(1, 1), (0, 1), (1, 0), (1, 2)}
        super().__init__(5, 5, start, blocked=blocked)
        self.exits = [{"x": 2, "y": 1, "to": "outside"}]
        self.map_id = 14

    def state(self) -> dict[str, Any]:
        payload = super().state()
        payload["status"]["map_id"] = self.map_id
        payload["status"]["exits"] = list(self.exits)
        return payload

    def press(self, button: str) -> None:
        before = (self.x, self.y)
        super().press(button)
        if (self.x, self.y) == (2, 1) and before != (2, 1):
            self.map_id = 15


def test_goto_solid_does_not_approach_through_a_warp() -> None:
    game = _WarpApproachGame(start=(3, 1))
    result = _run_goto(make_agent(), game, 1, 1)
    assert (game.x, game.y) == (3, 1)
    assert game.map_id == 14
    assert result.get("arrived_adjacent") is not True
    assert result.get("no_path") is True

    standing = _WarpApproachGame(start=(2, 1))
    standing.facing = 0x0C
    stood = _run_goto(make_agent(), standing, 1, 1)
    assert (standing.x, standing.y) == (2, 1)
    assert standing.map_id == 14
    assert stood.get("arrived_adjacent") is True
    assert _facing_name(standing) == "LEFT"
