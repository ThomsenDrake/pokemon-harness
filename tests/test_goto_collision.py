"""Goto / collision tests on synthetic maps. No ROM required."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.examples.gym_agent import BIT_TRAINER_BATTLE, GymAgent, astar
from tests.test_gym_agent import make_agent


_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
_PRESS_FRAMES = 16
_MAP_ID = 14


class GridGame:
    """Tiny overworld: blocked tiles, one-way ledges, optional NPC blockers."""

    def __init__(
        self,
        width: int,
        height: int,
        start: tuple[int, int],
        blocked: set[tuple[int, int]] | None = None,
        ledges: dict[tuple[int, int], str] | None = None,
        npcs: set[tuple[int, int]] | None = None,
        pair_edges: list[dict[str, Any]] | None = None,
    ) -> None:
        self.width = width
        self.height = height
        self.x, self.y = start
        self.facing = 0x0C  # SPRITE_FACING_RIGHT
        self.font_loaded = 0
        self.window_y = 0x90
        self.joy_ignore = 0
        self.status_flags5 = 0
        self.status_flags7 = 0
        self.blocked = set(blocked or ())
        self.ledges = dict(ledges or {})
        self.npcs = set(npcs or ())
        self.pair_edges = list(pair_edges or [])
        self.frames = 0
        self.attempts = 0
        self.failed_attempts = 0
        self.failed_from: list[tuple[int, int, str]] = []
        self.visited: list[tuple[int, int]] = [start]

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _standable(self, x: int, y: int) -> bool:
        return (
            self._in_bounds(x, y)
            and (x, y) not in self.blocked
            and (x, y) not in self.ledges
            and (x, y) not in self.npcs
        )

    def collision(self) -> dict[str, Any]:
        hops = []
        for (lx, ly), direction in self.ledges.items():
            dx, dy = _DELTA[direction]
            hops.append(
                {
                    "x": lx - dx,
                    "y": ly - dy,
                    "dir": direction,
                    "land_x": lx + dx,
                    "land_y": ly + dy,
                }
            )
        impassable = sorted(self.blocked | set(self.ledges))
        return {
            "width": self.width,
            "height": self.height,
            "impassable": [[x, y] for x, y in impassable],
            "hops": hops,
            "pair_edges": list(self.pair_edges),
        }

    def state(self) -> dict[str, Any]:
        return {
            "pokemon": {
                "x": self.x,
                "y": self.y,
                "joy_ignore": self.joy_ignore,
                "status_flags5": self.status_flags5,
                "status_flags7": self.status_flags7,
                "walk_counter": 0,
                "direction": 0,
                "facing": self.facing,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
            },
            "status": {
                "game_started": True,
                "battle": None,
                "map_id": _MAP_ID,
                "map_name": "Route 3",
                "exits": [],
                "connections": {},
                "collision": self.collision(),
            },
        }

    def press(self, button: str) -> None:
        self.frames += _PRESS_FRAMES
        if button not in _DELTA:
            return
        self.attempts += 1
        wanted = {"DOWN": 0x00, "UP": 0x04, "LEFT": 0x08, "RIGHT": 0x0C}[button]
        turned = self.facing != wanted
        self.facing = wanted
        if self._movement_ignored():
            return
        # Gen 1 turns on the first input when the player is not already facing
        # that way. A later press walks or hops.
        if turned:
            return
        dx, dy = _DELTA[button]
        nx, ny = self.x + dx, self.y + dy
        hop_dir = self.ledges.get((nx, ny))
        if hop_dir == button:
            land = (nx + dx, ny + dy)
            if self._standable(*land):
                self.x, self.y = land
                self.visited.append(land)
                return
        if self._standable(nx, ny):
            self.x, self.y = nx, ny
            self.visited.append((nx, ny))
            return
        self.failed_attempts += 1
        self.failed_from.append((self.x, self.y, button))

    def _movement_ignored(self) -> bool:
        # Gen 1 ignores directional input while a text box, joypad lock, or
        # trainer-sight script owns the player. Position stays put.
        if self.joy_ignore or self.font_loaded or self.window_y != 0x90:
            return True
        if self.status_flags7 & BIT_TRAINER_BATTLE:
            return True
        return False

    def sequence(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        for step in steps:
            if step.get("type") == "wait":
                self.frames += int(step.get("frames") or 0)
        return {}


def _run_goto(agent: GymAgent, game: GridGame, tx: int, ty: int) -> dict[str, Any]:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_goto(tx, ty)


def _run_press(agent: GymAgent, game: GridGame, buttons: list[str]) -> dict[str, Any]:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_press(buttons)


def _run_move(agent: GymAgent, game: GridGame, direction: str, steps: int = 1) -> dict[str, Any]:
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_move(direction, steps)


def _ledge_map(start: tuple[int, int]) -> GridGame:
    # Row y=2 is a south-facing ledge. Hop DOWN from y=1 lands on y=3.
    # Climbing UP from y=3 into the ledge is blocked. Sides are walls.
    # y=4 stays open so a planner that treats the hop as two ordinary DOWN
    # steps overshoots the landing tile.
    blocked = {(x, y) for x in range(5) for y in range(6) if x in (0, 4) or y in (0, 5)}
    ledges = {(1, 2): "DOWN", (2, 2): "DOWN", (3, 2): "DOWN"}
    return GridGame(5, 6, start, blocked=blocked, ledges=ledges)


def test_ledge_blocks_upward_travel_but_allows_downward_jump() -> None:
    agent = make_agent()
    down = _ledge_map(start=(2, 1))
    down_result = _run_goto(agent, down, 2, 3)
    assert down_result["arrived"] is True
    assert (down.x, down.y) == (2, 3)
    assert down_result.get("no_path") is not True
    # A hop is one DOWN that lands two tiles south; it must not walk past (2,3).
    assert (2, 4) not in down.visited
    # Start faces RIGHT, so the first DOWN turns and the second hops.
    assert down.attempts == 2

    agent = make_agent()
    up = _ledge_map(start=(2, 3))
    up_result = _run_goto(agent, up, 2, 1)
    assert up_result["arrived"] is False
    assert up_result.get("no_path") is True
    assert (up.x, up.y) == (2, 3)
    # Fail from collision, without probing every ledge tile by walking.
    assert up.attempts <= 2
    assert up.frames < 400


def test_unreachable_target_returns_no_path_quickly() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(7) for y in range(7) if x in (0, 6) or y in (0, 6)}
    # Seal (5,5) behind a wall with no opening.
    blocked |= {(4, 4), (4, 5), (5, 4)}
    game = GridGame(7, 7, start=(1, 1), blocked=blocked)
    result = _run_goto(agent, game, 5, 5)
    assert result["arrived"] is False
    assert result.get("no_path") is True
    assert result.get("blocked_at") == {"x": 1, "y": 1}
    assert (game.x, game.y) == (1, 1)
    assert game.attempts <= 2
    assert game.frames < 400
    # Optimistic A* used to walk into the sealed pocket and burn the replan budget.
    assert game.failed_attempts <= 1


def test_blocked_step_is_learned_and_avoided_on_replan() -> None:
    agent = make_agent()
    # Collision looks open, but an NPC sits on the direct path.
    game = GridGame(5, 5, start=(1, 2), npcs={(2, 2)})
    first = _run_goto(agent, game, 3, 2)
    assert first["arrived"] is True
    assert (game.x, game.y) == (3, 2)
    assert "2,2,LEFT" in agent._walls.get(_MAP_ID, set()) or "1,2,RIGHT" in agent._walls.get(_MAP_ID, set())
    assert game.failed_attempts >= 1
    assert (1, 2, "RIGHT") in game.failed_from

    game.x, game.y = 1, 2
    game.failed_attempts = 0
    game.failed_from = []
    game.attempts = 0
    second = _run_goto(agent, game, 3, 2)
    assert second["arrived"] is True
    assert (1, 2, "RIGHT") not in game.failed_from

    # A blocked press must also record the edge so the next goto does not retry it.
    press_game = GridGame(5, 5, start=(1, 2), blocked={(2, 2)})
    press_agent = make_agent()
    _run_press(press_agent, press_game, ["RIGHT"])
    assert (press_game.x, press_game.y) == (1, 2)
    assert "1,2,RIGHT" in press_agent._walls.get(_MAP_ID, set())

    # START-menu cursor movement must not become a learned overworld wall.
    menu_game = GridGame(5, 5, start=(1, 2), blocked={(1, 3)})
    menu_game.facing = 0x00
    menu_game.font_loaded = 1
    menu_game.window_y = 0
    menu_agent = make_agent()
    _run_press(menu_agent, menu_game, ["DOWN"])
    assert menu_agent._walls == {}

    # Idle wPlayerMovingDirection is 0; facing still has to come from the sprite.
    idle = GridGame(5, 5, start=(1, 2), blocked={(2, 2)})
    idle.facing = 0x0C
    idle_agent = make_agent()
    _run_press(idle_agent, idle, ["RIGHT"])
    assert "1,2,RIGHT" in idle_agent._walls.get(_MAP_ID, set())


def _walls_from_blocked(
    width: int,
    height: int,
    blocked: set[tuple[int, int]],
    hops: dict[tuple[int, int, str], tuple[int, int]],
) -> set[str]:
    walls: set[str] = set()
    for y in range(height):
        for x in range(width):
            if (x, y) in blocked:
                continue
            for direction, (dx, dy) in _DELTA.items():
                if (x, y, direction) in hops:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height) or (nx, ny) in blocked:
                    walls.add(f"{x},{y},{direction}")
    return walls


def _bfs_presses(
    start: tuple[int, int],
    target: tuple[int, int],
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
) -> int | None:
    from collections import deque

    width, height = bounds
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        (x, y), cost = queue.popleft()
        if (x, y) == target:
            return cost
        for direction, (dx, dy) in _DELTA.items():
            if f"{x},{y},{direction}" in walls:
                continue
            land = hops.get((x, y, direction))
            nx, ny = land if land is not None else (x + dx, y + dy)
            if not (0 <= nx < width and 0 <= ny < height) or (nx, ny) in seen:
                continue
            seen.add((nx, ny))
            queue.append(((nx, ny), cost + 1))
    return None


def test_astar_with_ledge_hops_matches_shortest_press_count() -> None:
    # Manhattan overestimates remaining presses once a hop covers two tiles, so
    # A* can return five presses for a route that takes four.
    width, height = 4, 6
    blocked = {(0, 2), (0, 4), (2, 1), (2, 3), (3, 2)}
    hops = {
        (2, 0, "DOWN"): (2, 2),
        (0, 1, "DOWN"): (0, 3),
        (3, 1, "DOWN"): (3, 3),
        (2, 2, "DOWN"): (2, 4),
        (0, 3, "DOWN"): (0, 5),
    }
    walls = _walls_from_blocked(width, height, blocked, hops)
    path = astar((0, 0), (2, 4), walls, hops=hops, bounds=(width, height))
    shortest = _bfs_presses((0, 0), (2, 4), walls, hops, (width, height))
    assert path is not None
    assert shortest == 4
    assert len(path) == shortest


def test_existing_goto_still_walks_an_open_path() -> None:
    agent = make_agent()
    game = GridGame(6, 4, start=(1, 1))
    result = _run_goto(agent, game, 4, 1)
    assert result["arrived"] is True
    assert result["position"]["x"] == 4
    assert result["position"]["y"] == 1
    assert game.failed_attempts == 0
    assert game.attempts <= 6


def test_failed_step_during_dialogue_records_no_wall() -> None:
    # Trainer text after the walk-up: pret clears wJoyIgnore, DisplayTextID is
    # up, and wIsInBattle is still 0. A failed move must not become a wall.
    agent = make_agent()
    game = GridGame(5, 5, start=(1, 2))
    game.font_loaded = 1
    game.window_y = 0x70
    game.status_flags7 = BIT_TRAINER_BATTLE
    result = _run_move(agent, game, "RIGHT")
    assert result["moved"] is False
    assert (game.x, game.y) == (1, 2)
    assert agent._walls == {}


def test_failed_step_during_trainer_script_records_no_wall() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(1, 2))
    game.status_flags7 = BIT_TRAINER_BATTLE
    result = _run_move(agent, game, "UP")
    assert result["moved"] is False
    assert (game.x, game.y) == (1, 2)
    assert agent._walls == {}


def test_successful_step_removes_matching_learned_wall() -> None:
    agent = make_agent()
    agent._walls[_MAP_ID] = {"1,2,RIGHT", "1,2,UP"}
    game = GridGame(5, 5, start=(1, 2))
    result = _run_move(agent, game, "RIGHT")
    assert result["moved"] is True
    assert (game.x, game.y) == (2, 2)
    assert "1,2,RIGHT" not in agent._walls.get(_MAP_ID, set())
    assert "1,2,UP" in agent._walls.get(_MAP_ID, set())


def test_blocked_overworld_step_still_records_wall() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(1, 2), blocked={(2, 2)})
    result = _run_move(agent, game, "RIGHT")
    assert result["moved"] is False
    assert (game.x, game.y) == (1, 2)
    assert "1,2,RIGHT" in agent._walls.get(_MAP_ID, set())


def test_pair_edges_join_collision_walls_for_goto() -> None:
    agent = make_agent()
    # Both tiles stay walkable; the engine still blocks the step between them.
    game = GridGame(
        3,
        1,
        start=(0, 0),
        pair_edges=[
            {"x": 0, "y": 0, "dir": "RIGHT"},
            {"x": 1, "y": 0, "dir": "LEFT"},
        ],
    )
    walls, hops, bounds = agent._collision_constraints(game.state()["status"])
    assert "0,0,RIGHT" in walls
    assert "1,0,LEFT" in walls
    assert hops == {}
    assert bounds == (3, 1)
    result = _run_goto(agent, game, 2, 0)
    assert result.get("no_path") is True
    assert (game.x, game.y) == (0, 0)
