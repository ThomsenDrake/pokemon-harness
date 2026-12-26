"""Object blockers stay distinct from learned terrain walls. No ROM required."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from env.sprites_gen1 import read_map_objects
from env.symbols import SymbolMap
from harness.durable_memory import history_from_payload
from harness.examples.gym_agent import reachable_tiles
from tests.test_goto_collision import GridGame, _MAP_ID, _run_goto, _run_move, _run_press
from tests.test_gym_agent import make_agent
from tests.test_sprites_gen1 import _LABELS, _memory, _place


_MOON_MAP = 61
_MOON_WALLS = ["11,6,RIGHT", "12,7,UP", "13,7,UP", "14,6,LEFT"]


class SpriteGrid(GridGame):
    """GridGame whose status carries live sprite objects."""

    def __init__(
        self,
        width: int,
        height: int,
        start: tuple[int, int],
        *,
        objects: list[dict[str, Any]] | None = None,
        map_id: int = _MAP_ID,
        blocked: set[tuple[int, int]] | None = None,
        npcs: set[tuple[int, int]] | None = None,
        ledges: dict[tuple[int, int], str] | None = None,
    ) -> None:
        object_tiles = {
            (int(obj["x"]), int(obj["y"]))
            for obj in (objects or [])
            if isinstance(obj.get("x"), int) and isinstance(obj.get("y"), int)
        }
        super().__init__(
            width,
            height,
            start,
            blocked=blocked,
            npcs=set(npcs or ()) | object_tiles,
            ledges=ledges,
        )
        self.objects = [dict(obj) for obj in (objects or [])]
        self.map_id = map_id

    def set_objects(self, objects: list[dict[str, Any]]) -> None:
        self.objects = [dict(obj) for obj in objects]
        self.npcs = {
            (int(obj["x"]), int(obj["y"]))
            for obj in self.objects
            if isinstance(obj.get("x"), int) and isinstance(obj.get("y"), int)
        }

    def state(self) -> dict[str, Any]:
        payload = super().state()
        payload["status"]["map_id"] = self.map_id
        payload["status"]["objects"] = [dict(obj) for obj in self.objects]
        return payload


def _collision(width: int, height: int, blocked: set[tuple[int, int]]) -> dict[str, Any]:
    return {
        "width": width,
        "height": height,
        "impassable": [[x, y] for x, y in sorted(blocked)],
        "hops": [],
        "pair_edges": [],
    }


def _moon_blocked() -> set[tuple[int, int]]:
    # Two-tile corridor: the only way north from y=7 is through (12,6) or (13,6).
    open_tiles = {(12, 7), (13, 7), (12, 6), (13, 6), (12, 5), (13, 5)}
    return {
        (x, y)
        for x in range(20)
        for y in range(16)
        if (x, y) not in open_tiles
    }


def _moon_status(objects: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "game_started": True,
        "battle": None,
        "map_id": _MOON_MAP,
        "map_name": "Mt Moon B2F",
        "exits": [{"x": 13, "y": 5, "to": "Mt Moon B1F"}],
        "connections": {},
        "objects": objects,
        "collision": _collision(20, 16, _moon_blocked()),
        "party": [],
        "badges": [],
        "money": 0,
    }


def _blocker_tiles(agent, map_id: int) -> set[tuple[int, int]]:
    return {
        (int(entry["x"]), int(entry["y"]))
        for entry in agent._object_blockers.get(map_id, [])
    }


def test_step_blocked_by_object_records_blocker_not_wall() -> None:
    agent = make_agent()
    game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    result = _run_move(agent, game, "RIGHT")
    assert result["moved"] is False
    assert (game.x, game.y) == (1, 2)
    assert agent._walls.get(_MAP_ID, set()) == set()
    assert _blocker_tiles(agent, _MAP_ID) == {(2, 2)}
    assert agent._object_blockers[_MAP_ID][0].get("slot") == 1

    press_agent = make_agent()
    press_game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    press_game.facing = 0x0C
    _run_press(press_agent, press_game, ["RIGHT"])
    assert press_agent._walls.get(_MAP_ID, set()) == set()
    assert _blocker_tiles(press_agent, _MAP_ID) == {(2, 2)}


def test_object_removed_reopens_path() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(5) for y in range(5) if y != 2 or x in (0, 4)}
    game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        blocked=blocked,
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    first = _run_goto(agent, game, 3, 2)
    assert first["arrived"] is False
    assert first.get("no_path") is True
    assert _blocker_tiles(agent, _MAP_ID) == {(2, 2)}
    assert agent._walls.get(_MAP_ID, set()) == set()

    game.set_objects([])
    status = game.state()["status"]
    with patch.object(agent, "state", side_effect=game.state):
        walls, hops, bounds = agent._pathing_walls(status, _MAP_ID)
        reachable = reachable_tiles((1, 2), walls, hops=hops, bounds=bounds)
    assert (3, 2) in reachable
    assert _blocker_tiles(agent, _MAP_ID) == set()

    game.x, game.y = 1, 2
    second = _run_goto(agent, game, 3, 2)
    assert second["arrived"] is True
    assert (game.x, game.y) == (3, 2)


def test_object_move_follows_or_clears_blocker() -> None:
    agent = make_agent()
    game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    _run_move(agent, game, "RIGHT")
    assert _blocker_tiles(agent, _MAP_ID) == {(2, 2)}

    game.set_objects([{"x": 2, "y": 3, "stationary": False, "slot": 1}])
    status = game.state()["status"]
    with patch.object(agent, "state", side_effect=game.state):
        agent._sync_object_blockers(status)
        walls, hops, bounds = agent._pathing_walls(status, _MAP_ID)
        reachable = reachable_tiles((1, 2), walls, hops=hops, bounds=bounds)
    assert _blocker_tiles(agent, _MAP_ID) == {(2, 3)}
    assert (2, 2) in reachable
    assert (2, 3) not in reachable


def test_terrain_block_without_object_still_learns_wall() -> None:
    agent = make_agent()
    game = SpriteGrid(5, 5, start=(1, 2), blocked={(2, 2)}, objects=[])
    result = _run_move(agent, game, "RIGHT")
    assert result["moved"] is False
    assert "1,2,RIGHT" in agent._walls.get(_MAP_ID, set())
    assert agent._object_blockers == {}


def test_migrate_map61_walls_from_fake_sprite_ram() -> None:
    memory = _memory()
    _place(memory, 1, x=12, y=6)
    _place(memory, 2, x=13, y=6)
    objects = read_map_objects(
        SymbolMap(labels=dict(_LABELS)),
        lambda address: memory.get(address, 0),
        limit=None,
    )
    assert {(obj["x"], obj["y"]) for obj in objects} == {(12, 6), (13, 6)}

    agent = make_agent()
    agent.restore_history(
        {
            "notes": "",
            "walls": {str(_MOON_MAP): list(_MOON_WALLS)},
            "world": {},
            "meta": {},
        }
    )
    status = _moon_status(objects)
    walls, hops, bounds = agent._pathing_walls(status, _MOON_MAP)
    sealed = reachable_tiles((13, 7), walls, hops=hops, bounds=bounds)
    assert (13, 5) not in sealed
    assert agent._walls.get(_MOON_MAP, set()) == set()
    assert _blocker_tiles(agent, _MOON_MAP) == {(12, 6), (13, 6)}

    # One object gone: the corridor north reopens.
    memory[0xC100 + 2 * 0x10] = 0
    remaining = read_map_objects(
        SymbolMap(labels=dict(_LABELS)),
        lambda address: memory.get(address, 0),
        limit=None,
    )
    assert {(obj["x"], obj["y"]) for obj in remaining} == {(12, 6)}
    opened = _moon_status(remaining)
    walls, hops, bounds = agent._pathing_walls(opened, _MOON_MAP)
    reachable = reachable_tiles((13, 7), walls, hops=hops, bounds=bounds)
    assert (13, 5) in reachable
    assert _blocker_tiles(agent, _MOON_MAP) == {(12, 6)}


def test_old_memory_format_still_loads() -> None:
    restored = history_from_payload(
        {"notes": "keep", "walls": {"1": ["4,5,UP"]}, "world": {}, "meta": {}}
    )
    assert restored["object_blockers"] == {}
    agent = make_agent()
    agent.restore_history(
        {
            "notes": "keep",
            "walls": {"1": ["4,5,UP"]},
            "world": {},
            "meta": {},
        }
    )
    assert agent._notes == "keep"
    assert agent._walls == {1: {"4,5,UP"}}
    assert agent._object_blockers == {}


def test_goto_reports_blocked_by_object() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(5) for y in range(5) if y != 2 or x in (0, 4)}
    game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        blocked=blocked,
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    result = _run_goto(agent, game, 3, 2)
    assert result.get("no_path") is True
    assert result.get("blocked_by_object") == {"x": 2, "y": 2}
    lowered = str(result).lower()
    for banned in ("fossil", "pick up", "interact", "press a"):
        assert banned not in lowered


def test_known_walls_omit_object_edges() -> None:
    agent = make_agent()
    game = SpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": True, "slot": 1}],
    )
    _run_move(agent, game, "RIGHT")
    with patch.object(agent, "state", side_effect=game.state):
        text = agent._observation_text(game.state()["status"])
    assert "KNOWN WALLS" not in text
    assert "VISIBLE OBJECTS:" in text
    assert "- object at (2,2), stationary, adjacent RIGHT" in text
    assert "slot" not in text.lower().split("visible objects:", 1)[1].split("goal:", 1)[0]


class LeavingSpriteGrid(SpriteGrid):
    """Sprite occupies the destination during input, then leaves during settle."""

    def __init__(self, *args: Any, leave_after_failures: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.leave_after_failures = leave_after_failures

    def sequence(self, steps: list[dict[str, Any]]) -> dict[str, Any]:
        result = super().sequence(steps)
        if self.failed_attempts >= self.leave_after_failures:
            self.set_objects([])
        return result


def test_sprite_leaving_during_settle_does_not_learn_terrain_wall() -> None:
    move_agent = make_agent()
    move_game = LeavingSpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": False, "slot": 1}],
        leave_after_failures=2,
    )
    moved = _run_move(move_agent, move_game, "RIGHT")
    assert moved["moved"] is False
    assert move_agent._walls.get(_MAP_ID, set()) == set()
    assert move_agent._object_blockers == {}

    press_agent = make_agent()
    press_game = LeavingSpriteGrid(
        5,
        5,
        start=(1, 2),
        objects=[{"x": 2, "y": 2, "stationary": False, "slot": 1}],
        leave_after_failures=1,
    )
    press_game.facing = 0x0C
    _run_press(press_agent, press_game, ["RIGHT"])
    assert press_agent._walls.get(_MAP_ID, set()) == set()
    assert press_agent._object_blockers == {}


def test_ledge_hop_respects_object_on_landing() -> None:
    agent = make_agent()
    blocked = {(x, y) for x in range(5) for y in range(6) if x in (0, 4) or y in (0, 5)}
    game = SpriteGrid(
        5,
        6,
        start=(2, 1),
        blocked=blocked,
        ledges={(1, 2): "DOWN", (2, 2): "DOWN", (3, 2): "DOWN"},
        objects=[{"x": 2, "y": 3, "stationary": True, "slot": 1}],
    )
    status = game.state()["status"]
    agent._object_blockers[_MAP_ID] = [{"x": 2, "y": 3, "slot": 1}]
    with patch.object(agent, "state", side_effect=game.state):
        walls, hops, bounds = agent._pathing_walls(status, _MAP_ID)
        reachable = reachable_tiles((2, 1), walls, hops=hops, bounds=bounds)
    assert (2, 3) not in reachable

    result = _run_goto(agent, game, 2, 3)
    assert result["arrived"] is False
    assert result.get("arrived_adjacent") is True
    assert (game.x, game.y) != (2, 3)
    assert agent._walls.get(_MAP_ID, set()) == set()
    assert _blocker_tiles(agent, _MAP_ID) == {(2, 3)}

    bump_agent = make_agent()
    bump_game = SpriteGrid(
        5,
        6,
        start=(2, 1),
        blocked=blocked,
        ledges={(1, 2): "DOWN", (2, 2): "DOWN", (3, 2): "DOWN"},
        objects=[{"x": 2, "y": 3, "stationary": True, "slot": 1}],
    )
    bumped = _run_move(bump_agent, bump_game, "DOWN")
    assert bumped["moved"] is False
    assert bump_agent._walls.get(_MAP_ID, set()) == set()
    assert _blocker_tiles(bump_agent, _MAP_ID) == {(2, 3)}


def test_object_blockers_round_trip_in_history() -> None:
    agent = make_agent()
    agent._object_blockers = {61: [{"x": 12, "y": 6, "slot": 1}]}
    payload = agent.serialize_history()
    restored = make_agent()
    restored.restore_history(payload)
    assert restored._object_blockers == {61: [{"x": 12, "y": 6, "slot": 1}]}


def _legacy_migrate_object_walls(
    agent, status: dict[str, Any], map_id: int, objects: list[dict[str, Any]]
) -> None:
    """Pre-change migrate: rebuild collision once per learned wall."""
    walls = agent._walls.get(map_id)
    if not walls:
        return
    occupied = {
        (int(obj["x"]), int(obj["y"])): obj
        for obj in objects
    }
    changed = False
    for entry in list(walls):
        try:
            ex, ey, direction = entry.split(",")
            x, y = int(ex), int(ey)
            _terrain, hops, _bounds = agent._collision_constraints(status)
            land = hops.get((x, y, direction))
            dest = land if land is not None else agent._step_destination(x, y, direction)
        except ValueError:
            continue
        occupant = occupied.get(dest) if dest is not None else None
        if occupant is None or dest is None:
            continue
        walls.discard(entry)
        agent._record_object_blocker(map_id, dest[0], dest[1], occupant)
        changed = True
    if changed:
        if not walls:
            agent._walls.pop(map_id, None)
        agent._durable_memory_dirty = True


def _ledge_migrate_fixture() -> tuple[Any, dict[str, Any], set[str]]:
    blocked = {(x, y) for x in range(8) for y in range(8) if x in (0, 7) or y in (0, 7)}
    game = SpriteGrid(
        8,
        8,
        start=(2, 2),
        blocked=blocked,
        ledges={(2, 3): "DOWN", (3, 3): "DOWN", (4, 3): "DOWN"},
        objects=[
            {"x": 3, "y": 4, "stationary": True, "slot": 1},
            {"x": 5, "y": 2, "stationary": True, "slot": 2},
        ],
    )
    walls = {
        "3,2,DOWN",  # hop takeoff; landing holds slot 1
        "4,2,RIGHT",  # step onto slot 2
        "1,1,UP",  # terrain, no object
        "3,4,UP",  # step onto the ledge tile, not a hop
        "6,2,LEFT",
        "not-a-wall",
    }
    return game, game.state()["status"], walls


def test_migrate_object_walls_matches_legacy_path_with_ledges() -> None:
    game, status, walls = _ledge_migrate_fixture()
    objects = status["objects"]

    old = make_agent()
    new = make_agent()
    old._walls[_MAP_ID] = set(walls)
    new._walls[_MAP_ID] = set(walls)
    _legacy_migrate_object_walls(old, status, _MAP_ID, objects)
    new._migrate_object_walls(status, _MAP_ID, objects)

    assert new._walls.get(_MAP_ID, set()) == old._walls.get(_MAP_ID, set())
    assert new._object_blockers == old._object_blockers
    assert new._durable_memory_dirty == old._durable_memory_dirty
    assert "3,2,DOWN" not in new._walls.get(_MAP_ID, set())
    assert "4,2,RIGHT" not in new._walls.get(_MAP_ID, set())
    assert "1,1,UP" in new._walls.get(_MAP_ID, set())
    assert _blocker_tiles(new, _MAP_ID) == {(3, 4), (5, 2)}

    old_obs = make_agent()
    new_obs = make_agent()
    old_obs._walls[_MAP_ID] = set(walls)
    new_obs._walls[_MAP_ID] = set(walls)
    with patch.object(old_obs, "state", side_effect=game.state), patch.object(
        old_obs,
        "_migrate_object_walls",
        side_effect=lambda st, map_id, objs: _legacy_migrate_object_walls(
            old_obs, st, map_id, objs
        ),
    ):
        old_text = old_obs._observation_text(status)
    with patch.object(new_obs, "state", side_effect=game.state):
        new_text = new_obs._observation_text(status)
    assert new_text == old_text
    assert new_obs._walls.get(_MAP_ID, set()) == old_obs._walls.get(_MAP_ID, set())
    assert new_obs._object_blockers == old_obs._object_blockers


def test_migrate_object_walls_builds_collision_constraints_once() -> None:
    _game, status, walls = _ledge_migrate_fixture()
    agent = make_agent()
    agent._walls[_MAP_ID] = set(walls)
    calls = {"n": 0}
    original = agent._collision_constraints

    def counted(payload: dict[str, Any]):
        calls["n"] += 1
        return original(payload)

    with patch.object(agent, "_collision_constraints", side_effect=counted):
        agent._migrate_object_walls(status, _MAP_ID, status["objects"])
    assert calls["n"] == 1
    assert len(walls) > 1
    hops = agent._collision_constraints(status)[1]
    assert agent._move_destination(status, 3, 2, "DOWN") == (3, 4)
    assert agent._destination_from_hops(hops, 3, 2, "DOWN") == (3, 4)
