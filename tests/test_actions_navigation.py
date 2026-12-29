from __future__ import annotations

from typing import Any

from harness.actions import (
    BIT_TRAINER_BATTLE,
    NavigationController,
    NavigationEnv,
    astar,
    bg_pc_tile,
    choose_goto_approach_tile,
    collision_constraints,
    connection_edge_tiles,
    reachable_tiles,
    solid_goto_tile,
    source_warp_tile,
    unexplored_edges,
    warp_tiles,
)
from harness.examples.gym_agent import (
    GymAgent,
    astar as gym_astar,
    reachable_tiles as gym_reachable_tiles,
    unexplored_edges as gym_unexplored_edges,
)
from harness.memory.world import DELTA, WorldMemory
from harness.runtime.autoplay import (
    BIT_FONT_LOADED,
    BIT_ON_DUNGEON_WARP,
    WINDOW_HIDDEN_Y,
)

FACING_CODE = {"DOWN": 0x00, "UP": 0x04, "LEFT": 0x08, "RIGHT": 0x0C}


class _FakeNavWorld:
    def __init__(
        self,
        width: int,
        height: int,
        start: tuple[int, int],
        *,
        map_id: int = 10,
        map_name: str = "Route 1",
        impassable: set[tuple[int, int]] | None = None,
        hops: list[dict[str, Any]] | None = None,
        objects: list[dict[str, Any]] | None = None,
        bg_objects: list[dict[str, Any]] | None = None,
        exits: list[dict[str, Any]] | None = None,
        connections: dict[str, str] | None = None,
        crossings: dict[str, list[tuple[int, int]]] | None = None,
        warps_to: dict[tuple[int, int], tuple[int, int, int, str]] | None = None,
        facing: str = "DOWN",
        has_warp_flags: bool = True,
    ) -> None:
        self.width = width
        self.height = height
        self.x, self.y = start
        self.map_id = map_id
        self.map_name = map_name
        self.impassable = set(impassable or ())
        self.hops = list(hops or [])
        self.objects = [dict(o) for o in (objects or [])]
        self.bg_objects = [dict(o) for o in (bg_objects or [])]
        self.exits = [dict(e) for e in (exits or [])]
        self.connections = dict(connections or {})
        self.crossings = crossings
        self.warps_to = dict(warps_to or {})
        self.facing = FACING_CODE[facing]
        self.has_warp_flags = has_warp_flags
        self.battle: dict[str, Any] | None = None
        self.pokemon_extra: dict[str, Any] = {}
        self.pressed: list[str] = []
        self.waits: list[int] = []
        self.on_step_hook: Any = None
        self.warp_frames_left = 0
        self.pending_warp_dest: tuple[int, int, int, str] | None = None

    def _collision(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "impassable": sorted(self.impassable),
            "hops": list(self.hops),
        }
        if self.crossings is not None:
            payload["crossings"] = {
                k: list(v) for k, v in self.crossings.items()
            }
        return payload

    def state(self) -> dict[str, Any]:
        pokemon: dict[str, Any] = {
            "x": self.x,
            "y": self.y,
            "facing": self.facing,
            "walk_counter": 0,
            "joy_ignore": 0,
            "font_loaded": 0,
            "window_y": WINDOW_HIDDEN_Y,
        }
        if self.has_warp_flags:
            pokemon["status_flags3"] = (
                BIT_ON_DUNGEON_WARP if self.warp_frames_left > 0 else 0
            )
            pokemon["movement_flags"] = 0
        pokemon.update(self.pokemon_extra)
        status: dict[str, Any] = {
            "game_started": True,
            "map_id": self.map_id,
            "map_name": self.map_name,
            "battle": self.battle,
            "collision": self._collision(),
            "objects": [dict(o) for o in self.objects],
            "bg_objects": [dict(o) for o in self.bg_objects],
            "exits": [dict(e) for e in self.exits],
            "connections": dict(self.connections),
        }
        return {"pokemon": pokemon, "status": status}

    def press(self, button: str) -> None:
        self.pressed.append(button)
        if button not in DELTA or self.battle is not None:
            return
        if self.pokemon_extra.get("font_loaded", 0) & BIT_FONT_LOADED:
            return
        if self.pokemon_extra.get("status_flags7", 0) & BIT_TRAINER_BATTLE:
            return
        target_facing = FACING_CODE[button]
        if self.facing != target_facing:
            self.facing = target_facing
            return
        dx, dy = DELTA[button]
        nx, ny = self.x + dx, self.y + dy
        for hop in self.hops:
            if (hop["x"], hop["y"], hop["dir"]) == (self.x, self.y, button):
                nx, ny = hop["land_x"], hop["land_y"]
                break
        if not (0 <= nx < self.width and 0 <= ny < self.height):
            return
        if (nx, ny) in self.impassable:
            return
        if any((o["x"], o["y"]) == (nx, ny) for o in self.objects):
            return
        self.x, self.y = nx, ny
        if self.on_step_hook is not None:
            self.on_step_hook(self)
        if (nx, ny) in self.warps_to:
            dest = self.warps_to[(nx, ny)]
            self.pending_warp_dest = dest
            self.warp_frames_left = 16

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step.get("frames") or 0)
                self.waits.append(frames)
                if self.warp_frames_left > 0:
                    self.warp_frames_left = max(0, self.warp_frames_left - frames)
                    if self.warp_frames_left == 0 and self.pending_warp_dest is not None:
                        dst_map, dst_x, dst_y, dst_name = self.pending_warp_dest
                        self.map_id = dst_map
                        self.x = dst_x
                        self.y = dst_y
                        self.map_name = dst_name
                        self.pending_warp_dest = None


def _make_controller(
    game: _FakeNavWorld,
    *,
    world: WorldMemory | None = None,
    clock: int = 1,
    suppress_nudge: bool = False,
    recorded_warps: list[tuple[int, int, int, int, int, int]] | None = None,
) -> tuple[NavigationController, WorldMemory]:
    mem = world if world is not None else WorldMemory()
    warps_log = recorded_warps if recorded_warps is not None else []
    env = NavigationEnv(
        state=game.state,
        status=lambda: game.state()["status"],
        press=game.press,
        sequence=game.sequence,
        should_stop=lambda: False,
        failed_goto_clock=lambda: clock,
        suppress_interact_nudge=lambda _a, _m, _tx, _ty: suppress_nudge,
        on_warp_recorded=lambda sm, sx, sy, dm, dx, dy: warps_log.append(
            (sm, sx, sy, dm, dx, dy)
        ),
    )
    return NavigationController(mem, env), mem


def test_astar_handles_walls_ledges_and_warp_avoidance() -> None:
    collision_status = {
        "collision": {
            "width": 5,
            "height": 5,
            "impassable": [(1, 2), (2, 1), (2, 2), (2, 3)],
            "hops": [{"x": 1, "y": 1, "dir": "DOWN", "land_x": 1, "land_y": 3}],
            "pair_edges": [{"x": 3, "y": 2, "dir": "RIGHT"}],
        }
    }
    walls, hops, bounds = collision_constraints(collision_status)
    assert bounds == (5, 5)
    assert "3,2,RIGHT" in walls
    assert hops == {(1, 1, "DOWN"): (1, 3)}

    path = astar((1, 0), (1, 4), walls, hops=hops, bounds=bounds)
    assert path == ["DOWN", "DOWN", "DOWN"]

    up_path = astar((1, 3), (1, 1), walls, hops=hops, bounds=bounds)
    assert up_path == ["LEFT", "UP", "UP", "RIGHT"]

    avoid_warp = frozenset({(1, 2)})
    open_walls: set[str] = set()
    around = astar((1, 1), (1, 3), open_walls, avoid=avoid_warp, bounds=(5, 5))
    assert around is not None
    assert len(around) == 4
    onto = astar((1, 1), (1, 2), open_walls, avoid=avoid_warp, bounds=(5, 5))
    assert onto == ["DOWN"]

    sealed = {"0,0,RIGHT", "0,0,DOWN"}
    assert astar((0, 0), (2, 2), sealed, bounds=(3, 3)) is None


def test_reachable_tiles_unexplored_edges_and_connection_edges() -> None:
    walls = {"1,0,RIGHT", "1,1,RIGHT", "1,2,RIGHT"}
    reached = reachable_tiles((0, 0), walls, bounds=(3, 3))
    assert reached == {(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)}

    edges = unexplored_edges(
        reached, {(0, 0), (0, 1)}, (0, 1), walls, bounds=(3, 3), cap=2
    )
    assert edges == [(1, 1), (0, 2)]

    status = {
        "collision": {
            "width": 3,
            "height": 3,
            "impassable": [(0, 2)],
            "crossings": {"south": [(1, 2), (2, 2)]},
        }
    }
    assert connection_edge_tiles(status, "south", (3, 3), learned={"1,2,DOWN"}) == [
        (2, 2)
    ]


def test_choose_goto_approach_pc_and_warp_skip() -> None:
    status = {
        "collision": {"width": 5, "height": 5, "impassable": [(2, 1)]},
        "bg_objects": [{"x": 2, "y": 1, "kind": "PC/computer"}],
        "exits": [{"x": 3, "y": 1, "to": "outside"}],
    }
    walls, hops, bounds = collision_constraints(status)
    assert bg_pc_tile(status, 2, 1) is True
    assert solid_goto_tile(status, 2, 1) is True
    approach = choose_goto_approach_tile(
        status, 1, 1, 2, 1, walls, hops, bounds, warp_tiles(status)
    )
    assert approach == (2, 2)

    assert source_warp_tile(status, 2, 1, "RIGHT") == (3, 1)


def test_controller_tool_move_walks_records_wall_and_blocks_in_battle() -> None:
    game = _FakeNavWorld(5, 5, (1, 1), impassable={(3, 1)}, facing="RIGHT")
    nav, mem = _make_controller(game)

    res = nav.tool_move("RIGHT", 4)
    assert res["moved"] is True
    assert res["walked"] == 1
    assert (res["to"]["x"], res["to"]["y"]) == (2, 1)
    assert "2,1,RIGHT" in mem.walls[10]

    game.battle = {"kind": "wild", "enemy_species": "Pidgey"}
    blocked = nav.tool_move("LEFT", 1)
    assert blocked["in_battle"] is True
    assert blocked["walked"] == 0
    assert "error" in blocked


def test_controller_goto_approach_adjacent_and_nudge_toggle() -> None:
    game = _FakeNavWorld(
        5,
        5,
        (1, 1),
        objects=[{"x": 3, "y": 1, "slot": 2, "stationary": True}],
        facing="DOWN",
    )
    nav, _mem = _make_controller(game)
    res = nav.tool_goto(3, 1)
    assert res["arrived"] is False
    assert res["arrived_adjacent"] is True
    assert res["facing_target"] is True
    assert (game.x, game.y) == (2, 1)
    assert game.facing == FACING_CODE["RIGHT"]
    assert "press A to interact" in res["message"]
    assert "A" not in game.pressed

    game_quiet = _FakeNavWorld(
        5,
        5,
        (2, 1),
        objects=[{"x": 3, "y": 1, "slot": 2, "stationary": True}],
        facing="RIGHT",
    )
    quiet_nav, _ = _make_controller(game_quiet, suppress_nudge=True)
    quiet_res = quiet_nav.tool_goto(3, 1)
    assert quiet_res["arrived_adjacent"] is True
    assert quiet_res["message"] == "arrived adjacent and facing the target"


def test_controller_goto_sprite_blocker_reopens_when_sprite_moves() -> None:
    game = _FakeNavWorld(
        5,
        3,
        (0, 1),
        impassable={(2, 0), (2, 2)},
        objects=[{"x": 2, "y": 1, "slot": 3, "stationary": True}],
        facing="RIGHT",
    )
    nav, mem = _make_controller(game, clock=5)

    res = nav.tool_goto(4, 1)
    assert res["no_path"] is True
    assert res["blocked_by_object"] == {"x": 2, "y": 1}
    assert mem.walls.get(10, set()) == set()
    assert mem.object_blockers[10] == [{"x": 2, "y": 1, "slot": 3}]
    assert len(mem.failed_gotos) == 1

    game.objects.clear()
    res2 = nav.tool_goto(4, 1)
    assert res2["arrived"] is True
    assert (game.x, game.y) == (4, 1)
    assert mem.object_blockers == {}
    assert mem.failed_gotos == []


def test_controller_goto_records_interrupt_and_clears_on_arrival() -> None:
    game = _FakeNavWorld(6, 3, (0, 1), facing="RIGHT")

    def trigger_wild(g: _FakeNavWorld) -> None:
        if (g.x, g.y) == (2, 1):
            g.battle = {"kind": "wild", "enemy_species": "Rattata"}

    game.on_step_hook = trigger_wild
    nav, mem = _make_controller(game)
    res = nav.tool_goto(5, 1)
    assert res["arrived"] is False
    assert res["in_battle"] is True
    assert res["interrupted"] == "interrupted by wild battle"
    assert mem.pending_goto is not None
    assert mem.pending_goto["tx"] == 5
    assert mem.pending_goto["result"] == "interrupted by wild battle"

    game.battle = None
    game.on_step_hook = None
    res2 = nav.tool_goto(5, 1)
    assert res2["arrived"] is True
    assert mem.pending_goto is None

    dialogue_game = _FakeNavWorld(5, 3, (0, 1), facing="RIGHT")

    def trigger_dialogue(g: _FakeNavWorld) -> None:
        if (g.x, g.y) == (1, 1):
            g.pokemon_extra["font_loaded"] = BIT_FONT_LOADED

    dialogue_game.on_step_hook = trigger_dialogue
    dnav, dmem = _make_controller(dialogue_game)
    dres = dnav.tool_goto(4, 1)
    assert dres["interrupted"] == "interrupted by dialogue"
    assert dmem.pending_goto is not None
    assert dmem.pending_goto["result"] == "interrupted by dialogue"

    trainer_game = _FakeNavWorld(5, 3, (0, 1), facing="RIGHT")
    trainer_game.pokemon_extra["status_flags7"] = BIT_TRAINER_BATTLE
    tnav, _ = _make_controller(trainer_game)
    assert (
        tnav.goto_interrupt_label(trainer_game.state()["status"])
        == "interrupted by trainer battle"
    )


def test_controller_warp_settle_records_warp_and_callbacks() -> None:
    recorded: list[tuple[int, int, int, int, int, int]] = []
    game = _FakeNavWorld(
        5,
        5,
        (2, 2),
        map_id=38,
        map_name="Red's House 2F",
        exits=[{"x": 3, "y": 2, "to": "Red's House 1F"}],
        warps_to={(3, 2): (37, 7, 1, "Red's House 1F")},
        facing="RIGHT",
        has_warp_flags=True,
    )
    nav, mem = _make_controller(game, recorded_warps=recorded)

    res = nav.tool_goto(3, 2)
    assert res["entered_new_map"] is True
    assert res["position"]["map"] == 37
    assert (res["position"]["x"], res["position"]["y"]) == (7, 1)
    assert mem.warps["38,3,2"] == {
        "map_id": 37,
        "x": 7,
        "y": 1,
        "name": "Red's House 1F",
    }
    assert recorded == [(38, 3, 2, 37, 7, 1)]
    assert (3, 2) in mem.tiles[38]


def test_controller_formats_exits_connections_and_explored() -> None:
    game = _FakeNavWorld(
        4,
        3,
        (0, 1),
        map_id=12,
        impassable={(2, 0), (2, 1), (2, 2)},
        exits=[
            {"x": 1, "y": 0, "to": "Mart"},
            {"x": 3, "y": 1, "to": "Gym"},
        ],
        connections={"west": "Route 2", "east": "Route 3"},
    )
    nav, mem = _make_controller(game, clock=3)
    status = game.state()["status"]
    nav.record_failed_goto(12, 0, 1, 3, 1, status)
    mem.record_warp(12, 1, 0, 42, 3, 7, "Viridian Mart")

    exit_lines = nav.format_exits(status, 0, 1, status["exits"])
    assert exit_lines == [
        "(1,0) -> Mart reachable used, leads to Viridian Mart (3,7)",
        "(3,1) -> Gym not reachable from here; goto failed 1x from this area not taken yet",
    ]
    conn_lines = nav.format_connections(status, 0, 1, status["connections"])
    assert conn_lines == [
        "west -> Route 2 (reachable)",
        "east -> Route 3 (not reachable from here)",
    ]
    explored_lines = nav.format_explored(status, 0, 1)
    assert explored_lines[0] == "EXPLORED: you have stood on 2 of 6 tiles you can reach on this map"
    assert explored_lines[1].startswith("UNEXPLORED EDGES:")


def test_gym_agent_composes_navigation_controller_and_reexports(monkeypatch: Any) -> None:
    assert gym_astar is astar
    assert gym_reachable_tiles is reachable_tiles
    assert gym_unexplored_edges is unexplored_edges

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    agent = GymAgent()
    assert isinstance(agent._nav, NavigationController)
    agent._nav_cache_key = ("k",)
    agent._nav_cache = {"exits": {}}
    assert agent._nav.nav_cache_key == ("k",)
    assert agent._nav.nav_cache == {"exits": {}}
