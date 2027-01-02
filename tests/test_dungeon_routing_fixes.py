"""Unit tests for fair Gen 1 dungeon/overworld routing fixes (H1, H2, H3, H4, H6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.actions import (
    BattleController,
    BattleEnv,
    NavigationController,
    NavigationEnv,
)
from harness.config import HarnessConfig
from harness.durable_memory import (
    atomic_write_json,
    durable_payload,
    history_from_payload,
    live_memory_path,
    load_memory_file,
)
from harness.examples.gym_agent import GymAgent
from harness.memory import (
    ROUTE_LOOP_PINGPONG_TRIPS,
    ROUTE_LOOP_PREFIX,
    DiagnosticsEnv,
    LoopDiagnostics,
    WorldMemory,
    detect_pingpong,
    parse_warps,
)
from harness.perception import format_visible_objects
from harness.runtime.autoplay import BIT_ON_DUNGEON_WARP, WINDOW_HIDDEN_Y


def _make_agent(config: HarnessConfig | None = None) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


class _BidirectionalDungeonGame:
    """Two-floor cave with ladders on both floors so landing lands on a listed exit."""

    def __init__(
        self,
        *,
        src_map: int = 60,
        src_name: str = "Mt Moon B1F",
        src_start: tuple[int, int] = (13, 28),
        src_ladder: tuple[int, int] = (13, 27),
        dst_map: int = 61,
        dst_name: str = "Mt Moon B2F",
        dst_landing: tuple[int, int] = (15, 27),
        dst_exits: list[dict[str, Any]] | None = None,
        return_dest: tuple[int, int, int, str] | None = None,
    ) -> None:
        self.src_map = src_map
        self.src_name = src_name
        self.src_ladder = src_ladder
        self.dst_map = dst_map
        self.dst_name = dst_name
        self.dst_landing = dst_landing
        self.dst_exits = (
            list(dst_exits)
            if dst_exits is not None
            else [{"x": dst_landing[0], "y": dst_landing[1], "to": src_name}]
        )
        self.return_dest = return_dest or (src_map, src_ladder[0], src_ladder[1], src_name)
        self.map_id = src_map
        self.map_name = src_name
        self.x, self.y = src_start
        self.facing = 0x04
        self.status_flags3 = 0
        self._pending: tuple[int, int, int, str] | None = None
        self._fade = 0

    def _exits(self) -> list[dict[str, Any]]:
        if self.map_id == self.src_map:
            return [{"x": self.src_ladder[0], "y": self.src_ladder[1], "to": self.dst_name}]
        if self.map_id == self.dst_map:
            return list(self.dst_exits)
        return []

    def state(self) -> dict[str, Any]:
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {
                "x": self.x,
                "y": self.y,
                "facing": self.facing,
                "walk_counter": 0,
                "joy_ignore": 0,
                "status_flags3": self.status_flags3,
                "status_flags5": 0,
                "status_flags6": 0,
                "status_flags7": 0,
                "movement_flags": 0,
                "font_loaded": 0,
                "window_y": WINDOW_HIDDEN_Y,
            },
            "status": {
                "game_started": True,
                "battle": None,
                "map_id": self.map_id,
                "map_name": self.map_name,
                "party": [],
                "badges": [],
                "money": 0,
                "exits": self._exits(),
                "connections": {},
                "collision": {"width": 32, "height": 32, "impassable": [], "hops": []},
            },
        }

    def press(self, button: str) -> None:
        deltas = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
        facing = {"DOWN": 0x00, "UP": 0x04, "LEFT": 0x08, "RIGHT": 0x0C}
        if button not in deltas:
            return
        if self.facing != facing[button]:
            self.facing = facing[button]
            return
        dx, dy = deltas[button]
        nx, ny = self.x + dx, self.y + dy
        if not (0 <= nx < 32 and 0 <= ny < 32):
            return
        self.x, self.y = nx, ny
        if self.map_id == self.src_map and (nx, ny) == self.src_ladder:
            self._pending = (
                self.dst_map,
                self.dst_landing[0],
                self.dst_landing[1],
                self.dst_name,
            )
            self._fade = 2
            self.status_flags3 = BIT_ON_DUNGEON_WARP
        elif self.map_id == self.dst_map and (nx, ny) == self.dst_landing:
            self._pending = self.return_dest
            self._fade = 2
            self.status_flags3 = BIT_ON_DUNGEON_WARP

    def sequence(self, _steps: list[dict[str, Any]]) -> None:
        if self._pending is None:
            return
        self._fade -= 1
        if self._fade <= 0:
            self.map_id, self.x, self.y, self.map_name = self._pending
            self._pending = None
            self.status_flags3 = 0


def test_h1_bidirectional_warp_recording_tag_route_promotion_and_oneway_override() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    game = _BidirectionalDungeonGame()

    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        moved = agent._single_step("UP", 60)

    assert moved is True
    assert game.map_id == 61 and (game.x, game.y) == (15, 27)
    assert agent._warps["60,13,27"] == {
        "map_id": 61,
        "x": 15,
        "y": 27,
        "name": "Mt Moon B2F",
    }
    assert agent._warps["61,15,27"] == {
        "map_id": 60,
        "x": 13,
        "y": 27,
        "name": "Mt Moon B1F",
        "inferred_return": True,
    }

    with patch.object(agent, "state", side_effect=game.state):
        obs = agent._observation_text(game.state()["status"])
    assert (
        "(15,27) -> Mt Moon B1F reachable leads back to Mt Moon B1F (13,27) [arrived from here]"
        in obs
    )
    assert "unknown" not in obs.split("EXITS on this map:", 1)[1].splitlines()[0]

    route = agent._world_memory.find_discovered_route(61, 60, start_pos=(15, 27))
    assert route is not None
    assert len(route) == 1
    assert route[0]["kind"] == "warp"
    assert (route[0]["x"], route[0]["y"]) == (15, 27)
    assert route[0]["to_map"] == 60

    epoch_before_return = agent._route_epoch
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        assert agent._single_step("DOWN", 61) is True
        assert agent._single_step("UP", 61) is True

    assert game.map_id == 60
    assert agent._warps["61,15,27"] == {
        "map_id": 60,
        "x": 13,
        "y": 27,
        "name": "Mt Moon B1F",
    }
    assert "inferred_return" not in agent._warps["61,15,27"]
    assert agent._route_epoch == epoch_before_return


def test_h1_oneway_warp_does_not_clobber_verified_and_updates_inferred_on_outbound() -> None:
    mem = WorldMemory()
    discoveries = 0

    def bump() -> None:
        nonlocal discoveries
        discoveries += 1

    mem.record_warp(61, 15, 27, 62, 4, 4, "Secret Room", on_discovery=bump)
    assert discoveries == 1
    assert (
        mem.record_warp(
            61, 15, 27, 60, 13, 27, "Mt Moon B1F", inferred_return=True
        )
        is False
    )
    assert mem.warps["61,15,27"] == {
        "map_id": 62,
        "x": 4,
        "y": 4,
        "name": "Secret Room",
    }

    assert (
        mem.record_warp(
            70, 5, 5, 69, 2, 2, "Silph 2F", inferred_return=True
        )
        is True
    )
    assert mem.warps["70,5,5"]["inferred_return"] is True
    assert (
        mem.record_warp(
            70, 5, 5, 75, 9, 9, "Silph 7F", on_discovery=bump
        )
        is True
    )
    assert discoveries == 2
    assert mem.warps["70,5,5"] == {
        "map_id": 75,
        "x": 9,
        "y": 9,
        "name": "Silph 7F",
    }


def test_h1_non_exit_landing_skips_inferred_return_and_durable_json_compat(
    tmp_path: Path,
) -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    game = _BidirectionalDungeonGame(
        dst_landing=(15, 27),
        dst_exits=[{"x": 2, "y": 2, "to": "Mt Moon 1F"}],
    )
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        assert agent._single_step("UP", 60) is True
    assert "60,13,27" in agent._warps
    assert "61,15,27" not in agent._warps

    legacy_parsed = parse_warps(
        {
            "60,13,27": {"map_id": 61, "x": 15, "y": 27, "name": "Mt Moon B2F"},
            "61,15,27": {
                "map_id": 60,
                "x": 13,
                "y": 27,
                "name": "Mt Moon B1F",
                "inferred_return": True,
            },
        }
    )
    assert "inferred_return" not in legacy_parsed["60,13,27"]
    assert legacy_parsed["61,15,27"]["inferred_return"] is True

    path = tmp_path / "pokeblue.sav.memory.json"
    identity = {
        "rom": "pokeblue",
        "player_name": "BLUE",
        "player_id": 7,
        "play_time": "1:00",
        "play_minutes": 60,
    }
    atomic_write_json(
        path,
        durable_payload({"warps": legacy_parsed}, identity=identity, goal=""),
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    restored = WorldMemory()
    restored.restore(history_from_payload(loaded))
    assert restored.warps == legacy_parsed

    atomic_write_json(
        live_memory_path(path),
        durable_payload(
            {
                "warps": {
                    "61,15,27": {
                        "map_id": 60,
                        "x": 13,
                        "y": 27,
                        "name": "Mt Moon B1F",
                    }
                }
            },
            identity={**identity, "play_time": "1:05", "play_minutes": 65},
            goal="",
        ),
    )
    report = restored.merge_live_warps(loaded, identity, path)
    assert report["added_from_live"] == 1
    assert "inferred_return" not in restored.warps["61,15,27"]


def test_h1_eval_format_exits_sorts_reachable_before_unreachable_before_cap() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    blocked = [[5, y] for y in range(20)]
    exits = [{"x": 10 + i, "y": 2, "to": f"Far {i}"} for i in range(25)]
    exits.append({"x": 2, "y": 2, "to": "Local Ladder"})
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": exits,
        "connections": {},
        "collision": {"width": 40, "height": 20, "impassable": blocked, "hops": []},
    }
    state = {"pokemon": {"x": 2, "y": 3, "facing": 0x04}, "status": status}
    with patch.object(agent, "state", return_value=state):
        lines = agent._format_exits(status, 2, 3, exits)
    assert len(lines) == 24
    assert lines[0].startswith("(2,2) -> unknown reachable")
    assert all("not reachable from here" in line for line in lines[1:])


def test_h2_nearest_reachable_connection_coord_and_goto_lands_cleanly() -> None:
    blocked = {(x, 0) for x in range(12) if x not in {9, 10}}
    blocked.update({(x, 2) for x in range(8)})
    x, y = 2, 4
    map_id = 14

    def _state() -> dict[str, Any]:
        return {
            "pokemon": {
                "x": x,
                "y": y,
                "facing": 0x04,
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
            "status": {
                "game_started": True,
                "battle": None,
                "map_id": map_id,
                "map_name": "Route 3",
                "exits": [],
                "connections": {"north": "Route 4", "south": "Pewter City"},
                "collision": {
                    "width": 12,
                    "height": 6,
                    "impassable": sorted(blocked) + [(cx, 5) for cx in range(12)],
                    "hops": [],
                },
            },
        }

    facing = [0x04]
    pos = [2, 4]
    deltas = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    codes = {"DOWN": 0x00, "UP": 0x04, "LEFT": 0x08, "RIGHT": 0x0C}

    def live_state() -> dict[str, Any]:
        s = _state()
        s["pokemon"]["x"], s["pokemon"]["y"] = pos[0], pos[1]
        s["pokemon"]["facing"] = facing[0]
        return s

    def press(button: str) -> None:
        if button not in deltas:
            return
        if facing[0] != codes[button]:
            facing[0] = codes[button]
            return
        dx, dy = deltas[button]
        nx, ny = pos[0] + dx, pos[1] + dy
        if 0 <= nx < 12 and 0 <= ny < 6 and (nx, ny) not in blocked:
            pos[0], pos[1] = nx, ny

    mem = WorldMemory()
    nav = NavigationController(
        mem,
        NavigationEnv(
            state=live_state,
            status=lambda: live_state()["status"],
            press=press,
            sequence=lambda _s: None,
            should_stop=lambda: False,
            rom_oracle_nav=lambda: False,
        ),
    )

    st = live_state()["status"]
    conns = nav.format_connections(st, pos[0], pos[1], st["connections"])
    assert conns == [
        "north -> unknown (reachable at (9,0))",
        "south -> unknown (not reachable from here)",
    ]

    mem.record_connection(14, "north", 15, "Route 4", src_name="Route 3")
    conns_known = nav.format_connections(st, pos[0], pos[1], st["connections"])
    assert conns_known[0] == "north -> Route 4 (reachable at (9,0))"

    res = nav.tool_goto(9, 0)
    assert res["arrived"] is True
    assert (pos[0], pos[1]) == (9, 0)

    tie_status: dict[str, Any] = {
        "map_id": 14,
        "connections": {"north": "Route 4"},
        "exits": [],
        "collision": {
            "width": 10,
            "height": 4,
            "impassable": [(x_i, 0) for x_i in range(10) if x_i not in {3, 7}],
            "hops": [],
        },
    }
    tie_lines = nav.format_connections(tie_status, 5, 2, tie_status["connections"])
    assert tie_lines == ["north -> Route 4 (reachable at (3,0))"]


def test_h3_visible_objects_reachability_tagging_sorting_and_dead_end_area_exits() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    blocked = [[5, y] for y in range(12)]
    objects = [
        {"x": 7, "y": y_i, "slot": y_i + 1, "sprite_name": f"far npc {y_i}", "stationary": True}
        for y_i in range(8)
    ]
    objects.append(
        {"x": 1, "y": 10, "slot": 10, "sprite_name": "pocket rocket", "stationary": True}
    )
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": objects,
        "bg_objects": [
            {"x": 8, "y": 2, "kind": "sign"},
            {"x": 2, "y": 4, "kind": "sign"},
        ],
        "exits": [
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 9, "y": 2, "to": "Mt Moon B1F"},
            {"x": 9, "y": 8, "to": "Mt Moon B1F"},
        ],
        "connections": {},
        "collision": {
            "width": 12,
            "height": 12,
            "impassable": blocked + [[1, 10]],
            "hops": [],
        },
    }
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )
    state = {"pokemon": {"x": 2, "y": 3, "facing": 0x04}, "status": status}
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(status)

    assert (
        "AREA EXITS: only 1 reachable exit from here: (2,2) "
        "(leads back to Mt Moon B1F (13,27); arrived from here); "
        "2 other exits on this map are in disconnected areas."
        in obs
    )
    vis_block = obs.split("VISIBLE OBJECTS:\n", 1)[1].split("\nEXPLORED:", 1)[0]
    vis_lines = vis_block.splitlines()
    sprite_lines = [line for line in vis_lines if "npc" in line or "pocket rocket" in line]
    assert len(sprite_lines) == 8
    assert sprite_lines[0] == "- pocket rocket at (1,10), stationary"
    assert all(line.endswith(", not reachable from here") for line in sprite_lines[1:])

    sign_lines = [line for line in vis_lines if "sign at" in line]
    assert sign_lines == [
        "- sign at (2,4), adjacent DOWN",
        "- sign at (8,2), not reachable from here",
    ]

    direct = format_visible_objects(
        status,
        2,
        3,
        reachable={(2, 3), (2, 2), (2, 4), (1, 9)},
    )
    assert direct[0] == "- pocket rocket at (1,10), stationary"
    assert direct[1].endswith(", not reachable from here")


def test_h3_area_exits_not_emitted_when_multiple_exits_or_connection_reachable() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )
    two_exits_status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": [
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 4, "y": 4, "to": "Mt Moon B1F"},
        ],
        "connections": {},
        "collision": {"width": 8, "height": 8, "impassable": [], "hops": []},
    }
    state = {"pokemon": {"x": 2, "y": 3, "facing": 0x04}, "status": two_exits_status}
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(two_exits_status)
    assert "AREA EXITS:" not in obs

    with_conn = {**two_exits_status, "exits": [{"x": 2, "y": 2, "to": "Mt Moon B1F"}], "connections": {"north": "Route 4"}}
    state_conn = {"pokemon": {"x": 2, "y": 3, "facing": 0x04}, "status": with_conn}
    with patch.object(agent, "state", return_value=state_conn):
        obs_conn = agent._observation_text(with_conn)
    assert "AREA EXITS:" not in obs_conn


def test_h4_route_loop_ignores_stray_tiles_and_pre_epoch_transitions() -> None:
    turn = 0
    diag = LoopDiagnostics(DiagnosticsEnv(turn_counter=lambda: turn))

    stale_and_fresh: list[dict[str, Any]] = [
        {"from_map": 60, "from_x": 13, "from_y": 27, "to_map": 61, "to_x": 15, "to_y": 27, "turn": 1, "tick": 1, "epoch": 0},
        {"from_map": 61, "from_x": 15, "from_y": 27, "to_map": 60, "to_x": 13, "to_y": 27, "turn": 2, "tick": 2, "epoch": 0},
    ]
    for idx in range(ROUTE_LOOP_PINGPONG_TRIPS):
        stale_and_fresh.append(
            {"from_map": 60, "from_x": 13, "from_y": 27, "to_map": 61, "to_x": 15, "to_y": 27, "turn": 10 + idx * 2, "tick": 10 + idx * 2, "epoch": 1}
        )
        stale_and_fresh.append(
            {"from_map": 61, "from_x": 15, "from_y": 27, "to_map": 60, "to_x": 13, "to_y": 27, "turn": 11 + idx * 2, "tick": 11 + idx * 2, "epoch": 1}
        )
    detected = detect_pingpong(stale_and_fresh, route_epoch=1)
    assert detected is not None
    assert detected["count"] == ROUTE_LOOP_PINGPONG_TRIPS
    assert "60<->61 via (13,27)/(15,27)" in detected["line"]

    agent = _make_agent(HarnessConfig.eval_preset())

    def _st(map_id: int, x: int, y: int, *, bag: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return {
            "pokemon": {
                "x": x,
                "y": y,
                "font_loaded": 0,
                "window_y": WINDOW_HIDDEN_Y,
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
                "battle": None,
                "map_id": map_id,
                "map_name": f"map {map_id}",
                "party": [],
                "badges": [],
                "money": 0,
                "bag": bag if bag is not None else [{"name": "Potion", "quantity": 2}],
                "exits": [],
                "connections": {},
            },
        }

    def obs_at(map_id: int, x: int, y: int, *, bag: list[dict[str, Any]] | None = None) -> str:
        nonlocal turn
        turn += 1
        agent._turn_counter = turn
        state = _st(map_id, x, y, bag=bag)
        with patch.object(agent, "state", return_value=state):
            agent._record_tile_visit(state["status"])
            return agent._observation_text(state["status"])

    obs_at(60, 13, 27)
    last_obs = ""
    for step in range(ROUTE_LOOP_PINGPONG_TRIPS):
        obs_at(61, 15, 27)
        agent._remember_tile(61, 16 + step, 27)
        last_obs = obs_at(60, 13, 27)
        agent._remember_tile(60, 12 - step, 27)

    assert ROUTE_LOOP_PREFIX in last_obs
    assert "60<->61 via (13,27)/(15,27)" in last_obs

    after_potion_use = obs_at(60, 13, 27, bag=[{"name": "Potion", "quantity": 1}])
    assert ROUTE_LOOP_PREFIX in after_potion_use

    after_fossil = obs_at(
        60,
        13,
        27,
        bag=[
            {"name": "Potion", "quantity": 1},
            {"name": "Helix Fossil", "quantity": 1, "key_item": True},
        ],
    )
    assert ROUTE_LOOP_PREFIX not in after_fossil
    assert agent._route_loop_note is None

    diag.clear()
    assert diag.route_epoch == 0


def test_h6_run_away_stops_immediately_when_battle_ends_mid_sequence() -> None:
    class _MidSequenceEscapeSim:
        def __init__(self, drop_after_button: str) -> None:
            self.in_battle = True
            self.drop_after_button = drop_after_button
            self.presses: list[str] = []

        def state(self) -> dict[str, Any]:
            battle = (
                {
                    "kind": "wild",
                    "enemy_species": "Zubat",
                    "enemy_level": 8,
                    "enemy_hp": 16,
                    "enemy_max_hp": 16,
                    "my": {"species": "Squirtle", "hp": 25, "max_hp": 25, "moves": []},
                }
                if self.in_battle
                else None
            )
            return {
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {"in_battle": 1 if self.in_battle else 0},
                "status": {
                    "map_id": 61,
                    "money": 500,
                    "battle": battle,
                    "battle_result": 2 if not self.in_battle else 0,
                    "party": [
                        {
                            "slot": 1,
                            "species": "Squirtle",
                            "nickname": "SQUIRTLE",
                            "level": 12,
                            "hp": 25,
                            "max_hp": 25,
                        }
                    ],
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            if button == self.drop_after_button:
                self.in_battle = False

        def sequence(self, _steps: list[dict[str, Any]]) -> None:
            return None

    for trigger, expected_prefix in (
        ("B", ["B"]),
        ("UP", ["B", "UP"]),
        ("DOWN", ["B", "UP", "LEFT", "DOWN"]),
    ):
        sim = _MidSequenceEscapeSim(trigger)
        ctrl = BattleController(
            BattleEnv(
                state=sim.state,
                status=lambda s=sim: s.state()["status"],
                press=sim.press,
                sequence=sim.sequence,
                should_stop=lambda: False,
            )
        )
        res = ctrl.run_away()
        assert res == {"attempts": 1, "escaped": True, "outcome": "escaped"}
        assert ctrl.run_confirmed is True
        assert sim.presses[: len(expected_prefix)] == expected_prefix
        overworld_presses = sim.presses[len(expected_prefix) :]
        assert all(btn == "A" for btn in overworld_presses)
        assert not any(btn in {"UP", "DOWN", "LEFT", "RIGHT"} for btn in overworld_presses)


def test_h3_observation_reuses_single_reachable_bfs_per_turn() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "party": [],
        "badges": [],
        "money": 0,
        "objects": [
            {"x": 2, "y": 4, "slot": 1, "sprite_name": "rocket", "stationary": True}
        ],
        "exits": [
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 7, "y": 2, "to": "Mt Moon B1F"},
        ],
        "connections": {"north": "Route 4"},
        "collision": {
            "width": 10,
            "height": 8,
            "impassable": [[5, y] for y in range(8)] + [[x, 0] for x in range(10)],
            "hops": [],
        },
    }
    state = {"pokemon": {"x": 2, "y": 3, "facing": 0x04}, "status": status}
    from harness.actions import navigation as nav_mod

    with patch.object(agent, "state", return_value=state), patch.object(
        nav_mod, "reachable_tiles", wraps=nav_mod.reachable_tiles
    ) as bfs_spy:
        agent._observation_text(status)
    assert bfs_spy.call_count == 1


def test_h4_new_connection_and_objective_change_reset_route_loop() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._diagnostics.route_loop_note = {
        "line": f"{ROUTE_LOOP_PREFIX} visited maps 60<->61 3 times",
        "maps": [60, 61],
        "count": 3,
        "idle": 0,
    }
    epoch0 = agent._route_epoch
    agent._world_memory.record_connection(
        14, "north", 15, "Route 4", src_name="Route 3", on_discovery=agent._mark_route_discovery
    )
    assert agent._route_epoch == epoch0 + 1
    assert agent._route_loop_note is None

    agent._diagnostics.route_loop_note = {
        "line": f"{ROUTE_LOOP_PREFIX} visited maps 60<->61 3 times",
        "maps": [60, 61],
        "count": 3,
        "idle": 0,
    }
    agent._working_memory.notes_objective_key = "mt-moon"
    agent._sync_memory_lifecycle("cerulean", None, None)
    assert agent._route_epoch == epoch0 + 2
    assert agent._route_loop_note is None


def test_stream_preset_preserves_legacy_exit_order_and_connection_label() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    status: dict[str, Any] = {
        "game_started": True,
        "battle": None,
        "map_id": 14,
        "map_name": "Route 3",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": [
            {"x": 7, "y": 1, "to": "Far Exit"},
            {"x": 1, "y": 1, "to": "Near Exit"},
        ],
        "connections": {"north": "Route 4"},
        "collision": {
            "width": 10,
            "height": 5,
            "impassable": [[4, y] for y in range(5)],
            "hops": [],
        },
    }
    state = {"pokemon": {"x": 1, "y": 2, "facing": 0x04}, "status": status}
    with patch.object(stream_agent, "state", return_value=state):
        exits = stream_agent._format_exits(status, 1, 2, status["exits"])
        conns = stream_agent._format_connections(status, 1, 2, status["connections"])
    assert exits[0].startswith("(7,1) -> Far Exit not reachable from here")
    assert exits[1].startswith("(1,1) -> Near Exit reachable")
    assert conns == ["north -> Route 4 (reachable)"]


def test_h1_find_discovered_route_prefers_verified_multihop_over_inferred_return() -> None:
    mem = WorldMemory()
    mem.record_warp(71, 5, 5, 70, 2, 2, "Silph 2F", inferred_return=True)
    mem.record_warp(71, 9, 9, 72, 3, 3, "Silph 4F")
    mem.record_warp(72, 4, 4, 70, 8, 8, "Silph 2F")

    verified_route = mem.find_discovered_route(71, 70, start_pos=(5, 5))
    assert verified_route is not None
    assert len(verified_route) == 2
    assert [hop["to_map"] for hop in verified_route] == [72, 70]
    assert (verified_route[0]["x"], verified_route[0]["y"]) == (9, 9)

    fallback_mem = WorldMemory()
    fallback_mem.record_warp(61, 15, 27, 60, 13, 27, "Mt Moon B1F", inferred_return=True)
    fallback_route = fallback_mem.find_discovered_route(61, 60, start_pos=(15, 27))
    assert fallback_route is not None
    assert len(fallback_route) == 1
    assert (fallback_route[0]["x"], fallback_route[0]["y"]) == (15, 27)
    assert fallback_route[0]["to_map"] == 60


def test_h4_transient_bag_unreadable_does_not_reset_route_epoch_or_clear_route_loop() -> None:
    turn = 0
    diag = LoopDiagnostics(DiagnosticsEnv(turn_counter=lambda: turn))
    bag_items = [
        {"name": "Potion", "quantity": 2},
        {"name": "Helix Fossil", "quantity": 1, "key_item": True},
    ]

    def _status(
        map_id: int,
        *,
        bag_readable: bool = True,
        bag: list[dict[str, Any]] | None = None,
        badges: list[str] | None = None,
    ) -> dict[str, Any]:
        return {
            "game_started": True,
            "battle": None,
            "map_id": map_id,
            "map_name": f"map {map_id}",
            "bag_readable": bag_readable,
            "bag": bag if bag is not None else (list(bag_items) if bag_readable else []),
            "badges": list(badges) if badges is not None else [],
        }

    diag.sync_route_loop(_status(60), 13, 27)
    epoch_start = diag.route_epoch

    for step in range(ROUTE_LOOP_PINGPONG_TRIPS):
        turn += 1
        diag.sync_route_loop(_status(61, bag_readable=(step != 1)), 15, 27)
        assert diag.route_epoch == epoch_start
        turn += 1
        diag.sync_route_loop(_status(60, bag_readable=True), 13, 27)
        assert diag.route_epoch == epoch_start

    assert diag.route_loop_note is not None
    assert "60<->61 via (13,27)/(15,27)" in diag.route_loop_note["line"]

    turn += 1
    diag.sync_route_loop(_status(60, bag_readable=False), 13, 27)
    assert diag.route_epoch == epoch_start
    assert diag.route_loop_note is not None

    turn += 1
    diag.sync_route_loop(_status(60, bag_readable=True), 13, 27)
    assert diag.route_epoch == epoch_start
    assert diag.route_loop_note is not None

    turn += 1
    diag.sync_route_loop(_status(60, bag_readable=False, badges=["Boulder"]), 13, 27)
    assert diag.route_epoch == epoch_start + 1
    assert diag.route_loop_note is None


