"""Learned warp transitions: record settled landings, persist, render on EXITS."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import BIT_ON_DUNGEON_WARP
from tests.test_exit_reachability import _observe, _split_map
from tests.test_gym_agent import make_agent


_MT_MOON_1F = 59
_MT_MOON_B1F = 60
_SRC_EXITS = [
    {"x": 5, "y": 5, "to": "Mt Moon B1F"},
    {"x": 17, "y": 11, "to": "Mt Moon B1F"},
]


class WarpGame:
    """One ladder: UP from (5,6) warps 1F (5,5) -> B1F. Fade holds the old tile."""

    def __init__(self, *, fade_waits: int = 3) -> None:
        self.phase = "src"
        self.fade_waits_needed = fade_waits
        self.fade_waits = 0
        self.x, self.y = 5, 6
        self.map_id = _MT_MOON_1F
        self.map_name = "Mt Moon 1f"
        self.joy_ignore = 0
        self.status_flags3 = 0
        self.walk_counter = 0

    def _exits(self) -> list[dict[str, Any]]:
        if self.map_id == _MT_MOON_1F:
            return list(_SRC_EXITS)
        return [{"x": 5, "y": 5, "to": "Mt Moon 1f"}]

    def state(self) -> dict[str, Any]:
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {
                "x": self.x,
                "y": self.y,
                "joy_ignore": self.joy_ignore,
                "status_flags3": self.status_flags3,
                "status_flags5": 0,
                "status_flags6": 0,
                "status_flags7": 0,
                "walk_counter": self.walk_counter,
                "movement_flags": 0,
                "font_loaded": 0,
                "window_y": 0x90,
                "facing": 0x04,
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
            },
        }

    def press(self, button: str) -> None:
        if self.phase != "src" or button != "UP":
            return
        # WarpFound2 writes wCurMap before the landing tile is committed.
        # joy_ignore stays clear so a plain move-settle would sample the old tile.
        self.phase = "fade"
        self.map_id = _MT_MOON_B1F
        self.map_name = "Mt Moon B1F"
        self.x, self.y = 5, 6
        self.status_flags3 = BIT_ON_DUNGEON_WARP

    def sequence(self, _commands: list[dict[str, Any]]) -> None:
        if self.phase != "fade":
            return
        self.fade_waits += 1
        if self.fade_waits >= self.fade_waits_needed:
            self.phase = "settled"
            self.x, self.y = 25, 9
            self.status_flags3 = 0


def _run_press(agent, game: WarpGame, buttons: list[str]) -> dict[str, Any]:
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._tool_press(buttons)


def _run_step(agent, game: WarpGame) -> bool:
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        return agent._single_step("UP", _MT_MOON_1F)


def test_press_records_settled_warp_destination() -> None:
    agent = make_agent()
    game = WarpGame()
    result = _run_press(agent, game, ["UP"])
    assert result["entered_new_map"] is True
    assert agent._warps == {
        "59,5,5": {"map_id": 60, "x": 25, "y": 9, "name": "Mt Moon B1F"},
    }


def test_single_step_records_settled_coords_not_mid_fade() -> None:
    agent = make_agent()
    game = WarpGame(fade_waits=4)
    moved = _run_step(agent, game)
    assert moved is True
    recorded = agent._warps["59,5,5"]
    assert (recorded["x"], recorded["y"]) == (25, 9)
    assert (recorded["x"], recorded["y"]) != (5, 6)
    assert recorded["map_id"] == _MT_MOON_B1F


def test_untaken_warp_is_not_recorded_and_reverse_is_not_inferred() -> None:
    agent = make_agent()
    game = WarpGame()
    _run_press(agent, game, ["UP"])
    assert "59,17,11" not in agent._warps
    assert "60,5,5" not in agent._warps
    assert list(agent._warps) == ["59,5,5"]


def test_connection_crossing_is_not_recorded_as_a_warp() -> None:
    agent = make_agent()
    live = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": 10,
            "y": 0,
            "joy_ignore": 0,
            "status_flags5": 0,
            "font_loaded": 0,
            "window_y": 0x90,
            "facing": 0x04,
        },
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 12,
            "map_name": "Route 1",
            "exits": [],
            "connections": {"north": "Viridian City"},
        },
    }

    def fake_press(button: str) -> None:
        if button == "UP":
            live["status"] = {
                **live["status"],
                "map_id": 1,
                "map_name": "Viridian City",
                "connections": {"south": "Route 1"},
            }
            live["pokemon"] = {**live["pokemon"], "x": 10, "y": 35}

    with patch.object(agent, "state", side_effect=lambda: live), patch.object(
        agent, "press", side_effect=fake_press
    ), patch.object(agent, "sequence"):
        result = agent._tool_press(["UP"])
    assert result["entered_new_map"] is True
    assert agent._warps == {}


def test_exits_annotate_taken_and_untaken_warps() -> None:
    agent = make_agent()
    game = _split_map(start=(1, 2))
    exits = [
        {"x": 5, "y": 1, "to": "Mt Moon B1F"},
        {"x": 1, "y": 1, "to": "Mt Moon 1F"},
    ]
    agent._warps["14,1,1"] = {
        "map_id": 60,
        "x": 25,
        "y": 9,
        "name": "Mt Moon B1F",
    }
    text = _observe(agent, game, exits)
    exits_line = next(line for line in text.splitlines() if line.startswith("EXITS on this map:"))
    assert exits_line == (
        "EXITS on this map: (5,1) -> Mt Moon B1F not reachable from here not taken yet; "
        "(1,1) -> Mt Moon 1F reachable leads to Mt Moon B1F (25,9), been there"
    )
    assert "not reachable from here" in exits_line
    assert "reachable leads to" in exits_line


def test_warp_memory_round_trips_through_checkpoint_and_disk(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._warps = {
        "59,5,5": {"map_id": 60, "x": 25, "y": 9, "name": "Mt Moon B1F"},
    }
    snapshot = first.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._warps == first._warps

    first._durable_memory_applied = True
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 5, "y": 6},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
            "map_name": "Mt Moon 1f",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])

    saved = load_memory_file(path)
    assert saved is not None
    assert saved["warps"]["59,5,5"]["x"] == 25
    assert saved["warps"]["59,5,5"]["y"] == 9

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._warps == first._warps


def test_old_memory_file_without_warps_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    atomic_write_json(
        path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": "ladders in Mt Moon",
            "walls": {"59": ["5,6,RIGHT"]},
            "world": {"59": {"name": "Mt Moon 1f"}},
            "meta": {"reached": ["get-starter"]},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    assert "warps" not in loaded

    restarted = make_agent()
    restarted._prepare_durable_memory()
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
        },
    }
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._notes == "ladders in Mt Moon"
    assert restarted._walls == {59: {"5,6,RIGHT"}}
    assert restarted._warps == {}
