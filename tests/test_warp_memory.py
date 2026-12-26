"""Learned warp transitions: record settled landings, persist, render on EXITS."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import (
    atomic_write_json,
    durable_payload,
    live_memory_path,
    load_memory_file,
)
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
        "(1,1) -> Mt Moon 1F reachable used, leads to Mt Moon B1F (25,9)"
    )
    assert "not reachable from here" in exits_line
    assert "reachable used, leads to" in exits_line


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


def test_adjacent_stairs_record_the_tile_stepped_onto() -> None:
    """Landing on one stair tile and stepping onto the neighbour must not swap them."""
    agent = make_agent()
    live = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": 7,
            "y": 1,
            "joy_ignore": 0,
            "status_flags3": 0,
            "status_flags5": 0,
            "status_flags6": 0,
            "status_flags7": 0,
            "walk_counter": 0,
            "movement_flags": 0,
            "font_loaded": 0,
            "window_y": 0x90,
            "facing": 0x08,
        },
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 129,
            "map_name": "Celadon Mansion 2F",
            "exits": [
                {"x": 6, "y": 1, "to": "Celadon Mansion 3F"},
                {"x": 7, "y": 1, "to": "Celadon Mansion 1f"},
            ],
            "connections": {},
        },
    }

    def fake_press(button: str) -> None:
        if button == "LEFT" and live["status"]["map_id"] == 129:
            live["status"] = {
                **live["status"],
                "map_id": 130,
                "map_name": "Celadon Mansion 3F",
                "exits": [{"x": 6, "y": 1, "to": "Celadon Mansion 2F"}],
            }
            live["pokemon"] = {**live["pokemon"], "x": 6, "y": 1}

    with patch.object(agent, "state", side_effect=lambda: live), patch.object(
        agent, "press", side_effect=fake_press
    ), patch.object(agent, "sequence"):
        agent._tool_press(["LEFT"])

    assert "129,6,1" in agent._warps
    assert agent._warps["129,6,1"]["map_id"] == 130
    assert "129,7,1" not in agent._warps


class FireRedDoorGame:
    """Fire Red payload has coords only. Door entry/exit finish after the first wait."""

    def __init__(self, *, exiting: bool = False) -> None:
        self.exiting = exiting
        self.waits = 0
        self.warped = False
        self.walked_out = False
        if exiting:
            self.map_id, self.map_name, self.x, self.y = 1024, "Pallet Town Players House 1F", 5, 8
            self.exits = [{"x": 5, "y": 8, "to": "Pallet Town"}]
        else:
            self.map_id, self.map_name, self.x, self.y = 768, "Pallet Town", 6, 8
            self.exits = [{"x": 6, "y": 7, "to": "Pallet Town Players House 1F"}]

    def state(self) -> dict[str, Any]:
        return {
            "rom": {"filename": "pokefirered.gba"},
            "pokemon": {"map_id": self.map_id, "x": self.x, "y": self.y, "party_count": 0},
            "status": {
                "game_started": True,
                "battle": None,
                "map_id": self.map_id,
                "map_name": self.map_name,
                "party": [],
                "badges": [],
                "money": 0,
                "exits": list(self.exits),
                "connections": {},
            },
        }

    def press(self, button: str) -> None:
        if self.exiting and button == "DOWN" and not self.warped:
            self.x, self.y = 5, 8
            return
        if not self.exiting and button == "UP" and not self.warped:
            self.x, self.y = 6, 7

    def sequence(self, _commands: list[dict[str, Any]]) -> None:
        self.waits += 1
        if not self.warped and self.waits >= 4:
            self.warped = True
            if self.exiting:
                self.map_id, self.map_name = 768, "Pallet Town"
                self.x, self.y = 6, 7
                self.exits = [{"x": 6, "y": 7, "to": "Pallet Town Players House 1F"}]
            else:
                self.map_id, self.map_name = 1024, "Pallet Town Players House 1F"
                self.x, self.y = 5, 8
                self.exits = [{"x": 5, "y": 8, "to": "Pallet Town"}]
            return
        if self.exiting and self.warped and not self.walked_out and self.waits >= 8:
            self.walked_out = True
            self.x, self.y = 6, 8


def test_firered_door_entry_records_after_delayed_map_change() -> None:
    agent = make_agent()
    game = FireRedDoorGame()
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        agent._tool_press(["UP"])
    assert agent._warps["768,6,7"]["map_id"] == 1024
    assert (agent._warps["768,6,7"]["x"], agent._warps["768,6,7"]["y"]) == (5, 8)


def test_firered_door_exit_waits_for_walk_out() -> None:
    agent = make_agent()
    game = FireRedDoorGame(exiting=True)
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        agent._tool_press(["DOWN"])
    recorded = agent._warps["1024,5,8"]
    assert recorded["map_id"] == 768
    assert (recorded["x"], recorded["y"]) == (6, 8)
    assert (recorded["x"], recorded["y"]) != (6, 7)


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


def _restart_state(*, play_time: str = "3:10") -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 9, "y": 9},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": play_time,
            "map_id": 3,
            "map_name": "Cerulean City",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }


def _identity(*, play_time: str, play_minutes: int) -> dict[str, Any]:
    return {
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": play_time,
        "play_minutes": play_minutes,
        "rom": "pokeblue",
    }


def _filler_warps(count: int) -> dict[str, dict[str, Any]]:
    return {
        f"1,{index},0": {
            "map_id": 2,
            "x": index,
            "y": 1,
            "name": "filler",
        }
        for index in range(count)
    }


_LIVE_ONLY_WARPS = {
    "230,2,0": {"map_id": 3, "x": 9, "y": 9, "name": "Cerulean City"},
    "3,9,9": {"map_id": 230, "x": 2, "y": 0, "name": "Cerulean Badge House"},
    "63,3,7": {"map_id": 3, "x": 13, "y": 16, "name": "Cerulean City"},
}


def test_restart_keeps_live_only_warps_and_rolls_back_notes(
    monkeypatch, tmp_path: Path
) -> None:
    """Committed snapshot has 39 warps; `.live` has 42. Restart must keep 42."""
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    committed_warps = _filler_warps(39)
    live_warps = {**committed_warps, **_LIVE_ONLY_WARPS}
    assert len(committed_warps) == 39
    assert len(live_warps) == 42

    atomic_write_json(
        path,
        durable_payload(
            {
                "notes": "notes from the last in-game save",
                "warps": committed_warps,
                "last_ingame_save_unix": 1_700_000_000.0,
            },
            identity=_identity(play_time="3:10", play_minutes=190),
            goal="Reach Cerulean City",
        ),
    )
    atomic_write_json(
        live_memory_path(path),
        durable_payload(
            {
                "notes": "notes written after the last in-game save",
                "warps": live_warps,
                "last_ingame_save_unix": 1_700_000_000.0,
            },
            identity=_identity(play_time="3:11", play_minutes=191),
            goal="Reach Cerulean City",
        ),
    )

    events: list[tuple[str, dict[str, Any]]] = []
    restarted = make_agent()
    restarted._prepare_durable_memory()
    state = _restart_state(play_time="3:10")
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)

    assert len(restarted._warps) == 42
    for key, dest in _LIVE_ONLY_WARPS.items():
        assert restarted._warps[key] == dest
    assert restarted._notes == "notes from the last in-game save"
    assert restarted._last_ingame_save_unix == 1_700_000_000.0

    warp_events = [
        payload
        for kind, payload in events
        if kind == "lifecycle" and payload.get("status") == "durable_warps_merged"
    ]
    assert warp_events == [
        {
            "status": "durable_warps_merged",
            "committed": 39,
            "live": 42,
            "kept": 42,
            "added_from_live": 3,
            "dropped": 0,
        }
    ]


def test_restart_drops_live_warps_from_a_different_trainer(
    monkeypatch, tmp_path: Path
) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    committed_warps = _filler_warps(39)
    atomic_write_json(
        path,
        durable_payload(
            {"notes": "saved", "warps": committed_warps},
            identity=_identity(play_time="3:10", play_minutes=190),
            goal="Reach Cerulean City",
        ),
    )
    atomic_write_json(
        live_memory_path(path),
        durable_payload(
            {"notes": "other trainer", "warps": {**committed_warps, **_LIVE_ONLY_WARPS}},
            identity={
                "player_name": "RED",
                "player_id": 99,
                "play_time": "3:11",
                "play_minutes": 191,
                "rom": "pokeblue",
            },
            goal="Reach Cerulean City",
        ),
    )

    events: list[tuple[str, dict[str, Any]]] = []
    restarted = make_agent()
    restarted._prepare_durable_memory()
    state = _restart_state()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)

    assert len(restarted._warps) == 39
    assert "230,2,0" not in restarted._warps
    warp_events = [
        payload
        for kind, payload in events
        if kind == "lifecycle" and payload.get("status") == "durable_warps_merged"
    ]
    assert len(warp_events) == 1
    assert warp_events[0]["committed"] == 39
    assert warp_events[0]["live"] == 42
    assert warp_events[0]["kept"] == 39
    assert warp_events[0]["added_from_live"] == 0
    assert warp_events[0]["dropped"] == 3
    assert "player_id" in str(warp_events[0].get("live_skip"))
