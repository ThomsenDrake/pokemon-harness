"""Circuit breaker skips battle/dialogue turns and keeps unrelated notes."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import (
    CIRCUIT_BREAKER_IDLE_TURNS,
    CIRCUIT_BREAKER_PREFIX,
)
from tests.test_goto_collision import GridGame
from tests.test_gym_agent import make_agent


MAP_ID = 14
MAP_NAME = "Route 3"
LEGACY_STALE = (
    "CIRCUIT BREAKER: I repeated the same actions at (25,10) on Viridian City "
    "for many turns and they did NOT work. That approach is forbidden now. I must "
    "physically move to a different coordinate that matches the GOAL text."
)


def _overworld_state(game: GridGame) -> dict[str, Any]:
    return game.state()


def _observe(agent, state: dict[str, Any]) -> str:
    with patch.object(agent, "state", return_value=state):
        return agent._observation_text(state["status"])


def _battle_state(game: GridGame) -> dict[str, Any]:
    state = game.state()
    state["status"] = {
        **state["status"],
        "battle": {
            "kind": "wild",
            "enemy_species": "PIDGEY",
            "enemy_level": 3,
            "enemy_hp": 12,
            "enemy_max_hp": 12,
            "my": {"species": "SQUIRTLE", "hp": 18, "max_hp": 18, "moves": []},
        },
    }
    state["pokemon"] = {**state["pokemon"], "in_battle": 1}
    return state


def _dialogue_state(game: GridGame) -> dict[str, Any]:
    state = game.state()
    state["pokemon"] = {**state["pokemon"], "font_loaded": 1, "window_y": 0x80}
    return state


def _menu_state(game: GridGame) -> dict[str, Any]:
    state = game.state()
    state["pokemon"] = {**state["pokemon"], "window_y": 0x80}
    return state


def _cutscene_state(game: GridGame) -> dict[str, Any]:
    state = game.state()
    state["pokemon"] = {**state["pokemon"], "joy_ignore": 1}
    return state


def _warp_state(game: GridGame) -> dict[str, Any]:
    state = game.state()
    state["pokemon"] = {**state["pokemon"], "walk_counter": 1}
    return state


def _drive_loop(agent, state: dict[str, Any], turns: int) -> list[str]:
    texts = []
    for _ in range(turns):
        texts.append(_observe(agent, state))
    return texts


def _fire(agent, state: dict[str, Any]) -> None:
    agent._loop_streak = 10
    with patch.object(agent, "state", return_value=state), patch.object(agent, "emit"):
        assert agent._circuit_breaker(state["status"]) is True


def _breaker_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(CIRCUIT_BREAKER_PREFIX))


def test_breaker_silent_across_a_long_battle() -> None:
    agent = make_agent()
    agent._notes = "keep heading to the gym"
    game = GridGame(5, 5, start=(2, 2))
    battle = _battle_state(game)
    texts = _drive_loop(agent, battle, 24)
    assert agent._loop_streak == 0
    with patch.object(agent, "state", return_value=battle), patch.object(agent, "emit") as emit:
        fired = agent._circuit_breaker(battle["status"])
    assert fired is False
    emit.assert_not_called()
    assert agent._notes == "keep heading to the gym"
    assert all("LOOP DETECTED" not in text for text in texts)
    assert all(CIRCUIT_BREAKER_PREFIX not in text for text in texts)

    # A streak already at the threshold still must not fire or rewrite notes in battle.
    agent._loop_streak = 10
    with patch.object(agent, "state", return_value=battle), patch.object(agent, "emit") as emit:
        fired = agent._circuit_breaker(battle["status"])
    assert fired is False
    emit.assert_not_called()
    assert agent._notes == "keep heading to the gym"
    assert agent._loop_streak == 10


def test_dialogue_turns_do_not_count_toward_the_loop_streak() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    _drive_loop(agent, _dialogue_state(game), 20)
    assert agent._loop_streak == 0
    assert agent._recent_positions == []


def test_breaker_still_fires_on_an_overworld_loop() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    _drive_loop(agent, overworld, 17)
    assert agent._loop_streak >= 10
    with patch.object(agent, "state", return_value=overworld), patch.object(agent, "emit") as emit:
        fired = agent._circuit_breaker(overworld["status"])
    assert fired is True
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert agent._circuit_breaker_note is not None
    assert agent._circuit_breaker_note["map_id"] == MAP_ID
    assert (agent._circuit_breaker_note["x"], agent._circuit_breaker_note["y"]) == (2, 2)
    assert CIRCUIT_BREAKER_PREFIX not in agent._notes
    text = _observe(agent, overworld)
    line = _breaker_line(text)
    assert f"map {MAP_ID} (2,2)" in line
    assert "count:" in line
    assert "physically move" not in text
    assert "forbidden" not in line
    assert agent._loop_streak == 1


def test_breaker_records_last_action_and_goto_target() -> None:
    agent = make_agent()
    # Seal (4,4) so goto cannot arrive and the last action stays a failure.
    walls = {(3, 4), (5, 4), (4, 3), (4, 5)}
    game = GridGame(8, 8, start=(2, 2), blocked=walls)
    overworld = _overworld_state(game)
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        result = agent._execute_tool("goto", {"x": 4, "y": 4})
    assert result.get("arrived") is False
    _fire(agent, game.state())
    note = agent._circuit_breaker_note
    assert note is not None
    assert note["tx"] == 4 and note["ty"] == 4
    assert "goto" in note["action"]
    line = _breaker_line(_observe(agent, game.state()))
    assert "target (4,4)" in line
    assert "action:" in line


def test_breaker_preserves_unrelated_notes() -> None:
    agent = make_agent()
    agent._notes = "Mt Moon ladder at (5,7) is the lower floor\n[HUMAN] check the center first"
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    _fire(agent, overworld)
    assert "Mt Moon ladder at (5,7) is the lower floor" in agent._notes
    assert "[HUMAN] check the center first" in agent._notes
    assert CIRCUIT_BREAKER_PREFIX not in agent._notes
    text = _observe(agent, overworld)
    assert text.count(CIRCUIT_BREAKER_PREFIX) == 1
    assert "NOTES:" in text
    assert "Mt Moon ladder" in text

    _fire(agent, overworld)
    assert "Mt Moon ladder at (5,7) is the lower floor" in agent._notes
    assert "[HUMAN] check the center first" in agent._notes
    assert CIRCUIT_BREAKER_PREFIX not in agent._notes
    assert _observe(agent, overworld).count(CIRCUIT_BREAKER_PREFIX) == 1
    assert agent._circuit_breaker_note is not None
    assert agent._circuit_breaker_note["count"] >= 20


def test_breaker_keeps_a_full_scratchpad() -> None:
    agent = make_agent()
    human = "[HUMAN] the Mt Moon ladder is the north one"
    filler = "n" * (1200 - len(human) - 1)
    agent._notes = f"{human}\n{filler}"
    assert len(agent._notes) == 1200
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    _fire(agent, overworld)
    assert human in agent._notes
    assert filler in agent._notes
    assert CIRCUIT_BREAKER_PREFIX not in agent._notes
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, overworld)


def test_repeated_failure_keeps_showing_the_note() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    _drive_loop(agent, overworld, 17)
    _fire(agent, overworld)
    texts = _drive_loop(agent, overworld, 16)
    assert all(CIRCUIT_BREAKER_PREFIX in text for text in texts)
    assert agent._circuit_breaker_note is not None


def test_note_does_not_flap_while_still_near_the_stall() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    overworld = _overworld_state(game)
    _fire(agent, overworld)
    seen = []
    for _ in range(6):
        seen.append(CIRCUIT_BREAKER_PREFIX in _observe(agent, overworld))
    game.x, game.y = 2, 3  # one tile away, still inside the loop neighborhood
    near = game.state()
    seen.append(CIRCUIT_BREAKER_PREFIX in _observe(agent, near))
    assert seen == [True] * 7
    game.x, game.y = 2, 2
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, game.state())


def test_leaving_the_neighborhood_clears_the_note() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    _fire(agent, game.state())
    game.x, game.y = 2, 5  # Manhattan distance 3
    text = _observe(agent, game.state())
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert agent._circuit_breaker_note is None
    game.x, game.y = 2, 2
    # Returning to the tile does not revive a cleared note.
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, game.state())


def test_leaving_the_map_clears_the_note() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    _fire(agent, game.state())
    other = game.state()
    other["status"] = {**other["status"], "map_id": 1, "map_name": "Viridian City"}
    text = _observe(agent, other)
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert agent._circuit_breaker_note is None


def test_successful_move_off_the_spot_clears_the_note() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    _fire(agent, game.state())
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        result = agent._execute_tool("move", {"direction": "RIGHT", "steps": 3})
    assert result["moved"] is True
    assert agent._circuit_breaker_note is None
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, game.state())


def test_battle_holds_the_note_on_the_same_tile() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    overworld = game.state()
    _fire(agent, overworld)
    battle = _battle_state(game)
    texts = _drive_loop(agent, battle, 30)
    assert all(CIRCUIT_BREAKER_PREFIX in text for text in texts)
    assert agent._circuit_breaker_note is not None
    assert agent._circuit_breaker_note["idle"] == 0
    # After the battle, still on the stall tile: the fact remains.
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, overworld)


def test_blackout_map_change_clears_the_note() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    _fire(agent, game.state())
    center = game.state()
    center["status"] = {
        **center["status"],
        "map_id": 41,
        "map_name": "Viridian Pokecenter",
        "battle": None,
    }
    center["pokemon"] = {**center["pokemon"], "x": 3, "y": 6}
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, center)
    assert agent._circuit_breaker_note is None


def test_dialogue_and_menu_hold_the_note() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    _fire(agent, game.state())
    for state in (_dialogue_state(game), _menu_state(game)):
        texts = _drive_loop(agent, state, 12)
        assert all(CIRCUIT_BREAKER_PREFIX in text for text in texts)
        assert agent._circuit_breaker_note is not None
        assert agent._circuit_breaker_note["idle"] == 0
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, game.state())


def test_cutscene_holds_until_the_player_is_free_elsewhere() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    _fire(agent, game.state())
    held = _drive_loop(agent, _cutscene_state(game), 10)
    assert all(CIRCUIT_BREAKER_PREFIX in text for text in held)
    game.x, game.y = 7, 7
    # joy_ignore is also a warp-in-progress signal, so hold until the lock lifts.
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, _cutscene_state(game))
    text = _observe(agent, game.state())
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert agent._circuit_breaker_note is None


def test_warp_holds_stale_coords_then_clears_after_settle() -> None:
    agent = make_agent()
    game = GridGame(12, 12, start=(2, 2))
    _fire(agent, game.state())
    game.x, game.y = 10, 10
    assert CIRCUIT_BREAKER_PREFIX in _observe(agent, _warp_state(game))
    assert agent._circuit_breaker_note is not None
    text = _observe(agent, game.state())
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert agent._circuit_breaker_note is None


def test_surfing_away_clears_like_any_other_position_change() -> None:
    agent = make_agent()
    game = GridGame(10, 10, start=(4, 4))
    _fire(agent, game.state())
    game.x, game.y = 4, 8
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, game.state())


def test_idle_overworld_turns_expire_a_note_that_is_no_longer_looping() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    _fire(agent, game.state())
    game.x, game.y = 3, 2  # still inside the neighborhood, but not hovering
    nearby = game.state()
    for _ in range(CIRCUIT_BREAKER_IDLE_TURNS - 1):
        agent._recent_positions = []
        agent._loop_streak = 0
        assert CIRCUIT_BREAKER_PREFIX in _observe(agent, nearby)
    agent._recent_positions = []
    agent._loop_streak = 0
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, nearby)
    assert agent._circuit_breaker_note is None


def test_idle_expiry_does_not_run_while_the_loop_is_active() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    overworld = game.state()
    _drive_loop(agent, overworld, 17)
    _fire(agent, overworld)
    texts = _drive_loop(agent, overworld, CIRCUIT_BREAKER_IDLE_TURNS + 8)
    assert all(CIRCUIT_BREAKER_PREFIX in text for text in texts)
    assert agent._circuit_breaker_note is not None


def test_observation_keeps_navigation_events_and_bag_lines() -> None:
    agent = make_agent()
    agent._pending_goto = {
        "map_id": MAP_ID,
        "tx": 4,
        "ty": 4,
        "x": 2,
        "y": 2,
        "result": "interrupted by wild battle",
    }
    agent._recent_events = ["12:00 Wild PIDGEY appeared."]
    game = GridGame(5, 5, start=(2, 2))
    state = game.state()
    state["status"] = {
        **state["status"],
        "bag": [{"id": 0x14, "quantity": 1, "name": "Potion", "key_item": False}],
        "bag_readable": True,
        "pc_item_count": 0,
        "party": [],
        "badges": [],
        "money": 0,
    }
    _fire(agent, state)
    text = _observe(agent, state)
    assert "PREVIOUS NAVIGATION:" in text
    assert "RECENT EVENTS:" in text
    assert "BAG: Potion x1" in text
    assert CIRCUIT_BREAKER_PREFIX in text


def test_legacy_stale_note_is_cleared_on_load_and_observe() -> None:
    agent = make_agent()
    agent.restore_history(
        {
            "notes": LEGACY_STALE + "\nladders in Mt Moon",
            "walls": {},
            "world": {},
            "meta": {},
        }
    )
    assert agent._notes == "ladders in Mt Moon"
    assert agent._circuit_breaker_note is not None
    assert (agent._circuit_breaker_note["x"], agent._circuit_breaker_note["y"]) == (25, 10)
    game = GridGame(5, 5, start=(2, 2))
    text = _observe(agent, game.state())
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert "physically move" not in text
    assert "NOTES:" in text
    assert "ladders in Mt Moon" in text
    assert agent._circuit_breaker_note is None


def test_legacy_note_still_at_that_tile_becomes_a_fact() -> None:
    agent = make_agent()
    agent.restore_history(
        {
            "notes": (
                "CIRCUIT BREAKER: I repeated the same actions at (2,2) on Route 3 "
                "for many turns and they did NOT work. That approach is forbidden now."
            ),
            "meta": {},
        }
    )
    game = GridGame(5, 5, start=(2, 2))
    text = _observe(agent, game.state())
    line = _breaker_line(text)
    assert "(2,2)" in line
    assert "physically move" not in text
    assert "forbidden" not in text
    assert CIRCUIT_BREAKER_PREFIX not in agent._notes


def test_unparseable_legacy_breaker_note_is_dropped() -> None:
    agent = make_agent()
    agent.restore_history(
        {
            "notes": "CIRCUIT BREAKER: something went wrong, try a different plan",
            "meta": {},
        }
    )
    assert agent._notes == ""
    assert agent._circuit_breaker_note is None
    game = GridGame(5, 5, start=(2, 2))
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, game.state())


def test_breaker_round_trips_and_old_file_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._circuit_breaker_note = {
        "map_id": MAP_ID,
        "map_name": MAP_NAME,
        "x": 2,
        "y": 2,
        "tx": 4,
        "ty": 1,
        "action": 'goto(4,1) -> no_path',
        "count": 12,
        "idle": 0,
    }
    snapshot = first.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._circuit_breaker_note == first._circuit_breaker_note

    first._durable_memory_applied = True
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 2, "y": 2, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": MAP_ID,
            "map_name": MAP_NAME,
            "party": [],
            "badges": [],
            "money": 0,
        },
    }
    with patch.object(first, "state", return_value=state):
        first._commit_durable_memory(state["status"])
    saved = load_memory_file(path)
    assert saved is not None
    assert saved["circuit_breaker"]["x"] == 2
    assert saved["circuit_breaker"]["count"] == 12

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._circuit_breaker_note is not None
    assert restarted._circuit_breaker_note["count"] == 12

    old_path = tmp_path / "old.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(old_path))
    atomic_write_json(
        old_path,
        {
            "version": 1,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "play_minutes": 190,
            "rom": "pokeblue",
            "notes": LEGACY_STALE + "\nladders in Mt Moon",
            "walls": {},
            "world": {},
            "warps": {},
            "tiles": {},
            "failed_gotos": [],
            "meta": {},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(old_path)
    assert loaded is not None
    assert "circuit_breaker" not in loaded

    old = make_agent()
    old._prepare_durable_memory()
    stale_state = {
        **state,
        "pokemon": {"x": 5, "y": 6, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": {
            **state["status"],
            "map_id": 1,
            "map_name": "Viridian City",
        },
    }
    with patch.object(old, "state", return_value=stale_state), patch.object(
        old, "emit"
    ), patch.object(old, "save_state", return_value={}):
        old._maybe_restore_durable_memory(stale_state)
    assert old._notes == "ladders in Mt Moon"
    # Loaded at Viridian (5,6); the (25,10) legacy stall is already obsolete.
    assert old._circuit_breaker_note is None
    text = _observe(old, stale_state)
    assert CIRCUIT_BREAKER_PREFIX not in text
    assert "physically move" not in text


def test_clear_durable_fields_drops_breaker() -> None:
    agent = make_agent()
    agent._circuit_breaker_note = {
        "map_id": MAP_ID,
        "map_name": MAP_NAME,
        "x": 2,
        "y": 2,
        "tx": None,
        "ty": None,
        "action": "repeated overworld actions",
        "count": 10,
        "idle": 0,
    }
    agent._last_tool = {"name": "move", "args": {}, "result": {}}
    agent._clear_durable_fields()
    assert agent._circuit_breaker_note is None
    assert agent._last_tool is None


def test_note_is_not_recorded_as_the_stall_action() -> None:
    agent = make_agent()
    walls = {(3, 4), (5, 4), (4, 3), (4, 5)}
    game = GridGame(8, 8, start=(2, 2), blocked=walls)
    with patch.object(agent, "state", side_effect=game.state), patch.object(
        agent, "press", side_effect=game.press
    ), patch.object(agent, "sequence", side_effect=game.sequence):
        agent._execute_tool("goto", {"x": 4, "y": 4})
        agent._execute_tool("note", {"text": "remember the north exit"})
    _fire(agent, game.state())
    note = agent._circuit_breaker_note
    assert note is not None
    assert "note" not in note["action"]
    assert "remember the north exit" not in note["action"]
    assert "goto" in note["action"]
    text = _observe(agent, game.state())
    assert "remember the north exit" not in _breaker_line(text)
    assert "failed " not in _breaker_line(text)


def test_detour_that_leaves_the_neighborhood_clears_the_note() -> None:
    agent = make_agent()
    game = GridGame(8, 8, start=(2, 2))
    _fire(agent, game.state())
    game.x, game.y = 5, 2  # Manhattan distance 3, outside the stall radius
    with patch.object(agent, "state", return_value=game.state()):
        agent._record_tile_visit(game.state()["status"])
    assert agent._circuit_breaker_note is None
    game.x, game.y = 2, 3  # back inside the old radius
    assert CIRCUIT_BREAKER_PREFIX not in _observe(agent, game.state())


def test_checkpoint_restore_resets_loop_transients() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 2))
    snapshot = agent.serialize_history()
    agent._loop_streak = 9
    agent._recent_positions = [(MAP_ID, 2, 2)] * 8
    agent._last_tool = {"name": "move", "args": {"direction": "UP"}, "result": {"moved": False}}
    agent.restore_history(snapshot)
    assert agent._loop_streak == 0
    assert agent._recent_positions == []
    assert agent._last_tool is None
    text = _observe(agent, game.state())
    # One restored observation cannot inherit the discarded streak and fire.
    assert agent._loop_streak < 10
    assert CIRCUIT_BREAKER_PREFIX not in text
    with patch.object(agent, "state", return_value=game.state()), patch.object(agent, "emit") as emit:
        assert agent._circuit_breaker(game.state()["status"]) is False
    emit.assert_not_called()
