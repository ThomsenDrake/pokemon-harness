"""Interrupted goto memory: persist the unfinished target, render it, summarize it."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import BIT_TRAINER_BATTLE
from tests.test_exit_reachability import _observe
from tests.test_goto_collision import GridGame, _PRESS_FRAMES, _DELTA, _run_goto, _run_move
from tests.test_gym_agent import make_agent


MAP_ID = 59
MAP_NAME = "Mt Moon 1f"
TARGET = (5, 5)
START = (1, 1)


class InterruptGame(GridGame):
    """Open grid that stops goto after a few successful steps."""

    def __init__(
        self,
        start: tuple[int, int] = START,
        interrupt_after: int = 2,
        interrupt: str = "wild",
    ) -> None:
        super().__init__(8, 8, start)
        self.interrupt_after = interrupt_after
        self.interrupt = interrupt
        self.walks = 0
        self.battle: dict[str, Any] | None = None

    def press(self, button: str) -> None:
        if self.battle or self.font_loaded or self.status_flags7 & BIT_TRAINER_BATTLE:
            self.frames += _PRESS_FRAMES
            if button in _DELTA:
                self.attempts += 1
            return
        before = (self.x, self.y)
        super().press(button)
        if (self.x, self.y) == before:
            return
        self.walks += 1
        if self.walks < self.interrupt_after:
            return
        if self.interrupt == "wild":
            self.battle = {"kind": "wild"}
        elif self.interrupt == "trainer":
            self.battle = {"kind": "trainer"}
        elif self.interrupt == "dialogue":
            self.font_loaded = 1
        elif self.interrupt == "trainer_sight":
            self.status_flags7 |= BIT_TRAINER_BATTLE

    def state(self) -> dict[str, Any]:
        payload = super().state()
        payload["status"]["battle"] = self.battle
        payload["status"]["map_id"] = MAP_ID
        payload["status"]["map_name"] = MAP_NAME
        return payload


def _pending_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("PREVIOUS NAVIGATION:"))


def test_wild_battle_interrupt_is_recorded_and_shown() -> None:
    agent = make_agent()
    game = InterruptGame(interrupt="wild")
    result = _run_goto(agent, game, *TARGET)
    assert result["arrived"] is False
    assert result["in_battle"] is True
    assert result["interrupted"] == "interrupted by wild battle"
    assert agent._pending_goto == {
        "map_id": MAP_ID,
        "tx": 5,
        "ty": 5,
        "x": game.x,
        "y": game.y,
        "result": "interrupted by wild battle",
    }

    game.battle = None
    text = _observe(agent, game, [])
    line = _pending_line(text)
    assert line == (
        f"PREVIOUS NAVIGATION: target map {MAP_ID} (5,5) | "
        f"result: interrupted by wild battle | last position ({game.x},{game.y}) | reached: no"
    )
    lowered = line.lower()
    assert "you should" not in lowered
    assert "try" not in lowered
    assert text.count("PREVIOUS NAVIGATION:") == 1


def test_trainer_battle_and_dialogue_interrupts_use_observed_cause() -> None:
    trainer = make_agent()
    trainer_game = InterruptGame(interrupt="trainer")
    trainer_result = _run_goto(trainer, trainer_game, *TARGET)
    assert trainer_result["interrupted"] == "interrupted by trainer battle"
    assert trainer._pending_goto["result"] == "interrupted by trainer battle"

    sight = make_agent()
    sight_game = InterruptGame(interrupt="trainer_sight")
    sight_result = _run_goto(sight, sight_game, *TARGET)
    assert sight_result["in_battle"] is False
    assert sight_result["interrupted"] == "interrupted by trainer battle"
    assert sight._pending_goto["result"] == "interrupted by trainer battle"

    dialogue = make_agent()
    dialogue_game = InterruptGame(interrupt="dialogue")
    dialogue_result = _run_goto(dialogue, dialogue_game, *TARGET)
    assert dialogue_result["in_battle"] is False
    assert dialogue_result.get("no_path") is not True
    assert dialogue_result["interrupted"] == "interrupted by dialogue"
    assert dialogue._pending_goto["result"] == "interrupted by dialogue"


def test_refused_in_battle_goto_does_not_create_or_replace_pending() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    pending = dict(agent._pending_goto)
    battle_status = {
        "map_id": MAP_ID,
        "map_name": MAP_NAME,
        "battle": {"kind": "wild"},
    }
    with patch.object(agent, "_status", return_value=battle_status), patch.object(
        agent, "state", return_value={"pokemon": {"x": game.x, "y": game.y}}
    ):
        refused = agent._tool_goto(2, 2)
    assert "error" in refused
    assert agent._pending_goto == pending


def test_same_target_survives_a_second_interrupt() -> None:
    agent = make_agent()
    first = InterruptGame(interrupt_after=2)
    _run_goto(agent, first, *TARGET)
    first_pos = (first.x, first.y)

    second = InterruptGame(start=first_pos, interrupt_after=2)
    result = _run_goto(agent, second, *TARGET)
    assert result["interrupted"] == "interrupted by wild battle"
    assert agent._pending_goto["tx"] == 5 and agent._pending_goto["ty"] == 5
    assert (agent._pending_goto["x"], agent._pending_goto["y"]) == (second.x, second.y)
    assert (second.x, second.y) != first_pos


def test_reaching_the_tile_clears_pending_goto() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None
    game.interrupt_after = 99
    arrived = _run_goto(agent, game, *TARGET)
    assert arrived["arrived"] is True
    assert agent._pending_goto is None
    text = _observe(agent, game, [])
    assert "PREVIOUS NAVIGATION:" not in text


def test_standing_on_the_target_clears_pending_goto() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None
    game.x, game.y = TARGET
    text = _observe(agent, game, [])
    assert "PREVIOUS NAVIGATION:" not in text
    assert agent._pending_goto is None


def test_crossing_the_target_in_one_move_clears_pending_goto() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None
    game.interrupt_after = 99
    game.x, game.y = (4, 5)
    result = _run_move(agent, game, "RIGHT", 2)
    assert result["walked"] == 2
    assert (game.x, game.y) == (6, 5)
    assert agent._pending_goto is None
    text = _observe(agent, game, [])
    assert "PREVIOUS NAVIGATION:" not in text


def test_different_goto_replaces_pending_target() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None
    other = InterruptGame(start=(game.x, game.y), interrupt_after=1)
    result = _run_goto(agent, other, 6, 1)
    assert result["interrupted"] == "interrupted by wild battle"
    assert agent._pending_goto["tx"] == 6 and agent._pending_goto["ty"] == 1


def test_no_path_on_the_same_target_records_that_result() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None
    game.blocked |= {(4, 5), (5, 4), (5, 6), (6, 5), (4, 4), (4, 6), (6, 4), (6, 6)}
    result = _run_goto(agent, game, *TARGET)
    assert result.get("no_path") is True
    assert agent._pending_goto["result"] == "no_path"
    text = _observe(agent, game, [])
    assert "result: no_path" in _pending_line(text)


def test_map_change_makes_pending_goto_obsolete() -> None:
    agent = make_agent()
    game = InterruptGame()
    _run_goto(agent, game, *TARGET)
    game.battle = None

    def state() -> dict[str, Any]:
        payload = game.state()
        payload["status"]["map_id"] = 60
        payload["status"]["map_name"] = "Mt Moon B1F"
        return payload

    with patch.object(agent, "state", side_effect=state):
        text = agent._observation_text(state()["status"])
    assert "PREVIOUS NAVIGATION:" not in text
    assert agent._pending_goto is None


def test_observation_omits_pending_line_when_unset() -> None:
    agent = make_agent()
    game = GridGame(8, 8, START)
    text = _observe(agent, game, [])
    assert "PREVIOUS NAVIGATION:" not in text


def test_history_summary_distinguishes_goto_outcomes() -> None:
    agent = make_agent()
    arrived = agent._history_action_summary(
        [
            {
                "tool": "goto",
                "args": {"x": 5, "y": 5},
                "result": {
                    "arrived": True,
                    "position": {"x": 5, "y": 5, "map_name": MAP_NAME},
                    "entered_new_map": False,
                    "in_battle": False,
                },
            }
        ]
    )
    interrupted = agent._history_action_summary(
        [
            {
                "tool": "goto",
                "args": {"x": 5, "y": 5},
                "result": {
                    "arrived": False,
                    "position": {"x": 16, "y": 22, "map_name": MAP_NAME},
                    "entered_new_map": False,
                    "in_battle": True,
                    "interrupted": "interrupted by wild battle",
                },
            }
        ]
    )
    no_path = agent._history_action_summary(
        [
            {
                "tool": "goto",
                "args": {"x": 5, "y": 5},
                "result": {
                    "arrived": False,
                    "position": {"x": 1, "y": 2, "map_name": MAP_NAME},
                    "entered_new_map": False,
                    "in_battle": False,
                    "no_path": True,
                },
            }
        ]
    )
    warped = agent._history_action_summary(
        [
            {
                "tool": "goto",
                "args": {"x": 3, "y": 7},
                "result": {
                    "arrived": False,
                    "position": {"x": 23, "y": 26, "map_name": "Viridian City"},
                    "entered_new_map": True,
                    "in_battle": False,
                },
            }
        ]
    )
    assert arrived == 'goto("x":5,"y":5) -> arrived, Mt Moon 1f (5,5)'
    assert interrupted == 'goto("x":5,"y":5) -> interrupted(wild battle), Mt Moon 1f (16,22)'
    assert no_path == 'goto("x":5,"y":5) -> no_path, Mt Moon 1f (1,2)'
    assert warped == 'goto("x":3,"y":7) -> entered new map, Viridian City (23,26)'


def test_pending_goto_round_trips_and_old_file_loads(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    first = make_agent()
    first._pending_goto = {
        "map_id": 59,
        "tx": 5,
        "ty": 5,
        "x": 16,
        "y": 22,
        "result": "interrupted by wild battle",
    }
    snapshot = first.serialize_history()
    assert snapshot["pending_goto"]["tx"] == 5

    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._pending_goto == first._pending_goto

    first._durable_memory_applied = True
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 16, "y": 22},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 59,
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
    assert saved["pending_goto"]["result"] == "interrupted by wild battle"

    restarted = make_agent()
    restarted._prepare_durable_memory()
    with patch.object(restarted, "state", return_value=state), patch.object(
        restarted, "emit"
    ), patch.object(restarted, "save_state", return_value={}):
        restarted._maybe_restore_durable_memory(state)
    assert restarted._pending_goto == first._pending_goto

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
            "notes": "ladders in Mt Moon",
            "walls": {"59": ["5,6,RIGHT"]},
            "world": {"59": {"name": MAP_NAME}},
            "warps": {},
            "tiles": {"59": [[5, 6]]},
            "failed_gotos": [],
            "meta": {"reached": ["get-starter"]},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(old_path)
    assert loaded is not None
    assert "pending_goto" not in loaded

    old = make_agent()
    old._prepare_durable_memory()
    with patch.object(old, "state", return_value=state), patch.object(
        old, "emit"
    ), patch.object(old, "save_state", return_value={}):
        old._maybe_restore_durable_memory(state)
    assert old._notes == "ladders in Mt Moon"
    assert old._pending_goto is None


def test_clear_durable_fields_drops_pending_goto() -> None:
    agent = make_agent()
    agent._pending_goto = {
        "map_id": 59,
        "tx": 5,
        "ty": 5,
        "x": 16,
        "y": 22,
        "result": "interrupted by wild battle",
    }
    agent._clear_durable_fields()
    assert agent._pending_goto is None
