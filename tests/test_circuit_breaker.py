"""Circuit breaker skips battle/dialogue turns and keeps unrelated notes."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.examples.gym_agent import CIRCUIT_BREAKER_PREFIX
from tests.test_goto_collision import GridGame
from tests.test_gym_agent import make_agent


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


def _drive_loop(agent, state: dict[str, Any], turns: int) -> list[str]:
    texts = []
    for _ in range(turns):
        texts.append(_observe(agent, state))
    return texts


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
    emit.assert_called_once()
    assert CIRCUIT_BREAKER_PREFIX in agent._notes
    assert "physically move to a different coordinate" in agent._notes
    assert agent._loop_streak == 0


def test_breaker_preserves_unrelated_notes() -> None:
    agent = make_agent()
    agent._notes = "Mt Moon ladder at (5,7) is the lower floor\n[HUMAN] check the center first"
    agent._loop_streak = 10
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    with patch.object(agent, "state", return_value=overworld), patch.object(agent, "emit"):
        assert agent._circuit_breaker(overworld["status"]) is True
    assert "Mt Moon ladder at (5,7) is the lower floor" in agent._notes
    assert "[HUMAN] check the center first" in agent._notes
    assert agent._notes.count(CIRCUIT_BREAKER_PREFIX) == 1

    agent._loop_streak = 10
    with patch.object(agent, "state", return_value=overworld), patch.object(agent, "emit"):
        assert agent._circuit_breaker(overworld["status"]) is True
    assert "Mt Moon ladder at (5,7) is the lower floor" in agent._notes
    assert "[HUMAN] check the center first" in agent._notes
    assert agent._notes.count(CIRCUIT_BREAKER_PREFIX) == 1


def test_breaker_keeps_a_full_scratchpad() -> None:
    agent = make_agent()
    human = "[HUMAN] the Mt Moon ladder is the north one"
    filler = "n" * (1200 - len(human) - 1)
    agent._notes = f"{human}\n{filler}"
    assert len(agent._notes) == 1200
    agent._loop_streak = 10
    game = GridGame(5, 5, start=(2, 2))
    overworld = _overworld_state(game)
    with patch.object(agent, "state", return_value=overworld), patch.object(agent, "emit"):
        assert agent._circuit_breaker(overworld["status"]) is True
    assert human in agent._notes
    assert filler in agent._notes
    assert CIRCUIT_BREAKER_PREFIX in agent._notes
