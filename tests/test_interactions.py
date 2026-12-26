"""Interaction records, repeat-cycle feedback, and the goto interact nudge."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.durable_memory import durable_payload, history_from_payload, identity_from_status
from tests.test_goto_collision import GridGame
from tests.test_goto_interact import _run_goto_buttons
from tests.test_gym_agent import make_agent
from tests.test_memory_lifecycle import _observe, _pin_objective, _status


def _snap(**overrides: Any) -> dict[str, Any]:
    payload = {
        "map_id": 88,
        "map_name": "Bills House",
        "x": 4,
        "y": 5,
        "facing": "UP",
        "in_front": "super nerd at (4,4)",
        "control": "OVERWORLD",
        "dialogue": False,
        "menu": False,
        "battle": False,
        "screen_text": "",
        "bag": {},
        "event_bits": "00",
        "objective_key": "bill",
        "objective_bits": 0,
    }
    payload.update(overrides)
    return payload


def _press_sequence(agent, snapshots: list[dict[str, Any]]) -> None:
    calls = {"n": 0}

    def fake_snapshot() -> dict[str, Any]:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"pressed": ["A"]}
    ):
        agent._execute_tool("press", {"buttons": ["A"]})


def _talk(agent, *, close: bool = True, after_close: dict[str, Any] | None = None) -> None:
    overworld = _snap()
    opened = _snap(control="DIALOGUE", dialogue=True, screen_text="Hi.")
    advanced = _snap(control="DIALOGUE", dialogue=True, screen_text="Come in.")
    closed = after_close or _snap()
    _press_sequence(agent, [overworld, opened])
    _press_sequence(agent, [opened, advanced])
    if close:
        _press_sequence(agent, [advanced, closed])


def test_interaction_records_target_turns_and_deltas() -> None:
    agent = make_agent()
    agent._turn_counter = 510
    overworld = _snap()
    opened = _snap(control="DIALOGUE", dialogue=True, screen_text="Take this.")
    closed = _snap(
        bag={"S.S. Ticket": 1},
        event_bits="01",
        objective_key="house",
        objective_bits=1,
    )
    _press_sequence(agent, [overworld, opened])
    assert agent._open_interaction is not None
    assert agent._open_interaction["target"] == "super nerd at (4,4)"
    agent._turn_counter = 523
    _press_sequence(agent, [opened, closed])
    assert agent._open_interaction is None
    record = agent._recent_interactions[-1]
    assert record["target"] == "super nerd at (4,4)"
    assert record["tx"] == 4 and record["ty"] == 4
    assert record["start_turn"] == 510
    assert record["end_turn"] == 523
    assert record["inventory"] == ["S.S. Ticket"]
    assert record["objective"] == "bill -> house"
    assert record["events"] is True
    assert record["empty"] is False
    _pin_objective(agent, "house")
    text = _observe(agent, _status())
    assert "RECENT INTERACTIONS:" in text
    assert "super nerd at (4,4) Bills House turns 510-523" in text
    assert "inventory: S.S. Ticket" in text
    assert "objective: bill -> house" in text
    assert "events: changed" in text


def test_advancing_dialogue_is_not_a_repeat() -> None:
    agent = make_agent()
    events: list[tuple[str, dict[str, Any]]] = []
    agent._turn_counter = 10
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        _talk(agent)
    assert len(agent._recent_interactions) == 1
    assert agent._interaction_repeat_note is None
    assert not any(kind == "interaction_repeat" for kind, _payload in events)
    _pin_objective(agent, "bill")
    text = _observe(agent, _status())
    assert "INTERACTION REPEAT:" not in text
    assert "inventory: none" in text


def test_repeat_detector_escalates_and_logs() -> None:
    agent = make_agent()
    events: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        for turn in range(1, 9):
            agent._turn_counter = turn
            _talk(agent)
    note = agent._interaction_repeat_note
    assert note is not None
    assert note["streak"] == 8
    assert note["total"] == 8
    logged = [payload for kind, payload in events if kind == "interaction_repeat"]
    assert [item["streak"] for item in logged] == [2, 3, 5, 8]
    assert [item["tier"] for item in logged] == [2, 3, 5, 8]
    _pin_objective(agent, "bill")
    text = _observe(agent, _status())
    assert (
        "INTERACTION REPEAT: You have interacted with super nerd at (4,4) 8 times; "
        "last 8 produced no inventory/objective/event change."
    ) in text
    assert "Last outcome: inventory none, objective none, events none." in text
    assert "This interaction has repeated without a new recorded outcome." in text
    assert "Repeated 8 times with no inventory, objective, or event change." in text


def test_repeat_feedback_starts_at_two_empty_completions() -> None:
    agent = make_agent()
    _talk(agent)
    _pin_objective(agent, "bill")
    first = _observe(agent, _status())
    assert "INTERACTION REPEAT:" not in first
    _talk(agent)
    second = _observe(agent, _status())
    assert (
        "You have interacted with super nerd at (4,4) 2 times; "
        "last 2 produced no inventory/objective/event change."
    ) in second
    assert "Last outcome:" not in second


def test_goto_drops_press_a_nudge_after_empty_identical_interaction() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 4), blocked={(2, 2)})
    game.facing = 0x00
    first, _pressed = _run_goto_buttons(agent, game, 2, 2)
    assert first.get("message") == "arrived adjacent and facing the target; press A to interact"

    agent._recent_interactions = [
        {
            "target": "object at (2,2)",
            "map_id": game.state()["status"]["map_id"],
            "map_name": "",
            "tx": 2,
            "ty": 2,
            "start_turn": 1,
            "end_turn": 2,
            "inventory": [],
            "objective": "",
            "events": False,
            "empty": True,
        }
    ]
    again, pressed = _run_goto_buttons(agent, game, 2, 2)
    assert again.get("arrived_adjacent") is True
    assert again.get("message") == "arrived adjacent and facing the target"
    assert "press A" not in str(again.get("message"))
    assert "A" not in pressed


def test_interaction_memory_round_trips_and_old_files_load() -> None:
    agent = make_agent()
    _talk(agent)
    _talk(agent)
    snapshot = agent.serialize_history()
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._recent_interactions == agent._recent_interactions
    assert restored._interaction_repeat_note == agent._interaction_repeat_note

    payload = durable_payload(
        snapshot,
        identity=identity_from_status(
            {"player_name": "BLUE", "player_id": 42, "play_time": "3:10"},
            "pokeblue.gb",
        ),
        goal="Help Bill",
    )
    assert payload["recent_interactions"]
    old = history_from_payload({"notes": "n", "walls": {}, "world": {}, "meta": {}})
    legacy = make_agent()
    legacy.restore_history(old)
    assert legacy._recent_interactions == []
    assert legacy._open_interaction is None
    assert legacy._interaction_repeat_note is None


def test_pressing_a_on_an_empty_tile_is_not_an_interaction() -> None:
    agent = make_agent()
    overworld = _snap(in_front="tile (4,6)", facing="DOWN")
    opened = _snap(
        in_front="tile (4,6)",
        facing="DOWN",
        control="DIALOGUE",
        dialogue=True,
        screen_text="...",
    )
    _press_sequence(agent, [overworld, opened])
    assert agent._open_interaction is None
    assert agent._recent_interactions == []
