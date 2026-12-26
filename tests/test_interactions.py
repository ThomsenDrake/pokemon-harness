"""Interaction records, repeat-cycle feedback, and the goto interact nudge."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.durable_memory import durable_payload, history_from_payload, identity_from_status
from harness.examples.gym_agent import _target_identity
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
        "in_front_id": "slot:1",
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


def _press_sequence(agent, snapshots: list[dict[str, Any]], button: str = "A") -> None:
    before = dict(snapshots[0])
    after = dict(snapshots[-1])
    agent._update_interaction("press", {"buttons": [button]}, before, after)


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


def _press_tool(agent, buttons: list[str], snapshots: list[dict[str, Any]]) -> None:
    calls = {"n": 0}

    def fake_snapshot() -> dict[str, Any]:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "press"
    ), patch.object(agent, "sequence"), patch.object(
        agent, "_status", return_value={"map_id": 88, "map_name": "Bills House"}
    ), patch.object(
        agent, "_snapshot_status", return_value={"map_id": 88, "objects": []}
    ), patch.object(agent, "_position", return_value=(4, 5)), patch.object(
        agent, "_facing_direction", return_value="UP"
    ), patch.object(agent, "_overworld_movement_attempt", return_value=True), patch.object(
        agent, "_text_box_holds_control", return_value=False
    ), patch.object(agent, "_record_tile_visit"), patch.object(
        agent, "_record_taken_warp"
    ):
        agent._tool_press(buttons)


def test_press_sequence_tracks_each_button() -> None:
    agent = make_agent()
    facing_away = _snap(facing="DOWN", in_front="tile (4,6)", in_front_id="")
    facing_sign = _snap(facing="UP", in_front="sign at (4,4)", in_front_id="sign:4,4")
    opened = _snap(
        facing="UP",
        in_front="sign at (4,4)",
        in_front_id="sign:4,4",
        control="DIALOGUE",
        dialogue=True,
        screen_text="ROUTE 25",
    )
    closed = _snap(facing="UP", in_front="sign at (4,4)", in_front_id="sign:4,4")
    # before RIGHT, after RIGHT, before A, after A, then close with a second A
    _press_tool(
        agent,
        ["RIGHT", "A", "A"],
        [facing_away, facing_sign, facing_sign, opened, opened, closed],
    )
    assert agent._open_interaction is None
    assert len(agent._recent_interactions) == 1
    record = agent._recent_interactions[0]
    assert record["target"] == "sign at (4,4)"
    assert record["target_id"] == "sign:4,4"
    assert record["empty"] is True


def test_moving_npc_keeps_repeat_count_across_tiles() -> None:
    agent = make_agent()
    first_overworld = _snap()
    first_open = _snap(control="DIALOGUE", dialogue=True, screen_text="Hi.")
    first_closed = _snap()
    _press_sequence(agent, [first_overworld, first_open])
    _press_sequence(agent, [first_open, first_closed])

    moved = {
        "in_front": "super nerd at (5,4)",
        "in_front_id": "slot:1",
        "x": 5,
        "y": 5,
    }
    second_overworld = _snap(**moved)
    second_open = _snap(control="DIALOGUE", dialogue=True, screen_text="Hi.", **moved)
    second_closed = _snap(**moved)
    _press_sequence(agent, [second_overworld, second_open])
    _press_sequence(agent, [second_open, second_closed])
    note = agent._interaction_repeat_note
    assert note is not None
    assert note["streak"] == 2
    assert note["total"] == 2
    assert note["target_id"] == "slot:1"


def test_target_identity_uses_sprite_slot_and_background_tile() -> None:
    assert (
        _target_identity(
            "super nerd at (5,4)",
            objects=[{"x": 5, "y": 4, "slot": 1}],
        )
        == "slot:1"
    )
    assert (
        _target_identity(
            "sign at (4,4)",
            bg_objects=[{"x": 4, "y": 4, "kind": "sign"}],
        )
        == "sign:4,4"
    )
    assert _target_identity("tile (4,6)") == ""


def test_goto_drops_nudge_when_moved_npc_already_produced_nothing() -> None:
    agent = make_agent()
    game = GridGame(5, 5, start=(2, 4), blocked={(2, 2)})
    game.facing = 0x00
    agent._recent_interactions = [
        {
            "target": "super nerd at (3,2)",
            "target_id": "slot:1",
            "map_id": game.state()["status"]["map_id"],
            "map_name": "",
            "tx": 3,
            "ty": 2,
            "start_turn": 1,
            "end_turn": 2,
            "inventory": [],
            "objective": "",
            "events": False,
            "empty": True,
        }
    ]
    original_state = game.state

    def state_with_npc() -> dict[str, Any]:
        payload = original_state()
        status = dict(payload.get("status") or {})
        status["objects"] = [{"x": 2, "y": 2, "slot": 1}]
        payload["status"] = status
        return payload

    game.state = state_with_npc  # type: ignore[method-assign]
    again, pressed = _run_goto_buttons(agent, game, 2, 2)
    assert again.get("arrived_adjacent") is True
    assert again.get("message") == "arrived adjacent and facing the target"
    assert "press A" not in str(again.get("message"))
    assert "A" not in pressed
