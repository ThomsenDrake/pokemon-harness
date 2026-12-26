"""Numbered Gym Agent notes can be replaced or deleted by index."""
from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import MAX_NOTES_CHARS, TOOLS, parse_text_tool_call
from tests.test_gym_agent import make_agent


def _status() -> dict[str, Any]:
    return {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
    }


def _observe(agent) -> str:
    state = {"pokemon": {"x": 5, "y": 6}, "status": _status()}
    with patch.object(agent, "state", return_value=state):
        return agent._observation_text(state["status"])


def test_note_tool_schema_keeps_add_and_exposes_replace_delete() -> None:
    note = next(tool["function"] for tool in TOOLS if tool["function"]["name"] == "note")
    props = note["parameters"]["properties"]
    assert props["op"]["enum"] == ["add", "replace", "delete"]
    assert props["index"]["minimum"] == 1
    assert "text" in props
    assert "replace or delete" in note["description"]


def test_add_still_appends_and_keeps_the_cap() -> None:
    agent = make_agent()
    assert agent._execute_tool("note", {"text": "first"}) == {"saved": True}
    assert agent._execute_tool("note", {"op": "add", "text": "second"}) == {"saved": True}
    assert agent._notes == "first\nsecond"

    agent._notes = "n" * MAX_NOTES_CHARS
    agent._execute_tool("note", {"text": "tail"})
    assert len(agent._notes) == MAX_NOTES_CHARS
    assert agent._notes.endswith("tail")


def test_replace_and_delete_by_index() -> None:
    agent = make_agent()
    agent._notes = "keep the parcel plan\nstale Cascade Badge goal\nold spectator hint"
    replaced = agent._execute_tool(
        "note",
        {"op": "replace", "index": 2, "text": "current goal is the next gym"},
    )
    assert replaced == {"replaced": 2}
    assert agent._notes == (
        "keep the parcel plan\ncurrent goal is the next gym\nold spectator hint"
    )

    deleted = agent._execute_tool("note", {"op": "delete", "index": 3})
    assert deleted == {"deleted": 3}
    assert agent._notes == "keep the parcel plan\ncurrent goal is the next gym"


def test_out_of_range_index_returns_error_and_changes_nothing() -> None:
    agent = make_agent()
    agent._notes = "only note"
    before = agent._notes
    agent._durable_memory_dirty = False

    too_high = agent._execute_tool(
        "note", {"op": "replace", "index": 2, "text": "should not land"}
    )
    assert too_high == {"error": "note index 2 is out of range; there are 1 note"}
    assert agent._notes == before
    assert agent._durable_memory_dirty is False

    zero = agent._execute_tool("note", {"op": "delete", "index": 0})
    assert zero == {"error": "note index 0 is out of range; there are 1 note"}
    assert agent._notes == before

    missing = agent._execute_tool("note", {"op": "delete"})
    assert missing == {"error": "note index is required"}
    assert agent._notes == before

    empty = make_agent()
    empty_result = empty._execute_tool("note", {"op": "delete", "index": 1})
    assert empty_result == {"error": "note index 1 is out of range; there are 0 notes"}
    assert empty._notes == ""


def test_invalid_indexes_leave_notes_unchanged() -> None:
    agent = make_agent()
    agent._notes = "first note\nsecond note"
    before = agent._notes
    agent._durable_memory_dirty = False

    fractional = agent._execute_tool("note", {"op": "delete", "index": 1.9})
    assert fractional == {"error": "note index must be an integer"}
    assert agent._notes == before
    assert agent._durable_memory_dirty is False

    boolean = agent._execute_tool("note", {"op": "replace", "index": True, "text": "nope"})
    assert boolean == {"error": "note index must be an integer"}
    assert agent._notes == before
    assert agent._durable_memory_dirty is False


def test_over_cap_replace_is_rejected_for_first_and_later_index() -> None:
    agent = make_agent()
    first = "a" * 20
    second = "b" * (MAX_NOTES_CHARS - 21)
    agent._notes = f"{first}\n{second}"
    assert len(agent._notes) == MAX_NOTES_CHARS
    before = agent._notes
    agent._durable_memory_dirty = False

    later = agent._execute_tool(
        "note",
        {"op": "replace", "index": 2, "text": second + ("c" * 30)},
    )
    assert later == {
        "error": f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"
    }
    assert agent._notes == before
    assert agent._durable_memory_dirty is False

    head = agent._execute_tool(
        "note",
        {"op": "replace", "index": 1, "text": first + ("d" * 30)},
    )
    assert head == {
        "error": f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"
    }
    assert agent._notes == before
    assert agent._durable_memory_dirty is False


def test_parse_text_note_edits_and_parenthesized_replace_text() -> None:
    assert parse_text_tool_call('note("found the exit")') == (
        "note",
        {"text": "found the exit"},
    )
    assert parse_text_tool_call('note(op="delete", index=2)') == (
        "note",
        {"op": "delete", "index": 2},
    )
    assert parse_text_tool_call(
        'note("op":"replace","index":2,"text":"exit at (5,7)")'
    ) == ("note", {"op": "replace", "index": 2, "text": "exit at (5,7)"})

    agent = make_agent()
    agent._notes = "keep me\nstale line"
    parsed = parse_text_tool_call('note(op="delete", index=2)')
    assert parsed is not None
    assert agent._execute_tool(*parsed) == {"deleted": 2}
    assert agent._notes == "keep me"


def test_numbering_shown_in_the_observation() -> None:
    agent = make_agent()
    agent._notes = "exit is south\n[HUMAN] check the mart"
    text = _observe(agent)
    assert "exit is south" in text
    assert "(legacy, age unknown)" not in text
    assert "2. [HUMAN] check the mart" not in text
    assert "ARCHIVED NOTES: 1 note" in text
    assert "NOTES: exit is south" not in text


def test_old_memory_json_loads_unnumbered_notes(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "old.memory.json"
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
            "notes": "ladders in Mt Moon\n[HUMAN] take the north ladder",
            "walls": {"59": ["5,6,RIGHT"]},
            "world": {"59": {"name": "Mt Moon 1f"}},
            "meta": {"reached": ["get-starter"]},
            "goal": "Reach Pewter City",
        },
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    assert loaded["notes"] == "ladders in Mt Moon\n[HUMAN] take the north ladder"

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
    agent = make_agent()
    agent._prepare_durable_memory()
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "emit"
    ), patch.object(agent, "save_state", return_value={}):
        agent._maybe_restore_durable_memory(state)

    assert agent._notes == "ladders in Mt Moon\n[HUMAN] take the north ladder"
    text = None
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(state["status"])
    assert "ladders in Mt Moon" in text
    assert "(legacy, age unknown)" not in text
    assert "2. [HUMAN] take the north ladder" not in text
    assert "ARCHIVED NOTES: 1 note" in text

    snapshot = agent.serialize_history()
    assert snapshot["notes"] == "ladders in Mt Moon\n[HUMAN] take the north ladder"
    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._notes == agent._notes
