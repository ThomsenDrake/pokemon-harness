"""Steer lifetime, note stamps/archives, and breaker evidence summaries."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from harness.durable_memory import atomic_write_json, load_memory_file
from harness.examples.gym_agent import DEFAULT_STEER_MAX_TURNS
from harness.meta import FRLG_MILESTONES
from tests.test_circuit_breaker import _fire, _observe as _breaker_observe
from tests.test_goto_collision import GridGame
from tests.test_gym_agent import make_agent


def _status(map_id: int = 88, map_name: str = "Bills House") -> dict[str, Any]:
    return {
        "map_id": map_id,
        "map_name": map_name,
        "party": [],
        "badges": [],
        "money": 0,
        "game_started": True,
    }


def _pin_objective(agent, key: str) -> None:
    objective = SimpleNamespace(key=key, render=lambda tier: f"CURRENT OBJECTIVE: {key}")
    agent._meta.objective = lambda status, visited: objective  # type: ignore[method-assign]
    agent._meta.guidance.key = key
    agent._notes_objective_key = agent._notes_objective_key or key


def _observe(agent, status: dict[str, Any] | None = None, steer: list[str] | None = None) -> str:
    payload = status or _status()
    state = {"pokemon": {"x": 4, "y": 5}, "status": payload}
    with patch.object(agent, "state", return_value=state):
        return agent._observation_text(payload, steer=steer)


def test_steer_is_prominent_then_aged_hint_and_not_copied_into_notes() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 10
    agent._accept_steer(["press A to talk to Bill"], "bill")
    first = _observe(agent)
    assert "HUMAN STEER" in first
    assert "press A to talk to Bill" in first
    assert "[HUMAN]" not in agent._notes

    agent._memory_turn = 13
    later = _observe(agent)
    assert "HUMAN HINT (3 turns ago, human steer): press A to talk to Bill" in later
    assert "HUMAN STEER" not in later
    assert "[HUMAN]" not in (agent._notes or "")


def test_steer_expires_after_configured_turns(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_STEER_MAX_TURNS", "4")
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 20
    agent._accept_steer(["go south"], "bill")
    first = _observe(agent)
    assert "HUMAN STEER" in first
    agent._memory_turn = 23
    still = _observe(agent)
    assert "HUMAN HINT (3 turns ago, human steer): go south" in still

    events: list[tuple[str, dict[str, Any]]] = []
    agent._memory_turn = 24
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        expired = _observe(agent)
    assert "go south" not in expired
    assert agent._steer_hint is None
    assert any(
        kind == "lifecycle" and payload.get("status") == "steer_expired" and payload.get("reason") == "turns"
        for kind, payload in events
    )


def test_steer_expires_when_objective_changes() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 8
    agent._accept_steer(["keep talking to Bill"], "bill")
    events: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        agent._sync_memory_lifecycle("cerulean-robbery")
    assert agent._steer_hint is None
    assert any(
        payload.get("status") == "steer_expired" and payload.get("reason") == "objective"
        for _kind, payload in events
    )
    text = _observe(agent)
    assert "keep talking to Bill" not in text


def test_default_steer_lifetime_is_twenty_turns() -> None:
    assert DEFAULT_STEER_MAX_TURNS == 20
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 1
    agent._accept_steer(["wait here"], "bill")
    first = _observe(agent)
    assert "HUMAN STEER" in first
    agent._memory_turn = 20
    text = _observe(agent)
    assert "HUMAN HINT (19 turns ago, human steer): wait here" in text
    agent._memory_turn = 21
    gone = _observe(agent)
    assert "wait here" not in gone


def test_new_notes_are_stamped_and_archived_when_objective_changes() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 945
    agent._execute_tool("note", {"text": "interact with Bill below"})
    text = _observe(agent, _status())
    assert "(turn 945, obj bill," in text
    assert "interact with Bill below" in text

    events: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        agent._sync_memory_lifecycle("cerulean-robbery")
    _pin_objective(agent, "cerulean-robbery")
    archived = _observe(agent, _status())
    assert "interact with Bill below" not in archived.split("ARCHIVED NOTES:")[0]
    assert "ARCHIVED NOTES: 1 note" in archived
    assert "interact with Bill below" in agent._notes
    assert any(
        payload.get("status") == "notes_archived" and payload.get("count") == 1
        for _kind, payload in events
    )


def test_legacy_notes_stay_unstamped_and_are_kept_for_the_current_objective() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 12
    agent._notes = "At Bill's house (4,2); interact with Bill below"
    text = _observe(agent)
    assert "At Bill's house (4,2); interact with Bill below" in text
    assert "(legacy, age unknown)" in text
    assert "(turn 12, obj bill," not in text
    assert agent._notes == "At Bill's house (4,2); interact with Bill below"
    assert all(item.get("source") == "legacy" for item in agent._note_records)
    assert all(item.get("turn") is None and not item.get("objective") for item in agent._note_records)


def test_legacy_notes_archive_when_mentioned_objective_is_complete() -> None:
    agent = make_agent()
    _pin_objective(agent, "house")
    agent._memory_turn = 8
    agent._notes = (
        "Help Bill and obtain the S.S. Ticket\n"
        "Current objective: help Bill and obtain S.S. Ticket\n"
        "At Bill's house (4,2); interact with Bill below\n"
        "[HUMAN] keep talking to Bill\n"
        "exit is south"
    )
    text = _observe(agent)
    active = text.split("ARCHIVED NOTES:")[0]
    assert "Help Bill and obtain the S.S. Ticket" not in active
    assert "help Bill and obtain S.S. Ticket" not in active
    assert "interact with Bill below" not in active
    assert "keep talking to Bill" not in text
    assert "exit is south" in active
    assert "(legacy, age unknown)" in active
    assert "ARCHIVED NOTES:" in text
    archived = [
        item
        for item in agent._note_records
        if item.get("archived") or item.get("source") == "human"
    ]
    assert any(
        "Help Bill and obtain the S.S. Ticket" in str(item.get("text"))
        for item in archived
    )
    assert any(item.get("source") == "human" for item in agent._note_records)


def test_legacy_house_note_stays_active_on_route5() -> None:
    agent = make_agent()
    _pin_objective(agent, "route5")
    agent._memory_turn = 20
    agent._notes = "Follow the path behind the burgled house."
    text = _observe(agent, _status(16, "Route 5"))
    active = text.split("ARCHIVED NOTES:")[0]
    assert "Follow the path behind the burgled house." in active
    assert "(legacy, age unknown)" in text
    assert "(turn 20, obj route5," not in text


def test_legacy_notes_stay_legacy_across_objective_change() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._notes = "keep the cottage plan"
    first = _observe(agent)
    assert "(legacy, age unknown)" in first
    agent._sync_memory_lifecycle("house")
    _pin_objective(agent, "house")
    text = _observe(agent)
    active = text.split("ARCHIVED NOTES:")[0]
    assert "keep the cottage plan" in active
    assert "(legacy, age unknown)" in active


def test_replace_and_delete_use_active_indexes() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._notes = "keep the parcel plan\n[HUMAN] stale steer\nold spectator hint"
    replaced = agent._execute_tool(
        "note",
        {"op": "replace", "index": 2, "text": "current goal is the next gym"},
    )
    assert replaced == {"replaced": 2}
    assert "keep the parcel plan" in agent._notes
    assert "[HUMAN] stale steer" in agent._notes
    assert "current goal is the next gym" in agent._notes
    assert "old spectator hint" not in agent._notes

    deleted = agent._execute_tool("note", {"op": "delete", "index": 1})
    assert deleted == {"deleted": 1}
    text = _observe(agent)
    assert "1. " in text and "current goal is the next gym" in text
    assert "keep the parcel plan" not in text.split("ARCHIVED NOTES:")[0]
    assert "[HUMAN] stale steer" in agent._notes


def test_breaker_evidence_summary_is_deterministic() -> None:
    agent = make_agent()
    agent._notes_objective_key = "cerulean-robbery"
    agent._last_completed_objective = "bill"
    agent._recent_actions = [
        'press({"buttons":["A"]}) -> Bills House (4,5)',
        'press({"buttons":["A"]}) -> Bills House (4,5)',
        'goto({"x":3,"y":7}) -> interrupted(dialogue)',
    ]
    game = GridGame(8, 8, start=(4, 5))
    overworld = game.state()
    overworld["status"] = {**overworld["status"], "map_id": 88, "map_name": "Bills House"}
    agent._recent_positions = [(88, 4, 5), (88, 4, 4), (88, 4, 5)]
    _fire(agent, overworld)
    text = _breaker_observe(agent, overworld)
    assert "BREAKER EVIDENCE:" in text
    assert "current objective:" in text
    assert "last completed objective: bill" in text
    assert 'press({"buttons":["A"]}) -> Bills House (4,5) x2' in text
    assert "position spread:" in text
    assert "stale notes archived:" in text
    assert agent._history == [] or agent._history == [agent._history[0]]


def test_old_format_notes_file_loads_and_hides_human_lines(monkeypatch, tmp_path: Path) -> None:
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
            "notes": (
                "At Bill's house (4,2); interact with Bill below\n"
                "[HUMAN] I have already received ticket. Must do exactly. Press A."
            ),
            "walls": {},
            "world": {},
            "meta": {"reached": ["get-starter"]},
            "goal": "Help Bill",
        },
    )
    loaded = load_memory_file(path)
    assert loaded is not None
    assert "note_records" not in loaded

    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 4, "y": 5},
        "status": {
            **_status(),
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
        },
    }
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._prepare_durable_memory()
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "emit"
    ), patch.object(agent, "save_state", return_value={}):
        agent._maybe_restore_durable_memory(state)

    assert "At Bill's house (4,2); interact with Bill below" in agent._notes
    assert "[HUMAN] I have already received ticket" in agent._notes
    text = _observe(agent)
    assert "At Bill's house (4,2); interact with Bill below" in text
    assert "(legacy, age unknown)" in text
    assert "Must do exactly. Press A." not in text
    assert "ARCHIVED NOTES: 1 note" in text


def test_archived_notes_survive_the_active_cap() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    archived = "a" * 298
    agent._note_records = [
        {
            "text": archived,
            "turn": 10,
            "objective": "bill",
            "archived": True,
            "source": "agent",
        }
    ]
    agent._commit_note_records()
    for i in range(5):
        agent._execute_tool("note", {"text": f"{i}-" + ("b" * 296)})
    text = _observe(agent)
    active = text.split("ARCHIVED NOTES:")[0]
    assert archived not in active
    assert "ARCHIVED NOTES: 1 note" in text
    assert archived in agent._notes
    assert all(item.get("archived") for item in agent._note_records if item["text"] == archived)


def test_restored_hint_stays_a_hint_after_turn_counter_reset() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 945
    agent._turn_counter = 945
    agent._execute_tool("note", {"text": "interact with Bill below"})
    agent._accept_steer(["keep talking to Bill"], "bill")
    snapshot = agent.serialize_history()

    restored = make_agent()
    _pin_objective(restored, "bill")
    restored._turn_counter = 0
    restored.restore_history(snapshot)
    text = _observe(restored)
    assert "HUMAN STEER" not in text
    assert "HUMAN HINT" in text
    assert "keep talking to Bill" in text
    assert "(turn 945, obj bill, 0 turns ago)" in text


def test_fire_red_milestone_change_archives_notes() -> None:
    agent = make_agent()
    by_key = {item.key: item for item in FRLG_MILESTONES}
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.objective = lambda status, visited: None  # type: ignore[method-assign]
    agent._meta.current_milestone = lambda status=None: by_key["route-1"]  # type: ignore[method-assign]
    agent._memory_turn = 12
    agent._notes_objective_key = "route-1"
    agent._execute_tool("note", {"text": "head north on Route 1"})
    agent._meta.current_milestone = lambda status=None: by_key["viridian-city"]  # type: ignore[method-assign]
    text = _observe(agent, _status(1, "Viridian City"))
    assert "head north on Route 1" not in text.split("ARCHIVED NOTES:")[0]
    assert "ARCHIVED NOTES: 1 note" in text


def test_multiline_notes_keep_stamps_and_archives() -> None:
    agent = make_agent()
    _pin_objective(agent, "bill")
    agent._memory_turn = 40
    agent._note_records = [
        {
            "text": "old bill plan",
            "turn": 10,
            "objective": "bill",
            "archived": True,
            "source": "agent",
        }
    ]
    agent._commit_note_records()
    agent._execute_tool("note", {"text": "Face north\nTalk to Bill"})
    text = _observe(agent)
    assert "1. (turn 40, obj bill, 0 turns ago) Face north Talk to Bill" in text
    assert "ARCHIVED NOTES: 1 note" in text
    assert "old bill plan" not in text.split("ARCHIVED NOTES:")[0]

    replaced = agent._execute_tool(
        "note", {"op": "replace", "index": 1, "text": "Leave west\nUse the door"}
    )
    assert replaced == {"replaced": 1}
    later = _observe(agent)
    assert "Leave west Use the door" in later
    assert "ARCHIVED NOTES: 1 note" in later
    assert "old bill plan" not in later.split("ARCHIVED NOTES:")[0]


def _damaged_pr53_memory() -> dict[str, Any]:
    stamp = {"turn": 32, "objective": "route5", "archived": False, "source": "legacy"}
    records = [
        {
            **stamp,
            "text": (
                "Current objective: help Bill and obtain S.S. Ticket. At Bill's house "
                "(4,2); interact with Bill below, then use exit (3,7) if done."
            ),
        },
        {**stamp, "text": "Follow the path behind the burgled house."},
        {**stamp, "text": "Keep a Potion for the next trainer."},
        {**stamp, "text": "Gate south leads onward."},
        {**stamp, "text": "Check the bag before the next fight."},
        {
            "text": "[HUMAN] I have already received ticket. Must do exactly. Press A.",
            "turn": 20,
            "objective": "bill",
            "archived": True,
            "source": "human",
        },
        {
            "text": "Route 5 gate is south of Cerulean.",
            "turn": 40,
            "objective": "route5",
            "archived": False,
            "source": "agent",
        },
    ]
    return {
        "notes": "\n".join(item["text"] for item in records),
        "note_records": records,
        "notes_objective_key": "route5",
        "memory_turn": 44,
        "last_completed_objective": "house",
    }


def test_pr53_restamped_legacy_notes_are_repaired_then_archived() -> None:
    agent = make_agent()
    _pin_objective(agent, "route5")
    events: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: events.append((kind, payload))
    ):
        agent.restore_history(_damaged_pr53_memory())
        text = _observe(agent, _status(16, "Route 5"))
    active = text.split("ARCHIVED NOTES:")[0]
    assert "help Bill and obtain S.S. Ticket" not in active
    assert "Follow the path behind the burgled house." in active
    assert "Keep a Potion for the next trainer." in active
    assert "(legacy, age unknown)" in active
    assert "(turn 32, obj route5," not in text
    assert "(turn 40, obj route5," in active
    assert "Must do exactly. Press A." not in text
    archived_texts = [
        item["text"] for item in agent._note_records if item.get("archived") or item.get("source") == "human"
    ]
    assert any("S.S. Ticket" in text for text in archived_texts)
    assert any(item.get("source") == "human" for item in agent._note_records)
    repaired = [
        item
        for item in agent._note_records
        if item.get("source") == "legacy"
    ]
    assert repaired
    assert all(item.get("turn") is None and not item.get("objective") for item in repaired)
    agent_note = next(
        item for item in agent._note_records if item["text"] == "Route 5 gate is south of Cerulean."
    )
    assert agent_note["source"] == "agent"
    assert agent_note["turn"] == 40
    assert agent_note["objective"] == "route5"
    assert any(payload.get("status") == "notes_legacy_repaired" for _kind, payload in events)
    assert any(
        payload.get("status") == "notes_archived" and payload.get("reason") == "legacy"
        for _kind, payload in events
    )

    snapshot = agent.serialize_history()
    again = make_agent()
    _pin_objective(again, "route5")
    again.restore_history(snapshot)
    later = _observe(again, _status(16, "Route 5"))
    assert "help Bill and obtain S.S. Ticket" not in later.split("ARCHIVED NOTES:")[0]
    assert "Follow the path behind the burgled house." in later
    assert [
        item["text"] for item in again._note_records
    ] == [item["text"] for item in agent._note_records]


def test_damaged_memory_file_shaped_like_live_load(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    payload = {
        "version": 1,
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": "3:10",
        "play_minutes": 190,
        "rom": "pokeblue",
        **_damaged_pr53_memory(),
        "walls": {},
        "world": {},
        "meta": {"reached": ["get-starter"]},
        "goal": "Reach Route 5",
    }
    atomic_write_json(path, payload)
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 4, "y": 5},
        "status": {
            **_status(16, "Route 5"),
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
        },
    }
    agent = make_agent()
    _pin_objective(agent, "route5")
    agent._prepare_durable_memory()
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "emit"
    ), patch.object(agent, "save_state", return_value={}):
        agent._maybe_restore_durable_memory(state)
    text = _observe(agent, state["status"])
    active = text.split("ARCHIVED NOTES:")[0]
    assert "S.S. Ticket" not in active
    assert "(turn 32, obj route5," not in text
    assert "(legacy, age unknown)" in active
    assert "Follow the path behind the burgled house." in active
    assert any(item.get("source") == "human" and item.get("archived") for item in agent._note_records)


def test_same_turn_agent_and_human_stamps_are_not_reverted() -> None:
    agent = make_agent()
    _pin_objective(agent, "route5")
    agent.restore_history(
        {
            "notes": "first route5 plan\nsecond route5 plan\n[HUMAN] keep heading south",
            "note_records": [
                {
                    "text": "first route5 plan",
                    "turn": 32,
                    "objective": "route5",
                    "archived": False,
                    "source": "agent",
                },
                {
                    "text": "second route5 plan",
                    "turn": 32,
                    "objective": "route5",
                    "archived": False,
                    "source": "agent",
                },
                {
                    "text": "[HUMAN] keep heading south",
                    "turn": 32,
                    "objective": "route5",
                    "archived": True,
                    "source": "human",
                },
            ],
            "notes_objective_key": "route5",
            "memory_turn": 32,
        }
    )
    text = _observe(agent, _status(16, "Route 5"))
    assert "(turn 32, obj route5," in text
    assert "first route5 plan" in text
    assert "second route5 plan" in text
    assert "keep heading south" not in text
    agent_notes = [item for item in agent._note_records if item.get("source") == "agent"]
    assert len(agent_notes) == 2
    assert all(item.get("turn") == 32 and item.get("objective") == "route5" for item in agent_notes)
    human = next(item for item in agent._note_records if item.get("source") == "human")
    assert human.get("turn") == 32
    assert human.get("objective") == "route5"
    assert human.get("archived") is True


def test_pr53_archived_unrelated_note_returns_after_repair() -> None:
    agent = make_agent()
    _pin_objective(agent, "route6")
    agent.restore_history(
        {
            "notes": (
                "Keep a Potion for the next trainer.\n"
                "Current objective: help Bill and obtain S.S. Ticket."
            ),
            "note_records": [
                {
                    "text": "Keep a Potion for the next trainer.",
                    "turn": 32,
                    "objective": "route5",
                    "archived": True,
                    "source": "legacy",
                },
                {
                    "text": "Current objective: help Bill and obtain S.S. Ticket.",
                    "turn": 32,
                    "objective": "route5",
                    "archived": True,
                    "source": "legacy",
                },
            ],
            "notes_objective_key": "route6",
            "memory_turn": 40,
        }
    )
    text = _observe(agent, _status(17, "Route 6"))
    active = text.split("ARCHIVED NOTES:")[0]
    assert "Keep a Potion for the next trainer." in active
    assert "(legacy, age unknown)" in active
    assert "help Bill and obtain S.S. Ticket" not in active
    potion = next(
        item for item in agent._note_records if item["text"] == "Keep a Potion for the next trainer."
    )
    assert potion.get("archived") is False
    assert potion.get("source") == "legacy"
    assert potion.get("turn") is None


def test_ss_ticket_boarding_note_stays_until_the_ship() -> None:
    agent = make_agent()
    _pin_objective(agent, "house")
    agent._notes = (
        "Help Bill and obtain S.S. Ticket\n"
        "Keep the S.S. Ticket to board the ship."
    )
    text = _observe(agent, _status(3, "Cerulean City"))
    active = text.split("ARCHIVED NOTES:")[0]
    assert "Help Bill and obtain S.S. Ticket" not in active
    assert "Keep the S.S. Ticket to board the ship." in active
    assert "(legacy, age unknown)" in active


def test_completed_hyphenated_key_archives_despite_later_place_name() -> None:
    agent = make_agent()
    _pin_objective(agent, "viridian-city")
    agent._notes = "Current objective: route-1\ncontinuing north on Route 1"
    text = _observe(agent, _status(12, "Route 1"))
    active = text.split("ARCHIVED NOTES:")[0]
    assert "Current objective: route-1" not in active
    assert "continuing north on Route 1" in active
    assert "(legacy, age unknown)" in active
