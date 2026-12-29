"""Standalone unit tests for harness/memory/working.py and harness/memory/diagnostics.py."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.memory import (
    CIRCUIT_BREAKER_IDLE_TURNS,
    CIRCUIT_BREAKER_PREFIX,
    MAX_NOTES_CHARS,
    ROUTE_LOOP_IDLE_TURNS,
    ROUTE_LOOP_PINGPONG_TRIPS,
    ROUTE_LOOP_PREFIX,
    DiagnosticsEnv,
    LoopDiagnostics,
    WorkingMemory,
    WorkingMemoryEnv,
    detect_cycle,
    detect_pingpong,
    format_circuit_breaker_line,
    parse_circuit_breaker,
    parse_legacy_breaker_line,
    parse_map_transitions,
    parse_note_records,
    parse_route_loop_note,
    parse_steer_hint,
    validate_note_index,
)


def _overworld_status(map_id: int = 14, map_name: str = "Route 3") -> dict[str, Any]:
    return {
        "map_id": map_id,
        "map_name": map_name,
        "game_started": True,
        "battle": None,
    }


def test_working_memory_add_edit_delete_and_active_cap() -> None:
    dirty = 0

    def on_dirty() -> None:
        nonlocal dirty
        dirty += 1

    wm = WorkingMemory(
        WorkingMemoryEnv(
            current_objective_key=lambda _st=None: "bill",
            on_dirty=on_dirty,
        )
    )
    wm.memory_turn = 10
    wm.notes_objective_key = "bill"

    assert wm.tool_note({"text": "Face north\nTalk to Bill"}) == {"saved": True}
    assert wm.tool_note({"op": "add", "text": "Leave south"}) == {"saved": True}
    assert wm.note_entries() == ["Face north Talk to Bill", "Leave south"]
    assert dirty == 2

    assert wm.tool_note({"op": "replace", "index": 2, "text": "Use exit (3,7)"}) == {
        "replaced": 2
    }
    assert wm.note_entries() == ["Face north Talk to Bill", "Use exit (3,7)"]

    assert wm.tool_note({"op": "delete", "index": 0}) == {
        "error": "note index 0 is out of range; there are 2 notes"
    }
    assert wm.tool_note({"op": "delete", "index": True}) == {
        "error": "note index must be an integer"
    }
    assert wm.tool_note({"op": "replace", "index": 1, "text": ""}) == {
        "error": "replace requires text"
    }

    assert wm.tool_note({"op": "delete", "index": 1}) == {"deleted": 1}
    assert wm.note_entries() == ["Use exit (3,7)"]

    wm.note_records.insert(
        0,
        {
            "text": "archived note " + ("a" * 200),
            "turn": 2,
            "objective": "route-1",
            "archived": True,
            "source": "agent",
        },
    )
    wm.commit_note_records()
    assert wm.tool_note(
        {"op": "replace", "index": 1, "text": "x" * (MAX_NOTES_CHARS + 5)}
    ) == {"error": f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"}

    for idx in range(5):
        wm.tool_note({"text": f"{idx}-" + ("b" * 296)})
    active_blob = "\n".join(wm.note_entries())
    assert len(active_blob) <= MAX_NOTES_CHARS
    assert wm.archived_note_count() == 1
    assert any(item["text"].startswith("archived note ") for item in wm.note_records)


def test_working_memory_guidance_mode_none_omits_objective_key() -> None:
    mode = "walkthrough"
    wm = WorkingMemory(
        WorkingMemoryEnv(
            current_objective_key=lambda _st=None: "bill",
            guidance_mode=lambda: mode,
        )
    )
    wm.memory_turn = 15
    wm.notes_objective_key = "bill"
    wm.tool_note({"text": "check cottage computer"})
    wm.memory_turn = 18

    walkthrough_text = wm.format_notes()
    assert "(turn 15, obj bill, 3 turns ago) check cottage computer" in walkthrough_text

    mode = "none"
    none_text = wm.format_notes()
    assert "(turn 15, 3 turns ago) check cottage computer" in none_text
    assert "obj bill" not in none_text


def test_working_memory_objective_archive_legacy_repair_and_serialization() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    wm = WorkingMemory(
        WorkingMemoryEnv(
            current_objective_key=lambda _st=None: "route5",
            emit_safe=lambda kind, payload: events.append((kind, payload)),
        )
    )
    wm.restore(
        {
            "notes": (
                "Current objective: help Bill and obtain S.S. Ticket.\n"
                "Keep a Potion for the next trainer.\n"
                "[HUMAN] go south\n"
                "Route 5 gate is south."
            ),
            "note_records": [
                {
                    "text": "Current objective: help Bill and obtain S.S. Ticket.",
                    "turn": 32,
                    "objective": "route5",
                    "archived": False,
                    "source": "legacy",
                },
                {
                    "text": "Keep a Potion for the next trainer.",
                    "turn": 32,
                    "objective": "route5",
                    "archived": True,
                    "source": "legacy",
                },
                {
                    "text": "[HUMAN] go south",
                    "turn": 20,
                    "objective": "bill",
                    "archived": True,
                    "source": "human",
                },
                {
                    "text": "Route 5 gate is south.",
                    "turn": 40,
                    "objective": "route5",
                    "archived": False,
                    "source": "agent",
                },
            ],
            "notes_objective_key": "route5",
            "memory_turn": 44,
        }
    )

    assert any(p.get("status") == "notes_legacy_repaired" for _, p in events)
    wm.sync_memory_lifecycle("route5")
    active_texts = wm.note_entries()
    assert "Current objective: help Bill and obtain S.S. Ticket." not in active_texts
    assert "Keep a Potion for the next trainer." in active_texts
    assert "Route 5 gate is south." in active_texts
    assert wm.archived_note_count() == 2

    wm.sync_memory_lifecycle("vermilion")
    assert wm.last_completed_objective == "route5"
    assert "Route 5 gate is south." not in wm.note_entries()
    assert wm.archived_note_count() == 3

    snapshot = wm.serialize()
    reloaded = WorkingMemory()
    reloaded.restore(snapshot)
    assert reloaded.serialize() == snapshot

    reloaded.clear()
    assert reloaded.notes == ""
    assert reloaded.note_records == []
    assert reloaded.memory_turn == 0


def test_working_memory_steer_lifecycle_and_allow_human_steer_gate() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    allow_steer = True
    wm = WorkingMemory(
        WorkingMemoryEnv(
            current_objective_key=lambda _st=None: "bill",
            steer_max_turns=lambda: 4,
            allow_human_steer=lambda: allow_steer,
            emit_safe=lambda kind, payload: events.append((kind, payload)),
        )
    )
    wm.memory_turn = 10
    wm.notes_objective_key = "bill"
    wm.accept_steer(["talk to Bill"], "bill")
    first = wm.format_steer_observation(None)
    assert "HUMAN STEER" in first
    assert "talk to Bill" in first

    wm.memory_turn = 13
    aged = wm.format_steer_observation(None)
    assert aged == "HUMAN HINT (3 turns ago, human steer): talk to Bill"

    wm.memory_turn = 14
    wm.sync_memory_lifecycle("bill")
    assert wm.steer_hint is None
    assert any(
        p.get("status") == "steer_expired" and p.get("reason") == "turns"
        for _, p in events
    )

    wm.accept_steer(["head east"], "bill")
    wm.sync_memory_lifecycle("house")
    assert wm.steer_hint is None
    assert any(
        p.get("status") == "steer_expired" and p.get("reason") == "objective"
        for _, p in events
    )

    allow_steer = False
    wm.accept_steer(["ignored steer"], "house")
    assert wm.steer_hint is None
    assert wm.format_steer_observation(["live steer"]) == ""


def test_loop_diagnostics_route_pingpong_cycle_discovery_and_expiry() -> None:
    turn = 0
    paused = False
    diag = LoopDiagnostics(
        DiagnosticsEnv(
            turn_counter=lambda: turn,
            script_holds_movement=lambda _p=None: paused,
        )
    )

    diag.sync_route_loop(_overworld_status(60, "Mt Moon B1F"), 16, 11)
    for _ in range(ROUTE_LOOP_PINGPONG_TRIPS):
        turn += 1
        diag.sync_route_loop(_overworld_status(61, "Mt Moon B2F"), 25, 9)
        turn += 1
        diag.sync_route_loop(_overworld_status(60, "Mt Moon B1F"), 16, 11)

    assert diag.route_loop_note is not None
    assert "60<->61" in diag.route_loop_note["line"]
    assert "via (16,11)/(25,9)" in diag.route_loop_note["line"]

    paused = True
    held = diag.format_route_loop(_overworld_status(60, "Mt Moon B1F"), 16, 11)
    assert held.startswith(ROUTE_LOOP_PREFIX)
    assert diag.route_loop_note["idle"] == 0
    paused = False

    for step in range(ROUTE_LOOP_IDLE_TURNS - 1):
        line = diag.format_route_loop(_overworld_status(60, "Mt Moon B1F"), 16, 11)
        assert line.startswith(ROUTE_LOOP_PREFIX), step
    assert diag.format_route_loop(_overworld_status(60, "Mt Moon B1F"), 16, 11) == ""
    assert diag.route_loop_note is None

    cycle_diag = LoopDiagnostics(DiagnosticsEnv(turn_counter=lambda: turn))
    route = [(15, 10, 8), (59, 5, 5), (60, 16, 11)]
    cycle_diag.sync_route_loop(_overworld_status(15), 10, 8)
    for _ in range(3):
        for map_id, x, y in route[1:] + route[:1]:
            turn += 1
            cycle_diag.sync_route_loop(_overworld_status(map_id), x, y)
    assert cycle_diag.route_loop_note is not None
    assert "repeated 3 times" in cycle_diag.route_loop_note["line"]

    cycle_diag.mark_route_discovery()
    assert cycle_diag.route_loop_note is None
    assert cycle_diag.route_epoch == 1


def test_loop_diagnostics_circuit_breaker_and_guidance_mode_none() -> None:
    emitted: list[tuple[str, dict[str, Any]]] = []
    mode = "walkthrough"
    live_state: dict[str, Any] = {
        "pokemon": {"x": 4, "y": 5},
        "status": _overworld_status(88, "Bills House"),
    }
    wm = WorkingMemory(WorkingMemoryEnv(current_objective_key=lambda _st=None: "bill"))
    wm.notes = (
        "CIRCUIT BREAKER: I repeated the same actions at (4,5) on Bills House "
        "for many turns and they did NOT work.\n"
        "keep this note"
    )
    diag = LoopDiagnostics(
        DiagnosticsEnv(
            state=lambda: live_state,
            status=lambda: live_state["status"],
            position=lambda _st: (
                live_state["pokemon"]["x"],
                live_state["pokemon"]["y"],
            ),
            history_action_summary=lambda actions: f"{actions[0]['tool']}()",
            current_objective_key=lambda _st=None: "cerulean-robbery",
            last_completed_objective=lambda: "bill",
            archived_note_count=lambda: 2,
            guidance_mode=lambda: mode,
            migrate_legacy_notes=lambda: wm.strip_prefixed_notes(
                CIRCUIT_BREAKER_PREFIX
            ),
            emit=lambda kind, payload: emitted.append((kind, payload)),
        )
    )

    migrated = diag.format_circuit_breaker(live_state["status"], 4, 5)
    assert migrated.startswith(f"{CIRCUIT_BREAKER_PREFIX} Bills House (4,5)")
    assert wm.notes == "keep this note"

    for _ in range(8):
        assert diag.is_looping(88, 4, 5) in {False, True}
    assert diag.is_looping(88, 4, 5) is True

    diag.clear_circuit_breaker()
    diag.last_tool = {"name": "goto", "args": {"x": 3, "y": 7}, "result": {"arrived": False}}
    diag.record_recent_action('goto(3,7) -> no_path')
    diag.record_recent_action('goto(3,7) -> no_path')
    diag.loop_streak = 10

    assert diag.trigger_circuit_breaker(live_state["status"]) is True
    assert diag.loop_streak == 0
    assert diag.circuit_breaker_note is not None
    assert diag.circuit_breaker_note["tx"] == 3 and diag.circuit_breaker_note["ty"] == 7
    assert "current objective: cerulean-robbery" in diag.breaker_evidence
    assert "last completed objective: bill" in diag.breaker_evidence
    assert "stale notes archived: 2" in diag.breaker_evidence
    assert emitted == [
        ("lifecycle", {"status": "circuit_breaker", "position": "(4,5) on Bills House"})
    ]

    mode = "none"
    none_evidence = diag.breaker_evidence_summary(live_state["status"])
    assert "BREAKER EVIDENCE:" in none_evidence
    assert "current objective:" not in none_evidence
    assert "last completed objective:" not in none_evidence
    assert "cerulean-robbery" not in none_evidence
    assert "stale notes archived: 2" in none_evidence

    for _ in range(CIRCUIT_BREAKER_IDLE_TURNS - 1):
        assert diag.sync_circuit_breaker(live_state["status"], 4, 5) is not None
    assert diag.sync_circuit_breaker(live_state["status"], 4, 5) is None
    assert diag.breaker_evidence == ""


def test_loop_diagnostics_serialization_and_pure_parsers() -> None:
    diag = LoopDiagnostics()
    diag.map_transitions = parse_map_transitions(
        [
            {"from_map": 1, "from_x": 2, "from_y": 3, "to_map": 2, "to_x": 4, "to_y": 5, "turn": 1, "tick": 1, "epoch": 0},
            {"bad": "entry"},
        ]
    )
    diag.route_loop_note = parse_route_loop_note(
        {"line": f"{ROUTE_LOOP_PREFIX} visited maps 1<->2 4 times", "maps": [1, 2], "count": 4, "idle": 2}
    )
    diag.circuit_breaker_note = parse_circuit_breaker(
        {"map_id": 1, "map_name": "Viridian", "x": 2, "y": 3, "tx": 4, "ty": 5, "action": "goto", "count": 10, "idle": 1}
    )
    diag.breaker_evidence = "BREAKER EVIDENCE: test"
    diag.loop_streak = 7
    diag.recent_positions = [(1, 2, 3)]

    payload = diag.serialize()
    restored = LoopDiagnostics()
    restored.restore(payload)
    assert restored.map_transitions == diag.map_transitions
    assert restored.route_loop_note == diag.route_loop_note
    assert restored.circuit_breaker_note == diag.circuit_breaker_note
    assert restored.breaker_evidence == "BREAKER EVIDENCE: test"
    assert restored.loop_streak == 0
    assert restored.recent_positions == []

    assert parse_legacy_breaker_line("CIRCUIT BREAKER: at (9,10) on Route 1 for many turns") is not None
    assert parse_legacy_breaker_line("CIRCUIT BREAKER: unparseable") is None
    assert parse_steer_hint({"text": "  go  north ", "turn": 5, "objective": "bill"}) == {
        "text": "go north",
        "turn": 5,
        "objective": "bill",
        "urgent": False,
    }
    assert parse_note_records(None, "hello\n[HUMAN] steer\nCIRCUIT BREAKER: skip") == [
        {"text": "hello", "turn": None, "objective": None, "archived": False, "source": "legacy"},
        {"text": "[HUMAN] steer", "turn": None, "objective": None, "archived": True, "source": "human"},
    ]
    assert validate_note_index(1, 2) == (1, None)
    assert format_circuit_breaker_line({"map_id": 3, "x": 1, "y": 2, "action": "move", "count": 5}) == (
        f"{CIRCUIT_BREAKER_PREFIX} map 3 (1,2) | action: move | count: 5"
    )
    assert detect_pingpong([], 0) is None
    assert detect_cycle([], 0) is None


def test_eval_preset_disables_human_steer_while_stream_keeps_it() -> None:
    eval_cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        eval_agent = GymAgent(config=eval_cfg)

    status = _overworld_status(1, "Viridian City")
    state = {"pokemon": {"x": 5, "y": 6}, "status": status}
    eval_agent._accept_steer(["do not follow"], "bill")
    assert eval_agent._steer_hint is None
    with patch.object(eval_agent, "state", return_value=state):
        obs = eval_agent._observation_text(status, steer=["live spectator steer"])
    assert "HUMAN STEER" not in obs
    assert "live spectator steer" not in obs
