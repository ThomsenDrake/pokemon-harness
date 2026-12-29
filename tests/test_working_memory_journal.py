"""Unit tests for Phase 2 PR 9: free same-turn working memory, factual journal, and non-destructive stall recovery."""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from harness.actions import (
    EVAL_SYSTEM_PROMPT,
    EVAL_TOOLS,
    SYSTEM_PROMPT,
    TOOLS,
    parse_text_tool_call,
    parse_text_tool_calls,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.durable_memory import durable_payload, history_from_payload
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMResponse, gym_system_message, sanitize_chat_messages
from harness.memory import (
    MAX_ACTIVE_NOTES,
    MAX_JOURNAL_ENTRIES,
    MAX_PLAN_CHARS,
    FactualJournal,
    WorkingMemory,
    WorkingMemoryEnv,
)


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _make_response(tool_calls: list[Any], content: str = "") -> LLMResponse:
    return LLMResponse(
        content=content,
        reasoning=None,
        model="test-model",
        provider="test",
        usage={"prompt_tokens": 20, "completion_tokens": 12},
        latency_ms=5.0,
        cost_usd=0.001,
        attempts=1,
        finish_reason="tool_calls" if tool_calls else "stop",
        raw_response=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content, tool_calls=tool_calls)
                )
            ]
        ),
    )


def _tc(call_id: str, name: str, args: dict[str, Any] | str) -> Any:
    raw = json.dumps(args) if isinstance(args, dict) else args
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=raw),
    )


def _base_state(
    *,
    map_id: int = 5,
    map_name: str = "Vermilion City",
    x: int = 10,
    y: int = 12,
    facing: int = 0x04,
    party: list[dict[str, Any]] | None = None,
    badges: list[str] | None = None,
    screen_text: str | None = None,
    menu: dict[str, Any] | None = None,
    control: str = "OVERWORLD",
    in_front: str | None = None,
    collision: dict[str, Any] | None = None,
    pc_box: int | None = None,
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "game_started": True,
        "map_id": map_id,
        "map_name": map_name,
        "party": (
            party
            if party is not None
            else [
                {
                    "slot": 1,
                    "nickname": "BLASTOISE",
                    "species": "Blastoise",
                    "level": 36,
                    "hp": 110,
                    "max_hp": 110,
                    "moves": [{"slot": 1, "name": "Surf", "pp": 15, "max_pp": 15}],
                }
            ]
        ),
        "badges": badges if badges is not None else ["Boulder", "Cascade"],
        "money": 2500,
        "control": control,
        "menu": menu,
    }
    if screen_text is not None:
        status["screen_text"] = screen_text
    if in_front is not None:
        status["in_front"] = in_front
    if collision is not None:
        status["collision"] = collision
    if pc_box is not None:
        status["pc_box"] = pc_box
    return {
        "rom": {"filename": "pokered.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "facing": facing,
            "party_count": len(status["party"]),
            "font_loaded": 1 if screen_text or menu else 0,
            "window_y": 0x00 if screen_text or menu else 0x90,
            "joy_ignore": 0,
        },
        "status": status,
    }


def test_eval_preset_same_turn_update_memory_and_move_executes_memory_first_with_paired_tool_ids() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
    state = _base_state()
    exec_order: list[str] = []
    emitted: list[tuple[str, dict[str, Any]]] = []
    captured_messages: list[dict[str, Any]] = []

    orig_execute = agent._execute_tool

    def tracked_execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_order.append(name)
        if name == "move":
            return {
                "moved": True,
                "position": {"x": 10, "y": 11, "map": 5, "map_name": "Vermilion City"},
            }
        return orig_execute(name, args)

    tool_calls = [
        _tc(
            "call_mem",
            "update_memory",
            {
                "plan": "Buy Poke Balls at Vermilion Mart then catch a Cut user on Route 11",
                "note_op": "add",
                "note_text": "Blastoise cannot learn Cut; need Oddish or Bellsprout",
            },
        ),
        _tc("call_move", "move", {"direction": "UP", "steps": 2}),
    ]
    agent._llm.chat.return_value = _make_response(tool_calls)

    orig_exec_structured = agent._execute_structured_tool_calls

    def spy_structured(
        tcs: list[Any],
        raw_content: Any,
        messages: list[dict[str, Any]],
        actions: list[dict[str, Any]],
        **kwargs: Any,
    ) -> tuple[bool, bool]:
        res = orig_exec_structured(tcs, raw_content, messages, actions, **kwargs)
        captured_messages.extend(messages)
        return res

    with (
        patch.object(agent, "state", return_value=state),
        patch.object(agent, "screenshot_bytes", return_value=b"png"),
        patch.object(agent, "sequence") as mock_seq,
        patch.object(agent, "press") as mock_press,
        patch.object(agent, "take_steering", return_value=[]),
        patch.object(agent, "_execute_tool", side_effect=tracked_execute),
        patch.object(agent, "_execute_structured_tool_calls", side_effect=spy_structured),
        patch.object(agent, "emit", side_effect=lambda t, p: emitted.append((t, p))),
        patch.object(agent, "_write_overlay_status"),
    ):
        counted = agent._play_one_turn()

    assert counted is True
    assert exec_order == ["update_memory", "move"]
    assert mock_press.call_count == 0
    assert mock_seq.call_count == 1
    assert agent._plan == "Buy Poke Balls at Vermilion Mart then catch a Cut user on Route 11"
    assert agent._note_entries() == ["Blastoise cannot learn Cut; need Oddish or Bellsprout"]

    actions_payload = next(p for t, p in emitted if t == "actions")
    recorded = actions_payload["tool_calls"]
    assert [a["tool"] for a in recorded] == ["update_memory", "move"]
    assert recorded[0]["result"]["updated"] is True
    assert recorded[0]["result"]["note"] == {"saved": True}
    assert recorded[1]["result"]["moved"] is True

    assistant_msgs = [m for m in captured_messages if m.get("role") == "assistant" and m.get("tool_calls")]
    tool_msgs = [m for m in captured_messages if m.get("role") == "tool"]
    assert len(assistant_msgs) == 1
    assert [tc["id"] for tc in assistant_msgs[0]["tool_calls"]] == ["call_mem", "call_move"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["call_mem", "call_move"]
    assert json.loads(tool_msgs[0]["content"])["updated"] is True
    assert json.loads(tool_msgs[1]["content"])["moved"] is True
    assert sanitize_chat_messages(captured_messages) == captured_messages


def test_eval_preset_same_turn_reorders_memory_before_game_and_rejects_excess_calls() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
    state = _base_state()

    exec_order: list[str] = []
    orig_execute = agent._execute_tool

    def tracked_execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_order.append(name)
        if name in {"move", "press"}:
            return {"ok": True, "tool": name}
        return orig_execute(name, args)

    messages: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "_execute_tool", side_effect=tracked_execute
    ):
        agent._execute_structured_tool_calls(
            [
                _tc("id_game1", "move", {"direction": "LEFT", "steps": 1}),
                _tc("id_mem1", "update_memory", {"plan": "Head east to Route 11"}),
                _tc("id_game2", "press", {"buttons": ["A"]}),
                _tc("id_mem2", "note", {"text": "duplicate memory call"}),
            ],
            "",
            messages,
            actions,
        )

    assert exec_order == ["update_memory", "move"]
    assert agent._plan == "Head east to Route 11"
    assert agent._note_entries() == []

    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == [
        "id_game1",
        "id_mem1",
        "id_game2",
        "id_mem2",
    ]
    assert json.loads(tool_msgs[0]["content"]) == {"ok": True, "tool": "move"}
    assert json.loads(tool_msgs[1]["content"])["updated"] is True
    assert "at most one game tool" in json.loads(tool_msgs[2]["content"])["error"]
    assert "at most one memory tool" in json.loads(tool_msgs[3]["content"])["error"]
    assert sanitize_chat_messages(messages) == messages


def test_stream_preset_keeps_one_tool_per_turn_contract_and_rejects_update_memory() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    assert stream_agent._config.free_memory_turn is False
    assert stream_agent._config.factual_journal is False
    assert stream_agent._config.destructive_breaker_wipe is True
    assert stream_agent._config.history_turns == 10
    assert "update_memory" not in tool_names(stream_agent._tools.schemas)
    assert stream_agent._tools.schemas == TOOLS
    assert stream_agent._tools.system_prompt == SYSTEM_PROMPT
    assert "unknown tool" in stream_agent._tools.dispatch_tool(
        "update_memory", {"plan": "nope"}
    )["error"]

    state = _base_state(
        screen_text="BLASTOISE is not / compatible with / CUT.",
        menu={
            "kind": "mart",
            "cursor": 0,
            "selected": "POKE BALL ¥200",
            "items": ["POKE BALL ¥200", "POTION ¥300", "CANCEL"],
        },
        control="MENU",
    )
    captured_user_text: list[str] = []

    def fake_chat(messages: list[dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        for block in messages[-1]["content"]:
            if isinstance(block, dict) and block.get("type") == "text":
                captured_user_text.append(block["text"])
        return _make_response([_tc("c1", "press", {"buttons": ["A"]})])

    stream_agent._history = [
        gym_system_message(stream_agent._tools.system_prompt, config=stream_agent._config)
    ]
    stream_agent._llm.chat.side_effect = fake_chat
    with (
        patch.object(stream_agent, "state", return_value=state),
        patch.object(stream_agent, "screenshot_bytes", return_value=b"png"),
        patch.object(stream_agent, "sequence"),
        patch.object(stream_agent, "press"),
        patch.object(stream_agent, "take_steering", return_value=[]),
        patch.object(stream_agent, "_execute_tool", return_value={"pressed": ["A"]}),
        patch.object(stream_agent, "emit"),
        patch.object(stream_agent, "_write_overlay_status"),
    ):
        stream_agent._play_one_turn()

    assert captured_user_text
    assert captured_user_text[0].endswith("\n\nCall exactly one tool.")
    assert "KNOWN FACTS:" not in captured_user_text[0]
    assert stream_agent._factual_journal.entries == []


def test_standalone_update_memory_plan_notes_cap_text_recovery_and_observation_order() -> None:
    wm = WorkingMemory(WorkingMemoryEnv(guidance_mode=lambda: "none"))
    wm.memory_turn = 3

    assert "error" in wm.tool_update_memory()
    res = wm.tool_update_memory(
        plan="   Walk   east\n to Route 11   " + ("x" * 500),
        note_op="add",
        note_text="Need Cut user",
    )
    assert res["updated"] is True
    assert len(wm.plan) == MAX_PLAN_CHARS
    assert wm.plan.startswith("Walk east to Route 11")
    assert wm.note_entries() == ["Need Cut user"]

    for idx in range(MAX_ACTIVE_NOTES + 3):
        wm.tool_update_memory(note_op="add", note_text=f"note-{idx}")
    assert len(wm.active_note_records()) == MAX_ACTIVE_NOTES
    assert wm.note_entries()[-1] == f"note-{MAX_ACTIVE_NOTES + 2}"
    assert wm.note_entries()[0] == "note-3"

    rep = wm.tool_update_memory(note_op="replace", note_index=1, note_text="replaced-note")
    assert rep["note"] == {"replaced": 1}
    assert wm.note_entries()[0] == "replaced-note"

    deleted = wm.tool_update_memory(note_op="delete", note_index=1)
    assert deleted["note"] == {"deleted": 1}
    assert wm.note_entries()[0] == "note-4"

    cleared = wm.tool_update_memory(plan="")
    assert cleared["updated"] is True
    assert wm.plan == ""

    assert parse_text_tool_call(
        'update_memory(plan="Get Cut user (Route 11)", note_op="add", note_text="Buy Poke Balls")'
    ) == (
        "update_memory",
        {
            "plan": "Get Cut user (Route 11)",
            "note_op": "add",
            "note_text": "Buy Poke Balls",
        },
    )

    agent = _make_agent(HarnessConfig.eval_preset())
    agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
    state = _base_state()
    agent._llm.chat.side_effect = [
        _make_response(
            [
                _tc(
                    "mem_only",
                    "update_memory",
                    {
                        "plan": "Catch Oddish on Route 11",
                        "note_op": "add",
                        "note_text": "Buy 5 Poke Balls",
                    },
                )
            ]
        ),
        _make_response([_tc("game_after", "press", {"buttons": ["A"]})]),
    ]
    with (
        patch.object(agent, "state", return_value=state),
        patch.object(agent, "screenshot_bytes", return_value=b"png"),
        patch.object(agent, "sequence"),
        patch.object(agent, "press") as mock_press,
        patch.object(agent, "take_steering", return_value=[]),
        patch.object(agent, "emit"),
        patch.object(agent, "_write_overlay_status"),
    ):
        assert agent._play_one_turn() is True
    assert agent._llm.chat.call_count == 2
    assert mock_press.call_count == 1

    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(state["status"])
    assert "PLAN: Catch Oddish on Route 11" in obs
    assert "NOTES:" in obs
    assert obs.index("PLAN: Catch Oddish on Route 11") < obs.index("NOTES:")


def test_memory_only_reply_loops_for_game_tool_in_same_turn_and_rejects_second_memory_call() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
    state = _base_state()
    exec_order: list[str] = []
    emitted: list[tuple[str, dict[str, Any]]] = []
    captured_chat_histories: list[list[dict[str, Any]]] = []

    orig_execute = agent._execute_tool

    def tracked_execute(name: str, args: dict[str, Any]) -> dict[str, Any]:
        exec_order.append(name)
        if name == "move":
            return {
                "moved": True,
                "position": {"x": 10, "y": 11, "map": 5, "map_name": "Vermilion City"},
            }
        return orig_execute(name, args)

    responses = [
        _make_response(
            [
                _tc(
                    "call_mem_1",
                    "update_memory",
                    {"plan": "Step 1: walk east", "note_op": "add", "note_text": "Note A"},
                )
            ]
        ),
        _make_response(
            [
                _tc("call_mem_2", "update_memory", {"plan": "Should be rejected"}),
                _tc("call_move_1", "move", {"direction": "RIGHT", "steps": 2}),
            ]
        ),
    ]

    def fake_chat(messages: list[dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        captured_chat_histories.append([dict(m) for m in messages])
        return responses.pop(0)

    agent._llm.chat.side_effect = fake_chat
    with (
        patch.object(agent, "state", return_value=state),
        patch.object(agent, "screenshot_bytes", return_value=b"png"),
        patch.object(agent, "sequence"),
        patch.object(agent, "take_steering", return_value=[]),
        patch.object(agent, "_execute_tool", side_effect=tracked_execute),
        patch.object(agent, "emit", side_effect=lambda t, p: emitted.append((t, p))),
        patch.object(agent, "_write_overlay_status"),
    ):
        assert agent._play_one_turn() is True

    assert exec_order == ["update_memory", "move"]
    assert agent._plan == "Step 1: walk east"
    assert agent._note_entries() == ["Note A"]
    assert len(captured_chat_histories) == 2
    second_call_msgs = captured_chat_histories[1]
    assert second_call_msgs[-2]["role"] == "assistant"
    assert second_call_msgs[-1]["role"] == "tool"
    assert second_call_msgs[-1]["tool_call_id"] == "call_mem_1"
    assert sanitize_chat_messages(second_call_msgs) == second_call_msgs

    actions_payload = next(p for t, p in emitted if t == "actions")
    recorded = actions_payload["tool_calls"]
    assert [a["tool"] for a in recorded] == ["update_memory", "move", "update_memory"]
    assert recorded[0]["result"]["updated"] is True
    assert recorded[1]["result"]["moved"] is True
    assert "at most one memory tool" in recorded[2]["result"]["error"]


def test_paired_text_fallback_tool_calls_both_orderings_and_memory_first() -> None:
    calls_a = parse_text_tool_calls(
        'move(UP, 1)\nupdate_memory(plan="goto(5, 5) later", note_op="add", note_text="Checked")'
    )
    assert calls_a == [
        ("move", {"direction": "UP", "steps": 1}),
        (
            "update_memory",
            {"plan": "goto(5, 5) later", "note_op": "add", "note_text": "Checked"},
        ),
    ]
    assert parse_text_tool_call('move(UP, 1)\nupdate_memory(plan="Head north")') == (
        "update_memory",
        {"plan": "Head north"},
    )

    for text_reply in (
        'update_memory(plan="Go north") then move(UP, 1)',
        'move(UP, 1) and update_memory(plan="Go north")',
    ):
        agent = _make_agent(HarnessConfig.eval_preset())
        agent._history = [
            gym_system_message(agent._tools.system_prompt, config=agent._config)
        ]
        state = _base_state()
        exec_order: list[str] = []
        emitted: list[tuple[str, dict[str, Any]]] = []
        orig_execute = agent._execute_tool

        def tracked_execute(
            name: str,
            args: dict[str, Any],
            _orig: Any = orig_execute,
            _order: list[str] = exec_order,
        ) -> dict[str, Any]:
            _order.append(name)
            if name == "move":
                return {"moved": True}
            return _orig(name, args)

        agent._llm.chat.return_value = _make_response([], content=text_reply)
        with (
            patch.object(agent, "state", return_value=state),
            patch.object(agent, "screenshot_bytes", return_value=b"png"),
            patch.object(agent, "sequence"),
            patch.object(agent, "take_steering", return_value=[]),
            patch.object(agent, "_execute_tool", side_effect=tracked_execute),
            patch.object(agent, "emit", side_effect=lambda t, p: emitted.append((t, p))),
            patch.object(agent, "_write_overlay_status"),
        ):
            assert agent._play_one_turn() is True

        assert exec_order == ["update_memory", "move"]
        assert agent._plan == "Go north"
        recorded = next(p for t, p in emitted if t == "actions")["tool_calls"]
        assert [a["tool"] for a in recorded] == ["update_memory", "move"]
        assert all(a["via"] == "text" for a in recorded)

    follow_agent = _make_agent(HarnessConfig.eval_preset())
    follow_agent._history = [
        gym_system_message(follow_agent._tools.system_prompt, config=follow_agent._config)
    ]
    state = _base_state()
    follow_agent._llm.chat.side_effect = [
        _make_response([], content='update_memory(plan="Then press A")'),
        _make_response([], content='press(["A"])'),
    ]
    with (
        patch.object(follow_agent, "state", return_value=state),
        patch.object(follow_agent, "screenshot_bytes", return_value=b"png"),
        patch.object(follow_agent, "sequence"),
        patch.object(follow_agent, "press") as mock_press,
        patch.object(follow_agent, "take_steering", return_value=[]),
        patch.object(follow_agent, "emit"),
        patch.object(follow_agent, "_write_overlay_status"),
    ):
        assert follow_agent._play_one_turn() is True
    assert follow_agent._plan == "Then press A"
    assert mock_press.call_count == 1


def test_factual_journal_tm_hm_incompatibility_dedup_two_box_and_party_invalidation() -> None:
    journal = FactualJournal()
    party = [
        {"slot": 1, "nickname": "BLASTOISE", "species": "Blastoise", "level": 36},
        {"slot": 2, "nickname": "PIDGEY", "species": "Pidgey", "level": 12},
    ]

    journal.observe(
        {
            "game_started": True,
            "party": party,
            "control": "MENU",
            "menu": {"kind": "bag", "selected": "HM01", "items": ["HM01", "CANCEL"]},
        },
        turn=1,
    )
    journal.observe(
        {
            "game_started": True,
            "party": party,
            "control": "DIALOGUE",
            "screen_text": "BLASTOISE is not / compatible with",
        },
        turn=2,
    )
    assert any(e["text"] == "BLASTOISE cannot learn HM01" for e in journal.entries)

    journal.observe(
        {
            "game_started": True,
            "party": party,
            "control": "DIALOGUE",
            "screen_text": "It can't learn / CUT.",
        },
        turn=3,
    )
    texts = [e["text"] for e in journal.entries]
    assert texts == ["BLASTOISE cannot learn CUT"]

    for t in range(4, 105):
        changed = journal.observe(
            {
                "game_started": True,
                "party": party,
                "control": "DIALOGUE",
                "screen_text": "BLASTOISE is not / compatible with / CUT.",
            },
            turn=t,
        )
        assert changed is False
    assert len(journal.entries) == 1

    journal.observe(
        {
            "game_started": True,
            "party": party,
            "control": "DIALOGUE",
            "screen_text": "PIDGEY is not able to learn SURF.",
        },
        turn=105,
    )
    assert [e["text"] for e in journal.entries] == [
        "BLASTOISE cannot learn CUT",
        "PIDGEY cannot learn SURF",
    ]

    journal.observe(
        {
            "game_started": True,
            "party": [{"slot": 1, "nickname": "PIDGEY", "species": "Pidgey", "level": 12}],
            "control": "OVERWORLD",
        },
        turn=106,
    )
    assert [e["text"] for e in journal.entries] == ["PIDGEY cannot learn SURF"]


def test_factual_journal_nicknamed_evolution_invalidates_tm_incompatibility() -> None:
    journal = FactualJournal()
    journal.observe(
        {
            "game_started": True,
            "party": [
                {"slot": 1, "nickname": "SPLASHY", "species": "Magikarp", "level": 19}
            ],
            "control": "DIALOGUE",
            "screen_text": "SPLASHY is not / compatible with / SURF.",
        },
        turn=1,
    )
    assert len(journal.entries) == 1
    assert journal.entries[0]["text"] == "SPLASHY cannot learn SURF"
    assert journal.entries[0]["species"] == "MAGIKARP"

    journal.observe(
        {
            "game_started": True,
            "party": [
                {"slot": 1, "nickname": "SPLASHY", "species": "Gyarados", "level": 20}
            ],
            "control": "OVERWORLD",
        },
        turn=2,
    )
    assert journal.entries == []

    journal.observe(
        {
            "game_started": True,
            "party": [{"slot": 1, "nickname": "MYSTERY", "level": 10}],
            "control": "DIALOGUE",
            "screen_text": "MYSTERY is not / compatible with / CUT.",
        },
        turn=3,
    )
    assert len(journal.entries) == 1
    assert "species" not in journal.entries[0]

    journal.observe(
        {
            "game_started": True,
            "party": [{"slot": 1, "nickname": "OTHER", "level": 10}],
            "control": "OVERWORLD",
        },
        turn=4,
    )
    assert journal.entries == []


def test_factual_journal_pc_box_empty_contents_and_invalidation() -> None:
    journal = FactualJournal()
    party_1 = [{"slot": 1, "nickname": "BLASTOISE", "species": "Blastoise", "level": 36}]

    journal.observe(
        {
            "game_started": True,
            "party": party_1,
            "pc_box": 1,
            "control": "DIALOGUE",
            "in_front": "PC/computer at (13,3)",
            "screen_text": "There's nothing here!",
        },
        turn=10,
    )
    assert [e["text"] for e in journal.entries] == ["PC Box 1 checked: empty (0 Pokemon)"]

    party_2 = party_1 + [{"slot": 2, "nickname": "ODDISH", "species": "Oddish", "level": 13}]
    journal.observe(
        {
            "game_started": True,
            "party": party_2,
            "pc_box": 1,
            "control": "OVERWORLD",
        },
        turn=11,
    )
    assert journal.entries == []

    journal.observe(
        {
            "game_started": True,
            "party": party_2,
            "pc_box": 2,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 0,
                "selected": "PIKACHU Lv12",
                "items": ["PIKACHU Lv12", "PIDGEY Lv5"],
                "scroll_offset": 0,
            },
        },
        turn=12,
    )
    journal.observe(
        {
            "game_started": True,
            "party": party_2,
            "pc_box": 2,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 1,
                "selected": "RATTATA Lv4",
                "items": ["PIDGEY Lv5", "RATTATA Lv4"],
                "scroll_offset": 1,
            },
        },
        turn=13,
    )
    assert [e["text"] for e in journal.entries] == [
        "PC Box 2 checked (partial, seen 3+): PIKACHU Lv12, PIDGEY Lv5, RATTATA Lv4"
    ]

    journal.observe(
        {
            "game_started": True,
            "party": party_2,
            "pc_box": 2,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 1,
                "selected": "CANCEL",
                "items": ["RATTATA Lv4", "CANCEL"],
                "scroll_offset": 2,
            },
        },
        turn=14,
    )
    assert [e["text"] for e in journal.entries] == [
        "PC Box 2 checked: 3 Pokemon (PIKACHU Lv12, PIDGEY Lv5, RATTATA Lv4)"
    ]

    journal.observe(
        {
            "game_started": True,
            "party": party_2,
            "pc_box": 3,
            "control": "OVERWORLD",
        },
        turn=15,
    )
    assert journal.entries == []


def test_factual_journal_pc_box_duplicate_species_partial_and_complete_coverage() -> None:
    journal = FactualJournal()
    party = [{"slot": 1, "nickname": "BLASTOISE", "species": "Blastoise", "level": 36}]

    journal.observe(
        {
            "game_started": True,
            "party": party,
            "pc_box": 1,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 0,
                "selected": "PIDGEY Lv5",
                "items": ["PIDGEY Lv5", "PIDGEY Lv5", "RATTATA Lv4", "CATERPIE Lv4"],
                "scroll_offset": 0,
            },
        },
        turn=1,
    )
    assert [e["text"] for e in journal.entries] == [
        "PC Box 1 checked (partial, seen 4+): PIDGEY Lv5 x2, RATTATA Lv4, CATERPIE Lv4"
    ]
    assert journal.entries[0]["pokemon"] == [
        "PIDGEY Lv5",
        "PIDGEY Lv5",
        "RATTATA Lv4",
        "CATERPIE Lv4",
    ]

    serialized = journal.serialize()
    reloaded = FactualJournal()
    reloaded.restore(serialized)
    assert reloaded.serialize() == serialized

    reloaded.observe(
        {
            "game_started": True,
            "party": party,
            "pc_box": 1,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 2,
                "selected": "CANCEL",
                "items": ["RATTATA Lv4", "CATERPIE Lv4", "CANCEL"],
                "scroll_offset": 2,
            },
        },
        turn=2,
    )
    assert [e["text"] for e in reloaded.entries] == [
        "PC Box 1 checked: 4 Pokemon (PIDGEY Lv5 x2, RATTATA Lv4, CATERPIE Lv4)"
    ]

    tail_only = FactualJournal()
    tail_only.observe(
        {
            "game_started": True,
            "party": party,
            "pc_box": 4,
            "control": "MENU",
            "menu": {
                "kind": "pc",
                "cursor": 0,
                "selected": "RATTATA Lv4",
                "items": ["RATTATA Lv4", "CANCEL"],
                "scroll_offset": 2,
            },
        },
        turn=3,
    )
    assert [e["text"] for e in tail_only.entries] == [
        "PC Box 4 checked (partial, seen 1+): RATTATA Lv4"
    ]


def test_factual_journal_mart_stock_merges_across_scrolled_pages_and_survives_pruning() -> None:
    journal = FactualJournal()

    journal.observe(
        {
            "game_started": True,
            "map_id": 91,
            "map_name": "Vermilion Mart",
            "control": "MENU",
            "menu": {
                "kind": "mart",
                "cursor": 0,
                "selected": "POKE BALL ¥200",
                "items": ["POKE BALL ¥200", "SUPER POTION ¥700", "CANCEL"],
                "scroll_offset": 0,
            },
        },
        turn=1,
    )
    journal.observe(
        {
            "game_started": True,
            "map_id": 91,
            "map_name": "Vermilion Mart",
            "control": "MENU",
            "menu": {
                "kind": "mart",
                "cursor": 1,
                "selected": "REPEL ¥350",
                "items": ["SUPER POTION ¥700", "ICE HEAL ¥250", "REPEL ¥350", "CANCEL"],
                "scroll_offset": 2,
            },
        },
        turn=2,
    )
    assert [e["text"] for e in journal.entries] == [
        "Vermilion Mart: POKE BALL ¥200, SUPER POTION ¥700, ICE HEAL ¥250, REPEL ¥350"
    ]

    for i in range(MAX_JOURNAL_ENTRIES + 4):
        journal.observe(
            {
                "game_started": True,
                "map_id": 100 + i,
                "map_name": f"Town {i}",
                "badges": ["Boulder"],
                "in_front": f"tile ({i},1)",
                "screen_text": "The door is locked.",
            },
            turn=10 + i,
        )
    assert len(journal.entries) == MAX_JOURNAL_ENTRIES
    assert any(e["kind"] == "mart" for e in journal.entries)
    assert not any(e.get("map_id") == 100 for e in journal.entries)


def test_factual_journal_blocked_interactions_and_invalidation() -> None:
    journal = FactualJournal()

    journal.observe(
        {
            "game_started": True,
            "map_id": 5,
            "map_name": "Vermilion City",
            "badges": ["Boulder"],
            "in_front": "tile (15,18)",
            "screen_text": "This tree can be / CUT!",
            "collision": {"width": 40, "height": 36, "impassable": [[15, 18]]},
        },
        {"x": 15, "y": 19, "facing": 0x04},
        turn=1,
    )
    assert [e["text"] for e in journal.entries] == [
        "Vermilion City (15,18): tree requires CUT"
    ]

    journal.observe(
        {
            "game_started": True,
            "map_id": 5,
            "map_name": "Vermilion City",
            "badges": ["Boulder"],
            "collision": {"width": 40, "height": 36, "impassable": []},
        },
        {"x": 15, "y": 19, "facing": 0x04},
        turn=2,
    )
    assert journal.entries == []

    journal.observe(
        {
            "game_started": True,
            "map_id": 8,
            "map_name": "Cinnabar Island",
            "badges": ["Boulder", "Cascade"],
            "in_front": "tile (18,3)",
            "screen_text": "The door is locked.",
        },
        {"x": 18, "y": 4, "facing": 0x04},
        turn=3,
    )
    assert [e["text"] for e in journal.entries] == [
        "Cinnabar Island (18,3): door is locked"
    ]
    journal.observe(
        {
            "game_started": True,
            "map_id": 8,
            "map_name": "Cinnabar Island",
            "badges": ["Boulder", "Cascade", "Thunder"],
        },
        {"x": 18, "y": 4, "facing": 0x04},
        turn=4,
    )
    assert journal.entries == []

    journal.observe(
        {
            "game_started": True,
            "map_id": 5,
            "map_name": "Vermilion City",
            "badges": ["Boulder"],
            "in_front": "tile (12,18)",
            "screen_text": "A new BADGE is / required.",
        },
        {"x": 12, "y": 19, "facing": 0x04},
        turn=5,
    )
    assert len(journal.entries) == 1
    journal.observe(
        {
            "game_started": True,
            "map_id": 5,
            "map_name": "Vermilion City",
            "badges": ["Boulder"],
        },
        {"x": 12, "y": 18, "facing": 0x04},
        turn=6,
    )
    assert journal.entries == []


def test_eval_observation_renders_known_facts_and_post_tool_hook_records_facts() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
    before_state = _base_state()
    after_state = _base_state(
        screen_text="BLASTOISE is not / compatible with / CUT.",
        control="DIALOGUE",
    )

    states = [before_state, before_state, before_state, after_state, after_state, after_state]
    idx = {"i": 0}

    def next_state() -> dict[str, Any]:
        pos = min(idx["i"], len(states) - 1)
        return states[pos]

    def fake_exec(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        idx["i"] = 3
        return {"pressed": ["A"]}

    agent._llm.chat.return_value = _make_response([_tc("c1", "press", {"buttons": ["A"]})])
    with (
        patch.object(agent, "state", side_effect=next_state),
        patch.object(agent, "screenshot_bytes", return_value=b"png"),
        patch.object(agent, "sequence"),
        patch.object(agent, "take_steering", return_value=[]),
        patch.object(agent, "_execute_tool", side_effect=fake_exec),
        patch.object(agent, "emit"),
        patch.object(agent, "_write_overlay_status"),
    ):
        agent._play_one_turn()

    assert [e["text"] for e in agent._factual_journal.entries] == [
        "BLASTOISE cannot learn CUT"
    ]
    with patch.object(agent, "state", return_value=before_state):
        obs = agent._observation_text(before_state["status"])
    assert "KNOWN FACTS:\n- BLASTOISE cannot learn CUT" in obs


def test_serialize_restore_durable_roundtrip_and_clear_for_plan_and_factual_journal() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._tool_update_memory(
        {
            "plan": "Walk to Route 11 and catch an Oddish",
            "note_op": "add",
            "note_text": "Vermilion Mart sells Poke Balls",
        }
    )
    state = _base_state(
        screen_text="BLASTOISE is not / compatible with / CUT.",
        menu={
            "kind": "mart",
            "cursor": 0,
            "selected": "POKE BALL ¥200",
            "items": ["POKE BALL ¥200", "POTION ¥300"],
        },
        control="MENU",
    )
    agent._observe_factual_journal(state["status"], state["pokemon"])

    serialized = agent.serialize_history()
    assert serialized["plan"] == "Walk to Route 11 and catch an Oddish"
    assert len(serialized["factual_journal"]["entries"]) == 2

    restored = _make_agent(HarnessConfig.eval_preset())
    restored.restore_history(serialized)
    assert restored._plan == agent._plan
    assert restored._factual_journal.serialize() == agent._factual_journal.serialize()

    payload = durable_payload(
        serialized,
        identity={
            "player_name": "RED",
            "player_id": 7,
            "play_time": "1:00",
            "play_minutes": 60,
            "rom": "pokered",
        },
        goal="",
    )
    disk_restored = _make_agent(HarnessConfig.eval_preset())
    disk_restored.restore_history(history_from_payload(payload))
    assert disk_restored._plan == agent._plan
    assert disk_restored._factual_journal.serialize() == agent._factual_journal.serialize()

    legacy_restored = _make_agent(HarnessConfig.eval_preset())
    legacy_restored.restore_history({"notes": "legacy note"})
    assert legacy_restored._plan == ""
    assert legacy_restored._factual_journal.entries == []
    assert legacy_restored._note_entries() == ["legacy note"]

    restored._clear_durable_fields()
    assert restored._plan == ""
    assert restored._factual_journal.entries == []


def test_non_destructive_circuit_breaker_in_eval_vs_destructive_wipe_in_stream() -> None:
    state = _base_state()

    eval_agent = _make_agent(HarnessConfig.eval_preset())
    eval_agent._notes_objective_key = eval_agent._current_objective_key(state["status"])
    eval_agent._history = [
        {"role": "system", "content": EVAL_SYSTEM_PROMPT},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "move(UP,1)"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "move(DOWN,1)"},
    ]
    eval_agent._tool_update_memory(
        {"plan": "Keep working toward Route 11", "note_op": "add", "note_text": "Mart east"}
    )
    eval_agent._observe_factual_journal(
        {**state["status"], "screen_text": "BLASTOISE is not / compatible with / CUT."},
        state["pokemon"],
    )
    eval_agent._recent_positions = [(5, 10, 12)] * 8
    eval_agent._recent_actions = ['move("direction":"UP","steps":1) -> blocked'] * 4
    eval_agent._loop_streak = 10

    with patch.object(eval_agent, "state", return_value=state), patch.object(
        eval_agent, "emit"
    ):
        assert eval_agent._circuit_breaker(state["status"]) is True
        obs = eval_agent._observation_text(state["status"])

    assert len(eval_agent._history) == 5
    assert eval_agent._plan == "Keep working toward Route 11"
    assert eval_agent._note_entries() == ["Mart east"]
    assert [e["text"] for e in eval_agent._factual_journal.entries] == [
        "BLASTOISE cannot learn CUT"
    ]
    assert "STALL TELEMETRY:" in obs
    assert "CIRCUIT BREAKER:" in obs
    assert "BREAKER EVIDENCE:" in obs

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    stream_agent._history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "move(UP,1)"},
    ]
    stream_agent._recent_positions = [(5, 10, 12)] * 8
    stream_agent._loop_streak = 10
    with patch.object(stream_agent, "state", return_value=state), patch.object(
        stream_agent, "emit"
    ):
        assert stream_agent._circuit_breaker(state["status"]) is True
    assert len(stream_agent._history) == 1
    assert stream_agent._history[0]["role"] == "system"


def test_history_window_honors_config_history_turns_18_eval_vs_10_stream_text_only() -> None:
    state = _base_state()

    for label, cfg, expected_turns in (
        ("eval", HarnessConfig.eval_preset(), 18),
        ("stream", HarnessConfig.stream_preset(), 10),
    ):
        agent = _make_agent(cfg)
        agent._history = [gym_system_message(agent._tools.system_prompt, config=agent._config)]
        agent._llm.chat.return_value = _make_response([_tc("c1", "press", {"buttons": ["A"]})])
        with (
            patch.object(agent, "state", return_value=state),
            patch.object(agent, "screenshot_bytes", return_value=b"png"),
            patch.object(agent, "sequence"),
            patch.object(agent, "take_steering", return_value=[]),
            patch.object(agent, "_execute_tool", return_value={"pressed": ["A"]}),
            patch.object(agent, "emit"),
            patch.object(agent, "_write_overlay_status"),
        ):
            for _ in range(expected_turns + 4):
                agent._play_one_turn()

        assert len(agent._history) == 1 + expected_turns * 2, label
        assert "data:image/" not in json.dumps(agent._history)


def test_manifest_and_comparability_dict_reflect_new_flags_and_update_memory_schema() -> None:
    eval_cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    stream_cfg = HarnessConfig.stream_preset(model="openai/gpt-5-nano")

    eval_comp = eval_cfg.comparability_dict()
    stream_comp = stream_cfg.comparability_dict()
    assert eval_comp["free_memory_turn"] is True
    assert eval_comp["factual_journal"] is True
    assert eval_comp["destructive_breaker_wipe"] is False
    assert eval_comp["history_turns"] == 18
    assert stream_comp["free_memory_turn"] is False
    assert stream_comp["factual_journal"] is False
    assert stream_comp["destructive_breaker_wipe"] is True
    assert stream_comp["history_turns"] == 10

    assert "update_memory" in tool_names(EVAL_TOOLS)
    assert "update_memory" in tool_names(tool_schemas_for_config(eval_cfg))
    assert "update_memory" not in tool_names(tool_schemas_for_config(stream_cfg))
    assert "update_memory" in EVAL_SYSTEM_PROMPT

    base_manifest = build_run_manifest(
        eval_cfg,
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    for field, alt_val in (
        ("free_memory_turn", False),
        ("factual_journal", False),
        ("destructive_breaker_wipe", True),
        ("history_turns", 12),
    ):
        alt_manifest = build_run_manifest(
            eval_cfg.with_overrides(**{field: alt_val}),
            resolved_model="openai/gpt-5-nano",
            git_sha="abc",
            git_dirty=False,
        )
        assert alt_manifest["comparability_hash"] != base_manifest["comparability_hash"], field

    env_eval = HarnessConfig.from_env({"POKEMON_HARNESS_PRESET": "eval"})
    assert env_eval.history_turns == 18
    assert env_eval.free_memory_turn is True
    assert env_eval.factual_journal is True
    assert env_eval.destructive_breaker_wipe is False
