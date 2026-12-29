from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from harness.actions import (
    DEFAULT_WAIT_FRAMES,
    EVAL_SYSTEM_PROMPT,
    EVAL_TOOLS,
    FRLG_OAKS_LAB_MAP_ID,
    MAX_PRESS_BUTTONS,
    MAX_WAIT_FRAMES,
    PRESS_SETTLE_FRAMES,
    SYSTEM_PROMPT,
    TOOLS,
    TRUNCATION_RETRY_PROMPT,
    RawActionController,
    RawActionEnv,
    ToolRegistry,
    ToolRegistryEnv,
    clamp_wait_frames,
    filter_tool_schemas,
    interaction_target_for_press,
    normalize_press_buttons,
    parse_text_tool_call,
    parse_tool_arguments,
    raw_party_count,
    system_prompt_for_config,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig
from harness.examples import gym_agent, gym_agent_observation
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMResponse
from harness.perception import observer
from harness.runtime import PokemonRunner as RuntimePokemonRunner
from harness.runtime.loop import (
    PokemonRunner,
    replay_assistant_content,
)


def _make_raw_controller(
    *,
    states: list[dict[str, Any]] | None = None,
    facing: str | None = "UP",
    overworld_attempt: bool = True,
    text_box_open: bool = False,
) -> tuple[RawActionController, dict[str, Any]]:
    state_list = list(
        states
        or [
            {
                "pokemon": {"x": 3, "y": 4, "party_count": 0},
                "status": {
                    "map_id": 40,
                    "map_name": "Oak's Lab",
                    "objects": [{"slot": 2, "x": 3, "y": 3}],
                    "party": [],
                },
            }
        ]
    )
    idx = {"i": 0}

    def current_state() -> dict[str, Any]:
        pos = min(idx["i"], len(state_list) - 1)
        return state_list[pos]

    def current_status() -> dict[str, Any]:
        return dict(current_state().get("status") or {})

    log: dict[str, Any] = {
        "pressed": [],
        "sequences": [],
        "forgotten_walls": [],
        "recorded_walls": [],
        "warps": [],
        "tile_visits": [],
        "interactions": [],
        "guidance_interactions": [],
    }

    def do_press(button: str) -> None:
        log["pressed"].append(button)
        if idx["i"] + 1 < len(state_list):
            idx["i"] += 1

    def do_sequence(steps: list[dict[str, Any]]) -> None:
        log["sequences"].append(steps)

    env = RawActionEnv(
        state=current_state,
        status=current_status,
        snapshot_status=current_status,
        position=lambda st: (
            (current_state().get("pokemon") or {}).get("x"),
            (current_state().get("pokemon") or {}).get("y"),
        ),
        press=do_press,
        sequence=do_sequence,
        facing_direction=lambda: facing,
        overworld_movement_attempt=lambda: overworld_attempt,
        text_box_holds_control=lambda: text_box_open,
        forget_wall=lambda m, x, y, d: log["forgotten_walls"].append((m, x, y, d)),
        record_wall=lambda m, x, y, d, before: log["recorded_walls"].append(
            (m, x, y, d, before)
        ),
        record_taken_warp=lambda st, xy, d: log["warps"].append((st.get("map_id"), xy, d)),
        record_tile_visit=lambda st: log["tile_visits"].append(st),
        perception_snapshot=lambda: {"pos": current_state().get("pokemon")},
        update_interaction=lambda name, args, before, after: log["interactions"].append(
            (name, args)
        ),
        on_guidance_interaction=lambda key: log["guidance_interactions"].append(key),
    )
    return RawActionController(env), log


def test_raw_pure_helpers() -> None:
    assert raw_party_count(None) == 0
    assert raw_party_count({"pokemon": {"party_count": 2}}) == 2
    assert raw_party_count({"pokemon": {"party_count": "2"}}) == 0

    assert normalize_press_buttons(["A", "B", "UP", "DOWN", "LEFT", "RIGHT", "START"]) == [
        "A",
        "B",
        "UP",
        "DOWN",
        "LEFT",
        "RIGHT",
    ]
    assert normalize_press_buttons("not-a-list") == []

    assert clamp_wait_frames(0) == 1
    assert clamp_wait_frames(-5) == 1
    assert clamp_wait_frames(9999) == MAX_WAIT_FRAMES
    assert clamp_wait_frames("45") == 45
    assert clamp_wait_frames("bad") == DEFAULT_WAIT_FRAMES
    assert clamp_wait_frames(True) == 1

    status = {"objects": [{"slot": 5, "x": 4, "y": 2}]}
    assert interaction_target_for_press(status, 4, 3, "UP") == 5
    assert interaction_target_for_press(status, 4, 3, "DOWN") == (4, 4)


def test_raw_controller_press_wall_learning_and_guidance_interaction() -> None:
    same_tile = {
        "pokemon": {"x": 3, "y": 4, "party_count": 0},
        "status": {
            "map_id": 40,
            "map_name": "Oak's Lab",
            "objects": [{"slot": 2, "x": 3, "y": 3}],
            "party": [],
        },
    }
    ctrl, log = _make_raw_controller(
        states=[same_tile, same_tile],
        facing="UP",
        overworld_attempt=True,
        text_box_open=True,
    )
    res = ctrl.tool_press(["UP", "A", "B", "LEFT", "RIGHT", "DOWN", "START"])
    assert len(res["pressed"]) == MAX_PRESS_BUTTONS
    assert log["pressed"] == ["UP", "A", "B", "LEFT", "RIGHT", "DOWN"]
    assert all(
        seq == [{"type": "wait", "frames": PRESS_SETTLE_FRAMES}] for seq in log["sequences"]
    )
    assert len(log["recorded_walls"]) == 1
    assert log["recorded_walls"][0][:4] == (40, 3, 4, "UP")
    assert log["guidance_interactions"] == [(40, 2)]
    assert len(log["interactions"]) == MAX_PRESS_BUTTONS
    assert res["entered_new_map"] is False
    assert res["in_battle"] is False


def test_raw_controller_press_forgets_wall_on_map_change() -> None:
    before = {
        "pokemon": {"x": 4, "y": 7, "party_count": 0},
        "status": {"map_id": 40, "map_name": "Oak's Lab", "party": []},
    }
    after = {
        "pokemon": {"x": 12, "y": 12, "party_count": 0},
        "status": {"map_id": 0, "map_name": "Pallet Town", "party": []},
    }
    ctrl, log = _make_raw_controller(states=[before, after], facing="DOWN")
    res = ctrl.tool_press(["DOWN"])
    assert res["entered_new_map"] is True
    assert res["position"] == {"x": 12, "y": 12, "map": 0, "map_name": "Pallet Town"}
    assert log["forgotten_walls"] == [(40, 4, 7, "DOWN")]
    assert log["recorded_walls"] == []


def test_raw_controller_wait_clamps_frames() -> None:
    ctrl, log = _make_raw_controller()
    res = ctrl.tool_wait(9000)
    assert res["waited_frames"] == MAX_WAIT_FRAMES
    assert log["sequences"] == [[{"type": "wait", "frames": MAX_WAIT_FRAMES}]]
    assert res["position"]["map"] == 40


def test_raw_controller_take_starter_gen1_and_battle_guard() -> None:
    in_battle = {
        "pokemon": {"x": 6, "y": 4, "party_count": 0},
        "status": {"map_id": 40, "battle": {"enemy_species": "PIDGEY"}, "party": []},
    }
    ctrl_battle, log_battle = _make_raw_controller(states=[in_battle])
    assert "error" in ctrl_battle.tool_take_starter()
    assert log_battle["pressed"] == []

    before = {
        "pokemon": {"x": 6, "y": 4, "party_count": 0},
        "status": {"map_id": 40, "party": []},
    }
    after = {
        "pokemon": {"x": 6, "y": 4, "party_count": 1},
        "status": {
            "map_id": 40,
            "party": [{"nickname": "SQUIRTLE", "level": 5}],
        },
    }
    ctrl, log = _make_raw_controller(states=[before, before, after])
    result = ctrl.tool_take_starter()
    assert result["acquired"] is True
    assert result["party"] == ["SQUIRTLE Lv5"]
    assert result["phantom_slot"] is False
    assert log["pressed"] == ["A", "A", "A", "A"]

    frlg_before = {
        "pokemon": {"x": 6, "y": 4, "party_count": 0},
        "status": {"map_id": FRLG_OAKS_LAB_MAP_ID, "party": []},
    }
    frlg_after = {
        "pokemon": {"x": 6, "y": 4, "party_count": 1},
        "status": {
            "map_id": FRLG_OAKS_LAB_MAP_ID,
            "party": [{"nickname": "CHARMANDER", "level": 5}],
        },
    }
    ctrl_frlg, log_frlg = _make_raw_controller(states=[frlg_before, frlg_after])
    res_frlg = ctrl_frlg.tool_take_starter()
    assert res_frlg["acquired"] is True
    assert log_frlg["sequences"][0] == [{"type": "wait", "frames": 300}]


def test_registry_schemas_filtering_and_text_call_identity() -> None:
    names = tool_names(TOOLS)
    assert names == (
        "move",
        "goto",
        "press",
        "battle_move",
        "take_starter",
        "run_away",
        "note",
    )
    assert tool_names(filter_tool_schemas(include={"move", "goto"})) == ("move", "goto")
    assert tool_names(filter_tool_schemas(exclude={"take_starter"})) == (
        "move",
        "goto",
        "press",
        "battle_move",
        "run_away",
        "note",
    )
    assert tool_schemas_for_config(HarnessConfig.stream_preset()) == TOOLS
    assert tool_schemas_for_config(HarnessConfig.eval_preset()) == EVAL_TOOLS

    assert parse_tool_arguments('{"x": 4, "y": 5}') == ({"x": 4, "y": 5}, None)
    assert parse_tool_arguments({"slot": 2}) == ({"slot": 2}, None)
    assert parse_tool_arguments(None) == ({}, None)
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments("   ") == ({}, None)
    assert parse_tool_arguments("{}") == ({}, None)

    bad_json, bad_json_err = parse_tool_arguments("not json")
    assert bad_json is None and bad_json_err is not None and "malformed JSON" in bad_json_err
    for non_obj in ('["B"]', "123", '"foo"', "null", [1, 2], 123):
        parsed_val, err_msg = parse_tool_arguments(non_obj)
        assert parsed_val is None
        assert err_msg == "invalid tool arguments: expected JSON object"

    assert parse_text_tool_call('I will walk now: goto(7, 1)') == ("goto", {"x": 7, "y": 1})
    assert parse_text_tool_call('note(op="replace", index=2, text="keep (this)")') == (
        "note",
        {"op": "replace", "index": 2, "text": "keep (this)"},
    )
    assert observer.parse_text_tool_call is parse_text_tool_call
    assert gym_agent_observation.parse_text_tool_call is parse_text_tool_call
    assert gym_agent.parse_text_tool_call is parse_text_tool_call


def test_tool_registry_dispatch_and_execute_lifecycle() -> None:
    calls: list[tuple[str, Any]] = []
    last_tool_box: list[dict[str, Any]] = []
    last_inputs: list[tuple[str, dict[str, Any]]] = []
    interactions: list[str] = []
    recent_actions: list[str] = []
    breaker_results: list[dict[str, Any]] = []

    env = ToolRegistryEnv(
        tool_move=lambda d, s: calls.append(("move", (d, s))) or {"moved": True},
        tool_goto=lambda x, y: calls.append(("goto", (x, y))) or {"arrived": True},
        tool_press=lambda btns: calls.append(("press", btns)) or {"pressed": btns},
        tool_battle_move=lambda slot: calls.append(("battle_move", slot)) or {"used_slot": slot},
        tool_take_starter=lambda: calls.append(("take_starter", None)) or {"acquired": True},
        tool_run_away=lambda: calls.append(("run_away", None)) or {"fled": True},
        tool_note=lambda args: calls.append(("note", args)) or {"saved": True},
        perception_snapshot=lambda: {"control": "OVERWORLD"},
        record_last_input=lambda name, args, before, after, res: last_inputs.append((name, args)),
        update_interaction=lambda name, args, before, after: interactions.append(name),
        history_action_summary=lambda actions: f"{actions[0]['tool']}_summary",
        set_last_tool=lambda payload: last_tool_box.append(payload),
        append_recent_action=lambda summary: recent_actions.append(summary),
        sync_breaker_after_action=lambda res: breaker_results.append(res),
    )
    registry = ToolRegistry(env)

    assert registry.execute_tool("move", {"direction": "RIGHT", "steps": 2}) == {"moved": True}
    assert registry.execute_tool("goto", {"x": 3, "y": 4}) == {"arrived": True}
    assert registry.execute_tool("press", {"buttons": ["A"]}) == {"pressed": ["A"]}
    assert registry.execute_tool("battle_move", {"slot": 2}) == {"used_slot": 2}
    assert registry.execute_tool("take_starter", {}) == {"acquired": True}
    assert registry.execute_tool("run_away", {}) == {"fled": True}
    assert registry.execute_tool("note", {"text": "remember"}) == {"saved": True}
    assert registry.execute_tool("unknown_tool", {}) == {"error": "unknown tool: unknown_tool"}
    assert registry.dispatch_tool("press", ["B"]) == {
        "error": "invalid tool arguments: expected JSON object"
    }
    assert registry.dispatch_tool("move", 123) == {
        "error": "invalid tool arguments: expected JSON object"
    }

    assert calls == [
        ("move", ("RIGHT", 2)),
        ("goto", (3, 4)),
        ("press", ["A"]),
        ("battle_move", 2),
        ("take_starter", None),
        ("run_away", None),
        ("note", {"text": "remember"}),
    ]
    assert [entry["name"] for entry in last_tool_box] == [
        "move",
        "goto",
        "press",
        "battle_move",
        "take_starter",
        "run_away",
        "unknown_tool",
    ]
    assert "press" not in interactions
    assert "note" not in interactions
    assert "goto" in interactions
    assert len(breaker_results) == 8
    assert "note_summary" not in recent_actions


def test_replay_assistant_content_variants() -> None:
    class _Chunk:
        def model_dump(self) -> dict[str, Any]:
            return {"type": "thinking", "text": "hmm"}

    assert replay_assistant_content(None) == ""
    assert replay_assistant_content("ok") == "ok"
    assert replay_assistant_content([{"type": "text", "text": "hi"}, _Chunk(), 3]) == [
        {"type": "text", "text": "hi"},
        {"type": "thinking", "text": "hmm"},
        3,
    ]
    assert replay_assistant_content(_Chunk()) == {"type": "thinking", "text": "hmm"}


def test_pokemon_runner_and_gym_agent_facade_compatibility() -> None:
    assert RuntimePokemonRunner is PokemonRunner
    assert issubclass(GymAgent, PokemonRunner)

    with patch("harness.runtime.loop.LLMClient"), patch(
        "harness.runtime.loop.provider_from_env"
    ):
        runner = PokemonRunner(config=HarnessConfig.eval_preset())

    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent(config=HarnessConfig.eval_preset())

    assert isinstance(agent, PokemonRunner)
    assert agent.name == "Gym Agent"
    assert runner.name == "Pokemon Runner"
    assert isinstance(agent._raw_actions, RawActionController)
    assert isinstance(agent._tools, ToolRegistry)
    assert agent._tools.schemas == EVAL_TOOLS
    assert agent._tools.system_prompt == EVAL_SYSTEM_PROMPT
    assert system_prompt_for_config(HarnessConfig.eval_preset()) == EVAL_SYSTEM_PROMPT
    assert system_prompt_for_config(HarnessConfig.stream_preset()) == SYSTEM_PROMPT

    with patch.object(runner, "_emit_safe"), patch.object(agent, "_emit_safe"):
        m_runner = runner._emit_run_manifest({"rom": {"filename": "pokered.gb"}})
        m_agent = agent._emit_run_manifest({"rom": {"filename": "pokered.gb"}})
    assert m_runner["comparability_hash"] == m_agent["comparability_hash"]

    bare = GymAgent.__new__(GymAgent)
    bare._lock = runner._lock
    bare._history = []
    assert bare._active_system_prompt() == SYSTEM_PROMPT


def test_pokemon_runner_turn_truncation_retry_and_text_recovery() -> None:
    with patch("harness.runtime.loop.LLMClient") as mock_llm_cls, patch(
        "harness.runtime.loop.provider_from_env"
    ):
        runner = PokemonRunner(config=HarnessConfig.eval_preset(max_tokens=128))

    truncated_resp = LLMResponse(
        content="thinking without calling a tool...",
        reasoning=None,
        model="test-model",
        provider="test",
        usage={"prompt_tokens": 10, "completion_tokens": 128},
        latency_ms=5.0,
        cost_usd=0.001,
        attempts=1,
        finish_reason="length",
        raw_response=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="thinking...", tool_calls=[]))]
        ),
    )
    recovered_resp = LLMResponse(
        content='press(["A"])',
        reasoning=None,
        model="test-model",
        provider="test",
        usage={"prompt_tokens": 12, "completion_tokens": 8},
        latency_ms=4.0,
        cost_usd=0.001,
        attempts=1,
        finish_reason="stop",
        raw_response=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='press(["A"])', tool_calls=[]))]
        ),
    )
    mock_llm_cls.return_value.chat.side_effect = [truncated_resp, recovered_resp]

    emitted: list[tuple[str, dict[str, Any]]] = []
    state = {
        "pokemon": {"x": 3, "y": 6, "facing": 0x00, "party_count": 0},
        "status": {
            "map_id": 38,
            "map_name": "Red's House 2F",
            "party": [],
            "badges": [],
            "money": 0,
            "control": "OVERWORLD",
        },
    }
    with (
        patch.object(runner, "state", return_value=state),
        patch.object(runner, "screenshot_bytes", return_value=b"png"),
        patch.object(runner, "sequence"),
        patch.object(runner, "press"),
        patch.object(runner, "take_steering", return_value=[]),
        patch.object(runner, "emit", side_effect=lambda t, p: emitted.append((t, p))),
        patch.object(runner, "_write_overlay_status"),
    ):
        counted = runner._play_one_turn()

    assert counted is True
    event_types = [t for t, _ in emitted]
    assert "llm_truncated" in event_types
    assert "llm_truncation_retry" in event_types
    retry_payload = next(p for t, p in emitted if t == "llm_truncation_retry")
    assert retry_payload["prompt"] == TRUNCATION_RETRY_PROMPT
    actions_payload = next(p for t, p in emitted if t == "actions")
    assert actions_payload["tool_calls"][0]["tool"] == "press"
    assert actions_payload["tool_calls"][0]["via"] == "text"


def test_pokemon_runner_rejects_non_object_tool_arguments_without_emulator_input() -> None:
    with patch("harness.runtime.loop.LLMClient") as mock_llm_cls, patch(
        "harness.runtime.loop.provider_from_env"
    ):
        runner = PokemonRunner(config=HarnessConfig.eval_preset())

    bad_tool_calls = [
        SimpleNamespace(
            id="call_non_obj",
            function=SimpleNamespace(name="press", arguments='["B"]'),
        ),
        SimpleNamespace(
            id="call_bad_json",
            function=SimpleNamespace(name="move", arguments='{"direction":'),
        ),
    ]
    resp = LLMResponse(
        content="",
        reasoning=None,
        model="test-model",
        provider="test",
        usage={"prompt_tokens": 10, "completion_tokens": 10},
        latency_ms=4.0,
        cost_usd=0.001,
        attempts=1,
        finish_reason="tool_calls",
        raw_response=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=bad_tool_calls))]
        ),
    )
    mock_llm_cls.return_value.chat.return_value = resp

    emitted: list[tuple[str, dict[str, Any]]] = []
    state = {
        "pokemon": {"x": 3, "y": 6, "facing": 0x00, "party_count": 0},
        "status": {
            "map_id": 38,
            "map_name": "Red's House 2F",
            "party": [],
            "badges": [],
            "money": 0,
            "control": "OVERWORLD",
        },
    }
    with (
        patch.object(runner, "state", return_value=state),
        patch.object(runner, "screenshot_bytes", return_value=b"png"),
        patch.object(runner, "sequence"),
        patch.object(runner, "press") as mock_press,
        patch.object(runner, "_execute_tool") as mock_exec,
        patch.object(runner, "take_steering", return_value=[]),
        patch.object(runner, "emit", side_effect=lambda t, p: emitted.append((t, p))),
        patch.object(runner, "_write_overlay_status"),
    ):
        counted = runner._play_one_turn()

    assert counted is True
    mock_press.assert_not_called()
    mock_exec.assert_not_called()
    actions_payload = next(p for t, p in emitted if t == "actions")
    recorded = actions_payload["tool_calls"]
    assert len(recorded) == 2
    assert recorded[0]["tool"] == "press"
    assert recorded[0]["result"] == {"error": "invalid tool arguments: expected JSON object"}
    assert recorded[1]["tool"] == "move"
    assert "malformed JSON" in recorded[1]["result"]["error"]


def test_extracted_modules_never_import_gym_agent() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "harness" / "actions" / "raw.py",
        root / "harness" / "actions" / "registry.py",
        root / "harness" / "runtime" / "loop.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "gym_agent" not in node.module, f"{path} imports {node.module}"
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "gym_agent" not in alias.name, f"{path} imports {alias.name}"
