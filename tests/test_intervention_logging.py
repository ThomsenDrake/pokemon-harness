from __future__ import annotations

import hashlib
import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from harness.eval.replay import run_replay
from harness.examples.gym_agent import (
    MAX_INGAME_SAVE_START_PRESSES,
    GymAgent,
)
from harness.meta import FRLG_MILESTONES, MetaConfig, MetaHarness
from harness.objectives import Objective
from tests.test_eval_replay import (
    EvalFakeEmulator,
    _FakeLLM,
    _write_eval_sym,
)


@pytest.fixture
def agent() -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent()


@pytest.fixture
def emitted(agent: GymAgent) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    with patch.object(
        agent,
        "emit",
        side_effect=lambda kind, payload, **_: events.append((kind, payload)),
    ):
        yield events


def _interventions(
    events: list[tuple[str, dict[str, Any]]], kind: str | None = None
) -> list[dict[str, Any]]:
    return [
        payload
        for event_type, payload in events
        if event_type == "intervention"
        and (kind is None or payload.get("kind") == kind)
    ]


def test_cutscene_autoplay_logs_pr68_scripted_movement_path(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    states = [
        {"pokemon": {"joy_ignore": 0, "status_flags5": 0x80}},
        {"pokemon": {"joy_ignore": 0, "status_flags5": 0}},
    ]
    with patch.object(agent, "state", side_effect=states), patch.object(
        agent, "press"
    ) as press, patch.object(agent, "sequence"):
        assert agent._autoplay_cutscene() == 1

    press.assert_called_once_with("A")
    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "cutscene",
            "class": "operational",
            "rounds": 1,
            "presses": 1,
        }
    ]


def test_continue_autoplay_logs_rounds_and_presses(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    sim = {"restored": False, "started": False, "a_presses": 0}

    def state() -> dict[str, Any]:
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {"menu_state": 0},
            "status": {"game_started": sim["started"]},
        }

    def press(button: str) -> None:
        if button == "START":
            sim["restored"] = True
        elif button == "A":
            sim["a_presses"] += 1
            if sim["a_presses"] == 2:
                sim["started"] = True

    with patch.object(agent, "state", side_effect=state), patch.object(
        agent, "press", side_effect=press
    ), patch.object(agent, "sequence"), patch.object(
        agent, "should_stop", return_value=False
    ), patch.object(
        agent, "_battery_save_configured", return_value=True
    ), patch.object(
        agent, "_battery_save_for_run", return_value=True
    ), patch.object(
        agent, "_gen1_rom_loaded", return_value=True
    ), patch.object(
        agent,
        "_save_restored_to_wram",
        side_effect=lambda _state: sim["restored"],
    ), patch.object(
        agent, "_title_screen_animating", return_value=True
    ):
        assert agent._autoplay_continue_save() == 3

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "continue_save",
            "class": "operational",
            "rounds": 3,
            "presses": 3,
        }
    ]


def test_ingame_save_autoplay_logs_activation_and_press_count(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    snapshot = {"top_menu_x": None, "top_menu_y": None, "max_menu_item": None}
    with patch.object(agent, "state", return_value={}), patch.object(
        agent, "_sram_fingerprint", return_value="fp"
    ), patch.object(
        agent, "_menu_ram_snapshot", return_value=snapshot
    ), patch.object(
        agent, "_wait_for_overworld_control", return_value=True
    ), patch.object(
        agent, "_wait_for_start_menu", return_value=None
    ), patch.object(
        agent, "_back_out_to_overworld", return_value=True
    ), patch.object(
        agent, "should_stop", return_value=False
    ), patch.object(
        agent, "press"
    ), patch.object(
        agent, "sequence"
    ):
        assert agent._run_ingame_save("interval") == "failed"

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "ingame_save",
            "class": "operational",
            "rounds": 1,
            "presses": MAX_INGAME_SAVE_START_PRESSES,
        }
    ]


def test_lab_softlock_checkpoint_jump_logs_progress(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    agent._frozen_xy = (40, 5, 3)
    agent._frozen_turns = 6
    state = {
        "pokemon": {"x": 5, "y": 3},
        "status": {"map_id": 40, "party": [{"level": 5}]},
    }
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "load_state"
    ) as load_state:
        assert agent._recover_lab_softlock() is True

    load_state.assert_called_once_with("post-starter")
    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "lab_softlock_checkpoint",
            "class": "progress",
            "rounds": 1,
            "presses": 0,
            "checkpoint": "post-starter",
        }
    ]


def test_frlg_oak_scene_logs_checkpoint_and_presses(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    states = [
        {"pokemon": {"x": 12, "y": 1}, "status": {"map_id": 768, "party": []}},
        {"pokemon": {"x": 12, "y": 1}, "status": {"map_id": 768, "party": []}},
        {"pokemon": {"x": 6, "y": 4}, "status": {"map_id": 1027, "party": []}},
    ]
    with patch.object(agent, "state", side_effect=states), patch.object(
        agent, "press"
    ), patch.object(agent, "sequence"), patch.object(agent, "load_state"):
        assert agent._advance_frlg_oak_scene() is True

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "frlg_oak_scene",
            "class": "progress",
            "rounds": 2,
            "presses": 2,
            "checkpoint": "post-starter-pokefirered",
        }
    ]


def test_frlg_oak_scene_exhaustion_is_still_logged(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    state = {"pokemon": {"x": 12, "y": 1}, "status": {"map_id": 768, "party": []}}
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "_status", return_value=state["status"]
    ), patch.object(agent, "press"), patch.object(agent, "sequence"):
        assert agent._advance_frlg_oak_scene() is False

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "frlg_oak_scene",
            "class": "progress",
            "rounds": 40,
            "presses": 40,
        }
    ]


def test_frlg_pallet_door_logs_progress(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    state = {"pokemon": {"x": 6, "y": 7}, "status": {"map_id": 768, "party": []}}
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "press"
    ), patch.object(agent, "sequence"):
        assert agent._step_off_frlg_pallet_door() is True

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "frlg_pallet_door",
            "class": "progress",
            "rounds": 1,
            "presses": 1,
        }
    ]


def _prepare_frlg_route_agent(agent: GymAgent) -> None:
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = ["leave-bedroom", "exit-house", "get-starter"]


def test_frlg_lab_departure_logs_goto_scene_and_steps(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    _prepare_frlg_route_agent(agent)
    status = {"map_id": 1027, "party": [{"species": "Squirtle", "level": 5}]}
    steps = 0

    with patch.object(agent, "_status", side_effect=lambda: status), patch.object(
        agent, "_tool_goto"
    ), patch.object(agent, "press") as press, patch.object(agent, "sequence"):
        def fake_single_step(direction: str, _before_map: int) -> bool:
            nonlocal steps
            agent._count_autopilot_press()
            press(direction)
            steps += 1
            if steps == 3:
                status["map_id"] = 768
            return True

        with patch.object(agent, "_single_step", side_effect=fake_single_step):
            assert agent._finish_frlg_lab_departure() is True

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "frlg_lab_departure",
            "class": "progress",
            "rounds": 124,
            "presses": 123,
        }
    ]


def test_frlg_route1_entry_logs_goto_scene_and_steps(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    _prepare_frlg_route_agent(agent)
    status = {"map_id": 768, "party": [{"species": "Squirtle", "level": 6}]}
    steps = 0

    with patch.object(agent, "_status", side_effect=lambda: status), patch.object(
        agent, "_tool_goto"
    ), patch.object(agent, "press") as press, patch.object(agent, "sequence"):
        def fake_single_step(direction: str, _before_map: int) -> bool:
            nonlocal steps
            agent._count_autopilot_press()
            press(direction)
            steps += 1
            if steps == 3:
                status["map_id"] = 787
            return True

        with patch.object(agent, "_single_step", side_effect=fake_single_step):
            assert agent._enter_frlg_route1_from_pallet() is True

    assert _interventions(emitted) == [
        {
            "kind": "autopilot",
            "site": "frlg_route1_entry",
            "class": "progress",
            "rounds": 24,
            "presses": 23,
        }
    ]


def test_single_step_counts_each_real_press(agent: GymAgent) -> None:
    agent._autopilot_presses = 0
    status = {"map_id": 1, "pokemon": {"x": 2, "y": 2}}
    with patch.object(agent, "_snapshot_status", return_value=status), patch.object(
        agent, "_position", return_value=(2, 2)
    ), patch.object(agent, "_status", return_value=status), patch.object(
        agent, "_wait_move_settle"
    ), patch.object(agent, "_record_wall"), patch.object(agent, "press") as press:
        assert agent._single_step("UP", 1) is False

    assert press.call_count == 2
    assert agent._autopilot_presses == 2


def test_rollback_logs_reason_checkpoint_and_progress_class() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    meta = MetaHarness(
        emit=lambda kind, payload: events.append((kind, payload)),
        save_checkpoint=lambda _name: None,
        load_checkpoint=lambda _name: None,
        config=MetaConfig(overworld_model="base", escalation_model="strong"),
    )
    meta.state.last_checkpoint = "ms-01-checkpoint"

    assert meta._rollback("no progress for 70 turns") is True

    assert _interventions(events) == [
        {
            "kind": "rollback",
            "class": "progress",
            "rounds": 1,
            "presses": 0,
            "reason": "no progress for 70 turns",
            "checkpoint": "ms-01-checkpoint",
        }
    ]


def test_model_escalation_logs_once_per_transition() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    meta = MetaHarness(
        emit=lambda kind, payload: events.append((kind, payload)),
        save_checkpoint=lambda _name: None,
        load_checkpoint=lambda _name: None,
        config=MetaConfig(
            overworld_model="base",
            escalation_model="strong",
            escalate_after_turns=1,
        ),
    )

    assert meta.model() == "base"
    meta.state.turns_since_progress = 1
    assert meta.model() == "strong"
    assert meta.model() == "strong"

    assert _interventions(events) == [
        {"kind": "model_escalation", "from": "base", "to": "strong"}
    ]


def test_circuit_breaker_logs_history_wipe(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    agent._history = [{"role": "system"}, {"role": "user"}, {"role": "assistant"}]
    agent._loop_streak = 10
    state = {
        "pokemon": {"x": 2, "y": 2},
        "status": {"map_id": 14, "map_name": "Route 3"},
    }
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "_last_breaker_action", return_value=("press A", None, None)
    ), patch.object(agent, "_breaker_evidence_summary", return_value="evidence"):
        assert agent._circuit_breaker(state["status"]) is True

    assert agent._history == [{"role": "system"}]
    assert _interventions(emitted) == [{"kind": "circuit_breaker_history_wipe"}]


def test_steer_injection_logs_only_sha_and_expiry(
    agent: GymAgent,
    emitted: list[tuple[str, dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_STEER_MAX_TURNS", "5")
    agent._memory_turn = 7

    agent._accept_steer(["private steer text"], "bill")

    events = _interventions(emitted)
    assert events == [
        {
            "kind": "steer_injection",
            "sha": hashlib.sha256(b"private steer text").hexdigest(),
            "expiry": 12,
        }
    ]
    assert "private steer text" not in json.dumps(events)


def _memory_state() -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": 5, "y": 6},
        "status": {
            "game_started": True,
            "player_name": "BLUE",
            "player_id": 42,
            "play_time": "3:10",
            "map_id": 1,
            "map_name": "Viridian City",
            "party": [],
            "badges": [],
            "money": 0,
        },
    }


def test_committed_durable_memory_load_logs_file_sha_and_keys_only(
    agent: GymAgent,
    emitted: list[tuple[str, dict[str, Any]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "player_name": "BLUE",
                "player_id": 42,
                "play_time": "3:10",
                "play_minutes": 190,
                "rom": "pokeblue",
                "notes": "private memory value",
                "walls": {"1": ["5,6,UP"]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    state = _memory_state()
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "save_state", return_value={}
    ):
        agent._prepare_durable_memory()
        agent._maybe_restore_durable_memory(state)

    events = _interventions(emitted, "durable_memory_load")
    assert events == [
        {
            "kind": "durable_memory_load",
            "sha": hashlib.sha256(path.read_bytes()).hexdigest(),
            "keys": sorted(
                [
                    "version",
                    "player_name",
                    "player_id",
                    "play_time",
                    "play_minutes",
                    "rom",
                    "notes",
                    "walls",
                ]
            ),
        }
    ]
    assert "private memory value" not in json.dumps(events)


def test_live_durable_memory_merge_logs_file_sha_and_keys_only(
    agent: GymAgent,
    emitted: list[tuple[str, dict[str, Any]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "memory.json"
    live_path = Path(str(path) + ".live")
    live_path.write_text(
        json.dumps(
            {
                "version": 1,
                "player_name": "BLUE",
                "player_id": 42,
                "play_time": "3:11",
                "play_minutes": 191,
                "rom": "pokeblue",
                "warps": {"1,5,6": {"map_id": 2, "x": 3, "y": 4}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    identity = {
        "player_name": "BLUE",
        "player_id": 42,
        "play_time": "3:10",
        "play_minutes": 190,
        "rom": "pokeblue",
    }

    agent._merge_live_learned_warps({"warps": {}}, identity, "pokeblue.gb")

    events = _interventions(emitted, "durable_memory_load")
    assert events == [
        {
            "kind": "durable_memory_load",
            "sha": hashlib.sha256(live_path.read_bytes()).hexdigest(),
            "keys": sorted(
                [
                    "version",
                    "player_name",
                    "player_id",
                    "play_time",
                    "play_minutes",
                    "rom",
                    "warps",
                ]
            ),
        }
    ]


def test_hint_tier_change_logs_exact_rendered_line(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    objective = Objective("bridge", "Thunder Badge", ())
    guidance = agent._meta.guidance
    guidance.key = objective.key
    guidance.tier = 1
    guidance.objective_turns = 23
    guidance.exploration_turns = 23
    guidance._epoch = agent._route_epoch
    agent._meta.objective = lambda _status, _visited: objective

    with patch.object(agent, "_loop_count_paused", return_value=False), patch.object(
        agent, "_warp_in_progress", return_value=False
    ):
        agent._tick_objective({}, {})

    assert _interventions(emitted, "hint_tier") == [
        {
            "kind": "hint_tier",
            "objective": "bridge",
            "from": 1,
            "to": 2,
            "line": objective.hint_line(2),
        }
    ]
    assert objective.hint_line(2).startswith("HINT: ")


def test_hint_tier_reset_logs_empty_line_when_no_hint_is_rendered(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    objective = Objective("bridge", "Thunder Badge", ())
    guidance = agent._meta.guidance
    guidance.key = "previous"
    guidance.tier = 2
    guidance._epoch = agent._route_epoch
    agent._meta.objective = lambda _status, _visited: objective

    with patch.object(agent, "_loop_count_paused", return_value=False), patch.object(
        agent, "_warp_in_progress", return_value=False
    ):
        agent._tick_objective({}, {})

    assert _interventions(emitted, "hint_tier") == [
        {
            "kind": "hint_tier",
            "objective": "bridge",
            "from": 2,
            "to": 0,
            "line": "",
        }
    ]


def test_strategy_render_logs_final_line_without_changing_observation(
    agent: GymAgent, emitted: list[tuple[str, dict[str, Any]]]
) -> None:
    rendered = (
        "CURRENT OBJECTIVE: Bill\n"
        "Focus on the current objective and resume it after interruptions."
    )
    objective = SimpleNamespace(key="bill", render=lambda _tier: rendered)
    agent._meta.objective = lambda _status, _visited: objective
    agent._meta.guidance.key = "bill"
    status = {
        "map_id": 88,
        "map_name": "Bills House",
        "party": [],
        "badges": [],
        "money": 0,
        "game_started": True,
    }
    state = {"pokemon": {"x": 4, "y": 5}, "status": status}

    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(status)

    assert text.endswith(rendered)
    assert _interventions(emitted, "strategy_line") == [
        {
            "kind": "strategy_line",
            "objective": "bill",
            "tier": 0,
            "line": "Focus on the current objective and resume it after interruptions.",
        }
    ]


def test_audited_site_catalog_matches_actual_emission_calls() -> None:
    gym_source = inspect.getsource(GymAgent)
    sites = set(
        re.findall(r"self\._emit_autopilot\(\s*[\"']([^\"']+)", gym_source)
    )
    assert sites == {
        "cutscene",
        "continue_save",
        "ingame_save",
        "lab_softlock_checkpoint",
        "frlg_oak_scene",
        "frlg_pallet_door",
        "frlg_lab_departure",
        "frlg_route1_entry",
    }

    source = gym_source + inspect.getsource(MetaHarness)
    kinds = set(re.findall(r"[\"']kind[\"']:\s*[\"']([^\"']+)", source))
    assert kinds == {
        "autopilot",
        "rollback",
        "circuit_breaker_history_wipe",
        "model_escalation",
        "steer_injection",
        "durable_memory_load",
        "hint_tier",
        "strategy_line",
    }


def _run_existing_replay_fixture(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    out_dir: Path,
) -> dict[str, Any]:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    sym = tmp_path / "pokered.sym"
    _write_eval_sym(sym, fake_sym)
    state_path = tmp_path / "bill.state"
    seed_emu = EvalFakeEmulator(rom)
    seed_emu.map_id = 88
    seed_emu.x = 4
    seed_emu.y = 5
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)
    memory = tmp_path / "seed.memory.json"
    memory.write_text(
        json.dumps(
            {"version": 1, "notes": "interact with Bill below", "rom": "pokered"}
        ),
        encoding="utf-8",
    )
    return run_replay(
        state_path=state_path,
        rom_path=rom,
        out_dir=out_dir,
        turns=2,
        model="openai/gpt-5-nano",
        memory_path=memory,
        emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
        llm=_FakeLLM(),
        sym_path=sym,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _normalized(value: Any, out_dir: Path) -> Any:
    if isinstance(value, list):
        return [_normalized(item, out_dir) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalized(item, out_dir)
            for key, item in value.items()
            if key not in {"timestamp", "elapsed_ms", "latency_ms", "wall_time_s"}
        }
    if isinstance(value, str):
        return value.replace(str(out_dir), "<OUT>")
    return value


def test_existing_rom_free_replay_log_and_before_after_equivalence(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    before_dir = tmp_path / "before"
    after_dir = tmp_path / "after"
    original_emit = GymAgent.emit

    def without_interventions(
        self: GymAgent, event_type: str, payload: dict[str, Any], **kwargs: Any
    ) -> None:
        if event_type != "intervention":
            original_emit(self, event_type, payload, **kwargs)

    with patch.object(GymAgent, "emit", new=without_interventions):
        before_metrics = _run_existing_replay_fixture(
            tmp_path, fake_rom, fake_sym, before_dir
        )
    after_metrics = _run_existing_replay_fixture(tmp_path, fake_rom, fake_sym, after_dir)

    before_events = _normalized(_read_jsonl(before_dir / "harness.jsonl"), before_dir)
    after_all_events = _read_jsonl(after_dir / "harness.jsonl")
    after_events = _normalized(
        [event for event in after_all_events if event.get("type") != "intervention"],
        after_dir,
    )
    assert after_events == before_events
    assert _normalized(
        _read_jsonl(after_dir / "env.jsonl"), after_dir
    ) == _normalized(_read_jsonl(before_dir / "env.jsonl"), before_dir)
    assert _normalized(
        json.loads((after_dir / "turns.json").read_text(encoding="utf-8")), after_dir
    ) == _normalized(
        json.loads((before_dir / "turns.json").read_text(encoding="utf-8")), before_dir
    )
    assert _normalized(after_metrics, after_dir) == _normalized(
        before_metrics, before_dir
    )

    interventions = [
        event["payload"]
        for event in after_all_events
        if event.get("type") == "intervention"
    ]
    kinds = [payload["kind"] for payload in interventions]
    assert kinds.count("durable_memory_load") == 2
    assert kinds.count("strategy_line") == 2
    assert set(kinds) == {"durable_memory_load", "strategy_line"}
    log_path = tmp_path / "intervention-log.json"
    log_path.write_text(json.dumps(interventions, indent=2), encoding="utf-8")
    assert json.loads(log_path.read_text(encoding="utf-8")) == interventions
