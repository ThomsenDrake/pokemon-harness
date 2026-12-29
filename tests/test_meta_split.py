from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.config import HarnessConfig
from harness.eval.replay import ReplayRecorder
from harness.runtime.loop import PokemonRunner
from harness.examples.gym_agent import GymAgent
from harness.meta import (
    DEFAULT_EVAL_GOAL,
    FRLG_MILESTONES,
    MILESTONES,
    MetaConfig,
    MetaHarness,
    MilestoneTracker,
    RollbackSupervisor,
)
from harness.objectives import EVENT_GOT_SS_TICKET


def _overworld(
    map_id: int,
    *,
    party: list[dict[str, Any]] | None = None,
    badges: list[str] | None = None,
    champion: bool = False,
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "map_id": map_id,
        "party": party or [],
        "badges": badges or [],
        "game_started": True,
    }
    if champion:
        status["champion"] = True
    return status


def _healthy(level: int = 7, hp: int = 20) -> list[dict[str, Any]]:
    return [{"slot": 1, "nickname": "SQUIRTLE", "species": "Squirtle", "level": level, "hp": hp, "max_hp": 24, "moves": []}]


def _fainted(level: int = 7) -> list[dict[str, Any]]:
    return [{"slot": 1, "nickname": "SQUIRTLE", "species": "Squirtle", "level": level, "hp": 0, "max_hp": 24, "moves": []}]


def _make_harness(config: HarnessConfig | MetaConfig):
    events: list[tuple[str, dict[str, Any]]] = []
    saved: list[str] = []
    loaded: list[str] = []
    meta = MetaHarness(
        emit=lambda kind, payload: events.append((kind, payload)),
        save_checkpoint=saved.append,
        load_checkpoint=loaded.append,
        config=config,
    )
    return meta, events, saved, loaded


def test_milestone_tracker_is_read_only_and_emits_telemetry() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    tracker = MilestoneTracker(emit=lambda kind, payload: events.append((kind, payload)))

    assert not hasattr(tracker, "rollback")
    assert not hasattr(tracker, "model")
    assert not hasattr(tracker, "_save")
    assert not hasattr(tracker, "_load")

    obs1 = tracker.observe(_overworld(37), 0.05)
    assert obs1.progressed is True
    assert [m.key for _, m in obs1.newly_reached] == ["leave-bedroom"]
    assert obs1.stop_after_badge_reached is False
    assert obs1.current_milestone is not None and obs1.current_milestone.key == "exit-house"
    assert tracker.state.reached == ["leave-bedroom"]
    assert tracker.state.turns == 1
    assert tracker.state.turns_since_progress == 0
    assert tracker.state.last_checkpoint is None
    assert events == [
        (
            "milestone",
            {
                "key": "leave-bedroom",
                "label": "Leave the bedroom",
                "index": 0,
                "total": len(MILESTONES),
                "turn": 1,
                "run_cost_usd": 0.05,
                "checkpoint": None,
            },
        )
    ]

    obs2 = tracker.observe(_overworld(37), 0.06)
    assert obs2.progressed is False
    assert tracker.state.turns == 2
    assert tracker.state.turns_since_progress == 1


def test_milestone_tracker_frlg_and_stop_after_badge_and_blackout() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    tracker = MilestoneTracker(
        emit=lambda kind, payload: events.append((kind, payload)),
        milestones=FRLG_MILESTONES,
        stop_after_badge=1,
    )

    assert tracker.should_stop_after_badge({}) is False
    assert tracker.should_stop_after_badge(_overworld(1024)) is False

    obs_step = tracker.observe(_overworld(1024, party=_healthy()), 0.01)
    assert [m.key for _, m in obs_step.newly_reached] == ["leave-bedroom"]
    assert obs_step.stop_after_badge_reached is False

    obs_wipe = tracker.observe(_overworld(787, party=_fainted()), 0.02)
    assert obs_wipe.blackout_started is True
    assert obs_wipe.wipe_pending is True
    assert obs_wipe.blackout_respawned is False
    assert any(kind == "warning" and "blackout" in payload["message"] for kind, payload in events)

    obs_respawn = tracker.observe(_overworld(768, party=_healthy()), 0.03)
    assert obs_respawn.blackout_respawned is True
    assert obs_respawn.wipe_pending is False
    assert "exit-house" not in tracker.state.reached

    obs_badge = tracker.observe(_overworld(1538, party=_healthy(level=12), badges=["Boulder"]), 0.04)
    assert obs_badge.stop_after_badge_reached is True
    assert tracker.should_stop_after_badge() is True
    assert tracker.should_stop_after_badge(_overworld(1538, badges=["Boulder"]), stop_after_badge=2) is False
    assert tracker.should_stop_after_badge(_overworld(1538, champion=True), stop_after_badge=8) is True


def test_rollback_supervisor_respects_eval_config_flags() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    saved: list[str] = []
    loaded: list[str] = []
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano", budget_usd=2.0)
    supervisor = RollbackSupervisor(
        emit=lambda kind, payload: events.append((kind, payload)),
        save_checkpoint=saved.append,
        load_checkpoint=loaded.append,
        config=cfg,
    )

    assert supervisor.on_milestone_reached(0, MILESTONES[0]) is None
    assert supervisor.on_resume_milestones(0, MILESTONES[0]) is None
    assert saved == []
    assert supervisor.state.last_checkpoint is None

    supervisor.state.last_checkpoint = "manual-ckpt"
    supervisor.state.turns_since_progress = 500
    assert supervisor.on_blackout() is False
    assert supervisor.maybe_recover(MILESTONES[1]) is False
    assert supervisor.rollback("forced") is False
    assert loaded == []
    assert events == []
    assert supervisor.model() == "openai/gpt-5-nano"
    assert supervisor.over_budget(1.99) is False
    assert supervisor.over_budget(2.0) is True


def test_meta_harness_exposes_milestones_and_supervisor_and_accepts_frlg_assignment() -> None:
    meta, _, _, _ = _make_harness(HarnessConfig.stream_preset())
    assert isinstance(meta.milestones, MilestoneTracker)
    assert isinstance(meta.supervisor, RollbackSupervisor)
    assert meta.milestones.state is meta.state
    assert meta.supervisor.state is meta.state
    assert len(meta.milestones) == len(MILESTONES)

    meta.milestones = FRLG_MILESTONES
    assert isinstance(meta.milestones, MilestoneTracker)
    assert meta.milestones.definitions is FRLG_MILESTONES
    assert len(meta.milestones) == len(FRLG_MILESTONES)


def test_eval_preset_guarantees_zero_rollbacks_zero_escalation_zero_guidance() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano", budget_usd=5.0)
    meta, events, saved, loaded = _make_harness(cfg)

    verdict_progress = meta.observe(_overworld(37, party=_healthy()), 0.01)
    assert verdict_progress == {"rolled_back": False, "over_budget": False}
    assert meta.state.reached == ["leave-bedroom"]
    assert saved == []
    assert loaded == []
    assert events == [
        (
            "milestone",
            {
                "key": "leave-bedroom",
                "label": "Leave the bedroom",
                "index": 0,
                "total": len(MILESTONES),
                "turn": 1,
                "run_cost_usd": 0.01,
                "checkpoint": None,
            },
        )
    ]

    meta.state.last_checkpoint = "should-never-load"
    meta.observe(_overworld(12, party=_fainted()), 0.02)
    blackout_verdict = meta.observe(_overworld(0, party=_healthy()), 0.03)
    assert blackout_verdict["rolled_back"] is False
    assert loaded == []
    assert saved == []
    assert not any(kind == "rollback" for kind, _ in events)

    for turn in range(120):
        stagnant_verdict = meta.observe(_overworld(37), 0.04 + turn * 0.001)
        assert stagnant_verdict["rolled_back"] is False
        assert meta.model() == "openai/gpt-5-nano"

    assert loaded == []
    assert saved == []
    assert not any(kind == "rollback" for kind, _ in events)
    assert meta.state.turns_since_progress >= 120

    status = _overworld(37)
    assert meta.objective(status, set()) is None
    assert meta.goal(status) == DEFAULT_EVAL_GOAL
    assert meta.render_guidance(status, set()) == f"GOAL: {DEFAULT_EVAL_GOAL}"


def test_eval_preset_gym_agent_emits_no_walkthrough_hints_or_resume_checkpoints() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano", stop_after_badge=1)
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent(config=cfg)

    status = _overworld(0, party=_healthy())
    state = {"status": status, "pokemon": {"x": 5, "y": 5}}
    emitted: list[tuple[str, dict[str, Any]]] = []
    with patch.object(agent, "state", return_value=state), patch.object(
        agent, "emit", side_effect=lambda kind, payload, **_: emitted.append((kind, payload))
    ), patch.object(agent, "save_state") as save_state:
        agent._tick_objective(status, state["pokemon"])
        obs_text = agent._observation_text(status)
        agent._ensure_resume_checkpoint()

    save_state.assert_not_called()
    assert not any(kind in {"objective", "objective_error"} for kind, _ in emitted)
    assert agent._meta.guidance.objective_turns == 0
    assert f"GOAL: {DEFAULT_EVAL_GOAL}" in obs_text
    assert "CURRENT OBJECTIVE:" not in obs_text
    assert "CHAPTER:" not in obs_text
    assert "HINT:" not in obs_text
    assert "HM ROUTE:" not in obs_text
    assert "End goal:" not in obs_text

    assert agent._meta.should_stop_after_badge(_overworld(54, badges=[])) is False
    assert agent._meta.should_stop_after_badge(_overworld(54, badges=["Boulder"])) is True

    lifecycle_events: list[dict[str, Any]] = []
    badge_status = _overworld(54, party=_healthy(level=12), badges=["Boulder"])
    with patch.object(agent, "should_stop", return_value=False), patch.object(
        agent, "_status", return_value=badge_status
    ), patch.object(agent, "_maybe_restore_durable_memory"), patch.object(
        agent, "_maybe_commit_boot_snapshot"
    ), patch.object(agent, "_flush_ingame_save_before_exit"), patch.object(
        agent,
        "emit",
        side_effect=lambda kind, payload, **_: lifecycle_events.append(payload)
        if kind == "lifecycle"
        else None,
    ):
        agent._run_loop()
    assert lifecycle_events == [{"status": "all_milestones_complete"}]


def test_eval_preset_resume_catchup_emits_milestones_without_saving_checkpoint() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    meta, events, saved, loaded = _make_harness(cfg)
    verdict = meta.observe(_overworld(3, party=_healthy(level=14), badges=["Boulder"]), 0.1)
    assert verdict == {"rolled_back": False, "over_budget": False}
    assert "boulder-badge" in meta.state.reached
    assert saved == []
    assert loaded == []
    milestone_events = [payload for kind, payload in events if kind == "milestone"]
    assert any(payload["key"] == "boulder-badge" and payload["checkpoint"] is None for payload in milestone_events)


def test_chapter_guidance_mode_emits_coarse_chapter_only() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano", guidance_mode="chapter")
    meta, _, _, _ = _make_harness(cfg)

    pre_boulder = _overworld(12, party=_healthy())
    assert meta.objective(pre_boulder, set()) is None
    assert meta.goal(pre_boulder) == "Chapter: Boulder Badge. End goal: beat the Elite Four."
    rendered = meta.render_guidance(pre_boulder, set())
    assert rendered == "CAMPAIGN: Beat the Champion\nCHAPTER: Boulder Badge"
    assert "CURRENT OBJECTIVE:" not in rendered
    assert "HINT:" not in rendered
    assert "goto(" not in rendered

    post_boulder = _overworld(3, party=_healthy(level=15), badges=["Boulder"])
    assert meta.render_guidance(post_boulder, set()) == "CAMPAIGN: Beat the Champion\nCHAPTER: Cascade Badge"


def test_stream_preset_preserves_checkpoints_rollback_escalation_and_walkthrough_guidance() -> None:
    cfg = HarnessConfig.stream_preset(
        provider="openrouter",
        model="openai/gpt-5-nano",
        escalation_model="openai/gpt-5-mini",
    )
    meta, events, saved, loaded = _make_harness(cfg)
    assert meta.config.auto_rollback is True
    assert meta.config.guidance_mode == "walkthrough"
    assert meta.config.escalation_model == "openai/gpt-5-mini"

    meta.observe(_overworld(37, party=_healthy()), 0.01)
    assert saved == ["ms-00-leave-bedroom"]
    assert events[-1][0] == "milestone"
    assert events[-1][1]["checkpoint"] == "ms-00-leave-bedroom"

    meta.observe(_overworld(12, party=_fainted()), 0.02)
    blackout = meta.observe(_overworld(0, party=_healthy()), 0.03)
    assert blackout["rolled_back"] is True
    assert loaded == ["ms-00-leave-bedroom"]
    assert any(kind == "rollback" for kind, _ in events)

    assert meta.model() == "openai/gpt-5-nano"
    for _ in range(meta.config.escalate_after_turns):
        meta.observe(_overworld(37), 0.04)
    assert meta.model() == "openai/gpt-5-mini"

    remaining = meta.config.rollback_after_turns - meta.state.turns_since_progress
    verdict: dict[str, Any] = {"rolled_back": False, "over_budget": False}
    for _ in range(remaining):
        verdict = meta.observe(_overworld(37), 0.05)
    assert verdict["rolled_back"] is True
    assert loaded == ["ms-00-leave-bedroom", "ms-00-leave-bedroom"]

    status = _overworld(37)
    objective = meta.objective(status, set())
    assert objective is not None and objective.key == "exit-house"
    assert "Step outside" in meta.goal(status)
    rendered = meta.render_guidance(status, set())
    assert "CURRENT OBJECTIVE: Step outside" in rendered
    assert "CHAPTER: Boulder Badge" in rendered


def _event_bits_hex(*flags: int) -> str:
    if not flags:
        return ""
    value = 0
    for flag in flags:
        value |= 1 << flag
    byte_len = (max(flags) >> 3) + 1
    return value.to_bytes(byte_len, "little").hex()


def test_eval_preset_replay_until_objective_matches_start_and_in_run_without_guidance() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    recorder = ReplayRecorder(until_objective="bill")
    with patch("harness.runtime.loop.LLMClient"), patch(
        "harness.runtime.loop.provider_from_env"
    ):
        runner = PokemonRunner(
            config=cfg,
            on_emit=recorder.on_emit,
            on_turn_start=recorder.on_turn_start,
            on_turn_end=recorder.on_turn_end,
        )
    recorder.attach(runner)

    bill_status = {
        **_overworld(36, party=_healthy(level=18), badges=["Boulder", "Cascade"]),
        "event_bits": _event_bits_hex(),
    }
    house_status = {
        **_overworld(3, party=_healthy(level=18), badges=["Boulder", "Cascade"]),
        "event_bits": _event_bits_hex(EVENT_GOT_SS_TICKET),
    }
    live: dict[str, Any] = {"status": bill_status, "pokemon": {"x": 10, "y": 5}}

    with patch.object(runner, "state", side_effect=lambda: live), patch.object(runner, "emit"):
        start_match = recorder.snapshot(runner)
        assert start_match["objective"] == "bill"
        assert recorder.target_reached(start_match) is True
        obs_text = runner._observation_text(bill_status)

    assert f"GOAL: {DEFAULT_EVAL_GOAL}" in obs_text
    assert "CURRENT OBJECTIVE:" not in obs_text
    assert "CHAPTER:" not in obs_text
    assert "HINT:" not in obs_text
    assert "Sea Cottage" not in obs_text
    assert runner._meta.guidance.objective_turns == 0

    recorder.until_objective = "house"
    recorder.target_hit = False

    def _advance_turn(_self: Any) -> bool:
        live["status"] = house_status
        return True

    with patch.object(runner, "state", side_effect=lambda: live), patch.object(
        PokemonRunner, "_play_one_turn_body", _advance_turn
    ):
        before = recorder.snapshot(runner)
        assert before["objective"] == "bill"
        assert recorder.target_reached(before) is False
        assert runner._play_one_turn() is True

    assert recorder.target_hit is True
    assert runner.should_stop() is True
    assert recorder.turns[-1]["after_objective"] == "house"


def test_eval_preset_preserves_seeded_substep_notes_without_leaking_objective_keys() -> None:
    cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent(config=cfg)

    agent._memory_turn = 12
    agent._notes_objective_key = "bill"
    agent._note_records = [
        {
            "text": "check cottage computer",
            "turn": 10,
            "objective": "bill",
            "archived": False,
            "source": "agent",
        }
    ]
    agent._commit_note_records()

    bill_status = {
        **_overworld(36, party=_healthy(level=18), badges=["Boulder", "Cascade"]),
        "event_bits": _event_bits_hex(),
    }
    state = {"status": bill_status, "pokemon": {"x": 10, "y": 5}}
    with patch.object(agent, "state", return_value=state), patch.object(agent, "emit"):
        agent._tick_objective(bill_status, state["pokemon"])
        key = agent._current_objective_key(bill_status)
        agent._sync_memory_lifecycle(key, bill_status)
        obs_text = agent._observation_text(bill_status)

    assert key == "bill"
    assert agent._notes_objective_key == "bill"
    assert agent._archived_note_count() == 0
    assert [item["text"] for item in agent._active_note_records()] == ["check cottage computer"]
    assert "(turn 10, 2 turns ago) check cottage computer" in obs_text
    assert "obj bill" not in obs_text
    assert f"GOAL: {DEFAULT_EVAL_GOAL}" in obs_text
    assert "CURRENT OBJECTIVE:" not in obs_text
    assert "CHAPTER:" not in obs_text
    assert "HINT:" not in obs_text

    house_status = {
        **_overworld(3, party=_healthy(level=18), badges=["Boulder", "Cascade"]),
        "event_bits": _event_bits_hex(EVENT_GOT_SS_TICKET),
    }
    house_state = {"status": house_status, "pokemon": {"x": 20, "y": 15}}
    with patch.object(agent, "state", return_value=house_state), patch.object(agent, "emit"):
        next_key = agent._current_objective_key(house_status)
        agent._sync_memory_lifecycle(next_key, house_status)

    assert next_key == "house"
    assert agent._archived_note_count() == 1
    assert agent._active_note_records() == []


def test_same_turn_multi_milestone_checkpoints_serialize_incrementally() -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    snapshots: list[tuple[str, list[str]]] = []
    meta_ref: list[MetaHarness] = []

    def _capture_save(name: str) -> None:
        snapshots.append((name, list(meta_ref[0].serialize()["reached"])))

    meta = MetaHarness(
        emit=lambda kind, payload: events.append((kind, payload)),
        save_checkpoint=_capture_save,
        load_checkpoint=lambda _name: None,
        config=HarnessConfig.stream_preset(),
    )
    meta_ref.append(meta)
    meta.restore(
        {
            "reached": [
                "leave-bedroom",
                "exit-house",
                "get-starter",
                "route-1",
                "viridian-city",
                "deliver-parcel",
                "route-2",
                "viridian-forest",
            ],
            "turns": 20,
        }
    )

    meta.observe(_overworld(2, party=_healthy(level=12)), 0.25)

    assert [name for name, _ in snapshots] == ["ms-08-pewter-city", "ms-09-ready-for-gym"]
    pewter_reached = snapshots[0][1]
    ready_reached = snapshots[1][1]
    assert "pewter-city" in pewter_reached
    assert "ready-for-gym" not in pewter_reached
    assert "pewter-city" in ready_reached
    assert "ready-for-gym" in ready_reached

