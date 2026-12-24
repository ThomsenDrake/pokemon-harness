from __future__ import annotations

from harness.meta import BADGE_ORDER, FRLG_MILESTONES, MILESTONES, MetaConfig, MetaHarness


def test_frlg_milestones_mirror_gen1_keys_and_labels() -> None:
    # Same keys + labels across generations so the UI journey tracker (keyed by milestone
    # key) works for both Red/Blue and Fire Red; only the checks/prompts differ.
    assert [m.key for m in FRLG_MILESTONES] == [m.key for m in MILESTONES]
    assert [m.label for m in FRLG_MILESTONES] == [m.label for m in MILESTONES]


def test_frlg_checks_use_frlg_map_ids() -> None:
    by_key = {m.key: m for m in FRLG_MILESTONES}
    # House 1F = 1024, Pallet Town = 768 (FRLG ids), not the Gen-1 37 / 0.
    assert by_key["leave-bedroom"].check({"map_id": 1024}, set()) is True
    assert by_key["leave-bedroom"].check({"map_id": 37}, set()) is False
    assert by_key["exit-house"].check({"map_id": 768}, set()) is True


def make_meta(**config_kwargs):
    events: list[tuple[str, dict]] = []
    saved: list[str] = []
    loaded: list[str] = []
    meta = MetaHarness(
        emit=lambda t, p: events.append((t, p)),
        save_checkpoint=saved.append,
        load_checkpoint=loaded.append,
        config=MetaConfig(**config_kwargs),
    )
    return meta, events, saved, loaded


def overworld(map_id: int, party=None, badges=None) -> dict:
    return {"map_id": map_id, "party": party or [], "badges": badges or []}


def healthy(level=7, hp=20):
    return [{"slot": 1, "level": level, "hp": hp, "max_hp": 24}]


def test_milestones_fire_in_order_and_checkpoint() -> None:
    meta, events, saved, _ = make_meta()
    meta.observe(overworld(37), 0.01)
    meta.observe(overworld(0), 0.02)
    assert meta.state.reached == ["leave-bedroom", "exit-house"]
    assert saved == ["ms-00-leave-bedroom", "ms-01-exit-house"]
    assert [e[0] for e in events] == ["milestone", "milestone"]
    # Later milestones do not fire early: Pewter City requires the journey order.
    meta.observe(overworld(2), 0.03)
    assert "pewter-city" not in meta.state.reached


def test_goal_follows_current_milestone() -> None:
    meta, _, _, _ = make_meta()
    assert "bedroom" in meta.goal().lower()
    meta.observe(overworld(37), 0.0)
    assert "outside" in meta.goal().lower() or "house" in meta.goal().lower()


def test_blackout_triggers_rollback_to_last_checkpoint() -> None:
    meta, events, saved, loaded = make_meta()
    meta.observe(overworld(37, party=healthy()), 0.0)
    # Party wipes, then revives (the game respawned us).
    meta.observe(overworld(12, party=[{"slot": 1, "level": 7, "hp": 0, "max_hp": 24}]), 0.0)
    verdict = meta.observe(overworld(0, party=healthy()), 0.0)
    assert verdict["rolled_back"] is True
    assert loaded == ["ms-00-leave-bedroom"]
    assert any(e[0] == "rollback" for e in events)


def test_fainting_in_battle_is_not_a_blackout() -> None:
    meta, events, _, loaded = make_meta()
    meta.observe(overworld(37, party=healthy()), 0.0)
    # Lead faints DURING a battle — must not be treated as a wipe/rollback.
    fainted = [{"slot": 1, "level": 5, "hp": 0, "max_hp": 20}]
    verdict = meta.observe({"map_id": 40, "party": fainted, "badges": [], "battle": {"kind": "trainer"}}, 0.0)
    assert verdict["rolled_back"] is False
    assert meta.state.wipe_pending is False
    assert loaded == []


def test_rollback_is_bounded_per_milestone() -> None:
    meta, events, _, loaded = make_meta(rollback_after_turns=2, max_rollbacks_per_milestone=1)
    meta.observe(overworld(37), 0.0)
    for _ in range(2):
        meta.observe(overworld(37), 0.0)
    assert loaded == ["ms-00-leave-bedroom"]  # first rollback
    for _ in range(2):
        meta.observe(overworld(37), 0.0)
    assert loaded == ["ms-00-leave-bedroom"]  # no second rollback
    assert any(e[0] == "warning" and "limit" in e[1]["message"] for e in events)


def test_model_escalates_when_stuck() -> None:
    meta, _, _, _ = make_meta(escalate_after_turns=3, rollback_after_turns=100)
    base = meta.model()
    for _ in range(3):
        meta.observe(overworld(38), 0.0)
    assert meta.model() == meta.config.escalation_model != base


def test_model_escalation_stays_on_mistral_start_model(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    monkeypatch.delenv("POKEMON_ESCALATION_MODEL", raising=False)
    mistral_model = "custom-mistral-model"
    monkeypatch.setenv("POKEMON_AGENT_MODEL", mistral_model)
    meta, _, _, _ = make_meta(escalate_after_turns=3, rollback_after_turns=100)
    for _ in range(3):
        meta.observe(overworld(38), 0.0)
    assert meta.model() == mistral_model


def test_budget_verdict() -> None:
    meta, _, _, _ = make_meta(budget_usd=0.5)
    verdict = meta.observe(overworld(38), 0.6)
    assert verdict["over_budget"] is True


def test_serialize_restore_round_trip() -> None:
    meta, _, _, _ = make_meta()
    meta.observe(overworld(37), 0.01)
    blob = meta.serialize()
    meta2, _, _, _ = make_meta()
    meta2.restore(blob)
    assert meta2.state.reached == ["leave-bedroom"]
    restored = meta2.current_milestone()
    assert restored is not None and restored.key == "exit-house"


def test_journey_shape() -> None:
    meta, _, _, _ = make_meta()
    journey = meta.journey()
    assert len(journey) == len(MILESTONES)
    assert journey[0]["key"] == "leave-bedroom"
    assert [m["key"] for m in journey[-9:]] == [
        "cascade-badge",
        "thunder-badge",
        "rainbow-badge",
        "soul-badge",
        "marsh-badge",
        "volcano-badge",
        "earth-badge",
        "elite-four",
        "champion",
    ]
    assert journey[-1]["key"] == "champion"


def test_current_milestone_follows_badge_flags_not_reached_counter() -> None:
    meta, _, _, _ = make_meta()
    # Resume from a save: reached is empty, but RAM already has badges.
    bedroom = meta.current_milestone({"badges": []})
    cascade = meta.current_milestone({"badges": ["Boulder"]})
    thunder = meta.current_milestone({"badges": ["Boulder", "Cascade"]})
    earth = meta.current_milestone({"badges": list(BADGE_ORDER[:-1])})
    elite_four = meta.current_milestone({"badges": list(BADGE_ORDER)})
    champion = meta.current_milestone({"badges": list(BADGE_ORDER), "map_id": 120})
    assert bedroom is not None and bedroom.key == "leave-bedroom"
    assert cascade is not None and cascade.key == "cascade-badge"
    assert thunder is not None and thunder.key == "thunder-badge"
    assert earth is not None and earth.key == "earth-badge"
    assert elite_four is not None and elite_four.key == "elite-four"
    assert champion is not None and champion.key == "champion"
    assert meta.current_milestone({"badges": list(BADGE_ORDER), "champion": True}) is None


def test_goal_after_boulder_is_cascade_with_elite_four_end_goal() -> None:
    meta, _, _, _ = make_meta()
    status = {"map_id": 54, "badges": ["Boulder"], "party": healthy(level=12)}
    meta.observe(status, 0.1)
    current = meta.current_milestone()
    assert current is not None and current.key == "cascade-badge"
    goal = meta.goal()
    assert "Cascade Badge" in goal
    assert "Cerulean" in goal
    assert "Mt. Moon" in goal
    assert "Route 3" in goal
    assert "End goal: beat the Elite Four." in goal
    # Prompt shows only the current milestone, not the whole journey list.
    assert "Thunder Badge" not in goal
    assert "Leave the bedroom" not in goal


def test_resume_with_boulder_catches_up_reached_from_badge_flags() -> None:
    meta, events, saved, _ = make_meta()
    meta.observe({"map_id": 3, "badges": ["Boulder"], "party": healthy(level=14)}, 0.2)
    assert "boulder-badge" in meta.state.reached
    assert "leave-bedroom" in meta.state.reached
    current = meta.current_milestone()
    assert current is not None and current.key == "cascade-badge"
    assert any(e[0] == "milestone" and e[1]["key"] == "boulder-badge" for e in events)
    assert saved == ["resume-11-boulder-badge"]
    assert all(not name.startswith("ms-00-") for name in saved)


def test_route1_starter_without_badges_selects_viridian_not_bedroom() -> None:
    meta, _, saved, _ = make_meta()
    # Continue on Route 1 after the starter: reached is empty, badges are empty.
    status = {"map_id": 12, "badges": [], "party": healthy(level=6), "game_started": True}
    current = meta.current_milestone(status)
    assert current is not None and current.key == "viridian-city"
    goal = meta.goal(status)
    assert "Viridian" in goal
    assert "bedroom" not in goal.lower()
    assert "Leave the bedroom" not in goal
    meta.observe(status, 0.1)
    assert "route-1" in meta.state.reached
    assert "leave-bedroom" in meta.state.reached
    after = meta.current_milestone()
    assert after is not None and after.key == "viridian-city"
    assert saved == ["resume-03-route-1"]
    assert all(not name.startswith("ms-00-") for name in saved)


def test_pewter_starter_without_badges_heads_toward_brock() -> None:
    meta, _, _, _ = make_meta()
    underleveled = meta.current_milestone(
        {"map_id": 2, "badges": [], "party": healthy(level=8), "game_started": True}
    )
    trained = meta.current_milestone(
        {"map_id": 2, "badges": [], "party": healthy(level=10), "game_started": True}
    )
    gym = meta.current_milestone(
        {"map_id": 54, "badges": [], "party": healthy(level=12), "game_started": True}
    )
    assert underleveled is not None and underleveled.key == "ready-for-gym"
    assert trained is not None and trained.key == "pewter-gym"
    assert gym is not None and gym.key == "boulder-badge"


def test_frlg_route1_starter_selects_viridian() -> None:
    meta, _, _, _ = make_meta()
    meta.milestones = FRLG_MILESTONES
    current = meta.current_milestone(
        {"map_id": 787, "badges": [], "party": healthy(level=6), "game_started": True}
    )
    assert current is not None and current.key == "viridian-city"


def test_title_screen_map_does_not_skip_the_bedroom() -> None:
    meta, _, _, _ = make_meta()
    current = meta.current_milestone(
        {"map_id": 0, "badges": [], "party": [], "game_started": False}
    )
    assert current is not None and current.key == "leave-bedroom"


def test_normal_house_arrival_still_writes_milestone_checkpoint() -> None:
    meta, _, saved, _ = make_meta()
    meta.observe(overworld(37), 0.0)
    assert meta.state.reached == ["leave-bedroom"]
    assert saved == ["ms-00-leave-bedroom"]


def test_badge_goals_do_not_stuck_rollback() -> None:
    meta, _, _, loaded = make_meta(rollback_after_turns=2, max_rollbacks_per_milestone=1)
    meta.observe({"map_id": 3, "badges": ["Boulder"], "party": healthy()}, 0.0)
    for _ in range(4):
        meta.observe({"map_id": 3, "badges": ["Boulder"], "party": healthy()}, 0.0)
    assert loaded == []
    current = meta.current_milestone()
    assert current is not None and current.key == "cascade-badge"
