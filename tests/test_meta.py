from __future__ import annotations

from env.gamestate import read_game_status
from env.symbols import SymbolMap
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


# pokeblue.sym addresses for the recorded Viridian-mart / Oak-delivery WRAM fixtures.
_STORY_RAM_LABELS = {
    "wPlayerName": 0xD158,
    "wPlayerID": 0xD359,
    "wCurMap": 0xD35E,
    "wStatusFlags6": 0xD732,
    "wUpdateSpritesEnabled": 0xCFCB,
    "wObtainedBadges": 0xD356,
    "wPartyCount": 0xD163,
    "wPartyMon1": 0xD16B,
    "wIsInBattle": 0xD057,
    "wEventFlags": 0xD747,
    "wNumBagItems": 0xD31D,
    "wBagItems": 0xD31E,
    "wStatusFlags4": 0xD72E,
}


def _set_event(memory: dict[int, int], event_id: int) -> None:
    address = 0xD747 + (event_id >> 3)
    memory[address] = memory.get(address, 0) | (1 << (event_id & 7))


def _status_from_parcel_ram(*, delivered: bool, map_id: int) -> dict:
    """Decode a Gen 1 WRAM snapshot: starter owned, parcel held or delivered."""
    memory: dict[int, int] = {
        0xD35E: map_id,
        0xD732: 0b0000_0001,  # BIT_GAME_TIMER_COUNTING
        0xCFCB: 1,  # sprites enabled → in overworld
        0xD057: 0,
        0xD356: 0,  # no badges
        0xD163: 1,  # party count
        0xD16B: 0xB0,  # Charmander
        0xD16B + 2: 20,  # HP
        0xD16B + 33: 7,  # level
        0xD16B + 35: 24,  # max HP
    }
    _set_event(memory, 0x22)  # EVENT_GOT_STARTER
    _set_event(memory, 0x39)  # EVENT_GOT_OAKS_PARCEL
    if delivered:
        _set_event(memory, 0x38)  # EVENT_OAK_GOT_PARCEL
        _set_event(memory, 0x25)  # EVENT_GOT_POKEDEX
        memory[0xD31D] = 1
        memory[0xD31E] = 0x09  # POKEDEX
        memory[0xD31F] = 1
        memory[0xD320] = 0xFF
    else:
        memory[0xD31D] = 1
        memory[0xD31E] = 0x46  # OAKS_PARCEL
        memory[0xD31F] = 1
        memory[0xD320] = 0xFF
    symbols = SymbolMap(labels=dict(_STORY_RAM_LABELS))
    return read_game_status(symbols, lambda address: memory.get(address, 0))


def test_parcel_in_bag_keeps_deliver_goal_even_if_memory_says_reached() -> None:
    status = _status_from_parcel_ram(delivered=False, map_id=1)
    assert status["story"]["oaks_parcel"] == "received"
    assert status["story"]["got_pokedex"] is False
    assert status["key_items"] == ["Oak's Parcel"]
    # d747 + (0x38 >> 3) = d74e; bit 0 of that byte is EVENT_OAK_GOT_PARCEL.
    assert status["game_started"] is True

    meta, events, _, _ = make_meta()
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
            ]
        }
    )
    current = meta.current_milestone(status)
    assert current is not None and current.key == "deliver-parcel"
    goal = meta.goal(status)
    assert "Oak's Lab" in goal
    assert "press A" in goal
    assert "Professor Oak" in goal
    assert "Route 2" not in goal

    meta.observe(status, 0.1)
    assert "deliver-parcel" not in meta.state.reached
    assert "route-2" not in meta.state.reached
    after = meta.current_milestone(status)
    assert after is not None and after.key == "deliver-parcel"
    assert any(
        e[0] == "warning" and "deliver-parcel" in e[1]["message"] and "0x38" in e[1]["message"]
        for e in events
    )


def test_oaks_lab_visit_with_parcel_does_not_complete_delivery() -> None:
    status = _status_from_parcel_ram(delivered=False, map_id=40)
    meta, _, _, _ = make_meta()
    meta.restore(
        {
            "reached": [
                "leave-bedroom",
                "exit-house",
                "get-starter",
                "route-1",
                "viridian-city",
            ]
        }
    )
    meta.observe(status, 0.1)
    assert "deliver-parcel" not in meta.state.reached
    current = meta.current_milestone(status)
    assert current is not None and current.key == "deliver-parcel"


def test_delivered_parcel_and_pokedex_select_route_toward_brock() -> None:
    viridian = _status_from_parcel_ram(delivered=True, map_id=1)
    assert viridian["story"]["oaks_parcel"] == "delivered"
    assert viridian["story"]["got_pokedex"] is True
    assert viridian["key_items"] == ["Pokedex"]

    meta, _, _, _ = make_meta()
    current = meta.current_milestone(viridian)
    assert current is not None and current.key == "route-2"
    goal = meta.goal(viridian)
    assert "Route 2" in goal
    assert "Deliver Oak's Parcel" not in goal

    route2 = _status_from_parcel_ram(delivered=True, map_id=13)
    forest = meta.current_milestone(route2)
    assert forest is not None and forest.key == "viridian-forest"
    forest_goal = meta.goal(route2)
    assert "Viridian Forest" in forest_goal
    pewter = meta.current_milestone(
        {"map_id": 2, "badges": [], "party": healthy(level=8), "game_started": True}
    )
    assert pewter is not None and pewter.key == "ready-for-gym"
    assert "Brock" in pewter.goal or "level 10" in pewter.goal


def test_brock_defeat_flag_does_not_checkpoint_boulder_before_badge_bit() -> None:
    """EVENT_BEAT_BROCK is set during TM dialogue, before wObtainedBadges."""
    memory: dict[int, int] = {
        0xD35E: 54,  # Pewter Gym
        0xD732: 0b0000_0001,
        0xCFCB: 1,
        0xD057: 0,
        0xD356: 0,  # badge bit still clear
        0xD163: 1,
        0xD16B: 0xB0,
        0xD16B + 2: 20,
        0xD16B + 33: 12,
        0xD16B + 35: 24,
    }
    _set_event(memory, 0x22)
    _set_event(memory, 0x38)
    _set_event(memory, 0x25)
    _set_event(memory, 0x77)  # EVENT_BEAT_BROCK
    symbols = SymbolMap(labels=dict(_STORY_RAM_LABELS))
    during_reward = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert during_reward["badges"] == []
    assert during_reward["story"]["gyms_beaten"] == ["Brock"]

    meta, events, saved, _ = make_meta()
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
                "pewter-city",
                "ready-for-gym",
                "pewter-gym",
            ]
        }
    )
    current = meta.current_milestone(during_reward)
    assert current is not None and current.key == "boulder-badge"
    meta.observe(during_reward, 0.2)
    assert "boulder-badge" not in meta.state.reached
    assert all("boulder-badge" not in name for name in saved)

    memory[0xD356] = 0b0000_0001  # Boulder badge awarded
    after_badge = read_game_status(symbols, lambda address: memory.get(address, 0))
    assert after_badge["badges"] == ["Boulder"]
    meta.observe(after_badge, 0.3)
    assert "boulder-badge" in meta.state.reached
    assert "ms-11-boulder-badge" in saved
    assert any(e[0] == "milestone" and e[1]["key"] == "boulder-badge" for e in events)
