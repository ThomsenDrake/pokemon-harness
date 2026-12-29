"""Standalone unit tests for harness/perception/events.py and harness/perception/observer.py."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from harness.config import HarnessConfig
from harness.examples import gym_agent_observation
from harness.examples.gym_agent import GymAgent
from harness.perception import (
    INTERACTION_REPEAT_TIERS,
    MAX_RECENT_EVENTS,
    MAX_RECENT_INTERACTIONS,
    EventTracker,
    EventTrackerEnv,
    InteractionTracker,
    InteractionTrackerEnv,
    ObservationBuilder,
    ObserverEnv,
    bag_counts,
    build_perception_log_fields,
    build_perception_snapshot,
    format_bag_line,
    format_history_action_summary,
    format_last_input,
    format_moves,
    format_observation_brief,
    format_visible_objects,
    goto_history_outcome,
    identity_at_tile,
    interaction_held,
    inventory_delta,
    overworld_control,
    parse_text_tool_call,
    resolve_control,
    resolve_in_front,
    script_holds_movement,
    story_progress_line,
    strip_image_urls,
    target_identity,
    text_box_holds_control,
    warp_in_progress,
)


def _mon(
    *,
    nickname: str = "SQUIRTLE",
    species: str = "Squirtle",
    level: int = 12,
    hp: int = 35,
    max_hp: int = 35,
    pp: int = 30,
) -> dict[str, Any]:
    return {
        "slot": 1,
        "nickname": nickname,
        "species": species,
        "level": level,
        "hp": hp,
        "max_hp": max_hp,
        "moves": [
            {"slot": 1, "name": "Bubble", "pp": pp, "max_pp": 30},
            {"slot": 2, "name": "Tackle", "pp": 35, "max_pp": 35},
        ],
    }


def _status(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "map_id": 12,
        "map_name": "Route 1",
        "money": 500,
        "badges": [],
        "party": [_mon()],
        "battle": None,
    }
    payload.update(overrides)
    return payload


def _snap(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
        "enemy_hp": None,
        "my_hp": None,
        "move_pp": (),
        "bag": {},
        "event_bits": "00",
        "objective_key": "bill",
        "objective_bits": 0,
    }
    payload.update(overrides)
    return payload


def _make_agent(config: HarnessConfig | None = None) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def test_event_tracker_transition_diffing_and_filtering() -> None:
    dirty = 0

    def on_dirty() -> None:
        nonlocal dirty
        dirty += 1

    tracker = EventTracker(
        EventTrackerEnv(
            on_dirty=on_dirty,
            clock_hm=lambda: "14:05",
        )
    )
    tracker.record_recent_events(_status(party=[_mon(hp=10, pp=1)]), 3, 4)
    assert tracker.recent_events == []
    assert dirty == 0

    tracker.record_recent_events(_status(party=[_mon(hp=0, pp=0)]), 3, 4)
    assert any("SQUIRTLE fainted at map 12 (3,4)." in line for line in tracker.recent_events)
    assert any("SQUIRTLE's Bubble PP reached 0." in line for line in tracker.recent_events)

    tracker.record_recent_events(
        _status(
            map_id=12,
            map_name="Route 1",
            money=500,
            party=[_mon(hp=35, pp=30, species="Wartortle", level=16)],
            badges=["Boulder"],
        ),
        3,
        4,
    )
    assert any(
        "Party HP and PP fully restored at Route 1 (map 12)." in line
        for line in tracker.recent_events
    )
    assert any("Squirtle evolved into Wartortle." in line for line in tracker.recent_events)
    assert any("SQUIRTLE grew to Lv16." in line for line in tracker.recent_events)
    assert any("Obtained Boulder badge." in line for line in tracker.recent_events)

    tracker.recent_events = [
        "10:00 Event on map 12 (1,1).",
        "10:01 Event on map 99 (2,2).",
        "10:02 Recent A.",
        "10:03 Recent B.",
        "10:04 Recent C.",
    ]
    shown = tracker.format_recent_events({"map_id": 12, "map_name": "Route 1"})
    assert "10:00 Event on map 12 (1,1)." in shown
    assert "10:01 Event on map 99 (2,2)." not in shown
    assert shown[-3:] == ["10:02 Recent A.", "10:03 Recent B.", "10:04 Recent C."]


def test_event_tracker_wild_battles_trainer_blackout_and_serialize_restore() -> None:
    run_confirmed = {"flag": False}
    dirty = {"count": 0}

    tracker = EventTracker(
        EventTrackerEnv(
            run_confirmed=lambda: run_confirmed["flag"],
            clear_run_confirmed=lambda: run_confirmed.__setitem__("flag", False),
            on_dirty=lambda: dirty.__setitem__("count", dirty["count"] + 1),
            clock_hm=lambda: "09:30",
        )
    )
    tracker.record_recent_events(_status(), 2, 2)
    tracker.record_recent_events(
        _status(battle={"kind": "wild", "enemy_species": "Pidgey", "enemy_hp": 12}),
        2,
        2,
    )
    run_confirmed["flag"] = True
    tracker.record_recent_events(_status(battle=None, battle_result=2), 2, 2)
    assert tracker.wild_battles == {"won": 0, "fled": 1}
    assert run_confirmed["flag"] is False

    tracker.record_recent_events(
        _status(battle={"kind": "wild", "enemy_species": "Pidgey", "enemy_hp": 0}),
        2,
        2,
    )
    tracker.record_recent_events(_status(battle=None), 2, 2)
    assert tracker.wild_battles == {"won": 1, "fled": 1}

    tracker.record_recent_events(
        _status(
            party=[_mon(hp=0)],
            money=400,
            battle={"kind": "trainer", "enemy_species": "Onix", "enemy_hp": 25},
        ),
        5,
        6,
    )
    tracker.record_recent_events(
        _status(
            map_id=3,
            map_name="Pewter City",
            money=200,
            party=[_mon(hp=35)],
            battle=None,
        ),
        10,
        10,
    )
    assert any(
        "Lost trainer battle at map 12 (5,6); SQUIRTLE fainted; blacked out, returned to Pewter City; money 400->200."
        in line
        for line in tracker.recent_events
    )

    payload = tracker.serialize()
    restored = EventTracker()
    restored.restore(payload)
    assert restored.recent_events == tracker.recent_events
    assert restored.wild_battles == {"won": 1, "fled": 1}
    assert restored.event_prev is None

    restored.restore({"recent_events": [f"e{i}" for i in range(MAX_RECENT_EVENTS + 4)], "wild_battles": {"won": -1, "fled": "x"}})
    assert len(restored.recent_events) == MAX_RECENT_EVENTS
    assert restored.wild_battles == {"won": 0, "fled": 0}

    restored.clear()
    assert restored.recent_events == []
    assert restored.wild_battles == {"won": 0, "fled": 0}
    assert restored.event_prev is None


def test_interaction_tracker_lifecycle_repeat_tiers_and_serialize_restore() -> None:
    turn = {"n": 1}
    emitted: list[tuple[str, dict[str, Any]]] = []
    dirty = {"n": 0}

    tracker = InteractionTracker(
        InteractionTrackerEnv(
            turn_counter=lambda: turn["n"],
            emit_safe=lambda kind, payload: emitted.append((kind, payload)),
            on_dirty=lambda: dirty.__setitem__("n", dirty["n"] + 1),
        )
    )

    def talk_once(*, after_close: dict[str, Any] | None = None) -> None:
        ow = _snap()
        opened = _snap(control="DIALOGUE", dialogue=True, screen_text="Hello")
        closed = after_close or _snap()
        tracker.update_interaction("press", {"buttons": ["A"]}, ow, opened)
        assert tracker.open_interaction is not None
        tracker.update_interaction("press", {"buttons": ["A"]}, opened, closed)
        assert tracker.open_interaction is None

    for idx in range(1, 9):
        turn["n"] = idx
        talk_once()

    assert [payload["streak"] for kind, payload in emitted if kind == "interaction_repeat"] == list(
        INTERACTION_REPEAT_TIERS
    )
    lines = tracker.format_interaction_lines()
    assert lines[0] == "RECENT INTERACTIONS:"
    assert any("INTERACTION REPEAT:" in line and "Repeated 8 times" in line for line in lines)
    assert tracker.last_empty_interaction_matches(88, 9, 9, "slot:1") is True

    turn["n"] = 10
    talk_once(
        after_close=_snap(
            bag={"S.S. Ticket": 1},
            event_bits="01",
            objective_key="house",
            objective_bits=1,
        )
    )
    assert tracker.interaction_repeat_note is None
    assert tracker.last_empty_interaction_matches(88, 4, 4, "slot:1") is False
    latest = tracker.recent_interactions[-1]
    assert latest["inventory"] == ["S.S. Ticket"]
    assert latest["objective"] == "bill -> house"
    assert latest["events"] is True
    assert latest["empty"] is False

    tracker.record_last_input(
        "goto",
        {"x": 4, "y": 4},
        _snap(x=4, y=6),
        _snap(x=4, y=5),
        {"arrived_adjacent": True, "message": "arrived adjacent and facing the target"},
    )
    assert tracker.last_input_line is not None
    assert "position (4,6)->(4,5)" in tracker.last_input_line
    assert "arrived adjacent" in tracker.last_input_line

    payload = tracker.serialize()
    restored = InteractionTracker()
    restored.restore(payload)
    assert restored.last_input_line is None
    assert restored.recent_interactions == tracker.recent_interactions[-MAX_RECENT_INTERACTIONS:]
    assert restored.interaction_totals == tracker.interaction_totals
    assert restored.interaction_empty_streaks == tracker.interaction_empty_streaks

    restored.clear()
    assert restored.recent_interactions == []
    assert restored.open_interaction is None
    assert restored.interaction_totals == {}
    assert restored.interaction_repeat_note is None


def test_last_input_and_identity_pure_helpers() -> None:
    assert bag_counts({"bag": [{"name": "Potion", "quantity": 2}, {"name": "Potion", "quantity": 1}]}) == {
        "Potion": 3
    }
    assert inventory_delta({"Potion": 2}, {"Potion": 1, "Antidote": 3}) == [
        "Antidote x3",
        "-Potion",
    ]
    assert target_identity("super nerd at (4,4)", objects=[{"x": 4, "y": 4, "slot": 2}]) == "slot:2"
    assert target_identity("sign at (1,2)", bg_objects=[{"x": 1, "y": 2, "kind": "sign"}]) == "sign:1,2"
    assert target_identity("tile (1,2)") == ""
    assert identity_at_tile({"objects": [{"x": 2, "y": 3, "slot": 5}]}, 2, 3) == "slot:5"
    assert identity_at_tile({"bg_objects": [{"x": 2, "y": 3, "kind": "PC/computer"}]}, 2, 3) == "PC/computer:2,3"

    line = format_last_input(
        "battle_move",
        {"slot": 1},
        _snap(battle=True, enemy_hp=20, my_hp=30, move_pp=((1, 15),)),
        _snap(battle=True, enemy_hp=10, my_hp=25, move_pp=((1, 14),)),
    )
    assert "enemy HP 20->10" in line
    assert "player HP 30->25" in line
    assert "PP 15->14" in line


def test_observer_pure_helpers_and_control_modes() -> None:
    assert parse_text_tool_call("goto(3, 4)") == ("goto", {"x": 3, "y": 4})
    assert strip_image_urls([{"url": "data:image/png;base64,abc"}]) == [{"url": "<image>"}]
    assert story_progress_line({"story": {"got_starter": True}}) == (
        "STORY: starter yes; parcel none; pokedex no; gyms none"
    )
    assert format_moves([{"slot": 1, "name": "Tackle", "pp": 30, "max_pp": 35}]) == (
        "slot 1: Tackle 30/35 PP"
    )
    assert format_bag_line({"bag": [{"name": "Oak's Parcel", "quantity": 1, "key_item": True}]}) == (
        "BAG: Oak's Parcel (key)"
    )
    assert goto_history_outcome({"interrupted": "interrupted by battle"}) == "interrupted(battle)"
    assert format_observation_brief(
        {"pokemon": {"x": 3, "y": 4}, "status": {"map_name": "Route 1"}}
    ) == "Route 1 (3,4)"
    assert "arrived" in format_history_action_summary(
        [{"tool": "goto", "args": {"x": 3, "y": 4}, "result": {"arrived": True}}]
    )

    assert overworld_control({"control": "OVERWORLD"}) is True
    assert overworld_control({"control": "DIALOGUE"}) is False
    assert interaction_held({"control": "MENU"}) is True
    assert interaction_held({"control": "OVERWORLD"}) is False
    assert text_box_holds_control({"font_loaded": 1, "window_y": 0x90}) is True
    assert text_box_holds_control({"font_loaded": 0, "window_y": 0x90}) is False
    assert script_holds_movement({"status_flags5": 0x80}) is True
    assert script_holds_movement({"status_flags5": 0x40}) is False
    assert warp_in_progress({"walk_counter": 2}) is True
    assert warp_in_progress({"walk_counter": 0}) is False

    pokemon = {"x": 4, "y": 5, "facing": 0x04, "font_loaded": 1, "window_y": 0x80, "in_battle": 0}
    status = {
        "map_id": 88,
        "map_name": "Bills House",
        "objects": [{"x": 4, "y": 4, "slot": 1, "sprite_name": "super nerd", "stationary": True}],
        "bg_objects": [{"x": 1, "y": 4, "kind": "PC/computer"}],
        "screen_text": "Hi!",
    }
    assert resolve_control(status, pokemon) == "DIALOGUE"
    assert resolve_in_front(status, 4, 5, "UP") == "super nerd at (4,4)"

    visible = format_visible_objects(status, 4, 5)
    assert "- super nerd at (4,4), stationary, adjacent UP" in visible
    assert "- PC/computer at (1,4)" in visible

    snap = build_perception_snapshot(
        {"pokemon": pokemon, "status": status},
        objective=SimpleNamespace(key="bill", bits=3),
    )
    assert snap["control"] == "DIALOGUE"
    assert snap["in_front"] == "super nerd at (4,4)"
    assert snap["in_front_id"] == "slot:1"
    assert snap["objective_key"] == "bill"
    assert snap["objective_bits"] == 3

    fields = build_perception_log_fields(
        {"pokemon": pokemon, "status": status},
        status,
        'LAST INPUT: press("buttons":["A"]) -> dialogue opened',
    )
    assert fields["control"] == "DIALOGUE"
    assert fields["facing"] == "UP"
    assert fields["screen_text"] == "Hi!"
    assert fields["last_input"].startswith("LAST INPUT:")


def test_observation_builder_assembly_and_guidance_mode_none() -> None:
    emitted: list[tuple[str, dict[str, Any]]] = []
    synced: list[tuple[str, Any]] = []
    streaks = {"val": 0}
    state = {
        "pokemon": {"x": 4, "y": 5, "facing": 0x04},
        "status": {
            "map_id": 88,
            "map_name": "Bills House",
            "party": [_mon()],
            "money": 500,
            "badges": ["Boulder"],
            "story": {"got_starter": True},
            "bag": [{"name": "Potion", "quantity": 2}],
            "control": "OVERWORLD",
            "in_front": "super nerd at (4,4)",
            "objects": [{"x": 4, "y": 4, "slot": 1, "sprite_name": "super nerd", "stationary": True}],
            "exits": [{"x": 3, "y": 7, "dest": "Route 25"}],
            "connections": {"south": "Cerulean City"},
        },
    }
    builder = ObservationBuilder(
        ObserverEnv(
            state=lambda: state,
            objective=lambda _st: None,
            select_objective=lambda _st: SimpleNamespace(key="bill"),
            guidance_mode=lambda: "none",
            sync_memory_lifecycle=lambda key, _st, obj: synced.append((key, obj)),
            format_steer_observation=lambda _steer: "",
            nav_result=lambda _st, _x, _y: {"exits": []},
            format_exits=lambda _st, _x, _y, _exits: ["(3,7) -> Route 25"],
            format_connections=lambda _st, _x, _y, _conns: ["south -> Cerulean City"],
            reachability_event=lambda _st, _x, _y, _nav: {"ok": True},
            emit_safe=lambda kind, payload: emitted.append((kind, payload)),
            format_visited_maps=lambda _st: "VISITED MAPS: 2 total",
            nearby_walls=lambda _st, _m, _x, _y: ["(4,5) UP"],
            is_looping=lambda _m, _x, _y: True,
            increment_loop_streak=lambda: streaks.__setitem__("val", streaks["val"] + 1),
            reset_loop_streak=lambda: streaks.__setitem__("val", 0),
            format_circuit_breaker=lambda _st, _x, _y: "CIRCUIT BREAKER: stuck",
            breaker_evidence=lambda: "BREAKER EVIDENCE: test",
            format_route_loop=lambda _st, _x, _y: "ROUTE LOOP: 1<->2",
            format_recent_events=lambda _st: ["12:00 Obtained Boulder badge."],
            format_notes=lambda: "NOTES:\n1. (turn 1, 0 turns ago) check PC",
            render_guidance=lambda _st, _obj: "",
            last_input_line=lambda: 'LAST INPUT: press("buttons":["A"]) -> nothing changed',
            format_interaction_lines=lambda: ["RECENT INTERACTIONS:", "- super nerd at (4,4) Bills House turns 1-2; inventory: none; objective: none; events: none"],
        )
    )

    text = builder.observation_text(state["status"])
    assert "LOCATION: Bills House (map 88), position (4,5)" in text
    assert "CONTROL: OVERWORLD" in text
    assert "FACING: UP | IN FRONT: super nerd at (4,4)" in text
    assert "PARTY 1: SQUIRTLE Lv12 35/35HP" in text
    assert "EXITS on this map: (3,7) -> Route 25" in text
    assert "CONNECTIONS: south -> Cerulean City" in text
    assert "VISIBLE OBJECTS:" in text
    assert "KNOWN WALLS (from failed moves): (4,5) UP" in text
    assert "STALL TELEMETRY:" in text
    assert "!! LOOP DETECTED:" not in text
    assert "commit to 4+ steps" not in text
    assert "CIRCUIT BREAKER: stuck" in text
    assert "BREAKER EVIDENCE: test" in text
    assert "ROUTE LOOP: 1<->2" in text
    assert "RECENT EVENTS:\n12:00 Obtained Boulder badge." in text
    assert "NOTES:\n1. (turn 1, 0 turns ago) check PC" in text
    assert "CURRENT OBJECTIVE" not in text
    assert "GOAL:" not in text
    assert streaks["val"] == 1
    assert emitted == [("reachability", {"ok": True})]
    assert len(synced) == 1 and synced[0][0] == "bill"


def test_gym_agent_perception_wiring_and_eval_preset_guidance_none() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    eval_agent = _make_agent(HarnessConfig.eval_preset())

    status = {
        "map_id": 38,
        "map_name": "Red's House 2F",
        "party": [],
        "badges": [],
        "money": 0,
        "control": "OVERWORLD",
    }
    state = {"pokemon": {"x": 3, "y": 6, "facing": 0x00}, "status": status}

    with patch.object(stream_agent, "state", return_value=state):
        stream_text = stream_agent._observation_text(status)
    with patch.object(eval_agent, "state", return_value=state):
        eval_text = eval_agent._observation_text(status)

    assert "LOCATION: Red's House 2F (map 38), position (3,6)" in stream_text
    assert "LOCATION: Red's House 2F (map 38), position (3,6)" in eval_text
    assert "CURRENT OBJECTIVE:" in stream_text or "GOAL:" in stream_text
    assert "CURRENT OBJECTIVE:" not in eval_text
    assert "GOAL: Beat the Pokemon League (8 Badges + Elite Four + Champion)" in eval_text

    stream_agent._recent_events = ["12:00 Obtained Boulder badge."]
    stream_agent._wild_battles = {"won": 3, "fled": 2}
    stream_agent._last_input_line = 'LAST INPUT: press("buttons":["A"]) -> dialogue opened'
    stream_agent._interaction_totals = {"38|slot:1": 2}
    snap = stream_agent.serialize_history()
    restored = _make_agent(HarnessConfig.stream_preset())
    restored.restore_history(snap)
    assert restored._recent_events == ["12:00 Obtained Boulder badge."]
    assert restored._wild_battles == {"won": 3, "fled": 2}
    assert restored._interaction_totals == {"38|slot:1": 2}
    assert restored._last_input_line is None
    restored._clear_durable_fields()
    assert restored._recent_events == []
    assert restored._wild_battles == {"won": 0, "fled": 0}
    assert restored._interaction_totals == {}

    assert gym_agent_observation.parse_text_tool_call is parse_text_tool_call
    assert gym_agent_observation._format_moves is format_moves
    assert gym_agent_observation._format_bag_line is format_bag_line
    assert gym_agent_observation._story_progress_line is story_progress_line
    assert gym_agent_observation._strip_image_urls is strip_image_urls
    assert gym_agent_observation._goto_history_outcome is goto_history_outcome


def test_gym_agent_observation_shim_history_summary_lazy_goto_lookup() -> None:
    receiver = SimpleNamespace()
    assert gym_agent_observation._history_action_summary(receiver, []) == "(no action)"
    summary = gym_agent_observation._history_action_summary(
        receiver,
        [
            {
                "tool": "press",
                "args": {"buttons": ["A"]},
                "result": {"outcome": "dialogue opened"},
            }
        ],
    )
    assert summary == 'press("buttons":["A"]) -> dialogue opened'

