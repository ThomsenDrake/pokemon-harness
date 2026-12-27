from __future__ import annotations

import copy
import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

from env.symbols import parse_sym_file, read_pokemon_labels
from harness.durable_memory import durable_payload, history_from_payload, identity_from_status
from harness.examples.gym_agent import (
    AUTO_SAVE_HINT,
    BIT_STANDING_ON_DOOR,
    DEFAULT_INGAME_SAVE_INTERVAL_SEC,
    MAX_HISTORY_TURNS,
    SAVE_MENU_HINT,
    START_MENU_MAX_DEX,
    START_MENU_MAX_NO_DEX,
    START_MENU_SAVE_DEX,
    START_MENU_SAVE_NO_DEX,
    START_MENU_TOP_X,
    START_MENU_TOP_Y,
    YES_NO_MAX_MENU_ITEM,
    YES_NO_TOP_X,
    YES_NO_TOP_Y,
    GymAgent,
    _cached,
    astar,
    parse_text_tool_call,
)
from harness.llm import LLMCancelledError, LLMResponse
from harness.meta import FRLG_MILESTONES


def _walk(start, path):
    delta = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    x, y = start
    for d in path:
        dx, dy = delta[d]
        x, y = x + dx, y + dy
    return (x, y)


def test_astar_straight_path() -> None:
    path = astar((0, 0), (3, 0), set())
    assert path is not None and _walk((0, 0), path) == (3, 0)
    assert len(path) == 3


def test_astar_routes_around_a_wall() -> None:
    # A vertical wall segment blocking the direct line; A* must detour and still arrive.
    walls = {"1,0,RIGHT", "1,1,RIGHT", "1,2,RIGHT"}
    path = astar((1, 1), (3, 1), walls)
    assert path is not None and _walk((1, 1), path) == (3, 1)
    # greedy "always step toward target" would have stalled at the wall; A* succeeds.


def test_astar_returns_none_when_boxed_in() -> None:
    walls = {"5,5,UP", "5,5,DOWN", "5,5,LEFT", "5,5,RIGHT"}
    assert astar((5, 5), (5, 8), walls) is None


def _positions(start, path):
    delta = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    x, y = start
    out = []
    for d in path:
        dx, dy = delta[d]
        x, y = x + dx, y + dy
        out.append((x, y))
    return out


def test_astar_does_not_route_through_warp_tiles() -> None:
    # Heading up past a stairs warp at (7,1): A* must detour around it, never step on it
    # (stepping on a warp teleports). A path still exists (via the neighbouring column).
    path = astar((7, 3), (7, 0), set(), avoid=frozenset({(7, 1)}))
    assert path is not None and _walk((7, 3), path) == (7, 0)
    assert (7, 1) not in _positions((7, 3), path)
    # But A* may still END on a warp tile when it IS the destination (to use the door).
    path2 = astar((7, 3), (7, 1), set(), avoid=frozenset({(7, 1)}))
    assert path2 is not None and _walk((7, 3), path2) == (7, 1)


def make_agent() -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), \
         patch("harness.examples.gym_agent.provider_from_env"):
        return GymAgent()


def test_purge_boxed_tiles_removes_all_four_blocked() -> None:
    walls = {f"5,5,{d}" for d in ("UP", "DOWN", "LEFT", "RIGHT")}
    walls.add("6,6,UP")  # an unrelated, legitimate wall
    GymAgent._purge_boxed_tiles(walls, 5, 5)
    assert not any(entry.startswith("5,5,") for entry in walls)
    assert "6,6,UP" in walls


def test_restore_sanitizes_boxed_walls() -> None:
    agent = make_agent()
    agent.restore_history({
        "history": [],
        "notes": "",
        "walls": {"40": ["5,5,UP", "5,5,DOWN", "5,5,LEFT", "5,5,RIGHT", "7,4,UP"]},
        "meta": {},
    })
    walls = agent._walls[40]
    assert not any(e.startswith("5,5,") for e in walls)  # bogus boxed tile dropped
    assert "7,4,UP" in walls  # genuine single-direction wall kept


def test_input_locked_reads_status_flags5_bit7() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0x40}}):
        assert agent._input_locked() is False
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0x80}}):
        assert agent._input_locked() is True
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0}}):
        assert agent._input_locked() is False
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 252, "status_flags5": 0}}):
        assert agent._input_locked() is True


def test_autoplay_cutscene_ignores_battle_list_menu_no_text_delay_bit() -> None:
    agent = make_agent()
    states = [
        {
            "pokemon": {"joy_ignore": 0, "status_flags5": 0x40},
            "status": {"battle": {"kind": "wild"}},
        },
        {
            "pokemon": {"joy_ignore": 0, "status_flags5": 0},
            "status": {"battle": {"kind": "wild"}},
        },
    ]
    with patch.object(agent, "state", side_effect=states), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence") as sequence, \
         patch.object(agent, "emit") as emit:
        rounds = agent._autoplay_cutscene()

    press.assert_not_called()
    sequence.assert_not_called()
    emit.assert_not_called()
    assert rounds == 0


def test_autoplay_cutscene_scripted_movement_bit_remains_bounded() -> None:
    agent = make_agent()
    states = [
        {"pokemon": {"joy_ignore": 0, "status_flags5": 0x80}},
        {"pokemon": {"joy_ignore": 0, "status_flags5": 0}},
    ]
    with patch.object(agent, "state", side_effect=states), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence") as sequence, \
         patch.object(agent, "emit") as emit:
        rounds = agent._autoplay_cutscene()

    assert rounds == 1
    press.assert_called_once_with("A")
    sequence.assert_called_once_with([{"type": "wait", "frames": 180}])
    emit.assert_any_call("lifecycle", {"status": "cutscene_autoplay", "rounds": 1})


def test_record_wall_ignores_battle_state() -> None:
    agent = make_agent()
    with patch.object(agent, "_input_locked", return_value=False), \
         patch.object(agent, "_status", return_value={"battle": {"kind": "wild"}}):
        agent._record_wall(787, 12, 36, "LEFT")

    assert agent._walls == {}


def test_mistral_system_message_has_no_cache_control(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "mistral")
    message = _cached("play pokemon")
    assert message == {"role": "system", "content": "play pokemon"}


def test_llm_failure_skips_meta_observe() -> None:
    agent = make_agent()
    with patch.object(agent, "_play_one_turn", return_value=False), patch.object(
        agent, "should_stop", side_effect=[False, True]
    ), patch.object(agent, "state", return_value={"rom": {"filename": "pokeblue.gbc"}}), patch.object(
        agent._meta, "observe"
    ) as observe:
        agent.run()
    observe.assert_not_called()


def test_goto_refuses_to_move_while_in_battle() -> None:
    agent = make_agent()
    battle_status = {"map_id": 787, "map_name": "Route 1", "battle": {"kind": "wild"}}
    with patch.object(agent, "_status", return_value=battle_status), \
         patch.object(agent, "state", return_value={"pokemon": {"x": 12, "y": 36}}), \
         patch.object(agent, "_single_step") as single_step:
        result = agent._tool_goto(8, 27)

    assert result["in_battle"] is True
    assert "error" in result
    assert result["position"] == {"x": 12, "y": 36, "map": 787, "map_name": "Route 1"}
    single_step.assert_not_called()


def test_loop_detection_after_eight_close_positions() -> None:
    agent = make_agent()
    looping = False
    for _ in range(8):
        looping = agent._is_looping(40, 5, 5)
    assert looping is True
    # Moving far away breaks the loop.
    assert agent._is_looping(40, 20, 20) is False


def test_take_starter_stops_on_acquire_and_declines_nickname() -> None:
    agent = make_agent()
    sim = {"party_count": 0, "a": 0, "menu_state": 0, "party": []}
    presses: list[str] = []

    def fake_press(button: str) -> None:
        presses.append(button)
        if button == "A":
            sim["a"] += 1
            # The 2nd A confirms "Do you want SQUIRTLE? -> YES": the mon is added.
            if sim["a"] == 2:
                sim["party_count"] = 1
                sim["party"] = [{
                    "slot": 1, "nickname": "SQUIRTLE", "level": 5,
                    "hp": 19, "max_hp": 19, "status": None, "moves": [],
                }]

    def fake_state() -> dict:
        return {
            "pokemon": {"party_count": sim["party_count"], "menu_state": sim["menu_state"]},
            "status": {"party": sim["party"], "battle": None, "map_id": 40},
        }

    with patch.object(agent, "press", side_effect=fake_press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "state", side_effect=fake_state):
        result = agent._tool_take_starter()

    assert result["acquired"] is True
    assert result["phantom_slot"] is False
    # A-only: advance the pickup with A until the party gains the mon (2nd A), then a
    # couple of trailing A. No UP/DOWN — those corrupted RED's rival cutscene.
    assert presses == ["A", "A", "A", "A"]
    assert "DOWN" not in presses and "UP" not in presses


def test_take_starter_refuses_in_battle() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"status": {"battle": {"kind": "wild"}}, "pokemon": {}}):
        result = agent._tool_take_starter()
    assert "error" in result


def test_lab_softlock_skip_uses_gen1_post_starter_state() -> None:
    agent = make_agent()
    agent._frozen_xy = (40, 5, 3)
    agent._frozen_turns = 6
    state = {
        "pokemon": {"x": 5, "y": 3},
        "status": {
            "map_id": 40,
            "party": [{"nickname": "SQUIRTLE", "level": 5}],
        },
    }
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "load_state") as load_state, \
         patch.object(agent, "emit"):
        assert agent._recover_lab_softlock() is True

    load_state.assert_called_once_with("post-starter")


def test_lab_softlock_skip_ignores_later_lab_visit() -> None:
    agent = make_agent()
    agent._frozen_xy = (40, 5, 3)
    agent._frozen_turns = 6
    state = {
        "pokemon": {"x": 5, "y": 3},
        "status": {
            "map_id": 40,
            "badges": ["Boulder", "Cascade"],
            "champion": True,
            "party": [{"nickname": "SQUIRTLE", "level": 55, "hp": 80, "max_hp": 80}],
        },
    }
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "load_state") as load_state, \
         patch.object(agent, "emit"):
        assert agent._recover_lab_softlock() is False
    load_state.assert_not_called()


def test_lab_softlock_skip_uses_frlg_post_starter_state() -> None:
    agent = make_agent()
    agent._frozen_xy = (1027, 8, 5)
    agent._frozen_turns = 6
    state = {
        "pokemon": {"x": 8, "y": 5},
        "status": {
            "map_id": 1027,
            "party": [{"nickname": "SQUIRTLE", "level": 5}],
        },
    }
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "load_state") as load_state, \
         patch.object(agent, "emit"):
        assert agent._recover_lab_softlock() is True

    load_state.assert_called_once_with("post-starter-pokefirered")


def test_frlg_oak_scene_autoplay_advances_from_north_pallet() -> None:
    agent = make_agent()
    states = [
        {"pokemon": {"x": 12, "y": 1}, "status": {"map_id": 768, "party": []}},
        {"pokemon": {"x": 12, "y": 1}, "status": {"map_id": 768, "party": []}},
        {"pokemon": {"x": 6, "y": 4}, "status": {"map_id": 1027, "party": []}},
    ]
    with patch.object(agent, "state", side_effect=states), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence"), \
         patch.object(agent, "load_state") as load_state, \
         patch.object(agent, "emit") as emit:
        assert agent._advance_frlg_oak_scene() is True

    assert press.call_count == 2
    load_state.assert_called_once_with("post-starter-pokefirered")
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert emit.call_args.args[0] == "lifecycle"
    assert emit.call_args.args[1]["status"] == "frlg_oak_scene_autoplay"


def test_frlg_oak_scene_autoplay_ignores_other_positions() -> None:
    agent = make_agent()
    state = {"pokemon": {"x": 6, "y": 8}, "status": {"map_id": 768, "party": []}}
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press:
        assert agent._advance_frlg_oak_scene() is False
    press.assert_not_called()


def test_frlg_step_off_pallet_door_moves_down_from_player_house_warp() -> None:
    agent = make_agent()
    state = {"pokemon": {"x": 6, "y": 7}, "status": {"map_id": 768, "party": []}}
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence") as sequence, \
         patch.object(agent, "emit") as emit:
        assert agent._step_off_frlg_pallet_door() is True

    press.assert_called_once_with("RIGHT")
    sequence.assert_called_once()
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert emit.call_args.args[1]["status"] == "frlg_step_off_pallet_door"


def test_frlg_lab_departure_clears_rival_scene_for_route_1() -> None:
    agent = make_agent()
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = ["leave-bedroom", "exit-house", "get-starter"]
    status = {"map_id": 1027, "party": [{"species": "Squirtle", "level": 5}]}
    single_steps = 0

    def fake_single_step(direction: str, before_map: int) -> bool:
        nonlocal single_steps
        assert direction == "DOWN"
        single_steps += 1
        if single_steps == 3:
            status["map_id"] = 768
        return True

    with patch.object(agent, "_status", side_effect=lambda: status), \
         patch.object(agent, "_tool_goto") as goto, \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence"), \
         patch.object(agent, "_single_step", side_effect=fake_single_step), \
         patch.object(agent, "emit") as emit:
        assert agent._finish_frlg_lab_departure() is True

    goto.assert_called_once_with(6, 12)
    assert press.call_count == 120
    assert single_steps == 3
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert emit.call_args.args[1]["status"] == "frlg_lab_departure"


def test_frlg_lab_departure_does_not_fire_for_parcel_visit() -> None:
    agent = make_agent()
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = [
        "leave-bedroom",
        "exit-house",
        "get-starter",
        "route-1",
        "viridian-city",
    ]
    status = {"map_id": 1027, "party": [{"species": "Squirtle", "level": 6}]}
    with patch.object(agent, "_status", return_value=status), \
         patch.object(agent, "_tool_goto") as goto:
        assert agent._finish_frlg_lab_departure() is False
    goto.assert_not_called()


def test_frlg_route1_entry_clears_sign_lady_trigger() -> None:
    agent = make_agent()
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = ["leave-bedroom", "exit-house", "get-starter"]
    status = {"map_id": 768, "party": [{"species": "Squirtle", "level": 6}]}
    single_steps = 0

    def fake_single_step(direction: str, before_map: int) -> bool:
        nonlocal single_steps
        assert direction == "UP"
        single_steps += 1
        if single_steps == 3:
            status["map_id"] = 787
        return True

    with patch.object(agent, "_status", side_effect=lambda: status), \
         patch.object(agent, "_tool_goto") as goto, \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence"), \
         patch.object(agent, "_single_step", side_effect=fake_single_step), \
         patch.object(agent, "emit") as emit:
        assert agent._enter_frlg_route1_from_pallet() is True

    goto.assert_called_once_with(12, 1)
    assert press.call_count == 20
    assert single_steps == 3
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert emit.call_args.args[1]["status"] == "frlg_route1_entry"


def test_frlg_route1_entry_waits_until_route1_milestone() -> None:
    agent = make_agent()
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = ["leave-bedroom", "exit-house"]
    status = {"map_id": 768, "party": [{"species": "Squirtle", "level": 6}]}
    with patch.object(agent, "_status", return_value=status), \
         patch.object(agent, "_tool_goto") as goto:
        assert agent._enter_frlg_route1_from_pallet() is False
    goto.assert_not_called()


def test_world_memory_round_trips_through_checkpoint() -> None:
    agent = make_agent()
    agent._world = {
        0: {"name": "Pallet Town", "first_turn": 3, "visits": 5, "connections": {"north": "Route 1"}},
        12: {"name": "Route 1", "first_turn": 8, "visits": 2, "connections": {}},
    }
    snapshot = agent.serialize_history()

    restored = make_agent()
    restored.restore_history(snapshot)
    assert restored._world == agent._world  # int keys preserved, contents intact


def test_update_world_emits_on_first_visit_only() -> None:
    agent = make_agent()
    emitted: list[tuple[str, dict]] = []
    with patch.object(agent, "emit", side_effect=lambda t, p: emitted.append((t, p))):
        agent._update_world({"map_id": 0, "map_name": "Pallet Town", "connections": {}})
        agent._update_world({"map_id": 0, "map_name": "Pallet Town", "connections": {}})
        agent._update_world({"map_id": 12, "map_name": "Route 1", "connections": {}})

    world_updates = [p for t, p in emitted if t == "world_update"]
    assert len(world_updates) == 2  # one per newly discovered map, not per visit
    assert agent._world[0]["visits"] == 2
    assert {u["map_id"] for u in world_updates} == {0, 12}


def test_update_world_skips_pregame_title_screen() -> None:
    agent = make_agent()
    emitted: list[tuple[str, dict]] = []
    with patch.object(agent, "emit", side_effect=lambda t, p: emitted.append((t, p))):
        agent._update_world(
            {"map_id": 0, "map_name": "title screen", "game_started": False, "connections": {}}
        )
        agent._update_world(
            {"map_id": 0, "map_name": "Pallet Town", "game_started": True, "connections": {}}
        )

    assert 0 in agent._world
    assert agent._world[0]["name"] == "Pallet Town"
    assert [p["name"] for t, p in emitted if t == "world_update"] == ["Pallet Town"]


def test_parse_text_tool_call_recovers_calls_emitted_as_text() -> None:
    # The exact shapes qwen produced in content instead of structured tool_calls.
    assert parse_text_tool_call('move("direction":"DOWN","steps":1)') == ("move", {"direction": "DOWN", "steps": 1})
    assert parse_text_tool_call('press(["A"])') == ("press", {"buttons": ["A"]})
    assert parse_text_tool_call("goto(7,4)") == ("goto", {"x": 7, "y": 4})
    assert parse_text_tool_call("battle_move(1)") == ("battle_move", {"slot": 1})
    assert parse_text_tool_call("run_away()") == ("run_away", {})
    assert parse_text_tool_call("take_starter()") == ("take_starter", {})
    assert parse_text_tool_call('note("found the exit")') == ("note", {"text": "found the exit"})


def test_parse_text_tool_call_takes_last_call_and_ignores_prose() -> None:
    # Prose mentioning a tool without parens is not a call.
    assert parse_text_tool_call("I should move down now") is None
    assert parse_text_tool_call("") is None
    assert parse_text_tool_call(None) is None
    # When several appear, the final decision wins.
    text = "First I considered goto(1,2) but actually move(\"direction\":\"UP\",\"steps\":3)"
    assert parse_text_tool_call(text) == ("move", {"direction": "UP", "steps": 3})


def test_observation_includes_story_progress_and_key_items() -> None:
    agent = make_agent()
    status = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
        "story": {
            "got_starter": True,
            "oaks_parcel": "received",
            "got_pokedex": False,
            "gyms_beaten": [],
        },
        "key_items": ["Oak's Parcel"],
        "bag": [
            {"id": 0x14, "quantity": 3, "name": "Potion", "key_item": False},
            {"id": 0x46, "quantity": 1, "name": "Oak's Parcel", "key_item": True},
        ],
        "pc_item_count": 2,
    }
    agent._meta.restore(
        {
            "reached": [
                "leave-bedroom",
                "exit-house",
                "get-starter",
                "route-1",
                "viridian-city",
                "deliver-parcel",
            ]
        }
    )
    with patch.object(agent, "state", return_value={"pokemon": {"x": 29, "y": 19}}):
        text = agent._observation_text(status)
    assert "STORY: starter yes; parcel received; pokedex no; gyms none" in text
    assert "BAG: Potion x3, Oak's Parcel (key) | PC items: 2" in text
    assert "KEY ITEMS:" not in text
    assert "CURRENT OBJECTIVE: Deliver Oak's Parcel" in text
    assert "HINT:" not in text
    assert "Head north to Route 2" not in text


def test_observation_includes_steer_and_visited_maps() -> None:
    agent = make_agent()
    agent._world = {0: {"name": "Pallet Town", "first_turn": 1, "visits": 1, "connections": {}}}
    status = {"map_id": 0, "map_name": "Pallet Town", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status, steer=["go back south, you passed the exit"])

    assert "HUMAN STEER" in text
    assert "go back south" in text
    assert "VISITED MAPS: 1 map; nearby: Pallet Town" in text


def test_visited_maps_line_is_count_plus_nearby() -> None:
    agent = make_agent()
    agent._world = {
        i: {
            "name": f"Far Map {i}",
            "first_turn": i,
            "visits": 1,
            "connections": {},
        }
        for i in range(28)
    }
    agent._world[3] = {
        "name": "Cerulean City",
        "first_turn": 40,
        "visits": 4,
        "connections": {"north": "Route 24", "south": "Route 5"},
    }
    agent._world[35] = {
        "name": "Route 24",
        "first_turn": 41,
        "visits": 1,
        "connections": {},
    }
    agent._world[16] = {
        "name": "Route 5",
        "first_turn": 42,
        "visits": 1,
        "connections": {},
    }
    agent._world[65] = {
        "name": "Cerulean Gym",
        "first_turn": 43,
        "visits": 1,
        "connections": {},
    }
    status = {
        "map_id": 3,
        "map_name": "Cerulean City",
        "party": [],
        "badges": [],
        "money": 0,
        "connections": {"north": "Route 24", "south": "Route 5"},
        "exits": [{"x": 30, "y": 19, "to": "Cerulean Gym"}],
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 20, "y": 12}}):
        text = agent._observation_text(status)
    visited = next(line for line in text.splitlines() if line.startswith("VISITED MAPS:"))
    assert visited.startswith("VISITED MAPS: 30 maps; nearby:")
    assert "Cerulean City" in visited
    assert "Route 24" in visited
    assert "Route 5" in visited
    assert "Cerulean Gym" in visited
    assert "Far Map 0" not in visited
    assert "Far Map 27" not in visited


def _pregame_state(
    *,
    frame: int = 1800,
    player_name: str = "NINTEN",
    money: int = 0,
    party_count: int = 0,
    play_time: str = "0:00",
    pokedex_owned: int = 0,
    menu_state: int | None = 0,
    game_started: bool = False,
    screen: str = "title-0",
    rom: str = "pokeblue.gb",
    map_name: str = "title screen",
) -> dict:
    return {
        "frame": frame,
        "rom": {"filename": rom},
        "screen": {"sha256": screen},
        "pokemon": {"menu_state": menu_state, "party_count": party_count, "x": 0, "y": 0},
        "status": {
            "game_started": game_started,
            "player_name": player_name,
            "money": money,
            "play_time": play_time,
            "pokedex_owned": pokedex_owned,
            "map_id": 0 if not game_started else 38,
            "map_name": map_name if not game_started else "Reds House 2F",
            "party": [],
            "badges": [],
        },
    }


def test_observation_mentions_continue_when_battery_save_configured(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    status = {"map_id": 0, "map_name": "title screen", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert SAVE_MENU_HINT in text
    assert "CONTINUE" in text and "NEW GAME" in text


def test_observation_omits_continue_hint_without_battery_save(monkeypatch) -> None:
    monkeypatch.delenv("POKEMON_SAV_PATH", raising=False)
    agent = make_agent()
    status = {"map_id": 0, "map_name": "Pallet Town", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status)
    assert SAVE_MENU_HINT not in text


def test_continue_boot_skips_without_sav_path(monkeypatch) -> None:
    monkeypatch.delenv("POKEMON_SAV_PATH", raising=False)
    agent = make_agent()
    with patch.object(agent, "press") as press, patch.object(agent, "state") as state:
        assert agent._autoplay_continue_save() == 0
    press.assert_not_called()
    state.assert_not_called()


def test_continue_boot_skips_when_already_in_overworld(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    state = _pregame_state(game_started=True, player_name="BLUE", money=3000, party_count=1)
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press:
        assert agent._autoplay_continue_save() == 0
    press.assert_not_called()
    assert agent._continue_boot_done is True


def test_continue_boot_skips_fire_red(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    state = _pregame_state(rom="pokefirered.gba")
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press:
        assert agent._autoplay_continue_save() == 0
    press.assert_not_called()


def test_continue_boot_selects_continue_and_never_presses_down(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    sim = {"phase": "title", "tick": 0, "cursor": 0}
    presses: list[str] = []

    def fake_state() -> dict:
        if sim["phase"] == "title":
            return _pregame_state(screen=f"title-{sim['tick']}")
        if sim["phase"] == "menu":
            return _pregame_state(
                player_name="BLUE",
                money=3000,
                party_count=1,
                play_time="1:23",
                menu_state=sim["cursor"],
                screen="menu",
            )
        if sim["phase"] == "info":
            return _pregame_state(
                player_name="BLUE",
                money=3000,
                party_count=1,
                play_time="1:23",
                menu_state=0,
                screen="info",
            )
        return _pregame_state(
            game_started=True,
            player_name="BLUE",
            money=3000,
            party_count=1,
            screen="overworld",
        )

    def fake_press(button: str) -> None:
        presses.append(button)
        if sim["phase"] == "title" and button in {"START", "A"}:
            sim["phase"] = "menu"
        elif sim["phase"] == "menu" and button == "DOWN":
            sim["cursor"] = 1
            sim["phase"] = "new_game_highlighted"
        elif sim["phase"] == "menu" and button == "A" and sim["cursor"] == 0:
            sim["phase"] = "info"
        elif sim["phase"] == "info" and button == "A":
            sim["phase"] = "overworld"

    def fake_sequence(steps: list) -> None:
        sim["tick"] += 1

    with patch.object(agent, "state", side_effect=fake_state), \
         patch.object(agent, "press", side_effect=fake_press), \
         patch.object(agent, "sequence", side_effect=fake_sequence), \
         patch.object(agent, "emit") as emit, \
         patch.object(agent, "should_stop", return_value=False):
        rounds = agent._autoplay_continue_save()

    assert rounds >= 3
    assert "DOWN" not in presses
    assert presses[0] == "START"
    assert presses[1:] == ["A", "A"]
    assert sim["phase"] == "overworld"
    assert sum(call.args[0] == "lifecycle" for call in emit.call_args_list) == 1
    assert emit.call_args.args[1]["status"] == "continue_save_autoplay"
    assert emit.call_args.args[1]["entered"] is True


def test_continue_boot_moves_cursor_up_onto_continue(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    sim = {"phase": "menu", "cursor": 1}
    presses: list[str] = []

    def fake_state() -> dict:
        started = sim["phase"] == "overworld"
        return _pregame_state(
            game_started=started,
            player_name="BLUE",
            money=3000,
            party_count=1,
            menu_state=0 if started else sim["cursor"],
            screen="overworld" if started else "menu",
        )

    def fake_press(button: str) -> None:
        presses.append(button)
        if button == "UP" and sim["cursor"] > 0:
            sim["cursor"] -= 1
        elif button == "A" and sim["phase"] == "menu" and sim["cursor"] == 0:
            sim["phase"] = "info"
        elif button == "A" and sim["phase"] == "info":
            sim["phase"] = "overworld"
        elif button == "DOWN":
            sim["cursor"] += 1

    with patch.object(agent, "state", side_effect=fake_state), \
         patch.object(agent, "press", side_effect=fake_press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False):
        agent._autoplay_continue_save()

    assert presses[0] == "UP"
    assert "DOWN" not in presses
    assert "A" in presses
    assert sim["phase"] == "overworld"


def test_continue_boot_does_not_confirm_menu_without_restored_save(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    presses: list[str] = []
    # Static pre-game screen, debug name still NINTEN: NEW GAME menu, no save.
    state = _pregame_state(screen="new-game-menu")

    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press", side_effect=lambda button: presses.append(button)), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False):
        agent._autoplay_continue_save()

    assert presses == []
    assert "A" not in presses
    assert "START" not in presses
    assert "DOWN" not in presses


def test_continue_boot_does_not_press_a_when_cursor_unknown(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    state = _pregame_state(
        player_name="BLUE",
        money=3000,
        party_count=1,
        menu_state=None,
        screen="menu",
    )
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "sequence"), \
         patch.object(agent, "should_stop", return_value=False):
        agent._autoplay_continue_save()
    press.assert_not_called()


def test_play_one_turn_holds_model_while_save_menu_is_open(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    with patch.object(agent, "_recover_lab_softlock", return_value=False), \
         patch.object(agent, "_step_off_frlg_pallet_door", return_value=False), \
         patch.object(agent, "_advance_frlg_oak_scene", return_value=False), \
         patch.object(agent, "_finish_frlg_lab_departure", return_value=False), \
         patch.object(agent, "_enter_frlg_route1_from_pallet", return_value=False), \
         patch.object(agent, "_autoplay_continue_save", return_value=2) as boot, \
         patch.object(agent, "_status", return_value={"game_started": False}), \
         patch.object(agent, "state", return_value={"rom": {"filename": "pokeblue.gb"}}), \
         patch.object(agent._llm, "chat") as chat:
        assert agent._play_one_turn() is True
    boot.assert_called_once()
    chat.assert_not_called()


def test_continue_boot_skips_when_save_stem_does_not_match_rom(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    state = _pregame_state(rom="pokered.gb", screen="new-game-menu")
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press:
        assert agent._autoplay_continue_save() == 0
    press.assert_not_called()


def test_mismatched_save_does_not_hold_the_model(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    with patch.object(agent, "_recover_lab_softlock", return_value=False), \
         patch.object(agent, "_step_off_frlg_pallet_door", return_value=False), \
         patch.object(agent, "_advance_frlg_oak_scene", return_value=False), \
         patch.object(agent, "_finish_frlg_lab_departure", return_value=False), \
         patch.object(agent, "_enter_frlg_route1_from_pallet", return_value=False), \
         patch.object(agent, "_autoplay_continue_save", return_value=0), \
         patch.object(agent, "_status", return_value={"game_started": False}), \
         patch.object(agent, "state", return_value={"rom": {"filename": "pokered.gb"}, "pokemon": {}}), \
         patch.object(agent, "_autoplay_cutscene", return_value=0), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "take_steering", return_value=[]), \
         patch.object(agent, "_update_world"), \
         patch.object(agent, "_observation_text", return_value="obs"), \
         patch.object(agent, "_circuit_breaker", return_value=False), \
         patch.object(agent, "screenshot_bytes", return_value=b"png"), \
         patch.object(agent, "emit"), \
         patch.object(agent, "_write_overlay_status"), \
         patch.object(agent, "_observation_brief", return_value="brief"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent._llm, "chat", side_effect=LLMCancelledError("stop")) as chat:
        agent._play_one_turn()
    chat.assert_called()


def test_continue_boot_ignores_party_menu_after_overworld(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    agent = make_agent()
    agent._continue_boot_done = True
    # Party menu disables sprites, so game_started reads false even in-game.
    state = _pregame_state(
        player_name="BLUE",
        money=3000,
        party_count=1,
        menu_state=0,
        screen="party-menu",
    )
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press:
        assert agent._autoplay_continue_save() == 0
    press.assert_not_called()


def _safe_overworld_pokemon(**overrides):
    pokemon = {
        "joy_ignore": 0,
        "status_flags5": 0,
        "in_battle": 0,
        "font_loaded": 0,
        "walk_counter": 0,
        "sprites_enabled": 1,
        "status_flags3": 0,
        "status_flags4": 0,
        "status_flags6": 0x01,
        "status_flags7": 0,
        "movement_flags": 0,
        "window_y": 0x90,
        "menu_state": 0,
        "max_menu_item": 0,
        "top_menu_x": 0,
        "top_menu_y": 0,
        "x": 5,
        "y": 6,
        "party_count": 1,
    }
    pokemon.update(overrides)
    return pokemon


def _safe_overworld_state(**pokemon_overrides):
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": _safe_overworld_pokemon(**pokemon_overrides),
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 12,
            "map_name": "Route 1",
            "badges": [],
            "party": [{"nickname": "SQUIRTLE", "level": 8, "hp": 20, "max_hp": 24}],
        },
        "sram": {"valid": True, "checksum": 17, "fingerprint": "before-save"},
    }


class FakeIngameSaveGame:
    """Minimal Gen 1 START/SAVE/YES machine driven by the same RAM labels."""

    def __init__(
        self,
        *,
        has_dex: bool = False,
        start_cursor: int = 0,
        yes_cursor: int = 0,
        start_menu_opens: bool = True,
        broken_start_menu: bool = False,
        sram_changes: bool = True,
        second_yes_prompt: bool = False,
        door_lock_frames: int = 0,
        ignored_starts: int = 0,
        ignore_input_counter: int = 0,
        map_id: int = 12,
        map_name: str = "Route 1",
    ) -> None:
        self.has_dex = has_dex
        self.phase = "overworld"
        self.cursor = start_cursor
        self.yes_cursor = yes_cursor
        self.start_menu_opens = start_menu_opens
        self.broken_start_menu = broken_start_menu
        self.sram_changes = sram_changes
        self.second_yes_prompt = second_yes_prompt
        self.door_lock_frames = door_lock_frames
        self.ignored_starts = ignored_starts
        self.ignore_input_counter = ignore_input_counter
        self.map_id = map_id
        self.map_name = map_name
        self.yes_prompts_seen = 0
        self.fingerprint = "before-save"
        self.presses: list[str] = []
        self.badges: list[str] = []
        self.dialogue = False
        self.sram_valid = True

    def _save_index(self) -> int:
        return 4 if self.has_dex else 3

    def _max_item(self) -> int:
        return 7 if self.has_dex else 6

    def state(self) -> dict:
        if self.phase == "overworld":
            payload = _safe_overworld_state()
            payload["status"]["badges"] = list(self.badges)
            payload["status"]["map_id"] = self.map_id
            payload["status"]["map_name"] = self.map_name
            payload["sram"] = {
                "valid": self.sram_valid,
                "checksum": 17,
                "fingerprint": self.fingerprint,
            }
            if self.dialogue:
                payload["pokemon"]["joy_ignore"] = 0xFF
                payload["pokemon"]["font_loaded"] = 1
                payload["pokemon"]["window_y"] = 0x70
            elif self.door_lock_frames > 0:
                # WarpFound2 has already written the new map id. joy_ignore is
                # clear in the gap before PlayerStepOutFromDoor, but START is
                # still ignored while BIT_STANDING_ON_DOOR is set.
                payload["pokemon"]["movement_flags"] = BIT_STANDING_ON_DOOR
            payload["pokemon"]["ignore_input_counter"] = self.ignore_input_counter
            return payload
        pokemon = _safe_overworld_pokemon(
            font_loaded=1,
            sprites_enabled=0,
            window_y=0x70,
            menu_state=self.cursor if self.phase == "start" else self.yes_cursor,
            max_menu_item=(2 if self.broken_start_menu else self._max_item()) if self.phase == "start" else 1,
            top_menu_x=0x0B if self.phase == "start" else 0x01,
            top_menu_y=0x02 if self.phase == "start" else 0x08,
        )
        if self.phase == "saved_text":
            pokemon["max_menu_item"] = 0
            pokemon["menu_state"] = 0
        pokemon["ignore_input_counter"] = self.ignore_input_counter
        return {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": pokemon,
            "status": {
                "game_started": True,
                "battle": None,
                "map_id": self.map_id,
                "map_name": self.map_name,
                "badges": list(self.badges),
                "party": [{"nickname": "SQUIRTLE", "level": 8, "hp": 20, "max_hp": 24}],
            },
            "sram": {
                "valid": self.sram_valid,
                "checksum": 17,
                "fingerprint": self.fingerprint,
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.phase == "overworld":
            if self.dialogue and button in {"A", "B"}:
                self.dialogue = False
                return
            if button == "START":
                if self.door_lock_frames > 0:
                    return
                if self.ignored_starts > 0:
                    self.ignored_starts -= 1
                    return
                if self.start_menu_opens:
                    self.phase = "start"
                return
        if self.phase == "start":
            if button == "DOWN":
                self.cursor = min(self.cursor + 1, self._max_item() - 1)
            elif button == "UP":
                self.cursor = max(self.cursor - 1, 0)
            elif button == "A" and self.cursor == self._save_index():
                self.phase = "save_prompt"
                self.yes_prompts_seen = 1
            elif button in {"B", "START"}:
                self.phase = "overworld"
            return
        if self.phase == "save_prompt":
            if button == "UP":
                self.yes_cursor = 0
            elif button == "DOWN":
                self.yes_cursor = 1
            elif button == "A" and self.yes_cursor == 0:
                if self.second_yes_prompt and self.yes_prompts_seen == 1:
                    self.yes_prompts_seen = 2
                    self.yes_cursor = 0
                    return
                self.phase = "saved_text"
                if self.sram_changes:
                    self.fingerprint = "after-save"
            elif button == "B":
                self.phase = "start"
            return
        if self.phase == "saved_text" and button in {"A", "B"}:
            self.phase = "overworld"

    def sequence(self, steps: list) -> None:
        frames = 0
        for step in steps:
            if isinstance(step, dict) and step.get("type") == "wait":
                frames += int(step.get("frames") or 0)
        if frames and self.door_lock_frames > 0:
            self.door_lock_frames = max(0, self.door_lock_frames - frames)
        # pret CountDownIgnoreInputBitReset: decrement every frame, wrap 0 to $FF.
        for _ in range(frames):
            if self.ignore_input_counter == 0:
                self.ignore_input_counter = 0xFF
            else:
                self.ignore_input_counter -= 1


def _run_save(agent: GymAgent, game: FakeIngameSaveGame) -> bool:
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        return agent._autoplay_ingame_save()


def test_default_ingame_save_interval_is_thirty_minutes(monkeypatch) -> None:
    monkeypatch.delenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", raising=False)
    assert DEFAULT_INGAME_SAVE_INTERVAL_SEC == 1800.0
    assert make_agent()._ingame_save_interval_sec() == 1800.0


def test_safe_gating_allows_free_overworld() -> None:
    agent = make_agent()
    safe, reason = agent._safe_to_ingame_save(_safe_overworld_state())
    assert safe is True
    assert reason == "ok"


def test_safe_gating_blocks_battle_text_warp_and_missing_labels() -> None:
    agent = make_agent()
    battle = _safe_overworld_state()
    battle["status"]["battle"] = {"kind": "wild"}
    assert agent._safe_to_ingame_save(battle) == (False, "in_battle")

    text = _safe_overworld_state(font_loaded=1, window_y=0x70)
    assert agent._safe_to_ingame_save(text)[0] is False

    warp = _safe_overworld_state(status_flags6=0x01 | 0x08)
    assert agent._safe_to_ingame_save(warp) == (False, "mid_warp")

    locked = _safe_overworld_state(joy_ignore=0xFF)
    assert agent._safe_to_ingame_save(locked) == (False, "joy_ignore")

    missing = _safe_overworld_state()
    missing["pokemon"]["window_y"] = None
    assert agent._safe_to_ingame_save(missing) == (False, "missing_ram_labels")

    door = _safe_overworld_state(movement_flags=BIT_STANDING_ON_DOOR)
    assert agent._safe_to_ingame_save(door) == (False, "mid_warp")

    # pret CountDownIgnoreInputBitReset wraps this byte during free roam.
    wrapping = _safe_overworld_state(ignore_input_counter=255)
    assert agent._safe_to_ingame_save(wrapping) == (True, "ok")

    joypad_locked = _safe_overworld_state(status_flags5=1 << 5, ignore_input_counter=30)
    assert agent._safe_to_ingame_save(joypad_locked) == (False, "scripted_movement")


def test_start_menu_save_index_both_layouts() -> None:
    agent = make_agent()
    no_dex = _safe_overworld_pokemon(top_menu_x=0x0B, top_menu_y=0x02, max_menu_item=6)
    with_dex = _safe_overworld_pokemon(top_menu_x=0x0B, top_menu_y=0x02, max_menu_item=7)
    assert agent._start_menu_save_index(no_dex) == 3
    assert agent._start_menu_save_index(with_dex) == 4
    assert agent._start_menu_save_index(_safe_overworld_pokemon(max_menu_item=6)) is None


def test_pret_start_menu_and_yes_no_ram_from_pokeblue_labels(tmp_path) -> None:
    """Drive the real detector from pret DrawStartMenu / SaveTheGame_YesOrNo RAM.

    pokeblue.sym addresses (bank 00):
      wTopMenuItemY $CC24, wTopMenuItemX $CC25, wCurrentMenuItem $CC26, wMaxMenuItem $CC28
    DrawStartMenu stores X=$0B, Y=$02, and wMaxMenuItem as the item count:
    6 without EVENT_GOT_POKEDEX (SAVE cursor 3) and 7 with it (SAVE cursor 4).
    SaveTheGame_YesOrNo uses hlcoord 0,7 / lb bc, 8, 1, so the YES/NO box is
    X=$01, Y=$08, wMaxMenuItem=1, YES cursor 0.
    """
    assert (START_MENU_TOP_X, START_MENU_TOP_Y) == (0x0B, 0x02)
    assert (START_MENU_MAX_NO_DEX, START_MENU_SAVE_NO_DEX) == (6, 3)
    assert (START_MENU_MAX_DEX, START_MENU_SAVE_DEX) == (7, 4)
    assert (YES_NO_TOP_X, YES_NO_TOP_Y, YES_NO_MAX_MENU_ITEM) == (0x01, 0x08, 1)

    sym = tmp_path / "pokeblue.sym"
    sym.write_text(
        "\n".join(
            [
                "00:cc24 wTopMenuItemY",
                "00:cc25 wTopMenuItemX",
                "00:cc26 wCurrentMenuItem",
                "00:cc28 wMaxMenuItem",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    symbols = parse_sym_file(sym)
    agent = make_agent()

    def labels_for(top_y: int, top_x: int, cursor: int, max_item: int) -> dict:
        memory = {0xCC24: top_y, 0xCC25: top_x, 0xCC26: cursor, 0xCC28: max_item}
        return read_pokemon_labels(symbols, lambda address: memory[address])

    no_dex = labels_for(0x02, 0x0B, 0, 6)
    with_dex = labels_for(0x02, 0x0B, 0, 7)
    yes_no = labels_for(0x08, 0x01, 0, 1)
    assert agent._start_menu_save_index(no_dex) == 3
    assert agent._start_menu_save_index(with_dex) == 4
    assert agent._yes_no_menu_open(yes_no) is True
    assert agent._yes_no_menu_open(with_dex) is False
    # Last-index values (5 / 6) are what DisplayStartMenu uses for wrap, not wMaxMenuItem.
    assert agent._start_menu_save_index(labels_for(0x02, 0x0B, 0, 5)) is None
    assert agent._start_menu_save_index(labels_for(0x02, 0x0B, 0, 8)) is None


def test_ingame_save_navigates_menu_without_pokedex(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=False, start_cursor=0)
    assert _run_save(agent, game) is True
    assert game.phase == "overworld"
    assert game.fingerprint == "after-save"
    assert game.presses[0] == "START"
    assert "DOWN" in game.presses
    assert game.presses.count("A") >= 2


def test_ingame_save_navigates_menu_with_pokedex(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=True, start_cursor=1)
    assert _run_save(agent, game) is True
    assert game.phase == "overworld"
    # SAVE is item 4 with the Pokédex; cursor started on 1 so it must walk down.
    assert game.presses.count("DOWN") >= 3


def test_ingame_save_moves_yes_cursor_off_no(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=False, start_cursor=3, yes_cursor=1)
    assert _run_save(agent, game) is True
    assert "UP" in game.presses
    assert game.fingerprint == "after-save"


def test_ingame_save_confirms_second_overwrite_prompt(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=False, start_cursor=3, second_yes_prompt=True)
    assert _run_save(agent, game) is True
    assert game.yes_prompts_seen == 2
    assert game.fingerprint == "after-save"


def test_ingame_save_fails_when_sram_unchanged_and_backs_out(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=False, start_cursor=3, sram_changes=False)
    emitted: list[dict] = []
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit", side_effect=lambda _t, payload: emitted.append(payload)), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        assert agent._autoplay_ingame_save() is False
    assert game.phase == "overworld"
    assert any(item.get("result") == "failed" and item.get("reason") == "sram_unchanged" for item in emitted)


def test_ingame_save_backs_out_when_start_menu_missing(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(broken_start_menu=True)
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        assert agent._autoplay_ingame_save() is False
    assert "START" in game.presses
    assert "B" in game.presses
    assert game.phase == "overworld"


def test_ingame_save_waits_for_interval(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.delenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", raising=False)
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        assert agent._autoplay_ingame_save() is False
    assert game.presses == []
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0 + 1799.0):
        assert agent._autoplay_ingame_save() is False
    assert game.presses == []


def test_ingame_save_disabled_at_zero(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "0")
    agent = make_agent()
    game = FakeIngameSaveGame()
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press") as press:
        assert agent._autoplay_ingame_save() is False
    press.assert_not_called()


def test_ingame_save_skipped_without_matching_save(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    state = _safe_overworld_state()
    state["rom"] = {"filename": "pokered.gb"}
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", return_value=state), \
         patch.object(agent, "press") as press, \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        assert agent._autoplay_ingame_save() is False
    press.assert_not_called()


def test_ingame_save_skipped_without_sav_path(monkeypatch) -> None:
    monkeypatch.delenv("POKEMON_SAV_PATH", raising=False)
    agent = make_agent()
    with patch.object(agent, "press") as press, patch.object(agent, "state") as state:
        assert agent._autoplay_ingame_save() is False
    press.assert_not_called()
    state.assert_not_called()


def test_observation_says_saving_is_automatic(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.delenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", raising=False)
    agent = make_agent()
    status = {"map_id": 12, "map_name": "Route 1", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"rom": {"filename": "pokeblue.gb"}, "pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status)
    assert AUTO_SAVE_HINT in text
    assert SAVE_MENU_HINT in text


def test_observation_omits_autosave_hint_when_disabled(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "0")
    agent = make_agent()
    status = {"map_id": 12, "map_name": "Route 1", "party": [], "badges": [], "money": 0}
    with patch.object(agent, "state", return_value={"rom": {"filename": "pokeblue.gb"}, "pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status)
    assert AUTO_SAVE_HINT not in text
    assert SAVE_MENU_HINT in text


def test_badge_and_pokecenter_request_a_save(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    first = _safe_overworld_state()
    agent._update_ingame_save_triggers(first["status"])
    assert agent._pending_event_save is False
    badge = dict(first["status"])
    badge["badges"] = ["Boulder"]
    agent._update_ingame_save_triggers(badge)
    assert agent._pending_event_save is True
    agent._pending_event_save = False
    center = dict(badge)
    center["map_id"] = 41
    center["map_name"] = "Viridian Pokecenter"
    agent._update_ingame_save_triggers(center)
    assert agent._pending_event_save is True


def test_ingame_save_skipped_when_sram_invalid(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)
    game.sram_valid = False
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press") as press, \
         patch.object(agent, "emit"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        assert agent._autoplay_ingame_save() is False
    press.assert_not_called()
    assert game.phase == "overworld"
    assert game.fingerprint == "before-save"


def test_boulder_badge_saves_before_journey_complete(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    monkeypatch.setenv("POKEMON_STOP_AFTER_BADGE", "1")
    monkeypatch.delenv("POKEMON_MAX_TURNS", raising=False)
    monkeypatch.delenv("POKEMON_STALL_TURNS", raising=False)
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)

    class _Journey:
        def __init__(self) -> None:
            self.complete = False
            self.state = SimpleNamespace(reached=[])
            self.config = SimpleNamespace(budget_usd=999.0)
            self.milestones: list = []

        def note_status(self, _status) -> None:
            return None

        def current_milestone(self, _status=None):
            if self.complete:
                return None
            return type("M", (), {"label": "Beat Brock — Boulder Badge", "key": "boulder-badge"})()

        def observe(self, status, _cost):
            if "Boulder" in (status.get("badges") or []):
                self.complete = True
                self.state.reached = ["boulder-badge"]
            return {"rolled_back": False, "over_budget": False}

    journey = _Journey()
    agent._meta = journey  # type: ignore[assignment]
    # Baseline badges as they would be after earlier overworld turns.
    agent._last_save_badges = ()
    agent._last_save_map_id = 12
    agent._ingame_save_clock = 100.0

    def award_boulder() -> bool:
        game.badges = ["Boulder"]
        game.dialogue = True
        return True

    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent, "_play_one_turn", side_effect=award_boulder), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        agent.run()

    assert journey.complete is True
    assert "A" in game.presses
    assert "START" in game.presses
    assert game.fingerprint == "after-save"
    assert game.phase == "overworld"


def test_boulder_badge_continues_and_advances_objective(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    monkeypatch.delenv("POKEMON_STOP_AFTER_BADGE", raising=False)
    monkeypatch.delenv("POKEMON_MAX_TURNS", raising=False)
    monkeypatch.delenv("POKEMON_STALL_TURNS", raising=False)
    agent = make_agent()
    agent._meta._save = lambda _name: None
    game = FakeIngameSaveGame(start_cursor=3)
    agent._last_save_badges = ()
    agent._last_save_map_id = 12
    agent._ingame_save_clock = 100.0
    turns = {"n": 0}
    lifecycle: list[str] = []

    def award_boulder() -> bool:
        turns["n"] += 1
        if turns["n"] == 1:
            game.badges = ["Boulder"]
        return True

    def emit(event_type: str, payload: dict, **_kwargs) -> None:
        if event_type == "lifecycle":
            lifecycle.append(str(payload.get("status")))

    agent._meta._emit = emit

    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit", side_effect=emit), \
         patch.object(agent, "should_stop", side_effect=lambda: turns["n"] >= 2), \
         patch.object(agent, "_play_one_turn", side_effect=award_boulder), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        agent.run()

    assert turns["n"] == 2
    assert "all_milestones_complete" not in lifecycle
    current = agent._meta.current_milestone(game.state()["status"])
    assert current is not None and current.key == "cascade-badge"
    goal = agent._meta.goal(game.state()["status"])
    assert "Cascade Badge" in goal
    assert "Cerulean" in goal
    assert "START" in game.presses
    assert game.fingerprint == "after-save"


def test_pokecenter_entry_waits_out_door_then_saves_with_pokedex(monkeypatch) -> None:
    """Event save on Viridian Pokecenter entry must wait out the door walk.

    pret WarpFound2 writes wCurMap as soon as the warp is taken, which is when
    goto returns. START pressed then is ignored while BIT_STANDING_ON_DOOR is
    set. The player already has the Pokédex, so the START menu has 7 items.
    """
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(
        has_dex=True,
        start_cursor=0,
        door_lock_frames=60,
        map_id=41,
        map_name="Viridian Pokecenter",
    )
    agent._last_save_map_id = 12
    agent._last_save_badges = ()
    agent._ingame_save_clock = 100.0
    emitted: list[dict] = []
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit", side_effect=lambda _t, payload: emitted.append(payload)), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        assert agent._autoplay_ingame_save() is True
    assert game.door_lock_frames == 0
    assert game.phase == "overworld"
    assert game.fingerprint == "after-save"
    assert game.presses[0] == "START"
    assert game.presses.count("DOWN") >= 4
    assert any(item.get("result") == "saved" and item.get("trigger") == "event" for item in emitted)


def test_pokecenter_save_succeeds_while_ignore_input_counter_wraps(monkeypatch) -> None:
    """Free-roam wIgnoreInputCounter must not block a save after the door unlocks.

    pret CountDownIgnoreInputBitReset decrements the byte every frame and wraps
    0 to $FF. A 30-frame poll from 255 stays odd, so a zero-check never sees
    an idle overworld even after BIT_STANDING_ON_DOOR clears.
    """
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(
        has_dex=True,
        start_cursor=0,
        door_lock_frames=60,
        ignore_input_counter=255,
        map_id=41,
        map_name="Viridian Pokecenter",
    )
    agent._last_save_map_id = 12
    agent._last_save_badges = ()
    agent._ingame_save_clock = 100.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        assert agent._autoplay_ingame_save() is True
    assert game.door_lock_frames == 0
    assert game.ignore_input_counter != 0
    assert game.phase == "overworld"
    assert game.fingerprint == "after-save"
    assert game.presses[0] == "START"


def test_ingame_save_retries_when_first_start_is_ignored(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=True, start_cursor=1, ignored_starts=1)
    assert _run_save(agent, game) is True
    assert game.presses.count("START") >= 2
    assert game.fingerprint == "after-save"
    assert game.phase == "overworld"


def test_failed_save_reports_menu_ram_and_backs_out(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=True, broken_start_menu=True)
    emitted: list[dict] = []
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit", side_effect=lambda _t, payload: emitted.append(payload)), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        assert agent._autoplay_ingame_save() is False
    failed = [item for item in emitted if item.get("result") == "failed"]
    assert failed
    assert failed[-1]["reason"] == "start_menu_not_found"
    assert failed[-1]["top_menu_x"] == 0x0B
    assert failed[-1]["top_menu_y"] == 0x02
    assert failed[-1]["max_menu_item"] == 2
    assert failed[-1]["control_restored"] is True
    assert "B" in game.presses
    assert game.phase == "overworld"


def test_failed_save_retries_later_instead_of_dropping_the_event(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(
        has_dex=True,
        start_menu_opens=False,
        map_id=41,
        map_name="Viridian Pokecenter",
    )
    agent._last_save_map_id = 12
    agent._last_save_badges = ()
    agent._ingame_save_clock = 100.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=100.0):
        assert agent._autoplay_ingame_save() is False
        assert agent._pending_event_save is True
        game.start_menu_opens = True
        game.presses.clear()
        assert agent._autoplay_ingame_save() is True
    assert game.fingerprint == "after-save"
    assert game.phase == "overworld"
    assert agent._pending_event_save is False


def test_successful_ingame_save_persists_unix_time(monkeypatch, tmp_path) -> None:
    path = tmp_path / "pokeblue.sav.memory.json"
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(path))
    monkeypatch.setenv("POKEMON_SAV_PATH", str(tmp_path / "pokeblue.sav"))
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    agent._durable_memory_applied = True
    game = FakeIngameSaveGame(start_cursor=3)
    before = 1_700_000_000.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent, "_status", side_effect=lambda: game.state()["status"]), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0), \
         patch("harness.examples.gym_agent.time.time", return_value=before):
        agent._ingame_save_clock = 0.0
        assert agent._autoplay_ingame_save() is True
    assert agent._last_ingame_save_unix == before
    history = agent.serialize_history()
    assert history["last_ingame_save_unix"] == before
    saved = durable_payload(
        history,
        identity=identity_from_status(
            {"player_name": "BLUE", "player_id": 42, "play_time": "3:10"},
            "pokeblue.gb",
        ),
        goal="Reach Route 5",
    )
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["last_ingame_save_unix"] == before
    restored = make_agent()
    restored.restore_history(history_from_payload(saved))
    assert restored._last_ingame_save_unix == before


def test_ingame_save_after_restart_uses_persisted_time(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)
    now = 1_700_003_000.0
    agent.restore_history({"last_ingame_save_unix": now - 2700.0, "notes": ""})
    events: list[dict] = []
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit", side_effect=lambda kind, payload, **_: events.append(payload)), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent, "_status", side_effect=lambda: game.state()["status"]), \
         patch.object(agent, "_commit_durable_memory"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=50.0), \
         patch("harness.examples.gym_agent.time.time", return_value=now):
        assert agent._ingame_save_clock is None
        assert agent._autoplay_ingame_save() is True
    assert any(
        payload.get("status") == "ingame_save"
        and payload.get("result") == "scheduled"
        and payload.get("reason") == "overdue"
        and payload.get("source") == "memory"
        for payload in events
    )


def test_ingame_save_after_restart_waits_out_remaining_interval(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)
    now = 1_700_000_600.0
    agent.restore_history({"last_ingame_save_unix": now - 600.0, "notes": ""})
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=50.0), \
         patch("harness.examples.gym_agent.time.time", return_value=now):
        assert agent._autoplay_ingame_save() is False
    assert game.presses == []
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "emit"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=50.0 + 1199.0), \
         patch("harness.examples.gym_agent.time.time", return_value=now + 1199.0):
        assert agent._autoplay_ingame_save() is False
    assert game.presses == []


def test_ingame_save_uses_sav_mtime_when_memory_has_no_timestamp(monkeypatch, tmp_path) -> None:
    sav = tmp_path / "pokeblue.sav"
    sav.write_bytes(b"save")
    old = 1_700_000_000.0
    os.utime(sav, (old, old))
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "1800")
    agent = make_agent()
    game = FakeIngameSaveGame(start_cursor=3)
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "emit"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent, "_commit_durable_memory"), \
         patch("harness.examples.gym_agent.time.monotonic", return_value=50.0), \
         patch("harness.examples.gym_agent.time.time", return_value=old + 2000.0):
        assert agent._last_ingame_save_unix is None
        assert agent._autoplay_ingame_save() is True


def test_move_tool_does_not_run_ingame_save(monkeypatch) -> None:
    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    monkeypatch.setenv("POKEMON_INGAME_SAVE_INTERVAL_SEC", "30")
    agent = make_agent()
    game = FakeIngameSaveGame(has_dex=True, start_cursor=0)
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=game.state), \
         patch.object(agent, "press", side_effect=game.press), \
         patch.object(agent, "sequence", side_effect=game.sequence), \
         patch.object(agent, "_status", side_effect=lambda: game.state()["status"]), \
         patch.object(agent, "_run_ingame_save") as save, \
         patch("harness.examples.gym_agent.time.monotonic", return_value=10_000.0):
        agent._tool_move("UP", 1)
    save.assert_not_called()
    assert "START" not in game.presses


def _live_state(map_id: int, map_name: str, x: int, y: int, **status_extra):
    status = {
        "game_started": True,
        "battle": None,
        "map_id": map_id,
        "map_name": map_name,
        "party": [],
        "badges": [],
        "money": 0,
        "exits": [],
        "connections": {},
    }
    status.update(status_extra)
    return {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"x": x, "y": y, "joy_ignore": 0, "status_flags5": 0},
        "status": status,
    }


def test_observation_brief_does_not_mix_stale_map_with_live_coords() -> None:
    """After a warp, history must not pair the old map name with the new tile."""
    agent = make_agent()
    stale = {"map_id": 41, "map_name": "Viridian Pokecenter", "battle": None}
    live = _live_state(1, "Viridian City", 23, 26)
    with patch.object(agent, "state", return_value=live):
        brief = agent._observation_brief(stale)
    assert brief == "Viridian City (23,26)"
    assert "Pokecenter" not in brief


def test_press_reports_map_change_after_exit_mat() -> None:
    agent = make_agent()
    live = _live_state(
        41,
        "Viridian Pokecenter",
        3,
        7,
        exits=[{"x": 3, "y": 7, "to": "outside"}, {"x": 4, "y": 7, "to": "outside"}],
    )

    def fake_press(button: str) -> None:
        if button == "DOWN":
            live["status"] = {
                **live["status"],
                "map_id": 1,
                "map_name": "Viridian City",
            }
            live["pokemon"] = {"x": 23, "y": 26, "joy_ignore": 0, "status_flags5": 0}

    with patch.object(agent, "state", side_effect=lambda: live), \
         patch.object(agent, "press", side_effect=fake_press), \
         patch.object(agent, "sequence"):
        result = agent._tool_press(["DOWN"])
    assert result["entered_new_map"] is True
    assert result["position"] == {
        "x": 23,
        "y": 26,
        "map": 1,
        "map_name": "Viridian City",
    }


def test_press_forgets_wall_on_destination_map_after_warp() -> None:
    """A press sequence that warps must heal walls on the map of each step."""
    agent = make_agent()
    agent._walls[41] = {"23,26,LEFT"}
    agent._walls[1] = {"23,26,LEFT"}
    live = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": 3,
            "y": 7,
            "joy_ignore": 0,
            "status_flags5": 0,
            "status_flags7": 0,
            "font_loaded": 0,
            "window_y": 0x90,
            "facing": 0x00,
        },
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 41,
            "map_name": "Viridian Pokecenter",
            "exits": [{"x": 3, "y": 7, "to": "outside"}],
        },
    }

    def fake_press(button: str) -> None:
        pokemon = live["pokemon"]
        if live["status"]["map_id"] == 41 and button == "DOWN":
            live["status"] = {
                **live["status"],
                "map_id": 1,
                "map_name": "Viridian City",
            }
            live["pokemon"] = {**pokemon, "x": 23, "y": 26, "facing": 0x00}
            return
        if live["status"]["map_id"] == 1 and button == "LEFT":
            live["pokemon"] = {**pokemon, "x": 22, "facing": 0x08}

    with patch.object(agent, "state", side_effect=lambda: live), \
         patch.object(agent, "press", side_effect=fake_press), \
         patch.object(agent, "sequence"):
        result = agent._tool_press(["DOWN", "LEFT"])

    assert result["entered_new_map"] is True
    assert result["position"]["x"] == 22
    assert result["position"]["map"] == 1
    assert "23,26,LEFT" in agent._walls[41]
    assert "23,26,LEFT" not in agent._walls.get(1, set())


def _goto_response() -> LLMResponse:
    tool_call = SimpleNamespace(
        id="call-goto",
        function=SimpleNamespace(name="goto", arguments='{"x":3,"y":7}'),
    )
    raw = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tool_call]))]
    )
    return LLMResponse(
        provider="fake",
        model="fake-model",
        content="",
        reasoning=None,
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        latency_ms=1,
        attempts=1,
        raw_response=raw,
    )


def test_history_after_pokecenter_warp_keeps_live_map_and_tool_outcome() -> None:
    """Cross-turn memory must record the post-warp map and that the map changed.

    The live loop leaves Viridian Pokecenter on the exit mat. The next prompt
    currently remembers `Viridian Pokecenter (23,26)` and only `goto(3,7)`,
    which hides the warp and invents an impossible tile.
    """
    agent = make_agent()
    agent._continue_boot_done = True
    agent._history = [_cached("sys")]
    live = _live_state(
        41,
        "Viridian Pokecenter",
        3,
        7,
        exits=[{"x": 3, "y": 7, "to": "outside"}, {"x": 4, "y": 7, "to": "outside"}],
        story={"got_starter": True, "oaks_parcel": "delivered", "got_pokedex": True},
    )

    def fake_goto(tx: int, ty: int) -> dict:
        live["status"] = {
            **live["status"],
            "map_id": 1,
            "map_name": "Viridian City",
            "exits": [{"x": 23, "y": 25, "to": "Viridian Pokecenter"}],
            "connections": {"north": "Route 2", "south": "Route 1"},
        }
        live["pokemon"] = {"x": 23, "y": 26, "joy_ignore": 0, "status_flags5": 0}
        return {
            "target": {"x": tx, "y": ty},
            "arrived": False,
            "position": {"x": 23, "y": 26, "map": 1, "map_name": "Viridian City"},
            "entered_new_map": True,
            "in_battle": False,
        }

    with patch.object(agent, "_recover_lab_softlock", return_value=False), \
         patch.object(agent, "_step_off_frlg_pallet_door", return_value=False), \
         patch.object(agent, "_advance_frlg_oak_scene", return_value=False), \
         patch.object(agent, "_finish_frlg_lab_departure", return_value=False), \
         patch.object(agent, "_enter_frlg_route1_from_pallet", return_value=False), \
         patch.object(agent, "_autoplay_continue_save", return_value=0), \
         patch.object(agent, "_maybe_restore_durable_memory"), \
         patch.object(agent, "_maybe_commit_boot_snapshot"), \
         patch.object(agent, "_autoplay_cutscene", return_value=0), \
         patch.object(agent, "_autoplay_ingame_save", return_value=False), \
         patch.object(agent, "sequence"), \
         patch.object(agent, "take_steering", return_value=[]), \
         patch.object(agent, "screenshot_bytes", return_value=b"png"), \
         patch.object(agent, "emit"), \
         patch.object(agent, "_write_overlay_status"), \
         patch.object(agent, "should_stop", return_value=False), \
         patch.object(agent, "state", side_effect=lambda: live), \
         patch.object(agent, "_tool_goto", side_effect=fake_goto), \
         patch.object(agent._llm, "chat", return_value=_goto_response()):
        assert agent._play_one_turn() is True

    brief = agent._history[-2]["content"]
    summary = agent._history[-1]["content"]
    if isinstance(summary, list):
        summary = summary[0]["text"]
    assert brief == "Viridian City (23,26)"
    assert "Pokecenter (23,26)" not in brief
    assert "goto" in summary
    assert "Viridian City" in summary
    assert "entered new map" in summary


def test_observation_renders_full_bag_with_quantities() -> None:
    agent = make_agent()
    status = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 1200,
        "bag": [
            {"id": 0x04, "quantity": 5, "name": "Poke Ball", "key_item": False},
            {"id": 0x14, "quantity": 3, "name": "Potion", "key_item": False},
            {"id": 0x50, "quantity": 1, "name": "Ether", "key_item": False},
            {"id": 0x08, "quantity": 12, "name": "Safari Ball", "key_item": True},
            {"id": 0x09, "quantity": 1, "name": "Pokedex", "key_item": True},
        ],
        "pc_item_count": 0,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 29, "y": 19}}):
        text = agent._observation_text(status)
    assert "BAG: Poke Ball x5, Potion x3, Ether x1, Safari Ball x12 (key), Pokedex (key) | PC items: 0" in text
    assert "KEY ITEMS:" not in text


def test_observation_lists_only_occupied_move_slots_with_max_pp() -> None:
    agent = make_agent()
    status = {
        "map_id": 12,
        "map_name": "Route 1",
        "party": [
            {
                "slot": 1,
                "nickname": "BLASTOISE",
                "level": 16,
                "hp": 40,
                "max_hp": 45,
                "status": None,
                "moves": [
                    {"slot": 1, "name": "Tackle", "pp": 30, "max_pp": 35},
                    {"slot": 2, "name": "Tail Whip", "pp": 0, "max_pp": 30},
                ],
            }
        ],
        "badges": [],
        "money": 0,
        "battle": {
            "kind": "wild",
            "enemy_species": "Pidgey",
            "enemy_level": 3,
            "enemy_hp": 12,
            "enemy_max_hp": 14,
            "my": {
                "species": "Blastoise",
                "hp": 40,
                "max_hp": 45,
                "moves": [
                    {"slot": 1, "name": "Tackle", "pp": 30, "max_pp": 35},
                    {"slot": 2, "name": "Tail Whip", "pp": 0, "max_pp": 30},
                ],
            },
        },
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 4, "y": 5}}):
        text = agent._observation_text(status)
    assert "slot 1: Tackle 30/35 PP, slot 2: Tail Whip 0/30 PP" in text
    assert "slot 3:" not in text
    assert "slot 4:" not in text
    assert "moves: slot 1: Tackle 30/35 PP, slot 2: Tail Whip 0/30 PP" in text


def test_observation_empty_bag_differs_from_unreadable_bag() -> None:
    agent = make_agent()
    empty = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
        "bag": [],
        "bag_readable": True,
    }
    missing = {
        "map_id": 1,
        "map_name": "Viridian City",
        "party": [],
        "badges": [],
        "money": 0,
        "bag": [],
        "bag_readable": False,
        "pc_item_count": 2,
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 29, "y": 19}}):
        empty_text = agent._observation_text(empty)
        missing_text = agent._observation_text(missing)
    assert "BAG: empty" in empty_text
    assert "BAG: empty" not in missing_text
    assert "BAG:" not in missing_text
    assert "PC items: 2" in missing_text


def _assistant_content_present(content: object) -> bool:
    if content is None:
        return False
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(_assistant_content_present(chunk) if not isinstance(chunk, dict) else (
            _assistant_content_present(chunk.get("text"))
            or _assistant_content_present(chunk.get("thinking"))
            or (chunk.get("type") not in {None, "text", "thinking"} and bool(chunk))
        ) for chunk in content)
    return bool(str(content).strip())


def _assert_request_messages_are_sendable(messages: list[dict]) -> None:
    pending_tool_ids: set[str] = set()
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            tool_calls = message.get("tool_calls") or []
            assert tool_calls or _assistant_content_present(message.get("content")), message
            pending_tool_ids = {
                str(tc["id"] if isinstance(tc, dict) else tc.id)
                for tc in tool_calls
            }
            continue
        if role == "tool":
            tool_call_id = message.get("tool_call_id")
            assert tool_call_id is not None and str(tool_call_id) in pending_tool_ids, message
            pending_tool_ids.discard(str(tool_call_id))
            continue
        pending_tool_ids = set()
    assert not pending_tool_ids


def _empty_assistant_response(content: str | None) -> LLMResponse:
    raw = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))]
    )
    return LLMResponse(
        provider="fake",
        model="fake-model",
        content="" if content is None else content,
        reasoning=None,
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        latency_ms=1,
        attempts=1,
        raw_response=raw,
    )


def _play_turn_stack(agent: GymAgent, live: dict, chat) -> ExitStack:
    stack = ExitStack()
    for target, kwargs in (
        ("_recover_lab_softlock", {"return_value": False}),
        ("_step_off_frlg_pallet_door", {"return_value": False}),
        ("_advance_frlg_oak_scene", {"return_value": False}),
        ("_finish_frlg_lab_departure", {"return_value": False}),
        ("_enter_frlg_route1_from_pallet", {"return_value": False}),
        ("_autoplay_continue_save", {"return_value": 0}),
        ("_maybe_restore_durable_memory", {}),
        ("_maybe_commit_boot_snapshot", {}),
        ("_autoplay_cutscene", {"return_value": 0}),
        ("_autoplay_ingame_save", {"return_value": False}),
        ("sequence", {}),
        ("take_steering", {"return_value": []}),
        ("screenshot_bytes", {"return_value": b"png"}),
        ("emit", {}),
        ("_write_overlay_status", {}),
        ("should_stop", {"return_value": False}),
        ("state", {"side_effect": lambda: live}),
        ("_status", {"side_effect": lambda: live["status"]}),
        ("_tool_goto", {"return_value": {
            "arrived": True,
            "position": {"x": 3, "y": 7, "map": 38, "map_name": "Red's House 2F"},
        }}),
    ):
        stack.enter_context(patch.object(agent, target, **kwargs))
    stack.enter_context(patch.object(agent._llm, "chat", side_effect=chat))
    return stack


def test_empty_assistant_reply_is_not_resent_on_reprompt() -> None:
    """Mistral rejects assistant messages that have neither content nor tool_calls."""
    agent = make_agent()
    agent._continue_boot_done = True
    agent._history = [_cached("sys")]
    live = _live_state(38, "Red's House 2F", 3, 6)
    calls: list[list[dict]] = []

    def chat(messages: list[dict], **_: object) -> LLMResponse:
        calls.append(copy.deepcopy(messages))
        if len(calls) == 1:
            return _empty_assistant_response("")
        return _goto_response()

    with _play_turn_stack(agent, live, chat):
        assert agent._play_one_turn() is True

    assert len(calls) == 2
    _assert_request_messages_are_sendable(calls[1])
    assert all(
        not (
            message.get("role") == "assistant"
            and not (message.get("tool_calls") or [])
            and not _assistant_content_present(message.get("content"))
        )
        for message in calls[1]
    )


def test_none_content_assistant_reply_is_not_resent_on_reprompt() -> None:
    agent = make_agent()
    agent._continue_boot_done = True
    agent._history = [_cached("sys")]
    live = _live_state(38, "Red's House 2F", 3, 6)
    calls: list[list[dict]] = []

    def chat(messages: list[dict], **_: object) -> LLMResponse:
        calls.append(copy.deepcopy(messages))
        if len(calls) == 1:
            return _empty_assistant_response(None)
        return _goto_response()

    with _play_turn_stack(agent, live, chat):
        assert agent._play_one_turn() is True

    assert len(calls) == 2
    _assert_request_messages_are_sendable(calls[1])


def test_restore_history_drops_empty_assistant_and_orphaned_tool_results() -> None:
    agent = make_agent()
    agent.restore_history({
        "history": [
            _cached("sys"),
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "orphan", "content": "{}"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call-goto",
                    "type": "function",
                    "function": {"name": "goto", "arguments": "{}"},
                }],
            },
            {"role": "tool", "tool_call_id": "call-goto", "content": "{\"arrived\":true}"},
            {"role": "assistant", "content": None},
        ],
        "notes": "",
        "walls": {},
        "meta": {},
    })
    _assert_request_messages_are_sendable(agent._history)
    roles = [message["role"] for message in agent._history]
    assert roles == ["system", "user", "assistant", "tool"]
    assert agent._history[2]["tool_calls"][0]["id"] == "call-goto"
    assert agent._history[3]["tool_call_id"] == "call-goto"


def test_request_sanitizes_empty_assistant_left_in_history_after_trim() -> None:
    agent = make_agent()
    agent._continue_boot_done = True
    history = [_cached("sys")]
    for i in range(MAX_HISTORY_TURNS + 2):
        history.append({"role": "user", "content": f"earlier-{i}"})
        history.append({"role": "assistant", "content": f"goto({i})"})
    history[-1] = {"role": "assistant", "content": ""}
    agent._history = history
    live = _live_state(38, "Red's House 2F", 3, 6)
    calls: list[list[dict]] = []

    def chat(messages: list[dict], **_: object) -> LLMResponse:
        calls.append(copy.deepcopy(messages))
        return _goto_response()

    with _play_turn_stack(agent, live, chat):
        assert agent._play_one_turn() is True

    assert calls
    _assert_request_messages_are_sendable(calls[0])
    _assert_request_messages_are_sendable(agent._history)
    assert len(agent._history) <= 1 + MAX_HISTORY_TURNS * 2


def test_durable_restore_then_request_drops_empty_assistant_left_in_history() -> None:
    agent = make_agent()
    agent._continue_boot_done = True
    agent._history = [
        _cached("sys"),
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": None},
        {"role": "tool", "tool_call_id": "orphan", "content": "{}"},
    ]
    agent.restore_history(history_from_payload({
        "notes": "keep notes",
        "walls": {},
        "world": {},
        "meta": {},
        "history": [{"role": "assistant", "content": ""}],
    }))
    live = _live_state(38, "Red's House 2F", 3, 6)
    calls: list[list[dict]] = []

    def chat(messages: list[dict], **_: object) -> LLMResponse:
        calls.append(copy.deepcopy(messages))
        return _goto_response()

    with _play_turn_stack(agent, live, chat):
        assert agent._play_one_turn() is True

    assert agent._notes == "keep notes"
    assert calls
    _assert_request_messages_are_sendable(calls[0])
    assert all(message.get("role") != "tool" for message in calls[0])


def _truncated_response(content: str = "I should walk north and then") -> LLMResponse:
    raw = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, tool_calls=None),
                finish_reason="length",
            )
        ]
    )
    return LLMResponse(
        provider="fake",
        model="fake-model",
        content=content,
        reasoning=None,
        usage={"prompt_tokens": 20, "completion_tokens": 1024, "total_tokens": 1044},
        latency_ms=1,
        attempts=1,
        raw_response=raw,
        finish_reason="length",
    )


def test_truncated_reply_without_tool_call_retries_once(monkeypatch) -> None:
    monkeypatch.delenv("POKEMON_MAX_COMPLETION_TOKENS", raising=False)
    monkeypatch.delenv("POKEMON_LLM_MAX_TOKENS", raising=False)
    agent = make_agent()
    agent._continue_boot_done = True
    agent._history = [_cached("sys")]
    live = _live_state(38, "Red's House 2F", 3, 6)
    calls: list[list[dict]] = []
    emitted: list[tuple[str, dict]] = []

    def chat(messages: list[dict], **_: object) -> LLMResponse:
        calls.append(copy.deepcopy(messages))
        if len(calls) == 1:
            return _truncated_response()
        return _goto_response()

    def capture(kind: str, payload: dict | None = None) -> None:
        emitted.append((kind, payload or {}))

    with _play_turn_stack(agent, live, chat):
        agent.emit = capture  # type: ignore[method-assign]
        assert agent._play_one_turn() is True

    assert len(calls) == 2
    retry_users = [
        message.get("content")
        for message in calls[1]
        if message.get("role") == "user"
    ]
    assert any(
        isinstance(content, str) and "Call exactly one tool now." in content
        for content in retry_users
    )
    kinds = [kind for kind, _payload in emitted]
    assert "llm_truncated" in kinds
    assert "llm_truncation_retry" in kinds

