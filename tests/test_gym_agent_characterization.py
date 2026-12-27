"""ROM-free characterization tests for the Gym Agent observation/turn loop.

These pin CURRENT behavior of the pure formatting functions and the observation
builders in harness/examples/gym_agent.py. They mock the emulator/RAM layer via
patched `state()` / `_status()` calls — no ROM, no network, no live host.

The planned refactor will split gym_agent.py into modules. These tests are the
safety net: they must pass before AND after the split with zero changes.
"""
from __future__ import annotations

import json
from unittest.mock import patch

from harness.examples.gym_agent import (
    GymAgent,
    _format_bag_line,
    _format_moves,
    _story_progress_line,
    _strip_image_urls,
    parse_text_tool_call,
)


def make_agent() -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), \
         patch("harness.examples.gym_agent.provider_from_env"):
        return GymAgent()


# ---------------------------------------------------------------------------
# _format_moves — pure function
# ---------------------------------------------------------------------------

def test_format_moves_empty_list() -> None:
    assert _format_moves([]) == ""


def test_format_moves_skips_non_dict_entries() -> None:
    assert _format_moves(["not-a-dict", 42, None]) == ""


def test_format_moves_with_max_pp() -> None:
    moves = [{"slot": 1, "name": "TACKLE", "pp": 30, "max_pp": 35}]
    assert _format_moves(moves) == "slot 1: TACKLE 30/35 PP"


def test_format_moves_without_max_pp() -> None:
    moves = [{"slot": 2, "name": "GROWL", "pp": 40}]
    assert _format_moves(moves) == "slot 2: GROWL 40 PP"


def test_format_moves_multiple_joined_by_comma() -> None:
    moves = [
        {"slot": 1, "name": "TACKLE", "pp": 30, "max_pp": 35},
        {"slot": 2, "name": "GROWL", "pp": 40},
    ]
    assert _format_moves(moves) == "slot 1: TACKLE 30/35 PP, slot 2: GROWL 40 PP"


# ---------------------------------------------------------------------------
# _format_bag_line — pure function
# ---------------------------------------------------------------------------

def test_format_bag_line_none_when_no_bag_and_no_key_items() -> None:
    assert _format_bag_line({}) is None


def test_format_bag_line_pc_suffix_only_when_bag_unreadable() -> None:
    status = {"bag_readable": False, "pc_item_count": 5}
    assert _format_bag_line(status) == "PC items: 5"


def test_format_bag_line_pc_suffix_none_when_no_pc_count() -> None:
    status = {"bag_readable": False}
    assert _format_bag_line(status) is None


def test_format_bag_line_key_items_when_bag_not_list() -> None:
    status = {"key_items": ["Oak's Parcel", "Bicycle"]}
    assert _format_bag_line(status) == "KEY ITEMS: Oak's Parcel, Bicycle"


def test_format_bag_line_empty_bag() -> None:
    status = {"bag": []}
    assert _format_bag_line(status) == "BAG: empty"


def test_format_bag_line_with_quantities() -> None:
    status = {"bag": [
        {"name": "Potion", "quantity": 3},
        {"name": "Antidote", "quantity": 1},
    ]}
    assert _format_bag_line(status) == "BAG: Potion x3, Antidote x1"


def test_format_bag_line_key_item_singular_vs_plural() -> None:
    status = {"bag": [
        {"name": "Oak's Parcel", "quantity": 1, "key_item": True},
        {"name": "Rare Candy", "quantity": 5, "key_item": True},
    ]}
    assert _format_bag_line(status) == "BAG: Oak's Parcel (key), Rare Candy x5 (key)"


def test_format_bag_line_with_pc_count_suffix() -> None:
    status = {"bag": [{"name": "Potion", "quantity": 2}], "pc_item_count": 7}
    assert _format_bag_line(status) == "BAG: Potion x2 | PC items: 7"


def test_format_bag_line_skips_non_dict_items() -> None:
    status = {"bag": ["junk", {"name": "Potion", "quantity": 1}, None]}
    assert _format_bag_line(status) == "BAG: Potion x1"


def test_format_bag_line_missing_quantity_defaults_to_one() -> None:
    status = {"bag": [{"name": "Potion"}]}
    assert _format_bag_line(status) == "BAG: Potion x1"


def test_format_bag_line_missing_name_uses_question_mark() -> None:
    status = {"bag": [{"quantity": 2}]}
    assert _format_bag_line(status) == "BAG: ? x2"


# ---------------------------------------------------------------------------
# _story_progress_line — pure function
# ---------------------------------------------------------------------------

def test_story_progress_line_none_when_no_story() -> None:
    assert _story_progress_line({}) is None
    assert _story_progress_line({"story": "not-a-dict"}) is None


def test_story_progress_line_all_defaults() -> None:
    status = {"story": {}}
    assert _story_progress_line(status) == "STORY: starter no; parcel none; pokedex no; gyms none"


def test_story_progress_line_full() -> None:
    status = {"story": {
        "got_starter": True,
        "oaks_parcel": "received",
        "got_pokedex": True,
        "gyms_beaten": ["Boulder", "Cascade"],
    }}
    assert _story_progress_line(status) == (
        "STORY: starter yes; parcel received; pokedex yes; gyms Boulder, Cascade"
    )


def test_story_progress_line_falls_back_to_badges_for_gyms() -> None:
    status = {"story": {"got_starter": True}, "badges": ["Boulder"]}
    assert _story_progress_line(status) == (
        "STORY: starter yes; parcel none; pokedex no; gyms Boulder"
    )


# ---------------------------------------------------------------------------
# _strip_image_urls — pure function
# ---------------------------------------------------------------------------

def test_strip_image_urls_replaces_data_url() -> None:
    value = {"url": "data:image/png;base64,AAAA"}
    assert _strip_image_urls(value) == {"url": "<image>"}


def test_strip_image_urls_keeps_non_data_url() -> None:
    value = {"url": "https://example.com/img.png"}
    assert _strip_image_urls(value) == {"url": "https://example.com/img.png"}


def test_strip_image_urls_recurses_into_lists() -> None:
    value = [{"url": "data:image/png;base64,AAAA"}, "plain"]
    assert _strip_image_urls(value) == [{"url": "<image>"}, "plain"]


def test_strip_image_urls_passthrough_scalars() -> None:
    assert _strip_image_urls("hello") == "hello"
    assert _strip_image_urls(42) == 42
    assert _strip_image_urls(None) is None


# ---------------------------------------------------------------------------
# parse_text_tool_call — additional edge cases beyond test_gym_agent.py
# ---------------------------------------------------------------------------

def test_parse_text_tool_call_none_for_empty() -> None:
    assert parse_text_tool_call(None) is None
    assert parse_text_tool_call("") is None
    assert parse_text_tool_call("no tool call here") is None


def test_parse_text_tool_call_goto_positional_args() -> None:
    result = parse_text_tool_call("goto(7, 4)")
    assert result == ("goto", {"x": 7, "y": 4})


def test_parse_text_tool_call_battle_move_positional() -> None:
    result = parse_text_tool_call("battle_move(2)")
    assert result == ("battle_move", {"slot": 2})


def test_parse_text_tool_call_move_with_direction_and_steps() -> None:
    result = parse_text_tool_call('move("direction":"UP","steps":3)')
    assert result == ("move", {"direction": "UP", "steps": 3})


def test_parse_text_tool_call_press_buttons() -> None:
    result = parse_text_tool_call('press(["A", "B"])')
    assert result is not None
    name, args = result
    assert name == "press"
    assert args == {"buttons": ["A", "B"]}


def test_parse_text_tool_call_run_away_no_args() -> None:
    assert parse_text_tool_call("run_away()") == ("run_away", {})


def test_parse_text_tool_call_take_starter_no_args() -> None:
    assert parse_text_tool_call("take_starter()") == ("take_starter", {})


# ---------------------------------------------------------------------------
# _observation_brief — compact location line for cross-turn history
# ---------------------------------------------------------------------------

def test_observation_brief_basic_location() -> None:
    agent = make_agent()
    state = {
        "pokemon": {"x": 10, "y": 20},
        "status": {"map_name": "Route 1"},
    }
    with patch.object(agent, "state", return_value=state):
        brief = agent._observation_brief()
    assert brief == "Route 1 (10,20)"


def test_observation_brief_includes_battle() -> None:
    agent = make_agent()
    state = {
        "pokemon": {"x": 5, "y": 5},
        "status": {"map_name": "Route 2", "battle": {"enemy_species": "PIDGEY"}},
    }
    with patch.object(agent, "state", return_value=state):
        brief = agent._observation_brief()
    assert brief == "Route 2 (5,5) BATTLE vs PIDGEY"


def test_observation_brief_falls_back_to_passed_status() -> None:
    agent = make_agent()
    state = {"pokemon": {"x": 1, "y": 2}, "status": {}}
    with patch.object(agent, "state", return_value=state):
        brief = agent._observation_brief({"map_name": "Pallet Town"})
    assert brief == "Pallet Town (1,2)"


def test_observation_brief_no_map_name() -> None:
    agent = make_agent()
    state = {"pokemon": {"x": 0, "y": 0}, "status": {}}
    with patch.object(agent, "state", return_value=state):
        brief = agent._observation_brief()
    assert brief == "None (0,0)"


# ---------------------------------------------------------------------------
# _goto_history_outcome — static method classifying goto results
# ---------------------------------------------------------------------------

def test_goto_history_outcome_arrived() -> None:
    assert GymAgent._goto_history_outcome({"arrived": True}) == "arrived"


def test_goto_history_outcome_arrived_adjacent() -> None:
    assert GymAgent._goto_history_outcome({"arrived_adjacent": True}) == "arrived adjacent"


def test_goto_history_outcome_no_path() -> None:
    assert GymAgent._goto_history_outcome({"no_path": True}) == "no_path"


def test_goto_history_outcome_interrupted_by() -> None:
    result = {"interrupted": "interrupted by battle"}
    assert GymAgent._goto_history_outcome(result) == "interrupted(battle)"


def test_goto_history_outcome_in_battle() -> None:
    assert GymAgent._goto_history_outcome({"in_battle": True}) == "interrupted(battle)"


def test_goto_history_outcome_entered_new_map() -> None:
    assert GymAgent._goto_history_outcome({"entered_new_map": True}) == "entered new map"


def test_goto_history_outcome_empty_for_unknown() -> None:
    assert GymAgent._goto_history_outcome({}) == ""
    assert GymAgent._goto_history_outcome({"arrived": False}) == ""


# ---------------------------------------------------------------------------
# _history_action_summary — cross-turn memory line
# ---------------------------------------------------------------------------

def test_history_action_summary_empty_actions() -> None:
    agent = make_agent()
    assert agent._history_action_summary([]) == "(no action)"


def test_history_action_summary_error_result() -> None:
    agent = make_agent()
    actions = [{
        "tool": "goto",
        "args": {"x": 5, "y": 5},
        "result": {"error": "no_path"},
    }]
    summary = agent._history_action_summary(actions)
    assert "ERROR:no_path" in summary
    assert "goto(" in summary


def test_history_action_summary_in_transition() -> None:
    agent = make_agent()
    actions = [{
        "tool": "press",
        "args": {"buttons": ["A"]},
        "result": {"status": "in_transition", "phase": "battle"},
    }]
    summary = agent._history_action_summary(actions)
    assert "in_transition(battle)" in summary


def test_history_action_summary_in_transition_default_phase() -> None:
    agent = make_agent()
    actions = [{
        "tool": "press",
        "args": {"buttons": ["A"]},
        "result": {"status": "in_transition"},
    }]
    summary = agent._history_action_summary(actions)
    assert "in_transition(battle)" in summary


def test_history_action_summary_yes_no() -> None:
    agent = make_agent()
    actions = [{
        "tool": "press",
        "args": {"buttons": ["A"]},
        "result": {"status": "yes_no"},
    }]
    summary = agent._history_action_summary(actions)
    assert "yes_no" in summary


def test_history_action_summary_move_with_position() -> None:
    agent = make_agent()
    actions = [{
        "tool": "move",
        "args": {"direction": "UP", "steps": 1},
        "result": {"position": {"map_name": "Route 1", "x": 10, "y": 20}},
    }]
    summary = agent._history_action_summary(actions)
    assert "Route 1 (10,20)" in summary


def test_history_action_summary_blocked_move() -> None:
    agent = make_agent()
    actions = [{
        "tool": "move",
        "args": {"direction": "LEFT", "steps": 1},
        "result": {"moved": False, "position": {"map_name": "Route 1", "x": 10, "y": 20}},
    }]
    summary = agent._history_action_summary(actions)
    assert "blocked" in summary


def test_history_action_summary_goto_arrived() -> None:
    agent = make_agent()
    actions = [{
        "tool": "goto",
        "args": {"x": 5, "y": 5},
        "result": {"arrived": True, "position": {"map_name": "Route 1", "x": 5, "y": 5}},
    }]
    summary = agent._history_action_summary(actions)
    assert "arrived" in summary
    assert "Route 1 (5,5)" in summary


def test_history_action_summary_run_away_escaped() -> None:
    agent = make_agent()
    actions = [{
        "tool": "run_away",
        "args": {},
        "result": {"escaped": True},
    }]
    summary = agent._history_action_summary(actions)
    assert "escaped" in summary


def test_history_action_summary_run_away_not_escaped() -> None:
    agent = make_agent()
    actions = [{
        "tool": "run_away",
        "args": {},
        "result": {"escaped": False},
    }]
    summary = agent._history_action_summary(actions)
    assert "not escaped" in summary


def test_history_action_summary_battle_over() -> None:
    agent = make_agent()
    actions = [{
        "tool": "battle_move",
        "args": {"slot": 1},
        "result": {"battle_over": True},
    }]
    summary = agent._history_action_summary(actions)
    assert "battle over" in summary


def test_history_action_summary_map_changed_non_goto() -> None:
    agent = make_agent()
    actions = [{
        "tool": "move",
        "args": {"direction": "UP", "steps": 1},
        "result": {"entered_new_map": True, "position": {"map_name": "Route 2", "x": 0, "y": 0}},
    }]
    summary = agent._history_action_summary(actions)
    assert "map changed" in summary


def test_history_action_summary_multiple_actions_joined() -> None:
    agent = make_agent()
    actions = [
        {"tool": "move", "args": {"direction": "UP", "steps": 1}, "result": {"moved": True}},
        {"tool": "press", "args": {"buttons": ["A"]}, "result": {}},
    ]
    summary = agent._history_action_summary(actions)
    assert "; " in summary


def test_history_action_summary_outcome_string() -> None:
    agent = make_agent()
    actions = [{
        "tool": "press",
        "args": {"buttons": ["A"]},
        "result": {"outcome": "dialogue advanced"},
    }]
    summary = agent._history_action_summary(actions)
    assert "dialogue advanced" in summary


# ---------------------------------------------------------------------------
# _observation_text — key line formats (mocked state, no ROM)
# ---------------------------------------------------------------------------

def _minimal_status(**overrides: object) -> dict:
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 0,
    }
    status.update(overrides)
    return status


def test_observation_text_location_line() -> None:
    agent = make_agent()
    status = _minimal_status()
    with patch.object(agent, "state", return_value={"pokemon": {"x": 5, "y": 6}}):
        text = agent._observation_text(status)
    assert "LOCATION: Pallet Town (map 0), position (5,6)" in text


def test_observation_text_location_fallback_to_map_id() -> None:
    agent = make_agent()
    status = _minimal_status(map_name=None, map_id=42)
    with patch.object(agent, "state", return_value={"pokemon": {"x": 1, "y": 2}}):
        text = agent._observation_text(status)
    assert "LOCATION: map 42 (map 42), position (1,2)" in text


def test_observation_text_party_none() -> None:
    agent = make_agent()
    status = _minimal_status(party=[])
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "PARTY: none yet" in text


def test_observation_text_party_with_mon() -> None:
    agent = make_agent()
    status = _minimal_status(party=[{
        "slot": 1,
        "nickname": "PIKACHU",
        "level": 5,
        "hp": 19,
        "max_hp": 19,
        "status": None,
        "moves": [{"slot": 1, "name": "THUNDERSHOCK", "pp": 30, "max_pp": 30}],
    }])
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "PARTY 1: PIKACHU Lv5 19/19HP" in text
    assert "THUNDERSHOCK" in text


def test_observation_text_party_with_status_flag() -> None:
    agent = make_agent()
    status = _minimal_status(party=[{
        "slot": 1,
        "nickname": "PIKACHU",
        "level": 5,
        "hp": 10,
        "max_hp": 19,
        "status": "PRZ",
        "moves": [],
    }])
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "[PRZ]" in text
    assert "no moves" in text


def test_observation_text_money_and_badges() -> None:
    agent = make_agent()
    status = _minimal_status(money=1234, badges=["Boulder", "Cascade"])
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "MONEY: ₽1234 | BADGES: Boulder, Cascade" in text


def test_observation_text_money_no_badges() -> None:
    agent = make_agent()
    status = _minimal_status(money=0, badges=[])
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "MONEY: ₽0 | BADGES: none" in text


def test_observation_text_battle_line() -> None:
    agent = make_agent()
    status = _minimal_status(battle={
        "kind": "wild",
        "enemy_species": "RATTATA",
        "enemy_level": 3,
        "enemy_hp": 10,
        "enemy_max_hp": 13,
        "my": {
            "species": "PIKACHU",
            "hp": 19,
            "max_hp": 19,
            "moves": [{"slot": 1, "name": "TACKLE", "pp": 30, "max_pp": 35}],
        },
    })
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "** IN WILD BATTLE **" in text
    assert "RATTATA Lv3 10/13HP" in text
    assert "PIKACHU 19/19HP" in text


def test_observation_text_goal_or_objective_line_present() -> None:
    agent = make_agent()
    status = _minimal_status()
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status)
    assert "GOAL:" in text or "CURRENT OBJECTIVE:" in text


def test_observation_text_input_locked_warning() -> None:
    agent = make_agent()
    status = _minimal_status()
    state = {"pokemon": {"x": 0, "y": 0, "joy_ignore": 252}}
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(status)
    assert "CUTSCENE / SCRIPTED SCENE ACTIVE" in text


def test_observation_text_no_cutscene_warning_when_unlocked() -> None:
    agent = make_agent()
    status = _minimal_status()
    state = {"pokemon": {"x": 0, "y": 0, "joy_ignore": 0, "status_flags5": 0}}
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(status)
    assert "CUTSCENE / SCRIPTED SCENE ACTIVE" not in text


def test_observation_text_yes_no_menu_line() -> None:
    agent = make_agent()
    status = _minimal_status()
    pokemon = {
        "x": 0, "y": 0,
        "text_state": 1,
        "max_menu_item": 1,
        "menu_state": 0,
        "menu_watched_keys": 0x3,
        "menu_exit_method": 0,
        "top_menu_y": 10,
    }
    with patch.object(agent, "state", return_value={"pokemon": pokemon}), \
         patch.object(agent, "_two_option_menu_ready", return_value=True):
        text = agent._observation_text(status)
    assert "MENU: yes_no" in text


def test_observation_text_steer_line_above_goal() -> None:
    agent = make_agent()
    status = _minimal_status()
    with patch.object(agent, "state", return_value={"pokemon": {"x": 0, "y": 0}}):
        text = agent._observation_text(status, steer=["go north"])
    assert "HUMAN STEER" in text
    assert "go north" in text
    lines = text.split("\n")
    steer_idx = next(i for i, l in enumerate(lines) if "HUMAN STEER" in l)
    goal_idx = next(
        i for i, l in enumerate(lines)
        if l.startswith("GOAL:") or l.startswith("CURRENT OBJECTIVE:")
    )
    assert steer_idx < goal_idx


# ---------------------------------------------------------------------------
# _perception_lines — CONTROL / FACING / ON-SCREEN TEXT
# ---------------------------------------------------------------------------

def test_perception_lines_control_from_status() -> None:
    agent = make_agent()
    status = {"control": "OVERWORLD"}
    pokemon = {"x": 0, "y": 0}
    lines = agent._perception_lines(status, pokemon, 0, 0)
    assert "CONTROL: OVERWORLD" in lines


def test_perception_lines_facing_with_in_front() -> None:
    agent = make_agent()
    status = {"in_front": "a sign"}
    pokemon = {"x": 0, "y": 0, "facing": 0}
    lines = agent._perception_lines(status, pokemon, 0, 0)
    facing_lines = [l for l in lines if l.startswith("FACING:")]
    assert len(facing_lines) == 1
    assert "IN FRONT: a sign" in facing_lines[0]


def test_perception_lines_screen_text() -> None:
    agent = make_agent()
    status = {"screen_text": "  Hello world  "}
    pokemon = {"x": 0, "y": 0}
    lines = agent._perception_lines(status, pokemon, 0, 0)
    assert 'ON-SCREEN TEXT: "Hello world"' in lines


def test_perception_lines_no_screen_text_when_blank() -> None:
    agent = make_agent()
    status = {"screen_text": "   "}
    pokemon = {"x": 0, "y": 0}
    lines = agent._perception_lines(status, pokemon, 0, 0)
    assert not any("ON-SCREEN TEXT" in l for l in lines)


def test_perception_lines_last_input_line() -> None:
    agent = make_agent()
    agent._last_input_line = "LAST INPUT: move(UP) -> Route 1 (5,5)"
    status: dict = {}
    pokemon = {"x": 0, "y": 0}
    lines = agent._perception_lines(status, pokemon, 0, 0)
    assert "LAST INPUT: move(UP) -> Route 1 (5,5)" in lines


# ---------------------------------------------------------------------------
# _format_steer_observation — steer/hint formatting
# ---------------------------------------------------------------------------

def test_format_steer_observation_empty_when_no_steer_no_hint() -> None:
    agent = make_agent()
    assert agent._format_steer_observation(None) == ""
    assert agent._format_steer_observation([]) == ""


def test_format_steer_observation_active_steer() -> None:
    agent = make_agent()
    result = agent._format_steer_observation(["go north", "avoid grass"])
    assert "HUMAN STEER" in result
    assert "go north | avoid grass" in result


def test_format_steer_observation_urgent_hint() -> None:
    agent = make_agent()
    agent._steer_hint = {"text": "watch out", "urgent": True}
    result = agent._format_steer_observation(None)
    assert "HUMAN STEER" in result
    assert "watch out" in result
    assert agent._steer_hint["urgent"] is False


def test_format_steer_observation_aged_hint_singular() -> None:
    agent = make_agent()
    agent._steer_hint = {"text": "go south", "turn": 0}
    agent._memory_turn = 1
    with patch.object(agent, "_steer_age", return_value=1):
        result = agent._format_steer_observation(None)
    assert "HUMAN HINT (1 turn ago, human steer): go south" in result


def test_format_steer_observation_aged_hint_plural() -> None:
    agent = make_agent()
    agent._steer_hint = {"text": "go south", "turn": 0}
    agent._memory_turn = 5
    with patch.object(agent, "_steer_age", return_value=5):
        result = agent._format_steer_observation(None)
    assert "HUMAN HINT (5 turns ago, human steer): go south" in result


# ---------------------------------------------------------------------------
# _input_locked — cutscene detection
# ---------------------------------------------------------------------------

def test_input_locked_joy_ignore_nonzero() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 1}}):
        assert agent._input_locked() is True


def test_input_locked_joy_ignore_zero() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0}}):
        assert agent._input_locked() is False


def test_input_locked_status_flags5_bit6_no_text_delay() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0x40}}):
        assert agent._input_locked() is False


def test_input_locked_status_flags5_bit7_scripted_movement() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0x80}}):
        assert agent._input_locked() is True


def test_input_locked_status_flags5_other_bits() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {"joy_ignore": 0, "status_flags5": 0x01}}):
        assert agent._input_locked() is False


def test_input_locked_missing_pokemon_keys() -> None:
    agent = make_agent()
    with patch.object(agent, "state", return_value={"pokemon": {}}):
        assert agent._input_locked() is False
