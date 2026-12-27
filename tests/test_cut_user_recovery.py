"""ROM-free regressions for catch-user recovery and Cerulean transit guidance."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from harness.objectives import Guidance, STEPS, select
from test_gym_agent import make_agent
from test_multimap_reachability import (
    _fixture_geography,
    _interior_status,
    _line,
    _observe,
    _split_town_geography,
)


HM_CASES = (
    ("thunder-badge", 0xC4, "Blastoise", "cut-user"),
    ("volcano-badge", 0xC6, "Oddish", "surf-user"),
    ("elite-four", 0xC7, "Oddish", "strength-user"),
)


def _exit_entry(text: str, x: int, y: int) -> str:
    exits = _line(text, "EXITS on this map:")
    marker = f"({x},{y}) ->"
    start = exits.index(marker)
    end = exits.find("; (", start + len(marker))
    return exits[start:] if end == -1 else exits[start:end]


def _hm_status(
    milestone: str,
    hm_item: int,
    species: str,
    *,
    money: int | None,
    poke_ball: bool,
) -> dict[str, Any]:
    bag = [{"id": hm_item, "quantity": 1}]
    if poke_ball:
        bag.append({"id": 0x04, "quantity": 1})
    badges = {
        "thunder-badge": ["Boulder", "Cascade"],
        "volcano-badge": ["Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh"],
        "elite-four": ["Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth"],
    }[milestone]
    return {
        "game_started": True,
        "map_id": 7 if milestone == "volcano-badge" else 3,
        "map_name": "Fuchsia City" if milestone == "volcano-badge" else "Cerulean City",
        "badges": badges,
        "event_bits": "",
        "money": money,
        "bag": bag,
        "party": [
            {
                "slot": 1,
                "species": species,
                "nickname": species.upper(),
                "level": 20,
                "hp": 50,
                "max_hp": 50,
                "status": "",
                "moves": [],
            }
        ],
    }


@pytest.mark.parametrize("milestone,hm_item,species,original", HM_CASES)
def test_poke_ball_precondition_selects_buy_then_falls_through(
    milestone: str, hm_item: int, species: str, original: str
) -> None:
    with_ball = _hm_status(milestone, hm_item, species, money=0, poke_ball=True)
    assert select(with_ball, milestone, set()).key == original

    without_ball = _hm_status(milestone, hm_item, species, money=5909, poke_ball=False)
    objective = select(without_ball, milestone, set())
    assert objective.key == f"{original}-buy-balls"
    assert original in objective.render(0)
    assert objective.maps == ()
    buy_text = objective.render(4)
    assert "HM ROUTE:" not in buy_text
    assert "CATCH ROUTE:" not in buy_text

    agent = make_agent()
    with patch.object(agent._meta, "objective", return_value=objective):
        assert not agent._objective_targets_current_map(without_ball)
    guidance = Guidance()
    assert guidance.tick(objective, 0, 0, False)["objective"] == objective.key
    recovered = select(with_ball, milestone, set())
    transition = guidance.tick(recovered, 0, 0, False)
    assert transition["previous"] == objective.key
    assert transition["objective"] == original
    recovered_text = recovered.render(0)
    assert "HM ROUTE:" in recovered_text
    assert "CATCH ROUTE:" in recovered_text


def test_buy_objective_reports_affordable_and_insufficient_money_honestly() -> None:
    affordable = select(
        _hm_status("thunder-badge", 0xC4, "Blastoise", money=5909, poke_ball=False),
        "thunder-badge",
        set(),
    ).render(4)
    assert "POKE BALL: Buy 1 for ₽200 at Cerulean or Vermilion Mart (money ₽5909)." in affordable
    assert "Then resume cut-user." in affordable

    insufficient = select(
        _hm_status("thunder-badge", 0xC4, "Blastoise", money=199, poke_ball=False),
        "thunder-badge",
        set(),
    ).render(4)
    assert "POKE BALL: Cannot buy yet: 1 costs ₽200; money ₽199." in insufficient
    assert "Earn enough first, then buy at Cerulean or Vermilion Mart." in insufficient
    assert "POKE BALL: Buy 1 for" not in insufficient


def test_cut_user_prefers_northern_routes_and_overrides_flee_notes() -> None:
    landmark = STEPS["cut-user"].landmark
    assert "Routes 24 and 25" in landmark
    assert "north of Cerulean" in landmark
    assert "Routes 5 and 6" in landmark

    status = _hm_status("thunder-badge", 0xC4, "Blastoise", money=5909, poke_ball=True)
    agent = make_agent()
    agent._notes = "flee wild battles"
    agent._note_records = [
        {
            "text": "flee wild battles",
            "turn": 0,
            "objective": "cut-user",
            "archived": False,
            "source": "agent",
        }
    ]
    state = {"status": status, "pokemon": {"x": 20, "y": 12}}
    with patch.object(agent, "state", return_value=state):
        text = agent._observation_text(status)
    catch_line = "CATCH ROUTE: Engage wild battles and throw a Poke Ball; do not flee."
    assert catch_line in text
    assert text.index("NOTES:") < text.index(catch_line)
    assert "flee wild battles" in text
    navigation = select(status, "thunder-badge", set()).render(4)
    assert navigation.count("Oddish (Red) or Bellsprout (Blue)") == 2
    assert "Route 24/25 for Oddish (Red) or Bellsprout (Blue)" in navigation
    assert "Routes 5 and 6 also have Oddish (Red) or Bellsprout (Blue)" in navigation
    assert "Routes 5 and 6 also have Bellsprout." not in navigation


def _cerulean_geography() -> dict[str, Any]:
    return _fixture_geography(
        {
            3: {
                "name": "Cerulean City",
                "width": 30,
                "height": 15,
                "warps": [
                    {
                        "x": 27,
                        "y": 11,
                        "landings": [{"map_id": 62, "x": 2, "y": 7}],
                    },
                    {
                        "x": 27,
                        "y": 9,
                        "landings": [{"map_id": 62, "x": 3, "y": 0}],
                    },
                ],
                "connections": {
                    "south": {
                        "dest": 16,
                        "edges": [{"x": 27, "y": 14, "land_x": 27, "land_y": 0}],
                    }
                },
                "links": {"0": [0], "1": [1, 2], "2": [1, 2]},
            },
            16: {"name": "Route 5", "width": 30, "height": 15, "warps": [], "links": {}},
            62: {
                "name": "Cerulean Trashed House",
                "width": 4,
                "height": 8,
                "warps": [
                    {
                        "x": 2,
                        "y": 7,
                        "landings": [{"map_id": 3, "x": 27, "y": 12}],
                    },
                    {
                        "x": 3,
                        "y": 7,
                        "landings": [{"map_id": 3, "x": 27, "y": 11}],
                    },
                    {
                        "x": 3,
                        "y": 0,
                        "landings": [{"map_id": 3, "x": 27, "y": 9}],
                    },
                ],
                "links": {"0": [0, 1, 2], "1": [0, 1, 2], "2": [0, 1, 2]},
            },
        }
    )


def _outside_status() -> dict[str, Any]:
    return {
        "game_started": True,
        "battle": None,
        "map_id": 3,
        "map_name": "Cerulean City",
        "party": [],
        "badges": [],
        "money": 5909,
        "exits": [
            {"x": 27, "y": 11, "to": "Cerulean Trashed House"},
            {"x": 27, "y": 9, "to": "Cerulean Trashed House"},
        ],
        "connections": {},
        "collision": {
            "width": 30,
            "height": 15,
            "impassable": [[x, 10] for x in range(30)],
            "hops": [],
            "pair_edges": [],
        },
        "geography": _cerulean_geography(),
    }


def test_cerulean_door_message_includes_trashed_house_interior_leg() -> None:
    status = _outside_status()
    agent = make_agent()
    state = {"status": status, "pokemon": {"x": 20, "y": 12}}
    with patch.object(agent, "state", return_value=state):
        result = agent._tool_goto(27, 9)
    assert result.get("no_path") is True
    assert result.get("use_door") == {"x": 27, "y": 11}
    assert result.get("message") == (
        "use door (27,11) first: reachable via (27,11) -> Cerulean Trashed House -> "
        "walk to (3,0) and exit at Cerulean City (27,9)"
    )


def test_through_exit_guidance_uses_entry_and_landing_semantics() -> None:
    status = {
        "game_started": True,
        "battle": None,
        "map_id": 62,
        "map_name": "Cerulean Trashed House",
        "party": [],
        "badges": [],
        "money": 5909,
        "exits": [
            {"x": 2, "y": 7, "to": "outside"},
            {"x": 3, "y": 7, "to": "outside"},
            {"x": 3, "y": 0, "to": "outside"},
        ],
        "connections": {},
        "collision": {
            "width": 4,
            "height": 8,
            "impassable": [],
            "hops": [],
            "pair_edges": [],
        },
        "geography": _cerulean_geography(),
    }
    agent = make_agent()
    agent._warps["62,2,7"] = {
        "map_id": 3,
        "x": 27,
        "y": 12,
        "name": "Cerulean City",
    }
    agent._map_transitions = [
        {
            "from_map": 3,
            "from_x": 27,
            "from_y": 11,
            "to_map": 62,
            "to_x": 2,
            "to_y": 7,
        }
    ]
    with patch.object(agent, "emit"):
        text = _observe(agent, status, 2, 6)
    exits = _line(text, "EXITS on this map:")
    assert exits == (
        "EXITS on this map: (2,7) -> outside reachable used, leads to Cerulean City (27,12); "
        "(3,7) -> Cerulean City (27,11) reachable not taken yet; "
        "(3,0) -> Cerulean City (27,9) reachable not taken yet; from there: south -> Route 5; "
        "transit: walk to (3,0) inside Cerulean Trashed House and exit at Cerulean City (27,9)"
    )
    assert "transit:" not in _exit_entry(text, 2, 7)
    assert "transit:" not in _exit_entry(text, 3, 7)
    assert "transit:" in _exit_entry(text, 3, 0)

    geography = _split_town_geography()
    geography["maps"]["69"] = geography["maps"].pop("62")
    geography["maps"]["69"]["id"] = 69
    for warp in geography["maps"]["3"]["warps"]:
        for landing in warp["landings"]:
            if landing["map_id"] == 62:
                landing["map_id"] = 69
    control_status = _interior_status(
        geography,
        map_id=69,
        map_name="Two Door House",
        exits=[
            {"x": 1, "y": 1, "to": "outside"},
            {"x": 5, "y": 1, "to": "outside"},
        ],
    )
    control_agent = make_agent()
    control_agent._warps["69,1,1"] = {
        "map_id": 3,
        "x": 1,
        "y": 2,
        "name": "Split Town",
    }
    control_agent._map_transitions = [
        {
            "from_map": 3,
            "from_x": 1,
            "from_y": 1,
            "to_map": 69,
            "to_x": 1,
            "to_y": 1,
        }
    ]
    with patch.object(control_agent, "emit"):
        control_text = _observe(control_agent, control_status, 1, 1)
    control = _exit_entry(control_text, 5, 1)
    assert control == (
        "(5,1) -> Split Town (5,1) reachable not taken yet; "
        "from there: south -> Route 5, east -> Route 9; "
        "transit: walk to (5,1) inside Two Door House and exit at Split Town (5,1)"
    )

    control_agent._map_transitions[0].update({"from_map": 20, "from_x": 6, "from_y": 1})
    with patch.object(control_agent, "emit"):
        wrong_map_text = _observe(control_agent, control_status, 1, 1)
    wrong_map = _exit_entry(wrong_map_text, 5, 1)
    assert "from there: south -> Route 5, east -> Route 9" in wrong_map
    assert "transit:" not in wrong_map
