"""ROM-free regressions for catch-user recovery and Cerulean transit guidance."""
from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from harness.objectives import STEPS, select
from test_gym_agent import make_agent
from test_multimap_reachability import _fixture_geography, _line, _observe


HM_CASES = (
    ("thunder-badge", 0xC4, "Blastoise", "cut-user"),
    ("volcano-badge", 0xC6, "Oddish", "surf-user"),
    ("elite-four", 0xC7, "Oddish", "strength-user"),
)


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
def test_no_poke_ball_selects_hm_specific_buy_objective(
    milestone: str, hm_item: int, species: str, original: str
) -> None:
    status = _hm_status(milestone, hm_item, species, money=5909, poke_ball=False)
    objective = select(status, milestone, set())
    assert objective.key == f"{original}-buy-balls"
    assert original in objective.render(0)


@pytest.mark.parametrize("milestone,hm_item,species,original", HM_CASES)
def test_poke_ball_falls_through_to_original_hm_objective(
    milestone: str, hm_item: int, species: str, original: str
) -> None:
    status = _hm_status(milestone, hm_item, species, money=0, poke_ball=True)
    assert select(status, milestone, set()).key == original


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
    assert "Route 24/25" in navigation
    assert "Routes 5 and 6" in navigation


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


def test_inside_trashed_house_guidance_names_back_exit_and_landing() -> None:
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
    exits = _line(_observe(agent, status, 2, 6), "EXITS on this map:")
    assert "(3,0) -> Cerulean City (27,9)" in exits
    assert "from there: south -> Route 5" in exits
    assert (
        "transit: walk to (3,0) inside Cerulean Trashed House and exit at "
        "Cerulean City (27,9)" in exits
    )
