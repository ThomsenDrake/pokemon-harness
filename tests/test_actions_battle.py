from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.actions import (
    BATTLE_ACTION_MENU_Y,
    BATTLE_FORGET_MENU_X,
    BATTLE_FORGET_MENU_Y,
    BATTLE_ITEM_MENU_X,
    BATTLE_ITEM_MENU_Y,
    BATTLE_LEARN_MENU_X,
    BATTLE_LEARN_MENU_Y,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_PARTY_MENU_X,
    BATTLE_PARTY_MENU_Y,
    BATTLE_SAFARI_MENU_LEFT_X,
    STRUGGLE_MOVE_ID,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
    TWO_OPTION_CHOSE_SECOND,
    BattleController,
    BattleEnv,
    battle_end_outcome,
    battle_phase,
    two_option_menu_ready,
)
from harness.examples.gym_agent import GymAgent
from tests.test_battle_move import FakeGen1BattleMenu, TACKLE, TAIL_WHIP


def _env_for(game: Any) -> BattleEnv:
    return BattleEnv(
        state=game.state,
        status=lambda: game.state().get("status") or {},
        press=game.press,
        sequence=game.sequence,
        should_stop=lambda: False,
    )


def _snapshot(
    *,
    in_battle: int = 1,
    battle: dict[str, Any] | None = None,
    pokemon: dict[str, Any] | None = None,
    party_hp: int = 20,
    rom: str = "pokeblue.gb",
) -> dict[str, Any]:
    return {
        "rom": {"filename": rom},
        "pokemon": {"in_battle": in_battle, **(pokemon or {})},
        "status": {
            "battle": battle,
            "party": [
                {
                    "slot": 1,
                    "species": "Squirtle",
                    "nickname": "SQUIRTLE",
                    "level": 5,
                    "hp": party_hp,
                    "max_hp": 20,
                    "moves": [{"slot": 1, "name": "Tackle", "pp": 35}],
                }
            ],
        },
    }


def _wild_battle(*, my_hp: int = 20, enemy_hp: int = 12, loaded: bool = True) -> dict[str, Any]:
    battle: dict[str, Any] = {
        "kind": "wild",
        "enemy_species": "Rattata",
        "enemy_level": 3,
        "enemy_hp": enemy_hp,
        "enemy_max_hp": 12,
    }
    if loaded:
        battle["my"] = {
            "species": "Squirtle",
            "level": 5,
            "hp": my_hp,
            "max_hp": 20,
            "moves": [{"slot": 1, "name": "Tackle", "pp": 35}],
        }
    return battle


def test_battle_phase_classification_standalone() -> None:
    loaded = _wild_battle()
    assert battle_phase(_snapshot(battle=_wild_battle(loaded=False))) == "intro"
    assert (
        battle_phase(
            _snapshot(
                battle=_wild_battle(loaded=False),
                pokemon={
                    "top_menu_y": BATTLE_ACTION_MENU_Y,
                    "top_menu_x": BATTLE_SAFARI_MENU_LEFT_X,
                    "max_menu_item": 1,
                    "text_state": 0x1B,
                },
            )
        )
        == "safari_menu"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_ACTION_MENU_Y,
                    "top_menu_x": 0x09,
                    "max_menu_item": 1,
                },
            )
        )
        == "action_menu"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_MOVE_MENU_Y,
                    "top_menu_x": BATTLE_MOVE_MENU_X,
                    "menu_state": 1,
                    "max_menu_item": 3,
                },
            )
        )
        == "move_select"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_MOVE_MENU_Y,
                    "top_menu_x": BATTLE_MOVE_MENU_X,
                    "menu_state": 1,
                    "max_menu_item": 3,
                    "move_menu_type": 2,
                },
            )
        )
        == "learn_move"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_LEARN_MENU_Y,
                    "top_menu_x": BATTLE_LEARN_MENU_X,
                    "max_menu_item": 3,
                },
            )
        )
        == "learn_move"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_FORGET_MENU_Y,
                    "top_menu_x": BATTLE_FORGET_MENU_X,
                    "max_menu_item": 3,
                },
            )
        )
        == "learn_move"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_PARTY_MENU_Y,
                    "top_menu_x": BATTLE_PARTY_MENU_X,
                },
            )
        )
        == "party_menu"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=_wild_battle(my_hp=0),
                party_hp=0,
                pokemon={
                    "top_menu_y": BATTLE_PARTY_MENU_Y,
                    "top_menu_x": BATTLE_PARTY_MENU_X,
                },
            )
        )
        == "faint_switch"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={
                    "top_menu_y": BATTLE_ITEM_MENU_Y,
                    "top_menu_x": BATTLE_ITEM_MENU_X,
                },
            )
        )
        == "item_menu"
    )
    assert (
        battle_phase(
            _snapshot(
                battle=loaded,
                pokemon={"font_loaded": 0, "window_y": 0x90, "top_menu_y": 0, "max_menu_item": 0},
            )
        )
        == "resolving"
    )
    assert battle_phase(_snapshot(battle=loaded, pokemon={"font_loaded": 1, "window_y": 0x60})) == "text"
    assert battle_phase(_snapshot(in_battle=0, battle=None)) == "ended"
    assert battle_phase(_snapshot(in_battle=0, battle=None, party_hp=0)) == "blackout"
    assert battle_phase(_snapshot(in_battle=0, battle=None), battle_wipe_seen=True) == "blackout"


def test_two_option_menu_ready_filters_completed_and_message_boxes() -> None:
    assert (
        two_option_menu_ready(
            {
                "text_state": TEXT_BOX_TWO_OPTION,
                "max_menu_item": 1,
                "menu_state": 0,
                "menu_watched_keys": 0x03,
                "menu_exit_method": 0,
            }
        )
        is True
    )
    assert (
        two_option_menu_ready(
            {
                "text_state": TEXT_BOX_TWO_OPTION,
                "max_menu_item": 1,
                "menu_state": 1,
                "menu_watched_keys": 0x03,
                "menu_exit_method": TWO_OPTION_CHOSE_SECOND,
            }
        )
        is False
    )
    assert (
        two_option_menu_ready(
            {
                "text_state": TEXT_BOX_MESSAGE,
                "max_menu_item": 1,
                "menu_state": 0,
                "top_menu_y": 8,
            }
        )
        is False
    )


def test_battle_controller_move_selection_validation_and_struggle() -> None:
    not_in_battle_state = _snapshot(in_battle=0, battle=None)
    idle_controller = BattleController(
        BattleEnv(
            state=lambda: not_in_battle_state,
            status=lambda: not_in_battle_state["status"],
            press=lambda _b: None,
            sequence=lambda _s: None,
            should_stop=lambda: False,
        )
    )
    assert idle_controller.battle_move(1) == {"error": "not in battle"}

    game = FakeGen1BattleMenu(remembered_index=1, start="action")
    controller = BattleController(_env_for(game))
    result = controller.battle_move(0)
    assert result["used_slot"] == 1
    assert result["selected_slot"] == 1
    assert result["selected_move"] == "Tackle"
    assert result["selected_move_id"] == TACKLE

    empty_slot_game = FakeGen1BattleMenu(remembered_index=0, start="action")
    empty_controller = BattleController(_env_for(empty_slot_game))
    missing = empty_controller.battle_move(3)
    assert missing["error"] == "no move in slot 3"
    assert "B" in empty_slot_game.presses

    zero_pp_game = FakeGen1BattleMenu(remembered_index=0, start="action", pp=(0, 30))
    zero_pp_controller = BattleController(_env_for(zero_pp_game))
    no_pp = zero_pp_controller.battle_move(1)
    assert "PP" in no_pp["error"]
    assert zero_pp_game.enemy_hp == 12

    struggle_game = FakeGen1BattleMenu(
        remembered_index=1,
        start="action",
        pp=(0, 0),
        struggle_menu_return_polls=2,
    )
    struggle_controller = BattleController(_env_for(struggle_game))
    struggled = struggle_controller.battle_move(2)
    assert struggled["struggle"] is True
    assert struggled["selected_slot"] is None
    assert struggled["selected_move"] == "Struggle"
    assert struggled["selected_move_id"] == STRUGGLE_MOVE_ID

    ko_game = FakeGen1BattleMenu(remembered_index=0, start="action", enemy_hp=4)
    ko_controller = BattleController(_env_for(ko_game))
    ko = ko_controller.battle_move(1)
    assert ko["battle_over"] is True
    assert ko["outcome"] == "won"
    assert ko["selected_move"] == "Tackle"

    slot2_game = FakeGen1BattleMenu(remembered_index=0, start="action")
    slot2_controller = BattleController(_env_for(slot2_game))
    slot2 = slot2_controller.battle_move(2)
    assert slot2["selected_slot"] == 2
    assert slot2["selected_move"] == "Tail Whip"
    assert slot2["selected_move_id"] == TAIL_WHIP


def test_battle_controller_choice_prompts_send_no_buttons() -> None:
    yes_no_game = FakeGen1BattleMenu(start="yes_no")
    controller = BattleController(_env_for(yes_no_game))
    result = controller.battle_move(1)
    assert result["status"] == "yes_no"
    assert result["phase"] == "yes_no"
    assert yes_no_game.presses == []

    safari_game = FakeGen1BattleMenu(start="safari")
    safari_controller = BattleController(_env_for(safari_game))
    safari_result = safari_controller.battle_move(1)
    assert safari_result["status"] == "in_transition"
    assert safari_result["phase"] == "safari_menu"
    assert safari_game.presses == []


def test_battle_controller_run_away_outcomes() -> None:
    idle_state = _snapshot(in_battle=0, battle=None)
    idle = BattleController(
        BattleEnv(
            state=lambda: idle_state,
            status=lambda: idle_state["status"],
            press=lambda _b: None,
            sequence=lambda _s: None,
            should_stop=lambda: False,
        )
    )
    assert idle.run_away() == {"error": "not in battle"}

    trainer_state = _snapshot(battle={**_wild_battle(), "kind": "trainer"})
    trainer_presses: list[str] = []
    trainer = BattleController(
        BattleEnv(
            state=lambda: trainer_state,
            status=lambda: trainer_state["status"],
            press=trainer_presses.append,
            sequence=lambda _s: None,
            should_stop=lambda: False,
        )
    )
    assert "trainer" in trainer.run_away()["error"]
    assert trainer_presses == []

    yes_no_game = FakeGen1BattleMenu(start="yes_no")
    yes_no_run = BattleController(_env_for(yes_no_game)).run_away()
    assert yes_no_run["status"] == "yes_no"
    assert yes_no_run["escaped"] is False
    assert yes_no_game.presses == []

    class _WildFleeSim:
        def __init__(self, *, escape: bool, blackout: bool = False) -> None:
            self.in_battle = True
            self.hp = 20
            self.escape = escape
            self.blackout = blackout
            self.presses: list[str] = []

        def state(self) -> dict[str, Any]:
            battle = _wild_battle(my_hp=self.hp) if self.in_battle else None
            return {
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {"in_battle": 1 if self.in_battle else 0},
                "status": {
                    "map_id": 12,
                    "money": 1000,
                    "battle": battle,
                    "battle_result": 2 if (not self.in_battle and self.escape) else 0,
                    "party": [
                        {
                            "slot": 1,
                            "species": "Squirtle",
                            "nickname": "SQUIRTLE",
                            "level": 5,
                            "hp": self.hp,
                            "max_hp": 20,
                        }
                    ],
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            if button == "A" and self.in_battle:
                if self.escape:
                    self.in_battle = False
                elif self.blackout:
                    self.hp = 0
                    self.in_battle = False

        def sequence(self, _steps: list[dict[str, Any]]) -> None:
            return None

    escaped_sim = _WildFleeSim(escape=True)
    escaped_ctrl = BattleController(_env_for(escaped_sim))
    escaped = escaped_ctrl.run_away()
    assert escaped == {"attempts": 1, "escaped": True, "outcome": "escaped"}
    assert escaped_ctrl.run_confirmed is True

    stuck_sim = _WildFleeSim(escape=False)
    stuck_ctrl = BattleController(_env_for(stuck_sim))
    stuck = stuck_ctrl.run_away()
    assert stuck == {"attempts": 3, "escaped": False}

    wipe_sim = _WildFleeSim(escape=False, blackout=True)
    wipe_ctrl = BattleController(_env_for(wipe_sim))
    wiped = wipe_ctrl.run_away()
    assert wiped == {"attempts": 1, "escaped": False, "outcome": "blackout"}


def test_battle_end_outcome_ignores_stale_run_result_on_teleport() -> None:
    before = {
        "map_id": 12,
        "money": 500,
        "battle": _wild_battle(),
        "battle_result": 2,
        "party": [{"level": 5, "hp": 20, "max_hp": 20}],
    }
    after = {
        "map_id": 12,
        "money": 500,
        "battle": None,
        "battle_result": 2,
        "party": [{"level": 5, "hp": 20, "max_hp": 20}],
    }
    assert (
        battle_end_outcome(before, after, via_run=True, run_confirmed=False)
        == "ended"
    )


def test_gym_agent_battle_state_properties_stay_synced_with_controller() -> None:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        agent = GymAgent()

    agent._battle_wipe_seen = True
    agent._last_enemy_hp = 7
    agent._run_confirmed = True
    assert agent._battle.battle_wipe_seen is True
    assert agent._battle.last_enemy_hp == 7
    assert agent._battle.run_confirmed is True

    agent._battle.battle_wipe_seen = False
    agent._battle.last_enemy_hp = None
    agent._battle.run_confirmed = False
    assert agent._battle_wipe_seen is False
    assert agent._last_enemy_hp is None
    assert agent._run_confirmed is False
