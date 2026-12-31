"""Regression tests for Eval Loop Iter 3 (PR 94).

Covers:
  - Fix 1: eval battle_move() multi-box trainer KO / EXP / level-up / send-out drain
    with strict wIsInBattle != 0 and corroborated-menu stop invariants.
  - Fix 2: eval press() 20f post-dialogue_closed wait-only settle catching delayed
    trainer battle wipes + eval goto()/move() wait-only dialogue/battle interrupt settle.
  - Fix 3: fair locally-observable overworld TALL GRASS: line from live wGrassTile
    with verified Gen 1 bottom-left 8px sub-tile (2x, 2y+1) indexing.
"""
from __future__ import annotations

from typing import Any, Callable
from unittest.mock import MagicMock, patch

from env.collision_gen1 import OVERWORLD_TILESET, read_collision_gen1
from env.symbols import SymbolMap
from harness.actions.battle import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_LEARN_MENU_X,
    BATTLE_LEARN_MENU_Y,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_PARTY_MENU_X,
    BATTLE_PARTY_MENU_Y,
    BATTLE_TEXT_SETTLE_STEP_FRAMES,
    BIT_TRAINER_BATTLE,
    MAX_POST_KO_DISMISS_PRESSES,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
)
from harness.actions.raw import (
    INTERACT_SETTLE_STEP_FRAMES,
    POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES,
)
from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.runtime.autoplay import BIT_SCRIPTED_NPC_MOVEMENT


def _make_agent(config: HarnessConfig) -> GymAgent:
    agent = GymAgent(config=config, llm=MagicMock())
    agent._emit_safe = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    return agent


class _TrainerKoMultiBoxSim:
    """Simulates Gen 1 battle_move() hitting a trainer KO with multiple post-KO boxes.

    Stale move_select WRAM remains in memory when Critical hit! ▼ appears, matching
    real Pokemon Blue traces where _flush_battle_turn exits early on stale menu bytes.
    """

    def __init__(
        self,
        *,
        stages: list[dict[str, Any]],
        advance_frames: bool = True,
        stop_after_presses: int | None = None,
    ) -> None:
        self.stages = stages
        self.stage_idx = -1
        self.advance_frames = advance_frames
        self.stop_after_presses = stop_after_presses
        self.pp = 15
        self.frame = 1000
        self.presses: list[str] = []
        self.presses_after_in_battle_zero: list[str] = []
        self.presses_on_menu: list[str] = []
        self.waits: list[int] = []
        self.post_exit_wait_frames = 0
        self.phase = "move_select"
        self.in_battle = 2
        self.enemy_hp = 35
        self.control = "BATTLE"
        self.screen_text: str | None = ""
        self.menu: dict[str, Any] | None = None
        self.text_state = 0
        self.top_menu_x = BATTLE_MOVE_MENU_X
        self.top_menu_y = BATTLE_MOVE_MENU_Y
        self.max_menu_item = 2
        self.menu_state = 1
        self.move_menu_type = 0
        self.font_loaded = 1
        self.window_y = 0x60
        self.my_hp = 140
        self._scrolling_remaining: list[str] = []

    def should_stop(self) -> bool:
        return (
            self.stop_after_presses is not None
            and len(self.presses) >= self.stop_after_presses
        )

    def _apply_stage(self, idx: int) -> None:
        self.stage_idx = idx
        stage = self.stages[idx]
        self.in_battle = stage.get("in_battle", self.in_battle)
        self.enemy_hp = stage.get("enemy_hp", self.enemy_hp)
        self.control = stage.get("control", "BATTLE" if self.in_battle else "DIALOGUE")
        self.menu = stage.get("menu", None)
        self.text_state = stage.get("text_state", 0)
        self.top_menu_x = stage.get("top_menu_x", BATTLE_MOVE_MENU_X)
        self.top_menu_y = stage.get("top_menu_y", BATTLE_MOVE_MENU_Y)
        self.max_menu_item = stage.get("max_menu_item", 2)
        self.menu_state = stage.get("menu_state", 1)
        self.move_menu_type = stage.get("move_menu_type", 0)
        self.font_loaded = stage.get("font_loaded", 1)
        self.window_y = stage.get("window_y", 0x60)
        self.my_hp = stage.get("my_hp", self.my_hp)
        scroll = list(stage.get("scroll") or [])
        if scroll:
            self.screen_text = scroll[0]
            self._scrolling_remaining = scroll[1:]
        else:
            self.screen_text = stage.get("screen_text", "")
            self._scrolling_remaining = []

    def state(self) -> dict[str, Any]:
        battle: dict[str, Any] | None = None
        if self.in_battle:
            battle = {
                "kind": "trainer",
                "enemy_species": "Ekans" if self.enemy_hp > 0 and self.stage_idx > 0 else "Rattata",
                "enemy_level": 14,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": 35,
                "my": {
                    "species": "Charizard",
                    "level": 46 if self.stage_idx >= 3 else 45,
                    "hp": self.my_hp,
                    "max_hp": 140,
                    "moves": [
                        {"slot": 1, "name": "Slash", "pp": self.pp, "max_pp": 20},
                        {"slot": 2, "name": "Ember", "pp": 25, "max_pp": 25},
                    ],
                },
            }
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "in_battle": self.in_battle,
                "menu_state": self.menu_state,
                "max_menu_item": self.max_menu_item,
                "top_menu_x": self.top_menu_x,
                "top_menu_y": self.top_menu_y,
                "text_state": self.text_state,
                "menu_watched_keys": 0x03,
                "menu_exit_method": 0,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "move_menu_type": self.move_menu_type,
                "player_selected_move": 163,
                "player_move_list_index": 0,
            },
            "status": {
                "map_id": 15,
                "map_name": "Route 24",
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": battle,
                "battle_result": 0 if not self.in_battle else None,
                "party": [
                    {
                        "slot": 1,
                        "nickname": "CHARIZARD",
                        "species": "Charizard",
                        "level": 45,
                        "hp": self.my_hp,
                        "max_hp": 140,
                    },
                    {
                        "slot": 2,
                        "nickname": "PIDGEY",
                        "species": "Pidgey",
                        "level": 10,
                        "hp": 30,
                        "max_hp": 30,
                    },
                ],
                "money": 4000,
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.in_battle == 0:
            self.presses_after_in_battle_zero.append(button)
        if self.stage_idx >= 0 and self.stages[self.stage_idx].get("is_menu"):
            self.presses_on_menu.append(button)
        if self.advance_frames:
            self.frame += 8
        if self.phase == "move_select" and button == "A":
            self.phase = "post_ko"
            self.pp -= 1
            self.enemy_hp = 0
            self.text_state = TEXT_BOX_MESSAGE
            self.screen_text = "CHARIZARD used / SLASH!"
            return
        if self.phase == "post_ko" and button == "A":
            if self.stage_idx + 1 < len(self.stages):
                self._apply_stage(self.stage_idx + 1)

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                if self.advance_frames:
                    self.frame += frames
                if self._scrolling_remaining and frames == BATTLE_TEXT_SETTLE_STEP_FRAMES:
                    self.screen_text = self._scrolling_remaining.pop(0)
                if self.in_battle == 0:
                    self.post_exit_wait_frames += frames
                    if self.post_exit_wait_frames >= 30:
                        self.control = "OVERWORLD"
                        self.font_loaded = 0
                        self.window_y = 0x90
                        self.screen_text = None


def test_fix1_battle_move_drains_multi_box_ko_exp_level_up_stat_box_and_stops_on_fight() -> None:
    stages = [
        {"enemy_hp": 0, "screen_text": "Critical hit! / ▼"},
        {
            "enemy_hp": 0,
            "scroll": ["Enemy RATTATA", "Enemy RATTATA / fainted! ▼"],
        },
        {"enemy_hp": 0, "screen_text": "CHARIZARD gained / 69 EXP. Points! ▼"},
        {"enemy_hp": 0, "screen_text": "CHARIZARD grew / to level 46! ▼"},
        {
            "enemy_hp": 0,
            "screen_text": "ATTACK 102 / DEFENSE 98 / SPEED 95 / SPECIAL 105",
        },
        {"enemy_hp": 40, "screen_text": "JR.TRAINER♂ sent / out EKANS! ▼"},
        {
            "enemy_hp": 40,
            "screen_text": "▶FIGHT PKMN / ITEM RUN",
            "menu": {"kind": "battle_action", "cursor": 0, "selected": "FIGHT", "items": ["FIGHT", "PKMN", "ITEM", "RUN"]},
            "top_menu_x": BATTLE_ACTION_MENU_LEFT_X,
            "top_menu_y": BATTLE_ACTION_MENU_Y,
            "max_menu_item": 1,
            "menu_state": 0,
            "is_menu": True,
        },
    ]
    sim = _TrainerKoMultiBoxSim(stages=stages)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=sim.state),
        patch.object(eval_agent, "press", side_effect=sim.press),
        patch.object(eval_agent, "sequence", side_effect=sim.sequence),
    ):
        res = eval_agent._tool_battle_move(1)

    assert res["battle_over"] is False
    assert sim.stage_idx == len(stages) - 1
    assert sim.screen_text == "▶FIGHT PKMN / ITEM RUN"
    assert sim.presses_on_menu == []
    assert sim.presses_after_in_battle_zero == []

    stream_sim = _TrainerKoMultiBoxSim(stages=stages)
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with (
        patch.object(stream_agent, "state", side_effect=stream_sim.state),
        patch.object(stream_agent, "press", side_effect=stream_sim.press),
        patch.object(stream_agent, "sequence", side_effect=stream_sim.sequence),
    ):
        stream_agent._tool_battle_move(1)
    assert stream_sim.stage_idx == 0
    assert stream_sim.screen_text == "Critical hit! / ▼"


def test_fix1_battle_move_zero_a_presses_after_in_battle_zero_and_wait_only_exit() -> None:
    stages = [
        {"enemy_hp": 0, "screen_text": "Critical hit! / ▼"},
        {"enemy_hp": 0, "screen_text": "Enemy RATTATA / fainted! ▼"},
        {"enemy_hp": 0, "screen_text": "Player defeated / JR.TRAINER♂! ▼"},
        {"in_battle": 0, "enemy_hp": 0, "control": "DIALOGUE", "screen_text": ""},
    ]
    sim = _TrainerKoMultiBoxSim(stages=stages)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=sim.state),
        patch.object(eval_agent, "press", side_effect=sim.press),
        patch.object(eval_agent, "sequence", side_effect=sim.sequence),
    ):
        res = eval_agent._tool_battle_move(1)

    assert res["battle_over"] is True
    assert res["outcome"] == "won"
    assert sim.in_battle == 0
    assert sim.control == "OVERWORLD"
    assert sim.presses_after_in_battle_zero == []


def test_fix1_battle_move_stops_immediately_on_shift_yes_no_learn_move_and_faint_switch() -> None:
    shift_stages = [
        {"enemy_hp": 0, "screen_text": "Critical hit! / ▼"},
        {"enemy_hp": 0, "screen_text": "Enemy RATTATA / fainted! ▼"},
        {
            "enemy_hp": 0,
            "screen_text": "JR.TRAINER♂ is about to use EKANS. Will you change POKéMON? ▶YES NO",
            "text_state": TEXT_BOX_TWO_OPTION,
            "menu": {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
            "top_menu_y": 0x07,
            "max_menu_item": 1,
            "menu_state": 0,
            "is_menu": True,
        },
    ]
    shift_sim = _TrainerKoMultiBoxSim(stages=shift_stages)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=shift_sim.state),
        patch.object(eval_agent, "press", side_effect=shift_sim.press),
        patch.object(eval_agent, "sequence", side_effect=shift_sim.sequence),
    ):
        res_shift = eval_agent._tool_battle_move(1)
    assert res_shift["battle_over"] is False
    assert shift_sim.stage_idx == 2
    assert shift_sim.presses_on_menu == []

    learn_stages = [
        {"enemy_hp": 0, "screen_text": "CHARIZARD grew / to level 46! ▼"},
        {
            "enemy_hp": 0,
            "screen_text": "Which move should / be forgotten?",
            "top_menu_x": BATTLE_LEARN_MENU_X,
            "top_menu_y": BATTLE_LEARN_MENU_Y,
            "max_menu_item": 3,
            "menu_state": 0,
            "move_menu_type": 2,
            "is_menu": True,
        },
    ]
    learn_sim = _TrainerKoMultiBoxSim(stages=learn_stages)
    with (
        patch.object(eval_agent, "state", side_effect=learn_sim.state),
        patch.object(eval_agent, "press", side_effect=learn_sim.press),
        patch.object(eval_agent, "sequence", side_effect=learn_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    assert learn_sim.stage_idx == 1
    assert learn_sim.presses_on_menu == []

    faint_stages = [
        {"enemy_hp": 0, "my_hp": 0, "screen_text": "CHARIZARD fainted! ▼"},
        {
            "enemy_hp": 0,
            "my_hp": 0,
            "screen_text": "Bring out which / POKéMON?",
            "top_menu_x": BATTLE_PARTY_MENU_X,
            "top_menu_y": BATTLE_PARTY_MENU_Y,
            "max_menu_item": 1,
            "menu_state": 0,
            "menu": {"kind": "party", "cursor": 0, "selected": "PIDGEY", "items": ["CHARIZARD", "PIDGEY"]},
            "is_menu": True,
        },
    ]
    faint_sim = _TrainerKoMultiBoxSim(stages=faint_stages)
    with (
        patch.object(eval_agent, "state", side_effect=faint_sim.state),
        patch.object(eval_agent, "press", side_effect=faint_sim.press),
        patch.object(eval_agent, "sequence", side_effect=faint_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    assert faint_sim.stage_idx == 1
    assert faint_sim.presses_on_menu == []


def test_fix1_battle_move_post_ko_respects_press_cap_frame_stall_and_should_stop() -> None:
    many_stages = [
        {"enemy_hp": 0, "screen_text": f"BOX {i} / ▼"}
        for i in range(MAX_POST_KO_DISMISS_PRESSES + 6)
    ]
    cap_sim = _TrainerKoMultiBoxSim(stages=many_stages)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=cap_sim.state),
        patch.object(eval_agent, "press", side_effect=cap_sim.press),
        patch.object(eval_agent, "sequence", side_effect=cap_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    assert cap_sim.stage_idx == MAX_POST_KO_DISMISS_PRESSES

    stall_sim = _TrainerKoMultiBoxSim(stages=many_stages, advance_frames=False)
    with (
        patch.object(eval_agent, "state", side_effect=stall_sim.state),
        patch.object(eval_agent, "press", side_effect=stall_sim.press),
        patch.object(eval_agent, "sequence", side_effect=stall_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    assert stall_sim.stage_idx == 1

    stop_sim = _TrainerKoMultiBoxSim(stages=many_stages, stop_after_presses=3)
    with (
        patch.object(eval_agent, "state", side_effect=stop_sim.state),
        patch.object(eval_agent, "press", side_effect=stop_sim.press),
        patch.object(eval_agent, "sequence", side_effect=stop_sim.sequence),
        patch.object(eval_agent, "should_stop", side_effect=stop_sim.should_stop),
    ):
        eval_agent._tool_battle_move(1)
    assert len(stop_sim.presses) == 3


class _DelayedWipePressSim:
    """Simulates pressing A on a trainer's pre-battle box with a transient OVERWORLD gap."""

    def __init__(
        self,
        *,
        trigger_wipe_after_frames: int | None,
        wipe_duration_frames: int = 80,
        advance_frames: bool = True,
    ) -> None:
        self.trigger_wipe_after_frames = trigger_wipe_after_frames
        self.wipe_duration_frames = wipe_duration_frames
        self.advance_frames = advance_frames
        self.frame = 500
        self.elapsed_since_close = 0
        self.closed = False
        self.control = "DIALOGUE"
        self.screen_text: str | None = "You looked at me! / ▼"
        self.in_battle = 0
        self.battle: dict[str, Any] | None = None
        self.font_loaded = 1
        self.window_y = 0x60
        self.status_flags7 = 0
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": 10,
                "y": 14,
                "facing": 0x04,
                "in_battle": self.in_battle,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "text_state": 0,
                "status_flags5": 0,
                "status_flags7": self.status_flags7,
            },
            "status": {
                "map_id": 35,
                "map_name": "Route 24",
                "position": {"x": 10, "y": 14},
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": None,
                "battle": self.battle,
                "objects": [],
                "exits": [],
                "connections": {},
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.advance_frames:
            self.frame += 8
        if button == "A" and not self.closed:
            self.closed = True
            self.elapsed_since_close = 0
            self.control = "OVERWORLD"
            self.screen_text = None
            self.font_loaded = 0
            self.window_y = 0x90

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                if self.advance_frames:
                    self.frame += frames
                if self.closed and self.trigger_wipe_after_frames is not None:
                    self.elapsed_since_close += frames
                    if self.elapsed_since_close >= self.trigger_wipe_after_frames + self.wipe_duration_frames:
                        self.control = "BATTLE"
                        self.in_battle = 2
                        self.font_loaded = 1
                        self.window_y = 0x60
                        self.battle = {
                            "kind": "trainer",
                            "enemy_species": "Rattata",
                            "enemy_level": 14,
                            "enemy_hp": 35,
                            "enemy_max_hp": 35,
                        }
                        self.screen_text = "LASS wants / to fight! ▼"
                    elif self.elapsed_since_close >= self.trigger_wipe_after_frames:
                        self.control = "DIALOGUE"
                        self.font_loaded = 1
                        self.window_y = 0x60
                        self.status_flags7 = BIT_TRAINER_BATTLE
                        self.screen_text = ""


def _run_press(agent: GymAgent, sim: _DelayedWipePressSim, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=sim.state),
        patch.object(agent, "press", side_effect=sim.press),
        patch.object(agent, "sequence", side_effect=sim.sequence),
    ):
        return agent._tool_press(buttons)


def test_fix2_press_post_dialogue_close_settle_catches_delayed_trainer_wipe_and_preserves_clean_close() -> None:
    single_sim = _DelayedWipePressSim(trigger_wipe_after_frames=40, wipe_duration_frames=60)
    single_res = _run_press(_make_agent(HarnessConfig.eval_preset()), single_sim, ["A"])
    assert single_sim.presses == ["A"]
    assert single_res["in_battle"] is True
    assert single_res["stopped_reason"] == "battle_started"
    assert single_sim.screen_text == "LASS wants / to fight! ▼"

    batch_sim = _DelayedWipePressSim(trigger_wipe_after_frames=40, wipe_duration_frames=60)
    batch_res = _run_press(_make_agent(HarnessConfig.eval_preset()), batch_sim, ["A", "A", "A"])
    assert batch_sim.presses == ["A"]
    assert batch_res["in_battle"] is True
    assert batch_res["stopped_reason"] == "battle_started"
    assert batch_sim.screen_text == "LASS wants / to fight! ▼"

    clean_sim = _DelayedWipePressSim(trigger_wipe_after_frames=None)
    clean_res = _run_press(_make_agent(HarnessConfig.eval_preset()), clean_sim, ["A", "A"])
    assert clean_sim.presses == ["A"]
    assert clean_res["in_battle"] is False
    assert clean_res["stopped_reason"] == "dialogue_closed"
    assert clean_sim.waits.count(POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES) == 2

    stall_sim = _DelayedWipePressSim(trigger_wipe_after_frames=None, advance_frames=False)
    stall_res = _run_press(_make_agent(HarnessConfig.eval_preset()), stall_sim, ["A", "A"])
    assert stall_sim.presses == ["A"]
    assert stall_res["stopped_reason"] == "dialogue_closed"
    assert stall_sim.waits.count(POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES) == 1

    stream_sim = _DelayedWipePressSim(trigger_wipe_after_frames=40, wipe_duration_frames=60)
    stream_res = _run_press(_make_agent(HarnessConfig.stream_preset()), stream_sim, ["A"])
    assert stream_sim.presses == ["A"]
    assert stream_res["in_battle"] is False
    assert POST_DIALOGUE_CLOSE_SETTLE_STEP_FRAMES not in stream_sim.waits


class _NavInterruptSim:
    """Simulates goto()/move() interrupted by scripted dialogue or trainer battle wipe."""

    def __init__(
        self,
        *,
        interrupt_kind: str,
        start_x: int = 2,
        start_y: int = 4,
        trigger_y: int = 3,
    ) -> None:
        self.interrupt_kind = interrupt_kind
        self.x = start_x
        self.y = start_y
        self.trigger_y = trigger_y
        self.facing = 0x04
        self.frame = 500
        self.triggered = False
        self.wait_after_trigger = 0
        self.control = "OVERWORLD"
        self.screen_text: str | None = None
        self.font_loaded = 0
        self.window_y = 0x90
        self.status_flags5 = 0
        self.status_flags7 = 0
        self.in_battle = 0
        self.battle: dict[str, Any] | None = None
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": self.x,
                "y": self.y,
                "facing": self.facing,
                "in_battle": self.in_battle,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "text_state": TEXT_BOX_MESSAGE if self.control == "DIALOGUE" else 0,
                "status_flags5": self.status_flags5,
                "status_flags7": self.status_flags7,
            },
            "status": {
                "map_id": 1,
                "map_name": "Viridian City",
                "position": {"x": self.x, "y": self.y},
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": None,
                "battle": self.battle,
                "objects": [],
                "exits": [],
                "connections": {},
                "collision": {
                    "width": 6,
                    "height": 6,
                    "impassable": [],
                    "cut_trees": [],
                    "grass_tiles": [],
                    "hops": [],
                    "pair_edges": [],
                },
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.frame += 16
        if self.triggered:
            return
        if button == "UP":
            self.facing = 0x04
            self.y -= 1
            if self.y <= self.trigger_y:
                self.triggered = True
                self.wait_after_trigger = 0
                if self.interrupt_kind == "mid_print_dialogue":
                    self.control = "DIALOGUE"
                    self.font_loaded = 1
                    self.window_y = 0x60
                    self.screen_text = "You"
                elif self.interrupt_kind == "empty_dialogue":
                    self.control = "DIALOGUE"
                    self.font_loaded = 1
                    self.window_y = 0x60
                    self.status_flags5 = BIT_SCRIPTED_NPC_MOVEMENT
                    self.screen_text = ""
                elif self.interrupt_kind == "trainer_wipe":
                    self.control = "DIALOGUE"
                    self.font_loaded = 1
                    self.window_y = 0x60
                    self.status_flags7 = BIT_TRAINER_BATTLE
                    self.screen_text = ""

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                self.frame += frames
                if not self.triggered:
                    continue
                self.wait_after_trigger += frames
                if self.interrupt_kind == "mid_print_dialogue":
                    if self.wait_after_trigger >= 44:
                        self.screen_text = "You can't go / through here! ▼"
                    elif self.wait_after_trigger >= 34:
                        self.screen_text = "You can't go"
                elif self.interrupt_kind == "empty_dialogue":
                    if self.wait_after_trigger >= 74:
                        self.status_flags5 = 0
                        self.screen_text = "Hey! Wait up! / Come here! ▼"
                    elif self.wait_after_trigger >= 54:
                        self.screen_text = "Hey! Wait"
                elif self.interrupt_kind == "trainer_wipe":
                    if self.wait_after_trigger >= 84:
                        self.control = "BATTLE"
                        self.in_battle = 2
                        self.battle = {
                            "kind": "trainer",
                            "enemy_species": "Rattata",
                            "enemy_level": 11,
                            "enemy_hp": 30,
                            "enemy_max_hp": 30,
                        }
                        self.screen_text = "YOUNGSTER wants / to fight! ▼"


def test_fix2_eval_goto_and_move_settle_scripted_dialogue_and_battle_wipe_wait_only() -> None:
    goto_sim = _NavInterruptSim(interrupt_kind="mid_print_dialogue")
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=goto_sim.state),
        patch.object(eval_agent, "press", side_effect=goto_sim.press),
        patch.object(eval_agent, "sequence", side_effect=goto_sim.sequence),
    ):
        res_goto = eval_agent._tool_goto(2, 1)
    assert res_goto["arrived"] is False
    assert res_goto["interrupted"] == "interrupted by dialogue"
    assert goto_sim.screen_text == "You can't go / through here! ▼"
    assert "A" not in goto_sim.presses
    assert "B" not in goto_sim.presses

    move_sim = _NavInterruptSim(interrupt_kind="empty_dialogue")
    with (
        patch.object(eval_agent, "state", side_effect=move_sim.state),
        patch.object(eval_agent, "press", side_effect=move_sim.press),
        patch.object(eval_agent, "sequence", side_effect=move_sim.sequence),
    ):
        res_move = eval_agent._tool_move("UP", 3)
    assert res_move["walked"] == 1
    assert move_sim.screen_text == "Hey! Wait up! / Come here! ▼"
    assert "A" not in move_sim.presses
    assert "B" not in move_sim.presses

    wipe_sim = _NavInterruptSim(interrupt_kind="trainer_wipe")
    with (
        patch.object(eval_agent, "state", side_effect=wipe_sim.state),
        patch.object(eval_agent, "press", side_effect=wipe_sim.press),
        patch.object(eval_agent, "sequence", side_effect=wipe_sim.sequence),
    ):
        res_wipe = eval_agent._tool_goto(2, 1)
    assert res_wipe["in_battle"] is True
    assert res_wipe["interrupted"] == "interrupted by trainer battle"
    assert wipe_sim.screen_text == "YOUNGSTER wants / to fight! ▼"
    assert "A" not in wipe_sim.presses

    stream_sim = _NavInterruptSim(interrupt_kind="mid_print_dialogue")
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with (
        patch.object(stream_agent, "state", side_effect=stream_sim.state),
        patch.object(stream_agent, "press", side_effect=stream_sim.press),
        patch.object(stream_agent, "sequence", side_effect=stream_sim.sequence),
    ):
        stream_agent._tool_move("UP", 1)
    assert stream_sim.screen_text == "You"
    assert INTERACT_SETTLE_STEP_FRAMES not in stream_sim.waits


def _grass_symbols(*, include_grass_symbol: bool = True) -> SymbolMap:
    labels: dict[str, int] = {
        "wCurMapWidth": 0xD100,
        "wCurMapHeight": 0xD101,
        "wOverworldMap": 0xC000,
        "wOverworldMapEnd": 0xC200,
        "wCurMapTileset": 0xD102,
        "wTilesetBlocksPtr": 0xD103,
        "wTilesetCollisionPtr": 0xD105,
        "wTilesetBank": 0xD107,
    }
    if include_grass_symbol:
        labels["wGrassTile"] = 0xD535
    return SymbolMap(labels=labels)


def test_fix3_read_collision_gen1_grass_tiles_bottom_left_8px_subtile_indexing() -> None:
    memory: dict[int, int] = {addr: 0 for addr in range(0xC000, 0xC200)}
    rom_bank1: dict[int, int] = {addr: 0 for addr in range(0x4000, 0x4200)}

    memory[0xD100] = 1
    memory[0xD101] = 1
    memory[0xD102] = OVERWORLD_TILESET
    memory[0xD103] = 0x00
    memory[0xD104] = 0x40
    memory[0xD105] = 0x00
    memory[0xD106] = 0x41
    memory[0xD107] = 1
    memory[0xD535] = 0x52

    rom_bank1[0x4100] = 0x01
    rom_bank1[0x4101] = 0x52
    rom_bank1[0x4102] = 0xFF

    block_base = 0x4000
    for i in range(16):
        rom_bank1[block_base + i] = 0x01

    rom_bank1[block_base + 0 * 4 + 0] = 0x52
    rom_bank1[block_base + 0 * 4 + 1] = 0x52
    rom_bank1[block_base + 1 * 4 + 1] = 0x52
    rom_bank1[block_base + 1 * 4 + 0] = 0x01

    rom_bank1[block_base + 1 * 4 + 2] = 0x52

    rom_bank1[block_base + 3 * 4 + 0] = 0x52

    rom_bank1[block_base + 3 * 4 + 2] = 0x01

    stride = 1 + 6
    memory[0xC000 + 3 * stride + 3] = 0

    read_byte: Callable[[int], int] = lambda addr: int(memory.get(addr, 0))
    read_rom_byte: Callable[[int, int], int] = lambda bank, addr: int(
        rom_bank1.get(addr, 0) if addr >= 0x4000 else memory.get(addr, 0)
    )

    collision = read_collision_gen1(_grass_symbols(), read_byte, read_rom_byte)
    assert collision is not None
    assert collision["grass_tiles"] == [[1, 0], [0, 1]]

    memory[0xD535] = 0xFF
    no_grass = read_collision_gen1(_grass_symbols(), read_byte, read_rom_byte)
    assert no_grass is not None
    assert no_grass["grass_tiles"] == []

    memory[0xD535] = 0x00
    zero_grass = read_collision_gen1(_grass_symbols(), read_byte, read_rom_byte)
    assert zero_grass is not None
    assert zero_grass["grass_tiles"] == []

    memory[0xD535] = 0x52
    missing_sym = read_collision_gen1(
        _grass_symbols(include_grass_symbol=False), read_byte, read_rom_byte
    )
    assert missing_sym is not None
    assert missing_sym["grass_tiles"] == []

    memory[0xD535] = 0x77
    impassable_grass = read_collision_gen1(_grass_symbols(), read_byte, read_rom_byte)
    assert impassable_grass is not None
    assert impassable_grass["grass_tiles"] == []


def _overworld_grass_state(
    *,
    x: int,
    y: int,
    grass_tiles: list[list[int]],
    impassable: list[list[int]] | None = None,
    in_battle: bool = False,
) -> dict[str, Any]:
    return {
        "frame": 100,
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {
            "x": x,
            "y": y,
            "facing": 0x00,
            "in_battle": 1 if in_battle else 0,
            "font_loaded": 0,
            "window_y": 0x90,
            "text_state": 0,
            "status_flags5": 0,
            "status_flags7": 0,
        },
        "status": {
            "game_started": True,
            "map_id": 16,
            "map_name": "Route 5",
            "position": {"x": x, "y": y},
            "control": "BATTLE" if in_battle else "OVERWORLD",
            "screen_text": None,
            "menu": None,
            "battle": (
                {
                    "kind": "wild",
                    "enemy_species": "Oddish",
                    "enemy_level": 13,
                    "enemy_hp": 35,
                    "enemy_max_hp": 35,
                    "my": {"species": "Blastoise", "hp": 120, "max_hp": 120, "moves": []},
                }
                if in_battle
                else None
            ),
            "party": [
                {
                    "slot": 1,
                    "nickname": "BLASTOISE",
                    "species": "Blastoise",
                    "level": 36,
                    "hp": 120,
                    "max_hp": 120,
                    "moves": [],
                }
            ],
            "money": 3000,
            "badges": ["Boulder"],
            "objects": [],
            "exits": [],
            "connections": {"north": "Cerulean City", "south": "Saffron City"},
            "collision": {
                "width": 8,
                "height": 8,
                "impassable": impassable or [],
                "cut_trees": [],
                "grass_tiles": grass_tiles,
                "hops": [],
                "pair_edges": [],
            },
        },
    }


def test_fix3_eval_observation_tall_grass_line_and_stream_battle_omission() -> None:
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    wall_col = [[4, y] for y in range(8)]

    mixed_state = _overworld_grass_state(
        x=1,
        y=1,
        grass_tiles=[[2, 1], [3, 1], [6, 2], [6, 3]],
        impassable=wall_col,
    )
    with patch.object(eval_agent, "state", return_value=mixed_state):
        obs_mixed = eval_agent._observation_text(mixed_state["status"])
    assert (
        "TALL GRASS: reachable at (2,1) (nearest; 2 reachable grass tiles), 2 more unreachable from here"
        in obs_mixed
    )

    standing_state = _overworld_grass_state(
        x=2,
        y=1,
        grass_tiles=[[2, 1], [3, 1]],
        impassable=wall_col,
    )
    with patch.object(eval_agent, "state", return_value=standing_state):
        obs_standing = eval_agent._observation_text(standing_state["status"])
    assert "TALL GRASS: reachable at (2,1) (you are in tall grass)" in obs_standing
    assert "2 reachable grass tiles" in obs_standing

    unreachable_only_state = _overworld_grass_state(
        x=1,
        y=1,
        grass_tiles=[[6, 2], [6, 3], [7, 3]],
        impassable=wall_col,
    )
    with patch.object(eval_agent, "state", return_value=unreachable_only_state):
        obs_unreach = eval_agent._observation_text(unreachable_only_state["status"])
    assert (
        "TALL GRASS: none reachable from here (3 grass tiles on this map near (6,2) — behind ledges/obstacles)"
        in obs_unreach
    )

    no_grass_state = _overworld_grass_state(x=1, y=1, grass_tiles=[], impassable=wall_col)
    with patch.object(eval_agent, "state", return_value=no_grass_state):
        obs_none = eval_agent._observation_text(no_grass_state["status"])
    assert "TALL GRASS:" not in obs_none

    battle_state = _overworld_grass_state(
        x=2,
        y=1,
        grass_tiles=[[2, 1], [3, 1]],
        impassable=wall_col,
        in_battle=True,
    )
    with patch.object(eval_agent, "state", return_value=battle_state):
        obs_battle = eval_agent._observation_text(battle_state["status"])
    assert "TALL GRASS:" not in obs_battle

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", return_value=mixed_state):
        obs_stream = stream_agent._observation_text(mixed_state["status"])
    assert "TALL GRASS:" not in obs_stream
