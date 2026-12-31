"""Regression tests for Eval Loop Iter 4 (PR 95).

Covers:
  - Fix 1: multi-button eval press() captures distinct intermediate dialogue boxes
    in chronological order (without extra emulator frames/presses) and surfaces
    them in LAST INPUT:, leaving single-button, non-dialogue, and stream_preset()
    behavior untouched.
  - Fix 2: Gen 1 battle_move() handles locked multi-turn moves (Bide / Thrash /
    Petal Dance / Rage / 2-turn / Hyper Beam recharge / Struggle) cleanly without
    spurious "fight menu did not open" errors, unnecessary idle wait frames, or
    overworld A-press leaks after wIsInBattle == 0.
  - Fix 3: TALL GRASS: line in eval observations is strictly gated to
    CONTROL == "OVERWORLD".
  - Invariant: EVAL_SYSTEM_PROMPT, EVAL_SYSTEM_PROMPT_BASE, EVAL_TOOLS, and
    comparability_hash match b197e5d1 verbatim.
"""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import MagicMock, patch

from harness.actions.battle import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_Y,
    MAX_FIGHT_OPEN_STATIC_POLLS,
    TEXT_BOX_MESSAGE,
)
from harness.actions.raw import (
    EMPTY_TRANSITION_STEP_FRAMES,
    INTERACT_SETTLE_STEP_FRAMES,
    MAX_DIALOGUE_SEEN_BOXES,
    MAX_DIALOGUE_SEEN_CHARS,
    _finalize_dialogue_seen,
)
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.perception.events import (
    MAX_LAST_INPUT_DIALOGUE_CHARS,
    format_last_input,
)


def _make_agent(config: HarnessConfig) -> GymAgent:
    agent = GymAgent(config=config, llm=MagicMock())
    agent._emit_safe = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    return agent


class _MultiBoxPressSim:
    """Simulates multi-button press() stepping through menu/dialogue/overworld stages."""

    def __init__(
        self,
        stages: list[dict[str, Any]],
        *,
        require_arrow_on_dialogue: bool = False,
    ) -> None:
        self.stages = [dict(stage) for stage in stages]
        self.require_arrow_on_dialogue = require_arrow_on_dialogue
        self.idx = 0
        self.frame = 1000
        self.presses: list[str] = []
        self.waits: list[int] = []
        self._scroll_queue: list[str] = list(self.stages[0].get("scroll") or [])
        self._transition_waits_remaining: int = int(
            self.stages[0].get("empty_transition_waits") or 0
        )

    def _cur(self) -> dict[str, Any]:
        return self.stages[self.idx]

    def state(self) -> dict[str, Any]:
        stage = self._cur()
        ctrl = stage.get("control", "DIALOGUE")
        in_battle = int(stage.get("in_battle", 1 if ctrl == "BATTLE" else 0))
        menu = stage.get("menu")
        text = stage.get("screen_text")
        is_open = ctrl in {"DIALOGUE", "MENU", "BATTLE"} or bool(text)
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": 4,
                "y": 4,
                "facing": 0x04,
                "in_battle": in_battle,
                "font_loaded": 1 if is_open else 0,
                "window_y": 0x60 if is_open else 0x90,
                "text_state": stage.get("text_state", TEXT_BOX_MESSAGE if ctrl == "DIALOGUE" else 0),
                "menu_state": stage.get("menu_state", 0),
                "max_menu_item": stage.get("max_menu_item", 1 if menu else 0),
                "top_menu_y": stage.get("top_menu_y", 0x07 if menu else 0),
                "top_menu_x": stage.get("top_menu_x", 0x0E if menu else 0),
                "menu_watched_keys": 0x03 if menu else 0,
                "menu_exit_method": 0,
                "status_flags5": 0,
                "status_flags7": 0,
            },
            "status": {
                "game_started": True,
                "map_id": 88,
                "map_name": "Sea Cottage",
                "position": {"x": 4, "y": 4},
                "control": ctrl,
                "screen_text": text,
                "menu": menu,
                "battle": stage.get("battle"),
                "objects": [],
                "exits": [],
                "connections": {},
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.frame += 8
        cur = self._cur()
        if (
            self.require_arrow_on_dialogue
            and button == "A"
            and cur.get("control") == "DIALOGUE"
            and cur.get("menu") is None
            and "▼" not in str(cur.get("screen_text") or "")
        ):
            return
        if self.idx + 1 < len(self.stages):
            self.idx += 1
            nxt = self.stages[self.idx]
            scroll = list(nxt.get("scroll") or [])
            self._transition_waits_remaining = int(
                nxt.get("empty_transition_waits") or 0
            )
            if self._transition_waits_remaining > 0:
                nxt["control"] = "DIALOGUE"
                nxt["screen_text"] = ""
            if scroll:
                if self._transition_waits_remaining == 0:
                    nxt["screen_text"] = scroll[0]
                    self._scroll_queue = scroll[1:]
                else:
                    self._scroll_queue = scroll
            else:
                self._scroll_queue = []

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                self.frame += frames
                if self._transition_waits_remaining > 0:
                    self._transition_waits_remaining -= 1
                    if self._transition_waits_remaining == 0:
                        cur = self.stages[self.idx]
                        if self._scroll_queue:
                            cur["screen_text"] = self._scroll_queue.pop(0)
                        elif cur.get("after_transition_control"):
                            cur["control"] = cur["after_transition_control"]
                            cur["screen_text"] = cur.get("after_transition_text", "")
                elif self._scroll_queue:
                    self.stages[self.idx]["screen_text"] = self._scroll_queue.pop(0)


def _exec_press(agent: GymAgent, sim: _MultiBoxPressSim, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=sim.state),
        patch.object(agent, "press", side_effect=sim.press),
        patch.object(agent, "sequence", side_effect=sim.sequence),
    ):
        return agent._tools.execute_tool("press", {"buttons": buttons})


def test_fix1_press_captures_bill_multi_box_dialogue_and_surfaces_in_last_input() -> None:
    bill_stages = [
        {
            "control": "MENU",
            "screen_text": "BILL: Will you help me? / ▶YES NO",
            "menu": {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
            "text_state": 0x14,
        },
        {
            "control": "DIALOGUE",
            "screen_text": "",
            "empty_transition_waits": 2,
            "scroll": [
                "Yeehah!",
                "Yeehah! Thanks,",
                "Yeehah! Thanks, / bud! ▼",
            ],
        },
        {
            "control": "DIALOGUE",
            "screen_text": "Wait till I get",
            "scroll": [
                "Wait till I get",
                "Wait till I get inside / the TELEPORTER! ▼",
            ],
        },
        {
            "control": "DIALOGUE",
            "screen_text": "When I do, go to my PC / and run the Cell Separation System! ▼",
        },
        {"control": "DIALOGUE", "screen_text": "You got it? / Don't mess up! ▼"},
        {"control": "DIALOGUE", "screen_text": "Here I go! / ▼"},
        {
            "control": "DIALOGUE",
            "screen_text": "",
            "empty_transition_waits": 3,
            "after_transition_control": "OVERWORLD",
            "after_transition_text": "",
        },
    ]
    eval_sim = _MultiBoxPressSim(bill_stages, require_arrow_on_dialogue=True)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    res = _exec_press(eval_agent, eval_sim, ["A"] * 6)

    assert res["pressed"] == ["A"] * 6
    assert eval_sim.state()["status"]["control"] == "OVERWORLD"
    assert res["dialogue_seen"] == [
        "Yeehah! Thanks, / bud!",
        "Wait till I get inside / the TELEPORTER!",
        "When I do, go to my PC / and run the Cell Separation System!",
        "You got it? / Don't mess up!",
        "Here I go!",
    ]
    assert eval_agent._last_input_line is not None
    assert "saw dialogue:" in eval_agent._last_input_line
    assert "Yeehah! Thanks, / bud!" in eval_agent._last_input_line
    assert "Wait till I get inside / the TELEPORTER!" in eval_agent._last_input_line
    assert "run the Cell Separation System!" in eval_agent._last_input_line

    with patch.object(eval_agent, "state", side_effect=eval_sim.state):
        obs = eval_agent._observation_text(eval_sim.state()["status"])
    assert "LAST INPUT: press(" in obs
    assert "Cell Separation System!" in obs

    npc_overworld_stages = [
        {"control": "OVERWORLD", "screen_text": ""},
        {
            "control": "DIALOGUE",
            "screen_text": "Welcome",
            "scroll": ["Welcome", "Welcome to / Sea Cottage! ▼"],
        },
        {"control": "DIALOGUE", "screen_text": "Check the PC! ▼"},
        {"control": "OVERWORLD", "screen_text": ""},
    ]
    npc_sim = _MultiBoxPressSim(npc_overworld_stages, require_arrow_on_dialogue=True)
    npc_res = _exec_press(eval_agent, npc_sim, ["A", "A", "A"])
    assert npc_res["pressed"] == ["A", "A", "A"]
    assert npc_sim.state()["status"]["control"] == "OVERWORLD"
    assert npc_res["dialogue_seen"] == [
        "Welcome to / Sea Cottage!",
        "Check the PC!",
    ]

    stream_sim = _MultiBoxPressSim(bill_stages)
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    stream_res = _exec_press(stream_agent, stream_sim, ["A"] * 6)
    assert "dialogue_seen" not in stream_res
    assert stream_agent._last_input_line is not None
    assert "saw dialogue:" not in stream_agent._last_input_line


def test_fix1_press_dialogue_deduplicates_unchanged_prefixes_and_excludes_final_box() -> None:
    stages = [
        {"control": "DIALOGUE", "screen_text": "Initial box 0 / ▼"},
        {"control": "DIALOGUE", "screen_text": "Initial box 0   / ▼"},
        {
            "control": "DIALOGUE",
            "screen_text": "Wait till I get",
            "scroll": ["Wait till I get", "Wait till I get inside / the TELEPORTER! ▼"],
        },
        {"control": "DIALOGUE", "screen_text": "Wait till I get inside / the TELEPORTER! ▼"},
        {"control": "DIALOGUE", "screen_text": "Go to my PC now! / ▼"},
        {
            "control": "MENU",
            "screen_text": "Run the system? / ▶YES NO",
            "menu": {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
            "text_state": 0x14,
        },
    ]
    sim = _MultiBoxPressSim(stages)
    agent = _make_agent(HarnessConfig.eval_preset())
    res = _exec_press(agent, sim, ["A"] * 6)

    assert res["stopped_reason"] == "menu_opened"
    assert res["dialogue_seen"] == [
        "Wait till I get inside / the TELEPORTER!",
        "Go to my PC now!",
    ]

    ending_on_box = [
        {"control": "DIALOGUE", "screen_text": "Box 0 ▼"},
        {"control": "DIALOGUE", "screen_text": "Box 1 ▼"},
        {"control": "DIALOGUE", "screen_text": "Box 2 ▼"},
    ]
    sim2 = _MultiBoxPressSim(ending_on_box)
    res2 = _exec_press(agent, sim2, ["A", "A"])
    assert res2["dialogue_seen"] == ["Box 1"]


def test_fix1_press_omits_dialogue_seen_on_single_button_non_dialogue_and_menus() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())

    single_sim = _MultiBoxPressSim(
        [
            {"control": "DIALOGUE", "screen_text": "Box 0 ▼"},
            {"control": "DIALOGUE", "screen_text": "Box 1 ▼"},
        ]
    )
    single_res = _exec_press(agent, single_sim, ["A"])
    assert "dialogue_seen" not in single_res
    assert agent._last_input_line is not None
    assert "saw dialogue:" not in agent._last_input_line

    overworld_sim = _MultiBoxPressSim(
        [
            {"control": "OVERWORLD", "screen_text": ""},
            {"control": "OVERWORLD", "screen_text": ""},
            {"control": "OVERWORLD", "screen_text": ""},
        ]
    )
    overworld_res = _exec_press(agent, overworld_sim, ["UP", "UP"])
    assert "dialogue_seen" not in overworld_res

    menu_sim = _MultiBoxPressSim(
        [
            {
                "control": "MENU",
                "screen_text": "▶POKéDEX / POKéMON / ITEM",
                "menu": {"kind": "start", "cursor": 0, "selected": "POKéDEX", "items": ["POKéDEX", "POKéMON", "ITEM"]},
            },
            {
                "control": "MENU",
                "screen_text": "POKéDEX / ▶POKéMON / ITEM",
                "menu": {"kind": "start", "cursor": 1, "selected": "POKéMON", "items": ["POKéDEX", "POKéMON", "ITEM"]},
            },
            {
                "control": "MENU",
                "screen_text": "POKéDEX / POKéMON / ▶ITEM",
                "menu": {"kind": "start", "cursor": 2, "selected": "ITEM", "items": ["POKéDEX", "POKéMON", "ITEM"]},
            },
        ]
    )
    menu_res = _exec_press(agent, menu_sim, ["DOWN", "DOWN"])
    assert "dialogue_seen" not in menu_res

    menu_to_menu_sim = _MultiBoxPressSim(
        [
            {
                "control": "MENU",
                "screen_text": "▶BUY / SELL / QUIT",
                "menu": {"kind": "shop", "cursor": 0, "selected": "BUY", "items": ["BUY", "SELL", "QUIT"]},
            },
            {
                "control": "MENU",
                "screen_text": "▶POKé BALL ¥200 / POTION ¥300",
                "menu": {"kind": "bag", "cursor": 0, "selected": "POKé BALL", "items": ["POKé BALL", "POTION"]},
            },
            {
                "control": "MENU",
                "screen_text": "×01 ¥200",
                "menu": {"kind": "quantity", "cursor": 1, "selected": "1", "items": ["1"]},
            },
        ]
    )
    menu_to_menu_res = _exec_press(agent, menu_to_menu_sim, ["A", "A"])
    assert menu_to_menu_res["pressed"] == ["A", "A"]
    assert "stopped_reason" not in menu_to_menu_res
    assert "dialogue_seen" not in menu_to_menu_res
    assert INTERACT_SETTLE_STEP_FRAMES not in menu_to_menu_sim.waits
    assert EMPTY_TRANSITION_STEP_FRAMES not in menu_to_menu_sim.waits


def test_fix1_dialogue_seen_and_last_input_respect_caps() -> None:
    many = [f"Dialogue box number {i} with some extra text to test capping" for i in range(12)]
    capped_boxes = _finalize_dialogue_seen(many, "")
    assert len(capped_boxes) <= MAX_DIALOGUE_SEEN_BOXES
    assert sum(len(b) for b in capped_boxes) <= MAX_DIALOGUE_SEEN_CHARS

    huge = ["A" * 400, "B" * 400, "C" * 400]
    capped_chars = _finalize_dialogue_seen(huge, "")
    assert sum(len(b) for b in capped_chars) <= MAX_DIALOGUE_SEEN_CHARS
    assert capped_chars[-1].endswith("...")

    line = format_last_input(
        "press",
        {"buttons": ["A", "A", "A"]},
        {"control": "DIALOGUE", "dialogue": True, "screen_text": "old"},
        {"control": "OVERWORLD", "dialogue": False, "screen_text": ""},
        {"dialogue_seen": ["X" * 350, "Y" * 350]},
    )
    saw_idx = line.index("saw dialogue:")
    assert len(line[saw_idx:]) <= MAX_LAST_INPUT_DIALOGUE_CHARS


class _LockedMoveBattleSim:
    """Simulates Gen 1 locked multi-turn battle moves (Bide / Thrash / Recharge) and no-op failures."""

    def __init__(
        self,
        *,
        mode: str,
        start_my_hp: int = 21,
        end_my_hp: int = 9,
        start_enemy_hp: int = 30,
        end_enemy_hp: int = 30,
        initial_text_state: int = 0x0B,
    ) -> None:
        self.mode = mode
        self.frame = 2000
        self.my_hp = start_my_hp
        self.end_my_hp = end_my_hp
        self.enemy_hp = start_enemy_hp
        self.end_enemy_hp = end_enemy_hp
        self.in_battle = 1
        self.control = "BATTLE"
        self.screen_text: str | None = "▶FIGHT PKMN / ITEM RUN"
        self.menu: dict[str, Any] | None = {
            "kind": "battle_action",
            "cursor": 0,
            "selected": "FIGHT",
            "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
        }
        self.text_state = initial_text_state
        self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
        self.top_menu_y = BATTLE_ACTION_MENU_Y
        self.max_menu_item = 1
        self.menu_state = 0
        self.font_loaded = 1
        self.window_y = 0x00
        self.turn_stage = 0
        self.fight_a_presses = 0
        self.presses: list[str] = []
        self.presses_after_in_battle_zero: list[str] = []
        self.waits: list[int] = []
        self.post_exit_waits = 0

    def state(self) -> dict[str, Any]:
        battle: dict[str, Any] | None = None
        if self.in_battle:
            battle = {
                "kind": "wild",
                "enemy_species": "Zubat",
                "enemy_level": 10,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": 30,
                "my": {
                    "species": "Wartortle",
                    "level": 19,
                    "hp": self.my_hp,
                    "max_hp": 77,
                    "moves": [
                        {"slot": 1, "name": "Bide", "pp": 7, "max_pp": 10},
                        {"slot": 2, "name": "Water Gun", "pp": 25, "max_pp": 25},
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
                "menu_watched_keys": 0,
                "menu_exit_method": 0,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "move_menu_type": 0,
                "player_selected_move": 117,
                "player_move_list_index": 0,
            },
            "status": {
                "map_id": 60,
                "map_name": "Mt. Moon B1F",
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": battle,
                "battle_result": 0 if not self.in_battle else None,
                "party": [
                    {
                        "slot": 1,
                        "nickname": "WARTORTLE",
                        "species": "Wartortle",
                        "level": 19,
                        "hp": self.my_hp,
                        "max_hp": 77,
                    }
                ],
                "money": 2500,
            },
        }

    def _return_to_fight_menu(self) -> None:
        self.text_state = 0x0B
        self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
        self.top_menu_y = BATTLE_ACTION_MENU_Y
        self.max_menu_item = 1
        self.menu_state = 0
        self.screen_text = "▶FIGHT PKMN / ITEM RUN"
        self.menu = {
            "kind": "battle_action",
            "cursor": 0,
            "selected": "FIGHT",
            "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.in_battle == 0:
            self.presses_after_in_battle_zero.append(button)
        self.frame += 8
        if button != "A":
            return
        if self.mode == "noop_fail":
            if self.menu and self.menu.get("kind") == "battle_action":
                self.fight_a_presses += 1
            return
        if self.turn_stage == 0:
            self.fight_a_presses += 1
            if self.mode == "bide_charge_hp_drop":
                self.turn_stage = 1
                self.text_state = TEXT_BOX_MESSAGE
                self.menu = None
                self.screen_text = "WARTORTLE is / storing energy! ▼"
            elif self.mode == "bide_fast_resolved":
                self.turn_stage = 3
                self.my_hp = self.end_my_hp
                self._return_to_fight_menu()
            elif self.mode == "bide_charge_no_hp_change":
                self.turn_stage = 1
                self.text_state = 0x0B
                self.top_menu_y = 0
                self.max_menu_item = 0
                self.menu = None
                self.screen_text = ""
            elif self.mode == "bide_ko_ends_battle":
                self.turn_stage = 1
                self.enemy_hp = 0
                self.text_state = TEXT_BOX_MESSAGE
                self.menu = None
                self.screen_text = "WARTORTLE / unleashed energy! ▼"
            return
        if self.mode == "bide_charge_hp_drop":
            if self.turn_stage == 1:
                self.turn_stage = 2
                self.my_hp = self.end_my_hp
                self.screen_text = "Enemy ZUBAT / used BITE! ▼"
            elif self.turn_stage == 2:
                self.turn_stage = 3
                self._return_to_fight_menu()
        elif self.mode == "bide_charge_no_hp_change":
            if self.turn_stage >= 1:
                self.turn_stage = 3
                self._return_to_fight_menu()
        elif self.mode == "bide_ko_ends_battle":
            if self.turn_stage == 1:
                self.turn_stage = 2
                self.screen_text = "Enemy ZUBAT / fainted! ▼"
            elif self.turn_stage == 2:
                self.turn_stage = 3
                self.in_battle = 0
                self.control = "DIALOGUE"
                self.screen_text = ""
                self.menu = None

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                self.frame += frames
                if self.in_battle == 0:
                    self.post_exit_waits += frames
                    if self.post_exit_waits >= 30:
                        self.control = "OVERWORLD"
                        self.font_loaded = 0
                        self.window_y = 0x90
                        self.screen_text = None


def _run_locked_move(agent: GymAgent, sim: _LockedMoveBattleSim, slot: int = 1) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=sim.state),
        patch.object(agent, "press", side_effect=sim.press),
        patch.object(agent, "sequence", side_effect=sim.sequence),
    ):
        return agent._tool_battle_move(slot)


def test_fix2_battle_move_handles_bide_locked_turn_without_false_error_or_idle_waits() -> None:
    sim = _LockedMoveBattleSim(mode="bide_charge_hp_drop", start_my_hp=21, end_my_hp=9)
    agent = _make_agent(HarnessConfig.eval_preset())
    res = _run_locked_move(agent, sim, slot=1)

    assert "error" not in res
    assert res["locked_move"] is True
    assert res["via"] == "locked_move"
    assert res["battle_over"] is False
    assert res["my_hp_before"] == 21
    assert res["my_hp"] == 9
    assert res["selected_move"] == "Bide"
    assert sim.fight_a_presses == 1
    assert len(sim.waits) <= 6


def test_fix2_battle_move_handles_fast_resolved_and_no_hp_change_locked_turns() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())

    fast_sim = _LockedMoveBattleSim(mode="bide_fast_resolved", start_my_hp=21, end_my_hp=9)
    fast_res = _run_locked_move(agent, fast_sim, slot=1)
    assert "error" not in fast_res
    assert fast_res["locked_move"] is True
    assert fast_res["via"] == "locked_move"
    assert fast_res["my_hp"] == 9
    assert fast_sim.fight_a_presses == 1
    assert len(fast_sim.waits) == 1

    no_hp_sim = _LockedMoveBattleSim(mode="bide_charge_no_hp_change", start_my_hp=21, end_my_hp=21)
    no_hp_res = _run_locked_move(agent, no_hp_sim, slot=1)
    assert "error" not in no_hp_res
    assert no_hp_res["locked_move"] is True
    assert no_hp_res["via"] == "locked_move"
    assert no_hp_sim.fight_a_presses == 1


def test_fix2_battle_move_locked_ko_ends_battle_with_zero_a_presses_after_in_battle_zero() -> None:
    sim = _LockedMoveBattleSim(mode="bide_ko_ends_battle", start_enemy_hp=30, end_enemy_hp=0)
    agent = _make_agent(HarnessConfig.eval_preset())
    res = _run_locked_move(agent, sim, slot=1)

    assert "error" not in res
    assert res["locked_move"] is True
    assert res["via"] == "locked_move"
    assert res["battle_over"] is True
    assert res["outcome"] == "won"
    assert sim.in_battle == 0
    assert sim.control == "OVERWORLD"
    assert sim.presses_after_in_battle_zero == []


def test_fix2_battle_move_genuine_noop_still_returns_fight_menu_did_not_open() -> None:
    sim = _LockedMoveBattleSim(mode="noop_fail")
    agent = _make_agent(HarnessConfig.eval_preset())
    res = _run_locked_move(agent, sim, slot=1)

    assert res.get("error") == "fight menu did not open"
    assert "locked_move" not in res
    assert sim.fight_a_presses == 2
    assert len(sim.waits) <= 2 * (MAX_FIGHT_OPEN_STATIC_POLLS + 1)

    stale_text_sim = _LockedMoveBattleSim(
        mode="noop_fail", initial_text_state=TEXT_BOX_MESSAGE
    )
    stale_res = _run_locked_move(agent, stale_text_sim, slot=1)
    assert stale_res.get("error") == "fight menu did not open"
    assert "locked_move" not in stale_res
    assert stale_text_sim.fight_a_presses == 2
    assert len(stale_text_sim.waits) <= 2 * (MAX_FIGHT_OPEN_STATIC_POLLS + 1)


def _outdoor_grass_state(control: str) -> dict[str, Any]:
    in_battle = control == "BATTLE"
    return {
        "frame": 100,
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {
            "x": 1,
            "y": 1,
            "facing": 0x00,
            "in_battle": 1 if in_battle else 0,
            "font_loaded": 0 if control == "OVERWORLD" else 1,
            "window_y": 0x90 if control == "OVERWORLD" else 0x60,
            "text_state": TEXT_BOX_MESSAGE if control == "DIALOGUE" else 0,
            "status_flags5": 0,
            "status_flags7": 0,
        },
        "status": {
            "game_started": True,
            "map_id": 35,
            "map_name": "Route 24",
            "position": {"x": 1, "y": 1},
            "control": control,
            "screen_text": "Hey! You looked at me! ▼" if control == "DIALOGUE" else None,
            "menu": (
                {"kind": "start", "cursor": 0, "selected": "POKéDEX", "items": ["POKéDEX"]}
                if control == "MENU"
                else None
            ),
            "battle": (
                {
                    "kind": "wild",
                    "enemy_species": "Oddish",
                    "enemy_level": 13,
                    "enemy_hp": 35,
                    "enemy_max_hp": 35,
                    "my": {"species": "Wartortle", "hp": 60, "max_hp": 77, "moves": []},
                }
                if in_battle
                else None
            ),
            "party": [
                {
                    "slot": 1,
                    "nickname": "WARTORTLE",
                    "species": "Wartortle",
                    "level": 19,
                    "hp": 60,
                    "max_hp": 77,
                    "moves": [],
                }
            ],
            "money": 3000,
            "badges": ["Boulder"],
            "objects": [],
            "exits": [],
            "connections": {"south": "Cerulean City", "east": "Route 25"},
            "collision": {
                "width": 6,
                "height": 6,
                "impassable": [],
                "cut_trees": [],
                "grass_tiles": [[2, 1], [3, 1]],
                "hops": [],
                "pair_edges": [],
            },
        },
    }


def test_fix3_tall_grass_strictly_gated_to_overworld_control() -> None:
    eval_agent = _make_agent(HarnessConfig.eval_preset())

    overworld_state = _outdoor_grass_state("OVERWORLD")
    with patch.object(eval_agent, "state", return_value=overworld_state):
        obs_overworld = eval_agent._observation_text(overworld_state["status"])
    assert "TALL GRASS:" in obs_overworld

    for non_overworld in ("DIALOGUE", "MENU", "BATTLE"):
        st = _outdoor_grass_state(non_overworld)
        with patch.object(eval_agent, "state", return_value=st):
            obs = eval_agent._observation_text(st["status"])
        assert "TALL GRASS:" not in obs, f"TALL GRASS: leaked on CONTROL={non_overworld}"

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", return_value=overworld_state):
        obs_stream = stream_agent._observation_text(overworld_state["status"])
    assert "TALL GRASS:" not in obs_stream


def test_invariant_eval_prompt_tools_and_comparability_hash_unchanged_from_b197e5d1() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="b197e5d1",
        git_dirty=False,
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT_BASE.encode("utf-8")).hexdigest()
        == "5ba754d892b8c7b735cb0c50dd9d26c92b3d24ac4170778b493f10300491fd50"
    )
    assert len(EVAL_TOOLS) == 15
    assert (
        manifest["system_prompt_sha256"]
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        manifest["tool_schemas_sha256"]
        == "cd5e74265a62d2056c73af99469b5646c14677f849ea6982b375b661116b2b0a"
    )
    assert (
        manifest["comparability_hash"]
        == "ab2e9d6186052397aa39cc8753186e284fc034bfbf0c470843cf9d4290e4d888"
    )
