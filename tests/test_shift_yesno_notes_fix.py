from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

from harness.actions.battle import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_PARTY_MENU_X,
    BATTLE_PARTY_MENU_Y,
    MAX_PARTY_CANCEL_B_PRESSES,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
    BattleController,
    BattleEnv,
)
from harness.actions.navigation import NavigationController, NavigationEnv
from harness.actions.raw import RawActionController, RawActionEnv
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.memory.working import MAX_NOTES_CHARS, WorkingMemory, WorkingMemoryEnv
from harness.memory.world import WorldMemory
from harness.perception.observer import format_active_menu_line


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch.object(GymAgent, "_build_llm_client", return_value=None):
        return GymAgent(config=config)


def _gen1_battle_state(
    *,
    phase_kind: str = "party",
    active_slot: int = 1,
    active_hp: int = 80,
    active_max_hp: int = 100,
    enemy_species: str = "Voltorb",
    enemy_hp: int = 40,
    screen_text: str | None = "Bring out which POKéMON?",
    menu: dict[str, Any] | None = None,
    in_battle: int = 2,
    top_y: int | None = None,
    top_x: int | None = None,
    text_state: int | None = None,
    max_menu_item: int = 1,
    menu_state: int = 0,
    control: str = "BATTLE",
) -> dict[str, Any]:
    party = [
        {
            "slot": 1,
            "species": "Venusaur",
            "nickname": "VENUSAUR",
            "level": 34,
            "hp": active_hp,
            "max_hp": active_max_hp,
            "moves": [{"slot": 1, "name": "RAZOR LEAF", "pp": 25, "max_pp": 25}],
        },
        {
            "slot": 2,
            "species": "Pidgeotto",
            "nickname": "PIDGEOTTO",
            "level": 24,
            "hp": 60,
            "max_hp": 60,
            "moves": [{"slot": 1, "name": "GUST", "pp": 35, "max_pp": 35}],
        },
    ]
    active_mon = party[active_slot - 1]
    if top_y is None or top_x is None:
        if phase_kind == "party":
            top_y, top_x = BATTLE_PARTY_MENU_Y, BATTLE_PARTY_MENU_X
        elif phase_kind == "action":
            top_y, top_x = BATTLE_ACTION_MENU_Y, BATTLE_ACTION_MENU_LEFT_X
        elif phase_kind == "submenu":
            top_y, top_x = 0x0B, 0x0B
        else:
            top_y, top_x = 0x00, 0x00
    if text_state is None:
        if phase_kind == "yes_no":
            text_state = TEXT_BOX_TWO_OPTION
        elif phase_kind in {"text", "already_out"}:
            text_state = TEXT_BOX_MESSAGE
        else:
            text_state = 0
    if menu is None:
        if phase_kind == "party":
            menu = {
                "kind": "party",
                "cursor": 0,
                "selected": "VENUSAUR",
                "items": ["VENUSAUR", "PIDGEOTTO"],
            }
        elif phase_kind == "submenu":
            menu = {
                "kind": "party",
                "cursor": 0,
                "selected": "SWITCH",
                "items": ["SWITCH", "STATS", "CANCEL"],
            }
        elif phase_kind == "action":
            menu = {
                "kind": "battle_action",
                "cursor": 0,
                "selected": "FIGHT",
                "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
            }
        elif phase_kind == "yes_no":
            menu = {
                "kind": "yes_no",
                "cursor": 0,
                "selected": "YES",
                "items": ["YES", "NO"],
            }
    battle_obj: dict[str, Any] | None = None
    if in_battle:
        battle_obj = {
            "kind": "trainer" if in_battle == 2 else "wild",
            "enemy_species": enemy_species,
            "enemy_level": 21,
            "enemy_hp": enemy_hp,
            "enemy_max_hp": 40,
            "my": {
                "slot": active_slot,
                "species": active_mon["species"],
                "level": active_mon["level"],
                "hp": active_hp,
                "max_hp": active_max_hp,
                "moves": active_mon["moves"],
            },
        }
    pokemon: dict[str, Any] = {
        "x": 5,
        "y": 5,
        "facing": 0x04,
        "in_battle": in_battle,
        "player_mon_number": active_slot - 1,
        "top_menu_y": top_y,
        "top_menu_x": top_x,
        "max_menu_item": max_menu_item,
        "menu_state": menu_state,
        "text_state": text_state,
        "font_loaded": 1,
        "window_y": 0x70,
        "menu_watched_keys": 0x03 if phase_kind == "yes_no" else 0x00,
        "menu_exit_method": 0,
        "move_menu_type": 0,
    }
    status: dict[str, Any] = {
        "map_id": 92,
        "map_name": "Vermilion Gym",
        "party": party,
        "badges": ["Boulder", "Cascade"],
        "money": 4500,
        "battle": battle_obj,
        "control": control if in_battle else "OVERWORLD",
        "screen_text": screen_text,
        "menu": menu,
    }
    return {
        "rom": {"filename": "pokeblue.gb", "gen": 1},
        "pokemon": pokemon,
        "status": status,
    }


def test_fix1_yes_no_menu_shows_vertical_up_down_guidance() -> None:
    line = format_active_menu_line(
        {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}
    )
    assert (
        line
        == 'ACTIVE MENU (yes_no, awaiting choice): cursor=0 ("YES") | items: YES, NO — UP/DOWN moves cursor, A confirms highlighted, B cancels'
    )

    agent = _make_agent(HarnessConfig.eval_preset())
    state = _gen1_battle_state(
        phase_kind="yes_no",
        screen_text="Will Chonk change POKéMON?",
    )
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(state["status"])
    assert (
        'ACTIVE MENU (yes_no, awaiting choice): cursor=0 ("YES") | items: YES, NO — UP/DOWN moves cursor, A confirms highlighted, B cancels'
        in obs
    )


def test_fix1_battle_party_menu_shows_b_cancel_only_when_active_alive() -> None:
    party_menu = {
        "kind": "party",
        "cursor": 0,
        "selected": "VENUSAUR",
        "items": ["VENUSAUR", "PIDGEOTTO"],
    }
    alive_line = format_active_menu_line(
        party_menu, in_battle=True, active_battle_mon_alive=True
    )
    assert (
        alive_line
        == 'ACTIVE MENU (party): cursor=0 ("VENUSAUR") | items: VENUSAUR, PIDGEOTTO — B cancels and keeps active Pokemon'
    )

    fainted_line = format_active_menu_line(
        party_menu, in_battle=True, active_battle_mon_alive=False
    )
    assert (
        fainted_line
        == 'ACTIVE MENU (party): cursor=0 ("VENUSAUR") | items: VENUSAUR, PIDGEOTTO'
    )
    assert "B cancels" not in fainted_line

    overworld_line = format_active_menu_line(party_menu)
    assert (
        overworld_line
        == 'ACTIVE MENU (party): cursor=0 ("VENUSAUR") | items: VENUSAUR, PIDGEOTTO'
    )
    assert "B cancels" not in overworld_line

    agent = _make_agent(HarnessConfig.eval_preset())
    shift_state = _gen1_battle_state(phase_kind="party", active_hp=80)
    with patch.object(agent, "state", return_value=shift_state):
        shift_obs = agent._observation_text(shift_state["status"])
    assert (
        'ACTIVE MENU (party): cursor=0 ("VENUSAUR") | items: VENUSAUR, PIDGEOTTO — B cancels and keeps active Pokemon'
        in shift_obs
    )

    faint_state = _gen1_battle_state(
        phase_kind="party",
        active_hp=0,
        screen_text="Use next POKéMON?",
    )
    with patch.object(agent, "state", return_value=faint_state):
        faint_obs = agent._observation_text(faint_state["status"])
    assert 'ACTIVE MENU (party): cursor=0 ("VENUSAUR") | items: VENUSAUR, PIDGEOTTO' in faint_obs
    assert "B cancels and keeps active Pokemon" not in faint_obs


class _ScriptedBattleSim:
    def __init__(
        self,
        initial: dict[str, Any],
        *,
        on_button: Any = None,
        on_wait: Any = None,
    ) -> None:
        self.current = initial
        self.on_button = on_button
        self.on_wait = on_wait
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        return self.current

    def status(self) -> dict[str, Any]:
        return self.current["status"]

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.on_button is not None:
            nxt = self.on_button(button, self.current, len(self.presses))
            if nxt is not None:
                self.current = nxt

    def sequence(self, actions: list[dict[str, Any]]) -> None:
        for act in actions:
            if act.get("type") == "wait":
                frames = int(act.get("frames") or 0)
                self.waits.append(frames)
                if self.on_wait is not None:
                    nxt = self.on_wait(frames, self.current, len(self.waits))
                    if nxt is not None:
                        self.current = nxt


def _battle_ctrl(sim: _ScriptedBattleSim, *, eval_mode: bool = True) -> BattleController:
    return BattleController(
        BattleEnv(
            state=sim.state,
            status=sim.status,
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
            eval_mode=lambda: eval_mode,
        )
    )


def test_fix1_battle_switch_active_slot_cancels_shift_party_menu_and_settles() -> None:
    wait_calls = 0

    def on_button(btn: str, _cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        assert btn == "B"
        return _gen1_battle_state(
            phase_kind="text",
            screen_text="SAILOR sent out VOLTORB!",
            menu={},
        )

    def on_wait(_frames: int, cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls >= 2:
            return _gen1_battle_state(phase_kind="action", screen_text="")
        return cur

    sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="party", active_hp=80),
        on_button=on_button,
        on_wait=on_wait,
    )
    res = _battle_ctrl(sim).battle_switch(1)
    assert res["ok"] is True
    assert res["switched"] is False
    assert res["kept_active"] is True
    assert res["via"] == "cancel_party_menu"
    assert res["active_slot"] == 1
    assert res["active_name"] == "Venusaur"
    assert res["switched_to"] is None
    assert res["phase"] == "action_menu"
    assert res["battle_ended"] is False
    assert sim.presses == ["B"]


def test_fix1_battle_switch_shift_cancel_handles_stale_wram_and_sendout_cry_static_polls() -> None:
    wait_calls = 0

    def _stale_sendout_state() -> dict[str, Any]:
        st = _gen1_battle_state(
            phase_kind="party",
            active_hp=80,
            top_y=BATTLE_PARTY_MENU_Y,
            top_x=BATTLE_PARTY_MENU_X,
            text_state=TEXT_BOX_MESSAGE,
            screen_text="SAILOR sent out VOLTORB!",
        )
        st["status"]["menu"] = None
        return st

    def on_button(btn: str, _cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        assert btn == "B"
        return _stale_sendout_state()

    def on_wait(_frames: int, cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls >= 7:
            return _gen1_battle_state(
                phase_kind="action",
                active_hp=80,
                top_y=BATTLE_ACTION_MENU_Y,
                top_x=BATTLE_ACTION_MENU_LEFT_X,
                text_state=0,
                screen_text="",
            )
        return cur

    sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="party", active_hp=80),
        on_button=on_button,
        on_wait=on_wait,
    )
    res = _battle_ctrl(sim, eval_mode=True).battle_switch(1)
    assert sim.presses == ["B"]
    assert res["ok"] is True
    assert res["switched"] is False
    assert res["kept_active"] is True
    assert res["via"] == "cancel_party_menu"
    assert res["phase"] == "action_menu"
    assert res["battle_ended"] is False
    assert wait_calls >= 7


def test_fix1_battle_switch_active_slot_legacy_mock_without_menu_key_and_stale_wram_guard() -> None:
    legacy_party = _gen1_battle_state(phase_kind="party", active_hp=80)
    del legacy_party["status"]["menu"]

    def on_legacy_b(btn: str, _cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        assert btn == "B"
        nxt = _gen1_battle_state(phase_kind="action", active_hp=80, screen_text="")
        del nxt["status"]["menu"]
        return nxt

    legacy_sim = _ScriptedBattleSim(legacy_party, on_button=on_legacy_b)
    legacy_res = _battle_ctrl(legacy_sim).battle_switch(1)
    assert legacy_sim.presses == ["B"]
    assert legacy_res["ok"] is True
    assert legacy_res["kept_active"] is True
    assert legacy_res["phase"] == "action_menu"

    stale_sendout = _gen1_battle_state(
        phase_kind="party",
        active_hp=80,
        top_y=BATTLE_PARTY_MENU_Y,
        top_x=BATTLE_PARTY_MENU_X,
        text_state=TEXT_BOX_MESSAGE,
        screen_text="SAILOR sent out VOLTORB!",
    )
    stale_sendout["status"]["menu"] = None
    stale_sim = _ScriptedBattleSim(stale_sendout)
    stale_res = _battle_ctrl(stale_sim).battle_switch(1)
    assert stale_sim.presses == []
    assert stale_res["ok"] is False
    assert "is already the active Pokemon" in stale_res["error"]


def test_fix1_battle_switch_active_slot_cancels_manual_pkmn_menu_immediately() -> None:
    def on_button(btn: str, _cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        assert btn == "B"
        return _gen1_battle_state(phase_kind="action", screen_text="")

    sim = _ScriptedBattleSim(
        _gen1_battle_state(
            phase_kind="party",
            active_hp=80,
            screen_text="Choose a POKéMON.",
        ),
        on_button=on_button,
    )
    res = _battle_ctrl(sim).battle_switch(1)
    assert res["ok"] is True
    assert res["switched"] is False
    assert res["kept_active"] is True
    assert res["via"] == "cancel_party_menu"
    assert res["phase"] == "action_menu"
    assert sim.presses == ["B"]


def test_fix1_battle_switch_active_slot_dismisses_already_out_and_submenu_with_two_b() -> None:
    def on_already_out(btn: str, _cur: dict[str, Any], n: int) -> dict[str, Any] | None:
        assert btn == "B"
        if n == 1:
            return _gen1_battle_state(phase_kind="party", active_hp=80)
        return _gen1_battle_state(phase_kind="action", screen_text="")

    sim_already = _ScriptedBattleSim(
        _gen1_battle_state(
            phase_kind="already_out",
            active_hp=80,
            screen_text="VENUSAUR is already out!",
            menu={},
        ),
        on_button=on_already_out,
    )
    res_already = _battle_ctrl(sim_already).battle_switch(1)
    assert res_already["ok"] is True
    assert res_already["kept_active"] is True
    assert res_already["via"] == "cancel_party_menu"
    assert res_already["phase"] == "action_menu"
    assert sim_already.presses == ["B", "B"]

    def on_submenu(btn: str, _cur: dict[str, Any], n: int) -> dict[str, Any] | None:
        assert btn == "B"
        if n == 1:
            return _gen1_battle_state(phase_kind="party", active_hp=80)
        return _gen1_battle_state(phase_kind="action", screen_text="")

    sim_sub = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="submenu", active_hp=80),
        on_button=on_submenu,
    )
    res_sub = _battle_ctrl(sim_sub).battle_switch(1)
    assert res_sub["ok"] is True
    assert res_sub["kept_active"] is True
    assert res_sub["phase"] == "action_menu"
    assert sim_sub.presses == ["B", "B"]


def test_fix1_battle_switch_active_slot_zero_presses_after_battle_ends() -> None:
    def on_button(btn: str, _cur: dict[str, Any], _n: int) -> dict[str, Any] | None:
        assert btn == "B"
        return _gen1_battle_state(
            phase_kind="text",
            in_battle=0,
            screen_text="",
            menu={},
            control="OVERWORLD",
        )

    sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="party", active_hp=80),
        on_button=on_button,
    )
    res = _battle_ctrl(sim, eval_mode=True).battle_switch(1)
    assert res["ok"] is True
    assert res["kept_active"] is True
    assert res["battle_ended"] is True
    assert sim.presses == ["B"]


def test_fix1_battle_switch_active_slot_rejects_fainted_and_non_party_phases() -> None:
    faint_sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="party", active_hp=0, screen_text="Use next POKéMON?")
    )
    faint_res = _battle_ctrl(faint_sim).battle_switch(1)
    assert faint_res["ok"] is False
    assert "fainted" in faint_res["error"]
    assert faint_sim.presses == []

    action_sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="action", active_hp=80, screen_text="")
    )
    action_res = _battle_ctrl(action_sim).battle_switch(1)
    assert action_res["ok"] is False
    assert "is already the active Pokemon" in action_res["error"]
    assert action_sim.presses == []

    yn_sim = _ScriptedBattleSim(
        _gen1_battle_state(
            phase_kind="yes_no",
            active_hp=80,
            screen_text="Will Chonk change POKéMON?",
        )
    )
    yn_res = _battle_ctrl(yn_sim).battle_switch(1)
    assert yn_res["ok"] is False
    assert "is already the active Pokemon" in yn_res["error"]
    assert yn_sim.presses == []

    stuck_sim = _ScriptedBattleSim(
        _gen1_battle_state(phase_kind="party", active_hp=80)
    )
    stuck_res = _battle_ctrl(stuck_sim).battle_switch(1)
    assert stuck_res["ok"] is False
    assert "could not cancel battle party menu" in stuck_res["error"]
    assert stuck_sim.presses == ["B"] * MAX_PARTY_CANCEL_B_PRESSES


def _make_wm() -> tuple[WorkingMemory, list[str]]:
    dirty: list[str] = []
    wm = WorkingMemory(
        WorkingMemoryEnv(
            guidance_mode=lambda: "none",
            on_dirty=lambda: dirty.append("dirty"),
            current_objective_key=lambda _st: "goal",
        )
    )
    return wm, dirty


def test_fix2_update_memory_replace_auto_archives_oldest_other_notes() -> None:
    wm, _ = _make_wm()
    wm.memory_turn = 10
    wm.tool_update_memory(note_op="add", note_text="A" * 520)
    wm.memory_turn = 20
    wm.tool_update_memory(note_op="add", note_text="B" * 520)
    wm.memory_turn = 30
    wm.tool_update_memory(note_op="add", note_text="C" * 140)
    assert len(wm.active_note_records()) == 3
    assert wm.archived_note_count() == 0

    wm.memory_turn = 40
    replacement = "D" * 173
    res = wm.tool_update_memory(
        note_op="replace",
        note_index=3,
        note_text=replacement,
    )
    assert res["updated"] is True
    assert res["note"]["replaced"] == 3
    assert res["note"]["archived_count"] == 1
    assert res["note"]["archived_indices"] == [1]
    assert wm.archived_note_count() == 1
    assert wm.note_entries() == ["B" * 520, replacement]
    assert len("\n".join(wm.note_entries())) <= MAX_NOTES_CHARS

    saved = wm.serialize()
    wm2, _ = _make_wm()
    wm2.restore(saved)
    assert wm2.archived_note_count() == 1
    assert wm2.note_entries() == ["B" * 520, replacement]


def test_fix2_update_memory_replace_never_archives_target_note_and_respects_turn_age() -> None:
    wm, _ = _make_wm()
    wm.memory_turn = 10
    wm.tool_update_memory(note_op="add", note_text="A" * 100)
    wm.memory_turn = 20
    wm.tool_update_memory(note_op="add", note_text="B" * 600)
    wm.memory_turn = 30
    wm.tool_update_memory(note_op="add", note_text="C" * 490)

    wm.memory_turn = 40
    new_first = "N" * 200
    res = wm.tool_update_memory(
        note_op="replace",
        note_index=1,
        note_text=new_first,
    )
    assert res["updated"] is True
    assert res["note"]["replaced"] == 1
    assert res["note"]["archived_indices"] == [2]
    assert wm.note_entries() == [new_first, "C" * 490]

    wm_age, _ = _make_wm()
    wm_age.memory_turn = 10
    wm_age.tool_update_memory(note_op="add", note_text="old1 " + ("x" * 450))
    wm_age.memory_turn = 20
    wm_age.tool_update_memory(note_op="add", note_text="old2 " + ("y" * 450))
    wm_age.memory_turn = 30
    wm_age.tool_update_memory(note_op="add", note_text="old3 " + ("z" * 200))
    wm_age.memory_turn = 50
    wm_age.tool_update_memory(
        note_op="replace",
        note_index=1,
        note_text="fresh1 " + ("w" * 450),
    )
    wm_age.memory_turn = 60
    res_age = wm_age.tool_update_memory(
        note_op="replace",
        note_index=3,
        note_text="new3 " + ("q" * 350),
    )
    assert res_age["updated"] is True
    assert res_age["note"]["archived_indices"] == [2]
    assert wm_age.note_entries()[0].startswith("fresh1 ")
    assert wm_age.note_entries()[1].startswith("new3 ")


def test_fix2_update_memory_replace_rejects_single_note_over_cap_and_accepts_exact_cap() -> None:
    wm, dirty = _make_wm()
    wm.tool_update_memory(plan="Keep current plan", note_op="add", note_text="first")
    wm.tool_update_memory(note_op="add", note_text="second")
    dirty.clear()

    too_long = "x" * (MAX_NOTES_CHARS + 1)
    err = wm.tool_update_memory(
        plan="Should not apply",
        note_op="replace",
        note_index=1,
        note_text=too_long,
    )
    assert "error" in err
    assert str(MAX_NOTES_CHARS + 1) in err["error"]
    assert str(MAX_NOTES_CHARS) in err["error"]
    assert wm.plan == "Keep current plan"
    assert wm.note_entries() == ["first", "second"]
    assert wm.archived_note_count() == 0
    assert dirty == []

    exact = "e" * MAX_NOTES_CHARS
    ok = wm.tool_update_memory(note_op="replace", note_index=2, note_text=exact)
    assert ok["updated"] is True
    assert ok["note"]["archived_indices"] == [1]
    assert wm.note_entries() == [exact]
    assert wm.archived_note_count() == 1

    wm_small, _ = _make_wm()
    wm_small.tool_update_memory(note_op="add", note_text="small-a")
    wm_small.tool_update_memory(note_op="add", note_text="small-b")
    no_archive = wm_small.tool_update_memory(
        note_op="replace", note_index=1, note_text="small-a2"
    )
    assert no_archive["note"] == {"replaced": 1}
    assert wm_small.archived_note_count() == 0


def test_fix3_interact_walkable_floor_tile_reports_truthful_error_and_preserves_unreachable() -> None:
    class _FloorGame:
        def __init__(self, x: int = 5, y: int = 6, facing: int = 0x04) -> None:
            self.x = x
            self.y = y
            self.facing = facing
            self.map_id = 92
            self.presses: list[str] = []
            self.impassable: list[list[int]] = [[3, 5]]

        def state(self) -> dict[str, Any]:
            return {
                "pokemon": {
                    "x": self.x,
                    "y": self.y,
                    "facing": self.facing,
                    "in_battle": 0,
                },
                "status": {
                    "map_id": self.map_id,
                    "map_name": "Vermilion Gym",
                    "control": "OVERWORLD",
                    "facing": {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[self.facing],
                    "battle": None,
                    "objects": [],
                    "collision": {
                        "width": 10,
                        "height": 18,
                        "impassable": self.impassable,
                    },
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            deltas = {"UP": (0, -1, 0x04), "DOWN": (0, 1, 0x00), "LEFT": (-1, 0, 0x08), "RIGHT": (1, 0, 0x0C)}
            if button in deltas:
                dx, dy, f = deltas[button]
                self.facing = f
                nx, ny = self.x + dx, self.y + dy
                if [nx, ny] not in self.impassable:
                    self.x, self.y = nx, ny

        def sequence(self, _actions: list[dict[str, Any]]) -> None:
            return None

    def _raw_ctrl(game: _FloorGame, goto_fn: Any) -> RawActionController:
        return RawActionController(
            RawActionEnv(
                state=game.state,
                status=lambda: game.state()["status"],
                snapshot_status=lambda: dict(game.state()["status"]),
                position=lambda _st: (game.x, game.y),
                press=game.press,
                sequence=game.sequence,
                facing_direction=lambda: {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[game.facing],
                overworld_movement_attempt=lambda: True,
                text_box_holds_control=lambda: False,
                forget_wall=lambda *_a: None,
                record_wall=lambda *_a: None,
                record_taken_warp=lambda *_a: None,
                record_tile_visit=lambda *_a: None,
                perception_snapshot=lambda: {"control": "OVERWORLD"},
                update_interaction=lambda *_a: None,
                on_guidance_interaction=lambda *_a: None,
                tool_goto_adjacent=goto_fn,
            )
        )

    game_floor = _FloorGame(x=5, y=6, facing=0x00)
    world = WorldMemory()
    nav = NavigationController(
        world,
        NavigationEnv(
            state=game_floor.state,
            status=lambda: game_floor.state()["status"],
            snapshot_status=lambda: dict(game_floor.state()["status"]),
            position=lambda _st: (game_floor.x, game_floor.y),
            press=game_floor.press,
            sequence=game_floor.sequence,
            facing_direction=lambda: {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[game_floor.facing],
            single_step=lambda d, _m: (game_floor.press(d) or True),
            turn_toward=game_floor.press,
            should_stop=lambda: False,
            eval_mode=lambda: True,
        ),
    )
    ctrl_floor = _raw_ctrl(
        game_floor,
        lambda tx, ty: nav.tool_goto(tx, ty, approach_adjacent=True),
    )
    res_floor = ctrl_floor.tool_interact(5, 5)
    assert res_floor["ok"] is False
    assert (game_floor.x, game_floor.y) == (5, 5)
    assert "(5,5) is a walkable floor tile you are standing on" in res_floor["error"]
    assert "could not reach an adjacent tile" not in res_floor["error"]
    assert "A" not in game_floor.presses

    game_unreached = _FloorGame(x=5, y=8, facing=0x04)
    ctrl_unreached = _raw_ctrl(
        game_unreached,
        lambda tx, ty: {"target": {"x": tx, "y": ty}, "arrived": False, "entered_new_map": False, "in_battle": False},
    )
    res_unreached = ctrl_unreached.tool_interact(3, 5)
    assert res_unreached["ok"] is False
    assert res_unreached["error"] == "could not reach an adjacent tile facing target"
    assert game_unreached.presses == []


def test_invariants_eval_prompt_tools_comparability_hash_and_stream_preset_untouched() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="55edffa0",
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

    stream = HarnessConfig.stream_preset()
    assert stream.guidance_mode == "walkthrough"
    assert stream.semantic_actions is False
    assert stream.puzzle_state is False
    assert stream.free_memory_turn is False
    assert stream.factual_journal is False
    assert stream.rom_oracle_nav is True
    assert stream.strategy_prompt is True

    stream_agent = _make_agent(stream)
    first = "a" * 20
    second = "b" * (MAX_NOTES_CHARS - 21)
    stream_agent._notes = f"{first}\n{second}"
    stream_res = stream_agent._execute_tool(
        "note", {"op": "replace", "index": 1, "text": first + ("d" * 30)}
    )
    assert stream_res == {
        "error": f"replacement exceeds the {MAX_NOTES_CHARS}-character note cap"
    }
