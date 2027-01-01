"""Tests for PR #97: Pokecenter stale events, map-scoped repeats, yes_no clarity, and jingle drain."""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

from harness.actions.raw import (
    HEALING_MACHINE_MONITOR_TILE,
    HEALING_MACHINE_OAM_HIDDEN_Y,
    SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES,
    SPRITES_UPDATE_SUSPENDED,
)
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.perception import (
    EventTracker,
    EventTrackerEnv,
    InteractionTracker,
    InteractionTrackerEnv,
    format_active_menu_line,
    format_interaction_repeat,
)
from harness.runtime.autoplay import (
    BIT_SCRIPTED_MOVEMENT_STATE,
    BIT_SCRIPTED_NPC_MOVEMENT,
)


def _make_agent(config: HarnessConfig | None = None) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _mon(
    *,
    slot: int = 1,
    nickname: str = "BULBASAUR",
    species: str = "Bulbasaur",
    level: int = 7,
    hp: int = 20,
    max_hp: int = 20,
    tackle_pp: int = 35,
    tackle_max_pp: int = 35,
) -> dict[str, Any]:
    return {
        "slot": slot,
        "nickname": nickname,
        "species": species,
        "level": level,
        "hp": hp,
        "max_hp": max_hp,
        "moves": [
            {
                "slot": 1,
                "name": "Tackle",
                "pp": tackle_pp,
                "max_pp": tackle_max_pp,
            },
            {"slot": 2, "name": "Growl", "pp": 40, "max_pp": 40},
        ],
    }


def _pokecenter_status(
    *,
    map_id: int = 41,
    map_name: str = "Viridian Pokecenter",
    party: list[dict[str, Any]] | None = None,
    control: str = "OVERWORLD",
    screen_text: str | None = None,
    menu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "game_started": True,
        "player_name": "CHONK",
        "player_id": 1234,
        "play_time": "1:15",
        "map_id": map_id,
        "map_name": map_name,
        "control": control,
        "screen_text": screen_text,
        "menu": menu,
        "party": (
            party
            if party is not None
            else [
                _mon(slot=1, nickname="BULBASAUR", species="Bulbasaur", hp=20, max_hp=20),
                _mon(slot=2, nickname="RATTATA", species="Rattata", hp=15, max_hp=15),
            ]
        ),
        "money": 1500,
        "badges": [],
        "battle": None,
    }


def test_fix1_stale_heal_event_invalidated_when_party_damaged_or_low_pp() -> None:
    turn = {"n": 210}
    clock = {"hm": "21:16"}
    tracker = EventTracker(
        EventTrackerEnv(
            clock_hm=lambda: clock["hm"],
            turn_counter=lambda: turn["n"],
        )
    )
    damaged = _pokecenter_status(
        party=[
            _mon(slot=1, hp=5, max_hp=20, tackle_pp=20, tackle_max_pp=35),
            _mon(slot=2, nickname="RATTATA", species="Rattata", hp=5, max_hp=15),
        ]
    )
    full = _pokecenter_status(
        party=[
            _mon(slot=1, hp=20, max_hp=20, tackle_pp=35, tackle_max_pp=35),
            _mon(slot=2, nickname="RATTATA", species="Rattata", hp=15, max_hp=15),
        ]
    )
    tracker.record_recent_events(damaged, 3, 3)
    tracker.record_recent_events(full, 3, 3)

    shown_full = tracker.format_recent_events(full)
    assert shown_full == [
        "21:16 [T210, 0t ago] Party HP and PP fully restored at Viridian Pokecenter (map 41)."
    ]

    turn["n"] = 320
    shown_aged = tracker.format_recent_events(full)
    assert shown_aged == [
        "21:16 [T210, 110t ago] Party HP and PP fully restored at Viridian Pokecenter (map 41)."
    ]

    assert tracker.format_recent_events(damaged) == []

    low_pp_status = _pokecenter_status(
        party=[
            _mon(slot=1, hp=20, max_hp=20, tackle_pp=28, tackle_max_pp=35),
            _mon(slot=2, nickname="RATTATA", species="Rattata", hp=15, max_hp=15),
        ]
    )
    assert tracker.format_recent_events(low_pp_status) == []

    fainted_status = _pokecenter_status(
        party=[
            _mon(slot=1, hp=0, max_hp=20, tackle_pp=35, tackle_max_pp=35),
            _mon(slot=2, nickname="RATTATA", species="Rattata", hp=15, max_hp=15),
        ]
    )
    assert tracker.format_recent_events(fainted_status) == []

    tracker.append_recent_event("BULBASAUR grew to Lv8.")
    tracker.record_recent_events(damaged, 3, 3)
    assert all("fully restored" not in line for line in tracker.recent_events)
    assert any("BULBASAUR grew to Lv8." in line for line in tracker.recent_events)


def test_fix1_legacy_restored_heal_event_dropped_when_damaged_and_preserved_when_full() -> None:
    tracker = EventTracker(EventTrackerEnv(turn_counter=lambda: 320))
    tracker.restore(
        {
            "recent_events": [
                "21:16 Party HP and PP fully restored at Viridian Pokecenter (map 41).",
                "21:20 BULBASAUR grew to Lv8.",
            ],
            "wild_battles": {"won": 1, "fled": 0},
        }
    )
    damaged = _pokecenter_status(
        party=[_mon(slot=1, hp=5, max_hp=20, tackle_pp=30, tackle_max_pp=35)]
    )
    full = _pokecenter_status(
        party=[_mon(slot=1, hp=20, max_hp=20, tackle_pp=35, tackle_max_pp=35)]
    )

    shown_damaged = tracker.format_recent_events(damaged)
    assert shown_damaged == ["21:20 BULBASAUR grew to Lv8."]

    shown_full = tracker.format_recent_events(full)
    assert shown_full == [
        "21:16 Party HP and PP fully restored at Viridian Pokecenter (map 41).",
        "21:20 BULBASAUR grew to Lv8.",
    ]


def test_fix1_duplicate_body_refreshes_timestamp_and_turn() -> None:
    turn = {"n": 210}
    clock = {"hm": "21:16"}
    dirty = {"n": 0}
    tracker = EventTracker(
        EventTrackerEnv(
            clock_hm=lambda: clock["hm"],
            turn_counter=lambda: turn["n"],
            on_dirty=lambda: dirty.__setitem__("n", dirty["n"] + 1),
        )
    )
    body = "Party HP and PP fully restored at Viridian Pokecenter (map 41)."
    tracker.append_recent_event(body)
    assert tracker.recent_events == [f"21:16 [T210] {body}"]
    assert dirty["n"] == 1

    tracker.append_recent_event(body)
    assert dirty["n"] == 1

    turn["n"] = 327
    clock["hm"] = "22:04"
    tracker.append_recent_event(body)
    assert tracker.recent_events == [f"22:04 [T327] {body}"]
    assert dirty["n"] == 2

    turn["n"] = 330
    shown = tracker.format_recent_events(_pokecenter_status())
    assert shown == [f"22:04 [T327, 3t ago] {body}"]

    payload = tracker.serialize()
    restored = EventTracker(EventTrackerEnv(turn_counter=lambda: 335))
    restored.restore(payload)
    assert restored.format_recent_events(_pokecenter_status()) == [
        f"22:04 [T327, 8t ago] {body}"
    ]


def test_fix1_interaction_repeat_scoped_strictly_to_current_map_id() -> None:
    turn = {"n": 50}
    tracker = InteractionTracker(InteractionTrackerEnv(turn_counter=lambda: turn["n"]))

    def snap(map_id: int, map_name: str, target: str, target_id: str, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "map_id": map_id,
            "map_name": map_name,
            "x": 4,
            "y": 5,
            "facing": "UP",
            "in_front": target,
            "in_front_id": target_id,
            "control": "OVERWORLD",
            "dialogue": False,
            "menu": False,
            "battle": False,
            "screen_text": "",
            "bag": {},
            "event_bits": "00",
            "objective_key": "goal",
            "objective_bits": 0,
        }
        payload.update(extra)
        return payload

    def talk_empty(map_id: int, map_name: str, target: str, target_id: str) -> None:
        ow = snap(map_id, map_name, target, target_id)
        dlg = snap(map_id, map_name, target, target_id, control="DIALOGUE", dialogue=True, screen_text="Hi.")
        tracker.update_interaction("press", {"buttons": ["A"]}, ow, dlg)
        tracker.update_interaction("press", {"buttons": ["A"]}, dlg, ow)

    for idx in range(3):
        turn["n"] = 50 + idx
        talk_empty(40, "Oaks Lab", "oak at (5,2)", "slot:1")

    assert "oak at (5,2)" in tracker.format_interaction_repeat(current_map_id=40)
    assert tracker.format_interaction_repeat(current_map_id=41) == ""
    assert not any(
        line.startswith("INTERACTION REPEAT:")
        for line in tracker.format_interaction_lines(current_map_id=41)
    )
    assert any(
        line.startswith("INTERACTION REPEAT:") and "oak at (5,2)" in line
        for line in tracker.format_interaction_lines(current_map_id=40)
    )
    assert format_interaction_repeat(tracker.interaction_repeat_note, current_map_id=41) == ""
    assert "oak at (5,2)" in format_interaction_repeat(
        tracker.interaction_repeat_note, current_map_id=40
    )

    for idx in range(2):
        turn["n"] = 290 + idx
        talk_empty(41, "Viridian Pokecenter", "nurse at (3,2)", "slot:1")

    assert "nurse at (3,2)" in tracker.format_interaction_repeat(current_map_id=41)
    assert "oak at (5,2)" not in tracker.format_interaction_repeat(current_map_id=41)
    assert "oak at (5,2)" in tracker.format_interaction_repeat(current_map_id=40)
    assert tracker.format_interaction_repeat(current_map_id=12) == ""

    restored = InteractionTracker()
    restored.restore(tracker.serialize())
    assert "nurse at (3,2)" in restored.format_interaction_repeat(current_map_id=41)
    assert "oak at (5,2)" in restored.format_interaction_repeat(current_map_id=40)
    assert restored.format_interaction_repeat(current_map_id=12) == ""

    ow_lab = snap(40, "Oaks Lab", "oak at (5,2)", "slot:1")
    dlg_lab = snap(40, "Oaks Lab", "oak at (5,2)", "slot:1", control="DIALOGUE", dialogue=True, screen_text="Thanks!")
    done_lab = snap(40, "Oaks Lab", "oak at (5,2)", "slot:1", event_bits="01")
    tracker.update_interaction("press", {"buttons": ["A"]}, ow_lab, dlg_lab)
    tracker.update_interaction("press", {"buttons": ["A"]}, dlg_lab, done_lab)
    assert tracker.format_interaction_repeat(current_map_id=40) == ""
    assert "nurse at (3,2)" in tracker.format_interaction_repeat(current_map_id=41)


def test_fix1_and_fix2_observation_text_in_viridian_pokecenter_live_bug_scenario() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._memory_turn = 210
    with patch("harness.runtime.loop.time.strftime", return_value="21:16"):
        agent._events.append_recent_event(
            "Party HP and PP fully restored at Viridian Pokecenter (map 41)."
        )
    agent._interactions.interaction_repeat_note = {
        "target": "oak at (5,2)",
        "target_id": "slot:1",
        "map_id": 40,
        "streak": 4,
        "total": 4,
    }
    agent._memory_turn = 320

    status = _pokecenter_status(
        map_id=41,
        map_name="Viridian Pokecenter",
        control="MENU",
        screen_text="POKéMON back to\nperfect health!",
        menu={
            "kind": "yes_no",
            "cursor": 0,
            "selected": "HEAL",
            "items": ["HEAL", "CANCEL"],
        },
        party=[
            _mon(slot=1, nickname="BULBASAUR", species="Bulbasaur", hp=5, max_hp=20),
            _mon(slot=2, nickname="RATTATA", species="Rattata", hp=5, max_hp=15),
        ],
    )
    state = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {
            "x": 3,
            "y": 3,
            "facing": 0x04,
            "font_loaded": 1,
            "window_y": 0x60,
            "text_state": 0x14,
            "max_menu_item": 1,
            "menu_state": 0,
            "menu_watched_keys": 0x03,
            "menu_exit_method": 0,
            "in_battle": 0,
        },
        "status": status,
    }
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(status)

    assert "Party HP and PP fully restored" not in obs
    assert "INTERACTION REPEAT:" not in obs
    assert (
        'ACTIVE MENU (yes_no, awaiting choice): cursor=0 ("HEAL") | items: HEAL, CANCEL — UP/DOWN moves cursor, A confirms highlighted, B cancels'
        in obs
    )


def test_fix2_format_active_menu_line_yes_no_vs_other_menus() -> None:
    yn = format_active_menu_line(
        {
            "kind": "yes_no",
            "cursor": 1,
            "selected": "CANCEL",
            "items": ["HEAL", "CANCEL"],
        }
    )
    assert (
        yn
        == 'ACTIVE MENU (yes_no, awaiting choice): cursor=1 ("CANCEL") | items: HEAL, CANCEL — UP/DOWN moves cursor, A confirms highlighted, B cancels'
    )

    start = format_active_menu_line(
        {
            "kind": "start",
            "cursor": 0,
            "selected": "POKéDEX",
            "items": ["POKéDEX", "POKéMON"],
        }
    )
    assert start == 'ACTIVE MENU (start): cursor=0 ("POKéDEX") | items: POKéDEX, POKéMON'


class _PokecenterHealSim:
    def __init__(
        self,
        *,
        lock_mode: str = "sprites_ff",
        jingle_frames: int = 320,
        grace_gap_frames: int = 0,
        end_mode: str = "thank_you_arrow",
        static_frame: bool = False,
        omit_frame: bool = False,
    ) -> None:
        self.lock_mode = lock_mode
        self.jingle_frames = jingle_frames
        self.grace_gap_frames = grace_gap_frames
        self.end_mode = end_mode
        self.static_frame = static_frame
        self.omit_frame = omit_frame
        self.phase = "heal_menu"
        self.frame = 100
        self.jingle_elapsed = 0
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        sprites_enabled = 1
        heal_oam_y: int | None = HEALING_MACHINE_OAM_HIDDEN_Y
        heal_oam_tile: int | None = 0x00
        joy_ignore = 0
        status_flags5 = 0
        if self.phase == "heal_menu":
            control = "MENU"
            text = "POKéMON back to\nperfect health!"
            menu: dict[str, Any] | None = {
                "kind": "yes_no",
                "cursor": 0,
                "selected": "HEAL",
                "items": ["HEAL", "CANCEL"],
            }
            font_loaded = 1
            window_y = 0x60
            text_state = 0x14
            max_menu_item = 1
            watched = 0x03
            exit_method = 0
            in_battle = 0
            battle = None
        elif self.phase == "jingle":
            control = "DIALOGUE"
            text = "OK. We'll need\nyour POKéMON."
            menu = None
            font_loaded = 1
            window_y = 0x60
            text_state = 0x01
            max_menu_item = 1
            watched = 0
            exit_method = 1
            in_battle = 0
            battle = None
            if self.jingle_elapsed < self.jingle_frames:
                if self.lock_mode == "healing_machine":
                    sprites_enabled = SPRITES_UPDATE_SUSPENDED
                    heal_oam_y = 0x34
                    heal_oam_tile = HEALING_MACHINE_MONITOR_TILE
                elif self.lock_mode == "sprites_ff_hidden_oam":
                    sprites_enabled = SPRITES_UPDATE_SUSPENDED
                    heal_oam_y = HEALING_MACHINE_OAM_HIDDEN_Y
                    heal_oam_tile = HEALING_MACHINE_MONITOR_TILE
                elif self.lock_mode == "sprites_ff_missing_oam":
                    sprites_enabled = SPRITES_UPDATE_SUSPENDED
                    heal_oam_y = None
                    heal_oam_tile = None
                elif self.lock_mode == "sprites_ff_wrong_tile":
                    sprites_enabled = SPRITES_UPDATE_SUSPENDED
                    heal_oam_y = 0x34
                    heal_oam_tile = 0x12
                elif self.lock_mode == "joy_ignore":
                    joy_ignore = 0xFF
                elif self.lock_mode == "scripted_npc":
                    status_flags5 = BIT_SCRIPTED_NPC_MOVEMENT
                elif self.lock_mode == "scripted_movement":
                    status_flags5 = BIT_SCRIPTED_MOVEMENT_STATE
        elif self.phase == "thank_you_scrolling":
            control = "DIALOGUE"
            text = "Thank you!\nYour POKéMON are"
            menu = None
            font_loaded = 1
            window_y = 0x60
            text_state = 0x01
            max_menu_item = 1
            watched = 0
            exit_method = 1
            in_battle = 0
            battle = None
        elif self.phase == "thank_you_arrow":
            control = "DIALOGUE"
            text = "Thank you!\nYour POKéMON are\nfighting fit! ▼"
            menu = None
            font_loaded = 1
            window_y = 0x60
            text_state = 0x01
            max_menu_item = 1
            watched = 0
            exit_method = 1
            in_battle = 0
            battle = None
        elif self.phase == "overworld":
            control = "OVERWORLD"
            text = ""
            menu = None
            font_loaded = 0
            window_y = 0x90
            text_state = 0
            max_menu_item = 0
            watched = 0
            exit_method = 1
            in_battle = 0
            battle = None
        elif self.phase == "menu":
            control = "MENU"
            text = "Heal again?"
            menu = {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}
            font_loaded = 1
            window_y = 0x60
            text_state = 0x14
            max_menu_item = 1
            watched = 0x03
            exit_method = 0
            in_battle = 0
            battle = None
        else:
            control = "BATTLE"
            text = "Wild PIDGEY appeared!"
            menu = None
            font_loaded = 1
            window_y = 0x60
            text_state = 0x01
            max_menu_item = 0
            watched = 0
            exit_method = 1
            in_battle = 1
            battle = {
                "kind": "wild",
                "enemy_species": "Pidgey",
                "enemy_level": 3,
                "enemy_hp": 15,
                "enemy_max_hp": 15,
                "my": {"species": "Bulbasaur", "hp": 20, "max_hp": 20, "moves": []},
            }

        payload: dict[str, Any] = {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {
                "x": 3,
                "y": 3,
                "facing": 0x04,
                "in_battle": in_battle,
                "font_loaded": font_loaded,
                "window_y": window_y,
                "text_state": text_state,
                "max_menu_item": max_menu_item,
                "menu_state": 0,
                "menu_watched_keys": watched,
                "menu_exit_method": exit_method,
                "joy_ignore": joy_ignore,
                "status_flags5": status_flags5,
                "status_flags7": 0,
                "sprites_enabled": sprites_enabled,
                "heal_oam_y": heal_oam_y,
                "heal_oam_tile": heal_oam_tile,
            },
            "status": {
                "game_started": True,
                "map_id": 41,
                "map_name": "Viridian Pokecenter",
                "control": control,
                "screen_text": text,
                "menu": menu,
                "party": [_mon(hp=20, max_hp=20)],
                "money": 1500,
                "badges": [],
                "battle": battle,
                "objects": [],
            },
        }
        if not self.omit_frame:
            payload["frame"] = self.frame
        return payload

    def press(self, button: str) -> None:
        self.presses.append(button)
        if not self.static_frame:
            self.frame += 8
        if self.phase == "heal_menu" and button == "A":
            self.phase = "jingle"
            self.jingle_elapsed = 0

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") != "wait":
                continue
            frames = int(step.get("frames") or 0)
            self.waits.append(frames)
            if not self.static_frame:
                self.frame += frames
            if self.phase == "jingle":
                self.jingle_elapsed += frames
                if self.jingle_elapsed >= self.jingle_frames + self.grace_gap_frames:
                    if self.end_mode == "thank_you_arrow":
                        self.phase = "thank_you_scrolling"
                    else:
                        self.phase = self.end_mode
            elif self.phase == "thank_you_scrolling":
                self.phase = "thank_you_arrow"


def test_fix3_wait_only_heal_jingle_drains_healing_oam_and_script_holds_movement() -> None:
    for lock_mode in ("healing_machine", "joy_ignore", "scripted_npc", "scripted_movement"):
        sim = _PokecenterHealSim(lock_mode=lock_mode, jingle_frames=320, grace_gap_frames=10)
        eval_agent = _make_agent(HarnessConfig.eval_preset())
        with patch.object(eval_agent, "state", side_effect=sim.state), patch.object(
            eval_agent, "press", side_effect=sim.press
        ), patch.object(eval_agent, "sequence", side_effect=sim.sequence):
            res = eval_agent._tool_press(["A"])

        assert res["pressed"] == ["A"]
        assert sim.presses == ["A"], f"extra presses leaked for lock_mode={lock_mode}"
        assert sim.phase == "thank_you_arrow", f"did not drain jingle for lock_mode={lock_mode}"
        assert SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES in sim.waits


def test_fix3_stats_screen_and_overworld_medicine_with_sprites_ff_never_stall() -> None:
    cases = [
        (
            "stats_page_1",
            "BULBASAUR\nLv7 HP 20/20\nATTACK 13 DEFENSE 13",
            HEALING_MACHINE_OAM_HIDDEN_Y,
            0x00,
        ),
        (
            "stats_page_2",
            "TACKLE 35/35\nGROWL 40/40",
            HEALING_MACHINE_OAM_HIDDEN_Y,
            0x00,
        ),
        (
            "potion_medicine",
            "BULBASAUR\nrecovered by 15!",
            HEALING_MACHINE_OAM_HIDDEN_Y,
            0x00,
        ),
        (
            "antidote_medicine",
            "BULBASAUR was\ncured of poison!",
            None,
            None,
        ),
        (
            "wrong_tile_oam",
            "BULBASAUR\nrecovered by 15!",
            0x34,
            0x12,
        ),
    ]
    for label, screen_text, oam_y, oam_tile in cases:
        frame = {"n": 500}
        waits: list[int] = []
        presses: list[str] = []

        def fake_state(
            _text: str = screen_text,
            _oam_y: int | None = oam_y,
            _oam_tile: int | None = oam_tile,
        ) -> dict[str, Any]:
            return {
                "frame": frame["n"],
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {
                    "x": 3,
                    "y": 3,
                    "facing": 0x04,
                    "in_battle": 0,
                    "font_loaded": 1,
                    "window_y": 0x00,
                    "text_state": 0x01,
                    "max_menu_item": 0,
                    "menu_state": 0,
                    "menu_watched_keys": 0,
                    "menu_exit_method": 1,
                    "joy_ignore": 0,
                    "status_flags5": 0,
                    "status_flags7": 0,
                    "sprites_enabled": SPRITES_UPDATE_SUSPENDED,
                    "heal_oam_y": _oam_y,
                    "heal_oam_tile": _oam_tile,
                },
                "status": {
                    "game_started": True,
                    "map_id": 12,
                    "map_name": "Route 1",
                    "control": "DIALOGUE",
                    "screen_text": _text,
                    "menu": None,
                    "party": [_mon(hp=20, max_hp=20)],
                    "money": 1500,
                    "badges": [],
                    "battle": None,
                    "objects": [],
                },
            }

        def fake_press(btn: str) -> None:
            presses.append(btn)
            frame["n"] += 8

        def fake_sequence(steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if step.get("type") == "wait":
                    f = int(step.get("frames") or 0)
                    waits.append(f)
                    frame["n"] += f

        eval_agent = _make_agent(HarnessConfig.eval_preset())
        with patch.object(eval_agent, "state", side_effect=fake_state), patch.object(
            eval_agent, "press", side_effect=fake_press
        ), patch.object(eval_agent, "sequence", side_effect=fake_sequence):
            res = eval_agent._tool_press(["A"])

        assert res["pressed"] == ["A"], label
        assert presses == ["A"], label
        assert SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES not in waits, (
            f"stalled on {label} with waits={waits}"
        )
        assert sum(waits) <= 60, f"unexpected wait frames on {label}: {waits}"

    for lock_mode in (
        "sprites_ff_hidden_oam",
        "sprites_ff_missing_oam",
        "sprites_ff_wrong_tile",
    ):
        sim = _PokecenterHealSim(lock_mode=lock_mode, jingle_frames=9999)
        eval_agent = _make_agent(HarnessConfig.eval_preset())
        with patch.object(eval_agent, "state", side_effect=sim.state), patch.object(
            eval_agent, "press", side_effect=sim.press
        ), patch.object(eval_agent, "sequence", side_effect=sim.sequence):
            eval_agent._tool_press(["A"])
        assert SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES not in sim.waits, lock_mode


def test_fix3_wait_only_drain_stops_on_overworld_menu_and_battle() -> None:
    for end_mode in ("overworld", "menu", "battle"):
        sim = _PokecenterHealSim(lock_mode="joy_ignore", jingle_frames=100, end_mode=end_mode)
        eval_agent = _make_agent(HarnessConfig.eval_preset())
        with patch.object(eval_agent, "state", side_effect=sim.state), patch.object(
            eval_agent, "press", side_effect=sim.press
        ), patch.object(eval_agent, "sequence", side_effect=sim.sequence):
            res = eval_agent._tool_press(["A"])

        assert res["pressed"] == ["A"]
        assert sim.presses == ["A"]
        assert sim.phase == end_mode
        assert res["in_battle"] is (end_mode == "battle")


def test_fix3_normal_non_scripted_dialogue_without_arrow_does_not_stall() -> None:
    sim = _PokecenterHealSim(lock_mode="none", jingle_frames=9999)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", side_effect=sim.state), patch.object(
        eval_agent, "press", side_effect=sim.press
    ), patch.object(eval_agent, "sequence", side_effect=sim.sequence):
        res = eval_agent._tool_press(["A"])

    assert res["pressed"] == ["A"]
    assert sim.presses == ["A"]
    assert sim.phase == "jingle"
    assert SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES not in sim.waits
    assert sum(sim.waits) <= 60


def test_fix3_stream_preset_untouched_and_static_frame_and_stop_guarded() -> None:
    stream_sim = _PokecenterHealSim(lock_mode="healing_machine", jingle_frames=320)
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", side_effect=stream_sim.state), patch.object(
        stream_agent, "press", side_effect=stream_sim.press
    ), patch.object(stream_agent, "sequence", side_effect=stream_sim.sequence):
        stream_res = stream_agent._tool_press(["A"])

    assert stream_res["pressed"] == ["A"]
    assert stream_sim.presses == ["A"]
    assert stream_sim.waits == [30]
    assert stream_sim.phase == "jingle"

    static_sim = _PokecenterHealSim(lock_mode="healing_machine", jingle_frames=9999, static_frame=True)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", side_effect=static_sim.state), patch.object(
        eval_agent, "press", side_effect=static_sim.press
    ), patch.object(eval_agent, "sequence", side_effect=static_sim.sequence):
        eval_agent._tool_press(["A"])
    assert static_sim.waits.count(SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES) == 1

    no_frame_sim = _PokecenterHealSim(lock_mode="healing_machine", jingle_frames=9999, omit_frame=True)
    with patch.object(eval_agent, "state", side_effect=no_frame_sim.state), patch.object(
        eval_agent, "press", side_effect=no_frame_sim.press
    ), patch.object(eval_agent, "sequence", side_effect=no_frame_sim.sequence):
        eval_agent._tool_press(["A"])
    assert no_frame_sim.waits.count(SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES) == 2

    stop_sim = _PokecenterHealSim(lock_mode="healing_machine", jingle_frames=9999)
    with patch.object(eval_agent, "state", side_effect=stop_sim.state), patch.object(
        eval_agent, "press", side_effect=stop_sim.press
    ), patch.object(eval_agent, "sequence", side_effect=stop_sim.sequence), patch.object(
        eval_agent, "should_stop", return_value=True
    ):
        eval_agent._tool_press(["A"])
    assert SCRIPTED_DIALOGUE_DRAIN_STEP_FRAMES not in stop_sim.waits


def test_invariant_eval_prompt_tools_and_comparability_hash_unchanged_from_001a57ff() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="001a57ff",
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
