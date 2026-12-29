from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.meta import FRLG_MILESTONES
from harness.runtime import (
    AUTO_SAVE_HINT,
    BIT_SCRIPTED_MOVEMENT_STATE,
    AutoplayController,
    AutoplayEnv,
    LegacySkips,
    LegacySkipsEnv,
    is_input_locked,
)


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _safe_overworld_state(**pokemon_overrides: Any) -> dict[str, Any]:
    pokemon: dict[str, Any] = {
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
    }
    pokemon.update(pokemon_overrides)
    return {
        "rom": {"filename": "pokeblue.gb"},
        "frame": 2000,
        "screen": {"sha256": "overworld"},
        "sram": {"valid": True, "fingerprint": "before-save"},
        "pokemon": pokemon,
        "status": {
            "game_started": True,
            "battle": None,
            "map_id": 12,
            "map_name": "Route 1",
            "party": [{"nickname": "SQUIRTLE", "level": 5, "hp": 20, "max_hp": 20}],
            "badges": [],
            "money": 3000,
            "player_name": "BLUE",
            "play_time": "0:30",
        },
    }


def _pregame_state(
    *,
    game_started: bool = False,
    player_name: str = "NINTEN",
    money: int = 0,
    party_count: int = 0,
    play_time: str = "0:00",
    menu_state: int | None = 0,
    screen: str = "title-0",
) -> dict[str, Any]:
    return {
        "rom": {"filename": "pokeblue.gb"},
        "frame": 2000,
        "screen": {"sha256": screen},
        "pokemon": {"party_count": party_count, "menu_state": menu_state},
        "status": {
            "game_started": game_started,
            "player_name": player_name,
            "money": money,
            "play_time": play_time,
            "pokedex_owned": 0,
        },
    }


class _SimpleIngameSaveSim:
    def __init__(self) -> None:
        self.phase = "overworld"
        self.cursor = 0
        self.fingerprint = "before-save"
        self.presses: list[str] = []

    def state(self) -> dict[str, Any]:
        if self.phase == "overworld":
            out = _safe_overworld_state()
        elif self.phase == "start":
            out = _safe_overworld_state(
                font_loaded=1,
                window_y=0x00,
                top_menu_x=0x0B,
                top_menu_y=0x02,
                max_menu_item=6,
                menu_state=self.cursor,
            )
        elif self.phase == "yes_no":
            out = _safe_overworld_state(
                font_loaded=1,
                window_y=0x00,
                top_menu_x=0x01,
                top_menu_y=0x08,
                max_menu_item=1,
                menu_state=0,
            )
        else:
            out = _safe_overworld_state(font_loaded=1, window_y=0x60)
        out["sram"] = {"valid": True, "fingerprint": self.fingerprint}
        return out

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.phase == "overworld" and button == "START":
            self.phase = "start"
            self.cursor = 0
        elif self.phase == "start":
            if button == "DOWN":
                self.cursor = (self.cursor + 1) % 6
            elif button == "UP":
                self.cursor = (self.cursor - 1) % 6
            elif button == "A" and self.cursor == 3:
                self.phase = "yes_no"
            elif button == "B":
                self.phase = "overworld"
        elif self.phase == "yes_no":
            if button == "A":
                self.phase = "saved_text"
                self.fingerprint = "after-save"
            elif button == "B":
                self.phase = "start"
        elif self.phase == "saved_text" and button in {"A", "B"}:
            self.phase = "overworld"


def test_eval_preset_disables_continue_boot_and_periodic_ingame_save() -> None:
    cfg = HarnessConfig.eval_preset(
        sav_path="/tmp/pokeblue.sav",
        ingame_save_interval_sec=30.0,
    )
    assert cfg.battery_save_autoplay is False
    assert cfg.legacy_skips is False

    agent = _make_agent(cfg)
    agent._ingame_save_clock = 0.0
    agent._pending_event_save = True

    with patch.object(agent, "state") as state, patch.object(
        agent, "press"
    ) as press, patch.object(agent, "sequence") as sequence, patch.object(
        agent, "emit"
    ) as emit:
        assert agent._autoplay_continue_save() == 0
        assert agent._autoplay_ingame_save() is False
        agent._flush_ingame_save_before_exit()
        assert agent._autoplay.should_hold_for_continue_boot() is False

    state.assert_not_called()
    press.assert_not_called()
    sequence.assert_not_called()
    emit.assert_not_called()


def test_eval_preset_omits_autosave_hint_from_observation() -> None:
    cfg = HarnessConfig.eval_preset(
        sav_path="/tmp/pokeblue.sav",
        ingame_save_interval_sec=1800.0,
    )
    agent = _make_agent(cfg)
    status = {"map_id": 12, "map_name": "Route 1", "party": [], "badges": [], "money": 0}
    with patch.object(
        agent,
        "state",
        return_value={"rom": {"filename": "pokeblue.gb"}, "pokemon": {"x": 5, "y": 6}},
    ):
        text = agent._observation_text(status)
    assert AUTO_SAVE_HINT not in text


def test_eval_preset_disables_lab_softlock_and_all_frlg_legacy_skips() -> None:
    cfg = HarnessConfig.eval_preset()
    agent = _make_agent(cfg)
    agent._meta.milestones = FRLG_MILESTONES
    agent._meta.state.reached = ["leave-bedroom", "exit-house", "get-starter"]
    agent._frozen_xy = (40, 5, 3)
    agent._frozen_turns = 10

    with patch.object(agent, "state") as state, patch.object(
        agent, "_status"
    ) as status, patch.object(agent, "press") as press, patch.object(
        agent, "sequence"
    ) as sequence, patch.object(agent, "load_state") as load_state, patch.object(
        agent, "_tool_goto"
    ) as goto, patch.object(agent, "_single_step") as single_step, patch.object(
        agent, "emit"
    ) as emit:
        assert agent._recover_lab_softlock() is False
        assert agent._step_off_frlg_pallet_door() is False
        assert agent._advance_frlg_oak_scene() is False
        assert agent._finish_frlg_lab_departure() is False
        assert agent._enter_frlg_route1_from_pallet() is False
        assert agent._legacy_skips.run_turn_skips() is False

    state.assert_not_called()
    status.assert_not_called()
    press.assert_not_called()
    sequence.assert_not_called()
    load_state.assert_not_called()
    goto.assert_not_called()
    single_step.assert_not_called()
    emit.assert_not_called()


def test_stream_preset_keeps_continue_boot_and_periodic_save_active() -> None:
    cfg = HarnessConfig.stream_preset(
        sav_path="/tmp/pokeblue.sav",
        ingame_save_interval_sec=30.0,
    )
    assert cfg.battery_save_autoplay is True
    assert cfg.legacy_skips is True

    agent = _make_agent(cfg)
    boot_sim = {"phase": "title", "tick": 0}
    boot_presses: list[str] = []

    def boot_state() -> dict[str, Any]:
        if boot_sim["phase"] == "title":
            return _pregame_state(screen=f"title-{boot_sim['tick']}")
        if boot_sim["phase"] == "menu":
            return _pregame_state(
                player_name="BLUE",
                money=3000,
                party_count=1,
                play_time="0:30",
                menu_state=0,
                screen="menu",
            )
        return _pregame_state(
            game_started=True,
            player_name="BLUE",
            money=3000,
            party_count=1,
            play_time="0:30",
            screen="overworld",
        )

    def boot_press(button: str) -> None:
        boot_presses.append(button)
        if boot_sim["phase"] == "title" and button == "START":
            boot_sim["phase"] = "menu"
        elif boot_sim["phase"] == "menu" and button == "A":
            boot_sim["phase"] = "overworld"

    with patch.object(agent, "state", side_effect=boot_state), patch.object(
        agent, "press", side_effect=boot_press
    ), patch.object(
        agent, "sequence", side_effect=lambda _steps: boot_sim.__setitem__("tick", boot_sim["tick"] + 1)
    ), patch.object(agent, "emit"), patch.object(agent, "should_stop", return_value=False):
        rounds = agent._autoplay_continue_save()

    assert rounds == 2
    assert boot_presses == ["START", "A"]
    assert agent._continue_boot_done is True

    save_sim = _SimpleIngameSaveSim()
    agent._ingame_save_clock = 0.0
    with patch.object(agent, "state", side_effect=save_sim.state), patch.object(
        agent, "press", side_effect=save_sim.press
    ), patch.object(agent, "sequence"), patch.object(agent, "emit"), patch.object(
        agent, "should_stop", return_value=False
    ), patch.object(agent, "_commit_durable_memory") as commit_mem, patch(
        "harness.runtime.autoplay.time.monotonic", return_value=10_000.0
    ), patch("harness.runtime.autoplay.time.time", return_value=1_700_000_000.0):
        assert agent._autoplay_ingame_save() is True

    assert save_sim.phase == "overworld"
    assert save_sim.fingerprint == "after-save"
    assert save_sim.presses[0] == "START"
    assert agent._last_ingame_save_unix == 1_700_000_000.0
    commit_mem.assert_called_once()


def test_stream_preset_keeps_legacy_skips_active() -> None:
    cfg = HarnessConfig.stream_preset()
    agent = _make_agent(cfg)
    agent._frozen_xy = (40, 5, 3)
    agent._frozen_turns = 6
    lab_state = {
        "pokemon": {"x": 5, "y": 3},
        "status": {"map_id": 40, "party": [{"nickname": "SQUIRTLE", "level": 5}]},
    }
    with patch.object(agent, "state", return_value=lab_state), patch.object(
        agent, "load_state"
    ) as load_state, patch.object(agent, "emit"):
        assert agent._recover_lab_softlock() is True
    load_state.assert_called_once_with("post-starter")

    door_state = {"pokemon": {"x": 6, "y": 7}, "status": {"map_id": 768, "party": []}}
    with patch.object(agent, "state", return_value=door_state), patch.object(
        agent, "press"
    ) as press, patch.object(agent, "sequence"), patch.object(agent, "emit"):
        assert agent._step_off_frlg_pallet_door() is True
    press.assert_called_once_with("RIGHT")


def test_status_flags5_bit7_locks_input_and_bit6_does_not() -> None:
    assert BIT_SCRIPTED_MOVEMENT_STATE == 0x80
    assert is_input_locked({"joy_ignore": 0, "status_flags5": 0x80}) is True
    assert is_input_locked({"joy_ignore": 0, "status_flags5": 0xC0}) is True
    assert is_input_locked({"joy_ignore": 0, "status_flags5": 0x40}) is False
    assert is_input_locked({"joy_ignore": 0, "status_flags5": 0x00}) is False
    assert is_input_locked({"joy_ignore": 0, "status_flags5": 0x3F}) is False
    assert is_input_locked({"joy_ignore": 0xFF, "status_flags5": 0x00}) is True
    assert is_input_locked({}) is False

    press_mock = MagicMock()
    sequence_mock = MagicMock()
    emit_mock = MagicMock()
    bit6_controller = AutoplayController(
        HarnessConfig.eval_preset(),
        AutoplayEnv(
            state=lambda: {"pokemon": {"joy_ignore": 0, "status_flags5": 0x40}},
            status=lambda: {},
            press=press_mock,
            sequence=sequence_mock,
            emit=emit_mock,
            emit_safe=emit_mock,
            should_stop=lambda: False,
            commit_durable_memory=lambda: None,
        ),
    )
    assert bit6_controller.input_locked() is False
    assert bit6_controller.autoplay_cutscene() == 0
    press_mock.assert_not_called()
    sequence_mock.assert_not_called()
    emit_mock.assert_not_called()

    bit7_states = iter(
        [
            {"pokemon": {"joy_ignore": 0, "status_flags5": 0x80}},
            {"pokemon": {"joy_ignore": 0, "status_flags5": 0x00}},
        ]
    )
    bit7_controller = AutoplayController(
        HarnessConfig.eval_preset(),
        AutoplayEnv(
            state=lambda: next(bit7_states),
            status=lambda: {},
            press=press_mock,
            sequence=sequence_mock,
            emit=emit_mock,
            emit_safe=emit_mock,
            should_stop=lambda: False,
            commit_durable_memory=lambda: None,
        ),
    )
    assert bit7_controller.autoplay_cutscene() == 1
    press_mock.assert_called_once_with("A")
    sequence_mock.assert_called_once_with([{"type": "wait", "frames": 180}])
    emit_mock.assert_called_once_with(
        "lifecycle", {"status": "cutscene_autoplay", "rounds": 1}
    )


def test_standalone_legacy_skips_respects_config_flag() -> None:
    press_mock = MagicMock()
    load_state_mock = MagicMock()
    env = LegacySkipsEnv(
        state=lambda: {"pokemon": {"x": 6, "y": 7}, "status": {"map_id": 768, "party": []}},
        status=lambda: {"map_id": 768, "party": []},
        press=press_mock,
        sequence=MagicMock(),
        load_state=load_state_mock,
        emit=MagicMock(),
        current_milestone_key=lambda: "route-1",
        reached_milestones=lambda: [],
        goto_tile=MagicMock(),
        single_step=MagicMock(return_value=True),
        clear_map_blockers=MagicMock(),
    )

    disabled = LegacySkips(HarnessConfig.eval_preset(), env)
    assert disabled.run_turn_skips() is False
    press_mock.assert_not_called()
    load_state_mock.assert_not_called()

    enabled = LegacySkips(HarnessConfig.stream_preset(), env)
    assert enabled.run_turn_skips() is True
    press_mock.assert_called_once_with("RIGHT")
