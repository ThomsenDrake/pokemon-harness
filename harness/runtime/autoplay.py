"""Operational emulator autoplay drivers for Gen 1 battery saves and cutscenes.

Owns:
- Battery-save title/Continue boot autoplay (gated on ``config.battery_save_autoplay``)
- Periodic and event-driven in-game ``START -> SAVE`` driver and exit flush
  (gated on ``config.battery_save_autoplay``)
- Cutscene hard input-lock ``A``-tapper (``is_input_locked`` / ``autoplay_cutscene``)
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from harness.config import DEFAULT_INGAME_SAVE_INTERVAL_SEC, HarnessConfig

CONTINUE_TITLE_READY_FRAMES = 1700
CONTINUE_TITLE_SETTLE_FRAMES = 240
CONTINUE_MENU_SETTLE_FRAMES = 60
CONTINUE_OVERWORLD_SETTLE_FRAMES = 120
CONTINUE_TITLE_ANIMATION_FRAMES = 210
MAX_CONTINUE_TITLE_PRESSES = 8
MAX_CONTINUE_MENU_PRESSES = 16
TITLE_DEBUG_PLAYER_NAME = "NINTEN"
SAVE_MENU_HINT = (
    "SAVE: a saved game exists. On the main menu, always choose CONTINUE, never NEW GAME."
)
AUTO_SAVE_HINT = (
    "SAVE: progress is saved automatically. Do not open START to save."
)

INGAME_SAVE_MENU_SETTLE_FRAMES = 60
INGAME_SAVE_WRITE_WAIT_FRAMES = 240
MAX_INGAME_SAVE_MENU_STEPS = 10
MAX_INGAME_SAVE_BACKOUT_PRESSES = 12
MAX_INGAME_SAVE_POLLS = 8
MAX_INGAME_SAVE_FLUSH_ROUNDS = 8
MAX_INGAME_SAVE_READY_POLLS = 10
MAX_INGAME_SAVE_START_PRESSES = 3
MAX_INGAME_SAVE_FAILURES = 3
INGAME_SAVE_READY_WAIT_FRAMES = 30

START_MENU_TOP_X = 0x0B
START_MENU_TOP_Y = 0x02
START_MENU_MAX_NO_DEX = 6
START_MENU_MAX_DEX = 7
START_MENU_SAVE_NO_DEX = 3
START_MENU_SAVE_DEX = 4

YES_NO_TOP_X = 0x01
YES_NO_TOP_Y = 0x08
YES_NO_MAX_MENU_ITEM = 1
YES_MENU_ITEM = 0
WINDOW_HIDDEN_Y = 0x90

BIT_SCRIPTED_NPC_MOVEMENT = 1 << 0
BIT_DISABLE_JOYPAD = 1 << 5
BIT_SCRIPTED_MOVEMENT_STATE = 1 << 7
BIT_WARP_FROM_CUR_SCRIPT = 1 << 3
BIT_ON_DUNGEON_WARP = 1 << 4
BIT_LINK_CONNECTED = 1 << 6
BIT_FLY_OR_DUNGEON_WARP = 1 << 2
BIT_FLY_WARP = 1 << 3
BIT_DUNGEON_WARP = 1 << 4
BIT_ESCAPE_WARP = 1 << 6
BIT_FORCED_WARP = 1 << 2
BIT_STANDING_ON_DOOR = 1 << 0
BIT_EXITING_DOOR = 1 << 1
BIT_FONT_LOADED = 1 << 0
WARP_STATUS_FLAGS6 = (
    BIT_FLY_OR_DUNGEON_WARP | BIT_FLY_WARP | BIT_DUNGEON_WARP | BIT_ESCAPE_WARP
)

CUTSCENE_MAX_ROUNDS = 20
CUTSCENE_WAIT_FRAMES = 180

INGAME_SAVE_REQUIRED_LABELS = (
    "joy_ignore",
    "status_flags5",
    "in_battle",
    "font_loaded",
    "walk_counter",
    "sprites_enabled",
    "status_flags3",
    "status_flags4",
    "status_flags6",
    "status_flags7",
    "movement_flags",
    "window_y",
    "menu_state",
    "max_menu_item",
    "top_menu_x",
    "top_menu_y",
)


@dataclass(frozen=True)
class AutoplayEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    emit: Callable[[str, dict[str, Any]], Any]
    emit_safe: Callable[[str, dict[str, Any]], None]
    should_stop: Callable[[], bool]
    commit_durable_memory: Callable[[], None]


def label_int(pokemon: Mapping[str, Any], key: str) -> int | None:
    value = pokemon.get(key)
    return value if isinstance(value, int) else None


def is_input_locked(pokemon: Mapping[str, Any]) -> bool:
    """True while the game runs a scripted scene (player not controllable).

    Covers both wJoyIgnore and wStatusFlags5 bit 7 (BIT_SCRIPTED_MOVEMENT_STATE = 0x80).
    Bit 6 (BIT_NO_TEXT_DELAY = 0x40) is set by list/battle/party menus and is NOT
    an input lock.
    """
    if pokemon.get("joy_ignore"):
        return True
    flags5 = pokemon.get("status_flags5")
    return bool(isinstance(flags5, int) and flags5 & BIT_SCRIPTED_MOVEMENT_STATE)


def gen1_rom_loaded(state: Mapping[str, Any]) -> bool:
    rom = str((state.get("rom") or {}).get("filename") or "")
    return not rom.lower().endswith(".gba")


def save_restored_to_wram(state: Mapping[str, Any]) -> bool:
    """True after MainMenu has copied a cartridge save into WRAM.

    Title leaves the debug name NINTEN in wPlayerName, so a non-empty name
    is not enough. A real save restores the trainer name, party, money,
    play time, or Pokédex count.
    """
    status = state.get("status") or {}
    pokemon = state.get("pokemon") or {}
    name = str(status.get("player_name") or "")
    if name and name != TITLE_DEBUG_PLAYER_NAME:
        return True
    party_count = pokemon.get("party_count")
    if isinstance(party_count, int) and party_count > 0:
        return True
    money = status.get("money")
    if isinstance(money, int) and money > 0:
        return True
    play_time = status.get("play_time")
    if isinstance(play_time, str) and play_time not in {"", "0:00"}:
        return True
    owned = status.get("pokedex_owned")
    return isinstance(owned, int) and owned > 0


def screen_hash(state: Mapping[str, Any]) -> str | None:
    value = (state.get("screen") or {}).get("sha256")
    return value if isinstance(value, str) and value else None


def sram_fingerprint(state: Mapping[str, Any]) -> str | None:
    sram = state.get("sram")
    if not isinstance(sram, dict):
        return None
    fingerprint = sram.get("fingerprint")
    return fingerprint if isinstance(fingerprint, str) and fingerprint else None


def sram_valid(state: Mapping[str, Any]) -> bool:
    sram = state.get("sram")
    return isinstance(sram, dict) and sram.get("valid") is True


def safe_to_ingame_save(state: Mapping[str, Any]) -> tuple[bool, str]:
    """True when the overworld can accept START -> SAVE without stealing a scene.

    Gating uses pret labels already resolved through the harness .sym:
    - game_started / wUpdateSpritesEnabled: a map is entered, not the title
    - wIsInBattle: never save mid-battle
    - wJoyIgnore, wStatusFlags5 BIT_DISABLE_JOYPAD / scripted-movement bits
    - wWalkCounter, wMovementFlags BIT_STANDING_ON_DOOR / BIT_EXITING_DOOR,
      warp bits on wStatusFlags3/6/7: not mid-step, mid-warp, or still
      walking out of a door. wIgnoreInputCounter wraps 0 to $FF during free roam.
    - wFontLoaded and hWY: no text box or menu on screen
    - wStatusFlags4 BIT_LINK_CONNECTED: SAVE is RESET in link rooms
    Missing labels fail closed so an incomplete .sym cannot open the menu.
    """
    status = state.get("status") or {}
    pokemon = state.get("pokemon") or {}
    if status.get("game_started") is not True:
        return False, "not_in_overworld"
    if status.get("battle"):
        return False, "in_battle"
    missing = [key for key in INGAME_SAVE_REQUIRED_LABELS if label_int(pokemon, key) is None]
    if missing:
        return False, "missing_ram_labels"
    if label_int(pokemon, "in_battle"):
        return False, "in_battle"
    if label_int(pokemon, "joy_ignore"):
        return False, "joy_ignore"
    flags5 = label_int(pokemon, "status_flags5") or 0
    if flags5 & (BIT_SCRIPTED_NPC_MOVEMENT | BIT_DISABLE_JOYPAD | BIT_SCRIPTED_MOVEMENT_STATE):
        return False, "scripted_movement"
    if label_int(pokemon, "walk_counter"):
        return False, "mid_step"
    if label_int(pokemon, "sprites_enabled") != 1:
        return False, "sprites_disabled"
    if (label_int(pokemon, "font_loaded") or 0) & BIT_FONT_LOADED:
        return False, "text_or_menu"
    if label_int(pokemon, "window_y") != WINDOW_HIDDEN_Y:
        return False, "text_or_menu"
    flags3 = label_int(pokemon, "status_flags3") or 0
    if flags3 & (BIT_WARP_FROM_CUR_SCRIPT | BIT_ON_DUNGEON_WARP):
        return False, "mid_warp"
    flags4 = label_int(pokemon, "status_flags4") or 0
    if flags4 & BIT_LINK_CONNECTED:
        return False, "link_connected"
    flags6 = label_int(pokemon, "status_flags6") or 0
    if flags6 & WARP_STATUS_FLAGS6:
        return False, "mid_warp"
    flags7 = label_int(pokemon, "status_flags7") or 0
    if flags7 & BIT_FORCED_WARP:
        return False, "mid_warp"
    movement = label_int(pokemon, "movement_flags") or 0
    if movement & (BIT_STANDING_ON_DOOR | BIT_EXITING_DOOR):
        return False, "mid_warp"
    return True, "ok"


def start_menu_save_index(pokemon: Mapping[str, Any]) -> int | None:
    if label_int(pokemon, "top_menu_x") != START_MENU_TOP_X:
        return None
    if label_int(pokemon, "top_menu_y") != START_MENU_TOP_Y:
        return None
    max_item = label_int(pokemon, "max_menu_item")
    if max_item == START_MENU_MAX_NO_DEX:
        return START_MENU_SAVE_NO_DEX
    if max_item == START_MENU_MAX_DEX:
        return START_MENU_SAVE_DEX
    return None


def yes_no_menu_open(pokemon: Mapping[str, Any]) -> bool:
    return (
        label_int(pokemon, "max_menu_item") == YES_NO_MAX_MENU_ITEM
        and label_int(pokemon, "top_menu_x") == YES_NO_TOP_X
        and label_int(pokemon, "top_menu_y") == YES_NO_TOP_Y
    )


def menu_ram_snapshot(state: Mapping[str, Any]) -> dict[str, int | None]:
    pokemon = state.get("pokemon") or {}
    return {
        "top_menu_x": label_int(pokemon, "top_menu_x"),
        "top_menu_y": label_int(pokemon, "top_menu_y"),
        "max_menu_item": label_int(pokemon, "max_menu_item"),
    }


class AutoplayController:
    """Drives battery-save Continue boot, periodic START -> SAVE, and cutscene A-taps."""

    def __init__(self, config: HarnessConfig, env: AutoplayEnv) -> None:
        self._config = config
        self._env = env
        self.continue_boot_done: bool = False
        self.ingame_save_clock: float | None = None
        self.last_ingame_save_unix: float | None = None
        self.ingame_save_schedule_logged: bool = False
        self.last_save_badges: tuple[str, ...] | None = None
        self.last_save_map_id: int | None = None
        self.pending_event_save: bool = False
        self.unsafe_save_logged: bool = False
        self.ingame_save_failures: int = 0

    def reset_for_run(self) -> None:
        self.continue_boot_done = False

    def restore_last_save_timestamp(self, raw: Any) -> None:
        self.last_ingame_save_unix = (
            float(raw)
            if isinstance(raw, (int, float)) and raw > 0
            else None
        )
        self.ingame_save_clock = None
        self.ingame_save_schedule_logged = False

    def clear_save_history(self) -> None:
        self.last_ingame_save_unix = None
        self.ingame_save_clock = None
        self.ingame_save_schedule_logged = False

    def input_locked(self, pokemon: Mapping[str, Any] | None = None) -> bool:
        snapshot = pokemon if pokemon is not None else (self._env.state().get("pokemon") or {})
        return is_input_locked(snapshot)

    def autoplay_cutscene(self) -> int:
        """Advance scripted scenes without spending LLM calls."""
        rounds = 0
        for _ in range(CUTSCENE_MAX_ROUNDS):
            if not self.input_locked():
                break
            self._env.press("A")
            self._env.sequence([{"type": "wait", "frames": CUTSCENE_WAIT_FRAMES}])
            rounds += 1
        if rounds:
            self._env.emit("lifecycle", {"status": "cutscene_autoplay", "rounds": rounds})
        return rounds

    def battery_save_configured(self) -> bool:
        return bool((self._config.sav_path or "").strip())

    def battery_save_for_run(self, state: Mapping[str, Any] | None = None) -> bool:
        """True when sav_path is set and its stem matches the loaded ROM."""
        raw = (self._config.sav_path or "").strip()
        if not raw:
            return False
        current = state if state is not None else self._env.state()
        rom = str((current.get("rom") or {}).get("filename") or "")
        if not rom:
            return True
        sav_stem = os.path.splitext(os.path.basename(raw))[0]
        rom_stem = os.path.splitext(os.path.basename(rom))[0]
        return sav_stem == rom_stem

    def should_hold_for_continue_boot(self) -> bool:
        return (
            self._config.battery_save_autoplay
            and not self.continue_boot_done
            and self.battery_save_for_run()
            and self._env.status().get("game_started") is False
        )

    def observation_save_hints(self, state: Mapping[str, Any]) -> list[str]:
        if self._config.guidance_mode == "none":
            return []
        if not self.battery_save_for_run(state):
            return []
        hints = [SAVE_MENU_HINT]
        if (
            self._config.battery_save_autoplay
            and self.ingame_save_interval_sec() > 0
            and gen1_rom_loaded(state)
        ):
            hints.append(AUTO_SAVE_HINT)
        return hints

    def _title_screen_animating(self) -> bool:
        before = screen_hash(self._env.state())
        if before is None:
            return True
        self._env.sequence([{"type": "wait", "frames": CONTINUE_TITLE_ANIMATION_FRAMES}])
        after = screen_hash(self._env.state())
        if after is None:
            return True
        return before != after

    def autoplay_continue_save(self) -> int:
        """Continue a Gen 1 battery save without spending LLM calls."""
        if not self._config.battery_save_autoplay:
            return 0
        if self.continue_boot_done:
            return 0
        if not self.battery_save_configured():
            return 0
        state = self._env.state()
        if not self.battery_save_for_run(state):
            return 0
        if not gen1_rom_loaded(state):
            return 0
        status = state.get("status") or {}
        if status.get("game_started") is True:
            self.continue_boot_done = True
            return 0
        if status.get("game_started") is not False:
            return 0

        rounds = 0
        frame = state.get("frame")
        if isinstance(frame, int) and frame < CONTINUE_TITLE_READY_FRAMES:
            self._env.sequence(
                [{"type": "wait", "frames": CONTINUE_TITLE_READY_FRAMES - frame}]
            )

        for _ in range(MAX_CONTINUE_TITLE_PRESSES):
            if self._env.should_stop():
                break
            state = self._env.state()
            status = state.get("status") or {}
            if status.get("game_started") is True:
                break
            if save_restored_to_wram(state):
                break
            if not self._title_screen_animating():
                break
            self._env.press("START")
            self._env.sequence([{"type": "wait", "frames": CONTINUE_TITLE_SETTLE_FRAMES}])
            rounds += 1

        for _ in range(MAX_CONTINUE_MENU_PRESSES):
            if self._env.should_stop():
                break
            state = self._env.state()
            status = state.get("status") or {}
            if status.get("game_started") is True:
                break
            if not save_restored_to_wram(state):
                break
            cursor = (state.get("pokemon") or {}).get("menu_state")
            if cursor == 0:
                self._env.press("A")
            elif isinstance(cursor, int) and cursor > 0:
                self._env.press("UP")
            else:
                break
            self._env.sequence([{"type": "wait", "frames": CONTINUE_MENU_SETTLE_FRAMES}])
            rounds += 1

        if self._env.status().get("game_started") is True:
            self.continue_boot_done = True
            self._env.sequence(
                [{"type": "wait", "frames": CONTINUE_OVERWORLD_SETTLE_FRAMES}]
            )
        if rounds:
            self._env.emit(
                "lifecycle",
                {
                    "status": "continue_save_autoplay",
                    "rounds": rounds,
                    "entered": self._env.status().get("game_started") is True,
                },
            )
        return rounds

    def ingame_save_interval_sec(self) -> float:
        return self._config.ingame_save_interval_sec

    def _battery_sav_mtime(self) -> float | None:
        raw = (self._config.sav_path or "").strip()
        if not raw:
            return None
        try:
            stamp = os.path.getmtime(raw)
        except OSError:
            return None
        return stamp if stamp > 0 else None

    def _known_last_ingame_save_unix(self) -> tuple[float | None, str]:
        if isinstance(self.last_ingame_save_unix, (int, float)) and self.last_ingame_save_unix > 0:
            return float(self.last_ingame_save_unix), "memory"
        mtime = self._battery_sav_mtime()
        if mtime is not None:
            return mtime, "sav_mtime"
        return None, "none"

    def _log_ingame_save_schedule(
        self, reason: str, elapsed: float, interval: float, source: str
    ) -> None:
        if self.ingame_save_schedule_logged:
            return
        self.ingame_save_schedule_logged = True
        self._env.emit_safe(
            "lifecycle",
            {
                "status": "ingame_save",
                "result": "scheduled",
                "reason": reason,
                "elapsed_sec": round(elapsed, 3),
                "interval_sec": interval,
                "source": source,
            },
        )

    def update_ingame_save_triggers(self, status: Mapping[str, Any]) -> None:
        badges = tuple(str(name) for name in (status.get("badges") or []))
        if self.last_save_badges is None:
            self.last_save_badges = badges
        elif set(badges) - set(self.last_save_badges):
            self.pending_event_save = True
            self.last_save_badges = badges
        else:
            self.last_save_badges = badges

        map_id = status.get("map_id")
        map_name = str(status.get("map_name") or "")
        if isinstance(map_id, int):
            if self.last_save_map_id is None:
                self.last_save_map_id = map_id
            elif map_id != self.last_save_map_id:
                if "pokecenter" in map_name.lower():
                    self.pending_event_save = True
                self.last_save_map_id = map_id

    def _overworld_has_control(self, state: Mapping[str, Any]) -> bool:
        safe, _ = safe_to_ingame_save(state)
        return safe

    def _wait_for_overworld_control(self) -> bool:
        for _ in range(MAX_INGAME_SAVE_READY_POLLS):
            if self._env.should_stop():
                return False
            if self._overworld_has_control(self._env.state()):
                return True
            self._env.sequence([{"type": "wait", "frames": INGAME_SAVE_READY_WAIT_FRAMES}])
        return self._overworld_has_control(self._env.state())

    def _press_and_wait(
        self, button: str, frames: int = INGAME_SAVE_MENU_SETTLE_FRAMES
    ) -> None:
        self._env.press(button)
        self._env.sequence([{"type": "wait", "frames": frames}])

    def _back_out_to_overworld(self) -> bool:
        for _ in range(MAX_INGAME_SAVE_BACKOUT_PRESSES):
            if self._env.should_stop():
                break
            if self._overworld_has_control(self._env.state()):
                return True
            self._press_and_wait("B")
        return self._overworld_has_control(self._env.state())

    def _wait_for_start_menu(self) -> int | None:
        for _ in range(MAX_INGAME_SAVE_POLLS):
            pokemon = self._env.state().get("pokemon") or {}
            save_index = start_menu_save_index(pokemon)
            if save_index is not None:
                return save_index
            self._env.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])
        return None

    def _move_start_menu_cursor(self, save_index: int) -> bool:
        for _ in range(MAX_INGAME_SAVE_MENU_STEPS):
            pokemon = self._env.state().get("pokemon") or {}
            if start_menu_save_index(pokemon) != save_index:
                return False
            cursor = label_int(pokemon, "menu_state")
            if cursor is None:
                return False
            if cursor == save_index:
                return True
            self._press_and_wait("DOWN" if cursor < save_index else "UP")
        pokemon = self._env.state().get("pokemon") or {}
        return (
            start_menu_save_index(pokemon) == save_index
            and label_int(pokemon, "menu_state") == save_index
        )

    def _confirm_yes_prompt(self) -> bool:
        for _ in range(MAX_INGAME_SAVE_POLLS):
            pokemon = self._env.state().get("pokemon") or {}
            if yes_no_menu_open(pokemon):
                break
            self._env.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])
        else:
            return False
        for _ in range(MAX_INGAME_SAVE_MENU_STEPS):
            pokemon = self._env.state().get("pokemon") or {}
            if not yes_no_menu_open(pokemon):
                return False
            cursor = label_int(pokemon, "menu_state")
            if cursor == YES_MENU_ITEM:
                self._press_and_wait("A")
                return True
            if cursor is None:
                return False
            self._press_and_wait("UP")
        return False

    def _finish_save_text(self) -> None:
        self._env.sequence([{"type": "wait", "frames": INGAME_SAVE_WRITE_WAIT_FRAMES}])
        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        if not self._overworld_has_control(state):
            if (label_int(pokemon, "font_loaded") or 0) & BIT_FONT_LOADED:
                self._press_and_wait("A", INGAME_SAVE_WRITE_WAIT_FRAMES)
            if not self._overworld_has_control(self._env.state()):
                self._back_out_to_overworld()

    def run_ingame_save(self, trigger: str) -> str:
        self._env.emit(
            "lifecycle",
            {"status": "ingame_save", "result": "attempt", "trigger": trigger},
        )
        before_state = self._env.state()
        before_fp = sram_fingerprint(before_state)
        observed = menu_ram_snapshot(before_state)
        try:
            if not self._wait_for_overworld_control():
                observed = menu_ram_snapshot(self._env.state())
                raise RuntimeError("overworld_not_ready")
            save_index = None
            for _ in range(MAX_INGAME_SAVE_START_PRESSES):
                if self._env.should_stop():
                    raise RuntimeError("stopped")
                if not self._wait_for_overworld_control():
                    observed = menu_ram_snapshot(self._env.state())
                    raise RuntimeError("overworld_not_ready")
                self._press_and_wait("START")
                save_index = self._wait_for_start_menu()
                observed = menu_ram_snapshot(self._env.state())
                if save_index is not None:
                    break
                self._back_out_to_overworld()
            if save_index is None:
                raise RuntimeError("start_menu_not_found")
            if not self._move_start_menu_cursor(save_index):
                raise RuntimeError("save_cursor_not_verified")
            pokemon = self._env.state().get("pokemon") or {}
            if label_int(pokemon, "menu_state") != save_index:
                raise RuntimeError("save_item_mismatch")
            self._press_and_wait("A")
            if not self._confirm_yes_prompt():
                raise RuntimeError("yes_prompt_failed")
            pokemon = self._env.state().get("pokemon") or {}
            if yes_no_menu_open(pokemon):
                if not self._confirm_yes_prompt():
                    raise RuntimeError("overwrite_prompt_failed")
            self._finish_save_text()
            after = self._env.state()
            if not self._overworld_has_control(after):
                raise RuntimeError("overworld_not_restored")
            after_fp = sram_fingerprint(after)
            if before_fp is None or after_fp is None:
                raise RuntimeError("sram_fingerprint_missing")
            if after_fp == before_fp or not sram_valid(after):
                raise RuntimeError("sram_unchanged")
        except Exception as exc:
            if str(exc) != "start_menu_not_found":
                observed = menu_ram_snapshot(self._env.state())
            restored = self._back_out_to_overworld()
            result = "failed"
            self._env.emit(
                "lifecycle",
                {
                    "status": "ingame_save",
                    "result": result,
                    "trigger": trigger,
                    "reason": str(exc),
                    "control_restored": restored,
                    "top_menu_x": observed["top_menu_x"],
                    "top_menu_y": observed["top_menu_y"],
                    "max_menu_item": observed["max_menu_item"],
                },
            )
            return result
        self._env.emit(
            "lifecycle",
            {"status": "ingame_save", "result": "saved", "trigger": trigger},
        )
        return "saved"

    def autoplay_ingame_save(self) -> bool:
        """Save Gen 1 progress without an LLM call when a matching battery save is loaded."""
        if not self._config.battery_save_autoplay:
            return False
        interval = self.ingame_save_interval_sec()
        if interval <= 0:
            return False
        if not self.battery_save_configured():
            return False
        state = self._env.state()
        if not self.battery_save_for_run(state) or not gen1_rom_loaded(state):
            return False
        if not sram_valid(state):
            if not self.unsafe_save_logged:
                self._env.emit(
                    "lifecycle",
                    {"status": "ingame_save", "result": "skipped", "reason": "sram_invalid"},
                )
                self.unsafe_save_logged = True
            return False
        status = state.get("status") or {}
        self.update_ingame_save_triggers(status)
        now = time.monotonic()
        if self.ingame_save_clock is None:
            last, source = self._known_last_ingame_save_unix()
            if last is not None:
                elapsed = max(0.0, time.time() - last)
                self.ingame_save_clock = now - elapsed
                reason = "overdue" if elapsed >= interval else "resume"
                self._log_ingame_save_schedule(reason, elapsed, interval, source)
                if elapsed < interval and not self.pending_event_save:
                    return False
            else:
                self.ingame_save_clock = now
                self._log_ingame_save_schedule("fresh", 0.0, interval, source)
                if not self.pending_event_save:
                    return False
        due = self.pending_event_save or (now - self.ingame_save_clock) >= interval
        if not due:
            return False
        safe, reason = safe_to_ingame_save(state)
        if not safe:
            if self._wait_for_overworld_control():
                safe, reason = True, "ok"
            else:
                if not self.unsafe_save_logged:
                    self._env.emit(
                        "lifecycle",
                        {"status": "ingame_save", "result": "skipped", "reason": reason},
                    )
                    self.unsafe_save_logged = True
                return False
        self.unsafe_save_logged = False
        trigger = "event" if self.pending_event_save else "interval"
        result = self.run_ingame_save(trigger)
        if result == "saved":
            self.ingame_save_clock = time.monotonic()
            self.last_ingame_save_unix = time.time()
            self.pending_event_save = False
            self._env.commit_durable_memory()
            self.ingame_save_failures = 0
            return True
        self.ingame_save_failures += 1
        if self.ingame_save_failures >= MAX_INGAME_SAVE_FAILURES:
            self.ingame_save_clock = time.monotonic()
            self.pending_event_save = False
            self.ingame_save_failures = 0
        return False

    def flush_ingame_save_before_exit(self) -> None:
        """Finish a pending badge/center save after the last model turn."""
        if (
            not self._config.battery_save_autoplay
            or self.ingame_save_interval_sec() <= 0
            or not self.battery_save_configured()
        ):
            return
        for _ in range(MAX_INGAME_SAVE_FLUSH_ROUNDS):
            if self._env.should_stop():
                return
            self.autoplay_cutscene()
            if self.autoplay_ingame_save():
                return
            safe, _reason = safe_to_ingame_save(self._env.state())
            if safe and not self.pending_event_save:
                return
            self._env.sequence([{"type": "wait", "frames": INGAME_SAVE_MENU_SETTLE_FRAMES}])
