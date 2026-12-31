from __future__ import annotations

from typing import Any, Callable
from unittest.mock import patch

from env.text_gen1 import (
    TILE_BORDER_BL,
    TILE_BORDER_BR,
    TILE_BORDER_H,
    TILE_BORDER_TL,
    TILE_BORDER_TR,
    TILE_BORDER_V,
    TILE_CURSOR,
    TILEMAP_SIZE,
    TILEMAP_WIDTH,
    classify_control,
    decode_menu_state,
    decode_tilemap,
)
from harness.actions.battle import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_ITEM_MENU_X,
    BATTLE_ITEM_MENU_Y,
    BATTLE_MENU_SETTLE_FRAMES,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_TEXT_SETTLE_STEP_FRAMES,
    BIT_TRAINER_BATTLE,
    BattleController,
    BattleEnv,
    MAX_BATTLE_RESOLVE_POLLS,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
)
from harness.actions.menus import (
    MENU_SETTLE_FRAMES,
    MenuActionController,
    MenuActionEnv,
    SHOP_TEXT_SETTLE_STEP_FRAMES,
)
from harness.actions.navigation import (
    NavigationController,
    NavigationEnv,
    script_holds_movement,
)
from harness.actions.raw import (
    EMPTY_TRANSITION_STEP_FRAMES,
    INTERACT_SETTLE_STEP_FRAMES,
    PRESS_SETTLE_FRAMES,
)
from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.memory.world import WorldMemory
from harness.perception.observer import ObservationBuilder, ObserverEnv
from harness.runtime.autoplay import (
    BIT_DISABLE_JOYPAD,
    BIT_SCRIPTED_MOVEMENT_STATE,
    BIT_SCRIPTED_NPC_MOVEMENT,
)


def _make_agent(config: HarnessConfig) -> GymAgent:
    return GymAgent(config=config, llm=object())


class _TimedPressGame:
    def __init__(
        self,
        *,
        on_press: Callable[[_TimedPressGame, str], None] | None = None,
        on_wait: Callable[[_TimedPressGame, int], None] | None = None,
        control: str = "DIALOGUE",
        screen_text: str | None = "Box 1 ▼",
        in_battle: int = 0,
        battle: dict[str, Any] | None = None,
        menu: dict[str, Any] | None = None,
        font_loaded: int = 1,
        window_y: int = 0x60,
        text_state: int = TEXT_BOX_MESSAGE,
        top_menu_x: int = 0,
        top_menu_y: int = 0,
        max_menu_item: int = 0,
        menu_state: int = 0,
        status_flags7: int = 0,
        advance_frames: bool = True,
    ) -> None:
        self.on_press = on_press
        self.on_wait = on_wait
        self.control = control
        self.screen_text = screen_text
        self.in_battle = in_battle
        self.battle = battle
        self.menu = menu
        self.font_loaded = font_loaded
        self.window_y = window_y
        self.text_state = text_state
        self.top_menu_x = top_menu_x
        self.top_menu_y = top_menu_y
        self.max_menu_item = max_menu_item
        self.menu_state = menu_state
        self.status_flags7 = status_flags7
        self.joy_ignore = 0
        self.frame = 100
        self.elapsed = 0
        self.advance_frames = advance_frames
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": 4,
                "y": 5,
                "facing": 0x04,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "in_battle": self.in_battle,
                "text_state": self.text_state,
                "top_menu_x": self.top_menu_x,
                "top_menu_y": self.top_menu_y,
                "max_menu_item": self.max_menu_item,
                "menu_state": self.menu_state,
                "menu_watched_keys": 0x03,
                "menu_exit_method": 0,
                "joy_ignore": self.joy_ignore,
                "status_flags5": 0,
                "status_flags7": self.status_flags7,
            },
            "status": {
                "map_id": 15,
                "map_name": "Bills House",
                "game_started": True,
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": self.battle,
                "party": [
                    {
                        "slot": 1,
                        "nickname": "Chonk",
                        "species": "Wartortle",
                        "level": 20,
                        "hp": 58,
                        "max_hp": 58,
                        "moves": [{"slot": 1, "name": "Water Gun", "pp": 25, "max_pp": 25}],
                    }
                ],
                "badges": ["Boulder"],
                "money": 3200,
                "exits": [],
                "connections": {},
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.elapsed = 0
        if self.advance_frames:
            self.frame += 8
        if self.on_press is not None:
            self.on_press(self, button)

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                self.elapsed += frames
                if self.advance_frames:
                    self.frame += frames
                if self.on_wait is not None:
                    self.on_wait(self, frames)


def _run_press(agent: GymAgent, game: _TimedPressGame, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_press(buttons)


def test_fix1_eval_multi_press_settles_slow_dialogue_boxes_per_button_and_stream_untouched() -> None:
    box_stage = {"idx": 0}
    box_steps = [
        [
            "Chonk",
            "Chonk rec",
            "Chonk received",
            "Chonk received / the",
            "Chonk received / the BOUL",
            "Chonk received / the BOULDER",
            "Chonk received / the BOULDERBADGE!",
            "Chonk received / the BOULDERBADGE! ▼",
        ],
        [
            "All",
            "All POKé",
            "All POKéMON",
            "All POKéMON will",
            "All POKéMON will / obey",
            "All POKéMON will / obey you!",
            "All POKéMON will / obey you! ▼",
        ],
        [
            "Take",
            "Take this",
            "Take this TM",
            "Take this TM34",
            "Take this TM34 / with",
            "Take this TM34 / with you!",
            "Take this TM34 / with you! ▼",
        ],
    ]

    def on_press(game: _TimedPressGame, button: str) -> None:
        if button == "A" and game.screen_text and "▼" in game.screen_text:
            if box_stage["idx"] < len(box_steps):
                game.screen_text = box_steps[box_stage["idx"]][0]
                box_stage["idx"] += 1

    def on_wait(game: _TimedPressGame, _frames: int) -> None:
        cur = box_stage["idx"] - 1
        if cur < 0:
            return
        steps = box_steps[cur]
        if game.elapsed >= PRESS_SETTLE_FRAMES:
            step_idx = min(
                (game.elapsed - PRESS_SETTLE_FRAMES) // INTERACT_SETTLE_STEP_FRAMES + 1,
                len(steps) - 1,
            )
            game.screen_text = steps[step_idx]

    eval_game = _TimedPressGame(
        on_press=on_press,
        on_wait=on_wait,
        screen_text="BROCK: I took you / for granted. ▼",
    )
    eval_res = _run_press(_make_agent(HarnessConfig.eval_preset()), eval_game, ["A", "A", "A"])
    assert eval_game.presses == ["A", "A", "A"]
    assert eval_res["pressed"] == ["A", "A", "A"]
    assert "stopped_reason" not in eval_res
    assert box_stage["idx"] == 3
    assert eval_game.screen_text == "Take this TM34 / with you! ▼"
    assert eval_game.waits.count(INTERACT_SETTLE_STEP_FRAMES) >= 16

    box_stage["idx"] = 0
    stream_game = _TimedPressGame(
        on_press=on_press,
        on_wait=on_wait,
        screen_text="BROCK: I took you / for granted. ▼",
    )
    stream_res = _run_press(_make_agent(HarnessConfig.stream_preset()), stream_game, ["A", "A", "A"])
    assert stream_game.presses == ["A", "A", "A"]
    assert stream_res["pressed"] == ["A", "A", "A"]
    assert box_stage["idx"] == 1
    assert stream_game.waits == [PRESS_SETTLE_FRAMES] * 3


def test_fix1_eval_multi_press_early_stops_on_menu_opened_dialogue_closed_battle_started_and_ended() -> None:
    def open_yes_no_on_first_a(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            if game.menu is not None:
                game.screen_text = "ACCIDENTALLY CONFIRMED!"
                return
            game.screen_text = "Would you like to"

    def settle_yes_no(game: _TimedPressGame, _frames: int) -> None:
        if game.elapsed >= 50:
            game.control = "MENU"
            game.screen_text = "Would you like to / heal your POKéMON? / ▶HEAL / CANCEL"
            game.menu = {"kind": "yes_no", "cursor": 0, "selected": "HEAL", "items": ["HEAL", "CANCEL"]}
            game.text_state = TEXT_BOX_TWO_OPTION
            game.max_menu_item = 1

    menu_game = _TimedPressGame(
        on_press=open_yes_no_on_first_a,
        on_wait=settle_yes_no,
        screen_text="Welcome to our / POKéMON CENTER! ▼",
    )
    menu_res = _run_press(_make_agent(HarnessConfig.eval_preset()), menu_game, ["A", "A", "A"])
    assert menu_game.presses == ["A"]
    assert menu_res["pressed"] == ["A"]
    assert menu_res["stopped_reason"] == "menu_opened"
    assert "ACCIDENTALLY" not in (menu_game.screen_text or "")

    def open_battle_menu_on_first_a(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            game.screen_text = "Go! Chonk!"

    def settle_battle_menu(game: _TimedPressGame, _frames: int) -> None:
        if game.elapsed >= 50:
            game.screen_text = "▶FIGHT PKMN / ITEM RUN"
            game.menu = {
                "kind": "battle_action",
                "cursor": 0,
                "selected": "FIGHT",
                "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
            }
            game.text_state = 0
            game.top_menu_y = BATTLE_ACTION_MENU_Y
            game.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            game.max_menu_item = 1

    battle_menu_game = _TimedPressGame(
        on_press=open_battle_menu_on_first_a,
        on_wait=settle_battle_menu,
        control="BATTLE",
        in_battle=2,
        battle={
            "kind": "trainer",
            "enemy_species": "Pidgey",
            "enemy_hp": 30,
            "my": {"species": "Wartortle", "hp": 58, "max_hp": 58},
        },
        screen_text="LASS sent out / PIDGEY! ▼",
    )
    bm_res = _run_press(_make_agent(HarnessConfig.eval_preset()), battle_menu_game, ["A", "A", "A"])
    assert battle_menu_game.presses == ["A"]
    assert bm_res["stopped_reason"] == "menu_opened"

    def close_dialogue_on_first_a(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            if game.control == "DIALOGUE":
                game.control = "OVERWORLD"
                game.font_loaded = 0
                game.window_y = 0x90
                game.screen_text = None
            else:
                game.control = "DIALOGUE"
                game.screen_text = "LEAKED!"

    close_game = _TimedPressGame(
        on_press=close_dialogue_on_first_a,
        screen_text="See you again! ▼",
    )
    close_res = _run_press(_make_agent(HarnessConfig.eval_preset()), close_game, ["A", "A", "A"])
    assert close_game.presses == ["A"]
    assert close_res["stopped_reason"] == "dialogue_closed"
    assert close_game.screen_text is None

    def start_trainer_battle(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            game.control = "DIALOGUE"
            game.screen_text = ""
            game.status_flags7 = BIT_TRAINER_BATTLE

    def settle_trainer_battle(game: _TimedPressGame, _frames: int) -> None:
        if game.elapsed >= 90:
            game.control = "BATTLE"
            game.in_battle = 2
            game.battle = {"kind": "trainer", "enemy_species": "Ekans", "enemy_hp": 38}
            game.screen_text = "ROCKET wants / to fight! ▼"

    start_battle_game = _TimedPressGame(
        on_press=start_trainer_battle,
        on_wait=settle_trainer_battle,
        screen_text="Join TEAM ROCKET! ▼",
    )
    sb_res = _run_press(_make_agent(HarnessConfig.eval_preset()), start_battle_game, ["A", "A", "A"])
    assert start_battle_game.presses == ["A"]
    assert sb_res["stopped_reason"] == "battle_started"
    assert sb_res["in_battle"] is True
    assert start_battle_game.screen_text == "ROCKET wants / to fight! ▼"

    def end_battle_on_first_a(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            if game.in_battle:
                game.screen_text = "Chonk got ₽240 / for winning!"
            else:
                game.control = "DIALOGUE"
                game.screen_text = "OVERWORLD LEAK!"

    def settle_battle_end(game: _TimedPressGame, _frames: int) -> None:
        if game.elapsed >= 50:
            game.control = "OVERWORLD"
            game.in_battle = 0
            game.battle = None
            game.font_loaded = 0
            game.window_y = 0x90
            game.screen_text = None

    end_battle_game = _TimedPressGame(
        on_press=end_battle_on_first_a,
        on_wait=settle_battle_end,
        control="BATTLE",
        in_battle=2,
        battle={
            "kind": "trainer",
            "enemy_species": "Ekans",
            "enemy_hp": 0,
            "my": {"species": "Wartortle", "hp": 58, "max_hp": 58},
        },
        screen_text="ROCKET was / defeated! ▼",
    )
    eb_res = _run_press(_make_agent(HarnessConfig.eval_preset()), end_battle_game, ["A", "A", "A"])
    assert end_battle_game.presses == ["A"]
    assert eb_res["stopped_reason"] == "battle_ended"
    assert eb_res["in_battle"] is False
    assert end_battle_game.control == "OVERWORLD"
    assert end_battle_game.screen_text is None


def _blank_tilemap() -> list[int]:
    return [0x7F] * TILEMAP_SIZE


def _encode_gen1_text(text: str) -> list[int]:
    out: list[int] = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(0x80 + ord(ch) - ord("A"))
        elif "a" <= ch <= "z":
            out.append(0xA0 + ord(ch) - ord("a"))
        elif ch == " ":
            out.append(0x7F)
        elif ch == "?":
            out.append(0xE6)
        elif ch == "!":
            out.append(0xE7)
        elif ch == "▶":
            out.append(TILE_CURSOR)
        else:
            out.append(0x7F)
    return out


def _draw_gen1_box(tiles: list[int], top: int, left: int, bottom: int, right: int) -> None:
    tiles[top * TILEMAP_WIDTH + left] = TILE_BORDER_TL
    tiles[top * TILEMAP_WIDTH + right] = TILE_BORDER_TR
    tiles[bottom * TILEMAP_WIDTH + left] = TILE_BORDER_BL
    tiles[bottom * TILEMAP_WIDTH + right] = TILE_BORDER_BR
    for col in range(left + 1, right):
        tiles[top * TILEMAP_WIDTH + col] = TILE_BORDER_H
        tiles[bottom * TILEMAP_WIDTH + col] = TILE_BORDER_H
    for row in range(top + 1, bottom):
        tiles[row * TILEMAP_WIDTH + left] = TILE_BORDER_V
        tiles[row * TILEMAP_WIDTH + right] = TILE_BORDER_V


def _put_gen1_tiles(tiles: list[int], row: int, col: int, values: list[int]) -> None:
    for idx, val in enumerate(values):
        tiles[row * TILEMAP_WIDTH + col + idx] = val


def test_fix2_empty_screen_dialogue_drains_despite_stale_two_option_wram_and_respects_stop() -> None:
    blank_tiles = _blank_tilemap()
    stale_yes_no_pk = {
        "font_loaded": 1,
        "window_y": 0x60,
        "in_battle": 0,
        "text_state": TEXT_BOX_TWO_OPTION,
        "max_menu_item": 1,
        "menu_state": 0,
        "menu_watched_keys": 0x03,
        "menu_exit_method": 0,
        "top_menu_x": 1,
        "top_menu_y": 0x07,
    }
    assert decode_menu_state(blank_tiles, stale_yes_no_pk) is None
    assert classify_control(stale_yes_no_pk, {}, blank_tiles) == "DIALOGUE"

    overworld_stale_pk = dict(stale_yes_no_pk, font_loaded=0, window_y=0x90)
    assert decode_menu_state(blank_tiles, overworld_stale_pk) is None
    assert classify_control(overworld_stale_pk, {}, blank_tiles) == "OVERWORLD"

    yn_tiles = _blank_tilemap()
    _draw_gen1_box(yn_tiles, 12, 0, 17, 19)
    _put_gen1_tiles(yn_tiles, 14, 1, _encode_gen1_text("Heal?"))
    _draw_gen1_box(yn_tiles, 6, 13, 11, 19)
    _put_gen1_tiles(yn_tiles, 8, 14, _encode_gen1_text("▶YES"))
    _put_gen1_tiles(yn_tiles, 10, 15, _encode_gen1_text("NO"))
    live_yn_pk = dict(stale_yes_no_pk, top_menu_x=14, top_menu_y=8)
    live_yn_menu = decode_menu_state(yn_tiles, live_yn_pk)
    assert live_yn_menu == {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}
    assert classify_control(live_yn_pk, {}, yn_tiles) == "MENU"
    assert "YES" in decode_tilemap(yn_tiles, live_yn_pk)

    def _apply_live_perception(game: _TimedPressGame, tiles: list[int]) -> None:
        snap = game.state()
        pk = dict(snap["pokemon"])
        st = dict(snap["status"])
        st.pop("control", None)
        game.menu = decode_menu_state(tiles, pk)
        game.control = classify_control(pk, st, tiles) or "OVERWORLD"
        game.screen_text = decode_tilemap(tiles, pk)

    def on_press(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            game.text_state = TEXT_BOX_TWO_OPTION
            game.max_menu_item = 1
            game.top_menu_x = 1
            game.top_menu_y = 0x07
            _apply_live_perception(game, blank_tiles)

    def on_wait(game: _TimedPressGame, _frames: int) -> None:
        if game.elapsed >= 130:
            game.control = "BATTLE"
            game.in_battle = 2
            game.text_state = TEXT_BOX_MESSAGE
            game.battle = {"kind": "trainer", "enemy_species": "Oddish", "enemy_hp": 36}
            game.screen_text = "LASS wants / to fight! ▼"

    game = _TimedPressGame(
        on_press=on_press,
        on_wait=on_wait,
        screen_text="Our eyes met! ▼",
    )
    res = _run_press(_make_agent(HarnessConfig.eval_preset()), game, ["A", "A"])
    assert game.presses == ["A"]
    assert res["in_battle"] is True
    assert res["stopped_reason"] == "battle_started"
    assert game.screen_text == "LASS wants / to fight! ▼"
    assert EMPTY_TRANSITION_STEP_FRAMES in game.waits

    def on_press_live_yn(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            game.text_state = TEXT_BOX_TWO_OPTION
            game.max_menu_item = 1
            game.top_menu_x = 14
            game.top_menu_y = 8
            _apply_live_perception(game, yn_tiles)

    live_yn_game = _TimedPressGame(
        on_press=on_press_live_yn,
        screen_text="Welcome! ▼",
    )
    yn_res = _run_press(_make_agent(HarnessConfig.eval_preset()), live_yn_game, ["A", "A"])
    assert live_yn_game.presses == ["A"]
    assert yn_res["stopped_reason"] == "menu_opened"
    assert live_yn_game.control == "MENU"
    assert live_yn_game.menu == {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}

    def on_press_uncorroborated_menu(game: _TimedPressGame, button: str) -> None:
        if button == "A":
            game.control = "MENU"
            game.screen_text = ""
            game.menu = None
            game.text_state = TEXT_BOX_TWO_OPTION
            game.max_menu_item = 1
            game.top_menu_x = 1
            game.top_menu_y = 0x07

    uncorroborated_game = _TimedPressGame(
        on_press=on_press_uncorroborated_menu,
        on_wait=on_wait,
        screen_text="Our eyes met! ▼",
    )
    uncorr_res = _run_press(_make_agent(HarnessConfig.eval_preset()), uncorroborated_game, ["A", "A"])
    assert uncorroborated_game.presses == ["A"]
    assert uncorr_res["in_battle"] is True
    assert uncorr_res["stopped_reason"] == "battle_started"
    assert uncorroborated_game.screen_text == "LASS wants / to fight! ▼"

    stop_polls = {"n": 0}
    stop_game = _TimedPressGame(
        on_press=on_press,
        on_wait=lambda _g, _f: stop_polls.__setitem__("n", stop_polls["n"] + 1),
        screen_text="Our eyes met! ▼",
    )
    agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(agent, "state", side_effect=stop_game.state),
        patch.object(agent, "press", side_effect=stop_game.press),
        patch.object(agent, "sequence", side_effect=stop_game.sequence),
        patch.object(agent, "should_stop", side_effect=lambda: stop_polls["n"] >= 3),
    ):
        agent._tool_press(["A"])
    assert stop_game.presses == ["A"]
    assert stop_polls["n"] == 3


class _KoBattleSim:
    def __init__(
        self,
        *,
        end_to_overworld: bool = False,
        advance_frames: bool = True,
    ) -> None:
        self.end_to_overworld = end_to_overworld
        self.advance_frames = advance_frames
        self.phase = "move_select"
        self.in_battle = 2
        self.control = "BATTLE"
        self.pp = 15
        self.enemy_hp = 30
        self.text_state = 0
        self.top_menu_x = BATTLE_MOVE_MENU_X
        self.top_menu_y = BATTLE_MOVE_MENU_Y
        self.max_menu_item = 2
        self.menu_state = 1
        self.font_loaded = 1
        self.window_y = 0x60
        self.screen_text: str | None = ""
        self.menu: dict[str, Any] | None = None
        self.frame = 500
        self.resolve_polls = 0
        self.ko_wait_frames = 0
        self.presses: list[str] = []
        self.presses_after_in_battle_zero: list[str] = []
        self.presses_during_ko_drain: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        battle: dict[str, Any] | None = None
        if self.in_battle:
            battle = {
                "kind": "trainer",
                "enemy_species": "Oddish",
                "enemy_level": 14,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": 36,
                "my": {
                    "species": "Blastoise",
                    "level": 45,
                    "hp": 140,
                    "max_hp": 140,
                    "moves": [
                        {"slot": 1, "name": "Skull Bash", "pp": self.pp, "max_pp": 15},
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
                "player_selected_move": 130,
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
                        "nickname": "BLASTOISE",
                        "species": "Blastoise",
                        "level": 45,
                        "hp": 140,
                        "max_hp": 140,
                    }
                ],
                "money": 4000,
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.in_battle == 0:
            self.presses_after_in_battle_zero.append(button)
        if self.phase == "ko_drain" and "▼" not in (self.screen_text or ""):
            self.presses_during_ko_drain.append(button)
        if self.advance_frames:
            self.frame += 8
        if self.phase == "move_select" and button == "A":
            self.phase = "resolving"
            self.pp -= 1
            self.enemy_hp = 0
            self.text_state = TEXT_BOX_MESSAGE
            self.top_menu_y = 0
            self.top_menu_x = 0
            self.max_menu_item = 0
            self.menu_state = 0
            self.screen_text = "BLASTOISE / used SKULL BASH!"
        elif self.phase == "resolving" and button == "A":
            self.resolve_polls += 1
            if self.end_to_overworld and self.resolve_polls >= 2:
                self.in_battle = 0
                self.control = "DIALOGUE"
                self.screen_text = ""
                self.phase = "fade_out"
            elif not self.end_to_overworld and self.resolve_polls >= MAX_BATTLE_RESOLVE_POLLS:
                self.phase = "ko_drain"
                self.screen_text = "BLASTOISE / used SKULL BASH!"

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                if self.advance_frames:
                    self.frame += frames
                if self.phase == "ko_drain" and frames == BATTLE_TEXT_SETTLE_STEP_FRAMES:
                    self.ko_wait_frames += frames
                    if 60 <= self.ko_wait_frames < 90:
                        self.screen_text = "Enemy ODDISH / fainted!"
                    elif 90 <= self.ko_wait_frames < 110:
                        self.screen_text = ""
                    elif self.ko_wait_frames >= 110:
                        self.screen_text = "LASS sent out / PIDGEY! ▼"
                elif self.phase == "fade_out":
                    self.ko_wait_frames += frames
                    if self.ko_wait_frames >= 30:
                        self.control = "OVERWORLD"
                        self.font_loaded = 0
                        self.window_y = 0x90
                        self.screen_text = None


def test_fix2_battle_move_ko_drains_wait_only_and_zero_a_presses_when_in_battle_zero() -> None:
    ko_sim = _KoBattleSim(end_to_overworld=False)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=ko_sim.state),
        patch.object(eval_agent, "press", side_effect=ko_sim.press),
        patch.object(eval_agent, "sequence", side_effect=ko_sim.sequence),
    ):
        res = eval_agent._tool_battle_move(1)
    assert res["battle_over"] is False
    assert ko_sim.screen_text == "LASS sent out / PIDGEY! ▼"
    assert ko_sim.presses_during_ko_drain == []
    assert ko_sim.ko_wait_frames == 110

    ow_sim = _KoBattleSim(end_to_overworld=True)
    with (
        patch.object(eval_agent, "state", side_effect=ow_sim.state),
        patch.object(eval_agent, "press", side_effect=ow_sim.press),
        patch.object(eval_agent, "sequence", side_effect=ow_sim.sequence),
    ):
        ow_res = eval_agent._tool_battle_move(1)
    assert ow_res["battle_over"] is True
    assert ow_res["outcome"] == "won"
    assert ow_sim.control == "OVERWORLD"
    assert ow_sim.presses_after_in_battle_zero == []

    stream_sim = _KoBattleSim(end_to_overworld=False)
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with (
        patch.object(stream_agent, "state", side_effect=stream_sim.state),
        patch.object(stream_agent, "press", side_effect=stream_sim.press),
        patch.object(stream_agent, "sequence", side_effect=stream_sim.sequence),
    ):
        stream_agent._tool_battle_move(1)
    assert stream_sim.screen_text == "BLASTOISE / used SKULL BASH!"
    assert all(w == BATTLE_MENU_SETTLE_FRAMES for w in stream_sim.waits)


def test_fix3_script_holds_movement_and_travel_to_on_idle_warp_tile_and_already_on_destination() -> None:
    assert (
        script_holds_movement(
            {
                "joy_ignore": 0,
                "map_script": 3,
                "cur_map_script": 3,
                "status_flags5": BIT_DISABLE_JOYPAD,
                "status_flags7": 0,
            }
        )
        is False
    )
    assert script_holds_movement({"joy_ignore": 0xFF, "status_flags5": 0, "status_flags7": 0}) is True
    assert (
        script_holds_movement({"joy_ignore": 0, "status_flags5": BIT_SCRIPTED_MOVEMENT_STATE, "status_flags7": 0})
        is True
    )
    assert (
        script_holds_movement({"joy_ignore": 0, "status_flags5": BIT_SCRIPTED_NPC_MOVEMENT, "status_flags7": 0})
        is True
    )
    assert (
        script_holds_movement({"joy_ignore": 0, "status_flags5": 0, "status_flags7": BIT_TRAINER_BATTLE})
        is True
    )

    class _WarpTileTravelSim:
        def __init__(self, *, status_flags5: int, status_flags7: int = 0) -> None:
            self.map_id = 58
            self.map_name = "Pewter Pokecenter"
            self.x = 3
            self.y = 7
            self.status_flags5 = status_flags5
            self.status_flags7 = status_flags7
            self.presses: list[str] = []

        def state(self) -> dict[str, Any]:
            return {
                "pokemon": {
                    "x": self.x,
                    "y": self.y,
                    "facing": 0x00,
                    "joy_ignore": 0,
                    "map_script": 2,
                    "status_flags5": self.status_flags5,
                    "status_flags7": self.status_flags7,
                    "font_loaded": 0,
                    "window_y": 0x90,
                    "in_battle": 0,
                    "walk_counter": 0,
                },
                "status": {
                    "map_id": self.map_id,
                    "map_name": self.map_name,
                    "control": "OVERWORLD",
                    "exits": [{"x": 3, "y": 7, "to": "Pewter City"}] if self.map_id == 58 else [],
                    "connections": {},
                    "collision": {"width": 10, "height": 8, "impassable": [], "hops": [], "pair_edges": []},
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            if self.map_id == 58 and button == "DOWN":
                self.map_id = 2
                self.map_name = "Pewter City"
                self.x, self.y = 13, 26

        def sequence(self, _steps: list[dict[str, Any]]) -> None:
            pass

    world = WorldMemory()
    world.record_warp(58, 3, 7, 2, 13, 26, "Pewter City")
    world.record_warp(2, 13, 26, 58, 3, 7, "Pewter Pokecenter")

    sim_idle = _WarpTileTravelSim(status_flags5=BIT_DISABLE_JOYPAD)
    nav_idle = NavigationController(
        world,
        NavigationEnv(
            state=sim_idle.state,
            status=lambda: sim_idle.state()["status"],
            press=sim_idle.press,
            sequence=sim_idle.sequence,
            should_stop=lambda: False,
            position=lambda _st: (sim_idle.x, sim_idle.y),
            rom_oracle_nav=lambda: False,
        ),
    )
    res_travel = nav_idle.tool_travel_to("Pewter City")
    assert res_travel["ok"] is True
    assert res_travel["arrived"] is True
    assert res_travel["current_map"] == "Pewter City"

    sim_here = _WarpTileTravelSim(status_flags5=BIT_SCRIPTED_MOVEMENT_STATE)
    nav_here = NavigationController(
        world,
        NavigationEnv(
            state=sim_here.state,
            status=lambda: sim_here.state()["status"],
            press=sim_here.press,
            sequence=sim_here.sequence,
            should_stop=lambda: False,
            position=lambda _st: (sim_here.x, sim_here.y),
            rom_oracle_nav=lambda: False,
        ),
    )
    res_here = nav_here.tool_travel_to("Pewter Pokecenter")
    assert res_here["ok"] is True
    assert res_here["arrived"] is True
    assert res_here["hops_completed"] == 0
    assert sim_here.presses == []


def test_fix4_battle_use_item_settles_post_catch_nickname_prompt_and_overworld_exit() -> None:
    class _CatchNicknameSim:
        def __init__(self, *, exit_to_overworld: bool = False) -> None:
            self.exit_to_overworld = exit_to_overworld
            self.stage = "action"
            self.in_battle = 1
            self.control = "BATTLE"
            self.screen_text: str | None = ""
            self.menu: dict[str, Any] | None = None
            self.text_state = 0
            self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            self.top_menu_y = BATTLE_ACTION_MENU_Y
            self.max_menu_item = 1
            self.menu_state = 0
            self.font_loaded = 1
            self.window_y = 0x60
            self.balls = 5
            self.frame = 200
            self.settle_wait = 0
            self.presses: list[str] = []
            self.presses_after_in_battle_zero: list[str] = []

        def state(self) -> dict[str, Any]:
            battle = (
                {
                    "kind": "wild",
                    "enemy_species": "Bellsprout",
                    "enemy_level": 16,
                    "enemy_hp": 12,
                    "enemy_max_hp": 44,
                    "my": {
                        "species": "Wartortle",
                        "level": 24,
                        "hp": 68,
                        "max_hp": 68,
                        "moves": [{"slot": 1, "name": "Bite", "pp": 25, "max_pp": 25}],
                    },
                }
                if self.in_battle
                else None
            )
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
                },
                "status": {
                    "map_id": 15,
                    "map_name": "Route 24",
                    "control": self.control,
                    "screen_text": self.screen_text,
                    "menu": self.menu,
                    "battle": battle,
                    "bag": [{"id": 0x04, "name": "Poke Ball", "quantity": self.balls}],
                    "party": [
                        {
                            "slot": 1,
                            "nickname": "Chonk",
                            "species": "Wartortle",
                            "level": 24,
                            "hp": 68,
                            "max_hp": 68,
                        }
                    ],
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            if self.in_battle == 0:
                self.presses_after_in_battle_zero.append(button)
            self.frame += 8
            if self.stage == "action":
                if button == "DOWN":
                    self.menu_state = 1
                elif button == "A" and self.menu_state == 1:
                    self.stage = "item_list"
                    self.top_menu_x = BATTLE_ITEM_MENU_X
                    self.top_menu_y = BATTLE_ITEM_MENU_Y
                    self.menu_state = 0
                    self.menu = {
                        "kind": "bag",
                        "cursor": 0,
                        "scroll_offset": 0,
                        "selected": "POKE BALL ×5",
                        "items": ["POKE BALL ×5", "CANCEL"],
                    }
            elif self.stage == "item_list" and button == "A":
                self.balls -= 1
                self.stage = "caught_text"
                self.menu = None
                self.text_state = TEXT_BOX_MESSAGE
                self.top_menu_x = 0
                self.top_menu_y = 0
                self.screen_text = "Gotcha! BELLSPROUT / was caught! ▼"
            elif self.stage == "caught_text" and button == "A":
                if self.exit_to_overworld:
                    self.stage = "overworld_fade"
                    self.in_battle = 0
                    self.control = "DIALOGUE"
                    self.screen_text = ""
                else:
                    self.stage = "nickname_printing"
                    self.screen_text = "Do you want to / give a"
            elif self.stage == "nickname_printing" and button == "A":
                self.screen_text = "NAMING KEYBOARD OPENED!"

        def sequence(self, steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if step.get("type") == "wait":
                    frames = int(step["frames"])
                    self.frame += frames
                    if self.stage == "nickname_printing" and frames == BATTLE_TEXT_SETTLE_STEP_FRAMES:
                        self.settle_wait += frames
                        if self.settle_wait == 10:
                            self.screen_text = "Do you want to / give a nickname"
                        elif self.settle_wait == 20:
                            self.screen_text = "Do you want to / give a nickname to BELLSPROUT?"
                        elif self.settle_wait >= 30:
                            self.text_state = TEXT_BOX_TWO_OPTION
                            self.max_menu_item = 1
                            self.menu_state = 0
                            self.top_menu_y = 0x07
                            self.menu = {
                                "kind": "yes_no",
                                "cursor": 0,
                                "selected": "YES",
                                "items": ["YES", "NO"],
                            }
                    elif self.stage == "overworld_fade":
                        self.settle_wait += frames
                        if self.settle_wait >= 30:
                            self.control = "OVERWORLD"
                            self.font_loaded = 0
                            self.window_y = 0x90
                            self.screen_text = None

    nick_sim = _CatchNicknameSim(exit_to_overworld=False)
    nick_ctrl = BattleController(
        BattleEnv(
            state=nick_sim.state,
            status=lambda: nick_sim.state()["status"],
            press=nick_sim.press,
            sequence=nick_sim.sequence,
            should_stop=lambda: False,
            eval_mode=lambda: True,
        )
    )
    nick_res = nick_ctrl.battle_use_item("Poke Ball")
    assert nick_res["ok"] is True
    assert nick_res["caught"] is True
    assert nick_res["phase"] == "yes_no"
    assert nick_res["screen_text"] == "Do you want to / give a nickname to BELLSPROUT?"
    assert nick_sim.menu == {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}

    ow_sim = _CatchNicknameSim(exit_to_overworld=True)
    ow_ctrl = BattleController(
        BattleEnv(
            state=ow_sim.state,
            status=lambda: ow_sim.state()["status"],
            press=ow_sim.press,
            sequence=ow_sim.sequence,
            should_stop=lambda: False,
            eval_mode=lambda: True,
        )
    )
    ow_res = ow_ctrl.battle_use_item("Poke Ball")
    assert ow_res["ok"] is True
    assert ow_res["caught"] is True
    assert ow_res["battle_ended"] is True
    assert ow_sim.control == "OVERWORLD"
    assert ow_sim.presses_after_in_battle_zero == []


def test_fix4_shop_buy_settles_mid_print_confirmation_text_and_never_leaks_overworld_a() -> None:
    class _MidPrintMartSim:
        def __init__(self) -> None:
            self.mode = "mart_buy"
            self.money = 3000
            self.balls = 0
            self.qty = 1
            self.screen_text: str | None = None
            self.frame = 300
            self.print_wait = 0
            self.presses: list[str] = []
            self.waits: list[int] = []

        def state(self) -> dict[str, Any]:
            menu: dict[str, Any] | None = None
            control = "MENU"
            if self.mode == "mart_buy":
                menu = {
                    "kind": "mart",
                    "cursor": 0,
                    "scroll_offset": 0,
                    "selected": "POKE BALL ¥200",
                    "items": ["POKE BALL ¥200", "POTION ¥300", "CANCEL"],
                }
            elif self.mode == "quantity":
                menu = {
                    "kind": "quantity",
                    "cursor": 0,
                    "selected": f"×{self.qty} ¥{self.qty * 200}",
                    "items": [f"×{self.qty} ¥{self.qty * 200}"],
                    "quantity": self.qty,
                    "price": self.qty * 200,
                }
            elif self.mode == "yes_no":
                menu = {
                    "kind": "yes_no",
                    "cursor": 0,
                    "selected": "YES",
                    "items": ["YES", "NO"],
                }
            elif self.mode == "printing_confirm":
                menu = {
                    "kind": "mart",
                    "cursor": 0,
                    "scroll_offset": 0,
                    "selected": "POKE BALL ¥200",
                    "items": ["POKE BALL ¥200", "POTION ¥300", "CANCEL"],
                }
            elif self.mode == "overworld":
                control = "OVERWORLD"
                menu = None
            return {
                "frame": self.frame,
                "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
                "pokemon": {"in_battle": 0, "menu_state": 0, "list_scroll_offset": 0},
                "status": {
                    "map_id": 42,
                    "map_name": "Cerulean Mart",
                    "control": control,
                    "screen_text": self.screen_text,
                    "menu": menu,
                    "money": self.money,
                    "bag": [{"id": 0x04, "name": "Poke Ball", "quantity": self.balls}] if self.balls else [],
                },
            }

        def press(self, button: str) -> None:
            self.presses.append(button)
            self.frame += 8
            if self.mode == "mart_buy" and button == "A":
                self.mode = "quantity"
                self.qty = 1
            elif self.mode == "quantity":
                if button == "UP":
                    self.qty += 1
                elif button == "DOWN":
                    self.qty = max(1, self.qty - 1)
                elif button == "A":
                    self.mode = "yes_no"
                    self.screen_text = f"POKE BALL? / That will be / ¥{self.qty * 200}. OK?"
            elif self.mode == "yes_no" and button == "A":
                self.money -= self.qty * 200
                self.balls += self.qty
                self.mode = "printing_confirm"
                self.screen_text = f"×{self.qty} ¥{self.qty * 200} / He"

        def sequence(self, steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if step.get("type") == "wait":
                    frames = int(step["frames"])
                    self.waits.append(frames)
                    self.frame += frames
                    if self.mode == "printing_confirm" and frames == SHOP_TEXT_SETTLE_STEP_FRAMES:
                        self.print_wait += frames
                        if self.print_wait == 10:
                            self.screen_text = f"×{self.qty} ¥{self.qty * 200} / Here you are!"
                        elif self.print_wait >= 20:
                            self.screen_text = "Here you are! / Thank you! ▼"

    sim = _MidPrintMartSim()
    ctrl = MenuActionController(
        MenuActionEnv(
            state=sim.state,
            status=lambda: sim.state()["status"],
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
        )
    )
    res = ctrl.tool_shop("buy", item_name="Poke Ball", quantity=10)
    assert res["ok"] is True
    assert res["money_before"] == 3000
    assert res["money_after"] == 1000
    assert res["bag_qty_after"] == 10
    assert res["screen_text"] == "Here you are! / Thank you! ▼"
    assert "He" != (res["screen_text"] or "")[-2:]
    assert SHOP_TEXT_SETTLE_STEP_FRAMES in sim.waits
    assert MENU_SETTLE_FRAMES in sim.waits


def test_fix4_observer_skips_ghost_party_entries_and_keeps_real_fainted_pokemon() -> None:
    def _build_obs(party: list[dict[str, Any]]) -> str:
        state = {
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {"x": 5, "y": 5, "facing": 0x00, "font_loaded": 0, "window_y": 0x90, "in_battle": 0},
            "status": {
                "map_id": 15,
                "map_name": "Route 24",
                "control": "OVERWORLD",
                "party": party,
                "money": 1500,
                "badges": ["Boulder"],
                "bag": [],
                "exits": [],
                "connections": {},
            },
        }
        builder = ObservationBuilder(
            ObserverEnv(
                state=lambda: state,
                guidance_mode=lambda: "none",
            )
        )
        return builder.observation_text(state["status"])

    obs_with_ghost = _build_obs(
        [
            {
                "slot": 1,
                "species": "Wartortle",
                "nickname": "Chonk",
                "level": 24,
                "hp": 0,
                "max_hp": 68,
                "moves": [{"slot": 1, "name": "Water Gun", "pp": 25, "max_pp": 25}],
            },
            {
                "slot": 2,
                "species": "#0",
                "nickname": "#0",
                "level": 0,
                "hp": 0,
                "max_hp": 0,
                "moves": [],
            },
            {
                "slot": 3,
                "species": 0,
                "nickname": "",
                "level": 0,
                "hp": 0,
                "max_hp": 0,
                "moves": [],
            },
            {
                "slot": 4,
                "nickname": "#0",
                "level": 0,
                "hp": 0,
                "max_hp": 0,
                "moves": [],
            },
        ]
    )
    assert "PARTY 1: Chonk Lv24 0/68HP" in obs_with_ghost
    assert "#0 Lv0 0/0HP" not in obs_with_ghost
    assert "PARTY 2:" not in obs_with_ghost
    assert "PARTY 3:" not in obs_with_ghost
    assert "PARTY 4:" not in obs_with_ghost

    obs_only_ghost = _build_obs(
        [
            {
                "slot": 1,
                "species": "#0",
                "nickname": "#0",
                "level": 0,
                "hp": 0,
                "max_hp": 0,
                "moves": [],
            }
        ]
    )
    assert "PARTY: none yet" in obs_only_ghost
    assert "#0 Lv0 0/0HP" not in obs_only_ghost
