from __future__ import annotations

from typing import Any
from unittest.mock import patch

from env.collision_gen1 import (
    GYM_TILESET,
    MAP_BORDER,
    OVERWORLD_TILESET,
    read_collision_gen1,
)
from env.symbols import SymbolMap
from harness.actions import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    EMPTY_TRANSITION_STEP_FRAMES,
    INTERACT_SETTLE_STEP_FRAMES,
    MAX_VISIBLE_CUT_TREES,
    PRESS_SETTLE_FRAMES,
    TEXT_BOX_MESSAGE,
    RawActionController,
    RawActionEnv,
    visible_cut_trees,
)
from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.perception import (
    build_perception_log_fields,
    build_perception_snapshot,
    format_visible_objects,
    resolve_in_front,
)


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def _collision_symbols() -> SymbolMap:
    return SymbolMap(
        labels={
            "wCurMapWidth": 0xD369,
            "wCurMapHeight": 0xD368,
            "wOverworldMap": 0xC6E8,
            "wOverworldMapEnd": 0xCBFC,
            "wCurMapTileset": 0xD367,
            "wTilesetBlocksPtr": 0xD52C,
            "wTilesetCollisionPtr": 0xD530,
            "wTilesetBank": 0xD52B,
        }
    )


def _vermilion_state(
    *,
    x: int = 14,
    y: int = 18,
    facing: int = 0x0C,
    cut_trees: list[list[int]] | None = None,
    objects: list[dict[str, Any]] | None = None,
    bg_objects: list[dict[str, Any]] | None = None,
    exits: list[dict[str, Any]] | None = None,
    in_front: str | None = "tile (15,18)",
) -> dict[str, Any]:
    tree_list = [[15, 18]] if cut_trees is None else cut_trees
    status: dict[str, Any] = {
        "map_id": 5,
        "map_name": "Vermilion City",
        "money": 1200,
        "badges": ["Boulder", "Cascade"],
        "party": [
            {
                "slot": 1,
                "nickname": "BELLSPROUT",
                "species": "Bellsprout",
                "level": 14,
                "hp": 38,
                "max_hp": 38,
                "moves": [{"slot": 1, "name": "Cut", "pp": 30, "max_pp": 30}],
            }
        ],
        "control": "OVERWORLD",
        "facing": {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[facing],
        "objects": list(objects or []),
        "bg_objects": list(bg_objects or []),
        "exits": list(exits or []),
        "collision": {
            "width": 40,
            "height": 36,
            "impassable": [list(t) for t in tree_list],
            "cut_trees": [list(t) for t in tree_list],
            "hops": [],
            "pair_edges": [],
        },
    }
    if in_front is not None:
        status["in_front"] = in_front
    return {
        "frame": 500,
        "pokemon": {
            "map_id": 5,
            "x": x,
            "y": y,
            "facing": facing,
            "in_battle": 0,
            "font_loaded": 0,
            "window_y": 0x90,
            "party_count": 1,
        },
        "status": status,
    }


def _decode_cut_tree_collision(tileset: int, tile_id: int, *, cut: bool = False) -> dict[str, Any]:
    wram: dict[int, int] = {
        0xD369: 1,
        0xD368: 1,
        0xD367: tileset,
        0xD52B: 0x05,
        0xD52C: 0x00,
        0xD52D: 0x40,
        0xD530: 0x00,
        0xD531: 0x41,
    }
    stride = 1 + MAP_BORDER * 2
    wram[0xC6E8 + MAP_BORDER * stride + MAP_BORDER] = 0
    rom: dict[tuple[int, int], int] = {}
    for offset in range(16):
        rom[(0x05, 0x4000 + offset)] = 0x01
    rom[(0x05, 0x4000 + 1 * 4 + 2)] = 0x01 if cut else tile_id
    rom[(0x05, 0x4100)] = 0x01
    rom[(0x05, 0x4101)] = 0xFF
    result = read_collision_gen1(
        _collision_symbols(),
        lambda addr: wram.get(addr, 0),
        lambda bank, addr: rom.get((bank, addr), 0xFF),
    )
    assert result is not None
    return result


def test_eval_perception_labels_onscreen_cuttable_tree_in_front_and_visible_objects() -> None:
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    state = _vermilion_state(x=14, y=18, facing=0x0C, cut_trees=[[15, 18]])
    with patch.object(eval_agent, "state", return_value=state):
        obs = eval_agent._observation_text(state["status"])
        log_fields = eval_agent._perception_log_fields(state["status"])
        snap = eval_agent._perception_snapshot()

    assert "FACING: RIGHT | IN FRONT: cuttable tree at (15,18)" in obs
    assert "VISIBLE OBJECTS:" in obs
    assert "- cuttable tree at (15,18), adjacent RIGHT" in obs
    assert log_fields["in_front"] == "cuttable tree at (15,18)"
    assert snap["in_front"] == "cuttable tree at (15,18)"

    gym_collision = _decode_cut_tree_collision(GYM_TILESET, 0x50, cut=False)
    gym_status = {
        "map_id": 92,
        "map_name": "Vermilion Gym",
        "in_front": "tile (1,0)",
        "collision": gym_collision,
        "objects": [],
        "bg_objects": [],
        "exits": [],
    }
    assert resolve_in_front(gym_status, 0, 0, "RIGHT", include_cut_trees=True) == "cuttable tree at (1,0)"
    assert format_visible_objects(gym_status, 0, 0, include_cut_trees=True) == [
        "- cuttable tree at (1,0), adjacent RIGHT"
    ]

    overworld_cut_before = _decode_cut_tree_collision(OVERWORLD_TILESET, 0x3D, cut=False)
    overworld_cut_after = _decode_cut_tree_collision(OVERWORLD_TILESET, 0x3D, cut=True)
    assert overworld_cut_before["cut_trees"] == [[1, 0]]
    assert overworld_cut_after["cut_trees"] == []


def test_cuttable_tree_viewport_filtering_cap_dedup_overrides_and_disappearance() -> None:
    trees = [
        [15, 18],
        [15, 18],
        [14, 15],
        [18, 22],
        [10, 14],
        [16, 18],
        [13, 18],
        [14, 20],
        [14, 21],
        [19, 18],
        [9, 18],
        [14, 23],
        [14, 13],
    ]
    state = _vermilion_state(x=14, y=18, facing=0x0C, cut_trees=trees)
    found = visible_cut_trees(state["status"], 14, 18)
    assert len(found) == MAX_VISIBLE_CUT_TREES
    assert (15, 18) in found
    assert (19, 18) not in found
    assert (9, 18) not in found
    assert (14, 23) not in found
    assert (14, 13) not in found
    assert found[0] in {(13, 18), (15, 18)}
    assert len(found) == len(set(found))

    offscreen_state = _vermilion_state(
        x=14, y=18, facing=0x0C, cut_trees=[[19, 18], [14, 23], [2, 2]]
    )
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=offscreen_state):
        obs_offscreen = eval_agent._observation_text(offscreen_state["status"])
    assert "cuttable tree" not in obs_offscreen
    assert "FACING: RIGHT | IN FRONT: tile (15,18)" in obs_offscreen

    after_cut_state = _vermilion_state(x=14, y=18, facing=0x0C, cut_trees=[])
    with patch.object(eval_agent, "state", return_value=after_cut_state):
        obs_after_cut = eval_agent._observation_text(after_cut_state["status"])
    assert "FACING: RIGHT | IN FRONT: tile (15,18)" in obs_after_cut
    assert "cuttable tree" not in obs_after_cut

    sprite_state = _vermilion_state(
        x=14,
        y=18,
        facing=0x0C,
        cut_trees=[[15, 18]],
        objects=[{"slot": 1, "x": 15, "y": 18, "sprite_name": "Sailor", "stationary": True}],
        in_front="Sailor at (15,18)",
    )
    assert resolve_in_front(sprite_state["status"], 14, 18, "RIGHT", include_cut_trees=True) == "Sailor at (15,18)"
    sprite_vis = format_visible_objects(sprite_state["status"], 14, 18, include_cut_trees=True)
    assert not any("cuttable tree at (15,18)" in line for line in sprite_vis)

    sign_state = _vermilion_state(
        x=14,
        y=18,
        facing=0x0C,
        cut_trees=[[15, 18]],
        bg_objects=[{"x": 15, "y": 18, "kind": "sign"}],
        in_front="sign at (15,18)",
    )
    assert resolve_in_front(sign_state["status"], 14, 18, "RIGHT", include_cut_trees=True) == "sign at (15,18)"
    sign_vis = format_visible_objects(sign_state["status"], 14, 18, include_cut_trees=True)
    assert not any("cuttable tree at (15,18)" in line for line in sign_vis)

    warp_state = _vermilion_state(
        x=14,
        y=18,
        facing=0x0C,
        cut_trees=[[15, 18]],
        exits=[{"x": 15, "y": 18, "dest": "Vermilion Gym"}],
        in_front="tile (15,18)",
    )
    assert resolve_in_front(warp_state["status"], 14, 18, "RIGHT", include_cut_trees=True) == "tile (15,18)"
    warp_vis = format_visible_objects(warp_state["status"], 14, 18, include_cut_trees=True)
    assert not any("cuttable tree at (15,18)" in line for line in warp_vis)


def test_stream_preset_cuttable_tree_observations_remain_unchanged() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    state = _vermilion_state(x=14, y=18, facing=0x0C, cut_trees=[[15, 18]])
    with patch.object(stream_agent, "state", return_value=state):
        obs = stream_agent._observation_text(state["status"])
        log_fields = stream_agent._perception_log_fields(state["status"])
        snap = stream_agent._perception_snapshot()

    assert "FACING: RIGHT | IN FRONT: tile (15,18)" in obs
    assert "cuttable tree" not in obs
    assert log_fields["in_front"] == "tile (15,18)"
    assert snap["in_front"] == "tile (15,18)"
    assert build_perception_log_fields(state, state["status"])["in_front"] == "tile (15,18)"
    assert build_perception_snapshot(state)["in_front"] == "tile (15,18)"


class _TimedTransitionGame:
    def __init__(
        self,
        *,
        control: str = "DIALOGUE",
        screen_text: str | None = "BROCK: Show me your best! ▼",
        menu: dict[str, Any] | None = None,
        battle: dict[str, Any] | None = None,
        frame: int | None = 1000,
        advance_frame: bool = True,
        on_press: Any = None,
        on_wait: Any = None,
    ) -> None:
        self.x = 4
        self.y = 3
        self.map_id = 54
        self.map_name = "Pewter Gym"
        self.facing = 0x04
        self.control = control
        self.screen_text = screen_text
        self.menu = menu
        self.battle = battle
        self.in_battle = 1 if battle else 0
        self.top_menu_y = 0
        self.top_menu_x = 0
        self.max_menu_item = 0
        self.menu_state = 0
        self.text_state: int | None = None
        self.frame = frame
        self.advance_frame = advance_frame
        self.on_press = on_press
        self.on_wait = on_wait
        self.presses: list[str] = []
        self.waits: list[int] = []
        self.elapsed_after_press = 0

    def state(self) -> dict[str, Any]:
        pokemon: dict[str, Any] = {
            "map_id": self.map_id,
            "x": self.x,
            "y": self.y,
            "facing": self.facing,
            "in_battle": self.in_battle,
            "font_loaded": 1 if self.control in {"DIALOGUE", "MENU"} else 0,
            "window_y": 0x60 if self.control in {"DIALOGUE", "MENU"} else 0x90,
            "top_menu_y": self.top_menu_y,
            "top_menu_x": self.top_menu_x,
            "max_menu_item": self.max_menu_item,
            "menu_state": self.menu_state,
            "party_count": 1,
        }
        if self.text_state is not None:
            pokemon["text_state"] = self.text_state
        payload: dict[str, Any] = {
            "pokemon": pokemon,
            "status": {
                "map_id": self.map_id,
                "map_name": self.map_name,
                "facing": "UP",
                "in_front": "Brock at (4,2)",
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": self.battle,
                "objects": [{"slot": 1, "x": 4, "y": 2, "sprite_name": "Brock", "stationary": True}],
                "party": [],
            },
        }
        if self.frame is not None:
            payload["frame"] = self.frame
        return payload

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.elapsed_after_press = 0
        if self.on_press is not None:
            self.on_press(self, button)

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step.get("frames") or 0)
                self.waits.append(frames)
                self.elapsed_after_press += frames
                if self.frame is not None and self.advance_frame:
                    self.frame += frames
                if self.on_wait is not None:
                    self.on_wait(self, frames)


def _run_press(agent: GymAgent, game: _TimedTransitionGame, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_press(buttons)


def _run_interact(agent: GymAgent, game: _TimedTransitionGame) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_interact()


def test_eval_press_drains_360f_empty_screen_brock_battle_wipe_with_zero_extra_presses() -> None:
    def start_wipe(game: _TimedTransitionGame, button: str) -> None:
        if button == "A":
            game.control = "DIALOGUE"
            game.screen_text = None
            game.menu = None
            game.battle = None
            game.in_battle = 0

    def step_wipe(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press >= 210 and game.elapsed_after_press < 390:
            game.control = "BATTLE"
            game.in_battle = 2
            game.screen_text = None
            game.battle = None
        elif game.elapsed_after_press >= 390:
            game.control = "BATTLE"
            game.in_battle = 2
            game.battle = {"kind": "trainer", "enemy_species": "Geodude"}
            game.screen_text = "BROCK wants / to fight! ▼"

    game = _TimedTransitionGame(on_press=start_wipe, on_wait=step_wipe)
    res = _run_press(_make_agent(HarnessConfig.eval_preset()), game, ["A"])

    assert game.presses == ["A"]
    assert res["in_battle"] is True
    assert game.screen_text == "BROCK wants / to fight! ▼"
    assert game.waits[0] == PRESS_SETTLE_FRAMES
    assert game.waits[1:] == [EMPTY_TRANSITION_STEP_FRAMES] * 18
    assert sum(game.waits) == 390


def test_eval_empty_screen_drain_stops_on_battle_action_menu_and_settles_follow_up_text() -> None:
    def on_press_battle_menu(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "BATTLE"
        game.in_battle = 1
        game.screen_text = None

    def on_wait_battle_menu(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press >= 90:
            game.top_menu_y = BATTLE_ACTION_MENU_Y
            game.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            game.max_menu_item = 1
            game.battle = {
                "kind": "wild",
                "enemy_species": "Pidgey",
                "my": {"species": "Squirtle", "hp": 25, "max_hp": 25},
            }

    menu_game = _TimedTransitionGame(
        on_press=on_press_battle_menu, on_wait=on_wait_battle_menu
    )
    res_menu = _run_press(_make_agent(HarnessConfig.eval_preset()), menu_game, ["A"])
    assert menu_game.presses == ["A"]
    assert res_menu["in_battle"] is True
    assert menu_game.waits == [30, 20, 20, 20]


def test_empty_screen_drain_ignores_stale_gen1_battle_menu_wram() -> None:
    def start_overworld_wipe(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.in_battle = 0
        game.battle = None
        game.screen_text = None
        game.top_menu_y = BATTLE_MOVE_MENU_Y
        game.top_menu_x = BATTLE_MOVE_MENU_X
        game.menu_state = 1
        game.max_menu_item = 2

    def finish_overworld_wipe(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press >= 110:
            game.control = "BATTLE"
            game.in_battle = 2
            game.battle = {
                "kind": "trainer",
                "enemy_species": "Geodude",
                "my": {"species": "Squirtle", "hp": 28, "max_hp": 28},
            }
            game.screen_text = "BROCK wants / to fight! ▼"

    stale_ow_game = _TimedTransitionGame(
        on_press=start_overworld_wipe, on_wait=finish_overworld_wipe
    )
    res_ow = _run_press(_make_agent(HarnessConfig.eval_preset()), stale_ow_game, ["A"])
    assert stale_ow_game.presses == ["A"]
    assert res_ow["in_battle"] is True
    assert stale_ow_game.screen_text == "BROCK wants / to fight! ▼"
    assert stale_ow_game.waits == [30, 20, 20, 20, 20]

    def start_unloaded_intro(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "BATTLE"
        game.in_battle = 2
        game.battle = None
        game.screen_text = None
        game.top_menu_y = BATTLE_MOVE_MENU_Y
        game.top_menu_x = BATTLE_MOVE_MENU_X
        game.menu_state = 2
        game.max_menu_item = 3

    def step_unloaded_intro(game: _TimedTransitionGame, _frames: int) -> None:
        if 70 <= game.elapsed_after_press < 130:
            game.top_menu_y = BATTLE_ACTION_MENU_Y
            game.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            game.max_menu_item = 1
            game.battle = {"kind": "trainer", "enemy_species": "Geodude"}
        elif game.elapsed_after_press >= 130:
            game.battle = {
                "kind": "trainer",
                "enemy_species": "Geodude",
                "my": {"species": "Squirtle", "hp": 28, "max_hp": 28},
            }
            game.screen_text = "BROCK wants / to fight! ▼"

    stale_intro_game = _TimedTransitionGame(
        on_press=start_unloaded_intro, on_wait=step_unloaded_intro
    )
    res_intro = _run_press(
        _make_agent(HarnessConfig.eval_preset()), stale_intro_game, ["A"]
    )
    assert stale_intro_game.presses == ["A"]
    assert res_intro["in_battle"] is True
    assert stale_intro_game.screen_text == "BROCK wants / to fight! ▼"
    assert stale_intro_game.waits == [30, 20, 20, 20, 20, 20]

    def start_message_box_wipe(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "BATTLE"
        game.in_battle = 2
        game.screen_text = None
        game.text_state = TEXT_BOX_MESSAGE
        game.top_menu_y = BATTLE_ACTION_MENU_Y
        game.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
        game.max_menu_item = 1
        game.battle = {
            "kind": "trainer",
            "enemy_species": "Geodude",
            "my": {"species": "Squirtle", "hp": 28, "max_hp": 28},
        }

    def finish_message_box_wipe(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press >= 90:
            game.screen_text = "BROCK sent / out GEODUDE! ▼"

    msg_box_game = _TimedTransitionGame(
        on_press=start_message_box_wipe, on_wait=finish_message_box_wipe
    )
    res_msg = _run_press(_make_agent(HarnessConfig.eval_preset()), msg_box_game, ["A"])
    assert msg_box_game.presses == ["A"]
    assert res_msg["in_battle"] is True
    assert msg_box_game.screen_text == "BROCK sent / out GEODUDE! ▼"
    assert msg_box_game.waits == [30, 20, 20, 20]

    def on_press_cutscene(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.screen_text = None

    def on_wait_cutscene(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press == 70:
            game.screen_text = "OAK: Hey!"
        elif game.elapsed_after_press == 80:
            game.screen_text = "OAK: Hey! Wait!"
        elif game.elapsed_after_press >= 90:
            game.screen_text = "OAK: Hey! Wait! Don't go out! ▼"

    cutscene_game = _TimedTransitionGame(
        control="OVERWORLD",
        screen_text=None,
        on_press=on_press_cutscene,
        on_wait=on_wait_cutscene,
    )
    interact_res = _run_interact(
        _make_agent(HarnessConfig.eval_preset()), cutscene_game
    )
    assert cutscene_game.presses == ["A"]
    assert interact_res["ok"] is True
    assert interact_res["screen_text"] == "OAK: Hey! Wait! Don't go out! ▼"
    assert cutscene_game.waits == [30, 20, 20, 10, 10]


def test_slow_150f_dialogue_text_settles_for_both_interact_and_eval_press() -> None:
    chunks = [
        "The ",
        "The SAVE ",
        "The SAVE opt",
        "The SAVE option ",
        "The SAVE option is ",
        "The SAVE option is /",
        "The SAVE option is / on ",
        "The SAVE option is / on the ",
        "The SAVE option is / on the M",
        "The SAVE option is / on the ME",
        "The SAVE option is / on the MEN",
        "The SAVE option is / on the MENU",
        "The SAVE option is / on the MENU ▼",
    ]

    def on_press_slow(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.screen_text = chunks[0]

    def on_wait_slow(game: _TimedTransitionGame, _frames: int) -> None:
        if game.elapsed_after_press > PRESS_SETTLE_FRAMES:
            step = (game.elapsed_after_press - PRESS_SETTLE_FRAMES) // INTERACT_SETTLE_STEP_FRAMES
            game.screen_text = chunks[min(step, len(chunks) - 1)]

    interact_game = _TimedTransitionGame(
        control="OVERWORLD",
        screen_text=None,
        on_press=on_press_slow,
        on_wait=on_wait_slow,
    )
    interact_res = _run_interact(_make_agent(HarnessConfig.eval_preset()), interact_game)
    assert interact_game.presses == ["A"]
    assert interact_res["screen_text"] == "The SAVE option is / on the MENU ▼"
    assert len(interact_game.waits) == 1 + (len(chunks) - 1)

    press_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Page 1 ▼",
        on_press=on_press_slow,
        on_wait=on_wait_slow,
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), press_game, ["A"])
    assert press_game.presses == ["A"]
    assert press_game.screen_text == "The SAVE option is / on the MENU ▼"
    assert len(press_game.waits) == 1 + (len(chunks) - 1)


def test_empty_screen_drain_static_frame_mock_safety() -> None:
    def keep_empty(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.screen_text = None

    fixed_frame_game = _TimedTransitionGame(
        frame=100, advance_frame=False, on_press=keep_empty
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), fixed_frame_game, ["A"])
    assert fixed_frame_game.presses == ["A"]
    assert fixed_frame_game.waits == [PRESS_SETTLE_FRAMES, EMPTY_TRANSITION_STEP_FRAMES]

    no_frame_game = _TimedTransitionGame(
        frame=None, advance_frame=False, on_press=keep_empty
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), no_frame_game, ["A"])
    assert no_frame_game.presses == ["A"]
    assert no_frame_game.waits == [
        PRESS_SETTLE_FRAMES,
        EMPTY_TRANSITION_STEP_FRAMES,
        EMPTY_TRANSITION_STEP_FRAMES,
    ]


def test_eval_press_stops_before_trailing_a_when_dialogue_closes_to_overworld() -> None:
    for closed_control in ("OVERWORLD", "FREE"):
        def close_on_first_a(
            game: _TimedTransitionGame, button: str, ctrl: str = closed_control
        ) -> None:
            if button == "A":
                if game.control == "DIALOGUE":
                    game.control = ctrl
                    game.screen_text = None
                else:
                    game.control = "DIALOGUE"
                    game.screen_text = "REOPENED!"

        game = _TimedTransitionGame(
            control="DIALOGUE",
            screen_text="Those are POKé BALLs. ▼",
            on_press=close_on_first_a,
        )
        res = _run_press(_make_agent(HarnessConfig.eval_preset()), game, ["A", "A"])
        assert game.presses == ["A"]
        assert res["pressed"] == ["A"]
        assert res["stopped_reason"] == "dialogue_closed"
        assert game.control == closed_control
        assert game.screen_text is None

    def close_on_b(game: _TimedTransitionGame, button: str) -> None:
        if button == "B" and game.control == "DIALOGUE":
            game.control = "OVERWORLD"
            game.screen_text = None

    b_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Last line ▼",
        on_press=close_on_b,
    )
    b_res = _run_press(_make_agent(HarnessConfig.eval_preset()), b_game, ["B", "A"])
    assert b_game.presses == ["B"]
    assert b_res["pressed"] == ["B"]
    assert b_res["stopped_reason"] == "dialogue_closed"

    pages = ["Page 2 ▼", None]
    page_idx = 0

    def two_page(game: _TimedTransitionGame, button: str) -> None:
        nonlocal page_idx
        if button == "A" and game.control == "DIALOGUE":
            nxt = pages[page_idx]
            page_idx += 1
            if nxt is None:
                game.control = "OVERWORLD"
                game.screen_text = None
            else:
                game.screen_text = nxt

    multi_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Page 1 ▼",
        on_press=two_page,
    )
    multi_res = _run_press(
        _make_agent(HarnessConfig.eval_preset()), multi_game, ["A", "A", "A"]
    )
    assert multi_game.presses == ["A", "A"]
    assert multi_res["pressed"] == ["A", "A"]
    assert multi_res["stopped_reason"] == "dialogue_closed"

    def close_and_noop_b(game: _TimedTransitionGame, button: str) -> None:
        if button == "A":
            if game.control == "DIALOGUE":
                game.control = "OVERWORLD"
                game.screen_text = None
            else:
                game.control = "DIALOGUE"
                game.screen_text = "REOPENED!"

    aba_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Last line ▼",
        on_press=close_and_noop_b,
    )
    aba_res = _run_press(
        _make_agent(HarnessConfig.eval_preset()), aba_game, ["A", "B", "A"]
    )
    assert aba_game.presses == ["A", "B"]
    assert aba_res["pressed"] == ["A", "B"]
    assert aba_res["stopped_reason"] == "dialogue_closed"
    assert aba_game.control == "OVERWORLD"
    assert aba_game.screen_text is None


def test_eval_press_continues_non_a_after_dialogue_close_and_keeps_overworld_and_menu_unchanged() -> None:
    def close_then_walk(game: _TimedTransitionGame, button: str) -> None:
        if button == "A" and game.control == "DIALOGUE":
            game.control = "OVERWORLD"
            game.screen_text = None
        elif button == "DOWN" and game.control == "OVERWORLD":
            game.y += 1

    walk_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Done talking ▼",
        on_press=close_then_walk,
    )
    walk_res = _run_press(
        _make_agent(HarnessConfig.eval_preset()), walk_game, ["A", "DOWN"]
    )
    assert walk_game.presses == ["A", "DOWN"]
    assert walk_res["pressed"] == ["A", "DOWN"]
    assert "stopped_reason" not in walk_res
    assert walk_game.y == 4

    def close_walk_and_talk(game: _TimedTransitionGame, button: str) -> None:
        if button == "A":
            if game.control == "DIALOGUE":
                game.control = "OVERWORLD"
                game.screen_text = None
            else:
                game.control = "DIALOGUE"
                game.screen_text = "Second NPC ▼"
        elif button == "DOWN" and game.control == "OVERWORLD":
            game.y += 1

    walk_then_a_game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="First NPC ▼",
        on_press=close_walk_and_talk,
    )
    walk_then_a_res = _run_press(
        _make_agent(HarnessConfig.eval_preset()), walk_then_a_game, ["A", "DOWN", "A"]
    )
    assert walk_then_a_game.presses == ["A", "DOWN", "A"]
    assert walk_then_a_res["pressed"] == ["A", "DOWN", "A"]
    assert "stopped_reason" not in walk_then_a_res
    assert walk_then_a_game.y == 4
    assert walk_then_a_game.screen_text == "Second NPC ▼"

    def overworld_open_close(game: _TimedTransitionGame, button: str) -> None:
        if button == "A":
            if game.control == "OVERWORLD":
                game.control = "DIALOGUE"
                game.screen_text = "Short sign ▼"
            else:
                game.control = "OVERWORLD"
                game.screen_text = None

    ow_game = _TimedTransitionGame(
        control="OVERWORLD",
        screen_text=None,
        on_press=overworld_open_close,
    )
    ow_res = _run_press(_make_agent(HarnessConfig.eval_preset()), ow_game, ["A", "A"])
    assert ow_game.presses == ["A", "A"]
    assert ow_res["pressed"] == ["A", "A"]
    assert "stopped_reason" not in ow_res

    def menu_confirm(game: _TimedTransitionGame, button: str) -> None:
        if button == "A" and game.control == "MENU":
            game.control = "OVERWORLD"
            game.menu = None
            game.screen_text = None

    menu_game = _TimedTransitionGame(
        control="MENU",
        screen_text="YES / NO",
        menu={"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
        on_press=menu_confirm,
    )
    menu_res = _run_press(_make_agent(HarnessConfig.eval_preset()), menu_game, ["A", "A"])
    assert menu_game.presses == ["A", "A"]
    assert menu_res["pressed"] == ["A", "A"]
    assert "stopped_reason" not in menu_res


def test_stream_preset_press_behavior_is_unchanged() -> None:
    def close_on_first_a(game: _TimedTransitionGame, button: str) -> None:
        if button == "A":
            if game.control == "DIALOGUE":
                game.control = "OVERWORLD"
                game.screen_text = None
            else:
                game.control = "DIALOGUE"
                game.screen_text = "Reopened in stream"

    game = _TimedTransitionGame(
        control="DIALOGUE",
        screen_text="Last line ▼",
        on_press=close_on_first_a,
    )
    res = _run_press(_make_agent(HarnessConfig.stream_preset()), game, ["A", "A"])
    assert game.presses == ["A", "A"]
    assert res["pressed"] == ["A", "A"]
    assert "stopped_reason" not in res
    assert game.waits == [PRESS_SETTLE_FRAMES, PRESS_SETTLE_FRAMES]

    def start_empty_wipe(game: _TimedTransitionGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.screen_text = None

    wipe_game = _TimedTransitionGame(on_press=start_empty_wipe)
    _run_press(_make_agent(HarnessConfig.stream_preset()), wipe_game, ["A"])
    assert wipe_game.presses == ["A"]
    assert wipe_game.waits == [PRESS_SETTLE_FRAMES]


def test_empty_screen_drain_honors_should_stop() -> None:
    stopped = {"flag": False}
    waits: list[int] = []
    frame = {"n": 100}

    def state() -> dict[str, Any]:
        return {
            "frame": frame["n"],
            "pokemon": {"x": 4, "y": 3, "facing": 0x04, "in_battle": 0, "font_loaded": 1, "window_y": 0x60},
            "status": {"map_id": 54, "map_name": "Pewter Gym", "control": "DIALOGUE", "screen_text": None, "menu": None},
        }

    def seq(steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                waits.append(int(step.get("frames") or 0))
                frame["n"] += int(step.get("frames") or 0)
                if len(waits) >= 2:
                    stopped["flag"] = True

    env = RawActionEnv(
        state=state,
        status=lambda: state()["status"],
        snapshot_status=lambda: dict(state()["status"]),
        position=lambda _st: (4, 3),
        press=lambda _b: None,
        sequence=seq,
        facing_direction=lambda: "UP",
        overworld_movement_attempt=lambda: False,
        text_box_holds_control=lambda: True,
        forget_wall=lambda *_a: None,
        record_wall=lambda *_a: None,
        record_taken_warp=lambda *_a: None,
        record_tile_visit=lambda *_a: None,
        perception_snapshot=lambda: {},
        update_interaction=lambda *_a: None,
        on_guidance_interaction=lambda *_a: None,
        should_stop=lambda: stopped["flag"],
        eval_mode=lambda: True,
    )
    ctrl = RawActionController(env)
    ctrl.tool_press(["A"])
    assert waits == [PRESS_SETTLE_FRAMES, EMPTY_TRANSITION_STEP_FRAMES]
