from __future__ import annotations

from typing import Any, Callable
from unittest.mock import patch

from harness.actions.battle import (
    BATTLE_MENU_SETTLE_FRAMES,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_TEXT_SETTLE_MAX_POLLS,
    BATTLE_TEXT_SETTLE_STEP_FRAMES,
    BIT_TRAINER_BATTLE,
    MAX_BATTLE_RESOLVE_POLLS,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
)
from harness.actions.raw import (
    EMPTY_TRANSITION_MAX_POLLS,
    EMPTY_TRANSITION_STEP_FRAMES,
    INTERACT_SETTLE_STEP_FRAMES,
    PRESS_SETTLE_FRAMES,
)
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
    SYSTEM_PROMPT,
    TOOLS,
)
from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.memory.diagnostics import UNCHANGED_MAP_STALL_TURNS
from harness.memory.world import ObservedComponent
from harness.perception.events import goto_history_outcome
from harness.perception.observer import format_rom_game_title


def _make_agent(config: HarnessConfig) -> GymAgent:
    return GymAgent(config=config, llm=object())


class _TrainerWipeGame:
    def __init__(
        self,
        *,
        on_press: Callable[[_TrainerWipeGame, str], None],
        on_wait: Callable[[_TrainerWipeGame, int], None],
        initial_control: str = "DIALOGUE",
        initial_text: str | None = "Hey! Let's battle! ▼",
        initial_font_loaded: int = 1,
        initial_window_y: int = 0x60,
        initial_status_flags7: int = BIT_TRAINER_BATTLE,
        advance_frames: bool = True,
    ) -> None:
        self.on_press = on_press
        self.on_wait = on_wait
        self.control: str | None = initial_control
        self.screen_text: str | None = initial_text
        self.font_loaded: int = initial_font_loaded
        self.window_y: int = initial_window_y
        self.status_flags7: int = initial_status_flags7
        self.joy_ignore: int = 0
        self.in_battle: int = 0
        self.battle: dict[str, Any] | None = None
        self.menu: dict[str, Any] | None = None
        self.frame: int = 100
        self.elapsed: int = 0
        self.advance_frames = advance_frames
        self.presses: list[str] = []
        self.waits: list[int] = []

    def state(self) -> dict[str, Any]:
        status: dict[str, Any] = {
            "map_id": 15,
            "map_name": "Route 24",
            "game_started": True,
            "control": self.control,
            "screen_text": self.screen_text,
            "menu": self.menu,
            "battle": self.battle,
            "party": [
                {
                    "slot": 1,
                    "nickname": "BLASTOISE",
                    "species": "Blastoise",
                    "level": 45,
                    "hp": 140,
                    "max_hp": 140,
                    "moves": [{"slot": 1, "name": "Surf", "pp": 15, "max_pp": 15}],
                }
            ],
            "badges": ["Boulder"],
            "money": 4000,
            "exits": [],
            "connections": {},
        }
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": 10,
                "y": 15,
                "facing": 0x04,
                "font_loaded": self.font_loaded,
                "window_y": self.window_y,
                "in_battle": self.in_battle,
                "joy_ignore": self.joy_ignore,
                "status_flags5": 0,
                "status_flags7": self.status_flags7,
            },
            "status": status,
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        self.elapsed = 0
        if self.advance_frames:
            self.frame += 8
        self.on_press(self, button)

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                self.elapsed += frames
                if self.advance_frames:
                    self.frame += frames
                self.on_wait(self, frames)


def _run_press(agent: GymAgent, game: _TrainerWipeGame, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_press(buttons)


def test_eval_press_drains_long_post_dialogue_trainer_wipe_and_settles_intro_text() -> None:
    def on_press(game: _TrainerWipeGame, button: str) -> None:
        if button == "A":
            game.control = "DIALOGUE"
            game.screen_text = ""
            game.font_loaded = 1
            game.window_y = 0x60
            game.in_battle = 0
            game.battle = None

    def on_wait(game: _TrainerWipeGame, _frames: int) -> None:
        if 370 <= game.elapsed < 470:
            game.control = "BATTLE"
            game.in_battle = 2
            game.screen_text = ""
        elif 470 <= game.elapsed < 480:
            game.control = "BATTLE"
            game.in_battle = 2
            game.battle = {"kind": "trainer", "enemy_species": "Rattata", "enemy_level": 14, "enemy_hp": 35, "enemy_max_hp": 35}
            game.screen_text = "YOUNGSTER"
        elif 480 <= game.elapsed < 490:
            game.screen_text = "YOUNGSTER wants / to fight!"
        elif game.elapsed >= 490:
            game.screen_text = "YOUNGSTER wants / to fight! ▼"

    game = _TrainerWipeGame(on_press=on_press, on_wait=on_wait)
    res = _run_press(_make_agent(HarnessConfig.eval_preset()), game, ["A"])

    assert game.presses == ["A"]
    assert res["in_battle"] is True
    assert game.screen_text == "YOUNGSTER wants / to fight! ▼"
    assert game.waits[0] == PRESS_SETTLE_FRAMES
    assert EMPTY_TRANSITION_STEP_FRAMES in game.waits[1:]
    assert INTERACT_SETTLE_STEP_FRAMES in game.waits[1:]


def test_eval_press_drains_transient_overworld_close_text_display_during_trainer_wipe() -> None:
    def on_press(game: _TrainerWipeGame, button: str) -> None:
        if button == "A":
            game.control = "OVERWORLD"
            game.screen_text = ""
            game.font_loaded = 0
            game.window_y = 0x90
            game.status_flags7 = BIT_TRAINER_BATTLE
            game.joy_ignore = 0xFF

    def on_wait(game: _TrainerWipeGame, _frames: int) -> None:
        if 70 <= game.elapsed < 230:
            game.control = "DIALOGUE"
            game.font_loaded = 1
            game.screen_text = ""
        elif game.elapsed >= 230:
            game.control = "BATTLE"
            game.in_battle = 2
            game.joy_ignore = 0
            game.battle = {"kind": "trainer", "enemy_species": "Caterpie", "enemy_level": 14, "enemy_hp": 36, "enemy_max_hp": 36}
            game.screen_text = "BUG CATCHER wants / to fight! ▼"

    game = _TrainerWipeGame(on_press=on_press, on_wait=on_wait)
    res = _run_press(_make_agent(HarnessConfig.eval_preset()), game, ["A"])

    assert game.presses == ["A"]
    assert res["in_battle"] is True
    assert game.screen_text == "BUG CATCHER wants / to fight! ▼"


def test_eval_press_empty_transition_respects_budget_and_stream_preset_untouched() -> None:
    def stay_empty(game: _TrainerWipeGame, _button: str) -> None:
        game.control = "DIALOGUE"
        game.screen_text = ""

    eval_game = _TrainerWipeGame(on_press=stay_empty, on_wait=lambda _g, _f: None)
    _run_press(_make_agent(HarnessConfig.eval_preset()), eval_game, ["A"])
    assert eval_game.presses == ["A"]
    assert eval_game.waits == [PRESS_SETTLE_FRAMES] + [EMPTY_TRANSITION_STEP_FRAMES] * EMPTY_TRANSITION_MAX_POLLS

    stream_game = _TrainerWipeGame(on_press=stay_empty, on_wait=lambda _g, _f: None)
    _run_press(_make_agent(HarnessConfig.stream_preset()), stream_game, ["A"])
    assert stream_game.presses == ["A"]
    assert stream_game.waits == [PRESS_SETTLE_FRAMES]


class _LevelUpBattleSim:
    def __init__(
        self,
        *,
        scroll_texts: list[str],
        stop_with_yes_no: bool = False,
        advance_frames: bool = True,
    ) -> None:
        self.scroll_texts = scroll_texts
        self.stop_with_yes_no = stop_with_yes_no
        self.advance_frames = advance_frames
        self.phase = "move_select"
        self.pp = 15
        self.enemy_hp = 20
        self.presses: list[str] = []
        self.presses_during_scroll: list[str] = []
        self.waits: list[int] = []
        self.resolve_polls = 0
        self.settle_idx = 0
        self.frame = 500
        self.screen_text = ""
        self.text_state = 0
        self.max_menu_item = 2
        self.menu_state = 1
        self.top_menu_x = BATTLE_MOVE_MENU_X
        self.top_menu_y = BATTLE_MOVE_MENU_Y
        self.font_loaded = 1
        self.window_y = 0x60

    def state(self) -> dict[str, Any]:
        pokemon: dict[str, Any] = {
            "in_battle": 2,
            "menu_state": self.menu_state,
            "max_menu_item": self.max_menu_item,
            "top_menu_x": self.top_menu_x,
            "top_menu_y": self.top_menu_y,
            "text_state": self.text_state,
            "menu_watched_keys": 0x03,
            "menu_exit_method": 0,
            "font_loaded": self.font_loaded,
            "window_y": self.window_y,
            "player_selected_move": 57,
            "player_move_slot": 0,
        }
        status: dict[str, Any] = {
            "map_id": 15,
            "map_name": "Route 24",
            "control": "BATTLE",
            "screen_text": self.screen_text,
            "menu": None,
            "battle": {
                "kind": "trainer",
                "enemy_species": "Rattata",
                "enemy_level": 14,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": 35,
                "my": {
                    "species": "Blastoise",
                    "level": 45,
                    "hp": 140,
                    "max_hp": 140,
                    "moves": [
                        {"slot": 1, "name": "Surf", "pp": self.pp, "max_pp": 15},
                        {"slot": 2, "name": "Bite", "pp": 25, "max_pp": 25},
                    ],
                },
            },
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
        }
        return {
            "frame": self.frame,
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": pokemon,
            "status": status,
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if self.phase == "level_up_scroll" and "▼" not in (self.screen_text or ""):
            self.presses_during_scroll.append(button)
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
            self.screen_text = "BLASTOISE used / SURF!"
        elif self.phase == "resolving" and button == "A":
            self.resolve_polls += 1
            if self.resolve_polls >= MAX_BATTLE_RESOLVE_POLLS:
                self.phase = "level_up_scroll"
                self.screen_text = self.scroll_texts[0]
                if self.stop_with_yes_no:
                    self.text_state = TEXT_BOX_TWO_OPTION
                    self.max_menu_item = 1
                    self.menu_state = 0
                    self.top_menu_y = 0x07

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                frames = int(step["frames"])
                self.waits.append(frames)
                if self.advance_frames:
                    self.frame += frames
                if self.phase == "level_up_scroll" and frames == BATTLE_TEXT_SETTLE_STEP_FRAMES:
                    self.settle_idx += 1
                    idx = min(self.settle_idx, len(self.scroll_texts) - 1)
                    self.screen_text = self.scroll_texts[idx]


def test_eval_battle_move_settles_mid_word_level_up_text_without_extra_presses() -> None:
    sim = _LevelUpBattleSim(
        scroll_texts=[
            "BLAS",
            "BLASTOISE grew",
            "BLASTOISE grew / to level 46! ▼",
        ]
    )
    agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(agent, "state", side_effect=sim.state),
        patch.object(agent, "press", side_effect=sim.press),
        patch.object(agent, "sequence", side_effect=sim.sequence),
    ):
        res = agent._tool_battle_move(1)

    assert res["battle_over"] is False
    assert sim.screen_text == "BLASTOISE grew / to level 46! ▼"
    assert sim.presses_during_scroll == []
    assert sim.waits.count(BATTLE_TEXT_SETTLE_STEP_FRAMES) == 2


def test_eval_battle_move_text_settle_stops_on_live_yes_no_and_stream_untouched() -> None:
    yes_no_sim = _LevelUpBattleSim(
        scroll_texts=["Learn HYDRO PUMP?"],
        stop_with_yes_no=True,
    )
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=yes_no_sim.state),
        patch.object(eval_agent, "press", side_effect=yes_no_sim.press),
        patch.object(eval_agent, "sequence", side_effect=yes_no_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    assert BATTLE_TEXT_SETTLE_STEP_FRAMES not in yes_no_sim.waits

    stream_sim = _LevelUpBattleSim(
        scroll_texts=["BLAS", "BLASTOISE grew / to level 46! ▼"],
    )
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with (
        patch.object(stream_agent, "state", side_effect=stream_sim.state),
        patch.object(stream_agent, "press", side_effect=stream_sim.press),
        patch.object(stream_agent, "sequence", side_effect=stream_sim.sequence),
    ):
        stream_agent._tool_battle_move(1)
    assert stream_sim.screen_text == "BLAS"
    assert BATTLE_TEXT_SETTLE_STEP_FRAMES not in stream_sim.waits
    assert all(w == BATTLE_MENU_SETTLE_FRAMES for w in stream_sim.waits)


def test_eval_battle_move_text_settle_respects_budget_and_frame_stall() -> None:
    changing = [f"LINE {i}" for i in range(BATTLE_TEXT_SETTLE_MAX_POLLS + 5)]
    budget_sim = _LevelUpBattleSim(scroll_texts=changing)
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with (
        patch.object(eval_agent, "state", side_effect=budget_sim.state),
        patch.object(eval_agent, "press", side_effect=budget_sim.press),
        patch.object(eval_agent, "sequence", side_effect=budget_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    settle_waits = [w for w in budget_sim.waits if w == BATTLE_TEXT_SETTLE_STEP_FRAMES]
    assert len(settle_waits) == BATTLE_TEXT_SETTLE_MAX_POLLS
    assert len(budget_sim.presses) == 1 + MAX_BATTLE_RESOLVE_POLLS

    stall_sim = _LevelUpBattleSim(scroll_texts=changing, advance_frames=False)
    with (
        patch.object(eval_agent, "state", side_effect=stall_sim.state),
        patch.object(eval_agent, "press", side_effect=stall_sim.press),
        patch.object(eval_agent, "sequence", side_effect=stall_sim.sequence),
    ):
        eval_agent._tool_battle_move(1)
    stall_waits = [w for w in stall_sim.waits if w == BATTLE_TEXT_SETTLE_STEP_FRAMES]
    assert len(stall_waits) == 1


def _cut_tree_town_status(*, tree_cut: bool = False) -> dict[str, Any]:
    impassable: list[list[int]] = []
    for y in range(8):
        if y != 3 or not tree_cut:
            impassable.append([4, y])
        impassable.append([8, y])
    cut_trees = [] if tree_cut else [[4, 3]]
    return {
        "map_id": 2,
        "map_name": "Test City",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": [],
        "money": 1000,
        "exits": [
            {"x": 2, "y": 2, "to": "Gym"},
            {"x": 6, "y": 2, "to": "Back Door"},
            {"x": 10, "y": 2, "to": "Rock Cave"},
        ],
        "connections": {},
        "objects": [],
        "bg_objects": [{"x": 6, "y": 4, "kind": "sign"}],
        "collision": {
            "width": 12,
            "height": 8,
            "impassable": impassable + [[6, 4]],
            "cut_trees": cut_trees,
            "hops": [],
            "pair_edges": [],
        },
    }


def test_eval_exits_and_goto_distinguish_cuttable_tree_from_rock_wall() -> None:
    status = _cut_tree_town_status(tree_cut=False)
    state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 1, "y": 3, "facing": 0x0C, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status,
    }
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    eval_agent._world_memory.add_wall(2, 3, 3, "RIGHT")
    with patch.object(eval_agent, "state", return_value=state):
        obs = eval_agent._observation_text(status)
        goto_behind_tree = eval_agent._tool_goto(6, 2)
        goto_solid_behind_tree = eval_agent._tool_goto(6, 4)
        goto_behind_rock = eval_agent._tool_goto(10, 2)

    assert "(2,2) -> unknown reachable" in obs
    assert "(6,2) -> unknown not reachable from here (behind cuttable tree at (4,3))" in obs
    assert "(10,2) -> unknown not reachable from here" in obs
    assert "(10,2) -> unknown not reachable from here (behind cuttable tree" not in obs

    assert goto_behind_tree["no_path"] is True
    assert goto_behind_tree.get("behind_cut_tree") is True
    assert goto_behind_tree.get("blocking_cut_tree") == {"x": 4, "y": 3}
    assert "blocked by cuttable tree at (4,3)" in str(goto_behind_tree.get("message") or "")
    assert goto_history_outcome(goto_behind_tree) == "no_path (blocked by cuttable tree at (4,3))"

    assert goto_solid_behind_tree["no_path"] is True
    assert goto_solid_behind_tree.get("behind_cut_tree") is True
    assert goto_solid_behind_tree.get("blocking_cut_tree") == {"x": 4, "y": 3}
    assert "blocked by cuttable tree at (4,3)" in str(goto_solid_behind_tree.get("message") or "")

    assert goto_behind_rock["no_path"] is True
    assert "behind_cut_tree" not in goto_behind_rock
    assert "blocking_cut_tree" not in goto_behind_rock
    assert goto_history_outcome(goto_behind_rock) == "no_path"

    cleared_status = _cut_tree_town_status(tree_cut=True)
    cleared_state = {**state, "status": cleared_status}
    eval_agent._world_memory.discard_wall(2, 3, 3, "RIGHT")
    with patch.object(eval_agent, "state", return_value=cleared_state):
        cleared_obs = eval_agent._observation_text(cleared_status)
    assert "(6,2) -> unknown reachable" in cleared_obs
    assert "(behind cuttable tree" not in cleared_obs

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", return_value=state):
        stream_obs = stream_agent._observation_text(status)
        stream_goto = stream_agent._tool_goto(6, 2)
    assert "(behind cuttable tree" not in stream_obs
    assert "behind_cut_tree" not in stream_goto
    assert "blocking_cut_tree" not in stream_goto


def test_eval_goto_wandering_npc_mid_walk_does_not_false_positive_behind_cut_tree() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    pos = [1, 3]
    npc_on_target = [False]

    def _state() -> dict[str, Any]:
        status = _cut_tree_town_status(tree_cut=False)
        if npc_on_target[0]:
            status["objects"] = [{"slot": 1, "x": 3, "y": 3, "stationary": False}]
        return {
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": pos[0],
                "y": pos[1],
                "facing": 0x0C,
                "font_loaded": 0,
                "window_y": 0x90,
                "joy_ignore": 0,
            },
            "status": status,
        }

    def _step(direction: str, _before_map: Any) -> bool:
        if direction == "RIGHT" and pos == [1, 3]:
            pos[0] = 2
            npc_on_target[0] = True
            return True
        if direction == "RIGHT" and pos == [2, 3] and npc_on_target[0]:
            agent._nav.record_wall(2, 2, 3, "RIGHT", _state()["status"])
            return False
        return False

    with (
        patch.object(agent, "state", side_effect=_state),
        patch.object(agent, "_single_step", side_effect=_step),
    ):
        res = agent._tool_goto(3, 3)

    assert res["no_path"] is True
    assert "behind_cut_tree" not in res
    assert "blocked by cuttable tree" not in str(res.get("message") or "")
    assert res.get("blocked_by_object") == {"x": 3, "y": 3}


def test_wild_battle_intro_omits_broken_your_none_and_uses_first_living_party_lead() -> None:
    status = {
        "map_id": 17,
        "map_name": "Route 6",
        "game_started": True,
        "control": "BATTLE",
        "screen_text": "Wild BELLSPROUT / appeared! ▼",
        "party": [
            {
                "slot": 1,
                "nickname": "PIDGEY",
                "species": "Pidgey",
                "level": 12,
                "hp": 0,
                "max_hp": 32,
                "moves": [],
            },
            {
                "slot": 2,
                "nickname": "BLASTOISE",
                "species": "Blastoise",
                "level": 45,
                "hp": 140,
                "max_hp": 140,
                "moves": [{"slot": 1, "name": "Surf", "pp": 15, "max_pp": 15}],
            },
        ],
        "badges": ["Boulder", "Cascade"],
        "money": 5000,
        "battle": {
            "kind": "wild",
            "enemy_species": "Bellsprout",
            "enemy_level": 15,
            "enemy_hp": 43,
            "enemy_max_hp": 43,
        },
        "exits": [],
        "connections": {},
    }
    state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 10, "y": 20, "facing": 0x00, "in_battle": 1, "font_loaded": 1, "window_y": 0x60},
        "status": status,
    }
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=state):
        obs = eval_agent._observation_text(status)

    assert "your None" not in obs
    assert "None/NoneHP" not in obs
    assert "** IN WILD BATTLE ** enemy Bellsprout Lv15 43/43HP | your (sending out lead: BLASTOISE Lv45 140/140HP)" in obs

    none_fields_status = {
        **status,
        "party": [],
        "battle": {
            **status["battle"],
            "my": {"species": None, "hp": None, "max_hp": None, "moves": []},
        },
    }
    with patch.object(eval_agent, "state", return_value={**state, "status": none_fields_status}):
        empty_party_obs = eval_agent._observation_text(none_fields_status)
    assert "your None" not in empty_party_obs
    assert "** IN WILD BATTLE ** enemy Bellsprout Lv15 43/43HP" in empty_party_obs

    active_status = {
        **status,
        "battle": {
            **status["battle"],
            "my": {
                "species": "Blastoise",
                "hp": 140,
                "max_hp": 140,
                "moves": [{"slot": 1, "name": "Surf", "pp": 15, "max_pp": 15}],
            },
        },
    }
    with patch.object(eval_agent, "state", return_value={**state, "status": active_status}):
        active_obs = eval_agent._observation_text(active_status)
    assert "your Blastoise 140/140HP — moves: slot 1: Surf 15/15 PP" in active_obs


def test_eval_observation_rom_game_title_and_move_ergonomics_with_stream_untouched() -> None:
    assert format_rom_game_title({"title": "POKEMON BLUE", "filename": "pokeblue.gb"}) == "Pokemon Blue"
    assert format_rom_game_title({"title": "POKEMON RED", "filename": "pokered.gb"}) == "Pokemon Red"
    assert format_rom_game_title({"filename": "pokeblue.gb"}) == "Pokemon Blue"
    assert format_rom_game_title({"title": "CUSTOM BUILD"}) == "CUSTOM BUILD"
    assert format_rom_game_title(None) is None

    status = {
        "map_id": 17,
        "map_name": "Route 6",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": [],
        "money": 1000,
        "exits": [],
        "connections": {},
    }
    blue_state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 5, "y": 5, "facing": 0x00, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status,
    }
    red_state = {
        **blue_state,
        "rom": {"title": "POKEMON RED", "filename": "pokered.gb"},
    }

    eval_agent = _make_agent(HarnessConfig.eval_preset())
    with patch.object(eval_agent, "state", return_value=blue_state):
        blue_obs = eval_agent._observation_text(status)
    with patch.object(eval_agent, "state", return_value=red_state):
        red_obs = eval_agent._observation_text(status)
    assert blue_obs.splitlines()[0] == "GAME: Pokemon Blue"
    assert red_obs.splitlines()[0] == "GAME: Pokemon Red"

    stream_agent = _make_agent(HarnessConfig.stream_preset())
    with patch.object(stream_agent, "state", return_value=blue_state):
        stream_obs = stream_agent._observation_text(status)
    assert "GAME:" not in stream_obs

    eval_move = next(t for t in EVAL_TOOLS if t["function"]["name"] == "move")["function"]
    stream_move = next(t for t in TOOLS if t["function"]["name"] == "move")["function"]
    assert eval_move["parameters"]["properties"]["steps"]["maximum"] == 10
    assert "stops automatically" in eval_move["description"].lower()
    assert "multi-step" in eval_move["description"].lower()
    assert stream_move["parameters"]["properties"]["steps"]["maximum"] == 8
    assert len(EVAL_SYSTEM_PROMPT.strip().splitlines()) <= 28
    assert "1-10" in EVAL_SYSTEM_PROMPT
    assert "1-10" in EVAL_SYSTEM_PROMPT_BASE
    assert "stops automatically" in EVAL_SYSTEM_PROMPT.lower()
    assert "tall grass" not in EVAL_SYSTEM_PROMPT.lower()
    assert "tall grass" not in eval_move["description"].lower()
    assert SYSTEM_PROMPT != EVAL_SYSTEM_PROMPT


def test_eval_tool_move_supports_10_steps_and_stream_caps_at_8() -> None:
    def _walk_count(cfg: HarnessConfig, requested: int) -> int:
        agent = _make_agent(cfg)
        pos = [0, 5]

        def _state() -> dict[str, Any]:
            return {
                "pokemon": {"x": pos[0], "y": pos[1], "facing": 0x0C, "joy_ignore": 0},
                "status": {
                    "map_id": 17,
                    "map_name": "Route 6",
                    "battle": None,
                    "exits": [],
                    "connections": {},
                },
            }

        def _step(_direction: str, _before_map: Any) -> bool:
            pos[0] += 1
            return True

        with (
            patch.object(agent, "state", side_effect=_state),
            patch.object(agent, "_single_step", side_effect=_step),
        ):
            res = agent._tool_move("RIGHT", requested)
        return int(res["walked"])

    assert _walk_count(HarnessConfig.eval_preset(), 10) == 10
    assert _walk_count(HarnessConfig.stream_preset(), 10) == 8


def test_eval_stall_telemetry_reports_nearby_untried_discovered_exits_after_unchanged_turns() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.world = {
        0: {"name": "Starter Town", "first_turn": 1, "visits": 2, "connections": {}},
        40: {"name": "Research Lab", "first_turn": 3, "visits": 1, "connections": {}},
    }
    agent._world_memory.map_components = {
        0: [
            ObservedComponent(
                warps={(5, 5), (12, 11), (13, 5)},
                connections={"north"},
                complete=True,
            ),
            ObservedComponent(
                warps={(1, 1)},
                connections={"south"},
                complete=True,
            ),
        ],
        40: [
            ObservedComponent(
                warps={(4, 11)},
                connections=set(),
                complete=True,
            )
        ],
    }
    agent._world_memory.record_warp(0, 5, 5, 37, 2, 7, "House 1F")
    agent._world_memory.record_warp(0, 12, 11, 40, 4, 11, "Research Lab")
    agent._world_memory.record_warp(
        40, 4, 11, 0, 12, 11, "Starter Town", inferred_return=True
    )

    lab_status: dict[str, Any] = {
        "map_id": 40,
        "map_name": "Research Lab",
        "game_started": True,
        "control": "DIALOGUE",
        "screen_text": "No one is here right now.",
        "party": [],
        "badges": [],
        "money": 3000,
        "event_bits": "0000",
        "exits": [{"x": 4, "y": 11, "to": "Starter Town"}],
        "connections": {},
        "collision": {
            "width": 10,
            "height": 12,
            "impassable": [],
            "cut_trees": [],
            "hops": [],
            "pair_edges": [],
        },
    }
    coords = [(1, 1), (8, 2), (2, 8), (7, 9), (1, 1), (8, 2), (2, 8)]
    agent._diagnostics.record_recent_action("interact() -> no change")
    agent._diagnostics.record_recent_action("interact() -> no change")
    agent._diagnostics.record_recent_action("interact() -> no change")

    obs = ""
    for idx, (px, py) in enumerate(coords):
        state = {
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {
                "x": px,
                "y": py,
                "facing": 0x04,
                "font_loaded": 1,
                "window_y": 0x60,
                "joy_ignore": 0,
            },
            "status": lab_status,
        }
        with patch.object(agent, "state", return_value=state):
            obs = agent._observation_text(lab_status)
        if idx < UNCHANGED_MAP_STALL_TURNS:
            assert "STALL TELEMETRY:" not in obs
            assert "Nearby untried discovered exits:" not in obs

    assert "STALL TELEMETRY:" in obs
    assert "consecutive turns on this map with no game-state change" in obs
    assert "Nearby untried discovered exits:" in obs
    assert "Starter Town north connection (not yet crossed)" in obs
    assert "Starter Town exit (13,5) (not yet taken)" in obs
    assert "south connection" not in obs
    assert "exit (1,1)" not in obs

    saved = agent.serialize_history()
    restored = _make_agent(HarnessConfig.eval_preset())
    restored.restore_history(saved)
    assert restored._diagnostics.unchanged_map_id == 40
    assert restored._diagnostics.unchanged_map_turns == UNCHANGED_MAP_STALL_TURNS

    progressed_status = {**lab_status, "event_bits": "0001"}
    progressed_state = {
        "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
        "pokemon": {"x": 2, "y": 8, "facing": 0x04, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": progressed_status,
    }
    with patch.object(agent, "state", return_value=progressed_state):
        after_progress_obs = agent._observation_text(progressed_status)
    assert agent._diagnostics.unchanged_map_turns == 0
    assert "STALL TELEMETRY:" not in after_progress_obs

    agent._world_memory.record_connection(0, "north", 1, "Route 1")
    remaining = agent._world_memory.nearby_untried_discovered_exits(40)
    assert all("north connection" not in item for item in remaining)


def test_stream_preset_never_emits_unchanged_map_stall_telemetry() -> None:
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    stream_agent._world_memory.world = {
        0: {"name": "Starter Town", "first_turn": 1, "visits": 2, "connections": {}},
        40: {"name": "Research Lab", "first_turn": 3, "visits": 1, "connections": {}},
    }
    stream_agent._world_memory.map_components = {
        0: [ObservedComponent(warps={(12, 11)}, connections={"north"}, complete=True)],
        40: [ObservedComponent(warps={(4, 11)}, connections=set(), complete=True)],
    }
    stream_agent._world_memory.record_warp(
        40, 4, 11, 0, 12, 11, "Starter Town", inferred_return=True
    )
    status = {
        "map_id": 40,
        "map_name": "Research Lab",
        "game_started": True,
        "control": "OVERWORLD",
        "party": [],
        "badges": [],
        "money": 3000,
        "exits": [{"x": 4, "y": 11, "to": "Starter Town"}],
        "connections": {},
    }
    for idx in range(UNCHANGED_MAP_STALL_TURNS + 3):
        state = {
            "rom": {"title": "POKEMON BLUE", "filename": "pokeblue.gb"},
            "pokemon": {"x": 1 + (idx % 2) * 5, "y": 2, "facing": 0x04, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
            "status": status,
        }
        with patch.object(stream_agent, "state", return_value=state):
            obs = stream_agent._observation_text(status)
        assert "STALL TELEMETRY:" not in obs
        assert "Nearby untried discovered exits:" not in obs
