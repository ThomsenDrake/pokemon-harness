from __future__ import annotations

from typing import Any
from unittest.mock import patch

from harness.actions.battle import (
    BATTLE_ACTION_MENU_LEFT_X,
    BATTLE_ACTION_MENU_RIGHT_X,
    BATTLE_ACTION_MENU_Y,
    BIT_TRAINER_BATTLE,
    TEXT_BOX_MESSAGE,
    BattleController,
    BattleEnv,
)
from harness.actions.raw import (
    INTERACT_SETTLE_MAX_POLLS,
    INTERACT_SETTLE_STEP_FRAMES,
    PRESS_SETTLE_FRAMES,
)
from harness.config import HarnessConfig
from harness.examples.gym_agent import GymAgent
from harness.runtime.autoplay import BIT_FONT_LOADED, BIT_SCRIPTED_MOVEMENT_STATE, WINDOW_HIDDEN_Y


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


class _BattlePressSim:
    def __init__(
        self,
        *,
        control: str = "BATTLE",
        screen_text: str | None = None,
        menu: dict[str, Any] | None = None,
        in_battle: int = 2,
        battle: dict[str, Any] | None = None,
        top_menu_y: int | None = None,
        top_menu_x: int | None = None,
        menu_state: int | None = None,
        max_menu_item: int | None = None,
        text_state: int | None = None,
        frame: int | None = 1000,
        on_press: Any = None,
        on_wait: Any = None,
    ) -> None:
        self.control = control
        self.screen_text = screen_text
        self.menu = menu
        self.in_battle = in_battle
        self.battle = battle
        self.top_menu_y = top_menu_y
        self.top_menu_x = top_menu_x
        self.menu_state = menu_state
        self.max_menu_item = max_menu_item
        self.text_state = text_state
        self.frame = frame
        self.on_press = on_press
        self.on_wait = on_wait
        self.presses: list[str] = []
        self.waits: list[int] = []
        self.elapsed_after_press = 0

    def state(self) -> dict[str, Any]:
        pokemon: dict[str, Any] = {
            "x": 4,
            "y": 5,
            "facing": 0x04,
            "in_battle": self.in_battle,
            "font_loaded": 0 if self.control in {"OVERWORLD", "FREE"} else BIT_FONT_LOADED,
            "window_y": WINDOW_HIDDEN_Y if self.control in {"OVERWORLD", "FREE"} else 0x60,
        }
        if self.top_menu_y is not None:
            pokemon["top_menu_y"] = self.top_menu_y
        if self.top_menu_x is not None:
            pokemon["top_menu_x"] = self.top_menu_x
        if self.menu_state is not None:
            pokemon["menu_state"] = self.menu_state
        if self.max_menu_item is not None:
            pokemon["max_menu_item"] = self.max_menu_item
        if self.text_state is not None:
            pokemon["text_state"] = self.text_state
        status: dict[str, Any] = {
            "game_started": True,
            "map_id": 15,
            "map_name": "Route 24",
            "control": self.control,
            "screen_text": self.screen_text,
            "menu": self.menu,
            "battle": self.battle,
            "party": [],
            "badges": [],
            "money": 500,
            "exits": [],
            "connections": {},
        }
        payload: dict[str, Any] = {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": pokemon,
            "status": status,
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
                if self.frame is not None:
                    self.frame += frames
                if self.on_wait is not None:
                    self.on_wait(self, frames)


def _run_press(agent: GymAgent, game: _BattlePressSim, buttons: list[str]) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_press(buttons)


def _trainer_battle() -> dict[str, Any]:
    return {
        "kind": "trainer",
        "enemy_species": "Pidgey",
        "enemy_level": 14,
        "enemy_hp": 0,
        "enemy_max_hp": 36,
        "my": {"species": "Blastoise", "hp": 80, "max_hp": 80, "moves": []},
    }


def _wild_battle(my_hp: int = 40) -> dict[str, Any]:
    return {
        "kind": "wild",
        "enemy_species": "Bellsprout",
        "enemy_level": 13,
        "enemy_hp": 35,
        "enemy_max_hp": 35,
        "my": {"species": "Blastoise", "hp": my_hp, "max_hp": 80, "moves": []},
    }


def test_eval_press_settles_battle_text_mid_sentence_until_prompt() -> None:
    chunks = [
        "Enemy PIDGEY / fa",
        "Enemy PIDGEY / faint",
        "Enemy PIDGEY / fainted",
        "Enemy PIDGEY / fainted! ▼",
    ]

    for button in ("A", "B"):
        def on_press(game: _BattlePressSim, _btn: str) -> None:
            game.screen_text = chunks[0]

        def on_wait(game: _BattlePressSim, _frames: int) -> None:
            if game.elapsed_after_press > PRESS_SETTLE_FRAMES:
                idx = (game.elapsed_after_press - PRESS_SETTLE_FRAMES) // INTERACT_SETTLE_STEP_FRAMES
                game.screen_text = chunks[min(idx, len(chunks) - 1)]

        sim = _BattlePressSim(
            control="BATTLE",
            screen_text="Chonk used / WATER GUN! ▼",
            battle=_trainer_battle(),
            text_state=TEXT_BOX_MESSAGE,
            on_press=on_press,
            on_wait=on_wait,
        )
        res = _run_press(_make_agent(HarnessConfig.eval_preset()), sim, [button])
        assert sim.presses == [button]
        assert res["pressed"] == [button]
        assert sim.screen_text == "Enemy PIDGEY / fainted! ▼"
        assert sim.waits == [PRESS_SETTLE_FRAMES, 10, 10, 10]


def test_eval_press_battle_settle_stops_on_live_menu_overworld_stable_and_budget() -> None:
    def on_press_to_menu(game: _BattlePressSim, _btn: str) -> None:
        game.screen_text = "Go! Chonk"

    def on_wait_to_menu(game: _BattlePressSim, _frames: int) -> None:
        if game.elapsed_after_press >= 50:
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

    menu_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="BUG CATCHER / sent out WEEDLE! ▼",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
        on_press=on_press_to_menu,
        on_wait=on_wait_to_menu,
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), menu_sim, ["A"])
    assert menu_sim.presses == ["A"]
    assert menu_sim.menu is not None and menu_sim.menu["kind"] == "battle_action"
    assert menu_sim.waits == [PRESS_SETTLE_FRAMES, 10, 10]

    def on_press_to_ow(game: _BattlePressSim, _btn: str) -> None:
        game.screen_text = "Chonk got / ₽120 for winning!"

    def on_wait_to_ow(game: _BattlePressSim, _frames: int) -> None:
        if game.elapsed_after_press >= 50:
            game.control = "OVERWORLD"
            game.in_battle = 0
            game.battle = None
            game.screen_text = None

    ow_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="BUG CATCHER / was defeated! ▼",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
        on_press=on_press_to_ow,
        on_wait=on_wait_to_ow,
    )
    ow_res = _run_press(_make_agent(HarnessConfig.eval_preset()), ow_sim, ["A"])
    assert ow_sim.presses == ["A"]
    assert ow_res["in_battle"] is False
    assert ow_sim.control == "OVERWORLD"
    assert ow_sim.waits == [PRESS_SETTLE_FRAMES, 10, 10]

    stable_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="Chonk gained / 54 EXP. Points!",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), stable_sim, ["A"])
    assert stable_sim.presses == ["A"]
    assert stable_sim.waits == [PRESS_SETTLE_FRAMES, 10, 10]

    tick_counter = {"n": 0}

    def on_wait_endless(game: _BattlePressSim, _frames: int) -> None:
        tick_counter["n"] += 1
        game.screen_text = f"Scrolling text {tick_counter['n']}"

    budget_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="Scrolling text 0",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
        on_wait=on_wait_endless,
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), budget_sim, ["A"])
    assert budget_sim.presses == ["A"]
    assert len(budget_sim.waits) == 1 + INTERACT_SETTLE_MAX_POLLS


def test_eval_press_battle_settle_ignores_stale_wram_menu_bytes() -> None:
    chunks = ["BUG CAT", "BUG CATCHER / wants", "BUG CATCHER / wants to fight! ▼"]

    for text_state in (TEXT_BOX_MESSAGE, None):
        def on_press(game: _BattlePressSim, _btn: str) -> None:
            game.screen_text = chunks[0]

        def on_wait(game: _BattlePressSim, _frames: int) -> None:
            if game.elapsed_after_press > PRESS_SETTLE_FRAMES:
                idx = (game.elapsed_after_press - PRESS_SETTLE_FRAMES) // INTERACT_SETTLE_STEP_FRAMES
                game.screen_text = chunks[min(idx, len(chunks) - 1)]

        sim = _BattlePressSim(
            control="BATTLE",
            screen_text="Intro ▼",
            battle=_trainer_battle(),
            menu=None,
            top_menu_y=BATTLE_ACTION_MENU_Y,
            top_menu_x=BATTLE_ACTION_MENU_LEFT_X,
            menu_state=0,
            max_menu_item=1,
            text_state=text_state,
            on_press=on_press,
            on_wait=on_wait,
        )
        _run_press(_make_agent(HarnessConfig.eval_preset()), sim, ["A"])
        assert sim.presses == ["A"]
        assert sim.screen_text == "BUG CATCHER / wants to fight! ▼"
        assert sim.waits == [PRESS_SETTLE_FRAMES, 10, 10]

    def on_press_chain(game: _BattlePressSim, _btn: str) -> None:
        game.screen_text = "Chonk used / WATER GUN!"

    def on_wait_chain(game: _BattlePressSim, _frames: int) -> None:
        if 40 <= game.elapsed_after_press < 80:
            game.screen_text = None
        elif game.elapsed_after_press == 80:
            game.screen_text = "It's super"
        elif game.elapsed_after_press >= 90:
            game.screen_text = "It's super / effective! ▼"

    chain_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="Prev ▼",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
        on_press=on_press_chain,
        on_wait=on_wait_chain,
    )
    _run_press(_make_agent(HarnessConfig.eval_preset()), chain_sim, ["A"])
    assert chain_sim.presses == ["A"]
    assert chain_sim.screen_text == "It's super / effective! ▼"


def test_eval_press_directional_menu_navigation_burns_no_extra_wait_frames() -> None:
    for direction in ("UP", "DOWN", "LEFT", "RIGHT"):
        sim_with_menu = _BattlePressSim(
            control="BATTLE",
            screen_text="▶FIGHT PKMN / ITEM RUN",
            menu={
                "kind": "battle_action",
                "cursor": 0,
                "selected": "FIGHT",
                "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
            },
            battle=_trainer_battle(),
            top_menu_y=BATTLE_ACTION_MENU_Y,
            top_menu_x=BATTLE_ACTION_MENU_LEFT_X,
            menu_state=0,
            max_menu_item=1,
        )
        _run_press(_make_agent(HarnessConfig.eval_preset()), sim_with_menu, [direction])
        assert sim_with_menu.presses == [direction]
        assert sim_with_menu.waits == [PRESS_SETTLE_FRAMES]

        sim_bare_wram = _BattlePressSim(
            control="BATTLE",
            screen_text="FIGHT PKMN / ITEM RUN",
            menu=None,
            battle=_trainer_battle(),
            top_menu_y=BATTLE_ACTION_MENU_Y,
            top_menu_x=BATTLE_ACTION_MENU_LEFT_X,
            menu_state=0,
            max_menu_item=1,
        )
        _run_press(_make_agent(HarnessConfig.eval_preset()), sim_bare_wram, [direction])
        assert sim_bare_wram.presses == [direction]
        assert sim_bare_wram.waits == [PRESS_SETTLE_FRAMES]


def test_eval_press_preserves_dialogue_closed_guard() -> None:
    def close_on_first_a(game: _BattlePressSim, button: str) -> None:
        if button == "A":
            if game.control == "DIALOGUE":
                game.control = "OVERWORLD"
                game.screen_text = None
            else:
                game.control = "DIALOGUE"
                game.screen_text = "Reopened!"

    sim = _BattlePressSim(
        control="DIALOGUE",
        screen_text="All healed! ▼",
        in_battle=0,
        battle=None,
        on_press=close_on_first_a,
    )
    res = _run_press(_make_agent(HarnessConfig.eval_preset()), sim, ["A", "A"])
    assert sim.presses == ["A"]
    assert res["pressed"] == ["A"]
    assert res["stopped_reason"] == "dialogue_closed"
    assert sim.control == "OVERWORLD"


def test_stream_preset_battle_and_dialogue_press_untouched() -> None:
    def on_press(game: _BattlePressSim, _btn: str) -> None:
        game.screen_text = "BUG CAT"

    def on_wait(game: _BattlePressSim, _frames: int) -> None:
        if game.elapsed_after_press >= 50:
            game.screen_text = "BUG CATCHER / sent out WEEDLE! ▼"

    battle_sim = _BattlePressSim(
        control="BATTLE",
        screen_text="Prev ▼",
        battle=_trainer_battle(),
        text_state=TEXT_BOX_MESSAGE,
        on_press=on_press,
        on_wait=on_wait,
    )
    _run_press(_make_agent(HarnessConfig.stream_preset()), battle_sim, ["A"])
    assert battle_sim.presses == ["A"]
    assert battle_sim.waits == [PRESS_SETTLE_FRAMES]
    assert battle_sim.screen_text == "BUG CAT"

    dialogue_sim = _BattlePressSim(
        control="DIALOGUE",
        screen_text="Prev ▼",
        in_battle=0,
        battle=None,
        on_press=on_press,
        on_wait=on_wait,
    )
    _run_press(_make_agent(HarnessConfig.stream_preset()), dialogue_sim, ["A"])
    assert dialogue_sim.presses == ["A"]
    assert dialogue_sim.waits == [PRESS_SETTLE_FRAMES]
    assert dialogue_sim.screen_text == "BUG CAT"


def _pocket_status(
    *,
    control: str = "OVERWORLD",
    screen_text: str | None = None,
    menu: dict[str, Any] | None = None,
    battle: dict[str, Any] | None = None,
    impassable: list[list[int]] | None = None,
    cut_trees: list[list[int]] | None = None,
    objects: list[dict[str, Any]] | None = None,
    bg_objects: list[dict[str, Any]] | None = None,
    exits: list[dict[str, Any]] | None = None,
    connections: dict[str, str] | None = None,
    hops: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    collision: dict[str, Any] = {
        "width": 10,
        "height": 8,
        "impassable": impassable if impassable is not None else [[5, y] for y in range(8)],
        "hops": hops or [],
    }
    if cut_trees is not None:
        collision["cut_trees"] = cut_trees
    status: dict[str, Any] = {
        "game_started": True,
        "battle": battle,
        "map_id": 61,
        "map_name": "Mt Moon B2F",
        "control": control,
        "screen_text": screen_text,
        "menu": menu,
        "party": [],
        "badges": [],
        "money": 0,
        "objects": objects or [],
        "bg_objects": bg_objects or [],
        "exits": exits
        if exits is not None
        else [
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 8, "y": 2, "to": "Mt Moon B1F"},
            {"x": 8, "y": 6, "to": "Mt Moon B1F"},
        ],
        "connections": connections or {},
        "collision": collision,
    }
    return status


def _overworld_pokemon(x: int = 2, y: int = 3, **extra: Any) -> dict[str, Any]:
    pk: dict[str, Any] = {
        "x": x,
        "y": y,
        "facing": 0x04,
        "in_battle": 0,
        "font_loaded": 0,
        "window_y": WINDOW_HIDDEN_Y,
        "walk_counter": 0,
        "joy_ignore": 0,
        "status_flags3": 0,
        "status_flags5": 0,
        "status_flags6": 0,
        "status_flags7": 0,
        "movement_flags": 0,
    }
    pk.update(extra)
    return pk


def test_area_exits_suppressed_outside_overworld() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )

    ow_status = _pocket_status(control="OVERWORLD")
    ow_state = {"pokemon": _overworld_pokemon(), "status": ow_status}
    with patch.object(agent, "state", return_value=ow_state):
        ow_obs = agent._observation_text(ow_status)
    assert "AREA EXITS: only 1 reachable exit from here: (2,2)" in ow_obs

    non_overworld_cases = [
        (
            _pocket_status(
                control="DIALOGUE", screen_text="Chonk got the / HELIX FOSSIL!"
            ),
            _overworld_pokemon(font_loaded=BIT_FONT_LOADED, window_y=0x60),
        ),
        (
            _pocket_status(
                control="MENU",
                menu={"kind": "start", "cursor": 0, "selected": "POKéDEX", "items": ["POKéDEX"]},
            ),
            _overworld_pokemon(font_loaded=BIT_FONT_LOADED, window_y=0x00),
        ),
        (
            _pocket_status(control="BATTLE", battle=_wild_battle()),
            _overworld_pokemon(in_battle=1),
        ),
        (
            _pocket_status(control="OVERWORLD"),
            _overworld_pokemon(walk_counter=4),
        ),
        (
            _pocket_status(control="OVERWORLD"),
            _overworld_pokemon(status_flags5=BIT_SCRIPTED_MOVEMENT_STATE),
        ),
    ]
    for st, pk in non_overworld_cases:
        with patch.object(agent, "state", return_value={"pokemon": pk, "status": st}):
            obs = agent._observation_text(st)
        assert "AREA EXITS:" not in obs


def test_area_exits_not_emitted_when_corridor_blocked_by_object_or_fossil() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 21, 17, "Mt Moon B1F", inferred_return=True
    )
    corridor_walls = [[5, y] for y in range(8) if y != 3] + [[8, y] for y in range(8)]
    fossil_obj = {
        "x": 5,
        "y": 3,
        "slot": 6,
        "sprite_name": "fossil",
        "stationary": True,
    }
    agent._world_memory.record_object_blocker(61, 5, 3, fossil_obj)
    status = _pocket_status(
        control="OVERWORLD",
        impassable=corridor_walls,
        objects=[fossil_obj],
        exits=[
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 6, "y": 3, "to": "Mt Moon B1F"},
            {"x": 9, "y": 2, "to": "Mt Moon B1F"},
            {"x": 9, "y": 6, "to": "Mt Moon B1F"},
        ],
    )
    state = {"pokemon": _overworld_pokemon(x=4, y=3), "status": status}
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(status)
    assert "AREA EXITS:" not in obs


def test_area_exits_not_emitted_when_exit_or_connection_behind_cuttable_tree() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )
    rock_with_tree = [[5, y] for y in range(8)]
    exit_tree_status = _pocket_status(
        control="OVERWORLD",
        impassable=rock_with_tree,
        cut_trees=[[5, 3]],
        exits=[
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 7, "y": 3, "to": "Mt Moon B1F"},
        ],
    )
    with patch.object(
        agent, "state", return_value={"pokemon": _overworld_pokemon(), "status": exit_tree_status}
    ):
        obs = agent._observation_text(exit_tree_status)
    assert "AREA EXITS:" not in obs

    conn_walls = [[x, 5] for x in range(10)]
    conn_tree_status = _pocket_status(
        control="OVERWORLD",
        impassable=conn_walls,
        cut_trees=[[4, 5]],
        exits=[{"x": 2, "y": 2, "to": "Route 2 House"}],
        connections={"south": "Viridian City"},
    )
    with patch.object(
        agent, "state", return_value={"pokemon": _overworld_pokemon(), "status": conn_tree_status}
    ):
        obs_conn = agent._observation_text(conn_tree_status)
    assert "AREA EXITS:" not in obs_conn


def test_area_exits_still_emitted_for_true_rock_separated_dead_end_pocket() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    agent._world_memory.record_warp(
        61, 2, 2, 60, 13, 27, "Mt Moon B1F", inferred_return=True
    )
    unrelated_npc = {
        "x": 2,
        "y": 5,
        "slot": 2,
        "sprite_name": "rocket",
        "stationary": True,
    }
    agent._world_memory.record_object_blocker(61, 2, 5, unrelated_npc)
    status = _pocket_status(
        control="OVERWORLD",
        impassable=[[5, y] for y in range(8)] + [[1, 6]],
        cut_trees=[[1, 6]],
        objects=[unrelated_npc],
        exits=[
            {"x": 2, "y": 2, "to": "Mt Moon B1F"},
            {"x": 8, "y": 2, "to": "Mt Moon B1F"},
            {"x": 8, "y": 6, "to": "Mt Moon B1F"},
        ],
    )
    with patch.object(
        agent, "state", return_value={"pokemon": _overworld_pokemon(), "status": status}
    ):
        obs = agent._observation_text(status)
    assert (
        "AREA EXITS: only 1 reachable exit from here: (2,2) "
        "(leads back to Mt Moon B1F (13,27); arrived from here); "
        "2 other exits on this map are in disconnected areas."
        in obs
    )


class _Gen1WildRunSim:
    def __init__(
        self,
        *,
        start_phase: str = "action_menu",
        fail_attempts: int = 0,
        ignore_first_dismiss_a: bool = False,
        faint_on_fail: bool = False,
        blackout_on_fail: bool = False,
    ) -> None:
        self.phase = start_phase
        self.fail_attempts = fail_attempts
        self.ignore_first_dismiss_a = ignore_first_dismiss_a
        self.faint_on_fail = faint_on_fail
        self.blackout_on_fail = blackout_on_fail
        self.in_battle = True
        self.control = "BATTLE"
        self.screen_text: str | None = (
            "Wild BELLSPROUT / appeared! ▼" if start_phase == "intro" else None
        )
        self.menu: dict[str, Any] | None = (
            {"kind": "battle_action", "cursor": 0, "selected": "FIGHT", "items": ["FIGHT", "PKMN", "ITEM", "RUN"]}
            if start_phase == "action_menu"
            else None
        )
        self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
        self.top_menu_y = BATTLE_ACTION_MENU_Y
        self.menu_state = 0
        self.max_menu_item = 1
        self.text_state = TEXT_BOX_MESSAGE if start_phase == "intro" else 0
        self.my_hp = 40
        self.battle_result = 0
        self.frame = 500
        self.fade_frames_left = 0
        self.print_stage = 0
        self.run_tries = 0
        self.dismiss_a_count = 0
        self.presses: list[str] = []
        self.overworld_presses: list[str] = []

    def state(self) -> dict[str, Any]:
        battle = _wild_battle(my_hp=self.my_hp) if self.in_battle else None
        party = [
            {
                "slot": 1,
                "species": "Blastoise",
                "nickname": "Chonk",
                "level": 36,
                "hp": self.my_hp,
                "max_hp": 80,
            },
            {
                "slot": 2,
                "species": "Pidgey",
                "nickname": "Pidgey",
                "level": 10,
                "hp": 0 if self.blackout_on_fail and self.my_hp == 0 else 25,
                "max_hp": 25,
            },
        ]
        return {
            "frame": self.frame,
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": {
                "x": 10,
                "y": 10,
                "in_battle": 1 if self.in_battle else 0,
                "top_menu_x": self.top_menu_x,
                "top_menu_y": self.top_menu_y,
                "menu_state": self.menu_state,
                "max_menu_item": self.max_menu_item,
                "text_state": self.text_state,
                "font_loaded": BIT_FONT_LOADED if self.in_battle else 0,
                "window_y": 0x60 if self.in_battle else WINDOW_HIDDEN_Y,
            },
            "status": {
                "game_started": True,
                "map_id": 17,
                "map_name": "Route 6",
                "money": 1000,
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": battle,
                "battle_result": self.battle_result,
                "party": party,
                "badges": [],
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if not self.in_battle:
            self.overworld_presses.append(button)
            return
        if self.phase == "intro":
            if button == "A":
                self.phase = "action_menu"
                self.text_state = 0
                self.screen_text = None
                self.menu = {
                    "kind": "battle_action",
                    "cursor": 0,
                    "selected": "FIGHT",
                    "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
                }
            return
        if self.phase == "action_menu":
            if button == "RIGHT":
                self.top_menu_x = BATTLE_ACTION_MENU_RIGHT_X
            elif button == "LEFT":
                self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            elif button == "DOWN":
                self.menu_state = 1
            elif button == "UP":
                self.menu_state = 0
            elif (
                button == "A"
                and self.top_menu_x == BATTLE_ACTION_MENU_RIGHT_X
                and self.menu_state == 1
            ):
                self.run_tries += 1
                self.menu = None
                self.text_state = TEXT_BOX_MESSAGE
                if self.run_tries <= self.fail_attempts:
                    self.phase = "cant_escape"
                    self.screen_text = "Can't"
                    self.print_stage = 0
                else:
                    self.phase = "got_away"
                    self.screen_text = "Got away"
                    self.print_stage = 0
            return
        if self.phase == "got_away" and button == "A":
            self.dismiss_a_count += 1
            if self.ignore_first_dismiss_a and self.dismiss_a_count == 1:
                return
            self.phase = "fade_out"
            self.screen_text = None
            self.fade_frames_left = 45
            return
        if self.phase == "cant_escape" and button == "A":
            self.phase = "enemy_attack"
            self.screen_text = "Wild BELLSPROUT / used VINE WHIP!"
            return
        if self.phase == "enemy_attack" and button == "A":
            if self.blackout_on_fail:
                self.my_hp = 0
                self.in_battle = False
                self.control = "OVERWORLD"
                self.screen_text = None
                self.text_state = 0
                self.phase = "ended"
            elif self.faint_on_fail:
                self.my_hp = 0
                self.phase = "faint_switch"
                self.top_menu_y = 0x01
                self.top_menu_x = 0x00
                self.text_state = 0
                self.screen_text = None
            else:
                self.phase = "action_menu"
                self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
                self.menu_state = 0
                self.text_state = 0
                self.screen_text = None
                self.menu = {
                    "kind": "battle_action",
                    "cursor": 0,
                    "selected": "FIGHT",
                    "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
                }

    def sequence(self, steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") != "wait":
                continue
            frames = int(step.get("frames") or 0)
            self.frame += frames
            if self.phase == "got_away":
                self.print_stage += frames
                if self.print_stage >= 30:
                    self.screen_text = "Got away safely!"
            elif self.phase == "cant_escape":
                self.print_stage += frames
                if self.print_stage >= 30:
                    self.screen_text = "Can't escape!"
            elif self.phase == "fade_out":
                self.fade_frames_left -= frames
                if self.fade_frames_left <= 0:
                    self.in_battle = False
                    self.battle_result = 2
                    self.control = "OVERWORLD"
                    self.screen_text = None
                    self.text_state = 0
                    self.phase = "ended"


def _ctrl_for_sim(sim: _Gen1WildRunSim) -> BattleController:
    return BattleController(
        BattleEnv(
            state=sim.state,
            status=lambda: sim.state()["status"],
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
        )
    )


def test_run_away_settles_got_away_safely_to_overworld_in_one_turn() -> None:
    sim = _Gen1WildRunSim(start_phase="action_menu")
    ctrl = _ctrl_for_sim(sim)
    res = ctrl.run_away()
    assert res == {"attempts": 1, "escaped": True, "outcome": "escaped"}
    assert ctrl.run_confirmed is True
    assert sim.in_battle is False
    assert sim.control == "OVERWORLD"
    assert sim.screen_text is None
    assert sim.overworld_presses == []


def test_run_away_handles_intro_text_and_sfx_ignored_first_dismiss_a() -> None:
    sim = _Gen1WildRunSim(start_phase="intro", ignore_first_dismiss_a=True)
    ctrl = _ctrl_for_sim(sim)
    res = ctrl.run_away()
    assert res == {"attempts": 1, "escaped": True, "outcome": "escaped"}
    assert sim.in_battle is False
    assert sim.control == "OVERWORLD"
    assert sim.dismiss_a_count == 2
    assert sim.overworld_presses == []


def test_run_away_handles_cant_escape_and_enemy_turn_cleanly() -> None:
    always_fail = _Gen1WildRunSim(fail_attempts=5)
    fail_ctrl = _ctrl_for_sim(always_fail)
    fail_res = fail_ctrl.run_away()
    assert fail_res == {"attempts": 3, "escaped": False}
    assert always_fail.in_battle is True
    assert always_fail.phase == "action_menu"

    retry_succeed = _Gen1WildRunSim(fail_attempts=1)
    retry_ctrl = _ctrl_for_sim(retry_succeed)
    retry_res = retry_ctrl.run_away()
    assert retry_res == {"attempts": 2, "escaped": True, "outcome": "escaped"}
    assert retry_succeed.in_battle is False
    assert retry_succeed.overworld_presses == []

    faint_sim = _Gen1WildRunSim(fail_attempts=5, faint_on_fail=True)
    faint_res = _ctrl_for_sim(faint_sim).run_away()
    assert faint_res == {"attempts": 1, "escaped": False}
    assert faint_sim.phase == "faint_switch"

    blackout_sim = _Gen1WildRunSim(fail_attempts=5, blackout_on_fail=True)
    blackout_res = _ctrl_for_sim(blackout_sim).run_away()
    assert blackout_res == {"attempts": 1, "escaped": False, "outcome": "blackout"}


def test_run_away_preserves_out_of_battle_and_trainer_guards() -> None:
    oob_state: dict[str, Any] = {
        "rom": {"filename": "pokeblue.gb"},
        "pokemon": {"in_battle": 0},
        "status": {"battle": None, "party": []},
    }
    oob_presses: list[str] = []
    oob_ctrl = BattleController(
        BattleEnv(
            state=lambda: oob_state,
            status=lambda: oob_state["status"],
            press=oob_presses.append,
            sequence=lambda _s: None,
            should_stop=lambda: False,
        )
    )
    assert oob_ctrl.run_away() == {"error": "not in battle"}
    assert oob_presses == []

    for pokemon_flags in (
        {"in_battle": 2},
        {"in_battle": 1, "status_flags7": BIT_TRAINER_BATTLE},
    ):
        trainer_state: dict[str, Any] = {
            "rom": {"filename": "pokeblue.gb"},
            "pokemon": pokemon_flags,
            "status": {"battle": _wild_battle(), "party": []},
        }
        trainer_presses: list[str] = []
        trainer_ctrl = BattleController(
            BattleEnv(
                state=lambda st=trainer_state: st,
                status=lambda st=trainer_state: st["status"],
                press=trainer_presses.append,
                sequence=lambda _s: None,
                should_stop=lambda: False,
            )
        )
        res = trainer_ctrl.run_away()
        assert "trainer" in str(res.get("error", ""))
        assert trainer_presses == []


def test_run_away_no_a_press_when_stale_got_away_safely_persists_after_in_battle_zero() -> None:
    class _StaleTilemapEscapeSim:
        def __init__(self, *, drop_battle_immediately_on_run_a: bool) -> None:
            self.drop_battle_immediately_on_run_a = drop_battle_immediately_on_run_a
            self.phase = "action_menu"
            self.in_battle = True
            self.control = "BATTLE"
            self.screen_text: str | None = None
            self.font_loaded = BIT_FONT_LOADED
            self.window_y = 0x60
            self.top_menu_x = BATTLE_ACTION_MENU_LEFT_X
            self.top_menu_y = BATTLE_ACTION_MENU_Y
            self.menu_state = 0
            self.max_menu_item = 1
            self.text_state = 0
            self.battle_result = 0
            self.frame = 1000
            self.stale_frames_left = 0
            self.presses_after_battle_zero: list[str] = []

        def state(self) -> dict[str, Any]:
            return {
                "frame": self.frame,
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {
                    "x": 10,
                    "y": 10,
                    "in_battle": 1 if self.in_battle else 0,
                    "top_menu_x": self.top_menu_x,
                    "top_menu_y": self.top_menu_y,
                    "menu_state": self.menu_state,
                    "max_menu_item": self.max_menu_item,
                    "text_state": self.text_state,
                    "font_loaded": self.font_loaded,
                    "window_y": self.window_y,
                },
                "status": {
                    "game_started": True,
                    "map_id": 17,
                    "map_name": "Route 6",
                    "money": 1000,
                    "control": self.control,
                    "screen_text": self.screen_text,
                    "menu": (
                        {"kind": "battle_action", "cursor": 0, "selected": "FIGHT", "items": ["FIGHT", "PKMN", "ITEM", "RUN"]}
                        if self.phase == "action_menu"
                        else None
                    ),
                    "battle": _wild_battle() if self.in_battle else None,
                    "battle_result": self.battle_result,
                    "party": [
                        {
                            "slot": 1,
                            "species": "Blastoise",
                            "nickname": "Chonk",
                            "level": 36,
                            "hp": 40,
                            "max_hp": 80,
                        }
                    ],
                    "badges": [],
                },
            }

        def press(self, button: str) -> None:
            if not self.in_battle:
                self.presses_after_battle_zero.append(button)
                return
            if self.phase == "action_menu":
                if button == "RIGHT":
                    self.top_menu_x = BATTLE_ACTION_MENU_RIGHT_X
                elif button == "DOWN":
                    self.menu_state = 1
                elif (
                    button == "A"
                    and self.top_menu_x == BATTLE_ACTION_MENU_RIGHT_X
                    and self.menu_state == 1
                ):
                    self.text_state = TEXT_BOX_MESSAGE
                    self.screen_text = "Got away safely!"
                    if self.drop_battle_immediately_on_run_a:
                        self.in_battle = False
                        self.battle_result = 2
                        self.control = "DIALOGUE"
                        self.phase = "stale_tilemap"
                        self.stale_frames_left = 45
                    else:
                        self.phase = "got_away"
            elif self.phase == "got_away" and button == "A":
                self.in_battle = False
                self.battle_result = 2
                self.control = "DIALOGUE"
                self.font_loaded = BIT_FONT_LOADED
                self.window_y = 0x60
                self.screen_text = "Got away safely!"
                self.phase = "stale_tilemap"
                self.stale_frames_left = 45

        def sequence(self, steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if step.get("type") != "wait":
                    continue
                frames = int(step.get("frames") or 0)
                self.frame += frames
                if self.phase == "stale_tilemap":
                    self.stale_frames_left -= frames
                    if self.stale_frames_left <= 0:
                        self.control = "OVERWORLD"
                        self.font_loaded = 0
                        self.window_y = WINDOW_HIDDEN_Y
                        self.screen_text = None
                        self.text_state = 0
                        self.phase = "settled"

    for drop_immediately in (False, True):
        sim = _StaleTilemapEscapeSim(
            drop_battle_immediately_on_run_a=drop_immediately
        )
        ctrl = BattleController(
            BattleEnv(
                state=sim.state,
                status=lambda s=sim: s.state()["status"],
                press=sim.press,
                sequence=sim.sequence,
                should_stop=lambda: False,
            )
        )
        res = ctrl.run_away()
        assert res == {"attempts": 1, "escaped": True, "outcome": "escaped"}
        assert sim.presses_after_battle_zero == []
        assert sim.phase == "settled"
        assert sim.control == "OVERWORLD"
        assert sim.screen_text is None
        assert sim.font_loaded == 0
        assert sim.window_y == WINDOW_HIDDEN_Y


def test_run_away_no_a_press_during_gen1_mid_fade_with_in_battle_zero() -> None:
    class _MidFadeBattleEndSim:
        def __init__(self, *, blackout: bool) -> None:
            self.blackout = blackout
            self.in_battle = True
            self.my_hp = 40
            self.control = "BATTLE"
            self.font_loaded = BIT_FONT_LOADED
            self.window_y = 0x60
            self.screen_text: str | None = ""
            self.battle_result = 0
            self.frame = 2000
            self.fade_frames_left = 0
            self.phase = "battle"
            self.presses_after_battle_zero: list[str] = []

        def state(self) -> dict[str, Any]:
            return {
                "frame": self.frame,
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {
                    "x": 4,
                    "y": 3,
                    "in_battle": 1 if self.in_battle else 0,
                    "font_loaded": self.font_loaded,
                    "window_y": self.window_y,
                },
                "status": {
                    "game_started": True,
                    "map_id": 41 if (self.blackout and not self.in_battle) else 17,
                    "map_name": "Vermilion Pokecenter" if (self.blackout and not self.in_battle) else "Route 6",
                    "money": 500 if (self.blackout and not self.in_battle) else 1000,
                    "control": self.control,
                    "screen_text": self.screen_text,
                    "menu": None,
                    "battle": _wild_battle(my_hp=self.my_hp) if self.in_battle else None,
                    "battle_result": self.battle_result,
                    "party": [
                        {
                            "slot": 1,
                            "species": "Blastoise",
                            "nickname": "Chonk",
                            "level": 36,
                            "hp": self.my_hp,
                            "max_hp": 80,
                        }
                    ],
                    "badges": [],
                },
            }

        def press(self, button: str) -> None:
            if not self.in_battle:
                self.presses_after_battle_zero.append(button)
                return
            if button == "A":
                self.in_battle = False
                self.screen_text = ""
                self.control = "DIALOGUE"
                self.font_loaded = BIT_FONT_LOADED
                self.window_y = 0x60
                self.phase = "mid_fade"
                self.fade_frames_left = 45
                if self.blackout:
                    self.my_hp = 0
                else:
                    self.battle_result = 2

        def sequence(self, steps: list[dict[str, Any]]) -> None:
            for step in steps:
                if step.get("type") != "wait":
                    continue
                frames = int(step.get("frames") or 0)
                self.frame += frames
                if self.phase == "mid_fade":
                    self.fade_frames_left -= frames
                    if self.fade_frames_left <= 0:
                        self.control = "OVERWORLD"
                        self.font_loaded = 0
                        self.window_y = WINDOW_HIDDEN_Y
                        self.screen_text = None
                        self.phase = "settled"

    for blackout, expected_escaped, expected_outcome in (
        (False, True, "escaped"),
        (True, False, "blackout"),
    ):
        sim = _MidFadeBattleEndSim(blackout=blackout)
        ctrl = BattleController(
            BattleEnv(
                state=sim.state,
                status=lambda s=sim: s.state()["status"],
                press=sim.press,
                sequence=sim.sequence,
                should_stop=lambda: False,
            )
        )
        res = ctrl.run_away()
        assert res == {
            "attempts": 1,
            "escaped": expected_escaped,
            "outcome": expected_outcome,
        }
        assert sim.presses_after_battle_zero == []
        assert sim.phase == "settled"
        assert sim.control == "OVERWORLD"
        assert sim.font_loaded == 0
        assert sim.window_y == WINDOW_HIDDEN_Y


def test_run_away_no_a_press_on_unlabeled_gen1_rom_after_in_battle_zero() -> None:
    class _UnlabeledGen1RunSim:
        def __init__(self) -> None:
            self.in_battle = True
            self.presses_after_battle_zero: list[str] = []

        def state(self) -> dict[str, Any]:
            return {
                "rom": {"filename": "pokeblue.gb"},
                "pokemon": {"in_battle": 1 if self.in_battle else 0},
                "status": {
                    "map_id": 17,
                    "money": 1000,
                    "battle": _wild_battle() if self.in_battle else None,
                    "battle_result": 2 if not self.in_battle else 0,
                    "party": [
                        {
                            "slot": 1,
                            "species": "Blastoise",
                            "nickname": "Chonk",
                            "level": 36,
                            "hp": 40,
                            "max_hp": 80,
                        }
                    ],
                },
            }

        def press(self, button: str) -> None:
            if not self.in_battle:
                self.presses_after_battle_zero.append(button)
                return
            if button == "A":
                self.in_battle = False

        def sequence(self, _steps: list[dict[str, Any]]) -> None:
            return None

    sim = _UnlabeledGen1RunSim()
    ctrl = BattleController(
        BattleEnv(
            state=sim.state,
            status=lambda: sim.state()["status"],
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
        )
    )
    res = ctrl.run_away()
    assert res == {"attempts": 1, "escaped": True, "outcome": "escaped"}
    assert sim.presses_after_battle_zero == []


