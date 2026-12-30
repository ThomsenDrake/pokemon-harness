from __future__ import annotations

import json
from types import SimpleNamespace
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
    BATTLE_ACTION_MENU_RIGHT_X,
    BATTLE_ACTION_MENU_Y,
    BATTLE_ITEM_MENU_X,
    BATTLE_ITEM_MENU_Y,
    BATTLE_MOVE_MENU_X,
    BATTLE_MOVE_MENU_Y,
    BATTLE_PARTY_MENU_X,
    BATTLE_PARTY_MENU_Y,
    BIT_TRAINER_BATTLE,
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
    SEMANTIC_TOOL_NAMES,
    TEXT_BOX_MESSAGE,
    TEXT_BOX_TWO_OPTION,
    TOOLS,
    BattleController,
    BattleEnv,
    RawActionController,
    RawActionEnv,
    cut_tree_tile,
    normalize_item_name,
    parse_text_tool_call,
    parse_text_tool_calls,
    system_prompt_for_config,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMResponse
from harness.runtime.loop import PokemonRunner
from tests.test_goto_collision import GridGame
from tests.test_gym_agent import make_agent
from tests.test_object_blockers import SpriteGrid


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


def _build_single_block_collision(tileset: int, tile_id: int, *, passable: set[int]) -> dict[str, Any]:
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
    rom[(0x05, 0x4000 + 1 * 4 + 2)] = tile_id
    for idx, val in enumerate(sorted(passable)):
        rom[(0x05, 0x4100 + idx)] = val
    rom[(0x05, 0x4100 + len(passable))] = 0xFF
    result = read_collision_gen1(
        _collision_symbols(),
        lambda addr: wram.get(addr, 0),
        lambda bank, addr: rom.get((bank, addr), 0xFF),
    )
    assert result is not None
    return result


def test_read_collision_gen1_identifies_overworld_and_gym_cut_trees() -> None:
    overworld = _build_single_block_collision(OVERWORLD_TILESET, 0x3D, passable={0x01})
    assert [1, 0] in overworld["impassable"]
    assert overworld["cut_trees"] == [[1, 0]]

    gym = _build_single_block_collision(GYM_TILESET, 0x50, passable={0x01})
    assert [1, 0] in gym["impassable"]
    assert gym["cut_trees"] == [[1, 0]]

    passable_tree = _build_single_block_collision(OVERWORLD_TILESET, 0x3D, passable={0x01, 0x3D})
    assert passable_tree["cut_trees"] == []

    other_tileset = _build_single_block_collision(0x03, 0x3D, passable={0x01})
    assert other_tileset["cut_trees"] == []


class _CutTreeGridGame(GridGame):
    def __init__(
        self,
        width: int,
        height: int,
        start: tuple[int, int],
        *,
        blocked: set[tuple[int, int]],
        cut_trees: set[tuple[int, int]] | None = None,
        bg_objects: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(width, height, start, blocked=blocked)
        self.cut_trees = set(cut_trees or ())
        self.bg_objects = list(bg_objects or [])

    def state(self) -> dict[str, Any]:
        payload = super().state()
        payload["status"]["collision"]["cut_trees"] = [
            [x, y] for x, y in sorted(self.cut_trees)
        ]
        if self.bg_objects:
            payload["status"]["bg_objects"] = list(self.bg_objects)
        return payload


def _run_goto(agent: GymAgent, game: GridGame, tx: int, ty: int) -> dict[str, Any]:
    with (
        patch.object(agent, "state", side_effect=game.state),
        patch.object(agent, "press", side_effect=game.press),
        patch.object(agent, "sequence", side_effect=game.sequence),
    ):
        return agent._tool_goto(tx, ty)


def test_goto_cut_tree_omits_press_a_nudge_while_preserving_other_targets() -> None:
    tree_game = _CutTreeGridGame(
        5, 5, start=(2, 4), blocked={(2, 2)}, cut_trees={(2, 2)}
    )
    tree_res = _run_goto(make_agent(), tree_game, 2, 2)
    assert tree_res["arrived_adjacent"] is True
    assert tree_res["facing_target"] is True
    assert tree_res["cut_tree"] is True
    assert "press A" not in tree_res["message"]
    assert "cuttable tree at (2,2)" in tree_res["message"]
    assert "CUT" in tree_res["message"]

    bg_bush_game = _CutTreeGridGame(
        5,
        5,
        start=(2, 4),
        blocked={(2, 2)},
        bg_objects=[{"x": 2, "y": 2, "kind": "bush"}],
    )
    bush_res = _run_goto(make_agent(), bg_bush_game, 2, 2)
    assert bush_res["cut_tree"] is True
    assert "press A" not in bush_res["message"]
    assert cut_tree_tile(bg_bush_game.state()["status"], 2, 2) is True

    sign_game = _CutTreeGridGame(
        5,
        5,
        start=(2, 4),
        blocked={(2, 2)},
        bg_objects=[{"x": 2, "y": 2, "kind": "sign"}],
    )
    sign_res = _run_goto(make_agent(), sign_game, 2, 2)
    assert sign_res.get("cut_tree") is None
    assert sign_res["message"] == "arrived adjacent and facing the target; press A to interact"

    npc_game = SpriteGrid(
        5, 5, start=(1, 2), objects=[{"x": 3, "y": 2, "stationary": True, "slot": 1}]
    )
    npc_res = _run_goto(make_agent(), npc_game, 3, 2)
    assert npc_res.get("cut_tree") is None
    assert npc_res["message"] == "arrived adjacent and facing the target; press A to interact"


class _FakeOverworldGame:
    def __init__(
        self,
        *,
        x: int = 3,
        y: int = 4,
        facing: int = 0x04,
        control: str = "OVERWORLD",
        battle: dict[str, Any] | None = None,
        screen_text: str | None = None,
        menu: dict[str, Any] | None = None,
        on_press_a: Any = None,
    ) -> None:
        self.x = x
        self.y = y
        self.map_id = 40
        self.map_name = "Oak's Lab"
        self.facing = facing
        self.control = control
        self.battle = battle
        self.screen_text = screen_text
        self.menu = menu
        self.on_press_a = on_press_a
        self.presses: list[str] = []
        self.objects = [{"slot": 1, "x": 3, "y": 3, "sprite_name": "Oak", "stationary": True}]

    def state(self) -> dict[str, Any]:
        facing_str = {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[self.facing]
        return {
            "pokemon": {
                "x": self.x,
                "y": self.y,
                "facing": self.facing,
                "in_battle": 1 if self.battle else 0,
                "font_loaded": 1 if self.control in {"DIALOGUE", "MENU"} else 0,
                "window_y": 0x60 if self.control in {"DIALOGUE", "MENU"} else 0x90,
                "party_count": 1,
            },
            "status": {
                "map_id": self.map_id,
                "map_name": self.map_name,
                "facing": facing_str,
                "in_front": "Oak at (3,3)" if (self.x, self.y, facing_str) == (3, 4, "UP") else f"tile ({self.x},{self.y})",
                "control": self.control,
                "screen_text": self.screen_text,
                "menu": self.menu,
                "battle": self.battle,
                "objects": list(self.objects),
                "party": [],
            },
        }

    def press(self, button: str) -> None:
        self.presses.append(button)
        if button == "A" and self.on_press_a is not None:
            self.on_press_a(self)

    def sequence(self, _steps: list[dict[str, Any]]) -> None:
        return None


def _make_raw_for_interact(
    game: _FakeOverworldGame, *, goto_fn: Any = None
) -> tuple[RawActionController, list[tuple[str, dict[str, Any]]]]:
    interactions: list[tuple[str, dict[str, Any]]] = []
    env = RawActionEnv(
        state=game.state,
        status=lambda: game.state()["status"],
        snapshot_status=lambda: dict(game.state()["status"]),
        position=lambda _st: (game.x, game.y),
        press=game.press,
        sequence=game.sequence,
        facing_direction=lambda: {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}[game.facing],
        overworld_movement_attempt=lambda: game.control == "OVERWORLD" and not game.battle,
        text_box_holds_control=lambda: game.control in {"DIALOGUE", "MENU"},
        forget_wall=lambda *_a: None,
        record_wall=lambda *_a: None,
        record_taken_warp=lambda *_a: None,
        record_tile_visit=lambda *_a: None,
        perception_snapshot=lambda: {
            "control": game.control,
            "screen_text": game.screen_text,
            "in_front": game.state()["status"]["in_front"],
        },
        update_interaction=lambda name, args, _b, _a: interactions.append((name, dict(args))),
        on_guidance_interaction=lambda *_a: None,
        tool_goto=goto_fn,
    )
    return RawActionController(env), interactions


def test_interact_without_coords_presses_a_once_and_returns_menu_and_text() -> None:
    def open_yes_no(game: _FakeOverworldGame) -> None:
        game.control = "MENU"
        game.screen_text = "Do you want SQUIRTLE?"
        game.menu = {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]}

    game = _FakeOverworldGame(on_press_a=open_yes_no)
    ctrl, interactions = _make_raw_for_interact(game)
    res = ctrl.tool_interact()
    assert res["ok"] is True
    assert game.presses == ["A"]
    assert res["pos"] == {"x": 3, "y": 4, "map": 40, "map_name": "Oak's Lab"}
    assert res["facing"] == "UP"
    assert res["in_front"] == "Oak at (3,3)"
    assert res["control"] == "MENU"
    assert res["screen_text"] == "Do you want SQUIRTLE?"
    assert res["menu"]["kind"] == "yes_no"
    assert "moved" not in res
    assert "goto_result" not in res
    assert interactions == [("press", {"buttons": ["A"]})]


def test_interact_with_coords_walks_adjacent_faces_and_presses_a() -> None:
    def on_a(game: _FakeOverworldGame) -> None:
        game.control = "DIALOGUE"
        game.screen_text = "OAK: Choose a Pokemon!"

    game = _FakeOverworldGame(x=3, y=6, facing=0x00, on_press_a=on_a)

    def fake_goto(tx: int, ty: int) -> dict[str, Any]:
        assert (tx, ty) == (3, 3)
        game.x, game.y, game.facing = 3, 4, 0x04
        return {
            "target": {"x": 3, "y": 3},
            "arrived": False,
            "arrived_adjacent": True,
            "facing_target": True,
            "entered_new_map": False,
            "in_battle": False,
        }

    ctrl, _ = _make_raw_for_interact(game, goto_fn=fake_goto)
    res = ctrl.tool_interact(3, 3)
    assert res["ok"] is True
    assert res["moved"] is True
    assert res["goto_result"]["arrived_adjacent"] is True
    assert res["control"] == "DIALOGUE"
    assert res["screen_text"] == "OAK: Choose a Pokemon!"
    assert game.presses == ["A"]


def test_interact_with_coords_aborts_without_pressing_a_on_interrupts_and_rejects_battle() -> None:
    battle_game = _FakeOverworldGame(battle={"kind": "wild", "enemy_species": "Pidgey"}, control="BATTLE")
    battle_ctrl, _ = _make_raw_for_interact(battle_game)
    battle_res = battle_ctrl.tool_interact()
    assert battle_res["ok"] is False
    assert "in battle" in battle_res["error"]
    assert battle_game.presses == []

    partial_game = _FakeOverworldGame()
    partial_ctrl, _ = _make_raw_for_interact(partial_game)
    partial_res = partial_ctrl.tool_interact(x=3)
    assert partial_res["ok"] is False
    assert partial_game.presses == []

    for label, goto_behavior in (
        (
            "battle",
            lambda g: (
                setattr(g, "battle", {"kind": "wild", "enemy_species": "Rattata"}),
                setattr(g, "control", "BATTLE"),
                {"arrived": False, "in_battle": True, "interrupted": "interrupted by wild battle"},
            )[-1],
        ),
        (
            "dialogue",
            lambda g: (
                setattr(g, "y", 5),
                setattr(g, "control", "DIALOGUE"),
                setattr(g, "screen_text", "Hey! Wait!"),
                {"arrived": False, "interrupted": "interrupted by dialogue"},
            )[-1],
        ),
        (
            "unreachable",
            lambda _g: {"arrived": False, "no_path": True, "message": "blocked"},
        ),
        (
            "warp",
            lambda g: (
                setattr(g, "map_id", 0),
                setattr(g, "map_name", "Pallet Town"),
                {"arrived": False, "entered_new_map": True},
            )[-1],
        ),
    ):
        game = _FakeOverworldGame(x=3, y=6)
        ctrl, _ = _make_raw_for_interact(game, goto_fn=lambda _x, _y, fn=goto_behavior, g=game: fn(g))
        res = ctrl.tool_interact(3, 3)
        assert res["ok"] is False, label
        assert "error" in res, label
        assert "goto_result" in res, label
        assert game.presses == [], f"pressed A unexpectedly on {label}"


class _FakeSemanticBattle:
    """Gen 1 battle simulator supporting action/move/party/SWITCH/bag/catch/heal flows."""

    def __init__(
        self,
        *,
        kind: str = "wild",
        start: str = "action",
        party: list[dict[str, Any]] | None = None,
        active_slot: int = 1,
        bag: list[dict[str, Any]] | None = None,
        direct_faint_sendout: bool = False,
        catch_succeeds: bool = True,
        item_no_effect: bool = False,
        screen_text: str | None = None,
        status_flags7: int = 0,
        end_battle_on_action: bool = False,
    ) -> None:
        self.kind = kind
        self.in_battle = 2 if kind == "trainer" else 1
        self.status_flags7 = status_flags7
        self.party: list[dict[str, Any]] = [
            dict(mon)
            for mon in (
                party
                or [
                    {"slot": 1, "species": "Squirtle", "nickname": "SQUIRTLE", "level": 8, "hp": 14, "max_hp": 26, "moves": [{"slot": 1, "name": "Tackle", "pp": 35}]},
                    {"slot": 2, "species": "Pidgey", "nickname": "PIDGEY", "level": 6, "hp": 20, "max_hp": 20, "moves": [{"slot": 1, "name": "Gust", "pp": 35}]},
                    {"slot": 3, "species": "Caterpie", "nickname": "CATERPIE", "level": 4, "hp": 0, "max_hp": 16, "moves": [{"slot": 1, "name": "Tackle", "pp": 35}]},
                ]
            )
        ]
        self.active_slot = active_slot
        self.bag: list[dict[str, Any]] = [
            dict(item)
            for item in (
                bag
                or [
                    {"id": 0x0B, "name": "Antidote", "quantity": 2, "key_item": False},
                    {"id": 0x14, "name": "Potion", "quantity": 3, "key_item": False},
                    {"id": 0x0C, "name": "Burn Heal", "quantity": 1, "key_item": False},
                    {"id": 0x0D, "name": "Ice Heal", "quantity": 1, "key_item": False},
                    {"id": 0x0E, "name": "Awakening", "quantity": 1, "key_item": False},
                    {"id": 0x04, "name": "Poke Ball", "quantity": 5, "key_item": False},
                ]
            )
        ]
        self.enemy_species = "Rattata"
        self.enemy_hp = 12
        self.enemy_max_hp = 12
        self.pokedex_owned = 3
        self.direct_faint_sendout = direct_faint_sendout
        self.catch_succeeds = catch_succeeds
        self.item_no_effect = item_no_effect
        self.end_battle_on_action = end_battle_on_action

        self.phase = start
        self.action_col = "left"
        self.action_cursor = 0
        self.party_cursor = 0
        self.switch_submenu_cursor = 0
        self.bag_scroll = 0
        self.bag_cursor = 0
        self.yes_no_cursor = 0
        self.pending_item: dict[str, Any] | None = None
        self.screen_text = screen_text
        self.text_steps: list[tuple[str, str]] = []
        self.presses: list[str] = []

    def _active_mon(self) -> dict[str, Any]:
        return self.party[self.active_slot - 1]

    def _visible_bag(self) -> list[str]:
        rows = [f"{item['name'].upper()} ×{item['quantity']}" for item in self.bag if item["quantity"] > 0]
        rows.append("CANCEL")
        return rows[self.bag_scroll : self.bag_scroll + 4]

    def state(self) -> dict[str, Any]:
        pokemon: dict[str, Any] = {
            "in_battle": self.in_battle,
            "player_mon_number": self.active_slot - 1,
            "status_flags7": self.status_flags7,
            "font_loaded": 1 if self.in_battle else 0,
            "window_y": 0x00 if self.in_battle else 0x90,
            "text_state": 0x0B,
            "top_menu_y": 0,
            "top_menu_x": 0,
            "menu_state": 0,
            "max_menu_item": 0,
            "menu_watched_keys": 0,
            "menu_exit_method": 0,
            "list_scroll_offset": self.bag_scroll,
            "list_menu_id": 0x03 if self.phase == "item" else 0,
            "party_count": len(self.party),
        }
        menu: dict[str, Any] | None = None
        if self.in_battle:
            if self.phase == "action":
                pokemon["top_menu_y"] = BATTLE_ACTION_MENU_Y
                pokemon["top_menu_x"] = (
                    BATTLE_ACTION_MENU_LEFT_X
                    if self.action_col == "left"
                    else BATTLE_ACTION_MENU_RIGHT_X
                )
                pokemon["menu_state"] = self.action_cursor
                pokemon["max_menu_item"] = 1
                idx = (0 if self.action_col == "left" else 1) + (self.action_cursor * 2)
                tokens = ["FIGHT", "PKMN", "ITEM", "RUN"]
                menu = {
                    "kind": "battle_action",
                    "cursor": idx,
                    "selected": tokens[idx],
                    "items": tokens,
                }
            elif self.phase == "moves":
                pokemon["top_menu_y"] = BATTLE_MOVE_MENU_Y
                pokemon["top_menu_x"] = BATTLE_MOVE_MENU_X
                pokemon["menu_state"] = 1
                pokemon["max_menu_item"] = 2
            elif self.phase in {"party", "faint_switch", "item_party"}:
                pokemon["top_menu_y"] = BATTLE_PARTY_MENU_Y
                pokemon["top_menu_x"] = BATTLE_PARTY_MENU_X
                pokemon["menu_state"] = self.party_cursor
                pokemon["max_menu_item"] = len(self.party) - 1
                names = [m["nickname"] for m in self.party]
                menu = {
                    "kind": "party",
                    "cursor": self.party_cursor,
                    "selected": names[self.party_cursor],
                    "items": names,
                }
            elif self.phase == "switch_submenu":
                pokemon["top_menu_y"] = 0x0B
                pokemon["top_menu_x"] = 0x0C
                pokemon["menu_state"] = self.switch_submenu_cursor
                pokemon["max_menu_item"] = 2
                opts = ["SWITCH", "STATS", "CANCEL"]
                menu = {
                    "kind": "party",
                    "cursor": self.switch_submenu_cursor,
                    "selected": opts[self.switch_submenu_cursor],
                    "items": opts,
                }
            elif self.phase == "item":
                pokemon["top_menu_y"] = BATTLE_ITEM_MENU_Y
                pokemon["top_menu_x"] = BATTLE_ITEM_MENU_X
                pokemon["menu_state"] = self.bag_cursor
                pokemon["max_menu_item"] = 3
                vis = self._visible_bag()
                sel = vis[self.bag_cursor] if 0 <= self.bag_cursor < len(vis) else ""
                menu = {
                    "kind": "bag",
                    "cursor": self.bag_cursor,
                    "selected": sel,
                    "items": vis,
                    "scroll_offset": self.bag_scroll,
                }
            elif self.phase == "yes_no":
                pokemon["text_state"] = TEXT_BOX_TWO_OPTION
                pokemon["top_menu_y"] = 0x08
                pokemon["top_menu_x"] = 0x0E
                pokemon["menu_state"] = self.yes_no_cursor
                pokemon["max_menu_item"] = 1
                pokemon["menu_watched_keys"] = 0x03
                menu = {
                    "kind": "yes_no",
                    "cursor": self.yes_no_cursor,
                    "selected": "YES" if self.yes_no_cursor == 0 else "NO",
                    "items": ["YES", "NO"],
                }
            elif self.phase == "text":
                pokemon["text_state"] = TEXT_BOX_MESSAGE
            elif self.phase == "learn_move":
                pokemon["top_menu_y"] = 0x08
                pokemon["top_menu_x"] = 0x05
                pokemon["max_menu_item"] = 3

        battle = None
        if self.in_battle:
            mine = self._active_mon()
            battle = {
                "kind": self.kind,
                "enemy_species": self.enemy_species,
                "enemy_level": 4,
                "enemy_hp": self.enemy_hp,
                "enemy_max_hp": self.enemy_max_hp,
                "my": {
                    "slot": self.active_slot,
                    "species": mine["species"],
                    "level": mine["level"],
                    "hp": mine["hp"],
                    "max_hp": mine["max_hp"],
                    "moves": mine["moves"],
                },
            }
        return {
            "rom": {"filename": "pokered.gb"},
            "pokemon": pokemon,
            "status": {
                "game_started": True,
                "map_id": 12,
                "map_name": "Route 1",
                "battle": battle,
                "battle_result": 0,
                "party": [dict(m) for m in self.party],
                "bag": [dict(i) for i in self.bag if i["quantity"] > 0],
                "pokedex_owned": self.pokedex_owned,
                "screen_text": self.screen_text,
                "menu": menu,
            },
        }

    def _commit_switch(self, new_slot: int) -> None:
        self.active_slot = new_slot
        name = self.party[new_slot - 1]["nickname"]
        self.phase = "text"
        self.screen_text = f"Go! {name}!"
        self.text_steps = [("action", "")]

    def press(self, button: str) -> None:
        self.presses.append(button)
        if not self.in_battle:
            return
        if self.end_battle_on_action and self.phase == "action":
            self.in_battle = 0
            self.phase = "ended"
            return
        if self.phase == "action":
            if button == "RIGHT":
                self.action_col = "right"
            elif button == "LEFT":
                self.action_col = "left"
            elif button == "DOWN":
                self.action_cursor = 1
            elif button == "UP":
                self.action_cursor = 0
            elif button == "A":
                if self.action_col == "right" and self.action_cursor == 0:
                    self.phase = "party"
                    self.party_cursor = 0
                elif self.action_col == "left" and self.action_cursor == 1:
                    self.phase = "item"
                    self.bag_scroll = 0
                    self.bag_cursor = 0
                elif self.action_col == "left" and self.action_cursor == 0:
                    self.phase = "moves"
            return
        if self.phase == "moves":
            if button == "B":
                self.phase = "action"
            return
        if self.phase == "yes_no":
            if button == "UP":
                self.yes_no_cursor = 0
            elif button == "DOWN":
                self.yes_no_cursor = 1
            elif button == "A" and self.yes_no_cursor == 0:
                self.phase = "party"
                self.party_cursor = 0
                self.screen_text = None
            elif button in {"A", "B"}:
                self.phase = "action"
                self.screen_text = None
            return
        if self.phase in {"party", "faint_switch"}:
            if button == "DOWN" and self.party_cursor + 1 < len(self.party):
                self.party_cursor += 1
            elif button == "UP" and self.party_cursor > 0:
                self.party_cursor -= 1
            elif button == "B" and self.phase == "party":
                self.phase = "action"
            elif button == "A":
                if self.phase == "faint_switch" and self.direct_faint_sendout:
                    self._commit_switch(self.party_cursor + 1)
                else:
                    self.phase = "switch_submenu"
                    self.switch_submenu_cursor = 0
            return
        if self.phase == "switch_submenu":
            if button == "DOWN" and self.switch_submenu_cursor < 2:
                self.switch_submenu_cursor += 1
            elif button == "UP" and self.switch_submenu_cursor > 0:
                self.switch_submenu_cursor -= 1
            elif button == "B":
                self.phase = "party"
            elif button == "A":
                if self.switch_submenu_cursor == 0:
                    self._commit_switch(self.party_cursor + 1)
                else:
                    self.phase = "party"
            return
        if self.phase == "item":
            live_items = [item for item in self.bag if item["quantity"] > 0]
            total_rows = len(live_items) + 1
            if button == "DOWN":
                if self.bag_scroll + self.bag_cursor + 1 < total_rows:
                    if self.bag_cursor < 2 or self.bag_scroll + 4 >= total_rows:
                        if self.bag_cursor + 1 < min(4, total_rows - self.bag_scroll):
                            self.bag_cursor += 1
                    else:
                        self.bag_scroll += 1
            elif button == "UP":
                if self.bag_cursor > 0:
                    self.bag_cursor -= 1
                elif self.bag_scroll > 0:
                    self.bag_scroll -= 1
            elif button == "B":
                self.phase = "action"
            elif button == "A":
                idx = self.bag_scroll + self.bag_cursor
                if idx >= len(live_items):
                    self.phase = "action"
                    return
                chosen = live_items[idx]
                self.pending_item = chosen
                if normalize_item_name(chosen["name"]) in {"pokeball", "greatball", "ultraball", "masterball"}:
                    chosen["quantity"] -= 1
                    self.phase = "text"
                    if self.catch_succeeds:
                        self.pokedex_owned += 1
                        self.screen_text = f"Gotcha! {self.enemy_species} was caught!"
                        self.text_steps = [("ended", "")]
                    else:
                        self.screen_text = "Oh no! The Pokemon broke free!"
                        self.text_steps = [("action", "")]
                else:
                    self.phase = "item_party"
                    self.party_cursor = 0
            return
        if self.phase == "item_party":
            if button == "DOWN" and self.party_cursor + 1 < len(self.party):
                self.party_cursor += 1
            elif button == "UP" and self.party_cursor > 0:
                self.party_cursor -= 1
            elif button == "B":
                self.phase = "item"
            elif button == "A" and self.pending_item is not None:
                if self.item_no_effect:
                    self.phase = "text"
                    self.screen_text = "It won't have any effect."
                    self.text_steps = [("item", "It won't have any effect.")]
                else:
                    self.pending_item["quantity"] -= 1
                    mon = self.party[self.party_cursor]
                    mon["hp"] = min(mon["max_hp"], mon["hp"] + 20)
                    self.phase = "text"
                    self.screen_text = f"{mon['nickname']} recovered by 20!"
                    self.text_steps = [("action", "")]
            return
        if self.phase == "text" and button == "A":
            if self.text_steps:
                nxt_phase, nxt_text = self.text_steps.pop(0)
                if nxt_phase == "ended":
                    self.in_battle = 0
                    self.phase = "ended"
                else:
                    self.phase = nxt_phase
                self.screen_text = nxt_text or None
            else:
                self.phase = "action"
                self.screen_text = None

    def sequence(self, _steps: list[dict[str, Any]]) -> None:
        return None


def _battle_ctrl(sim: _FakeSemanticBattle) -> BattleController:
    return BattleController(
        BattleEnv(
            state=sim.state,
            status=lambda: sim.state()["status"],
            press=sim.press,
            sequence=sim.sequence,
            should_stop=lambda: False,
        )
    )


def test_battle_switch_normal_turn_and_submenu_backout() -> None:
    sim = _FakeSemanticBattle(start="moves", active_slot=1)
    ctrl = _battle_ctrl(sim)
    res = ctrl.battle_switch(2)
    assert res["ok"] is True
    assert res["switched_to"] == "Pidgey"
    assert res["active_pokemon"] == "Pidgey"
    assert res["phase"] == "action_menu"
    assert res["battle_ended"] is False
    assert sim.active_slot == 2
    assert sim.presses[0] == "B"
    assert "RIGHT" in sim.presses
    assert "DOWN" in sim.presses


def test_battle_switch_forced_faint_switch_both_submenu_and_direct() -> None:
    fainted_party = [
        {"slot": 1, "species": "Squirtle", "nickname": "SQUIRTLE", "level": 8, "hp": 0, "max_hp": 26, "moves": []},
        {"slot": 2, "species": "Pidgey", "nickname": "PIDGEY", "level": 6, "hp": 20, "max_hp": 20, "moves": []},
    ]
    sim_submenu = _FakeSemanticBattle(
        start="faint_switch", party=fainted_party, active_slot=1, direct_faint_sendout=False
    )
    res_sub = _battle_ctrl(sim_submenu).battle_switch(2)
    assert res_sub["ok"] is True
    assert res_sub["switched_to"] == "Pidgey"
    assert res_sub["active_pokemon"] == "Pidgey"
    assert sim_submenu.presses[:3] == ["DOWN", "A", "A"]

    sim_direct = _FakeSemanticBattle(
        start="faint_switch", party=fainted_party, active_slot=1, direct_faint_sendout=True
    )
    res_dir = _battle_ctrl(sim_direct).battle_switch(2)
    assert res_dir["ok"] is True
    assert res_dir["active_pokemon"] == "Pidgey"
    assert sim_direct.presses[:2] == ["DOWN", "A"]

    sim_trainer_prompt = _FakeSemanticBattle(
        kind="trainer",
        start="yes_no",
        screen_text="Will you change #MON?",
        active_slot=1,
    )
    res_prompt = _battle_ctrl(sim_trainer_prompt).battle_switch(2)
    assert res_prompt["ok"] is True
    assert res_prompt["active_pokemon"] == "Pidgey"


def test_battle_switch_rejects_invalid_targets_with_zero_presses_and_aborts_unexpected() -> None:
    sim = _FakeSemanticBattle(start="action", active_slot=1)
    ctrl = _battle_ctrl(sim)

    fainted = ctrl.battle_switch(3)
    assert fainted["ok"] is False and "fainted" in fainted["error"]
    active = ctrl.battle_switch(1)
    assert active["ok"] is False and "already the active" in active["error"]
    oob = ctrl.battle_switch(5)
    assert oob["ok"] is False and "invalid party_slot" in oob["error"]
    zero = ctrl.battle_switch(0)
    assert zero["ok"] is False
    assert sim.presses == []

    non_switch_yn = _FakeSemanticBattle(start="yes_no", screen_text="Give up learning BUBBLE?")
    yn_res = _battle_ctrl(non_switch_yn).battle_switch(2)
    assert yn_res["ok"] is False
    assert non_switch_yn.presses == []

    ended_sim = _FakeSemanticBattle(start="action", end_battle_on_action=True)
    ended_res = _battle_ctrl(ended_sim).battle_switch(2)
    assert ended_res["ok"] is False
    assert ended_res["battle_ended"] is True


def test_battle_use_item_poke_ball_scroll_and_catch() -> None:
    assert normalize_item_name("Poké Ball") == "pokeball"
    assert normalize_item_name("POKE BALL ×5") == "pokeball"

    sim = _FakeSemanticBattle(kind="wild", start="action", catch_succeeds=True)
    ctrl = _battle_ctrl(sim)
    res = ctrl.battle_use_item("Poké Ball")
    assert res["ok"] is True
    assert res["item"] == "Poke Ball"
    assert res["target_slot"] is None
    assert res["bag_qty_before"] == 5
    assert res["bag_qty_after"] == 4
    assert res["caught"] is True
    assert res["battle_ended"] is True
    assert res["phase"] == "ended"
    assert sim.presses[0] == "DOWN"
    assert sim.presses[1] == "A"


def test_battle_use_item_potion_with_target_slot_and_clean_bailout_when_missing() -> None:
    sim = _FakeSemanticBattle(kind="wild", start="action")
    ctrl = _battle_ctrl(sim)
    res = ctrl.battle_use_item("potion", target_slot=1)
    assert res["ok"] is True
    assert res["item"] == "Potion"
    assert res["target_slot"] == 1
    assert res["bag_qty_before"] == 3
    assert res["bag_qty_after"] == 2
    assert res["caught"] is False
    assert res["battle_ended"] is False
    assert sim.party[0]["hp"] == 26

    bail_sim = _FakeSemanticBattle(kind="wild", start="action")
    bail_res = _battle_ctrl(bail_sim).battle_use_item("Potion")
    assert bail_res["ok"] is False
    assert "target_slot" in bail_res["error"]
    assert bail_res["bag_qty_before"] == 3
    assert bail_res["bag_qty_after"] == 3
    assert bail_res["phase"] == "action_menu"
    assert "B" in bail_sim.presses

    no_effect_sim = _FakeSemanticBattle(kind="wild", start="action", item_no_effect=True)
    no_eff_res = _battle_ctrl(no_effect_sim).battle_use_item("Potion", target_slot=2)
    assert no_eff_res["ok"] is False
    assert "won't have any effect" in no_eff_res["error"]
    assert no_eff_res["bag_qty_after"] == 3
    assert no_eff_res["phase"] == "action_menu"


def test_battle_use_item_rejects_missing_item_and_trainer_ball_with_zero_presses() -> None:
    sim = _FakeSemanticBattle(kind="wild", start="action")
    missing = _battle_ctrl(sim).battle_use_item("Hyper Potion")
    assert missing["ok"] is False
    assert "Potion" in missing["error"]
    assert sim.presses == []

    trainer_sim = _FakeSemanticBattle(kind="trainer", start="action")
    trainer_ball = _battle_ctrl(trainer_sim).battle_use_item("POKE BALL")
    assert trainer_ball["ok"] is False
    assert "trainer battle" in trainer_ball["error"]
    assert trainer_sim.presses == []

    flag7_sim = _FakeSemanticBattle(kind="wild", start="action", status_flags7=BIT_TRAINER_BATTLE)
    flag7_ball = _battle_ctrl(flag7_sim).battle_use_item("Poke Ball")
    assert flag7_ball["ok"] is False
    assert "trainer battle" in flag7_ball["error"]
    assert flag7_sim.presses == []


def test_config_flag_schemas_manifest_text_recovery_and_free_same_turn_memory() -> None:
    eval_cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    stream_cfg = HarnessConfig.stream_preset(model="openai/gpt-5-nano")

    assert eval_cfg.semantic_actions is True
    assert stream_cfg.semantic_actions is False
    assert eval_cfg.comparability_dict()["semantic_actions"] is True
    assert stream_cfg.comparability_dict()["semantic_actions"] is False

    assert HarnessConfig.from_env({"POKEMON_HARNESS_PRESET": "eval"}).semantic_actions is True
    assert HarnessConfig.from_env({"POKEMON_HARNESS_PRESET": "stream"}).semantic_actions is False
    assert (
        HarnessConfig.from_env(
            {"POKEMON_HARNESS_PRESET": "eval", "POKEMON_SEMANTIC_ACTIONS": "0"}
        ).semantic_actions
        is False
    )
    assert (
        HarnessConfig.from_env(
            {"POKEMON_HARNESS_PRESET": "stream", "POKEMON_SEMANTIC_ACTIONS": "true"}
        ).semantic_actions
        is True
    )

    eval_names = set(tool_names(tool_schemas_for_config(eval_cfg)))
    stream_names = set(tool_names(tool_schemas_for_config(stream_cfg)))
    assert SEMANTIC_TOOL_NAMES <= eval_names
    assert SEMANTIC_TOOL_NAMES.isdisjoint(stream_names)
    assert tool_schemas_for_config(eval_cfg) == EVAL_TOOLS
    assert tool_schemas_for_config(stream_cfg) == TOOLS
    for tool_name in SEMANTIC_TOOL_NAMES:
        assert tool_name in EVAL_SYSTEM_PROMPT

    m_on = build_run_manifest(eval_cfg, resolved_model="openai/gpt-5-nano", git_sha="abc", git_dirty=False)
    m_off = build_run_manifest(
        eval_cfg.with_overrides(semantic_actions=False),
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    assert m_on["tool_schemas_sha256"] != m_off["tool_schemas_sha256"]
    assert m_on["comparability_hash"] != m_off["comparability_hash"]

    assert parse_text_tool_call("interact()") == ("interact", {})
    assert parse_text_tool_call("interact(3, 4)") == ("interact", {"x": 3, "y": 4})
    assert parse_text_tool_call("battle_switch(2)") == ("battle_switch", {"party_slot": 2})
    assert parse_text_tool_call('battle_use_item("Poké Ball")') == (
        "battle_use_item",
        {"item_name": "Poké Ball"},
    )
    assert parse_text_tool_call('battle_use_item(item_name="Potion", target_slot=1)') == (
        "battle_use_item",
        {"item_name": "Potion", "target_slot": 1},
    )
    assert parse_text_tool_calls('update_memory(plan="Heal") battle_use_item("Potion", 1)') == [
        ("update_memory", {"plan": "Heal"}),
        ("battle_use_item", {"item_name": "Potion", "target_slot": 1}),
    ]

    with patch("harness.runtime.loop.LLMClient") as mock_llm_cls, patch(
        "harness.runtime.loop.provider_from_env"
    ):
        stream_runner = PokemonRunner(config=stream_cfg)
        eval_runner = PokemonRunner(config=eval_cfg)

    for forbidden_name in SEMANTIC_TOOL_NAMES:
        assert "unknown tool" in stream_runner._tools.dispatch_tool(forbidden_name, {})["error"]

    sim = _FakeSemanticBattle(kind="wild", start="action")
    paired_calls = [
        SimpleNamespace(
            id="call_mem",
            function=SimpleNamespace(
                name="update_memory",
                arguments=json.dumps({"plan": "Switch to Pidgey"}),
            ),
        ),
        SimpleNamespace(
            id="call_sw",
            function=SimpleNamespace(
                name="battle_switch",
                arguments=json.dumps({"party_slot": 2}),
            ),
        ),
    ]
    mock_llm_cls.return_value.chat.return_value = LLMResponse(
        content="",
        reasoning=None,
        model="test-model",
        provider="test",
        usage={"prompt_tokens": 20, "completion_tokens": 12},
        latency_ms=4.0,
        cost_usd=0.001,
        attempts=1,
        finish_reason="tool_calls",
        raw_response=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=paired_calls))]
        ),
    )
    emitted: list[tuple[str, dict[str, Any]]] = []
    with (
        patch.object(eval_runner, "state", side_effect=sim.state),
        patch.object(eval_runner, "press", side_effect=sim.press),
        patch.object(eval_runner, "sequence", side_effect=sim.sequence),
        patch.object(eval_runner, "screenshot_bytes", return_value=b"png"),
        patch.object(eval_runner, "take_steering", return_value=[]),
        patch.object(eval_runner, "emit", side_effect=lambda t, p: emitted.append((t, p))),
        patch.object(eval_runner, "_write_overlay_status"),
    ):
        counted = eval_runner._play_one_turn()

    assert counted is True
    assert eval_runner._plan == "Switch to Pidgey"
    assert sim.active_slot == 2
    actions = next(p for t, p in emitted if t == "actions")["tool_calls"]
    assert [a["tool"] for a in actions] == ["update_memory", "battle_switch"]
    assert actions[1]["result"]["ok"] is True
    assert actions[1]["result"]["switched_to"] == "Pidgey"


class _StaleWramSemanticBattle(_FakeSemanticBattle):
    """Models real Gen 1 stale WRAM coords during PrintText animations and intro."""

    def __init__(
        self,
        *,
        stale_top_y: int = 0,
        stale_top_x: int = 0,
        stale_max_item: int = 0,
        delayed_ball_decrement: bool = False,
        stale_party_on_medicine: bool = False,
        wrapped_no_effect: bool = False,
        my_loaded: bool = True,
        rom_filename: str = "pokered.gb",
        omit_menu_labels: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.stale_top_y = stale_top_y
        self.stale_top_x = stale_top_x
        self.stale_max_item = stale_max_item
        self.delayed_ball_decrement = delayed_ball_decrement
        self.stale_party_on_medicine = stale_party_on_medicine
        self.wrapped_no_effect = wrapped_no_effect
        self.my_loaded = my_loaded
        self.rom_filename = rom_filename
        self.omit_menu_labels = omit_menu_labels
        self._pending_ball_item: dict[str, Any] | None = None

    def state(self) -> dict[str, Any]:
        payload = super().state()
        payload["rom"] = {"filename": self.rom_filename}
        pokemon = payload["pokemon"]
        if self.phase in {"text", "intro"} and self.in_battle:
            pokemon["text_state"] = TEXT_BOX_MESSAGE
            pokemon["top_menu_y"] = self.stale_top_y
            pokemon["top_menu_x"] = self.stale_top_x
            pokemon["max_menu_item"] = self.stale_max_item
            payload["status"]["menu"] = None
        if not self.my_loaded and payload["status"].get("battle"):
            payload["status"]["battle"].pop("my", None)
        if self.omit_menu_labels:
            for key in ("menu_state", "max_menu_item", "top_menu_x", "top_menu_y"):
                pokemon[key] = None
        return payload

    def press(self, button: str) -> None:
        if self.phase == "intro":
            self.presses.append(button)
            if button == "A":
                self.my_loaded = True
                self.phase = "action"
                self.screen_text = None
            return
        if (
            self.phase == "item"
            and button == "A"
            and self.delayed_ball_decrement
        ):
            live_items = [item for item in self.bag if item["quantity"] > 0]
            idx = self.bag_scroll + self.bag_cursor
            if idx < len(live_items) and normalize_item_name(live_items[idx]["name"]) == "pokeball":
                self.presses.append(button)
                self._pending_ball_item = live_items[idx]
                self.stale_top_y = BATTLE_ITEM_MENU_Y
                self.stale_top_x = BATTLE_ITEM_MENU_X
                self.stale_max_item = 3
                self.phase = "text"
                self.screen_text = "RED used / POKE BALL!"
                if self.catch_succeeds:
                    self.text_steps = [
                        ("text", f"Gotcha! / {self.enemy_species} was / caught!"),
                        ("ended", ""),
                    ]
                else:
                    self.text_steps = [
                        ("text", "Shoot! It was / so close too!"),
                        ("action", ""),
                    ]
                return
        if (
            self.phase == "item_party"
            and button == "A"
            and self.pending_item is not None
            and (self.stale_party_on_medicine or self.wrapped_no_effect)
        ):
            self.presses.append(button)
            self.stale_top_y = BATTLE_PARTY_MENU_Y
            self.stale_top_x = BATTLE_PARTY_MENU_X
            self.stale_max_item = len(self.party) - 1
            if self.wrapped_no_effect:
                self.phase = "text"
                self.screen_text = "It won't have any / effect."
                self.text_steps = [("item", "")]
            else:
                self.pending_item["quantity"] -= 1
                mon = self.party[self.party_cursor]
                mon["hp"] = min(mon["max_hp"], mon["hp"] + 20)
                self.phase = "text"
                self.screen_text = f"{mon['nickname']} / recovered by 20!"
                self.text_steps = [("action", "")]
            return
        if self.phase == "text" and button == "A" and self._pending_ball_item is not None:
            self._pending_ball_item["quantity"] -= 1
            if self.catch_succeeds:
                self.pokedex_owned += 1
            self._pending_ball_item = None
        super().press(button)


def test_regression_1_poke_ball_catch_and_miss_with_stale_bag_wram_coords() -> None:
    catch_sim = _StaleWramSemanticBattle(
        kind="wild",
        start="action",
        catch_succeeds=True,
        delayed_ball_decrement=True,
    )
    catch_res = _battle_ctrl(catch_sim).battle_use_item("Poke Ball")
    assert catch_res["ok"] is True
    assert catch_res["caught"] is True
    assert catch_res["battle_ended"] is True
    assert catch_res["bag_qty_before"] == 5
    assert catch_res["bag_qty_after"] == 4
    assert catch_res["phase"] == "ended"

    miss_sim = _StaleWramSemanticBattle(
        kind="wild",
        start="action",
        catch_succeeds=False,
        delayed_ball_decrement=True,
    )
    miss_res = _battle_ctrl(miss_sim).battle_use_item("Poke Ball")
    assert miss_res["ok"] is True
    assert miss_res["caught"] is False
    assert miss_res["battle_ended"] is False
    assert miss_res["bag_qty_before"] == 5
    assert miss_res["bag_qty_after"] == 4
    assert miss_res["phase"] == "action_menu"


def test_regression_2_medicine_stale_party_wram_and_wrapped_no_effect_text() -> None:
    heal_sim = _StaleWramSemanticBattle(
        kind="wild",
        start="action",
        stale_party_on_medicine=True,
    )
    heal_res = _battle_ctrl(heal_sim).battle_use_item("Potion", target_slot=1)
    assert heal_res["ok"] is True
    assert heal_res["bag_qty_before"] == 3
    assert heal_res["bag_qty_after"] == 2
    assert heal_res["phase"] == "action_menu"
    assert heal_sim.party[0]["hp"] == 26

    reject_sim = _StaleWramSemanticBattle(
        kind="wild",
        start="action",
        wrapped_no_effect=True,
    )
    reject_res = _battle_ctrl(reject_sim).battle_use_item("Potion", target_slot=2)
    assert reject_res["ok"] is False
    assert "It won't have any / effect." in reject_res["error"]
    assert reject_res["bag_qty_before"] == 3
    assert reject_res["bag_qty_after"] == 3
    assert reject_res["phase"] == "action_menu"


def test_regression_3_non_gen1_rom_and_missing_labels_rejected_with_zero_presses() -> None:
    for rom_name, omit_labels in (("pokefirered.gba", False), ("pokered.gb", True)):
        sw_sim = _StaleWramSemanticBattle(
            start="action", rom_filename=rom_name, omit_menu_labels=omit_labels
        )
        sw_res = _battle_ctrl(sw_sim).battle_switch(2)
        assert sw_res["ok"] is False
        assert "Gen 1" in sw_res["error"]
        assert sw_sim.presses == []

        item_sim = _StaleWramSemanticBattle(
            start="action", rom_filename=rom_name, omit_menu_labels=omit_labels
        )
        item_res = _battle_ctrl(item_sim).battle_use_item("Potion", target_slot=1)
        assert item_res["ok"] is False
        assert "Gen 1" in item_res["error"]
        assert item_sim.presses == []


def test_regression_4_trainer_shift_prompt_with_player_name_and_line_wrap() -> None:
    sim = _FakeSemanticBattle(
        kind="trainer",
        start="yes_no",
        screen_text="Will RED / change #MON?",
        active_slot=1,
    )
    res = _battle_ctrl(sim).battle_switch(2)
    assert res["ok"] is True
    assert res["switched_to"] == "Pidgey"
    assert res["active_pokemon"] == "Pidgey"


def test_regression_5_stale_action_menu_coords_during_intro_and_dialogue() -> None:
    intro_sw = _StaleWramSemanticBattle(
        start="intro",
        my_loaded=False,
        stale_top_y=BATTLE_ACTION_MENU_Y,
        stale_top_x=BATTLE_ACTION_MENU_LEFT_X,
        stale_max_item=1,
        screen_text="Wild RATTATA / appeared!",
    )
    res_sw = _battle_ctrl(intro_sw).battle_switch(2)
    assert res_sw["ok"] is True
    assert res_sw["active_pokemon"] == "Pidgey"
    assert intro_sw.presses[0] == "A"

    intro_item = _StaleWramSemanticBattle(
        start="intro",
        my_loaded=False,
        stale_top_y=BATTLE_ACTION_MENU_Y,
        stale_top_x=BATTLE_ACTION_MENU_LEFT_X,
        stale_max_item=1,
        screen_text="Wild RATTATA / appeared!",
    )
    res_item = _battle_ctrl(intro_item).battle_use_item("Potion", target_slot=1)
    assert res_item["ok"] is True
    assert res_item["bag_qty_after"] == 2
    assert intro_item.presses[0] == "A"

    mid_dialogue_sw = _StaleWramSemanticBattle(
        start="text",
        my_loaded=True,
        stale_top_y=BATTLE_ACTION_MENU_Y,
        stale_top_x=BATTLE_ACTION_MENU_LEFT_X,
        stale_max_item=1,
        screen_text="Enemy RATTATA / used TACKLE!",
    )
    mid_dialogue_sw.text_steps = [("action", "")]
    res_mid = _battle_ctrl(mid_dialogue_sw).battle_switch(2)
    assert res_mid["ok"] is True
    assert mid_dialogue_sw.presses[0] == "A"


def test_regression_6_interact_walkable_tile_stops_adjacent_and_faces_target() -> None:
    agent = make_agent()
    walkable_game = GridGame(5, 5, start=(2, 4), blocked=set())
    walkable_game.facing = 0x00
    pressed: list[str] = []

    def do_press(button: str) -> None:
        pressed.append(button)
        walkable_game.press(button)

    with (
        patch.object(agent, "state", side_effect=walkable_game.state),
        patch.object(agent, "press", side_effect=do_press),
        patch.object(agent, "sequence", side_effect=walkable_game.sequence),
    ):
        res = agent._tool_interact(2, 2)

    assert res["ok"] is True
    assert (walkable_game.x, walkable_game.y) == (2, 3)
    assert res["pos"]["x"] == 2 and res["pos"]["y"] == 3
    assert res["facing"] == "UP"
    assert pressed[-1] == "A"

    onto_game = _FakeOverworldGame(x=2, y=4, facing=0x04)

    def bad_goto_walks_onto(tx: int, ty: int) -> dict[str, Any]:
        onto_game.x, onto_game.y = tx, ty
        return {"arrived": True, "entered_new_map": False, "in_battle": False}

    onto_ctrl, _ = _make_raw_for_interact(onto_game, goto_fn=bad_goto_walks_onto)
    onto_res = onto_ctrl.tool_interact(2, 2)
    assert onto_res["ok"] is False
    assert "adjacent" in onto_res["error"]
    assert onto_game.presses == []


def test_regression_7_interact_rejects_menu_control_with_zero_presses() -> None:
    menu_game = _FakeOverworldGame(
        control="MENU",
        menu={"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
        screen_text="Give a nickname to SQUIRTLE?",
    )
    ctrl, _ = _make_raw_for_interact(menu_game)
    res = ctrl.tool_interact()
    assert res["ok"] is False
    assert "in menu" in res["error"]
    assert menu_game.presses == []


def test_regression_8_text_recovery_named_xy_args_preserve_order() -> None:
    assert parse_text_tool_call("interact(y=9, x=5)") == ("interact", {"x": 5, "y": 9})
    assert parse_text_tool_call("interact(x=5, y=9)") == ("interact", {"x": 5, "y": 9})
    assert parse_text_tool_call("goto(y=9, x=5)") == ("goto", {"x": 5, "y": 9})


def test_regression_9_eval_prompt_and_schemas_omit_semantic_tools_when_disabled() -> None:
    disabled_cfg = HarnessConfig.eval_preset(semantic_actions=False, model="openai/gpt-5-nano")
    enabled_cfg = HarnessConfig.eval_preset(semantic_actions=True, model="openai/gpt-5-nano")

    disabled_prompt = system_prompt_for_config(disabled_cfg)
    enabled_prompt = system_prompt_for_config(enabled_cfg)
    assert disabled_prompt == EVAL_SYSTEM_PROMPT_BASE
    assert enabled_prompt == EVAL_SYSTEM_PROMPT
    for tool_name in SEMANTIC_TOOL_NAMES:
        assert f"{tool_name}(" not in disabled_prompt
        assert f"{tool_name}(" in enabled_prompt

    disabled_schemas = tool_schemas_for_config(disabled_cfg)
    assert SEMANTIC_TOOL_NAMES.isdisjoint(set(tool_names(disabled_schemas)))

    m_disabled = build_run_manifest(disabled_cfg, resolved_model="openai/gpt-5-nano", git_sha="abc", git_dirty=False)
    m_enabled = build_run_manifest(enabled_cfg, resolved_model="openai/gpt-5-nano", git_sha="abc", git_dirty=False)
    assert m_disabled["system_prompt_sha256"] != m_enabled["system_prompt_sha256"]
    assert m_disabled["tool_schemas_sha256"] != m_enabled["tool_schemas_sha256"]
    assert m_disabled["comparability_hash"] != m_enabled["comparability_hash"]


def test_regression_10_interact_settles_printing_dialogue_with_zero_extra_presses() -> None:
    frames_seen: list[int] = []
    stages = [
        "Those",
        "Those are POKé BALLs",
        "Those are POKé BALLs",
        "Those are POKé BALLs",
    ]
    stage_idx = 0

    def start_print(game: _FakeOverworldGame) -> None:
        game.control = "DIALOGUE"
        game.screen_text = stages[0]

    game = _FakeOverworldGame(on_press_a=start_print)

    def advance_sequence(steps: list[dict[str, Any]]) -> None:
        nonlocal stage_idx
        for step in steps:
            if step.get("type") == "wait":
                frames_seen.append(int(step.get("frames") or 0))
        if game.control == "DIALOGUE" and len(frames_seen) > 1:
            if stage_idx + 1 < len(stages):
                stage_idx += 1
                game.screen_text = stages[stage_idx]

    game.sequence = advance_sequence  # type: ignore[method-assign]
    ctrl, _ = _make_raw_for_interact(game)
    res = ctrl.tool_interact()

    assert res["ok"] is True
    assert res["control"] == "DIALOGUE"
    assert res["screen_text"] == "Those are POKé BALLs"
    assert game.presses == ["A"]
    assert len(frames_seen) == 4

    arrow_waits: list[int] = []

    def start_arrow_print(g: _FakeOverworldGame) -> None:
        g.control = "DIALOGUE"
        g.screen_text = "The SAVE o"

    arrow_game = _FakeOverworldGame(on_press_a=start_arrow_print)

    def advance_to_arrow(steps: list[dict[str, Any]]) -> None:
        for step in steps:
            if step.get("type") == "wait":
                arrow_waits.append(int(step.get("frames") or 0))
        if arrow_game.control == "DIALOGUE" and len(arrow_waits) == 2:
            arrow_game.screen_text = "The SAVE option is on the MENU screen. ▼"

    arrow_game.sequence = advance_to_arrow  # type: ignore[method-assign]
    arrow_ctrl, _ = _make_raw_for_interact(arrow_game)
    arrow_res = arrow_ctrl.tool_interact()

    assert arrow_res["ok"] is True
    assert arrow_res["screen_text"] == "The SAVE option is on the MENU screen. ▼"
    assert arrow_game.presses == ["A"]
    assert len(arrow_waits) == 2

