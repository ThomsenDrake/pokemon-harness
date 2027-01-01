from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from env.gamestate import read_game_status
from env.symbols import SymbolMap
from env.text_gen1 import (
    LIST_MENU_ITEM,
    LIST_MENU_PC_POKEMON,
    LIST_MENU_PRICED_ITEM,
    TILEMAP_SIZE,
    TILEMAP_WIDTH,
    attach_gen1_perception,
    classify_control,
    decode_menu_state,
    read_menu_state,
)
from harness.actions import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
    SEMANTIC_TOOL_NAMES,
    SYSTEM_PROMPT,
    TOOLS,
    filter_tool_schemas,
    system_prompt_for_config,
    tool_names,
    tool_schemas_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.durable_memory import (
    durable_payload,
    history_from_payload,
    live_memory_path,
)
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMResponse, gym_system_message
from harness.memory import WorldMemory
from harness.meta import DEFAULT_EVAL_GOAL
from harness.perception import format_active_menu_line

_LABELS = {
    "wTileMap": 0xC3A0,
    "wFontLoaded": 0xCFC4,
    "hWY": 0xFFB0,
    "wIsInBattle": 0xD057,
    "wTextBoxID": 0xD125,
    "wMaxMenuItem": 0xCC28,
    "wCurrentMenuItem": 0xCC26,
    "wMenuWatchedKeys": 0xCC29,
    "wMenuExitMethod": 0xD12E,
    "wTopMenuItemY": 0xCC24,
    "wTopMenuItemX": 0xCC25,
    "wListScrollOffset": 0xCC36,
    "wListMenuID": 0xCF94,
    "wPartyMenuTypeOrMessageID": 0xD07D,
    "wPlayerMoveListIndex": 0xCC2E,
    "wSpritePlayerStateData1FacingDirection": 0xC109,
    "wXCoord": 0xD362,
    "wYCoord": 0xD361,
    "wCurMap": 0xD35E,
    "wCurMapTileset": 0xD367,
    "wCurMapHeight": 0xD368,
    "wStatusFlags6": 0xD732,
    "wUpdateSpritesEnabled": 0xCFCB,
}

_TILE: dict[str, int] = {
    " ": 0x7F,
    "┌": 0x79,
    "─": 0x7A,
    "┐": 0x7B,
    "│": 0x7C,
    "└": 0x7D,
    "┘": 0x7E,
    "▼": 0xEE,
    "▶": 0xED,
    "▷": 0xEC,
    "'": 0xE0,
    "!": 0xE7,
    ".": 0xE8,
    ",": 0xF4,
    ":": 0x9C,
    "?": 0xE6,
    "é": 0xBA,
    "×": 0xF1,
    "¥": 0xF0,
    "/": 0xF3,
    "-": 0xE3,
}
for _i, _ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    _TILE[_ch] = 0x80 + _i
for _i, _ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    _TILE[_ch] = 0xA0 + _i
for _i, _ch in enumerate("0123456789"):
    _TILE[_ch] = 0xF6 + _i


def _encode(text: str) -> list[int]:
    return [_TILE[ch] for ch in text]


def _blank_tiles(fill: int = 0x00) -> list[int]:
    return [fill] * TILEMAP_SIZE


def _put(tiles: list[int], row: int, col: int, values: list[int]) -> None:
    start = row * TILEMAP_WIDTH + col
    tiles[start : start + len(values)] = values


def _draw_box(tiles: list[int], top: int, left: int, bottom: int, right: int) -> None:
    width = right - left - 1
    _put(tiles, top, left, [0x79] + [0x7A] * width + [0x7B])
    for row in range(top + 1, bottom):
        _put(tiles, row, left, [0x7C] + [0x7F] * width + [0x7C])
    _put(tiles, bottom, left, [0x7D] + [0x7A] * width + [0x7E])


def _memory_with(tiles: list[int], **ram_by_label: int) -> dict[int, int]:
    memory = {0xC3A0 + i: tiles[i] for i in range(TILEMAP_SIZE)}
    memory[_LABELS["wStatusFlags6"]] = 1
    memory[_LABELS["wCurMapHeight"]] = 4
    memory[_LABELS["wUpdateSpritesEnabled"]] = 1
    memory[_LABELS["hWY"]] = 0x90
    memory[_LABELS["wFontLoaded"]] = 0
    memory[_LABELS["wIsInBattle"]] = 0
    for label, value in ram_by_label.items():
        memory[_LABELS[label]] = value
    return memory


def _reader(memory: dict[int, int]):
    return lambda address: memory.get(address, 0)


def _make_agent(config: HarnessConfig) -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent(config=config)


def test_read_menu_state_overworld_and_plain_dialogue_return_none() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    ow_mem = _memory_with(_blank_tiles())
    assert read_menu_state(symbols, _reader(ow_mem)) is None

    dialogue_tiles = _blank_tiles()
    _draw_box(dialogue_tiles, 12, 0, 17, 19)
    _put(dialogue_tiles, 14, 1, _encode("OAK: Hello there!"))
    dialogue_tiles[16 * TILEMAP_WIDTH + 18] = 0xEE
    dlg_mem = _memory_with(dialogue_tiles, wFontLoaded=1, hWY=0x80, wTextBoxID=1)
    assert read_menu_state(symbols, _reader(dlg_mem)) is None

    status = read_game_status(symbols, _reader(ow_mem))
    assert status["menu"] is None


def test_read_menu_state_start_menu_and_gamestate_exposure() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    tiles = _blank_tiles()
    _draw_box(tiles, 0, 10, 15, 19)
    entries = ["POKéDEX", "POKéMON", "ITEM", "RED", "SAVE", "OPTION", "EXIT"]
    for idx, label in enumerate(entries):
        _put(tiles, 2 + idx * 2, 12, _encode(label))
    tiles[6 * TILEMAP_WIDTH + 11] = 0xED

    memory = _memory_with(
        tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=0x0B,
        wTopMenuItemY=0x02,
        wMaxMenuItem=7,
        wCurrentMenuItem=2,
    )
    menu = read_menu_state(symbols, _reader(memory))
    assert menu == {
        "kind": "start",
        "cursor": 2,
        "selected": "ITEM",
        "items": entries,
    }
    status = read_game_status(symbols, _reader(memory))
    assert status["menu"] == menu


def test_read_menu_state_bag_scrolling_list() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    tiles = _blank_tiles()
    _draw_box(tiles, 2, 4, 11, 19)
    _put(tiles, 4, 6, _encode("POTION"))
    _put(tiles, 5, 15, _encode("×3"))
    _put(tiles, 6, 5, [0xED] + _encode("POKE BALL"))
    _put(tiles, 7, 15, _encode("×5"))
    _put(tiles, 8, 6, _encode("ANTIDOTE"))
    _put(tiles, 9, 15, _encode("×2"))
    _put(tiles, 10, 6, _encode("CANCEL"))

    memory = _memory_with(
        tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=1,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_ITEM,
        wListScrollOffset=4,
    )
    menu = read_menu_state(symbols, _reader(memory))
    assert menu == {
        "kind": "bag",
        "cursor": 1,
        "selected": "POKE BALL ×5",
        "items": ["POTION ×3", "POKE BALL ×5", "ANTIDOTE ×2", "CANCEL"],
        "scroll_offset": 4,
    }
    status: dict[str, Any] = {}
    pokemon = {
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 0,
        "top_menu_x": 5,
        "top_menu_y": 4,
        "menu_state": 1,
        "max_menu_item": 3,
        "list_menu_id": LIST_MENU_ITEM,
        "list_scroll_offset": 4,
    }
    attach_gen1_perception(status, pokemon, symbols, _reader(memory))
    assert status["control"] == "MENU"
    assert status["menu"] == menu


def test_read_menu_state_party_menu() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    tiles = _blank_tiles(0x7F)
    _put(tiles, 0, 3, _encode("SQUIRTLE"))
    _put(tiles, 1, 4, _encode("20/20"))
    _put(tiles, 2, 3, _encode("PIDGEY"))
    _put(tiles, 3, 4, _encode("15/15"))
    tiles[3 * TILEMAP_WIDTH] = 0xED
    _draw_box(tiles, 12, 0, 17, 19)
    _put(tiles, 14, 1, _encode("Choose a POKéMON."))

    memory = _memory_with(
        tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=0,
        wTopMenuItemY=1,
        wCurrentMenuItem=1,
        wMaxMenuItem=1,
    )
    menu = read_menu_state(symbols, _reader(memory))
    assert menu == {
        "kind": "party",
        "cursor": 1,
        "selected": "PIDGEY",
        "items": ["SQUIRTLE", "PIDGEY"],
    }
    assert classify_control(
        {"font_loaded": 1, "window_y": 0, "in_battle": 0, "top_menu_x": 0, "top_menu_y": 1},
        {},
        tiles,
    ) == "MENU"


def test_read_menu_state_mart_buy_sell_quit_and_priced_list() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    bsq_tiles = _blank_tiles()
    _draw_box(bsq_tiles, 0, 0, 7, 8)
    _put(bsq_tiles, 2, 2, _encode("BUY"))
    _put(bsq_tiles, 4, 1, [0xED] + _encode("SELL"))
    _put(bsq_tiles, 6, 2, _encode("QUIT"))

    bsq_mem = _memory_with(
        bsq_tiles,
        wFontLoaded=1,
        hWY=0x70,
        wTextBoxID=0x15,
        wTopMenuItemX=1,
        wTopMenuItemY=2,
        wCurrentMenuItem=1,
        wMaxMenuItem=2,
    )
    bsq = read_menu_state(symbols, _reader(bsq_mem))
    assert bsq == {
        "kind": "mart",
        "cursor": 1,
        "selected": "SELL",
        "items": ["BUY", "SELL", "QUIT"],
    }

    list_tiles = _blank_tiles()
    _draw_box(list_tiles, 0, 11, 2, 19)
    _put(list_tiles, 1, 13, _encode("¥3000"))
    _draw_box(list_tiles, 2, 4, 11, 19)
    _put(list_tiles, 4, 5, [0xED] + _encode("POKE BALL"))
    _put(list_tiles, 5, 14, _encode("¥200"))
    _put(list_tiles, 6, 6, _encode("POTION"))
    _put(list_tiles, 7, 14, _encode("¥300"))
    _put(list_tiles, 8, 6, _encode("CANCEL"))

    list_mem = _memory_with(
        list_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=0,
        wMaxMenuItem=2,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=1,
    )
    mart_list = read_menu_state(symbols, _reader(list_mem))
    assert mart_list == {
        "kind": "mart",
        "cursor": 0,
        "selected": "POKE BALL ¥200",
        "items": ["POKE BALL ¥200", "POTION ¥300", "CANCEL"],
        "scroll_offset": 1,
    }


def test_read_menu_state_pc_menu_and_yes_no_box() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    pc_tiles = _blank_tiles()
    _draw_box(pc_tiles, 0, 0, 11, 15)
    pc_entries = ["WITHDRAW PKMN", "DEPOSIT PKMN", "RELEASE PKMN", "CHANGE BOX", "SEE YA!"]
    for idx, label in enumerate(pc_entries):
        _put(pc_tiles, 2 + idx * 2, 2, _encode(label))
    pc_tiles[4 * TILEMAP_WIDTH + 1] = 0xED

    pc_mem = _memory_with(
        pc_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=1,
        wTopMenuItemY=2,
        wCurrentMenuItem=1,
        wMaxMenuItem=4,
        wListScrollOffset=0,
    )
    pc_menu = read_menu_state(symbols, _reader(pc_mem))
    assert pc_menu == {
        "kind": "pc",
        "cursor": 1,
        "selected": "DEPOSIT PKMN",
        "items": pc_entries,
    }

    yn_tiles = _blank_tiles()
    _draw_box(yn_tiles, 12, 0, 17, 19)
    _put(yn_tiles, 14, 1, _encode("Save the game?"))
    _draw_box(yn_tiles, 6, 13, 11, 19)
    _put(yn_tiles, 8, 15, _encode("YES"))
    _put(yn_tiles, 10, 14, [0xED] + _encode("NO"))

    yn_mem = _memory_with(
        yn_tiles,
        wFontLoaded=1,
        hWY=0x70,
        wTextBoxID=0x14,
        wMaxMenuItem=1,
        wCurrentMenuItem=1,
        wMenuWatchedKeys=0x03,
        wMenuExitMethod=0,
        wTopMenuItemX=14,
        wTopMenuItemY=8,
    )
    yn_menu = read_menu_state(symbols, _reader(yn_mem))
    assert yn_menu == {
        "kind": "yes_no",
        "cursor": 1,
        "selected": "NO",
        "items": ["YES", "NO"],
    }


def test_read_menu_state_battle_action_and_battle_move() -> None:
    action_tiles = _blank_tiles()
    _draw_box(action_tiles, 12, 8, 17, 19)
    _put(action_tiles, 14, 10, _encode("FIGHT"))
    _put(action_tiles, 14, 16, [0xE1, 0xE2])
    _put(action_tiles, 16, 9, [0xED] + _encode("ITEM"))
    _put(action_tiles, 16, 16, _encode("RUN"))
    action_menu = decode_menu_state(
        action_tiles,
        {"in_battle": 1, "font_loaded": 1, "window_y": 0, "top_menu_y": 14, "top_menu_x": 9},
    )
    assert action_menu == {
        "kind": "battle_action",
        "cursor": 2,
        "selected": "ITEM",
        "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
    }

    move_tiles = _blank_tiles()
    _draw_box(move_tiles, 8, 0, 12, 10)
    _put(move_tiles, 9, 1, _encode("TYPE/"))
    _put(move_tiles, 10, 2, _encode("WATER"))
    _put(move_tiles, 12, 11, [0x7A] * 8 + [0x7B])
    for row in range(13, 17):
        move_tiles[row * TILEMAP_WIDTH + 4] = 0x7C
        move_tiles[row * TILEMAP_WIDTH + 19] = 0x7C
        _put(move_tiles, row, 5, [0x7F] * 14)
    _put(move_tiles, 17, 4, [0x7D] + [0x7A] * 14 + [0x7E])
    _put(move_tiles, 13, 6, _encode("TACKLE"))
    _put(move_tiles, 14, 6, _encode("BUBBLE"))
    move_tiles[14 * TILEMAP_WIDTH + 5] = 0xED
    move_menu = decode_menu_state(
        move_tiles,
        {"in_battle": 1, "font_loaded": 1, "window_y": 0, "top_menu_y": 12, "top_menu_x": 5},
    )
    assert move_menu == {
        "kind": "battle_move",
        "cursor": 1,
        "selected": "BUBBLE",
        "items": ["TACKLE", "BUBBLE"],
    }


def test_observation_active_menu_line_emitted_only_when_menu_open() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    start_menu = {
        "kind": "start",
        "cursor": 1,
        "selected": "ITEM",
        "items": ["POKéDEX", "ITEM", "SAVE", "EXIT"],
    }
    menu_status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 3000,
        "control": "MENU",
        "menu": start_menu,
    }
    pokemon = {"x": 5, "y": 5, "facing": 0x00, "font_loaded": 1, "window_y": 0}
    with patch.object(agent, "state", return_value={"pokemon": pokemon, "status": menu_status}):
        text = agent._observation_text(menu_status)
        fields = agent._perception_log_fields(menu_status)
    assert 'ACTIVE MENU (start): cursor=1 ("ITEM") | items: POKéDEX, ITEM, SAVE, EXIT' in text
    assert fields["menu"] == start_menu

    ow_status = {**menu_status, "control": "OVERWORLD", "menu": None}
    ow_pokemon = {"x": 5, "y": 5, "facing": 0x00, "font_loaded": 0, "window_y": 0x90}
    with patch.object(agent, "state", return_value={"pokemon": ow_pokemon, "status": ow_status}):
        ow_text = agent._observation_text(ow_status)
        ow_fields = agent._perception_log_fields(ow_status)
    assert "ACTIVE MENU" not in ow_text
    assert "menu" not in ow_fields

    bag_line = format_active_menu_line(
        {
            "kind": "bag",
            "cursor": 0,
            "selected": "POTION ×3",
            "items": ["POTION ×3", "CANCEL"],
            "scroll_offset": 2,
        }
    )
    assert bag_line == 'ACTIVE MENU (bag): cursor=0 ("POTION ×3") | scroll=2 | items: POTION ×3, CANCEL'

    yn_status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 3000,
        "menu": {"kind": "yes_no", "cursor": 0, "selected": "YES", "items": ["YES", "NO"]},
    }
    yn_pokemon = {
        "x": 5,
        "y": 5,
        "facing": 0x00,
        "font_loaded": 1,
        "window_y": 0x70,
        "text_state": 0x14,
        "max_menu_item": 1,
        "menu_state": 0,
        "menu_watched_keys": 0x03,
        "menu_exit_method": 0,
    }
    with patch.object(agent, "state", return_value={"pokemon": yn_pokemon, "status": yn_status}):
        yn_text = agent._observation_text(yn_status)
    assert (
        'ACTIVE MENU (yes_no, awaiting choice): cursor=0 ("YES") | items: YES, NO — UP/DOWN moves cursor, A confirms highlighted, B cancels'
        in yn_text
    )


def test_eval_preset_hides_unseen_warp_and_connection_destinations_until_discovered() -> None:
    eval_agent = _make_agent(HarnessConfig.eval_preset())
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 0,
        "game_started": True,
        "exits": [
            {"x": 5, "y": 5, "to": "Reds House 1F"},
            {"x": 12, "y": 11, "to": "Oaks Lab"},
        ],
        "connections": {
            "north": "Route 1",
            "south": "Route 21",
        },
    }
    state = {"pokemon": {"x": 5, "y": 6, "facing": 0x04}, "status": status}

    with patch.object(eval_agent, "state", return_value=state), patch.object(
        eval_agent, "emit"
    ):
        eval_agent._update_world(status)
        before_text = eval_agent._observation_text(status)

    assert "EXITS on this map: (5,5) -> unknown" in before_text
    assert "(12,11) -> unknown" in before_text
    assert "CONNECTIONS: north -> unknown, south -> unknown" in before_text
    assert "Reds House 1F" not in before_text
    assert "Oaks Lab" not in before_text
    assert "Route 1" not in before_text
    assert "Route 21" not in before_text

    eval_agent._world_memory.record_warp(0, 5, 5, 37, 2, 7, "Reds House 1F")
    eval_agent._world_memory.record_connection(0, "north", 12, "Route 1", src_name="Pallet Town")

    with patch.object(eval_agent, "state", return_value=state):
        after_text = eval_agent._observation_text(status)

    assert "(5,5) -> Reds House 1F" in after_text
    assert "(12,11) -> unknown" in after_text
    assert "Oaks Lab" not in after_text
    assert "CONNECTIONS: north -> Route 1, south -> unknown" in after_text
    assert "Route 21" not in after_text

    serialized = eval_agent.serialize_history()
    payload = durable_payload(
        serialized,
        identity={"player_name": "RED", "player_id": 1, "play_time": "0:05", "play_minutes": 5, "rom": "pokered"},
        goal="",
    )
    restored = _make_agent(HarnessConfig.eval_preset())
    restored.restore_history(history_from_payload(payload))
    with patch.object(restored, "state", return_value=state):
        restored_text = restored._observation_text(status)
    assert "(5,5) -> Reds House 1F" in restored_text
    assert "CONNECTIONS: north -> Route 1, south -> unknown" in restored_text


def test_eval_preset_records_outdoor_crossing_on_move_without_warp_tile() -> None:
    agent = _make_agent(HarnessConfig.eval_preset())
    pallet = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "exits": [{"x": 5, "y": 5, "to": "Reds House 1F"}],
        "connections": {"north": "Route 1"},
    }
    route1 = {
        "map_id": 12,
        "map_name": "Route 1",
        "exits": [],
        "connections": {"south": "Pallet Town", "north": "Viridian City"},
    }
    with patch.object(agent, "state", return_value={"pokemon": {"x": 10, "y": 35}, "status": route1}):
        agent._record_taken_warp(pallet, (10, 0), "UP")

    assert agent._world_memory.discovered_connection_name(0, "north") == "Route 1"
    assert agent._world_memory.discovered_connection_name(12, "south") == "Pallet Town"
    assert agent._world_memory.discovered_connection_name(12, "north") is None


def _split_town_fixture() -> dict[str, Any]:
    geography = {
        "maps": {
            "3": {
                "id": 3,
                "name": "Cerulean City",
                "width": 7,
                "height": 4,
                "warps": [
                    {
                        "x": 1,
                        "y": 1,
                        "landings": [{"map_id": 62, "x": 1, "y": 2}],
                    },
                    {
                        "x": 5,
                        "y": 1,
                        "landings": [{"map_id": 62, "x": 1, "y": 0}],
                    },
                ],
                "connections": {
                    "south": {
                        "to": 16,
                        "name": "Route 5",
                        "edges": [{"x": 5, "y": 3}],
                    }
                },
                "links": {"0": [0], "1": [1]},
            },
            "62": {
                "id": 62,
                "name": "Cerulean Trashed House",
                "width": 3,
                "height": 3,
                "warps": [
                    {
                        "x": 1,
                        "y": 2,
                        "landings": [{"map_id": 3, "x": 1, "y": 1}],
                    },
                    {
                        "x": 1,
                        "y": 0,
                        "landings": [{"map_id": 3, "x": 5, "y": 1}],
                    },
                ],
                "connections": {},
                "links": {"0": [0, 1], "1": [0, 1]},
            },
        }
    }
    return {
        "game_started": True,
        "battle": None,
        "map_id": 3,
        "map_name": "Cerulean City",
        "party": [],
        "badges": [],
        "money": 0,
        "exits": [
            {"x": 1, "y": 1, "to": "Cerulean Trashed House"},
            {"x": 5, "y": 1, "to": "Cerulean Trashed House"},
        ],
        "connections": {"south": "Route 5"},
        "collision": {
            "width": 7,
            "height": 4,
            "impassable": [[3, y] for y in range(4)],
            "hops": [],
            "pair_edges": [],
            "crossings": {"south": [[5, 3]]},
        },
        "geography": geography,
    }


def test_eval_preset_disables_multimap_rom_reachability_spoilers_while_stream_keeps_them() -> None:
    cerulean_status = _split_town_fixture()

    eval_agent = _make_agent(HarnessConfig.eval_preset())
    stream_agent = _make_agent(HarnessConfig.stream_preset())
    state = {"pokemon": {"x": 0, "y": 1, "facing": 0x00}, "status": cerulean_status}

    with patch.object(eval_agent, "state", return_value=state):
        eval_text = eval_agent._observation_text(cerulean_status)
        eval_door = eval_agent._goto_via_door(cerulean_status, 0, 1, 5, 1)

    with patch.object(stream_agent, "state", return_value=state):
        stream_text = stream_agent._observation_text(cerulean_status)
        stream_door = stream_agent._goto_via_door(cerulean_status, 0, 1, 5, 1)

    assert "reachable via" not in eval_text
    assert "Cerulean Trashed House" not in eval_text
    assert "Route 5" not in eval_text
    assert "(1,1) -> unknown reachable" in eval_text
    assert "(5,1) -> unknown not reachable from here" in eval_text
    assert "south -> unknown (not reachable from here)" in eval_text
    assert eval_door is None

    assert "reachable via" in stream_text
    assert "Cerulean Trashed House" in stream_text
    assert stream_door is not None


def test_eval_system_prompt_and_observations_contain_zero_strategy_or_coaching_leaks(
    tmp_path: Path,
) -> None:
    forbidden = (
        "Tail Whip",
        "Growl",
        "Bubble/Water Gun",
        "Pokemon Center",
        "Oak's Lab",
        "Oak's lab",
        "Fire Red",
        "HM ROUTE",
        "CATCH ROUTE",
        "POKE BALL: Buy",
        "commit to 4+ steps",
        "Stop oscillating",
        "CURRENT OBJECTIVE:",
        "SAVE: a saved game exists",
        "HUMAN STEER",
        "reachable via",
    )
    for phrase in forbidden:
        assert phrase not in EVAL_SYSTEM_PROMPT

    assert len(EVAL_SYSTEM_PROMPT.strip().splitlines()) <= 28
    assert system_prompt_for_config(HarnessConfig.eval_preset()) == EVAL_SYSTEM_PROMPT
    assert system_prompt_for_config(HarnessConfig.stream_preset()) == SYSTEM_PROMPT

    cfg = HarnessConfig.eval_preset(sav_path=str(tmp_path / "pokered.sav"))
    agent = _make_agent(cfg)
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [
            {
                "slot": 1,
                "nickname": "SQUIRTLE",
                "species": "Squirtle",
                "level": 5,
                "hp": 20,
                "max_hp": 20,
                "moves": [{"slot": 1, "name": "Tackle", "pp": 35, "max_pp": 35}],
            }
        ],
        "badges": [],
        "money": 3000,
        "game_started": True,
        "exits": [{"x": 5, "y": 5, "to": "Reds House 1F"}],
        "connections": {"north": "Route 1"},
    }
    state = {
        "rom": {"filename": "pokered.gb"},
        "pokemon": {"x": 5, "y": 6, "facing": 0x04, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status,
    }
    agent._recent_positions = [(0, 5, 6)] * 8
    agent._recent_actions = ['move("direction":"UP","steps":1) -> blocked'] * 4

    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(status)

    for phrase in forbidden:
        assert phrase not in obs
    assert "STALL TELEMETRY:" in obs
    assert "Pallet Town (map 0) at (5,6)" in obs
    assert f"GOAL: {DEFAULT_EVAL_GOAL}" in obs

    locked_state = {
        **state,
        "pokemon": {**state["pokemon"], "joy_ignore": 1},
    }
    with patch.object(agent, "state", return_value=locked_state):
        locked_obs = agent._observation_text(status)
    assert "INPUT LOCKED:" in locked_obs
    assert 'Use press(["A","A","A"])' not in locked_obs

    custom_cfg = HarnessConfig.eval_preset(eval_goal="Reach Viridian City with a Lv10 party")
    custom_agent = _make_agent(custom_cfg)
    with patch.object(custom_agent, "state", return_value=state):
        custom_obs = custom_agent._observation_text(status)
    assert "GOAL: Reach Viridian City with a Lv10 party" in custom_obs


def test_stream_preset_retains_legacy_system_prompt_coaching_and_walkthrough(
    tmp_path: Path,
) -> None:
    cfg = HarnessConfig.stream_preset(sav_path=str(tmp_path / "pokered.sav"))
    agent = _make_agent(cfg)
    assert agent._tools.system_prompt == SYSTEM_PROMPT

    status = {
        "map_id": 38,
        "map_name": "Reds House 2F",
        "party": [],
        "badges": [],
        "money": 0,
        "game_started": True,
        "exits": [{"x": 7, "y": 1, "to": "Reds House 1F"}],
        "connections": {},
    }
    state = {
        "rom": {"filename": "pokered.gb"},
        "pokemon": {"x": 3, "y": 6, "facing": 0x00, "font_loaded": 0, "window_y": 0x90, "joy_ignore": 0},
        "status": status,
    }
    agent._recent_positions = [(38, 3, 6)] * 8
    with patch.object(agent, "state", return_value=state):
        obs = agent._observation_text(status)

    assert "(7,1) -> Reds House 1F" in obs
    assert "!! LOOP DETECTED:" in obs
    assert "commit to 4+ steps" in obs
    assert "SAVE: a saved game exists" in obs
    assert "CURRENT OBJECTIVE:" in obs


def test_manifest_and_comparability_hash_reflect_eval_vs_stream_system_prompt() -> None:
    eval_cfg = HarnessConfig.eval_preset(model="openai/gpt-5-nano")
    stream_cfg = HarnessConfig.stream_preset(model="openai/gpt-5-nano")

    eval_agent = _make_agent(eval_cfg)
    stream_agent = _make_agent(stream_cfg)

    with patch.object(eval_agent, "_emit_safe"), patch.object(stream_agent, "_emit_safe"):
        eval_manifest = eval_agent._emit_run_manifest({"rom": {"filename": "pokered.gb"}})
        stream_manifest = stream_agent._emit_run_manifest({"rom": {"filename": "pokered.gb"}})

    expected_eval_sha = hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    expected_stream_sha = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

    assert eval_manifest["system_prompt_sha256"] == expected_eval_sha
    assert stream_manifest["system_prompt_sha256"] == expected_stream_sha
    assert eval_manifest["system_prompt_sha256"] != stream_manifest["system_prompt_sha256"]
    assert eval_manifest["comparability_hash"] != stream_manifest["comparability_hash"]

    default_eval_manifest = build_run_manifest(
        eval_cfg,
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    default_stream_manifest = build_run_manifest(
        stream_cfg,
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    assert default_eval_manifest["system_prompt_sha256"] == expected_eval_sha
    assert default_stream_manifest["system_prompt_sha256"] == expected_stream_sha
    assert default_eval_manifest["tool_schemas_sha256"] == eval_manifest["tool_schemas_sha256"]
    assert default_stream_manifest["tool_schemas_sha256"] == stream_manifest["tool_schemas_sha256"]
    assert eval_manifest["tool_schemas_sha256"] != stream_manifest["tool_schemas_sha256"]


def test_eval_vs_stream_llm_messages_and_tool_schemas_exclude_take_starter_and_coaching(
    tmp_path: Path,
) -> None:
    eval_cfg = HarnessConfig.eval_preset(sav_path=str(tmp_path / "eval.sav"))
    stream_cfg = HarnessConfig.stream_preset(sav_path=str(tmp_path / "stream.sav"))

    assert "take_starter" not in tool_names(tool_schemas_for_config(eval_cfg))
    assert "take_starter" in tool_names(tool_schemas_for_config(stream_cfg))
    assert tool_schemas_for_config(eval_cfg) == EVAL_TOOLS
    assert tool_schemas_for_config(stream_cfg) == TOOLS

    serialized_eval_schemas = json.dumps(EVAL_TOOLS)
    for forbidden in (
        "Oak's lab",
        "Oak's Lab",
        "pokeball",
        "take_starter",
        "nickname",
        "objective",
        "checkpoint",
        "FIGHT menu",
    ):
        assert forbidden not in serialized_eval_schemas

    strategy_off_chapter_cfg = HarnessConfig.stream_preset(
        strategy_prompt=False,
        guidance_mode="chapter",
    )
    assert system_prompt_for_config(strategy_off_chapter_cfg) == EVAL_SYSTEM_PROMPT_BASE
    assert (
        system_prompt_for_config(
            strategy_off_chapter_cfg.with_overrides(semantic_actions=True)
        )
        == EVAL_SYSTEM_PROMPT
    )
    assert tool_schemas_for_config(strategy_off_chapter_cfg) == filter_tool_schemas(
        EVAL_TOOLS, exclude=SEMANTIC_TOOL_NAMES
    )
    assert (
        tool_schemas_for_config(
            strategy_off_chapter_cfg.with_overrides(semantic_actions=True)
        )
        == EVAL_TOOLS
    )

    captured: dict[str, dict[str, Any]] = {}
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 3000,
        "game_started": True,
        "exits": [],
        "connections": {},
    }
    state = {
        "rom": {"filename": "pokered.gb"},
        "pokemon": {"x": 5, "y": 6, "facing": 0x00, "font_loaded": 0, "window_y": 0x90},
        "status": status,
    }

    for label, cfg in (("eval", eval_cfg), ("stream", stream_cfg)):
        agent = _make_agent(cfg)
        agent._history = [
            gym_system_message(agent._tools.system_prompt, config=agent._config)
        ]

        def fake_chat(
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            _label: str = label,
            **_kwargs: Any,
        ) -> LLMResponse:
            captured[_label] = {"messages": list(messages), "tools": list(tools or [])}
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="press", arguments='{"buttons": ["A"]}'),
            )
            raw_resp = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
            )
            return LLMResponse(
                provider="test",
                model="test-model",
                content="",
                reasoning=None,
                usage={},
                latency_ms=1,
                attempts=1,
                raw_response=raw_resp,
            )

        agent._llm.chat.side_effect = fake_chat
        with (
            patch.object(agent, "state", return_value=state),
            patch.object(agent, "sequence", return_value={"ok": True}),
            patch.object(agent, "screenshot_bytes", return_value=b"\x89PNG\r\n\x1a\n"),
            patch.object(agent, "_execute_tool", return_value={"ok": True}),
            patch.object(agent, "emit"),
            patch.object(agent, "_emit_safe"),
        ):
            agent._play_one_turn()

        if label == "eval":
            rejected = agent._tools.dispatch_tool("take_starter", {})
            assert "unknown tool" in rejected.get("error", "")

    eval_sys = captured["eval"]["messages"][0]["content"]
    stream_sys = captured["stream"]["messages"][0]["content"]
    eval_sys_text = (
        eval_sys[0]["text"] if isinstance(eval_sys, list) else str(eval_sys)
    )
    stream_sys_text = (
        stream_sys[0]["text"] if isinstance(stream_sys, list) else str(stream_sys)
    )
    assert eval_sys_text == EVAL_SYSTEM_PROMPT
    assert captured["eval"]["tools"] == EVAL_TOOLS
    assert stream_sys_text == SYSTEM_PROMPT
    assert captured["stream"]["tools"] == TOOLS


def test_battle_active_menu_renders_for_action_and_move_menus_but_not_plain_dialogue() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    agent = _make_agent(HarnessConfig.eval_preset())

    action_tiles = _blank_tiles()
    _draw_box(action_tiles, 12, 8, 17, 19)
    _put(action_tiles, 14, 9, [0xED] + _encode("FIGHT"))
    _put(action_tiles, 14, 16, [0xE1, 0xE2])
    _put(action_tiles, 16, 10, _encode("ITEM"))
    _put(action_tiles, 16, 16, _encode("RUN"))
    action_mem = _memory_with(
        action_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wIsInBattle=1,
        wTopMenuItemX=9,
        wTopMenuItemY=14,
        wCurrentMenuItem=0,
    )
    action_pokemon = {
        "x": 5,
        "y": 6,
        "facing": 0x00,
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 1,
        "top_menu_x": 9,
        "top_menu_y": 14,
        "menu_state": 0,
    }
    action_status: dict[str, Any] = {
        "map_id": 12,
        "map_name": "Route 1",
        "game_started": True,
        "battle": {"type": "wild"},
    }
    attach_gen1_perception(action_status, action_pokemon, symbols, _reader(action_mem))
    assert action_status["control"] == "BATTLE"
    assert action_status["menu"] == {
        "kind": "battle_action",
        "cursor": 0,
        "selected": "FIGHT",
        "items": ["FIGHT", "PKMN", "ITEM", "RUN"],
    }
    with patch.object(
        agent,
        "state",
        return_value={"pokemon": action_pokemon, "status": action_status},
    ):
        action_lines = agent._perception_lines(action_status, action_pokemon, 5, 6)
    assert 'ACTIVE MENU (battle_action): cursor=0 ("FIGHT") | items: FIGHT, PKMN, ITEM, RUN' in action_lines

    move_tiles = _blank_tiles()
    _put(move_tiles, 12, 5, [0x7A] * 14 + [0x7B])
    for row in range(13, 17):
        move_tiles[row * TILEMAP_WIDTH + 4] = 0x7C
        move_tiles[row * TILEMAP_WIDTH + 19] = 0x7C
    _put(move_tiles, 17, 4, [0x7D] + [0x7A] * 14 + [0x7E])
    _put(move_tiles, 13, 6, _encode("TACKLE"))
    _put(move_tiles, 14, 5, [0xED] + _encode("TAIL WHIP"))
    _put(move_tiles, 15, 6, _encode("BUBBLE"))
    _put(move_tiles, 16, 6, _encode("-"))
    move_mem = _memory_with(
        move_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wIsInBattle=1,
        wTopMenuItemX=5,
        wTopMenuItemY=12,
        wCurrentMenuItem=2,
        wPlayerMoveListIndex=1,
    )
    move_pokemon = {
        "x": 5,
        "y": 6,
        "facing": 0x00,
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 1,
        "top_menu_x": 5,
        "top_menu_y": 12,
        "menu_state": 2,
        "player_move_list_index": 1,
    }
    move_status: dict[str, Any] = {
        "map_id": 12,
        "map_name": "Route 1",
        "game_started": True,
        "battle": {"type": "wild"},
    }
    attach_gen1_perception(move_status, move_pokemon, symbols, _reader(move_mem))
    assert move_status["control"] == "BATTLE"
    assert move_status["menu"] == {
        "kind": "battle_move",
        "cursor": 1,
        "selected": "TAIL WHIP",
        "items": ["TACKLE", "TAIL WHIP", "BUBBLE"],
    }
    with patch.object(
        agent,
        "state",
        return_value={"pokemon": move_pokemon, "status": move_status},
    ):
        move_lines = agent._perception_lines(move_status, move_pokemon, 5, 6)
    assert 'ACTIVE MENU (battle_move): cursor=1 ("TAIL WHIP") | items: TACKLE, TAIL WHIP, BUBBLE' in move_lines

    dlg_tiles = _blank_tiles()
    _draw_box(dlg_tiles, 12, 0, 17, 19)
    _put(dlg_tiles, 14, 1, _encode("Wild PIDGEY appeared!"))
    dlg_tiles[16 * TILEMAP_WIDTH + 18] = 0xEE
    dlg_mem = _memory_with(dlg_tiles, wFontLoaded=1, hWY=0x00, wIsInBattle=1)
    dlg_pokemon = {
        "x": 5,
        "y": 6,
        "facing": 0x00,
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 1,
    }
    dlg_status: dict[str, Any] = {
        "map_id": 12,
        "map_name": "Route 1",
        "game_started": True,
        "battle": {"type": "wild"},
    }
    attach_gen1_perception(dlg_status, dlg_pokemon, symbols, _reader(dlg_mem))
    assert dlg_status["control"] == "BATTLE"
    assert dlg_status["menu"] is None
    with patch.object(
        agent,
        "state",
        return_value={"pokemon": dlg_pokemon, "status": dlg_status},
    ):
        dlg_lines = agent._perception_lines(dlg_status, dlg_pokemon, 5, 6)
    assert not any(line.startswith("ACTIVE MENU") for line in dlg_lines)


def test_scrolling_list_folds_pc_levels_and_ignores_scroll_down_arrow() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))

    pc_tiles = _blank_tiles()
    _draw_box(pc_tiles, 2, 4, 12, 19)
    _put(pc_tiles, 4, 6, _encode("PIKACHU"))
    _put(pc_tiles, 5, 13, [0x6E] + _encode("12"))
    _put(pc_tiles, 6, 6, _encode("PIDGEY"))
    _put(pc_tiles, 7, 13, [0x6E] + _encode("5"))
    _put(pc_tiles, 8, 5, [0xED] + _encode("RATTATA"))
    _put(pc_tiles, 9, 13, [0x6E] + _encode("3"))
    _put(pc_tiles, 10, 6, _encode("CATERPIE"))
    _put(pc_tiles, 11, 13, [0x6E] + _encode("4"))
    pc_tiles[11 * TILEMAP_WIDTH + 18] = 0xEE
    _draw_box(pc_tiles, 12, 0, 17, 19)
    _put(pc_tiles, 14, 1, _encode("WITHDRAW which PKMN?"))

    pc_mem = _memory_with(
        pc_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=2,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_PC_POKEMON,
        wListScrollOffset=2,
    )
    pc_menu = read_menu_state(symbols, _reader(pc_mem))
    assert pc_menu == {
        "kind": "pc",
        "cursor": 2,
        "selected": "RATTATA Lv3",
        "items": ["PIKACHU Lv12", "PIDGEY Lv5", "RATTATA Lv3", "CATERPIE Lv4"],
        "scroll_offset": 2,
    }

    bag_tiles = _blank_tiles()
    _draw_box(bag_tiles, 2, 4, 12, 19)
    _put(bag_tiles, 4, 6, _encode("POTION"))
    _put(bag_tiles, 5, 15, _encode("×03"))
    _put(bag_tiles, 6, 6, _encode("POKE BALL"))
    _put(bag_tiles, 7, 15, _encode("×05"))
    _put(bag_tiles, 8, 6, _encode("ANTIDOTE"))
    _put(bag_tiles, 9, 15, _encode("×02"))
    _put(bag_tiles, 10, 5, [0xED] + _encode("TOWN MAP"))
    bag_tiles[11 * TILEMAP_WIDTH + 18] = 0xEE

    bag_mem = _memory_with(
        bag_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=3,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_ITEM,
        wListScrollOffset=1,
    )
    bag_menu = read_menu_state(symbols, _reader(bag_mem))
    assert bag_menu == {
        "kind": "bag",
        "cursor": 3,
        "selected": "TOWN MAP",
        "items": ["POTION ×03", "POKE BALL ×05", "ANTIDOTE ×02", "TOWN MAP"],
        "scroll_offset": 1,
    }


def test_mart_quantity_picker_decodes_as_quantity_menu_not_dialogue() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    tiles = _blank_tiles()
    _draw_box(tiles, 0, 11, 2, 19)
    _put(tiles, 1, 13, _encode("¥3000"))
    _draw_box(tiles, 2, 4, 12, 19)
    _put(tiles, 4, 5, [0xEC] + _encode("POKE BALL"))
    _put(tiles, 5, 14, _encode("¥200"))
    _put(tiles, 6, 6, _encode("POTION"))
    _put(tiles, 7, 14, _encode("¥300"))
    _draw_box(tiles, 9, 7, 11, 19)
    _put(tiles, 10, 8, _encode("×03   ¥600"))
    _draw_box(tiles, 12, 0, 17, 19)
    _put(tiles, 14, 1, _encode("POKE BALL? How many?"))

    memory = _memory_with(
        tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTextBoxID=0x15,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=0,
        wMaxMenuItem=2,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=0,
    )
    pokemon = {
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 0,
        "text_state": 0x15,
        "top_menu_x": 5,
        "top_menu_y": 4,
        "menu_state": 0,
        "max_menu_item": 2,
        "list_menu_id": LIST_MENU_PRICED_ITEM,
        "list_scroll_offset": 0,
    }
    status: dict[str, Any] = {}
    attach_gen1_perception(status, pokemon, symbols, _reader(memory))
    assert status["control"] == "MENU"
    assert status["menu"] == {
        "kind": "quantity",
        "cursor": 0,
        "selected": "×03 ¥600",
        "items": ["×03 ¥600"],
        "quantity": 3,
        "price": 600,
    }
    assert format_active_menu_line(status["menu"]) == (
        'ACTIVE MENU (quantity): cursor=0 ("×03 ¥600") | items: ×03 ¥600'
    )


def test_stale_list_menu_id_does_not_misclassify_party_or_bag_submenus() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))

    party_sub_tiles = _blank_tiles(0x7F)
    _put(party_sub_tiles, 0, 3, _encode("SQUIRTLE"))
    _put(party_sub_tiles, 1, 4, _encode("20/20"))
    party_sub_tiles[1 * TILEMAP_WIDTH] = 0xEC
    _draw_box(party_sub_tiles, 11, 11, 17, 19)
    _put(party_sub_tiles, 12, 12, [0xED] + _encode("STATS"))
    _put(party_sub_tiles, 14, 13, _encode("SWITCH"))
    _put(party_sub_tiles, 16, 13, _encode("CANCEL"))

    party_sub_mem = _memory_with(
        party_sub_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=12,
        wTopMenuItemY=12,
        wCurrentMenuItem=0,
        wMaxMenuItem=2,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=3,
    )
    party_sub = read_menu_state(symbols, _reader(party_sub_mem))
    assert party_sub == {
        "kind": "party",
        "cursor": 0,
        "selected": "STATS",
        "items": ["STATS", "SWITCH", "CANCEL"],
    }

    bag_sub_tiles = _blank_tiles()
    _draw_box(bag_sub_tiles, 10, 13, 15, 19)
    _put(bag_sub_tiles, 11, 14, [0xED] + _encode("USE"))
    _put(bag_sub_tiles, 13, 15, _encode("TOSS"))

    bag_sub_mem = _memory_with(
        bag_sub_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTopMenuItemX=14,
        wTopMenuItemY=11,
        wCurrentMenuItem=0,
        wMaxMenuItem=1,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=5,
    )
    bag_sub = read_menu_state(symbols, _reader(bag_sub_mem))
    assert bag_sub == {
        "kind": "bag",
        "cursor": 0,
        "selected": "USE",
        "items": ["USE", "TOSS"],
    }


def test_eval_format_visited_maps_does_not_leak_uncrossed_neighbors_from_stream_seed() -> None:
    mem = WorldMemory()
    mem.restore(
        {
            "world": {
                "0": {
                    "name": "Pallet Town",
                    "first_turn": 1,
                    "visits": 2,
                    "connections": {"north": "Route 1"},
                },
                "12": {
                    "name": "Route 1",
                    "first_turn": 3,
                    "visits": 1,
                    "connections": {"south": "Pallet Town", "north": "Viridian City"},
                },
            },
            "warps": {},
            "crossed_connections": {},
        }
    )
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "connections": {"north": "Route 1"},
        "exits": [],
    }
    eval_line = mem.format_visited_maps(status, rom_oracle_nav=False)
    assert eval_line == "VISITED MAPS: 2 maps; nearby: Pallet Town"
    assert "Route 1" not in eval_line

    stream_line = mem.format_visited_maps(status, rom_oracle_nav=True)
    assert "Route 1" in stream_line

    mem.record_connection(0, "north", 12, "Route 1", src_name="Pallet Town")
    eval_after = mem.format_visited_maps(status, rom_oracle_nav=False)
    assert eval_after == "VISITED MAPS: 2 maps; nearby: Pallet Town, Route 1"


def test_live_crossed_connections_survive_continue_restart_and_respect_identity(
    tmp_path: Path,
) -> None:
    committed_path = tmp_path / "pokered.sav.memory.json"
    live_path = live_memory_path(committed_path)
    identity = {
        "player_name": "RED",
        "player_id": 12345,
        "play_time": "0:10",
        "play_minutes": 10,
        "rom": "pokered",
    }
    committed_payload = {
        "version": 1,
        **identity,
        "warps": {},
        "crossed_connections": {
            "0,north": {"map_id": 12, "name": "Route 1"},
        },
    }
    live_payload = {
        "version": 1,
        "player_name": "RED",
        "player_id": 12345,
        "play_time": "0:25",
        "play_minutes": 25,
        "rom": "pokered",
        "warps": {},
        "crossed_connections": {
            "0,north": {"map_id": 99, "name": "Corrupted"},
            "12,north": {"map_id": 1, "name": "Viridian City"},
            "1,south": {"map_id": 12, "name": "Route 1"},
        },
    }
    committed_path.write_text(json.dumps(committed_payload), encoding="utf-8")
    live_path.write_text(json.dumps(live_payload), encoding="utf-8")

    dirty_calls = 0

    def mark_dirty() -> None:
        nonlocal dirty_calls
        dirty_calls += 1

    mem = WorldMemory(on_dirty=mark_dirty)
    mem.restore(history_from_payload(committed_payload))
    report = mem.merge_live_warps(committed_payload, identity, committed_path)
    assert report["connections_added_from_live"] == 2
    assert dirty_calls == 1
    assert mem.crossed_connections["0,north"] == {"map_id": 12, "name": "Route 1"}
    assert mem.crossed_connections["12,north"] == {"map_id": 1, "name": "Viridian City"}
    assert mem.crossed_connections["1,south"] == {"map_id": 12, "name": "Route 1"}

    wrong_trainer = {**identity, "player_id": 99999}
    other_mem = WorldMemory()
    other_mem.restore(history_from_payload(committed_payload))
    skipped = other_mem.merge_live_warps(committed_payload, wrong_trainer, committed_path)
    assert "live_skip" in skipped
    assert "12,north" not in other_mem.crossed_connections
    assert "connections_added_from_live" not in skipped


def test_mart_buy_list_without_solid_cursor_decodes_as_mart_menu() -> None:
    symbols = SymbolMap(labels=dict(_LABELS))
    tiles = _blank_tiles()
    _draw_box(tiles, 0, 11, 2, 19)
    _put(tiles, 1, 13, _encode("¥5000"))
    _draw_box(tiles, 2, 4, 12, 19)
    _put(tiles, 4, 6, _encode("POKé BALL"))
    _put(tiles, 5, 14, _encode("¥200"))
    _put(tiles, 6, 6, _encode("SUPER POTION"))
    _put(tiles, 7, 14, _encode("¥700"))
    _put(tiles, 8, 6, _encode("ICE HEAL"))
    _put(tiles, 9, 14, _encode("¥250"))
    _put(tiles, 10, 6, _encode("AWAKENING"))
    _put(tiles, 11, 14, _encode("¥200"))
    tiles[11 * TILEMAP_WIDTH + 18] = 0xEE
    _draw_box(tiles, 12, 0, 17, 19)
    _put(tiles, 14, 1, _encode("Take your time."))

    memory = _memory_with(
        tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTextBoxID=0x01,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=1,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=0,
    )
    menu = read_menu_state(symbols, _reader(memory))
    assert menu == {
        "kind": "mart",
        "cursor": 1,
        "selected": "SUPER POTION ¥700",
        "items": [
            "POKé BALL ¥200",
            "SUPER POTION ¥700",
            "ICE HEAL ¥250",
            "AWAKENING ¥200",
        ],
        "scroll_offset": 0,
    }

    pokemon = {
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 0,
        "text_state": 0x01,
        "top_menu_x": 5,
        "top_menu_y": 4,
        "menu_state": 9,
        "max_menu_item": 3,
        "list_menu_id": LIST_MENU_PRICED_ITEM,
        "list_scroll_offset": 0,
    }
    status: dict[str, Any] = {}
    attach_gen1_perception(status, pokemon, symbols, _reader(memory))
    assert status["control"] == "MENU"
    assert status["menu"] == {
        "kind": "mart",
        "cursor": 3,
        "selected": "AWAKENING ¥200",
        "items": [
            "POKé BALL ¥200",
            "SUPER POTION ¥700",
            "ICE HEAL ¥250",
            "AWAKENING ¥200",
        ],
        "scroll_offset": 0,
    }

    stale_dlg_tiles = _blank_tiles()
    _draw_box(stale_dlg_tiles, 12, 0, 17, 19)
    _put(stale_dlg_tiles, 14, 1, _encode("Thank you!"))
    stale_dlg_tiles[16 * TILEMAP_WIDTH + 18] = 0xEE
    stale_dlg_mem = _memory_with(
        stale_dlg_tiles,
        wFontLoaded=1,
        hWY=0x80,
        wTextBoxID=0x01,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=0,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=0,
    )
    assert read_menu_state(symbols, _reader(stale_dlg_mem)) is None

    suspended_tiles = list(tiles)
    suspended_tiles[4 * TILEMAP_WIDTH + 5] = 0xEC
    suspended_tiles[16 * TILEMAP_WIDTH + 18] = 0xEE
    suspended_mem = _memory_with(
        suspended_tiles,
        wFontLoaded=1,
        hWY=0x00,
        wTextBoxID=0x01,
        wTopMenuItemX=5,
        wTopMenuItemY=4,
        wCurrentMenuItem=0,
        wMaxMenuItem=3,
        wListMenuID=LIST_MENU_PRICED_ITEM,
        wListScrollOffset=0,
    )
    assert read_menu_state(symbols, _reader(suspended_mem)) is None

