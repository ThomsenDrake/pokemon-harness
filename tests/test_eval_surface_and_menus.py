from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

from env.gamestate import read_game_status
from env.symbols import SymbolMap
from env.text_gen1 import (
    LIST_MENU_ITEM,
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
    SYSTEM_PROMPT,
    TOOLS,
    system_prompt_for_config,
)
from harness.config import HarnessConfig, build_run_manifest
from harness.durable_memory import durable_payload, history_from_payload
from harness.examples.gym_agent import GymAgent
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
        "scroll_offset": 0,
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
    assert 'ACTIVE MENU (yes_no): cursor=0 ("YES") | items: YES, NO' in yn_text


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
        tool_schemas=TOOLS,
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    default_stream_manifest = build_run_manifest(
        stream_cfg,
        tool_schemas=TOOLS,
        resolved_model="openai/gpt-5-nano",
        git_sha="abc",
        git_dirty=False,
    )
    assert default_eval_manifest["system_prompt_sha256"] == expected_eval_sha
    assert default_stream_manifest["system_prompt_sha256"] == expected_stream_sha
