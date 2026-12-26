"""Gen 1 control, facing, and tilemap text readers on synthetic WRAM."""
from __future__ import annotations

from env.symbols import SymbolMap
from env.text_gen1 import (
    TILEMAP_SIZE,
    TILEMAP_WIDTH,
    attach_gen1_perception,
    classify_control,
    decode_tilemap,
    facing_name,
    in_front_target,
    read_screen_text,
    read_tilemap,
    text_box_open,
)
from harness.eval.metrics import compute_metrics, turn_in_dialogue
from tests.test_gym_agent import make_agent
from unittest.mock import patch

# pret pokered.sym / pokeblue.sym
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
    "wSpritePlayerStateData1FacingDirection": 0xC109,
    "wXCoord": 0xD362,
    "wYCoord": 0xD361,
}

# Charmap tiles used in the dialogue fixture.
_TILE = {
    " ": 0x7F,
    "┌": 0x79,
    "─": 0x7A,
    "┐": 0x7B,
    "│": 0x7C,
    "└": 0x7D,
    "┘": 0x7E,
    "▼": 0xEE,
    "▶": 0xED,
    "'": 0xE0,
    "!": 0xE7,
    ".": 0xE8,
    ",": 0xF4,
    ":": 0x9C,
    "?": 0xE6,
    "é": 0xBA,
}
for i, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
    _TILE[ch] = 0x80 + i
for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz"):
    _TILE[ch] = 0xA0 + i
for i, ch in enumerate("0123456789"):
    _TILE[ch] = 0xF6 + i
_TILE["/"] = 0xF3


def _encode(text: str) -> list[int]:
    return [_TILE[ch] for ch in text]


def _blank_tilemap(fill: int = 0x00) -> list[int]:
    return [fill] * TILEMAP_SIZE


def _write_start_menu(tiles: list[int]) -> None:
    """pret DrawStartMenu without the Pokédex: box at (10,0), items from (12,2)."""
    def put(row: int, col: int, values: list[int]) -> None:
        start = row * TILEMAP_WIDTH + col
        tiles[start : start + len(values)] = values

    put(0, 10, [0x79] + [0x7A] * 8 + [0x7B])
    for row in range(1, 13):
        put(row, 10, [0x7C] + [0x7F] * 8 + [0x7C])
    put(13, 10, [0x7D] + [0x7A] * 8 + [0x7E])
    put(2, 11, [0xED] + _encode("POKéMON"))
    put(4, 12, _encode("ITEM"))
    put(6, 12, _encode("BLUE"))
    put(8, 12, _encode("SAVE"))
    put(10, 12, _encode("OPTION"))
    put(12, 12, _encode("EXIT"))


def _write_box(tiles: list[int], line1: str, line2: str = "") -> None:
    """Standard Gen 1 dialogue box: border at rows 12-17, text on rows 14 and 16."""
    def put(row: int, col: int, values: list[int]) -> None:
        start = row * TILEMAP_WIDTH + col
        tiles[start : start + len(values)] = values

    put(12, 0, [0x79] + [0x7A] * 18 + [0x7B])
    for row in range(13, 17):
        put(row, 0, [0x7C] + [0x7F] * 18 + [0x7C])
    put(17, 0, [0x7D] + [0x7A] * 18 + [0x7E])
    put(14, 1, _encode(line1))
    if line2:
        put(16, 1, _encode(line2))
    tiles[16 * TILEMAP_WIDTH + 18] = 0xEE  # ▼ continue arrow


def _memory_from_tiles(tiles: list[int]) -> dict[int, int]:
    memory = {0xC3A0 + i: tiles[i] for i in range(TILEMAP_SIZE)}
    memory[0xCFC4] = 0
    memory[0xFFB0] = 0x90
    memory[0xD057] = 0
    memory[0xC109] = 0x04  # UP
    memory[0xD362] = 4
    memory[0xD361] = 5
    return memory


def _read(memory: dict[int, int]):
    return lambda address: memory.get(address, 0)


def test_charmap_decodes_dialogue_box_and_skips_borders() -> None:
    tiles = _blank_tilemap()
    _write_box(tiles, "Hi RED!", "It's a PC.")
    text = decode_tilemap(tiles)
    assert "Hi RED!" in text
    assert "It's a PC." in text
    assert "┌" not in text
    assert "│" not in text
    assert "▼" in text


def test_charmap_ignores_overworld_tiles_and_empty_map() -> None:
    assert decode_tilemap(_blank_tilemap(0x01)) == ""
    tiles = _blank_tilemap(0x2A)
    _write_box(tiles, "OAK: Hello")
    assert decode_tilemap(tiles).startswith("OAK: Hello")


def test_charmap_ignores_scenery_54_and_decodes_poke_letters() -> None:
    tiles = _blank_tilemap(0x54)
    _write_box(tiles, "POKé MART")
    text = decode_tilemap(tiles)
    assert "POKé MART" in text
    assert text.count("POKé") == 1
    assert "POKéPOKé" not in text


def test_read_tilemap_and_screen_text_require_open_box() -> None:
    tiles = _blank_tilemap()
    _write_box(tiles, "BILL: Hello!")
    memory = _memory_from_tiles(tiles)
    symbols = SymbolMap(labels=dict(_LABELS))
    assert read_tilemap(symbols, _read(memory)) == tiles
    closed = {"font_loaded": 0, "window_y": 0x90}
    assert read_screen_text(symbols, _read(memory), closed) is None
    opened = {"font_loaded": 1, "window_y": 0x80}
    text = read_screen_text(symbols, _read(memory), opened)
    assert text is not None and "BILL: Hello!" in text
    missing = SymbolMap(labels={})
    assert read_tilemap(missing, _read(memory)) is None


def test_classify_control_overworld_dialogue_menu_battle() -> None:
    overworld = {"font_loaded": 0, "window_y": 0x90, "in_battle": 0}
    assert classify_control(overworld, {}) == "OVERWORLD"
    dialogue = {"font_loaded": 1, "window_y": 0x80, "in_battle": 0, "text_state": 1}
    assert classify_control(dialogue, {}) == "DIALOGUE"
    battle = {"font_loaded": 1, "window_y": 0, "in_battle": 1}
    assert classify_control(battle, {"battle": {"kind": "wild"}}) == "BATTLE"
    yes_no = {
        "font_loaded": 1,
        "window_y": 0x70,
        "in_battle": 0,
        "text_state": 0x14,
        "max_menu_item": 1,
        "menu_state": 0,
        "menu_watched_keys": 0x03,
        "menu_exit_method": 0,
        "top_menu_y": 8,
        "top_menu_x": 1,
    }
    assert classify_control(yes_no, {}) == "MENU"
    start = {
        "font_loaded": 1,
        "window_y": 0x00,
        "in_battle": 0,
        "top_menu_x": 0x0B,
        "top_menu_y": 0x02,
        "max_menu_item": 6,
        "text_state": 0,
    }
    start_tiles = _blank_tilemap()
    _write_start_menu(start_tiles)
    assert classify_control(start, {}) == "MENU"
    assert classify_control(start, {}, start_tiles) == "MENU"
    leftover_start = dict(start)
    leftover_start["font_loaded"] = 0
    leftover_start["window_y"] = 0x90
    leftover_start["text_state"] = 1
    assert classify_control(leftover_start, {}) == "OVERWORLD"
    dialogue_after_start = dict(leftover_start)
    dialogue_after_start["font_loaded"] = 1
    dialogue_after_start["window_y"] = 0x80
    dialogue_tiles = _blank_tilemap()
    _write_box(dialogue_tiles, "MOM: Right.")
    assert classify_control(dialogue_after_start, {}, dialogue_tiles) == "DIALOGUE"
    leftover = dict(yes_no)
    leftover["menu_exit_method"] = 2
    leftover["text_state"] = 1
    leftover["font_loaded"] = 0
    leftover["window_y"] = 0x90
    assert classify_control(leftover, {}) == "OVERWORLD"
    greeting = {
        "font_loaded": 1,
        "window_y": 0x80,
        "in_battle": 0,
        "text_state": 1,
        "max_menu_item": 2,
    }
    shop = {
        "font_loaded": 1,
        "window_y": 0x70,
        "in_battle": 0,
        "text_state": 0x15,
        "max_menu_item": 2,
        "top_menu_x": 1,
        "top_menu_y": 1,
        "menu_state": 0,
    }
    shop_moved = dict(shop)
    shop_moved["menu_state"] = 1
    assert classify_control(greeting, {}) == "DIALOGUE"
    assert classify_control(shop, {}) == "MENU"
    assert classify_control(shop_moved, {}) == "MENU"
    closed_shop = dict(shop)
    closed_shop["font_loaded"] = 0
    closed_shop["window_y"] = 0x90
    assert classify_control(closed_shop, {}) == "OVERWORLD"
    assert classify_control({"x": 1, "y": 2}, {}) is None
    assert text_box_open(dialogue) is True
    assert text_box_open(overworld) is False


def test_facing_and_in_front_use_sprite_and_bg_labels() -> None:
    assert facing_name(0x00) == "DOWN"
    assert facing_name(0x04) == "UP"
    assert facing_name(0x08) == "LEFT"
    assert facing_name(0x0C) == "RIGHT"
    objects = [{"x": 4, "y": 4, "sprite_id": 0x0C, "sprite_name": "super nerd"}]
    bg = [{"x": 1, "y": 4, "kind": "PC/computer"}]
    assert (
        in_front_target(x=4, y=5, facing="UP", objects=objects, bg_objects=bg)
        == "super nerd at (4,4)"
    )
    assert (
        in_front_target(x=1, y=5, facing="UP", objects=objects, bg_objects=bg)
        == "PC/computer at (1,4)"
    )
    assert in_front_target(x=4, y=5, facing="DOWN", objects=objects) == "tile (4,6)"


def test_attach_gen1_perception_fills_status_fields() -> None:
    tiles = _blank_tilemap()
    _write_box(tiles, "Hi there!")
    memory = _memory_from_tiles(tiles)
    memory[0xCFC4] = 1
    memory[0xFFB0] = 0x80
    symbols = SymbolMap(labels=dict(_LABELS))
    status: dict = {
        "objects": [{"x": 4, "y": 4, "sprite_name": "super nerd"}],
        "bg_objects": [],
    }
    pokemon = {
        "font_loaded": 1,
        "window_y": 0x80,
        "in_battle": 0,
        "facing": 0x04,
        "x": 4,
        "y": 5,
        "text_state": 1,
    }
    attach_gen1_perception(status, pokemon, symbols, _read(memory))
    assert status["control"] == "DIALOGUE"
    assert status["facing"] == "UP"
    assert status["in_front"] == "super nerd at (4,4)"
    assert "Hi there!" in status["screen_text"]


def test_observation_includes_control_facing_text_and_last_input() -> None:
    agent = make_agent()
    agent._last_input_line = 'LAST INPUT: press("buttons":["A"]) -> dialogue opened'
    status = {
        "map_id": 88,
        "map_name": "Bills House",
        "party": [],
        "badges": [],
        "money": 0,
        "control": "DIALOGUE",
        "screen_text": "Hi there!",
        "objects": [{"x": 4, "y": 4, "sprite_name": "super nerd", "stationary": True}],
        "in_front": "super nerd at (4,4)",
    }
    pokemon = {
        "x": 4,
        "y": 5,
        "facing": 0x04,
        "font_loaded": 1,
        "window_y": 0x80,
        "in_battle": 0,
        "text_state": 1,
    }
    with patch.object(agent, "state", return_value={"pokemon": pokemon, "status": status}):
        text = agent._observation_text(status)
        fields = agent._perception_log_fields(status)
    assert "CONTROL: DIALOGUE" in text
    assert "FACING: UP | IN FRONT: super nerd at (4,4)" in text
    assert 'ON-SCREEN TEXT: "Hi there!"' in text
    assert 'LAST INPUT: press("buttons":["A"]) -> dialogue opened' in text
    assert fields["control"] == "DIALOGUE"
    assert fields["facing"] == "UP"
    assert fields["screen_text"] == "Hi there!"
    assert fields["last_input"].startswith("LAST INPUT:")


def test_last_input_reports_dialogue_and_nothing_changed() -> None:
    agent = make_agent()
    overworld = {
        "map_id": 88,
        "map_name": "Bills House",
        "x": 4,
        "y": 5,
        "facing": "UP",
        "control": "OVERWORLD",
        "dialogue": False,
        "menu": False,
        "battle": False,
        "screen_text": "",
    }
    page1 = {
        **overworld,
        "control": "DIALOGUE",
        "dialogue": True,
        "screen_text": "Hi there!",
    }
    page2 = {**page1, "screen_text": "Come in."}
    snapshots = [
        overworld, page1,  # open
        page1, page2,  # advance
        page2, overworld,  # close
        overworld, overworld,  # nothing
    ]
    calls = {"n": 0}

    def fake_snapshot() -> dict:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"pressed": ["A"]}
    ):
        agent._execute_tool("press", {"buttons": ["A"]})
        assert agent._last_input_line == 'LAST INPUT: press("buttons":["A"]) -> dialogue opened'
        agent._execute_tool("press", {"buttons": ["A"]})
        assert "dialogue advanced" in (agent._last_input_line or "")
        agent._execute_tool("press", {"buttons": ["A"]})
        assert "dialogue closed" in (agent._last_input_line or "")
        agent._execute_tool("press", {"buttons": ["A"]})
        assert agent._last_input_line == 'LAST INPUT: press("buttons":["A"]) -> nothing changed'


def test_last_input_reports_shop_cursor_as_menu_not_dialogue() -> None:
    agent = make_agent()
    greeting = {
        "map_id": 42,
        "map_name": "Viridian Mart",
        "x": 2,
        "y": 5,
        "facing": "UP",
        "control": "DIALOGUE",
        "dialogue": True,
        "menu": False,
        "battle": False,
        "screen_text": "Hi! May I help you?",
    }
    buy = {
        **greeting,
        "control": "MENU",
        "dialogue": False,
        "menu": True,
        "screen_text": "BUY / SELL / QUIT",
    }
    sell = {**buy, "screen_text": "BUY / SELL / QUIT", "menu_cursor": 1}
    sell["screen_text"] = "▶SELL"
    snapshots = [greeting, buy, buy, sell]
    calls = {"n": 0}

    def fake_snapshot() -> dict:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"pressed": ["A"]}
    ):
        agent._execute_tool("press", {"buttons": ["A"]})
        assert "menu opened" in (agent._last_input_line or "")
        assert "dialogue advanced" not in (agent._last_input_line or "")
        agent._execute_tool("press", {"buttons": ["DOWN"]})
        assert "dialogue advanced" not in (agent._last_input_line or "")
        assert "text changed" in (agent._last_input_line or "")


def test_last_input_reports_battle_hp_and_pp() -> None:
    agent = make_agent()
    before = {
        "map_id": 12,
        "map_name": "Route 1",
        "x": 4,
        "y": 5,
        "facing": "UP",
        "control": "BATTLE",
        "dialogue": False,
        "menu": False,
        "battle": True,
        "screen_text": "FIGHT / PKMN / ITEM / RUN",
        "enemy_hp": 20,
        "my_hp": 18,
        "move_pp": ((1, 35), (2, 30)),
    }
    after = {
        **before,
        "enemy_hp": 12,
        "move_pp": ((1, 34), (2, 30)),
    }
    snapshots = [before, after]
    calls = {"n": 0}

    def fake_snapshot() -> dict:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"used_slot": 1}
    ):
        agent._execute_tool("battle_move", {"slot": 1})
    line = agent._last_input_line or ""
    assert "nothing changed" not in line
    assert "enemy HP 20->12" in line
    assert "PP 35->34" in line
    assert line.startswith('LAST INPUT: battle_move("slot":1)')


def _write_battle_hud(tiles: list[int]) -> None:
    """Gen 1 battle HUD: names, levels, and HP digits sit outside the text box."""
    def put(row: int, col: int, text: str) -> None:
        start = row * TILEMAP_WIDTH + col
        values = _encode(text)
        tiles[start : start + len(values)] = values

    put(0, 1, "PIDGEY")
    put(1, 1, "3")
    put(8, 10, "BLASTOISE")
    put(9, 10, "46")
    put(10, 11, "119/158")
    # HP-bar related punctuation that used to leak into ON-SCREEN TEXT.
    tiles[9 * TILEMAP_WIDTH + 9] = 0x6D
    tiles[9 * TILEMAP_WIDTH + 10] = 0x70


def _transition_tilemap() -> list[int]:
    """Black-bordered battle transition: HUD/window tiles decode as digits."""
    return [0xFF] * TILEMAP_SIZE


def _put(tiles: list[int], row: int, col: int, values: list[int]) -> None:
    start = row * TILEMAP_WIDTH + col
    tiles[start : start + len(values)] = values


def _write_fight_menu(tiles: list[int], cursor_row: int = 13) -> None:
    """pret MoveSelectionMenu + PrintMenuItem after the boxes are joined.

    TYPE/PP box: (0,8)-(10,12). Move list: (4,12)-(19,17), with row 12
    columns 0-10 overwritten by the TYPE box bottom. Moves print at (6,13).
    The 1-based cursor sits at column 5 on the selected move row.
    """
    _write_battle_hud(tiles)
    _put(tiles, 8, 0, [0x79] + [0x7A] * 9 + [0x7B])
    for row in range(9, 12):
        _put(tiles, row, 0, [0x7C] + [0x7F] * 9 + [0x7C])
    _put(tiles, 12, 0, [0x7D] + [0x7A] * 9 + [0x7E])
    _put(tiles, 9, 1, _encode("TYPE/"))
    _put(tiles, 10, 2, _encode("NORMAL"))
    _put(tiles, 11, 5, _encode("35/35"))
    _put(tiles, 12, 11, [0x7A] * 8 + [0x7B])
    for row in range(13, 17):
        tiles[row * TILEMAP_WIDTH + 4] = 0x7C
        tiles[row * TILEMAP_WIDTH + 19] = 0x7C
        _put(tiles, row, 5, [0x7F] * 14)
    _put(tiles, 17, 4, [0x7D] + [0x7A] * 14 + [0x7E])
    _put(tiles, 13, 6, _encode("TACKLE"))
    _put(tiles, 14, 6, _encode("GROWL"))
    tiles[cursor_row * TILEMAP_WIDTH + 5] = 0xED


def _write_party_menu(tiles: list[int], cursor_row: int = 1) -> None:
    """pret DrawPartyMenu: names at (3, even row), cursor at (0, odd row)."""
    for i in range(TILEMAP_SIZE):
        tiles[i] = 0x7F
    _put(tiles, 0, 3, _encode("CHARMANDER"))
    _put(tiles, 1, 4, _encode("20/20"))
    _put(tiles, 2, 3, _encode("SQUIRTLE"))
    _put(tiles, 3, 4, _encode("18/18"))
    tiles[cursor_row * TILEMAP_WIDTH] = 0xED
    _write_box(tiles, "Bring out which")
    tiles[16 * TILEMAP_WIDTH + 18] = 0x7F


def test_start_menu_box_still_decodes() -> None:
    tiles = _blank_tilemap(0x2A)
    _write_start_menu(tiles)
    text = decode_tilemap(tiles)
    assert "ITEM" in text
    assert "SAVE" in text
    assert "EXIT" in text


def test_dialogue_fixture_keeps_partial_and_full_lines() -> None:
    tiles = _blank_tilemap(0x2A)
    _write_box(tiles, "Hey! Stay out!", "It's not your")
    text = decode_tilemap(tiles)
    assert text == "Hey! Stay out! / It's not your ▼"
    partial = _blank_tilemap(0x2A)
    _write_box(partial, "Hey! St")
    partial_text = decode_tilemap(partial)
    assert "Hey! St" in partial_text
    assert "▼" in partial_text


def test_battle_message_box_excludes_hud_tiles() -> None:
    tiles = _blank_tilemap()
    _write_battle_hud(tiles)
    _write_box(tiles, "BLASTOISE gained", "319 EXP. Points!")
    text = decode_tilemap(tiles)
    assert "BLASTOISE gained" in text
    assert "319 EXP. Points!" in text
    assert "PIDGEY" not in text
    assert "119/158" not in text
    assert "':" not in text
    assert text.count("BLASTOISE") == 1


def test_transition_and_battle_hud_emit_no_screen_text() -> None:
    assert decode_tilemap(_transition_tilemap()) == ""
    hud = _blank_tilemap()
    _write_battle_hud(hud)
    assert decode_tilemap(hud) == ""
    memory = _memory_from_tiles(hud)
    symbols = SymbolMap(labels=dict(_LABELS))
    battle = {"font_loaded": 1, "window_y": 0, "in_battle": 1}
    assert read_screen_text(symbols, _read(memory), battle) is None
    transition = _memory_from_tiles(_transition_tilemap())
    assert read_screen_text(symbols, _read(transition), battle) is None
    party_leftover = dict(battle)
    party_leftover["top_menu_y"] = 0x01
    party_leftover["top_menu_x"] = 0x00
    assert read_screen_text(symbols, _read(memory), party_leftover) is None


def test_fight_menu_keeps_move_names_and_cursor() -> None:
    tiles = _blank_tilemap()
    _write_fight_menu(tiles, cursor_row=13)
    fight = {
        "font_loaded": 1,
        "window_y": 0,
        "in_battle": 1,
        "top_menu_y": 0x0C,
        "top_menu_x": 0x05,
    }
    text = decode_tilemap(tiles, fight)
    assert "TACKLE" in text
    assert "GROWL" in text
    assert "▶" in text
    assert "NORMAL" in text
    assert "35/35" in text
    assert "PIDGEY" not in text
    assert "119/158" not in text
    moved = _blank_tilemap()
    _write_fight_menu(moved, cursor_row=14)
    moved_text = decode_tilemap(moved, fight)
    assert moved_text != text
    assert "▶GROWL" in moved_text.replace(" ", "")
    memory = _memory_from_tiles(tiles)
    symbols = SymbolMap(labels=dict(_LABELS))
    live = read_screen_text(symbols, _read(memory), fight)
    assert live is not None and "TACKLE" in live and "▶" in live
    wrong_menu = dict(fight)
    wrong_menu["top_menu_y"] = 0x0E
    wrong_menu["top_menu_x"] = 0x0F
    assert "TACKLE" not in decode_tilemap(tiles, wrong_menu)


def test_party_menu_keeps_roster_and_cursor_for_last_input() -> None:
    tiles = _blank_tilemap()
    _write_party_menu(tiles, cursor_row=1)
    party = {
        "font_loaded": 1,
        "window_y": 0,
        "in_battle": 1,
        "top_menu_y": 0x01,
        "top_menu_x": 0x00,
    }
    text = decode_tilemap(tiles, party)
    assert "CHARMANDER" in text
    assert "SQUIRTLE" in text
    assert "▶" in text
    assert "Bring out which" in text
    moved = _blank_tilemap()
    _write_party_menu(moved, cursor_row=3)
    moved_text = decode_tilemap(moved, party)
    assert moved_text != text
    assert decode_tilemap(tiles) == "Bring out which"
    memory = _memory_from_tiles(tiles)
    symbols = SymbolMap(labels=dict(_LABELS))
    live = read_screen_text(symbols, _read(memory), party)
    assert live is not None and "CHARMANDER" in live and "▶" in live

    agent = make_agent()
    before = {
        "map_id": 12,
        "map_name": "Route 1",
        "x": 5,
        "y": 5,
        "facing": "DOWN",
        "control": "BATTLE",
        "dialogue": False,
        "menu": False,
        "battle": True,
        "screen_text": text,
    }
    after = dict(before)
    after["screen_text"] = moved_text
    snapshots = [before, after]
    calls = {"n": 0}

    def fake_snapshot() -> dict:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"pressed": "DOWN"}
    ):
        agent._execute_tool("press", {"buttons": ["DOWN"]})
    line = agent._last_input_line or ""
    assert "text changed" in line
    assert "nothing changed" not in line


def test_last_input_reports_goto_no_path_blocked_interrupted_and_door_hint() -> None:
    agent = make_agent()
    pose = {
        "map_id": 3,
        "map_name": "Cerulean City",
        "x": 20,
        "y": 12,
        "facing": "DOWN",
        "control": "OVERWORLD",
        "dialogue": False,
        "menu": False,
        "battle": False,
        "screen_text": "",
    }
    snapshots = [pose, pose]
    calls = {"n": 0}

    def fake_snapshot() -> dict:
        index = min(calls["n"], len(snapshots) - 1)
        calls["n"] += 1
        return dict(snapshots[index])

    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent,
        "_dispatch_tool",
        return_value={
            "no_path": True,
            "message": "use door (27,11) first: reachable via (27,11) -> Cerulean Trashed House -> exit (27,9)",
        },
    ):
        agent._execute_tool("goto", {"x": 27, "y": 9})
    line = agent._last_input_line or ""
    assert "nothing changed" not in line
    assert "no_path" in line
    assert "use door (27,11) first: reachable via (27,11) -> Cerulean Trashed House -> exit (27,9)" in line

    calls["n"] = 0
    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent,
        "_dispatch_tool",
        return_value={"no_path": True, "blocked_by_object": "youngster"},
    ):
        agent._execute_tool("goto", {"x": 12, "y": 8})
    blocked_goto = agent._last_input_line or ""
    assert "no_path" in blocked_goto
    assert "blocked by object youngster" in blocked_goto
    assert "nothing changed" not in blocked_goto

    calls["n"] = 0
    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"moved": False, "walked": 0}
    ):
        agent._execute_tool("move", {"direction": "UP", "steps": 1})
    assert "blocked" in (agent._last_input_line or "")
    assert "nothing changed" not in (agent._last_input_line or "")

    calls["n"] = 0
    with patch.object(agent, "_perception_snapshot", side_effect=fake_snapshot), patch.object(
        agent, "_dispatch_tool", return_value={"interrupted": "interrupted by wild battle"}
    ):
        agent._execute_tool("goto", {"x": 10, "y": 4})
    interrupted = agent._last_input_line or ""
    assert "interrupted" in interrupted
    assert "nothing changed" not in interrupted


def test_metrics_use_control_for_dialogue_vs_menu() -> None:
    turns = [
        {
            "turn": 1,
            "map_id": 88,
            "x": 4,
            "y": 5,
            "in_dialogue": True,
            "control": "MENU",
            "objective": "ss-ticket",
            "facing": "UP",
            "target": "slot:1",
            "action_tool": "press",
            "action_args": {"buttons": ["A"]},
            "exits": [{"x": 3, "y": 7}],
        },
        {
            "turn": 2,
            "map_id": 88,
            "x": 4,
            "y": 5,
            "in_dialogue": True,
            "control": "DIALOGUE",
            "objective": "ss-ticket",
            "facing": "UP",
            "target": "slot:1",
            "action_tool": "goto",
            "action_args": {"x": 3, "y": 7},
            "exits": [{"x": 3, "y": 7}],
        },
    ]
    assert turn_in_dialogue(turns[0]) is False
    assert turn_in_dialogue(turns[1]) is True
    metrics = compute_metrics(turns)
    assert metrics["dialogue_turns"] == 1
    assert metrics["overworld_turns"] == 1
    assert metrics["goto_attempts_dialogue"] == 1
    # Legacy snapshots without CONTROL still use in_dialogue.
    assert turn_in_dialogue({"in_dialogue": True}) is True
