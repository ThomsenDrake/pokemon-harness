"""Gen 1 on-screen text, input-control mode, and facing from WRAM.

Tile ids in ``wTileMap`` match pret ``constants/charmap.asm`` once the font is
loaded: PlaceString writes those codes straight into the 20x18 tilemap.
Dialogue boxes use the border tiles ``┌─┐│└┘`` ($79-$7E). This module only
decodes tiles that have already been drawn; it does not read script text from
the ROM.

Control mode uses labels the harness already loads (``wFontLoaded``, ``hWY``,
``wIsInBattle``, menu bytes, ``wJoyIgnore``, ``wStatusFlags5``). No map- or
story-specific knowledge.
"""
from __future__ import annotations

import re
from typing import Any, Callable

from env.sprites_gen1 import sprite_label
from env.symbols import SymbolMap, read_pokemon_labels

ReadByte = Callable[[int], int]

TILEMAP_WIDTH = 20
TILEMAP_HEIGHT = 18
TILEMAP_SIZE = TILEMAP_WIDTH * TILEMAP_HEIGHT
MAX_SCREEN_TEXT = 180

WINDOW_HIDDEN_Y = 0x90
BIT_FONT_LOADED = 1 << 0
# pret DisplayTwoOptionMenu / START menu / mart Buy-Sell-Quit (same bytes the
# Gym Agent already uses). START cursor layout survives closing the menu.
TEXT_BOX_TWO_OPTION = 0x14
TEXT_BOX_BUY_SELL_QUIT = 0x15
YES_NO_MAX_MENU_ITEM = 1
BUY_SELL_QUIT_MAX_MENU_ITEM = 2
PAD_A = 0x01
PAD_B = 0x02
TWO_OPTION_CHOSE_FIRST = 1
TWO_OPTION_CHOSE_SECOND = 2
START_MENU_TOP_X = 0x0B
START_MENU_TOP_Y = 0x02
START_MENU_MAX_NO_DEX = 6
START_MENU_MAX_DEX = 7
START_MENU_BOX_LEFT = 10
BATTLE_ACTION_MENU_Y = 0x0E
# pret MoveSelectionMenu regular list: cursor X/Y after the joined TYPE box.
FIGHT_MOVE_MENU_Y = 0x0C
FIGHT_MOVE_MENU_X = 0x05
# pret PartyMenuInit. Names sit on even rows; the cursor is on the odd row below.
PARTY_MENU_Y = 0x01
PARTY_MENU_X = 0x00
PARTY_MENU_LAST_ROW = 11
TILE_BORDER_TL = 0x79
TILE_BORDER_H = 0x7A
TILE_BORDER_V = 0x7C
TILE_BORDER_TR = 0x7B
TILE_BORDER_BL = 0x7D
TILE_BORDER_BR = 0x7E
TILE_LETTER_P = 0x8F
TILE_CURSOR = 0xED
TILE_CURSOR_HOLLOW = 0xEC
TILE_DOWN_ARROW = 0xEE
LIST_MENU_PC_POKEMON = 0x00
LIST_MENU_MOVES = 0x01
LIST_MENU_PRICED_ITEM = 0x02
LIST_MENU_ITEM = 0x03
LIST_MENU_SPECIAL = 0x04

_PC_MENU_MARKERS = (
    "WITHDRAW",
    "DEPOSIT",
    "RELEASE",
    "CHANGE BOX",
    "LOG OFF",
    "'S PC",
    "SEE YA",
)
_PC_CONTEXT_MARKERS = ("PC", "WITHDRAW", "DEPOSIT", "RELEASE", "BOX")
_BATTLE_ACTION_TOKENS = frozenset({"FIGHT", "PKMN", "ITEM", "RUN"})
_QUANTITY_PICKER_RE = re.compile(r"^×\s*(\d+)(?:\s+¥\s*([\d,]+))?$")
_LEVEL_SUBLINE_RE = re.compile(r"^(?::?L|LV)\s*\d+$", re.IGNORECASE)
_KANTO_FLY_DESTINATIONS = frozenset(
    {
        "PALLET TOWN",
        "VIRIDIAN CITY",
        "PEWTER CITY",
        "CERULEAN CITY",
        "LAVENDER TOWN",
        "VERMILION CITY",
        "CELADON CITY",
        "FUCHSIA CITY",
        "CINNABAR ISLAND",
        "INDIGO PLATEAU",
        "SAFFRON CITY",
        "ROUTE 4",
        "ROUTE 10",
    }
)
_FLY_PREFIX_RE = re.compile(r"^(?:FLY|TO)\s+", re.IGNORECASE)

FACING_NAMES = {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}
FACING_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

# pret TextBoxBorder tiles.
_BORDER_TILES = frozenset({0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E})

# Rendered tile id -> text. Control codes that PlaceString expands before
# drawing (player name, $54/# -> POKé letter tiles, etc.) are omitted; the
# tilemap already holds the result. $54 is also a map-graphics tile.
_TILE_CHARS: dict[int, str] = {
    0x6D: ":",
    0x6E: "Lv",
    0x70: "'",
    0x71: "'",
    0x72: '"',
    0x73: '"',
    0x75: "…",
    0x7F: " ",
    0x9A: "(",
    0x9B: ")",
    0x9C: ":",
    0x9D: ";",
    0x9E: "[",
    0x9F: "]",
    0xBA: "é",
    0xBB: "'d",
    0xBC: "'l",
    0xBD: "'s",
    0xBE: "'t",
    0xBF: "'v",
    0xE0: "'",
    0xE1: "PK",
    0xE2: "MN",
    0xE3: "-",
    0xE4: "'r",
    0xE5: "'m",
    0xE6: "?",
    0xE7: "!",
    0xE8: ".",
    0xEC: "▷",
    0xED: "▶",
    0xEE: "▼",
    0xEF: "♂",
    0xF0: "¥",
    0xF1: "×",
    0xF2: ".",
    0xF3: "/",
    0xF4: ",",
    0xF5: "♀",
}
_TILE_CHARS.update({0x80 + i: chr(ord("A") + i) for i in range(26)})
_TILE_CHARS.update({0xA0 + i: chr(ord("a") + i) for i in range(26)})
_TILE_CHARS.update({0xF6 + i: str(i) for i in range(10)})


def text_box_open(pokemon: dict[str, Any] | None) -> bool:
    """True when Gen 1 ``wFontLoaded`` / ``hWY`` show a text box or menu."""
    pokemon = pokemon or {}
    font_loaded = pokemon.get("font_loaded")
    window_y = pokemon.get("window_y")
    if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
        return True
    return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y


def facing_name(facing: Any) -> str | None:
    if isinstance(facing, int):
        return FACING_NAMES.get(facing)
    return None


def _label_int(pokemon: dict[str, Any], key: str) -> int | None:
    value = pokemon.get(key)
    return value if isinstance(value, int) else None


def two_option_menu_ready(pokemon: dict[str, Any] | None) -> bool:
    """True when a live YES/NO box is waiting. Leftover bytes are rejected."""
    pokemon = pokemon or {}
    text_state = _label_int(pokemon, "text_state")
    max_item = _label_int(pokemon, "max_menu_item")
    cursor = _label_int(pokemon, "menu_state")
    watched = _label_int(pokemon, "menu_watched_keys")
    exit_method = _label_int(pokemon, "menu_exit_method")
    top_y = _label_int(pokemon, "top_menu_y")
    if isinstance(exit_method, int) and exit_method in {
        TWO_OPTION_CHOSE_FIRST,
        TWO_OPTION_CHOSE_SECOND,
    }:
        return False
    if isinstance(watched, int) and (watched & (PAD_A | PAD_B)) == 0:
        return False
    if isinstance(cursor, int) and cursor not in {0, 1}:
        return False
    if isinstance(text_state, int):
        if text_state != TEXT_BOX_TWO_OPTION:
            return False
        return max_item in {None, YES_NO_MAX_MENU_ITEM}
    return (
        max_item == YES_NO_MAX_MENU_ITEM
        and isinstance(top_y, int)
        and top_y not in {0, BATTLE_ACTION_MENU_Y}
    )


def start_menu_drawn(tiles: list[int] | bytes | None) -> bool:
    """True when the live START box is on the tilemap (pret DrawStartMenu)."""
    if not tiles or len(tiles) < TILEMAP_SIZE:
        return False
    left = START_MENU_BOX_LEFT
    if int(tiles[left]) != TILE_BORDER_TL or int(tiles[TILEMAP_WIDTH - 1]) != TILE_BORDER_TR:
        return False
    row = 2 * TILEMAP_WIDTH
    if int(tiles[row + left]) != TILE_BORDER_V:
        return False
    first = int(tiles[row + left + 2])
    cursor = int(tiles[row + left + 1])
    return first == TILE_LETTER_P or cursor in {TILE_CURSOR, TILE_CURSOR_HOLLOW}


def start_menu_open(
    pokemon: dict[str, Any] | None,
    tiles: list[int] | bytes | None = None,
) -> bool:
    """True when START is visible. Cursor layout alone survives B and later talk."""
    pokemon = pokemon or {}
    if not text_box_open(pokemon):
        return False
    if _label_int(pokemon, "top_menu_x") != START_MENU_TOP_X:
        return False
    if _label_int(pokemon, "top_menu_y") != START_MENU_TOP_Y:
        return False
    if _label_int(pokemon, "max_menu_item") not in {
        START_MENU_MAX_NO_DEX,
        START_MENU_MAX_DEX,
    }:
        return False
    if tiles is None:
        return True
    return start_menu_drawn(tiles)


def shop_menu_open(pokemon: dict[str, Any] | None) -> bool:
    """True when a mart clerk is waiting on Buy/Sell/Quit."""
    pokemon = pokemon or {}
    if not text_box_open(pokemon):
        return False
    if _label_int(pokemon, "text_state") != TEXT_BOX_BUY_SELL_QUIT:
        return False
    max_item = _label_int(pokemon, "max_menu_item")
    return max_item in {None, BUY_SELL_QUIT_MAX_MENU_ITEM}


def classify_control(
    pokemon: dict[str, Any] | None,
    status: dict[str, Any] | None = None,
    tiles: list[int] | bytes | None = None,
) -> str | None:
    """Return BATTLE / MENU / DIALOGUE / OVERWORLD, or None if unlabeled.

    Fire Red snapshots omit the Gen 1 font/window labels, so they stay None
    and the observation skips the CONTROL line.
    """
    pokemon = pokemon or {}
    status = status or {}
    in_battle = bool(status.get("battle")) or bool(pokemon.get("in_battle"))
    labeled = any(
        pokemon.get(key) is not None
        for key in ("font_loaded", "window_y", "in_battle", "text_state")
    )
    if not labeled and not in_battle:
        return None
    if in_battle:
        return "BATTLE"
    if (
        two_option_menu_ready(pokemon)
        or start_menu_open(pokemon, tiles)
        or shop_menu_open(pokemon)
    ):
        return "MENU"
    if tiles is not None and decode_menu_state(tiles, pokemon) is not None:
        return "MENU"
    if text_box_open(pokemon):
        return "DIALOGUE"
    return "OVERWORLD"


def decode_tile(tile: int) -> str | None:
    """Decode one wTileMap byte. Border tiles and overworld tiles return None."""
    if tile in _BORDER_TILES:
        return None
    return _TILE_CHARS.get(tile)


def _tile_at(tiles: list[int] | bytes, row: int, col: int) -> int:
    return int(tiles[row * TILEMAP_WIDTH + col])


def find_text_boxes(tiles: list[int] | bytes) -> list[tuple[int, int, int, int]]:
    """Return drawn text boxes as (top, left, bottom, right) inclusive corners.

    pret TextBoxBorder writes ┌─┐ / │ │ / └─┘. Battle HUD names and HP digits
    sit outside those borders, so they are not treated as a box.
    """
    if len(tiles) < TILEMAP_SIZE:
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for top in range(TILEMAP_HEIGHT):
        for left in range(TILEMAP_WIDTH):
            if _tile_at(tiles, top, left) != TILE_BORDER_TL:
                continue
            right = left + 1
            while right < TILEMAP_WIDTH and _tile_at(tiles, top, right) == 0x7A:
                right += 1
            if right >= TILEMAP_WIDTH or _tile_at(tiles, top, right) != TILE_BORDER_TR:
                continue
            bottom = top + 1
            while bottom < TILEMAP_HEIGHT and _tile_at(tiles, bottom, left) == TILE_BORDER_V:
                bottom += 1
            if bottom >= TILEMAP_HEIGHT or _tile_at(tiles, bottom, left) not in {
                TILE_BORDER_BL,
                TILE_BORDER_H,
            }:
                continue
            if _tile_at(tiles, bottom, right) not in {
                TILE_BORDER_BR,
                TILE_BORDER_TR,
                TILE_BORDER_H,
            }:
                continue
            if any(_tile_at(tiles, row, right) != TILE_BORDER_V for row in range(top + 1, bottom)):
                continue
            if any(_tile_at(tiles, bottom, col) != TILE_BORDER_H for col in range(left + 1, right)):
                continue
            boxes.append((top, left, bottom, right))
    boxes.sort()
    return boxes


def _decode_box_interior(
    tiles: list[int] | bytes, top: int, left: int, bottom: int, right: int
) -> list[str]:
    return _decode_region(tiles, top + 1, left + 1, bottom - 1, right - 1)


def _decode_region(
    tiles: list[int] | bytes, top: int, left: int, bottom: int, right: int
) -> list[str]:
    """Decode an inclusive tile rectangle. Border and unknown tiles are skipped."""
    lines: list[str] = []
    for row in range(top, bottom + 1):
        chars: list[str] = []
        for col in range(left, right + 1):
            decoded = decode_tile(_tile_at(tiles, row, col))
            if decoded is None:
                continue
            chars.append(decoded)
        text = " ".join("".join(chars).split())
        if text:
            lines.append(text)
    return lines


def fight_move_list_drawn(tiles: list[int] | bytes | None) -> bool:
    """True when the regular Fight list is joined to the TYPE/PP box.

    pret MoveSelectionMenu draws a box at (4,12), then writes ─ at the
    top-left and ┘ at (10,12). PrintMenuItem's TYPE box then covers row 12
    columns 0-10, so find_text_boxes sees the details panel and misses the
    move names. Mimic and relearn lists keep a complete ┌ box and stay on
    the normal path.
    """
    if not tiles or len(tiles) < TILEMAP_SIZE:
        return False
    if _tile_at(tiles, 12, 4) == TILE_BORDER_TL:
        return False
    if _tile_at(tiles, 17, 4) != TILE_BORDER_BL or _tile_at(tiles, 17, 19) != TILE_BORDER_BR:
        return False
    if any(_tile_at(tiles, 17, col) != TILE_BORDER_H for col in range(5, 19)):
        return False
    if any(_tile_at(tiles, row, 4) != TILE_BORDER_V for row in range(13, 17)):
        return False
    if any(_tile_at(tiles, row, 19) != TILE_BORDER_V for row in range(13, 17)):
        return False
    if _tile_at(tiles, 12, 19) != TILE_BORDER_TR:
        return False
    return any(_tile_at(tiles, 12, col) == TILE_BORDER_H for col in range(11, 19))


def _menu_cue_matches(
    pokemon: dict[str, Any] | None, top_y: int, top_x: int
) -> bool:
    """True when menu bytes are absent, or they match this menu."""
    if not pokemon:
        return True
    y = _label_int(pokemon, "top_menu_y")
    x = _label_int(pokemon, "top_menu_x")
    if y is None and x is None:
        return True
    return y == top_y and x == top_x


def fight_move_menu_open(
    tiles: list[int] | bytes | None,
    pokemon: dict[str, Any] | None = None,
) -> bool:
    if not fight_move_list_drawn(tiles):
        return False
    return _menu_cue_matches(pokemon, FIGHT_MOVE_MENU_Y, FIGHT_MOVE_MENU_X)


def party_menu_cursor_drawn(tiles: list[int] | bytes | None) -> bool:
    """True when a party cursor sits on an odd row in column 0."""
    if not tiles or len(tiles) < TILEMAP_SIZE:
        return False
    for row in range(PARTY_MENU_Y, PARTY_MENU_LAST_ROW + 1, 2):
        if _tile_at(tiles, row, PARTY_MENU_X) in {TILE_CURSOR, TILE_CURSOR_HOLLOW}:
            return True
    return False


def party_selection_menu_open(
    tiles: list[int] | bytes | None,
    pokemon: dict[str, Any] | None = None,
) -> bool:
    """True when the unframed party roster and cursor are on screen.

    PartyMenuInit sets Y=1, X=0. The roster is not inside a text box, so a
    box-only decode drops names and the cursor. Require the live menu bytes
    and the cursor tile so battle HUD rows stay excluded.
    """
    if not pokemon or not party_menu_cursor_drawn(tiles):
        return False
    if _label_int(pokemon, "top_menu_y") != PARTY_MENU_Y:
        return False
    if _label_int(pokemon, "top_menu_x") != PARTY_MENU_X:
        return False
    return text_box_open(pokemon) or bool(pokemon.get("in_battle"))


def fly_map_destination(
    tiles: list[int] | bytes | None,
    pokemon: dict[str, Any] | None = None,
    *,
    boxes: list[tuple[int, int, int, int]] | None = None,
) -> str | None:
    """Decode the unframed row-0 destination header on Gen 1's Fly Town Map."""
    if not tiles or len(tiles) < TILEMAP_SIZE:
        return None
    if pokemon and pokemon.get("in_battle"):
        return None
    if party_selection_menu_open(tiles, pokemon):
        return None
    found_boxes = boxes if boxes is not None else find_text_boxes(tiles)
    if found_boxes:
        return None
    chars: list[str] = []
    for col in range(TILEMAP_WIDTH):
        tile = _tile_at(tiles, 0, col)
        if tile in {0x00, 0x7F}:
            chars.append(" ")
            continue
        decoded = decode_tile(tile)
        if decoded is None:
            return None
        chars.append(decoded)
    text = " ".join("".join(chars).split()).upper()
    if not text:
        return None
    cleaned = _FLY_PREFIX_RE.sub("", text).strip()
    return cleaned if cleaned in _KANTO_FLY_DESTINATIONS else None


def decode_tilemap(
    tiles: list[int] | bytes,
    pokemon: dict[str, Any] | None = None,
) -> str:
    """Decode text inside drawn boxes, plus joined Fight and party menus.

    HUD tiles and transitions emit nothing. Party rows decode only when the
    party-menu cursor cue is present.
    """
    if len(tiles) < TILEMAP_SIZE:
        return ""
    lines: list[str] = []
    if party_selection_menu_open(tiles, pokemon):
        lines.extend(_decode_region(tiles, 0, 0, PARTY_MENU_LAST_ROW, TILEMAP_WIDTH - 1))
    boxes = find_text_boxes(tiles)
    for top, left, bottom, right in boxes:
        lines.extend(_decode_box_interior(tiles, top, left, bottom, right))
    if fight_move_menu_open(tiles, pokemon):
        lines.extend(_decode_region(tiles, 13, 5, 16, 18))
    if not lines:
        fly_dest = fly_map_destination(tiles, pokemon, boxes=boxes)
        if fly_dest is not None:
            lines.append(fly_dest)
    joined = " / ".join(lines)
    if len(joined) > MAX_SCREEN_TEXT:
        return joined[: MAX_SCREEN_TEXT - 1] + "…"
    return joined


def read_tilemap(symbols: SymbolMap, read_byte: ReadByte) -> list[int] | None:
    address = symbols.address("wTileMap")
    if address is None:
        return None
    try:
        return [int(read_byte(address + offset)) for offset in range(TILEMAP_SIZE)]
    except Exception:
        return None


def _decode_row_without_cursor(
    tiles: list[int] | bytes, row: int, left: int, right: int
) -> tuple[str, int | None, int | None]:
    chars: list[str] = []
    solid_col: int | None = None
    hollow_col: int | None = None
    for col in range(left, right + 1):
        tile = _tile_at(tiles, row, col)
        if tile == TILE_CURSOR:
            if solid_col is None:
                solid_col = col
            continue
        if tile == TILE_CURSOR_HOLLOW:
            if hollow_col is None:
                hollow_col = col
            continue
        if tile == TILE_DOWN_ARROW:
            continue
        decoded = decode_tile(tile)
        if decoded is None:
            continue
        chars.append(decoded)
    return " ".join("".join(chars).split()), solid_col, hollow_col


def _is_continuation_subline(text: str, *, allow_bare_number: bool = False) -> bool:
    if not text:
        return False
    if text[0] in {"×", "¥"}:
        rest = text[1:].strip()
        return bool(rest) and all(ch.isdigit() or ch in {",", "."} for ch in rest)
    if _LEVEL_SUBLINE_RE.match(text):
        return True
    if allow_bare_number and text.isdigit():
        return True
    return False


def _is_scrolling_list_layout(
    box: tuple[int, int, int, int],
    pokemon: dict[str, Any],
) -> bool:
    top, left, bottom, right = box
    top_y = _label_int(pokemon, "top_menu_y")
    top_x = _label_int(pokemon, "top_menu_x")
    if top_y == 4 and top_x == 5 and _box_contains_point(box, top_y, top_x):
        return True
    return top == 2 and left == 4 and right == 19 and bottom in {11, 12}


def _decode_quantity_picker_box(
    tiles: list[int] | bytes,
    boxes: list[tuple[int, int, int, int]],
) -> dict[str, Any] | None:
    for box in reversed(boxes):
        top, left, bottom, right = box
        if bottom - top > 3:
            continue
        lines = _decode_box_interior(tiles, top, left, bottom, right)
        if len(lines) != 1:
            continue
        match = _QUANTITY_PICKER_RE.match(lines[0])
        if match is None:
            continue
        quantity = int(match.group(1))
        result: dict[str, Any] = {
            "kind": "quantity",
            "cursor": 0,
            "selected": lines[0],
            "items": [lines[0]],
            "quantity": quantity,
        }
        if match.group(2) is not None:
            result["price"] = int(match.group(2).replace(",", ""))
        return result
    return None


def _box_cursor_counts(
    tiles: list[int] | bytes, box: tuple[int, int, int, int]
) -> tuple[int, int]:
    top, left, bottom, right = box
    solid = 0
    hollow = 0
    for row in range(top + 1, bottom):
        for col in range(left + 1, right):
            tile = _tile_at(tiles, row, col)
            if tile == TILE_CURSOR:
                solid += 1
            elif tile == TILE_CURSOR_HOLLOW:
                hollow += 1
    return solid, hollow


def _box_has_down_arrow(
    tiles: list[int] | bytes, box: tuple[int, int, int, int]
) -> bool:
    top, left, bottom, right = box
    for row in range(top + 1, bottom):
        for col in range(left + 1, right):
            if _tile_at(tiles, row, col) == TILE_DOWN_ARROW:
                return True
    return False


def _box_contains_point(
    box: tuple[int, int, int, int], y: int | None, x: int | None
) -> bool:
    if y is None or x is None:
        return False
    top, left, bottom, right = box
    return top < y < bottom and left < x < right


def _find_active_scrolling_list_box(
    tiles: list[int] | bytes,
    boxes: list[tuple[int, int, int, int]],
    pokemon: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    top_y = _label_int(pokemon, "top_menu_y")
    top_x = _label_int(pokemon, "top_menu_x")
    list_menu_id = _label_int(pokemon, "list_menu_id")
    for box in reversed(boxes):
        if not _is_scrolling_list_layout(box, pokemon):
            continue
        _, hollow = _box_cursor_counts(tiles, box)
        if hollow > 0:
            if not _box_contains_point(box, top_y, top_x):
                continue
            if any(
                other != box and _box_has_down_arrow(tiles, other)
                for other in boxes
            ):
                continue
        items, _, _ = _extract_box_menu(tiles, box, pokemon)
        if not items:
            continue
        upper_items = [item.upper() for item in items]
        has_price = any("¥" in item for item in items)
        has_cancel = any(item == "CANCEL" for item in upper_items)
        if has_price and list_menu_id in {None, LIST_MENU_PRICED_ITEM}:
            return box
        if not _box_contains_point(box, top_y, top_x):
            continue
        if list_menu_id == LIST_MENU_PRICED_ITEM and (has_price or has_cancel):
            return box
        if list_menu_id == LIST_MENU_ITEM and (
            any("×" in item for item in items) or has_cancel
        ):
            return box
        if list_menu_id == LIST_MENU_PC_POKEMON and (
            any("LV" in item or ":L" in item for item in upper_items) or has_cancel
        ):
            return box
        if list_menu_id == LIST_MENU_MOVES:
            return box
    return None


def _extract_box_menu(
    tiles: list[int] | bytes,
    box: tuple[int, int, int, int],
    pokemon: dict[str, Any],
) -> tuple[list[str], int, str]:
    top, left, bottom, right = box
    scrolling_list = _is_scrolling_list_layout(box, pokemon)
    items: list[str] = []
    solid_index: int | None = None
    hollow_index: int | None = None
    last_item_row: int | None = None
    for row in range(top + 1, bottom):
        text, solid_col, hollow_col = _decode_row_without_cursor(
            tiles, row, left + 1, right - 1
        )
        if not text:
            continue
        is_detail_row = (
            solid_col is None
            and hollow_col is None
            and bool(items)
            and last_item_row is not None
            and row == last_item_row + 1
            and (
                _is_continuation_subline(text, allow_bare_number=scrolling_list)
                or (scrolling_list and (row - top) % 2 == 1)
            )
        )
        if is_detail_row:
            items[-1] = f"{items[-1]} {text}"
            continue
        items.append(text)
        last_item_row = row
        if solid_col is not None and solid_index is None:
            solid_index = len(items) - 1
        elif hollow_col is not None and hollow_index is None:
            hollow_index = len(items) - 1
    if solid_index is not None:
        cursor = solid_index
    elif hollow_index is not None:
        cursor = hollow_index
    else:
        raw_cursor = _label_int(pokemon, "menu_state")
        if raw_cursor is None:
            raw_cursor = _label_int(pokemon, "current_menu_item")
        if raw_cursor is not None and items:
            cursor = max(0, min(raw_cursor, len(items) - 1))
        elif raw_cursor is not None and raw_cursor >= 0:
            cursor = raw_cursor
        else:
            cursor = 0
    selected = items[cursor] if 0 <= cursor < len(items) else ""
    return items, cursor, selected


def _decode_battle_action_box(
    tiles: list[int] | bytes,
    box: tuple[int, int, int, int],
    pokemon: dict[str, Any],
) -> dict[str, Any] | None:
    top, left, bottom, right = box
    cells: list[tuple[str, bool]] = []
    for row in range(top + 1, bottom):
        token: list[str] = []
        token_cursor = False
        pending_cursor = False
        for col in range(left + 1, right):
            tile = _tile_at(tiles, row, col)
            if tile == TILE_CURSOR:
                if token:
                    cells.append(("".join(token), token_cursor))
                    token = []
                    token_cursor = False
                pending_cursor = True
                continue
            if tile == TILE_CURSOR_HOLLOW:
                if token:
                    cells.append(("".join(token), token_cursor))
                    token = []
                    token_cursor = False
                continue
            decoded = decode_tile(tile)
            if decoded is None or decoded == " ":
                if token:
                    cells.append(("".join(token), token_cursor))
                    token = []
                    token_cursor = False
                continue
            if not token and pending_cursor:
                token_cursor = True
                pending_cursor = False
            token.append(decoded)
        if token:
            cells.append(("".join(token), token_cursor))
    tokens = [text for text, _ in cells]
    upper_tokens = {text.upper() for text in tokens}
    if len(tokens) < 2 or len(upper_tokens & _BATTLE_ACTION_TOKENS) < 2:
        return None
    cursor = next((i for i, (_, active) in enumerate(cells) if active), None)
    if cursor is None:
        raw = _label_int(pokemon, "menu_state")
        cursor = raw if raw is not None and 0 <= raw < len(tokens) else 0
    selected = tokens[cursor] if 0 <= cursor < len(tokens) else ""
    return {
        "kind": "battle_action",
        "cursor": cursor,
        "selected": selected,
        "items": tokens,
    }


def _decode_party_menu(
    tiles: list[int] | bytes, pokemon: dict[str, Any]
) -> dict[str, Any]:
    items: list[str] = []
    solid_cursor: int | None = None
    hollow_cursor: int | None = None
    for slot in range(6):
        name_row = slot * 2
        cursor_row = name_row + 1
        name, _, _ = _decode_row_without_cursor(
            tiles, name_row, 1, TILEMAP_WIDTH - 1
        )
        if name:
            items.append(name)
        marker = _tile_at(tiles, cursor_row, PARTY_MENU_X)
        if marker == TILE_CURSOR and solid_cursor is None:
            solid_cursor = slot
        elif marker == TILE_CURSOR_HOLLOW and hollow_cursor is None:
            hollow_cursor = slot
    if solid_cursor is not None:
        cursor = solid_cursor
    elif hollow_cursor is not None:
        cursor = hollow_cursor
    else:
        raw = _label_int(pokemon, "menu_state")
        cursor = raw if raw is not None and raw >= 0 else 0
    selected = items[cursor] if 0 <= cursor < len(items) else ""
    return {
        "kind": "party",
        "cursor": cursor,
        "selected": selected,
        "items": items,
    }


def _decode_battle_move_menu(
    tiles: list[int] | bytes, pokemon: dict[str, Any]
) -> dict[str, Any]:
    items: list[str] = []
    solid_cursor: int | None = None
    hollow_cursor: int | None = None
    for idx, row in enumerate(range(13, 17)):
        text, _, _ = _decode_row_without_cursor(tiles, row, 6, 18)
        marker = _tile_at(tiles, row, 5)
        if marker == TILE_CURSOR and solid_cursor is None:
            solid_cursor = idx
        elif marker == TILE_CURSOR_HOLLOW and hollow_cursor is None:
            hollow_cursor = idx
        if text and text != "-":
            items.append(text)
    if solid_cursor is not None:
        cursor = solid_cursor
    elif hollow_cursor is not None:
        cursor = hollow_cursor
    else:
        move_idx = _label_int(pokemon, "player_move_list_index")
        if move_idx is not None and move_idx >= 0:
            cursor = move_idx
        else:
            raw = _label_int(pokemon, "menu_state")
            cursor = raw - 1 if raw is not None and raw >= 1 else 0
    selected = items[cursor] if 0 <= cursor < len(items) else ""
    return {
        "kind": "battle_move",
        "cursor": cursor,
        "selected": selected,
        "items": items,
    }


def _classify_framed_menu_kind(
    items: list[str],
    pokemon: dict[str, Any],
    *,
    tiles: list[int] | bytes,
    box: tuple[int, int, int, int],
    other_text: str,
    scrolling_list: bool,
) -> str:
    upper_items = [item.upper() for item in items]
    upper_set = set(upper_items)
    upper_other = other_text.upper()
    list_menu_id = _label_int(pokemon, "list_menu_id")
    if (start_menu_open(pokemon) and box[0] == 0 and box[1] == START_MENU_BOX_LEFT) or (
        {"ITEM", "SAVE"} <= upper_set
    ):
        return "start"
    if (len(upper_items) == 2 and upper_set == {"YES", "NO"}) or (
        two_option_menu_ready(pokemon) and not scrolling_list
    ):
        return "yes_no"
    if any(
        marker in item
        for item in upper_items
        for marker in _PC_MENU_MARKERS
    ):
        return "pc"
    if (
        party_menu_cursor_drawn(tiles)
        or ({"STATS", "SWITCH"} <= upper_set)
        or ({"SUMMARY", "SWITCH"} <= upper_set)
        or ({"SWITCH", "CANCEL"} <= upper_set)
    ):
        return "party"
    if (
        not scrolling_list
        and upper_set
        and upper_set <= {"USE", "TOSS", "CANCEL", "GIVE"}
        and bool(upper_set & {"USE", "TOSS"})
    ):
        return "bag"
    if ({"BUY", "SELL"} <= upper_set) or any("¥" in item for item in items):
        return "mart"
    if shop_menu_open(pokemon) and not scrolling_list:
        return "mart"
    if scrolling_list:
        if list_menu_id == LIST_MENU_PRICED_ITEM:
            return "mart"
        if list_menu_id == LIST_MENU_MOVES:
            return "move_list"
        if list_menu_id == LIST_MENU_ITEM:
            if any(marker in upper_other for marker in _PC_CONTEXT_MARKERS):
                return "pc"
            return "bag"
        if list_menu_id == LIST_MENU_PC_POKEMON:
            if any(marker in upper_other for marker in _PC_CONTEXT_MARKERS) or any(
                "LV" in item or ":L" in item for item in upper_items
            ):
                return "pc"
    return "menu"


def decode_menu_state(
    tiles: list[int] | bytes | None,
    pokemon: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not tiles or len(tiles) < TILEMAP_SIZE or not pokemon:
        return None
    in_battle = bool(pokemon.get("in_battle"))
    boxes = find_text_boxes(tiles)
    if not in_battle:
        fly_dest = fly_map_destination(tiles, pokemon, boxes=boxes)
        if fly_dest is not None:
            return {
                "kind": "fly_map",
                "cursor": 0,
                "selected": fly_dest,
                "items": [fly_dest],
            }
    if not text_box_open(pokemon) and not in_battle:
        return None

    top_y = _label_int(pokemon, "top_menu_y")
    top_x = _label_int(pokemon, "top_menu_x")

    solid_boxes = [box for box in boxes if _box_cursor_counts(tiles, box)[0] > 0]

    if fight_move_menu_open(tiles, pokemon) and not solid_boxes:
        return _decode_battle_move_menu(tiles, pokemon)

    if party_selection_menu_open(tiles, pokemon) and not solid_boxes:
        return _decode_party_menu(tiles, pokemon)

    if not solid_boxes:
        quantity_picker = _decode_quantity_picker_box(tiles, boxes)
        if quantity_picker is not None:
            return quantity_picker

    active_box: tuple[int, int, int, int] | None = None
    if solid_boxes:
        matching = [box for box in solid_boxes if _box_contains_point(box, top_y, top_x)]
        active_box = matching[-1] if matching else solid_boxes[-1]
    elif start_menu_open(pokemon, tiles):
        active_box = next(
            (box for box in boxes if box[0] == 0 and box[1] == START_MENU_BOX_LEFT),
            None,
        )
    elif two_option_menu_ready(pokemon):
        matching = [box for box in boxes if _box_contains_point(box, top_y, top_x)]
        if matching:
            active_box = matching[-1]
        elif boxes:
            active_box = min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    else:
        active_box = _find_active_scrolling_list_box(tiles, boxes, pokemon)
        if active_box is None and shop_menu_open(pokemon):
            matching = [box for box in boxes if _box_contains_point(box, top_y, top_x)]
            if matching:
                active_box = matching[-1]
            elif boxes:
                active_box = min(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))

    if active_box is None:
        if two_option_menu_ready(pokemon):
            raw_cursor = _label_int(pokemon, "menu_state")
            cursor = raw_cursor if raw_cursor in {0, 1} else 0
            return {
                "kind": "yes_no",
                "cursor": cursor,
                "selected": "",
                "items": [],
            }
        return None

    if in_battle:
        battle_action = _decode_battle_action_box(tiles, active_box, pokemon)
        if battle_action is not None:
            return battle_action

    scrolling_list = _is_scrolling_list_layout(active_box, pokemon)
    items, cursor, selected = _extract_box_menu(tiles, active_box, pokemon)
    other_lines: list[str] = []
    for box in boxes:
        if box != active_box:
            other_lines.extend(_decode_box_interior(tiles, *box))
    kind = _classify_framed_menu_kind(
        items,
        pokemon,
        tiles=tiles,
        box=active_box,
        other_text=" / ".join(other_lines),
        scrolling_list=scrolling_list,
    )
    menu: dict[str, Any] = {
        "kind": kind,
        "cursor": cursor,
        "selected": selected,
        "items": items,
    }
    scroll_offset = _label_int(pokemon, "list_scroll_offset")
    if (
        scrolling_list
        and scroll_offset is not None
        and kind in {"bag", "mart", "pc", "move_list"}
    ):
        menu["scroll_offset"] = scroll_offset
    return menu


def read_menu_state(
    symbols: SymbolMap,
    read_byte: ReadByte,
    pokemon: dict[str, Any] | None = None,
    *,
    tiles: list[int] | None = None,
) -> dict[str, Any] | None:
    labels = pokemon if pokemon is not None else read_pokemon_labels(symbols, read_byte)
    if not labels:
        return None
    live_tiles = tiles if tiles is not None else read_tilemap(symbols, read_byte)
    if live_tiles is None:
        return None
    return decode_menu_state(live_tiles, labels)


def read_screen_text(
    symbols: SymbolMap,
    read_byte: ReadByte,
    pokemon: dict[str, Any] | None = None,
) -> str | None:
    """Decode drawn text-box tiles while a box, menu, or battle window is open."""
    if pokemon is not None and not text_box_open(pokemon) and not (
        pokemon.get("in_battle")
    ):
        return None
    tiles = read_tilemap(symbols, read_byte)
    if tiles is None:
        return None
    text = decode_tilemap(tiles, pokemon)
    return text or None


def _object_label(obj: dict[str, Any]) -> str:
    name = obj.get("sprite_name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    sprite_id = obj.get("sprite_id")
    if isinstance(sprite_id, int):
        return sprite_label(sprite_id)
    kind = obj.get("kind")
    if isinstance(kind, str) and kind.strip():
        return kind.strip()
    return "object"


def in_front_target(
    *,
    x: Any,
    y: Any,
    facing: str | None,
    objects: list[dict[str, Any]] | None = None,
    bg_objects: list[dict[str, Any]] | None = None,
) -> str | None:
    """Label the tile or object one step ahead of the player."""
    if not (isinstance(x, int) and isinstance(y, int) and facing in FACING_DELTA):
        return None
    dx, dy = FACING_DELTA[facing]
    tx, ty = x + dx, y + dy
    for obj in objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            return f"{_object_label(obj)} at ({tx},{ty})"
    for obj in bg_objects or []:
        if obj.get("x") == tx and obj.get("y") == ty:
            kind = obj.get("kind") if isinstance(obj.get("kind"), str) else "interactable"
            return f"{kind} at ({tx},{ty})"
    return f"tile ({tx},{ty})"


def attach_gen1_perception(
    status: dict[str, Any],
    pokemon: dict[str, Any],
    symbols: SymbolMap,
    read_byte: ReadByte,
) -> None:
    """Add control / facing / screen_text / in_front / menu onto a Gen 1 status dict."""
    tiles = read_tilemap(symbols, read_byte)
    menu = decode_menu_state(tiles, pokemon) if tiles is not None else None
    status["menu"] = menu
    control = classify_control(pokemon, status, tiles)
    if control:
        status["control"] = control
    facing = facing_name(pokemon.get("facing"))
    if facing:
        status["facing"] = facing
        front = in_front_target(
            x=pokemon.get("x"),
            y=pokemon.get("y"),
            facing=facing,
            objects=status.get("objects") if isinstance(status.get("objects"), list) else [],
            bg_objects=status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else [],
        )
        if front:
            status["in_front"] = front
    if tiles is not None and (
        text_box_open(pokemon)
        or pokemon.get("in_battle")
        or (isinstance(menu, dict) and menu.get("kind") == "fly_map")
    ):
        screen_text = decode_tilemap(tiles, pokemon) or None
    else:
        screen_text = None
    if screen_text:
        status["screen_text"] = screen_text
