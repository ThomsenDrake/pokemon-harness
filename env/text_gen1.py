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

from typing import Any, Callable

from env.sprites_gen1 import sprite_label
from env.symbols import SymbolMap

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
TILE_BORDER_TL = 0x79
TILE_BORDER_V = 0x7C
TILE_BORDER_TR = 0x7B
TILE_LETTER_P = 0x8F
TILE_CURSOR = 0xED
TILE_CURSOR_HOLLOW = 0xEC

FACING_NAMES = {0x00: "DOWN", 0x04: "UP", 0x08: "LEFT", 0x0C: "RIGHT"}
FACING_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}

# pret TextBoxBorder tiles.
_BORDER_TILES = frozenset({0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E})

# Rendered tile id -> text. Control codes that PlaceString expands before
# drawing (player name, $54/# -> POKé letter tiles, etc.) are omitted; the
# tilemap already holds the result. $54 is also a map-graphics tile.
_TILE_CHARS: dict[int, str] = {
    0x6D: ":",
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
            if bottom >= TILEMAP_HEIGHT or _tile_at(tiles, bottom, left) != 0x7D:
                continue
            if _tile_at(tiles, bottom, right) != 0x7E:
                continue
            if any(_tile_at(tiles, row, right) != TILE_BORDER_V for row in range(top + 1, bottom)):
                continue
            if any(_tile_at(tiles, bottom, col) != 0x7A for col in range(left + 1, right)):
                continue
            boxes.append((top, left, bottom, right))
    boxes.sort()
    return boxes


def _decode_box_interior(
    tiles: list[int] | bytes, top: int, left: int, bottom: int, right: int
) -> list[str]:
    lines: list[str] = []
    for row in range(top + 1, bottom):
        chars: list[str] = []
        for col in range(left + 1, right):
            decoded = decode_tile(_tile_at(tiles, row, col))
            if decoded is None:
                continue
            chars.append(decoded)
        text = " ".join("".join(chars).split())
        if text:
            lines.append(text)
    return lines


def decode_tilemap(tiles: list[int] | bytes) -> str:
    """Decode text inside drawn boxes. HUD tiles and transitions emit nothing."""
    if len(tiles) < TILEMAP_SIZE:
        return ""
    lines: list[str] = []
    for top, left, bottom, right in find_text_boxes(tiles):
        lines.extend(_decode_box_interior(tiles, top, left, bottom, right))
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
    text = decode_tilemap(tiles)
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
    """Add control / facing / screen_text / in_front onto a Gen 1 status dict."""
    tiles = read_tilemap(symbols, read_byte)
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
    screen_text = read_screen_text(symbols, read_byte, pokemon)
    if screen_text:
        status["screen_text"] = screen_text
