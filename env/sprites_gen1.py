"""Gen 1 overworld sprite objects from WRAM.

pret/pokered and pokeblue keep 16 sprite slots of $10 bytes:
- wSpriteStateData1 at $C100 (slot 0 is the player)
- wSpriteStateData2 at $C200
Verified against pret symbols/pokered.sym, symbols/pokeblue.sym, ram/wram.asm,
constants/map_object_constants.asm, and home/map_objects.asm CheckBoulderCoords.

StateData1 byte 0 is the picture ID (0 = empty slot).
StateData2 byte 4/5 are MapY/MapX; pret stores those with a +4 bias, so map
tile coords are MapY-4 and MapX-4 — the same (x, y) system as wXCoord/wYCoord.
StateData2 byte 6 is movement byte 1: $FF (STAY) is stationary, anything else
can move.

Hidden objects keep their slot data; pret IsObjectHidden tests the current
map's missable/toggleable list against the flag array (bit set = removed).
Older .sym files label those arrays wMissableObject*; current pret uses
wToggleableObject*.
"""
from __future__ import annotations

from typing import Any, Callable

from env.symbols import SymbolMap

ReadByte = Callable[[int], int]

# pret constants/map_object_constants.asm
NUM_SPRITE_SLOTS = 16
SPRITE_SLOT_SIZE = 0x10
SPRITESTATEDATA1_PICTUREID = 0
SPRITESTATEDATA2_MAPY = 4
SPRITESTATEDATA2_MAPX = 5
SPRITESTATEDATA2_MOVEMENTBYTE1 = 6
# pret home/map_objects.asm: sprite map coords are offset by 4.
SPRITE_MAP_COORD_OFFSET = 4
# pret STAY / movement byte 1 $ff: not moving.
MOVEMENT_STAY = 0xFF
MISSABLE_LIST_END = 0xFF
MISSABLE_LIST_MAX_ENTRIES = 16
MISSABLE_FLAG_BYTES = 32
# pret map headers store width/height in blocks; walk tiles are 2 per block.
WALK_TILES_PER_BLOCK = 2
MAX_VISIBLE_OBJECTS = 8
# pret constants/sprite_constants.asm FIRST_STILL_SPRITE
FIRST_STILL_SPRITE = 0x3D

# pret constants/sprite_constants.asm order. Labels describe the sprite sheet,
# not a map-specific identity: Bill's human form is SPRITE_SUPER_NERD ($0c).
SPRITE_LABELS: dict[int, str] = {
    0x01: "Red",
    0x02: "Blue",
    0x03: "Oak",
    0x04: "youngster",
    0x05: "monster",
    0x06: "cooltrainer",
    0x07: "cooltrainer",
    0x08: "little girl",
    0x09: "bird",
    0x0A: "man",
    0x0B: "gambler",
    0x0C: "super nerd",
    0x0D: "girl",
    0x0E: "hiker",
    0x0F: "beauty",
    0x10: "gentleman",
    0x11: "Daisy",
    0x12: "biker",
    0x13: "sailor",
    0x14: "cook",
    0x15: "clerk",
    0x16: "Mr. Fuji",
    0x17: "Giovanni",
    0x18: "rocket",
    0x19: "channeler",
    0x1A: "waiter",
    0x1B: "woman",
    0x1C: "woman",
    0x1D: "girl",
    0x1E: "Lance",
    0x20: "scientist",
    0x21: "rocker",
    0x22: "swimmer",
    0x23: "safari worker",
    0x24: "gym guide",
    0x25: "gramps",
    0x26: "clerk",
    0x27: "fishing guru",
    0x28: "granny",
    0x29: "nurse",
    0x2A: "receptionist",
    0x2B: "president",
    0x2C: "man",
    0x2D: "warden",
    0x2E: "captain",
    0x2F: "fisher",
    0x30: "Koga",
    0x31: "guard",
    0x33: "Mom",
    0x34: "man",
    0x35: "little boy",
    0x37: "boy",
    0x38: "fairy",
    0x39: "Agatha",
    0x3A: "Bruno",
    0x3B: "Lorelei",
    0x3C: "seel",
    0x3D: "item ball",
    0x3E: "fossil",
    0x3F: "boulder",
    0x40: "paper",
    0x41: "pokedex",
    0x42: "clipboard",
    0x43: "Snorlax",
    0x45: "old amber",
    0x48: "gambler",
}


def sprite_label(picture_id: int) -> str:
    """Short label for a Gen 1 picture id. Unknown ids fall back to person/object."""
    label = SPRITE_LABELS.get(int(picture_id))
    if label:
        return label
    if int(picture_id) >= FIRST_STILL_SPRITE:
        return "object"
    return "person"


def read_map_objects(
    symbols: SymbolMap,
    read_byte: ReadByte,
    *,
    player_x: int | None = None,
    player_y: int | None = None,
    limit: int | None = MAX_VISIBLE_OBJECTS,
) -> list[dict[str, Any]]:
    """Return on-map sprite objects, nearest first.

    Each entry is ``{"x", "y", "stationary", "slot", "sprite_id", "sprite_name"}``.
    Empty slots, missable/hidden objects, and off-map coordinates are omitted.
    Slot 0 (the player) is skipped. ``limit`` defaults to the observation cap;
    pass ``None`` for every live object.
    """
    data1 = symbols.address("wSpriteStateData1", "wSpritePlayerStateData1")
    data2 = symbols.address("wSpriteStateData2", "wSpritePlayerStateData2")
    if data1 is None or data2 is None:
        return []

    if player_x is None:
        player_x = _coord(symbols, read_byte, "wXCoord")
    if player_y is None:
        player_y = _coord(symbols, read_byte, "wYCoord")

    bounds = _map_walk_bounds(symbols, read_byte)
    hidden = _hidden_sprite_slots(symbols, read_byte)
    slot_limit = _sprite_slot_limit(symbols, read_byte)

    objects: list[dict[str, Any]] = []
    for slot in range(1, slot_limit):
        offset = slot * SPRITE_SLOT_SIZE
        picture_id = read_byte(data1 + offset + SPRITESTATEDATA1_PICTUREID)
        if picture_id == 0:
            continue
        if slot in hidden:
            continue
        raw_y = read_byte(data2 + offset + SPRITESTATEDATA2_MAPY)
        raw_x = read_byte(data2 + offset + SPRITESTATEDATA2_MAPX)
        x = raw_x - SPRITE_MAP_COORD_OFFSET
        y = raw_y - SPRITE_MAP_COORD_OFFSET
        if not _on_map(x, y, bounds):
            continue
        movement = read_byte(data2 + offset + SPRITESTATEDATA2_MOVEMENTBYTE1)
        objects.append(
            {
                "x": x,
                "y": y,
                "stationary": movement == MOVEMENT_STAY,
                "slot": slot,
                "sprite_id": picture_id,
                "sprite_name": sprite_label(picture_id),
            }
        )

    objects.sort(key=lambda obj: _sort_key(obj, player_x, player_y))
    if limit is None:
        return objects
    return objects[: max(0, int(limit))]


def adjacent_direction(
    player_x: Any,
    player_y: Any,
    object_x: int,
    object_y: int,
) -> str | None:
    """Cardinal direction from the player to an object one tile away."""
    if not isinstance(player_x, int) or not isinstance(player_y, int):
        return None
    dx = object_x - player_x
    dy = object_y - player_y
    if dx == 0 and dy == -1:
        return "UP"
    if dx == 0 and dy == 1:
        return "DOWN"
    if dx == -1 and dy == 0:
        return "LEFT"
    if dx == 1 and dy == 0:
        return "RIGHT"
    return None


def _coord(symbols: SymbolMap, read_byte: ReadByte, label: str) -> int | None:
    address = symbols.address(label)
    if address is None:
        return None
    return int(read_byte(address))


def _map_walk_bounds(
    symbols: SymbolMap, read_byte: ReadByte
) -> tuple[int, int] | None:
    width_addr = symbols.address("wCurMapWidth")
    height_addr = symbols.address("wCurMapHeight")
    if width_addr is None or height_addr is None:
        return None
    width_blocks = read_byte(width_addr)
    height_blocks = read_byte(height_addr)
    if width_blocks <= 0 or height_blocks <= 0:
        return None
    return width_blocks * WALK_TILES_PER_BLOCK, height_blocks * WALK_TILES_PER_BLOCK


def _on_map(x: int, y: int, bounds: tuple[int, int] | None) -> bool:
    if x < 0 or y < 0:
        return False
    if bounds is None:
        return True
    width, height = bounds
    return x < width and y < height


def _sprite_slot_limit(symbols: SymbolMap, read_byte: ReadByte) -> int:
    addr = symbols.address("wNumSprites")
    if addr is None:
        return NUM_SPRITE_SLOTS
    count = read_byte(addr)
    # pret: up to 15 map objects; slot 0 is the player.
    return min(NUM_SPRITE_SLOTS, max(0, count) + 1)


def _hidden_sprite_slots(symbols: SymbolMap, read_byte: ReadByte) -> set[int]:
    list_addr = symbols.address("wToggleableObjectList", "wMissableObjectList")
    flags_addr = symbols.address("wToggleableObjectFlags", "wMissableObjectFlags")
    if list_addr is None or flags_addr is None:
        return set()

    hidden: set[int] = set()
    for index in range(MISSABLE_LIST_MAX_ENTRIES):
        sprite_id = read_byte(list_addr + index * 2)
        if sprite_id == MISSABLE_LIST_END:
            break
        flag_index = read_byte(list_addr + index * 2 + 1)
        if flag_index >= MISSABLE_FLAG_BYTES * 8:
            continue
        flag_byte = read_byte(flags_addr + (flag_index >> 3))
        if flag_byte & (1 << (flag_index & 7)):
            hidden.add(sprite_id)
    return hidden


def _sort_key(
    obj: dict[str, Any], player_x: int | None, player_y: int | None
) -> tuple[int, int, int]:
    x, y = int(obj["x"]), int(obj["y"])
    if isinstance(player_x, int) and isinstance(player_y, int):
        distance = abs(x - player_x) + abs(y - player_y)
    else:
        distance = 0
    return distance, y, x
