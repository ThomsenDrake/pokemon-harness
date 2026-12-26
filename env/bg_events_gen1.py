"""Gen 1 background interactables from map RAM and ROM tables.

pret/pokered and pokeblue expose three background interaction sources:

- Map bg events (signs) in the current map's object data, copied to
  ``wNumSigns`` / ``wSignCoords`` on load.
- Hidden events keyed by map id (``HiddenEventMaps`` / ``HiddenEventPointers``).
  Visible fixtures such as PCs live here. Hidden items and hidden coins are
  omitted: they are not drawn on the map.
- Tileset interactions in ``BookshelfTileIDs``. The game matches the 8x8 tile
  in front of the player (the same bottom-left walk-cell tile collision uses)
  against that table when facing up.

Walk-tile coordinates match ``wXCoord`` / ``wYCoord``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from env.collision_gen1 import (
    BLOCK_BYTES,
    MAP_BORDER,
    MAP_HEADER_BANKS,
    MAP_HEADER_BANKS_BANK,
    MAP_HEADER_POINTERS,
    MAX_MAP_BLOCKS,
)
from env.sprites_gen1 import MAX_VISIBLE_OBJECTS
from env.symbols import SYMBOL_RE, SymbolMap

ReadByte = Callable[[int], int]
ReadRomByte = Callable[[int, int], int]

MAX_BG_EVENTS = 16
MAX_WARP_EVENTS = 32
MAX_HIDDEN_MAPS = 128
MAX_HIDDEN_EVENTS = 64
BOOKSHELF_ENTRY_BYTES = 3
BOOKSHELF_TABLE_LIMIT = 32
HIDDEN_EVENT_BYTES = 6
CONNECTION_HEADER_BYTES = 11
# pret wCurMapConnections bits; headers follow north, south, west, east.
_CONNECTION_BITS = (0x08, 0x04, 0x02, 0x01)

# pret pokered ROM tables. Used when the .sym omits the labels.
HIDDEN_EVENT_MAPS = 0x6A40
HIDDEN_EVENT_POINTERS = 0x6A96
HIDDEN_EVENT_BANK = 0x11
BOOKSHELF_TILE_IDS = 0x7B8B
BOOKSHELF_TILE_IDS_BANK = 0x03
TEXT_PREDEFS = 0x3F22

# pret pokered bank:address fallbacks for hidden-event functions and text.
_FALLBACK_FUNCS: dict[str, tuple[int, int]] = {
    "HiddenItems": (0x1D, 0x6688),
    "HiddenCoins": (0x1D, 0x6799),
    "BillsHousePC": (0x07, 0x6B6E),
    "OpenPokemonCenterPC": (0x18, 0x6516),
    "OpenRedsPC": (0x17, 0x5B86),
    "PrintBookcaseText": (0x18, 0x6509),
}
_FALLBACK_TEXT: dict[str, tuple[int, int]] = {
    "BookOrSculptureText": (0x03, 0x7BE8),
    "PokemonStuffText": (0x03, 0x7C45),
}

_PC_FUNCS = ("BillsHousePC", "OpenPokemonCenterPC", "OpenRedsPC")
_BOOKSHELF_FUNCS = ("PrintBookcaseText",)
_SKIP_FUNCS = ("HiddenItems", "HiddenCoins")
_BOOKSHELF_TEXTS = ("BookOrSculptureText", "PokemonStuffText")

_SYM_BANK_CACHE: dict[str, dict[str, int]] = {}


def read_bg_interactables(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None = None,
    *,
    player_x: int | None = None,
    player_y: int | None = None,
    limit: int | None = MAX_VISIBLE_OBJECTS,
) -> list[dict[str, Any]]:
    """Return nearby background interactables, nearest first.

    Each entry is ``{"x", "y", "kind"}`` with kind ``sign``, ``PC/computer``,
    ``bookshelf``, ``interactable``, or ``exit``. A bg event that sits on a
    warp tile is labeled ``exit``: the tile is a door or hole, not a sign.
    """
    map_addr = symbols.address("wCurMap")
    if map_addr is None:
        return []
    try:
        map_id = int(read_byte(map_addr))
    except Exception:
        return []

    bounds = _map_walk_bounds(symbols, read_byte)
    found: dict[tuple[int, int], str] = {}

    for x, y in _read_signs(symbols, read_byte, read_rom_byte, map_id):
        if _on_map(x, y, bounds):
            found[(x, y)] = "sign"

    rom_byte = _make_rom_reader(read_rom_byte)
    if rom_byte is not None:
        for x, y, kind in _read_hidden_events(symbols, rom_byte, map_id):
            if _on_map(x, y, bounds) and (x, y) not in found:
                found[(x, y)] = kind
        for x, y, kind in _read_tileset_interactables(
            symbols, read_byte, rom_byte, bounds
        ):
            if (x, y) not in found:
                found[(x, y)] = kind
        _drop_undrawn_pcs(symbols, read_byte, rom_byte, bounds, found)

    warp_tiles = set(_read_warps(symbols, read_byte, read_rom_byte, map_id))
    for tile in list(found):
        if tile in warp_tiles:
            found[tile] = "exit"

    items = [{"x": x, "y": y, "kind": kind} for (x, y), kind in found.items()]
    items.sort(key=lambda item: _sort_key(item, player_x, player_y))
    if limit is None:
        return items
    return items[: max(0, int(limit))]


def _read_signs(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None,
    map_id: int,
) -> list[tuple[int, int]]:
    count_addr = symbols.address("wNumSigns")
    coords_addr = symbols.address("wSignCoords")
    if count_addr is not None and coords_addr is not None:
        try:
            count = int(read_byte(count_addr))
        except Exception:
            count = -1
        if 0 <= count <= MAX_BG_EVENTS:
            signs: list[tuple[int, int]] = []
            try:
                for index in range(count):
                    y = int(read_byte(coords_addr + index * 2))
                    x = int(read_byte(coords_addr + index * 2 + 1))
                    signs.append((x, y))
                return signs
            except Exception:
                pass
    rom_byte = _make_rom_reader(read_rom_byte)
    if rom_byte is None:
        return []
    return _read_signs_from_rom(symbols, rom_byte, map_id)


def _read_warps(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None,
    map_id: int,
) -> list[tuple[int, int]]:
    count_addr = symbols.address("wNumberOfWarps")
    entries_addr = symbols.address("wWarpEntries")
    if count_addr is not None and entries_addr is not None:
        try:
            count = int(read_byte(count_addr))
        except Exception:
            count = -1
        if 0 <= count <= MAX_WARP_EVENTS:
            warps: list[tuple[int, int]] = []
            try:
                for index in range(count):
                    y = int(read_byte(entries_addr + index * 4))
                    x = int(read_byte(entries_addr + index * 4 + 1))
                    warps.append((x, y))
                if warps:
                    return warps
                # Count 0 can mean an empty map or WRAM that was never filled.
                # ROM object data is the source of truth for the map's warps.
                rom_warps = _read_warps_from_rom_if_possible(
                    symbols, read_rom_byte, map_id
                )
                return rom_warps if rom_warps else warps
            except Exception:
                pass
    return _read_warps_from_rom_if_possible(symbols, read_rom_byte, map_id)


def _read_warps_from_rom_if_possible(
    symbols: SymbolMap,
    read_rom_byte: ReadRomByte | None,
    map_id: int,
) -> list[tuple[int, int]]:
    rom_byte = _make_rom_reader(read_rom_byte)
    if rom_byte is None:
        return []
    return _read_warps_from_rom(symbols, rom_byte, map_id)


def _read_warps_from_rom(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
) -> list[tuple[int, int]]:
    header = _map_header(symbols, rom_byte, map_id)
    if header is None:
        return []
    map_bank, header_addr = header
    try:
        connections = rom_byte(map_bank, header_addr + 9)
        cursor = header_addr + 10
        for bit in _CONNECTION_BITS:
            if connections & bit:
                cursor += CONNECTION_HEADER_BYTES
        object_ptr = rom_byte(map_bank, cursor) | (rom_byte(map_bank, cursor + 1) << 8)
        object_bank = 0 if object_ptr < 0x4000 else map_bank
        warp_count = rom_byte(object_bank, object_ptr + 1)
        if not (0 <= warp_count <= MAX_WARP_EVENTS):
            return []
        warps: list[tuple[int, int]] = []
        cursor = object_ptr + 2
        for _ in range(warp_count):
            y = rom_byte(object_bank, cursor)
            x = rom_byte(object_bank, cursor + 1)
            warps.append((x, y))
            cursor += 4
        return warps
    except Exception:
        return []


def _read_signs_from_rom(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
) -> list[tuple[int, int]]:
    header = _map_header(symbols, rom_byte, map_id)
    if header is None:
        return []
    map_bank, header_addr = header
    try:
        connections = rom_byte(map_bank, header_addr + 9)
        cursor = header_addr + 10
        for bit in _CONNECTION_BITS:
            if connections & bit:
                cursor += CONNECTION_HEADER_BYTES
        object_ptr = rom_byte(map_bank, cursor) | (rom_byte(map_bank, cursor + 1) << 8)
        object_bank = 0 if object_ptr < 0x4000 else map_bank
        cursor = object_ptr + 1  # border block
        warp_count = rom_byte(object_bank, cursor)
        cursor += 1 + warp_count * 4
        sign_count = rom_byte(object_bank, cursor)
        cursor += 1
        if not (0 <= sign_count <= MAX_BG_EVENTS):
            return []
        signs: list[tuple[int, int]] = []
        for _ in range(sign_count):
            y = rom_byte(object_bank, cursor)
            x = rom_byte(object_bank, cursor + 1)
            signs.append((x, y))
            cursor += 3
        return signs
    except Exception:
        return []


def _read_hidden_events(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
) -> list[tuple[int, int, str]]:
    maps_loc = _table_location(
        symbols, "HiddenEventMaps", HIDDEN_EVENT_BANK, HIDDEN_EVENT_MAPS
    )
    ptrs_loc = _table_location(
        symbols, "HiddenEventPointers", HIDDEN_EVENT_BANK, HIDDEN_EVENT_POINTERS
    )
    if maps_loc is None or ptrs_loc is None:
        return []
    maps_bank, maps_addr = maps_loc
    ptrs_bank, ptrs_addr = ptrs_loc
    skip = _func_ids(symbols, _SKIP_FUNCS)
    pc_funcs = _func_ids(symbols, _PC_FUNCS)
    bookshelf_funcs = _func_ids(symbols, _BOOKSHELF_FUNCS)
    try:
        index = None
        for i in range(MAX_HIDDEN_MAPS):
            value = rom_byte(maps_bank, maps_addr + i)
            if value == 0xFF:
                break
            if value == map_id:
                index = i
                break
        if index is None:
            return []
        event_ptr = rom_byte(ptrs_bank, ptrs_addr + index * 2) | (
            rom_byte(ptrs_bank, ptrs_addr + index * 2 + 1) << 8
        )
        event_bank = maps_bank if event_ptr >= 0x4000 else 0
        found: list[tuple[int, int, str]] = []
        cursor = event_ptr
        for _ in range(MAX_HIDDEN_EVENTS):
            y = rom_byte(event_bank, cursor)
            if y == 0xFF:
                break
            x = rom_byte(event_bank, cursor + 1)
            func_bank = rom_byte(event_bank, cursor + 3)
            func_addr = rom_byte(event_bank, cursor + 4) | (
                rom_byte(event_bank, cursor + 5) << 8
            )
            cursor += HIDDEN_EVENT_BYTES
            func_id = (func_bank, func_addr)
            if func_id in skip:
                continue
            if func_id in pc_funcs:
                kind = "PC/computer"
            elif func_id in bookshelf_funcs:
                kind = "bookshelf"
            else:
                kind = "interactable"
            found.append((x, y, kind))
        return found
    except Exception:
        return []


def _read_tileset_interactables(
    symbols: SymbolMap,
    read_byte: ReadByte,
    rom_byte: Callable[[int, int], int],
    bounds: tuple[int, int] | None,
) -> list[tuple[int, int, str]]:
    tileset_addr = symbols.address("wCurMapTileset")
    if tileset_addr is None or bounds is None:
        return []
    try:
        tileset = int(read_byte(tileset_addr)) & 0x7F
    except Exception:
        return []
    table = _bookshelf_table(symbols, rom_byte)
    wanted = {
        tile_id: kind for entry_tileset, tile_id, kind in table if entry_tileset == tileset
    }
    if not wanted:
        return []
    grid = _live_tile_ids(symbols, read_byte, rom_byte, bounds)
    if grid is None:
        return []
    found: list[tuple[int, int, str]] = []
    height = len(grid)
    width = len(grid[0]) if grid else 0
    for y in range(height):
        for x in range(width):
            kind = wanted.get(grid[y][x])
            if kind is not None:
                found.append((x, y, kind))
    return found


def _bookshelf_table(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
) -> list[tuple[int, int, str]]:
    loc = _table_location(
        symbols, "BookshelfTileIDs", BOOKSHELF_TILE_IDS_BANK, BOOKSHELF_TILE_IDS
    )
    if loc is None:
        return []
    bank, addr = loc
    bookshelf_ids = _bookshelf_text_ids(symbols, rom_byte)
    entries: list[tuple[int, int, str]] = []
    try:
        for index in range(BOOKSHELF_TABLE_LIMIT):
            tileset = rom_byte(bank, addr + index * BOOKSHELF_ENTRY_BYTES)
            if tileset == 0xFF:
                break
            tile_id = rom_byte(bank, addr + index * BOOKSHELF_ENTRY_BYTES + 1)
            text_id = rom_byte(bank, addr + index * BOOKSHELF_ENTRY_BYTES + 2)
            kind = "bookshelf" if text_id in bookshelf_ids else "interactable"
            entries.append((tileset, tile_id, kind))
    except Exception:
        return []
    return entries


def _bookshelf_text_ids(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
) -> set[int]:
    predefs_addr = symbols.address("TextPredefs")
    if predefs_addr is None:
        predefs_addr = TEXT_PREDEFS
    ids: set[int] = set()
    for name in _BOOKSHELF_TEXTS:
        target = _named_location(symbols, name, _FALLBACK_TEXT.get(name))
        if target is None:
            continue
        _target_bank, target_addr = target
        try:
            for index in range(80):
                ptr = rom_byte(0, predefs_addr + index * 2) | (
                    rom_byte(0, predefs_addr + index * 2 + 1) << 8
                )
                # TextPredefs stores pointers; bank is implicit per predef, so
                # match the address and keep the 1-based id pret writes.
                if ptr == target_addr:
                    ids.add(index + 1)
                    break
        except Exception:
            continue
    return ids


def _drop_undrawn_pcs(
    symbols: SymbolMap,
    read_byte: ReadByte,
    rom_byte: Callable[[int, int], int],
    bounds: tuple[int, int] | None,
    found: dict[tuple[int, int], str],
) -> None:
    """Drop PC hidden events whose tile is walkable floor, not a drawn fixture.

    Celadon Hotel keeps a leftover OpenPokemonCenterPC event on ordinary floor.
    Real PCs sit on an impassable computer tile.
    """
    if bounds is None:
        return
    grid = _live_tile_ids(symbols, read_byte, rom_byte, bounds)
    passable = _passable_tile_ids(symbols, read_byte, rom_byte)
    if grid is None or passable is None:
        return
    for (x, y), kind in list(found.items()):
        if kind != "PC/computer":
            continue
        if y >= len(grid) or x >= len(grid[0]):
            continue
        if grid[y][x] in passable:
            del found[(x, y)]


def _passable_tile_ids(
    symbols: SymbolMap,
    read_byte: ReadByte,
    rom_byte: Callable[[int, int], int],
) -> set[int] | None:
    coll_ptr_addr = symbols.address("wTilesetCollisionPtr")
    bank_addr = symbols.address("wTilesetBank")
    if coll_ptr_addr is None or bank_addr is None:
        return None
    try:
        tileset_bank = int(read_byte(bank_addr))
        coll_ptr = int(read_byte(coll_ptr_addr)) | (
            int(read_byte(coll_ptr_addr + 1)) << 8
        )
    except Exception:
        return None
    tiles: set[int] = set()
    try:
        for offset in range(256):
            address = coll_ptr + offset
            bank = 0 if address < 0x4000 else tileset_bank
            value = rom_byte(bank, address)
            if value == 0xFF:
                return tiles
            tiles.add(value)
    except Exception:
        return None
    return None


def _live_tile_ids(
    symbols: SymbolMap,
    read_byte: ReadByte,
    rom_byte: Callable[[int, int], int],
    bounds: tuple[int, int],
) -> list[list[int]] | None:
    width_addr = symbols.address("wCurMapWidth")
    map_addr = symbols.address("wOverworldMap")
    blocks_ptr_addr = symbols.address("wTilesetBlocksPtr")
    bank_addr = symbols.address("wTilesetBank")
    if (
        width_addr is None
        or map_addr is None
        or blocks_ptr_addr is None
        or bank_addr is None
    ):
        return None
    try:
        width_blocks = int(read_byte(width_addr))
        tileset_bank = int(read_byte(bank_addr))
        blocks_ptr = int(read_byte(blocks_ptr_addr)) | (
            int(read_byte(blocks_ptr_addr + 1)) << 8
        )
    except Exception:
        return None
    if not (1 <= width_blocks <= MAX_MAP_BLOCKS):
        return None
    width, height = bounds
    stride = width_blocks + MAP_BORDER * 2
    tile_ids = [[0] * width for _ in range(height)]
    try:
        for y in range(height):
            for x in range(width):
                block_index = (y // 2 + MAP_BORDER) * stride + (x // 2 + MAP_BORDER)
                block_id = int(read_byte(map_addr + block_index))
                local_x = (x % 2) * 2
                local_y = (y % 2) * 2 + 1
                tile_addr = blocks_ptr + block_id * BLOCK_BYTES + local_y * 4 + local_x
                tile_bank = 0 if tile_addr < 0x4000 else tileset_bank
                tile_ids[y][x] = rom_byte(tile_bank, tile_addr)
    except Exception:
        return None
    return tile_ids


def _map_header(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
) -> tuple[int, int] | None:
    if not (0 <= map_id <= 0xFF):
        return None
    header_ptrs = symbols.address("MapHeaderPointers") or MAP_HEADER_POINTERS
    header_banks = symbols.address("MapHeaderBanks") or MAP_HEADER_BANKS
    banks_bank = 0 if header_banks < 0x4000 else MAP_HEADER_BANKS_BANK
    try:
        map_bank = rom_byte(banks_bank, header_banks + map_id)
        header = rom_byte(0, header_ptrs + map_id * 2) | (
            rom_byte(0, header_ptrs + map_id * 2 + 1) << 8
        )
    except Exception:
        return None
    return map_bank, header


def _map_walk_bounds(
    symbols: SymbolMap, read_byte: ReadByte
) -> tuple[int, int] | None:
    width_addr = symbols.address("wCurMapWidth")
    height_addr = symbols.address("wCurMapHeight")
    if width_addr is None or height_addr is None:
        return None
    try:
        width_blocks = int(read_byte(width_addr))
        height_blocks = int(read_byte(height_addr))
    except Exception:
        return None
    if width_blocks <= 0 or height_blocks <= 0:
        return None
    return width_blocks * 2, height_blocks * 2


def _on_map(x: int, y: int, bounds: tuple[int, int] | None) -> bool:
    if x < 0 or y < 0:
        return False
    if bounds is None:
        return True
    width, height = bounds
    return x < width and y < height


def _sort_key(
    item: dict[str, Any], player_x: int | None, player_y: int | None
) -> tuple[int, int, int]:
    x, y = int(item["x"]), int(item["y"])
    if isinstance(player_x, int) and isinstance(player_y, int):
        distance = abs(x - player_x) + abs(y - player_y)
    else:
        distance = 0
    return distance, y, x


def _make_rom_reader(
    read_rom_byte: ReadRomByte | None,
) -> Callable[[int, int], int] | None:
    if read_rom_byte is None:
        return None

    def rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return int(read_rom_byte(0, address))
        return int(read_rom_byte(bank, address))

    return rom_byte


def _table_location(
    symbols: SymbolMap, name: str, fallback_bank: int, fallback_addr: int
) -> tuple[int, int] | None:
    labeled = _named_location(symbols, name, None)
    if labeled is not None:
        return labeled
    return fallback_bank, fallback_addr


def _named_location(
    symbols: SymbolMap,
    name: str,
    fallback: tuple[int, int] | None,
) -> tuple[int, int] | None:
    addr = symbols.address(name)
    if addr is None:
        return fallback
    bank = _label_bank(symbols, name)
    if bank is None:
        bank = 0 if addr < 0x4000 else (fallback[0] if fallback is not None else 0)
    return bank, addr


def _func_ids(symbols: SymbolMap, names: tuple[str, ...]) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    for name in names:
        loc = _named_location(symbols, name, _FALLBACK_FUNCS.get(name))
        if loc is not None:
            found.add(loc)
    return found


def _label_bank(symbols: SymbolMap, name: str) -> int | None:
    source = symbols.source
    if not source:
        return None
    banks = _SYM_BANK_CACHE.get(source)
    if banks is None:
        banks = {}
        path = Path(source)
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                match = SYMBOL_RE.match(line.strip())
                if match:
                    banks[match.group("label")] = int(match.group("bank"), 16)
        _SYM_BANK_CACHE[source] = banks
    return banks.get(name)
