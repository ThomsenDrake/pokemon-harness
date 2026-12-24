"""Gen 1 overworld collision from WRAM map blocks and ROM tileset data.

Walk tiles are 16x16. Passability uses the bottom-left 8x8 tile of each walk
cell, matched against the current tileset's collision list (pret CheckTilePassable).
OVERWORLD ledges are directional: HandleLedges only hops in the facing direction
listed in LedgeTiles, landing two walk tiles away.
Land tile-pair collisions (pret TilePairCollisionsLand) block a step between two
walkable tiles whose bottom-left 8x8 ids match a pair for the current tileset,
in either order.
"""
from __future__ import annotations

from typing import Any, Callable

from env.symbols import SymbolMap

ReadByte = Callable[[int], int]
ReadRomByte = Callable[[int, int], int]

MAP_BORDER = 3
OVERWORLD_TILESET = 0
MAX_MAP_BLOCKS = 128
COLLISION_LIST_LIMIT = 256
BLOCK_BYTES = 16
# pret pokered/pokeblue: TilePairCollisionsLand at 00:0c7e, water table follows.
TILE_PAIR_COLLISIONS_LAND = 0x0C7E
PAIR_TABLE_LIMIT = 64
# pret tileset ids run through PLATEAU (0x17); leave headroom for Yellow.
MAX_PAIR_TILESET_ID = 0x1F

# pret data/tilesets/ledge_tiles.asm: standing tile, ledge tile, hop direction.
_LEDGE_HOPS: tuple[tuple[int, int, str], ...] = (
    (0x2C, 0x37, "DOWN"),
    (0x39, 0x36, "DOWN"),
    (0x39, 0x37, "DOWN"),
    (0x2C, 0x27, "LEFT"),
    (0x39, 0x27, "LEFT"),
    (0x2C, 0x0D, "RIGHT"),
    (0x2C, 0x1D, "RIGHT"),
    (0x39, 0x0D, "RIGHT"),
)
_DELTA = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


def read_collision_gen1(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None = None,
) -> dict[str, Any] | None:
    """Return the current map's walk grid, or None if labels/data are missing."""

    def addr(*names: str) -> int | None:
        return symbols.address(*names)

    width_addr = addr("wCurMapWidth")
    height_addr = addr("wCurMapHeight")
    map_addr = addr("wOverworldMap")
    tileset_addr = addr("wCurMapTileset")
    blocks_ptr_addr = addr("wTilesetBlocksPtr")
    coll_ptr_addr = addr("wTilesetCollisionPtr")
    bank_addr = addr("wTilesetBank")
    end_addr = addr("wOverworldMapEnd")
    if (
        width_addr is None
        or height_addr is None
        or map_addr is None
        or tileset_addr is None
        or blocks_ptr_addr is None
        or coll_ptr_addr is None
        or bank_addr is None
    ):
        return None

    width_blocks = read_byte(width_addr)
    height_blocks = read_byte(height_addr)
    if not (1 <= width_blocks <= MAX_MAP_BLOCKS and 1 <= height_blocks <= MAX_MAP_BLOCKS):
        return None

    stride = width_blocks + MAP_BORDER * 2
    last_index = (height_blocks - 1 + MAP_BORDER) * stride + (width_blocks - 1 + MAP_BORDER)
    map_bytes = (end_addr - map_addr) if end_addr is not None else 1300
    if last_index >= map_bytes:
        return None

    tileset = read_byte(tileset_addr)
    tileset_bank = read_byte(bank_addr)
    blocks_ptr = _read_u16(read_byte, blocks_ptr_addr)
    coll_ptr = _read_u16(read_byte, coll_ptr_addr)
    if blocks_ptr is None or coll_ptr is None:
        return None

    def rom_byte(address: int) -> int:
        bank = 0 if address < 0x4000 else tileset_bank
        if read_rom_byte is not None:
            return int(read_rom_byte(bank, address))
        # Switchable-bank tileset data is wrong if we read the currently mapped bank.
        if address >= 0x4000:
            raise RuntimeError("banked ROM read required for tileset data")
        return int(read_byte(address))

    if read_rom_byte is None and (blocks_ptr >= 0x4000 or coll_ptr >= 0x4000):
        return None

    passable_tiles = _read_collision_list(rom_byte, coll_ptr)
    if not passable_tiles:
        return None

    width = width_blocks * 2
    height = height_blocks * 2
    tile_ids = [[0] * width for _ in range(height)]
    impassable: list[list[int]] = []
    for y in range(height):
        for x in range(width):
            block_x, block_y = x // 2, y // 2
            block_index = (block_y + MAP_BORDER) * stride + (block_x + MAP_BORDER)
            block_id = read_byte(map_addr + block_index)
            # Bottom-left 8x8 tile of the 16x16 walk cell.
            local_x = (x % 2) * 2
            local_y = (y % 2) * 2 + 1
            tile_id = rom_byte(blocks_ptr + block_id * BLOCK_BYTES + local_y * 4 + local_x)
            tile_ids[y][x] = tile_id
            if tile_id not in passable_tiles:
                impassable.append([x, y])

    hops: list[dict[str, Any]] = []
    if tileset == OVERWORLD_TILESET:
        blocked = {(x, y) for x, y in impassable}
        for y in range(height):
            for x in range(width):
                if (x, y) in blocked:
                    continue
                standing = tile_ids[y][x]
                for stand_tile, ledge_tile, direction in _LEDGE_HOPS:
                    if standing != stand_tile:
                        continue
                    dx, dy = _DELTA[direction]
                    fx, fy = x + dx, y + dy
                    lx, ly = x + 2 * dx, y + 2 * dy
                    if not (0 <= fx < width and 0 <= fy < height):
                        continue
                    if tile_ids[fy][fx] != ledge_tile:
                        continue
                    if not (0 <= lx < width and 0 <= ly < height) or (lx, ly) in blocked:
                        continue
                    hops.append(
                        {
                            "x": x,
                            "y": y,
                            "dir": direction,
                            "land_x": lx,
                            "land_y": ly,
                        }
                    )

    pair_edges = land_pair_edges(
        tile_ids,
        {(x, y) for x, y in impassable},
        tileset,
        _read_land_pair_table(symbols, rom_byte),
    )

    return {
        "width": width,
        "height": height,
        "impassable": impassable,
        "hops": hops,
        "pair_edges": pair_edges,
    }


def land_pair_edges(
    tile_ids: list[list[int]],
    impassable: set[tuple[int, int]],
    tileset: int,
    pairs: list[tuple[int, int, int]],
) -> list[dict[str, Any]]:
    """Blocked directed steps between adjacent walk tiles that match a land pair."""
    blocked_pairs = {
        frozenset((tile_a, tile_b))
        for entry_tileset, tile_a, tile_b in pairs
        if entry_tileset == tileset
    }
    if not blocked_pairs or not tile_ids or not tile_ids[0]:
        return []

    height = len(tile_ids)
    width = len(tile_ids[0])
    edges: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()
    opposite = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
    for y in range(height):
        for x in range(width):
            if (x, y) in impassable:
                continue
            standing = tile_ids[y][x]
            for direction, (dx, dy) in _DELTA.items():
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height) or (nx, ny) in impassable:
                    continue
                if frozenset((standing, tile_ids[ny][nx])) not in blocked_pairs:
                    continue
                for ex, ey, edir in ((x, y, direction), (nx, ny, opposite[direction])):
                    key = (ex, ey, edir)
                    if key in seen:
                        continue
                    seen.add(key)
                    edges.append({"x": ex, "y": ey, "dir": edir})
    return edges


def _read_u16(read_byte: ReadByte, address: int) -> int | None:
    try:
        return read_byte(address) | (read_byte(address + 1) << 8)
    except Exception:
        return None


def _read_collision_list(rom_byte: Callable[[int], int], address: int) -> set[int]:
    tiles: set[int] = set()
    for offset in range(COLLISION_LIST_LIMIT):
        value = rom_byte(address + offset)
        if value == 0xFF:
            return tiles
        tiles.add(value)
    return set()


def _read_land_pair_table(
    symbols: SymbolMap,
    rom_byte: Callable[[int], int],
) -> list[tuple[int, int, int]]:
    """Load TilePairCollisionsLand from the pret symbol or the known bank-0 offset."""
    candidates: list[int] = []
    labeled = symbols.address("TilePairCollisionsLand")
    if labeled is not None:
        candidates.append(labeled)
    if TILE_PAIR_COLLISIONS_LAND not in candidates:
        candidates.append(TILE_PAIR_COLLISIONS_LAND)
    for address in candidates:
        if not (0 <= address < 0x4000):
            continue
        table = _parse_land_pair_table(rom_byte, address)
        if table is not None:
            return table
    return []


def _parse_land_pair_table(
    rom_byte: Callable[[int], int],
    address: int,
) -> list[tuple[int, int, int]] | None:
    entries: list[tuple[int, int, int]] = []
    offset = 0
    while offset < PAIR_TABLE_LIMIT:
        tileset = rom_byte(address + offset)
        if tileset == 0xFF:
            return entries
        if tileset > MAX_PAIR_TILESET_ID or offset + 2 >= PAIR_TABLE_LIMIT:
            return None
        entries.append(
            (tileset, rom_byte(address + offset + 1), rom_byte(address + offset + 2))
        )
        offset += 3
    return None
