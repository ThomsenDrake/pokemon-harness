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
GYM_TILESET = 7
CUT_TREE_TILES_BY_TILESET: dict[int, int] = {
    OVERWORLD_TILESET: 0x3D,
    GYM_TILESET: 0x50,
}
MAX_MAP_BLOCKS = 128
COLLISION_LIST_LIMIT = 256
BLOCK_BYTES = 16
# pret pokered/pokeblue: TilePairCollisionsLand at 00:0c7e, water table follows.
TILE_PAIR_COLLISIONS_LAND = 0x0C7E
PAIR_TABLE_LIMIT = 64
# pret tileset ids run through PLATEAU (0x17); leave headroom for Yellow.
MAX_PAIR_TILESET_ID = 0x1F
NUM_TILESETS = 24
TILESET_ENTRY_BYTES = 12
MAP_HEADER_BYTES = 10
CONNECTION_HEADER_BYTES = 11
# pret pokered/pokeblue ROM tables. Used when the .sym omits the labels.
MAP_HEADER_POINTERS = 0x01AE
MAP_HEADER_BANKS = 0x423D
MAP_HEADER_BANKS_BANK = 3
TILESETS = 0x47BE
TILESETS_BANK = 3
_CONNECTION_SPECS = (
    ("north", "wNorthConnectedMap", "wNorthConnectedMapYAlignment", "wNorthConnectedMapXAlignment"),
    ("south", "wSouthConnectedMap", "wSouthConnectedMapYAlignment", "wSouthConnectedMapXAlignment"),
    ("west", "wWestConnectedMap", "wWestConnectedMapYAlignment", "wWestConnectedMapXAlignment"),
    ("east", "wEastConnectedMap", "wEastConnectedMapYAlignment", "wEastConnectedMapXAlignment"),
)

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

SPINNER_TABLE_SYMBOLS: dict[int, tuple[str, ...]] = {
    45: ("ViridianGymArrowTilePlayerMovement",),
    200: (
        "RocketHideout2ArrowTilePlayerMovement",
        "RocketHideoutB2FArrowTilePlayerMovement",
    ),
    201: (
        "RocketHideout3ArrowTilePlayerMovement",
        "RocketHideoutB3FArrowTilePlayerMovement",
    ),
}
MAX_SPINNER_TABLE_ENTRIES = 128
MAX_SPINNER_RLE_PAIRS = 64
_SPINNER_PAD_DELTA: dict[int, tuple[int, int]] = {
    0x10: (1, 0),
    0x20: (-1, 0),
    0x40: (0, -1),
    0x80: (0, 1),
}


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
    cut_tile = CUT_TREE_TILES_BY_TILESET.get(tileset & 0x7F)
    cut_trees: list[list[int]] = []
    grass_tile_addr = addr("wGrassTile")
    grass_tile: int | None = None
    if grass_tile_addr is not None:
        raw_grass = read_byte(grass_tile_addr)
        if raw_grass not in (0x00, 0xFF) and raw_grass in passable_tiles:
            grass_tile = raw_grass
    grass_tiles: list[list[int]] = []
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
                if cut_tile is not None and tile_id == cut_tile:
                    cut_trees.append([x, y])
            elif grass_tile is not None and tile_id == grass_tile:
                grass_tiles.append([x, y])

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

    blocked = {(x, y) for x, y in impassable}
    pair_table = _read_land_pair_table(symbols, rom_byte)
    pair_edges = land_pair_edges(
        tile_ids,
        blocked,
        tileset,
        pair_table,
    )
    spinner_hops = _read_spinner_hops_gen1(
        symbols,
        read_byte,
        read_rom_byte,
        width,
        height,
        blocked,
        pair_edges,
    )
    if spinner_hops:
        existing_hop_keys = {(h["x"], h["y"], h["dir"]) for h in hops}
        for hop in spinner_hops:
            key = (hop["x"], hop["y"], hop["dir"])
            if key not in existing_hop_keys:
                existing_hop_keys.add(key)
                hops.append(hop)

    payload: dict[str, Any] = {
        "width": width,
        "height": height,
        "impassable": impassable,
        "cut_trees": cut_trees,
        "grass_tiles": grass_tiles,
        "hops": hops,
        "pair_edges": pair_edges,
    }
    crossings = _connection_crossings(
        symbols,
        read_byte,
        read_rom_byte,
        tile_ids,
        blocked,
        tileset,
        pair_table,
    )
    if crossings is not None:
        payload["crossings"] = crossings
    return payload


def _read_spinner_hops_gen1(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None,
    width: int,
    height: int,
    impassable: set[tuple[int, int]],
    pair_edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if read_rom_byte is None:
        return []
    cur_map_addr = symbols.address("wCurMap")
    if cur_map_addr is None:
        return []
    try:
        map_id = int(read_byte(cur_map_addr))
    except Exception:
        return []
    symbol_names = SPINNER_TABLE_SYMBOLS.get(map_id)
    if symbol_names is None:
        return []
    bank_addr = symbols.bank_addr(*symbol_names)
    if bank_addr is None:
        return []
    bank, table_addr = bank_addr
    if 0x4000 <= table_addr < 0x8000:
        min_ptr, max_ptr = 0x4000, 0x8000
    elif bank == 0 and 0 <= table_addr < 0x4000:
        min_ptr, max_ptr = 0x0000, 0x4000
    else:
        return []

    pair_blocked = {
        (int(edge["x"]), int(edge["y"]), str(edge["dir"]))
        for edge in pair_edges
    }
    spinner_hops: list[dict[str, Any]] = []
    seen_hops: set[tuple[int, int, str]] = set()
    seen_triggers: set[tuple[int, int]] = set()

    try:
        for entry_idx in range(MAX_SPINNER_TABLE_ENTRIES):
            entry_addr = table_addr + entry_idx * 4
            if entry_addr >= max_ptr:
                break
            sy = int(read_rom_byte(bank, entry_addr))
            if sy == 0xFF:
                break
            if entry_addr + 3 >= max_ptr:
                break
            sx = int(read_rom_byte(bank, entry_addr + 1))
            rle_ptr = int(read_rom_byte(bank, entry_addr + 2)) | (
                int(read_rom_byte(bank, entry_addr + 3)) << 8
            )
            if not (min_ptr <= rle_ptr < max_ptr):
                continue
            if not (0 <= sx < width and 0 <= sy < height) or (sx, sy) in impassable:
                continue
            if (sx, sy) in seen_triggers:
                continue

            pairs: list[tuple[int, int, int]] = []
            terminated = False
            valid = True
            for pair_idx in range(MAX_SPINNER_RLE_PAIRS):
                p_addr = rle_ptr + pair_idx * 2
                if p_addr >= max_ptr:
                    valid = False
                    break
                pad_dir = int(read_rom_byte(bank, p_addr))
                if pad_dir == 0xFF:
                    terminated = True
                    break
                delta = _SPINNER_PAD_DELTA.get(pad_dir)
                if delta is None or p_addr + 1 >= max_ptr:
                    valid = False
                    break
                count = int(read_rom_byte(bank, p_addr + 1))
                if count <= 0:
                    valid = False
                    break
                pairs.append((delta[0], delta[1], count))

            if not (valid and terminated and pairs):
                continue

            lx, ly = sx, sy
            for dx, dy, count in reversed(pairs):
                lx += dx * count
                ly += dy * count
            if not (0 <= lx < width and 0 <= ly < height):
                continue
            if (lx, ly) in impassable or (lx, ly) == (sx, sy):
                continue

            seen_triggers.add((sx, sy))
            for direction, (dx, dy) in _DELTA.items():
                px, py = sx - dx, sy - dy
                if not (0 <= px < width and 0 <= py < height):
                    continue
                if (px, py) in impassable:
                    continue
                if (px, py, direction) in pair_blocked:
                    continue
                key = (px, py, direction)
                if key in seen_hops:
                    continue
                seen_hops.add(key)
                spinner_hops.append(
                    {
                        "x": px,
                        "y": py,
                        "dir": direction,
                        "land_x": lx,
                        "land_y": ly,
                        "kind": "spinner",
                    }
                )
    except Exception:
        return []

    return spinner_hops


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


def _s8(value: int) -> int:
    return value - 256 if value >= 128 else value


def _rom_table_addr(symbols: SymbolMap, name: str, fallback: int) -> int:
    labeled = symbols.address(name)
    return labeled if labeled is not None else fallback


def _make_rom_reader(
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None,
) -> Callable[[int, int], int] | None:
    if read_rom_byte is None:
        return None

    def rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return int(read_rom_byte(0, address))
        return int(read_rom_byte(bank, address))

    return rom_byte


def _read_neighbor_grid(
    rom_byte: Callable[[int, int], int],
    symbols: SymbolMap,
    map_id: int,
) -> tuple[int, int, list[list[int]], set[int], int] | None:
    """Decode one map's walk grid from ROM headers, blocks, and tileset collision."""
    if not (0 <= map_id <= 0xFF):
        return None
    header_ptrs = _rom_table_addr(symbols, "MapHeaderPointers", MAP_HEADER_POINTERS)
    header_banks = _rom_table_addr(symbols, "MapHeaderBanks", MAP_HEADER_BANKS)
    tilesets = _rom_table_addr(symbols, "Tilesets", TILESETS)
    banks_bank = 0 if header_banks < 0x4000 else MAP_HEADER_BANKS_BANK
    tilesets_bank = 0 if tilesets < 0x4000 else TILESETS_BANK
    try:
        map_bank = rom_byte(banks_bank, header_banks + map_id)
        header = rom_byte(0, header_ptrs + map_id * 2) | (
            rom_byte(0, header_ptrs + map_id * 2 + 1) << 8
        )
        tileset = rom_byte(map_bank, header)
        height_blocks = rom_byte(map_bank, header + 1)
        width_blocks = rom_byte(map_bank, header + 2)
        blocks_ptr = rom_byte(map_bank, header + 3) | (rom_byte(map_bank, header + 4) << 8)
    except Exception:
        return None
    if not (1 <= width_blocks <= MAX_MAP_BLOCKS and 1 <= height_blocks <= MAX_MAP_BLOCKS):
        return None
    if not (0 <= tileset < NUM_TILESETS):
        return None
    entry = tilesets + tileset * TILESET_ENTRY_BYTES
    try:
        tileset_bank = rom_byte(tilesets_bank, entry)
        tileset_blocks = rom_byte(tilesets_bank, entry + 1) | (
            rom_byte(tilesets_bank, entry + 2) << 8
        )
        coll_ptr = rom_byte(tilesets_bank, entry + 5) | (rom_byte(tilesets_bank, entry + 6) << 8)
    except Exception:
        return None

    def tileset_byte(address: int) -> int:
        bank = 0 if address < 0x4000 else tileset_bank
        return rom_byte(bank, address)

    passable = _read_collision_list(tileset_byte, coll_ptr)
    if not passable:
        return None

    width = width_blocks * 2
    height = height_blocks * 2
    tile_ids = [[0] * width for _ in range(height)]
    try:
        for y in range(height):
            for x in range(width):
                block_id = rom_byte(
                    0 if blocks_ptr < 0x4000 else map_bank,
                    blocks_ptr + (y // 2) * width_blocks + (x // 2),
                )
                local_x = (x % 2) * 2
                local_y = (y % 2) * 2 + 1
                tile_ids[y][x] = tileset_byte(
                    tileset_blocks + block_id * BLOCK_BYTES + local_y * 4 + local_x
                )
    except Exception:
        return None
    return width, height, tile_ids, passable, tileset


def _landing_tile(
    direction: str,
    x: int,
    y: int,
    x_align: int,
    y_align: int,
) -> tuple[int, int]:
    if direction in ("north", "south"):
        return x + x_align, y_align
    return x_align, y + y_align


def _connection_crossings(
    symbols: SymbolMap,
    read_byte: ReadByte,
    read_rom_byte: ReadRomByte | None,
    tile_ids: list[list[int]],
    impassable: set[tuple[int, int]],
    tileset: int,
    pair_table: list[tuple[int, int, int]],
) -> dict[str, list[list[int]]] | None:
    """Source-edge tiles whose outward step lands on a legal neighbor tile."""
    needed = ["wCurMapConnections", *(spec[1] for spec in _CONNECTION_SPECS)]
    if any(symbols.address(name) is None for name in needed):
        return None
    rom_byte = _make_rom_reader(read_byte, read_rom_byte)
    if rom_byte is None:
        return None
    if not tile_ids or not tile_ids[0]:
        return None

    height = len(tile_ids)
    width = len(tile_ids[0])
    pair_set = {
        frozenset((tile_a, tile_b))
        for entry_tileset, tile_a, tile_b in pair_table
        if entry_tileset == tileset
    }
    crossings: dict[str, list[list[int]]] = {}
    neighbor_cache: dict[int, tuple[int, int, list[list[int]], set[int], int] | None] = {}

    for direction, map_label, y_label, x_label in _CONNECTION_SPECS:
        map_addr = symbols.address(map_label)
        y_addr = symbols.address(y_label)
        x_addr = symbols.address(x_label)
        if map_addr is None or y_addr is None or x_addr is None:
            return None
        try:
            dest = read_byte(map_addr)
            y_align = _s8(read_byte(y_addr))
            x_align = _s8(read_byte(x_addr))
        except Exception:
            return None
        if dest == 0xFF:
            continue
        if dest not in neighbor_cache:
            neighbor_cache[dest] = _read_neighbor_grid(rom_byte, symbols, dest)
        neighbor = neighbor_cache[dest]
        legal: list[list[int]] = []
        if neighbor is None:
            crossings[direction] = legal
            continue
        n_width, n_height, n_tiles, n_passable, _n_tileset = neighbor
        if direction == "north":
            sources = [(x, 0) for x in range(width)]
        elif direction == "south":
            sources = [(x, height - 1) for x in range(width)]
        elif direction == "west":
            sources = [(0, y) for y in range(height)]
        else:
            sources = [(width - 1, y) for y in range(height)]
        for sx, sy in sources:
            if (sx, sy) in impassable:
                continue
            lx, ly = _landing_tile(direction, sx, sy, x_align, y_align)
            if not (0 <= lx < n_width and 0 <= ly < n_height):
                continue
            if n_tiles[ly][lx] not in n_passable:
                continue
            if pair_set and frozenset((tile_ids[sy][sx], n_tiles[ly][lx])) in pair_set:
                continue
            legal.append([sx, sy])
        crossings[direction] = legal
    return crossings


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
