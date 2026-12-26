"""Static Gen 1 geography decoded from ROM map headers, warps, and tilesets.

Each map's walk grid, directional ledges, warp destinations, and outdoor
connection crossings are read once per ROM load. LAST_MAP ($FF) warps resolve
through the destination warp index on the outdoor map that owns the interior.
Nothing here is hardcoded per map.
"""
from __future__ import annotations

from typing import Any, Callable

from env.collision_gen1 import (
    CONNECTION_HEADER_BYTES,
    MAP_HEADER_BANKS,
    MAP_HEADER_BANKS_BANK,
    MAP_HEADER_POINTERS,
    OVERWORLD_TILESET,
    _DELTA,
    _LEDGE_HOPS,
    _landing_tile,
    _read_land_pair_table,
    _read_neighbor_grid,
    _rom_table_addr,
    _s8,
    land_pair_edges,
)
from env.pokered_names import MAP_NAMES
from env.symbols import SymbolMap

ReadRomByte = Callable[[int, int], int]

LAST_MAP = 0xFF
MAX_MAP_ID = 0xF7
# pret CheckIfInOutsideMap: OVERWORLD (0) or PLATEAU (0x17). LAST_MAP returns
# to wLastMap, which is only written when warping off one of those maps.
PLATEAU_TILESET = 0x17
# pret wCurMapConnections bits; headers follow north, south, west, east.
_CONNECTION_BITS = (
    (0x08, "north"),
    (0x04, "south"),
    (0x02, "west"),
    (0x01, "east"),
)
def file_rom_reader(rom: bytes) -> ReadRomByte:
    def read_rom_byte(bank: int, address: int) -> int:
        if address < 0x4000:
            return rom[address]
        return rom[bank * 0x4000 + (address - 0x4000)]

    return read_rom_byte


def build_geography_gen1(
    symbols: SymbolMap,
    read_rom_byte: ReadRomByte,
) -> dict[str, Any] | None:
    """Decode every readable map and precompute static port-to-port walks."""
    pair_table = _read_land_pair_table(symbols, lambda addr: _rom_byte(read_rom_byte, 0, addr))
    raw_maps: dict[int, dict[str, Any]] = {}
    for map_id in range(MAX_MAP_ID + 1):
        decoded = _read_map(symbols, read_rom_byte, map_id, pair_table)
        if decoded is not None:
            raw_maps[map_id] = decoded
    if not raw_maps:
        return None
    _resolve_warp_destinations(raw_maps)
    maps: dict[str, Any] = {}
    for map_id, raw in raw_maps.items():
        maps[str(map_id)] = _compact_map(map_id, raw)
    return {"maps": maps}


def _rom_byte(read_rom_byte: ReadRomByte, bank: int, address: int) -> int:
    if address < 0x4000:
        return int(read_rom_byte(0, address))
    return int(read_rom_byte(bank, address))


def _read_map(
    symbols: SymbolMap,
    read_rom_byte: ReadRomByte,
    map_id: int,
    pair_table: list[tuple[int, int, int]],
) -> dict[str, Any] | None:
    def rom_byte(bank: int, address: int) -> int:
        return _rom_byte(read_rom_byte, bank, address)

    grid = _read_neighbor_grid(rom_byte, symbols, map_id)
    if grid is None:
        return None
    width, height, tile_ids, passable, tileset = grid
    impassable = {
        (x, y)
        for y in range(height)
        for x in range(width)
        if tile_ids[y][x] not in passable
    }
    hops = _ledge_hops(tile_ids, impassable, tileset)
    pair_edges = land_pair_edges(tile_ids, impassable, tileset, pair_table)
    header = _map_header(symbols, rom_byte, map_id)
    if header is None:
        return None
    warps, connections, object_ok = _read_warps_and_connections(
        symbols, rom_byte, map_id, header
    )
    if not object_ok:
        return None
    return {
        "map_id": map_id,
        "name": MAP_NAMES.get(map_id, f"map {map_id}"),
        "width": width,
        "height": height,
        "tile_ids": tile_ids,
        "passable": passable,
        "tileset": tileset,
        "impassable": impassable,
        "hops": hops,
        "pair_edges": pair_edges,
        "warps": warps,
        "connections": connections,
    }


def _map_header(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
) -> tuple[int, int] | None:
    header_ptrs = _rom_table_addr(symbols, "MapHeaderPointers", MAP_HEADER_POINTERS)
    header_banks = _rom_table_addr(symbols, "MapHeaderBanks", MAP_HEADER_BANKS)
    banks_bank = 0 if header_banks < 0x4000 else MAP_HEADER_BANKS_BANK
    try:
        map_bank = rom_byte(banks_bank, header_banks + map_id)
        header = rom_byte(0, header_ptrs + map_id * 2) | (
            rom_byte(0, header_ptrs + map_id * 2 + 1) << 8
        )
    except Exception:
        return None
    return map_bank, header


def _read_warps_and_connections(
    symbols: SymbolMap,
    rom_byte: Callable[[int, int], int],
    map_id: int,
    header: tuple[int, int],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], bool]:
    map_bank, header_addr = header
    try:
        conn_bits = rom_byte(map_bank, header_addr + 9)
        cursor = header_addr + 10
        connections: dict[str, dict[str, Any]] = {}
        for bit, direction in _CONNECTION_BITS:
            if not (conn_bits & bit):
                continue
            dest = rom_byte(map_bank, cursor)
            y_align = _s8(rom_byte(map_bank, cursor + 7))
            x_align = _s8(rom_byte(map_bank, cursor + 8))
            connections[direction] = {
                "dest": dest,
                "y_align": y_align,
                "x_align": x_align,
            }
            cursor += CONNECTION_HEADER_BYTES
        object_ptr = rom_byte(map_bank, cursor) | (rom_byte(map_bank, cursor + 1) << 8)
        object_bank = 0 if object_ptr < 0x4000 else map_bank
        warp_count = rom_byte(object_bank, object_ptr + 1)
        if not (0 <= warp_count <= 32):
            return [], connections, False
        warps: list[dict[str, Any]] = []
        cursor = object_ptr + 2
        for _ in range(warp_count):
            y = rom_byte(object_bank, cursor)
            x = rom_byte(object_bank, cursor + 1)
            dest_warp = rom_byte(object_bank, cursor + 2)
            dest_map = rom_byte(object_bank, cursor + 3)
            warps.append(
                {
                    "x": x,
                    "y": y,
                    "dest_map": dest_map,
                    "dest_warp": dest_warp,
                }
            )
            cursor += 4
        return warps, connections, True
    except Exception:
        return [], {}, False


def _ledge_hops(
    tile_ids: list[list[int]],
    impassable: set[tuple[int, int]],
    tileset: int,
) -> list[dict[str, Any]]:
    if tileset != OVERWORLD_TILESET or not tile_ids or not tile_ids[0]:
        return []
    height = len(tile_ids)
    width = len(tile_ids[0])
    hops: list[dict[str, Any]] = []
    for y in range(height):
        for x in range(width):
            if (x, y) in impassable:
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
                if not (0 <= lx < width and 0 <= ly < height) or (lx, ly) in impassable:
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
    return hops


def _resolve_warp_destinations(raw_maps: dict[int, dict[str, Any]]) -> None:
    owners: dict[int, list[int]] = {}
    for map_id, raw in raw_maps.items():
        for warp in raw["warps"]:
            dest = warp["dest_map"]
            if dest != LAST_MAP:
                owners.setdefault(dest, []).append(map_id)
    for map_id, raw in raw_maps.items():
        resolved: list[dict[str, Any]] = []
        for warp in raw["warps"]:
            dest_map = warp["dest_map"]
            dest_warp = warp["dest_warp"]
            landing_maps: list[int]
            if dest_map == LAST_MAP:
                # Stairs and other indoor warps can point at this map, but
                # LAST_MAP only returns to an outdoor map.
                landing_maps = [
                    owner
                    for owner in dict.fromkeys(owners.get(map_id, []))
                    if _outside_map(raw_maps.get(owner))
                ]
            else:
                landing_maps = [dest_map]
            landings: list[dict[str, int]] = []
            for land_map in landing_maps:
                dest = raw_maps.get(land_map)
                if dest is None or not (0 <= dest_warp < len(dest["warps"])):
                    continue
                target = dest["warps"][dest_warp]
                landings.append(
                    {"map_id": land_map, "x": target["x"], "y": target["y"]}
                )
            item = {
                "x": warp["x"],
                "y": warp["y"],
                "landings": landings,
            }
            resolved.append(item)
        raw["warps"] = resolved
        raw["connections"] = _connection_edges(raw, raw_maps)


def _outside_map(raw: dict[str, Any] | None) -> bool:
    if not isinstance(raw, dict):
        return False
    return raw.get("tileset") in (OVERWORLD_TILESET, PLATEAU_TILESET)


def _connection_edges(
    raw: dict[str, Any],
    raw_maps: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    width, height = raw["width"], raw["height"]
    tile_ids = raw["tile_ids"]
    impassable = raw["impassable"]
    out: dict[str, Any] = {}
    for direction, spec in raw["connections"].items():
        dest_id = spec["dest"]
        dest = raw_maps.get(dest_id)
        edges: list[dict[str, int]] = []
        if dest is not None:
            if direction == "north":
                sources = [(x, 0) for x in range(width)]
            elif direction == "south":
                sources = [(x, height - 1) for x in range(width)]
            elif direction == "west":
                sources = [(0, y) for y in range(height)]
            else:
                sources = [(width - 1, y) for y in range(height)]
            n_width, n_height = dest["width"], dest["height"]
            n_tiles, n_passable = dest["tile_ids"], dest["passable"]
            for sx, sy in sources:
                if (sx, sy) in impassable:
                    continue
                lx, ly = _landing_tile(
                    direction, sx, sy, spec["x_align"], spec["y_align"]
                )
                if not (0 <= lx < n_width and 0 <= ly < n_height):
                    continue
                if n_tiles[ly][lx] not in n_passable:
                    continue
                edges.append({"x": sx, "y": sy, "land_x": lx, "land_y": ly})
        out[direction] = {"dest": dest_id, "edges": edges}
    return out


def collision_constraints(
    collision: dict[str, Any],
) -> tuple[set[str], dict[tuple[int, int, str], tuple[int, int]], tuple[int, int] | None]:
    """Turn a collision payload into the directed walls goto uses."""
    width, height = collision.get("width"), collision.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return set(), {}, None
    impassable = {
        (int(tile[0]), int(tile[1]))
        for tile in (collision.get("impassable") or [])
        if isinstance(tile, (list, tuple)) and len(tile) >= 2
    }
    hops: dict[tuple[int, int, str], tuple[int, int]] = {}
    for hop in collision.get("hops") or []:
        if not isinstance(hop, dict):
            continue
        direction = hop.get("dir")
        hx, hy, land_x, land_y = hop.get("x"), hop.get("y"), hop.get("land_x"), hop.get("land_y")
        if (
            direction not in _DELTA
            or not isinstance(hx, int)
            or not isinstance(hy, int)
            or not isinstance(land_x, int)
            or not isinstance(land_y, int)
        ):
            continue
        hops[(hx, hy, direction)] = (land_x, land_y)
    walls: set[str] = set()
    for y in range(height):
        for x in range(width):
            if (x, y) in impassable:
                continue
            for direction, (dx, dy) in _DELTA.items():
                if (x, y, direction) in hops:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < width and 0 <= ny < height) or (nx, ny) in impassable:
                    walls.add(f"{x},{y},{direction}")
    for edge in collision.get("pair_edges") or []:
        if not isinstance(edge, dict):
            continue
        direction = edge.get("dir")
        ex, ey = edge.get("x"), edge.get("y")
        if (
            direction not in _DELTA
            or not isinstance(ex, int)
            or not isinstance(ey, int)
            or (ex, ey, direction) in hops
        ):
            continue
        walls.add(f"{ex},{ey},{direction}")
    return walls, hops, (width, height)


def flood(
    start: tuple[int, int],
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
) -> set[tuple[int, int]]:
    """Directed walk fill. Warp tiles can be entered but not walked through."""
    from collections import deque

    width, height = bounds
    box = (0, width - 1, 0, height - 1)
    seen: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])
    while queue:
        x, y = queue.popleft()
        if (x, y) != start and (x, y) in warps:
            continue
        for direction, (dx, dy) in _DELTA.items():
            if f"{x},{y},{direction}" in walls:
                continue
            hop_land = hops.get((x, y, direction))
            if hop_land is not None:
                nx, ny = hop_land
            else:
                nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height):
                continue
            if (nx, ny) in seen:
                continue
            seen.add((nx, ny))
            queue.append((nx, ny))
    return seen


def _compact_map(map_id: int, raw: dict[str, Any]) -> dict[str, Any]:
    collision = {
        "width": raw["width"],
        "height": raw["height"],
        "impassable": [[x, y] for x, y in sorted(raw["impassable"])],
        "hops": raw["hops"],
        "pair_edges": raw["pair_edges"],
    }
    walls, hops, bounds = collision_constraints(collision)
    assert bounds is not None
    warp_tiles = frozenset((w["x"], w["y"]) for w in raw["warps"])
    ports: list[dict[str, Any]] = []
    for index, warp in enumerate(raw["warps"]):
        ports.append(
            {
                "kind": "warp",
                "index": index,
                "x": warp["x"],
                "y": warp["y"],
            }
        )
    for direction, spec in raw["connections"].items():
        for edge in spec["edges"]:
            ports.append(
                {
                    "kind": "connection",
                    "dir": direction,
                    "x": edge["x"],
                    "y": edge["y"],
                    "land_x": edge["land_x"],
                    "land_y": edge["land_y"],
                    "dest": spec["dest"],
                }
            )
    links: dict[str, list[int]] = {}
    for i, port in enumerate(ports):
        start = (port["x"], port["y"])
        if start in raw["impassable"]:
            links[str(i)] = []
            continue
        reach = flood(start, walls, hops, bounds, warp_tiles)
        links[str(i)] = [
            j
            for j, other in enumerate(ports)
            if (other["x"], other["y"]) in reach
        ]
    return {
        "id": map_id,
        "name": raw["name"],
        "width": raw["width"],
        "height": raw["height"],
        "warps": raw["warps"],
        "connections": raw["connections"],
        "links": links,
    }
