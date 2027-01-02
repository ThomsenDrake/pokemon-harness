"""Spatial and world memory for visited maps, warps, tiles, walls, blockers, and gotos."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Literal, Mapping

from harness.durable_memory import (
    geography_mismatch_reason,
    live_memory_path,
    load_memory_file,
    merge_learned_connections,
    merge_learned_warps,
)

DELTA: dict[str, tuple[int, int]] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
}
STEP_TO_CARDINAL: dict[str, str] = {
    "UP": "north",
    "DOWN": "south",
    "LEFT": "west",
    "RIGHT": "east",
}
OPPOSITE_CARDINAL: dict[str, str] = {
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
}
MAX_WALLS_PER_MAP = 200
MAX_FAILED_GOTOS = 32
MAX_FAILED_GOTO_LINES = 6
MAX_CONNECTION_TILES = 8
_MAP_QUERY_PUNCT_RE = re.compile(r"[^a-z0-9]+")

WarpToken = tuple[Literal["warp"], int, int]
ConnToken = tuple[Literal["conn"], str]
ComponentToken = WarpToken | ConnToken
_RouteState = tuple[int, tuple[int, int] | None, ComponentToken | None]


@dataclass
class ObservedComponent:
    warps: set[tuple[int, int]] = field(default_factory=set)
    connections: set[str] = field(default_factory=set)
    complete: bool = True
    one_way_tokens: frozenset[ComponentToken] = field(default_factory=frozenset)

    def tokens(self) -> set[ComponentToken]:
        out: set[ComponentToken] = {("warp", x, y) for x, y in self.warps}
        out.update(("conn", direction) for direction in self.connections)
        return out

    def contains(self, token: ComponentToken) -> bool:
        if token[0] == "warp":
            return (token[1], token[2]) in self.warps
        return token[1] in self.connections

    def can_reach(self, token: ComponentToken) -> bool:
        return self.contains(token) or token in self.one_way_tokens


def _normalize_component_warps(raw: Iterable[Any]) -> set[tuple[int, int]]:
    warps: set[tuple[int, int]] = set()
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], bool) or isinstance(item[1], bool):
                continue
        coord = parse_tile_coord(item)
        if coord is not None:
            warps.add(coord)
    return warps


def _normalize_component_connections(raw: Iterable[Any]) -> set[str]:
    return {
        cardinal
        for item in raw
        if isinstance(item, str)
        and (cardinal := item.strip().lower()) in OPPOSITE_CARDINAL
    }


def _normalize_component_tokens(raw: Iterable[Any]) -> set[ComponentToken]:
    tokens: set[ComponentToken] = set()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        kind = item[0]
        if kind == "warp" and len(item) >= 3:
            x, y = item[1], item[2]
            if (
                isinstance(x, int)
                and not isinstance(x, bool)
                and isinstance(y, int)
                and not isinstance(y, bool)
                and x >= 0
                and y >= 0
            ):
                tokens.add(("warp", x, y))
        elif kind == "conn" and isinstance(item[1], str):
            cardinal = item[1].strip().lower()
            if cardinal in OPPOSITE_CARDINAL:
                tokens.add(("conn", cardinal))
    return tokens


def _encode_component_tokens(tokens: Iterable[ComponentToken]) -> list[list[Any]]:
    ordered = sorted(
        tokens,
        key=lambda tok: (
            (0, tok[2], tok[1], "") if tok[0] == "warp" else (1, 0, 0, tok[1])
        ),
    )
    return [
        ["warp", tok[1], tok[2]] if tok[0] == "warp" else ["conn", tok[1]]
        for tok in ordered
    ]


def merge_component_into_list(
    existing: list[ObservedComponent],
    candidate: ObservedComponent,
) -> tuple[list[ObservedComponent], bool]:
    new_warps = _normalize_component_warps(candidate.warps)
    new_conns = _normalize_component_connections(candidate.connections)
    if not new_warps and not new_conns:
        return existing, False
    new_undirected = ObservedComponent(new_warps, new_conns).tokens()
    new_one_way = frozenset(
        _normalize_component_tokens(candidate.one_way_tokens) - new_undirected
    )
    new_complete = bool(candidate.complete)
    overlapping = [
        c for c in existing if (c.warps & new_warps) or (c.connections & new_conns)
    ]
    others = [c for c in existing if c not in overlapping]
    if not overlapping:
        return (
            [*others, ObservedComponent(new_warps, new_conns, new_complete, new_one_way)],
            True,
        )
    merged_warps = set(new_warps).union(*(c.warps for c in overlapping))
    merged_conns = set(new_conns).union(*(c.connections for c in overlapping))
    merged_undirected = ObservedComponent(merged_warps, merged_conns).tokens()
    merged_one_way = frozenset(
        set(new_one_way).union(*(c.one_way_tokens for c in overlapping))
        - merged_undirected
    )
    merged_all = merged_undirected | set(merged_one_way)
    complete = (
        new_complete
        and merged_warps <= new_warps
        and merged_conns <= new_conns
        and merged_all <= (new_undirected | set(new_one_way))
    ) or any(
        c.complete
        and merged_warps <= c.warps
        and merged_conns <= c.connections
        and merged_all <= (c.tokens() | set(c.one_way_tokens))
        for c in overlapping
    )
    merged = ObservedComponent(merged_warps, merged_conns, complete, merged_one_way)
    if len(overlapping) == 1 and overlapping[0] == merged:
        return existing, False
    return [*others, merged], True


def encode_map_components(
    components: Mapping[int, list[ObservedComponent]],
) -> dict[str, list[dict[str, Any]]]:
    encoded: dict[str, list[dict[str, Any]]] = {}
    for map_id in sorted(components):
        rows: list[dict[str, Any]] = []
        for c in components[map_id]:
            if not c.warps and not c.connections:
                continue
            row: dict[str, Any] = {
                "warps": [[x, y] for x, y in sorted(c.warps, key=lambda t: (t[1], t[0]))],
                "connections": sorted(c.connections),
                "complete": bool(c.complete),
            }
            if c.one_way_tokens:
                row["one_way_tokens"] = _encode_component_tokens(c.one_way_tokens)
            rows.append(row)
        if rows:
            rows.sort(
                key=lambda r: (
                    r["warps"],
                    r["connections"],
                    r.get("one_way_tokens") or [],
                    r["complete"],
                )
            )
            encoded[str(map_id)] = rows
    return encoded


def parse_map_components(raw: Any) -> dict[int, list[ObservedComponent]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, list[ObservedComponent]] = {}
    for key, entries in raw.items():
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(entries, list):
            continue
        comps: list[ObservedComponent] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            raw_warps = item.get("warps")
            raw_conns = item.get("connections")
            raw_one_way = item.get("one_way_tokens")
            comps, _ = merge_component_into_list(
                comps,
                ObservedComponent(
                    warps=_normalize_component_warps(raw_warps) if isinstance(raw_warps, list) else set(),
                    connections=_normalize_component_connections(raw_conns) if isinstance(raw_conns, list) else set(),
                    complete=item.get("complete") is True,
                    one_way_tokens=frozenset(_normalize_component_tokens(raw_one_way))
                    if isinstance(raw_one_way, list)
                    else frozenset(),
                ),
            )
        if comps:
            parsed[map_id] = comps
    return parsed


def merge_map_components(
    committed: Mapping[int, list[ObservedComponent]],
    live: Mapping[int, list[ObservedComponent]],
) -> tuple[dict[int, list[ObservedComponent]], int]:
    merged: dict[int, list[ObservedComponent]] = {
        mid: [
            ObservedComponent(
                set(c.warps), set(c.connections), c.complete, frozenset(c.one_way_tokens)
            )
            for c in comps
        ]
        for mid, comps in committed.items()
    }
    added = 0
    for mid, comps in live.items():
        current = merged.get(mid, [])
        for comp in comps:
            current, changed = merge_component_into_list(current, comp)
            if changed:
                added += 1
        if current:
            merged[mid] = current
    return merged, added


def _edge_source_token(edge: Mapping[str, Any]) -> ComponentToken | None:
    if edge.get("kind") == "warp":
        x, y = edge.get("x"), edge.get("y")
        return ("warp", x, y) if isinstance(x, int) and isinstance(y, int) else None
    if edge.get("kind") == "connection":
        direction = edge.get("direction")
        return ("conn", direction) if isinstance(direction, str) and direction in OPPOSITE_CARDINAL else None
    return None


def _step_discovered_edge(edge: Mapping[str, Any]) -> _RouteState:
    nxt_map = int(edge["to_map"])
    if edge["kind"] == "warp":
        lx, ly = int(edge["land_x"]), int(edge["land_y"])
        return nxt_map, (lx, ly), ("warp", lx, ly)
    raw_land = edge.get("land_tile")
    nxt_pos = (
        (int(raw_land[0]), int(raw_land[1]))
        if isinstance(raw_land, tuple) and len(raw_land) == 2
        else None
    )
    opp = OPPOSITE_CARDINAL.get(str(edge.get("direction") or ""))
    return nxt_map, nxt_pos, (("conn", opp) if opp is not None else None)


def normalize_map_name(name: str) -> str:
    cleaned = name.replace("é", "e").replace("É", "e").lower().strip()
    return _MAP_QUERY_PUNCT_RE.sub(" ", cleaned).strip()


def step_destination(x: int, y: int, direction: str) -> tuple[int, int] | None:
    delta = DELTA.get(direction)
    if delta is None:
        return None
    return x + delta[0], y + delta[1]


def destination_from_hops(
    hops: Mapping[tuple[int, int, str], tuple[int, int]],
    x: int,
    y: int,
    direction: str,
) -> tuple[int, int] | None:
    """Tile a directional step would enter, including a ledge-hop landing."""
    land = hops.get((x, y, direction))
    if land is not None:
        return land
    return step_destination(x, y, direction)


def purge_boxed_tiles(walls: set[str], x: int, y: int) -> None:
    """Drop bogus walls when all four directions from one tile are marked blocked."""
    directions = ("UP", "DOWN", "LEFT", "RIGHT")
    if all(f"{x},{y},{d}" in walls for d in directions):
        for d in directions:
            walls.discard(f"{x},{y},{d}")


def encode_walls(walls: Mapping[int, set[str]]) -> dict[str, list[str]]:
    return {str(k): sorted(v) for k, v in walls.items()}


def parse_walls(raw: Any) -> dict[int, set[str]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, set[str]] = {}
    for key, value in raw.items():
        if not isinstance(value, list):
            continue
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        wall_set = {str(entry) for entry in value if isinstance(entry, str)}
        for entry in list(wall_set):
            try:
                x, y, _ = entry.split(",")
                purge_boxed_tiles(wall_set, int(x), int(y))
            except ValueError:
                continue
        parsed[map_id] = wall_set
    return parsed


def encode_object_blockers(
    blockers: Mapping[int, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    encoded: dict[str, list[dict[str, Any]]] = {}
    for map_id, entries in blockers.items():
        rows: list[dict[str, Any]] = []
        for entry in entries:
            x, y = entry.get("x"), entry.get("y")
            if not (isinstance(x, int) and isinstance(y, int)):
                continue
            row: dict[str, Any] = {"x": x, "y": y}
            slot = entry.get("slot")
            if isinstance(slot, int):
                row["slot"] = slot
            rows.append(row)
        if rows:
            encoded[str(map_id)] = rows
    return encoded


def parse_object_blockers(raw: Any) -> dict[int, list[dict[str, Any]]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, list[dict[str, Any]]] = {}
    for key, entries in raw.items():
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(entries, list):
            continue
        rows: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()
        for item in entries:
            if not isinstance(item, dict):
                continue
            x, y = item.get("x"), item.get("y")
            if not (isinstance(x, int) and isinstance(y, int)):
                continue
            if (x, y) in seen:
                continue
            seen.add((x, y))
            row: dict[str, Any] = {"x": x, "y": y}
            slot = item.get("slot")
            if isinstance(slot, int):
                row["slot"] = slot
            rows.append(row)
        if rows:
            parsed[map_id] = rows
    return parsed


def encode_world(world: Mapping[int, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(k): v for k, v in world.items()}


def parse_world(raw: Any) -> dict[int, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        parsed[map_id] = value
    return parsed


def encode_warps(warps: Mapping[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {k: dict(v) for k, v in sorted(warps.items())}


def _parse_connection_tiles(raw: Any) -> list[list[int]]:
    if not isinstance(raw, list):
        return []
    tiles: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for item in raw:
        coord = parse_tile_coord(item)
        if coord is None or coord in seen:
            continue
        seen.add(coord)
        tiles.append([coord[0], coord[1]])
        if len(tiles) >= MAX_CONNECTION_TILES:
            break
    return tiles


def encode_crossed_connections(
    connections: Mapping[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    encoded: dict[str, dict[str, Any]] = {}
    for k, v in sorted(connections.items()):
        row = dict(v)
        tiles = _parse_connection_tiles(row.get("tiles"))
        if tiles:
            row["tiles"] = tiles
        else:
            row.pop("tiles", None)
        encoded[k] = row
    return encoded


def parse_crossed_connections(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        parts = key.split(",")
        if len(parts) != 2:
            continue
        try:
            int(parts[0])
        except ValueError:
            continue
        direction = parts[1].strip().lower()
        if direction not in OPPOSITE_CARDINAL:
            continue
        dst_map = value.get("map_id")
        if not isinstance(dst_map, int):
            continue
        name = value.get("name")
        row: dict[str, Any] = {
            "map_id": dst_map,
            "name": name if isinstance(name, str) and name else f"map {dst_map}",
        }
        tiles = _parse_connection_tiles(value.get("tiles"))
        if tiles:
            row["tiles"] = tiles
        parsed[f"{int(parts[0])},{direction}"] = row
    return parsed


def parse_warps(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, dict):
            continue
        dst_map, dst_x, dst_y = value.get("map_id"), value.get("x"), value.get("y")
        if not (
            isinstance(dst_map, int)
            and isinstance(dst_x, int)
            and isinstance(dst_y, int)
        ):
            continue
        name = value.get("name")
        entry: dict[str, Any] = {
            "map_id": dst_map,
            "x": dst_x,
            "y": dst_y,
            "name": name if isinstance(name, str) and name else f"map {dst_map}",
        }
        if value.get("inferred_return") is True:
            entry["inferred_return"] = True
        parsed[key] = entry
    return parsed


def parse_tile_coord(item: Any) -> tuple[int, int] | None:
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        x, y = item[0], item[1]
        if isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0:
            return x, y
        return None
    if isinstance(item, str) and "," in item:
        left, right = item.split(",", 1)
        try:
            x, y = int(left), int(right)
        except ValueError:
            return None
        if x >= 0 and y >= 0:
            return x, y
    return None


def encode_tiles(
    tiles: Mapping[int, set[tuple[int, int]]],
) -> dict[str, list[list[int]]]:
    encoded: dict[str, list[list[int]]] = {}
    for map_id, coords in tiles.items():
        encoded[str(map_id)] = [
            [x, y] for x, y in sorted(coords, key=lambda tile: (tile[1], tile[0]))
        ]
    return encoded


def parse_tiles(raw: Any) -> dict[int, set[tuple[int, int]]]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, set[tuple[int, int]]] = {}
    for key, value in raw.items():
        try:
            map_id = int(key)
        except (TypeError, ValueError):
            continue
        if not isinstance(value, list):
            continue
        coords: set[tuple[int, int]] = set()
        for item in value:
            tile = parse_tile_coord(item)
            if tile is not None:
                coords.add(tile)
        if coords:
            parsed[map_id] = coords
    return parsed


def encode_failed_gotos(entries: list[dict[str, int]]) -> list[list[int]]:
    return [
        [
            entry["map_id"],
            entry["seed_x"],
            entry["seed_y"],
            entry["tx"],
            entry["ty"],
            entry["count"],
            entry["last_turn"],
        ]
        for entry in entries
    ]


def parse_failed_gotos(raw: Any) -> list[dict[str, int]]:
    if not isinstance(raw, list):
        return []
    parsed: list[dict[str, int]] = []
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 7:
            map_id, seed_x, seed_y, tx, ty, count, last_turn = item[:7]
        elif isinstance(item, dict):
            map_id = item.get("map_id")
            seed_x = item.get("seed_x")
            seed_y = item.get("seed_y")
            tx = item.get("tx")
            ty = item.get("ty")
            count = item.get("count")
            last_turn = item.get("last_turn")
        else:
            continue
        if not (
            isinstance(map_id, int)
            and isinstance(seed_x, int)
            and isinstance(seed_y, int)
            and isinstance(tx, int)
            and isinstance(ty, int)
            and isinstance(count, int)
            and isinstance(last_turn, int)
        ):
            continue
        if min(seed_x, seed_y, tx, ty) < 0 or count <= 0:
            continue
        parsed.append(
            {
                "map_id": map_id,
                "seed_x": seed_x,
                "seed_y": seed_y,
                "tx": tx,
                "ty": ty,
                "count": count,
                "last_turn": last_turn,
            }
        )
    if len(parsed) > MAX_FAILED_GOTOS:
        parsed = parsed[-MAX_FAILED_GOTOS:]
    return parsed


def parse_pending_goto(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    map_id = raw.get("map_id")
    tx, ty = raw.get("tx"), raw.get("ty")
    x, y = raw.get("x"), raw.get("y")
    result = raw.get("result")
    if not (
        isinstance(map_id, int)
        and isinstance(tx, int)
        and isinstance(ty, int)
        and isinstance(x, int)
        and isinstance(y, int)
    ):
        return None
    if min(tx, ty, x, y) < 0:
        return None
    if not isinstance(result, str) or not result:
        return None
    return {
        "map_id": map_id,
        "tx": tx,
        "ty": ty,
        "x": x,
        "y": y,
        "result": result,
    }


def failed_goto_age(last_turn: int, clock: int) -> str:
    if last_turn <= 0 or clock <= 0 or last_turn > clock:
        return "earlier"
    age = clock - last_turn
    if age <= 0:
        return "this turn"
    unit = "turn" if age == 1 else "turns"
    return f"{age} {unit} ago"


class WorldMemory:
    """Discovered spatial and world memory, kept separate from ROM geography lookups."""

    def __init__(self, *, on_dirty: Callable[[], None] | None = None) -> None:
        self._on_dirty = on_dirty
        self.walls: dict[int, set[str]] = {}
        self.object_blockers: dict[int, list[dict[str, Any]]] = {}
        self.world: dict[int, dict[str, Any]] = {}
        self.warps: dict[str, dict[str, Any]] = {}
        self.crossed_connections: dict[str, dict[str, Any]] = {}
        self.map_components: dict[int, list[ObservedComponent]] = {}
        self.tiles: dict[int, set[tuple[int, int]]] = {}
        self.failed_gotos: list[dict[str, int]] = []
        self.pending_goto: dict[str, Any] | None = None

    def _mark_dirty(self) -> None:
        if self._on_dirty is not None:
            self._on_dirty()

    def clear(self) -> None:
        self.walls = {}
        self.object_blockers = {}
        self.world = {}
        self.warps = {}
        self.crossed_connections = {}
        self.map_components = {}
        self.tiles = {}
        self.failed_gotos = []
        self.pending_goto = None

    def serialize(self) -> dict[str, Any]:
        return {
            "walls": encode_walls(self.walls),
            "object_blockers": encode_object_blockers(self.object_blockers),
            "world": encode_world(self.world),
            "warps": encode_warps(self.warps),
            "crossed_connections": encode_crossed_connections(self.crossed_connections),
            "map_components": encode_map_components(self.map_components),
            "tiles": encode_tiles(self.tiles),
            "failed_gotos": encode_failed_gotos(self.failed_gotos),
            "pending_goto": dict(self.pending_goto) if self.pending_goto else None,
        }

    def restore(self, data: Mapping[str, Any]) -> None:
        raw_walls = data.get("walls")
        if isinstance(raw_walls, dict):
            self.walls = parse_walls(raw_walls)
        self.object_blockers = parse_object_blockers(data.get("object_blockers"))
        raw_world = data.get("world")
        if isinstance(raw_world, dict):
            self.world = parse_world(raw_world)
        self.warps = parse_warps(data.get("warps"))
        self.crossed_connections = parse_crossed_connections(
            data.get("crossed_connections")
        )
        self.map_components = parse_map_components(data.get("map_components"))
        self.tiles = parse_tiles(data.get("tiles"))
        self.failed_gotos = parse_failed_gotos(data.get("failed_gotos"))
        self.pending_goto = parse_pending_goto(data.get("pending_goto"))

    def record_component(
        self,
        map_id: int,
        *,
        warps: Iterable[tuple[int, int]] = (),
        connections: Iterable[str] = (),
        one_way_tokens: Iterable[ComponentToken] = (),
        complete: bool = True,
    ) -> bool:
        if not isinstance(map_id, int) or isinstance(map_id, bool):
            return False
        existing = self.map_components.get(map_id, [])
        updated, changed = merge_component_into_list(
            existing,
            ObservedComponent(
                warps=_normalize_component_warps(warps),
                connections=_normalize_component_connections(connections),
                complete=bool(complete),
                one_way_tokens=frozenset(_normalize_component_tokens(one_way_tokens)),
            ),
        )
        if not changed:
            return False
        self.map_components[map_id] = updated
        self._mark_dirty()
        return True

    def component_index_for_token(
        self, map_id: int, token: ComponentToken
    ) -> tuple[int, ObservedComponent] | None:
        comps = self.map_components.get(map_id)
        if not comps:
            return None
        for idx, comp in enumerate(comps):
            if comp.contains(token):
                return idx, comp
        return None

    def component_for_token(
        self, map_id: int, token: ComponentToken
    ) -> ObservedComponent | None:
        hit = self.component_index_for_token(map_id, token)
        return hit[1] if hit is not None else None

    def _component_allows_edge(
        self,
        map_id: int,
        arrival_token: ComponentToken | None,
        edge: Mapping[str, Any],
    ) -> bool:
        if arrival_token is None:
            return True
        comp = self.component_for_token(map_id, arrival_token)
        if comp is None:
            return True
        edge_token = _edge_source_token(edge)
        if edge_token is None:
            return True
        return comp.can_reach(edge_token)

    def visited_map_ids(self) -> set[int]:
        return set(self.world)

    def _merge_connection_tile(
        self,
        existing: Mapping[str, Any] | None,
        tile: tuple[int, int] | None,
    ) -> list[list[int]]:
        tiles = _parse_connection_tiles(
            existing.get("tiles") if isinstance(existing, Mapping) else None
        )
        if tile is None:
            return tiles
        coord = parse_tile_coord(tile)
        if coord is None:
            return tiles
        pair = [coord[0], coord[1]]
        tiles = [item for item in tiles if item != pair]
        tiles.insert(0, pair)
        return tiles[:MAX_CONNECTION_TILES]

    def record_connection(
        self,
        src_map: int,
        direction: str,
        dst_map: int,
        dst_name: str,
        *,
        src_name: str | None = None,
        src_tile: tuple[int, int] | None = None,
        dst_tile: tuple[int, int] | None = None,
        on_discovery: Callable[[], None] | None = None,
    ) -> bool:
        cardinal = STEP_TO_CARDINAL.get(direction.upper(), direction.lower())
        if cardinal not in OPPOSITE_CARDINAL or src_map == dst_map:
            return False
        key = f"{src_map},{cardinal}"
        existing = self.crossed_connections.get(key)
        is_new = existing is None
        resolved_dst = (
            dst_name.strip()
            if isinstance(dst_name, str) and dst_name.strip()
            else f"map {dst_map}"
        )
        forward_row: dict[str, Any] = {
            "map_id": dst_map,
            "name": resolved_dst,
        }
        forward_tiles = self._merge_connection_tile(existing, src_tile)
        if forward_tiles:
            forward_row["tiles"] = forward_tiles
        self.crossed_connections[key] = forward_row
        reverse_dir = OPPOSITE_CARDINAL[cardinal]
        reverse_key = f"{dst_map},{reverse_dir}"
        resolved_src = (
            src_name.strip()
            if isinstance(src_name, str) and src_name.strip()
            else f"map {src_map}"
        )
        existing_rev = self.crossed_connections.get(reverse_key)
        if existing_rev is None:
            rev_row: dict[str, Any] = {
                "map_id": src_map,
                "name": resolved_src,
            }
            rev_tiles = self._merge_connection_tile(None, dst_tile)
            if rev_tiles:
                rev_row["tiles"] = rev_tiles
            self.crossed_connections[reverse_key] = rev_row
        elif dst_tile is not None:
            rev_tiles = self._merge_connection_tile(existing_rev, dst_tile)
            if rev_tiles:
                updated_rev = dict(existing_rev)
                updated_rev["tiles"] = rev_tiles
                self.crossed_connections[reverse_key] = updated_rev
        if is_new and on_discovery is not None:
            on_discovery()
        self._mark_dirty()
        return is_new

    def discovered_map_names(self) -> dict[int, str]:
        names: dict[int, str] = {}

        def _remember(map_id: int, raw_name: Any) -> None:
            fallback = f"map {map_id}"
            candidate = (
                raw_name.strip()
                if isinstance(raw_name, str) and raw_name.strip()
                else fallback
            )
            current = names.get(map_id)
            if current is None or (current == fallback and candidate != fallback):
                names[map_id] = candidate

        for key, dest in self.warps.items():
            parts = key.split(",")
            if len(parts) == 3:
                try:
                    _remember(int(parts[0]), None)
                except ValueError:
                    pass
            dst_map = dest.get("map_id")
            if isinstance(dst_map, int):
                _remember(dst_map, dest.get("name"))

        for key, rec in self.crossed_connections.items():
            parts = key.split(",")
            if len(parts) == 2:
                try:
                    _remember(int(parts[0]), None)
                except ValueError:
                    pass
            dst_map = rec.get("map_id")
            if isinstance(dst_map, int):
                _remember(dst_map, rec.get("name"))

        for map_id, entry in self.world.items():
            raw = entry.get("name") if isinstance(entry, dict) else None
            if isinstance(raw, str) and raw.strip():
                names[map_id] = raw.strip()
            else:
                _remember(map_id, None)
        return names

    def resolve_discovered_map(self, query: str) -> tuple[int, str] | None:
        if not isinstance(query, str):
            return None
        norm = normalize_map_name(query)
        if not norm:
            return None
        discovered = self.discovered_map_names()
        if not discovered:
            return None
        ordered = sorted(discovered.items())
        for map_id, name in ordered:
            if normalize_map_name(name) == norm:
                return map_id, name
        for map_id, name in ordered:
            if norm == f"map {map_id}":
                return map_id, name
        prefix_matches = [
            (map_id, name)
            for map_id, name in ordered
            if normalize_map_name(name).startswith(norm)
        ]
        if len(prefix_matches) == 1:
            return prefix_matches[0]
        substring_matches = [
            (map_id, name)
            for map_id, name in ordered
            if norm in normalize_map_name(name)
        ]
        if len(substring_matches) == 1:
            return substring_matches[0]
        return None

    def _discovered_adjacency(
        self, *, include_inferred: bool = True
    ) -> dict[int, list[dict[str, Any]]]:
        names = self.discovered_map_names()
        adjacency: dict[int, list[dict[str, Any]]] = {}

        warp_rows: list[tuple[int, bool, int, int, int, dict[str, Any]]] = []
        for key, dest in self.warps.items():
            if not include_inferred and dest.get("inferred_return"):
                continue
            parts = key.split(",")
            if len(parts) != 3:
                continue
            try:
                src_map, sx, sy = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            dst_map = dest.get("map_id")
            dst_x = dest.get("x")
            dst_y = dest.get("y")
            if not (
                isinstance(dst_map, int)
                and isinstance(dst_x, int)
                and isinstance(dst_y, int)
                and dst_map != src_map
            ):
                continue
            dst_label = names.get(
                dst_map,
                str(dest.get("name") or f"map {dst_map}"),
            )
            warp_rows.append(
                (
                    src_map,
                    bool(dest.get("inferred_return")),
                    sx,
                    sy,
                    dst_map,
                    {
                        "kind": "warp",
                        "from_map": src_map,
                        "from_name": names.get(src_map, f"map {src_map}"),
                        "x": sx,
                        "y": sy,
                        "to_map": dst_map,
                        "to_name": dst_label,
                        "land_x": dst_x,
                        "land_y": dst_y,
                    },
                )
            )
        for src_map, _inferred, _sx, _sy, _dst_map, edge in sorted(
            warp_rows, key=lambda row: (row[0], row[1], row[2], row[3], row[4])
        ):
            adjacency.setdefault(src_map, []).append(edge)

        conn_rows: list[tuple[int, str, int, dict[str, Any]]] = []
        for key, rec in self.crossed_connections.items():
            parts = key.split(",")
            if len(parts) != 2:
                continue
            try:
                src_map = int(parts[0])
            except ValueError:
                continue
            cardinal = parts[1].strip().lower()
            dst_map = rec.get("map_id")
            if (
                cardinal not in OPPOSITE_CARDINAL
                or not isinstance(dst_map, int)
                or dst_map == src_map
            ):
                continue
            tiles = [
                (coord[0], coord[1])
                for coord in _parse_connection_tiles(rec.get("tiles"))
            ]
            rev_rec = self.crossed_connections.get(
                f"{dst_map},{OPPOSITE_CARDINAL[cardinal]}"
            )
            rev_tiles = (
                _parse_connection_tiles(rev_rec.get("tiles"))
                if isinstance(rev_rec, Mapping) and rev_rec.get("map_id") == src_map
                else []
            )
            land_tile: tuple[int, int] | None = (
                (rev_tiles[0][0], rev_tiles[0][1]) if rev_tiles else None
            )
            conn_rows.append(
                (
                    src_map,
                    cardinal,
                    dst_map,
                    {
                        "kind": "connection",
                        "from_map": src_map,
                        "from_name": names.get(src_map, f"map {src_map}"),
                        "direction": cardinal,
                        "to_map": dst_map,
                        "to_name": names.get(
                            dst_map,
                            str(rec.get("name") or f"map {dst_map}"),
                        ),
                        "tiles": tiles,
                        "land_tile": land_tile,
                    },
                )
            )
        for src_map, _cardinal, _dst_map, edge in sorted(
            conn_rows, key=lambda row: (row[0], row[1], row[2])
        ):
            adjacency.setdefault(src_map, []).append(edge)

        return adjacency

    def find_discovered_route(
        self,
        src_map: int,
        dst_map: int,
        *,
        start_pos: tuple[int, int] | None = None,
        can_reach_exit: Callable[
            [int, tuple[int, int] | None, dict[str, Any]], bool
        ]
        | None = None,
    ) -> list[dict[str, Any]] | None:
        if not (isinstance(src_map, int) and isinstance(dst_map, int)):
            return None
        if src_map == dst_map:
            return []
        start_token: ComponentToken | None = (
            ("warp", start_pos[0], start_pos[1]) if start_pos is not None else None
        )
        for include_inferred in (False, True):
            adjacency = self._discovered_adjacency(include_inferred=include_inferred)
            start_state: _RouteState = (src_map, start_pos, start_token)
            seen: set[_RouteState] = {start_state}
            parent: dict[_RouteState, tuple[_RouteState, dict[str, Any]]] = {}
            queue: deque[_RouteState] = deque([start_state])
            while queue:
                cur_map, cur_pos, cur_token = queue.popleft()
                check_comp = (
                    (cur_map != src_map) or (can_reach_exit is None) or (cur_pos is None)
                )
                for edge in adjacency.get(cur_map, ()):
                    if can_reach_exit is not None and not can_reach_exit(
                        cur_map, cur_pos, edge
                    ):
                        continue
                    if check_comp and not self._component_allows_edge(
                        cur_map, cur_token, edge
                    ):
                        continue
                    nxt_state = _step_discovered_edge(edge)
                    if nxt_state in seen:
                        continue
                    seen.add(nxt_state)
                    parent[nxt_state] = ((cur_map, cur_pos, cur_token), edge)
                    if nxt_state[0] == dst_map:
                        path: list[dict[str, Any]] = []
                        node: _RouteState = nxt_state
                        while node in parent:
                            prev, step_edge = parent[node]
                            path.append(dict(step_edge))
                            node = prev
                        path.reverse()
                        return path
                    queue.append(nxt_state)
        return None

    def reachable_discovered_maps(
        self,
        src_map: int,
        *,
        start_pos: tuple[int, int] | None = None,
        can_reach_exit: Callable[
            [int, tuple[int, int] | None, dict[str, Any]], bool
        ]
        | None = None,
    ) -> list[tuple[int, str]]:
        if not isinstance(src_map, int):
            return []
        names = self.discovered_map_names()
        adjacency = self._discovered_adjacency()
        start_token: ComponentToken | None = (
            ("warp", start_pos[0], start_pos[1]) if start_pos is not None else None
        )
        start_state: _RouteState = (src_map, start_pos, start_token)
        seen: set[_RouteState] = {start_state}
        seen_maps: set[int] = {src_map}
        queue: deque[_RouteState] = deque([start_state])
        while queue:
            cur_map, cur_pos, cur_token = queue.popleft()
            check_comp = (
                (cur_map != src_map) or (can_reach_exit is None) or (cur_pos is None)
            )
            for edge in adjacency.get(cur_map, ()):
                if can_reach_exit is not None and not can_reach_exit(
                    cur_map, cur_pos, edge
                ):
                    continue
                if check_comp and not self._component_allows_edge(
                    cur_map, cur_token, edge
                ):
                    continue
                nxt_state = _step_discovered_edge(edge)
                if nxt_state in seen:
                    continue
                seen.add(nxt_state)
                seen_maps.add(nxt_state[0])
                queue.append(nxt_state)
        out = [(mid, names[mid]) for mid in seen_maps if mid in names]
        out.sort(key=lambda item: (item[1].lower(), item[0]))
        return out

    def branch_untried_summary(
        self, src_map: int, src_x: int, src_y: int
    ) -> int | None:
        learned = self.warps.get(f"{src_map},{src_x},{src_y}")
        if not learned or learned.get("inferred_return"):
            return None
        dst_map, dst_x, dst_y = learned.get("map_id"), learned.get("x"), learned.get("y")
        if not (isinstance(dst_map, int) and isinstance(dst_x, int) and isinstance(dst_y, int)):
            return None
        start_hit = self.component_index_for_token(dst_map, ("warp", dst_x, dst_y))
        if start_hit is None:
            return None
        start_node = (dst_map, start_hit[0])
        src_hit = self.component_index_for_token(src_map, ("warp", src_x, src_y))
        blocked_node = (src_map, src_hit[0]) if src_hit is not None else None
        if blocked_node == start_node:
            return None
        visited: set[tuple[int, int]] = {start_node}
        arrivals: dict[tuple[int, int], set[tuple[ComponentToken, int, tuple[int, int] | None]]] = {
            start_node: {(("warp", dst_x, dst_y), src_map, (src_x, src_y))}
        }
        queue: deque[tuple[int, int]] = deque([start_node])
        untried_tokens: set[tuple[int, ComponentToken]] = set()
        inferred_warps: list[tuple[tuple[int, int], ComponentToken, int, int, int]] = []
        all_complete = True
        saw_unobserved = False

        def _enqueue(
            nxt_map: int,
            entry_token: ComponentToken,
            from_map: int,
            from_tile: tuple[int, int] | None,
            *,
            skip_unobserved_if_start: bool = False,
        ) -> None:
            nonlocal saw_unobserved
            nxt_hit = self.component_index_for_token(nxt_map, entry_token)
            if nxt_hit is None:
                if not skip_unobserved_if_start:
                    saw_unobserved = True
                return
            nxt_node = (nxt_map, nxt_hit[0])
            if nxt_node == blocked_node:
                return
            arrivals.setdefault(nxt_node, set()).add((entry_token, from_map, from_tile))
            if nxt_node not in visited:
                visited.add(nxt_node)
                queue.append(nxt_node)

        def _process_warp(mid: int, cidx: int, wx: int, wy: int) -> None:
            token: ComponentToken = ("warp", wx, wy)
            w = self.warps.get(f"{mid},{wx},{wy}")
            w_dst_map = w.get("map_id") if w else None
            w_dst_x = w.get("x") if w else None
            w_dst_y = w.get("y") if w else None
            if not (
                w is not None
                and isinstance(w_dst_map, int)
                and isinstance(w_dst_x, int)
                and isinstance(w_dst_y, int)
            ):
                untried_tokens.add((mid, token))
                return
            if w.get("inferred_return"):
                inferred_warps.append(((mid, cidx), token, w_dst_map, w_dst_x, w_dst_y))
                return
            _enqueue(
                w_dst_map,
                ("warp", w_dst_x, w_dst_y),
                mid,
                (wx, wy),
                skip_unobserved_if_start=(
                    w_dst_map == src_map and (w_dst_x, w_dst_y) == (src_x, src_y)
                ),
            )

        def _process_conn(mid: int, direction: str) -> None:
            ctoken: ComponentToken = ("conn", direction)
            conn = self.crossed_connections.get(f"{mid},{direction}")
            c_dst_map = conn.get("map_id") if conn else None
            if not isinstance(c_dst_map, int):
                untried_tokens.add((mid, ctoken))
                return
            opp = OPPOSITE_CARDINAL.get(direction)
            if opp is not None:
                _enqueue(c_dst_map, ("conn", opp), mid, None)

        while queue:
            mid, cidx = queue.popleft()
            comp = self.map_components[mid][cidx]
            if not comp.complete:
                all_complete = False
            for wx, wy in comp.warps:
                _process_warp(mid, cidx, wx, wy)
            for direction in comp.connections:
                _process_conn(mid, direction)
            for ow_tok in comp.one_way_tokens:
                q_hit = self.component_index_for_token(mid, ow_tok)
                if q_hit is not None:
                    q_node = (mid, q_hit[0])
                    if q_node != blocked_node and q_node not in visited:
                        visited.add(q_node)
                        queue.append(q_node)
                elif ow_tok[0] == "warp":
                    _process_warp(mid, cidx, ow_tok[1], ow_tok[2])
                else:
                    _process_conn(mid, ow_tok[1])

        for node, token, w_dst_map, w_dst_x, w_dst_y in inferred_warps:
            if not any(
                arr_tok == token
                and arr_map == w_dst_map
                and (arr_tile is None or arr_tile == (w_dst_x, w_dst_y))
                for arr_tok, arr_map, arr_tile in arrivals.get(node, set())
            ):
                untried_tokens.add((node[0], token))

        if untried_tokens:
            return len(untried_tokens)
        if visited and all_complete and not saw_unobserved:
            return 0
        return None

    def branch_untried_tag(self, map_id: Any, x: Any, y: Any) -> str:
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return ""
        count = self.branch_untried_summary(map_id, x, y)
        if count is None:
            return ""
        if count == 0:
            return " [0 untried exits found in that branch]"
        noun = "exit" if count == 1 else "exits"
        return f" [{count} untried {noun} in that branch]"

    def _component_index_for_arrival(
        self,
        map_id: int,
        arrival_token: ComponentToken | None,
    ) -> int | None:
        comps = self.map_components.get(map_id)
        if not comps:
            return None
        if arrival_token is not None:
            hit = self.component_index_for_token(map_id, arrival_token)
            if hit is not None:
                return hit[0]
            if arrival_token[0] == "warp":
                ax, ay = arrival_token[1], arrival_token[2]
                adj_matches = [
                    idx
                    for idx, comp in enumerate(comps)
                    if any(abs(wx - ax) + abs(wy - ay) == 1 for wx, wy in comp.warps)
                ]
                if len(adj_matches) == 1:
                    return adj_matches[0]
        if len(comps) == 1:
            return 0
        return None

    def nearby_untried_discovered_exits(
        self,
        current_map_id: Any,
        *,
        reachable_warps: set[tuple[int, int]] | None = None,
        reachable_connections: set[str] | None = None,
        max_hops: int = 2,
        limit: int = 3,
    ) -> list[str]:
        if not isinstance(current_map_id, int) or limit <= 0 or max_hops < 0:
            return []
        names = self.discovered_map_names()
        adjacency = self._discovered_adjacency(include_inferred=True)

        start_comp_idx: int | None = None
        cur_comps = self.map_components.get(current_map_id)
        if cur_comps:
            if reachable_warps or reachable_connections:
                rw = reachable_warps or set()
                rc = reachable_connections or set()
                for idx, comp in enumerate(cur_comps):
                    if (comp.warps & rw) or (comp.connections & rc):
                        start_comp_idx = idx
                        break
            if start_comp_idx is None and len(cur_comps) == 1:
                start_comp_idx = 0

        has_live_hop0 = reachable_warps is not None or reachable_connections is not None
        start_node: tuple[int, int | None] = (current_map_id, start_comp_idx)
        visited: set[tuple[int, int | None]] = {start_node}
        queue: deque[tuple[int, int | None, int]] = deque(
            [(current_map_id, start_comp_idx, 0)]
        )
        seen_tokens: set[tuple[int, ComponentToken]] = set()
        found: list[tuple[int, int, str, str]] = []

        while queue:
            mid, cidx, hops = queue.popleft()
            if hops == 0 and has_live_hop0:
                warps_here = set(reachable_warps or ())
                conns_here = set(reachable_connections or ())
            elif cidx is not None and mid in self.map_components:
                comp = self.map_components[mid][cidx]
                warps_here = set(comp.warps) | {
                    (tok[1], tok[2])
                    for tok in comp.one_way_tokens
                    if tok[0] == "warp"
                }
                conns_here = set(comp.connections) | {
                    tok[1] for tok in comp.one_way_tokens if tok[0] == "conn"
                }
            else:
                warps_here = set()
                conns_here = set()

            map_label = names.get(mid) or f"map {mid}"
            for direction in sorted(conns_here):
                if f"{mid},{direction}" in self.crossed_connections:
                    continue
                ctok: ComponentToken = ("conn", direction)
                if (mid, ctok) in seen_tokens:
                    continue
                seen_tokens.add((mid, ctok))
                label = f"{map_label} {direction} connection (not yet crossed)"
                found.append((hops, 0, f"{map_label.lower()}:{direction}", label))

            for wx, wy in sorted(warps_here, key=lambda tile: (tile[1], tile[0])):
                if f"{mid},{wx},{wy}" in self.warps:
                    continue
                wtok: ComponentToken = ("warp", wx, wy)
                if (mid, wtok) in seen_tokens:
                    continue
                seen_tokens.add((mid, wtok))
                label = f"{map_label} exit ({wx},{wy}) (not yet taken)"
                found.append((hops, 1, f"{map_label.lower()}:{wy:03d},{wx:03d}", label))

            if hops >= max_hops:
                continue

            for edge in adjacency.get(mid, ()):
                if hops == 0 and has_live_hop0:
                    if edge.get("kind") == "warp":
                        if (edge.get("x"), edge.get("y")) not in warps_here:
                            continue
                    elif edge.get("kind") == "connection":
                        if edge.get("direction") not in conns_here:
                            continue
                elif cidx is not None and mid in self.map_components:
                    comp = self.map_components[mid][cidx]
                    src_tok = _edge_source_token(edge)
                    if src_tok is not None and not comp.can_reach(src_tok):
                        continue
                nxt_map, _nxt_pos, arrival_tok = _step_discovered_edge(edge)
                nxt_cidx = self._component_index_for_arrival(nxt_map, arrival_tok)
                if nxt_cidx is None and self.map_components.get(nxt_map):
                    continue
                nxt_node = (nxt_map, nxt_cidx)
                if nxt_node not in visited:
                    visited.add(nxt_node)
                    queue.append((nxt_map, nxt_cidx, hops + 1))

        found.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in found[:limit]]

    def discovered_connection_name(self, map_id: Any, direction: str) -> str | None:
        if not isinstance(map_id, int) or not isinstance(direction, str):
            return None
        cardinal = STEP_TO_CARDINAL.get(direction.upper(), direction.lower())
        record = self.crossed_connections.get(f"{map_id},{cardinal}")
        if not isinstance(record, dict):
            return None
        name = record.get("name")
        if isinstance(name, str) and name:
            return name
        dst_map = record.get("map_id")
        return f"map {dst_map}" if isinstance(dst_map, int) else None

    def crossed_connections_from(self, map_id: int) -> dict[str, str]:
        out: dict[str, str] = {}
        prefix = f"{map_id},"
        for key, record in self.crossed_connections.items():
            if not key.startswith(prefix):
                continue
            parts = key.split(",")
            if len(parts) != 2:
                continue
            name = record.get("name")
            if isinstance(name, str) and name:
                out[parts[1]] = name
        return out

    def discovered_connections(self, map_id: int) -> dict[str, str]:
        out: dict[str, str] = {}
        entry = self.world.get(map_id)
        if isinstance(entry, dict):
            conns = entry.get("connections")
            if isinstance(conns, dict):
                for direction, dest in conns.items():
                    if isinstance(direction, str) and isinstance(dest, str):
                        out[direction] = dest
        out.update(self.crossed_connections_from(map_id))
        return out

    def discovered_warps_from(self, map_id: int) -> dict[tuple[int, int], dict[str, Any]]:
        prefix = f"{map_id},"
        found: dict[tuple[int, int], dict[str, Any]] = {}
        for key, dest in self.warps.items():
            if not key.startswith(prefix):
                continue
            parts = key.split(",")
            if len(parts) != 3:
                continue
            try:
                tile = (int(parts[1]), int(parts[2]))
            except ValueError:
                continue
            found[tile] = dict(dest)
        return found

    def discovered_topology(self) -> dict[str, Any]:
        """Return purely discovered maps, observed connections, and observed warps."""
        maps: dict[int, dict[str, Any]] = {}
        for map_id, entry in self.world.items():
            maps[map_id] = {
                "name": str(entry.get("name") or f"map {map_id}"),
                "visits": int(entry.get("visits") or 0),
                "connections": self.discovered_connections(map_id),
                "warps": self.discovered_warps_from(map_id),
                "explored_tiles": len(self.tiles.get(map_id, ())),
            }
        return {"maps": maps, "warps": encode_warps(self.warps)}

    def update_world(
        self,
        status: Mapping[str, Any],
        *,
        turn_counter: int = 0,
        on_discovery: Callable[[], None] | None = None,
        emit: Callable[[str, dict[str, Any]], Any] | None = None,
        rom_oracle_nav: bool = True,
    ) -> bool:
        """Record the current map in structured world memory; returns True on first discovery."""
        map_id = status.get("map_id")
        if not isinstance(map_id, int):
            return False
        if status.get("game_started") is False:
            return False
        discovered = False
        entry = self.world.get(map_id)
        if entry is None:
            discovered = True
            entry = {
                "name": status.get("map_name") or f"map {map_id}",
                "first_turn": turn_counter,
                "visits": 0,
                "connections": {},
            }
            self.world[map_id] = entry
            if on_discovery is not None:
                on_discovery()
            if emit is not None:
                emit(
                    "world_update",
                    {
                        "map_id": map_id,
                        "name": entry["name"],
                        "discovered_turn": entry["first_turn"],
                        "known_maps": len(self.world),
                    },
                )
        entry["visits"] += 1
        if rom_oracle_nav:
            conns = status.get("connections") or {}
            if conns:
                entry["connections"].update(conns)
        self._mark_dirty()
        return discovered

    def format_visited_maps(
        self,
        status: Mapping[str, Any],
        *,
        rom_oracle_nav: bool = True,
    ) -> str:
        if not self.world:
            return ""
        visited_names = {
            str(entry.get("name") or "")
            for entry in self.world.values()
            if entry.get("name")
        }
        nearby: list[str] = []

        def add(name: Any) -> None:
            if (
                isinstance(name, str)
                and name
                and name in visited_names
                and name not in nearby
            ):
                nearby.append(name)

        add(status.get("map_name"))
        map_id = status.get("map_id")
        if isinstance(map_id, int) and map_id in self.world:
            add(self.world[map_id].get("name"))
            if rom_oracle_nav:
                for dest in (self.world[map_id].get("connections") or {}).values():
                    add(dest)
            else:
                for dest in self.crossed_connections_from(map_id).values():
                    add(dest)
                for dest_info in self.discovered_warps_from(map_id).values():
                    add(dest_info.get("name"))
        if rom_oracle_nav:
            for dest in (status.get("connections") or {}).values():
                add(dest)
            for exit_tile in status.get("exits") or []:
                if isinstance(exit_tile, dict):
                    add(exit_tile.get("to"))
        count = len(self.world)
        noun = "map" if count == 1 else "maps"
        if nearby:
            return f"VISITED MAPS: {count} {noun}; nearby: {', '.join(nearby)}"
        return f"VISITED MAPS: {count} {noun}"

    def remember_tile(
        self,
        map_id: int,
        x: int,
        y: int,
        *,
        on_discovery: Callable[[], None] | None = None,
    ) -> bool:
        tiles = self.tiles.setdefault(map_id, set())
        if (x, y) in tiles:
            return False
        tiles.add((x, y))
        self._mark_dirty()
        if on_discovery is not None:
            on_discovery()
        return True

    def used_warp_sources(self, map_id: int) -> set[tuple[int, int]]:
        sources: set[tuple[int, int]] = set()
        prefix = f"{map_id},"
        for key in self.warps:
            if not key.startswith(prefix):
                continue
            parts = key.split(",")
            if len(parts) != 3:
                continue
            try:
                sources.add((int(parts[1]), int(parts[2])))
            except ValueError:
                continue
        return sources

    def record_warp(
        self,
        src_map: int,
        src_x: int,
        src_y: int,
        dst_map: int,
        dst_x: int,
        dst_y: int,
        dst_name: str,
        *,
        inferred_return: bool = False,
        on_discovery: Callable[[], None] | None = None,
    ) -> bool:
        key = f"{src_map},{src_x},{src_y}"
        existing = self.warps.get(key)
        if inferred_return:
            if existing is not None and not existing.get("inferred_return"):
                return False
            entry: dict[str, Any] = {
                "map_id": dst_map,
                "x": dst_x,
                "y": dst_y,
                "name": dst_name,
                "inferred_return": True,
            }
            if existing == entry:
                return False
            self.warps[key] = entry
            self._mark_dirty()
            return existing is None
        is_new = existing is None or (
            bool(existing.get("inferred_return"))
            and (
                existing.get("map_id"),
                existing.get("x"),
                existing.get("y"),
            )
            != (dst_map, dst_x, dst_y)
        )
        if is_new and on_discovery is not None:
            on_discovery()
        self.warps[key] = {
            "map_id": dst_map,
            "x": dst_x,
            "y": dst_y,
            "name": dst_name,
        }
        self._mark_dirty()
        return is_new

    def merge_live_warps(
        self,
        committed: Mapping[str, Any],
        identity: dict[str, Any],
        committed_path: Path,
    ) -> dict[str, Any]:
        """Merge `.live`-only learned warps onto the committed warp snapshot."""
        raw_committed_warps = committed.get("warps")
        committed_raw: dict[str, Any] = (
            raw_committed_warps if isinstance(raw_committed_warps, dict) else {}
        )
        committed_kept = len(self.warps)
        dropped = max(0, len(committed_raw) - committed_kept)

        live_path = live_memory_path(committed_path)
        live = load_memory_file(live_path)
        raw_live_warps = live.get("warps") if isinstance(live, dict) else None
        live_raw: dict[str, Any] = (
            raw_live_warps if isinstance(raw_live_warps, dict) else {}
        )
        live_parsed = parse_warps(live_raw)
        dropped += max(0, len(live_raw) - len(live_parsed))

        raw_live_connections = (
            live.get("crossed_connections") if isinstance(live, dict) else None
        )
        live_connections_raw: dict[str, Any] = (
            raw_live_connections if isinstance(raw_live_connections, dict) else {}
        )
        live_connections_parsed = parse_crossed_connections(live_connections_raw)

        raw_live_components = (
            live.get("map_components") if isinstance(live, dict) else None
        )
        live_components_raw: dict[str, Any] = (
            raw_live_components if isinstance(raw_live_components, dict) else {}
        )
        live_components_parsed = parse_map_components(live_components_raw)

        added = 0
        connections_added = 0
        components_added = 0
        live_skip: str | None = None
        if live is None:
            live_skip = "missing"
        else:
            live_skip = geography_mismatch_reason(live, identity)
            if live_skip is None:
                self.warps, added = merge_learned_warps(self.warps, live_parsed)
                self.crossed_connections, connections_added = (
                    merge_learned_connections(
                        self.crossed_connections,
                        live_connections_parsed,
                        max_tiles=MAX_CONNECTION_TILES,
                    )
                )
                self.map_components, components_added = merge_map_components(
                    self.map_components, live_components_parsed
                )
            else:
                dropped += sum(1 for key in live_parsed if key not in self.warps)

        if added or connections_added or components_added:
            self._mark_dirty()
        payload: dict[str, Any] = {
            "status": "durable_warps_merged",
            "committed": committed_kept,
            "live": len(live_parsed),
            "kept": len(self.warps),
            "added_from_live": added,
            "dropped": dropped,
        }
        if connections_added:
            payload["connections_added_from_live"] = connections_added
        if components_added:
            payload["components_added_from_live"] = components_added
        if live_skip:
            payload["live_skip"] = live_skip
        return payload

    def warp_memory_tag(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        *,
        suppress_untaken: bool = False,
    ) -> str:
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return ""
        learned = self.warps.get(f"{map_id},{x},{y}")
        if not learned:
            return "" if suppress_untaken else " not taken yet"
        name = learned.get("name") or f"map {learned.get('map_id')}"
        if learned.get("inferred_return"):
            return (
                f" leads back to {name} ({learned['x']},{learned['y']}) "
                "[arrived from here]"
            )
        return f" used, leads to {name} ({learned['x']},{learned['y']})"

    def is_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> bool:
        if not isinstance(map_id, int):
            return False
        return f"{x},{y},{direction}" in self.walls.get(map_id, set())

    def add_wall(self, map_id: int, x: int, y: int, direction: str) -> None:
        wall_set = self.walls.setdefault(map_id, set())
        if len(wall_set) < MAX_WALLS_PER_MAP:
            wall_set.add(f"{x},{y},{direction}")
        purge_boxed_tiles(wall_set, x, y)
        self._mark_dirty()

    def discard_wall(self, map_id: int, x: int, y: int, direction: str) -> bool:
        wall_set = self.walls.get(map_id)
        key = f"{x},{y},{direction}"
        if wall_set and key in wall_set:
            wall_set.discard(key)
            self._mark_dirty()
            return True
        return False

    def learned_block_count(self, map_id: Any) -> int:
        if not isinstance(map_id, int):
            return 0
        return len(self.walls.get(map_id, ())) + len(
            self.object_blockers.get(map_id, ())
        )

    def clear_map_blockers(self, map_id: int) -> None:
        self.walls.pop(map_id, None)
        self.object_blockers.pop(map_id, None)

    def record_object_blocker(
        self,
        map_id: int,
        x: int,
        y: int,
        occupant: Mapping[str, Any],
    ) -> None:
        blockers = self.object_blockers.setdefault(map_id, [])
        slot = occupant.get("slot")
        for entry in blockers:
            if entry.get("x") == x and entry.get("y") == y:
                if isinstance(slot, int) and entry.get("slot") != slot:
                    entry["slot"] = slot
                    self._mark_dirty()
                return
            if isinstance(slot, int) and entry.get("slot") == slot:
                entry["x"] = x
                entry["y"] = y
                self._mark_dirty()
                return
        if len(blockers) >= MAX_WALLS_PER_MAP:
            return
        record: dict[str, Any] = {"x": x, "y": y}
        if isinstance(slot, int):
            record["slot"] = slot
        blockers.append(record)
        self._mark_dirty()

    def forget_object_blocker(self, map_id: int, x: int, y: int) -> None:
        blockers = self.object_blockers.get(map_id)
        if not blockers:
            return
        kept = [
            entry
            for entry in blockers
            if not (entry.get("x") == x and entry.get("y") == y)
        ]
        if len(kept) != len(blockers):
            if kept:
                self.object_blockers[map_id] = kept
            else:
                self.object_blockers.pop(map_id, None)
            self._mark_dirty()

    def migrate_object_walls(
        self,
        map_id: int,
        objects: list[dict[str, Any]],
        hops: Mapping[tuple[int, int, str], tuple[int, int]],
    ) -> None:
        walls = self.walls.get(map_id)
        if not walls:
            return
        occupied = {(int(obj["x"]), int(obj["y"])): obj for obj in objects}
        changed = False
        for entry in list(walls):
            try:
                ex, ey, direction = entry.split(",")
                dest = destination_from_hops(hops, int(ex), int(ey), direction)
            except ValueError:
                continue
            occupant = occupied.get(dest) if dest is not None else None
            if occupant is None or dest is None:
                continue
            walls.discard(entry)
            self.record_object_blocker(map_id, dest[0], dest[1], occupant)
            changed = True
        if changed:
            if not walls:
                self.walls.pop(map_id, None)
            self._mark_dirty()

    def revalidate_object_blockers(
        self,
        map_id: int,
        objects: list[dict[str, Any]],
    ) -> None:
        blockers = self.object_blockers.get(map_id)
        if not blockers:
            return
        by_slot = {
            obj["slot"]: obj
            for obj in objects
            if isinstance(obj.get("slot"), int)
        }
        by_tile = {(int(obj["x"]), int(obj["y"])): obj for obj in objects}
        kept: list[dict[str, Any]] = []
        seen: set[tuple[int, int]] = set()
        changed = False
        for entry in blockers:
            slot = entry.get("slot")
            live = by_slot.get(slot) if isinstance(slot, int) else None
            if live is None:
                entry_x = entry.get("x")
                entry_y = entry.get("y")
                if isinstance(entry_x, int) and isinstance(entry_y, int):
                    live = by_tile.get((entry_x, entry_y))
            if live is None:
                changed = True
                continue
            tile = (int(live["x"]), int(live["y"]))
            if tile in seen:
                changed = True
                continue
            seen.add(tile)
            updated: dict[str, Any] = {"x": tile[0], "y": tile[1]}
            live_slot = live.get("slot")
            if isinstance(live_slot, int):
                updated["slot"] = live_slot
            elif isinstance(slot, int):
                updated["slot"] = slot
            if updated != entry:
                changed = True
            kept.append(updated)
        if not changed and kept == blockers:
            return
        if kept:
            self.object_blockers[map_id] = kept
        else:
            self.object_blockers.pop(map_id, None)
        self._mark_dirty()

    def object_blocker_edges(
        self,
        map_id: Any,
        objects: list[dict[str, Any]] | None,
        hops: Mapping[tuple[int, int, str], tuple[int, int]] | None = None,
    ) -> set[str]:
        if not isinstance(map_id, int):
            return set()
        blockers = self.object_blockers.get(map_id) or []
        tiles: set[tuple[int, int]] = set()
        if objects is None:
            tiles = {
                (int(entry["x"]), int(entry["y"]))
                for entry in blockers
                if isinstance(entry.get("x"), int) and isinstance(entry.get("y"), int)
            }
        else:
            occupied = {(int(obj["x"]), int(obj["y"])) for obj in objects}
            for entry in blockers:
                ex, ey = entry.get("x"), entry.get("y")
                if (
                    isinstance(ex, int)
                    and isinstance(ey, int)
                    and (ex, ey) in occupied
                ):
                    tiles.add((ex, ey))
        edges: set[str] = set()
        for ox, oy in tiles:
            for direction, (dx, dy) in DELTA.items():
                edges.add(f"{ox - dx},{oy - dy},{direction}")
                edges.add(f"{ox},{oy},{direction}")
        for (hx, hy, direction), land in (hops or {}).items():
            if land in tiles:
                edges.add(f"{hx},{hy},{direction}")
        return edges

    def cap_failed_gotos(self) -> None:
        if len(self.failed_gotos) <= MAX_FAILED_GOTOS:
            return
        self.failed_gotos = self.failed_gotos[-MAX_FAILED_GOTOS:]

    def record_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        *,
        turn: int,
        same_pocket: Callable[[int, int, int, int], bool],
    ) -> None:
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
            and x >= 0
            and y >= 0
        ):
            return
        for index, entry in enumerate(self.failed_gotos):
            if (
                entry["map_id"] == map_id
                and entry["tx"] == tx
                and entry["ty"] == ty
                and same_pocket(x, y, entry["seed_x"], entry["seed_y"])
            ):
                entry["count"] += 1
                entry["last_turn"] = turn
                self.failed_gotos.append(self.failed_gotos.pop(index))
                self._mark_dirty()
                return
        self.failed_gotos.append(
            {
                "map_id": map_id,
                "seed_x": x,
                "seed_y": y,
                "tx": tx,
                "ty": ty,
                "count": 1,
                "last_turn": turn,
            }
        )
        self.cap_failed_gotos()
        self._mark_dirty()

    def forget_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        *,
        same_pocket: Callable[[int, int, int, int], bool],
    ) -> None:
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
        ):
            return
        kept = [
            entry
            for entry in self.failed_gotos
            if not (
                entry["map_id"] == map_id
                and entry["tx"] == tx
                and entry["ty"] == ty
                and same_pocket(x, y, entry["seed_x"], entry["seed_y"])
            )
        ]
        if len(kept) != len(self.failed_gotos):
            self.failed_gotos = kept
            self._mark_dirty()

    def area_failed_gotos(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        *,
        same_pocket: Callable[[int, int, int, int], bool],
        planner_succeeds: Callable[[int, int, int, int], bool],
    ) -> list[dict[str, int]]:
        if not (
            isinstance(map_id, int)
            and isinstance(x, int)
            and isinstance(y, int)
        ):
            return []
        kept: list[dict[str, int]] = []
        visible: list[dict[str, int]] = []
        changed = False
        for entry in self.failed_gotos:
            same_area = entry["map_id"] == map_id and same_pocket(
                x, y, entry["seed_x"], entry["seed_y"]
            )
            if same_area and planner_succeeds(x, y, entry["tx"], entry["ty"]):
                changed = True
                continue
            kept.append(entry)
            if same_area:
                visible.append(entry)
        if changed:
            self.failed_gotos = kept
            self._mark_dirty()
        return visible

    def failed_goto_tag(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        *,
        same_pocket: Callable[[int, int, int, int], bool],
        planner_succeeds: Callable[[int, int, int, int], bool],
    ) -> str:
        count = 0
        for entry in self.area_failed_gotos(
            map_id,
            x,
            y,
            same_pocket=same_pocket,
            planner_succeeds=planner_succeeds,
        ):
            if entry["tx"] == tx and entry["ty"] == ty:
                count += entry["count"]
        if count <= 0:
            return ""
        return f"; goto failed {count}x from this area"

    def format_failed_gotos(
        self,
        status: Mapping[str, Any],
        x: Any,
        y: Any,
        *,
        clock: int,
        same_pocket: Callable[[int, int, int, int], bool],
        planner_succeeds: Callable[[int, int, int, int], bool],
        exit_cap: int = 10,
    ) -> str:
        listed = {
            (exit_tile["x"], exit_tile["y"])
            for exit_tile in (status.get("exits") or [])[:exit_cap]
            if isinstance(exit_tile, dict)
            and isinstance(exit_tile.get("x"), int)
            and isinstance(exit_tile.get("y"), int)
        }
        others = [
            entry
            for entry in self.area_failed_gotos(
                status.get("map_id"),
                x,
                y,
                same_pocket=same_pocket,
                planner_succeeds=planner_succeeds,
            )
            if (entry["tx"], entry["ty"]) not in listed
        ]
        if not others:
            return ""
        others.sort(
            key=lambda entry: (
                -entry["count"],
                -entry["last_turn"],
                entry["ty"],
                entry["tx"],
            )
        )
        parts = [
            f"({entry['tx']},{entry['ty']}) failed {entry['count']}x "
            f"({failed_goto_age(entry['last_turn'], clock)})"
            for entry in others[:MAX_FAILED_GOTO_LINES]
        ]
        return "FAILED GOTOS: " + ", ".join(parts)

    def clear_pending_goto(self) -> None:
        if self.pending_goto is None:
            return
        self.pending_goto = None
        self._mark_dirty()

    def set_pending_goto(
        self,
        map_id: int,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: str,
    ) -> None:
        if not (isinstance(x, int) and isinstance(y, int)):
            return
        self.pending_goto = {
            "map_id": map_id,
            "tx": tx,
            "ty": ty,
            "x": x,
            "y": y,
            "result": result,
        }
        self._mark_dirty()

    def replace_pending_goto_if_new_target(
        self, map_id: Any, tx: int, ty: int
    ) -> None:
        pending = self.pending_goto
        if pending is None:
            return
        if pending["map_id"] == map_id and pending["tx"] == tx and pending["ty"] == ty:
            return
        self.clear_pending_goto()

    def update_pending_goto(
        self,
        map_id: Any,
        tx: int,
        ty: int,
        x: Any,
        y: Any,
        result: Mapping[str, Any],
    ) -> None:
        if not isinstance(map_id, int):
            return
        pending = self.pending_goto
        same_target = (
            pending is not None
            and pending["map_id"] == map_id
            and pending["tx"] == tx
            and pending["ty"] == ty
        )
        if result.get("arrived") or result.get("arrived_adjacent"):
            if same_target:
                self.clear_pending_goto()
            return
        if result.get("entered_new_map"):
            self.clear_pending_goto()
            return
        if result.get("no_path"):
            if same_target:
                self.set_pending_goto(map_id, tx, ty, x, y, "no_path")
            return
        interrupted = result.get("interrupted")
        if isinstance(interrupted, str) and interrupted:
            self.set_pending_goto(map_id, tx, ty, x, y, interrupted)

    def sync_pending_goto(
        self, map_id: Any, x: Any, y: Any
    ) -> dict[str, Any] | None:
        """Drop a pending goto that the live map or position has made obsolete."""
        pending = self.pending_goto
        if pending is None:
            return None
        if map_id != pending["map_id"]:
            self.clear_pending_goto()
            return None
        if (
            isinstance(x, int)
            and isinstance(y, int)
            and (x, y) == (pending["tx"], pending["ty"])
        ):
            self.clear_pending_goto()
            return None
        return pending

    def format_pending_goto(self, map_id: Any, x: Any, y: Any) -> str:
        pending = self.sync_pending_goto(map_id, x, y)
        if pending is None:
            return ""
        return (
            f"PREVIOUS NAVIGATION: target map {pending['map_id']} "
            f"({pending['tx']},{pending['ty']}) | result: {pending['result']} | "
            f"last position ({pending['x']},{pending['y']}) | reached: no"
        )
