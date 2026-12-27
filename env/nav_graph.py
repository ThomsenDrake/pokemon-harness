"""Multi-map reachability over ROM geography plus the live current map.

Nodes are (map, walkable component). Edges are warps and outdoor connections.
The current map uses live collision, learned walls, and object blockers.
Other maps use the cached static ROM graph. Ledges and one-way warps stay
directional.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from env.collision_gen1 import _DELTA
from env.geography_gen1 import flood
from env.pokered_names import MAP_NAMES

_MAX_CHAIN_HOPS = 8
_REVERSE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
_CONNECTION_OUT = {"north": "UP", "south": "DOWN", "west": "LEFT", "east": "RIGHT"}


def map_ports(cached: dict[str, Any]) -> list[dict[str, Any]]:
    ports: list[dict[str, Any]] = []
    for index, warp in enumerate(cached.get("warps") or []):
        if isinstance(warp, dict) and isinstance(warp.get("x"), int) and isinstance(warp.get("y"), int):
            ports.append({"kind": "warp", "index": index, "x": warp["x"], "y": warp["y"]})
    connections = cached.get("connections") or {}
    if isinstance(connections, dict):
        for direction, spec in connections.items():
            if not isinstance(spec, dict):
                continue
            for edge in spec.get("edges") or []:
                if not isinstance(edge, dict):
                    continue
                if not isinstance(edge.get("x"), int) or not isinstance(edge.get("y"), int):
                    continue
                ports.append(
                    {
                        "kind": "connection",
                        "dir": direction,
                        "x": edge["x"],
                        "y": edge["y"],
                        "land_x": edge.get("land_x", edge["x"]),
                        "land_y": edge.get("land_y", edge["y"]),
                        "dest": spec.get("dest"),
                    }
                )
    return ports


def query_reachability(
    geography: dict[str, Any],
    *,
    map_id: int,
    x: int,
    y: int,
    live_walls: set[str],
    live_hops: dict[tuple[int, int, str], tuple[int, int]],
    live_bounds: tuple[int, int],
    live_exits: list[dict[str, Any]],
    live_connections: dict[str, str],
    live_crossings: dict[str, list[tuple[int, int]]] | None = None,
    static_walls: set[str] | None = None,
    blocked_tiles: set[tuple[int, int]] | None = None,
    learned_walls: set[str] | None = None,
) -> dict[str, Any]:
    """Label current-map exits and connections from `(x, y)`."""
    maps = geography.get("maps") if isinstance(geography, dict) else None
    if not isinstance(maps, dict):
        return {"exits": {}, "connections": {}, "tiles": {}}

    live_map = _live_map_view(
        maps.get(str(map_id)),
        map_id,
        live_exits,
        live_connections,
        live_crossings,
        live_bounds,
        learned_walls,
    )
    warp_tiles = frozenset(
        (int(w["x"]), int(w["y"]))
        for w in live_map["warps"]
        if isinstance(w.get("x"), int) and isinstance(w.get("y"), int)
    )
    floods: dict[tuple[int, int, int], set[tuple[int, int]]] = {}

    def live_flood(start: tuple[int, int], walls: set[str]) -> set[tuple[int, int]]:
        key = (start[0], start[1], id(walls))
        cached = floods.get(key)
        if cached is None:
            cached = flood(start, walls, live_hops, live_bounds, warp_tiles)
            floods[key] = cached
        return cached

    start_reach = live_flood((x, y), live_walls)
    static_reach = live_flood((x, y), static_walls) if static_walls is not None else None

    found = _search(
        maps, live_map, map_id, start_reach, live_walls, live_flood
    )
    static_found = None
    if static_reach is not None and static_walls is not None:
        static_found = _search(
            maps, live_map, map_id, static_reach, static_walls, live_flood
        )

    exits: dict[tuple[int, int], dict[str, Any]] = {}
    for exit_tile in live_exits:
        ex, ey = exit_tile.get("x"), exit_tile.get("y")
        if not isinstance(ex, int) or not isinstance(ey, int):
            continue
        exits[(ex, ey)] = _label_tile(
            (ex, ey),
            (x, y),
            start_reach,
            found,
            static_reach,
            static_found,
            live_walls,
            live_hops,
            live_bounds,
            warp_tiles,
            blocked_tiles or set(),
            static_walls,
            maps,
            live_map,
            map_id,
            live_flood,
        )

    connections: dict[str, dict[str, Any]] = {}
    for direction in live_connections:
        edges = [
            (port["x"], port["y"])
            for port in live_map["ports"]
            if port.get("kind") == "connection" and port.get("dir") == direction
        ]
        connections[direction] = _label_edges(
            edges,
            (x, y),
            start_reach,
            found,
            static_reach,
            static_found,
            live_walls,
            live_hops,
            live_bounds,
            warp_tiles,
            blocked_tiles or set(),
            static_walls,
            maps,
            live_map,
            map_id,
            live_flood,
        )

    return {
        "exits": exits,
        "connections": connections,
        "start_reach": start_reach,
        "found": found,
        "live_map": live_map,
        "warp_tiles": warp_tiles,
        "live_walls": live_walls,
        "live_hops": live_hops,
        "live_bounds": live_bounds,
    }


_CONNECTION_ORDER = ("north", "south", "west", "east")


def describe_outside_warp(
    geography: dict[str, Any],
    *,
    map_id: int,
    x: int,
    y: int,
    entry: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Name a LAST_MAP landing from ROM geography. Do not guess when it is unclear.

    Entry is used only to compare outdoor reach after the landing is unique.
    A warp with landings on more than one map stays ambiguous: the entry route
    is not always the map LAST_MAP returns to.
    """
    maps = geography.get("maps") if isinstance(geography, dict) else None
    if not isinstance(maps, dict):
        return {"kind": "unknown"}
    cached = maps.get(str(map_id))
    if not isinstance(cached, dict):
        return {"kind": "unknown"}
    warp = next(
        (
            item
            for item in (cached.get("warps") or [])
            if isinstance(item, dict) and item.get("x") == x and item.get("y") == y
        ),
        None,
    )
    if warp is None:
        return {"kind": "unknown"}
    landings = [
        landing
        for landing in (warp.get("landings") or [])
        if isinstance(landing, dict)
        and isinstance(landing.get("map_id"), int)
        and isinstance(landing.get("x"), int)
        and isinstance(landing.get("y"), int)
    ]
    unique: list[dict[str, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for landing in landings:
        key = (landing["map_id"], landing["x"], landing["y"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(landing)
    if not unique:
        return {"kind": "unknown"}
    if len(unique) > 1:
        return {"kind": "ambiguous"}
    landing = unique[0]
    dest_map = landing["map_id"]
    result: dict[str, Any] = {
        "kind": "resolved",
        "map_id": dest_map,
        "name": _map_name(maps, dest_map),
        "x": landing["x"],
        "y": landing["y"],
        "from_there": "",
    }
    dest = maps.get(str(dest_map))
    if not isinstance(dest, dict):
        return result
    landing_reach = _port_reach(dest, landing["x"], landing["y"])
    if landing_reach is None:
        return result
    baseline = _outside_baseline_reach(maps, cached, dest_map, landing, entry)
    if baseline is None:
        return result
    if _same_component(dest, landing["x"], landing["y"], baseline):
        return result
    extra = _connection_labels(maps, dest, landing_reach, exclude=_connection_dirs(dest, baseline))
    if extra:
        result["from_there"] = ", ".join(extra)
    return result


def format_outside_warp(described: dict[str, Any]) -> str:
    kind = described.get("kind")
    if kind == "resolved":
        return f"{described['name']} ({described['x']},{described['y']})"
    if kind == "ambiguous":
        return "outside (ambiguous)"
    if kind == "unknown":
        return "outside (unknown)"
    return "outside"


def format_label(decision: dict[str, Any], *, connection: bool = False) -> str:
    kind = decision.get("kind")
    if kind == "direct":
        return " (reachable)" if connection else " reachable"
    if kind == "via":
        chain = decision.get("chain") or ""
        text = f"reachable via {chain}" if chain else "reachable"
        return f" ({text})" if connection else f" {text}"
    reason = decision.get("reason")
    text = f"not reachable from here ({reason})" if reason else "not reachable from here"
    return f" ({text})" if connection else f" {text}"


def door_for_tile(result: dict[str, Any], tx: int, ty: int) -> dict[str, Any] | None:
    """If `(tx, ty)` is on this map but only via a warp, return that first door."""
    start_reach = result.get("start_reach") or set()
    if (tx, ty) in start_reach:
        return None
    found = result.get("found") or {}
    tiles = found.get("tiles") or found.get("arrivals") or {}
    best = tiles.get((tx, ty))
    if not isinstance(best, dict) or best.get("kind") != "via":
        return None
    door = best.get("door")
    if not isinstance(door, tuple):
        return None
    return {
        "door": {"x": door[0], "y": door[1]},
        "chain": best.get("chain") or "",
        "kind": best.get("kind"),
    }


def _live_map_view(
    cached: Any,
    map_id: int,
    live_exits: list[dict[str, Any]],
    live_connections: dict[str, str],
    live_crossings: dict[str, list[tuple[int, int]]] | None,
    bounds: tuple[int, int],
    learned_walls: set[str] | None = None,
) -> dict[str, Any]:
    cached_map = cached if isinstance(cached, dict) else {}
    warps = [dict(w) for w in (cached_map.get("warps") or []) if isinstance(w, dict)]
    if not warps:
        for exit_tile in live_exits:
            if isinstance(exit_tile.get("x"), int) and isinstance(exit_tile.get("y"), int):
                warps.append({"x": exit_tile["x"], "y": exit_tile["y"], "landings": []})
    connections: dict[str, Any] = {}
    cached_conns = cached_map.get("connections") if isinstance(cached_map.get("connections"), dict) else {}
    width, height = bounds
    for direction, name in live_connections.items():
        spec = cached_conns.get(direction) if isinstance(cached_conns.get(direction), dict) else {}
        edges = [dict(edge) for edge in (spec.get("edges") or []) if isinstance(edge, dict)]
        if live_crossings is not None and direction in live_crossings:
            allowed = set(live_crossings[direction])
            edges = [edge for edge in edges if (edge.get("x"), edge.get("y")) in allowed]
        outward = _CONNECTION_OUT.get(direction)
        if learned_walls and outward:
            edges = [
                edge
                for edge in edges
                if f"{edge.get('x')},{edge.get('y')},{outward}" not in learned_walls
            ]
        dest = spec.get("dest")
        connections[direction] = {"name": name, "dest": dest, "edges": edges}
    view = {
        "id": map_id,
        "name": cached_map.get("name") or MAP_NAMES.get(map_id, f"map {map_id}"),
        "warps": warps,
        "connections": connections,
        "links": cached_map.get("links") or {},
    }
    view["ports"] = map_ports(view)
    return view


def _search(
    maps: dict[str, Any],
    live_map: dict[str, Any],
    start_map: int,
    start_reach: set[tuple[int, int]],
    live_walls: set[str],
    live_flood,
) -> dict[str, Any]:
    arrivals: dict[tuple[int, int], dict[str, Any]] = {}
    tiles: dict[tuple[int, int], dict[str, Any]] = {}
    visited_seeds: set[tuple[int, int, int]] = set()
    queue: deque[dict[str, Any]] = deque()

    def remember(
        store: dict[tuple[int, int], dict[str, Any]],
        tile: tuple[int, int],
        chain_hops: list[str],
        door: tuple[int, int] | None,
    ) -> None:
        previous = store.get(tile)
        shorter = previous is None or (
            chain_hops
            and previous.get("kind") == "via"
            and len(chain_hops) < len(previous.get("chain_hops") or [])
        )
        if previous is None or (not chain_hops) or shorter:
            store[tile] = {
                "kind": "direct" if not chain_hops else "via",
                "chain_hops": list(chain_hops),
                "chain": " -> ".join(chain_hops),
                "door": door,
            }

    def enqueue_current(
        reach: set[tuple[int, int]],
        chain_hops: list[str],
        door: tuple[int, int] | None,
    ) -> None:
        for tile in reach:
            remember(tiles, tile, chain_hops, door)
        for port in live_map["ports"]:
            tile = (port["x"], port["y"])
            if tile not in reach:
                continue
            remember(arrivals, tile, chain_hops, door)
            seed = (start_map, tile[0], tile[1])
            if seed in visited_seeds:
                continue
            visited_seeds.add(seed)
            queue.append(
                {
                    "map_id": start_map,
                    "port": port,
                    "chain_hops": list(chain_hops),
                    "door": door,
                }
            )

    enqueue_current(start_reach, [], None)

    while queue:
        node = queue.popleft()
        if len(node["chain_hops"]) >= _MAX_CHAIN_HOPS * 2:
            continue
        port = node["port"]
        chain_hops = node["chain_hops"]
        door = node["door"]
        map_id = node["map_id"]
        cached = live_map if map_id == start_map else maps.get(str(map_id))
        if not isinstance(cached, dict):
            continue
        warps = cached.get("warps") or []
        if port.get("kind") == "warp":
            index = port.get("index")
            warp = warps[index] if isinstance(index, int) and 0 <= index < len(warps) else None
            landings = (warp or {}).get("landings") or []
            take = (port["x"], port["y"])
            next_door = door if door is not None else (take if map_id == start_map else door)
            for landing in landings:
                dest_map = landing.get("map_id")
                lx, ly = landing.get("x"), landing.get("y")
                if not isinstance(dest_map, int) or not isinstance(lx, int) or not isinstance(ly, int):
                    continue
                dest_name = _map_name(maps, dest_map)
                next_hops = chain_hops + [f"({take[0]},{take[1]})", dest_name]
                if dest_map == start_map:
                    if chain_hops:
                        next_hops = chain_hops + [
                            f"walk to ({take[0]},{take[1]}) and exit at {dest_name} ({lx},{ly})"
                        ]
                    else:
                        next_hops = [f"({take[0]},{take[1]})", dest_name, f"exit ({lx},{ly})"]
                    land_reach = live_flood((lx, ly), live_walls)
                    enqueue_current(land_reach, next_hops, next_door)
                else:
                    _enqueue_static(
                        maps, dest_map, (lx, ly), next_hops, next_door, visited_seeds, queue
                    )
        elif port.get("kind") == "connection":
            dest_map = port.get("dest")
            lx, ly = port.get("land_x"), port.get("land_y")
            if not isinstance(dest_map, int) or not isinstance(lx, int) or not isinstance(ly, int):
                continue
            dest_name = _map_name(maps, dest_map)
            next_hops = chain_hops + [f"{port.get('dir')} edge", dest_name]
            if dest_map == start_map:
                land_reach = live_flood((lx, ly), live_walls)
                enqueue_current(land_reach, next_hops, door)
            else:
                _enqueue_static(
                    maps, dest_map, (lx, ly), next_hops, door, visited_seeds, queue
                )

    # Direct labels win over a longer via-route back to the same tile.
    direct = {"kind": "direct", "chain_hops": [], "chain": "", "door": None}
    for tile in list(arrivals):
        if tile in start_reach:
            arrivals[tile] = dict(direct)
    for tile in list(tiles):
        if tile in start_reach:
            tiles[tile] = dict(direct)
    return {"arrivals": arrivals, "tiles": tiles}


def _enqueue_static(
    maps: dict[str, Any],
    map_id: int,
    landing: tuple[int, int],
    chain_hops: list[str],
    door: tuple[int, int] | None,
    visited_seeds: set[tuple[int, int, int]],
    queue: deque[dict[str, Any]],
) -> None:
    cached = maps.get(str(map_id))
    if not isinstance(cached, dict):
        return
    ports = map_ports(cached)
    links = cached.get("links") or {}
    start_index = next(
        (i for i, port in enumerate(ports) if (port.get("x"), port.get("y")) == landing),
        None,
    )
    if start_index is None:
        return
    reachable_indices = []
    for raw in links.get(str(start_index)) or []:
        try:
            reachable_indices.append(int(raw))
        except (TypeError, ValueError):
            continue
    if start_index not in reachable_indices:
        reachable_indices.append(start_index)
    seed = (map_id, landing[0], landing[1])
    if seed in visited_seeds:
        return
    visited_seeds.add(seed)
    for index in reachable_indices:
        if not (0 <= index < len(ports)):
            continue
        port = ports[index]
        tile = (port["x"], port["y"])
        port_seed = (map_id, tile[0], tile[1])
        if port_seed in visited_seeds and tile != landing:
            continue
        visited_seeds.add(port_seed)
        queue.append(
            {
                "map_id": map_id,
                "port": port,
                "chain_hops": list(chain_hops),
                "door": door,
            }
        )


def _map_name(maps: dict[str, Any], map_id: int) -> str:
    cached = maps.get(str(map_id))
    if isinstance(cached, dict) and cached.get("name"):
        return str(cached["name"])
    return MAP_NAMES.get(map_id, f"map {map_id}")


def _port_reach(cached: dict[str, Any], x: int, y: int) -> set[int] | None:
    ports = map_ports(cached)
    index = next(
        (i for i, port in enumerate(ports) if port.get("x") == x and port.get("y") == y),
        None,
    )
    if index is None:
        return None
    reach = {index}
    for raw in (cached.get("links") or {}).get(str(index)) or []:
        try:
            reach.add(int(raw))
        except (TypeError, ValueError):
            continue
    return reach


def _same_component(
    cached: dict[str, Any],
    land_x: int,
    land_y: int,
    baseline: set[int],
) -> bool:
    ports = map_ports(cached)
    land_index = next(
        (
            i
            for i, port in enumerate(ports)
            if port.get("x") == land_x and port.get("y") == land_y
        ),
        None,
    )
    if land_index is None:
        return False
    return land_index in baseline


def _outside_baseline_reach(
    maps: dict[str, Any],
    interior: dict[str, Any],
    dest_map: int,
    landing: dict[str, int],
    entry: tuple[int, int, int] | None,
) -> set[int] | None:
    dest = maps.get(str(dest_map))
    if not isinstance(dest, dict):
        return None
    if entry is not None and entry[0] == dest_map:
        entry_reach = _port_reach(dest, entry[1], entry[2])
        if entry_reach is not None:
            return entry_reach
    others: list[set[int]] = []
    for warp in interior.get("warps") or []:
        if not isinstance(warp, dict):
            continue
        for other in warp.get("landings") or []:
            if not isinstance(other, dict):
                continue
            if other.get("map_id") != dest_map:
                continue
            ox, oy = other.get("x"), other.get("y")
            if not isinstance(ox, int) or not isinstance(oy, int):
                continue
            if (ox, oy) == (landing["x"], landing["y"]):
                continue
            reach = _port_reach(dest, ox, oy)
            if reach is not None:
                others.append(reach)
    if not others:
        return None
    baseline: set[int] = set()
    for reach in others:
        baseline |= reach
    return baseline


def _connection_dirs(cached: dict[str, Any], reachable: set[int]) -> set[str]:
    found: set[str] = set()
    for index, port in enumerate(map_ports(cached)):
        if index not in reachable or port.get("kind") != "connection":
            continue
        direction = port.get("dir")
        if isinstance(direction, str):
            found.add(direction)
    return found


def _connection_labels(
    maps: dict[str, Any],
    cached: dict[str, Any],
    reachable: set[int],
    *,
    exclude: set[str],
) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    ports = map_ports(cached)
    for direction in _CONNECTION_ORDER:
        if direction in exclude or direction in seen:
            continue
        for index, port in enumerate(ports):
            if index not in reachable or port.get("kind") != "connection":
                continue
            if port.get("dir") != direction:
                continue
            dest = port.get("dest")
            name = _map_name(maps, dest) if isinstance(dest, int) else direction
            labels.append(f"{direction} -> {name}")
            seen.add(direction)
            break
    return labels


def _label_tile(
    tile: tuple[int, int],
    start: tuple[int, int],
    start_reach: set[tuple[int, int]],
    found: dict[str, Any],
    static_reach: set[tuple[int, int]] | None,
    static_found: dict[str, Any] | None,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
    blocked_tiles: set[tuple[int, int]],
    static_walls: set[str] | None,
    maps: dict[str, Any],
    live_map: dict[str, Any],
    map_id: int,
    live_flood,
) -> dict[str, Any]:
    if tile in start_reach:
        return {"kind": "direct"}
    arrival = _via_tile(tile, found)
    if arrival is not None:
        return arrival
    reason = _reason(
        tile,
        start,
        start_reach,
        static_reach,
        static_found,
        walls,
        hops,
        bounds,
        warps,
        blocked_tiles,
        static_walls,
        maps,
        live_map,
        map_id,
        live_flood,
    )
    return {"kind": "none", "reason": reason}


def _label_edges(
    edges: list[tuple[int, int]],
    start: tuple[int, int],
    start_reach: set[tuple[int, int]],
    found: dict[str, Any],
    static_reach: set[tuple[int, int]] | None,
    static_found: dict[str, Any] | None,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
    blocked_tiles: set[tuple[int, int]],
    static_walls: set[str] | None,
    maps: dict[str, Any],
    live_map: dict[str, Any],
    map_id: int,
    live_flood,
) -> dict[str, Any]:
    if any(tile in start_reach for tile in edges):
        return {"kind": "direct"}
    best = None
    for tile in edges:
        arrival = _via_tile(tile, found)
        if arrival is not None:
            if best is None or len(arrival.get("chain_hops") or []) < len(best.get("chain_hops") or []):
                best = arrival
    if best is not None:
        return best
    reason = None
    for tile in edges:
        reason = _reason(
            tile,
            start,
            start_reach,
            static_reach,
            static_found,
            walls,
            hops,
            bounds,
            warps,
            blocked_tiles,
            static_walls,
            maps,
            live_map,
            map_id,
            live_flood,
        )
        if reason:
            break
    return {"kind": "none", "reason": reason}


def _via_tile(tile: tuple[int, int], found: dict[str, Any]) -> dict[str, Any] | None:
    arrival = (found.get("tiles") or found.get("arrivals") or {}).get(tile)
    if arrival and arrival.get("kind") == "via":
        return arrival
    return None


def _reason(
    tile: tuple[int, int],
    start: tuple[int, int],
    start_reach: set[tuple[int, int]],
    static_reach: set[tuple[int, int]] | None,
    static_found: dict[str, Any] | None,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
    blocked_tiles: set[tuple[int, int]],
    static_walls: set[str] | None,
    maps: dict[str, Any],
    live_map: dict[str, Any],
    map_id: int,
    live_flood,
) -> str | None:
    static_ok = bool(static_reach is not None and tile in static_reach)
    if static_found is not None:
        arrival = (static_found.get("tiles") or static_found.get("arrivals") or {}).get(tile)
        if arrival and arrival.get("kind") in {"direct", "via"}:
            static_ok = True
        elif tile in ((static_found.get("arrivals") or {})):
            arrival = static_found["arrivals"].get(tile)
            if arrival and arrival.get("kind") in {"direct", "via"}:
                static_ok = True
    if static_ok:
        if blocked_tiles:
            blocker = _isolating_blocker(
                tile,
                start,
                blocked_tiles,
                static_walls,
                maps,
                live_map,
                map_id,
                hops,
                bounds,
                warps,
            )
            if blocker is not None:
                return f"blocked by person at ({blocker[0]},{blocker[1]})"
        return "blocked"
    if hops:
        climb = dict(hops)
        climb.update(_reverse_hops(hops, bounds))
        reverse = flood(tile, walls, climb, bounds, warps)
        if start in reverse and tile not in start_reach:
            return "ledge is one-way"
    return None


def _occupy(walls: set[str], tiles: set[tuple[int, int]]) -> set[str]:
    occupied = set(walls)
    for ox, oy in tiles:
        for direction, (dx, dy) in _DELTA.items():
            occupied.add(f"{ox - dx},{oy - dy},{direction}")
            occupied.add(f"{ox},{oy},{direction}")
    return occupied


def _tile_open(
    tile: tuple[int, int],
    start: tuple[int, int],
    walls: set[str],
    maps: dict[str, Any],
    live_map: dict[str, Any],
    map_id: int,
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
) -> bool:
    floods: dict[tuple[int, int], set[tuple[int, int]]] = {}

    def local_flood(origin: tuple[int, int], _walls: set[str]) -> set[tuple[int, int]]:
        cached = floods.get(origin)
        if cached is None:
            cached = flood(origin, walls, hops, bounds, warps)
            floods[origin] = cached
        return cached

    reach = local_flood(start, walls)
    if tile in reach:
        return True
    found = _search(maps, live_map, map_id, reach, walls, local_flood)
    arrival = (found.get("tiles") or {}).get(tile) or (found.get("arrivals") or {}).get(tile)
    return bool(arrival and arrival.get("kind") in {"direct", "via"})


def _isolating_blocker(
    tile: tuple[int, int],
    start: tuple[int, int],
    blocked_tiles: set[tuple[int, int]],
    static_walls: set[str] | None,
    maps: dict[str, Any],
    live_map: dict[str, Any],
    map_id: int,
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
    warps: frozenset[tuple[int, int]],
) -> tuple[int, int] | None:
    if static_walls is None:
        return None
    causal: list[tuple[int, int]] = []
    for blocker in sorted(blocked_tiles):
        walls = _occupy(static_walls, blocked_tiles - {blocker})
        if _tile_open(tile, start, walls, maps, live_map, map_id, hops, bounds, warps):
            causal.append(blocker)
    if len(causal) == 1:
        return causal[0]
    return None


def _reverse_hops(
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int],
) -> dict[tuple[int, int, str], tuple[int, int]]:
    """Allow climbing back up a ledge so one-way hops can be named as the reason."""
    width, height = bounds
    reversed_hops: dict[tuple[int, int, str], tuple[int, int]] = {}
    for (x, y, direction), (lx, ly) in hops.items():
        back = _REVERSE.get(direction)
        if back is None:
            continue
        if 0 <= lx < width and 0 <= ly < height:
            reversed_hops[(lx, ly, back)] = (x, y)
    return reversed_hops
