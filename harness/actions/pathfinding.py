"""Pure pathfinding, ROM collision conversion, sprite blockers, and spatial geometry."""
from __future__ import annotations

from collections import deque
import heapq
from typing import Any, Callable, Mapping

from harness.memory.world import (
    DELTA,
    destination_from_hops,
    step_destination,
)

CONNECTION_OUT: dict[str, str] = {
    "north": "UP",
    "south": "DOWN",
    "west": "LEFT",
    "east": "RIGHT",
}
OPPOSITE_DIRECTION: dict[str, str] = {
    "DOWN": "UP",
    "UP": "DOWN",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}
FACING_DIRECTIONS: dict[int, str] = {
    0x00: "DOWN",
    0x04: "UP",
    0x08: "LEFT",
    0x0C: "RIGHT",
}
MAX_UNEXPLORED_EDGES = 8
VISIBLE_CUT_TREE_RADIUS = 4
MAX_VISIBLE_CUT_TREES = 6

CollisionConstraints = tuple[
    set[str],
    dict[tuple[int, int, str], tuple[int, int]],
    tuple[int, int] | None,
]


def search_box(
    start: tuple[int, int],
    targets: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    bounds: tuple[int, int] | None,
    pad: int,
) -> tuple[int, int, int, int]:
    """Inclusive `(lo_x, hi_x, lo_y, hi_y)` used by A* and reachability BFS."""
    if bounds is not None:
        return 0, bounds[0] - 1, 0, bounds[1] - 1
    xs = [start[0], *(t[0] for t in targets)]
    ys = [start[1], *(t[1] for t in targets)]
    return min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad


def walk_steps(
    x: int,
    y: int,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    box: tuple[int, int, int, int],
) -> list[tuple[str, int, int]]:
    """Legal steps from `(x, y)` under the same walls, hops, and bounds goto uses."""
    lo_x, hi_x, lo_y, hi_y = box
    steps: list[tuple[str, int, int]] = []
    for direction, (dx, dy) in DELTA.items():
        if f"{x},{y},{direction}" in walls:
            continue
        hop_land = hops.get((x, y, direction))
        if hop_land is not None:
            nx, ny = hop_land
        else:
            nx, ny = x + dx, y + dy
        if not (lo_x <= nx <= hi_x and lo_y <= ny <= hi_y) or nx < 0 or ny < 0:
            continue
        steps.append((direction, nx, ny))
    return steps


def reachable_tiles(
    start: tuple[int, int],
    walls: set[str],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    extra_points: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    max_nodes: int | None = None,
    complete_out: list[bool] | None = None,
) -> set[tuple[int, int]]:
    """Tiles reachable from `start` in one BFS over goto's walk grid."""
    hop_map = hops or {}
    box = search_box(start, extra_points, bounds, pad)
    seen: set[tuple[int, int]] = {start}
    queue: deque[tuple[int, int]] = deque([start])
    truncated = False
    while queue:
        x, y = queue.popleft()
        if (x, y) != start and (x, y) in avoid:
            continue
        for _direction, nx, ny in walk_steps(x, y, walls, hop_map, box):
            if (nx, ny) in seen:
                continue
            if max_nodes is not None and len(seen) >= max_nodes:
                truncated = True
                break
            seen.add((nx, ny))
            queue.append((nx, ny))
        if truncated:
            break
    if complete_out is not None:
        complete_out.append(bounds is not None and not truncated)
    return seen


def reachable_tiles_with_status(
    start: tuple[int, int],
    walls: set[str],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    extra_points: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    max_nodes: int | None = None,
) -> tuple[set[tuple[int, int]], bool]:
    """Tiles reachable from `start` plus whether the BFS completed without truncation."""
    complete_flag: list[bool] = []
    found = reachable_tiles(
        start,
        walls,
        avoid=avoid,
        pad=pad,
        hops=hops,
        bounds=bounds,
        extra_points=extra_points,
        max_nodes=max_nodes,
        complete_out=complete_flag,
    )
    return found, bool(complete_flag and complete_flag[0])


def cut_tree_first_blockers(
    start: tuple[int, int],
    walls: set[str],
    trees: set[tuple[int, int]],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    max_nodes: int | None = None,
) -> dict[tuple[int, int], tuple[tuple[int, int, int, int], tuple[int, int] | None]]:
    """Reachable tiles with cut trees passable, minimizing (trees_crossed, steps)."""
    hop_map = hops or {}
    box = search_box(start, (), bounds, pad)
    start_cost = (0, 0, -1, -1)
    best_cost: dict[tuple[int, int], tuple[int, int, int, int]] = {start: start_cost}
    first_tree_of: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    heap: list[tuple[tuple[int, int, int, int], tuple[int, int]]] = [
        (start_cost, start)
    ]
    settled: set[tuple[int, int]] = set()
    while heap:
        cost, (cx, cy) = heapq.heappop(heap)
        if (cx, cy) in settled:
            continue
        if max_nodes is not None and len(settled) >= max_nodes:
            break
        settled.add((cx, cy))
        if (cx, cy) != start and (cx, cy) in avoid:
            continue
        cur_trees, cur_steps, cur_fy, cur_fx = cost
        cur_first = first_tree_of[(cx, cy)]
        for direction, nx, ny in walk_steps(cx, cy, walls, hop_map, box):
            nxt = (nx, ny)
            if nxt in settled:
                continue
            if nxt in trees:
                if (cx, cy, direction) in hop_map or abs(nx - cx) + abs(ny - cy) != 1:
                    continue
                next_trees = cur_trees + 1
                if cur_first is None:
                    next_first: tuple[int, int] | None = nxt
                    next_fy, next_fx = ny, nx
                else:
                    next_first = cur_first
                    next_fy, next_fx = cur_fy, cur_fx
            else:
                next_trees = cur_trees
                next_first = cur_first
                next_fy, next_fx = cur_fy, cur_fx
            next_cost = (next_trees, cur_steps + 1, next_fy, next_fx)
            prev_cost = best_cost.get(nxt)
            if prev_cost is None or next_cost < prev_cost:
                best_cost[nxt] = next_cost
                first_tree_of[nxt] = next_first
                heapq.heappush(heap, (next_cost, nxt))
    return {tile: (best_cost[tile], first_tree_of[tile]) for tile in settled}


def unexplored_edges(
    reachable: set[tuple[int, int]],
    visited: set[tuple[int, int]],
    start: tuple[int, int],
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
    pad: int = 8,
    cap: int = MAX_UNEXPLORED_EDGES,
    avoid: frozenset[tuple[int, int]] = frozenset(),
) -> list[tuple[int, int]]:
    """Reachable unvisited tiles one walk-step from a visited reachable tile."""
    hop_map = hops or {}
    box = search_box(start, (), bounds, pad)
    found: set[tuple[int, int]] = set()
    for vx, vy in visited:
        if (vx, vy) not in reachable:
            continue
        if (vx, vy) != start and (vx, vy) in avoid:
            continue
        for _direction, nx, ny in walk_steps(vx, vy, walls, hop_map, box):
            if (nx, ny) in reachable and (nx, ny) not in visited:
                found.add((nx, ny))
    ordered = sorted(
        found,
        key=lambda tile: (
            abs(tile[0] - start[0]) + abs(tile[1] - start[1]),
            tile[1],
            tile[0],
        ),
    )
    if cap < 0:
        return ordered
    return ordered[:cap]


def astar(
    start: tuple[int, int],
    target: tuple[int, int],
    walls: set[str],
    avoid: frozenset[tuple[int, int]] = frozenset(),
    pad: int = 8,
    hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    bounds: tuple[int, int] | None = None,
) -> list[str] | None:
    """Shortest path of directions from start to target, routing around known walls."""
    tx, ty = target
    hop_map = hops or {}
    box = search_box(start, (target,), bounds, pad)

    max_hop_span = (
        max(
            (
                abs(lx - hx) + abs(ly - hy)
                for (hx, hy, _), (lx, ly) in hop_map.items()
            ),
            default=2,
        )
        if hop_map
        else 1
    )
    if hop_map and max_hop_span < 2:
        max_hop_span = 2

    def h(x: int, y: int) -> int:
        dist = abs(x - tx) + abs(y - ty)
        if hop_map:
            return (dist + max_hop_span - 1) // max_hop_span
        return dist

    open_heap: list[tuple[int, int, tuple[int, int]]] = [
        (h(start[0], start[1]), 0, start)
    ]
    came: dict[tuple[int, int], tuple[tuple[int, int], str]] = {}
    g: dict[tuple[int, int], int] = {start: 0}
    while open_heap:
        _, cost, (x, y) = heapq.heappop(open_heap)
        if (x, y) == (tx, ty):
            path: list[str] = []
            cur = (x, y)
            while cur in came:
                cur, d = came[cur]
                path.append(d)
            return list(reversed(path))
        if cost > g.get((x, y), 1 << 30):
            continue
        for direction, nx, ny in walk_steps(x, y, walls, hop_map, box):
            if (nx, ny) in avoid and (nx, ny) != (tx, ty):
                continue
            ng = cost + 1
            if ng < g.get((nx, ny), 1 << 30):
                g[(nx, ny)] = ng
                came[(nx, ny)] = ((x, y), direction)
                heapq.heappush(open_heap, (ng + h(nx, ny), ng, (nx, ny)))
    return None


def collision_constraints(
    status: Mapping[str, Any], *, ignore_cut_trees: bool = False
) -> CollisionConstraints:
    """Turn live collision tiles, ledge hops, and tile-pair edges into A* walls."""
    collision = status.get("collision")
    if not isinstance(collision, dict):
        return set(), {}, None
    width, height = collision.get("width"), collision.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        return set(), {}, None
    impassable = {
        (int(tile[0]), int(tile[1]))
        for tile in (collision.get("impassable") or [])
        if isinstance(tile, (list, tuple)) and len(tile) >= 2
    }
    if ignore_cut_trees:
        impassable -= cut_tree_tiles(status)
    occupied = occupied_object_tiles(status) or set()
    hops: dict[tuple[int, int, str], tuple[int, int]] = {}
    spinner_blocked: set[str] = set()
    for hop in collision.get("hops") or []:
        if not isinstance(hop, dict):
            continue
        direction = hop.get("dir")
        hx, hy = hop.get("x"), hop.get("y")
        land_x, land_y = hop.get("land_x"), hop.get("land_y")
        if (
            direction not in DELTA
            or not isinstance(hx, int)
            or not isinstance(hy, int)
            or not isinstance(land_x, int)
            or not isinstance(land_y, int)
        ):
            continue
        if hop.get("kind") == "spinner":
            dx, dy = DELTA[direction]
            trigger = (hx + dx, hy + dy)
            if (
                trigger in occupied
                or (land_x, land_y) in occupied
                or trigger in impassable
                or (land_x, land_y) in impassable
            ):
                spinner_blocked.add(f"{hx},{hy},{direction}")
                continue
        hops[(hx, hy, direction)] = (land_x, land_y)
    walls: set[str] = set(spinner_blocked)
    for y in range(height):
        for x in range(width):
            if (x, y) in impassable:
                continue
            for direction, (dx, dy) in DELTA.items():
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
            direction not in DELTA
            or not isinstance(ex, int)
            or not isinstance(ey, int)
            or (ex, ey, direction) in hops
        ):
            continue
        walls.add(f"{ex},{ey},{direction}")
    return walls, hops, (width, height)


def spinner_hop_at(
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    direction: str,
) -> tuple[int, int] | None:
    """Return landing `(land_x, land_y)` when `(x, y, direction)` triggers an unobstructed spinner hop."""
    if not (isinstance(x, int) and isinstance(y, int)) or direction not in DELTA:
        return None
    collision = status.get("collision")
    if not isinstance(collision, Mapping):
        return None
    occupied = occupied_object_tiles(status) or set()
    impassable = {
        (int(tile[0]), int(tile[1]))
        for tile in (collision.get("impassable") or [])
        if isinstance(tile, (list, tuple)) and len(tile) >= 2
    }
    dx, dy = DELTA[direction]
    trigger = (x + dx, y + dy)
    if trigger in occupied or trigger in impassable:
        return None
    for hop in collision.get("hops") or []:
        if not isinstance(hop, Mapping) or hop.get("kind") != "spinner":
            continue
        if hop.get("x") != x or hop.get("y") != y or hop.get("dir") != direction:
            continue
        land_x, land_y = hop.get("land_x"), hop.get("land_y")
        if not (isinstance(land_x, int) and isinstance(land_y, int)):
            continue
        if (land_x, land_y) in occupied or (land_x, land_y) in impassable:
            return None
        return (land_x, land_y)
    return None


def move_destination(
    status: Mapping[str, Any],
    x: int,
    y: int,
    direction: str,
    *,
    collision_fn: Callable[[Mapping[str, Any]], CollisionConstraints] = collision_constraints,
) -> tuple[int, int] | None:
    """Tile a directional step would enter, including a ledge-hop landing."""
    _walls, hops, _bounds = collision_fn(status)
    return destination_from_hops(hops, x, y, direction)


def live_objects(status: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    raw = status.get("objects")
    if not isinstance(raw, list):
        return None
    objects: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ox, oy = item.get("x"), item.get("y")
        if isinstance(ox, int) and isinstance(oy, int):
            objects.append(item)
    return objects


def occupied_object_tiles(status: Mapping[str, Any]) -> set[tuple[int, int]] | None:
    objects = live_objects(status)
    if objects is None:
        return None
    return {(int(obj["x"]), int(obj["y"])) for obj in objects}


def object_on_tile(
    status: Mapping[str, Any], tile: tuple[int, int] | None
) -> dict[str, Any] | None:
    if tile is None:
        return None
    objects = live_objects(status)
    if not objects:
        return None
    for obj in objects:
        if (int(obj["x"]), int(obj["y"])) == tile:
            return obj
    return None


def blocked_by_object(
    status: Mapping[str, Any], ax: Any, ay: Any, tx: int, ty: int
) -> dict[str, int] | None:
    objects = live_objects(status)
    if not objects or not isinstance(ax, int) or not isinstance(ay, int):
        return None
    candidates: list[tuple[int, int, int]] = []
    for obj in objects:
        ox, oy = int(obj["x"]), int(obj["y"])
        dist = abs(ox - ax) + abs(oy - ay)
        if (ox, oy) in {(ax, ay), (tx, ty)} or dist <= 1:
            candidates.append((dist, oy, ox))
    if not candidates:
        return None
    _, oy, ox = min(candidates)
    return {"x": ox, "y": oy}


def sprite_occupied_edges(occupied: set[tuple[int, int]]) -> set[str]:
    edges: set[str] = set()
    for ox, oy in occupied:
        for direction, (dx, dy) in DELTA.items():
            edges.add(f"{ox - dx},{oy - dy},{direction}")
            edges.add(f"{ox},{oy},{direction}")
    return edges


def bg_pc_tile(status: Mapping[str, Any], tx: int, ty: int) -> bool:
    raw = status.get("bg_objects")
    if not isinstance(raw, list):
        return False
    for item in raw:
        if not isinstance(item, dict):
            continue
        if (
            item.get("x") == tx
            and item.get("y") == ty
            and item.get("kind") == "PC/computer"
        ):
            return True
    return False


def tall_grass_tiles(status: Mapping[str, Any]) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    collision = status.get("collision")
    if isinstance(collision, Mapping):
        for tile in collision.get("grass_tiles") or []:
            tx: Any = None
            ty: Any = None
            if isinstance(tile, (list, tuple)) and len(tile) >= 2:
                tx, ty = tile[0], tile[1]
            elif isinstance(tile, Mapping):
                tx, ty = tile.get("x"), tile.get("y")
            if (
                isinstance(tx, int)
                and not isinstance(tx, bool)
                and isinstance(ty, int)
                and not isinstance(ty, bool)
            ):
                found.add((tx, ty))
    return found


def format_tall_grass_line(
    grass: set[tuple[int, int]],
    x: Any,
    y: Any,
    reachable: set[tuple[int, int]] | None,
) -> str:
    if not grass or not (isinstance(x, int) and isinstance(y, int)):
        return ""
    if reachable is None:
        ordered = sorted(
            grass,
            key=lambda tile: (abs(tile[0] - x) + abs(tile[1] - y), tile[1], tile[0]),
        )
        nx, ny = ordered[0]
        count = len(ordered)
        noun = "tile" if count == 1 else "tiles"
        if (x, y) in grass:
            return (
                f"TALL GRASS: at ({nx},{ny}) (you are in tall grass) — "
                f"{count} grass {noun} on this map"
            )
        return f"TALL GRASS: near ({nx},{ny}) ({count} grass {noun} on this map)"
    reachable_grass = sorted(
        grass & reachable,
        key=lambda tile: (abs(tile[0] - x) + abs(tile[1] - y), tile[1], tile[0]),
    )
    unreachable_grass = sorted(
        grass - reachable,
        key=lambda tile: (abs(tile[0] - x) + abs(tile[1] - y), tile[1], tile[0]),
    )
    if reachable_grass:
        nx, ny = reachable_grass[0]
        n_reach = len(reachable_grass)
        noun = "tile" if n_reach == 1 else "tiles"
        if (x, y) in grass:
            line = (
                f"TALL GRASS: reachable at ({nx},{ny}) (you are in tall grass) — "
                f"{n_reach} reachable grass {noun}"
            )
        else:
            line = (
                f"TALL GRASS: reachable at ({nx},{ny}) "
                f"(nearest; {n_reach} reachable grass {noun})"
            )
        if unreachable_grass:
            line += f", {len(unreachable_grass)} more unreachable from here"
        return line
    ux, uy = unreachable_grass[0]
    n_unreach = len(unreachable_grass)
    noun = "tile" if n_unreach == 1 else "tiles"
    return (
        f"TALL GRASS: none reachable from here "
        f"({n_unreach} grass {noun} on this map near ({ux},{uy}) — behind ledges/obstacles)"
    )


def cut_tree_tiles(status: Mapping[str, Any]) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    collision = status.get("collision")
    if isinstance(collision, dict):
        for tile in collision.get("cut_trees") or []:
            tx: Any = None
            ty: Any = None
            if isinstance(tile, (list, tuple)) and len(tile) >= 2:
                tx, ty = tile[0], tile[1]
            elif isinstance(tile, dict):
                tx, ty = tile.get("x"), tile.get("y")
            if (
                isinstance(tx, int)
                and not isinstance(tx, bool)
                and isinstance(ty, int)
                and not isinstance(ty, bool)
            ):
                found.add((tx, ty))
    raw_bg = status.get("bg_objects")
    if isinstance(raw_bg, list):
        for item in raw_bg:
            if not isinstance(item, dict):
                continue
            if item.get("kind") not in {"cut_tree", "bush"}:
                continue
            tx, ty = item.get("x"), item.get("y")
            if (
                isinstance(tx, int)
                and not isinstance(tx, bool)
                and isinstance(ty, int)
                and not isinstance(ty, bool)
            ):
                found.add((tx, ty))
    return found


def cut_tree_tile(status: Mapping[str, Any], tx: int, ty: int) -> bool:
    collision = status.get("collision")
    if isinstance(collision, dict):
        for tile in collision.get("cut_trees") or []:
            if isinstance(tile, (list, tuple)) and len(tile) >= 2:
                if int(tile[0]) == tx and int(tile[1]) == ty:
                    return True
            elif isinstance(tile, dict) and tile.get("x") == tx and tile.get("y") == ty:
                return True
    raw_bg = status.get("bg_objects")
    if isinstance(raw_bg, list):
        for item in raw_bg:
            if not isinstance(item, dict):
                continue
            if (
                item.get("x") == tx
                and item.get("y") == ty
                and item.get("kind") in {"cut_tree", "bush"}
            ):
                return True
    return False


def visible_cut_trees(
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    *,
    radius: int = VISIBLE_CUT_TREE_RADIUS,
    cap: int = MAX_VISIBLE_CUT_TREES,
) -> list[tuple[int, int]]:
    if not isinstance(x, int) or not isinstance(y, int) or radius < 0 or cap <= 0:
        return []
    lo_x = max(0, x - radius)
    hi_x = x + radius
    lo_y = max(0, y - radius)
    hi_y = y + radius
    collision = status.get("collision")
    if isinstance(collision, dict):
        width, height = collision.get("width"), collision.get("height")
        if isinstance(width, int) and width > 0:
            hi_x = min(width - 1, hi_x)
        if isinstance(height, int) and height > 0:
            hi_y = min(height - 1, hi_y)
    if lo_x > hi_x or lo_y > hi_y:
        return []
    candidates: set[tuple[int, int]] = set()
    if isinstance(collision, dict):
        for tile in collision.get("cut_trees") or []:
            tx: Any = None
            ty: Any = None
            if isinstance(tile, (list, tuple)) and len(tile) >= 2:
                tx, ty = tile[0], tile[1]
            elif isinstance(tile, dict):
                tx, ty = tile.get("x"), tile.get("y")
            if (
                isinstance(tx, int)
                and not isinstance(tx, bool)
                and isinstance(ty, int)
                and not isinstance(ty, bool)
                and lo_x <= tx <= hi_x
                and lo_y <= ty <= hi_y
            ):
                candidates.add((tx, ty))
    raw_bg = status.get("bg_objects")
    if isinstance(raw_bg, list):
        for item in raw_bg:
            if not isinstance(item, dict):
                continue
            if item.get("kind") not in {"cut_tree", "bush"}:
                continue
            tx, ty = item.get("x"), item.get("y")
            if (
                isinstance(tx, int)
                and not isinstance(tx, bool)
                and isinstance(ty, int)
                and not isinstance(ty, bool)
                and lo_x <= tx <= hi_x
                and lo_y <= ty <= hi_y
            ):
                candidates.add((tx, ty))
    ordered = sorted(
        candidates,
        key=lambda tile: (abs(tile[0] - x) + abs(tile[1] - y), tile[1], tile[0]),
    )
    return ordered[:cap]


def solid_goto_tile(status: Mapping[str, Any], tx: int, ty: int) -> bool:
    """True when (tx, ty) is a sprite, object, or impassable background tile."""
    occupied = occupied_object_tiles(status)
    if occupied is not None and (tx, ty) in occupied:
        return True
    collision = status.get("collision")
    if not isinstance(collision, dict):
        return False
    width, height = collision.get("width"), collision.get("height")
    if isinstance(width, int) and isinstance(height, int):
        if not (0 <= tx < width and 0 <= ty < height):
            return False
    return (tx, ty) in {
        (int(tile[0]), int(tile[1]))
        for tile in (collision.get("impassable") or [])
        if isinstance(tile, (list, tuple)) and len(tile) >= 2
    }


def facing_direction_from_pokemon(pokemon: Mapping[str, Any]) -> str | None:
    facing = pokemon.get("facing")
    if isinstance(facing, int):
        return FACING_DIRECTIONS.get(facing)
    return None


def warp_tiles(status: Mapping[str, Any]) -> frozenset[tuple[int, int]]:
    return frozenset(
        (e["x"], e["y"])
        for e in (status.get("exits") or [])
        if isinstance(e.get("x"), int) and isinstance(e.get("y"), int)
    )


def listed_exit_tiles(status: Mapping[str, Any]) -> list[tuple[int, int]]:
    tiles: list[tuple[int, int]] = []
    for exit_tile in status.get("exits") or []:
        x, y = exit_tile.get("x"), exit_tile.get("y")
        if isinstance(x, int) and isinstance(y, int):
            tiles.append((x, y))
    return tiles


def source_warp_tile(
    status: Mapping[str, Any], x: Any, y: Any, direction: str | None
) -> tuple[int, int] | None:
    """Exit tile the player used, or None when this map change was not a listed warp."""
    if not isinstance(x, int) or not isinstance(y, int):
        return None
    exits = listed_exit_tiles(status)
    if not exits:
        return None
    stepped: tuple[int, int] | None = None
    if direction in DELTA:
        dx, dy = DELTA[direction]
        stepped = (x + dx, y + dy)
        if stepped in exits:
            return stepped
    if (x, y) in exits:
        return (x, y)
    near: list[tuple[int, int]] = []
    for cx, cy in ([stepped] if stepped is not None else []) + [(x, y)]:
        for exit_tile in exits:
            if (
                abs(exit_tile[0] - cx) + abs(exit_tile[1] - cy) <= 1
                and exit_tile not in near
            ):
                near.append(exit_tile)
    if len(near) == 1:
        return near[0]
    return None


def is_exit_near(status: Mapping[str, Any], tx: int, ty: int) -> bool:
    for e in status.get("exits") or []:
        ex, ey = e.get("x"), e.get("y")
        if isinstance(ex, int) and isinstance(ey, int) and abs(ex - tx) + abs(ey - ty) <= 1:
            return True
    return False


def connection_edge_tiles(
    status: Mapping[str, Any],
    direction: str,
    bounds: tuple[int, int],
    learned: set[str] | None = None,
    *,
    ignore_cut_trees: bool = False,
) -> list[tuple[int, int]]:
    """Walkable edge tiles whose outward step can enter the neighboring map."""
    width, height = bounds
    collision = status.get("collision")
    impassable: set[tuple[int, int]] = set()
    crossings: dict[str, Any] | None = None
    cut_trees: set[tuple[int, int]] = set()
    if isinstance(collision, dict):
        impassable = {
            (int(tile[0]), int(tile[1]))
            for tile in (collision.get("impassable") or [])
            if isinstance(tile, (list, tuple)) and len(tile) >= 2
        }
        if ignore_cut_trees:
            cut_trees = cut_tree_tiles(status)
            impassable -= cut_trees
        raw_crossings = collision.get("crossings")
        if isinstance(raw_crossings, dict):
            crossings = raw_crossings
    if direction == "north":
        coords = [(x, 0) for x in range(width)]
    elif direction == "south":
        coords = [(x, height - 1) for x in range(width)]
    elif direction == "west":
        coords = [(0, y) for y in range(height)]
    elif direction == "east":
        coords = [(width - 1, y) for y in range(height)]
    else:
        return []
    tiles = [tile for tile in coords if tile not in impassable]
    if crossings is not None and direction in crossings:
        allowed = {
            (int(tile[0]), int(tile[1]))
            for tile in (crossings.get(direction) or [])
            if isinstance(tile, (list, tuple)) and len(tile) >= 2
        }
        if ignore_cut_trees:
            allowed |= cut_trees
        tiles = [tile for tile in tiles if tile in allowed]
    outward = CONNECTION_OUT.get(direction)
    if learned and outward:
        tiles = [
            tile for tile in tiles if f"{tile[0]},{tile[1]},{outward}" not in learned
        ]
    return tiles


def choose_goto_approach_tile(
    status: Mapping[str, Any],
    start_x: Any,
    start_y: Any,
    tx: int,
    ty: int,
    walls: set[str],
    hops: dict[tuple[int, int, str], tuple[int, int]],
    bounds: tuple[int, int] | None,
    avoid_warps: frozenset[tuple[int, int]],
) -> tuple[int, int] | None:
    """Nearest reachable tile adjacent to a solid goto target, or None."""
    if not isinstance(start_x, int) or not isinstance(start_y, int):
        return None
    reachable = reachable_tiles(
        (start_x, start_y),
        walls,
        avoid=avoid_warps,
        hops=hops,
        bounds=bounds,
        extra_points=((tx, ty),),
    )
    candidates: list[tuple[int, int, int, int]] = []
    pc_target = bg_pc_tile(status, tx, ty)
    for dx, dy in DELTA.values():
        nx, ny = tx + dx, ty + dy
        if pc_target and (nx, ny) != (tx, ty + 1):
            continue
        if (nx, ny) not in reachable or solid_goto_tile(status, nx, ny):
            continue
        if (nx, ny) in avoid_warps and (nx, ny) != (start_x, start_y):
            continue
        if (nx, ny) == (start_x, start_y):
            path_len = 0
        else:
            path = astar(
                (start_x, start_y),
                (nx, ny),
                walls,
                avoid=avoid_warps,
                hops=hops,
                bounds=bounds,
            )
            if path is None:
                continue
            path_len = len(path)
        candidates.append((path_len, abs(nx - start_x) + abs(ny - start_y), ny, nx))
    if not candidates:
        return None
    _plen, _dist, ny, nx = min(candidates)
    return (nx, ny)


def nearby_walls(
    walls_for_map: set[str] | frozenset[str],
    status: Mapping[str, Any],
    x: Any,
    y: Any,
    *,
    move_dest_fn: Callable[[Mapping[str, Any], int, int, str], tuple[int, int] | None] = move_destination,
) -> list[str]:
    if not isinstance(x, int) or not isinstance(y, int):
        return []
    occupied = occupied_object_tiles(status)
    out: list[str] = []
    for entry in sorted(walls_for_map):
        try:
            ex, ey, direction = entry.split(",")
            dest = move_dest_fn(status, int(ex), int(ey), direction)
            if occupied is not None and dest is not None and dest in occupied:
                continue
            if abs(int(ex) - x) + abs(int(ey) - y) <= 5:
                out.append(f"({ex},{ey})->{direction}")
        except ValueError:
            continue
    return out[:12]


def snapshot_status(status: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the current status so a later in-place map mutation cannot rewrite it."""
    copied = dict(status)
    exits = copied.get("exits")
    if isinstance(exits, list):
        copied["exits"] = [
            dict(exit_tile) if isinstance(exit_tile, dict) else exit_tile
            for exit_tile in exits
        ]
    return copied


def reachability_event(
    status: Mapping[str, Any], x: Any, y: Any, nav: Mapping[str, Any]
) -> dict[str, Any]:
    exits = []
    for tile, decision in (nav.get("exits") or {}).items():
        exits.append(
            {
                "x": tile[0],
                "y": tile[1],
                "kind": decision.get("kind"),
                "chain": decision.get("chain") or "",
                "reason": decision.get("reason"),
            }
        )
    connections = []
    for direction, decision in (nav.get("connections") or {}).items():
        connections.append(
            {
                "dir": direction,
                "kind": decision.get("kind"),
                "chain": decision.get("chain") or "",
                "reason": decision.get("reason"),
            }
        )
    return {
        "map_id": status.get("map_id"),
        "x": x,
        "y": y,
        "exits": exits,
        "connections": connections,
    }


def outside_entry(
    map_transitions: list[dict[str, Any]], map_id: Any
) -> tuple[int, int, int] | None:
    if not isinstance(map_id, int):
        return None
    for item in reversed(map_transitions):
        if item.get("to_map") != map_id:
            continue
        from_map = item.get("from_map")
        from_x = item.get("from_x")
        from_y = item.get("from_y")
        if (
            isinstance(from_map, int)
            and isinstance(from_x, int)
            and isinstance(from_y, int)
        ):
            return from_map, from_x, from_y
        return None
    return None


__all__ = [
    "CONNECTION_OUT",
    "CollisionConstraints",
    "DELTA",
    "FACING_DIRECTIONS",
    "MAX_UNEXPLORED_EDGES",
    "MAX_VISIBLE_CUT_TREES",
    "OPPOSITE_DIRECTION",
    "VISIBLE_CUT_TREE_RADIUS",
    "astar",
    "bg_pc_tile",
    "blocked_by_object",
    "choose_goto_approach_tile",
    "collision_constraints",
    "connection_edge_tiles",
    "cut_tree_first_blockers",
    "cut_tree_tile",
    "cut_tree_tiles",
    "destination_from_hops",
    "facing_direction_from_pokemon",
    "format_tall_grass_line",
    "is_exit_near",
    "listed_exit_tiles",
    "live_objects",
    "move_destination",
    "nearby_walls",
    "object_on_tile",
    "occupied_object_tiles",
    "outside_entry",
    "reachability_event",
    "reachable_tiles",
    "reachable_tiles_with_status",
    "search_box",
    "snapshot_status",
    "solid_goto_tile",
    "source_warp_tile",
    "spinner_hop_at",
    "sprite_occupied_edges",
    "step_destination",
    "tall_grass_tiles",
    "unexplored_edges",
    "visible_cut_trees",
    "walk_steps",
    "warp_tiles",
]
