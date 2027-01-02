"""Overworld movement, A* goto execution, warp-settle polling, and reachability formatting."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from env.nav_graph import (
    describe_outside_warp,
    door_for_tile,
    format_label,
    format_outside_warp,
    query_reachability,
)
from env.sprites_gen1 import adjacent_direction
from env.text_gen1 import classify_control
from harness.actions.pathfinding import (
    CONNECTION_OUT,
    CollisionConstraints,
    DELTA,
    OPPOSITE_DIRECTION,
    astar,
    bg_pc_tile,
    blocked_by_object,
    choose_goto_approach_tile,
    collision_constraints,
    connection_edge_tiles,
    cut_tree_first_blockers,
    cut_tree_tile,
    cut_tree_tiles,
    destination_from_hops,
    facing_direction_from_pokemon,
    format_tall_grass_line,
    is_exit_near,
    listed_exit_tiles,
    live_objects,
    move_destination,
    nearby_walls,
    object_on_tile,
    occupied_object_tiles,
    outside_entry,
    reachability_event,
    reachable_tiles,
    snapshot_status,
    solid_goto_tile,
    source_warp_tile,
    spinner_hop_at,
    sprite_occupied_edges,
    tall_grass_tiles,
    unexplored_edges,
    warp_tiles,
)
from harness.memory.world import (
    ComponentToken,
    OPPOSITE_CARDINAL,
    STEP_TO_CARDINAL,
    WorldMemory,
    normalize_map_name,
)
from harness.runtime.autoplay import (
    BIT_EXITING_DOOR,
    BIT_FONT_LOADED,
    BIT_FORCED_WARP,
    BIT_ON_DUNGEON_WARP,
    BIT_SCRIPTED_MOVEMENT_STATE,
    BIT_SCRIPTED_NPC_MOVEMENT,
    BIT_STANDING_ON_DOOR,
    BIT_WARP_FROM_CUR_SCRIPT,
    WARP_STATUS_FLAGS6,
    WINDOW_HIDDEN_Y,
    is_input_locked,
)

MOVE_SETTLE_FRAMES = 24
SPIN_SETTLE_POLL_FRAMES = 16
MAX_SPIN_SETTLE_POLLS = 64
SPIN_SETTLE_FROZEN_LIMIT = 3
TURN_FRAMES = 8
WARP_SETTLE_POLL_FRAMES = 8
MAX_WARP_SETTLE_POLLS = 24
WARP_SETTLE_STABLE_READS = 2
WARP_SETTLE_STABLE_READS_NO_FLAGS = 10
MAX_TRAVEL_HOPS = 12
MAX_TRAVEL_CONNECTION_ATTEMPTS = 2
MAX_DISPLAY_EXITS = 10
EVAL_MAX_DISPLAY_EXITS = 24
BIT_TRAINER_BATTLE = 1 << 3
BIT_SPINNING = 1 << 7


def text_box_holds_control(pokemon: Mapping[str, Any]) -> bool:
    """True when Gen 1 wFontLoaded / hWY show a text box or menu."""
    font_loaded = pokemon.get("font_loaded")
    window_y = pokemon.get("window_y")
    if isinstance(font_loaded, int) and font_loaded & BIT_FONT_LOADED:
        return True
    return isinstance(window_y, int) and window_y != WINDOW_HIDDEN_Y


def script_holds_movement(
    pokemon: Mapping[str, Any],
    *,
    input_locked_fn: Callable[[Mapping[str, Any]], bool] = is_input_locked,
) -> bool:
    """True when a script, trainer sight, spinner slide, or joypad lock owns movement."""
    if input_locked_fn(pokemon):
        return True
    flags5 = pokemon.get("status_flags5")
    if isinstance(flags5, int) and flags5 & (
        BIT_SCRIPTED_NPC_MOVEMENT
        | BIT_SCRIPTED_MOVEMENT_STATE
    ):
        return True
    movement = pokemon.get("movement_flags")
    if isinstance(movement, int) and (movement & BIT_SPINNING):
        return True
    sim_idx = pokemon.get("simulated_joypad_index")
    if isinstance(sim_idx, int) and not isinstance(sim_idx, bool) and sim_idx > 0:
        return True
    flags7 = pokemon.get("status_flags7")
    return bool(isinstance(flags7, int) and flags7 & BIT_TRAINER_BATTLE)


def has_warp_control_labels(pokemon: Mapping[str, Any]) -> bool:
    return isinstance(pokemon.get("status_flags3"), int) or isinstance(
        pokemon.get("movement_flags"), int
    )


def warp_in_progress(pokemon: Mapping[str, Any]) -> bool:
    """True while fade, door walk-out, or warp flags still own the player."""
    walk_counter = pokemon.get("walk_counter")
    if isinstance(walk_counter, int) and walk_counter:
        return True
    if pokemon.get("joy_ignore"):
        return True
    flags3 = pokemon.get("status_flags3")
    if isinstance(flags3, int) and flags3 & (
        BIT_WARP_FROM_CUR_SCRIPT | BIT_ON_DUNGEON_WARP
    ):
        return True
    flags6 = pokemon.get("status_flags6")
    if isinstance(flags6, int) and flags6 & WARP_STATUS_FLAGS6:
        return True
    flags7 = pokemon.get("status_flags7")
    if isinstance(flags7, int) and flags7 & BIT_FORCED_WARP:
        return True
    movement = pokemon.get("movement_flags")
    return bool(
        isinstance(movement, int)
        and movement & (BIT_STANDING_ON_DOOR | BIT_EXITING_DOOR)
    )


def _noop() -> None:
    return None


def _noop_emit(_event_type: str, _payload: dict[str, Any]) -> None:
    return None


def _noop_warp(
    _src_map: int,
    _src_x: int,
    _src_y: int,
    _dst_map: int,
    _dst_x: int,
    _dst_y: int,
) -> None:
    return None


def _noop_tile(_status: dict[str, Any], _x: int, _y: int) -> None:
    return None


def _default_clock() -> int:
    return 0


def _default_transitions() -> list[dict[str, Any]]:
    return []


def _default_false_status(_status: dict[str, Any]) -> bool:
    return False


def _default_true() -> bool:
    return True


def _default_suppress_nudge(
    _after: dict[str, Any], _map_id: Any, _tx: int, _ty: int
) -> bool:
    return False


def _default_position(
    state_fn: Callable[[], dict[str, Any]],
) -> Callable[[dict[str, Any]], tuple[int | None, int | None]]:
    def _pos(_status: dict[str, Any]) -> tuple[int | None, int | None]:
        pokemon = state_fn().get("pokemon") or {}
        return pokemon.get("x"), pokemon.get("y")

    return _pos


@dataclass(frozen=True)
class NavigationEnv:
    state: Callable[[], dict[str, Any]]
    status: Callable[[], dict[str, Any]]
    press: Callable[[str], Any]
    sequence: Callable[[list[dict[str, Any]]], Any]
    should_stop: Callable[[], bool]
    position: Callable[[dict[str, Any]], tuple[int | None, int | None]] | None = None
    turn_toward: Callable[[str], Any] | None = None
    emit_safe: Callable[[str, dict[str, Any]], None] = _noop_emit
    input_locked: Callable[[dict[str, Any] | None], bool] | None = None
    failed_goto_clock: Callable[[], int] = _default_clock
    on_discovery: Callable[[], None] = _noop
    on_warp_recorded: Callable[[int, int, int, int, int, int], None] = _noop_warp
    on_tile_visited: Callable[[dict[str, Any], int, int], None] = _noop_tile
    map_transitions: Callable[[], list[dict[str, Any]]] = _default_transitions
    objective_targets_current_map: Callable[[dict[str, Any]], bool] = _default_false_status
    suppress_interact_nudge: Callable[[dict[str, Any], Any, int, int], bool] = (
        _default_suppress_nudge
    )
    collision_constraints: Callable[[dict[str, Any]], CollisionConstraints] = (
        collision_constraints
    )
    migrate_object_walls: (
        Callable[[dict[str, Any], int, list[dict[str, Any]]], None] | None
    ) = None
    single_step: Callable[[str, Any], bool] | None = None
    snapshot_status: Callable[[], dict[str, Any]] | None = None
    source_warp_tile: (
        Callable[[dict[str, Any], Any, Any, str | None], tuple[int, int] | None] | None
    ) = None
    wait_warp_settle: Callable[[int], tuple[int, int, int, str] | None] | None = None
    record_taken_warp: (
        Callable[[dict[str, Any], tuple[Any, Any], str | None], None] | None
    ) = None
    record_tile_visit: Callable[[dict[str, Any] | None], None] | None = None
    facing_direction: Callable[[], str | None] | None = None
    text_box_holds_control: Callable[[dict[str, Any] | None], bool] | None = None
    rom_oracle_nav: Callable[[], bool] = _default_true
    eval_mode: Callable[[], bool] | None = None


class NavigationController:
    """Owns overworld movement, A* goto execution, warp-settle polling, and reachability views."""

    def __init__(self, world: WorldMemory, env: NavigationEnv) -> None:
        self._world = world
        self._env = env
        self._position_fn = (
            env.position if env.position is not None else _default_position(env.state)
        )
        self.nav_cache_key: tuple[Any, ...] | None = None
        self.nav_cache: dict[str, Any] | None = None
        self._reach_cache_key: tuple[Any, ...] | None = None
        self._reach_cache: tuple[set[tuple[int, int]], bool] | None = None
        self._reach_max_nodes: int | None = None
        self._last_step_slid_on_spinner: bool = False

    def _pokemon_labels(
        self, snapshot: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return snapshot if snapshot is not None else (self._env.state().get("pokemon") or {})

    def _position(self, status: dict[str, Any]) -> tuple[int | None, int | None]:
        return self._position_fn(status)

    def _call_collision_constraints(
        self, status: Mapping[str, Any]
    ) -> CollisionConstraints:
        return self._env.collision_constraints(dict(status))

    def _call_single_step(
        self,
        direction: str,
        before_map: Any,
        *,
        interrupt_check: Callable[[], str | None] | None = None,
    ) -> bool:
        if interrupt_check is not None:
            return self.single_step(
                direction, before_map, interrupt_check=interrupt_check
            )
        if self._env.single_step is not None:
            return self._env.single_step(direction, before_map)
        return self.single_step(direction, before_map)

    def _call_snapshot_status(self) -> dict[str, Any]:
        if self._env.snapshot_status is not None:
            return self._env.snapshot_status()
        return self.snapshot_status()

    def _call_source_warp_tile(
        self, status: dict[str, Any], x: Any, y: Any, direction: str | None
    ) -> tuple[int, int] | None:
        if self._env.source_warp_tile is not None:
            return self._env.source_warp_tile(status, x, y, direction)
        return source_warp_tile(status, x, y, direction)

    def _call_wait_warp_settle(
        self, src_map: int
    ) -> tuple[int, int, int, str] | None:
        if self._env.wait_warp_settle is not None:
            return self._env.wait_warp_settle(src_map)
        return self.wait_warp_settle(src_map)

    def _call_record_taken_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> None:
        if self._env.record_taken_warp is not None:
            self._env.record_taken_warp(src_status, src_xy, direction)
            return
        self.record_taken_warp(src_status, src_xy, direction)

    def _call_record_tile_visit(self, status: dict[str, Any] | None = None) -> None:
        if self._env.record_tile_visit is not None:
            self._env.record_tile_visit(status)
            return
        self.record_tile_visit(status)

    def _call_facing_direction(self) -> str | None:
        if self._env.facing_direction is not None:
            return self._env.facing_direction()
        return self.facing_direction()

    def _call_text_box_holds_control(
        self, pokemon: dict[str, Any] | None = None
    ) -> bool:
        if self._env.text_box_holds_control is not None:
            return self._env.text_box_holds_control(pokemon)
        return self.text_box_holds_control(pokemon)

    def _call_input_locked(self, pokemon: Mapping[str, Any]) -> bool:
        if self._env.input_locked is not None:
            return self._env.input_locked(dict(pokemon))
        return is_input_locked(pokemon)

    def _call_migrate_object_walls(
        self, status: dict[str, Any], map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        if self._env.migrate_object_walls is not None:
            self._env.migrate_object_walls(status, map_id, objects)
            return
        self.migrate_object_walls(status, map_id, objects)

    def text_box_holds_control(
        self, pokemon: dict[str, Any] | None = None
    ) -> bool:
        return text_box_holds_control(self._pokemon_labels(pokemon))

    def script_holds_movement(
        self, pokemon: dict[str, Any] | None = None
    ) -> bool:
        return script_holds_movement(
            self._pokemon_labels(pokemon),
            input_locked_fn=self._call_input_locked,
        )

    def facing_direction(self) -> str | None:
        return facing_direction_from_pokemon(self._pokemon_labels(None))

    def overworld_movement_attempt(self) -> bool:
        """True only when a directional press is an overworld step, not a menu move."""
        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        if (state.get("status") or {}).get("battle") or self.script_holds_movement(pokemon):
            return False
        font_loaded = pokemon.get("font_loaded")
        window_y = pokemon.get("window_y")
        if not isinstance(font_loaded, int) or not isinstance(window_y, int):
            return False
        return not self._call_text_box_holds_control(pokemon)

    def has_warp_control_labels(self) -> bool:
        return has_warp_control_labels(self._pokemon_labels(None))

    def warp_in_progress(self, pokemon: dict[str, Any] | None = None) -> bool:
        return warp_in_progress(self._pokemon_labels(pokemon))

    def snapshot_status(self) -> dict[str, Any]:
        return snapshot_status(self._env.status())

    def move_destination(
        self, status: dict[str, Any], x: int, y: int, direction: str
    ) -> tuple[int, int] | None:
        return move_destination(
            status,
            x,
            y,
            direction,
            collision_fn=self._call_collision_constraints,
        )

    def sync_object_blockers(self, status: dict[str, Any]) -> None:
        """Revalidate object blockers against live sprites and migrate stale walls."""
        objects = live_objects(status)
        if objects is None:
            return
        map_id = status.get("map_id")
        if not isinstance(map_id, int):
            return
        self._call_migrate_object_walls(status, map_id, objects)
        self._world.revalidate_object_blockers(map_id, objects)

    def migrate_object_walls(
        self, status: dict[str, Any], map_id: int, objects: list[dict[str, Any]]
    ) -> None:
        if not self._world.walls.get(map_id):
            return
        _terrain, hops, _bounds = self._call_collision_constraints(status)
        self._world.migrate_object_walls(map_id, objects, hops)

    def object_blocker_edges(
        self,
        status: dict[str, Any],
        map_id: Any,
        hops: dict[tuple[int, int, str], tuple[int, int]] | None = None,
    ) -> set[str]:
        return self._world.object_blocker_edges(map_id, live_objects(status), hops)

    def pathing_walls(
        self, status: dict[str, Any], map_id: Any
    ) -> CollisionConstraints:
        """Learned walls plus live collision, matching goto's planner inputs."""
        self.sync_object_blockers(status)
        learned = (
            self._world.walls.get(map_id, set()) if isinstance(map_id, int) else set()
        )
        terrain_walls, hops, bounds = self._call_collision_constraints(status)
        object_walls = self.object_blocker_edges(status, map_id, hops)
        return set(learned) | terrain_walls | object_walls, hops, bounds

    def _cut_tree_cleared_walls(
        self, status: dict[str, Any], map_id: Any
    ) -> CollisionConstraints | None:
        trees = cut_tree_tiles(status)
        if not trees:
            return None
        self.sync_object_blockers(status)
        terrain_walls, hops, bounds = collision_constraints(
            status, ignore_cut_trees=True
        )
        if bounds is None:
            return None
        object_walls = self.object_blocker_edges(status, map_id, hops)
        learned = (
            self._world.walls.get(map_id, set()) if isinstance(map_id, int) else set()
        )
        kept_learned: set[str] = set()
        for entry in learned:
            parts = entry.split(",")
            if len(parts) != 3:
                kept_learned.add(entry)
                continue
            try:
                lx, ly = int(parts[0]), int(parts[1])
            except ValueError:
                kept_learned.add(entry)
                continue
            direction = parts[2]
            if (lx, ly) in trees:
                continue
            dest = destination_from_hops(hops, lx, ly, direction)
            if dest is not None and dest in trees:
                continue
            kept_learned.add(entry)
        return kept_learned | terrain_walls | object_walls, hops, bounds

    def _cut_tree_cleared_reachable(
        self,
        status: dict[str, Any],
        map_id: Any,
        x: Any,
        y: Any,
        *,
        avoid: frozenset[tuple[int, int]] | None = None,
    ) -> set[tuple[int, int]] | None:
        if not (isinstance(x, int) and isinstance(y, int)):
            return None
        cleared = self._cut_tree_cleared_walls(status, map_id)
        if cleared is None:
            return None
        walls, hops, bounds = cleared
        warps = warp_tiles(status) if avoid is None else avoid
        return reachable_tiles(
            (x, y),
            walls,
            avoid=warps,
            hops=hops,
            bounds=bounds,
            max_nodes=self._reach_max_nodes,
        )

    def _cut_tree_cleared_first_trees(
        self,
        status: dict[str, Any],
        map_id: Any,
        x: Any,
        y: Any,
        *,
        avoid: frozenset[tuple[int, int]] | None = None,
    ) -> dict[tuple[int, int], tuple[tuple[int, int, int, int], tuple[int, int] | None]] | None:
        if not (isinstance(x, int) and isinstance(y, int)):
            return None
        trees = cut_tree_tiles(status)
        if not trees:
            return None
        cleared = self._cut_tree_cleared_walls(status, map_id)
        if cleared is None:
            return None
        walls, hops, bounds = cleared
        warps = warp_tiles(status) if avoid is None else avoid
        return cut_tree_first_blockers(
            (x, y),
            walls,
            trees,
            avoid=warps,
            hops=hops,
            bounds=bounds,
            max_nodes=self._reach_max_nodes,
        )

    def _target_cut_tree_block(
        self,
        status: dict[str, Any],
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        avoid_warps: frozenset[tuple[int, int]],
        *,
        approach_adjacent: bool = False,
    ) -> tuple[bool, tuple[int, int] | None]:
        if not (isinstance(x, int) and isinstance(y, int)):
            return False, None
        cleared_map = self._cut_tree_cleared_first_trees(
            status, map_id, x, y, avoid=avoid_warps
        )
        if cleared_map is None:
            return False, None
        normal_walls, normal_hops, normal_bounds = self.pathing_walls(status, map_id)
        if normal_bounds is None:
            return False, None
        normal_reachable = reachable_tiles(
            (x, y),
            normal_walls,
            avoid=avoid_warps,
            hops=normal_hops,
            bounds=normal_bounds,
            max_nodes=self._reach_max_nodes,
        )
        if not approach_adjacent and not solid_goto_tile(status, tx, ty):
            if (tx, ty) in normal_reachable:
                return False, None
            entry = cleared_map.get((tx, ty))
            if entry is None:
                return False, None
            return True, entry[1]
        pc_target = bg_pc_tile(status, tx, ty)
        valid_adjacent: list[tuple[int, int]] = []
        for dx, dy in DELTA.values():
            nx, ny = tx + dx, ty + dy
            if pc_target and (nx, ny) != (tx, ty + 1):
                continue
            if solid_goto_tile(status, nx, ny):
                continue
            if (nx, ny) in avoid_warps and (nx, ny) != (x, y):
                continue
            valid_adjacent.append((nx, ny))
        if any(tile in normal_reachable for tile in valid_adjacent):
            return False, None
        candidates: list[
            tuple[tuple[int, int, int, int], tuple[int, int] | None]
        ] = []
        for tile in valid_adjacent:
            entry = cleared_map.get(tile)
            if entry is not None:
                candidates.append(entry)
        if not candidates:
            return False, None
        _, blocking_tree = min(candidates, key=lambda item: item[0])
        return True, blocking_tree

    def _blocking_cut_tree_for_target(
        self,
        status: dict[str, Any],
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        avoid_warps: frozenset[tuple[int, int]],
        *,
        approach_adjacent: bool = False,
    ) -> tuple[int, int] | None:
        behind, blocking_tree = self._target_cut_tree_block(
            status,
            map_id,
            x,
            y,
            tx,
            ty,
            avoid_warps,
            approach_adjacent=approach_adjacent,
        )
        return blocking_tree if behind else None

    def _target_behind_cut_tree(
        self,
        status: dict[str, Any],
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        avoid_warps: frozenset[tuple[int, int]],
        *,
        approach_adjacent: bool = False,
    ) -> bool:
        behind, _blocking_tree = self._target_cut_tree_block(
            status,
            map_id,
            x,
            y,
            tx,
            ty,
            avoid_warps,
            approach_adjacent=approach_adjacent,
        )
        return behind

    def nearby_walls(
        self, status: dict[str, Any], map_id: Any, x: Any, y: Any
    ) -> list[str]:
        if not isinstance(map_id, int):
            return []
        return nearby_walls(
            self._world.walls.get(map_id, set()),
            status,
            x,
            y,
            move_dest_fn=lambda st, ex, ey, d: self.move_destination(dict(st), ex, ey, d),
        )

    def record_wall(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        direction: str,
        before_status: dict[str, Any] | None = None,
    ) -> None:
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        if self._env.status().get("battle"):
            return
        if self.script_holds_movement() or self._call_text_box_holds_control():
            return
        after = self._env.status()
        dest = self.move_destination(after, x, y, direction)
        occupant = object_on_tile(after, dest)
        if occupant is not None and dest is not None:
            self._world.record_object_blocker(map_id, dest[0], dest[1], occupant)
            return
        if before_status is not None and dest is not None:
            if object_on_tile(before_status, dest) is not None:
                return
        self._world.add_wall(map_id, x, y, direction)

    def forget_wall(self, map_id: Any, x: Any, y: Any, direction: str) -> None:
        """Drop a learned edge after a later step from that tile succeeds."""
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        self._world.discard_wall(map_id, x, y, direction)
        dest = self.move_destination(self._env.status(), x, y, direction)
        if dest is not None:
            self._world.forget_object_blocker(map_id, dest[0], dest[1])

    def reachable_from(
        self, status: dict[str, Any], x: int, y: int
    ) -> set[tuple[int, int]]:
        walls, hops, bounds = self.pathing_walls(status, status.get("map_id"))
        return reachable_tiles(
            (x, y),
            walls,
            avoid=warp_tiles(status),
            hops=hops,
            bounds=bounds,
        )

    def same_pocket(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        seed_x: int,
        seed_y: int,
    ) -> bool:
        """True when both tiles can walk to each other on goto's directed grid."""
        if (x, y) == (seed_x, seed_y):
            return True
        if (seed_x, seed_y) not in self.reachable_from(status, x, y):
            return False
        return (x, y) in self.reachable_from(status, seed_x, seed_y)

    def goto_approach_tile(
        self,
        status: dict[str, Any],
        map_id: Any,
        start_x: Any,
        start_y: Any,
        tx: int,
        ty: int,
        avoid_warps: frozenset[tuple[int, int]],
    ) -> tuple[int, int] | None:
        walls, hops, bounds = self.pathing_walls(status, map_id)
        return choose_goto_approach_tile(
            status,
            start_x,
            start_y,
            tx,
            ty,
            walls,
            hops,
            bounds,
            avoid_warps,
        )

    def goto_planner_succeeds(
        self,
        status: dict[str, Any],
        x: int,
        y: int,
        tx: int,
        ty: int,
    ) -> bool:
        """True when goto can stand on the target or face it from a neighbour."""
        avoid_warps = warp_tiles(status)
        map_id = status.get("map_id")
        path_tx, path_ty = tx, ty
        if solid_goto_tile(status, tx, ty):
            approach = self.goto_approach_tile(
                status, map_id, x, y, tx, ty, avoid_warps
            )
            if approach is None:
                return False
            path_tx, path_ty = approach
        walls, hops, bounds = self.pathing_walls(status, map_id)
        return (path_tx, path_ty) in reachable_tiles(
            (x, y),
            walls,
            avoid=avoid_warps,
            hops=hops,
            bounds=bounds,
            extra_points=((path_tx, path_ty),),
        )

    def record_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        self._world.record_failed_goto(
            map_id,
            x,
            y,
            tx,
            ty,
            turn=self._env.failed_goto_clock(),
            same_pocket=lambda ax, ay, sx, sy: self.same_pocket(status, ax, ay, sx, sy),
        )

    def forget_failed_goto(
        self,
        map_id: Any,
        x: Any,
        y: Any,
        tx: int,
        ty: int,
        status: dict[str, Any],
    ) -> None:
        self._world.forget_failed_goto(
            map_id,
            x,
            y,
            tx,
            ty,
            same_pocket=lambda ax, ay, sx, sy: self.same_pocket(status, ax, ay, sx, sy),
        )

    def area_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> list[dict[str, int]]:
        return self._world.area_failed_gotos(
            status.get("map_id"),
            x,
            y,
            same_pocket=lambda ax, ay, sx, sy: self.same_pocket(status, ax, ay, sx, sy),
            planner_succeeds=lambda ax, ay, tx, ty: self.goto_planner_succeeds(
                status, ax, ay, tx, ty
            ),
        )

    def failed_goto_tag(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> str:
        return self._world.failed_goto_tag(
            status.get("map_id"),
            x,
            y,
            tx,
            ty,
            same_pocket=lambda ax, ay, sx, sy: self.same_pocket(status, ax, ay, sx, sy),
            planner_succeeds=lambda ax, ay, gx, gy: self.goto_planner_succeeds(
                status, ax, ay, gx, gy
            ),
        )

    def format_failed_gotos(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        exit_cap = (
            MAX_DISPLAY_EXITS
            if self._env.rom_oracle_nav()
            else EVAL_MAX_DISPLAY_EXITS
        )
        return self._world.format_failed_gotos(
            status,
            x,
            y,
            clock=self._env.failed_goto_clock(),
            same_pocket=lambda ax, ay, sx, sy: self.same_pocket(status, ax, ay, sx, sy),
            planner_succeeds=lambda ax, ay, tx, ty: self.goto_planner_succeeds(
                status, ax, ay, tx, ty
            ),
            exit_cap=exit_cap,
        )

    def goto_interrupt_label(self, after: dict[str, Any]) -> str | None:
        """Cause of a stopped goto, taken from observed battle/dialogue/script state."""
        battle = after.get("battle")
        if battle:
            kind = battle.get("kind") if isinstance(battle, dict) else None
            if kind == "wild":
                return "interrupted by wild battle"
            if kind == "trainer":
                return "interrupted by trainer battle"
            return "interrupted by battle"
        pokemon = self._pokemon_labels(None)
        flags7 = pokemon.get("status_flags7")
        if isinstance(flags7, int) and flags7 & BIT_TRAINER_BATTLE:
            return "interrupted by trainer battle"
        if self._call_text_box_holds_control():
            return "interrupted by dialogue"
        if self.script_holds_movement():
            return "interrupted by script"
        return None

    def record_tile_visit(self, status: dict[str, Any] | None = None) -> None:
        """Remember the tile the player is standing on, if the position is settled."""
        if status is None:
            status = self._env.status()
        if status.get("game_started") is False:
            return
        if self.warp_in_progress():
            return
        map_id = status.get("map_id")
        x, y = self._position(status)
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return
        if x < 0 or y < 0:
            return
        self._world.sync_pending_goto(map_id, x, y)
        self._env.on_tile_visited(status, x, y)
        self._world.remember_tile(map_id, x, y)

    def wait_warp_settle(
        self, src_map: int
    ) -> tuple[int, int, int, str] | None:
        """Wait until the destination map and landing tile stop changing."""
        last: tuple[Any, Any, Any] | None = None
        stable = 0
        needed = (
            WARP_SETTLE_STABLE_READS
            if self.has_warp_control_labels()
            else WARP_SETTLE_STABLE_READS_NO_FLAGS
        )
        for _ in range(MAX_WARP_SETTLE_POLLS):
            if self._env.should_stop():
                return None
            self._env.sequence([{"type": "wait", "frames": WARP_SETTLE_POLL_FRAMES}])
            state = self._env.state()
            status = state.get("status") or {}
            pokemon = state.get("pokemon") or {}
            map_id, x, y = status.get("map_id"), pokemon.get("x"), pokemon.get("y")
            snap = (map_id, x, y)
            if (
                isinstance(map_id, int)
                and map_id != src_map
                and isinstance(x, int)
                and isinstance(y, int)
                and not status.get("battle")
                and not self.warp_in_progress()
            ):
                if snap == last:
                    stable += 1
                    if stable >= needed:
                        name = status.get("map_name") or f"map {map_id}"
                        return map_id, x, y, str(name)
                else:
                    last = snap
                    stable = 1
            else:
                last = None
                stable = 0
        return None

    def should_wait_for_pending_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> bool:
        """True when a warp animation may still be running on the source map."""
        if self.warp_in_progress():
            return True
        if self.has_warp_control_labels():
            return False
        if (
            self._call_source_warp_tile(src_status, src_xy[0], src_xy[1], direction)
            is not None
        ):
            return True
        after = self._env.status()
        ax, ay = self._position(after)
        return self._call_source_warp_tile(after, ax, ay, None) is not None

    def wait_for_map_change(self, src_map: int) -> bool:
        for _ in range(MAX_WARP_SETTLE_POLLS):
            if self._env.should_stop():
                return False
            if self._env.status().get("map_id") != src_map:
                return True
            self._env.sequence([{"type": "wait", "frames": WARP_SETTLE_POLL_FRAMES}])
        return self._env.status().get("map_id") != src_map

    def record_taken_warp(
        self,
        src_status: dict[str, Any],
        src_xy: tuple[Any, Any],
        direction: str | None,
    ) -> None:
        """Remember a warp the player just walked through, after the landing settles."""
        src_map = src_status.get("map_id")
        if not isinstance(src_map, int):
            return
        src_tile = self._call_source_warp_tile(
            src_status, src_xy[0], src_xy[1], direction
        )
        if src_tile is None:
            after = self._env.status()
            dst_map = after.get("map_id")
            if (
                isinstance(dst_map, int)
                and dst_map != src_map
                and isinstance(direction, str)
                and direction in STEP_TO_CARDINAL
            ):
                dst_name = str(after.get("map_name") or f"map {dst_map}")
                src_name = str(src_status.get("map_name") or f"map {src_map}")
                ax, ay = self._position(after)
                src_tile_xy = (
                    (src_xy[0], src_xy[1])
                    if isinstance(src_xy[0], int) and isinstance(src_xy[1], int)
                    else None
                )
                dst_tile_xy = (
                    (ax, ay)
                    if isinstance(ax, int) and isinstance(ay, int)
                    else None
                )
                self._world.record_connection(
                    src_map,
                    STEP_TO_CARDINAL[direction],
                    dst_map,
                    dst_name,
                    src_name=src_name,
                    src_tile=src_tile_xy,
                    dst_tile=dst_tile_xy,
                    on_discovery=self._env.on_discovery,
                )
                self.observe_current_component(after, ax, ay)
            return
        if self._env.status().get("map_id") == src_map:
            if not self.should_wait_for_pending_warp(src_status, src_xy, direction):
                return
            if not self.wait_for_map_change(src_map):
                return
        settled = self._call_wait_warp_settle(src_map)
        if settled is None:
            return
        dst_map, dst_x, dst_y, dst_name = settled
        self._world.record_warp(
            src_map,
            src_tile[0],
            src_tile[1],
            dst_map,
            dst_x,
            dst_y,
            dst_name,
            on_discovery=self._env.on_discovery,
        )
        after = self._env.status()
        if (
            after.get("map_id") == dst_map
            and (dst_x, dst_y) in listed_exit_tiles(after)
        ):
            src_name = str(src_status.get("map_name") or f"map {src_map}")
            self._world.record_warp(
                dst_map,
                dst_x,
                dst_y,
                src_map,
                src_tile[0],
                src_tile[1],
                src_name,
                inferred_return=True,
            )
        if after.get("map_id") == dst_map:
            self.observe_current_component(after, dst_x, dst_y, check_warp=False)
        self._env.on_warp_recorded(
            src_map,
            int(src_tile[0]),
            int(src_tile[1]),
            dst_map,
            int(dst_x),
            int(dst_y),
        )
        self._world.remember_tile(src_map, src_tile[0], src_tile[1])

    def wait_move_settle(self, before_map: Any = None) -> bool:
        """Wait out a walk, ledge hop, or arrow-tile spin slide.

        Returns True when spinner-slide WRAM flags were observed during settle.
        """
        self._env.sequence([{"type": "wait", "frames": MOVE_SETTLE_FRAMES}])
        slid_on_spinner = False
        spin_mode = False
        last_motion: tuple[Any, Any, Any, Any] | None = None
        frozen_polls = 0
        polls = 0
        max_polls = 12
        while polls < max_polls:
            if self._env.should_stop():
                break
            state = self._env.state()
            pokemon = state.get("pokemon") or {}
            status = state.get("status") or {}
            if status.get("battle") or pokemon.get("in_battle"):
                break
            if self._call_text_box_holds_control(dict(pokemon)):
                break
            cur_map = status.get("map_id")
            if before_map is not None and cur_map is not None and cur_map != before_map:
                break
            movement_flags = pokemon.get("movement_flags")
            flags5 = pokemon.get("status_flags5")
            sim_idx = pokemon.get("simulated_joypad_index")
            spinning = (
                (isinstance(movement_flags, int) and bool(movement_flags & BIT_SPINNING))
                or (
                    isinstance(sim_idx, int)
                    and not isinstance(sim_idx, bool)
                    and sim_idx > 0
                )
            )
            scripted = isinstance(flags5, int) and bool(
                flags5 & BIT_SCRIPTED_MOVEMENT_STATE
            )
            if spinning:
                slid_on_spinner = True
            if (spinning or scripted) and not spin_mode:
                spin_mode = True
                max_polls = MAX_SPIN_SETTLE_POLLS
            walk_counter = pokemon.get("walk_counter")
            joy_ignore = pokemon.get("joy_ignore")
            still_moving = (
                spinning or scripted or bool(walk_counter) or bool(joy_ignore)
            )
            if not still_moving:
                return slid_on_spinner
            if spin_mode:
                motion = (
                    pokemon.get("x"),
                    pokemon.get("y"),
                    walk_counter,
                    sim_idx,
                )
                if motion == last_motion:
                    frozen_polls += 1
                    if frozen_polls >= SPIN_SETTLE_FROZEN_LIMIT:
                        break
                else:
                    last_motion = motion
                    frozen_polls = 0
                wait_frames = SPIN_SETTLE_POLL_FRAMES
            else:
                wait_frames = 8
            self._env.sequence([{"type": "wait", "frames": wait_frames}])
            polls += 1
        return slid_on_spinner

    def single_step(
        self,
        direction: str,
        before_map: Any,
        *,
        interrupt_check: Callable[[], str | None] | None = None,
    ) -> bool:
        """One tile in `direction`. Returns True if position/map changed or spinner slid."""
        self._last_step_slid_on_spinner = False
        if interrupt_check is not None and interrupt_check() is not None:
            return False
        src_status = self._call_snapshot_status()
        px, py = self._position(src_status)
        planned_spinner = spinner_hop_at(src_status, px, py, direction)
        before_facing = (
            self._call_facing_direction() if planned_spinner == (px, py) else None
        )
        self._env.press(direction)
        slid = self.wait_move_settle(before_map=before_map)
        status = self._env.status()
        nx, ny = self._position(status)
        if (
            not slid
            and planned_spinner is not None
            and status.get("map_id") == before_map
            and (nx, ny) == planned_spinner
            and not status.get("battle")
            and not self._call_text_box_holds_control()
            and not self.script_holds_movement()
            and (interrupt_check is None or interrupt_check() is None)
        ):
            after_facing = (
                self._call_facing_direction() if (nx, ny) == (px, py) else None
            )
            turned_only = (
                (nx, ny) == (px, py)
                and before_facing is not None
                and before_facing != direction
                and after_facing == direction
            )
            if not turned_only:
                slid = True
        if not slid and (nx, ny) == (px, py) and status.get("map_id") == before_map:
            if interrupt_check is not None and interrupt_check() is not None:
                return False
            src_status = self._call_snapshot_status()
            px, py = self._position(src_status)
            planned_spinner = spinner_hop_at(src_status, px, py, direction)
            self._env.press(direction)
            slid = self.wait_move_settle(before_map=before_map)
            status = self._env.status()
            nx, ny = self._position(status)
            if (
                not slid
                and planned_spinner is not None
                and status.get("map_id") == before_map
                and (nx, ny) == planned_spinner
                and not status.get("battle")
                and not self._call_text_box_holds_control()
                and not self.script_holds_movement()
                and (interrupt_check is None or interrupt_check() is None)
            ):
                slid = True
        if slid:
            self._last_step_slid_on_spinner = True
        if not slid and (nx, ny) == (px, py) and status.get("map_id") == before_map:
            if interrupt_check is not None and interrupt_check() is not None:
                return False
            self.record_wall(before_map, px, py, direction, before_status=src_status)
            return False
        self.forget_wall(before_map, px, py, direction)
        self._call_record_taken_warp(src_status, (px, py), direction)
        self._call_record_tile_visit(None)
        return True

    def face_tile(self, tx: int, ty: int) -> bool:
        """Turn to face (tx, ty) from an adjacent tile. Does not press A or step."""
        before = self._env.status()
        x, y = self._position(before)
        direction = adjacent_direction(x, y, tx, ty)
        if direction is None:
            return False
        if self._call_facing_direction() != direction:
            turn_fn = (
                self._env.turn_toward
                if self._env.turn_toward is not None
                else self._env.press
            )
            turn_fn(direction)
            self.wait_move_settle()
        after = self._env.status()
        ax, ay = self._position(after)
        return (
            (ax, ay) == (x, y)
            and after.get("map_id") == before.get("map_id")
            and self._call_facing_direction() == direction
        )

    def _is_eval_mode(self) -> bool:
        if self._env.eval_mode is not None:
            return bool(self._env.eval_mode())
        return not self._env.rom_oracle_nav()

    def _settle_eval_navigation_interrupt(self) -> dict[str, Any]:
        if not self._is_eval_mode() or self._env.should_stop():
            return self._env.status()
        from harness.actions.raw import drain_and_settle_wait_only

        state = self._env.state()
        status_raw = state.get("status")
        status = (
            dict(status_raw)
            if isinstance(status_raw, Mapping)
            else self._env.status()
        )
        _settled_state, settled_status = drain_and_settle_wait_only(
            self._env.state,
            self._env.status,
            self._env.sequence,
            self._env.should_stop,
            state,
            status,
        )
        return settled_status

    def tool_move(
        self,
        direction: str,
        steps: int,
        *,
        interrupt_check: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        max_steps = 8 if self._env.rom_oracle_nav() else 10
        steps = max(1, min(max_steps, int(steps)))
        status = self._env.status()
        before_map = status.get("map_id")
        bx, by = self._position(status)
        if status.get("battle"):
            return {
                "error": "in battle — use run_away or battle_move before moving",
                "requested": steps,
                "walked": 0,
                "moved": False,
                "from": {"x": bx, "y": by, "map": before_map},
                "to": {
                    "x": bx,
                    "y": by,
                    "map": before_map,
                    "map_name": status.get("map_name"),
                },
                "entered_new_map": False,
                "in_battle": True,
            }
        walked = 0
        slid_on_spinner = False
        interrupted_reason: str | None = None
        step_status = status
        for _ in range(steps):
            if interrupt_check is not None:
                interrupted_reason = interrupt_check()
                if interrupted_reason is not None:
                    break
            sx, sy = self._position(step_status)
            matched_spinner = spinner_hop_at(step_status, sx, sy, direction)
            self._last_step_slid_on_spinner = False
            if not self._call_single_step(
                direction, before_map, interrupt_check=interrupt_check
            ):
                if interrupt_check is not None:
                    interrupted_reason = interrupt_check()
                break
            walked += 1
            step_status = self._env.status()
            if self._last_step_slid_on_spinner or matched_spinner is not None:
                slid_on_spinner = True
                if interrupt_check is not None:
                    interrupted_reason = interrupt_check()
                break
            if step_status.get("map_id") != before_map:
                break
            if interrupt_check is not None:
                interrupted_reason = interrupt_check()
                if interrupted_reason is not None:
                    break
        after = self._settle_eval_navigation_interrupt()
        ax, ay = self._position(after)
        out: dict[str, Any] = {
            "requested": steps,
            "walked": walked,
            "moved": walked > 0,
            "from": {"x": bx, "y": by, "map": before_map},
            "to": {
                "x": ax,
                "y": ay,
                "map": after.get("map_id"),
                "map_name": after.get("map_name"),
            },
            "entered_new_map": after.get("map_id") != before_map,
            "in_battle": bool(after.get("battle")),
        }
        if slid_on_spinner:
            out["slid_on_spinner"] = True
            if isinstance(ax, int) and isinstance(ay, int):
                out["landed"] = [ax, ay]
        if interrupted_reason is not None:
            out["interrupted"] = interrupted_reason
        return out

    def tool_goto(
        self,
        tx: int,
        ty: int,
        *,
        approach_adjacent: bool = False,
        interrupt_check: Callable[[], str | None] | None = None,
    ) -> dict[str, Any]:
        """A* navigation to (tx,ty) on the current map, routing around collision and learned walls."""
        status = self._env.status()
        before_map = status.get("map_id")
        start_status = status
        start_x, start_y = self._position(status)
        if status.get("battle"):
            x, y = self._position(status)
            return {
                "error": "in battle — use run_away or battle_move before moving",
                "target": {"x": tx, "y": ty},
                "arrived": False,
                "position": {
                    "x": x,
                    "y": y,
                    "map": before_map,
                    "map_name": status.get("map_name"),
                },
                "entered_new_map": False,
                "in_battle": True,
            }
        self._world.replace_pending_goto_if_new_target(before_map, tx, ty)
        avoid_warps = warp_tiles(status)
        path_tx, path_ty = tx, ty
        approach: tuple[int, int] | None = None
        no_path = False
        if approach_adjacent or solid_goto_tile(status, tx, ty):
            approach = self.goto_approach_tile(
                status, before_map, start_x, start_y, tx, ty, avoid_warps
            )
            if approach is not None:
                path_tx, path_ty = approach
            elif approach_adjacent:
                no_path = True
        seen_plans: set[tuple[Any, ...]] = set()
        interrupted_reason: str | None = None
        for _ in range(0 if no_path else 64):
            if interrupt_check is not None:
                interrupted_reason = interrupt_check()
                if interrupted_reason is not None:
                    break
            status = self._env.status()
            if status.get("map_id") != before_map:
                break
            x, y = self._position(status)
            if not isinstance(x, int) or not isinstance(y, int):
                break
            if (x, y) == (path_tx, path_ty):
                break
            map_walls, hops, bounds = self.pathing_walls(status, before_map)
            plan_key = (x, y, frozenset(map_walls))
            if plan_key in seen_plans:
                no_path = True
                break
            seen_plans.add(plan_key)
            if (path_tx, path_ty) not in reachable_tiles(
                (x, y),
                map_walls,
                avoid=avoid_warps,
                hops=hops,
                bounds=bounds,
                extra_points=((path_tx, path_ty),),
            ):
                no_path = True
                break
            path = astar(
                (x, y),
                (path_tx, path_ty),
                map_walls,
                avoid=avoid_warps,
                hops=hops,
                bounds=bounds,
            )
            if not path:
                no_path = True
                break
            walls_before = self._world.learned_block_count(before_map)
            for direction in path:
                if interrupt_check is not None:
                    interrupted_reason = interrupt_check()
                    if interrupted_reason is not None:
                        break
                cur_pos = self._position(self._env.status())
                if cur_pos == (path_tx, path_ty):
                    break
                self._last_step_slid_on_spinner = False
                if self._call_single_step(
                    direction, before_map, interrupt_check=interrupt_check
                ):
                    if self._env.status().get("map_id") != before_map:
                        break
                    if interrupt_check is not None:
                        interrupted_reason = interrupt_check()
                        if interrupted_reason is not None:
                            break
                    if (
                        self._last_step_slid_on_spinner
                        and isinstance(cur_pos[0], int)
                        and isinstance(cur_pos[1], int)
                    ):
                        expected_land = hops.get((cur_pos[0], cur_pos[1], direction))
                        if (
                            expected_land is None
                            or self._position(self._env.status()) != expected_land
                        ):
                            break
                else:
                    if interrupt_check is not None:
                        interrupted_reason = interrupt_check()
                    break
            if interrupted_reason is not None:
                break
            if self._env.status().get("map_id") != before_map:
                break
            if self._position(self._env.status()) == (path_tx, path_ty):
                break
            if (
                self._position(self._env.status()) == (x, y)
                and self._world.learned_block_count(before_map) == walls_before
            ):
                break

        after = self._env.status()
        ax, ay = self._position(after)
        arrived = (ax, ay) == (tx, ty) and after.get("map_id") == before_map
        if (
            interrupted_reason is None
            and arrived
            and after.get("map_id") == before_map
            and is_exit_near(after, tx, ty)
        ):
            for direction in ("DOWN", "LEFT", "RIGHT", "UP"):
                if interrupt_check is not None:
                    interrupted_reason = interrupt_check()
                    if interrupted_reason is not None:
                        break
                if self._call_single_step(
                    direction, before_map, interrupt_check=interrupt_check
                ):
                    if self._env.status().get("map_id") != before_map:
                        break
                    if interrupt_check is not None:
                        interrupted_reason = interrupt_check()
                        if interrupted_reason is not None:
                            break
                    opp = OPPOSITE_DIRECTION[direction]
                    self._call_single_step(
                        opp, before_map, interrupt_check=interrupt_check
                    )
                    if interrupt_check is not None:
                        interrupted_reason = interrupt_check()
                        if interrupted_reason is not None:
                            break
                elif interrupt_check is not None:
                    interrupted_reason = interrupt_check()
                    if interrupted_reason is not None:
                        break
            after = self._env.status()
            ax, ay = self._position(after)

        after = self._settle_eval_navigation_interrupt()
        ax, ay = self._position(after)
        arrived = (ax, ay) == (tx, ty) and after.get("map_id") == before_map
        entered_new_map = after.get("map_id") != before_map
        in_battle = bool(after.get("battle"))
        arrived_adjacent = False
        facing_target = False
        if (
            interrupted_reason is None
            and approach is not None
            and not arrived
            and not entered_new_map
            and not in_battle
            and (ax, ay) == approach
        ):
            facing_target = self.face_tile(tx, ty)
            after = self._env.status()
            ax, ay = self._position(after)
            arrived_adjacent = (
                (ax, ay) == approach and after.get("map_id") == before_map
            )
        result: dict[str, Any] = {
            "target": {"x": tx, "y": ty},
            "arrived": arrived,
            "position": {
                "x": ax,
                "y": ay,
                "map": after.get("map_id"),
                "map_name": after.get("map_name"),
            },
            "entered_new_map": entered_new_map,
            "in_battle": in_battle,
        }
        if interrupted_reason is not None:
            result["interrupted"] = interrupted_reason
        if arrived_adjacent:
            result["arrived_adjacent"] = True
            result["facing_target"] = facing_target
            drop_nudge = self._env.suppress_interact_nudge(after, before_map, tx, ty)
            if cut_tree_tile(after, tx, ty):
                result["cut_tree"] = True
                result["message"] = (
                    f"arrived adjacent and facing cuttable tree at ({tx},{ty}); requires CUT from party menu"
                    if facing_target
                    else f"arrived adjacent to cuttable tree at ({tx},{ty}); requires CUT from party menu"
                )
            elif drop_nudge:
                result["message"] = (
                    "arrived adjacent and facing the target"
                    if facing_target
                    else "arrived adjacent to the target"
                )
            else:
                result["message"] = (
                    "arrived adjacent and facing the target; press A to interact"
                    if facing_target
                    else "arrived adjacent to the target; face it and press A to interact"
                )
        if (
            interrupted_reason is None
            and not arrived
            and not arrived_adjacent
            and not entered_new_map
            and not in_battle
        ):
            if not no_path:
                map_walls, hops, bounds = self.pathing_walls(after, before_map)
                if isinstance(ax, int) and isinstance(ay, int):
                    no_path = (path_tx, path_ty) not in reachable_tiles(
                        (ax, ay),
                        map_walls,
                        avoid=avoid_warps,
                        hops=hops,
                        bounds=bounds,
                        extra_points=((path_tx, path_ty),),
                    )
            if no_path:
                result["no_path"] = True
                result["blocked_at"] = {"x": ax, "y": ay}
                door = self.goto_via_door(after, ax, ay, tx, ty)
                if door is not None:
                    result["use_door"] = door["door"]
                    result["message"] = (
                        f"use door ({door['door']['x']},{door['door']['y']}) first"
                        + (
                            f": reachable via {door['chain']}"
                            if door.get("chain")
                            else ""
                        )
                    )
                    self._env.emit_safe(
                        "reachability",
                        {
                            "map_id": before_map,
                            "x": ax,
                            "y": ay,
                            "goto": {"x": tx, "y": ty},
                            "decision": "use_door",
                            "door": door["door"],
                            "chain": door.get("chain") or "",
                        },
                    )
                else:
                    if not self._env.rom_oracle_nav():
                        behind, blocking_tree = self._target_cut_tree_block(
                            after,
                            before_map,
                            ax,
                            ay,
                            tx,
                            ty,
                            avoid_warps,
                            approach_adjacent=approach_adjacent,
                        )
                        if behind:
                            result["behind_cut_tree"] = True
                            if blocking_tree is not None:
                                cx, cy = blocking_tree
                                result["blocking_cut_tree"] = {"x": cx, "y": cy}
                                result["message"] = (
                                    f"no path to ({tx},{ty}): blocked by cuttable tree at ({cx},{cy})"
                                )
                            else:
                                result["message"] = (
                                    f"no path to ({tx},{ty}): blocked by cuttable tree"
                                )
                    self.record_failed_goto(before_map, ax, ay, tx, ty, after)
        if not arrived and not arrived_adjacent and not entered_new_map and not in_battle:
            blocked = blocked_by_object(after, ax, ay, tx, ty)
            if blocked is not None:
                result["blocked_by_object"] = blocked
        elif arrived or arrived_adjacent or entered_new_map:
            pocket_x, pocket_y = (
                (ax, ay) if (arrived or arrived_adjacent) else (start_x, start_y)
            )
            pocket_status = after if (arrived or arrived_adjacent) else start_status
            self.forget_failed_goto(
                before_map, pocket_x, pocket_y, tx, ty, pocket_status
            )
        if (
            not arrived
            and not arrived_adjacent
            and not entered_new_map
            and not result.get("no_path")
        ):
            interrupted = self.goto_interrupt_label(after)
            if interrupted:
                result["interrupted"] = interrupted
        self._world.update_pending_goto(before_map, tx, ty, ax, ay, result)
        return result

    def _travel_snapshot(
        self,
    ) -> tuple[dict[str, Any], dict[str, Any], str | None, bool, str]:
        state = self._env.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        raw_control = status.get("control")
        control = (
            raw_control
            if isinstance(raw_control, str) and raw_control
            else classify_control(dict(pokemon), dict(status))
        )
        in_battle = bool(
            status.get("battle") or pokemon.get("in_battle") or control == "BATTLE"
        )
        raw_text = status.get("screen_text")
        screen_text = raw_text.strip() if isinstance(raw_text, str) else ""
        return status, pokemon, control, in_battle, screen_text

    def _travel_interrupt(
        self,
        pokemon: Mapping[str, Any],
        control: str | None,
        in_battle: bool,
    ) -> str | None:
        if in_battle:
            return "battle"
        if control == "DIALOGUE":
            return "dialogue"
        if control == "MENU":
            return "menu"
        if control is not None and control != "OVERWORLD":
            return control.lower()
        if self._call_text_box_holds_control(dict(pokemon)):
            return "dialogue"
        if self.script_holds_movement(dict(pokemon)):
            return "script"
        return None

    def _check_travel_interrupt(self) -> str | None:
        if self._env.should_stop():
            return "stopped"
        _st, pk, ctrl, bat, _txt = self._travel_snapshot()
        return self._travel_interrupt(pk, ctrl, bat)

    def _current_map_reachability_filter(
        self,
        status: dict[str, Any],
        cur_map: int,
    ) -> Callable[[int, tuple[int, int] | None, dict[str, Any]], bool]:
        walls, hops_map, bounds = self.pathing_walls(status, cur_map)
        if bounds is None:
            return lambda _mid, _pos, _edge: True
        width, height = bounds
        avoid = warp_tiles(status)
        learned = self._world.walls.get(cur_map, set())
        reach_cache: dict[tuple[int, int], set[tuple[int, int]]] = {}
        conn_cache: dict[str, list[tuple[int, int]]] = {}

        def _reachable_from_pos(pos: tuple[int, int]) -> set[tuple[int, int]]:
            cached = reach_cache.get(pos)
            if cached is not None:
                return cached
            found = reachable_tiles(
                pos,
                walls,
                avoid=avoid,
                hops=hops_map,
                bounds=bounds,
            )
            reach_cache[pos] = found
            return found

        def _can_reach(
            map_id: int,
            pos: tuple[int, int] | None,
            edge: dict[str, Any],
        ) -> bool:
            if map_id != cur_map or pos is None:
                return True
            if not (0 <= pos[0] < width and 0 <= pos[1] < height):
                return True
            reachable = _reachable_from_pos(pos)
            if edge["kind"] == "warp":
                return (int(edge["x"]), int(edge["y"])) in reachable
            cardinal = str(edge["direction"])
            fallback = conn_cache.get(cardinal)
            if fallback is None:
                fallback = connection_edge_tiles(status, cardinal, bounds, learned)
                conn_cache[cardinal] = fallback
            recorded = [
                (int(t[0]), int(t[1]))
                for t in (edge.get("tiles") or [])
                if isinstance(t, (list, tuple)) and len(t) >= 2
            ]
            candidates = [
                t for t in recorded if 0 <= t[0] < width and 0 <= t[1] < height
            ] + [t for t in fallback if t not in recorded]
            return any(tile in reachable for tile in candidates)

        return _can_reach

    def _travel_abort_payload(
        self,
        *,
        status: Mapping[str, Any],
        destination: str,
        hops_completed: int,
        planned_route: list[str],
        screen_text: str,
        error: str,
        interrupted_by: str | None = None,
        discovered_maps: list[str] | None = None,
    ) -> dict[str, Any]:
        cur_map_id = status.get("map_id")
        cur_name = str(status.get("map_name") or f"map {cur_map_id}")
        ax, ay = self._position(dict(status))
        payload: dict[str, Any] = {
            "ok": False,
            "arrived": False,
            "current_map": cur_name,
            "destination": destination,
            "hops_completed": hops_completed,
            "planned_route": planned_route,
            "screen_text": screen_text,
            "error": error,
            "position": {
                "x": ax,
                "y": ay,
                "map": cur_map_id,
                "map_name": cur_name,
            },
            "entered_new_map": hops_completed > 0,
            "in_battle": interrupted_by == "battle",
        }
        if interrupted_by is not None:
            payload["interrupted_by"] = interrupted_by
        if discovered_maps is not None:
            payload["discovered_maps"] = discovered_maps
        return payload

    def _connection_candidates(
        self,
        status: dict[str, Any],
        from_map: int,
        cardinal: str,
        recorded_tiles: list[tuple[int, int]],
    ) -> tuple[list[tuple[int, int]], bool]:
        px, py = self._position(status)
        walls, hops_map, bounds = self.pathing_walls(status, from_map)
        if bounds is None:
            ordered = list(recorded_tiles)
            if isinstance(px, int) and isinstance(py, int):
                ordered.sort(
                    key=lambda t: (abs(t[0] - px) + abs(t[1] - py), t[1], t[0])
                )
            return ordered, False
        if not (isinstance(px, int) and isinstance(py, int)):
            return [], True
        avoid = warp_tiles(status)
        learned = self._world.walls.get(from_map, set())
        fallback_edges = connection_edge_tiles(status, cardinal, bounds, learned)
        all_candidates = list(recorded_tiles) + [
            tile for tile in fallback_edges if tile not in recorded_tiles
        ]
        reachable = reachable_tiles(
            (px, py),
            walls,
            avoid=avoid,
            hops=hops_map,
            bounds=bounds,
            extra_points=all_candidates,
        )
        width, height = bounds
        recorded_reachable = [
            tile
            for tile in recorded_tiles
            if 0 <= tile[0] < width and 0 <= tile[1] < height and tile in reachable
        ]
        recorded_reachable.sort(
            key=lambda t: (abs(t[0] - px) + abs(t[1] - py), t[1], t[0])
        )
        seen = set(recorded_reachable)
        fallback_reachable = [
            tile for tile in fallback_edges if tile in reachable and tile not in seen
        ]
        fallback_reachable.sort(
            key=lambda t: (abs(t[0] - px) + abs(t[1] - py), t[1], t[0])
        )
        return recorded_reachable + fallback_reachable, True

    def tool_travel_to(self, destination: str) -> dict[str, Any]:
        status, pokemon, control, in_battle, screen_text = self._travel_snapshot()
        cur_map = status.get("map_id")
        cur_name = str(status.get("map_name") or f"map {cur_map}")
        dest_query = destination.strip() if isinstance(destination, str) else ""

        interrupt = self._travel_interrupt(pokemon, control, in_battle)
        if interrupt == "script" and isinstance(cur_map, int) and dest_query:
            resolved_here = self._world.resolve_discovered_map(dest_query)
            if (
                (resolved_here is not None and resolved_here[0] == cur_map)
                or normalize_map_name(cur_name) == normalize_map_name(dest_query)
            ):
                dst_name = resolved_here[1] if resolved_here is not None else cur_name
                ax, ay = self._position(status)
                return {
                    "ok": True,
                    "arrived": True,
                    "current_map": cur_name,
                    "destination": dst_name,
                    "hops_completed": 0,
                    "planned_route": [cur_name],
                    "position": {
                        "x": ax,
                        "y": ay,
                        "map": cur_map,
                        "map_name": cur_name,
                    },
                    "entered_new_map": False,
                    "in_battle": False,
                }
        if interrupt is not None:
            return self._travel_abort_payload(
                status=status,
                destination=dest_query,
                hops_completed=0,
                planned_route=[],
                screen_text=screen_text,
                interrupted_by=interrupt,
                error=f"cannot travel_to while {interrupt} is active",
            )

        if not isinstance(cur_map, int):
            return self._travel_abort_payload(
                status=status,
                destination=dest_query,
                hops_completed=0,
                planned_route=[],
                screen_text=screen_text,
                error="current map is unknown",
            )

        sx, sy = self._position(status)
        start_pos = (sx, sy) if isinstance(sx, int) and isinstance(sy, int) else None
        can_reach_exit = self._current_map_reachability_filter(status, cur_map)

        reachable_entries = self._world.reachable_discovered_maps(
            cur_map,
            start_pos=start_pos,
            can_reach_exit=can_reach_exit,
        )
        reachable_names = [
            name for mid, name in reachable_entries if mid != cur_map
        ] or [name for _, name in sorted(self._world.discovered_map_names().items())]

        if not dest_query:
            return self._travel_abort_payload(
                status=status,
                destination="",
                hops_completed=0,
                planned_route=[],
                screen_text=screen_text,
                discovered_maps=reachable_names,
                error="destination must be a non-empty discovered map name",
            )

        resolved = self._world.resolve_discovered_map(dest_query)
        if resolved is None:
            if normalize_map_name(cur_name) == normalize_map_name(dest_query):
                resolved = (cur_map, cur_name)
            else:
                return self._travel_abort_payload(
                    status=status,
                    destination=dest_query,
                    hops_completed=0,
                    planned_route=[],
                    screen_text=screen_text,
                    discovered_maps=reachable_names,
                    error=f"destination {dest_query!r} is not in discovered maps",
                )

        dst_map, dst_name = resolved
        if dst_map == cur_map:
            ax, ay = self._position(status)
            return {
                "ok": True,
                "arrived": True,
                "current_map": cur_name,
                "destination": dst_name,
                "hops_completed": 0,
                "planned_route": [cur_name],
                "position": {
                    "x": ax,
                    "y": ay,
                    "map": cur_map,
                    "map_name": cur_name,
                },
                "entered_new_map": False,
                "in_battle": False,
            }

        route = self._world.find_discovered_route(
            cur_map,
            dst_map,
            start_pos=start_pos,
            can_reach_exit=can_reach_exit,
        )
        if route is None:
            topological = self._world.find_discovered_route(cur_map, dst_map)
            if topological is not None:
                return self._travel_abort_payload(
                    status=status,
                    destination=dst_name,
                    hops_completed=0,
                    planned_route=[],
                    screen_text=screen_text,
                    interrupted_by="blocked",
                    discovered_maps=reachable_names,
                    error=f"discovered route from {cur_name} to {dst_name} is currently blocked",
                )
            return self._travel_abort_payload(
                status=status,
                destination=dst_name,
                hops_completed=0,
                planned_route=[],
                screen_text=screen_text,
                discovered_maps=reachable_names,
                error=f"no discovered route from {cur_name} to {dst_name}",
            )

        planned_route = [cur_name] + [str(hop["to_name"]) for hop in route]
        if len(route) > MAX_TRAVEL_HOPS:
            return self._travel_abort_payload(
                status=status,
                destination=dst_name,
                hops_completed=0,
                planned_route=planned_route,
                screen_text=screen_text,
                error=f"discovered route exceeds max hops ({len(route)} > {MAX_TRAVEL_HOPS})",
            )

        hops_completed = 0
        for hop in route:
            if self._env.should_stop():
                st, _pk, _ctrl, _bat, txt = self._travel_snapshot()
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="stopped",
                    error="travel aborted because runner stop was requested",
                )

            st, pk, ctrl, bat, txt = self._travel_snapshot()
            pre_int = self._travel_interrupt(pk, ctrl, bat)
            if pre_int is not None:
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by=pre_int,
                    error=f"travel interrupted by {pre_int}",
                )

            expected_from = int(hop["from_map"])
            expected_to = int(hop["to_map"])
            expected_to_name = str(hop["to_name"])
            if st.get("map_id") != expected_from:
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="unexpected_map",
                    error=f"expected to be on map {expected_from}, currently on {st.get('map_name')} (map {st.get('map_id')})",
                )

            if hop["kind"] == "warp":
                wx, wy = int(hop["x"]), int(hop["y"])
                goto_res = self.tool_goto(
                    wx, wy, interrupt_check=self._check_travel_interrupt
                )
                st, pk, ctrl, bat, txt = self._travel_snapshot()
                if goto_res.get("in_battle") or bat:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by="battle",
                        error="travel interrupted by battle",
                    )
                post_int = self._travel_interrupt(pk, ctrl, bat)
                if post_int is not None:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by=post_int,
                        error=f"travel interrupted by {post_int}",
                    )
                if st.get("map_id") == expected_from and self.warp_in_progress(pk):
                    self._call_wait_warp_settle(expected_from)
                    st, pk, ctrl, bat, txt = self._travel_snapshot()
                    post_int = self._travel_interrupt(pk, ctrl, bat)
                    if post_int is not None:
                        return self._travel_abort_payload(
                            status=st,
                            destination=dst_name,
                            hops_completed=hops_completed,
                            planned_route=planned_route,
                            screen_text=txt,
                            interrupted_by=post_int,
                            error=f"travel interrupted by {post_int}",
                        )
                now_map = st.get("map_id")
                if now_map == expected_to:
                    hops_completed += 1
                    continue
                if now_map != expected_from:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by="unexpected_map",
                        error=f"expected {expected_to_name} (map {expected_to}), landed on {st.get('map_name')} (map {now_map})",
                    )
                reason = str(goto_res.get("interrupted") or "blocked")
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="blocked" if goto_res.get("no_path") else reason,
                    error=f"failed to cross warp ({wx},{wy}) to {expected_to_name}",
                )

            cardinal = str(hop["direction"])
            step_dir = CONNECTION_OUT.get(cardinal)
            if step_dir is None:
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="blocked",
                    error=f"unsupported connection direction: {cardinal}",
                )
            recorded_tiles = [
                (int(t[0]), int(t[1]))
                for t in (hop.get("tiles") or [])
                if isinstance(t, (list, tuple)) and len(t) >= 2
            ]
            candidates, has_bounds = self._connection_candidates(
                st, expected_from, cardinal, recorded_tiles
            )
            if not candidates and has_bounds:
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="blocked",
                    error=f"no reachable {cardinal} crossing tile to {expected_to_name}",
                )

            crossed = False
            attempts = candidates[:MAX_TRAVEL_CONNECTION_ATTEMPTS] if candidates else [None]
            for tile in attempts:
                if tile is not None:
                    cx, cy = tile
                    px, py = self._position(st)
                    if (px, py) != (cx, cy):
                        goto_res = self.tool_goto(
                            cx, cy, interrupt_check=self._check_travel_interrupt
                        )
                        st, pk, ctrl, bat, txt = self._travel_snapshot()
                        if goto_res.get("in_battle") or bat:
                            return self._travel_abort_payload(
                                status=st,
                                destination=dst_name,
                                hops_completed=hops_completed,
                                planned_route=planned_route,
                                screen_text=txt,
                                interrupted_by="battle",
                                error="travel interrupted by battle",
                            )
                        post_int = self._travel_interrupt(pk, ctrl, bat)
                        if post_int is not None:
                            return self._travel_abort_payload(
                                status=st,
                                destination=dst_name,
                                hops_completed=hops_completed,
                                planned_route=planned_route,
                                screen_text=txt,
                                interrupted_by=post_int,
                                error=f"travel interrupted by {post_int}",
                            )
                        now_map = st.get("map_id")
                        if now_map == expected_to:
                            crossed = True
                            break
                        if now_map != expected_from:
                            return self._travel_abort_payload(
                                status=st,
                                destination=dst_name,
                                hops_completed=hops_completed,
                                planned_route=planned_route,
                                screen_text=txt,
                                interrupted_by="unexpected_map",
                                error=f"expected {expected_to_name} (map {expected_to}), landed on {st.get('map_name')} (map {now_map})",
                            )
                        if not goto_res.get("arrived"):
                            if goto_res.get("interrupted"):
                                return self._travel_abort_payload(
                                    status=st,
                                    destination=dst_name,
                                    hops_completed=hops_completed,
                                    planned_route=planned_route,
                                    screen_text=txt,
                                    interrupted_by=str(goto_res["interrupted"]),
                                    error=f"failed to reach {cardinal} crossing tile ({cx},{cy})",
                                )
                            continue

                move_res = self.tool_move(
                    step_dir, 1, interrupt_check=self._check_travel_interrupt
                )
                st, pk, ctrl, bat, txt = self._travel_snapshot()
                if move_res.get("in_battle") or bat:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by="battle",
                        error="travel interrupted by battle",
                    )
                post_int = self._travel_interrupt(pk, ctrl, bat)
                if post_int is not None:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by=post_int,
                        error=f"travel interrupted by {post_int}",
                    )
                now_map = st.get("map_id")
                if now_map == expected_to:
                    crossed = True
                    break
                if now_map != expected_from:
                    return self._travel_abort_payload(
                        status=st,
                        destination=dst_name,
                        hops_completed=hops_completed,
                        planned_route=planned_route,
                        screen_text=txt,
                        interrupted_by="unexpected_map",
                        error=f"expected {expected_to_name} (map {expected_to}), landed on {st.get('map_name')} (map {now_map})",
                    )

            if not crossed:
                return self._travel_abort_payload(
                    status=st,
                    destination=dst_name,
                    hops_completed=hops_completed,
                    planned_route=planned_route,
                    screen_text=txt,
                    interrupted_by="blocked",
                    error=f"failed to cross {cardinal} connection to {expected_to_name}",
                )
            hops_completed += 1

        final_status, _final_pk, _final_ctrl, _final_bat, _final_txt = self._travel_snapshot()
        fx, fy = self._position(final_status)
        final_map_id = final_status.get("map_id")
        final_map_name = str(final_status.get("map_name") or f"map {final_map_id}")
        return {
            "ok": True,
            "arrived": final_map_id == dst_map,
            "current_map": final_map_name,
            "destination": dst_name,
            "hops_completed": hops_completed,
            "planned_route": planned_route,
            "position": {
                "x": fx,
                "y": fy,
                "map": final_map_id,
                "map_name": final_map_name,
            },
            "entered_new_map": hops_completed > 0,
            "in_battle": False,
        }

    def nav_result(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        """Multi-map labels when ROM geography is present. Cached per pose/walls."""
        if not self._env.rom_oracle_nav():
            return None
        geography = status.get("geography")
        map_id = status.get("map_id")
        if (
            not isinstance(geography, dict)
            or not isinstance(map_id, int)
            or not isinstance(x, int)
            or not isinstance(y, int)
        ):
            return None
        walls, hops, bounds = self.pathing_walls(status, map_id)
        if bounds is None:
            return None
        terrain, _hops, _bounds = self._call_collision_constraints(status)
        learned = self._world.walls.get(map_id, set())
        static_walls = set(learned) | terrain
        occupied = occupied_object_tiles(status) or set()
        walls |= sprite_occupied_edges(occupied)
        key = (
            map_id,
            x,
            y,
            frozenset(walls),
            frozenset(hops.items()),
            bounds,
            frozenset(occupied),
            frozenset(learned),
            len(geography.get("maps") or {}),
        )
        if self.nav_cache_key == key and self.nav_cache is not None:
            return self.nav_cache
        crossings = None
        collision = status.get("collision")
        raw_crossings = (
            collision.get("crossings") if isinstance(collision, dict) else None
        )
        if isinstance(raw_crossings, dict):
            crossings = {
                direction: [
                    (int(tile[0]), int(tile[1]))
                    for tile in (tiles or [])
                    if isinstance(tile, (list, tuple)) and len(tile) >= 2
                ]
                for direction, tiles in raw_crossings.items()
            }
        blocked = {tile for tile in occupied if tile not in {(x, y)}}
        result = query_reachability(
            geography,
            map_id=map_id,
            x=x,
            y=y,
            live_walls=walls,
            live_hops=hops,
            live_bounds=bounds,
            live_exits=list(status.get("exits") or []),
            live_connections=dict(status.get("connections") or {}),
            live_crossings=crossings,
            static_walls=static_walls if static_walls != walls else None,
            blocked_tiles=blocked if static_walls != walls else None,
            learned_walls=learned,
        )
        self.nav_cache_key = key
        self.nav_cache = result
        return result

    def reachability_event(
        self, status: dict[str, Any], x: Any, y: Any, nav: dict[str, Any]
    ) -> dict[str, Any]:
        return reachability_event(status, x, y, nav)

    def goto_via_door(
        self, status: dict[str, Any], x: Any, y: Any, tx: int, ty: int
    ) -> dict[str, Any] | None:
        nav = self.nav_result(status, x, y)
        if nav is None:
            return None
        return door_for_tile(nav, tx, ty)

    def outside_entry(self, map_id: Any) -> tuple[int, int, int] | None:
        return outside_entry(self._env.map_transitions(), map_id)

    def current_reachable_state(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> tuple[set[tuple[int, int]], bool] | None:
        if not (isinstance(x, int) and isinstance(y, int)):
            return None
        map_id = status.get("map_id")
        walls, hops, bounds = self.pathing_walls(status, map_id)
        if bounds is None:
            return None
        warps = warp_tiles(status)
        key = (
            map_id,
            x,
            y,
            frozenset(walls),
            frozenset(hops.items()),
            bounds,
            warps,
            self._reach_max_nodes,
        )
        if self._reach_cache_key == key and self._reach_cache is not None:
            return self._reach_cache
        complete_flag: list[bool] = []
        found = reachable_tiles(
            (x, y),
            walls,
            avoid=warps,
            hops=hops,
            bounds=bounds,
            max_nodes=self._reach_max_nodes,
            complete_out=complete_flag,
        )
        result = (found, bool(complete_flag and complete_flag[0]))
        self._reach_cache_key = key
        self._reach_cache = result
        return result

    def current_reachable_tiles(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> set[tuple[int, int]] | None:
        state = self.current_reachable_state(status, x, y)
        return state[0] if state is not None else None

    def observe_current_component(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        *,
        pokemon: Mapping[str, Any] | None = None,
        check_warp: bool = True,
    ) -> bool:
        if status.get("game_started") is False or status.get("battle"):
            return False
        map_id = status.get("map_id")
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return False
        exits = status.get("exits") or []
        conns = status.get("connections") or {}
        if not exits and not conns:
            return False
        if not isinstance(status.get("collision"), dict):
            return False
        if pokemon is not None:
            if warp_in_progress(pokemon):
                return False
        elif check_warp and self.warp_in_progress():
            return False
        state = self.current_reachable_state(status, x, y)
        if state is None:
            return False
        directed_reachable, directed_complete = state
        walls, hops, bounds = self.pathing_walls(status, map_id)
        if bounds is None:
            return False
        learned = self._world.walls.get(map_id, set())
        conn_edges: dict[str, list[tuple[int, int]]] = {}
        if isinstance(conns, Mapping) and conns:
            for direction in conns:
                if not isinstance(direction, str):
                    continue
                cardinal = direction.strip().lower()
                if cardinal in OPPOSITE_CARDINAL:
                    conn_edges[cardinal] = connection_edge_tiles(
                        status, cardinal, bounds, learned
                    )

        def _collect(tiles_set: set[tuple[int, int]]) -> tuple[set[tuple[int, int]], set[str]]:
            w_set: set[tuple[int, int]] = set()
            for exit_tile in exits:
                if not isinstance(exit_tile, dict):
                    continue
                ex, ey = exit_tile.get("x"), exit_tile.get("y")
                if isinstance(ex, int) and isinstance(ey, int) and (ex, ey) in tiles_set:
                    w_set.add((ex, ey))
            c_set = {
                cardinal
                for cardinal, edge_tiles in conn_edges.items()
                if any(tile in tiles_set for tile in edge_tiles)
            }
            return w_set, c_set

        if hops:
            undirected_walls = walls | {f"{hx},{hy},{d}" for hx, hy, d in hops}
            undirected_flag: list[bool] = []
            undirected_reachable = reachable_tiles(
                (x, y),
                undirected_walls,
                avoid=warp_tiles(status),
                hops={},
                bounds=bounds,
                max_nodes=self._reach_max_nodes,
                complete_out=undirected_flag,
            )
            undirected_complete = bool(undirected_flag and undirected_flag[0])
            undirected_warps, undirected_conns = _collect(undirected_reachable)
            directed_warps, directed_conns = _collect(directed_reachable)
            one_way_tokens: set[ComponentToken] = {
                ("warp", wx, wy) for wx, wy in (directed_warps - undirected_warps)
            }
            one_way_tokens.update(
                ("conn", cardinal) for cardinal in (directed_conns - undirected_conns)
            )
            complete = undirected_complete and directed_complete
        else:
            undirected_warps, undirected_conns = _collect(directed_reachable)
            one_way_tokens = set()
            complete = directed_complete

        if not undirected_warps and not undirected_conns:
            return False
        return self._world.record_component(
            map_id,
            warps=undirected_warps,
            connections=undirected_conns,
            one_way_tokens=one_way_tokens,
            complete=complete,
        )

    def format_exits(
        self, status: dict[str, Any], x: Any, y: Any, exits: list[dict[str, Any]]
    ) -> list[str]:
        """Append whether goto can reach each exit tile from here."""
        reachable: set[tuple[int, int]] | None = None
        unbounded_reach: dict[tuple[int, int], bool] | None = None
        oracle_nav = self._env.rom_oracle_nav()
        exit_cap = MAX_DISPLAY_EXITS if oracle_nav else EVAL_MAX_DISPLAY_EXITS
        nav = self.nav_result(status, x, y)
        if nav is None and isinstance(x, int) and isinstance(y, int):
            reachable = self.current_reachable_tiles(status, x, y)
            if reachable is None:
                walls, hops, _bounds = self.pathing_walls(status, status.get("map_id"))
                warps = warp_tiles(status)
                unbounded_reach = {}
                check_pool = exits if not oracle_nav else exits[:exit_cap]
                for exit_tile in check_pool:
                    ex, ey = exit_tile.get("x"), exit_tile.get("y")
                    if isinstance(ex, int) and isinstance(ey, int):
                        unbounded_reach[(ex, ey)] = (ex, ey) in reachable_tiles(
                            (x, y),
                            walls,
                            avoid=warps,
                            hops=hops,
                            bounds=None,
                            extra_points=((ex, ey),),
                        )
        if not oracle_nav and (reachable is not None or unbounded_reach is not None):
            def _exit_sort_key(exit_tile: dict[str, Any]) -> int:
                ex, ey = exit_tile.get("x"), exit_tile.get("y")
                if not (isinstance(ex, int) and isinstance(ey, int)):
                    return 1
                if reachable is not None:
                    return 0 if (ex, ey) in reachable else 1
                return 0 if (unbounded_reach or {}).get((ex, ey)) else 1

            selected_exits = sorted(exits, key=_exit_sort_key)[:exit_cap]
        else:
            selected_exits = exits[:exit_cap]
        parts: list[str] = []
        suppress_untaken = self._env.objective_targets_current_map(status)
        map_id = status.get("map_id")
        cut_tree_first_trees: (
            dict[tuple[int, int], tuple[tuple[int, int, int, int], tuple[int, int] | None]]
            | None
        ) = None
        if (
            not oracle_nav
            and nav is None
            and reachable is not None
            and any(
                isinstance(exit_tile.get("x"), int)
                and isinstance(exit_tile.get("y"), int)
                and (exit_tile["x"], exit_tile["y"]) not in reachable
                for exit_tile in selected_exits
            )
        ):
            cut_tree_first_trees = self._cut_tree_cleared_first_trees(
                status, map_id, x, y
            )
        geography = status.get("geography") if oracle_nav else None
        entry = self.outside_entry(map_id) if oracle_nav else None
        for exit_tile in selected_exits:
            ex, ey = exit_tile.get("x"), exit_tile.get("y")
            described = None
            learned = (
                self._world.warps.get(f"{map_id},{ex},{ey}")
                if isinstance(map_id, int)
                and isinstance(ex, int)
                and isinstance(ey, int)
                else None
            )
            if oracle_nav:
                dest = exit_tile["to"]
                if (
                    dest == "outside"
                    and not learned
                    and isinstance(geography, dict)
                    and isinstance(map_id, int)
                    and isinstance(ex, int)
                    and isinstance(ey, int)
                ):
                    described = describe_outside_warp(
                        geography, map_id=map_id, x=ex, y=ey, entry=entry
                    )
                    dest = format_outside_warp(described)
            elif learned:
                dest = str(learned.get("name") or f"map {learned.get('map_id')}")
            else:
                dest = "unknown"
            item = f"({exit_tile['x']},{exit_tile['y']}) -> {dest}"
            if isinstance(ex, int) and isinstance(ey, int):
                if nav is not None and (ex, ey) in (nav.get("exits") or {}):
                    item += format_label(nav["exits"][(ex, ey)])
                elif reachable is not None:
                    if (ex, ey) in reachable:
                        item += " reachable"
                    elif (
                        cut_tree_first_trees is not None
                        and (ex, ey) in cut_tree_first_trees
                    ):
                        blocking_tree = cut_tree_first_trees[(ex, ey)][1]
                        if blocking_tree is not None:
                            cx, cy = blocking_tree
                            item += (
                                f" not reachable from here "
                                f"(behind cuttable tree at ({cx},{cy}))"
                            )
                        else:
                            item += " not reachable from here (behind cuttable tree)"
                    else:
                        item += " not reachable from here"
                elif unbounded_reach is not None:
                    item += (
                        " reachable"
                        if unbounded_reach.get((ex, ey))
                        else " not reachable from here"
                    )
                item += self.failed_goto_tag(status, x, y, ex, ey)
                item += self._world.warp_memory_tag(
                    map_id, ex, ey, suppress_untaken=suppress_untaken
                )
                if not oracle_nav:
                    item += self._world.branch_untried_tag(map_id, ex, ey)
                from_there = (described or {}).get("from_there") if described else ""
                if from_there:
                    item += f"; from there: {from_there}"
            parts.append(item)
        return parts

    def _is_settled_overworld_for_area_exits(
        self,
        status: Mapping[str, Any],
        pokemon: Mapping[str, Any],
    ) -> bool:
        if status.get("game_started") is False:
            return False
        if status.get("battle") or bool(pokemon.get("in_battle")):
            return False
        if status.get("menu") is not None:
            return False
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text.strip():
            return False
        ctrl = status.get("control")
        if not isinstance(ctrl, str) or not ctrl:
            ctrl = classify_control(dict(pokemon), dict(status))
        if ctrl is not None and ctrl not in {"OVERWORLD", "FREE"}:
            return False
        if text_box_holds_control(pokemon):
            return False
        if warp_in_progress(pokemon) or self.script_holds_movement(dict(pokemon)):
            return False
        return True

    def format_area_exits(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        exits: list[dict[str, Any]],
        conns: dict[str, str],
    ) -> str:
        if not exits or self.nav_result(status, x, y) is not None:
            return ""
        pokemon = self._pokemon_labels(None)
        if not self._is_settled_overworld_for_area_exits(status, pokemon):
            return ""
        reachable = self.current_reachable_tiles(status, x, y)
        if reachable is None:
            return ""
        map_id = status.get("map_id")
        live_walls, live_hops, bounds = self.pathing_walls(status, map_id)
        if conns and bounds is not None:
            learned_walls = (
                self._world.walls.get(map_id, set())
                if isinstance(map_id, int)
                else set()
            )
            for direction in conns:
                tiles = connection_edge_tiles(
                    status, direction, bounds, learned_walls
                )
                if any(tile in reachable for tile in tiles):
                    return ""
        seen_coords: set[tuple[int, int]] = set()
        reachable_exits: list[tuple[int, int]] = []
        unreachable_exits: list[tuple[int, int]] = []
        for exit_tile in exits:
            ex, ey = exit_tile.get("x"), exit_tile.get("y")
            if not (isinstance(ex, int) and isinstance(ey, int)):
                continue
            coord = (ex, ey)
            if coord in seen_coords:
                continue
            seen_coords.add(coord)
            if coord in reachable:
                reachable_exits.append(coord)
            else:
                unreachable_exits.append(coord)
        if len(reachable_exits) > 1:
            return ""
        if (
            bounds is not None
            and isinstance(x, int)
            and isinstance(y, int)
            and (unreachable_exits or conns)
        ):
            cut_trees = cut_tree_tiles(status)
            learned_walls = (
                self._world.walls.get(map_id, set())
                if isinstance(map_id, int)
                else set()
            )
            object_walls = self.object_blocker_edges(status, map_id, live_hops)
            if cut_trees or learned_walls or object_walls:
                static_walls, static_hops, static_bounds = collision_constraints(
                    status, ignore_cut_trees=True
                )
                if static_bounds is not None and (
                    static_walls != live_walls
                    or static_hops != live_hops
                    or bool(cut_trees)
                ):
                    static_reachable = reachable_tiles(
                        (x, y),
                        static_walls,
                        avoid=warp_tiles(status),
                        hops=static_hops,
                        bounds=static_bounds,
                    )
                    if conns:
                        for direction in conns:
                            static_conn_tiles = connection_edge_tiles(
                                status,
                                direction,
                                static_bounds,
                                None,
                                ignore_cut_trees=True,
                            )
                            if any(
                                tile in static_reachable for tile in static_conn_tiles
                            ):
                                return ""
                    if any(coord in static_reachable for coord in unreachable_exits):
                        return ""
        n_unreach = len(unreachable_exits)
        noun = "exit" if n_unreach == 1 else "exits"
        verb = "is" if n_unreach == 1 else "are"
        if not reachable_exits:
            if n_unreach == 0:
                return ""
            return (
                f"AREA EXITS: 0 reachable exits from here; {n_unreach} other "
                f"{noun} on this map {verb} in disconnected areas."
            )
        rx, ry = reachable_exits[0]
        learned = (
            self._world.warps.get(f"{map_id},{rx},{ry}")
            if isinstance(map_id, int)
            else None
        )
        if learned is None:
            return ""
        dst_name = str(learned.get("name") or f"map {learned.get('map_id')}")
        if learned.get("inferred_return"):
            desc = (
                f"leads back to {dst_name} ({learned['x']},{learned['y']}); "
                "arrived from here"
            )
        else:
            desc = f"used, leads to {dst_name} ({learned['x']},{learned['y']})"
        if n_unreach > 0:
            return (
                f"AREA EXITS: only 1 reachable exit from here: ({rx},{ry}) "
                f"({desc}); {n_unreach} other {noun} on this map {verb} in "
                "disconnected areas."
            )
        return (
            f"AREA EXITS: only 1 reachable exit from here: ({rx},{ry}) "
            f"({desc}); no other reachable exits or connections."
        )

    def format_connections(
        self, status: dict[str, Any], x: Any, y: Any, conns: dict[str, str]
    ) -> list[str]:
        """Keep listed connection order; tag whether any walkable edge tile is reachable."""
        reachable: set[tuple[int, int]] | None = None
        edge_tiles: dict[str, list[tuple[int, int]]] = {}
        nav = self.nav_result(status, x, y)
        if nav is None and isinstance(x, int) and isinstance(y, int):
            map_id = status.get("map_id")
            _walls, _hops, bounds = self.pathing_walls(status, map_id)
            if bounds is not None:
                learned = (
                    self._world.walls.get(map_id, set())
                    if isinstance(map_id, int)
                    else set()
                )
                for direction in conns:
                    edge_tiles[direction] = connection_edge_tiles(
                        status, direction, bounds, learned
                    )
                reachable = self.current_reachable_tiles(status, x, y)
        parts: list[str] = []
        oracle_nav = self._env.rom_oracle_nav()
        map_id = status.get("map_id")
        for direction, name in conns.items():
            if oracle_nav:
                shown_name = name
            else:
                discovered = self._world.discovered_connection_name(map_id, direction)
                shown_name = discovered if discovered is not None else "unknown"
            item = f"{direction} -> {shown_name}"
            if nav is not None and direction in (nav.get("connections") or {}):
                item += format_label(nav["connections"][direction], connection=True)
            elif reachable is not None:
                tiles = edge_tiles.get(direction) or []
                reach_tiles = [tile for tile in tiles if tile in reachable]
                if reach_tiles:
                    if not oracle_nav and isinstance(x, int) and isinstance(y, int):
                        cx, cy = min(
                            reach_tiles,
                            key=lambda tile: (
                                abs(tile[0] - x) + abs(tile[1] - y),
                                tile[0],
                                tile[1],
                            ),
                        )
                        item += f" (reachable at ({cx},{cy}))"
                    else:
                        item += " (reachable)"
                else:
                    item += " (not reachable from here)"
            parts.append(item)
        return parts

    def format_tall_grass(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        if status.get("game_started") is False or status.get("battle"):
            return ""
        pokemon = self._pokemon_labels(None)
        if pokemon.get("in_battle"):
            return ""
        grass = tall_grass_tiles(status)
        if not grass:
            return ""
        reachable = self.current_reachable_tiles(status, x, y)
        return format_tall_grass_line(grass, x, y, reachable)

    def format_explored(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> list[str]:
        """Factual coverage of tiles reachable from here. No routing advice."""
        map_id = status.get("map_id")
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return []
        walls, hops, bounds = self.pathing_walls(status, map_id)
        if bounds is None:
            return []
        warps = warp_tiles(status)
        reachable = self.current_reachable_tiles(status, x, y)
        if not reachable:
            return []
        visited = set(self._world.tiles.get(map_id, ()))
        visited.add((x, y))
        visited.update(self._world.used_warp_sources(map_id))
        stood = len(visited & reachable)
        lines = [
            f"EXPLORED: you have stood on {stood} of {len(reachable)} tiles you can reach on this map"
        ]
        edges = unexplored_edges(
            reachable,
            visited,
            (x, y),
            walls,
            hops=hops,
            bounds=bounds,
            avoid=warps,
        )
        if edges:
            listed = ", ".join(f"({ex},{ey})" for ex, ey in edges)
            lines.append(f"UNEXPLORED EDGES: {listed}")
        return lines


__all__ = [
    "BIT_TRAINER_BATTLE",
    "EVAL_MAX_DISPLAY_EXITS",
    "MAX_DISPLAY_EXITS",
    "MAX_TRAVEL_CONNECTION_ATTEMPTS",
    "MAX_TRAVEL_HOPS",
    "MAX_WARP_SETTLE_POLLS",
    "MOVE_SETTLE_FRAMES",
    "NavigationController",
    "NavigationEnv",
    "TURN_FRAMES",
    "WARP_SETTLE_POLL_FRAMES",
    "WARP_SETTLE_STABLE_READS",
    "WARP_SETTLE_STABLE_READS_NO_FLAGS",
    "has_warp_control_labels",
    "script_holds_movement",
    "text_box_holds_control",
    "warp_in_progress",
]
