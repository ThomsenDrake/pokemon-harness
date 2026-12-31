"""Cross-map route-loop detection and overworld hover-loop circuit breaker."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

MAX_RECENT_ACTIONS = 20
UNCHANGED_MAP_STALL_TURNS = 6
CIRCUIT_BREAKER_PREFIX = "CIRCUIT BREAKER:"
CIRCUIT_BREAKER_NEIGHBORHOOD = 2
CIRCUIT_BREAKER_IDLE_TURNS = 24
ROUTE_LOOP_PREFIX = "ROUTE LOOP:"
ROUTE_LOOP_HISTORY = 40
ROUTE_LOOP_WINDOW = 30
ROUTE_LOOP_PINGPONG_TRIPS = 3
ROUTE_LOOP_CYCLE_MIN = 2
ROUTE_LOOP_CYCLE_MAX = 6
ROUTE_LOOP_CYCLE_REPEATS = 3
ROUTE_LOOP_IDLE_TURNS = 24
LEGACY_BREAKER_AT = re.compile(
    r"at \((\d+),(\d+)\)(?: on (.+?) for many turns)?"
)


def parse_map_transitions(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    parsed: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        keys = ("from_map", "from_x", "from_y", "to_map", "to_x", "to_y")
        if not all(isinstance(item.get(key), int) for key in keys):
            continue
        turn = item.get("turn")
        tick = item.get("tick")
        epoch = item.get("epoch")
        parsed.append(
            {
                "from_map": item["from_map"],
                "from_x": item["from_x"],
                "from_y": item["from_y"],
                "to_map": item["to_map"],
                "to_x": item["to_x"],
                "to_y": item["to_y"],
                "turn": turn if isinstance(turn, int) and turn >= 0 else 0,
                "tick": tick if isinstance(tick, int) and tick >= 0 else 0,
                "epoch": epoch if isinstance(epoch, int) and epoch >= 0 else 0,
            }
        )
    return parsed[-ROUTE_LOOP_HISTORY:]


def parse_route_loop_note(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    line = raw.get("line")
    maps = raw.get("maps")
    if not isinstance(line, str) or not line.startswith(ROUTE_LOOP_PREFIX):
        return None
    if not isinstance(maps, list) or not maps:
        return None
    parsed_maps = [m for m in maps if isinstance(m, int)]
    if not parsed_maps:
        return None
    idle = raw.get("idle")
    count = raw.get("count")
    return {
        "line": line[:240],
        "maps": parsed_maps,
        "count": count if isinstance(count, int) and count > 0 else 1,
        "idle": idle if isinstance(idle, int) and idle >= 0 else 0,
    }


def segment_clean(segment: list[dict[str, Any]], route_epoch: int) -> bool:
    if not segment:
        return False
    return all(item.get("epoch") == route_epoch for item in segment)


def turn_span(segment: list[dict[str, Any]]) -> int:
    first = int(segment[0].get("turn") or 0)
    last = int(segment[-1].get("turn") or 0)
    span = last - first
    return span if span > 0 else len(segment)


RouteProgressSignature = tuple[
    tuple[tuple[str, int], ...] | None,
    tuple[str, ...] | None,
    tuple[str, ...],
    tuple[str, ...],
]

MapStallProgressSignature = tuple[
    int,
    RouteProgressSignature,
    int | None,
    tuple[tuple[Any, ...], ...],
    str,
    tuple[tuple[str, str], ...],
    tuple[int, int, int],
]


def _map_stall_progress_signature(
    map_id: int,
    status: Mapping[str, Any],
    world_counts: tuple[int, int, int],
    prev: MapStallProgressSignature | None = None,
) -> MapStallProgressSignature:
    prev_route = prev[1] if prev is not None else None
    route_sig = _route_progress_signature(status, prev=prev_route)
    raw_money = status.get("money")
    money = (
        raw_money
        if isinstance(raw_money, int) and not isinstance(raw_money, bool)
        else None
    )
    party_rows: list[tuple[Any, ...]] = []
    raw_party = status.get("party")
    if isinstance(raw_party, list):
        for mon in raw_party:
            if not isinstance(mon, Mapping):
                continue
            moves_raw = mon.get("moves")
            moves_sig = (
                tuple(
                    (m.get("slot"), m.get("name"), m.get("pp"))
                    for m in moves_raw
                    if isinstance(m, Mapping)
                )
                if isinstance(moves_raw, list)
                else ()
            )
            party_rows.append(
                (
                    mon.get("slot"),
                    mon.get("species") or mon.get("nickname"),
                    mon.get("level"),
                    mon.get("hp"),
                    mon.get("max_hp"),
                    mon.get("status"),
                    moves_sig,
                )
            )
    raw_bits = status.get("event_bits")
    event_bits = raw_bits if isinstance(raw_bits, str) else ""
    raw_story = status.get("story")
    story_sig = (
        tuple(sorted((str(k), str(v)) for k, v in raw_story.items()))
        if isinstance(raw_story, Mapping)
        else ()
    )
    return (
        map_id,
        route_sig,
        money,
        tuple(party_rows),
        event_bits,
        story_sig,
        world_counts,
    )


def _route_progress_signature(
    status: Mapping[str, Any],
    prev: RouteProgressSignature | None = None,
) -> RouteProgressSignature:
    if status.get("bag_readable") is False:
        bag_tuple: tuple[tuple[str, int], ...] | None = prev[0] if prev is not None else None
        bag_keys_tuple: tuple[str, ...] | None = prev[1] if prev is not None else None
    else:
        bag_counts: dict[str, int] = {}
        bag_keys: set[str] = set()
        raw_bag = status.get("bag")
        if isinstance(raw_bag, list):
            for item in raw_bag:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if not isinstance(name, str) or not name:
                    continue
                qty = item.get("quantity")
                bag_counts[name] = bag_counts.get(name, 0) + (
                    qty if isinstance(qty, int) else 1
                )
                if item.get("key_item"):
                    bag_keys.add(name)
        bag_tuple = tuple(sorted(bag_counts.items()))
        bag_keys_tuple = tuple(sorted(bag_keys))
    raw_keys = status.get("key_items")
    status_keys = (
        tuple(sorted(entry for entry in raw_keys if isinstance(entry, str) and entry))
        if isinstance(raw_keys, list)
        else ()
    )
    raw_badges = status.get("badges")
    badges = (
        tuple(sorted(entry for entry in raw_badges if isinstance(entry, str) and entry))
        if isinstance(raw_badges, list)
        else ()
    )
    return bag_tuple, bag_keys_tuple, status_keys, badges


def _route_progress_advanced(
    prev: RouteProgressSignature,
    curr: RouteProgressSignature,
) -> bool:
    if prev == curr:
        return False
    prev_bag, prev_bag_keys, prev_status_keys, prev_badges = prev
    curr_bag, curr_bag_keys, curr_status_keys, curr_badges = curr
    if curr_status_keys != prev_status_keys:
        return True
    if set(curr_badges) - set(prev_badges):
        return True
    if prev_bag_keys is not None and curr_bag_keys is not None:
        if curr_bag_keys != prev_bag_keys:
            return True
    if prev_bag is not None and curr_bag is not None:
        prev_map = dict(prev_bag)
        if any(qty > prev_map.get(name, 0) for name, qty in curr_bag):
            return True
    return False


def detect_pingpong(
    window: list[dict[str, Any]], route_epoch: int
) -> dict[str, Any] | None:
    clean_tail: list[dict[str, Any]] = []
    for item in reversed(window):
        if item.get("epoch") != route_epoch:
            break
        clean_tail.append(item)
    clean_tail.reverse()
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for item in clean_tail:
        a, b = item["from_map"], item["to_map"]
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        groups.setdefault(key, []).append(item)
    best: dict[str, Any] | None = None
    for (lo, hi), items in groups.items():
        forward = [item for item in items if item["from_map"] == lo]
        back = [item for item in items if item["from_map"] == hi]
        trips = min(len(forward), len(back))
        if trips < ROUTE_LOOP_PINGPONG_TRIPS:
            continue
        forward_tiles = {(item["from_x"], item["from_y"]) for item in forward}
        back_tiles = {(item["from_x"], item["from_y"]) for item in back}
        via = ""
        if len(forward_tiles) == 1 and len(back_tiles) == 1:
            fx, fy = next(iter(forward_tiles))
            bx, by = next(iter(back_tiles))
            via = f" via ({fx},{fy})/({bx},{by})"
        span = turn_span(items)
        line = (
            f"{ROUTE_LOOP_PREFIX} visited maps {lo}<->{hi}{via} "
            f"{trips} times in last {span} turns; no new tiles or exits "
            f"found during it."
        )
        candidate = {
            "line": line,
            "maps": [lo, hi],
            "count": trips,
            "idle": 0,
        }
        if best is None or trips > int(best["count"]):
            best = candidate
    return best


def detect_cycle(
    window: list[dict[str, Any]], route_epoch: int
) -> dict[str, Any] | None:
    for period in range(ROUTE_LOOP_CYCLE_MIN, ROUTE_LOOP_CYCLE_MAX + 1):
        max_repeats = len(window) // period
        if max_repeats < ROUTE_LOOP_CYCLE_REPEATS:
            continue
        for repeats in range(max_repeats, ROUTE_LOOP_CYCLE_REPEATS - 1, -1):
            tail = window[-(period * repeats) :]
            pattern = [
                (item["from_map"], item["to_map"]) for item in tail[:period]
            ]
            if len(set(pattern)) < 2:
                continue
            if any(
                (item["from_map"], item["to_map"]) != pattern[index % period]
                for index, item in enumerate(tail)
            ):
                continue
            if not segment_clean(tail, route_epoch):
                continue
            maps: list[int] = [pattern[0][0]]
            for _src, dst in pattern:
                maps.append(dst)
            seq = ">".join(str(map_id) for map_id in maps)
            span = turn_span(tail)
            unique_maps: list[int] = []
            for map_id in maps:
                if map_id not in unique_maps:
                    unique_maps.append(map_id)
            line = (
                f"{ROUTE_LOOP_PREFIX} visited maps {seq} repeated {repeats} "
                f"times in last {span} turns; no new tiles or exits found "
                f"during it."
            )
            return {
                "line": line,
                "maps": unique_maps,
                "count": repeats,
                "idle": 0,
            }
    return None


def detect_route_loop(
    transitions: list[dict[str, Any]],
    route_epoch: int,
    map_id: int | None = None,
) -> dict[str, Any] | None:
    window = transitions[-ROUTE_LOOP_WINDOW:]
    pingpong = detect_pingpong(window, route_epoch)
    cycle = detect_cycle(window, route_epoch)
    chosen: dict[str, Any] | None = None
    for candidate in (pingpong, cycle):
        if candidate is None:
            continue
        maps = candidate.get("maps") or []
        if isinstance(map_id, int) and map_id not in maps:
            continue
        if chosen is None or len(maps) > len(chosen.get("maps") or []):
            chosen = candidate
    return chosen


def parse_circuit_breaker(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    x, y = raw.get("x"), raw.get("y")
    if not (isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0):
        return None
    map_id = raw.get("map_id")
    if map_id is not None and not isinstance(map_id, int):
        return None
    tx, ty = raw.get("tx"), raw.get("ty")
    if tx is not None and not isinstance(tx, int):
        tx = None
    if ty is not None and not isinstance(ty, int):
        ty = None
    action = raw.get("action")
    if not isinstance(action, str) or not action.strip():
        action = "repeated overworld actions"
    count = raw.get("count")
    if not isinstance(count, int) or count < 1:
        count = 1
    idle = raw.get("idle")
    if not isinstance(idle, int) or idle < 0:
        idle = 0
    map_name = raw.get("map_name")
    return {
        "map_id": map_id if isinstance(map_id, int) else None,
        "map_name": map_name if isinstance(map_name, str) and map_name else None,
        "x": x,
        "y": y,
        "tx": tx if isinstance(tx, int) and tx >= 0 else None,
        "ty": ty if isinstance(ty, int) and ty >= 0 else None,
        "action": action.strip()[:160],
        "count": count,
        "idle": idle,
    }


def parse_legacy_breaker_line(line: str) -> dict[str, Any] | None:
    match = LEGACY_BREAKER_AT.search(line)
    if match is None:
        return None
    map_name = match.group(3).strip() if match.group(3) else None
    return {
        "map_id": None,
        "map_name": map_name,
        "x": int(match.group(1)),
        "y": int(match.group(2)),
        "tx": None,
        "ty": None,
        "action": "repeated overworld actions",
        "count": 10,
        "idle": 0,
    }


def breaker_map_matches(
    breaker: Mapping[str, Any], map_id: Any, map_name: Any
) -> bool:
    recorded_id = breaker.get("map_id")
    if isinstance(recorded_id, int) and isinstance(map_id, int):
        return recorded_id == map_id
    recorded_name = breaker.get("map_name")
    if isinstance(recorded_name, str) and recorded_name and isinstance(map_name, str):
        return recorded_name == map_name
    return True


def breaker_in_neighborhood(
    breaker: Mapping[str, Any], x: Any, y: Any
) -> bool:
    if not (isinstance(x, int) and isinstance(y, int)):
        return True
    return (
        abs(x - int(breaker["x"])) + abs(y - int(breaker["y"]))
        <= CIRCUIT_BREAKER_NEIGHBORHOOD
    )


def format_circuit_breaker_line(breaker: Mapping[str, Any]) -> str:
    place = (
        f"map {breaker['map_id']}"
        if isinstance(breaker.get("map_id"), int)
        else (breaker.get("map_name") or "unknown map")
    )
    line = f"{CIRCUIT_BREAKER_PREFIX} {place} ({breaker['x']},{breaker['y']})"
    if isinstance(breaker.get("tx"), int) and isinstance(breaker.get("ty"), int):
        line += f" target ({breaker['tx']},{breaker['ty']})"
    action = breaker.get("action") or "repeated overworld actions"
    count = int(breaker.get("count") or 1)
    return f"{line} | action: {action} | count: {count}"


@dataclass
class DiagnosticsEnv:
    state: Callable[[], dict[str, Any]] = lambda: {}
    status: Callable[[], dict[str, Any]] = lambda: {}
    position: Callable[[dict[str, Any]], tuple[Any, Any]] = lambda _status: (None, None)
    turn_counter: Callable[[], int] = lambda: 0
    script_holds_movement: Callable[[dict[str, Any] | None], bool] = lambda _pokemon=None: False
    text_box_holds_control: Callable[[dict[str, Any] | None], bool] = lambda _pokemon=None: False
    warp_in_progress: Callable[[dict[str, Any] | None], bool] = lambda _pokemon=None: False
    history_action_summary: Callable[[list[dict[str, Any]]], str] = lambda _actions: ""
    current_objective_key: Callable[[dict[str, Any] | None], str] = lambda _status=None: "goal"
    last_completed_objective: Callable[[], str] = lambda: ""
    reached_milestones: Callable[[], list[str]] = lambda: []
    archived_note_count: Callable[[], int] = lambda: 0
    guidance_mode: Callable[[], str] = lambda: "walkthrough"
    migrate_legacy_notes: Callable[[], list[str]] = lambda: []
    on_breaker_commit: Callable[[dict[str, Any] | None, str], None] | None = None
    emit: Callable[[str, dict[str, Any]], None] = lambda _kind, _payload: None
    on_dirty: Callable[[], None] = lambda: None
    world_state_counts: Callable[[Any], tuple[int, int, int]] = (
        lambda _map_id: (0, 0, 0)
    )
    nearby_untried_exits: Callable[[Mapping[str, Any], Any, Any], list[str]] = (
        lambda _status, _x, _y: []
    )


class LoopDiagnostics:
    def __init__(self, env: DiagnosticsEnv | None = None) -> None:
        self._env = env if env is not None else DiagnosticsEnv()
        self.recent_actions: list[str] = []
        self.breaker_evidence: str = ""
        self.circuit_breaker_note: dict[str, Any] | None = None
        self.last_tool: dict[str, Any] | None = None
        self.recent_positions: list[tuple[Any, Any, Any]] = []
        self.loop_streak: int = 0
        self.map_transitions: list[dict[str, Any]] = []
        self.route_loop_note: dict[str, Any] | None = None
        self.route_epoch: int = 0
        self.route_tick: int = 0
        self.last_settled_pose: tuple[int, int, int] | None = None
        self.pending_warp_transition: dict[str, int] | None = None
        self.route_crossed: bool = False
        self._last_route_progress: RouteProgressSignature | None = None
        self.unchanged_map_id: int | None = None
        self.unchanged_map_turns: int = 0
        self._last_map_progress: MapStallProgressSignature | None = None

    def clear(self) -> None:
        self.recent_actions = []
        self.breaker_evidence = ""
        self.circuit_breaker_note = None
        self.last_tool = None
        self.recent_positions = []
        self.loop_streak = 0
        self.map_transitions = []
        self.route_loop_note = None
        self.route_epoch = 0
        self.route_tick = 0
        self.last_settled_pose = None
        self.pending_warp_transition = None
        self.route_crossed = False
        self._last_route_progress = None
        self.unchanged_map_id = None
        self.unchanged_map_turns = 0
        self._last_map_progress = None

    def serialize(self) -> dict[str, Any]:
        return {
            "breaker_evidence": self.breaker_evidence,
            "circuit_breaker": (
                dict(self.circuit_breaker_note) if self.circuit_breaker_note else None
            ),
            "map_transitions": [dict(item) for item in self.map_transitions],
            "route_loop": self.encode_route_loop(),
            "unchanged_map_id": self.unchanged_map_id,
            "unchanged_map_turns": self.unchanged_map_turns,
        }

    def restore(self, data: Mapping[str, Any]) -> None:
        self.circuit_breaker_note = parse_circuit_breaker(data.get("circuit_breaker"))
        evidence = data.get("breaker_evidence")
        self.breaker_evidence = evidence if isinstance(evidence, str) else ""
        self.recent_actions = []
        self.map_transitions = parse_map_transitions(data.get("map_transitions"))
        self.restore_route_loop(data.get("route_loop"))
        self.recent_positions = []
        self.loop_streak = 0
        self.last_tool = None
        self.last_settled_pose = None
        self.pending_warp_transition = None
        self.route_crossed = False
        self._last_route_progress = None
        raw_map_id = data.get("unchanged_map_id")
        self.unchanged_map_id = (
            raw_map_id
            if isinstance(raw_map_id, int) and not isinstance(raw_map_id, bool)
            else None
        )
        raw_turns = data.get("unchanged_map_turns")
        self.unchanged_map_turns = (
            raw_turns
            if isinstance(raw_turns, int)
            and not isinstance(raw_turns, bool)
            and raw_turns >= 0
            else 0
        )
        self._last_map_progress = None

    def record_recent_action(self, summary: str) -> None:
        if summary:
            self.recent_actions.append(summary)
            self.recent_actions = self.recent_actions[-MAX_RECENT_ACTIONS:]

    def loop_count_paused(
        self, status: dict[str, Any], pokemon: dict[str, Any] | None = None
    ) -> bool:
        if status.get("battle"):
            return True
        return self._env.script_holds_movement(pokemon) or self._env.text_box_holds_control(
            pokemon
        )

    def is_looping(self, map_id: Any, x: Any, y: Any) -> bool:
        self.recent_positions.append((map_id, x, y))
        self.recent_positions = self.recent_positions[-10:]
        if (
            len(self.recent_positions) < 8
            or not isinstance(x, int)
            or not isinstance(y, int)
        ):
            return False
        recent = self.recent_positions[-8:]
        return all(
            m == map_id
            and isinstance(px, int)
            and isinstance(py, int)
            and abs(px - x) + abs(py - y) <= 2
            for m, px, py in recent
        )

    def update_unchanged_map_stall(self, status: Mapping[str, Any]) -> int:
        if status.get("game_started") is False or status.get("battle"):
            return self.unchanged_map_turns
        map_id = status.get("map_id")
        if not isinstance(map_id, int) or isinstance(map_id, bool):
            return self.unchanged_map_turns
        counts = self._env.world_state_counts(map_id)
        sig = _map_stall_progress_signature(
            map_id, status, counts, prev=self._last_map_progress
        )
        if self._last_map_progress is None:
            self._last_map_progress = sig
            if self.unchanged_map_id != map_id:
                self.unchanged_map_id = map_id
                self.unchanged_map_turns = 0
            return self.unchanged_map_turns
        if sig == self._last_map_progress:
            self.unchanged_map_turns += 1
        else:
            self._last_map_progress = sig
            self.unchanged_map_id = map_id
            self.unchanged_map_turns = 0
        return self.unchanged_map_turns

    def is_unchanged_map_stalled(self) -> bool:
        return self.unchanged_map_turns >= UNCHANGED_MAP_STALL_TURNS

    def _nearby_untried_exits_line(
        self, status: Mapping[str, Any], x: Any, y: Any
    ) -> str:
        if self.unchanged_map_turns < UNCHANGED_MAP_STALL_TURNS:
            return ""
        exits = self._env.nearby_untried_exits(status, x, y)
        if not exits:
            return ""
        return "Nearby untried discovered exits: " + "; ".join(exits[:3])

    def _repeated_actions_summary(self) -> str:
        counts: dict[str, int] = {}
        for action in self.recent_actions[-8:]:
            counts[action] = counts.get(action, 0) + 1
        repeated = sorted(
            ((name, cnt) for name, cnt in counts.items() if cnt >= 2),
            key=lambda item: (-item[1], item[0]),
        )
        if not repeated:
            return ""
        return "; ".join(f"{name} x{cnt}" for name, cnt in repeated[:2])

    def format_stall_telemetry(
        self, status: Mapping[str, Any], x: Any, y: Any
    ) -> str:
        map_id = status.get("map_id")
        map_name = status.get("map_name") or (
            f"map {map_id}" if isinstance(map_id, int) else "unknown map"
        )
        recent = self.recent_positions[-8:]
        unique_tiles = len(
            {
                (px, py)
                for _m, px, py in recent
                if isinstance(px, int) and isinstance(py, int)
            }
        )
        turns = max(len(recent), int(self.loop_streak or 0), 1)
        parts = [
            f"{map_name} (map {map_id}) at ({x},{y})",
            f"{unique_tiles} unique tiles over last {turns} turns",
        ]
        if self.unchanged_map_turns >= UNCHANGED_MAP_STALL_TURNS:
            parts.append(
                f"{self.unchanged_map_turns} consecutive turns with no game-state change"
            )
        top = self._repeated_actions_summary()
        if top:
            parts.append(f"repeated actions: {top}")
        line = "STALL TELEMETRY: " + " | ".join(parts)
        nearby_line = self._nearby_untried_exits_line(status, x, y)
        if nearby_line:
            return f"{line}\n{nearby_line}"
        return line

    def format_unchanged_map_stall_telemetry(
        self, status: Mapping[str, Any], x: Any, y: Any
    ) -> str:
        if self.unchanged_map_turns < UNCHANGED_MAP_STALL_TURNS:
            return ""
        map_id = status.get("map_id")
        map_name = status.get("map_name") or (
            f"map {map_id}" if isinstance(map_id, int) else "unknown map"
        )
        parts = [
            f"{map_name} (map {map_id}) at ({x},{y})",
            f"{self.unchanged_map_turns} consecutive turns on this map with no game-state change",
        ]
        top = self._repeated_actions_summary()
        if top:
            parts.append(f"repeated actions: {top}")
        line = "STALL TELEMETRY: " + " | ".join(parts)
        nearby_line = self._nearby_untried_exits_line(status, x, y)
        if nearby_line:
            return f"{line}\n{nearby_line}"
        return line

    def mark_route_discovery(self) -> None:
        self.route_epoch += 1
        self.clear_route_loop()

    def clear_route_loop(self) -> None:
        if self.route_loop_note is None:
            return
        self.route_loop_note = None
        self._env.on_dirty()

    def encode_route_loop(self) -> dict[str, Any]:
        return {
            "epoch": int(self.route_epoch),
            "tick": int(self.route_tick),
            "note": dict(self.route_loop_note) if self.route_loop_note else None,
        }

    def restore_route_loop(self, raw: Any) -> None:
        self.route_loop_note = None
        self.route_epoch = 0
        self.route_tick = 0
        if self.map_transitions:
            last = self.map_transitions[-1]
            self.route_epoch = int(last.get("epoch") or 0)
            self.route_tick = int(last.get("tick") or 0)
        if not isinstance(raw, dict):
            return
        epoch = raw.get("epoch")
        tick = raw.get("tick")
        if isinstance(epoch, int) and epoch >= 0:
            self.route_epoch = epoch
        if isinstance(tick, int) and tick >= 0:
            self.route_tick = tick
        note = raw.get("note") if "note" in raw else raw
        self.route_loop_note = parse_route_loop_note(note)

    def append_map_transition(
        self,
        from_map: int,
        from_x: int,
        from_y: int,
        to_map: int,
        to_x: int,
        to_y: int,
    ) -> None:
        if from_map == to_map:
            return
        self.map_transitions.append(
            {
                "from_map": from_map,
                "from_x": from_x,
                "from_y": from_y,
                "to_map": to_map,
                "to_x": to_x,
                "to_y": to_y,
                "turn": int(self._env.turn_counter() or 0),
                "tick": int(self.route_tick),
                "epoch": int(self.route_epoch),
            }
        )
        self.map_transitions = self.map_transitions[-ROUTE_LOOP_HISTORY:]
        self.route_crossed = True
        self._env.on_dirty()

    def on_warp_recorded(
        self,
        src_map: int,
        src_x: int,
        src_y: int,
        dst_map: int,
        dst_x: int,
        dst_y: int,
    ) -> None:
        self.append_map_transition(src_map, src_x, src_y, dst_map, dst_x, dst_y)
        self.last_settled_pose = (dst_map, dst_x, dst_y)
        self.pending_warp_transition = None

    def record_settled_transition(self, map_id: int, x: int, y: int) -> None:
        prev = self.last_settled_pose
        self.last_settled_pose = (map_id, x, y)
        self.pending_warp_transition = None
        if prev is None or prev[0] == map_id:
            return
        self.append_map_transition(prev[0], prev[1], prev[2], map_id, x, y)

    def segment_clean(self, segment: list[dict[str, Any]]) -> bool:
        return segment_clean(segment, self.route_epoch)

    def detect_pingpong(
        self, window: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        return detect_pingpong(window, self.route_epoch)

    def detect_cycle(self, window: list[dict[str, Any]]) -> dict[str, Any] | None:
        return detect_cycle(window, self.route_epoch)

    def detect_route_loop(self, map_id: int | None = None) -> dict[str, Any] | None:
        return detect_route_loop(self.map_transitions, self.route_epoch, map_id)

    def sync_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> dict[str, Any] | None:
        note = self.route_loop_note
        if (
            status.get("battle")
            or self.loop_count_paused(status)
            or self._env.warp_in_progress(None)
        ):
            return note
        if status.get("game_started") is False:
            return note
        map_id = status.get("map_id")
        if not (isinstance(map_id, int) and isinstance(x, int) and isinstance(y, int)):
            return note
        progress = _route_progress_signature(status, prev=self._last_route_progress)
        if self._last_route_progress is not None and _route_progress_advanced(
            self._last_route_progress, progress
        ):
            self.mark_route_discovery()
            note = self.route_loop_note
        self._last_route_progress = progress
        self.route_tick += 1
        self.record_settled_transition(map_id, x, y)
        crossed = self.route_crossed
        self.route_crossed = False
        if crossed:
            detected = self.detect_route_loop(map_id)
            if detected is not None:
                self.route_loop_note = detected
                self._env.on_dirty()
                return detected
        if note is None:
            return None
        maps = note.get("maps") or []
        if map_id not in maps:
            self.clear_route_loop()
            return None
        idle = int(note.get("idle") or 0) + 1
        note["idle"] = idle
        self._env.on_dirty()
        if idle >= ROUTE_LOOP_IDLE_TURNS:
            self.clear_route_loop()
            return None
        return note

    def format_route_loop(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        note = self.sync_route_loop(status, x, y)
        if note is None:
            return ""
        return str(note.get("line") or "")

    def migrate_legacy_breaker_notes(self) -> None:
        found = self._env.migrate_legacy_notes()
        if not found:
            return
        if self.circuit_breaker_note is not None:
            return
        for line in reversed(found):
            parsed = parse_legacy_breaker_line(line)
            if parsed is not None:
                self.circuit_breaker_note = parsed
                return

    def clear_circuit_breaker(self) -> None:
        if self.circuit_breaker_note is None and not self.breaker_evidence:
            return
        self.circuit_breaker_note = None
        self.breaker_evidence = ""
        self._env.on_dirty()

    def last_breaker_action(self) -> tuple[str, int | None, int | None]:
        last = self.last_tool
        if not last:
            return "repeated overworld actions", None, None
        name = str(last.get("name") or "")
        raw_args = last.get("args")
        args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
        raw_result = last.get("result")
        result: dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
        summary = self._env.history_action_summary(
            [{"tool": name, "args": args, "result": result}]
        )
        tx = ty = None
        if name == "goto":
            raw_x, raw_y = args.get("x"), args.get("y")
            if isinstance(raw_x, int) and isinstance(raw_y, int):
                tx, ty = raw_x, raw_y
        if name in {"note", "update_memory"}:
            return "repeated overworld actions", None, None
        if result.get("moved") is True or result.get("arrived") is True:
            return "repeated overworld actions", tx, ty
        return (summary or name or "repeated overworld actions"), tx, ty

    def sync_circuit_breaker(
        self,
        status: dict[str, Any],
        x: Any,
        y: Any,
        *,
        count_idle: bool = True,
    ) -> dict[str, Any] | None:
        self.migrate_legacy_breaker_notes()
        breaker = self.circuit_breaker_note
        if breaker is None:
            return None
        map_id = status.get("map_id")
        map_name = status.get("map_name")
        if not breaker_map_matches(breaker, map_id, map_name):
            self.clear_circuit_breaker()
            return None
        warping = self._env.warp_in_progress(None)
        if (
            not warping
            and isinstance(x, int)
            and isinstance(y, int)
            and not breaker_in_neighborhood(breaker, x, y)
        ):
            self.clear_circuit_breaker()
            return None
        if warping or status.get("battle") or self.loop_count_paused(status):
            return breaker
        if self.loop_streak > 0 and breaker_in_neighborhood(breaker, x, y):
            if breaker.get("idle"):
                breaker["idle"] = 0
                self._env.on_dirty()
            return breaker
        if not count_idle:
            return breaker
        idle = int(breaker.get("idle") or 0) + 1
        breaker["idle"] = idle
        self._env.on_dirty()
        if idle >= CIRCUIT_BREAKER_IDLE_TURNS:
            self.clear_circuit_breaker()
            return None
        return breaker

    def format_circuit_breaker(
        self, status: dict[str, Any], x: Any, y: Any
    ) -> str:
        breaker = self.sync_circuit_breaker(status, x, y)
        if breaker is None:
            return ""
        return format_circuit_breaker_line(breaker)

    def sync_breaker_after_action(self, result: dict[str, Any]) -> None:
        if self.circuit_breaker_note is None:
            return
        if result.get("entered_new_map"):
            self.clear_circuit_breaker()
            return
        status = self._env.status()
        x, y = self._env.position(status)
        self.sync_circuit_breaker(status, x, y, count_idle=False)

    def trigger_circuit_breaker(self, status: dict[str, Any]) -> bool:
        if self.loop_streak < 10:
            return False
        if status.get("battle") or self.loop_count_paused(status):
            return False
        state = self._env.state()
        pokemon = state.get("pokemon") or {}
        x, y = pokemon.get("x"), pokemon.get("y")
        position = f"({x},{y}) on {status.get('map_name')}"
        action, tx, ty = self.last_breaker_action()
        streak = max(int(self.loop_streak), 1)
        existing = self.circuit_breaker_note
        count = streak
        if (
            existing is not None
            and breaker_map_matches(
                existing, status.get("map_id"), status.get("map_name")
            )
            and breaker_in_neighborhood(existing, x, y)
            and existing.get("action") == action
            and existing.get("tx") == tx
            and existing.get("ty") == ty
        ):
            count = int(existing.get("count") or 0) + streak
        record: dict[str, Any] | None = {
            "map_id": status.get("map_id") if isinstance(status.get("map_id"), int) else None,
            "map_name": status.get("map_name")
            if isinstance(status.get("map_name"), str)
            else None,
            "x": x if isinstance(x, int) else 0,
            "y": y if isinstance(y, int) else 0,
            "tx": tx,
            "ty": ty,
            "action": action,
            "count": count,
            "idle": 0,
        }
        if not (isinstance(x, int) and isinstance(y, int)):
            record = None
        evidence = self.breaker_evidence_summary(status)
        if self._env.on_breaker_commit is not None:
            self._env.on_breaker_commit(record, evidence)
        else:
            self.migrate_legacy_breaker_notes()
            self.circuit_breaker_note = record
            self.breaker_evidence = evidence
            self._env.on_dirty()
        self.loop_streak = 0
        self._env.emit("lifecycle", {"status": "circuit_breaker", "position": position})
        return True

    def breaker_evidence_summary(self, status: dict[str, Any]) -> str:
        current = self._env.current_objective_key(status)
        reached = self._env.reached_milestones()
        completed = self._env.last_completed_objective() or (
            reached[-1] if reached else "none"
        )
        counts: dict[str, int] = {}
        for action in self.recent_actions:
            counts[action] = counts.get(action, 0) + 1
        if counts:
            ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
            pattern = "; ".join(f"{name} x{count}" for name, count in ranked[:4])
        else:
            action, _, _ = self.last_breaker_action()
            pattern = f"{action} x{max(int(self.loop_streak), 1)}"
        coords = [
            (px, py)
            for _map, px, py in self.recent_positions
            if isinstance(px, int) and isinstance(py, int)
        ]
        if coords:
            unique = len(set(coords))
            xs = [item[0] for item in coords]
            ys = [item[1] for item in coords]
            spread = f"{unique} tiles, x {min(xs)}-{max(xs)}, y {min(ys)}-{max(ys)}"
        else:
            spread = "unknown"
        archived = self._env.archived_note_count()
        archived_bit = (
            f"stale notes archived: {archived}"
            if archived
            else "stale notes archived: none"
        )
        map_name = status.get("map_name") or status.get("map_id") or "unknown"
        if self._env.guidance_mode() == "none":
            return (
                "BREAKER EVIDENCE: "
                f"repeated actions: {pattern}; "
                f"position spread: {spread} on {map_name}; "
                f"{archived_bit}"
            )
        return (
            "BREAKER EVIDENCE: "
            f"current objective: {current}; "
            f"last completed objective: {completed}; "
            f"repeated actions: {pattern}; "
            f"position spread: {spread} on {map_name}; "
            f"{archived_bit}"
        )
