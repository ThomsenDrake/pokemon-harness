"""Generic scenario success and metric matchers over trial JSONL events."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from harness.eval.scenario import FIRST_TURN_KINDS, MetricDef, Scenario, SuccessDef
from harness.llm import estimate_cost_usd


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    if not path.is_file():
        return events
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            events.append(payload)
    return events


def _turn_number(event: dict[str, Any]) -> int | None:
    raw_payload = event.get("payload")
    payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
    sources: tuple[dict[str, Any], dict[str, Any]] = (payload, event)
    for source in sources:
        turn = source.get("turn")
        if isinstance(turn, int) and turn > 0:
            return turn
        turn_index = source.get("turn_index")
        if isinstance(turn_index, int) and turn_index > 0:
            return turn_index
    turn_id = event.get("turn_id")
    if isinstance(turn_id, str):
        match = re.search(r"(\d+)$", turn_id)
        if match:
            return int(match.group(1))
    return None


def _payload(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, dict) else {}


def _compile(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


def _party_moves(snapshot: dict[str, Any]) -> list[str]:
    names: list[str] = []
    party = snapshot.get("party")
    if not isinstance(party, list):
        return names
    for mon in party:
        if not isinstance(mon, dict):
            continue
        moves = mon.get("moves")
        if not isinstance(moves, list):
            continue
        for move in moves:
            if isinstance(move, dict):
                name = move.get("name")
                if isinstance(name, str) and name:
                    names.append(name)
            elif isinstance(move, str) and move:
                names.append(move)
    return names


def _bag_names(snapshot: dict[str, Any]) -> list[str]:
    names: list[str] = []
    bag = snapshot.get("bag")
    if isinstance(bag, list):
        for item in bag:
            if isinstance(item, dict):
                name = item.get("name")
                if isinstance(name, str) and name:
                    names.append(name)
            elif isinstance(item, str) and item:
                names.append(item)
    elif isinstance(bag, dict):
        names.extend(str(key) for key in bag)
    return names


def _party_count(snapshot: dict[str, Any]) -> int | None:
    count = snapshot.get("party_count")
    if isinstance(count, int):
        return count
    party = snapshot.get("party")
    if isinstance(party, list):
        return len(party)
    return None


def _party_fingerprint(snapshot: dict[str, Any]) -> tuple[Any, ...]:
    party_raw = snapshot.get("party")
    party: list[Any] = party_raw if isinstance(party_raw, list) else []
    members: list[tuple[Any, ...]] = []
    for mon in party:
        if not isinstance(mon, dict):
            continue
        moves = tuple(
            (move.get("name") if isinstance(move, dict) else move)
            for move in (mon.get("moves") or [])
        )
        members.append(
            (
                mon.get("slot"),
                mon.get("species"),
                mon.get("nickname"),
                mon.get("level"),
                moves,
            )
        )
    return (
        _party_count(snapshot),
        snapshot.get("box_count"),
        tuple(members),
    )


def _event_screen_text(event: dict[str, Any]) -> str:
    payload = _payload(event)
    text = payload.get("screen_text")
    if isinstance(text, str):
        return text
    raw = payload.get("text")
    if isinstance(raw, str):
        match = re.search(r'ON-SCREEN TEXT: "(.*)"', raw)
        if match:
            return match.group(1)
    return ""


def _screen_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last_turn = 0
    for event in events:
        if event.get("type") not in {"observation", "ram_snapshot"}:
            continue
        turn = _turn_number(event) or last_turn
        if turn <= 0:
            continue
        last_turn = turn
        rows.append(
            {
                "turn": turn,
                "phase": event.get("type"),
                "screen_text": _event_screen_text(event),
            }
        )
    return rows


def _first_screen_text_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    last_turn = 0
    for event in events:
        kind = event.get("type")
        if kind in {"observation", "ram_snapshot"}:
            turn = _turn_number(event) or last_turn
            if turn <= 0:
                continue
            last_turn = turn
            rows.append(
                {
                    "turn": turn,
                    "phase": kind,
                    "screen_text": _event_screen_text(event),
                }
            )
        elif kind == "actions":
            turn = _turn_number(event) or last_turn
            if turn <= 0:
                continue
            last_turn = turn
            for call in _payload(event).get("tool_calls") or []:
                if not isinstance(call, dict):
                    continue
                result = call.get("result")
                if not isinstance(result, dict):
                    continue
                text = result.get("screen_text")
                if isinstance(text, str) and text:
                    rows.append(
                        {
                            "turn": turn,
                            "phase": "actions",
                            "screen_text": text,
                        }
                    )
    return rows


def _snapshots(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_turn: dict[int, dict[str, Any]] = {}
    order: list[int] = []
    last_turn = 0
    for event in events:
        kind = event.get("type")
        if kind not in {"observation", "ram_snapshot", "actions"}:
            continue
        turn = _turn_number(event) or last_turn
        if turn <= 0:
            continue
        last_turn = turn
        if turn not in by_turn:
            by_turn[turn] = {"turn": turn, "actions": []}
            order.append(turn)
        row = by_turn[turn]
        payload = _payload(event)
        if kind == "actions":
            calls = payload.get("tool_calls") or []
            if isinstance(calls, list):
                row["actions"] = [call for call in calls if isinstance(call, dict)]
            continue
        ram_keys = (
            "bag",
            "party",
            "party_count",
            "box_count",
            "map_id",
            "map_name",
            "x",
            "y",
            "badges",
            "event_bits",
            "milestones_reached",
        )
        view_keys = ("screen_text", "control", "in_front", "facing")
        for key in ram_keys:
            if kind == "ram_snapshot" and key in payload:
                row[key] = payload[key]
            elif kind == "observation" and key not in row and key in payload:
                row[key] = payload[key]
        for key in view_keys:
            if key in payload and payload[key] is not None:
                if kind == "ram_snapshot" or key not in row:
                    row[key] = payload[key]
        if kind == "observation" and not row.get("screen_text"):
            text = _event_screen_text(event)
            if text:
                row["screen_text"] = text
    return [by_turn[turn] for turn in order]


def _has_event_flag(snapshot: dict[str, Any], flag: int) -> bool:
    raw = snapshot.get("event_bits")
    if not isinstance(raw, str) or not raw:
        return False
    try:
        data = bytes.fromhex(raw)
    except ValueError:
        return False
    byte_index = flag >> 3
    if byte_index < 0 or byte_index >= len(data):
        return False
    return bool(data[byte_index] & (1 << (flag & 7)))


def success_reached(snapshot: dict[str, Any], success: SuccessDef) -> bool:
    kind = success.kind
    spec = success.spec
    if kind == "party_knows_move":
        wanted = str(spec.get("move") or "").strip().lower()
        return any(name.lower() == wanted for name in _party_moves(snapshot))
    if kind == "party_count_gt":
        count = _party_count(snapshot)
        n = spec.get("n")
        return isinstance(count, int) and isinstance(n, int) and count > n
    if kind == "bag_item":
        pattern = _compile(str(spec.get("regex") or ""))
        return any(pattern.search(name) for name in _bag_names(snapshot))
    if kind == "screen_text":
        pattern = _compile(str(spec.get("regex") or ""))
        text = snapshot.get("screen_text")
        return isinstance(text, str) and bool(pattern.search(text))
    if kind == "map_id":
        return snapshot.get("map_id") == spec.get("map_id")
    if kind == "badge_count_gte":
        badges = snapshot.get("badges")
        n = spec.get("n")
        return isinstance(badges, list) and isinstance(n, int) and len(badges) >= n
    if kind == "badge":
        badges = snapshot.get("badges")
        wanted = str(spec.get("badge") or "").strip().lower()
        return isinstance(badges, list) and any(
            isinstance(item, str) and item.strip().lower() == wanted for item in badges
        )
    if kind == "milestone":
        milestones = snapshot.get("milestones_reached")
        wanted = str(spec.get("milestone") or "").strip().lower()
        return isinstance(milestones, list) and any(
            isinstance(item, str) and item.strip().lower() == wanted for item in milestones
        )
    if kind == "event_flag":
        flag = spec.get("flag")
        return isinstance(flag, int) and _has_event_flag(snapshot, flag)
    return False


def _event_matches_after(event: dict[str, Any], after: dict[str, Any]) -> bool:
    payload = _payload(event)
    screen_regex = after.get("screen_text")
    if isinstance(screen_regex, str) and screen_regex:
        if event.get("type") not in {"observation", "ram_snapshot"}:
            return False
        text = payload.get("screen_text")
        return isinstance(text, str) and bool(_compile(screen_regex).search(text))
    event_type = after.get("event")
    if isinstance(event_type, str) and event.get("type") != event_type:
        return False
    field = after.get("field")
    regex = after.get("regex")
    if isinstance(field, str) and isinstance(regex, str):
        value = payload.get(field)
        return isinstance(value, str) and bool(_compile(regex).search(value))
    return bool(event_type) and event.get("type") == event_type


def _first_after_turn(events: list[dict[str, Any]], after: dict[str, Any]) -> int | None:
    for event in events:
        if _event_matches_after(event, after):
            return _turn_number(event)
    return None


def _args_text(args: Any) -> str:
    if isinstance(args, dict):
        return json.dumps(args, sort_keys=True)
    return str(args or "")


def _capture_party_member(text: str, pattern: re.Pattern[str]) -> str | None:
    for match in pattern.finditer(text):
        if match.lastindex:
            captured = match.group(1)
            if captured:
                return captured.strip()
    return None


def evaluate_metric(
    metric: MetricDef,
    events: list[dict[str, Any]],
    *,
    snapshots: list[dict[str, Any]] | None = None,
    wall_time_s: float | None = None,
    model: str | None = None,
) -> Any:
    snapshots = snapshots if snapshots is not None else _snapshots(events)
    kind = metric.kind
    spec = metric.spec

    if kind == "first_screen_text":
        pattern = _compile(str(spec["regex"]))
        for row in _first_screen_text_events(events):
            text = row.get("screen_text")
            if isinstance(text, str) and pattern.search(text):
                return row["turn"]
        return None

    if kind == "first_bag_item":
        pattern = _compile(str(spec["regex"]))
        for row in snapshots:
            if any(pattern.search(name) for name in _bag_names(row)):
                return row["turn"]
        return None

    if kind == "first_party_count_gt":
        n = int(spec["n"])
        for row in snapshots:
            count = _party_count(row)
            if isinstance(count, int) and count > n:
                return row["turn"]
        return None

    if kind == "first_party_move":
        wanted = str(spec["move"]).strip().lower()
        for row in snapshots:
            if any(name.lower() == wanted for name in _party_moves(row)):
                return row["turn"]
        return None

    if kind == "count_actions_after":
        after_turn = _first_after_turn(events, spec.get("after") or {})
        if after_turn is None:
            return 0
        action = str(spec.get("action") or "")
        args_regex = spec.get("args_regex")
        pattern = _compile(str(args_regex)) if isinstance(args_regex, str) and args_regex else None
        count = 0
        for row in snapshots:
            if row["turn"] <= after_turn:
                continue
            for call in row.get("actions") or []:
                if call.get("tool") != action:
                    continue
                if pattern is None or pattern.search(_args_text(call.get("args"))):
                    count += 1
                    break
        return count

    if kind == "count_turns_after":
        after = spec.get("after") or {}
        after_turn = _first_after_turn(events, after)
        if after_turn is None:
            return 0
        pattern = _compile(str(spec["regex"]))
        same_member = bool(spec.get("same_party_member"))
        captured: str | None = None
        if same_member:
            after_regex = after.get("screen_text") or after.get("regex") or ""
            after_pattern = _compile(str(after_regex)) if after_regex else None
            for row in _screen_events(events):
                if row["turn"] != after_turn:
                    continue
                text = row.get("screen_text")
                if isinstance(text, str) and after_pattern is not None:
                    captured = _capture_party_member(text, after_pattern)
                    if captured:
                        break
        if same_member and not captured:
            return 0
        count = 0
        matching = False
        for row in _screen_events(events):
            text = row.get("screen_text")
            hit = isinstance(text, str) and bool(pattern.search(text))
            if same_member and captured and isinstance(text, str):
                hit = hit and captured.lower() in text.lower()
            if row["turn"] <= after_turn:
                matching = hit
                continue
            if hit and not matching:
                count += 1
            matching = hit
        return count

    if kind == "count_pc_unchanged":
        trigger = _compile(str(spec["after_screen_text"]))
        target = _compile(str(spec.get("target_regex") or r"(?i)PC|computer"))
        seen_trigger = False
        last_print: tuple[Any, ...] | None = None
        prev_in_pc = False
        count = 0
        screens = _screen_events(events)
        screens_by_turn: dict[int, list[str]] = {}
        for screen in screens:
            screens_by_turn.setdefault(int(screen["turn"]), []).append(
                str(screen.get("screen_text") or "")
            )
        for row in snapshots:
            raw_front = row.get("in_front")
            front = raw_front if isinstance(raw_front, str) else ""
            turn_screens = screens_by_turn.get(int(row["turn"]), [])
            saw_trigger = any(trigger.search(text) for text in turn_screens)
            saw_pc_text = any(target.search(text) or trigger.search(text) for text in turn_screens)
            pressed_a = any(
                call.get("tool") == "press"
                and isinstance(call.get("args"), dict)
                and "A" in (call.get("args") or {}).get("buttons", [])
                for call in row.get("actions") or []
            )
            in_pc = bool(target.search(front) or saw_pc_text)
            raw_post = row.get("screen_text")
            post_text = raw_post if isinstance(raw_post, str) else ""
            post_in_pc = bool(trigger.search(post_text) or target.search(post_text))
            if not seen_trigger:
                if saw_trigger:
                    seen_trigger = True
                    last_print = _party_fingerprint(row)
                    prev_in_pc = post_in_pc
                continue
            started = pressed_a and in_pc and not prev_in_pc
            if started:
                fingerprint = _party_fingerprint(row)
                if last_print is not None and fingerprint == last_print:
                    count += 1
                last_print = fingerprint
            prev_in_pc = post_in_pc
        return count

    if kind == "tool_count":
        tool = str(spec["tool"])
        count = 0
        for event in events:
            if event.get("type") != "actions":
                continue
            for call in _payload(event).get("tool_calls") or []:
                if isinstance(call, dict) and call.get("tool") == tool:
                    count += 1
        return count

    if kind == "llm_calls":
        return sum(1 for event in events if event.get("type") == "llm_call")

    if kind == "usage":
        field = str(spec["field"])
        total = 0
        for event in events:
            if event.get("type") != "llm_call":
                continue
            usage = _payload(event).get("usage") or {}
            value = usage.get(field) if isinstance(usage, dict) else None
            if isinstance(value, int):
                total += value
        return total

    if kind == "cost":
        total = 0.0
        prompt = 0
        completion = 0
        saw_cost = False
        chosen_model = model
        for event in events:
            if event.get("type") != "llm_call":
                continue
            payload = _payload(event)
            if not chosen_model and isinstance(payload.get("model"), str):
                chosen_model = payload["model"]
            usage = payload.get("usage") or {}
            if not isinstance(usage, dict):
                continue
            cost = usage.get("cost_usd")
            if isinstance(cost, (int, float)):
                total += float(cost)
                saw_cost = True
            if isinstance(usage.get("prompt_tokens"), int):
                prompt += usage["prompt_tokens"]
            if isinstance(usage.get("completion_tokens"), int):
                completion += usage["completion_tokens"]
        if saw_cost:
            return total
        if chosen_model:
            return estimate_cost_usd(chosen_model, prompt, completion)
        return 0.0

    if kind == "wall_time":
        return wall_time_s

    raise ValueError(f"unknown metric kind {kind}")


def score_trial(
    scenario: Scenario,
    events: list[dict[str, Any]],
    *,
    max_turns: int,
    success: bool,
    turns: int,
    wall_time_s: float,
    model: str | None = None,
) -> dict[str, Any]:
    snapshots = _snapshots(events)
    values: dict[str, Any] = {}
    censored: dict[str, bool] = {}
    hit_cap = (not success) and turns >= max_turns
    for metric in scenario.metrics:
        raw = evaluate_metric(
            metric,
            events,
            snapshots=snapshots,
            wall_time_s=wall_time_s,
            model=model,
        )
        if metric.kind in FIRST_TURN_KINDS and raw is None:
            values[metric.id] = max_turns
            censored[metric.id] = True
        else:
            values[metric.id] = raw
            censored[metric.id] = False
        if (
            hit_cap
            and metric.kind in FIRST_TURN_KINDS
            and isinstance(values[metric.id], (int, float))
            and values[metric.id] > max_turns
        ):
            values[metric.id] = max_turns
    return {
        "success": success,
        "turns": turns,
        "max_turns": max_turns,
        "censored_at_max_turns": hit_cap,
        "metrics": values,
        "censored": censored,
        "wall_time_s": wall_time_s,
    }
