"""Standardized trial & suite metrics computation and serialization."""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from harness.eval.matchers import (
    _capture_party_member,
    _snapshots,
    _turn_number,
    evaluate_metric,
    read_jsonl,
    score_trial,
    success_reached,
)
from harness.eval.replay_metrics import (
    BIT_FONT_LOADED,
    COMPARE_KEYS,
    FACING_DELTA,
    FACING_NAMES,
    WINDOW_HIDDEN_Y,
    action_key,
    compute_metrics,
    facing_name,
    format_compare_table,
    interaction_target,
    is_single_a,
    text_box_holds_control,
    turn_action_key,
    turn_actions,
    turn_in_dialogue,
)
from harness.eval.scenario import Scenario
from harness.llm import estimate_cost_usd
from harness.meta import MILESTONES

TOTAL_MILESTONES = len(MILESTONES)


@dataclass
class RunScore:
    model: str
    run_id: str
    milestones_reached: int
    milestones_total: int
    furthest: str
    turns: int
    cost_usd: float
    status: str

    def as_row(self) -> dict[str, Any]:
        return asdict(self)


BenchResult = RunScore


def score_run_dir(run_dir: Path, model_override: str | None = None) -> RunScore:
    events = read_jsonl(run_dir / "harness.jsonl")
    meta: dict[str, Any] = {}
    meta_path = run_dir / "meta.json"
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except json.JSONDecodeError:
            meta = {}

    milestones = [event for event in events if event.get("type") == "milestone"]
    reached = len(milestones)
    total = (
        int(milestones[-1].get("payload", {}).get("total", TOTAL_MILESTONES))
        if milestones and isinstance(milestones[-1].get("payload"), dict)
        else TOTAL_MILESTONES
    )
    furthest = (
        str(milestones[-1].get("payload", {}).get("label", "—"))
        if milestones and isinstance(milestones[-1].get("payload"), dict)
        else "—"
    )

    turns = sum(1 for event in events if event.get("type") == "turn_finished")
    costs = [
        float(event["payload"].get("usage", {}).get("run_cost_usd", 0.0))
        for event in events
        if event.get("type") == "llm_call"
        and isinstance(event.get("payload"), dict)
        and isinstance(event["payload"].get("usage"), dict)
        and isinstance(event["payload"]["usage"].get("run_cost_usd"), (int, float))
    ]
    cost = max(costs, default=0.0)

    raw_agent = meta.get("agent")
    agent: dict[str, Any] = raw_agent if isinstance(raw_agent, dict) else {}
    model = model_override or str(agent.get("model") or "?")
    status = str(meta.get("status") or "?")

    return RunScore(
        model=model,
        run_id=str(meta.get("run_id") or run_dir.name),
        milestones_reached=reached,
        milestones_total=total,
        furthest=furthest,
        turns=turns,
        cost_usd=round(cost, 4),
        status=status,
    )


def _summarize_party(raw_party: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_party, list):
        return []
    summary: list[dict[str, Any]] = []
    for mon in raw_party:
        if not isinstance(mon, dict):
            continue
        moves_raw = mon.get("moves")
        moves: list[str] = []
        if isinstance(moves_raw, list):
            for move in moves_raw:
                if isinstance(move, dict) and isinstance(move.get("name"), str):
                    moves.append(move["name"])
                elif isinstance(move, str) and move:
                    moves.append(move)
        summary.append(
            {
                "species": mon.get("species"),
                "nickname": mon.get("nickname"),
                "level": mon.get("level"),
                "hp": mon.get("hp"),
                "max_hp": mon.get("max_hp"),
                "moves": moves,
            }
        )
    return summary


def _extract_llm_usage(
    events: list[dict[str, Any]], *, model: str | None
) -> tuple[int, int, int, float]:
    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_cost = 0.0
    saw_cost = False
    chosen_model = model
    for event in events:
        if event.get("type") != "llm_call":
            continue
        llm_calls += 1
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        if not chosen_model and isinstance(payload.get("model"), str):
            chosen_model = payload["model"]
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            continue
        if isinstance(usage.get("prompt_tokens"), int):
            prompt_tokens += usage["prompt_tokens"]
        if isinstance(usage.get("completion_tokens"), int):
            completion_tokens += usage["completion_tokens"]
        cost = usage.get("cost_usd")
        if isinstance(cost, (int, float)):
            total_cost += float(cost)
            saw_cost = True
    if not saw_cost and chosen_model:
        total_cost = estimate_cost_usd(chosen_model, prompt_tokens, completion_tokens)
    return llm_calls, prompt_tokens, completion_tokens, round(total_cost, 6)


def _extract_diagnostics(
    events: list[dict[str, Any]],
    *,
    turns: int,
    scenario: Scenario,
    scenario_metric_values: dict[str, Any],
    factual_journal_entries: int | None,
) -> dict[str, Any]:
    tool_counts: dict[str, int] = {}
    tool_error_count = 0
    repeat_tool_errors = 0
    last_error_key: tuple[str, str] | None = None
    stall_count = 0

    for event in events:
        kind = event.get("type")
        raw_payload = event.get("payload")
        payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
        if kind == "actions":
            calls = payload.get("tool_calls")
            if not isinstance(calls, list):
                continue
            for call in calls:
                if not isinstance(call, dict):
                    continue
                tool = call.get("tool")
                if isinstance(tool, str) and tool:
                    tool_counts[tool] = tool_counts.get(tool, 0) + 1
                result = call.get("result")
                if isinstance(result, dict) and isinstance(result.get("error"), str) and result["error"]:
                    tool_error_count += 1
                    err_key = (str(tool or ""), result["error"])
                    if err_key == last_error_key:
                        repeat_tool_errors += 1
                    last_error_key = err_key
                else:
                    last_error_key = None
        elif kind in {"circuit_breaker", "route_loop"}:
            stall_count += 1
        elif kind == "lifecycle" and payload.get("status") == "stalled":
            stall_count += 1

    update_memory_calls = tool_counts.get("update_memory", 0)
    note_calls = tool_counts.get("note", 0)
    update_memory_rate = round(update_memory_calls / turns, 4) if turns > 0 else 0.0

    repeat_errors: dict[str, int] = {}
    if repeat_tool_errors > 0:
        repeat_errors["repeat_tool_errors"] = repeat_tool_errors
    for metric in scenario.metrics:
        if metric.kind in {"count_turns_after", "count_actions_after", "count_pc_unchanged"}:
            val = scenario_metric_values.get(metric.id)
            if isinstance(val, int) and not isinstance(val, bool):
                repeat_errors[metric.id] = val

    return {
        "tool_counts": dict(sorted(tool_counts.items())),
        "total_tool_calls": sum(tool_counts.values()),
        "update_memory_calls": update_memory_calls,
        "update_memory_rate": update_memory_rate,
        "note_calls": note_calls,
        "factual_journal_entries": int(factual_journal_entries or 0),
        "stall_count": stall_count,
        "tool_error_count": tool_error_count,
        "repeat_tool_errors": repeat_tool_errors,
        "repeat_errors": repeat_errors,
    }


def _extract_progression(
    events: list[dict[str, Any]],
    *,
    final_status: dict[str, Any] | None,
    milestones_reached: list[str] | None,
    maps_visited: list[int] | None,
) -> dict[str, Any]:
    milestone_list: list[str] = []
    for key in milestones_reached or []:
        if isinstance(key, str) and key and key not in milestone_list:
            milestone_list.append(key)
    for event in events:
        if event.get("type") != "milestone":
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        key = payload.get("key") or payload.get("label")
        if isinstance(key, str) and key and key not in milestone_list:
            milestone_list.append(key)

    visited_set: set[int] = set()
    for map_id in maps_visited or []:
        if isinstance(map_id, int):
            visited_set.add(map_id)
    last_snapshot: dict[str, Any] = {}
    for event in events:
        if event.get("type") not in {"observation", "ram_snapshot"}:
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        mid = payload.get("map_id")
        if isinstance(mid, int):
            visited_set.add(mid)
        if event.get("type") == "ram_snapshot":
            last_snapshot = payload

    status = final_status if isinstance(final_status, dict) and final_status else last_snapshot
    if isinstance(status.get("map_id"), int):
        visited_set.add(status["map_id"])
    raw_badges = status.get("badges")
    badges = [str(b) for b in raw_badges if isinstance(b, str)] if isinstance(raw_badges, list) else []

    return {
        "milestones_reached": milestone_list,
        "milestone_count": len(milestone_list),
        "badges": badges,
        "badge_count": len(badges),
        "maps_visited": sorted(visited_set),
        "maps_visited_count": len(visited_set),
        "final_map_id": status.get("map_id") if isinstance(status.get("map_id"), int) else None,
        "final_map_name": status.get("map_name") if isinstance(status.get("map_name"), str) else None,
        "party_summary": _summarize_party(status.get("party")),
    }


def compute_trial_metrics(
    scenario: Scenario,
    events: list[dict[str, Any]],
    *,
    passed: bool,
    stop_reason: str,
    turns: int,
    max_turns: int,
    wall_seconds: float,
    model: str,
    preset: str,
    trial_index: int = 1,
    rom_name: str | None = None,
    comparability_hash: str | None = None,
    final_status: dict[str, Any] | None = None,
    milestones_reached: list[str] | None = None,
    maps_visited: list[int] | None = None,
    factual_journal_entries: int | None = None,
) -> dict[str, Any]:
    scored = score_trial(
        scenario,
        events,
        max_turns=max_turns,
        success=passed,
        turns=turns,
        wall_time_s=wall_seconds,
        model=model,
    )
    llm_calls, prompt_tokens, completion_tokens, cost_usd = _extract_llm_usage(
        events, model=model
    )
    progression = _extract_progression(
        events,
        final_status=final_status,
        milestones_reached=milestones_reached,
        maps_visited=maps_visited,
    )
    diagnostics = _extract_diagnostics(
        events,
        turns=turns,
        scenario=scenario,
        scenario_metric_values=scored["metrics"],
        factual_journal_entries=factual_journal_entries,
    )
    return {
        "scenario": scenario.name,
        "scenario_id": scenario.id,
        "trial": trial_index,
        "model": model,
        "preset": preset,
        "rom": rom_name,
        "passed": passed,
        "success": passed,
        "stop_reason": stop_reason,
        "turns": turns,
        "max_turns": max_turns,
        "censored_at_max_turns": scored["censored_at_max_turns"],
        "wall_seconds": round(wall_seconds, 3),
        "wall_time_s": round(wall_seconds, 3),
        "cost_usd": cost_usd,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "llm_calls": llm_calls,
        "comparability_hash": comparability_hash,
        "progression": progression,
        "diagnostics": diagnostics,
        "metrics": scored["metrics"],
        "censored": scored["censored"],
    }


def _mean(values: list[float]) -> float | None:
    return round(float(statistics.mean(values)), 4) if values else None


def _median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 4) if values else None


def _aggregate_scenario_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    turns_list = [float(row["turns"]) for row in rows if isinstance(row.get("turns"), (int, float))]
    costs = [float(row["cost_usd"]) for row in rows if isinstance(row.get("cost_usd"), (int, float))]
    passed_count = sum(1 for row in rows if bool(row.get("passed", row.get("success"))))

    metric_ids: list[str] = []
    for row in rows:
        raw_metrics = row.get("metrics")
        if isinstance(raw_metrics, dict):
            for key in raw_metrics:
                if key not in metric_ids:
                    metric_ids.append(key)

    metric_summary: dict[str, Any] = {}
    for metric_id in metric_ids:
        numbers: list[float] = []
        for row in rows:
            raw_metrics = row.get("metrics")
            metrics = raw_metrics if isinstance(raw_metrics, dict) else {}
            value = metrics.get(metric_id)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            numbers.append(float(value))
        metric_summary[metric_id] = {
            "n": len(numbers),
            "median": _median(numbers),
            "mean": _mean(numbers),
            "min": min(numbers) if numbers else None,
            "max": max(numbers) if numbers else None,
        }

    repeat_totals: dict[str, int] = {}
    tool_totals: dict[str, int] = {}
    stall_total = 0
    update_mem_total = 0
    total_turns_sum = 0
    journal_counts: list[float] = []
    hashes: list[str] = []

    for row in rows:
        h = row.get("comparability_hash")
        if isinstance(h, str) and h and h not in hashes:
            hashes.append(h)
        if isinstance(row.get("turns"), int):
            total_turns_sum += row["turns"]
        diag = row.get("diagnostics")
        if isinstance(diag, dict):
            stall_total += int(diag.get("stall_count") or 0)
            update_mem_total += int(diag.get("update_memory_calls") or 0)
            journal_counts.append(float(diag.get("factual_journal_entries") or 0))
            raw_repeats = diag.get("repeat_errors")
            if isinstance(raw_repeats, dict):
                for key, val in raw_repeats.items():
                    if isinstance(val, int) and not isinstance(val, bool):
                        repeat_totals[key] = repeat_totals.get(key, 0) + val
            raw_tools = diag.get("tool_counts")
            if isinstance(raw_tools, dict):
                for key, val in raw_tools.items():
                    if isinstance(val, int) and not isinstance(val, bool):
                        tool_totals[key] = tool_totals.get(key, 0) + val

    first = rows[0] if rows else {}
    return {
        "name": str(first.get("scenario") or first.get("scenario_id") or "?"),
        "trials": len(rows),
        "passed": passed_count,
        "failed": len(rows) - passed_count,
        "pass_rate": round(passed_count / len(rows), 4) if rows else 0.0,
        "mean_turns": _mean(turns_list),
        "median_turns": _median(turns_list),
        "min_turns": min(turns_list) if turns_list else None,
        "max_turns": max(turns_list) if turns_list else None,
        "total_cost_usd": round(sum(costs), 6),
        "mean_cost_usd": _mean(costs),
        "repeat_error_totals": dict(sorted(repeat_totals.items())),
        "tool_counts": dict(sorted(tool_totals.items())),
        "update_memory_rate": round(update_mem_total / total_turns_sum, 4) if total_turns_sum > 0 else 0.0,
        "stall_count": stall_total,
        "factual_journal_entries_mean": _mean(journal_counts),
        "comparability_hashes": hashes,
        "metrics": metric_summary,
    }


def aggregate_suite_metrics(
    trials: list[dict[str, Any]],
    *,
    suite_name: str = "eval-suite",
) -> dict[str, Any]:
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    scenario_order: list[str] = []
    for trial in trials:
        sid = str(trial.get("scenario_id") or trial.get("scenario") or "default")
        if sid not in by_scenario:
            by_scenario[sid] = []
            scenario_order.append(sid)
        by_scenario[sid].append(trial)

    scenarios_summary = {
        sid: _aggregate_scenario_rows(by_scenario[sid]) for sid in scenario_order
    }
    passed_count = sum(1 for row in trials if bool(row.get("passed", row.get("success"))))
    turns_list = [float(row["turns"]) for row in trials if isinstance(row.get("turns"), (int, float))]
    costs = [float(row["cost_usd"]) for row in trials if isinstance(row.get("cost_usd"), (int, float))]
    wall = [
        float(row.get("wall_seconds", row.get("wall_time_s", 0.0)))
        for row in trials
        if isinstance(row.get("wall_seconds", row.get("wall_time_s")), (int, float))
    ]
    prompt_total = sum(
        int(row["prompt_tokens"]) for row in trials if isinstance(row.get("prompt_tokens"), int)
    )
    completion_total = sum(
        int(row["completion_tokens"])
        for row in trials
        if isinstance(row.get("completion_tokens"), int)
    )

    repeat_totals: dict[str, int] = {}
    hashes: list[str] = []
    for row in trials:
        h = row.get("comparability_hash")
        if isinstance(h, str) and h and h not in hashes:
            hashes.append(h)
        diag = row.get("diagnostics")
        if isinstance(diag, dict) and isinstance(diag.get("repeat_errors"), dict):
            for key, val in diag["repeat_errors"].items():
                if isinstance(val, int) and not isinstance(val, bool):
                    repeat_totals[key] = repeat_totals.get(key, 0) + val

    return {
        "suite": suite_name,
        "trial_count": len(trials),
        "passed_count": passed_count,
        "failed_count": len(trials) - passed_count,
        "pass_rate": round(passed_count / len(trials), 4) if trials else 0.0,
        "mean_turns": _mean(turns_list),
        "median_turns": _median(turns_list),
        "total_cost_usd": round(sum(costs), 6),
        "mean_cost_usd": _mean(costs),
        "total_prompt_tokens": prompt_total,
        "total_completion_tokens": completion_total,
        "total_wall_seconds": round(sum(wall), 3),
        "repeat_error_totals": dict(sorted(repeat_totals.items())),
        "comparability_hashes": hashes,
        "scenarios": scenarios_summary,
    }


__all__ = [
    "BIT_FONT_LOADED",
    "BenchResult",
    "COMPARE_KEYS",
    "FACING_DELTA",
    "FACING_NAMES",
    "RunScore",
    "TOTAL_MILESTONES",
    "WINDOW_HIDDEN_Y",
    "_capture_party_member",
    "_snapshots",
    "_turn_number",
    "action_key",
    "aggregate_suite_metrics",
    "compute_metrics",
    "compute_trial_metrics",
    "evaluate_metric",
    "facing_name",
    "format_compare_table",
    "interaction_target",
    "is_single_a",
    "read_jsonl",
    "score_run_dir",
    "score_trial",
    "success_reached",
    "text_box_holds_control",
    "turn_action_key",
    "turn_actions",
    "turn_in_dialogue",
]
