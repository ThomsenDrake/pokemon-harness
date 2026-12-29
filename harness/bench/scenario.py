"""Scenario files are data: start state, memory, success, and metric matchers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from env.paths import PROJECT_ROOT

METRIC_KINDS = frozenset(
    {
        "first_screen_text",
        "count_actions_after",
        "count_turns_after",
        "count_pc_unchanged",
        "first_bag_item",
        "first_party_count_gt",
        "first_party_move",
        "tool_count",
        "llm_calls",
        "usage",
        "cost",
        "wall_time",
    }
)
SUCCESS_KINDS = frozenset({"party_knows_move", "party_count_gt", "bag_item", "screen_text"})
FIRST_TURN_KINDS = frozenset(
    {
        "first_screen_text",
        "first_bag_item",
        "first_party_count_gt",
        "first_party_move",
    }
)


@dataclass(frozen=True)
class MetricDef:
    id: str
    kind: str
    spec: dict[str, Any]


@dataclass(frozen=True)
class SuccessDef:
    kind: str
    spec: dict[str, Any]


@dataclass(frozen=True)
class Scenario:
    name: str
    path: Path
    start_state: Path
    memory: Path | None
    sav: Path | None
    max_turns: int
    success: SuccessDef
    metrics: tuple[MetricDef, ...]
    raw: dict[str, Any] = field(repr=False)
    goal: str | None = None


def _require_str(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"scenario {key} must be a non-empty string")
    return value.strip()


def _resolve_path(scenario_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    repo_relative = (PROJECT_ROOT / candidate).resolve()
    if repo_relative.exists():
        return repo_relative
    beside = (scenario_path.parent / candidate).resolve()
    if beside.exists():
        return beside
    return repo_relative


def _parse_success(raw: Any) -> SuccessDef:
    if not isinstance(raw, dict):
        raise ValueError("scenario success must be an object")
    kind = raw.get("kind")
    if kind not in SUCCESS_KINDS:
        known = ", ".join(sorted(SUCCESS_KINDS))
        raise ValueError(f"unknown success kind {kind!r}; known: {known}")
    if kind == "party_knows_move" and not str(raw.get("move") or "").strip():
        raise ValueError("success party_knows_move requires move")
    if kind == "party_count_gt" and not isinstance(raw.get("n"), int):
        raise ValueError("success party_count_gt requires integer n")
    if kind == "bag_item" and not str(raw.get("regex") or "").strip():
        raise ValueError("success bag_item requires regex")
    if kind == "screen_text" and not str(raw.get("regex") or "").strip():
        raise ValueError("success screen_text requires regex")
    return SuccessDef(kind=kind, spec=dict(raw))


def _parse_metric(raw: Any, index: int) -> MetricDef:
    if not isinstance(raw, dict):
        raise ValueError(f"metrics[{index}] must be an object")
    metric_id = raw.get("id")
    kind = raw.get("kind")
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError(f"metrics[{index}] needs a non-empty id")
    if kind not in METRIC_KINDS:
        known = ", ".join(sorted(METRIC_KINDS))
        raise ValueError(f"metrics[{index}] unknown kind {kind!r}; known: {known}")
    spec = dict(raw)
    if kind == "first_screen_text" and not str(spec.get("regex") or "").strip():
        raise ValueError(f"metric {metric_id} requires regex")
    if kind == "first_bag_item" and not str(spec.get("regex") or "").strip():
        raise ValueError(f"metric {metric_id} requires regex")
    if kind == "first_party_count_gt" and not isinstance(spec.get("n"), int):
        raise ValueError(f"metric {metric_id} requires integer n")
    if kind == "first_party_move" and not str(spec.get("move") or "").strip():
        raise ValueError(f"metric {metric_id} requires move")
    if kind == "tool_count" and not str(spec.get("tool") or "").strip():
        raise ValueError(f"metric {metric_id} requires tool")
    if kind == "count_actions_after":
        if not str(spec.get("action") or "").strip():
            raise ValueError(f"metric {metric_id} requires action")
        after = spec.get("after")
        if not isinstance(after, dict) or not after:
            raise ValueError(f"metric {metric_id} requires after")
    if kind == "count_turns_after":
        after = spec.get("after")
        if not isinstance(after, dict) or not after:
            raise ValueError(f"metric {metric_id} requires after")
        if not str(spec.get("regex") or "").strip():
            raise ValueError(f"metric {metric_id} requires regex")
    if kind == "count_pc_unchanged" and not str(spec.get("after_screen_text") or "").strip():
        raise ValueError(f"metric {metric_id} requires after_screen_text")
    if kind == "usage":
        field_name = spec.get("field")
        if field_name not in {"prompt_tokens", "completion_tokens", "total_tokens"}:
            raise ValueError(
                f"metric {metric_id} usage field must be prompt_tokens, "
                "completion_tokens, or total_tokens"
            )
    return MetricDef(id=metric_id.strip(), kind=kind, spec=spec)


def load_scenario(path: Path) -> Scenario:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"scenario not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"scenario is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("scenario must be a JSON object")

    name = payload.get("name")
    if not isinstance(name, str) or not name.strip():
        name = path.stem
    start_state = _resolve_path(path, _require_str(payload, "start_state"))
    memory_raw = payload.get("memory")
    memory = _resolve_path(path, memory_raw) if isinstance(memory_raw, str) and memory_raw.strip() else None
    sav_raw = payload.get("sav")
    sav = _resolve_path(path, sav_raw) if isinstance(sav_raw, str) and sav_raw.strip() else None
    max_turns = payload.get("max_turns", 80)
    if not isinstance(max_turns, int) or max_turns < 1:
        raise ValueError("scenario max_turns must be an integer >= 1")
    success = _parse_success(payload.get("success"))
    metrics_raw = payload.get("metrics")
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise ValueError("scenario metrics must be a non-empty list")
    metrics = tuple(_parse_metric(item, index) for index, item in enumerate(metrics_raw))
    ids = [metric.id for metric in metrics]
    if len(ids) != len(set(ids)):
        raise ValueError("scenario metric ids must be unique")
    raw_goal = payload.get("goal")
    goal = raw_goal.strip() if isinstance(raw_goal, str) and raw_goal.strip() else None
    return Scenario(
        name=name.strip(),
        path=path,
        start_state=start_state,
        memory=memory,
        sav=sav,
        max_turns=max_turns,
        success=success,
        metrics=metrics,
        raw=payload,
        goal=goal,
    )
