"""Typed scenario and suite definitions and JSON/YAML loaders."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import yaml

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
SUCCESS_KINDS = frozenset(
    {
        "party_knows_move",
        "party_count_gt",
        "bag_item",
        "screen_text",
        "map_id",
        "badge_count_gte",
        "badge",
        "milestone",
        "event_flag",
    }
)
FIRST_TURN_KINDS = frozenset(
    {
        "first_screen_text",
        "first_bag_item",
        "first_party_count_gt",
        "first_party_move",
    }
)


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def _slugify(text: str) -> str:
    raw = text.strip()
    if not raw or raw in {".", ".."} or "/" in raw or "\\" in raw or ".." in raw or raw.startswith("."):
        raise ValueError(f"invalid scenario name/id: {text!r}")
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("-")
    if not slug or not _SAFE_ID_RE.fullmatch(slug):
        raise ValueError(f"invalid scenario name/id: {text!r}")
    return slug


def _validate_explicit_id(text: str) -> str:
    raw = text.strip()
    if not _SAFE_ID_RE.fullmatch(raw):
        raise ValueError(
            f"scenario id must match [A-Za-z0-9][A-Za-z0-9_-]* (got {text!r})"
        )
    return raw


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
    id: str = ""
    budget_usd: float | None = None
    rom: Path | None = None
    description: str | None = None
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            object.__setattr__(self, "id", _slugify(self.name))
        else:
            _validate_explicit_id(self.id)


@dataclass(frozen=True)
class Suite:
    name: str
    path: Path | None
    scenarios: tuple[Scenario, ...]
    description: str | None = None
    default_max_turns: int | None = None
    default_budget_usd: float | None = None
    default_preset: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


def _read_structured_file(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{label} not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            payload = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"{label} is not valid YAML: {path}") from exc
    else:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be an object: {path}")
    return payload


def _require_str(payload: dict[str, Any], key: str, *, label: str = "scenario") -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} {key} must be a non-empty string")
    return value.strip()


def _parse_int_ge(value: Any, *, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _parse_optional_budget(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return parsed


def _resolve_path(anchor_path: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    repo_relative = (PROJECT_ROOT / candidate).resolve()
    if repo_relative.exists():
        return repo_relative
    beside = (anchor_path.parent / candidate).resolve()
    if beside.exists():
        return beside
    return repo_relative


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _parse_success(raw: Any) -> SuccessDef:
    if not isinstance(raw, dict):
        raise ValueError("scenario success must be an object")
    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in SUCCESS_KINDS:
        known = ", ".join(sorted(SUCCESS_KINDS))
        raise ValueError(f"unknown success kind {kind!r}; known: {known}")
    if kind == "party_knows_move" and not _non_empty_str(raw.get("move")):
        raise ValueError("success party_knows_move requires move")
    if kind == "party_count_gt":
        _parse_int_ge(raw.get("n"), name="success party_count_gt n", minimum=0)
    if kind == "bag_item" and not _non_empty_str(raw.get("regex")):
        raise ValueError("success bag_item requires regex")
    if kind == "screen_text" and not _non_empty_str(raw.get("regex")):
        raise ValueError("success screen_text requires regex")
    if kind == "map_id":
        _parse_int_ge(raw.get("map_id"), name="success map_id", minimum=0)
    if kind == "badge_count_gte":
        _parse_int_ge(raw.get("n"), name="success badge_count_gte n", minimum=1)
    if kind == "badge" and not _non_empty_str(raw.get("badge")):
        raise ValueError("success badge requires badge")
    if kind == "milestone" and not _non_empty_str(raw.get("milestone")):
        raise ValueError("success milestone requires milestone")
    if kind == "event_flag":
        _parse_int_ge(raw.get("flag"), name="success event_flag flag", minimum=0)
    return SuccessDef(kind=kind, spec=dict(raw))


def _parse_metric(raw: Any, index: int) -> MetricDef:
    if not isinstance(raw, dict):
        raise ValueError(f"metrics[{index}] must be an object")
    metric_id = raw.get("id")
    kind = raw.get("kind")
    if not isinstance(metric_id, str) or not metric_id.strip():
        raise ValueError(f"metrics[{index}] needs a non-empty id")
    if not isinstance(kind, str) or kind not in METRIC_KINDS:
        known = ", ".join(sorted(METRIC_KINDS))
        raise ValueError(f"metrics[{index}] unknown kind {kind!r}; known: {known}")
    spec = dict(raw)
    if kind in {"first_screen_text", "first_bag_item"} and not _non_empty_str(spec.get("regex")):
        raise ValueError(f"metric {metric_id} requires regex")
    if kind == "first_party_count_gt":
        _parse_int_ge(spec.get("n"), name=f"metric {metric_id} n", minimum=0)
    if kind == "first_party_move" and not _non_empty_str(spec.get("move")):
        raise ValueError(f"metric {metric_id} requires move")
    if kind == "tool_count" and not _non_empty_str(spec.get("tool")):
        raise ValueError(f"metric {metric_id} requires tool")
    if kind == "count_actions_after":
        if not _non_empty_str(spec.get("action")):
            raise ValueError(f"metric {metric_id} requires action")
        after = spec.get("after")
        if not isinstance(after, dict) or not after:
            raise ValueError(f"metric {metric_id} requires after")
    if kind == "count_turns_after":
        after = spec.get("after")
        if not isinstance(after, dict) or not after:
            raise ValueError(f"metric {metric_id} requires after")
        if not _non_empty_str(spec.get("regex")):
            raise ValueError(f"metric {metric_id} requires regex")
    if kind == "count_pc_unchanged" and not _non_empty_str(spec.get("after_screen_text")):
        raise ValueError(f"metric {metric_id} requires after_screen_text")
    if kind == "usage":
        field_name = spec.get("field")
        if not isinstance(field_name, str) or field_name not in {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        }:
            raise ValueError(
                f"metric {metric_id} usage field must be prompt_tokens, "
                "completion_tokens, or total_tokens"
            )
    return MetricDef(id=metric_id.strip(), kind=kind, spec=spec)


def _parse_scenario_dict(
    payload: dict[str, Any],
    *,
    anchor_path: Path,
    default_name: str,
    default_max_turns: int = 80,
    default_budget_usd: float | None = None,
) -> Scenario:
    name_raw = payload.get("name")
    if name_raw is None:
        name = default_name
    elif isinstance(name_raw, str) and name_raw.strip():
        name = name_raw.strip()
    else:
        raise ValueError("scenario name must be a non-empty string")

    id_raw = payload.get("id")
    if id_raw is None:
        scenario_id = _slugify(name)
    elif isinstance(id_raw, str) and id_raw.strip():
        scenario_id = _validate_explicit_id(id_raw)
    else:
        raise ValueError("scenario id must be a non-empty string")

    start_state = _resolve_path(anchor_path, _require_str(payload, "start_state"))

    memory_raw = payload.get("memory") if "memory" in payload else payload.get("memory_seed")
    if memory_raw is None:
        memory = None
    elif isinstance(memory_raw, str) and memory_raw.strip():
        memory = _resolve_path(anchor_path, memory_raw.strip())
    else:
        raise ValueError("scenario memory must be a non-empty string when provided")

    sav_raw = payload.get("sav")
    sav = _resolve_path(anchor_path, sav_raw.strip()) if isinstance(sav_raw, str) and sav_raw.strip() else None

    rom_raw = payload.get("rom")
    rom = _resolve_path(anchor_path, rom_raw.strip()) if isinstance(rom_raw, str) and rom_raw.strip() else None

    max_turns_raw = payload.get("max_turns", default_max_turns)
    max_turns = _parse_int_ge(max_turns_raw, name="scenario max_turns", minimum=1)

    budget_raw = payload.get("budget_usd", default_budget_usd)
    budget_usd = _parse_optional_budget(budget_raw, name="scenario budget_usd")

    success = _parse_success(payload.get("success"))

    if "metrics" in payload:
        metrics_raw = payload.get("metrics")
        if not isinstance(metrics_raw, list) or not metrics_raw:
            raise ValueError("scenario metrics must be a non-empty list")
        metrics = tuple(_parse_metric(item, index) for index, item in enumerate(metrics_raw))
        ids = [metric.id for metric in metrics]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario metric ids must be unique")
    else:
        metrics = ()

    goal: str | None = None
    if "goal" in payload or "eval_goal" in payload:
        raw_goal = payload.get("goal") if "goal" in payload else payload.get("eval_goal")
        if raw_goal is not None:
            if not isinstance(raw_goal, str) or not raw_goal.strip():
                raise ValueError("scenario goal must be a non-empty string")
            goal = raw_goal.strip()

    desc_raw = payload.get("description")
    description = desc_raw.strip() if isinstance(desc_raw, str) and desc_raw.strip() else None

    tags_raw = payload.get("tags") or []
    if not isinstance(tags_raw, list) or not all(isinstance(t, str) and t.strip() for t in tags_raw):
        raise ValueError("scenario tags must be a list of non-empty strings")
    tags = tuple(t.strip() for t in tags_raw)

    return Scenario(
        name=name,
        id=scenario_id,
        path=anchor_path,
        start_state=start_state,
        memory=memory,
        sav=sav,
        max_turns=max_turns,
        budget_usd=budget_usd,
        success=success,
        metrics=metrics,
        raw=payload,
        goal=goal,
        rom=rom,
        description=description,
        tags=tags,
    )


def load_scenario(
    path: Path,
    *,
    default_max_turns: int = 80,
    default_budget_usd: float | None = None,
) -> Scenario:
    resolved = path.resolve()
    payload = _read_structured_file(resolved, label="scenario")
    return _parse_scenario_dict(
        payload,
        anchor_path=resolved,
        default_name=resolved.stem,
        default_max_turns=default_max_turns,
        default_budget_usd=default_budget_usd,
    )


def suite_from_scenarios(
    scenarios: Sequence[Scenario],
    *,
    name: str | None = None,
    path: Path | None = None,
    description: str | None = None,
    default_max_turns: int | None = None,
    default_budget_usd: float | None = None,
    default_preset: str | None = None,
    raw: dict[str, Any] | None = None,
) -> Suite:
    if not scenarios:
        raise ValueError("suite must contain at least one scenario")
    seen_names: set[str] = set()
    seen_ids: set[str] = set()
    for scenario in scenarios:
        if scenario.name in seen_names:
            raise ValueError(f"duplicate scenario name in suite: {scenario.name!r}")
        if scenario.id in seen_ids:
            raise ValueError(f"duplicate scenario id in suite: {scenario.id!r}")
        seen_names.add(scenario.name)
        seen_ids.add(scenario.id)
    suite_name = name.strip() if isinstance(name, str) and name.strip() else (
        scenarios[0].name if len(scenarios) == 1 else "eval-suite"
    )
    return Suite(
        name=suite_name,
        path=path,
        scenarios=tuple(scenarios),
        description=description,
        default_max_turns=default_max_turns,
        default_budget_usd=default_budget_usd,
        default_preset=default_preset,
        raw=dict(raw) if raw is not None else {},
    )


def load_suite(path: Path) -> Suite:
    resolved = path.resolve()
    payload = _read_structured_file(resolved, label="suite")
    name_raw = payload.get("name")
    suite_name = name_raw.strip() if isinstance(name_raw, str) and name_raw.strip() else resolved.stem
    desc_raw = payload.get("description")
    description = desc_raw.strip() if isinstance(desc_raw, str) and desc_raw.strip() else None

    default_max_turns_raw = payload.get("default_max_turns", payload.get("max_turns"))
    default_max_turns = (
        _parse_int_ge(default_max_turns_raw, name="suite default_max_turns", minimum=1)
        if default_max_turns_raw is not None
        else None
    )
    default_budget_usd = _parse_optional_budget(
        payload.get("default_budget_usd", payload.get("budget_usd")),
        name="suite default_budget_usd",
    )
    preset_raw = payload.get("default_preset", payload.get("preset"))
    if preset_raw is not None and (
        not isinstance(preset_raw, str) or preset_raw not in {"eval", "stream"}
    ):
        raise ValueError(f"unknown suite preset {preset_raw!r}; expected 'eval' or 'stream'")

    entries = payload.get("scenarios")
    if not isinstance(entries, list) or not entries:
        raise ValueError("suite scenarios must be a non-empty list")

    loaded: list[Scenario] = []
    for index, entry in enumerate(entries):
        if isinstance(entry, str):
            if not entry.strip():
                raise ValueError(f"suite scenarios[{index}] path must be non-empty")
            scenario_path = _resolve_path(resolved, entry.strip())
            loaded.append(
                load_scenario(
                    scenario_path,
                    default_max_turns=default_max_turns or 80,
                    default_budget_usd=default_budget_usd,
                )
            )
        elif isinstance(entry, dict):
            loaded.append(
                _parse_scenario_dict(
                    entry,
                    anchor_path=resolved,
                    default_name=f"{suite_name}-{index + 1}",
                    default_max_turns=default_max_turns or 80,
                    default_budget_usd=default_budget_usd,
                )
            )
        else:
            raise ValueError(f"suite scenarios[{index}] must be a file path or scenario object")

    return suite_from_scenarios(
        loaded,
        name=suite_name,
        path=resolved,
        description=description,
        default_max_turns=default_max_turns,
        default_budget_usd=default_budget_usd,
        default_preset=preset_raw,
        raw=payload,
    )


def override_scenario_states_dir(scenario: Scenario, states_dir: Path) -> Scenario:
    base = states_dir.expanduser().resolve()
    if base.exists() and not base.is_dir():
        raise ValueError(f"states_dir must be a directory: {states_dir}")

    raw_start = scenario.raw.get("start_state")
    if isinstance(raw_start, str):
        raw_parts = Path(raw_start).parts
        if ".." in raw_parts:
            raise ValueError(
                f"scenario {scenario.id!r} start_state contains path traversal: {raw_start!r}"
            )
        filename = Path(raw_start).name
    else:
        filename = scenario.start_state.name

    if (
        not filename
        or filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(
            f"scenario {scenario.id!r} has invalid state filename for --states-dir: {filename!r}"
        )

    candidate = (base / filename).resolve()
    if candidate == base or candidate.parent != base:
        raise ValueError(
            f"resolved state path {candidate} escapes --states-dir {base}"
        )
    if os.path.commonpath([str(base), str(candidate)]) != str(base):
        raise ValueError(
            f"resolved state path {candidate} escapes --states-dir {base}"
        )
    return replace(scenario, start_state=candidate)


def override_suite_states_dir(suite: Suite, states_dir: Path) -> Suite:
    updated = tuple(
        override_scenario_states_dir(scenario, states_dir)
        for scenario in suite.scenarios
    )
    return replace(suite, scenarios=updated)

