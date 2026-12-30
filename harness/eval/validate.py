"""Deterministic preflight validation for eval scenarios and suites."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Sequence

from env.paths import configured_rom_path, default_rom_path, resolve_sym_path
from env.pokered_names import MAP_NAMES, MOVE_NAMES
from env.symbols import parse_sym_file
from harness.eval.runner import HARD_MAX_TURNS, REQUIRED_EVAL_LABELS
from harness.eval.scenario import (
    METRIC_KINDS,
    SUCCESS_KINDS,
    MetricDef,
    Scenario,
    SuccessDef,
    Suite,
    _SAFE_ID_RE,
    load_scenario,
    load_suite,
    override_scenario_states_dir,
    suite_from_scenarios,
)
from harness.meta import BADGE_ORDER, MILESTONES

KNOWN_MILESTONES: frozenset[str] = frozenset(m.key for m in MILESTONES)
KNOWN_BADGES: frozenset[str] = frozenset(b.lower() for b in BADGE_ORDER)
KNOWN_MOVES: frozenset[str] = frozenset(name.lower() for name in MOVE_NAMES.values())
MAX_EVENT_FLAG: int = 320 * 8 - 1
MAX_PARTY_SIZE: int = 6


def _compile_regex(pattern: Any, *, label: str, errors: list[str]) -> re.Pattern[str] | None:
    if not isinstance(pattern, str) or not pattern.strip():
        errors.append(f"{label} must be a non-empty regex string")
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        errors.append(f"{label} is not a valid regex ({exc}): {pattern!r}")
        return None


def _validate_success(success: SuccessDef, errors: list[str]) -> None:
    kind = success.kind
    spec = success.spec
    if kind not in SUCCESS_KINDS:
        errors.append(f"unknown success kind {kind!r}")
        return

    if kind == "milestone":
        target = str(spec.get("milestone") or "").strip().lower()
        if not target:
            errors.append("success milestone requires a non-empty milestone key")
        elif target not in KNOWN_MILESTONES:
            errors.append(
                f"unknown milestone {spec.get('milestone')!r}; "
                f"must be one of MilestoneTracker's known milestones"
            )
    elif kind == "badge":
        badge = str(spec.get("badge") or "").strip().lower()
        if badge not in KNOWN_BADGES:
            errors.append(
                f"unknown badge {spec.get('badge')!r}; expected one of {', '.join(BADGE_ORDER)}"
            )
    elif kind == "badge_count_gte":
        n = spec.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1 or n > len(BADGE_ORDER):
            errors.append(
                f"success badge_count_gte n must be between 1 and {len(BADGE_ORDER)} (got {n!r})"
            )
    elif kind == "map_id":
        map_id = spec.get("map_id")
        if isinstance(map_id, bool) or not isinstance(map_id, int) or map_id < 0:
            errors.append(f"success map_id must be a non-negative integer (got {map_id!r})")
        elif map_id < 256:
            name = MAP_NAMES.get(map_id)
            if name is None or name.startswith("Unused Map "):
                errors.append(f"success map_id {map_id} is not a valid Gen 1 map id")
    elif kind == "event_flag":
        flag = spec.get("flag")
        if isinstance(flag, bool) or not isinstance(flag, int) or flag < 0 or flag > MAX_EVENT_FLAG:
            errors.append(
                f"success event_flag flag must be between 0 and {MAX_EVENT_FLAG} (got {flag!r})"
            )
    elif kind in {"bag_item", "screen_text"}:
        _compile_regex(spec.get("regex"), label=f"success {kind} regex", errors=errors)
    elif kind == "party_knows_move":
        move = str(spec.get("move") or "").strip()
        if not move:
            errors.append("success party_knows_move requires move")
        elif move.lower() not in KNOWN_MOVES:
            errors.append(f"unknown Gen 1 move in success party_knows_move: {move!r}")
    elif kind == "party_count_gt":
        n = spec.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n >= MAX_PARTY_SIZE:
            errors.append(
                f"success party_count_gt n must be between 0 and {MAX_PARTY_SIZE - 1} (got {n!r})"
            )


def _validate_metric(metric: MetricDef, errors: list[str]) -> None:
    kind = metric.kind
    spec = metric.spec
    prefix = f"metric {metric.id!r}"
    if kind not in METRIC_KINDS:
        errors.append(f"{prefix} has unknown kind {kind!r}")
        return

    if kind in {"first_screen_text", "first_bag_item"}:
        _compile_regex(spec.get("regex"), label=f"{prefix} regex", errors=errors)
    elif kind == "first_party_move":
        move = str(spec.get("move") or "").strip()
        if not move or move.lower() not in KNOWN_MOVES:
            errors.append(f"{prefix} has unknown Gen 1 move {move!r}")
    elif kind == "first_party_count_gt":
        n = spec.get("n")
        if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n >= MAX_PARTY_SIZE:
            errors.append(f"{prefix} n must be between 0 and {MAX_PARTY_SIZE - 1}")
    elif kind == "count_actions_after":
        args_regex = spec.get("args_regex")
        if args_regex is not None:
            _compile_regex(args_regex, label=f"{prefix} args_regex", errors=errors)
        after = spec.get("after")
        if isinstance(after, dict):
            if "screen_text" in after:
                _compile_regex(after.get("screen_text"), label=f"{prefix} after.screen_text", errors=errors)
            if "regex" in after:
                _compile_regex(after.get("regex"), label=f"{prefix} after.regex", errors=errors)
    elif kind == "count_turns_after":
        _compile_regex(spec.get("regex"), label=f"{prefix} regex", errors=errors)
        after = spec.get("after")
        after_compiled: re.Pattern[str] | None = None
        if isinstance(after, dict):
            if "screen_text" in after:
                after_compiled = _compile_regex(
                    after.get("screen_text"), label=f"{prefix} after.screen_text", errors=errors
                )
            elif "regex" in after:
                after_compiled = _compile_regex(
                    after.get("regex"), label=f"{prefix} after.regex", errors=errors
                )
        if spec.get("same_party_member") and after_compiled is not None and after_compiled.groups < 1:
            errors.append(
                f"{prefix} sets same_party_member=true but its after regex has no capture group"
            )
    elif kind == "count_pc_unchanged":
        _compile_regex(
            spec.get("after_screen_text"), label=f"{prefix} after_screen_text", errors=errors
        )
        if spec.get("target_regex") is not None:
            _compile_regex(spec.get("target_regex"), label=f"{prefix} target_regex", errors=errors)


def validate_scenario(
    scenario: Scenario,
    *,
    states_dir: Path | None = None,
) -> dict[str, Any]:
    errors: list[str] = []

    if not _SAFE_ID_RE.fullmatch(scenario.id):
        errors.append(f"unsafe scenario id {scenario.id!r}")
    if scenario.max_turns < 1 or scenario.max_turns > HARD_MAX_TURNS:
        errors.append(
            f"max_turns must be between 1 and {HARD_MAX_TURNS} (got {scenario.max_turns})"
        )
    if scenario.budget_usd is not None and (
        not math.isfinite(scenario.budget_usd) or scenario.budget_usd < 0
    ):
        errors.append(f"budget_usd must be finite and >= 0 (got {scenario.budget_usd!r})")

    effective = scenario
    if states_dir is not None:
        try:
            effective = override_scenario_states_dir(scenario, states_dir)
        except ValueError as exc:
            errors.append(str(exc))

    _validate_success(effective.success, errors)

    seen_metric_ids: set[str] = set()
    for metric in effective.metrics:
        if metric.id in seen_metric_ids:
            errors.append(f"duplicate metric id {metric.id!r}")
        seen_metric_ids.add(metric.id)
        _validate_metric(metric, errors)

    assets: dict[str, dict[str, Any]] = {
        "start_state": {
            "path": str(effective.start_state),
            "exists": effective.start_state.is_file(),
        }
    }
    missing_assets: list[str] = []
    if not effective.start_state.is_file():
        missing_assets.append("start_state")

    if effective.memory is not None:
        mem_exists = effective.memory.is_file()
        assets["memory"] = {"path": str(effective.memory), "exists": mem_exists}
        if not mem_exists:
            missing_assets.append("memory")
    if effective.sav is not None:
        sav_exists = effective.sav.is_file()
        assets["sav"] = {"path": str(effective.sav), "exists": sav_exists}
        if not sav_exists:
            missing_assets.append("sav")
    if effective.rom is not None:
        rom_exists = effective.rom.is_file()
        assets["rom"] = {"path": str(effective.rom), "exists": rom_exists}
        if not rom_exists:
            missing_assets.append("rom")

    return {
        "id": effective.id,
        "name": effective.name,
        "path": str(effective.path),
        "ok": len(errors) == 0,
        "errors": errors,
        "goal": effective.goal,
        "success": dict(effective.success.spec),
        "max_turns": effective.max_turns,
        "budget_usd": effective.budget_usd,
        "assets_ready": len(missing_assets) == 0,
        "assets": assets,
        "missing_assets": missing_assets,
    }


def _check_rom_asset(
    rom_path: Path | None,
    sym_path: Path | None,
) -> tuple[dict[str, Any], list[str], int]:
    errors: list[str] = []
    missing_count = 0

    explicit_rom = rom_path is not None
    effective_rom = rom_path or configured_rom_path() or default_rom_path()
    rom_exists = bool(effective_rom is not None and effective_rom.is_file())
    if explicit_rom and not rom_exists:
        missing_count += 1

    explicit_sym = sym_path is not None
    effective_sym: Path | None = sym_path
    if effective_sym is None and effective_rom is not None and rom_exists:
        effective_sym = resolve_sym_path(effective_rom)
    sym_exists = bool(effective_sym is not None and effective_sym.is_file())
    if explicit_sym and not sym_exists:
        missing_count += 1

    missing_labels: list[str] = []
    if sym_exists and effective_sym is not None:
        try:
            symbols = parse_sym_file(effective_sym)
            missing_labels = [
                label for label in REQUIRED_EVAL_LABELS if symbols.address(label) is None
            ]
            if missing_labels:
                errors.append(
                    f"symbol file {effective_sym} is missing required RAM labels: "
                    + ", ".join(missing_labels)
                )
        except Exception as exc:
            errors.append(f"failed to parse symbol file {effective_sym}: {exc}")

    rom_info = {
        "explicit": explicit_rom,
        "path": str(effective_rom) if effective_rom is not None else None,
        "exists": rom_exists,
        "sym_path": str(effective_sym) if effective_sym is not None else None,
        "sym_exists": sym_exists,
        "missing_sym_labels": missing_labels,
    }
    return rom_info, errors, missing_count


def validate_suite(
    suite: Suite,
    *,
    rom_path: Path | None = None,
    sym_path: Path | None = None,
    states_dir: Path | None = None,
    require_assets: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []

    if suite.default_preset is not None and suite.default_preset not in {"eval", "stream"}:
        errors.append(f"invalid suite default_preset {suite.default_preset!r}")
    if suite.default_max_turns is not None and (
        suite.default_max_turns < 1 or suite.default_max_turns > HARD_MAX_TURNS
    ):
        errors.append(
            f"suite default_max_turns must be between 1 and {HARD_MAX_TURNS} "
            f"(got {suite.default_max_turns})"
        )
    if suite.default_budget_usd is not None and (
        not math.isfinite(suite.default_budget_usd) or suite.default_budget_usd < 0
    ):
        errors.append(f"suite default_budget_usd must be finite and >= 0")

    if states_dir is not None:
        resolved_states = states_dir.expanduser().resolve()
        if resolved_states.exists() and not resolved_states.is_dir():
            errors.append(f"--states-dir must be a directory: {states_dir}")

    rom_info, rom_errors, rom_missing = _check_rom_asset(rom_path, sym_path)
    errors.extend(rom_errors)

    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    scenario_reports: list[dict[str, Any]] = []
    missing_asset_count = rom_missing

    for scenario in suite.scenarios:
        if scenario.id in seen_ids:
            errors.append(f"duplicate scenario id {scenario.id!r}")
        seen_ids.add(scenario.id)
        if scenario.name in seen_names:
            errors.append(f"duplicate scenario name {scenario.name!r}")
        seen_names.add(scenario.name)

        report = validate_scenario(scenario, states_dir=states_dir)
        scenario_reports.append(report)
        missing_asset_count += len(report["missing_assets"])

    schema_valid = len(errors) == 0 and all(item["ok"] for item in scenario_reports)
    assets_ready = missing_asset_count == 0
    ok = schema_valid and (assets_ready if require_assets else True)

    return {
        "ok": ok,
        "schema_valid": schema_valid,
        "assets_ready": assets_ready,
        "require_assets": require_assets,
        "suite": suite.name,
        "suite_path": str(suite.path) if suite.path is not None else None,
        "default_preset": suite.default_preset,
        "states_dir": str(states_dir.expanduser().resolve()) if states_dir is not None else None,
        "scenario_count": len(scenario_reports),
        "errors": errors,
        "rom": rom_info,
        "scenarios": scenario_reports,
        "missing_asset_count": missing_asset_count,
    }


def validate_paths(
    *,
    suite_path: Path | None = None,
    scenario_paths: Sequence[Path] = (),
    rom_path: Path | None = None,
    sym_path: Path | None = None,
    states_dir: Path | None = None,
    require_assets: bool = False,
) -> dict[str, Any]:
    try:
        if suite_path is not None:
            suite = load_suite(suite_path)
        else:
            loaded = [load_scenario(path) for path in scenario_paths]
            suite = suite_from_scenarios(loaded)
    except ValueError as exc:
        return {
            "ok": False,
            "schema_valid": False,
            "assets_ready": False,
            "require_assets": require_assets,
            "suite": suite_path.stem if suite_path is not None else "eval-suite",
            "suite_path": str(suite_path.resolve()) if suite_path is not None else None,
            "default_preset": None,
            "states_dir": str(states_dir.expanduser().resolve()) if states_dir is not None else None,
            "scenario_count": 0,
            "errors": [str(exc)],
            "rom": {
                "explicit": rom_path is not None,
                "path": str(rom_path) if rom_path is not None else None,
                "exists": bool(rom_path is not None and rom_path.is_file()),
                "sym_path": str(sym_path) if sym_path is not None else None,
                "sym_exists": bool(sym_path is not None and sym_path.is_file()),
                "missing_sym_labels": [],
            },
            "scenarios": [],
            "missing_asset_count": 0,
        }

    return validate_suite(
        suite,
        rom_path=rom_path,
        sym_path=sym_path,
        states_dir=states_dir,
        require_assets=require_assets,
    )


def _format_success_summary(spec: dict[str, Any]) -> str:
    kind = str(spec.get("kind") or "?")
    if kind == "milestone":
        return f"milestone:{spec.get('milestone')}"
    if kind == "badge":
        return f"badge:{spec.get('badge')}"
    if kind == "badge_count_gte":
        return f"badges>={spec.get('n')}"
    if kind == "map_id":
        mid = spec.get("map_id")
        label = MAP_NAMES.get(mid) if isinstance(mid, int) else None
        return f"map_id:{mid} ({label})" if label else f"map_id:{mid}"
    if kind == "event_flag":
        return f"event_flag:{spec.get('flag')}"
    if kind == "bag_item":
        return f"bag_item:{spec.get('regex')}"
    if kind == "party_knows_move":
        return f"move:{spec.get('move')}"
    if kind == "party_count_gt":
        return f"party>{spec.get('n')}"
    if kind == "screen_text":
        return f"screen_text:{spec.get('regex')}"
    return kind


def render_validation_report(report: dict[str, Any]) -> str:
    schema_label = "PASS" if report.get("schema_valid") else "FAIL"
    missing = int(report.get("missing_asset_count") or 0)
    assets_label = "READY" if report.get("assets_ready") else f"MISSING ({missing})"
    rom = report.get("rom") or {}
    rom_path = rom.get("path") or "not configured"
    rom_status = "ok" if rom.get("exists") else "missing"
    sym_status = "ok" if rom.get("sym_exists") else "missing"

    lines = [
        f"# Suite Validation: {report.get('suite') or 'eval-suite'}",
        "",
        f"- **Schema**: {schema_label}",
        f"- **Assets**: {assets_label}",
        f"- **ROM**: `{rom_path}` ({rom_status}; .sym {sym_status})",
    ]
    if report.get("states_dir"):
        lines.append(f"- **States dir override**: `{report['states_dir']}`")

    top_errors = report.get("errors") or []
    if top_errors:
        lines.append("")
        lines.append("## Suite Errors")
        for err in top_errors:
            lines.append(f"- {err}")

    scenarios = report.get("scenarios") or []
    if scenarios:
        lines.extend(
            [
                "",
                "| ID | Success | Turns | State | Schema |",
                "|---|---|---|---|---|",
            ]
        )
        for item in scenarios:
            state_asset = (item.get("assets") or {}).get("start_state") or {}
            state_status = "present" if state_asset.get("exists") else "missing"
            state_path = Path(str(state_asset.get("path") or "")).name or "—"
            schema_cell = "ok" if item.get("ok") else "ERROR"
            lines.append(
                f"| `{item.get('id')}` | `{_format_success_summary(item.get('success') or {})}` | "
                f"{item.get('max_turns')} | `{state_path}` ({state_status}) | {schema_cell} |"
            )
            for err in item.get("errors") or []:
                lines.append(f"  - error ({item.get('id')}): {err}")

    return "\n".join(lines)
