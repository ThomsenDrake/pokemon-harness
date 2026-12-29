"""Suite report generation and A/B run comparison (Markdown + JSON)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from harness.eval.metrics import RunScore, aggregate_suite_metrics


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _cell(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        if abs(value) < 0.001:
            return f"{value:.6g}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _signed_delta(value: float | int | None, *, fmt: str = "num") -> str:
    if value is None:
        return "—"
    if fmt == "usd":
        if value < 0:
            return f"-${abs(value):.4f}"
        sign = "+" if value > 0 else ""
        return f"{sign}${value:.4f}"
    sign = "+" if value > 0 else ""
    if fmt == "pct":
        return f"{sign}{value * 100:.1f}pp"
    return f"{sign}{_cell(value)}"


def _parse_trial_index(dirname: str) -> int | None:
    for sep in ("_", "-"):
        prefix = f"trial{sep}"
        if dirname.startswith(prefix):
            try:
                return int(dirname[len(prefix):])
            except ValueError:
                return None
    return None


def _active_scenario_ids(run_dir: Path) -> list[str] | None:
    manifest = _read_json(run_dir / "manifest.json")
    if manifest is None:
        return None
    raw_scenarios = manifest.get("scenarios")
    if not isinstance(raw_scenarios, list):
        return None
    ids: list[str] = []
    for item in raw_scenarios:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]:
            ids.append(item["id"])
    return ids


def _unified_scenario_dirs(run_dir: Path) -> list[Path]:
    active_ids = _active_scenario_ids(run_dir)
    if active_ids is not None:
        return [
            run_dir / sid
            for sid in active_ids
            if not sid.startswith(".") and (run_dir / sid).is_dir()
        ]
    return [
        child
        for child in sorted(run_dir.iterdir())
        if child.is_dir() and not child.name.startswith(".")
    ]


def _has_unified_trials(run_dir: Path) -> bool:
    if _active_scenario_ids(run_dir) is not None:
        return True
    for child in run_dir.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        for trial_dir in child.glob("trial_*"):
            if trial_dir.is_dir() and (trial_dir / "metrics.json").is_file():
                return True
    return False


def _has_legacy_trials(run_dir: Path) -> bool:
    for variant_dir in run_dir.glob("variant-*"):
        if not variant_dir.is_dir():
            continue
        for trial_json in variant_dir.glob("trial-*/trial.json"):
            if trial_json.is_file():
                return True
    return False


def load_trial_results(run_dir: Path) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    if not run_dir.is_dir():
        return trials

    if not _has_unified_trials(run_dir) and _has_legacy_trials(run_dir):
        for variant_dir in sorted(p for p in run_dir.glob("variant-*") if p.is_dir()):
            batch = _read_json(variant_dir / "batch.json")
            active: set[int] | None = None
            if batch and isinstance(batch.get("trials"), list):
                active = {int(i) for i in batch["trials"] if isinstance(i, int)}
            for path in sorted(variant_dir.glob("trial-*/trial.json")):
                idx = _parse_trial_index(path.parent.name)
                if idx is None or (active is not None and idx not in active):
                    continue
                payload = _read_json(path)
                if payload is not None:
                    payload.setdefault("path", str(path))
                    trials.append(payload)
        return trials

    for child in _unified_scenario_dirs(run_dir):
        batch = _read_json(child / "batch.json")
        active = None
        if batch and isinstance(batch.get("trials"), list):
            active = {int(i) for i in batch["trials"] if isinstance(i, int)}
        for trial_dir in sorted(child.glob("trial_*")):
            if not trial_dir.is_dir():
                continue
            idx = _parse_trial_index(trial_dir.name)
            if idx is None or (active is not None and idx not in active):
                continue
            payload = _read_json(trial_dir / "metrics.json")
            if payload is not None:
                payload.setdefault("path", str(trial_dir / "metrics.json"))
                trials.append(payload)
    return trials


def _load_run_manifests(run_dir: Path) -> list[dict[str, Any]]:
    manifests: list[dict[str, Any]] = []
    if run_dir.is_dir():
        for child in _unified_scenario_dirs(run_dir):
            batch = _read_json(child / "batch.json")
            active: set[int] | None = None
            if batch and isinstance(batch.get("trials"), list):
                active = {int(i) for i in batch["trials"] if isinstance(i, int)}
            for trial_dir in sorted(child.glob("trial_*")):
                if not trial_dir.is_dir():
                    continue
                idx = _parse_trial_index(trial_dir.name)
                if idx is None or (active is not None and idx not in active):
                    continue
                manifest = _read_json(trial_dir / "manifest.json")
                if manifest is not None:
                    manifests.append(manifest)
    if not manifests:
        top = _read_json(run_dir / "manifest.json")
        if top is not None:
            manifests.append(top)
    return manifests


def _load_run_summary(run_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if run_path.is_file():
        loaded = _read_json(run_path)
        if loaded is None:
            raise ValueError(f"cannot read metrics JSON: {run_path}")
        if "scenarios" in loaded and "pass_rate" in loaded:
            return loaded, _load_run_manifests(run_path.parent)
        return aggregate_suite_metrics([loaded], suite_name=run_path.stem), _load_run_manifests(
            run_path.parent
        )
    if not run_path.is_dir():
        raise ValueError(f"run directory not found: {run_path}")
    trials = load_trial_results(run_path)
    manifests = _load_run_manifests(run_path)
    top_metrics = _read_json(run_path / "metrics.json")
    if top_metrics is not None and "scenarios" in top_metrics and "pass_rate" in top_metrics:
        return top_metrics, manifests
    top_manifest = _read_json(run_path / "manifest.json")
    suite_name = str((top_manifest or {}).get("suite") or run_path.name)
    return aggregate_suite_metrics(trials, suite_name=suite_name), manifests


def render_suite_report(summary: dict[str, Any]) -> str:
    suite = str(summary.get("suite") or "eval-suite")
    trial_count = int(summary.get("trial_count") or 0)
    passed_count = int(summary.get("passed_count") or 0)
    pass_rate = float(summary.get("pass_rate") or 0.0)
    mean_turns = _cell(summary.get("mean_turns"))
    median_turns = _cell(summary.get("median_turns"))
    total_cost = float(summary.get("total_cost_usd") or 0.0)
    wall_s = _cell(summary.get("total_wall_seconds"))
    hashes = summary.get("comparability_hashes") or []

    lines = [
        f"# Eval Report: {suite}",
        "",
        f"- **Trials**: {passed_count}/{trial_count} passed ({pass_rate:.1%})",
        f"- **Turns**: mean {mean_turns} / median {median_turns}",
        f"- **Cost**: ${total_cost:.4f} (prompt={summary.get('total_prompt_tokens', 0)}, completion={summary.get('total_completion_tokens', 0)})",
        f"- **Wall time**: {wall_s}s",
        f"- **Comparability hashes**: {', '.join(f'`{h[:12]}`' for h in hashes) if hashes else '—'}",
        "",
        "## Scenarios",
        "",
        "| Scenario | Passed | Pass rate | Mean turns | Median turns | Cost (USD) | Repeat errors | Hash |",
        "|---|---|---|---|---|---|---|---|",
    ]
    scenarios = summary.get("scenarios")
    scenario_map: dict[str, Any] = scenarios if isinstance(scenarios, dict) else {}
    for sid, row in scenario_map.items():
        if not isinstance(row, dict):
            continue
        s_passed = int(row.get("passed") or 0)
        s_trials = int(row.get("trials") or 0)
        s_rate = float(row.get("pass_rate") or 0.0)
        s_cost = float(row.get("total_cost_usd") or 0.0)
        repeats = row.get("repeat_error_totals") or {}
        repeat_text = (
            ", ".join(f"{k}={v}" for k, v in repeats.items()) if isinstance(repeats, dict) and repeats else "0"
        )
        s_hashes = row.get("comparability_hashes") or []
        hash_text = ", ".join(f"`{h[:10]}`" for h in s_hashes) if s_hashes else "—"
        lines.append(
            f"| {row.get('name') or sid} | {s_passed}/{s_trials} | {s_rate:.0%} | "
            f"{_cell(row.get('mean_turns'))} | {_cell(row.get('median_turns'))} | "
            f"${s_cost:.4f} | {repeat_text} | {hash_text} |"
        )

    for sid, row in scenario_map.items():
        if not isinstance(row, dict):
            continue
        lines.extend(["", f"### {row.get('name') or sid}"])
        tool_counts = row.get("tool_counts") or {}
        top_tools = sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        tools_text = ", ".join(f"{name}:{count}" for name, count in top_tools) if top_tools else "—"
        lines.append(
            f"- **Diagnostics**: update_memory_rate={_cell(row.get('update_memory_rate'))}, "
            f"stalls={row.get('stall_count', 0)}, "
            f"journal_entries_mean={_cell(row.get('factual_journal_entries_mean'))}, "
            f"tools=[{tools_text}]"
        )
        metrics = row.get("metrics")
        if isinstance(metrics, dict) and metrics:
            lines.extend(
                [
                    "",
                    "| Metric | Median | Min | Max | N |",
                    "|---|---|---|---|---|",
                ]
            )
            for mid, stats in metrics.items():
                st = stats if isinstance(stats, dict) else {}
                lines.append(
                    f"| {mid} | {_cell(st.get('median'))} | {_cell(st.get('min'))} | "
                    f"{_cell(st.get('max'))} | {st.get('n', 0)} |"
                )

    return "\n".join(lines)


def write_suite_report(
    run_dir: Path,
    *,
    trials: list[dict[str, Any]] | None = None,
    suite_name: str | None = None,
) -> dict[str, Any]:
    if trials is None:
        if not run_dir.is_dir():
            raise ValueError(f"run directory not found: {run_dir}")
        if (run_dir / "turns.json").is_file():
            raise ValueError(
                f"refusing to write suite report into replay directory: {run_dir}"
            )
        loaded_trials = load_trial_results(run_dir)
        if not loaded_trials:
            existing = _read_json(run_dir / "metrics.json")
            if existing is not None and not (
                isinstance(existing.get("scenarios"), dict) and "pass_rate" in existing
            ):
                raise ValueError(
                    f"refusing to overwrite non-suite metrics.json in {run_dir}; "
                    "pass a suite run directory"
                )
    else:
        loaded_trials = trials
    if suite_name is None:
        manifest = _read_json(run_dir / "manifest.json")
        suite_name = str((manifest or {}).get("suite") or run_dir.name)
    summary = aggregate_suite_metrics(loaded_trials, suite_name=suite_name)
    markdown = render_suite_report(summary)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(markdown + "\n", encoding="utf-8")
    return summary


def _summarize_manifests(manifests: list[dict[str, Any]]) -> dict[str, Any]:
    presets: list[str] = []
    models: list[str] = []
    prompts: list[str] = []
    tools: list[str] = []
    seeds: list[str | None] = []
    roms: list[str | None] = []
    success_specs: list[Any] = []
    configs: dict[str, list[Any]] = {}

    for m in manifests:
        raw_cfg = m.get("config")
        cfg: dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
        preset = cfg.get("preset")
        if isinstance(preset, str) and preset not in presets:
            presets.append(preset)
        raw_runtime = m.get("runtime")
        runtime: dict[str, Any] = raw_runtime if isinstance(raw_runtime, dict) else {}
        model = runtime.get("resolved_model") or cfg.get("model")
        if isinstance(model, str) and model not in models:
            models.append(model)
        p_sha = m.get("system_prompt_sha256")
        if isinstance(p_sha, str) and p_sha not in prompts:
            prompts.append(p_sha)
        t_sha = m.get("tools_sha256") or m.get("tool_schemas_sha256")
        if isinstance(t_sha, str) and t_sha not in tools:
            tools.append(t_sha)
        seed = m.get("memory_seed_sha256")
        if seed not in seeds:
            seeds.append(seed if isinstance(seed, str) else None)
        rom = m.get("rom_sha256")
        if rom not in roms:
            roms.append(rom if isinstance(rom, str) else None)
        raw_scen = m.get("scenario")
        if isinstance(raw_scen, dict) and isinstance(raw_scen.get("success"), dict):
            s_val = raw_scen["success"]
            if s_val not in success_specs:
                success_specs.append(s_val)
        for key in (
            "guidance_mode",
            "rom_oracle_nav",
            "semantic_actions",
            "puzzle_state",
            "strategy_prompt",
            "factual_journal",
            "free_memory_turn",
            "auto_rollback",
            "history_turns",
        ):
            if key in cfg:
                vals = configs.setdefault(key, [])
                if cfg[key] not in vals:
                    vals.append(cfg[key])

    return {
        "presets": presets,
        "models": models,
        "system_prompt_sha256": prompts,
        "tools_sha256": tools,
        "memory_seed_sha256": seeds,
        "rom_sha256": roms,
        "scenario_success": success_specs,
        "config_flags": configs,
    }


def _manifest_differences(
    base_info: dict[str, Any], cand_info: dict[str, Any]
) -> list[str]:
    diffs: list[str] = []
    for label, key in (
        ("preset", "presets"),
        ("model", "models"),
        ("system_prompt_sha256", "system_prompt_sha256"),
        ("tools_sha256", "tools_sha256"),
        ("memory_seed_sha256", "memory_seed_sha256"),
        ("rom_sha256", "rom_sha256"),
        ("scenario.success", "scenario_success"),
    ):
        b_val = base_info.get(key)
        c_val = cand_info.get(key)
        if b_val != c_val:
            diffs.append(f"{label}: {b_val} -> {c_val}")
    b_flags = base_info.get("config_flags") or {}
    c_flags = cand_info.get("config_flags") or {}
    for flag in sorted(set(b_flags) | set(c_flags)):
        if b_flags.get(flag) != c_flags.get(flag):
            diffs.append(f"config.{flag}: {b_flags.get(flag)} -> {c_flags.get(flag)}")
    return diffs


def _opt_diff(a: Any, b: Any) -> float | None:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return round(float(b) - float(a), 6)
    return None


def _repeat_deltas(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, int]:
    keys = sorted(set(base) | set(cand))
    return {key: int(cand.get(key, 0)) - int(base.get(key, 0)) for key in keys}


def render_comparison_markdown(diff: dict[str, Any]) -> str:
    base = diff["baseline"]
    cand = diff["candidate"]
    deltas = diff["deltas"]
    comp = diff["comparability"]
    status = "MATCH" if comp["hashes_match"] else "DIFFER"

    lines = [
        "# Eval A/B Comparison",
        "",
        f"- **Baseline**: `{base['path']}` ({base['suite']}, {base['trial_count']} trials)",
        f"- **Candidate**: `{cand['path']}` ({cand['suite']}, {cand['trial_count']} trials)",
        f"- **Comparability**: **{status}**",
    ]
    if comp["differences"]:
        for item in comp["differences"]:
            lines.append(f"  - {item}")
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "| Metric | Baseline | Candidate | Delta |",
            "|---|---|---|---|",
            f"| Pass rate | {base['pass_rate']:.1%} | {cand['pass_rate']:.1%} | {_signed_delta(deltas['pass_rate'], fmt='pct')} |",
            f"| Mean turns | {_cell(base['mean_turns'])} | {_cell(cand['mean_turns'])} | {_signed_delta(deltas['mean_turns'])} |",
            f"| Median turns | {_cell(base['median_turns'])} | {_cell(cand['median_turns'])} | {_signed_delta(deltas['median_turns'])} |",
            f"| Total cost (USD) | ${base['total_cost_usd']:.4f} | ${cand['total_cost_usd']:.4f} | {_signed_delta(deltas['total_cost_usd'], fmt='usd')} |",
        ]
    )
    for key, delta in (deltas.get("repeat_errors") or {}).items():
        b_val = (base.get("repeat_error_totals") or {}).get(key, 0)
        c_val = (cand.get("repeat_error_totals") or {}).get(key, 0)
        lines.append(f"| repeat:{key} | {b_val} | {c_val} | {_signed_delta(delta)} |")

    lines.extend(
        [
            "",
            "## Per-Scenario Diff",
            "",
            "| Scenario | Base Pass | Cand Pass | Pass Delta | Base Med Turns | Cand Med Turns | Cost Delta | Hashes |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for sid, row in (diff.get("scenarios") or {}).items():
        b_pr = f"{row['baseline_pass_rate']:.0%}" if row["baseline_pass_rate"] is not None else "—"
        c_pr = f"{row['candidate_pass_rate']:.0%}" if row["candidate_pass_rate"] is not None else "—"
        hash_label = "match" if row["comparability_match"] else "differ"
        lines.append(
            f"| {sid} | {b_pr} | {c_pr} | {_signed_delta(row['pass_rate_delta'], fmt='pct')} | "
            f"{_cell(row['baseline_median_turns'])} | {_cell(row['candidate_median_turns'])} | "
            f"{_signed_delta(row['cost_delta'], fmt='usd')} | {hash_label} |"
        )
    return "\n".join(lines)


def compare_runs(
    baseline_dir: Path,
    candidate_dir: Path,
    *,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    base_summary, base_manifests = _load_run_summary(baseline_dir)
    cand_summary, cand_manifests = _load_run_summary(candidate_dir)

    base_hashes = list(base_summary.get("comparability_hashes") or [])
    cand_hashes = list(cand_summary.get("comparability_hashes") or [])
    hashes_match = bool(base_hashes) and set(base_hashes) == set(cand_hashes)

    base_meta = _summarize_manifests(base_manifests)
    cand_meta = _summarize_manifests(cand_manifests)
    differences = _manifest_differences(base_meta, cand_meta)
    if not hashes_match and not differences:
        differences.append(f"comparability_hash: {base_hashes} -> {cand_hashes}")

    base_scenarios = base_summary.get("scenarios") or {}
    cand_scenarios = cand_summary.get("scenarios") or {}
    scenario_diffs: dict[str, Any] = {}
    for sid in sorted(set(base_scenarios) | set(cand_scenarios)):
        b_row = base_scenarios.get(sid) or {}
        c_row = cand_scenarios.get(sid) or {}
        b_pr = b_row.get("pass_rate")
        c_pr = c_row.get("pass_rate")
        b_h = list(b_row.get("comparability_hashes") or [])
        c_h = list(c_row.get("comparability_hashes") or [])
        scenario_diffs[sid] = {
            "baseline_pass_rate": b_pr,
            "candidate_pass_rate": c_pr,
            "pass_rate_delta": _opt_diff(b_pr, c_pr),
            "baseline_median_turns": b_row.get("median_turns"),
            "candidate_median_turns": c_row.get("median_turns"),
            "median_turns_delta": _opt_diff(b_row.get("median_turns"), c_row.get("median_turns")),
            "baseline_cost_usd": b_row.get("total_cost_usd"),
            "candidate_cost_usd": c_row.get("total_cost_usd"),
            "cost_delta": _opt_diff(b_row.get("total_cost_usd"), c_row.get("total_cost_usd")),
            "repeat_error_deltas": _repeat_deltas(
                b_row.get("repeat_error_totals") or {},
                c_row.get("repeat_error_totals") or {},
            ),
            "comparability_match": bool(b_h) and set(b_h) == set(c_h),
        }

    diff: dict[str, Any] = {
        "baseline": {
            "path": str(baseline_dir),
            "suite": base_summary.get("suite"),
            "trial_count": base_summary.get("trial_count", 0),
            "pass_rate": float(base_summary.get("pass_rate") or 0.0),
            "mean_turns": base_summary.get("mean_turns"),
            "median_turns": base_summary.get("median_turns"),
            "total_cost_usd": float(base_summary.get("total_cost_usd") or 0.0),
            "repeat_error_totals": base_summary.get("repeat_error_totals") or {},
            "manifest": base_meta,
        },
        "candidate": {
            "path": str(candidate_dir),
            "suite": cand_summary.get("suite"),
            "trial_count": cand_summary.get("trial_count", 0),
            "pass_rate": float(cand_summary.get("pass_rate") or 0.0),
            "mean_turns": cand_summary.get("mean_turns"),
            "median_turns": cand_summary.get("median_turns"),
            "total_cost_usd": float(cand_summary.get("total_cost_usd") or 0.0),
            "repeat_error_totals": cand_summary.get("repeat_error_totals") or {},
            "manifest": cand_meta,
        },
        "deltas": {
            "pass_rate": _opt_diff(base_summary.get("pass_rate"), cand_summary.get("pass_rate")),
            "mean_turns": _opt_diff(base_summary.get("mean_turns"), cand_summary.get("mean_turns")),
            "median_turns": _opt_diff(base_summary.get("median_turns"), cand_summary.get("median_turns")),
            "total_cost_usd": _opt_diff(
                base_summary.get("total_cost_usd"), cand_summary.get("total_cost_usd")
            ),
            "repeat_errors": _repeat_deltas(
                base_summary.get("repeat_error_totals") or {},
                cand_summary.get("repeat_error_totals") or {},
            ),
        },
        "comparability": {
            "hashes_match": hashes_match,
            "baseline_hashes": base_hashes,
            "candidate_hashes": cand_hashes,
            "differences": differences,
        },
        "scenarios": scenario_diffs,
    }
    markdown = render_comparison_markdown(diff)
    diff["markdown"] = markdown

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_payload = {k: v for k, v in diff.items() if k != "markdown"}
        (out_dir / "compare.json").write_text(
            json.dumps(json_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (out_dir / "compare.md").write_text(markdown + "\n", encoding="utf-8")

    return diff


def aggregate_trials(trials: list[dict[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for trial in trials:
        variant = str(trial.get("variant") or "?")
        by_variant.setdefault(variant, []).append(trial)

    variants: dict[str, Any] = {}
    for variant, rows in sorted(by_variant.items()):
        metric_ids: list[str] = []
        for row in rows:
            raw_metrics = row.get("metrics")
            if isinstance(raw_metrics, dict):
                for key in raw_metrics:
                    if key not in metric_ids:
                        metric_ids.append(key)
        successes = sum(1 for row in rows if row.get("success") is True)
        metric_summary: dict[str, Any] = {}
        for metric_id in metric_ids:
            numbers: list[float] = []
            for row in rows:
                raw_metrics = row.get("metrics")
                metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
                value = metrics.get(metric_id)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                numbers.append(float(value))
            metric_summary[metric_id] = {
                "n": len(numbers),
                "median": float(statistics.median(numbers)) if numbers else None,
                "min": min(numbers) if numbers else None,
                "max": max(numbers) if numbers else None,
            }
        variants[variant] = {
            "trials": len(rows),
            "successes": successes,
            "success_rate": (successes / len(rows)) if rows else 0.0,
            "metrics": metric_summary,
        }
    return {"variants": variants, "trial_count": len(trials)}


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Variant | Metric | Median | Min | Max | Success rate |",
        "|---|---|---|---|---|---|",
    ]
    raw_variants = summary.get("variants")
    variants: dict[str, Any] = raw_variants if isinstance(raw_variants, dict) else {}
    for variant, payload in variants.items():
        row = payload if isinstance(payload, dict) else {}
        rate = row.get("success_rate")
        rate_text = f"{rate:.0%}" if isinstance(rate, float) else "—"
        raw_metrics = row.get("metrics")
        metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
        if not metrics:
            lines.append(f"| {variant} | — | — | — | — | {rate_text} |")
            continue
        for metric_id, stats in metrics.items():
            stats_row = stats if isinstance(stats, dict) else {}
            lines.append(
                f"| {variant} | {metric_id} | {_cell(stats_row.get('median'))} | "
                f"{_cell(stats_row.get('min'))} | {_cell(stats_row.get('max'))} | {rate_text} |"
            )
    return "\n".join(lines)


def render_leaderboard(results: list[RunScore]) -> str:
    ranked = sorted(results, key=lambda r: (-r.milestones_reached, r.cost_usd, r.turns))
    lines = [
        "| Rank | Model | Milestones | Furthest reached | Turns | Cost (USD) | Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for rank, r in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | `{r.model}` | {r.milestones_reached}/{r.milestones_total} "
            f"| {r.furthest} | {r.turns} | ${r.cost_usd:.4f} | {r.status} |"
        )
    return "\n".join(lines)
