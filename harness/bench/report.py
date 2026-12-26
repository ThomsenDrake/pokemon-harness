"""Aggregate bench trials per variant into markdown and JSON."""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def _load_trial_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    payload.setdefault("path", str(path))
    return payload


def load_trial_results(out_dir: Path) -> list[dict[str, Any]]:
    trials: list[dict[str, Any]] = []
    if not out_dir.is_dir():
        return trials
    variant_dirs = sorted(path for path in out_dir.glob("variant-*") if path.is_dir())
    if variant_dirs:
        for variant_dir in variant_dirs:
            batch_path = variant_dir / "batch.json"
            active: set[int] | None = None
            if batch_path.is_file():
                try:
                    batch = json.loads(batch_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    batch = None
                if isinstance(batch, dict) and isinstance(batch.get("trials"), list):
                    active = {int(item) for item in batch["trials"] if isinstance(item, int)}
            for path in sorted(variant_dir.glob("trial-*/trial.json")):
                try:
                    index = int(path.parent.name.split("-", 1)[1])
                except (IndexError, ValueError):
                    continue
                if active is not None and index not in active:
                    continue
                payload = _load_trial_json(path)
                if payload is not None:
                    trials.append(payload)
        return trials
    for path in sorted(out_dir.rglob("trial.json")):
        payload = _load_trial_json(path)
        if payload is not None:
            trials.append(payload)
    return trials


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
                "median": _median(numbers),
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


def write_report(out_dir: Path) -> dict[str, Any]:
    trials = load_trial_results(out_dir)
    summary = aggregate_trials(trials)
    markdown = render_markdown(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(markdown + "\n", encoding="utf-8")
    return summary
