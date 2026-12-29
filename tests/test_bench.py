from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch

_BENCH_PATH = Path(__file__).resolve().parent.parent / "scripts" / "bench.py"
_spec = importlib.util.spec_from_file_location("bench", _BENCH_PATH)
assert _spec and _spec.loader
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench"] = bench
_spec.loader.exec_module(bench)


def _write_run(run_dir: Path, *, milestones: int, turns: int, last_cost: float, model: str) -> None:
    run_dir.mkdir(parents=True)
    events: list[dict] = []
    for i in range(milestones):
        events.append({
            "type": "milestone",
            "turn_id": f"turn-{i:03d}",
            "payload": {
                "index": i,
                "total": 12,
                "label": f"Milestone {i}",
                "turn": i + 1,
                "run_cost_usd": round(last_cost * (i + 1) / max(milestones, 1), 4),
            },
        })
    for t in range(turns):
        events.append({
            "type": "llm_call",
            "payload": {"usage": {"run_cost_usd": round(last_cost * (t + 1) / turns, 4)}},
        })
        events.append({"type": "turn_finished", "payload": {"turn_index": t + 1, "status": "ok"}})
    (run_dir / "harness.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    (run_dir / "meta.json").write_text(json.dumps({
        "run_id": run_dir.name,
        "status": "stopped",
        "agent": {"name": "Gym Agent", "model": model},
    }))


def test_score_run_reads_milestones_turns_and_cost(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-a"
    _write_run(run_dir, milestones=3, turns=20, last_cost=0.05, model="openai/gpt-5-nano")

    result = bench.score_run(run_dir)

    assert result.milestones_reached == 3
    assert result.milestones_total == 12
    assert result.furthest == "Milestone 2"
    assert result.turns == 20
    assert result.cost_usd == 0.05
    assert result.model == "openai/gpt-5-nano"
    assert result.status == "stopped"


def test_score_run_handles_zero_milestones(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-empty"
    _write_run(run_dir, milestones=0, turns=5, last_cost=0.01, model="m")
    result = bench.score_run(run_dir)
    assert result.milestones_reached == 0
    assert result.furthest == "—"
    assert result.turns == 5


def test_leaderboard_ranks_by_milestones_then_cost() -> None:
    results = [
        bench.BenchResult("cheap-but-stuck", "r1", 2, 12, "Step outside", 40, 0.02, "stopped"),
        bench.BenchResult("furthest", "r2", 5, 12, "Reach Route 1", 60, 0.30, "stopped"),
        bench.BenchResult("tie-pricey", "r3", 2, 12, "Step outside", 30, 0.10, "stopped"),
    ]
    table = bench.render_leaderboard(results)
    lines = [line for line in table.splitlines() if line.startswith("|") and "Rank" not in line and "---" not in line]

    assert "`furthest`" in lines[0]
    assert "`cheap-but-stuck`" in lines[1]
    assert "`tie-pricey`" in lines[2]


def test_bench_shim_delegates_run_and_maps_flags() -> None:
    with patch.object(bench, "eval_main", return_value=0) as mock_eval:
        rc = bench.main([
            "run",
            "--scenario",
            "bench/scenarios/vermilion-cut.json",
            "--parallel",
            "2",
            "--budget",
            "1.5",
            "-o",
            "/tmp/out",
        ])
    assert rc == 0
    mock_eval.assert_called_once_with([
        "run",
        "--scenario",
        "bench/scenarios/vermilion-cut.json",
        "--workers",
        "2",
        "--budget-usd",
        "1.5",
        "--out",
        "/tmp/out",
    ])


def test_bench_shim_score_writes_json_and_markdown(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-a"
    _write_run(run_dir, milestones=2, turns=10, last_cost=0.02, model="openai/gpt-5-nano")
    out_json = tmp_path / "results.json"
    rc = bench.main(["score", str(run_dir), "-o", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
    assert out_json.with_suffix(".md").is_file()
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0]["milestones_reached"] == 2
