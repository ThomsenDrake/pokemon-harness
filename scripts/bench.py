#!/usr/bin/env python3
"""Compatibility shim delegating benchmark commands to ``harness.eval``.

Preferred CLI:
    python -m harness.eval run --scenario <path> --out <dir>
    python -m harness.eval report <run_dir>
    python -m harness.eval compare <baseline_dir> <candidate_dir>
    python -m harness.eval replay --state <path> --rom <rom> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from harness.eval.__main__ import main as eval_main
from harness.eval.metrics import BenchResult, TOTAL_MILESTONES, score_run_dir
from harness.eval.report import render_leaderboard

score_run = score_run_dir


def _print_and_save(results: list[BenchResult], out: Path | None) -> None:
    table = render_leaderboard(results)
    print("\n" + table + "\n")
    if out is not None:
        out.write_text(
            json.dumps([r.as_row() for r in results], indent=2) + "\n", encoding="utf-8"
        )
        out.with_suffix(".md").write_text(
            "# Gym Agent benchmark\n\n" + table + "\n", encoding="utf-8"
        )
        print(f"Wrote {out} and {out.with_suffix('.md')}")


def _map_run_argv(argv: list[str]) -> list[str]:
    mapped: list[str] = ["run"]
    i = 0
    while i < len(argv):
        token = argv[i]
        if token == "--parallel":
            mapped.append("--workers")
        elif token == "--budget":
            mapped.append("--budget-usd")
        elif token == "-o":
            mapped.append("--out")
        elif token.startswith("--parallel="):
            mapped.append("--workers=" + token.split("=", 1)[1])
        elif token.startswith("--budget="):
            mapped.append("--budget-usd=" + token.split("=", 1)[1])
        else:
            mapped.append(token)
        i += 1
    return mapped


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        return eval_main(["--help"])
    cmd = raw[0]
    if cmd == "score":
        parser = argparse.ArgumentParser(prog="scripts/bench.py score")
        parser.add_argument("run_dirs", nargs="+", type=Path)
        parser.add_argument("-o", "--out", type=Path, default=None)
        args = parser.parse_args(raw[1:])
        results = [score_run(d) for d in args.run_dirs]
        _print_and_save(results, args.out)
        return 0
    if cmd == "run":
        return eval_main(_map_run_argv(raw[1:]))
    if cmd in {"report", "compare", "replay"}:
        return eval_main(raw)
    return eval_main(raw)


__all__ = [
    "BenchResult",
    "TOTAL_MILESTONES",
    "main",
    "render_leaderboard",
    "score_run",
]


if __name__ == "__main__":
    sys.exit(main())
