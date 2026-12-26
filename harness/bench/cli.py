"""CLI for headless Gym Agent A/B benchmarks.

    python -m harness.bench run --scenario bench/scenarios/<name>.json --variant A --trials N --max-turns T --out <dir>
    python -m harness.bench report --out <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from harness.bench.report import render_markdown, write_report
from harness.bench.runner import run_scenario
from harness.bench.variants import VARIANTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Headless Gym Agent A/B benchmark runner.",
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    run_p = sub.add_parser("run", help="Run trials for one scenario and variant")
    run_p.add_argument("--scenario", type=Path, required=True)
    run_p.add_argument("--variant", default="A", choices=sorted(VARIANTS))
    run_p.add_argument("--trials", type=int, default=1)
    run_p.add_argument("--max-turns", type=int, default=None)
    run_p.add_argument("--out", type=Path, required=True)
    run_p.add_argument("--parallel", type=int, default=1, help="Concurrent trials (default 1)")
    run_p.add_argument("--rom", type=Path, default=None, help="ROM path; default POKEMON_ROM_PATH")
    run_p.add_argument("--sym", type=Path, default=None, help="Optional .sym labels file")
    run_p.add_argument("--model", default=None, help="Model id; default POKEMON_AGENT_MODEL")
    run_p.add_argument("--seed", type=int, default=None)

    report_p = sub.add_parser("report", help="Aggregate trial.json files into a report")
    report_p.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "report":
        summary = write_report(args.out)
        print(render_markdown(summary))
        print(f"wrote {args.out / 'report.md'} and {args.out / 'summary.json'}")
        return 0

    result = run_scenario(
        scenario_path=args.scenario,
        variant_name=args.variant,
        trials=args.trials,
        max_turns=args.max_turns,
        out_dir=args.out,
        rom_path=args.rom,
        model=args.model,
        parallel=args.parallel,
        seed=args.seed,
        sym_path=args.sym,
    )
    print(render_markdown(result["summary"]))
    print(f"wrote {args.out / 'report.md'} and {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
