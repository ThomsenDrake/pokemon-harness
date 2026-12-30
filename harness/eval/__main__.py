"""Unified eval CLI: ``python -m harness.eval <run|validate|report|compare|replay>``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from harness.eval.replay import main as replay_main
from harness.eval.report import compare_runs, render_suite_report, write_suite_report
from harness.eval.runner import run_suite
from harness.eval.scenario import load_scenario, load_suite, suite_from_scenarios
from harness.eval.validate import render_validation_report, validate_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m harness.eval",
        description="Unified Pokemon harness evaluation runner, reporter, and A/B comparator.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    run_p = sub.add_parser("run", help="Run a scenario or suite of scenarios")
    run_p.add_argument("--suite", type=Path, default=None, help="Suite JSON/YAML file path")
    run_p.add_argument(
        "--scenario",
        type=Path,
        action="append",
        default=[],
        help="Scenario JSON/YAML file path (repeatable)",
    )
    run_p.add_argument("--preset", choices=("eval", "stream"), default=None)
    run_p.add_argument("--model", default=None, help="Model id override")
    run_p.add_argument("--provider", default=None, help="LLM provider override")
    run_p.add_argument("--trials", type=int, default=1, help="Trials per scenario (default 1)")
    run_p.add_argument("--workers", type=int, default=1, help="Parallel worker threads (default 1)")
    run_p.add_argument("--max-turns", type=int, default=None, dest="max_turns")
    run_p.add_argument("--budget-usd", type=float, default=None, dest="budget_usd")
    run_p.add_argument("--out", type=Path, required=True, help="Output directory for run artifacts")
    run_p.add_argument("--rom", type=Path, default=None, help="ROM path override")
    run_p.add_argument("--sym", type=Path, default=None, help="Optional .sym labels file")
    run_p.add_argument(
        "--states-dir",
        type=Path,
        default=None,
        dest="states_dir",
        help="Optional directory overriding scenario start_state paths by filename",
    )
    run_p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    run_p.add_argument(
        "--guidance-mode",
        choices=("none", "chapter", "walkthrough"),
        default=None,
        dest="guidance_mode",
    )
    run_p.add_argument(
        "--rom-oracle-nav",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="rom_oracle_nav",
    )
    run_p.add_argument(
        "--semantic-actions",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="semantic_actions",
    )
    run_p.add_argument(
        "--puzzle-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="puzzle_state",
    )
    run_p.add_argument(
        "--strategy-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="strategy_prompt",
    )
    run_p.add_argument(
        "--factual-journal",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="factual_journal",
    )
    run_p.add_argument(
        "--free-memory-turn",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="free_memory_turn",
    )

    validate_p = sub.add_parser(
        "validate", help="Validate scenario/suite schemas, predicates, and local asset readiness"
    )
    validate_p.add_argument("--suite", type=Path, default=None, help="Suite JSON/YAML file path")
    validate_p.add_argument(
        "--scenario",
        type=Path,
        action="append",
        default=[],
        help="Scenario JSON/YAML file path (repeatable)",
    )
    validate_p.add_argument("--rom", type=Path, default=None, help="Optional ROM path to verify")
    validate_p.add_argument("--sym", type=Path, default=None, help="Optional .sym labels file")
    validate_p.add_argument(
        "--states-dir",
        type=Path,
        default=None,
        dest="states_dir",
        help="Optional directory overriding scenario start_state paths by filename",
    )
    validate_p.add_argument(
        "--require-assets",
        action="store_true",
        dest="require_assets",
        help="Exit non-zero if any required ROM/state/memory asset is missing on disk",
    )
    validate_p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print pure JSON validation report to stdout",
    )

    report_p = sub.add_parser("report", help="Render report.md from an existing run directory")
    report_p.add_argument("run_dir", nargs="?", type=Path, default=None, help="Run directory")
    report_p.add_argument("--out", type=Path, default=None, help="Run directory (alias for positional)")

    compare_p = sub.add_parser("compare", help="Generate A/B comparison between two run directories")
    compare_p.add_argument("baseline", type=Path, help="Baseline run directory or metrics.json")
    compare_p.add_argument("candidate", type=Path, help="Candidate run directory or metrics.json")
    compare_p.add_argument("--out", type=Path, default=None, help="Directory to write compare.md and compare.json")
    compare_p.add_argument("--json", action="store_true", dest="as_json", help="Print JSON diff to stdout")

    sub.add_parser("replay", help="Delegate to offline stuck-loop replay (harness.eval.replay)")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.subcommand == "run":
        if args.suite is not None and args.scenario:
            parser.error("pass either --suite or --scenario, not both")
        if args.suite is None and not args.scenario:
            parser.error("run requires --suite or at least one --scenario")
        if args.trials < 1:
            parser.error("--trials must be >= 1")
        if args.workers < 1:
            parser.error("--workers must be >= 1")
    elif args.subcommand == "validate":
        if args.suite is not None and args.scenario:
            parser.error("pass either --suite or --scenario, not both")
        if args.suite is None and not args.scenario:
            parser.error("validate requires --suite or at least one --scenario")
    elif args.subcommand == "report":
        target = args.out or args.run_dir
        if target is None:
            parser.error("report requires a run directory (positional or --out)")
        args.target_dir = target
    return args


def _run_command(args: argparse.Namespace) -> int:
    if args.suite is not None:
        suite = load_suite(args.suite)
    else:
        scenarios = [load_scenario(path) for path in args.scenario]
        suite = suite_from_scenarios(scenarios)

    result: dict[str, Any] = run_suite(
        suite,
        out_dir=args.out,
        trials=args.trials,
        workers=args.workers,
        preset=args.preset,
        rom_path=args.rom,
        sym_path=args.sym,
        states_dir=args.states_dir,
        model=args.model,
        provider=args.provider,
        max_turns=args.max_turns,
        budget_usd=args.budget_usd,
        guidance_mode=args.guidance_mode,
        rom_oracle_nav=args.rom_oracle_nav,
        semantic_actions=args.semantic_actions,
        puzzle_state=args.puzzle_state,
        strategy_prompt=args.strategy_prompt,
        factual_journal=args.factual_journal,
        free_memory_turn=args.free_memory_turn,
        seed=args.seed,
    )
    print(render_suite_report(result["summary"]))
    print(f"wrote {args.out / 'report.md'} and {args.out / 'metrics.json'}")
    return 0


def _validate_command(args: argparse.Namespace) -> int:
    report = validate_paths(
        suite_path=args.suite,
        scenario_paths=args.scenario,
        rom_path=args.rom,
        sym_path=args.sym,
        states_dir=args.states_dir,
        require_assets=bool(args.require_assets),
    )
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_validation_report(report))
    return 0 if report["ok"] else 1


def _report_command(args: argparse.Namespace) -> int:
    target = args.target_dir
    summary = write_suite_report(target)
    print(render_suite_report(summary))
    print(f"wrote {target / 'report.md'} and {target / 'metrics.json'}")
    return 0


def _compare_command(args: argparse.Namespace) -> int:
    diff = compare_runs(args.baseline, args.candidate, out_dir=args.out)
    if args.as_json:
        payload = {k: v for k, v in diff.items() if k != "markdown"}
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(diff["markdown"])
    if args.out is not None:
        notice = f"wrote {args.out / 'compare.md'} and {args.out / 'compare.json'}"
        print(notice, file=sys.stderr if args.as_json else sys.stdout)
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "replay":
        return replay_main(raw[1:])
    args = parse_args(raw)
    if args.subcommand == "run":
        return _run_command(args)
    if args.subcommand == "validate":
        return _validate_command(args)
    if args.subcommand == "report":
        return _report_command(args)
    if args.subcommand == "compare":
        return _compare_command(args)
    return replay_main([])


if __name__ == "__main__":
    sys.exit(main())
