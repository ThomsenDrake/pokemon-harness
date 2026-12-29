"""Offline PokemonRunner replay and stuck-loop eval CLI.

    python -m harness.eval replay --state <path.state> --rom <rom> --turns N --model <id> --out <dir>
    python -m harness.eval.replay --compare a.json b.json
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

from env.emulator import PyBoyEmulator
from env.paths import PROJECT_ROOT
from env.symbols import parse_sym_file
from env.text_gen1 import classify_control
from harness.durable_memory import load_memory_file
from harness.eval.isolate import LIVE_PATH_ENV, build_eval_config
from harness.eval.local_env import LocalEnvClient
from harness.eval.metrics import (
    compute_metrics,
    facing_name,
    format_compare_table,
    interaction_target,
    text_box_holds_control,
)
from harness.eval.runner import REQUIRED_EVAL_LABELS as REQUIRED_LABELS
from harness.eval.runner import resolve_eval_sym
from harness.runtime.loop import PokemonRunner

DEFAULT_TURNS = 150
HARD_MAX_TURNS = 500
PUBLISH_NAMES = (
    "harness.jsonl",
    "env.jsonl",
    "metrics.json",
    "turns.json",
    "memory.json",
    "memory.json.live",
)


class ReplayRecorder:
    def __init__(
        self,
        *,
        until_map: int | None = None,
        until_objective: str | None = None,
    ) -> None:
        self.until_map = until_map
        self.until_objective = until_objective
        self.turns: list[dict[str, Any]] = []
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.target_hit = False
        self._runner: PokemonRunner | None = None
        self._obs: dict[str, Any] | None = None
        self._actions: list[dict[str, Any]] = []

    def attach(self, runner: PokemonRunner) -> None:
        self._runner = runner

    def snapshot(self, runner: PokemonRunner | None = None) -> dict[str, Any]:
        active = runner or self._runner
        assert active is not None
        state = active.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        facing = facing_name(pokemon)
        x, y = pokemon.get("x"), pokemon.get("y")
        objective = None
        try:
            selector = getattr(active._meta, "select_objective", active._meta.objective)
            current = selector(status, set(active._world))
            objective = current.key if current is not None else active._meta.guidance.key
        except Exception:
            objective = active._meta.guidance.key
        control = status.get("control") if isinstance(status.get("control"), str) else None
        if not control:
            control = classify_control(pokemon, status)
        in_dialogue = control == "DIALOGUE" if control else text_box_holds_control(pokemon)
        snap: dict[str, Any] = {
            "map_id": status.get("map_id"),
            "x": x,
            "y": y,
            "in_dialogue": in_dialogue,
            "objective": objective,
            "facing": facing,
            "target": interaction_target(
                x=x,
                y=y,
                facing=facing,
                objects=status.get("objects") if isinstance(status.get("objects"), list) else [],
                bg_objects=status.get("bg_objects") if isinstance(status.get("bg_objects"), list) else [],
            ),
            "exits": status.get("exits") if isinstance(status.get("exits"), list) else [],
        }
        if control:
            snap["control"] = control
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text:
            snap["screen_text"] = screen_text
        return snap

    def target_reached(self, snap: dict[str, Any]) -> bool:
        if self.until_map is not None and snap.get("map_id") == self.until_map:
            return True
        if self.until_objective is not None and snap.get("objective") == self.until_objective:
            return True
        return False

    def on_emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if event_type == "observation":
            self._obs = self.snapshot()
        elif event_type == "actions":
            calls = payload.get("tool_calls") or []
            recorded: list[dict[str, Any]] = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                args = call.get("args")
                recorded.append(
                    {
                        "tool": call.get("tool"),
                        "args": args if isinstance(args, dict) else {},
                    }
                )
            self._actions = recorded
        elif event_type == "llm_call":
            usage = payload.get("usage") or {}
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            if isinstance(prompt, int):
                self.prompt_tokens += prompt
            if isinstance(completion, int):
                self.completion_tokens += completion

    def on_turn_start(self) -> None:
        self._obs = None
        self._actions = []

    def on_turn_end(self, turn_no: int, _counted: bool) -> None:
        assert self._runner is not None
        after = self.snapshot()
        record = dict(self._obs or after)
        record["turn"] = turn_no
        record["actions"] = list(self._actions)
        if self._actions:
            last = self._actions[-1]
            record["action_tool"] = last.get("tool")
            record["action_args"] = last.get("args")
        else:
            record["action_tool"] = None
            record["action_args"] = None
        record["after_map_id"] = after.get("map_id")
        record["after_x"] = after.get("x")
        record["after_y"] = after.get("y")
        record["after_objective"] = after.get("objective")
        self.turns.append(record)
        if self.target_reached(after):
            self.target_hit = True
            self._runner._stop_event.set()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay PokemonRunner offline from a save-state and write stuck-loop metrics.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        help="Print a metrics table for two metrics.json files",
    )
    parser.add_argument("--state", type=Path, help="PyBoy save-state to load")
    parser.add_argument("--rom", type=Path, help="Game Boy ROM path")
    parser.add_argument("--sym", type=Path, help="Optional .sym labels file")
    parser.add_argument(
        "--turns",
        type=int,
        default=DEFAULT_TURNS,
        help=f"Turn cap (default {DEFAULT_TURNS}, max {HARD_MAX_TURNS})",
    )
    parser.add_argument("--model", help="Model id; defaults to POKEMON_AGENT_MODEL / provider default")
    parser.add_argument("--out", type=Path, help="Output directory for jsonl, memory copy, and metrics.json")
    parser.add_argument("--seed", type=int, help="Optional RNG seed")
    parser.add_argument("--memory", type=Path, help="Optional notes/memory json to seed the replay")
    parser.add_argument("--until-map", type=int, dest="until_map", help="Stop when this map id is reached")
    parser.add_argument(
        "--until-objective",
        dest="until_objective",
        help="Stop when this objective key is reached",
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.compare:
        return args
    missing = [name for name in ("state", "rom", "out") if getattr(args, name) is None]
    if missing:
        parser.error("replay requires --" + ", --".join(missing))
    if args.turns < 1:
        parser.error("--turns must be >= 1")
    if args.turns > HARD_MAX_TURNS:
        parser.error(f"--turns cannot exceed {HARD_MAX_TURNS}")
    if args.until_map is not None and args.until_objective is not None:
        parser.error("use only one of --until-map or --until-objective")
    return args


def compare_metrics(left_path: Path, right_path: Path) -> str:
    left = json.loads(left_path.read_text(encoding="utf-8"))
    right = json.loads(right_path.read_text(encoding="utf-8"))
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("metrics files must contain JSON objects")
    return format_compare_table(left, right)


def _refuse_live_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    live_roots = [
        (PROJECT_ROOT / "runs").resolve(),
        (PROJECT_ROOT / "states").resolve(),
    ]
    for root in live_roots:
        if resolved == root or root in resolved.parents:
            raise SystemExit(f"--out must not be inside {root}")


def note_counts_from_memory(payload: dict[str, Any] | None) -> tuple[int, int]:
    payload = payload or {}
    records = payload.get("note_records")
    active = 0
    archived = 0
    if isinstance(records, list) and records:
        for item in records:
            if not isinstance(item, dict):
                continue
            text = " ".join(str(item.get("text") or "").split())
            if not text:
                continue
            if item.get("archived") or item.get("source") == "human":
                archived += 1
            else:
                active += 1
        if active or archived:
            return active, archived
    for line in str(payload.get("notes") or "").splitlines():
        text = line.strip()
        if not text or text.startswith("CIRCUIT BREAKER:"):
            continue
        if text.startswith("[HUMAN]"):
            archived += 1
        else:
            active += 1
    return active, archived


def require_eval_memory_seed(
    runner: PokemonRunner,
    *,
    memory_path: Path | None,
    eval_memory: Path,
    allow_deferred: bool,
) -> None:
    if memory_path is None:
        return
    if runner.memory_seed_rejected_reason:
        raise SystemExit(
            f"--memory seed was rejected: {runner.memory_seed_rejected_reason}"
        )
    if runner.memory_seed_applied:
        seed_payload = load_memory_file(eval_memory) or {}
        seed_active, seed_archived = note_counts_from_memory(seed_payload)
        loaded = int(runner.memory_seed_notes_active_start or 0) + int(
            runner.memory_seed_notes_archived_start or 0
        )
        if seed_active + seed_archived > 0 and loaded == 0:
            raise SystemExit(
                "--memory seed had "
                f"{seed_active + seed_archived} notes/records but replay "
                "loaded 0 active+archived notes"
            )
        return
    if allow_deferred and not runner._durable_memory_applied:
        return
    raise SystemExit("--memory seed was not applied")


def _publish_staging(staging: Path, out_dir: Path) -> None:
    for name in PUBLISH_NAMES:
        dest = out_dir / name
        src = staging / name
        if src.exists():
            src.replace(dest)
        elif dest.exists():
            dest.unlink()
    src_states = staging / "states"
    dest_states = out_dir / "states"
    if src_states.exists():
        if dest_states.exists():
            shutil.rmtree(dest_states)
        src_states.replace(dest_states)
    elif dest_states.exists():
        shutil.rmtree(dest_states)


def run_replay(
    *,
    state_path: Path,
    rom_path: Path,
    out_dir: Path,
    turns: int = DEFAULT_TURNS,
    model: str | None = None,
    seed: int | None = None,
    memory_path: Path | None = None,
    until_map: int | None = None,
    until_objective: str | None = None,
    sym_path: Path | None = None,
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    if rom_path.suffix.lower() == ".gba":
        raise SystemExit("offline eval currently supports PyBoy Gen 1 ROMs only")
    if not state_path.is_file():
        raise SystemExit(f"save-state not found: {state_path}")
    if not rom_path.is_file():
        raise SystemExit(f"ROM not found: {rom_path}")
    if turns < 1 or turns > HARD_MAX_TURNS:
        raise SystemExit(f"--turns must be between 1 and {HARD_MAX_TURNS}")
    if memory_path is not None and not memory_path.is_file():
        raise SystemExit(f"memory file not found: {memory_path}")

    resolved_sym = resolve_eval_sym(rom_path, sym_path)
    symbols = parse_sym_file(resolved_sym)

    out_dir = out_dir.resolve()
    _refuse_live_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = out_dir / ".staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    eval_memory = staging / "memory.json"
    if memory_path is not None:
        shutil.copyfile(memory_path, eval_memory)

    eval_config = build_eval_config(memory_path=eval_memory, model=model, turns=turns)
    chosen_model = eval_config.resolved_model()

    if seed is not None:
        random.seed(seed)

    emulator = None
    client: LocalEnvClient | None = None
    try:
        factory = emulator_factory or (
            lambda rom, sym: PyBoyEmulator(rom, sym, use_env_sav=False)
        )
        emulator = factory(rom_path, resolved_sym)
        if seed is not None:
            pyboy = getattr(emulator, "pyboy", None)
            setter = getattr(pyboy, "set_seed", None) if pyboy is not None else None
            if callable(setter):
                setter(seed)
        client = LocalEnvClient(
            emulator=emulator,
            rom_path=rom_path,
            symbols=symbols,
            out_dir=staging,
            sym_path=resolved_sym,
        )
        client.load_state_file(state_path)

        def client_factory(_base_url: str) -> LocalEnvClient:
            assert client is not None
            return client

        recorder = ReplayRecorder(
            until_map=until_map,
            until_objective=until_objective,
        )
        try:
            runner = PokemonRunner(
                base_url="local://eval",
                load_state=None,
                client_factory=client_factory,
                config=eval_config,
                llm=llm,
                on_emit=recorder.on_emit,
                on_turn_start=recorder.on_turn_start,
                on_turn_end=recorder.on_turn_end,
            )
        except KeyError as exc:
            raise SystemExit(f"missing API key env var: {exc}") from None

        recorder.attach(runner)
        runner.force_memory_seed = memory_path is not None
        runner._prepare_durable_memory()
        runner._maybe_restore_durable_memory()
        require_eval_memory_seed(
            runner,
            memory_path=memory_path,
            eval_memory=eval_memory,
            allow_deferred=True,
        )
        start = recorder.snapshot(runner)
        if recorder.target_reached(start):
            metrics = compute_metrics(
                [],
                until_map=until_map,
                until_objective=until_objective,
            )
            metrics["target_reached"] = True
            metrics["target_reached_turn"] = 0
            if metrics.get("target"):
                metrics["target"]["reached"] = True
                metrics["target"]["turn"] = 0
        else:
            runner.run()
            metrics = compute_metrics(
                recorder.turns,
                until_map=until_map,
                until_objective=until_objective,
                prompt_tokens=recorder.prompt_tokens,
                completion_tokens=recorder.completion_tokens,
            )
        require_eval_memory_seed(
            runner,
            memory_path=memory_path,
            eval_memory=eval_memory,
            allow_deferred=False,
        )
        metrics["notes_active"] = int(runner.memory_seed_notes_active_start or 0)
        metrics["notes_archived"] = int(runner.memory_seed_notes_archived_start or 0)
        metrics["model"] = chosen_model
        metrics["turns_requested"] = turns
        (staging / "metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "turns.json").write_text(
            json.dumps(recorder.turns, indent=2) + "\n",
            encoding="utf-8",
        )
        _publish_staging(staging, out_dir)
        return metrics
    finally:
        if emulator is not None:
            try:
                emulator.stop()
            except Exception:
                pass
        if client is not None:
            client.close()
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compare:
        print(compare_metrics(Path(args.compare[0]), Path(args.compare[1])))
        return 0
    metrics = run_replay(
        state_path=args.state,
        rom_path=args.rom,
        out_dir=args.out,
        turns=args.turns,
        model=args.model,
        seed=args.seed,
        memory_path=args.memory,
        until_map=args.until_map,
        until_objective=args.until_objective,
        sym_path=args.sym,
    )
    print(f"turns: {metrics['turns']}")
    print(
        "tokens: "
        f"prompt={metrics['prompt_tokens']} "
        f"completion={metrics['completion_tokens']} "
        f"total={metrics['total_tokens']}"
    )
    print(f"metrics: {Path(args.out) / 'metrics.json'}")
    return 0


__all__ = [
    "DEFAULT_TURNS",
    "HARD_MAX_TURNS",
    "LIVE_PATH_ENV",
    "REQUIRED_LABELS",
    "ReplayRecorder",
    "build_eval_config",
    "build_parser",
    "compare_metrics",
    "main",
    "note_counts_from_memory",
    "parse_args",
    "require_eval_memory_seed",
    "resolve_eval_sym",
    "run_replay",
]


if __name__ == "__main__":
    sys.exit(main())
