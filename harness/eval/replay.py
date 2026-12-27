"""Offline Gym Agent replay and stuck-loop eval CLI.

    python -m harness.eval.replay --state <path.state> --rom <rom> --turns N --model <id> --out <dir>
    python -m harness.eval.replay --compare a.json b.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

from env.emulator import PyBoyEmulator
from env.paths import PROJECT_ROOT, resolve_sym_path
from env.symbols import parse_sym_file
from harness.eval.local_env import LocalEnvClient
from env.text_gen1 import classify_control
from harness.eval.metrics import (
    compute_metrics,
    facing_name,
    format_compare_table,
    interaction_target,
    text_box_holds_control,
)
from harness.durable_memory import load_memory_file, memory_mismatch_reason
from harness.examples.gym_agent import GymAgent
from harness.llm import resolve_agent_model

DEFAULT_TURNS = 150
HARD_MAX_TURNS = 500
LIVE_PATH_ENV = (
    "POKEMON_SAV_PATH",
    "POKEMON_SAV_WRITEBACK_PATH",
    "POKEMON_AGENT_MEMORY_PATH",
    "POKEMON_STREAM_STATUS_PATH",
    "POKEMON_FRAME_SINK",
)
REQUIRED_LABELS = (
    "wCurMap",
    "wXCoord",
    "wYCoord",
    "wFontLoaded",
    "hWY",
    "wSpritePlayerStateData1FacingDirection",
)
PUBLISH_NAMES = (
    "harness.jsonl",
    "env.jsonl",
    "metrics.json",
    "turns.json",
    "memory.json",
    "memory.json.live",
)


class EvalGymAgent(GymAgent):
    """Gym Agent that records per-turn snapshots and can stop on an eval target."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.eval_turns: list[dict[str, Any]] = []
        self.eval_prompt_tokens = 0
        self.eval_completion_tokens = 0
        self._eval_obs: dict[str, Any] | None = None
        self._eval_actions: list[dict[str, Any]] = []
        self._until_map: int | None = None
        self._until_objective: str | None = None
        self._target_hit = False
        self.force_memory_seed = False
        self.eval_notes_active_start: int | None = None
        self.eval_notes_archived_start: int | None = None
        self._eval_memory_play_time_bypass: str | None = None
        self._eval_memory_seed_logged = False
        self.eval_memory_seed_applied = False
        self.eval_memory_seed_rejected_reason: str | None = None

    def _durable_memory_mismatch_reason(
        self, stored: dict[str, Any], current: dict[str, Any]
    ) -> str | None:
        reason = memory_mismatch_reason(stored, current)
        # Savestate snapshots are often a minute behind the last memory write.
        # An explicit --memory seed is the scratchpad under test, so replay
        # loads it anyway. Live Continue still uses the play_time guard.
        if (
            self.force_memory_seed
            and isinstance(reason, str)
            and "ahead of save" in reason
        ):
            self._eval_memory_play_time_bypass = reason
            return None
        if self.force_memory_seed and reason:
            self.eval_memory_seed_rejected_reason = reason
        return reason

    def _maybe_restore_durable_memory(self, state: dict[str, Any] | None = None) -> None:
        was_applied = self._durable_memory_applied
        pending_before = self._durable_memory_pending
        super()._maybe_restore_durable_memory(state)
        if was_applied or not self._durable_memory_applied:
            return
        if pending_before is None or self.eval_memory_seed_rejected_reason:
            return
        self.eval_memory_seed_applied = True
        if self.eval_notes_active_start is None:
            self.eval_notes_active_start = len(self._active_note_records())
            self.eval_notes_archived_start = self._archived_note_count()
        if self.force_memory_seed and not self._eval_memory_seed_logged:
            self._log_forced_memory_seed()

    def _log_forced_memory_seed(self) -> None:
        active = self.eval_notes_active_start or 0
        archived = self.eval_notes_archived_start or 0
        bypass = self._eval_memory_play_time_bypass
        detail = f" ({bypass}; live play_time guard bypassed)" if bypass else ""
        message = (
            f"FORCE-LOADED replay memory seed: {active} active notes, "
            f"{archived} archived notes{detail}"
        )
        print(message, flush=True)
        self._emit_safe(
            "lifecycle",
            {
                "status": "eval_memory_seed_force_loaded",
                "notes_active": active,
                "notes_archived": archived,
                "play_time_bypass": bypass,
                "message": message,
            },
        )
        self._eval_memory_seed_logged = True

    def screenshot_bytes(self) -> bytes:
        getter = getattr(self._client, "get_screenshot_bytes", None)
        if callable(getter):
            png = getter()
            if isinstance(png, bytes):
                return png
        return super().screenshot_bytes()

    def emit(self, event_type: str, payload: dict[str, Any], **kwargs: Any) -> None:
        super().emit(event_type, payload, **kwargs)
        if event_type == "observation":
            # Capture the state the model actually saw, after cutscene autoplay
            # and the overworld settle wait.
            self._eval_obs = self._eval_snapshot()
        elif event_type == "actions":
            calls = payload.get("tool_calls") or []
            recorded: list[dict[str, Any]] = []
            for call in calls:
                if not isinstance(call, dict):
                    continue
                args = call.get("args")
                recorded.append({
                    "tool": call.get("tool"),
                    "args": args if isinstance(args, dict) else {},
                })
            self._eval_actions = recorded
        elif event_type == "llm_call":
            usage = payload.get("usage") or {}
            prompt = usage.get("prompt_tokens")
            completion = usage.get("completion_tokens")
            if isinstance(prompt, int):
                self.eval_prompt_tokens += prompt
            if isinstance(completion, int):
                self.eval_completion_tokens += completion

    def _play_one_turn(self) -> bool:
        self._eval_obs = None
        self._eval_actions = []
        counted = super()._play_one_turn()
        after = self._eval_snapshot()
        record = dict(self._eval_obs or after)
        record["turn"] = self._turn_counter
        record["actions"] = list(self._eval_actions)
        if self._eval_actions:
            last = self._eval_actions[-1]
            record["action_tool"] = last.get("tool")
            record["action_args"] = last.get("args")
        else:
            record["action_tool"] = None
            record["action_args"] = None
        record["after_map_id"] = after.get("map_id")
        record["after_x"] = after.get("x")
        record["after_y"] = after.get("y")
        record["after_objective"] = after.get("objective")
        self.eval_turns.append(record)
        if self._eval_target_reached(after):
            self._target_hit = True
            self._stop_event.set()
        return counted

    def _eval_snapshot(self) -> dict[str, Any]:
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        facing = facing_name(pokemon)
        x, y = pokemon.get("x"), pokemon.get("y")
        objective = None
        try:
            current = self._meta.objective(status, set(self._world))
            objective = current.key if current is not None else self._meta.guidance.key
        except Exception:
            objective = self._meta.guidance.key
        control = status.get("control") if isinstance(status.get("control"), str) else None
        if not control:
            control = classify_control(pokemon, status)
        in_dialogue = (
            control == "DIALOGUE" if control else text_box_holds_control(pokemon)
        )
        snapshot = {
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
            snapshot["control"] = control
        screen_text = status.get("screen_text")
        if isinstance(screen_text, str) and screen_text:
            snapshot["screen_text"] = screen_text
        return snapshot

    def _eval_target_reached(self, snapshot: dict[str, Any]) -> bool:
        if self._until_map is not None and snapshot.get("map_id") == self._until_map:
            return True
        if self._until_objective is not None and snapshot.get("objective") == self._until_objective:
            return True
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay the Gym Agent offline from a save-state and write stuck-loop metrics.",
    )
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="Print a metrics table for two metrics.json files")
    parser.add_argument("--state", type=Path, help="PyBoy save-state to load")
    parser.add_argument("--rom", type=Path, help="Game Boy ROM path")
    parser.add_argument("--sym", type=Path, help="Optional .sym labels file")
    parser.add_argument("--turns", type=int, default=DEFAULT_TURNS, help=f"Turn cap (default {DEFAULT_TURNS}, max {HARD_MAX_TURNS})")
    parser.add_argument("--model", help="Model id; defaults to POKEMON_AGENT_MODEL / provider default")
    parser.add_argument("--out", type=Path, help="Output directory for jsonl, memory copy, and metrics.json")
    parser.add_argument("--seed", type=int, help="Optional RNG seed")
    parser.add_argument("--memory", type=Path, help="Optional notes/memory json to seed the replay")
    parser.add_argument("--until-map", type=int, dest="until_map", help="Stop when this map id is reached")
    parser.add_argument("--until-objective", dest="until_objective", help="Stop when this objective key is reached")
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


@contextmanager
def isolated_eval_env(*, memory_path: Path, model: str | None, turns: int) -> Iterator[None]:
    """Point durable memory at the eval copy and hide live save/stream paths."""
    saved = {key: os.environ.get(key) for key in (
        *LIVE_PATH_ENV,
        "POKEMON_AGENT_MODEL",
        "POKEMON_MAX_TURNS",
        "POKEMON_STALL_TURNS",
    )}
    try:
        for key in LIVE_PATH_ENV:
            os.environ.pop(key, None)
        os.environ["POKEMON_AGENT_MEMORY_PATH"] = str(memory_path)
        os.environ["POKEMON_MAX_TURNS"] = str(turns)
        os.environ.pop("POKEMON_STALL_TURNS", None)
        if model:
            os.environ["POKEMON_AGENT_MODEL"] = model
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _refuse_live_out_dir(out_dir: Path) -> None:
    resolved = out_dir.resolve()
    live_roots = [
        (PROJECT_ROOT / "runs").resolve(),
        (PROJECT_ROOT / "states").resolve(),
    ]
    for root in live_roots:
        if resolved == root or root in resolved.parents:
            raise SystemExit(f"--out must not be inside {root}")


def resolve_eval_sym(rom_path: Path, sym_path: Path | None) -> Path:
    if sym_path is not None:
        if not sym_path.is_file():
            raise SystemExit(f"symbol file not found: {sym_path}")
        resolved = sym_path
    else:
        resolved = resolve_sym_path(rom_path)
        if resolved is None or not resolved.is_file():
            raise SystemExit(
                f"no .sym labels file found for {rom_path.name}; pass --sym or set POKEMON_SYM_PATH"
            )
    symbols = parse_sym_file(resolved)
    missing = [label for label in REQUIRED_LABELS if symbols.address(label) is None]
    if missing:
        raise SystemExit(
            f"symbol file {resolved} is missing RAM labels required for replay metrics: "
            + ", ".join(missing)
        )
    return resolved


def note_counts_from_memory(payload: dict[str, Any] | None) -> tuple[int, int]:
    """Count active and archived notes in a durable-memory seed."""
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
    agent: EvalGymAgent,
    *,
    memory_path: Path | None,
    eval_memory: Path,
    allow_deferred: bool,
) -> None:
    """Abort when an explicit --memory seed was rejected or never applied."""
    if memory_path is None:
        return
    if agent.eval_memory_seed_rejected_reason:
        raise SystemExit(
            f"--memory seed was rejected: {agent.eval_memory_seed_rejected_reason}"
        )
    if agent.eval_memory_seed_applied:
        seed_payload = load_memory_file(eval_memory) or {}
        seed_active, seed_archived = note_counts_from_memory(seed_payload)
        loaded = int(agent.eval_notes_active_start or 0) + int(
            agent.eval_notes_archived_start or 0
        )
        if seed_active + seed_archived > 0 and loaded == 0:
            raise SystemExit(
                "--memory seed had "
                f"{seed_active + seed_archived} notes/records but replay "
                "loaded 0 active+archived notes"
            )
        return
    if allow_deferred and not agent._durable_memory_applied:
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
    chosen_model = resolve_agent_model(model)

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

    if seed is not None:
        random.seed(seed)

    emulator = None
    client: LocalEnvClient | None = None
    try:
        with isolated_eval_env(memory_path=eval_memory, model=model, turns=turns):
            factory = emulator_factory or (lambda rom, sym: PyBoyEmulator(rom, sym))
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

            try:
                agent = EvalGymAgent(base_url="local://eval", load_state=None, client_factory=client_factory)
            except KeyError as exc:
                raise SystemExit(f"missing API key env var: {exc}") from None
            agent._until_map = until_map
            agent._until_objective = until_objective
            agent.force_memory_seed = memory_path is not None
            if llm is not None:
                agent._llm = llm
            agent._surface_manifest_context = {
                "start_state_path": state_path,
                "rom_path": rom_path,
                "memory_path": eval_memory,
                "emulator": {
                    "implementation": type(emulator).__name__,
                    "seed": seed,
                },
                "sampling": {"model": chosen_model},
            }
            # Restore before the turn-zero target check so --until-objective
            # sees the seeded world, and reject a bad seed before any model call.
            agent._prepare_durable_memory()
            agent._maybe_restore_durable_memory()
            require_eval_memory_seed(
                agent,
                memory_path=memory_path,
                eval_memory=eval_memory,
                allow_deferred=True,
            )
            start = agent._eval_snapshot()
            if agent._eval_target_reached(start):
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
                agent.run()
                metrics = compute_metrics(
                    agent.eval_turns,
                    until_map=until_map,
                    until_objective=until_objective,
                    prompt_tokens=agent.eval_prompt_tokens,
                    completion_tokens=agent.eval_completion_tokens,
                )
            model_surface = agent._emit_model_surface()
            require_eval_memory_seed(
                agent,
                memory_path=memory_path,
                eval_memory=eval_memory,
                allow_deferred=False,
            )
            notes_active = int(agent.eval_notes_active_start or 0)
            notes_archived = int(agent.eval_notes_archived_start or 0)
            metrics["notes_active"] = notes_active
            metrics["notes_archived"] = notes_archived
            metrics["model"] = chosen_model
            metrics["model_surface"] = model_surface
            metrics["turns_requested"] = turns
            (staging / "metrics.json").write_text(
                json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            (staging / "turns.json").write_text(
                json.dumps(agent.eval_turns, indent=2) + "\n",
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


if __name__ == "__main__":
    sys.exit(main())
