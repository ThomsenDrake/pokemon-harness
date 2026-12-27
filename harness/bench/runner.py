"""Run one or more headless Gym Agent trials from a scenario file."""
from __future__ import annotations

import json
import random
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

from env.emulator import PyBoyEmulator
from env.paths import configured_rom_path, default_rom_path, resolve_sym_path
from env.symbols import parse_sym_file
from harness.bench.isolate import (
    copy_if_file,
    isolated_bench_env,
    live_paths_from_env,
    refuse_live_out_dir,
    refuse_live_writes,
    snapshot_live_files,
)
from harness.bench.metrics import read_jsonl, score_trial, success_reached
from harness.bench.report import write_report
from harness.bench.scenario import Scenario, load_scenario
from harness.bench.variants import Variant, get_variant, variant_prompt
from harness.durable_memory import memory_mismatch_reason
from harness.eval.local_env import LocalEnvClient
from harness.eval.replay import resolve_eval_sym
from harness.examples.gym_agent import GymAgent, _cached
from harness.llm import resolve_agent_model

HARD_MAX_TURNS = 500


class BenchGymAgent(GymAgent):
    """Gym Agent wrapper that records RAM snapshots and stops on scenario success."""

    def __init__(self, *args: Any, variant: Variant, success: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._variant = variant
        self._success = success
        self.force_memory_seed = False
        self.success_hit = False
        self._eval_memory_play_time_bypass: str | None = None
        extra = variant.extra_fields
        if extra:
            self._bench_extra_fields = dict(extra)

    def _durable_memory_mismatch_reason(
        self, stored: dict[str, Any], current: dict[str, Any]
    ) -> str | None:
        reason = memory_mismatch_reason(stored, current)
        if (
            self.force_memory_seed
            and isinstance(reason, str)
            and "ahead of save" in reason
        ):
            self._eval_memory_play_time_bypass = reason
            return None
        return reason

    def screenshot_bytes(self) -> bytes:
        getter = getattr(self._client, "get_screenshot_bytes", None)
        if callable(getter):
            png = getter()
            if isinstance(png, bytes):
                return png
        return super().screenshot_bytes()

    def run(self) -> None:
        prompt = variant_prompt(self._variant)
        if prompt is not None:
            with self._lock:
                if not self._history:
                    self._history = [_cached(prompt)]
        elif not self._history:
            # Keep the live prompt path identical for variant A.
            pass
        self._emit_ram_snapshot()
        if self._success_now():
            self.success_hit = True
            return
        super().run()

    def _play_one_turn(self) -> bool:
        counted = super()._play_one_turn()
        self._emit_ram_snapshot()
        if self._success_now():
            self.success_hit = True
            self._stop_event.set()
        return counted

    def _ram_snapshot(self) -> dict[str, Any]:
        state = self.state()
        status = state.get("status") or {}
        pokemon = state.get("pokemon") or {}
        party_raw = status.get("party")
        party: list[Any] = party_raw if isinstance(party_raw, list) else []
        party_count = pokemon.get("party_count")
        if not isinstance(party_count, int):
            party_count = len(party)
        snapshot: dict[str, Any] = {
            "turn": self._turn_counter,
            "map_id": status.get("map_id", pokemon.get("map_id")),
            "x": pokemon.get("x"),
            "y": pokemon.get("y"),
            "screen_text": status.get("screen_text") or "",
            "control": status.get("control"),
            "in_front": status.get("in_front") or "",
            "facing": status.get("facing"),
            "bag": status.get("bag") if isinstance(status.get("bag"), list) else [],
            "party": party,
            "party_count": party_count,
            "box_count": self._box_count(),
        }
        return snapshot

    def _box_count(self) -> int | None:
        symbols = getattr(self._client, "symbols", None)
        emulator = getattr(self._client, "emulator", None)
        if symbols is None or emulator is None:
            return None
        address = symbols.address("wBoxCount")
        if address is None:
            return None
        try:
            return int(emulator.read_memory_byte(address))
        except Exception:
            return None

    def _emit_ram_snapshot(self) -> None:
        try:
            self.emit("ram_snapshot", self._ram_snapshot())
        except Exception:
            return

    def _success_now(self) -> bool:
        try:
            return success_reached(self._ram_snapshot(), self._success)
        except Exception:
            return False


def resolve_rom_path(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise SystemExit(f"ROM not found: {explicit}")
        return explicit
    configured = configured_rom_path()
    if configured is not None:
        return configured
    fallback = default_rom_path()
    if fallback is not None:
        return fallback
    raise SystemExit("ROM not found; pass --rom or set POKEMON_ROM_PATH")


def _trial_sav_paths(
    trial_dir: Path,
    scenario: Scenario,
    live_paths: list[Path],
    rom_path: Path,
) -> tuple[Path | None, Path | None]:
    """Copy a battery save whose stem matches the ROM so memory stays trial-local."""
    stem = rom_path.stem
    sav_dest = trial_dir / f"{stem}.sav"
    live_dest = trial_dir / f"{stem}.sav.live"
    copied = False
    if scenario.sav is not None and scenario.sav.stem == stem:
        copied = copy_if_file(scenario.sav, sav_dest)
        copy_if_file(Path(str(scenario.sav) + ".live"), live_dest)
    if not copied:
        for path in live_paths:
            if path.name == f"{stem}.sav" and copy_if_file(path, sav_dest):
                copied = True
            elif path.name == f"{stem}.sav.live":
                copy_if_file(path, live_dest)
    if not copied:
        return None, None
    if not live_dest.exists():
        shutil.copy2(sav_dest, live_dest)
    return sav_dest, live_dest


def run_trial(
    *,
    scenario: Scenario,
    variant: Variant,
    trial_index: int,
    out_dir: Path,
    max_turns: int,
    rom_path: Path,
    model: str | None,
    live_paths: list[Path],
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm: Any | None = None,
    sym_path: Path | None = None,
) -> dict[str, Any]:
    if scenario.memory is not None and not scenario.memory.is_file():
        raise SystemExit(f"memory snapshot not found: {scenario.memory}")
    if not scenario.start_state.is_file():
        raise SystemExit(f"start state not found: {scenario.start_state}")
    if rom_path.suffix.lower() == ".gba":
        raise SystemExit("headless bench currently supports PyBoy Gen 1 ROMs only")

    variant_dir = out_dir / f"variant-{variant.name}"
    variant_dir.mkdir(parents=True, exist_ok=True)
    final_dir = variant_dir / f"trial-{trial_index:03d}"
    trial_dir = variant_dir / f".trial-{trial_index:03d}.staging"
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True)

    memory_path = trial_dir / "memory.json"
    refuse_live_writes(
        [trial_dir, memory_path, Path(str(memory_path) + ".live"), trial_dir / "harness.jsonl"],
        live_paths,
    )
    snapshot_live_files(trial_dir, live_paths)
    if scenario.memory is not None:
        copy_if_file(scenario.memory, memory_path)
    sav_path, sav_writeback = _trial_sav_paths(trial_dir, scenario, live_paths, rom_path)
    if sav_path is not None:
        refuse_live_writes([sav_path, sav_writeback or sav_path], live_paths)

    resolved_sym = resolve_eval_sym(rom_path, sym_path)
    symbols = parse_sym_file(resolved_sym)
    chosen_model = resolve_agent_model(model)

    emulator = None
    client: LocalEnvClient | None = None
    model_surface: dict[str, Any] | None = None
    started = time.monotonic()
    try:
        try:
            with isolated_bench_env(
                memory_path=memory_path,
                sav_path=sav_path,
                sav_writeback=sav_writeback,
                model=model,
                turns=max_turns,
            ):
                factory = emulator_factory or (lambda rom, sym: PyBoyEmulator(rom, sym))
                emulator = factory(rom_path, resolved_sym)
                client = LocalEnvClient(
                    emulator=emulator,
                    rom_path=rom_path,
                    symbols=symbols,
                    out_dir=trial_dir,
                    run_id=f"bench-{variant.name}-{trial_index:03d}",
                    sym_path=resolved_sym,
                )
                client.load_state_file(scenario.start_state)

                def client_factory(_base_url: str) -> LocalEnvClient:
                    assert client is not None
                    return client

                try:
                    agent = BenchGymAgent(
                        base_url="local://bench",
                        load_state=None,
                        client_factory=client_factory,
                        variant=variant,
                        success=scenario.success,
                    )
                except KeyError as exc:
                    raise SystemExit(f"missing API key env var: {exc}") from None
                agent.force_memory_seed = scenario.memory is not None
                if llm is not None:
                    agent._llm = llm
                agent._surface_manifest_context = {
                    "scenario_id": scenario.name,
                    "start_state_path": scenario.start_state,
                    "rom_path": rom_path,
                    "memory_path": memory_path,
                    "emulator": {"implementation": type(emulator).__name__},
                    "sampling": {"model": chosen_model},
                    "assistance": {"bench_variant": variant.name},
                }
                agent._prepare_durable_memory()
                agent._maybe_restore_durable_memory()
                agent.run()
                model_surface = agent._emit_model_surface()
                success = bool(agent.success_hit or agent._success_now())
                turns = int(agent._turn_counter or 0)
        finally:
            if emulator is not None:
                try:
                    emulator.stop()
                except Exception:
                    pass
            if client is not None:
                client.close()

        wall_time_s = round(time.monotonic() - started, 3)
        events = read_jsonl(trial_dir / "harness.jsonl")
        scored = score_trial(
            scenario,
            events,
            max_turns=max_turns,
            success=success,
            turns=turns,
            wall_time_s=wall_time_s,
            model=chosen_model,
        )
        result = {
            "scenario": scenario.name,
            "variant": variant.name,
            "trial": trial_index,
            "model": chosen_model,
            "rom": rom_path.name,
            "model_surface": model_surface,
            **scored,
        }
        (trial_dir / "trial.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if final_dir.exists():
            shutil.rmtree(final_dir)
        trial_dir.replace(final_dir)
        return result
    except BaseException:
        if trial_dir.exists():
            shutil.rmtree(trial_dir, ignore_errors=True)
        raise


def _run_trial_job(payload: dict[str, Any]) -> dict[str, Any]:
    scenario = load_scenario(Path(payload["scenario"]))
    variant = get_variant(payload["variant"])
    return run_trial(
        scenario=scenario,
        variant=variant,
        trial_index=int(payload["trial_index"]),
        out_dir=Path(payload["out_dir"]),
        max_turns=int(payload["max_turns"]),
        rom_path=Path(payload["rom_path"]),
        model=payload.get("model"),
        live_paths=[Path(path) for path in payload.get("live_paths") or []],
        sym_path=Path(payload["sym_path"]) if payload.get("sym_path") else None,
    )


def run_scenario(
    *,
    scenario_path: Path,
    variant_name: str,
    trials: int,
    max_turns: int | None,
    out_dir: Path,
    rom_path: Path | None = None,
    model: str | None = None,
    parallel: int = 1,
    seed: int | None = None,
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm: Any | None = None,
    sym_path: Path | None = None,
) -> dict[str, Any]:
    if trials < 1:
        raise SystemExit("--trials must be >= 1")
    if parallel < 1:
        raise SystemExit("--parallel must be >= 1")
    scenario = load_scenario(scenario_path)
    variant = get_variant(variant_name)
    turns = max_turns if max_turns is not None else scenario.max_turns
    if turns < 1 or turns > HARD_MAX_TURNS:
        raise SystemExit(f"--max-turns must be between 1 and {HARD_MAX_TURNS}")

    live_paths = live_paths_from_env()
    out_dir = out_dir.resolve()
    refuse_live_out_dir(out_dir, live_paths)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_rom = resolve_rom_path(rom_path)
    resolved_sym = sym_path or resolve_sym_path(resolved_rom)

    if seed is not None:
        random.seed(seed)

    results: list[dict[str, Any]] = []
    if parallel == 1 or emulator_factory is not None or llm is not None:
        for index in range(1, trials + 1):
            results.append(
                run_trial(
                    scenario=scenario,
                    variant=variant,
                    trial_index=index,
                    out_dir=out_dir,
                    max_turns=turns,
                    rom_path=resolved_rom,
                    model=model,
                    live_paths=live_paths,
                    emulator_factory=emulator_factory,
                    llm=llm,
                    sym_path=resolved_sym,
                )
            )
    else:
        jobs = [
            {
                "scenario": str(scenario.path),
                "variant": variant.name,
                "trial_index": index,
                "out_dir": str(out_dir),
                "max_turns": turns,
                "rom_path": str(resolved_rom),
                "model": model,
                "live_paths": [str(path) for path in live_paths],
                "sym_path": str(resolved_sym) if resolved_sym else None,
            }
            for index in range(1, trials + 1)
        ]
        with ProcessPoolExecutor(max_workers=parallel) as pool:
            results = list(pool.map(_run_trial_job, jobs))

    _publish_batch(out_dir, variant.name, scenario.name, trials)
    summary = write_report(out_dir)
    return {"trials": results, "summary": summary}


def _publish_batch(out_dir: Path, variant: str, scenario: str, trials: int) -> None:
    variant_dir = out_dir / f"variant-{variant}"
    variant_dir.mkdir(parents=True, exist_ok=True)
    active = list(range(1, trials + 1))
    for path in variant_dir.glob("trial-*"):
        try:
            index = int(path.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if index not in active and path.is_dir():
            shutil.rmtree(path)
    (variant_dir / "batch.json").write_text(
        json.dumps(
            {"variant": variant, "scenario": scenario, "trials": active},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
