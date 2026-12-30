"""Parallel-safe eval trial and suite runner built directly on PokemonRunner."""
from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, cast

from env.emulator import PyBoyEmulator
from env.paths import configured_rom_path, default_rom_path, resolve_sym_path
from env.symbols import parse_sym_file
from harness.config import (
    GuidanceMode,
    HarnessConfig,
    PresetName,
    build_run_manifest,
    file_sha256,
)
from harness.eval.isolate import (
    build_trial_config,
    copy_if_file,
    live_paths_from_env,
    refuse_live_out_dir,
    refuse_live_writes,
    snapshot_live_files,
)
from harness.eval.local_env import LocalEnvClient
from harness.eval.matchers import read_jsonl, success_reached
from harness.eval.metrics import compute_trial_metrics
from harness.eval.report import write_suite_report
from harness.eval.scenario import (
    Scenario,
    SuccessDef,
    Suite,
    load_scenario,
    override_suite_states_dir,
    suite_from_scenarios,
)
from harness.runtime.loop import PokemonRunner

HARD_MAX_TURNS = 500
_SAFE_SCENARIO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
REQUIRED_EVAL_LABELS = (
    "wCurMap",
    "wXCoord",
    "wYCoord",
    "wFontLoaded",
    "hWY",
    "wSpritePlayerStateData1FacingDirection",
)


def required_sym_labels_for_success(success: SuccessDef) -> tuple[str, ...]:
    labels: list[str] = list(REQUIRED_EVAL_LABELS)

    def _add(*names: str) -> None:
        for name in names:
            if name not in labels:
                labels.append(name)

    kind = success.kind
    spec = success.spec
    if kind == "event_flag":
        _add("wEventFlags")
    elif kind == "bag_item":
        _add("wNumBagItems", "wBagItems")
    elif kind in {"badge", "badge_count_gte"}:
        _add("wObtainedBadges")
    elif kind in {"party_knows_move", "party_count_gt"}:
        _add("wPartyCount", "wPartyMon1")
    elif kind == "screen_text":
        _add("wTileMap")
    elif kind == "milestone":
        raw_key = spec.get("milestone")
        key = raw_key.strip().lower() if isinstance(raw_key, str) else ""
        if key == "get-starter":
            _add("wPartyCount", "wPartyMon1", "wEventFlags")
        elif key in {"deliver-parcel", "route-2"}:
            _add("wPartyCount", "wPartyMon1", "wEventFlags", "wNumBagItems", "wBagItems")
        elif key == "ready-for-gym":
            _add("wPartyCount", "wPartyMon1")
        elif key.endswith("-badge"):
            _add("wObtainedBadges")
        elif key in {"elite-four", "champion"}:
            _add("wObtainedBadges", "wEventFlags")
    return tuple(labels)


def required_sym_labels_for_scenario(scenario: Scenario) -> tuple[str, ...]:
    return required_sym_labels_for_success(scenario.success)


def resolve_rom_path(explicit: Path | None, scenario_rom: Path | None = None) -> Path:
    candidate = explicit or scenario_rom
    if candidate is not None:
        if not candidate.is_file():
            raise SystemExit(f"ROM not found: {candidate}")
        return candidate
    configured = configured_rom_path()
    if configured is not None:
        return configured
    fallback = default_rom_path()
    if fallback is not None:
        return fallback
    raise SystemExit("ROM not found; pass --rom or set POKEMON_ROM_PATH")


def resolve_eval_sym(
    rom_path: Path,
    sym_path: Path | None,
    *,
    required_labels: Sequence[str] | None = None,
) -> Path:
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
    needed = REQUIRED_EVAL_LABELS if required_labels is None else tuple(required_labels)
    missing = [label for label in needed if symbols.address(label) is None]
    if missing:
        raise SystemExit(
            f"symbol file {resolved} is missing RAM labels required for replay metrics: "
            + ", ".join(missing)
        )
    return resolved


def _safe_scenario_dir(run_dir: Path, scenario_id: str) -> Path:
    if not _SAFE_SCENARIO_ID_RE.fullmatch(scenario_id):
        raise ValueError(
            f"unsafe scenario id {scenario_id!r}; expected [A-Za-z0-9][A-Za-z0-9_-]*"
        )
    resolved_run = run_dir.resolve()
    scenario_dir = (resolved_run / scenario_id).resolve()
    if scenario_dir.parent != resolved_run:
        raise ValueError(
            f"scenario directory {scenario_dir} escapes run directory {resolved_run}"
        )
    return scenario_dir


def _resolve_suite_preset(
    preset: PresetName | None,
    suite: Suite,
    config: HarnessConfig | None,
) -> PresetName:
    if config is not None:
        return config.preset
    if preset is not None:
        return preset
    if suite.default_preset in {"eval", "stream"}:
        return cast(PresetName, suite.default_preset)
    return "eval"


def _trial_sav_paths(
    trial_dir: Path,
    scenario: Scenario,
    live_paths: list[Path],
    rom_path: Path,
) -> tuple[Path | None, Path | None]:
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


def _read_box_count(client: LocalEnvClient) -> int | None:
    address = client.symbols.address("wBoxCount")
    if address is None:
        return None
    try:
        return int(client.emulator.read_memory_byte(address))
    except Exception:
        return None


def _ram_snapshot(runner: PokemonRunner, client: LocalEnvClient) -> dict[str, Any]:
    state = runner.state()
    status = state.get("status") or {}
    pokemon = state.get("pokemon") or {}
    party_raw = status.get("party")
    party: list[Any] = party_raw if isinstance(party_raw, list) else []
    party_count = pokemon.get("party_count")
    if not isinstance(party_count, int):
        party_count = len(party)
    return {
        "turn": int(runner._turn_counter or 0),
        "map_id": status.get("map_id", pokemon.get("map_id")),
        "map_name": status.get("map_name"),
        "x": pokemon.get("x"),
        "y": pokemon.get("y"),
        "screen_text": status.get("screen_text") or "",
        "control": status.get("control"),
        "in_front": status.get("in_front") or "",
        "facing": status.get("facing"),
        "bag": status.get("bag") if isinstance(status.get("bag"), list) else [],
        "party": party,
        "party_count": party_count,
        "badges": status.get("badges") if isinstance(status.get("badges"), list) else [],
        "event_bits": status.get("event_bits") or "",
        "milestones_reached": list(runner._meta.state.reached),
        "box_count": _read_box_count(client),
    }


def _invoke_llm_factory(
    factory: Callable[..., Any],
    config: HarnessConfig,
    scenario: Scenario,
    trial_index: int,
) -> Any:
    try:
        params = list(inspect.signature(factory).parameters.values())
    except (TypeError, ValueError):
        return factory(config, scenario, trial_index)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs or len(positional) >= 3:
        return factory(config, scenario, trial_index)
    if len(positional) == 2:
        return factory(config, scenario)
    if len(positional) == 1:
        return factory(config)
    return factory()


def _invoke_config_factory(
    factory: Callable[..., HarnessConfig],
    base_config: HarnessConfig,
    scenario: Scenario,
    trial_index: int,
) -> HarnessConfig:
    try:
        params = list(inspect.signature(factory).parameters.values())
    except (TypeError, ValueError):
        return factory(base_config, scenario, trial_index)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs or len(positional) >= 3:
        return factory(base_config, scenario, trial_index)
    if len(positional) == 2:
        return factory(scenario, trial_index)
    if len(positional) == 1:
        return factory(base_config)
    return factory()


def run_trial(
    *,
    scenario: Scenario,
    trial_index: int,
    run_dir: Path,
    rom_path: Path,
    preset: PresetName = "eval",
    config: HarnessConfig | None = None,
    config_factory: Callable[..., HarnessConfig] | None = None,
    max_turns: int | None = None,
    budget_usd: float | None = None,
    model: str | None = None,
    provider: str | None = None,
    guidance_mode: GuidanceMode | None = None,
    rom_oracle_nav: bool | None = None,
    semantic_actions: bool | None = None,
    puzzle_state: bool | None = None,
    strategy_prompt: bool | None = None,
    factual_journal: bool | None = None,
    free_memory_turn: bool | None = None,
    live_paths: list[Path] | None = None,
    environ: Mapping[str, str] | None = None,
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm_factory: Callable[..., Any] | None = None,
    llm: Any | None = None,
    sym_path: Path | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    if scenario.memory is not None and not scenario.memory.is_file():
        raise SystemExit(f"memory snapshot not found: {scenario.memory}")
    if not scenario.start_state.is_file():
        raise SystemExit(f"start state not found: {scenario.start_state}")
    if rom_path.suffix.lower() == ".gba":
        raise SystemExit("headless eval currently supports PyBoy Gen 1 ROMs only")

    turns = max_turns if max_turns is not None else scenario.max_turns
    if turns < 1 or turns > HARD_MAX_TURNS:
        raise SystemExit(f"--max-turns must be between 1 and {HARD_MAX_TURNS}")

    env_snapshot = dict(os.environ) if environ is None else dict(environ)
    resolved_live = live_paths if live_paths is not None else live_paths_from_env(env_snapshot)

    scenario_dir = _safe_scenario_dir(run_dir, scenario.id)
    scenario_dir.mkdir(parents=True, exist_ok=True)
    final_dir = (scenario_dir / f"trial_{trial_index:03d}").resolve()
    trial_dir = (scenario_dir / f".trial_{trial_index:03d}.staging").resolve()
    if final_dir.parent != scenario_dir or trial_dir.parent != scenario_dir:
        raise ValueError(f"trial directory escapes scenario directory {scenario_dir}")
    if trial_dir.exists():
        shutil.rmtree(trial_dir)
    trial_dir.mkdir(parents=True)

    memory_path = trial_dir / "memory.json"
    trace_path = trial_dir / "harness.jsonl"
    refuse_live_writes(
        [trial_dir, memory_path, Path(str(memory_path) + ".live"), trace_path],
        resolved_live,
    )
    snapshot_live_files(trial_dir, resolved_live)

    memory_seed_sha256: str | None = None
    if scenario.memory is not None:
        copy_if_file(scenario.memory, memory_path)
        memory_seed_sha256 = file_sha256(scenario.memory)

    sav_path, sav_writeback = _trial_sav_paths(trial_dir, scenario, resolved_live, rom_path)
    if sav_path is not None:
        refuse_live_writes([sav_path, sav_writeback or sav_path], resolved_live)

    resolved_sym = resolve_eval_sym(
        rom_path,
        sym_path,
        required_labels=required_sym_labels_for_scenario(scenario),
    )
    symbols = parse_sym_file(resolved_sym)

    effective_budget = budget_usd if budget_usd is not None else scenario.budget_usd
    if config is not None:
        base_config = config.with_overrides(
            memory_path=str(memory_path),
            memory_dir=None,
            sav_path=str(sav_path) if sav_path is not None else None,
            sav_writeback_path=str(sav_writeback) if sav_writeback is not None else None,
            stream_status_path=None,
            max_turns=turns,
            stall_turns=None,
            ingame_save_interval_sec=0.0,
            stop_after_badge=None,
            eval_goal=scenario.goal if scenario.goal is not None else config.eval_goal,
            **({"budget_usd": effective_budget} if effective_budget is not None else {}),
        )
    else:
        base_config = build_trial_config(
            memory_path=memory_path,
            preset=preset,
            sav_path=sav_path,
            sav_writeback=sav_writeback,
            model=model,
            provider=provider,
            max_turns=turns,
            budget_usd=effective_budget,
            eval_goal=scenario.goal,
            guidance_mode=guidance_mode,
            rom_oracle_nav=rom_oracle_nav,
            semantic_actions=semantic_actions,
            puzzle_state=puzzle_state,
            strategy_prompt=strategy_prompt,
            factual_journal=factual_journal,
            free_memory_turn=free_memory_turn,
            environ=env_snapshot,
        )

    if config_factory is not None:
        trial_config = _invoke_config_factory(config_factory, base_config, scenario, trial_index)
        trial_config = trial_config.with_overrides(
            memory_path=str(memory_path),
            memory_dir=None,
            sav_path=str(sav_path) if sav_path is not None else None,
            sav_writeback_path=str(sav_writeback) if sav_writeback is not None else None,
            stream_status_path=None,
        )
    else:
        trial_config = base_config

    chosen_model = trial_config.resolved_model()
    trial_llm = (
        _invoke_llm_factory(llm_factory, trial_config, scenario, trial_index)
        if llm_factory is not None
        else llm
    )

    emulator = None
    client: LocalEnvClient | None = None
    started = time.monotonic()
    passed = False
    stop_reason = "stopped"
    final_status: dict[str, Any] = {}
    milestones_reached: list[str] = []
    maps_visited: list[int] = []
    journal_entries = 0
    runner_turns = 0
    manifest: dict[str, Any] = {}

    try:
        try:
            factory = emulator_factory or (
                lambda rom, sym: PyBoyEmulator(
                    rom,
                    sym,
                    sav_path=sav_path,
                    sav_writeback_path=sav_writeback,
                    use_env_sav=False,
                )
            )
            emulator = factory(rom_path, resolved_sym)
            if seed is not None:
                pyboy = getattr(emulator, "pyboy", None)
                setter = getattr(pyboy, "set_seed", None) if pyboy is not None else None
                if callable(setter):
                    setter(seed + trial_index - 1)

            client = LocalEnvClient(
                emulator=emulator,
                rom_path=rom_path,
                symbols=symbols,
                out_dir=trial_dir,
                run_id=f"eval-{scenario.id}-t{trial_index:03d}",
                sym_path=resolved_sym,
                trace_path=trace_path,
            )
            client.load_state_file(scenario.start_state)

            runner_ref: list[PokemonRunner] = []

            def _check_and_snapshot() -> None:
                nonlocal passed, stop_reason
                runner_inst = runner_ref[0]
                assert client is not None
                snap = _ram_snapshot(runner_inst, client)
                try:
                    runner_inst.emit("ram_snapshot", snap)
                except Exception:
                    pass
                try:
                    if success_reached(snap, scenario.success):
                        passed = True
                        stop_reason = "passed"
                        runner_inst.stop_reason = "passed"
                        runner_inst._stop_event.set()
                except Exception:
                    pass

            def _on_run_start() -> None:
                _check_and_snapshot()

            def _on_post_observe(_turn_no: int, _counted: bool) -> None:
                _check_and_snapshot()

            def client_factory(_base_url: str) -> LocalEnvClient:
                assert client is not None
                return client

            try:
                runner = PokemonRunner(
                    base_url="local://eval",
                    load_state=None,
                    client_factory=client_factory,
                    config=trial_config,
                    llm=trial_llm,
                    on_run_start=_on_run_start,
                    on_post_observe=_on_post_observe,
                )
            except KeyError as exc:
                raise SystemExit(f"missing API key env var: {exc}") from None

            runner_ref.append(runner)
            runner.force_memory_seed = scenario.memory is not None
            runner._prepare_durable_memory()
            runner._maybe_restore_durable_memory()
            runner.run()

            snap_end = _ram_snapshot(runner, client)
            if not passed:
                try:
                    passed = bool(success_reached(snap_end, scenario.success))
                except Exception:
                    passed = False
            if passed:
                stop_reason = "passed"
            else:
                stop_reason = runner.stop_reason or "stopped"

            runner_turns = int(runner._turn_counter or 0)
            final_status = dict(runner.state().get("status") or {})
            milestones_reached = list(runner._meta.state.reached)
            maps_visited = [int(k) for k in runner._world.keys() if isinstance(k, int)]
            journal_entries = len(getattr(runner._factual_journal, "entries", []) or [])

            normalized_success = {
                "kind": scenario.success.kind,
                "spec": dict(scenario.success.spec),
            }
            manifest = build_run_manifest(
                trial_config,
                system_prompt=runner._active_system_prompt(),
                tool_schemas=runner._tools.schemas,
                resolved_model=runner._active_model(),
                rom_sha256=file_sha256(rom_path),
                start_state_sha256=file_sha256(scenario.start_state),
                memory_seed_sha256=memory_seed_sha256,
                scenario_success=normalized_success,
            )
            manifest["tools_sha256"] = manifest["tool_schemas_sha256"]
            manifest["scenario"] = {
                "id": scenario.id,
                "name": scenario.name,
                "path": str(scenario.path),
                "trial": trial_index,
                "goal": scenario.goal,
                "start_state": str(scenario.start_state),
                "memory_seed": str(scenario.memory) if scenario.memory is not None else None,
                "success": normalized_success,
            }
        finally:
            if emulator is not None:
                try:
                    emulator.stop()
                except Exception:
                    pass
            if client is not None:
                client.close()

        wall_seconds = round(time.monotonic() - started, 3)
        events = read_jsonl(trace_path)
        metrics = compute_trial_metrics(
            scenario,
            events,
            passed=passed,
            stop_reason=stop_reason,
            turns=runner_turns,
            max_turns=trial_config.max_turns or turns,
            wall_seconds=wall_seconds,
            model=chosen_model,
            preset=trial_config.preset,
            trial_index=trial_index,
            rom_name=rom_path.name,
            comparability_hash=manifest.get("comparability_hash"),
            final_status=final_status,
            milestones_reached=milestones_reached,
            maps_visited=maps_visited,
            factual_journal_entries=journal_entries,
        )

        (trial_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (trial_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        if final_dir.exists():
            shutil.rmtree(final_dir)
        trial_dir.replace(final_dir)
        return metrics
    except BaseException:
        if trial_dir.exists():
            shutil.rmtree(trial_dir, ignore_errors=True)
        raise


def _publish_scenario_batch(run_dir: Path, scenario: Scenario, trials: int) -> None:
    scenario_dir = _safe_scenario_dir(run_dir, scenario.id)
    scenario_dir.mkdir(parents=True, exist_ok=True)
    active = list(range(1, trials + 1))
    for path in scenario_dir.glob("trial_*"):
        if not path.is_dir():
            continue
        if path.resolve().parent != scenario_dir:
            continue
        try:
            idx = int(path.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if idx not in active:
            shutil.rmtree(path)
    (scenario_dir / "batch.json").write_text(
        json.dumps(
            {"scenario": scenario.name, "scenario_id": scenario.id, "trials": active},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def run_suite(
    suite: Suite,
    *,
    out_dir: Path,
    trials: int = 1,
    workers: int = 1,
    preset: PresetName | None = None,
    config: HarnessConfig | None = None,
    config_factory: Callable[..., HarnessConfig] | None = None,
    rom_path: Path | None = None,
    sym_path: Path | None = None,
    states_dir: Path | None = None,
    model: str | None = None,
    provider: str | None = None,
    max_turns: int | None = None,
    budget_usd: float | None = None,
    guidance_mode: GuidanceMode | None = None,
    rom_oracle_nav: bool | None = None,
    semantic_actions: bool | None = None,
    puzzle_state: bool | None = None,
    strategy_prompt: bool | None = None,
    factual_journal: bool | None = None,
    free_memory_turn: bool | None = None,
    seed: int | None = None,
    environ: Mapping[str, str] | None = None,
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm_factory: Callable[..., Any] | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    if trials < 1:
        raise SystemExit("--trials must be >= 1")
    if workers < 1:
        raise SystemExit("--workers must be >= 1")

    if states_dir is not None:
        try:
            suite = override_suite_states_dir(suite, states_dir)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    resolved_preset = _resolve_suite_preset(preset, suite, config)
    env_snapshot = dict(os.environ) if environ is None else dict(environ)
    live_paths = live_paths_from_env(env_snapshot)
    resolved_out = out_dir.resolve()
    refuse_live_out_dir(resolved_out, live_paths)
    resolved_out.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[int, Scenario, int, Path, Path | None]] = []
    for s_idx, scenario in enumerate(suite.scenarios):
        s_rom = resolve_rom_path(rom_path, scenario.rom)
        s_sym = sym_path or resolve_sym_path(s_rom)
        for t_idx in range(1, trials + 1):
            tasks.append((s_idx, scenario, t_idx, s_rom, s_sym))

    def _run_one(item: tuple[int, Scenario, int, Path, Path | None]) -> dict[str, Any]:
        _s_idx, scenario, t_idx, s_rom, s_sym = item
        return run_trial(
            scenario=scenario,
            trial_index=t_idx,
            run_dir=resolved_out,
            rom_path=s_rom,
            preset=resolved_preset,
            config=config,
            config_factory=config_factory,
            max_turns=max_turns,
            budget_usd=budget_usd,
            model=model,
            provider=provider,
            guidance_mode=guidance_mode,
            rom_oracle_nav=rom_oracle_nav,
            semantic_actions=semantic_actions,
            puzzle_state=puzzle_state,
            strategy_prompt=strategy_prompt,
            factual_journal=factual_journal,
            free_memory_turn=free_memory_turn,
            live_paths=live_paths,
            environ=env_snapshot,
            emulator_factory=emulator_factory,
            llm_factory=llm_factory,
            llm=llm,
            sym_path=s_sym,
            seed=seed,
        )

    ordered_results: list[dict[str, Any]] = []
    if workers == 1 or len(tasks) <= 1:
        for item in tasks:
            ordered_results.append(_run_one(item))
    else:
        futures: list[tuple[tuple[int, int], Future[dict[str, Any]]]] = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for item in tasks:
                key = (item[0], item[2])
                futures.append((key, pool.submit(_run_one, item)))
        results_by_key = {key: fut.result() for key, fut in futures}
        ordered_results = [results_by_key[key] for key in sorted(results_by_key)]

    for scenario in suite.scenarios:
        _publish_scenario_batch(resolved_out, scenario, trials)

    summary = write_suite_report(resolved_out, trials=ordered_results, suite_name=suite.name)
    suite_manifest = {
        "suite": suite.name,
        "suite_path": str(suite.path) if suite.path is not None else None,
        "preset": resolved_preset,
        "model": model,
        "trials_per_scenario": trials,
        "workers": workers,
        "scenarios": [
            {"id": s.id, "name": s.name, "path": str(s.path)} for s in suite.scenarios
        ],
        "comparability_hashes": summary.get("comparability_hashes") or [],
    }
    (resolved_out / "manifest.json").write_text(
        json.dumps(suite_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"trials": ordered_results, "summary": summary, "manifest": suite_manifest}


def run_scenario(
    *,
    scenario_path: Path,
    trials: int = 1,
    workers: int = 1,
    max_turns: int | None = None,
    out_dir: Path,
    preset: PresetName | None = None,
    rom_path: Path | None = None,
    states_dir: Path | None = None,
    model: str | None = None,
    provider: str | None = None,
    budget_usd: float | None = None,
    seed: int | None = None,
    emulator_factory: Callable[[Path, Path | None], Any] | None = None,
    llm_factory: Callable[..., Any] | None = None,
    llm: Any | None = None,
    sym_path: Path | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    scenario = load_scenario(scenario_path)
    suite = suite_from_scenarios([scenario], name=scenario.name)
    return run_suite(
        suite,
        out_dir=out_dir,
        trials=trials,
        workers=workers,
        preset=preset,
        rom_path=rom_path,
        sym_path=sym_path,
        states_dir=states_dir,
        model=model,
        provider=provider,
        max_turns=max_turns,
        budget_usd=budget_usd,
        seed=seed,
        emulator_factory=emulator_factory,
        llm_factory=llm_factory,
        llm=llm,
        **overrides,
    )
