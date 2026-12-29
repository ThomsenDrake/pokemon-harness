from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from env.emulator import FakeEmulator
from harness.config import HarnessConfig, file_sha256
from harness.eval.__main__ import main as eval_cli_main
from harness.eval.__main__ import parse_args as eval_parse_args
from harness.eval.report import (
    _signed_delta,
    compare_runs,
    load_trial_results,
    write_suite_report,
)
from harness.eval.runner import _safe_scenario_dir, run_scenario, run_suite
from harness.eval.scenario import (
    Scenario,
    SuccessDef,
    load_scenario,
    load_suite,
    suite_from_scenarios,
)
from harness.llm import LLMResponse

REPO_ROOT = Path(__file__).resolve().parents[1]
VERMILION_SCENARIO = REPO_ROOT / "bench" / "scenarios" / "vermilion-cut.json"

_FAKE_FONT = 0xCFC4
_FAKE_HWY = 0xFFB0
_FAKE_FACING = 0xC109
_FAKE_PLAY_HOURS = 0xDA40
_FAKE_PLAY_MINUTES = 0xDA41


class UnifiedFakeEmulator(FakeEmulator):
    def __init__(self, rom_path: Path | None = None, sym_path: Path | None = None):
        super().__init__(rom_path, sym_path)
        self.memory[_FAKE_FONT] = 0
        self.memory[_FAKE_HWY] = 0x90
        self.memory[_FAKE_FACING] = 0x04
        self.memory[_FAKE_PLAY_HOURS] = 10
        self.memory[_FAKE_PLAY_MINUTES] = 15

    def _sync_memory(self) -> None:
        super()._sync_memory()
        self.memory[_FAKE_FONT] = 0
        self.memory[_FAKE_HWY] = 0x90
        self.memory[_FAKE_FACING] = 0x04
        self.memory[_FAKE_PLAY_HOURS] = 10
        self.memory[_FAKE_PLAY_MINUTES] = 15


def _write_sym(path: Path, base: Path) -> None:
    path.write_text(
        base.read_text(encoding="utf-8")
        + "\n".join(
            [
                "",
                f"00:{_FAKE_FONT:04X} wFontLoaded",
                f"00:{_FAKE_HWY:04X} hWY",
                f"00:{_FAKE_FACING:04X} wSpritePlayerStateData1FacingDirection",
                f"00:{_FAKE_PLAY_HOURS:04X} wPlayTimeHours",
                f"00:{_FAKE_PLAY_MINUTES:04X} wPlayTimeMinutes",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _setup_rom_and_state(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    *,
    map_id: int = 5,
    x: int = 4,
    y: int = 5,
    state_name: str = "start.state",
) -> tuple[Path, Path, Path]:
    rom = tmp_path / "pokeblue.gb"
    if not rom.exists():
        rom.write_bytes(fake_rom.read_bytes())
    sym = tmp_path / "pokeblue.sym"
    if not sym.exists():
        _write_sym(sym, fake_sym)
    state_path = tmp_path / state_name
    emu = UnifiedFakeEmulator(rom)
    emu.map_id = map_id
    emu.x = x
    emu.y = y
    emu.party_count = 1
    emu._sync_memory()
    emu.save_state(state_path)
    return rom, sym, state_path


class _ScriptedLLM:
    def __init__(
        self,
        tool_calls_seq: list[list[tuple[str, dict[str, Any]]]] | None = None,
        *,
        barrier: threading.Barrier | None = None,
        cost_per_call: float = 0.001,
    ) -> None:
        self._seq = tool_calls_seq or [[("press", {"buttons": ["A"]})]]
        self._barrier = barrier
        self._cost = cost_per_call
        self.calls = 0
        self.models_seen: list[str] = []
        self.system_prompts_seen: list[str] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        **_kwargs: Any,
    ) -> LLMResponse:
        if self._barrier is not None and self.calls == 0:
            self._barrier.wait(timeout=10.0)
        idx = min(self.calls, len(self._seq) - 1)
        self.calls += 1
        self.models_seen.append(model)
        if messages and messages[0].get("role") == "system":
            content = messages[0].get("content")
            if isinstance(content, list):
                text = "".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
            else:
                text = str(content or "")
            self.system_prompts_seen.append(text)
        spec_list = self._seq[idx]
        tcs = [
            SimpleNamespace(
                id=f"call-{self.calls}-{i}",
                function=SimpleNamespace(name=name, arguments=json.dumps(args)),
            )
            for i, (name, args) in enumerate(spec_list)
        ]
        msg = SimpleNamespace(content="", tool_calls=tcs)
        raw = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        return LLMResponse(
            provider="fake",
            model=model,
            content="",
            reasoning=None,
            usage={"prompt_tokens": 10, "completion_tokens": 5},
            latency_ms=1,
            attempts=1,
            raw_response=raw,
            cost_usd=self._cost,
        )


def test_scenario_and_suite_loading_and_validation(tmp_path: Path) -> None:
    vermilion = load_scenario(VERMILION_SCENARIO)
    assert vermilion.name == "vermilion-cut"
    assert vermilion.id == "vermilion-cut"
    assert vermilion.max_turns == 80
    assert vermilion.success.kind == "party_knows_move"

    yaml_scenario = tmp_path / "slice-a.yaml"
    yaml_scenario.write_text(
        "\n".join(
            [
                "name: slice-a",
                "start_state: start.state",
                "max_turns: 12",
                "budget_usd: 0.75",
                "goal: Reach Route 1",
                "success:",
                "  kind: map_id",
                "  map_id: 12",
                "tags:",
                "  - early-game",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_yaml = load_scenario(yaml_scenario)
    assert loaded_yaml.name == "slice-a"
    assert loaded_yaml.max_turns == 12
    assert loaded_yaml.budget_usd == 0.75
    assert loaded_yaml.goal == "Reach Route 1"
    assert loaded_yaml.success.kind == "map_id"
    assert loaded_yaml.tags == ("early-game",)

    suite_yaml = tmp_path / "full-suite.yaml"
    suite_yaml.write_text(
        "\n".join(
            [
                "name: kanto-slices",
                "default_max_turns: 30",
                "default_budget_usd: 1.5",
                "scenarios:",
                f"  - {yaml_scenario}",
                "  - name: slice-b",
                "    start_state: start2.state",
                "    goal: Beat Brock",
                "    success:",
                "      kind: badge",
                "      badge: Boulder",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    suite = load_suite(suite_yaml)
    assert suite.name == "kanto-slices"
    assert [s.name for s in suite.scenarios] == ["slice-a", "slice-b"]
    assert suite.scenarios[1].max_turns == 30
    assert suite.scenarios[1].budget_usd == 1.5

    with pytest.raises(ValueError, match="not found"):
        load_scenario(tmp_path / "does-not-exist.json")

    bad_goal = tmp_path / "bad-goal.json"
    bad_goal.write_text(
        json.dumps(
            {
                "name": "bad-goal",
                "start_state": "s.state",
                "goal": "   ",
                "success": {"kind": "map_id", "map_id": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="goal"):
        load_scenario(bad_goal)

    bad_budget = tmp_path / "bad-budget.json"
    bad_budget.write_text(
        json.dumps(
            {
                "name": "bad-budget",
                "start_state": "s.state",
                "budget_usd": -0.5,
                "success": {"kind": "map_id", "map_id": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="budget_usd"):
        load_scenario(bad_budget)

    dup_suite = tmp_path / "dup-suite.json"
    dup_suite.write_text(
        json.dumps(
            {
                "name": "dup",
                "scenarios": [
                    {
                        "name": "same",
                        "start_state": "a.state",
                        "success": {"kind": "map_id", "map_id": 1},
                    },
                    {
                        "name": "same",
                        "start_state": "b.state",
                        "success": {"kind": "map_id", "map_id": 2},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate scenario"):
        load_suite(dup_suite)


def test_no_redundant_gym_agent_subclasses_exist() -> None:
    assert not (REPO_ROOT / "harness" / "bench").exists()
    import harness.eval.replay as replay_mod
    import harness.eval.runner as runner_mod

    assert not hasattr(replay_mod, "EvalGymAgent")
    assert not hasattr(runner_mod, "BenchGymAgent")


def test_headless_trial_writes_standardized_manifest_metrics_and_report(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    seed_memory = tmp_path / "seed.memory.json"
    seed_memory.write_text(
        json.dumps({"version": 1, "rom": "pokeblue", "notes": "check mart first"}),
        encoding="utf-8",
    )
    scenario_path = tmp_path / "headless.json"
    scenario_path.write_text(
        json.dumps(
            {
                "name": "headless-check",
                "start_state": str(state_path),
                "memory": str(seed_memory),
                "goal": "Explore Vermilion and reach map 99",
                "max_turns": 2,
                "success": {"kind": "map_id", "map_id": 99},
                "metrics": [
                    {"id": "llm_calls", "kind": "llm_calls"},
                    {"id": "cost_usd", "kind": "cost"},
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "eval-run"
    result = run_scenario(
        scenario_path=scenario_path,
        trials=2,
        workers=1,
        out_dir=out_dir,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        model="openai/gpt-5-nano",
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm_factory=lambda _cfg: _ScriptedLLM(
            [
                [
                    ("update_memory", {"plan": "go north", "note_op": "add", "note_text": "tested"}),
                    ("press", {"buttons": ["A"]}),
                ],
                [("press", {"buttons": ["A"]})],
            ]
        ),
    )

    assert len(result["trials"]) == 2
    t1_dir = out_dir / "headless-check" / "trial_001"
    t2_dir = out_dir / "headless-check" / "trial_002"
    m1 = json.loads((t1_dir / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((t2_dir / "manifest.json").read_text(encoding="utf-8"))
    assert m1["comparability_hash"] == m2["comparability_hash"]
    assert m1["system_prompt_sha256"] == m2["system_prompt_sha256"]
    assert m1["tools_sha256"] == m1["tool_schemas_sha256"]
    assert m1["memory_seed_sha256"] == file_sha256(seed_memory)
    assert m1["scenario"]["id"] == "headless-check"
    assert m1["scenario"]["trial"] == 1
    assert "git_sha" in m1["runtime"]

    met1 = json.loads((t1_dir / "metrics.json").read_text(encoding="utf-8"))
    assert met1["passed"] is False
    assert met1["stop_reason"] == "max_turns_reached"
    assert met1["turns"] == 2
    assert met1["prompt_tokens"] == 20
    assert met1["completion_tokens"] == 10
    assert met1["cost_usd"] == pytest.approx(0.002)
    assert met1["diagnostics"]["update_memory_calls"] == 1
    assert met1["diagnostics"]["update_memory_rate"] == pytest.approx(0.5)
    assert met1["diagnostics"]["tool_counts"]["press"] == 2
    assert met1["progression"]["final_map_id"] == 5
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "manifest.json").is_file()


def test_parallel_two_worker_trial_isolation_and_zero_env_mutation(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom, sym, state_a = _setup_rom_and_state(
        tmp_path, fake_rom, fake_sym, map_id=5, state_name="state-a.state"
    )
    _, _, state_b = _setup_rom_and_state(
        tmp_path, fake_rom, fake_sym, map_id=6, state_name="state-b.state"
    )

    seed_a = tmp_path / "seed-a.memory.json"
    seed_b = tmp_path / "seed-b.memory.json"
    seed_a.write_text(
        json.dumps({"version": 1, "rom": "pokeblue", "notes": "alpha-only-secret-note"}),
        encoding="utf-8",
    )
    seed_b.write_text(
        json.dumps({"version": 1, "rom": "pokeblue", "notes": "beta-only-secret-note"}),
        encoding="utf-8",
    )

    scen_a_path = tmp_path / "alpha.json"
    scen_b_path = tmp_path / "beta.json"
    scen_a_path.write_text(
        json.dumps(
            {
                "name": "alpha",
                "start_state": str(state_a),
                "memory": str(seed_a),
                "goal": "Goal Alpha Unique",
                "max_turns": 2,
                "success": {"kind": "map_id", "map_id": 99},
            }
        ),
        encoding="utf-8",
    )
    scen_b_path.write_text(
        json.dumps(
            {
                "name": "beta",
                "start_state": str(state_b),
                "memory": str(seed_b),
                "goal": "Goal Beta Unique",
                "max_turns": 2,
                "success": {"kind": "map_id", "map_id": 6},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("POKEMON_AGENT_MODEL", "host-env-model-must-not-change")
    monkeypatch.setenv("POKEMON_HARNESS_PRESET", "stream")
    env_before = dict(os.environ)

    suite = suite_from_scenarios([load_scenario(scen_a_path), load_scenario(scen_b_path)], name="parallel-test")
    barrier = threading.Barrier(2)

    def _config_factory(base: HarnessConfig, scenario: Any, _trial: int) -> HarnessConfig:
        if scenario.id == "alpha":
            return HarnessConfig.eval_preset(
                model="openai/gpt-5-nano",
                eval_goal=scenario.goal,
                max_turns=2,
            )
        return HarnessConfig.stream_preset(
            provider="mistral",
            model="mistral-5-flash",
            eval_goal=scenario.goal,
            max_turns=2,
        )

    scen_b_active = tmp_path / "beta-active.json"
    scen_b_active.write_text(
        json.dumps(
            {
                "name": "beta",
                "start_state": str(state_b),
                "memory": str(seed_b),
                "goal": "Goal Beta Unique",
                "max_turns": 2,
                "success": {"kind": "map_id", "map_id": 98},
            }
        ),
        encoding="utf-8",
    )
    concurrent_suite = suite_from_scenarios(
        [load_scenario(scen_a_path), load_scenario(scen_b_active)],
        name="concurrent-2w",
    )

    out_dir = tmp_path / "parallel-out"
    result = run_suite(
        concurrent_suite,
        out_dir=out_dir,
        trials=1,
        workers=2,
        rom_path=rom,
        sym_path=sym,
        config_factory=_config_factory,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm_factory=lambda _cfg, _scen, _t: _ScriptedLLM(
            [[("press", {"buttons": ["A"]})]], barrier=barrier
        ),
    )

    assert dict(os.environ) == env_before
    assert [t["scenario_id"] for t in result["trials"]] == ["alpha", "beta"]

    alpha_dir = out_dir / "alpha" / "trial_001"
    beta_dir = out_dir / "beta" / "trial_001"

    alpha_manifest = json.loads((alpha_dir / "manifest.json").read_text(encoding="utf-8"))
    beta_manifest = json.loads((beta_dir / "manifest.json").read_text(encoding="utf-8"))
    assert alpha_manifest["config"]["preset"] == "eval"
    assert beta_manifest["config"]["preset"] == "stream"
    assert alpha_manifest["runtime"]["resolved_model"] == "openai/gpt-5-nano"
    assert beta_manifest["runtime"]["resolved_model"] == "mistral-5-flash"
    assert alpha_manifest["memory_seed_sha256"] == file_sha256(seed_a)
    assert beta_manifest["memory_seed_sha256"] == file_sha256(seed_b)
    assert alpha_manifest["comparability_hash"] != beta_manifest["comparability_hash"]
    assert alpha_manifest["system_prompt_sha256"] != beta_manifest["system_prompt_sha256"]
    assert alpha_manifest["tools_sha256"] != beta_manifest["tools_sha256"]

    alpha_trace = (alpha_dir / "harness.jsonl").read_text(encoding="utf-8")
    beta_trace = (beta_dir / "harness.jsonl").read_text(encoding="utf-8")
    assert "Goal Alpha Unique" in alpha_trace
    assert "alpha-only-secret-note" in alpha_trace
    assert "Goal Beta Unique" not in alpha_trace
    assert "beta-only-secret-note" not in alpha_trace
    assert "beta-only-secret-note" in beta_trace
    assert "alpha-only-secret-note" not in beta_trace

    alpha_mem = json.loads((alpha_dir / "memory.json.live").read_text(encoding="utf-8"))
    beta_mem = json.loads((beta_dir / "memory.json.live").read_text(encoding="utf-8"))
    assert "alpha-only-secret-note" in (alpha_mem.get("notes") or "")
    assert "beta-only-secret-note" not in (alpha_mem.get("notes") or "")
    assert "beta-only-secret-note" in (beta_mem.get("notes") or "")
    assert "alpha-only-secret-note" not in (beta_mem.get("notes") or "")

    quick_out = tmp_path / "quick-out"
    quick_res = run_suite(
        suite,
        out_dir=quick_out,
        trials=1,
        workers=1,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm_factory=lambda _cfg: _ScriptedLLM([[("press", {"buttons": ["A"]})]]),
    )
    assert quick_res["trials"][1]["passed"] is True
    assert quick_res["trials"][1]["stop_reason"] == "passed"
    assert quick_res["trials"][1]["turns"] == 0


def test_compare_runs_matching_and_differing_comparability_hashes(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_path = tmp_path / "comp.json"
    scen_path.write_text(
        json.dumps(
            {
                "name": "comp-slice",
                "start_state": str(state_path),
                "max_turns": 2,
                "success": {"kind": "map_id", "map_id": 99},
            }
        ),
        encoding="utf-8",
    )

    base_dir = tmp_path / "run-base"
    same_dir = tmp_path / "run-same"
    diff_dir = tmp_path / "run-diff"

    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=base_dir,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        model="openai/gpt-5-nano",
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(cost_per_call=0.002),
    )
    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=same_dir,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        model="openai/gpt-5-nano",
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(cost_per_call=0.001),
    )
    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=diff_dir,
        preset="stream",
        rom_path=rom,
        sym_path=sym,
        model="mistral-5-flash",
        rom_oracle_nav=True,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(cost_per_call=0.003),
    )

    same_out = tmp_path / "compare-same"
    same_diff = compare_runs(base_dir, same_dir, out_dir=same_out)
    assert same_diff["comparability"]["hashes_match"] is True
    assert "**MATCH**" in same_diff["markdown"]
    assert same_diff["deltas"]["total_cost_usd"] == pytest.approx(-0.002)
    assert "-$0.0020" in same_diff["markdown"]
    assert "$-0.0020" not in same_diff["markdown"]
    assert (same_out / "compare.json").is_file()
    assert (same_out / "compare.md").is_file()

    diff_result = compare_runs(base_dir, diff_dir)
    assert diff_result["comparability"]["hashes_match"] is False
    assert "**DIFFER**" in diff_result["markdown"]
    joined = "\n".join(diff_result["comparability"]["differences"])
    assert "preset" in joined
    assert "model" in joined
    assert "system_prompt_sha256" in joined
    assert "tools_sha256" in joined
    assert "config.rom_oracle_nav" in joined


def test_eval_cli_argument_parsing_and_report_compare_commands(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    parsed = eval_parse_args(
        [
            "run",
            "--scenario",
            "a.json",
            "--scenario",
            "b.json",
            "--preset",
            "eval",
            "--model",
            "openai/gpt-5-nano",
            "--trials",
            "3",
            "--workers",
            "2",
            "--max-turns",
            "40",
            "--budget-usd",
            "1.25",
            "--guidance-mode",
            "chapter",
            "--no-rom-oracle-nav",
            "--semantic-actions",
            "--no-puzzle-state",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    assert parsed.subcommand == "run"
    assert len(parsed.scenario) == 2
    assert parsed.trials == 3
    assert parsed.workers == 2
    assert parsed.max_turns == 40
    assert parsed.budget_usd == 1.25
    assert parsed.guidance_mode == "chapter"
    assert parsed.rom_oracle_nav is False
    assert parsed.semantic_actions is True
    assert parsed.puzzle_state is False

    with pytest.raises(SystemExit):
        eval_parse_args(["run", "--out", str(tmp_path / "out")])

    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_path = tmp_path / "cli.json"
    scen_path.write_text(
        json.dumps(
            {
                "name": "cli-slice",
                "start_state": str(state_path),
                "max_turns": 1,
                "success": {"kind": "map_id", "map_id": 5},
            }
        ),
        encoding="utf-8",
    )
    run_a = tmp_path / "cli-a"
    run_b = tmp_path / "cli-b"
    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=run_a,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=run_b,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )

    assert eval_cli_main(["report", str(run_a)]) == 0
    out_report = capsys.readouterr().out
    assert "# Eval Report:" in out_report

    assert eval_cli_main(["compare", str(run_a), str(run_b), "--json"]) == 0
    parsed_json = json.loads(capsys.readouterr().out)
    assert parsed_json["comparability"]["hashes_match"] is True

    proc = subprocess.run(
        [sys.executable, "-m", "harness.eval", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "run" in proc.stdout and "compare" in proc.stdout and "replay" in proc.stdout


def test_scenario_id_rejects_path_traversal_and_runner_enforces_containment(
    tmp_path: Path,
) -> None:
    for bad in ("..", ".", "../escape", ".hidden", "nested/dir", "a\\b"):
        path = tmp_path / "bad.json"
        path.write_text(
            json.dumps(
                {
                    "id": bad,
                    "name": "safe-name",
                    "start_state": "s.state",
                    "success": {"kind": "map_id", "map_id": 1},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_scenario(path)

        path_name = tmp_path / "bad-name.json"
        path_name.write_text(
            json.dumps(
                {
                    "name": bad,
                    "start_state": "s.state",
                    "success": {"kind": "map_id", "map_id": 1},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_scenario(path_name)

        with pytest.raises(ValueError):
            Scenario(
                name="ok",
                id=bad,
                path=tmp_path / "s.json",
                start_state=tmp_path / "s.state",
                memory=None,
                sav=None,
                max_turns=5,
                success=SuccessDef(kind="map_id", spec={"map_id": 1}),
                metrics=(),
                raw={},
            )

        with pytest.raises(ValueError):
            _safe_scenario_dir(tmp_path / "out", bad)


def test_report_refuses_to_overwrite_replay_or_single_trial_metrics(
    tmp_path: Path,
) -> None:
    replay_dir = tmp_path / "replay-out"
    replay_dir.mkdir()
    replay_metrics = replay_dir / "metrics.json"
    replay_payload = '{"turns": 12, "single_a_presses": 4}\n'
    replay_metrics.write_text(replay_payload, encoding="utf-8")
    (replay_dir / "turns.json").write_text("[]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="replay directory"):
        write_suite_report(replay_dir)
    assert replay_metrics.read_text(encoding="utf-8") == replay_payload

    trial_dir = tmp_path / "trial_001"
    trial_dir.mkdir()
    trial_metrics = trial_dir / "metrics.json"
    trial_payload = '{"scenario": "s1", "trial": 1, "turns": 5, "passed": true}\n'
    trial_metrics.write_text(trial_payload, encoding="utf-8")

    with pytest.raises(ValueError, match="non-suite metrics.json"):
        write_suite_report(trial_dir)
    assert trial_metrics.read_text(encoding="utf-8") == trial_payload


def test_suite_defaults_apply_to_referenced_scenario_files(tmp_path: Path) -> None:
    inherited_path = tmp_path / "inherited.json"
    inherited_path.write_text(
        json.dumps(
            {
                "name": "inherited",
                "start_state": "s.state",
                "success": {"kind": "map_id", "map_id": 1},
            }
        ),
        encoding="utf-8",
    )
    explicit_path = tmp_path / "explicit.json"
    explicit_path.write_text(
        json.dumps(
            {
                "name": "explicit",
                "start_state": "s.state",
                "max_turns": 11,
                "budget_usd": 0.4,
                "success": {"kind": "map_id", "map_id": 2},
            }
        ),
        encoding="utf-8",
    )
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "name": "defaults-suite",
                "default_max_turns": 25,
                "default_budget_usd": 0.9,
                "scenarios": [str(inherited_path), str(explicit_path)],
            }
        ),
        encoding="utf-8",
    )
    suite = load_suite(suite_path)
    assert suite.scenarios[0].max_turns == 25
    assert suite.scenarios[0].budget_usd == 0.9
    assert suite.scenarios[1].max_turns == 11
    assert suite.scenarios[1].budget_usd == 0.4


def test_suite_default_preset_honored_by_runner_and_cli(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    parsed = eval_parse_args(["run", "--suite", "suite.yaml", "--out", str(tmp_path / "o")])
    assert parsed.preset is None

    suite_path = tmp_path / "stream-suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "name": "stream-default",
                "default_preset": "stream",
                "scenarios": [
                    {
                        "name": "s1",
                        "start_state": str(state_path),
                        "max_turns": 1,
                        "success": {"kind": "map_id", "map_id": 5},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    suite = load_suite(suite_path)

    out_default = tmp_path / "out-default"
    res_default = run_suite(
        suite,
        out_dir=out_default,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    assert res_default["manifest"]["preset"] == "stream"
    assert res_default["trials"][0]["preset"] == "stream"

    out_override = tmp_path / "out-override"
    res_override = run_suite(
        suite,
        out_dir=out_override,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    assert res_override["manifest"]["preset"] == "eval"
    assert res_override["trials"][0]["preset"] == "eval"

    out_cfg = tmp_path / "out-cfg"
    res_cfg = run_suite(
        suite,
        out_dir=out_cfg,
        config=HarnessConfig.eval_preset(model="openai/gpt-5-nano"),
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    assert res_cfg["manifest"]["preset"] == "eval"
    assert res_cfg["trials"][0]["preset"] == "eval"


class _MilestoneTransitionEmulator(UnifiedFakeEmulator):
    def press(self, button: Any, frames: int = 8) -> None:
        super().press(button, frames)
        if button == "A":
            self.map_id = 37
            self._sync_memory()


def test_milestone_success_stops_on_exact_turn_reached(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(
        tmp_path, fake_rom, fake_sym, map_id=38, x=3, y=6, state_name="bedroom.state"
    )
    scen_path = tmp_path / "leave-bedroom.json"
    scen_path.write_text(
        json.dumps(
            {
                "name": "leave-bedroom",
                "start_state": str(state_path),
                "max_turns": 5,
                "success": {"kind": "milestone", "milestone": "leave-bedroom"},
            }
        ),
        encoding="utf-8",
    )
    llm = _ScriptedLLM([[("press", {"buttons": ["A"]})]])
    out_dir = tmp_path / "ms-out"
    res = run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=out_dir,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: _MilestoneTransitionEmulator(_r),
        llm=llm,
    )
    trial = res["trials"][0]
    assert trial["passed"] is True
    assert trial["stop_reason"] == "passed"
    assert trial["turns"] == 1
    assert llm.calls == 1
    assert "leave-bedroom" in trial["progression"]["milestones_reached"]


def test_report_excludes_removed_scenarios_when_reusing_out_dir(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_a = tmp_path / "a.json"
    scen_b = tmp_path / "b.json"
    for p, name in ((scen_a, "alpha"), (scen_b, "beta")):
        p.write_text(
            json.dumps(
                {
                    "name": name,
                    "start_state": str(state_path),
                    "max_turns": 1,
                    "success": {"kind": "map_id", "map_id": 5},
                }
            ),
            encoding="utf-8",
        )

    out_dir = tmp_path / "reused-out"
    run_suite(
        suite_from_scenarios([load_scenario(scen_a), load_scenario(scen_b)], name="s"),
        out_dir=out_dir,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    assert (out_dir / "beta" / "trial_001" / "metrics.json").is_file()

    run_suite(
        suite_from_scenarios([load_scenario(scen_a)], name="s"),
        out_dir=out_dir,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )

    loaded = load_trial_results(out_dir)
    assert [row["scenario_id"] for row in loaded] == ["alpha"]
    summary = write_suite_report(out_dir)
    assert list(summary["scenarios"].keys()) == ["alpha"]
    assert summary["trial_count"] == 1


def test_variant_prefixed_scenario_id_loads_in_unified_report(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_path = tmp_path / "variant-a.json"
    scen_path.write_text(
        json.dumps(
            {
                "name": "variant-a",
                "start_state": str(state_path),
                "max_turns": 1,
                "success": {"kind": "map_id", "map_id": 5},
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "variant-out"
    run_scenario(
        scenario_path=scen_path,
        trials=1,
        out_dir=out_dir,
        rom_path=rom,
        sym_path=sym,
        emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
        llm=_ScriptedLLM(),
    )
    loaded = load_trial_results(out_dir)
    assert len(loaded) == 1
    assert loaded[0]["scenario_id"] == "variant-a"
    summary = write_suite_report(out_dir)
    assert list(summary["scenarios"].keys()) == ["variant-a"]
    assert summary["passed_count"] == 1


def test_compare_runs_detects_changed_scenario_success_criteria(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_a = tmp_path / "succ-a.json"
    scen_b = tmp_path / "succ-b.json"
    scen_a.write_text(
        json.dumps(
            {
                "name": "same-slice",
                "start_state": str(state_path),
                "max_turns": 1,
                "success": {"kind": "map_id", "map_id": 99},
            }
        ),
        encoding="utf-8",
    )
    scen_b.write_text(
        json.dumps(
            {
                "name": "same-slice",
                "start_state": str(state_path),
                "max_turns": 1,
                "success": {"kind": "map_id", "map_id": 98},
            }
        ),
        encoding="utf-8",
    )
    run_a = tmp_path / "succ-run-a"
    run_b = tmp_path / "succ-run-b"
    for scen, dest in ((scen_a, run_a), (scen_b, run_b)):
        run_scenario(
            scenario_path=scen,
            trials=1,
            out_dir=dest,
            preset="eval",
            rom_path=rom,
            sym_path=sym,
            model="openai/gpt-5-nano",
            emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
            llm=_ScriptedLLM(),
        )

    man_a = json.loads((run_a / "same-slice" / "trial_001" / "manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((run_b / "same-slice" / "trial_001" / "manifest.json").read_text(encoding="utf-8"))
    assert man_a["scenario"]["success"] == {"kind": "map_id", "spec": {"kind": "map_id", "map_id": 99}}
    assert man_a["comparability_hash"] != man_b["comparability_hash"]

    diff = compare_runs(run_a, run_b)
    assert diff["comparability"]["hashes_match"] is False
    assert "**DIFFER**" in diff["markdown"]
    assert any("scenario.success" in d for d in diff["comparability"]["differences"])


def test_compare_json_with_out_keeps_stdout_valid_json(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rom, sym, state_path = _setup_rom_and_state(tmp_path, fake_rom, fake_sym, map_id=5)
    scen_path = tmp_path / "cj.json"
    scen_path.write_text(
        json.dumps(
            {
                "name": "cj-slice",
                "start_state": str(state_path),
                "max_turns": 1,
                "success": {"kind": "map_id", "map_id": 5},
            }
        ),
        encoding="utf-8",
    )
    run_a = tmp_path / "cj-a"
    run_b = tmp_path / "cj-b"
    for dest in (run_a, run_b):
        run_scenario(
            scenario_path=scen_path,
            trials=1,
            out_dir=dest,
            rom_path=rom,
            sym_path=sym,
            emulator_factory=lambda _r, _s: UnifiedFakeEmulator(_r),
            llm=_ScriptedLLM(),
        )
    capsys.readouterr()

    cmp_out = tmp_path / "cmp-files"
    rc = eval_cli_main(["compare", str(run_a), str(run_b), "--json", "--out", str(cmp_out)])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["comparability"]["hashes_match"] is True
    assert "wrote " in captured.err
    assert (cmp_out / "compare.json").is_file()
    assert (cmp_out / "compare.md").is_file()


def test_negative_usd_delta_sign_placement() -> None:
    assert _signed_delta(-0.002, fmt="usd") == "-$0.0020"
    assert _signed_delta(0.002, fmt="usd") == "+$0.0020"
    assert _signed_delta(0.0, fmt="usd") == "$0.0000"
