from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from env.emulator import FakeEmulator
from harness.bench.isolate import live_paths_from_env, refuse_live_writes
from harness.bench.metrics import evaluate_metric, read_jsonl, score_trial
from harness.bench.report import aggregate_trials, render_markdown
from env.paths import PROJECT_ROOT
from harness.bench.isolate import refuse_live_out_dir
from harness.bench.runner import run_scenario
from harness.bench.scenario import load_scenario
from harness.llm import LLMResponse

FIXTURES = Path(__file__).parent / "fixtures" / "bench"
SCENARIO = Path(__file__).resolve().parents[1] / "bench" / "scenarios" / "vermilion-cut.json"


def test_scenario_parses_vermilion_cut_metrics() -> None:
    scenario = load_scenario(SCENARIO)
    assert scenario.name == "vermilion-cut"
    assert scenario.max_turns == 80
    assert scenario.success.kind == "party_knows_move"
    assert scenario.success.spec["move"] == "Cut"
    ids = [metric.id for metric in scenario.metrics]
    assert ids == [
        "cant_learn_turn",
        "hm01_same_member_retries",
        "pc_unchanged_repeats",
        "mart_buy_turn",
        "party_grew_turn",
        "knows_cut_turn",
        "note_calls",
        "llm_calls",
        "prompt_tokens",
        "completion_tokens",
        "cost_usd",
        "wall_time_s",
    ]


def test_scenario_rejects_unknown_metric_kind(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "start_state": "missing.state",
                "max_turns": 2,
                "success": {"kind": "party_knows_move", "move": "Cut"},
                "metrics": [{"id": "x", "kind": "not_a_matcher"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown kind"):
        load_scenario(path)


def _metric(scenario_id: str):
    scenario = load_scenario(SCENARIO)
    return next(metric for metric in scenario.metrics if metric.id == scenario_id)


def test_metric_matchers_against_fixture_jsonl() -> None:
    events = read_jsonl(FIXTURES / "vermilion-success.jsonl")
    assert evaluate_metric(_metric("cant_learn_turn"), events) == 2
    assert evaluate_metric(_metric("hm01_same_member_retries"), events) == 1
    assert evaluate_metric(_metric("pc_unchanged_repeats"), events) == 1
    assert evaluate_metric(_metric("mart_buy_turn"), events) == 6
    assert evaluate_metric(_metric("party_grew_turn"), events) == 7
    assert evaluate_metric(_metric("knows_cut_turn"), events) == 7
    assert evaluate_metric(_metric("note_calls"), events) == 2
    assert evaluate_metric(_metric("llm_calls"), events) == 8
    assert evaluate_metric(_metric("prompt_tokens"), events) == 765
    assert evaluate_metric(_metric("completion_tokens"), events) == 67
    assert evaluate_metric(_metric("cost_usd"), events) == pytest.approx(0.00020085)
    bag_metric = _metric("party_grew_turn")
    assert bag_metric.kind == "first_party_count_gt"

    from harness.bench.scenario import MetricDef

    bag = MetricDef(id="got_balls", kind="first_bag_item", spec={"regex": "(?i)pok.?\\s*ball"})
    assert evaluate_metric(bag, events) == 7
    actions = MetricDef(
        id="a_after",
        kind="count_actions_after",
        spec={
            "action": "press",
            "args_regex": "A",
            "after": {"screen_text": "(?i)can.?t learn"},
        },
    )
    assert evaluate_metric(actions, events) == 3


def test_hm01_same_member_retries_on_real_game_text() -> None:
    events = [
        {"type": "observation", "payload": {"turn": 1, "screen_text": ""}},
        {"type": "observation", "payload": {"turn": 2, "screen_text": "BLASTOISE is not / compatible with"}},
        {"type": "observation", "payload": {"turn": 3, "screen_text": "It can't learn / CUT."}},
        {"type": "observation", "payload": {"turn": 4, "screen_text": ""}},
        {"type": "observation", "payload": {"turn": 5, "screen_text": "CHARMANDER is not / compatible with"}},
        {"type": "observation", "payload": {"turn": 6, "screen_text": ""}},
        {"type": "observation", "payload": {"turn": 7, "screen_text": "BLASTOISE is not / compatible with"}},
        {"type": "observation", "payload": {"turn": 8, "screen_text": "BLASTOISE is not / compatible with"}},
    ]
    assert evaluate_metric(_metric("hm01_same_member_retries"), events) == 1


def test_timeout_trial_censors_first_turn_metrics_at_max_turns() -> None:
    scenario = load_scenario(SCENARIO)
    events = read_jsonl(FIXTURES / "vermilion-timeout.jsonl")
    scored = score_trial(
        scenario,
        events,
        max_turns=2,
        success=False,
        turns=2,
        wall_time_s=1.25,
        model="mistral-5-flash",
    )
    assert scored["success"] is False
    assert scored["censored_at_max_turns"] is True
    assert scored["metrics"]["cant_learn_turn"] == 2
    assert scored["metrics"]["knows_cut_turn"] == 2
    assert scored["metrics"]["mart_buy_turn"] == 2
    assert scored["censored"]["knows_cut_turn"] is True
    assert scored["metrics"]["note_calls"] == 0
    assert scored["metrics"]["llm_calls"] == 2
    assert scored["metrics"]["wall_time_s"] == 1.25
    observed = score_trial(
        scenario,
        read_jsonl(FIXTURES / "vermilion-success.jsonl"),
        max_turns=8,
        success=False,
        turns=8,
        wall_time_s=2.0,
        model="mistral-5-flash",
    )
    assert observed["censored_at_max_turns"] is True
    assert observed["metrics"]["cant_learn_turn"] == 2
    assert observed["censored"]["cant_learn_turn"] is False
    assert observed["metrics"]["mart_buy_turn"] == 6
    assert observed["censored"]["mart_buy_turn"] is False


def test_report_aggregation_includes_censoring_and_success_rate() -> None:
    scenario = load_scenario(SCENARIO)
    success_events = read_jsonl(FIXTURES / "vermilion-success.jsonl")
    timeout_events = read_jsonl(FIXTURES / "vermilion-timeout.jsonl")
    success = score_trial(
        scenario,
        success_events,
        max_turns=80,
        success=True,
        turns=7,
        wall_time_s=3.0,
        model="mistral-5-flash",
    )
    timeout = score_trial(
        scenario,
        timeout_events,
        max_turns=80,
        success=False,
        turns=80,
        wall_time_s=9.0,
        model="mistral-5-flash",
    )
    summary = aggregate_trials(
        [
            {"variant": "A", **success},
            {"variant": "A", **timeout},
        ]
    )
    variant = summary["variants"]["A"]
    assert variant["trials"] == 2
    assert variant["successes"] == 1
    assert variant["success_rate"] == 0.5
    knows = variant["metrics"]["knows_cut_turn"]
    assert knows["min"] == 7
    assert knows["max"] == 80
    assert knows["median"] == 43.5
    table = render_markdown(summary)
    assert "knows_cut_turn" in table
    assert "50%" in table
    assert "Success rate" in table


def test_guard_refuses_live_save_and_memory_paths(tmp_path: Path) -> None:
    live_sav = tmp_path / "pokeblue.sav"
    live_memory = tmp_path / "pokeblue.sav.memory.json"
    live_sav.write_bytes(b"sav")
    live_memory.write_text("{}", encoding="utf-8")
    live = live_paths_from_env(
        {
            "POKEMON_SAV_PATH": str(live_sav),
            "POKEMON_AGENT_MEMORY_PATH": str(live_memory),
        }
    )
    with pytest.raises(SystemExit, match="live save/memory"):
        refuse_live_writes([live_sav], live)
    with pytest.raises(SystemExit, match="live save/memory"):
        refuse_live_writes([live_memory], live)
    with pytest.raises(SystemExit, match="live save/memory"):
        refuse_live_out_dir(live_memory, live)
    refuse_live_writes([tmp_path / "trial" / "memory.json"], live)


class _FakeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, _messages: list[dict[str, Any]], *, model: str, **_kwargs: Any) -> LLMResponse:
        self.calls += 1
        tool_call = SimpleNamespace(
            id=f"call-{self.calls}",
            function=SimpleNamespace(name="press", arguments='{"buttons":["A"]}'),
        )
        message = SimpleNamespace(content="", tool_calls=[tool_call])
        raw = SimpleNamespace(choices=[SimpleNamespace(message=message)])
        return LLMResponse(
            provider="fake",
            model=model,
            content="",
            reasoning=None,
            usage={"prompt_tokens": 3, "completion_tokens": 2},
            latency_ms=1,
            attempts=1,
            raw_response=raw,
            cost_usd=0.0,
        )


_FAKE_FONT = 0xCFC4
_FAKE_HWY = 0xFFB0
_FAKE_FACING = 0xC109
_FAKE_PLAY_HOURS = 0xDA40
_FAKE_PLAY_MINUTES = 0xDA41
_FAKE_PLAY_TIME = (75, 28)


class BenchFakeEmulator(FakeEmulator):
    def __init__(self, rom_path: Path | None = None, sym_path: Path | None = None):
        super().__init__(rom_path, sym_path)
        self.memory[_FAKE_FONT] = 0
        self.memory[_FAKE_HWY] = 0x90
        self.memory[_FAKE_FACING] = 0x04
        self.memory[_FAKE_PLAY_HOURS] = _FAKE_PLAY_TIME[0]
        self.memory[_FAKE_PLAY_MINUTES] = _FAKE_PLAY_TIME[1]

    def _sync_memory(self) -> None:
        super()._sync_memory()
        self.memory[_FAKE_FONT] = 0
        self.memory[_FAKE_HWY] = 0x90
        self.memory[_FAKE_FACING] = 0x04
        self.memory[_FAKE_PLAY_HOURS] = _FAKE_PLAY_TIME[0]
        self.memory[_FAKE_PLAY_MINUTES] = _FAKE_PLAY_TIME[1]


def _write_eval_sym(path: Path, base: Path) -> None:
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


def test_smoke_two_turns_stubbed_llm_does_not_touch_live_files(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_sav = tmp_path / "live" / "pokeblue.sav"
    live_memory = tmp_path / "live" / "pokeblue.sav.memory.json"
    live_sav.parent.mkdir(parents=True)
    live_sav.write_bytes(b"sav-bytes")
    live_memory.write_text('{"notes":"live-notes"}', encoding="utf-8")
    Path(str(live_sav) + ".live").write_bytes(b"sav-live")
    Path(str(live_memory) + ".live").write_text('{"notes":"live-live"}', encoding="utf-8")

    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokeblue.sym", fake_sym)
    state_path = tmp_path / "tiny.state"
    seed_emu = BenchFakeEmulator(rom)
    seed_emu.map_id = 5
    seed_emu.x = 4
    seed_emu.y = 5
    seed_emu.party_count = 1
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)

    memory_path = tmp_path / "seed.memory.json"
    memory_path.write_text(
        json.dumps({"version": 1, "notes": "teach Cut", "rom": "pokeblue"}),
        encoding="utf-8",
    )
    scenario_path = tmp_path / "tiny.json"
    scenario_path.write_text(
        json.dumps(
            {
                "name": "tiny",
                "start_state": str(state_path),
                "memory": str(memory_path),
                "max_turns": 2,
                "success": {"kind": "party_knows_move", "move": "Cut"},
                "metrics": [
                    {"id": "knows_cut_turn", "kind": "first_party_move", "move": "Cut"},
                    {"id": "note_calls", "kind": "tool_count", "tool": "note"},
                    {"id": "llm_calls", "kind": "llm_calls"},
                    {"id": "prompt_tokens", "kind": "usage", "field": "prompt_tokens"},
                    {"id": "completion_tokens", "kind": "usage", "field": "completion_tokens"},
                    {"id": "cost_usd", "kind": "cost"},
                    {"id": "wall_time_s", "kind": "wall_time"},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(live_sav))
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(live_memory))

    out_dir = tmp_path / "bench-out"
    llm = _FakeLLM()
    result = run_scenario(
        scenario_path=scenario_path,
        variant_name="A",
        trials=1,
        max_turns=2,
        out_dir=out_dir,
        rom_path=rom,
        model="openai/gpt-5-nano",
        emulator_factory=lambda _rom, _sym: BenchFakeEmulator(_rom),
        llm=llm,
        sym_path=tmp_path / "pokeblue.sym",
    )

    assert llm.calls >= 1
    trial = result["trials"][0]
    assert trial["turns"] == 2
    assert trial["success"] is False
    assert trial["metrics"]["knows_cut_turn"] == 2
    trial_dir = out_dir / "variant-A" / "trial-001"
    saved_trial = json.loads((trial_dir / "trial.json").read_text(encoding="utf-8"))
    manifest = saved_trial["model_surface"]
    assert manifest == trial["model_surface"]
    assert manifest["manifest_version"] == 1
    assert manifest["package_id"] == "O3-A2-P4"
    assert manifest["comparability_group_components"]["scenario_id"] == "tiny"
    assert manifest["comparability_group_components"]["start_state_sha256"] == hashlib.sha256(
        state_path.read_bytes()
    ).hexdigest()
    assert manifest["rom"]["sha256"] == hashlib.sha256(rom.read_bytes()).hexdigest()
    assert manifest["emulator"]["implementation"] == "BenchFakeEmulator"
    assert manifest["assistance"]["bench_variant"] == "A"
    events = [json.loads(line) for line in (trial_dir / "harness.jsonl").read_text(encoding="utf-8").splitlines()]
    surface_events = [event for event in events if event.get("type") == "model_surface"]
    assert len(surface_events) == 1
    assert surface_events[0]["payload"] == manifest
    assert surface_events[0]["turn_id"] is None
    first_turn = next(index for index, event in enumerate(events) if event.get("type") == "turn_started")
    assert events.index(surface_events[0]) < first_turn
    assert (out_dir / "variant-A" / "trial-001" / "harness.jsonl").is_file()
    assert (out_dir / "report.md").is_file()
    assert live_sav.read_bytes() == b"sav-bytes"
    assert live_memory.read_text(encoding="utf-8") == '{"notes":"live-notes"}'
    assert Path(str(live_sav) + ".live").read_bytes() == b"sav-live"
    assert Path(str(live_memory) + ".live").read_text(encoding="utf-8") == '{"notes":"live-live"}'
    harness_text = (out_dir / "variant-A" / "trial-001" / "harness.jsonl").read_text(encoding="utf-8")
    assert "test-not-a-real-key" not in harness_text
    copied = out_dir / "variant-A" / "trial-001" / "live-copies"
    assert (copied / "pokeblue.sav").read_bytes() == b"sav-bytes"
    trial_dir = out_dir / "variant-A" / "trial-001"
    assert (trial_dir / "pokeblue.sav").is_file()
    restored = False
    for line in harness_text.splitlines():
        event = json.loads(line)
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        if payload.get("status") == "durable_memory_restored":
            restored = True
            assert str(trial_dir) in str(payload.get("path") or "") or ".trial-001.staging" in str(
                payload.get("path") or ""
            )
    assert restored
    live_memory_payload = json.loads((trial_dir / "memory.json.live").read_text(encoding="utf-8"))
    assert live_memory_payload.get("notes") == "teach Cut"
    shared = PROJECT_ROOT / "states" / "shared" / "agent-memory-pokeblue.json"
    assert not shared.exists() or "teach Cut" not in shared.read_text(encoding="utf-8")


def test_run_refuses_out_dir_equal_to_live_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_memory = tmp_path / "pokeblue.sav.memory.json"
    live_memory.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(live_memory))
    scenario_path = tmp_path / "tiny.json"
    scenario_path.write_text(
        json.dumps(
            {
                "start_state": str(tmp_path / "missing.state"),
                "max_turns": 1,
                "success": {"kind": "party_knows_move", "move": "Cut"},
                "metrics": [{"id": "llm_calls", "kind": "llm_calls"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="live save/memory"):
        run_scenario(
            scenario_path=scenario_path,
            variant_name="A",
            trials=1,
            max_turns=1,
            out_dir=live_memory,
            rom_path=tmp_path / "missing.gb",
        )


def test_failed_rerun_keeps_previous_trial(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokeblue.sym", fake_sym)
    state_path = tmp_path / "tiny.state"
    seed_emu = BenchFakeEmulator(rom)
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)
    memory_path = tmp_path / "seed.memory.json"
    memory_path.write_text(json.dumps({"version": 1, "notes": "keep me", "rom": "pokeblue"}), encoding="utf-8")
    scenario_path = tmp_path / "tiny.json"
    scenario_path.write_text(
        json.dumps(
            {
                "name": "tiny",
                "start_state": str(state_path),
                "memory": str(memory_path),
                "max_turns": 1,
                "success": {"kind": "party_knows_move", "move": "Cut"},
                "metrics": [{"id": "llm_calls", "kind": "llm_calls"}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    out_dir = tmp_path / "bench-out"
    kwargs = dict(
        scenario_path=scenario_path,
        variant_name="A",
        trials=1,
        max_turns=1,
        out_dir=out_dir,
        rom_path=rom,
        emulator_factory=lambda _rom, _sym: BenchFakeEmulator(_rom),
        llm=_FakeLLM(),
        sym_path=tmp_path / "pokeblue.sym",
    )
    run_scenario(**kwargs)
    previous = (out_dir / "variant-A" / "trial-001" / "trial.json").read_text(encoding="utf-8")
    memory_path.unlink()
    with pytest.raises(SystemExit, match="memory snapshot not found"):
        run_scenario(**kwargs)
    assert (out_dir / "variant-A" / "trial-001" / "trial.json").read_text(encoding="utf-8") == previous


def test_report_ignores_leftover_trials_from_a_larger_batch(tmp_path: Path) -> None:
    variant = tmp_path / "variant-A"
    for index, success in ((1, True), (2, False)):
        trial = variant / f"trial-{index:03d}"
        trial.mkdir(parents=True)
        (trial / "trial.json").write_text(
            json.dumps(
                {
                    "variant": "A",
                    "trial": index,
                    "success": success,
                    "metrics": {"knows_cut_turn": 7 if success else 80},
                }
            ),
            encoding="utf-8",
        )
    (variant / "batch.json").write_text(
        json.dumps({"variant": "A", "scenario": "vermilion-cut", "trials": [1]}),
        encoding="utf-8",
    )
    from harness.bench.report import load_trial_results

    rows = load_trial_results(tmp_path)
    assert len(rows) == 1
    assert rows[0]["trial"] == 1
    summary = aggregate_trials(rows)
    assert summary["variants"]["A"]["trials"] == 1
    assert summary["variants"]["A"]["success_rate"] == 1.0
