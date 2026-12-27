from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from env.emulator import FakeEmulator
from harness.eval.metrics import compute_metrics, format_compare_table
from harness.eval.replay import (
    DEFAULT_TURNS,
    HARD_MAX_TURNS,
    compare_metrics,
    parse_args,
    run_replay,
)
from harness.llm import LLMResponse


def _turn(**overrides: Any) -> dict[str, Any]:
    row = {
        "turn": 1,
        "map_id": 88,
        "x": 4,
        "y": 5,
        "in_dialogue": False,
        "objective": "ss-ticket",
        "facing": "UP",
        "target": "slot:1",
        "action_tool": "press",
        "action_args": {"buttons": ["A"]},
        "exits": [{"x": 3, "y": 7, "to": "Route 25"}],
    }
    row.update(overrides)
    return row


def test_metrics_count_single_a_streaks_and_dialogue_gotos() -> None:
    turns = [
        _turn(turn=1, in_dialogue=False, action_tool="press", action_args={"buttons": ["A"]}),
        _turn(turn=2, in_dialogue=True, action_tool="goto", action_args={"x": 3, "y": 7}),
        _turn(turn=3, in_dialogue=True, action_tool="press", action_args={"buttons": ["A"]}),
        _turn(turn=4, in_dialogue=True, action_tool="press", action_args={"buttons": ["A"]}),
        _turn(turn=5, in_dialogue=False, action_tool="press", action_args={"buttons": ["A"]}),
        _turn(
            turn=6,
            in_dialogue=False,
            x=4,
            y=4,
            action_tool="goto",
            action_args={"x": 3, "y": 7},
        ),
        _turn(
            turn=7,
            map_id=36,
            x=10,
            y=12,
            objective="route-25",
            in_dialogue=False,
            action_tool="move",
            action_args={"direction": "DOWN", "steps": 1},
        ),
    ]
    metrics = compute_metrics(turns, until_map=36, prompt_tokens=10, completion_tokens=4)
    assert metrics["turns"] == 7
    assert metrics["single_a_presses"] == 4
    assert metrics["longest_identical_action_streak"] == 3
    assert metrics["distinct_tiles"] == 3
    assert metrics["map_changes"] == 1
    assert metrics["objective_changes"] == 1
    assert metrics["dialogue_turns"] == 3
    assert metrics["overworld_turns"] == 4
    assert metrics["goto_attempts_dialogue"] == 1
    assert metrics["goto_attempts_free"] == 1
    assert metrics["exit_attempts_dialogue"] == 1
    assert metrics["exit_attempts_free"] == 1
    assert metrics["target_reached"] is True
    assert metrics["target_reached_turn"] == 7
    assert metrics["total_tokens"] == 14


def test_metrics_count_voluntary_interaction_restarts() -> None:
    turns = [
        _turn(turn=1, in_dialogue=False, action_args={"buttons": ["A"]}),
        _turn(turn=2, in_dialogue=True, action_args={"buttons": ["A"]}),
        _turn(turn=3, in_dialogue=True, action_args={"buttons": ["A"]}),
        _turn(turn=4, in_dialogue=False, action_args={"buttons": ["A"]}),
        _turn(turn=5, in_dialogue=True, action_args={"buttons": ["A"]}),
        _turn(turn=6, in_dialogue=False, x=5, y=5, target="slot:2", action_args={"buttons": ["B"]}),
        _turn(turn=7, in_dialogue=True, x=5, y=5, target="slot:2", action_args={"buttons": ["A"]}),
    ]
    metrics = compute_metrics(turns)
    # First restart is turn 5: same tile (4,5) and same target slot:1 after the
    # conversation closed on turn 4. The later talk at (5,5) is a new interaction.
    assert metrics["voluntary_interaction_restarts"] == 1


def test_until_objective_records_first_matching_turn() -> None:
    turns = [
        _turn(turn=1, objective="ss-ticket"),
        _turn(turn=2, objective="ss-ticket"),
        _turn(turn=3, objective="route-25"),
    ]
    metrics = compute_metrics(turns, until_objective="route-25")
    assert metrics["target_reached"] is True
    assert metrics["target_reached_turn"] == 3
    missed = compute_metrics(turns, until_objective="champion")
    assert missed["target_reached"] is False
    assert missed["target_reached_turn"] is None
    arrived = compute_metrics(
        [_turn(turn=1, map_id=88, after_map_id=36, after_x=10, after_y=12, after_objective="route-25")],
        until_map=36,
    )
    assert arrived["target_reached"] is True
    assert arrived["target_reached_turn"] == 1
    assert arrived["map_changes"] == 1
    assert arrived["objective_changes"] == 1
    assert arrived["distinct_tiles"] == 2


def test_metrics_count_every_tool_call_in_a_turn() -> None:
    turns = [
        _turn(
            turn=1,
            actions=[
                {"tool": "press", "args": {"buttons": ["A"]}},
                {"tool": "note", "args": {"text": "talk to Bill"}},
            ],
            action_tool="note",
            action_args={"text": "talk to Bill"},
        ),
        _turn(
            turn=2,
            in_dialogue=True,
            actions=[
                {"tool": "goto", "args": {"x": 3, "y": 7}},
                {"tool": "note", "args": {"text": "talk to Bill"}},
            ],
            action_tool="note",
            action_args={"text": "talk to Bill"},
        ),
    ]
    metrics = compute_metrics(turns)
    assert metrics["single_a_presses"] == 0
    assert metrics["goto_attempts_dialogue"] == 1
    assert metrics["longest_identical_action_streak"] == 1


def test_compare_table_lists_core_metrics(tmp_path: Path) -> None:
    left = compute_metrics([_turn(turn=1)])
    right = compute_metrics([_turn(turn=1), _turn(turn=2, action_args={"buttons": ["B"]})])
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps(left), encoding="utf-8")
    b.write_text(json.dumps(right), encoding="utf-8")
    table = compare_metrics(a, b)
    assert "single_a_presses" in table
    assert "longest_identical_action_streak" in table
    assert format_compare_table(left, right) == table


def test_parse_args_defaults_and_hard_max() -> None:
    args = parse_args(
        ["--state", "a.state", "--rom", "pokeblue.gb", "--out", "out", "--model", "mistral-5-flash"]
    )
    assert args.turns == DEFAULT_TURNS
    assert args.seed is None
    with pytest.raises(SystemExit):
        parse_args(["--state", "a.state", "--rom", "pokeblue.gb", "--out", "out", "--turns", str(HARD_MAX_TURNS + 1)])
    with pytest.raises(SystemExit):
        parse_args(["--turns", "10"])
    compare = parse_args(["--compare", "a.json", "b.json"])
    assert compare.compare == ["a.json", "b.json"]
    seeded = parse_args(
        [
            "--state",
            "a.state",
            "--rom",
            "pokeblue.gb",
            "--out",
            "out",
            "--seed",
            "7",
            "--memory",
            "notes.json",
            "--until-map",
            "36",
        ]
    )
    assert seeded.seed == 7
    assert seeded.until_map == 36
    assert seeded.memory == Path("notes.json")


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


# Fake RAM addresses used only by the eval tests. hWY must read as hidden
# (0x90) or every fake turn looks like dialogue. Play time 75:28 matches the
# t5600 savestate that sat one minute behind the memory file.
_FAKE_FONT = 0xCFC4
_FAKE_HWY = 0xFFB0
_FAKE_FACING = 0xC109
_FAKE_PLAY_HOURS = 0xDA40
_FAKE_PLAY_MINUTES = 0xDA41
_FAKE_BADGES = 0xD356
_FAKE_PLAY_TIME = (75, 28)


class EvalFakeEmulator(FakeEmulator):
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
                f"00:{_FAKE_BADGES:04X} wObtainedBadges",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_fake_state(path: Path, emulator: FakeEmulator) -> None:
    emulator.save_state(path)


def test_replay_cli_runs_fake_emulator_without_touching_live_files(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    live_sav = tmp_path / "live" / "pokeblue.sav"
    live_memory = tmp_path / "live" / "pokeblue.sav.memory.json"
    live_runs = tmp_path / "live" / "runs"
    live_sav.parent.mkdir(parents=True)
    live_runs.mkdir()
    live_sav.write_bytes(b"sav-bytes")
    live_memory.write_text('{"notes":"live-notes"}', encoding="utf-8")
    marker = live_runs / "keep.txt"
    marker.write_text("untouched", encoding="utf-8")

    seed_memory = tmp_path / "stale.memory.json"
    seed_memory.write_text(
        json.dumps({"version": 1, "notes": "interact with Bill below", "rom": "pokered"}),
        encoding="utf-8",
    )

    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "bill.state"
    seed_emu = EvalFakeEmulator(rom)
    seed_emu.map_id = 88
    seed_emu.x = 4
    seed_emu.y = 5
    seed_emu._sync_memory()
    _write_fake_state(state_path, seed_emu)

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(live_sav))
    monkeypatch.setenv("POKEMON_AGENT_MEMORY_PATH", str(live_memory))
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")

    out_dir = tmp_path / "eval-out"
    llm = _FakeLLM()

    def factory(_rom: Path, _sym: Path | None) -> EvalFakeEmulator:
        return EvalFakeEmulator(_rom)

    metrics = run_replay(
        state_path=state_path,
        rom_path=rom,
        out_dir=out_dir,
        turns=2,
        model="openai/gpt-5-nano",
        memory_path=seed_memory,
        emulator_factory=factory,
        llm=llm,
        sym_path=tmp_path / "pokered.sym",
    )

    assert llm.calls >= 1
    assert metrics["turns"] == 2
    assert metrics["single_a_presses"] == 2
    assert metrics["prompt_tokens"] == 3 * llm.calls
    assert (out_dir / "harness.jsonl").is_file()
    assert (out_dir / "metrics.json").is_file()
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["turns"] == 2
    manifest = saved["model_surface"]
    assert manifest == metrics["model_surface"]
    assert manifest["manifest_version"] == 1
    assert manifest["package_id"] == "O3-A2-P4"
    assert manifest["comparability_group_components"]["scenario_id"] is None
    assert manifest["comparability_group_components"]["start_state_sha256"] == hashlib.sha256(
        state_path.read_bytes()
    ).hexdigest()
    assert manifest["rom"]["sha256"] == hashlib.sha256(rom.read_bytes()).hexdigest()
    assert manifest["emulator"]["implementation"] == "EvalFakeEmulator"
    events = [json.loads(line) for line in (out_dir / "harness.jsonl").read_text(encoding="utf-8").splitlines()]
    surface_events = [event for event in events if event.get("type") == "model_surface"]
    assert len(surface_events) == 1
    assert surface_events[0]["payload"] == manifest
    assert surface_events[0]["turn_id"] is None
    first_turn = next(index for index, event in enumerate(events) if event.get("type") == "turn_started")
    assert events.index(surface_events[0]) < first_turn
    copied = json.loads((out_dir / "memory.json").read_text(encoding="utf-8"))
    assert "notes" in copied
    assert live_sav.read_bytes() == b"sav-bytes"
    assert live_memory.read_text(encoding="utf-8") == '{"notes":"live-notes"}'
    assert marker.read_text(encoding="utf-8") == "untouched"
    harness_text = (out_dir / "harness.jsonl").read_text(encoding="utf-8")
    assert "test-not-a-real-key" not in harness_text
    assert '"type": "llm_call"' in harness_text or '"type":"llm_call"' in harness_text.replace(" ", "")
    turns = json.loads((out_dir / "turns.json").read_text(encoding="utf-8"))
    assert turns[0]["in_dialogue"] is False
    assert turns[0]["control"] == "OVERWORLD"
    assert turns[0]["actions"] == [{"tool": "press", "args": {"buttons": ["A"]}}]


def test_replay_rejects_missing_labels_and_keeps_previous_results(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    state_path = tmp_path / "bill.state"
    EvalFakeEmulator(rom).save_state(state_path)
    out_dir = tmp_path / "eval-out"
    out_dir.mkdir()
    previous = out_dir / "metrics.json"
    previous.write_text('{"turns": 9}\n', encoding="utf-8")
    (out_dir / "harness.jsonl").write_text("{}\n", encoding="utf-8")

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    with pytest.raises(SystemExit, match="missing RAM labels"):
        run_replay(
            state_path=state_path,
            rom_path=rom,
            out_dir=out_dir,
            turns=1,
            emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
            llm=_FakeLLM(),
            sym_path=fake_sym,
        )
    assert previous.read_text(encoding="utf-8") == '{"turns": 9}\n'
    assert (out_dir / "harness.jsonl").read_text(encoding="utf-8") == "{}\n"

    with pytest.raises(SystemExit, match="memory file not found"):
        run_replay(
            state_path=state_path,
            rom_path=rom,
            out_dir=out_dir,
            turns=1,
            memory_path=tmp_path / "missing.memory.json",
            emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
            llm=_FakeLLM(),
            sym_path=fake_sym,
        )
    assert previous.read_text(encoding="utf-8") == '{"turns": 9}\n'


def test_replay_force_loads_memory_seed_ahead_of_savestate_play_time(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "bill.state"
    seed_emu = EvalFakeEmulator(rom)
    seed_emu.map_id = 88
    seed_emu.x = 4
    seed_emu.y = 5
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)

    seed_memory = tmp_path / "ahead.memory.json"
    seed_memory.write_text(
        json.dumps(
            {
                "version": 1,
                "rom": "pokered",
                "play_time": "75:29",
                "play_minutes": 75 * 60 + 29,
                "notes": "interact with Bill below\ngot the ticket",
                "note_records": [
                    {
                        "text": "interact with Bill below",
                        "turn": 10,
                        "objective": "ss-ticket",
                        "archived": False,
                        "source": "agent",
                    },
                    {
                        "text": "got the ticket",
                        "turn": 8,
                        "objective": "ss-ticket",
                        "archived": True,
                        "source": "agent",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    out_dir = tmp_path / "eval-out"
    metrics = run_replay(
        state_path=state_path,
        rom_path=rom,
        out_dir=out_dir,
        turns=1,
        memory_path=seed_memory,
        emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
        llm=_FakeLLM(),
        sym_path=tmp_path / "pokered.sym",
    )

    assert metrics["notes_active"] == 1
    assert metrics["notes_archived"] == 1
    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["notes_active"] == 1
    assert saved["notes_archived"] == 1
    logged = capsys.readouterr().out
    assert "FORCE-LOADED replay memory seed: 1 active notes, 1 archived notes" in logged
    assert "ahead of save" in logged
    harness_text = (out_dir / "harness.jsonl").read_text(encoding="utf-8")
    assert "eval_memory_seed_force_loaded" in harness_text
    assert "interact with Bill below" in harness_text


def test_replay_fails_when_memory_seed_notes_are_not_loaded(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "bill.state"
    EvalFakeEmulator(rom).save_state(state_path)
    seed_memory = tmp_path / "wrong-rom.memory.json"
    seed_memory.write_text(
        json.dumps(
            {
                "version": 1,
                "rom": "pokeblue",
                "play_time": "75:28",
                "notes": "interact with Bill below",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    llm = _FakeLLM()
    with pytest.raises(SystemExit, match="seed was rejected"):
        run_replay(
            state_path=state_path,
            rom_path=rom,
            out_dir=tmp_path / "eval-out",
            turns=1,
            memory_path=seed_memory,
            emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
            llm=llm,
            sym_path=tmp_path / "pokered.sym",
        )
    assert llm.calls == 0


def test_replay_fails_when_note_free_memory_seed_is_rejected(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "bill.state"
    EvalFakeEmulator(rom).save_state(state_path)
    seed_memory = tmp_path / "maps-only.memory.json"
    seed_memory.write_text(
        json.dumps(
            {
                "version": 1,
                "rom": "pokeblue",
                "play_time": "75:28",
                "notes": "",
                "world": {"88": {"name": "BillsHouse"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    llm = _FakeLLM()
    with pytest.raises(SystemExit, match="seed was rejected"):
        run_replay(
            state_path=state_path,
            rom_path=rom,
            out_dir=tmp_path / "eval-out",
            turns=1,
            memory_path=seed_memory,
            emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
            llm=llm,
            sym_path=tmp_path / "pokered.sym",
        )
    assert llm.calls == 0


def test_replay_until_objective_uses_seeded_world_at_turn_zero(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "pewter.state"
    seed_emu = EvalFakeEmulator(rom)
    seed_emu.map_id = 2
    seed_emu.x = 10
    seed_emu.y = 12
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)

    seed_memory = tmp_path / "cerulean-visit.memory.json"
    seed_memory.write_text(
        json.dumps(
            {
                "version": 1,
                "rom": "pokered",
                "play_time": "75:29",
                "play_minutes": 75 * 60 + 29,
                "notes": "Misty is in Cerulean Gym",
                "world": {"65": {"name": "CeruleanGym"}},
            }
        ),
        encoding="utf-8",
    )

    def factory(_rom: Path, _sym: Path | None) -> EvalFakeEmulator:
        emu = EvalFakeEmulator(_rom)
        emu.memory[_FAKE_BADGES] = 0x01  # Boulder: current milestone is Cascade
        return emu

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    llm = _FakeLLM()
    metrics = run_replay(
        state_path=state_path,
        rom_path=rom,
        out_dir=tmp_path / "eval-out",
        turns=1,
        memory_path=seed_memory,
        until_objective="route3",
        emulator_factory=factory,
        llm=llm,
        sym_path=tmp_path / "pokered.sym",
    )

    assert metrics["notes_active"] == 1
    assert metrics["target_reached"] is False
    assert metrics["turns"] == 1
    assert llm.calls >= 1


def test_replay_turn_zero_target_still_emits_one_manifest(
    tmp_path: Path, fake_rom: Path, fake_sym: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "pokered.gbc"
    rom.write_bytes(fake_rom.read_bytes())
    _write_eval_sym(tmp_path / "pokered.sym", fake_sym)
    state_path = tmp_path / "target.state"
    seed_emu = EvalFakeEmulator(rom)
    seed_emu.map_id = 88
    seed_emu._sync_memory()
    seed_emu.save_state(state_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    llm = _FakeLLM()

    metrics = run_replay(
        state_path=state_path,
        rom_path=rom,
        out_dir=tmp_path / "eval-out",
        turns=1,
        until_map=88,
        emulator_factory=lambda _rom, _sym: EvalFakeEmulator(_rom),
        llm=llm,
        sym_path=tmp_path / "pokered.sym",
    )

    assert metrics["target_reached"] is True
    assert metrics["target_reached_turn"] == 0
    assert llm.calls == 0
    assert metrics["model_surface"]["manifest_version"] == 1
    events = [
        json.loads(line)
        for line in (tmp_path / "eval-out" / "harness.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    surface_events = [event for event in events if event.get("type") == "model_surface"]
    assert len(surface_events) == 1
    assert surface_events[0]["payload"] == metrics["model_surface"]
