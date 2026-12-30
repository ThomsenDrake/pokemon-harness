from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from env.emulator import FakeEmulator
from harness.eval.__main__ import main as eval_cli_main
from harness.eval.matchers import success_reached
from harness.eval.report import compare_runs
from harness.eval.runner import HARD_MAX_TURNS, run_suite, run_trial
from harness.eval.scenario import (
    _SAFE_ID_RE,
    load_scenario,
    load_suite,
    override_scenario_states_dir,
    override_suite_states_dir,
)
from harness.eval.validate import KNOWN_MILESTONES, validate_paths, validate_suite
from harness.llm import LLMResponse
from harness.meta import MilestoneTracker

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = REPO_ROOT / "bench" / "suites" / "full-game-blue-12.json"
LEGACY_VERMILION = REPO_ROOT / "bench" / "scenarios" / "vermilion-cut.json"

EXPECTED_SLICE_IDS = (
    "01-pallet-starter",
    "02-viridian-parcel",
    "03-pewter-brock",
    "04-mt-moon",
    "05-cerulean-bill",
    "06-vermilion-cut",
    "07-vermilion-gym",
    "08-celadon-hideout",
    "09-tower-snorlax",
    "10-silph-co",
    "11-safari-surf",
    "12-victory-road-e4",
)

SPOILER_PATTERNS = (
    r"\btake_starter\b",
    r"\btrash\s*can",
    r"\bposter\b",
    r"\bhm0?1\b",
    r"\bhm0?3\b",
    r"\bpress\s+start\b",
    r"\bmart\b",
    r"\bcard\s+key\b",
    r"\blift\s+key\b",
    r"\bboulder\b(?!\s+badge)",
    r"\bswitch\b",
    r"\bcut\b",
    r"\bpc\b",
    r"\bgoto\b",
    r"\btravel_to\b",
    r"\buse_item\b",
    r"\bparty_action\b",
)

_FAKE_FONT = 0xCFC4
_FAKE_HWY = 0xFFB0
_FAKE_FACING = 0xC109
_FAKE_PLAY_HOURS = 0xDA40
_FAKE_PLAY_MINUTES = 0xDA41


class _SuiteFakeEmulator(FakeEmulator):
    def __init__(self, rom_path: Path | None = None, sym_path: Path | None = None) -> None:
        super().__init__(rom_path, sym_path)
        self._apply_extra()

    def _apply_extra(self) -> None:
        self.memory[_FAKE_FONT] = 0
        self.memory[_FAKE_HWY] = 0x90
        self.memory[_FAKE_FACING] = 0x04
        self.memory[_FAKE_PLAY_HOURS] = 2
        self.memory[_FAKE_PLAY_MINUTES] = 30

    def _sync_memory(self) -> None:
        super()._sync_memory()
        self._apply_extra()


class _FakeLLM:
    def chat(self, messages: list[dict[str, Any]], *, model: str, **_kwargs: Any) -> LLMResponse:
        tc = SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(name="press", arguments=json.dumps({"buttons": ["A"]})),
        )
        msg = SimpleNamespace(content="", tool_calls=[tc])
        raw = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        return LLMResponse(
            provider="fake",
            model=model,
            content="",
            reasoning=None,
            usage={"prompt_tokens": 12, "completion_tokens": 6},
            latency_ms=1,
            attempts=1,
            raw_response=raw,
            cost_usd=0.001,
        )


def _write_sym(path: Path, base: Path, *, include_predicate_labels: bool = True) -> None:
    extra = [
        "",
        f"00:{_FAKE_FONT:04X} wFontLoaded",
        f"00:{_FAKE_HWY:04X} hWY",
        f"00:{_FAKE_FACING:04X} wSpritePlayerStateData1FacingDirection",
        f"00:{_FAKE_PLAY_HOURS:04X} wPlayTimeHours",
        f"00:{_FAKE_PLAY_MINUTES:04X} wPlayTimeMinutes",
    ]
    if include_predicate_labels:
        extra.extend(
            [
                "00:D16B wPartyMon1",
                "00:D31D wNumBagItems",
                "00:D31E wBagItems",
                "00:D356 wObtainedBadges",
                "00:D747 wEventFlags",
                "00:C3A0 wTileMap",
            ]
        )
    extra.append("")
    path.write_text(
        base.read_text(encoding="utf-8") + "\n".join(extra),
        encoding="utf-8",
    )


def _event_bits_hex(*flags: int) -> str:
    data = bytearray(320)
    for flag in flags:
        data[flag >> 3] |= 1 << (flag & 7)
    return data.hex()


def test_full_game_suite_structure_and_pr70_preservation() -> None:
    suite = load_suite(SUITE_PATH)
    assert suite.name == "full-game-blue-12"
    assert suite.default_preset == "eval"
    assert suite.default_max_turns is not None and 1 <= suite.default_max_turns <= HARD_MAX_TURNS
    assert suite.default_budget_usd is not None and suite.default_budget_usd > 0

    ids = tuple(s.id for s in suite.scenarios)
    assert ids == EXPECTED_SLICE_IDS
    assert len(set(ids)) == 12
    for scenario in suite.scenarios:
        assert _SAFE_ID_RE.fullmatch(scenario.id)
        assert 1 <= scenario.max_turns <= HARD_MAX_TURNS
        assert scenario.budget_usd is not None and scenario.budget_usd > 0

    legacy = load_scenario(LEGACY_VERMILION)
    slice_06 = next(s for s in suite.scenarios if s.id == "06-vermilion-cut")
    legacy_hm = next(m for m in legacy.metrics if m.id == "hm01_same_member_retries")
    slice_hm = next(m for m in slice_06.metrics if m.id == "hm01_same_member_retries")
    assert slice_hm.spec == legacy_hm.spec
    legacy_pc = next(m for m in legacy.metrics if m.id == "pc_unchanged_repeats")
    slice_pc = next(m for m in slice_06.metrics if m.id == "pc_unchanged_repeats")
    assert slice_pc.spec == legacy_pc.spec


def test_all_12_goals_are_fair_and_spoiler_free() -> None:
    suite = load_suite(SUITE_PATH)
    for scenario in suite.scenarios:
        assert scenario.goal is not None
        goal = scenario.goal.strip()
        assert 10 <= len(goal) <= 140
        for pattern in SPOILER_PATTERNS:
            assert not re.search(pattern, goal, re.IGNORECASE), (
                f"scenario {scenario.id} goal contains spoiler pattern {pattern!r}: {goal!r}"
            )


def test_all_12_success_predicates_are_verified_and_fire() -> None:
    suite = load_suite(SUITE_PATH)
    report = validate_suite(suite)
    assert report["schema_valid"] is True
    assert report["errors"] == []
    assert all(item["ok"] for item in report["scenarios"])

    matching_snapshots: dict[str, dict[str, Any]] = {
        "01-pallet-starter": {"milestones_reached": ["leave-bedroom", "exit-house", "get-starter"]},
        "02-viridian-parcel": {"milestones_reached": ["get-starter", "deliver-parcel"]},
        "03-pewter-brock": {"milestones_reached": ["boulder-badge"]},
        "04-mt-moon": {"map_id": 3},
        "05-cerulean-bill": {"bag": [{"id": 0x3F, "name": "S.S. Ticket", "qty": 1}]},
        "06-vermilion-cut": {"map_id": 92},
        "07-vermilion-gym": {"badges": ["Boulder", "Cascade", "Thunder"]},
        "08-celadon-hideout": {"bag": [{"id": 0x48, "name": "Silph Scope", "qty": 1}]},
        "09-tower-snorlax": {"bag": [{"id": 0x49, "name": "Poke Flute", "qty": 1}]},
        "10-silph-co": {"event_bits": _event_bits_hex(1935)},
        "11-safari-surf": {"bag": [{"id": 0xC6, "name": "HM03 Surf", "qty": 1}]},
        "12-victory-road-e4": {"milestones_reached": ["champion"]},
    }
    non_matching: dict[str, Any] = {
        "map_id": 0,
        "bag": [],
        "badges": [],
        "event_bits": _event_bits_hex(),
        "milestones_reached": [],
    }

    milestone_statuses: dict[str, dict[str, Any]] = {
        "get-starter": {
            "map_id": 40,
            "party": [{"species": "Squirtle", "level": 5, "hp": 20, "max_hp": 20}],
            "story": {"got_starter": True},
        },
        "deliver-parcel": {
            "map_id": 40,
            "party": [{"species": "Squirtle", "level": 6, "hp": 22, "max_hp": 22}],
            "story": {"got_starter": True, "oaks_parcel": "delivered", "got_pokedex": True},
            "key_items": ["Pokedex"],
        },
        "boulder-badge": {
            "map_id": 54,
            "party": [{"species": "Squirtle", "level": 12, "hp": 30, "max_hp": 30}],
            "badges": ["Boulder"],
        },
        "champion": {
            "map_id": 118,
            "party": [{"species": "Blastoise", "level": 60, "hp": 120, "max_hp": 180}],
            "badges": ["Boulder", "Cascade", "Thunder", "Rainbow", "Soul", "Marsh", "Volcano", "Earth"],
            "champion": True,
        },
    }

    for scenario in suite.scenarios:
        assert success_reached(matching_snapshots[scenario.id], scenario.success) is True
        assert success_reached(non_matching, scenario.success) is False
        if scenario.success.kind == "milestone":
            key = str(scenario.success.spec["milestone"])
            assert key in KNOWN_MILESTONES
            tracker = MilestoneTracker(emit=lambda *_args: None)
            tracker.observe(milestone_statuses[key])
            assert key in tracker.state.reached


def test_validate_cli_assets_json_and_invalid_milestone(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POKEMON_ROM_PATH", raising=False)
    monkeypatch.delenv("POKEMON_SYM_PATH", raising=False)

    rc_default = eval_cli_main(["validate", "--suite", str(SUITE_PATH), "--json"])
    assert rc_default == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["ok"] is True
    assert parsed["schema_valid"] is True
    assert parsed["assets_ready"] is False
    assert parsed["scenario_count"] == 12
    assert parsed["missing_asset_count"] >= 12

    rc_missing = eval_cli_main(
        ["validate", "--suite", str(SUITE_PATH), "--require-assets", "--json"]
    )
    assert rc_missing == 1
    parsed_missing = json.loads(capsys.readouterr().out)
    assert parsed_missing["ok"] is False
    assert parsed_missing["schema_valid"] is True
    assert parsed_missing["assets_ready"] is False

    states_dir = tmp_path / "states"
    states_dir.mkdir()
    for sid in EXPECTED_SLICE_IDS:
        (states_dir / f"{sid}.state").write_bytes(b"fake-state")

    rc_no_rom = eval_cli_main(
        [
            "validate",
            "--suite",
            str(SUITE_PATH),
            "--states-dir",
            str(states_dir),
            "--require-assets",
            "--json",
        ]
    )
    assert rc_no_rom == 1
    parsed_no_rom = json.loads(capsys.readouterr().out)
    assert parsed_no_rom["schema_valid"] is True
    assert parsed_no_rom["assets_ready"] is False

    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(fake_rom.read_bytes())

    rc_no_sym = eval_cli_main(
        [
            "validate",
            "--suite",
            str(SUITE_PATH),
            "--states-dir",
            str(states_dir),
            "--rom",
            str(rom),
            "--require-assets",
            "--json",
        ]
    )
    assert rc_no_sym == 1
    parsed_no_sym = json.loads(capsys.readouterr().out)
    assert parsed_no_sym["schema_valid"] is True
    assert parsed_no_sym["assets_ready"] is False
    assert parsed_no_sym["rom"]["exists"] is True
    assert parsed_no_sym["rom"]["sym_exists"] is False

    sym = tmp_path / "pokeblue.sym"
    _write_sym(sym, fake_sym, include_predicate_labels=True)

    rc_ready = eval_cli_main(
        [
            "validate",
            "--suite",
            str(SUITE_PATH),
            "--states-dir",
            str(states_dir),
            "--rom",
            str(rom),
            "--require-assets",
            "--json",
        ]
    )
    assert rc_ready == 0
    parsed_ready = json.loads(capsys.readouterr().out)
    assert parsed_ready["ok"] is True
    assert parsed_ready["assets_ready"] is True
    assert parsed_ready["missing_asset_count"] == 0

    missing_rom = tmp_path / "missing.gb"
    rc_missing_rom = eval_cli_main(
        [
            "validate",
            "--suite",
            str(SUITE_PATH),
            "--states-dir",
            str(states_dir),
            "--rom",
            str(missing_rom),
            "--require-assets",
        ]
    )
    assert rc_missing_rom == 1
    out_table = capsys.readouterr().out
    assert "01-pallet-starter" in out_table
    assert "present" in out_table

    bad_scenario = tmp_path / "bad-milestone.json"
    bad_scenario.write_text(
        json.dumps(
            {
                "id": "bad-slice",
                "start_state": "states/bench/01-pallet-starter.state",
                "max_turns": 20,
                "success": {"kind": "milestone", "milestone": "nonexistent-milestone"},
            }
        ),
        encoding="utf-8",
    )
    rc_bad = eval_cli_main(["validate", "--scenario", str(bad_scenario), "--json"])
    assert rc_bad == 1
    parsed_bad = json.loads(capsys.readouterr().out)
    assert parsed_bad["ok"] is False
    assert parsed_bad["schema_valid"] is False
    assert any("nonexistent-milestone" in err for err in parsed_bad["scenarios"][0]["errors"])

    proc = subprocess.run(
        [sys.executable, "-m", "harness.eval", "validate", "--suite", str(SUITE_PATH), "--json"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    sub_parsed = json.loads(proc.stdout)
    assert sub_parsed["scenario_count"] == 12
    assert sub_parsed["schema_valid"] is True

    bad_flag = tmp_path / "bad-flag.json"
    bad_flag.write_text(
        json.dumps(
            {
                "id": "bad-flag",
                "start_state": "states/bench/01-pallet-starter.state",
                "max_turns": 20,
                "success": {"kind": "event_flag", "flag": 9999},
                "metrics": [
                    {
                        "id": "bad_re",
                        "kind": "first_screen_text",
                        "regex": "[unclosed",
                    },
                    {
                        "id": "no_group",
                        "kind": "count_turns_after",
                        "after": {"screen_text": "is not compatible"},
                        "regex": "CUT",
                        "same_party_member": True,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    bad_flag_report = validate_paths(scenario_paths=[bad_flag])
    assert bad_flag_report["schema_valid"] is False
    errs = bad_flag_report["scenarios"][0]["errors"]
    assert any("event_flag" in e for e in errs)
    assert any("not a valid regex" in e for e in errs)
    assert any("no capture group" in e for e in errs)


def test_validate_predicate_sym_labels_and_sym_errors_stay_out_of_schema_valid(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(fake_rom.read_bytes())
    sym = tmp_path / "pokeblue.sym"
    _write_sym(sym, fake_sym, include_predicate_labels=False)

    states_dir = tmp_path / "states"
    states_dir.mkdir()
    for sid in EXPECTED_SLICE_IDS:
        (states_dir / f"{sid}.state").write_bytes(b"fake-state")

    report = validate_paths(
        suite_path=SUITE_PATH,
        rom_path=rom,
        states_dir=states_dir,
        require_assets=False,
    )
    assert report["schema_valid"] is True
    assert report["ok"] is True
    assert report["assets_ready"] is False
    assert report["errors"] == []

    by_id = {item["id"]: item for item in report["scenarios"]}
    assert by_id["10-silph-co"]["ok"] is True
    assert by_id["10-silph-co"]["assets_ready"] is False
    assert "wEventFlags" in by_id["10-silph-co"]["assets"]["sym"]["missing_labels"]
    assert by_id["04-mt-moon"]["assets_ready"] is True

    report_req = validate_paths(
        suite_path=SUITE_PATH,
        rom_path=rom,
        states_dir=states_dir,
        require_assets=True,
    )
    assert report_req["schema_valid"] is True
    assert report_req["assets_ready"] is False
    assert report_req["ok"] is False

    import harness.eval.validate as validate_mod

    monkeypatch.setattr(
        validate_mod,
        "parse_sym_file",
        lambda _path: (_ for _ in ()).throw(OSError("corrupt sym")),
    )
    broken_report = validate_paths(
        suite_path=SUITE_PATH,
        rom_path=rom,
        states_dir=states_dir,
        require_assets=False,
    )
    assert broken_report["schema_valid"] is True
    assert broken_report["ok"] is True
    assert broken_report["assets_ready"] is False
    assert broken_report["errors"] == []
    assert any("corrupt sym" in err for err in broken_report["asset_errors"])


def test_validate_rom_precedence_unhashable_fields_and_gen1_map_bounds(
    tmp_path: Path,
    fake_rom: Path,
    fake_sym: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    valid_rom = tmp_path / "override.gb"
    valid_rom.write_bytes(fake_rom.read_bytes())
    valid_sym = tmp_path / "override.sym"
    _write_sym(valid_sym, fake_sym, include_predicate_labels=True)
    state_file = tmp_path / "s.state"
    state_file.write_bytes(b"state")

    scenario_with_bad_rom = tmp_path / "bad-rom-scenario.json"
    scenario_with_bad_rom.write_text(
        json.dumps(
            {
                "id": "rom-override-slice",
                "start_state": str(state_file),
                "rom": str(tmp_path / "does-not-exist.gb"),
                "max_turns": 20,
                "success": {"kind": "event_flag", "flag": 1935},
            }
        ),
        encoding="utf-8",
    )

    overridden = validate_paths(
        scenario_paths=[scenario_with_bad_rom],
        rom_path=valid_rom,
        require_assets=True,
    )
    assert overridden["schema_valid"] is True
    assert overridden["assets_ready"] is True
    assert overridden["ok"] is True
    assert overridden["scenarios"][0]["assets"]["rom"]["path"] == str(valid_rom)

    not_overridden = validate_paths(
        scenario_paths=[scenario_with_bad_rom],
        require_assets=True,
    )
    assert not_overridden["schema_valid"] is True
    assert not_overridden["assets_ready"] is False
    assert not_overridden["ok"] is False

    scenario_with_good_rom = tmp_path / "good-rom-scenario.json"
    scenario_with_good_rom.write_text(
        json.dumps(
            {
                "id": "good-rom-slice",
                "start_state": str(state_file),
                "rom": str(valid_rom),
                "max_turns": 20,
                "success": {"kind": "map_id", "map_id": 3},
            }
        ),
        encoding="utf-8",
    )
    mixed_report = validate_paths(
        scenario_paths=[scenario_with_good_rom, scenario_with_bad_rom],
        require_assets=True,
    )
    assert mixed_report["schema_valid"] is True
    assert mixed_report["assets_ready"] is False
    assert mixed_report["rom"]["exists"] is False
    assert mixed_report["rom"]["sym_exists"] is False

    partial_sym = tmp_path / "partial.sym"
    _write_sym(partial_sym, fake_sym, include_predicate_labels=False)
    silph_scenario = load_scenario(REPO_ROOT / "bench" / "scenarios" / "10-silph-co.json")
    silph_states_dir = tmp_path / "silph-states"
    silph_states_dir.mkdir()
    (silph_states_dir / "10-silph-co.state").write_bytes(b"state")
    silph_ready_state = override_scenario_states_dir(silph_scenario, silph_states_dir)
    with pytest.raises(SystemExit, match="wEventFlags"):
        run_trial(
            scenario=silph_ready_state,
            trial_index=1,
            run_dir=tmp_path / "silph-run",
            rom_path=valid_rom,
            sym_path=partial_sym,
            emulator_factory=lambda r, s: _SuiteFakeEmulator(r, s),
            llm=_FakeLLM(),
        )

    unhashable_scenario = tmp_path / "unhashable.json"
    unhashable_scenario.write_text(
        json.dumps(
            {
                "id": "unhashable-slice",
                "start_state": str(state_file),
                "max_turns": 10,
                "success": {"kind": ["map_id"], "map_id": 3},
            }
        ),
        encoding="utf-8",
    )
    rc_unhashable = eval_cli_main(
        ["validate", "--scenario", str(unhashable_scenario), "--json"]
    )
    assert rc_unhashable == 1
    parsed_unhashable = json.loads(capsys.readouterr().out)
    assert parsed_unhashable["ok"] is False
    assert parsed_unhashable["schema_valid"] is False

    unhashable_suite = tmp_path / "unhashable-suite.json"
    unhashable_suite.write_text(
        json.dumps(
            {
                "name": "bad-suite",
                "default_preset": ["eval"],
                "scenarios": [str(scenario_with_bad_rom)],
            }
        ),
        encoding="utf-8",
    )
    suite_err = validate_paths(suite_path=unhashable_suite)
    assert suite_err["schema_valid"] is False
    assert suite_err["ok"] is False

    high_map = tmp_path / "high-map.json"
    high_map.write_text(
        json.dumps(
            {
                "id": "high-map-slice",
                "start_state": str(state_file),
                "max_turns": 10,
                "success": {"kind": "map_id", "map_id": 300},
            }
        ),
        encoding="utf-8",
    )
    high_map_report = validate_paths(scenario_paths=[high_map])
    assert high_map_report["schema_valid"] is False
    assert high_map_report["ok"] is False
    assert any("0..255" in err for err in high_map_report["scenarios"][0]["errors"])


def test_states_dir_override_and_path_traversal_guard(tmp_path: Path) -> None:
    suite = load_suite(SUITE_PATH)
    states_dir = tmp_path / "captured"
    states_dir.mkdir()

    overridden = override_suite_states_dir(suite, states_dir)
    for scenario in overridden.scenarios:
        assert scenario.start_state == (states_dir / f"{scenario.id}.state").resolve()

    traversal_json = tmp_path / "traversal.json"
    traversal_json.write_text(
        json.dumps(
            {
                "id": "escape-slice",
                "start_state": "../../etc/passwd",
                "max_turns": 10,
                "success": {"kind": "map_id", "map_id": 3},
            }
        ),
        encoding="utf-8",
    )
    traversal_scenario = load_scenario(traversal_json)
    with pytest.raises(ValueError, match="path traversal"):
        override_scenario_states_dir(traversal_scenario, states_dir)

    report = validate_paths(scenario_paths=[traversal_json], states_dir=states_dir)
    assert report["schema_valid"] is False
    assert report["ok"] is False

    outside = tmp_path / "secret.state"
    outside.write_bytes(b"secret")
    link = states_dir / "01-pallet-starter.state"
    os.symlink(outside, link)
    with pytest.raises(ValueError, match="escapes"):
        override_scenario_states_dir(suite.scenarios[0], states_dir)

    not_a_dir = tmp_path / "regular-file"
    not_a_dir.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        override_scenario_states_dir(suite.scenarios[0], not_a_dir)


def test_full_12_slice_offline_stream_vs_eval_ab_run(
    tmp_path: Path, fake_rom: Path, fake_sym: Path
) -> None:
    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(fake_rom.read_bytes())
    sym = tmp_path / "pokeblue.sym"
    _write_sym(sym, fake_sym)

    states_dir = tmp_path / "states"
    states_dir.mkdir()
    for idx, sid in enumerate(EXPECTED_SLICE_IDS):
        emu = _SuiteFakeEmulator(rom)
        emu.map_id = 38 if idx == 0 else 5
        emu.x = 3
        emu.y = 4
        emu.party_count = 1
        emu._sync_memory()
        emu.save_state(states_dir / f"{sid}.state")

    suite = load_suite(SUITE_PATH)
    stream_dir = tmp_path / "out-stream"
    eval_dir = tmp_path / "out-eval"
    compare_dir = tmp_path / "out-compare"

    stream_res = run_suite(
        suite,
        out_dir=stream_dir,
        trials=1,
        workers=2,
        preset="stream",
        rom_path=rom,
        sym_path=sym,
        states_dir=states_dir,
        model="fake/test-model",
        max_turns=2,
        emulator_factory=lambda r, s: _SuiteFakeEmulator(r, s),
        llm_factory=lambda *_a: _FakeLLM(),
    )
    eval_res = run_suite(
        suite,
        out_dir=eval_dir,
        trials=1,
        workers=2,
        preset="eval",
        rom_path=rom,
        sym_path=sym,
        states_dir=states_dir,
        model="fake/test-model",
        max_turns=2,
        emulator_factory=lambda r, s: _SuiteFakeEmulator(r, s),
        llm_factory=lambda *_a: _FakeLLM(),
    )

    assert len(stream_res["trials"]) == 12
    assert len(eval_res["trials"]) == 12
    assert (stream_dir / "metrics.json").is_file()
    assert (stream_dir / "report.md").is_file()
    assert (eval_dir / "metrics.json").is_file()
    assert (eval_dir / "report.md").is_file()

    for sid in EXPECTED_SLICE_IDS:
        s_manifest = json.loads((stream_dir / sid / "trial_001" / "manifest.json").read_text())
        e_manifest = json.loads((eval_dir / sid / "trial_001" / "manifest.json").read_text())
        assert s_manifest["comparability_hash"] != e_manifest["comparability_hash"]
        assert s_manifest["config"]["preset"] == "stream"
        assert e_manifest["config"]["preset"] == "eval"

    diff = compare_runs(stream_dir, eval_dir, out_dir=compare_dir)
    assert diff["comparability"]["hashes_match"] is False
    assert set(diff["scenarios"].keys()) == set(EXPECTED_SLICE_IDS)
    assert (compare_dir / "compare.md").is_file()
    assert (compare_dir / "compare.json").is_file()
    compare_json = json.loads((compare_dir / "compare.json").read_text(encoding="utf-8"))
    assert len(compare_json["scenarios"]) == 12
    compare_md = (compare_dir / "compare.md").read_text(encoding="utf-8")
    for sid in EXPECTED_SLICE_IDS:
        assert sid in compare_md


def test_06_vermilion_cut_cant_learn_turn_matches_mid_turn_use_item_not_able() -> None:
    from harness.eval.matchers import evaluate_metric, score_trial

    slice_06 = load_scenario(REPO_ROOT / "bench" / "scenarios" / "06-vermilion-cut.json")
    cant_learn = next(m for m in slice_06.metrics if m.id == "cant_learn_turn")
    mart_buy = next(m for m in slice_06.metrics if m.id == "mart_buy_turn")

    events: list[dict[str, Any]] = [
        {
            "type": "observation",
            "turn_id": "turn-078",
            "payload": {"turn": 78, "screen_text": ""},
        },
        {
            "type": "actions",
            "turn_id": "turn-078",
            "payload": {
                "tool_calls": [
                    {
                        "tool": "shop",
                        "args": {"action": "buy"},
                        "result": {"ok": False, "error": "item_name is required for shop action 'buy'"},
                    }
                ]
            },
        },
        {
            "type": "observation",
            "turn_id": "turn-079",
            "payload": {"turn": 79, "screen_text": "POKéDEX / POKéMON / ITEM / SAVE"},
        },
        {
            "type": "actions",
            "turn_id": "turn-079",
            "payload": {
                "tool_calls": [
                    {
                        "tool": "use_item",
                        "args": {"item_name": "HM01 Cut", "target_slot": 1},
                        "result": {
                            "ok": False,
                            "item": "HM01 Cut",
                            "target_slot": 1,
                            "incompatible": True,
                            "screen_text": "BLASTOISE Lv47 / ▷ NOT ABLE / BLA",
                        },
                    }
                ]
            },
        },
        {
            "type": "ram_snapshot",
            "turn_id": "turn-079",
            "payload": {"turn": 79, "screen_text": "POKéDEX / POKéMON / ITEM / SAVE"},
        },
        {
            "type": "observation",
            "turn_id": "turn-080",
            "payload": {"turn": 80, "screen_text": "POKéDEX / POKéMON / ITEM / SAVE"},
        },
    ]

    assert evaluate_metric(cant_learn, events) == 79
    assert evaluate_metric(mart_buy, events) is None

    scored = score_trial(
        slice_06,
        events,
        max_turns=120,
        success=False,
        turns=80,
        wall_time_s=10.0,
    )
    assert scored["metrics"]["cant_learn_turn"] == 79
    assert scored["censored"]["cant_learn_turn"] is False
    assert scored["censored"]["mart_buy_turn"] is True

