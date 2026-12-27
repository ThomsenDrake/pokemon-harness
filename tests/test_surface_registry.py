"""Coverage and source-ref tests for the declarative surface registry (PR 1a).

These tests validate structure, coverage, and that every source ref resolves
to a real file with a plausible line/symbol anchor. They intentionally do not
re-assert each entry's classification — the registry is the declaration; these
tests check it is complete, well-formed, and anchored to real code.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from harness.surface.registry import (
    CADENCE_ENUM,
    HARNESS_CONTROLS,
    OBSERVATION_FIELDS,
    PROVENANCE_ENUM,
    RESOLVED_BEHAVIOR,
    SURFACE_PACKAGE,
    TOOL_REGISTRY,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# A cited line must sit within this many lines of an occurrence of its symbol
# anchor. Generous enough to survive ordinary line drift, tight enough to catch
# refs left stale by a refactor.
SYMBOL_WINDOW = 120

EXPECTED_FIELD_IDS = {f"O{i}" for i in range(1, 30)} | {f"S{i}" for i in range(1, 6)}

# Exact ID-to-name mapping from the accepted model-surface inventory
# (research-model-surface §2). O18 groups failed-goto and pending-goto;
# O29 is the per-turn tool-call suffix split out of S5.
EXPECTED_FIELD_NAMES = {
    "O1": "location",
    "O2": "control",
    "O3": "facing_in_front",
    "O4": "on_screen_text",
    "O5": "last_input",
    "O6": "recent_interactions",
    "O7": "party",
    "O8": "money_badges",
    "O9": "story_progress",
    "O10": "bag_key_items",
    "O11": "save_hints",
    "O12": "cutscene_notice",
    "O13": "battle_state",
    "O14": "menu_yes_no",
    "O15": "exits",
    "O16": "connections",
    "O17": "visible_objects",
    "O18": "navigation_memory",
    "O19": "visited_maps",
    "O20": "explored_coverage",
    "O21": "known_walls",
    "O22": "loop_detected",
    "O23": "circuit_breaker",
    "O24": "route_loop",
    "O25": "recent_events",
    "O26": "notes",
    "O27": "human_steer",
    "O28": "goal_objective",
    "O29": "tool_call_suffix",
    "S1": "screenshot",
    "S2": "system_prompt",
    "S3": "history",
    "S4": "tool_result_payloads",
    "S5": "injected_nudges",
}

EXPECTED_TOOLS = {"move", "goto", "press", "battle_move", "take_starter", "run_away", "note"}
KNOWLEDGE_EMBEDDED_TOOLS = {"goto", "battle_move", "take_starter"}


def _iter_refs():
    for field in OBSERVATION_FIELDS:
        yield field["id"], field["source"]
    for tool in TOOL_REGISTRY:
        yield tool["id"] + ":schema", tool["schema"]
        yield tool["id"] + ":impl", tool["implementation"]
    for control in HARNESS_CONTROLS:
        yield control["id"], control["source"]
    for key, meta in RESOLVED_BEHAVIOR.items():
        yield f"behavior:{key}", meta["source"]


def _file_lines(rel_path: str) -> list[str]:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"source ref file does not exist: {rel_path}"
    return path.read_text(encoding="utf-8").splitlines()


# ── Coverage ──


def test_observation_field_coverage_is_complete():
    ids = [field["id"] for field in OBSERVATION_FIELDS]
    assert set(ids) == EXPECTED_FIELD_IDS
    assert len(ids) == len(EXPECTED_FIELD_IDS), "duplicate observation-field ids"


def test_exact_id_to_name_mapping_matches_the_accepted_inventory():
    actual = {field["id"]: field["name"] for field in OBSERVATION_FIELDS}
    assert actual == EXPECTED_FIELD_NAMES


def test_tool_coverage_is_exactly_the_seven_tools():
    names = [tool["name"] for tool in TOOL_REGISTRY]
    assert set(names) == EXPECTED_TOOLS
    assert len(names) == len(EXPECTED_TOOLS), "duplicate tool entries"


def test_stable_ids_are_unique_across_all_registries():
    ids = [field["id"] for field in OBSERVATION_FIELDS]
    ids += [tool["id"] for tool in TOOL_REGISTRY]
    ids += [control["id"] for control in HARNESS_CONTROLS]
    assert len(ids) == len(set(ids)), "stable ids must be unique across registries"


# ── Required fields and enums ──


@pytest.mark.parametrize("field", OBSERVATION_FIELDS, ids=[f["id"] for f in OBSERVATION_FIELDS])
def test_observation_field_required_fields(field):
    assert field["name"], "entry needs a stable name"
    assert field["cadence"] in CADENCE_ENUM
    assert field["enabled"] is True, "registry mirrors current behavior: enabled=true"
    assert field["provenance"] in PROVENANCE_ENUM
    assert isinstance(field["notes"], str)


def test_provenance_enum_is_exactly_the_seven_plan_tags():
    assert set(PROVENANCE_ENUM) == {
        "screen-visible",
        "ram-only",
        "rom-derived",
        "harness-inferred",
        "harness-authored",
        "human-provided",
        "previous-run-memory",
    }
    assert len(PROVENANCE_ENUM) == 7


def test_conservative_classification_rules():
    by_name = {field["name"]: field for field in OBSERVATION_FIELDS}
    # Durable learned state is previous-run memory; the note scratchpad is
    # model-authored but persists via checkpoints and the durable file, so it
    # is previous-run-memory too (documented in its notes).
    assert by_name["known_walls"]["provenance"] == "previous-run-memory"
    assert by_name["visited_maps"]["provenance"] == "previous-run-memory"
    assert by_name["navigation_memory"]["provenance"] == "previous-run-memory"
    assert by_name["notes"]["provenance"] == "previous-run-memory"
    assert by_name["human_steer"]["provenance"] == "human-provided"
    # Prescriptive text is harness-authored, not raw game data.
    assert by_name["goal_objective"]["provenance"] == "harness-authored"
    assert by_name["save_hints"]["provenance"] == "harness-authored"
    assert by_name["tool_call_suffix"]["provenance"] == "harness-authored"
    # On-screen text is a RAM tile decode; only the S1 screenshot is
    # screen-visible.
    assert by_name["on_screen_text"]["provenance"] == "ram-only"
    assert by_name["screenshot"]["provenance"] == "screen-visible"
    # Harness-computed lines are harness-inferred, with prescriptive advice
    # and/or durable persistence documented in notes.
    assert by_name["explored_coverage"]["provenance"] == "harness-inferred"
    for name in ("loop_detected", "circuit_breaker", "route_loop", "recent_events"):
        assert by_name[name]["provenance"] == "harness-inferred", name


# ── Tools ──


@pytest.mark.parametrize("tool", TOOL_REGISTRY, ids=[t["name"] for t in TOOL_REGISTRY])
def test_tool_required_fields(tool):
    assert tool["id"] == f"tool:{tool['name']}"
    assert isinstance(tool["knowledge_embedded"], bool)
    assert isinstance(tool["knowledge_source"], str) and tool["knowledge_source"]


def test_knowledge_flags_match_the_plan():
    by_name = {tool["name"]: tool for tool in TOOL_REGISTRY}
    for name in EXPECTED_TOOLS:
        tool = by_name[name]
        if name in KNOWLEDGE_EMBEDDED_TOOLS:
            assert tool["knowledge_embedded"] is True, name
            assert tool["knowledge_source"] != "none", name
        else:
            assert tool["knowledge_embedded"] is False, name
            assert tool["knowledge_source"] == "none", name


def test_resolved_behavior_metadata():
    assert RESOLVED_BEHAVIOR["max_tool_rounds"]["value"] == 6
    assert RESOLVED_BEHAVIOR["one_tool_round_contract"]["value"] is True
    assert RESOLVED_BEHAVIOR["text_call_recovery"]["value"] is True


def test_max_tool_rounds_matches_the_agent_source():
    # Validates the registry against reality instead of duplicating it.
    source = (REPO_ROOT / "harness/examples/gym_agent.py").read_text(encoding="utf-8")
    match = re.search(r"^MAX_TOOL_CALLS_PER_TURN = (\d+)$", source, re.MULTILINE)
    assert match is not None
    assert RESOLVED_BEHAVIOR["max_tool_rounds"]["value"] == int(match.group(1))


# ── Harness controls ──


def test_harness_controls_are_all_not_model_facing():
    assert HARNESS_CONTROLS, "expected harness-only controls to be registered"
    for control in HARNESS_CONTROLS:
        assert control["model_facing"] is False, control["name"]
        assert control["klass"], control["name"]


def test_harness_control_coverage():
    names = {control["name"] for control in HARNESS_CONTROLS}
    expected = {
        "save_load",
        "speed",
        "rng_seed",
        "autopilot_cutscene",
        "autopilot_continue",
        "autopilot_ingame_save",
        "autopilot_checkpoint_jumps",
        "autopilot_scripted_scene_completion",
        "autopilot_rollback",
        "history_wipe",
        "model_switching",
        "durable_memory_restore",
        "steer_injection",
    }
    assert names == expected


def test_operational_and_progress_autopilots_are_separate_classes():
    classes = {control["name"]: control["klass"] for control in HARNESS_CONTROLS}
    operational = {n for n, k in classes.items() if k == "autopilot-operational"}
    progress = {n for n, k in classes.items() if k == "autopilot-progress"}
    assert operational == {"autopilot_cutscene", "autopilot_continue", "autopilot_ingame_save"}
    assert progress == {
        "autopilot_checkpoint_jumps",
        "autopilot_scripted_scene_completion",
        "autopilot_rollback",
    }
    assert operational.isdisjoint(progress)


def test_package_id_metadata():
    assert SURFACE_PACKAGE["id"] == "O3-A2-P4"


# ── Source refs resolve to real files and plausible lines/symbols ──


@pytest.mark.parametrize(
    "entry_id,ref",
    list(_iter_refs()),
    ids=[entry_id for entry_id, _ in _iter_refs()],
)
def test_source_ref_resolves(entry_id, ref):
    lines = _file_lines(ref["file"])
    line = ref["line"]
    assert 1 <= line <= len(lines), f"{entry_id}: line {line} outside 1..{len(lines)} in {ref['file']}"
    symbol = ref["symbol"]
    assert symbol, f"{entry_id}: source ref needs a symbol anchor"
    occurrences = [i + 1 for i, text in enumerate(lines) if symbol in text]
    assert occurrences, f"{entry_id}: symbol {symbol!r} not found in {ref['file']}"
    distance = min(abs(occ - line) for occ in occurrences)
    assert distance <= SYMBOL_WINDOW, (
        f"{entry_id}: cited line {line} is {distance} lines from the nearest "
        f"occurrence of {symbol!r} in {ref['file']} (window {SYMBOL_WINDOW})"
    )


# ── Import side-effect smoke test ──


def test_import_has_no_emulator_network_or_model_side_effects():
    # Importing the registry must not pull in the emulator, the env backend,
    # or the agent beyond what `import harness` already imports.
    code = (
        "import sys\n"
        "import harness\n"
        "baseline = set(sys.modules)\n"
        "import harness.surface.registry\n"
        "delta = set(sys.modules) - baseline\n"
        "forbidden = {'pyboy', 'env.emulator', 'env.app', 'env.runtime',"
        " 'harness.examples.gym_agent', 'fastapi'}\n"
        "leaked = sorted(m for m in delta if m in forbidden)\n"
        "extra = sorted(m for m in delta if not m.startswith('harness.surface'))\n"
        "print('LEAKED:' + ','.join(leaked))\n"
        "print('EXTRA:' + ','.join(extra))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    lines = dict(
        line.split(":", 1) for line in result.stdout.strip().splitlines() if ":" in line
    )
    assert lines.get("LEAKED") == "", f"forbidden modules imported: {lines.get('LEAKED')}"
    assert lines.get("EXTRA") == "", f"unexpected modules imported: {lines.get('EXTRA')}"
