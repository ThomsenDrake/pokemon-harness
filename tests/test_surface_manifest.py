from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from harness.examples.gym_agent import SYSTEM_PROMPT, TOOLS, GymAgent
from harness.surface import manifest as manifest_module
from harness.surface.manifest import (
    build_manifest,
    canonical_json,
    comparability_group,
    package_sha256,
    sha256_json,
)
from harness.surface.registry import (
    HARNESS_CONTROLS,
    OBSERVATION_FIELDS,
    RESOLVED_BEHAVIOR,
    SURFACE_PACKAGE,
    TOOL_REGISTRY,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures" / "surface"
MODEL_SURFACE_EVENT_ALLOWLIST = {"model_surface"}


def make_agent() -> GymAgent:
    with patch("harness.examples.gym_agent.LLMClient"), patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        return GymAgent()


@pytest.fixture(scope="module")
def surface_manifest() -> dict[str, Any]:
    return build_manifest(
        scenario_id="scenario-a",
        start_state_sha256="state-a",
        harness_commit="commit-a",
        tool_schemas=TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )


def test_manifest_schema_and_required_blocks(surface_manifest: dict[str, Any]) -> None:
    assert surface_manifest["manifest_version"] == 1
    assert surface_manifest["package_id"] == "O3-A2-P4"
    assert surface_manifest["package"] == {
        "id": "O3-A2-P4",
        "observation_version": 3,
        "action_version": 2,
        "assistance_version": 4,
    }
    assert {
        "rom",
        "rom_knowledge",
        "memory",
        "emulator",
        "sampling",
        "assistance",
        "resolved_behavior",
        "harness_controls",
        "comparability_group",
        "comparability_group_components",
    } <= surface_manifest.keys()
    assert len(surface_manifest["observation_fields"]) == 34
    assert len(surface_manifest["tools"]) == 7
    assert len(surface_manifest["harness_controls"]) == 13
    assert set(surface_manifest["resolved_behavior"]) == set(RESOLVED_BEHAVIOR)
    for field in surface_manifest["observation_fields"]:
        assert {
            "id",
            "name",
            "enabled",
            "cadence",
            "provenance",
            "source",
        } <= field.keys()
        assert field["source"]["file"]
        assert field["source"]["line"] > 0
        assert field["source"]["symbol"]
        assert len(field["source"]["sha256"]) == 64
    for tool in surface_manifest["tools"]:
        assert tool["schema"]["sha256"]
        assert tool["implementation"]["sha256"]
        assert len(tool["schema_sha256"]) == 64
        assert isinstance(tool["knowledge_embedded"], bool)
        assert tool["knowledge_source"]


def test_manifest_is_json_serializable_and_round_trips(
    surface_manifest: dict[str, Any],
) -> None:
    encoded = json.dumps(surface_manifest, allow_nan=False)
    assert json.loads(encoded) == surface_manifest
    assert json.loads(canonical_json(surface_manifest)) == surface_manifest


def test_package_hash_uses_defined_canonical_registry_data(
    surface_manifest: dict[str, Any],
) -> None:
    package_data = {
        "package": {
            key: SURFACE_PACKAGE[key]
            for key in ("id", "observation_version", "action_version", "assistance_version")
        },
        "observation_fields": OBSERVATION_FIELDS,
        "tools": TOOL_REGISTRY,
        "resolved_behavior": RESOLVED_BEHAVIOR,
        "harness_controls": HARNESS_CONTROLS,
    }
    expected = hashlib.sha256(canonical_json(package_data).encode("utf-8")).hexdigest()
    assert surface_manifest["package_sha256"] == expected == package_sha256()
    assert surface_manifest["package_sha256"] == sha256_json(package_data)


def test_package_hash_changes_with_registry_data(monkeypatch: pytest.MonkeyPatch) -> None:
    before = package_sha256()
    monkeypatch.setitem(OBSERVATION_FIELDS[0], "enabled", False)
    assert package_sha256() != before


def test_hash_stability_across_repeated_builds_and_python_processes() -> None:
    first = build_manifest(harness_commit="commit-a")
    second = build_manifest(harness_commit="commit-a")
    assert canonical_json(first) == canonical_json(second)
    code = (
        "from harness.surface.manifest import build_manifest, canonical_json; "
        "print(canonical_json(build_manifest(harness_commit='commit-a')))"
    )
    outputs = []
    for hash_seed in ("1", "98765"):
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        outputs.append(result.stdout.strip())
    assert outputs[0] == outputs[1] == canonical_json(first)


def test_comparability_group_is_deterministic_and_sensitive_to_each_component() -> None:
    base = {
        "scenario_id": "scenario-a",
        "start_state_sha256": "state-a",
        "package_sha256": "package-a",
        "harness_commit": "commit-a",
    }
    group, components = comparability_group(**base)
    assert group == comparability_group(**base)[0]
    assert components == base
    ordered = ["scenario-a", "state-a", "package-a", "commit-a"]
    assert group == hashlib.sha256(canonical_json(ordered).encode("utf-8")).hexdigest()
    for key in base:
        changed = dict(base)
        changed[key] = f"different-{key}"
        assert comparability_group(**changed)[0] != group, key


def test_manifest_comparability_components_are_auditable(
    surface_manifest: dict[str, Any],
) -> None:
    components = surface_manifest["comparability_group_components"]
    assert components == {
        "scenario_id": "scenario-a",
        "start_state_sha256": "state-a",
        "package_sha256": surface_manifest["package_sha256"],
        "harness_commit": "commit-a",
    }
    ordered = [
        components["scenario_id"],
        components["start_state_sha256"],
        components["package_sha256"],
        components["harness_commit"],
    ]
    assert surface_manifest["comparability_group"] == sha256_json(ordered)


def test_unknown_run_context_stays_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(manifest_module, "_harness_commit", lambda: None)
    manifest = build_manifest(memory_path=tmp_path / "missing-memory.json")
    assert manifest["rom"] == {
        "filename": None,
        "sha256": None,
        "sha1": None,
        "title": None,
    }
    assert manifest["memory"]["sha256"] is None
    assert manifest["memory"]["live_sha256"] is None
    assert manifest["emulator"] == {
        "implementation": None,
        "seed": None,
        "start_state_sha256": None,
    }
    assert set(manifest["sampling"].values()) == {None}
    assert manifest["assistance"]["system_prompt_sha256"] is None
    assert manifest["comparability_group_components"]["scenario_id"] is None
    assert manifest["comparability_group_components"]["start_state_sha256"] is None
    assert manifest["comparability_group_components"]["harness_commit"] is None


def test_real_file_context_is_hashed_not_invented(tmp_path: Path) -> None:
    rom = tmp_path / "game.gb"
    state = tmp_path / "start.state"
    memory = tmp_path / "memory.json"
    rom.write_bytes(b"rom bytes")
    state.write_bytes(b"state bytes")
    memory.write_bytes(b"memory bytes")
    Path(str(memory) + ".live").write_bytes(b"live memory bytes")
    manifest = build_manifest(
        start_state_path=state,
        harness_commit="commit-a",
        rom_path=rom,
        memory_path=memory,
        emulator={"implementation": "FakeEmulator", "seed": 17},
        sampling={"model": "configured-model", "seed": None},
    )
    assert manifest["rom"]["sha256"] == hashlib.sha256(b"rom bytes").hexdigest()
    assert manifest["emulator"]["start_state_sha256"] == hashlib.sha256(
        b"state bytes"
    ).hexdigest()
    assert manifest["memory"]["sha256"] == hashlib.sha256(b"memory bytes").hexdigest()
    assert manifest["memory"]["live_sha256"] == hashlib.sha256(
        b"live memory bytes"
    ).hexdigest()
    assert manifest["emulator"]["implementation"] == "FakeEmulator"
    assert manifest["emulator"]["seed"] == 17
    assert manifest["sampling"]["model"] == "configured-model"
    assert manifest["sampling"]["seed"] is None


def test_golden_observation_text_matches_pre_pr1b_base() -> None:
    agent = make_agent()
    status = {
        "map_id": 0,
        "map_name": "Pallet Town",
        "party": [],
        "badges": [],
        "money": 0,
        "bag": [{"name": "Potion", "quantity": 2}],
        "story": {"got_starter": True, "got_pokedex": False, "gyms_beaten": []},
        "screen_text": "Hello world",
        "control": "OVERWORLD",
    }
    state = {
        "pokemon": {"x": 5, "y": 6, "facing": 0, "joy_ignore": 0, "status_flags5": 0}
    }
    with patch.object(agent, "state", return_value=state):
        actual = agent._observation_text(status)
    expected = (FIXTURES / "observation-before-pr1b.txt").read_text(encoding="utf-8")
    assert actual == expected


def test_golden_tool_schemas_match_pre_pr1b_base() -> None:
    expected = json.loads((FIXTURES / "tools-before-pr1b.json").read_text(encoding="utf-8"))
    assert TOOLS == expected
    assert canonical_json(TOOLS) == canonical_json(expected)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _without_allowed_metadata(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [event for event in events if event.get("type") not in MODEL_SURFACE_EVENT_ALLOWLIST]


def test_rom_free_fixture_equivalence_allows_only_model_surface_events() -> None:
    before = _read_jsonl(REPO_ROOT / "tests" / "fixtures" / "bench" / "vermilion-success.jsonl")
    after = copy.deepcopy(before)
    after.insert(0, {"type": "model_surface", "payload": {"manifest_version": 1}})
    after.insert(3, {"type": "model_surface", "payload": {"duplicate": True}})
    assert _without_allowed_metadata(after) == before
    after.append({"type": "observation", "payload": {"text": "unexpected"}})
    assert _without_allowed_metadata(after) != before


def test_sink_shaped_outputs_are_json_safe(surface_manifest: dict[str, Any]) -> None:
    live_event = {"type": "model_surface", "payload": surface_manifest}
    trial = {"scenario": "scenario-a", "model_surface": surface_manifest}
    metrics = {"turns": 2, "model_surface": surface_manifest}
    for value in (live_event, trial, metrics):
        assert json.loads(json.dumps(value, allow_nan=False)) == value


def test_live_emission_is_once_at_run_start_not_per_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POKEMON_AGENT_MODEL", "configured-model")
    monkeypatch.setenv("POKEMON_LLM_PROVIDER", "openrouter")
    agent = make_agent()
    agent._surface_manifest_context = {
        "harness_commit": "commit-a",
        "memory_path": tmp_path / "memory.json",
    }
    events: list[tuple[str, dict[str, Any]]] = []

    def record(event_type: str, payload: dict[str, Any], **_kwargs: Any) -> None:
        events.append((event_type, payload))

    def fake_loop() -> None:
        assert [name for name, _ in events] == ["model_surface"]
        for _ in range(3):
            agent._emit_model_surface()

    with patch.object(
        agent,
        "state",
        return_value={"rom": {"filename": "game.gb", "path": str(tmp_path / "game.gb")}},
    ), patch.object(agent, "emit", side_effect=record), patch.object(
        agent, "_prepare_durable_memory"
    ), patch.object(agent, "_persist_durable_memory"), patch.object(
        agent, "_run_loop", side_effect=fake_loop
    ):
        agent.run()

    assert [name for name, _ in events] == ["model_surface"]
    manifest = events[0][1]
    assert manifest is agent._model_surface_manifest
    assert manifest["manifest_version"] == 1
    assert manifest["sampling"]["model"] == "configured-model"
    assert manifest["sampling"]["reasoning_effort"] == "low"
    assert manifest["comparability_group_components"]["harness_commit"] == "commit-a"
