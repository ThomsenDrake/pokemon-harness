"""Deterministic, JSON-safe manifest for the declared O3-A2-P4 model surface.

Canonical JSON is UTF-8 with sorted keys, no whitespace, Unicode preserved, and
NaN/Infinity rejected. Package hashes cover the canonical registry and package
identity. Source hashes cover the referenced file bytes. Comparability groups
hash a canonical four-element JSON array in the order scenario_id,
start_state_sha256, package_sha256, harness_commit.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any

from harness.surface.registry import (
    HARNESS_CONTROLS,
    OBSERVATION_FIELDS,
    RESOLVED_BEHAVIOR,
    SURFACE_PACKAGE,
    TOOL_REGISTRY,
    SourceRef,
)

MANIFEST_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_KEYS = ("id", "observation_version", "action_version", "assistance_version")
ROM_KNOWLEDGE_FILES = (
    "env/pokered_names.py",
    "env/collision_gen1.py",
    "env/nav_graph.py",
    "env/bg_events_gen1.py",
    "env/geography_gen1.py",
)


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


@lru_cache(maxsize=None)
def _repo_file_sha256(relative_path: str) -> str | None:
    return file_sha256(REPO_ROOT / relative_path)


def _source_ref(ref: SourceRef) -> dict[str, Any]:
    return {
        "file": ref["file"],
        "line": ref["line"],
        "symbol": ref["symbol"],
        "sha256": _repo_file_sha256(ref["file"]),
    }


def _file_ref(relative_path: str) -> dict[str, Any]:
    return {"file": relative_path, "sha256": _repo_file_sha256(relative_path)}


def _package_data() -> dict[str, Any]:
    return {
        "package": {key: SURFACE_PACKAGE[key] for key in PACKAGE_KEYS},
        "observation_fields": OBSERVATION_FIELDS,
        "tools": TOOL_REGISTRY,
        "resolved_behavior": RESOLVED_BEHAVIOR,
        "harness_controls": HARNESS_CONTROLS,
    }


def package_sha256() -> str:
    return sha256_json(_package_data())


def comparability_group(
    *,
    scenario_id: str | None,
    start_state_sha256: str | None,
    package_sha256: str,
    harness_commit: str | None,
) -> tuple[str, dict[str, str | None]]:
    components: dict[str, str | None] = {
        "scenario_id": scenario_id,
        "start_state_sha256": start_state_sha256,
        "package_sha256": package_sha256,
        "harness_commit": harness_commit,
    }
    ordered = [
        scenario_id,
        start_state_sha256,
        package_sha256,
        harness_commit,
    ]
    return sha256_json(ordered), components


def _harness_commit() -> str | None:
    configured = os.environ.get("POKEMON_HARNESS_COMMIT", "").strip()
    if configured:
        return configured
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value or None


def _tool_schema_hashes(tool_schemas: Any) -> tuple[dict[str, str], str | None]:
    if not isinstance(tool_schemas, list):
        return {}, None
    hashes: dict[str, str] = {}
    for schema in tool_schemas:
        if not isinstance(schema, dict):
            continue
        function = schema.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str):
            hashes[name] = sha256_json(schema)
    return hashes, sha256_json(tool_schemas)


def _rom_context(rom_path: Path | None, rom_metadata: Any) -> dict[str, Any]:
    metadata = rom_metadata if isinstance(rom_metadata, dict) else {}
    if rom_path is None:
        raw_path = metadata.get("path")
        if isinstance(raw_path, str) and raw_path:
            rom_path = Path(raw_path)
    filename = metadata.get("filename")
    if not isinstance(filename, str) or not filename:
        filename = rom_path.name if rom_path is not None else None
    title = metadata.get("title")
    return {
        "filename": filename,
        "sha256": file_sha256(rom_path),
        "sha1": metadata.get("sha1") if isinstance(metadata.get("sha1"), str) else None,
        "title": title if isinstance(title, str) else None,
    }


def build_manifest(
    *,
    scenario_id: str | None = None,
    start_state_path: Path | None = None,
    start_state_sha256: str | None = None,
    harness_commit: str | None = None,
    rom_path: Path | None = None,
    rom_metadata: dict[str, Any] | None = None,
    memory_path: Path | None = None,
    emulator: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
    assistance: dict[str, Any] | None = None,
    tool_schemas: Any = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    package_hash = package_sha256()
    state_hash = start_state_sha256
    if state_hash is None:
        state_hash = file_sha256(start_state_path)
    commit = harness_commit if harness_commit is not None else _harness_commit()
    group, components = comparability_group(
        scenario_id=scenario_id,
        start_state_sha256=state_hash,
        package_sha256=package_hash,
        harness_commit=commit,
    )
    rom = _rom_context(rom_path, rom_metadata)
    schema_hashes, schemas_hash = _tool_schema_hashes(tool_schemas)
    live_memory_path = Path(str(memory_path) + ".live") if memory_path is not None else None
    emulator_context = emulator or {}
    sampling_context: dict[str, Any] = {
        "model": None,
        "provider": None,
        "temperature": None,
        "top_p": None,
        "seed": None,
        "max_completion_tokens": None,
        "reasoning_effort": None,
    }
    if sampling:
        sampling_context.update(sampling)
    assistance_context: dict[str, Any] = {
        "version": SURFACE_PACKAGE["assistance_version"],
        "system_prompt_sha256": (
            hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
            if system_prompt is not None
            else None
        ),
        "objectives": _file_ref("harness/objectives.py"),
        "milestones": _file_ref("harness/meta.py"),
        "human_steering_field": "O27",
    }
    if assistance:
        assistance_context.update(assistance)
    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "package_id": SURFACE_PACKAGE["id"],
        "package": {key: SURFACE_PACKAGE[key] for key in PACKAGE_KEYS},
        "package_sha256": package_hash,
        "canonicalization": {
            "json": "UTF-8; sort_keys=true; separators=(',',':'); ensure_ascii=false; allow_nan=false",
            "package_sha256": "sha256(canonical_json(package, observation_fields, tools, resolved_behavior, harness_controls))",
            "source_sha256": "sha256(referenced file bytes)",
            "comparability_group": "sha256(canonical_json([scenario_id, start_state_sha256, package_sha256, harness_commit]))",
        },
        "observation_fields": [
            {
                "id": field["id"],
                "name": field["name"],
                "enabled": field["enabled"],
                "cadence": field["cadence"],
                "provenance": field["provenance"],
                "source": _source_ref(field["source"]),
                "notes": field["notes"],
            }
            for field in OBSERVATION_FIELDS
        ],
        "tools": [
            {
                "id": tool["id"],
                "name": tool["name"],
                "schema": _source_ref(tool["schema"]),
                "schema_sha256": schema_hashes.get(tool["name"]),
                "implementation": _source_ref(tool["implementation"]),
                "knowledge_embedded": tool["knowledge_embedded"],
                "knowledge_source": tool["knowledge_source"],
                "notes": tool["notes"],
            }
            for tool in TOOL_REGISTRY
        ],
        "tool_schemas_sha256": schemas_hash,
        "resolved_behavior": {
            key: {
                "value": metadata["value"],
                "source": _source_ref(metadata["source"]),
            }
            for key, metadata in RESOLVED_BEHAVIOR.items()
        },
        "harness_controls": [
            {
                "id": control["id"],
                "name": control["name"],
                "class": control["klass"],
                "model_facing": control["model_facing"],
                "source": _source_ref(control["source"]),
                "notes": control["notes"],
            }
            for control in HARNESS_CONTROLS
        ],
        "rom": rom,
        "rom_knowledge": {
            "rom_sha256": rom["sha256"],
            "sources": [_file_ref(path) for path in ROM_KNOWLEDGE_FILES],
        },
        "memory": {
            "filename": memory_path.name if memory_path is not None else None,
            "sha256": file_sha256(memory_path),
            "live_filename": live_memory_path.name if live_memory_path is not None else None,
            "live_sha256": file_sha256(live_memory_path),
            "durable": True,
            "implementation": _file_ref("harness/durable_memory.py"),
        },
        "emulator": {
            "implementation": emulator_context.get("implementation"),
            "seed": emulator_context.get("seed"),
            "start_state_sha256": state_hash,
        },
        "sampling": sampling_context,
        "assistance": assistance_context,
        "comparability_group": group,
        "comparability_group_components": components,
    }
    return json.loads(canonical_json(manifest))
