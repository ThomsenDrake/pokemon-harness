from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from env.paths import CONFIGURED_ROM_ID
from harness.client import PokemonEnvClient
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMResponse


def _gb_rom(path, title: bytes) -> None:
    data = bytearray(0x200)
    data[0x134 : 0x134 + len(title)] = title
    path.write_bytes(data)


def _patch_roms_dir(monkeypatch: pytest.MonkeyPatch, tmp_path, local_name: str, local_title: bytes) -> None:
    import env.paths as paths

    roms_dir = tmp_path / "roms"
    roms_dir.mkdir()
    _gb_rom(roms_dir / local_name, local_title)
    monkeypatch.setattr(paths, "ROMS_DIR", roms_dir)


def test_start_run_uses_pokemon_rom_path_when_local_rom_exists(
    client, tmp_path, fake_sym, monkeypatch: pytest.MonkeyPatch
) -> None:
    import env.paths as paths

    _patch_roms_dir(monkeypatch, tmp_path, "pokered.gbc", b"POKEMON RED")
    external = tmp_path / "pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))

    response = client.post(
        "/api/run/start",
        json={"run_id": "configured-rom-run", "sym_path": str(fake_sym)},
    )
    assert response.status_code == 200, response.text
    assert response.json()["rom"]["title"] == "POKEMON BLUE"


def test_list_roms_exposes_configured_entry(client, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_roms_dir(monkeypatch, tmp_path, "pokered.gbc", b"POKEMON RED")
    external = tmp_path / "pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))

    roms = client.get("/api/roms").json()
    configured = next(r for r in roms if r["id"] == CONFIGURED_ROM_ID)
    assert configured["default"] is True
    assert configured["configured"] is True
    assert configured["title"] == "POKEMON BLUE"


def test_meta_records_configured_rom_selection(
    client, tmp_path, fake_sym, monkeypatch: pytest.MonkeyPatch
) -> None:
    import env.paths as paths

    roms_dir = tmp_path / "roms"
    roms_dir.mkdir()
    _gb_rom(roms_dir / "pokered.gbc", b"POKEMON RED")
    external = tmp_path / "pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setattr(paths, "ROMS_DIR", roms_dir)
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))

    start = client.post(
        "/api/run/start",
        json={"run_id": "resume-cfg", "rom_path": "@configured", "sym_path": str(fake_sym)},
    )
    assert start.status_code == 200
    meta_path = tmp_path / "runs" / "resume-cfg" / "meta.json"
    meta = __import__("json").loads(meta_path.read_text(encoding="utf-8"))
    assert meta["rom"]["selection"] == "@configured"
    assert meta["rom"]["path"] == str(external.resolve())
    client.post("/api/run/stop")


def test_resolve_rom_for_resume_prefers_configured_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from env.emulator import file_sha1
    from env.paths import CONFIGURED_ROM_ID, resolve_rom_for_resume
    import env.paths as paths

    roms_dir = tmp_path / "roms"
    roms_dir.mkdir()
    local = roms_dir / "pokeblue.gbc"
    _gb_rom(local, b"POKEMON RED")
    external = tmp_path / "retail-pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setattr(paths, "ROMS_DIR", roms_dir)
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))

    sha = file_sha1(external)
    resolved = resolve_rom_for_resume(
        selection=None,
        path=None,
        sha1=sha,
        filename="pokeblue.gbc",
    )
    assert resolved is not None and resolved.resolve() == external.resolve()


def test_symlink_under_roms_resolves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from env.paths import resolve_rom_path
    import env.paths as paths

    roms_dir = tmp_path / "roms"
    roms_dir.mkdir()
    external = tmp_path / "library" / "pokeblue.gbc"
    external.parent.mkdir()
    _gb_rom(external, b"POKEMON BLUE")
    link = roms_dir / "pokeblue.gbc"
    link.symlink_to(external)
    monkeypatch.setattr(paths, "ROMS_DIR", roms_dir)
    assert resolve_rom_path("pokeblue.gbc") == link


def test_play_with_local_id_does_not_override_configured_default_on_start(
    client, tmp_path, fake_sym, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_roms_dir(monkeypatch, tmp_path, "pokeblue.gbc", b"POKEMON RED")
    external = tmp_path / "retail-pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))

    reg = client.post("/api/harness/register", json={"name": "ROM test"}).json()
    harness_id = reg["id"]
    # UI picked the local ROM under roms/ (distinct from configured external path).
    assert client.post(
        f"/api/harness/{harness_id}/play",
        json={"rom": "pokeblue.gbc"},
    ).status_code == 200

    start = client.post(
        "/api/run/start",
        json={"run_id": "local-pick", "harness_id": harness_id, "sym_path": str(fake_sym)},
    )
    assert start.status_code == 200
    assert start.json()["rom"]["title"] == "POKEMON RED"

    client.post("/api/run/stop")


def _mock_llm_response(*, model: str) -> LLMResponse:
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="press", arguments='{"buttons":["A"]}'),
    )
    message = SimpleNamespace(content="", tool_calls=[tool_call])
    raw = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    return LLMResponse(
        provider="mock",
        model=model,
        content="",
        reasoning=None,
        usage={"prompt_tokens": 1, "completion_tokens": 1},
        latency_ms=1,
        attempts=1,
        raw_response=raw,
        cost_usd=0.0,
    )


def test_headless_play_starts_gym_agent_on_configured_rom(
    client, tmp_path, fake_sym, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mirrors curl play with an empty body + POKEMON_ROM_PATH (no UI ROM picker)."""
    _patch_roms_dir(monkeypatch, tmp_path, "pokered.gbc", b"POKEMON RED")
    external = tmp_path / "pokeblue.gbc"
    _gb_rom(external, b"POKEMON BLUE")
    monkeypatch.setenv("POKEMON_ROM_PATH", str(external))
    monkeypatch.setenv("POKEMON_MAX_TURNS", "2")

    def client_factory(_base_url: str) -> PokemonEnvClient:
        agent_client = PokemonEnvClient.__new__(PokemonEnvClient)
        agent_client.base_url = "http://test"
        # Starlette TestClient speaks the same request/response surface as httpx here.
        agent_client.client = client
        return agent_client

    reg = client.post("/api/harness/register", json={"name": "Headless Gym"}).json()
    harness_id = reg["id"]
    assert client.post(f"/api/harness/{harness_id}/play", json={}).status_code == 200

    llm_calls: list[str] = []

    def fake_chat(_messages, *, model: str, **_kwargs):
        llm_calls.append(model)
        return _mock_llm_response(model=model)

    with patch("harness.examples.gym_agent.LLMClient") as mock_llm_cls, patch(
        "harness.examples.gym_agent.provider_from_env"
    ):
        mock_llm_cls.return_value.chat.side_effect = fake_chat
        agent = GymAgent(base_url="http://test", load_state=None, client_factory=client_factory)
        agent._harness_id = harness_id
        agent._cmd_queue.put("play")

        loop_thread = threading.Thread(target=agent._control_loop, daemon=True)
        loop_thread.start()
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline and len(llm_calls) < 2:
            time.sleep(0.05)
        agent._stop_event.set()
        agent._shutdown_event.set()
        loop_thread.join(timeout=5)

    assert client.get("/api/state").json()["rom"]["title"] == "POKEMON BLUE"
    assert len(llm_calls) >= 2
    client.post("/api/run/stop")
    agent._shutdown_event.set()