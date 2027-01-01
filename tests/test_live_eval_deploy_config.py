from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from env.app import create_app
from env.trace import TraceStore
from harness.actions.registry import (
    EVAL_SYSTEM_PROMPT,
    EVAL_SYSTEM_PROMPT_BASE,
    EVAL_TOOLS,
)
from harness.agent import PokemonAgent
from harness.config import HarnessConfig, build_run_manifest
from harness.eval.isolate import build_eval_config, build_trial_config
from harness.examples.gym_agent import GymAgent
from harness.llm import LLMClient

ROOT = Path(__file__).resolve().parents[1]
HARNESS_START = ROOT / "deploy" / "chonk-harness-start.sh"


class _DummyProvider:
    name = "dummy"
    default_model = "dummy-model"

    def complete(self, *, model: str, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        raise AssertionError("LLM should not be called in this test")


def test_eval_and_stream_preset_defaults_unchanged() -> None:
    eval_cfg = HarnessConfig.eval_preset()
    assert eval_cfg.preset == "eval"
    assert eval_cfg.battery_save_autoplay is False
    assert eval_cfg.durable_memory is False

    stream_cfg = HarnessConfig.stream_preset()
    assert stream_cfg.preset == "stream"
    assert stream_cfg.battery_save_autoplay is True
    assert stream_cfg.durable_memory is True


@pytest.mark.parametrize("raw_true", ["1", "true", "TRUE", "Yes", "on", " ON "])
def test_from_env_eval_preset_opt_in_live_stream_flags(raw_true: str) -> None:
    cfg = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "eval",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": raw_true,
            "POKEMON_DURABLE_MEMORY": raw_true,
        }
    )
    assert cfg.preset == "eval"
    assert cfg.battery_save_autoplay is True
    assert cfg.durable_memory is True
    assert cfg.guidance_mode == "none"
    assert cfg.rom_oracle_nav is False
    assert cfg.strategy_prompt is False
    assert cfg.auto_rollback is False
    assert cfg.escalation_model is None
    assert cfg.legacy_skips is False
    assert cfg.allow_human_steer is False
    assert cfg.semantic_actions is True
    assert cfg.puzzle_state is True
    assert cfg.free_memory_turn is True
    assert cfg.factual_journal is True
    assert cfg.destructive_breaker_wipe is False

    agent = GymAgent(config=cfg, llm=LLMClient(_DummyProvider(), config=cfg))
    assert agent._eval_raw_mode() is True


@pytest.mark.parametrize("raw_false", ["0", "false", "FALSE", "No", "off", " off "])
def test_from_env_stream_preset_opt_out_and_fallback(raw_false: str) -> None:
    stream_off = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "stream",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": raw_false,
            "POKEMON_DURABLE_MEMORY": raw_false,
        }
    )
    assert stream_off.preset == "stream"
    assert stream_off.battery_save_autoplay is False
    assert stream_off.durable_memory is False

    stream_default = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "stream",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": "",
            "POKEMON_DURABLE_MEMORY": "not-a-bool",
        }
    )
    assert stream_default.battery_save_autoplay is True
    assert stream_default.durable_memory is True

    eval_default = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "eval",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": "",
            "POKEMON_DURABLE_MEMORY": "not-a-bool",
        }
    )
    assert eval_default.battery_save_autoplay is False
    assert eval_default.durable_memory is False

    explicit = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "eval",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": "1",
            "POKEMON_DURABLE_MEMORY": "1",
        },
        battery_save_autoplay=False,
        durable_memory=False,
    )
    assert explicit.battery_save_autoplay is False
    assert explicit.durable_memory is False


def test_offline_eval_isolation_strips_live_save_and_memory_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POKEMON_HARNESS_PRESET", "eval")
    monkeypatch.setenv("POKEMON_BATTERY_SAVE_AUTOPLAY", "1")
    monkeypatch.setenv("POKEMON_DURABLE_MEMORY", "1")
    before = dict(os.environ)

    trial_eval = build_trial_config(
        memory_path=tmp_path / "trial" / "memory.json",
        preset="eval",
        model="openai/gpt-5-nano",
        max_turns=10,
    )
    assert trial_eval.preset == "eval"
    assert trial_eval.battery_save_autoplay is False
    assert trial_eval.durable_memory is False

    eval_cfg = build_eval_config(
        memory_path=tmp_path / "eval" / "memory.json",
        model="openai/gpt-5-nano",
        turns=10,
        preset="eval",
    )
    assert eval_cfg.preset == "eval"
    assert eval_cfg.battery_save_autoplay is False
    assert eval_cfg.durable_memory is False

    monkeypatch.setenv("POKEMON_BATTERY_SAVE_AUTOPLAY", "0")
    monkeypatch.setenv("POKEMON_DURABLE_MEMORY", "0")
    trial_stream = build_trial_config(
        memory_path=tmp_path / "stream" / "memory.json",
        preset="stream",
        model="openai/gpt-5-nano",
        max_turns=10,
    )
    assert trial_stream.preset == "stream"
    assert trial_stream.battery_save_autoplay is True
    assert trial_stream.durable_memory is True

    monkeypatch.setenv("POKEMON_BATTERY_SAVE_AUTOPLAY", "1")
    monkeypatch.setenv("POKEMON_DURABLE_MEMORY", "1")
    assert dict(os.environ) == before


def test_eval_preset_comparability_hash_identical_to_3ed82cc1() -> None:
    cfg = HarnessConfig.eval_preset()
    manifest = build_run_manifest(
        cfg,
        resolved_model=cfg.resolved_model(),
        rom_sha256="rom-hash",
        start_state_sha256="state-hash",
        git_sha="3ed82cc1",
        git_dirty=False,
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        hashlib.sha256(EVAL_SYSTEM_PROMPT_BASE.encode("utf-8")).hexdigest()
        == "5ba754d892b8c7b735cb0c50dd9d26c92b3d24ac4170778b493f10300491fd50"
    )
    assert len(EVAL_TOOLS) == 15
    assert (
        manifest["system_prompt_sha256"]
        == "7fb096a283a23cbf77e9c976772d4ec5ad697046474e8d123519d8e1c5671e43"
    )
    assert (
        manifest["tool_schemas_sha256"]
        == "cd5e74265a62d2056c73af99469b5646c14677f849ea6982b375b661116b2b0a"
    )
    assert (
        manifest["comparability_hash"]
        == "ab2e9d6186052397aa39cc8753186e284fc034bfbf0c470843cf9d4290e4d888"
    )


def test_chonk_harness_start_bash_syntax() -> None:
    result = subprocess.run(
        ["bash", "-n", str(HARNESS_START)],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _run_chonk_harness_start_mocked(
    tmp_path: Path,
    hold_env: str | None,
) -> tuple[subprocess.CompletedProcess[str], list[dict[str, Any]]]:
    home = tmp_path / "chonk"
    venv_bin = home / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    roms = home / "roms"
    roms.mkdir()
    (roms / "pokeblue.gb").write_bytes(b"rom")
    (roms / "pokeblue.sym").write_text("00:0000 Example\n", encoding="utf-8")
    creds = tmp_path / "creds"
    creds.mkdir()
    cred = creds / "chonk.mistral_api_key"
    cred.write_text("dummy", encoding="utf-8")
    cred.chmod(0o600)
    runtime = tmp_path / "run"
    runtime.mkdir()
    log_path = tmp_path / "requests.jsonl"
    state_path = tmp_path / "mock_state.json"
    state_path.write_text(json.dumps({"list_calls": 0, "active_run": None}), encoding="utf-8")

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()

    fake_python = venv_bin / "python"
    fake_python.write_text(
        f"""#!{sys.executable}
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
state_path = Path(os.environ["MOCK_STATE_PATH"])

if args[:2] == ["-m", "uvicorn"]:
    time.sleep(0.8)
    raise SystemExit(0)

if args and args[0].endswith("deploy/chonk_gym_agent.py"):
    time.sleep(0.8)
    raise SystemExit(0)

if args == ["-"]:
    code = sys.stdin.read()
    if "/api/harness/list" in code:
        st = json.loads(state_path.read_text(encoding="utf-8"))
        st["list_calls"] += 1
        state_path.write_text(json.dumps(st), encoding="utf-8")
        if st["list_calls"] == 1:
            print("2027-01-01T00:00:00Z")
        else:
            print("gym-1234")
        raise SystemExit(0)

if len(args) >= 2 and args[0] == "-c":
    code = args[1]
    if "/api/health" in code:
        st = json.loads(state_path.read_text(encoding="utf-8"))
        raise SystemExit(0 if st.get("active_run") else 1)
    sys.argv = ["-c"] + args[2:]
    exec(code, {{"__name__": "__main__"}})
    raise SystemExit(0)

raise SystemExit(0)
""",
        encoding="utf-8",
    )
    fake_python.chmod(stat.S_IRWXU)

    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        f"""#!{sys.executable}
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
method = "GET"
body = None
url = None
i = 0
while i < len(args):
    a = args[i]
    if a == "-X" and i + 1 < len(args):
        method = args[i + 1]
        i += 2
    elif a == "-d" and i + 1 < len(args):
        body = args[i + 1]
        i += 2
    elif a == "-H" and i + 1 < len(args):
        i += 2
    elif a.startswith("http://") or a.startswith("https://"):
        url = a
        i += 1
    else:
        i += 1

log_path = Path(os.environ["MOCK_LOG_PATH"])
state_path = Path(os.environ["MOCK_STATE_PATH"])
with log_path.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"method": method, "url": url, "body": body}}) + "\\n")

if method == "POST" and url and (url.endswith("/api/run/start") or url.endswith("/play")):
    st = json.loads(state_path.read_text(encoding="utf-8"))
    st["active_run"] = "run-mock-001"
    state_path.write_text(json.dumps(st), encoding="utf-8")
raise SystemExit(0)
""",
        encoding="utf-8",
    )
    fake_curl.chmod(stat.S_IRWXU)

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env.get('PATH', '')}",
            "CHONK_HOME": str(home),
            "CHONK_APP_DIR": str(ROOT),
            "CHONK_VENV_DIR": str(home / "venv"),
            "CREDENTIALS_DIRECTORY": str(creds),
            "RUNTIME_DIRECTORY": str(runtime),
            "POKEMON_ROM_PATH": str(roms / "pokeblue.gb"),
            "POKEMON_SYM_PATH": str(roms / "pokeblue.sym"),
            "POKEMON_FRAME_SINK": str(runtime / "pokemon.rgb.fifo"),
            "POKEMON_AUDIO_SINK": str(runtime / "pokemon.pcm.fifo"),
            "MOCK_LOG_PATH": str(log_path),
            "MOCK_STATE_PATH": str(state_path),
        }
    )
    env.pop("POKEMON_HOLD_AT_TITLE", None)
    if hold_env is not None:
        env["POKEMON_HOLD_AT_TITLE"] = hold_env

    proc = subprocess.run(
        ["bash", str(HARNESS_START)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    requests = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return proc, requests


@pytest.mark.parametrize("hold_val", ["1", "true", "YES", "On"])
def test_chonk_harness_start_hold_at_title_truthy(tmp_path: Path, hold_val: str) -> None:
    proc, requests = _run_chonk_harness_start_mocked(tmp_path, hold_val)
    posts = [r for r in requests if r["method"] == "POST"]
    assert [(r["url"], json.loads(r["body"])) for r in posts] == [
        ("http://127.0.0.1:8000/api/run/start", {"harness_id": "gym-1234"}),
        ("http://127.0.0.1:8000/api/speed", {"mode": "1x"}),
    ]
    assert "holding at Title Screen" in proc.stdout
    assert "0 LLM calls" in proc.stdout
    assert "POST http://127.0.0.1:8000/api/harness/gym-1234/play" in proc.stdout


@pytest.mark.parametrize("hold_val", [None, "", "0", "false", "no", "off"])
def test_chonk_harness_start_hold_at_title_falsy_preserves_play(
    tmp_path: Path,
    hold_val: str | None,
) -> None:
    proc, requests = _run_chonk_harness_start_mocked(tmp_path, hold_val)
    posts = [r for r in requests if r["method"] == "POST"]
    assert [(r["url"], json.loads(r["body"])) for r in posts] == [
        ("http://127.0.0.1:8000/api/harness/gym-1234/play", {}),
    ]
    assert "chonk-harness ready (gym agent playing)" in proc.stdout


class _FakeTitleEmulator:
    def __init__(self) -> None:
        self.frame = 0
        self.stopped = False
        self.pressed: list[tuple[str, int]] = []

    def tick(self, frames: int = 1) -> None:
        self.frame += frames

    def press(self, button: str, frames: int = 8) -> None:
        self.pressed.append((button, frames))
        self.frame += frames + 1

    def screenshot_png(self) -> bytes:
        return b"\x89PNG\r\n\x1a\n" + str(self.frame).encode("ascii")

    def read_memory_byte(self, address: int) -> int:
        return 0

    def save_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"state")

    def load_state(self, path: Path) -> None:
        return None

    def stop(self) -> None:
        self.stopped = True


def test_agent_play_cleanly_adopts_title_hold_emulator_and_autoplays_continue(
    tmp_path: Path,
) -> None:
    rom = tmp_path / "pokeblue.gb"
    rom.write_bytes(b"\x00" * 0x150)
    emu = _FakeTitleEmulator()
    app = create_app(
        emulator_factory=lambda _rom, _sym: emu,
        trace_store=TraceStore(runs_dir=tmp_path / "runs"),
        states_dir=tmp_path / "states",
    )

    with TestClient(app) as http:
        reg = http.post("/api/harness/register", json={"name": "Gym Agent", "model": "mistral-5-flash"})
        assert reg.status_code == 200
        harness_id = reg.json()["id"]

        start = http.post(
            "/api/run/start",
            json={"rom_path": str(rom), "harness_id": harness_id},
        )
        assert start.status_code == 200
        started_run_id = start.json()["run_id"]

        spd = http.post("/api/speed", json={"mode": "1x"})
        assert spd.status_code == 200
        assert spd.json()["speed_mode"] == "1x"

        class _TestClientAdapter:
            def __init__(self) -> None:
                self.start_calls = 0
                self.load_calls = 0
                self.resume_calls = 0
                self.speeds: list[str] = []

            def get_state(self) -> dict[str, Any]:
                resp = http.get("/api/state")
                resp.raise_for_status()
                return resp.json()

            def start_run(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                self.start_calls += 1
                raise AssertionError("should adopt existing run, not call start_run")

            def load_state(self, name: str) -> dict[str, Any]:
                self.load_calls += 1
                raise AssertionError("should not load_state when adopting active run")

            def resume_run(self) -> dict[str, Any]:
                self.resume_calls += 1
                resp = http.post("/api/run/resume")
                resp.raise_for_status()
                return resp.json()

            def set_speed(self, mode: str) -> dict[str, Any]:
                self.speeds.append(mode)
                resp = http.post("/api/speed", json={"mode": mode})
                resp.raise_for_status()
                return resp.json()

            def _get(self, path: str) -> Any:
                resp = http.get(path)
                resp.raise_for_status()
                return resp.json()

            def emit(
                self,
                event_type: str,
                payload: dict[str, Any],
                *,
                turn_id: str | None = None,
                frame: int | None = None,
                harness_id: str | None = None,
            ) -> dict[str, Any]:
                resp = http.post(
                    "/api/harness/event",
                    json={
                        "type": event_type,
                        "payload": payload,
                        "turn_id": turn_id,
                        "frame": frame,
                        "harness_id": harness_id,
                    },
                )
                resp.raise_for_status()
                return resp.json()

        adapter = _TestClientAdapter()
        agent = PokemonAgent(
            client_factory=lambda _: adapter,  # type: ignore[arg-type]
            load_state="bedroom",
        )
        agent._harness_id = harness_id

        agent._prepare_run_for_play()
        adapter.set_speed("1x")

        assert agent._run_id == started_run_id
        assert agent._turn_counter == 0
        assert adapter.start_calls == 0
        assert adapter.load_calls == 0
        assert adapter.resume_calls == 1
        assert adapter.speeds == ["1x"]
        assert http.get("/api/state").json()["speed_mode"] == "1x"

    eval_live_cfg = HarnessConfig.from_env(
        {
            "POKEMON_HARNESS_PRESET": "eval",
            "POKEMON_BATTERY_SAVE_AUTOPLAY": "1",
            "POKEMON_DURABLE_MEMORY": "1",
            "POKEMON_SAV_PATH": str(tmp_path / "pokeblue.sav"),
        }
    )
    gym = GymAgent(config=eval_live_cfg, llm=LLMClient(_DummyProvider(), config=eval_live_cfg))

    phase = {"step": 0}
    pressed_buttons: list[str] = []

    def fake_state() -> dict[str, Any]:
        step = phase["step"]
        if step == 0:
            return {
                "frame": 3600,
                "rom": {"filename": "pokeblue.gb"},
                "screen": {"sha256": f"title-{len(pressed_buttons)}"},
                "pokemon": {"party_count": 0, "menu_state": 0},
                "status": {"game_started": False, "player_name": "NINTEN", "money": 0},
            }
        if step == 1:
            return {
                "frame": 3850,
                "rom": {"filename": "pokeblue.gb"},
                "screen": {"sha256": "main-menu"},
                "pokemon": {"party_count": 1, "menu_state": 0},
                "status": {"game_started": False, "player_name": "CHONK", "money": 3000},
            }
        return {
            "frame": 4000,
            "rom": {"filename": "pokeblue.gb"},
            "screen": {"sha256": "overworld"},
            "pokemon": {"party_count": 1, "menu_state": 0},
            "status": {"game_started": True, "player_name": "CHONK", "money": 3000},
        }

    def fake_press(button: str) -> dict[str, Any]:
        pressed_buttons.append(button)
        if button == "START" and phase["step"] == 0:
            phase["step"] = 1
        elif button == "A" and phase["step"] == 1:
            phase["step"] = 2
        return fake_state()

    title_tick = {"n": 0}

    def fake_state_with_anim() -> dict[str, Any]:
        st = fake_state()
        if phase["step"] == 0:
            title_tick["n"] += 1
            st["screen"] = {"sha256": f"title-{title_tick['n']}"}
        return st

    with (
        patch.object(gym, "state", side_effect=fake_state_with_anim),
        patch.object(gym, "press", side_effect=fake_press),
        patch.object(gym, "sequence", return_value={}),
        patch.object(gym, "emit", return_value={}),
    ):
        rounds = gym._autoplay_continue_save()

    assert rounds == 2
    assert pressed_buttons == ["START", "A"]
    assert gym._autoplay.continue_boot_done is True
