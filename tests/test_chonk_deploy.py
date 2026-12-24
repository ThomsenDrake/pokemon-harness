"""Startup guards for the chonk systemd helpers."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HARNESS_START = ROOT / "deploy" / "chonk-harness-start.sh"
STREAM_START = ROOT / "deploy" / "chonk-stream-start.sh"
HARNESS_UNIT = ROOT / "deploy" / "systemd" / "chonk-harness.service"
STREAM_UNIT = ROOT / "deploy" / "systemd" / "chonk-stream.service"


def _creds(directory: Path, names: tuple[str, ...]) -> None:
    directory.mkdir()
    for name in names:
        path = directory / name
        path.write_text("dummy", encoding="utf-8")
        path.chmod(0o600)


def test_harness_start_leaves_a_regular_sink_file_intact(tmp_path: Path) -> None:
    home = tmp_path / "chonk"
    venv_bin = home / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    python = venv_bin / "python"
    python.symlink_to("/usr/bin/python3")
    roms = home / "roms"
    roms.mkdir()
    (roms / "pokeblue.gb").write_bytes(b"rom")
    (roms / "pokeblue.sym").write_text("00:0000 Example\n", encoding="utf-8")
    creds = tmp_path / "creds"
    _creds(creds, ("chonk.mistral_api_key",))
    capture = tmp_path / "frames.rgb"
    capture.write_bytes(b"captured-frames")
    runtime = tmp_path / "run"
    runtime.mkdir()

    env = os.environ.copy()
    env.update(
        {
            "CHONK_HOME": str(home),
            "CHONK_APP_DIR": str(ROOT),
            "CHONK_VENV_DIR": str(home / "venv"),
            "CREDENTIALS_DIRECTORY": str(creds),
            "RUNTIME_DIRECTORY": str(runtime),
            "POKEMON_ROM_PATH": str(roms / "pokeblue.gb"),
            "POKEMON_SYM_PATH": str(roms / "pokeblue.sym"),
            "POKEMON_FRAME_SINK": str(capture),
            "POKEMON_AUDIO_SINK": str(runtime / "pokemon.pcm.fifo"),
        }
    )
    result = subprocess.run(
        ["bash", str(HARNESS_START)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "refusing to replace non-FIFO path" in result.stderr
    assert capture.read_bytes() == b"captured-frames"
    assert stat.S_ISREG(capture.stat().st_mode)


def test_stream_start_leaves_a_regular_overlay_file_intact(tmp_path: Path) -> None:
    home = tmp_path / "chonk"
    home.mkdir()
    creds = tmp_path / "creds"
    _creds(creds, ("chonk.x_rtmp_url", "chonk.x_stream_key"))
    runtime = tmp_path / "run"
    runtime.mkdir()
    frame = runtime / "pokemon.rgb.fifo"
    audio = runtime / "pokemon.pcm.fifo"
    os.mkfifo(frame, 0o600)
    os.mkfifo(audio, 0o600)
    overlay = tmp_path / "hud.rgba"
    overlay.write_bytes(b"captured-hud")

    env = os.environ.copy()
    env.update(
        {
            "CHONK_HOME": str(home),
            "CHONK_APP_DIR": str(ROOT),
            "CHONK_RUNTIME_DIR": str(runtime),
            "CREDENTIALS_DIRECTORY": str(creds),
            "POKEMON_FRAME_SINK": str(frame),
            "POKEMON_AUDIO_SINK": str(audio),
            "POKEMON_STREAM_OVERLAY_FIFO": str(overlay),
        }
    )
    result = subprocess.run(
        ["bash", str(STREAM_START)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "refusing to replace non-FIFO path" in result.stderr
    assert overlay.read_bytes() == b"captured-hud"
    assert stat.S_ISREG(overlay.stat().st_mode)


def test_stream_unit_is_not_bound_to_harness() -> None:
    stream = STREAM_UNIT.read_text(encoding="utf-8")
    harness = HARNESS_UNIT.read_text(encoding="utf-8")
    assert "BindsTo=" not in stream
    assert "PartOf=" not in stream
    assert "Requires=chonk-harness.service" not in stream
    assert "Wants=network-online.target chonk-harness.service" in stream
    assert "Restart=always" in stream
    assert "RuntimeDirectory=chonk" in stream
    assert "RuntimeDirectory=chonk" not in harness
    assert "BindsTo=" not in harness
    assert "ProtectProc=invisible" in stream
    assert "ProcSubset=pid" in stream
    assert "NoNewPrivileges=yes" in stream
    assert "PrivateTmp=yes" in stream
