#!/usr/bin/env python3
"""Real PyBoy overlay proof: pokeblue frames + stub status JSON → composited MP4."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.emulator import create_emulator  # noqa: E402
from env.frame_sink import write_stream_status  # noqa: E402


STATUS_SCRIPT = (
    {
        "at": 0.0,
        "payload": {
            "location": "Title",
            "badges": [],
            "party_hp": [],
            "action": "boot",
            "reasoning": "Cold boot. Waiting for the title screen.",
            "model": "stub",
        },
    },
    {
        "at": 8.0,
        "payload": {
            "location": "Oak intro",
            "badges": [],
            "party_hp": [],
            "action": "press A",
            "reasoning": "Advance Oak dialogue. Prefer A only while text is on screen.",
            "model": "stub",
        },
    },
    {
        "at": 18.0,
        "payload": {
            "location": "Pallet Town",
            "badges": [],
            "party_hp": [{"name": "Sparky", "hp": 18, "max_hp": 20, "level": 5}],
            "action": "walk north",
            "reasoning": "Leave town toward Route 1. Keep HP high before grass.",
            "model": "stub",
        },
    },
    {
        "at": 32.0,
        "payload": {
            "location": "Route 1",
            "badges": ["Boulder"],
            "party_hp": [
                {"name": "Sparky", "hp": 11, "max_hp": 20, "level": 6},
                {"name": "Pidgey", "hp": 14, "max_hp": 16, "level": 4},
            ],
            "action": "goto Viridian",
            "reasoning": "Wild encounter drained HP. After this fight, head north and avoid extra grass if anyone is under half.",
            "model": "stub",
        },
    },
    {
        "at": 46.0,
        "payload": {
            "location": "Viridian City",
            "badges": ["Boulder", "Cascade"],
            "party_hp": [
                {"name": "Sparky", "hp": 20, "max_hp": 22, "level": 8},
                {"name": "Pidgey", "hp": 9, "max_hp": 18, "level": 6},
                {"name": "Rattata", "hp": 3, "max_hp": 15, "level": 5},
            ],
            "action": "heal at the Pokemon Center",
            "reasoning": "Two badges is a stub HUD update for the overlay proof. Heal before Pewter. Latest action is the center trip.",
            "model": "stub",
        },
    },
)


def main() -> None:
    rom = Path(os.environ.get("POKEMON_ROM_PATH", "") or (ROOT / "roms" / "pokeblue.gbc"))
    if not rom.is_file():
        raise SystemExit(f"ROM not found: {rom} (build with scripts/setup_pokered.sh)")
    if rom.name != "pokeblue.gbc" and "POKEMON_ROM_PATH" not in os.environ:
        raise SystemExit(f"expected pokeblue.gbc, got {rom}")

    duration_s = float(os.environ.get("PROOF_DURATION_S", "62"))
    artifacts = Path(os.environ.get("PROOF_ARTIFACT_DIR", "/opt/cursor/artifacts/stream_overlay_proof"))
    artifacts.mkdir(parents=True, exist_ok=True)

    work_env = os.environ.get("PROOF_WORK_DIR", "").strip()
    work = Path(work_env).resolve() if work_env else Path(tempfile.mkdtemp(prefix="pokemon_overlay_proof_"))
    work.mkdir(parents=True, exist_ok=True)

    video_fifo = work / "video.rgb.fifo"
    audio_fifo = work / "audio.pcm.fifo"
    overlay_fifo = work / "overlay.rgba.fifo"
    status_path = work / "status.json"
    out_mp4 = Path(os.environ.get("PROOF_OUT_MP4", artifacts / "compose_rom.mp4"))
    ffmpeg_log = artifacts / "ffmpeg_compose.log"

    for fifo in (video_fifo, audio_fifo, overlay_fifo):
        fifo.unlink(missing_ok=True)
        os.mkfifo(fifo)

    env = {
        **os.environ,
        "POKEMON_FRAME_SINK": str(video_fifo),
        "POKEMON_AUDIO_SINK": str(audio_fifo),
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_DURATION": str(duration_s),
        "POKEMON_STREAM_WIDTH": os.environ.get("POKEMON_STREAM_WIDTH", "1280"),
        "POKEMON_STREAM_HEIGHT": os.environ.get("POKEMON_STREAM_HEIGHT", "720"),
        "POKEMON_ROM_PATH": str(rom),
    }
    os.environ.update(
        {
            "POKEMON_FRAME_SINK": env["POKEMON_FRAME_SINK"],
            "POKEMON_AUDIO_SINK": env["POKEMON_AUDIO_SINK"],
            "POKEMON_ROM_PATH": env["POKEMON_ROM_PATH"],
        }
    )

    compose = ROOT / "scripts" / "stream_compose.sh"
    log_handle = ffmpeg_log.open("w", encoding="utf-8")
    ffmpeg = subprocess.Popen(
        [str(compose), str(video_fifo), str(out_mp4)],
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    time.sleep(0.6)

    stop_status = threading.Event()
    status_thread = threading.Thread(
        target=_status_loop,
        args=(status_path, stop_status, duration_s),
        name="stub-status",
        daemon=True,
    )
    status_thread.start()

    sym = ROOT / "roms" / "pokeblue.sym"
    emu = create_emulator(rom, sym if sym.is_file() else None)
    started = time.monotonic()
    try:
        while time.monotonic() - started < duration_s:
            elapsed = time.monotonic() - started
            if elapsed < 10:
                emu.tick(1)
            elif elapsed < 22:
                emu.press("A", 8)
            else:
                emu.press("RIGHT" if int(elapsed) % 2 == 0 else "DOWN", 16)
            target = started + max(emu.frame, 1) / 59.73
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    finally:
        emu.stop()
        stop_status.set()
        status_thread.join(timeout=2.0)

    try:
        ffmpeg.wait(timeout=20)
    except subprocess.TimeoutExpired:
        ffmpeg.terminate()
        ffmpeg.wait(timeout=8)
    log_handle.close()

    if ffmpeg.returncode not in (0, None):
        raise SystemExit(f"compose failed rc={ffmpeg.returncode}; see {ffmpeg_log}")

    _extract_frames(out_mp4, artifacts)
    metrics = _probe(out_mp4)
    speed = _parse_speed(ffmpeg_log)
    report = {
        "mp4": str(out_mp4),
        "duration_s": duration_s,
        "ffprobe": metrics,
        "encode_speed": speed,
        "ffmpeg_log": str(ffmpeg_log),
    }
    report_path = artifacts / "proof_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _status_loop(path: Path, stop: threading.Event, duration_s: float) -> None:
    started = time.monotonic()
    idx = 0
    malformed_done = False
    while not stop.is_set():
        elapsed = time.monotonic() - started
        while idx < len(STATUS_SCRIPT) and elapsed >= STATUS_SCRIPT[idx]["at"]:
            write_stream_status(path, STATUS_SCRIPT[idx]["payload"])
            idx += 1
        # Mid-run malformed write: compositor must keep last-good HUD.
        if not malformed_done and elapsed >= 40:
            path.write_text("{truncated", encoding="utf-8")
            malformed_done = True
        if elapsed >= 42 and malformed_done and idx < len(STATUS_SCRIPT):
            # Next scheduled payload restores valid JSON.
            pass
        if elapsed > duration_s + 1:
            break
        stop.wait(0.1)


def _extract_frames(mp4: Path, artifacts: Path) -> None:
    shots = {
        "compose_t12s.png": "12",
        "compose_t24s.png": "24",
        "compose_t50s.png": "50",
    }
    for name, ts in shots.items():
        dest = artifacts / name
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                ts,
                "-i",
                str(mp4),
                "-frames:v",
                "1",
                str(dest),
            ],
            check=True,
        )


def _probe(mp4: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,duration,sample_rate,channels",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(mp4),
        ],
        text=True,
    )
    data = json.loads(raw)
    video = next(s for s in data["streams"] if s.get("codec_type") == "video")
    audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    v_d = float(video.get("duration") or data["format"].get("duration") or 0)
    a_d = float(audio.get("duration") or 0) if audio else 0.0
    return {
        "video_codec": video.get("codec_name"),
        "width": video.get("width"),
        "height": video.get("height"),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "r_frame_rate": video.get("r_frame_rate"),
        "video_duration": v_d,
        "audio_codec": None if audio is None else audio.get("codec_name"),
        "audio_duration": a_d,
        "audio_sample_rate": None if audio is None else audio.get("sample_rate"),
        "av_duration_delta_ms": (a_d - v_d) * 1000,
        "format_duration": float(data["format"].get("duration") or 0),
    }


def _parse_speed(log_path: Path) -> str | None:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    last = None
    for line in text.splitlines():
        if "speed=" in line:
            last = line.strip()
    return last


if __name__ == "__main__":
    main()
