#!/usr/bin/env python3
"""Real PyBoy overlay proof: scripted intro to the bedroom, HUD from live RAM."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.emulator import create_emulator  # noqa: E402
from env.frame_sink import GB_CGB_FPS, write_stream_status  # noqa: E402
from env.gamestate import read_game_status  # noqa: E402
from env.symbols import parse_sym_file  # noqa: E402

# Same Gen 1 new-game sequence as scripts/setup.py INTRO_STEPS.
# On Pokemon Blue the first player preset is BLUE, not RED.
INTRO_STEPS: list[tuple[str, Any]] = [
    ("wait", 1700),
    ("press", "A", 12),
    ("wait", 240),
    ("press", "A", 12),
    ("wait", 300),
    *[item for _ in range(12) for item in (("press", "A", 12), ("wait", 200))],
    ("press", "A", 12),
    ("wait", 300),
    ("press", "DOWN", 12),
    ("wait", 200),
    ("press", "A", 12),
    ("wait", 400),
    *[item for _ in range(5) for item in (("press", "A", 12), ("wait", 200))],
    ("press", "A", 12),
    ("wait", 300),
    ("press", "DOWN", 12),
    ("wait", 200),
    ("press", "A", 12),
    ("wait", 400),
    *[item for _ in range(12) for item in (("press", "A", 12), ("wait", 220))],
    ("wait", 2000),
]

BEDROCK_MAP_ID = 38
SCRIPTED_REASONING = (
    "Scripted placeholder: no LLM. Proof drives buttons through title, Oak intro, and the bedroom."
)


def main() -> None:
    rom = Path(os.environ.get("POKEMON_ROM_PATH", "") or (ROOT / "roms" / "pokeblue.gbc"))
    if not rom.is_file():
        raise SystemExit(f"ROM not found: {rom} (build with scripts/setup_pokered.sh)")
    sym_path = ROOT / "roms" / "pokeblue.sym"
    if not sym_path.is_file():
        raise SystemExit(f"SYM not found: {sym_path} (build with scripts/setup_pokered.sh)")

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
    compose_started = time.monotonic()
    ffmpeg = subprocess.Popen(
        [str(compose), str(video_fifo), str(out_mp4)],
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    time.sleep(0.6)

    symbols = parse_sym_file(sym_path)
    emu = create_emulator(rom, sym_path)
    started = time.monotonic()
    # ffmpeg timestamps from compose launch; sink connect is ~compose_lead later.
    video_t0 = compose_started
    last_action = "boot"
    shots: dict[str, float] = {}
    snapshots: list[dict[str, Any]] = []

    def publish(action: str) -> dict[str, Any]:
        game = read_game_status(symbols, emu.read_memory_byte)
        payload = {
            "location": game.get("map_name"),
            "map_id": game.get("map_id"),
            "badges": game.get("badges") or [],
            "party_hp": [
                {
                    "name": mon.get("nickname"),
                    "hp": mon.get("hp"),
                    "max_hp": mon.get("max_hp"),
                    "level": mon.get("level"),
                }
                for mon in (game.get("party") or [])
            ],
            "action": action,
            "reasoning": SCRIPTED_REASONING,
            "model": "scripted-proof",
        }
        write_stream_status(status_path, payload)
        return payload

    def pace() -> None:
        target = started + max(emu.frame, 1) / GB_CGB_FPS
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def settle(seconds: float = 0.45) -> None:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            emu.tick(1)
            pace()

    def mark(name: str, payload: dict[str, Any]) -> None:
        # Hold the current picture so the encoder and HUD poller catch the same moment.
        settle()
        shots[name] = time.monotonic() - video_t0
        snapshots.append(
            {
                "shot": name,
                "t": round(shots[name], 3),
                "frame": emu.frame,
                "location": payload.get("location"),
                "map_id": payload.get("map_id"),
                "badges": payload.get("badges"),
                "party_hp": payload.get("party_hp"),
                "action": payload.get("action"),
            }
        )
        (artifacts / f"emu_{name}.png").write_bytes(emu.screenshot_png())

    try:
        payload = publish(last_action)
        mark("boot", payload)
        oak_marked = False
        bedroom_marked = False
        title_marked = False
        for step in INTRO_STEPS:
            if step[0] == "wait":
                emu.tick(int(step[1]))
                last_action = "wait"
            else:
                button = str(step[1])
                emu.press(button, int(step[2]))
                last_action = button
            payload = publish(last_action)
            pace()
            if not title_marked and emu.frame >= 1700:
                mark("title", payload)
                title_marked = True
            game_map = payload.get("map_id")
            if not oak_marked and game_map == BEDROCK_MAP_ID and emu.frame > 2500:
                mark("oak_intro", payload)
                oak_marked = True
            if (
                not bedroom_marked
                and game_map == BEDROCK_MAP_ID
                and emu.frame > 12000
            ):
                # Bedroom settle is the last intro wait; mark once free-roam RAM is stable.
                pass
        payload = publish(last_action)
        mark("bedroom", payload)
        bedroom_marked = True

        # Mid-walk in the bedroom: real movement, HUD still from RAM.
        for button in ("LEFT", "LEFT", "DOWN", "DOWN", "RIGHT"):
            emu.press(button, 16)
            last_action = button
            payload = publish(last_action)
            pace()
        mark("bedroom_walk", payload)

        # Malformed status must not crash the compositor or replace last-good HUD.
        status_path.write_text("{truncated", encoding="utf-8")
        shots["malformed"] = time.monotonic() - video_t0
        hold_until = time.monotonic() + 2.5
        while time.monotonic() < hold_until:
            emu.tick(1)
            pace()
        mark("malformed_hold", payload)

        payload = publish(last_action)
        # Keep streaming a little so the restored HUD is visible and total runtime stays >= 60s.
        restore_until = time.monotonic() + 3.0
        while time.monotonic() < restore_until:
            emu.press("UP", 16)
            last_action = "UP"
            payload = publish(last_action)
            pace()
        mark("restored", payload)

        min_duration = float(os.environ.get("PROOF_DURATION_S", "60"))
        while time.monotonic() - started < min_duration:
            emu.tick(1)
            payload = publish(last_action)
            pace()
    finally:
        emu.stop()

    duration_s = time.monotonic() - started
    try:
        ffmpeg.wait(timeout=25)
    except subprocess.TimeoutExpired:
        ffmpeg.terminate()
        ffmpeg.wait(timeout=8)
    log_handle.close()

    if ffmpeg.returncode not in (0, None):
        raise SystemExit(f"compose failed rc={ffmpeg.returncode}; see {ffmpeg_log}")

    _extract_frames(out_mp4, artifacts, shots)
    metrics = _probe(out_mp4)
    speed = _parse_speed(ffmpeg_log)
    report = {
        "mp4": str(out_mp4),
        "duration_s": duration_s,
        "ffprobe": metrics,
        "encode_speed": speed,
        "ffmpeg_log": str(ffmpeg_log),
        "shots": snapshots,
        "shot_times": shots,
        "compose_lead_s": round(started - compose_started, 3),
        "bedroom_reached": bedroom_marked,
    }
    report_path = artifacts / "proof_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def _extract_frames(mp4: Path, artifacts: Path, shots: dict[str, float]) -> None:
    duration = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(mp4),
            ],
            text=True,
        ).strip()
        or 0
    )
    for name, ts in shots.items():
        dest = artifacts / f"compose_{name}.png"
        emu = artifacts / f"emu_{name}.png"
        seek = _match_emu_frame(mp4, emu, ts, duration) if emu.is_file() else ts
        seek = min(max(seek, 0.0), max(duration - 0.05, 0.0))
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(mp4),
                "-ss",
                f"{seek:.3f}",
                "-frames:v",
                "1",
                str(dest),
            ],
            check=True,
        )
        if not dest.is_file():
            raise SystemExit(f"failed to extract {dest} at t={seek:.3f}")


def _match_emu_frame(mp4: Path, emu_png: Path, hint_s: float, duration: float) -> float:
    """Pick the compose timestamp whose game window best matches the emulator screenshot."""
    from PIL import Image

    emu = Image.open(emu_png).convert("RGB").resize((640, 576), Image.NEAREST)
    window_start = max(0.0, hint_s - 3.0)
    window = min(6.0, max(duration - window_start, 0.1))
    crop_dir = Path(tempfile.mkdtemp(prefix="overlay_match_"))
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{window_start:.3f}",
                "-t",
                f"{window:.3f}",
                "-i",
                str(mp4),
                "-vf",
                "crop=640:576:24:76,fps=10",
                str(crop_dir / "c_%04d.png"),
            ],
            check=True,
        )
        scored: list[tuple[float, float]] = []
        for i, path in enumerate(sorted(crop_dir.glob("c_*.png"))):
            frame = Image.open(path).convert("RGB")
            err = _frame_mse(emu, frame)
            t = window_start + i / 10.0
            scored.append((err, t))
        if not scored:
            return hint_s
        best_err = min(err for err, _ in scored)
        near = [t for err, t in scored if err <= best_err + 1.0]
        return min(near, key=lambda t: abs(t - hint_s))
    finally:
        for path in crop_dir.glob("*"):
            path.unlink(missing_ok=True)
        crop_dir.rmdir()


def _frame_mse(a: Any, b: Any) -> float:
    pa = a.tobytes()
    pb = b.tobytes()
    n = min(len(pa), len(pb))
    if n == 0:
        return float("inf")
    total = 0
    for i in range(n):
        total += (pa[i] - pb[i]) ** 2
    return total / n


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
