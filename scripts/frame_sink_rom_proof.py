#!/usr/bin/env python3
"""Real PyBoy A/V sink proof: boot ROM, idle hold, title inputs, then mux to MP4."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.emulator import create_emulator  # noqa: E402
from env.paths import default_rom_path  # noqa: E402


def main() -> None:
    rom = Path(os.environ.get("POKEMON_ROM_PATH", "") or (default_rom_path() or ""))
    if not rom.is_file():
        raise SystemExit(f"ROM not found: {rom} (build with scripts/setup_pokered.sh)")

    duration_s = float(os.environ.get("PROOF_DURATION_S", "30"))
    hold_s = float(os.environ.get("PROOF_HOLD_S", "4"))
    hold_at_s = float(os.environ.get("PROOF_HOLD_AT_S", "8"))

    work_env = os.environ.get("PROOF_WORK_DIR", "").strip()
    if work_env:
        work = Path(work_env).resolve()
        work.mkdir(parents=True, exist_ok=True)
        if work.stat().st_uid != os.getuid():
            raise SystemExit(f"PROOF_WORK_DIR not owned by current user: {work}")
    else:
        work = Path(tempfile.mkdtemp(prefix="pokemon_sink_proof_"))
    video_path = work / "capture.rgb"
    audio_path = work / "capture.pcm"
    out_mp4 = Path(os.environ.get("PROOF_OUT_MP4", work / "preview_rom.mp4"))
    if not str(out_mp4.resolve()).startswith(str(work.resolve())):
        raise SystemExit(f"PROOF_OUT_MP4 must live under work dir {work}")
    preview = ROOT / "scripts" / "stream_preview.sh"

    video_path.unlink(missing_ok=True)
    audio_path.unlink(missing_ok=True)

    os.environ["POKEMON_FRAME_SINK"] = str(video_path)
    os.environ["POKEMON_AUDIO_SINK"] = str(audio_path)

    emu = create_emulator(rom, Path("roms/pokeblue.sym") if Path("roms/pokeblue.sym").is_file() else None)
    started = time.monotonic()
    hold_done = False
    try:
        while time.monotonic() - started < duration_s:
            elapsed = time.monotonic() - started
            if not hold_done and elapsed >= hold_at_s:
                # Mid-run pause: sink should keep emitting the last frame at 59.73 Hz and silent audio.
                time.sleep(hold_s)
                hold_done = True
                continue
            if elapsed < hold_at_s:
                emu.tick(90)
            elif elapsed < 18:
                emu.press("A", 8)
                time.sleep(0.02)
            else:
                emu.tick(45)
                if int(elapsed) % 2 == 0:
                    emu.press("RIGHT", 8)
    finally:
        emu.stop()

    subprocess.run(
        [str(preview), str(video_path), str(out_mp4)],
        env={**os.environ},
        check=True,
    )
    print(f"Recorded {out_mp4} from {rom} (hold {hold_s}s at t={hold_at_s}s)")
    _print_av_metrics(out_mp4)


def _print_av_metrics(mp4: Path) -> None:
    def probe_times() -> tuple[float, float, float, float]:
        import json

        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,duration,start_time",
                "-of",
                "json",
                str(mp4),
            ],
            text=True,
        )
        data = json.loads(out)
        v_d = v_s = a_d = a_s = 0.0
        for stream in data.get("streams", []):
            if stream.get("codec_type") == "video":
                v_d = float(stream.get("duration") or 0)
                v_s = float(stream.get("start_time") or 0)
            elif stream.get("codec_type") == "audio":
                a_d = float(stream.get("duration") or 0)
                a_s = float(stream.get("start_time") or 0)
        return v_s, v_d, a_s, a_d

    vs, vd, au_s, au_d = probe_times()
    print(
        f"ffprobe: video duration={vd:.3f}s start={vs:.6f} | "
        f"audio duration={au_d:.3f}s start={au_s:.6f} | "
        f"duration_delta_ms={(au_d - vd) * 1000:.2f}"
    )


if __name__ == "__main__":
    main()