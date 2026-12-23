#!/usr/bin/env python3
"""Real PyBoy frame-sink proof: boot pokeblue, idle hold, then title inputs."""
from __future__ import annotations

import os
import subprocess
import sys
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

    fifo = Path(os.environ.get("PROOF_FIFO", "/tmp/pokemon_stream.fifo"))
    out_mp4 = Path(os.environ.get("PROOF_OUT_MP4", "/opt/cursor/artifacts/frame_sink_proof/preview_rom.mp4"))
    preview = ROOT / "scripts" / "stream_preview.sh"

    fifo.parent.mkdir(parents=True, exist_ok=True)
    if fifo.exists():
        fifo.unlink()
    os.mkfifo(fifo)

    os.environ["POKEMON_FRAME_SINK"] = str(fifo)
    ffmpeg = subprocess.Popen(
        [str(preview), str(fifo), str(out_mp4)],
        env={**os.environ},
    )
    time.sleep(0.4)

    emu = create_emulator(rom, Path("roms/pokeblue.sym") if Path("roms/pokeblue.sym").is_file() else None)
    started = time.monotonic()
    hold_done = False
    try:
        while time.monotonic() - started < duration_s:
            elapsed = time.monotonic() - started
            if not hold_done and elapsed >= hold_at_s:
                # Mid-run pause: sink should keep emitting the last frame at 59.73 Hz.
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
        time.sleep(0.6)
        if ffmpeg.poll() is None:
            ffmpeg.wait(timeout=15)
    print(f"Recorded {out_mp4} from {rom} (hold {hold_s}s at t={hold_at_s}s)")


if __name__ == "__main__":
    main()