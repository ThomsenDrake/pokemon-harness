#!/usr/bin/env python3
"""Headless frame-sink demo for CI/local proof (no ROM required)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.emulator import FakeEmulator  # noqa: E402
from env.frame_sink import FrameSinkConfig  # noqa: E402
from env.frame_sink_emulator import FrameSinkEmulator  # noqa: E402


def main() -> None:
    sink = Path(os.environ.get("POKEMON_FRAME_SINK", "/tmp/pokemon_frame_sink.rgb"))
    duration_s = float(os.environ.get("PROOF_DURATION_S", "4.0"))
    tick_frames = int(os.environ.get("PROOF_TICK_FRAMES", "180"))
    idle_s = float(os.environ.get("PROOF_IDLE_S", "1.5"))

    config = FrameSinkConfig(path=sink, fps=float(os.environ.get("POKEMON_FRAME_SINK_FPS", "59.73")), enabled=True)
    emu = FrameSinkEmulator(FakeEmulator(), config)
    started = time.monotonic()
    try:
        step = max(1, tick_frames // 6)
        for _ in range(6):
            emu.press("RIGHT", step)
            time.sleep(0.01)
        # Simulate LLM think time: emulator idle, sink should hold last frame.
        time.sleep(idle_s)
        while time.monotonic() - started < duration_s:
            time.sleep(0.05)
    finally:
        emu.stop()
    print(f"Wrote sink to {sink} (emitted ~{duration_s}s at {config.fps} Hz via hold-last-frame thread)")


if __name__ == "__main__":
    main()