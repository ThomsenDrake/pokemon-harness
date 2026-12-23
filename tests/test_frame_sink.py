from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from env.emulator import FakeEmulator, SCREEN_HEIGHT, SCREEN_WIDTH, create_emulator
from env.frame_sink import FrameSink, FrameSinkConfig


def test_frame_sink_hold_last_frame_emits_steady_rate(tmp_path: Path) -> None:
    out = tmp_path / "sink.rgb"
    sink = FrameSink(FrameSinkConfig(path=out, fps=30.0, enabled=True))
    sink.start()
    try:
        frame = bytes([1, 2, 3] * SCREEN_WIDTH * SCREEN_HEIGHT)
        sink.submit_rgb24(frame)
        time.sleep(0.25)
        sink.submit_rgb24(frame)
        time.sleep(0.05)
    finally:
        sink.stop()
    assert out.stat().st_size >= SCREEN_WIDTH * SCREEN_HEIGHT * 3 * 5


def test_frame_sink_nonblocking_on_slow_fifo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "video.fifo"
    os.mkfifo(fifo)
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=1000.0, enabled=True))
    frame = bytes([0] * SCREEN_WIDTH * SCREEN_HEIGHT * 3)
    sink.start()
    # no reader — nonblocking FIFO writes may drop
    sink.submit_rgb24(frame)
    time.sleep(0.02)
    sink.stop()
    assert sink.frames_submitted >= 1


def test_create_emulator_wraps_when_env_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_FRAME_SINK", str(tmp_path / "out.rgb"))
    rom = tmp_path / "fake.gb"
    rom.write_bytes(b"\0" * 0x200)
    monkeypatch.setattr("env.emulator.PyBoyEmulator", FakeEmulator)
    monkeypatch.setattr("env.emulator.MGBAEmulator", FakeEmulator)
    emu = create_emulator(rom)
    assert type(emu).__name__ == "FrameSinkEmulator"
    emu.tick(3)
    emu.stop()