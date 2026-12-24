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


def test_frame_sink_audio_emits_silence_without_pcm(tmp_path: Path) -> None:
    out = tmp_path / "sink.pcm"
    sink = FrameSink(
        FrameSinkConfig(
            path=None,
            fps=30.0,
            enabled=True,
            audio_path=out,
            sample_rate=4800,
        )
    )
    sink.start()
    try:
        time.sleep(0.35)
    finally:
        sink.stop()
    # 0.35s @ 30Hz * (4800/30) stereo samples * 2 bytes
    assert out.stat().st_size >= int(0.3 * 4800 * 2)


def test_frame_sink_audio_drains_pcm_per_tick(tmp_path: Path) -> None:
    out = tmp_path / "sink.pcm"
    sink = FrameSink(
        FrameSinkConfig(
            path=None,
            fps=10.0,
            enabled=True,
            audio_path=out,
            sample_rate=100,
        )
    )
    sink.start()
    try:
        sink.submit_pcm_s8(b"\x01\x02" * 50)
        time.sleep(0.25)
        sink.submit_pcm_s8(b"\x03\x04" * 50)
        time.sleep(0.25)
    finally:
        sink.stop()
    assert sink.audio_writer is not None
    deadline = time.monotonic() + 2.0
    while sink.audio_writer.bytes_written == 0 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sink.audio_writer.bytes_written > 0
    assert out.stat().st_size == sink.audio_writer.bytes_written


def test_create_emulator_wraps_when_audio_env_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_AUDIO_SINK", str(tmp_path / "audio.pcm"))
    rom = tmp_path / "fake.gb"
    rom.write_bytes(b"\0" * 0x200)
    monkeypatch.setattr("env.emulator.PyBoyEmulator", FakeEmulator)
    monkeypatch.setattr("env.emulator.MGBAEmulator", FakeEmulator)
    emu = create_emulator(rom)
    assert type(emu).__name__ == "FrameSinkEmulator"
    emu.tick(2)
    emu.stop()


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


def test_frame_sink_forwards_banked_rom_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POKEMON_FRAME_SINK", str(tmp_path / "out.rgb"))
    rom = tmp_path / "fake.gb"
    rom.write_bytes(b"\0" * 0x200)

    class BankedFake(FakeEmulator):
        def read_memory_byte(self, address: int) -> int:
            if 0x4000 <= address < 0x8000:
                return 0xAA  # mapped bank differs from the tileset bank
            return super().read_memory_byte(address)

        def read_rom_byte(self, bank: int, address: int) -> int:
            return (bank << 8) | (address & 0xFF)

    monkeypatch.setattr("env.emulator.PyBoyEmulator", BankedFake)
    monkeypatch.setattr("env.emulator.MGBAEmulator", BankedFake)
    emu = create_emulator(rom)
    assert type(emu).__name__ == "FrameSinkEmulator"
    assert emu.read_memory_byte(0x4012) == 0xAA
    reader = getattr(emu, "read_rom_byte")
    assert reader(3, 0x4012) == ((3 << 8) | 0x12)
    emu.stop()