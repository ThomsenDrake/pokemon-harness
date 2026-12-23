from __future__ import annotations

import hashlib
import logging
import os
import stat
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from env.app import create_app
from env.emulator import (
    GEN1_MAIN_SAVE_CHECKSUM,
    GEN1_MAIN_SAVE_START,
    GEN1_SRAM_SIZE,
    PyBoyEmulator,
    atomic_write_sram,
    dump_cartridge_sram,
    gen1_sram_valid,
    select_boot_sram,
)
from env.trace import TraceStore
from harness.agent import PokemonAgent
from tests.test_harness_base import FakeClient


def _header_checksum(rom: bytearray) -> int:
    value = 0
    for offset in range(0x134, 0x14D):
        value = (value - rom[offset] - 1) & 0xFF
    return value


def make_mbc3_ram_rom() -> bytes:
    """Minimal MBC3+RAM+BATTERY ROM that spins forever after boot."""
    rom = bytearray(32 * 1024)
    rom[0x100] = 0x00
    rom[0x101] = 0xC3
    rom[0x102] = 0x50
    rom[0x103] = 0x01
    rom[0x150] = 0x18
    rom[0x151] = 0xFE
    title = b"SRAMTEST"
    rom[0x134 : 0x134 + len(title)] = title
    rom[0x147] = 0x13  # MBC3+RAM+BATTERY
    rom[0x148] = 0x00  # 32 KiB ROM
    rom[0x149] = 0x03  # 32 KiB RAM
    rom[0x14D] = _header_checksum(rom)
    return bytes(rom)


def known_sram_blob() -> bytes:
    return bytes((index * 7 + 3) & 0xFF for index in range(GEN1_SRAM_SIZE))


def valid_gen1_sav(marker: int) -> bytes:
    data = bytearray(GEN1_SRAM_SIZE)
    data[GEN1_MAIN_SAVE_START] = marker & 0xFF
    checksum = (~sum(data[GEN1_MAIN_SAVE_START:GEN1_MAIN_SAVE_CHECKSUM])) & 0xFF
    data[GEN1_MAIN_SAVE_CHECKSUM] = checksum
    blob = bytes(data)
    assert gen1_sram_valid(blob)
    return blob


def read_cartridge_ram(emulator: PyBoyEmulator) -> bytes:
    memory = emulator.pyboy.memory
    memory[0x0000] = 0x0A
    chunks = []
    for bank in range(4):
        memory[0x4000] = bank
        chunks.append(bytes(memory[0xA000 + offset] for offset in range(8 * 1024)))
    memory[0x0000] = 0x00
    return b"".join(chunks)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_sav_path_loads_blob_into_cartridge_ram_and_leaves_source_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = known_sram_blob()
    sav.write_bytes(blob)
    before = _sha256(sav)
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_SAV_WRITEBACK_PATH", raising=False)

    emulator = PyBoyEmulator(rom)
    try:
        assert read_cartridge_ram(emulator) == blob
    finally:
        emulator.stop()

    assert sav.read_bytes() == blob
    assert _sha256(sav) == before
    live = Path(str(sav) + ".live")
    assert live.is_file()
    assert live.read_bytes() == blob
    assert sav.read_bytes() == blob


def test_sav_writeback_path_override_does_not_touch_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = known_sram_blob()
    sav.write_bytes(blob)
    writeback = tmp_path / "session.sav.live"
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.setenv("POKEMON_SAV_WRITEBACK_PATH", str(writeback))

    emulator = PyBoyEmulator(rom)
    try:
        assert read_cartridge_ram(emulator)[:16] == blob[:16]
        # Mutate cartridge RAM so writeback cannot be a silent copy of the source.
        emulator.pyboy.memory[0x0000] = 0x0A
        emulator.pyboy.memory[0x4000] = 0
        emulator.pyboy.memory[0xA000] = 0x5A
    finally:
        emulator.stop()

    assert sav.read_bytes() == blob
    written = writeback.read_bytes()
    assert written[0] == 0x5A
    assert written[1:] == blob[1:]


def test_missing_sav_path_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    monkeypatch.setenv("POKEMON_SAV_PATH", str(tmp_path / "missing.sav"))
    with pytest.raises(FileNotFoundError, match="POKEMON_SAV_PATH"):
        PyBoyEmulator(rom)


def test_savestate_load_replaces_cartridge_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = known_sram_blob()
    sav.write_bytes(blob)

    empty = PyBoyEmulator(rom)
    state = tmp_path / "boot.state"
    empty.save_state(state)
    empty.stop()

    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    emulator = PyBoyEmulator(rom)
    try:
        assert read_cartridge_ram(emulator) == blob
        emulator.load_state(state)
        assert read_cartridge_ram(emulator) != blob
    finally:
        emulator.stop()
    assert sav.read_bytes() == blob


def test_startup_savestate_is_skipped_when_sav_path_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoActiveRunClient(FakeClient):
        def get_state(self) -> dict:
            raise RuntimeError("No active run")

    monkeypatch.setenv("POKEMON_SAV_PATH", "/tmp/pokeblue.sav")
    client = NoActiveRunClient()
    harness = PokemonAgent(client_factory=lambda _: client, run_id="agent", load_state="bedroom")
    harness._prepare_run_for_play()

    assert client.loaded == []
    warnings = [event for event in client.events if event["type"] == "warning"]
    assert warnings
    assert "POKEMON_SAV_PATH" in warnings[0]["payload"]["message"]


def test_sav_is_ignored_when_rom_stem_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blue_rom = tmp_path / "pokeblue.gb"
    red_rom = tmp_path / "pokered.gb"
    blue_rom.write_bytes(make_mbc3_ram_rom())
    red_rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "pokeblue.sav"
    blob = known_sram_blob()
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    live.write_bytes(b"keep-blue-export")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_SAV_WRITEBACK_PATH", raising=False)

    emulator = PyBoyEmulator(red_rom)
    try:
        assert read_cartridge_ram(emulator) != blob
    finally:
        emulator.stop()

    assert sav.read_bytes() == blob
    assert live.read_bytes() == b"keep-blue-export"


def test_unwritable_writeback_fails_before_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav_dir = tmp_path / "readonly"
    sav_dir.mkdir()
    sav = sav_dir / "sramtest.sav"
    sav.write_bytes(known_sram_blob())
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    sav_dir.chmod(0o555)
    try:
        with pytest.raises(PermissionError, match="WRITEBACK"):
            PyBoyEmulator(rom)
    finally:
        sav_dir.chmod(0o755)
    assert sav.read_bytes() == known_sram_blob()


def test_stop_halts_emulator_when_writeback_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav_dir = tmp_path / "saves"
    sav_dir.mkdir()
    sav = sav_dir / "sramtest.sav"
    sav.write_bytes(known_sram_blob())
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))

    emulator = PyBoyEmulator(rom)
    sav_dir.chmod(0o555)
    try:
        with pytest.raises(OSError):
            emulator.stop()
        assert emulator._stopped is True
    finally:
        sav_dir.chmod(0o755)
    assert sav.read_bytes() == known_sram_blob()


def test_select_boot_sram_prefers_newer_valid_writeback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "pokeblue.sav"
    writeback = tmp_path / "pokeblue.sav.live"
    source.write_bytes(valid_gen1_sav(0x11))
    writeback.write_bytes(valid_gen1_sav(0x22))
    os.utime(source, (1_700_000_000, 1_700_000_000))
    os.utime(writeback, (1_700_000_100, 1_700_000_100))

    with caplog.at_level(logging.INFO, logger="pokemon_harness.emulator"):
        chosen = select_boot_sram(source, writeback)

    assert chosen[GEN1_MAIN_SAVE_START] == 0x22
    assert "loading writeback" in caplog.text
    assert str(writeback) in caplog.text


def test_select_boot_sram_falls_back_when_writeback_invalid(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "pokeblue.sav"
    writeback = tmp_path / "pokeblue.sav.live"
    source.write_bytes(valid_gen1_sav(0x11))
    bad = bytearray(valid_gen1_sav(0x22))
    bad[GEN1_MAIN_SAVE_CHECKSUM] ^= 0xFF
    writeback.write_bytes(bytes(bad))
    os.utime(source, (1_700_000_000, 1_700_000_000))
    os.utime(writeback, (1_700_000_100, 1_700_000_100))

    with caplog.at_level(logging.INFO, logger="pokemon_harness.emulator"):
        chosen = select_boot_sram(source, writeback)

    assert chosen[GEN1_MAIN_SAVE_START] == 0x11
    assert "not a valid Gen 1 save" in caplog.text


def test_select_boot_sram_falls_back_when_writeback_wrong_size(tmp_path: Path) -> None:
    source = tmp_path / "pokeblue.sav"
    writeback = tmp_path / "pokeblue.sav.live"
    source.write_bytes(valid_gen1_sav(0x11))
    writeback.write_bytes(b"too-short")
    os.utime(source, (1_700_000_000, 1_700_000_000))
    os.utime(writeback, (1_700_000_100, 1_700_000_100))

    chosen = select_boot_sram(source, writeback)
    assert chosen[GEN1_MAIN_SAVE_START] == 0x11


def test_select_boot_sram_falls_back_when_writeback_older(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "pokeblue.sav"
    writeback = tmp_path / "pokeblue.sav.live"
    source.write_bytes(valid_gen1_sav(0x11))
    writeback.write_bytes(valid_gen1_sav(0x22))
    os.utime(writeback, (1_700_000_000, 1_700_000_000))
    os.utime(source, (1_700_000_100, 1_700_000_100))

    with caplog.at_level(logging.INFO, logger="pokemon_harness.emulator"):
        chosen = select_boot_sram(source, writeback)

    assert chosen[GEN1_MAIN_SAVE_START] == 0x11
    assert "not newer" in caplog.text


def test_boot_loads_newer_valid_writeback_into_cartridge_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    live = Path(str(sav) + ".live")
    source_blob = valid_gen1_sav(0x11)
    live_blob = valid_gen1_sav(0x22)
    sav.write_bytes(source_blob)
    live.write_bytes(live_blob)
    os.utime(sav, (1_700_000_000, 1_700_000_000))
    os.utime(live, (1_700_000_100, 1_700_000_100))
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_SAV_WRITEBACK_PATH", raising=False)

    emulator = PyBoyEmulator(rom)
    try:
        assert dump_cartridge_sram(emulator.pyboy) == live_blob
        assert read_cartridge_ram(emulator) == live_blob
    finally:
        emulator.stop()

    assert sav.read_bytes() == source_blob
    assert live.read_bytes() == live_blob


def test_atomic_write_sram_replaces_file_mode_0600(tmp_path: Path) -> None:
    path = tmp_path / "pokeblue.sav.live"
    first = valid_gen1_sav(0x11)
    second = valid_gen1_sav(0x22)
    atomic_write_sram(path, first)
    assert path.read_bytes() == first
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    leftovers = [child.name for child in tmp_path.iterdir() if child.name != path.name]
    assert leftovers == []

    atomic_write_sram(path, second)
    assert path.read_bytes() == second
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    leftovers = [child.name for child in tmp_path.iterdir() if child.name != path.name]
    assert leftovers == []


def test_unchanged_sram_skips_writeback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x33)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    writes: list[bytes] = []

    def capture(path: Path, data: bytes) -> None:
        writes.append(data)
        atomic_write_sram(path, data)

    monkeypatch.setattr("env.emulator.atomic_write_sram", capture)

    emulator = PyBoyEmulator(rom)
    try:
        emulator.stop()
    finally:
        if not emulator._stopped:
            emulator.stop()

    assert writes == [blob]
    mtime = live.stat().st_mtime_ns
    writes.clear()

    emulator = PyBoyEmulator(rom)
    try:
        emulator._maybe_persist_sram(force=True)
        emulator.stop()
    finally:
        if not emulator._stopped:
            emulator.stop()

    assert writes == []
    assert live.stat().st_mtime_ns == mtime
    assert sav.read_bytes() == blob


def test_interval_persists_mutated_sram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x44)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.setenv("POKEMON_SAV_WRITEBACK_INTERVAL_SEC", "60")

    emulator = PyBoyEmulator(rom)
    try:
        emulator.tick(1)
        assert not live.exists()
        emulator.pyboy.memory[0, 0xA000] = 0x5A
        emulator.tick(1)
        assert not live.exists()
        emulator._last_writeback_check = time.monotonic() - 61
        emulator.tick(1)
        written = live.read_bytes()
        assert written[0] == 0x5A
        assert written != blob
        assert stat.S_IMODE(live.stat().st_mode) == 0o600
    finally:
        emulator.stop()

    assert sav.read_bytes() == blob


def test_app_shutdown_persists_writeback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x55)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.delenv("POKEMON_SAV_WRITEBACK_PATH", raising=False)

    app = create_app(
        trace_store=TraceStore(tmp_path / "runs"),
        states_dir=tmp_path / "states",
    )
    with TestClient(app) as client:
        started = client.post(
            "/api/run/start",
            json={"run_id": "sav-shutdown", "rom_path": str(rom)},
        )
        assert started.status_code == 200, started.text
        session = app.state.manager.session
        assert session is not None
        session.emulator.pyboy.memory[0, 0xA000] = 0x5A

    assert sav.read_bytes() == blob
    assert live.is_file()
    assert live.read_bytes()[0] == 0x5A
    assert stat.S_IMODE(live.stat().st_mode) == 0o600


def test_persist_sram_without_tick_writes_mutated_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x66)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.setenv("POKEMON_SAV_WRITEBACK_INTERVAL_SEC", "60")

    emulator = PyBoyEmulator(rom)
    try:
        emulator.pyboy.memory[0, 0xA000] = 0x5A
        assert not live.exists()
        emulator._last_writeback_check = time.monotonic() - 61
        emulator.persist_sram()
        assert live.read_bytes()[0] == 0x5A
    finally:
        emulator.stop()
    assert sav.read_bytes() == blob


def test_invalid_restored_sram_does_not_clobber_valid_writeback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x77)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")

    empty = PyBoyEmulator(rom)
    state = tmp_path / "boot.state"
    empty.save_state(state)
    empty.stop()

    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    emulator = PyBoyEmulator(rom)
    try:
        emulator.stop()
    finally:
        if not emulator._stopped:
            emulator.stop()
    saved_live = live.read_bytes()
    assert gen1_sram_valid(saved_live)

    emulator = PyBoyEmulator(rom)
    try:
        emulator.load_state(state)
        assert not gen1_sram_valid(dump_cartridge_sram(emulator.pyboy))
        emulator.persist_sram(force=True)
        emulator.stop()
    finally:
        if not emulator._stopped:
            emulator.stop()

    assert live.read_bytes() == saved_live
    assert sav.read_bytes() == blob


def test_paused_runtime_persists_without_emulator_ticks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rom = tmp_path / "sramtest.gb"
    rom.write_bytes(make_mbc3_ram_rom())
    sav = tmp_path / "sramtest.sav"
    blob = valid_gen1_sav(0x88)
    sav.write_bytes(blob)
    live = Path(str(sav) + ".live")
    monkeypatch.setenv("POKEMON_SAV_PATH", str(sav))
    monkeypatch.setenv("POKEMON_SAV_WRITEBACK_INTERVAL_SEC", "0.2")

    app = create_app(
        trace_store=TraceStore(tmp_path / "runs"),
        states_dir=tmp_path / "states",
    )
    with TestClient(app) as client:
        started = client.post(
            "/api/run/start",
            json={"run_id": "sav-paused", "rom_path": str(rom)},
        )
        assert started.status_code == 200, started.text
        paused = client.post("/api/run/pause")
        assert paused.status_code == 200, paused.text
        session = app.state.manager.session
        assert session is not None
        session.emulator.pyboy.memory[0, 0xA000] = 0x5A
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not live.exists():
            time.sleep(0.05)
        client.post("/api/run/stop")

    assert live.is_file()
    assert live.read_bytes()[0] == 0x5A
    assert sav.read_bytes() == blob
