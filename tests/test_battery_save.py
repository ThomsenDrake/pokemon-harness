from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from env.emulator import GEN1_SRAM_SIZE, PyBoyEmulator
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
