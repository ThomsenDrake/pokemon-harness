from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

from env.models import Button


SCREEN_WIDTH = 160
SCREEN_HEIGHT = 144
GEN1_SRAM_SIZE = 32 * 1024
GEN1_MAIN_SAVE_START = 0x2598
GEN1_MAIN_SAVE_CHECKSUM = 0x3523
DEFAULT_SAV_WRITEBACK_INTERVAL_SEC = 60.0
SRAM_WRITEBACK_MODE = 0o600
logger = logging.getLogger("pokemon_harness.emulator")

BUTTON_TO_PYBOY = {
    "A": "a",
    "B": "b",
    "START": "start",
    "SELECT": "select",
    "UP": "up",
    "DOWN": "down",
    "LEFT": "left",
    "RIGHT": "right",
}


class Emulator(Protocol):
    frame: int

    def tick(self, frames: int = 1) -> None: ...

    def press(self, button: Button, frames: int = 8) -> None: ...

    def screenshot_png(self) -> bytes: ...

    def screen_rgb24(self) -> bytes: ...

    def save_state(self, path: Path) -> None: ...

    def load_state(self, path: Path) -> None: ...

    def read_memory_byte(self, address: int) -> int: ...

    def dump_sram(self) -> bytes | None: ...

    def stop(self) -> None: ...


def file_sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rom_title(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if path.suffix.lower() == ".gba":
        # GBA header: 12-byte ASCII title at 0xA0.
        if len(data) < 0xAC:
            return None
        raw = data[0xA0:0xAC]
    else:
        if len(data) < 0x144:
            return None
        raw = data[0x134:0x144]
    title = raw.split(b"\0", 1)[0].decode("ascii", errors="ignore").strip()
    return title or None


def png_sha256(png: bytes) -> str:
    return hashlib.sha256(png).hexdigest()


def sav_paths_from_env() -> tuple[Path, Path] | None:
    """Return (source sav, writeback path) when POKEMON_SAV_PATH is set."""
    raw = os.environ.get("POKEMON_SAV_PATH", "").strip()
    if not raw:
        return None
    source = Path(raw)
    writeback_raw = os.environ.get("POKEMON_SAV_WRITEBACK_PATH", "").strip()
    writeback = Path(writeback_raw) if writeback_raw else Path(str(source) + ".live")
    return source, writeback


def load_sram_bytes(source: Path) -> bytes:
    if not source.is_file():
        raise FileNotFoundError(f"POKEMON_SAV_PATH not found: {source}")
    data = source.read_bytes()
    if len(data) != GEN1_SRAM_SIZE:
        raise ValueError(
            f"POKEMON_SAV_PATH must be a {GEN1_SRAM_SIZE}-byte Gen 1 SRAM dump, "
            f"got {len(data)} bytes: {source}"
        )
    return data


def gen1_main_checksum(data: bytes) -> int:
    """One's complement of the 8-bit sum of the Gen 1 main save block."""
    return (~sum(data[GEN1_MAIN_SAVE_START:GEN1_MAIN_SAVE_CHECKSUM])) & 0xFF


def gen1_sram_valid(data: bytes) -> bool:
    """True when `data` is a 32 KiB Gen 1 dump with a matching main checksum."""
    if len(data) != GEN1_SRAM_SIZE:
        return False
    return data[GEN1_MAIN_SAVE_CHECKSUM] == gen1_main_checksum(data)


def select_boot_sram(source: Path, writeback: Path) -> bytes:
    """Load writeback when it is a newer valid Gen 1 save; otherwise the source.

    The source file is never opened for writing. An invalid, missing, or older
    writeback falls back to the source so a corrupt `.live` cannot hide CONTINUE.
    """
    source_bytes = load_sram_bytes(source)
    if not writeback.is_file():
        logger.info("battery save: loading source %s (writeback missing)", source)
        return source_bytes
    try:
        live_bytes = writeback.read_bytes()
        live_mtime = writeback.stat().st_mtime_ns
        source_mtime = source.stat().st_mtime_ns
    except OSError as exc:
        logger.info(
            "battery save: loading source %s (writeback unreadable: %s)",
            source,
            exc,
        )
        return source_bytes
    if not gen1_sram_valid(live_bytes):
        logger.info(
            "battery save: loading source %s (writeback %s is not a valid Gen 1 save)",
            source,
            writeback,
        )
        return source_bytes
    if live_mtime <= source_mtime:
        logger.info(
            "battery save: loading source %s (writeback %s is not newer)",
            source,
            writeback,
        )
        return source_bytes
    logger.info("battery save: loading writeback %s", writeback)
    return live_bytes


def sav_writeback_interval_from_env() -> float:
    raw = os.environ.get("POKEMON_SAV_WRITEBACK_INTERVAL_SEC", "").strip()
    if not raw:
        return DEFAULT_SAV_WRITEBACK_INTERVAL_SEC
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            "POKEMON_SAV_WRITEBACK_INTERVAL_SEC must be a number of seconds"
        ) from exc
    if value < 0:
        raise ValueError("POKEMON_SAV_WRITEBACK_INTERVAL_SEC must be >= 0")
    return value


def atomic_write_sram(path: Path, data: bytes) -> None:
    """Replace `path` with `data` using a same-dir temp file, fsync, and rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, SRAM_WRITEBACK_MODE)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
        os.chmod(path, SRAM_WRITEBACK_MODE)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def dump_cartridge_sram(pyboy: object) -> bytes:
    """Read the 32 KiB cartridge RAM without changing MBC bank state."""
    memory = pyboy.memory  # type: ignore[attr-defined]
    parts: list[bytes] = []
    for bank in range(4):
        # PyBoy treats a slice end of 0xC000 as out of bounds, so read 0xBFFF separately.
        body = bytes(memory[bank, 0xA000:0xBFFF])
        last = int(memory[bank, 0xBFFF])
        parts.append(body + bytes([last]))
    data = b"".join(parts)
    if len(data) != GEN1_SRAM_SIZE:
        raise RuntimeError(f"cartridge RAM dump was {len(data)} bytes, expected {GEN1_SRAM_SIZE}")
    return data


def ensure_writeback_writable(writeback: Path) -> None:
    parent = writeback.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not os.access(parent, os.W_OK):
        raise PermissionError(f"POKEMON_SAV_WRITEBACK_PATH directory is not writable: {parent}")
    if writeback.exists() and not os.access(writeback, os.W_OK):
        raise PermissionError(f"POKEMON_SAV_WRITEBACK_PATH is not writable: {writeback}")


class PyBoyEmulator:
    def __init__(
        self,
        rom_path: Path,
        sym_path: Path | None = None,
        *,
        sav_path: Path | None = None,
        sav_writeback_path: Path | None = None,
        use_env_sav: bool = True,
    ):
        from pyboy import PyBoy

        self._sav_writeback: Path | None = None
        self._stopped = False
        self._last_written_sram: bytes | None = None
        self._writeback_interval = 0.0
        self._last_writeback_check = 0.0
        loaded_sram: bytes | None = None
        ram_file: io.BytesIO | None = None
        if sav_path is not None:
            writeback = (
                sav_writeback_path
                if sav_writeback_path is not None
                else Path(str(sav_path) + ".live")
            )
            sav_paths: tuple[Path, Path] | None = (sav_path, writeback)
        elif use_env_sav:
            sav_paths = sav_paths_from_env()
        else:
            sav_paths = None
        if sav_paths is not None:
            source, writeback = sav_paths
            if source.stem == Path(rom_path).stem:
                if writeback.resolve() == source.resolve():
                    raise ValueError(
                        "POKEMON_SAV_WRITEBACK_PATH must not be the same file as POKEMON_SAV_PATH"
                    )
                ensure_writeback_writable(writeback)
                loaded_sram = select_boot_sram(source, writeback)
                ram_file = io.BytesIO(loaded_sram)
                self._sav_writeback = writeback
                self._writeback_interval = sav_writeback_interval_from_env()
                if writeback.is_file():
                    try:
                        if writeback.read_bytes() == loaded_sram:
                            self._last_written_sram = loaded_sram
                    except OSError:
                        pass
            elif not source.is_file():
                raise FileNotFoundError(f"POKEMON_SAV_PATH not found: {source}")

        if ram_file is not None:
            self.pyboy = PyBoy(
                str(rom_path),
                window="null",
                log_level="ERROR",
                sound_emulated=True,
                ram_file=ram_file,
            )
        else:
            self.pyboy = PyBoy(
                str(rom_path),
                window="null",
                log_level="ERROR",
                sound_emulated=True,
            )
        if hasattr(self.pyboy, "set_emulation_speed"):
            self.pyboy.set_emulation_speed(0)
        self.frame = 0
        self._last_writeback_check = time.monotonic()

    @property
    def sram_writeback_interval(self) -> float:
        return self._writeback_interval

    def persist_sram(self, *, force: bool = False) -> None:
        self._maybe_persist_sram(force=force)

    def dump_sram(self) -> bytes | None:
        try:
            return dump_cartridge_sram(self.pyboy)
        except Exception:
            logger.exception("cartridge RAM dump failed")
            return None

    def tick(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.pyboy.tick()
            self.frame += 1
        self._maybe_persist_sram()

    def _maybe_persist_sram(self, *, force: bool = False) -> None:
        if self._sav_writeback is None or self._stopped:
            return
        now = time.monotonic()
        if not force:
            if self._writeback_interval <= 0:
                return
            if now - self._last_writeback_check < self._writeback_interval:
                return
        self._last_writeback_check = now
        try:
            data = dump_cartridge_sram(self.pyboy)
            if data == self._last_written_sram:
                return
            if self._sav_writeback.is_file() and not gen1_sram_valid(data):
                try:
                    existing = self._sav_writeback.read_bytes()
                except OSError:
                    existing = b""
                if gen1_sram_valid(existing):
                    logger.info(
                        "battery save: skip writeback; cartridge RAM is not a valid Gen 1 save"
                    )
                    return
            atomic_write_sram(self._sav_writeback, data)
            self._last_written_sram = data
        except Exception:
            if force:
                raise
            logger.exception("battery save: periodic writeback failed")

    def press(self, button: Button, frames: int = 8) -> None:
        pyboy_button = BUTTON_TO_PYBOY[button]
        self.pyboy.button(pyboy_button, frames)
        self.tick(frames + 1)

    def screenshot_png(self) -> bytes:
        image = self.pyboy.screen.image
        if image is None:
            raise RuntimeError("PyBoy did not return a screen image")
        with io.BytesIO() as handle:
            image.save(handle, format="PNG")
            return handle.getvalue()

    def screen_rgb24(self) -> bytes:
        image = self.pyboy.screen.image
        if image is None:
            raise RuntimeError("PyBoy did not return a screen image")
        return image.convert("RGB").tobytes()

    def sound_pcm_s8(self) -> bytes:
        """Interleaved stereo signed-8 PCM for the last emulated frame (PyBoy 2.x)."""
        try:
            return self.pyboy.sound.ndarray.tobytes()
        except Exception:
            return b""

    def save_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            self.pyboy.save_state(handle)

    def load_state(self, path: Path) -> None:
        with path.open("rb") as handle:
            self.pyboy.load_state(handle)

    def read_memory_byte(self, address: int) -> int:
        return int(self.pyboy.memory[address])

    def read_rom_byte(self, bank: int, address: int) -> int:
        """Read a ROM byte from a specific bank. Needed for tileset collision data."""
        return int(self.pyboy.memory[bank, address])

    def stop(self) -> None:
        try:
            if self._sav_writeback is not None:
                self._maybe_persist_sram(force=True)
            self.pyboy.stop(save=False)
            self._stopped = True
        except Exception:
            # Reset must still be able to tear the session down if writeback fails.
            if not self._stopped:
                try:
                    self.pyboy.stop(save=False)
                    self._stopped = True
                except Exception:
                    pass
            raise


GBA_SCREEN_WIDTH = 240
GBA_SCREEN_HEIGHT = 160

# GBA keypad bit indexes (matches mGBA's GBA_KEY_* order).
BUTTON_TO_GBA_KEY = {
    "A": 0,
    "B": 1,
    "SELECT": 2,
    "START": 3,
    "RIGHT": 4,
    "LEFT": 5,
    "UP": 6,
    "DOWN": 7,
}


def _ensure_mgba_importable() -> None:
    """Add the locally built mGBA Python bindings to sys.path if needed.

    scripts/setup_firered.sh builds them into third_party/mgba/build/python/lib*.
    """
    import sys

    try:
        import mgba  # type: ignore[reportMissingImports]  # noqa: F401
        return
    except ImportError:
        pass
    build_dir = Path(__file__).resolve().parents[1] / "third_party" / "mgba" / "build" / "python"
    candidates = sorted(build_dir.glob("lib*")) if build_dir.exists() else []
    for candidate in candidates:
        if (candidate / "mgba").exists():
            sys.path.insert(0, str(candidate))
            return
    raise RuntimeError(
        "mGBA Python bindings not found. Run scripts/setup_firered.sh to build them."
    )


class MGBAEmulator:
    """GBA emulator backend (Pokemon Fire Red / Leaf Green) on libmgba."""

    def __init__(self, rom_path: Path, sym_path: Path | None = None):
        _ensure_mgba_importable()
        import mgba.core  # type: ignore[reportMissingImports]
        import mgba.image  # type: ignore[reportMissingImports]
        import mgba.log  # type: ignore[reportMissingImports]

        mgba.log.silence()
        core = mgba.core.load_path(str(rom_path))
        if core is None:
            raise RuntimeError(f"mGBA could not load ROM: {rom_path}")
        self.core = core
        width, height = core.desired_video_dimensions()
        self._image = mgba.image.Image(width, height)
        core.set_video_buffer(self._image)
        core.reset()
        self.frame = 0

    def tick(self, frames: int = 1) -> None:
        for _ in range(frames):
            self.core.run_frame()
            self.frame += 1

    def press(self, button: Button, frames: int = 8) -> None:
        key = BUTTON_TO_GBA_KEY[button]
        self.core.set_keys(key)
        self.tick(frames)
        self.core.clear_keys(key)
        self.tick(1)

    def screenshot_png(self) -> bytes:
        image = self._image.to_pil().convert("RGB")
        with io.BytesIO() as handle:
            image.save(handle, format="PNG")
            return handle.getvalue()

    def screen_rgb24(self) -> bytes:
        return self._image.to_pil().convert("RGB").tobytes()

    def save_state(self, path: Path) -> None:
        from mgba._pylib import ffi  # type: ignore[import-not-found]

        raw = self.core.save_raw_state()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(ffi.buffer(raw)))

    def load_state(self, path: Path) -> None:
        self.core.load_raw_state(path.read_bytes())
        # One frame so the video buffer reflects the restored state.
        self.core.run_frame()
        self.frame += 1

    def read_memory_byte(self, address: int) -> int:
        return int(self.core.memory.u8[address])

    def persist_sram(self, *, force: bool = False) -> None:
        return None

    def dump_sram(self) -> bytes | None:
        return None

    def stop(self) -> None:
        return None


def create_emulator(rom_path: Path, sym_path: Path | None = None):
    """Pick the emulator backend by ROM type: .gba -> mGBA, else PyBoy."""
    if rom_path.suffix.lower() == ".gba":
        emulator = MGBAEmulator(rom_path, sym_path)
    else:
        emulator = PyBoyEmulator(rom_path, sym_path)
    from env.frame_sink import frame_sink_config_from_env
    from env.frame_sink_emulator import FrameSinkEmulator

    sink_config = frame_sink_config_from_env()
    if sink_config is not None:
        emulator = FrameSinkEmulator(emulator, sink_config)
    return emulator


class FakeEmulator:
    def __init__(self, rom_path: Path | None = None, sym_path: Path | None = None):
        self.frame = 0
        self.x = 3
        self.y = 6
        self.map_id = 0
        self.direction = 0
        self.party_count = 0
        self.buttons: list[str] = []
        self.memory = {
            0xD35E: self.map_id,
            0xD361: self.y,
            0xD362: self.x,
            0xD163: self.party_count,
        }

    def _sync_memory(self) -> None:
        self.memory[0xD35E] = self.map_id
        self.memory[0xD361] = self.y
        self.memory[0xD362] = self.x
        self.memory[0xD163] = self.party_count

    def tick(self, frames: int = 1) -> None:
        self.frame += frames

    def press(self, button: Button, frames: int = 8) -> None:
        self.buttons.append(button)
        if button == "UP":
            self.y = max(0, self.y - 1)
            self.direction = 0
        elif button == "DOWN":
            self.y += 1
            self.direction = 1
        elif button == "LEFT":
            self.x = max(0, self.x - 1)
            self.direction = 2
        elif button == "RIGHT":
            self.x += 1
            self.direction = 3
        elif button == "A" and len([b for b in self.buttons if b == "A"]) > 8:
            self.party_count = 1
        self._sync_memory()
        self.tick(frames)

    def screen_rgb24(self) -> bytes:
        color = ((self.frame * 3) % 255, (80 + self.x * 13) % 255, (120 + self.y * 9) % 255)
        image = Image.new("RGB", (SCREEN_WIDTH, SCREEN_HEIGHT), color)
        return image.tobytes()

    def screenshot_png(self) -> bytes:
        color = ((self.frame * 3) % 255, (80 + self.x * 13) % 255, (120 + self.y * 9) % 255)
        image = Image.new("RGBA", (SCREEN_WIDTH, SCREEN_HEIGHT), color + (255,))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 152, 136), outline=(255, 255, 255, 255))
        draw.text((14, 16), f"Fake Pokemon", fill=(255, 255, 255, 255))
        draw.text((14, 34), f"frame {self.frame}", fill=(255, 255, 255, 255))
        draw.text((14, 52), f"x {self.x} y {self.y}", fill=(255, 255, 255, 255))
        with io.BytesIO() as handle:
            image.save(handle, format="PNG")
            return handle.getvalue()

    def save_state(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "frame": self.frame,
                    "x": self.x,
                    "y": self.y,
                    "map_id": self.map_id,
                    "direction": self.direction,
                    "party_count": self.party_count,
                    "buttons": self.buttons,
                }
            ),
            encoding="utf-8",
        )

    def load_state(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.frame = int(data["frame"])
        self.x = int(data["x"])
        self.y = int(data["y"])
        self.map_id = int(data["map_id"])
        self.direction = int(data["direction"])
        self.party_count = int(data["party_count"])
        self.buttons = list(data["buttons"])
        self._sync_memory()

    def read_memory_byte(self, address: int) -> int:
        return int(self.memory.get(address, 0))

    def persist_sram(self, *, force: bool = False) -> None:
        return None

    def dump_sram(self) -> bytes | None:
        blob = getattr(self, "sram", None)
        if isinstance(blob, (bytes, bytearray)) and len(blob) == GEN1_SRAM_SIZE:
            return bytes(blob)
        return bytes(GEN1_SRAM_SIZE)

    def stop(self) -> None:
        return None
