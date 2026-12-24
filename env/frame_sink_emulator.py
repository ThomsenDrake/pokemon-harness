"""Emulator wrapper that feeds an optional :class:`env.frame_sink.FrameSink`."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from env.frame_sink import FrameSink, FrameSinkConfig
from env.models import Button


class FrameSinkEmulator:
    """Delegates to ``inner`` but patches ``inner.tick`` so every emulated frame updates the sink."""

    def __init__(self, inner: Any, config: FrameSinkConfig) -> None:
        self._inner = inner
        self.frame = inner.frame
        self._sink = FrameSink(config)
        self._sink.start()
        self._original_tick = inner.tick

        def tick(frames: int = 1) -> None:
            for _ in range(frames):
                self._original_tick(1)
                self.frame = self._inner.frame
                self._sink.submit_rgb24(self.screen_rgb24())
                if hasattr(self._inner, "sound_pcm_s8"):
                    pcm = self._inner.sound_pcm_s8()
                    if pcm:
                        self._sink.submit_pcm_s8(pcm)

        inner.tick = tick  # type: ignore[method-assign]
        self.tick = tick
        self._push_framebuffer()

    def _push_framebuffer(self) -> None:
        self._sink.submit_rgb24(self.screen_rgb24())

    def press(self, button: Button, frames: int = 8) -> None:
        self._inner.press(button, frames)

    def screen_rgb24(self) -> bytes:
        if hasattr(self._inner, "screen_rgb24"):
            return self._inner.screen_rgb24()
        from io import BytesIO

        from PIL import Image

        image = Image.open(BytesIO(self._inner.screenshot_png())).convert("RGB")
        return image.tobytes()

    def screenshot_png(self) -> bytes:
        return self._inner.screenshot_png()

    def save_state(self, path: Path) -> None:
        self._inner.save_state(path)
        self.frame = self._inner.frame
        self._push_framebuffer()

    def load_state(self, path: Path) -> None:
        self._inner.load_state(path)
        self.frame = self._inner.frame
        self._push_framebuffer()

    def read_memory_byte(self, address: int) -> int:
        return self._inner.read_memory_byte(address)

    def read_rom_byte(self, bank: int, address: int) -> int:
        reader = getattr(self._inner, "read_rom_byte", None)
        if reader is None:
            raise AttributeError("inner emulator has no banked ROM read")
        return int(reader(bank, address))

    @property
    def sram_writeback_interval(self) -> float:
        return float(getattr(self._inner, "sram_writeback_interval", 0.0) or 0.0)

    def persist_sram(self, *, force: bool = False) -> None:
        persist = getattr(self._inner, "persist_sram", None)
        if persist is not None:
            persist(force=force)

    def dump_sram(self) -> bytes | None:
        dump = getattr(self._inner, "dump_sram", None)
        if dump is None:
            return None
        return dump()

    def stop(self) -> None:
        self._sink.stop()
        self._inner.tick = self._original_tick  # type: ignore[method-assign]
        self._inner.stop()