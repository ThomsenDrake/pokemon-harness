"""Optional raw RGB24 frame sink for live video pipelines.

When ``POKEMON_FRAME_SINK`` is set, a background thread emits frames at a fixed
wall-clock rate (default ~59.73 Hz). The emulator only updates an in-memory
buffer on each rendered frame; it never blocks on I/O.

If no FIFO reader is connected yet, frames are skipped (lazy open). The sink
thread may block on ``write()`` when ffmpeg is slow; the emulator never waits on
I/O. To avoid partial rawvideo packets, each frame is written atomically (full
69,120-byte GB frame or dropped if the pipe returns ``EAGAIN`` before completion).
"""
from __future__ import annotations

import errno
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO


GB_CGB_FPS = 59.727500569606


@dataclass(frozen=True)
class FrameSinkConfig:
    path: Path
    fps: float
    enabled: bool


def frame_sink_config_from_env() -> FrameSinkConfig | None:
    raw = os.environ.get("POKEMON_FRAME_SINK", "").strip()
    if not raw:
        return None
    fps = float(os.environ.get("POKEMON_FRAME_SINK_FPS", str(GB_CGB_FPS)))
    return FrameSinkConfig(path=Path(raw), fps=fps, enabled=True)


class FrameSink:
    """Wall-clock emitter that repeatedly writes the latest RGB24 frame."""

    def __init__(self, config: FrameSinkConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._latest: bytes | None = None
        self._frame_size = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink: BinaryIO | None = None
        self._fifo_lazy = False
        self.frames_submitted = 0
        self.frames_emitted = 0
        self.frames_dropped = 0

    @property
    def frame_size(self) -> int:
        return self._frame_size

    def start(self) -> None:
        if self._thread is not None:
            return
        self._open_sink()
        self._thread = threading.Thread(target=self._run, name="frame-sink", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._sink is not None:
            try:
                self._sink.close()
            except OSError:
                pass
            self._sink = None

    def submit_rgb24(self, data: bytes) -> None:
        if len(data) != self._frame_size and self._frame_size == 0:
            self._frame_size = len(data)
        elif len(data) != self._frame_size:
            return
        with self._lock:
            self._latest = data
            self.frames_submitted += 1

    def _open_sink(self) -> None:
        path = self._config.path
        path.parent.mkdir(parents=True, exist_ok=True)
        if _is_fifo(path):
            # Open the write end lazily so ffmpeg can attach a reader first (ENXIO otherwise).
            self._fifo_lazy = True
            self._sink = None
        else:
            # Truncate file sinks on each run.
            self._sink = path.open("wb", buffering=0)

    def _ensure_fifo_open(self) -> bool:
        if not self._fifo_lazy or self._sink is not None:
            return self._sink is not None
        try:
            fd = os.open(self._config.path, os.O_WRONLY)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                return False
            raise
        self._sink = os.fdopen(fd, "wb", buffering=0)
        self._sink_fd = fd
        return True

    def _write_frame(self, data: bytes) -> bool:
        if self._fifo_lazy and not self._ensure_fifo_open():
            return False
        sink = self._sink
        if sink is None:
            return False
        fd = getattr(self, "_sink_fd", None)
        if fd is None:
            try:
                sink.write(data)
                return True
            except OSError:
                return False
        offset = 0
        while offset < len(data):
            try:
                wrote = os.write(fd, data[offset:])
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return False
                raise
            if wrote == 0:
                return False
            offset += wrote
        return True

    def _run(self) -> None:
        interval = 1.0 / self._config.fps
        next_at = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_at:
                time.sleep(min(next_at - now, interval))
                continue
            next_at += interval
            with self._lock:
                frame = self._latest
            if frame is None or self._frame_size == 0:
                continue
            if not self._write_frame(frame):
                self.frames_dropped += 1
            else:
                self.frames_emitted += 1


def _is_fifo(path: Path) -> bool:
    try:
        import stat

        return stat.S_ISFIFO(path.stat().st_mode)
    except OSError:
        return False


def write_stream_status(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)