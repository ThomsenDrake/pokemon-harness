"""Optional wall-clock media sinks for live A/V pipelines.

When ``POKEMON_FRAME_SINK`` and/or ``POKEMON_AUDIO_SINK`` is set, a background
thread emits at a fixed wall-clock rate (default ~59.73 Hz). Video **holds the
last RGB24 frame** while the emulator is idle; audio **emits silence** in those
periods. A fractional sample accumulator keeps PCM aligned with the video cadence
over long runs. The emulator only updates in-memory buffers on ``tick()``; it
never blocks on I/O.

If no FIFO reader is connected yet, output is skipped (lazy open). The sink
thread may block on ``write()`` when ffmpeg is slow; the emulator never waits on
I/O. Each video frame and each audio period is written atomically (dropped if
the pipe returns ``EAGAIN`` before completion).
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


DEFAULT_SAMPLE_RATE = 48_000
# Cap queued PCM (~2 s stereo s8) so a fast max-speed burst cannot grow without bound.
_MAX_PENDING_PCM_BYTES = DEFAULT_SAMPLE_RATE * 2 * 2 * 2


@dataclass(frozen=True)
class FrameSinkConfig:
    path: Path | None
    fps: float
    enabled: bool
    audio_path: Path | None = None
    sample_rate: int = DEFAULT_SAMPLE_RATE


def frame_sink_config_from_env() -> FrameSinkConfig | None:
    video = os.environ.get("POKEMON_FRAME_SINK", "").strip()
    audio = os.environ.get("POKEMON_AUDIO_SINK", "").strip()
    if not video and not audio:
        return None
    fps = float(os.environ.get("POKEMON_FRAME_SINK_FPS", str(GB_CGB_FPS)))
    sample_rate = int(os.environ.get("POKEMON_AUDIO_SAMPLE_RATE", str(DEFAULT_SAMPLE_RATE)))
    return FrameSinkConfig(
        path=Path(video) if video else None,
        fps=fps,
        enabled=True,
        audio_path=Path(audio) if audio else None,
        sample_rate=sample_rate,
    )


class FrameSink:
    """Wall-clock emitter for optional RGB24 video and/or signed 8-bit stereo PCM."""

    def __init__(self, config: FrameSinkConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._latest: bytes | None = None
        self._frame_size = 0
        self._pending_pcm = bytearray()
        self._pcm_fed_since_emit = False
        self._audio_sample_accum = 0.0
        self._silence_chunk = b""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sink: BinaryIO | None = None
        self._fifo_lazy = False
        self._audio_sink: BinaryIO | None = None
        self._audio_fifo_lazy = False
        self.frames_submitted = 0
        self.frames_emitted = 0
        self.frames_dropped = 0
        self.pcm_submitted_bytes = 0
        self.pcm_emitted_bytes = 0
        self.pcm_dropped_bytes = 0

    @property
    def frame_size(self) -> int:
        return self._frame_size

    def start(self) -> None:
        if self._thread is not None:
            return
        if self._config.path is not None:
            self._open_video_sink()
        if self._config.audio_path is not None:
            self._open_audio_sink()
        self._thread = threading.Thread(target=self._run, name="frame-sink", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        for attr, clear_fd in (("_sink", "_sink_fd"), ("_audio_sink", "_audio_sink_fd")):
            sink = getattr(self, attr, None)
            if sink is not None:
                try:
                    sink.close()
                except OSError:
                    pass
                setattr(self, attr, None)
            if hasattr(self, clear_fd):
                delattr(self, clear_fd)

    def submit_rgb24(self, data: bytes) -> None:
        if self._config.path is None:
            return
        if len(data) != self._frame_size and self._frame_size == 0:
            self._frame_size = len(data)
        elif len(data) != self._frame_size:
            return
        with self._lock:
            self._latest = data
            self.frames_submitted += 1

    def submit_pcm_s8(self, data: bytes) -> None:
        """Append interleaved stereo signed-8 PCM from one emulated frame."""
        if self._config.audio_path is None or not data:
            return
        with self._lock:
            self._pending_pcm.extend(data)
            self._pcm_fed_since_emit = True
            self.pcm_submitted_bytes += len(data)
            overflow = len(self._pending_pcm) - _MAX_PENDING_PCM_BYTES
            if overflow > 0:
                del self._pending_pcm[:overflow]
                self.pcm_dropped_bytes += overflow

    def _open_video_sink(self) -> None:
        path = self._config.path
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        if _is_fifo(path):
            self._fifo_lazy = True
            self._sink = None
        else:
            self._sink = path.open("wb", buffering=0)

    def _open_audio_sink(self) -> None:
        path = self._config.audio_path
        assert path is not None
        path.parent.mkdir(parents=True, exist_ok=True)
        if _is_fifo(path):
            self._audio_fifo_lazy = True
            self._audio_sink = None
        else:
            self._audio_sink = path.open("wb", buffering=0)

    def _ensure_fifo_open(self, *, video: bool) -> bool:
        if video:
            if not self._fifo_lazy or self._sink is not None:
                return self._sink is not None
            path = self._config.path
            fd_attr = "_sink_fd"
            sink_attr = "_sink"
            lazy = self._fifo_lazy
        else:
            if not self._audio_fifo_lazy or self._audio_sink is not None:
                return self._audio_sink is not None
            path = self._config.audio_path
            fd_attr = "_audio_sink_fd"
            sink_attr = "_audio_sink"
            lazy = self._audio_fifo_lazy
        assert path is not None
        if not lazy:
            return getattr(self, sink_attr) is not None
        try:
            fd = os.open(path, os.O_WRONLY)
        except OSError as exc:
            if exc.errno == errno.ENXIO:
                return False
            raise
        setattr(self, fd_attr, fd)
        setattr(self, sink_attr, os.fdopen(fd, "wb", buffering=0))
        return True

    def _write_blob(self, data: bytes, *, video: bool) -> bool:
        if video:
            if self._fifo_lazy and not self._ensure_fifo_open(video=True):
                return False
            sink = self._sink
            fd = getattr(self, "_sink_fd", None)
        else:
            if self._audio_fifo_lazy and not self._ensure_fifo_open(video=False):
                return False
            sink = self._audio_sink
            fd = getattr(self, "_audio_sink_fd", None)
        if sink is None:
            return False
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

    def _pcm_bytes_for_tick(self) -> int:
        self._audio_sample_accum += self._config.sample_rate / self._config.fps
        stereo_frames = int(self._audio_sample_accum)
        self._audio_sample_accum -= stereo_frames
        return stereo_frames * 2

    def _take_pcm_emit_buffer(self, nbytes: int) -> bytes:
        if nbytes <= 0:
            return b""
        if len(self._silence_chunk) != nbytes:
            self._silence_chunk = b"\x00" * nbytes
        with self._lock:
            if not self._pcm_fed_since_emit:
                self._pending_pcm.clear()
                return self._silence_chunk
            self._pcm_fed_since_emit = False
            if len(self._pending_pcm) >= nbytes:
                chunk = bytes(self._pending_pcm[:nbytes])
                del self._pending_pcm[:nbytes]
                return chunk
            if not self._pending_pcm:
                return self._silence_chunk
            chunk = bytes(self._pending_pcm)
            self._pending_pcm.clear()
            return chunk + b"\x00" * (nbytes - len(chunk))

    def _run(self) -> None:
        interval = 1.0 / self._config.fps
        next_at = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_at:
                time.sleep(min(next_at - now, interval))
                continue
            next_at += interval
            if self._config.path is not None:
                with self._lock:
                    frame = self._latest
                if frame is not None and self._frame_size != 0:
                    if not self._write_blob(frame, video=True):
                        self.frames_dropped += 1
                    else:
                        self.frames_emitted += 1
            if self._config.audio_path is not None:
                pcm_n = self._pcm_bytes_for_tick()
                pcm = self._take_pcm_emit_buffer(pcm_n)
                if not self._write_blob(pcm, video=False):
                    self.pcm_dropped_bytes += len(pcm)
                else:
                    self.pcm_emitted_bytes += len(pcm)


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