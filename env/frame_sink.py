"""Optional wall-clock media sinks for live A/V pipelines.

One **clock thread** defines the shared timeline (~59.73 Hz): each period emits one
whole RGB24 frame (hold-last while idle) and one whole signed-8 stereo PCM chunk
(silence while idle). **Per-output writer threads** own transport: nonblocking FIFO
open (``ENXIO`` = no reader yet), blocking completion of each packet without tearing,
``EPIPE`` closes and lazy-reopens. The emulator only updates in-memory buffers; it
never waits on I/O.
"""
from __future__ import annotations

import errno
import fcntl
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path


GB_CGB_FPS = 59.727500569606
DEFAULT_SAMPLE_RATE = 48_000
# Cap queued PCM from emulation (~2 s stereo s8).
_MAX_PENDING_PCM_BYTES = DEFAULT_SAMPLE_RATE * 2 * 2 * 2
_WRITER_QUEUE_DEPTH = 2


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


class _PacketWriter:
    """Writes whole packets to a file or FIFO on a dedicated thread."""

    def __init__(self, path: Path, *, is_fifo: bool, name: str) -> None:
        self._path = path
        self._is_fifo = is_fifo
        self._name = name
        self._stop = threading.Event()
        self._queue: queue.Queue[bytes | None] = queue.Queue(maxsize=_WRITER_QUEUE_DEPTH)
        self._thread: threading.Thread | None = None
        self._fd: int | None = None
        self._file = None
        self._inflight: tuple[memoryview, int] | None = None
        self.packets_written = 0
        self.packets_dropped = 0
        self.bytes_written = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        if not self._is_fifo:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, name=f"sink-{self._name}", daemon=True)
        self._thread.start()

    def submit(self, packet: bytes) -> None:
        if not packet:
            return
        try:
            self._queue.put_nowait(packet)
            return
        except queue.Full:
            pass
        try:
            self._queue.get_nowait()
            self.packets_dropped += 1
        except queue.Empty:
            pass
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self.packets_dropped += 1

    def stop(self) -> None:
        self._stop.set()
        self._close_transport()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _close_transport(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None

    def _try_open_fifo(self) -> bool:
        if self._fd is not None:
            return True
        try:
            fd = os.open(self._path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ENXIO, errno.ENOENT, errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
        self._fd = fd
        return True

    def _ensure_file_open(self) -> bool:
        if self._file is not None:
            return True
        self._file = self._path.open("wb", buffering=0)
        return True

    def _write_all_fd(self, data: memoryview, offset: int) -> tuple[int, bool]:
        """Returns (new_offset, transport_ok). transport_ok False => EPIPE, reopen."""
        assert self._fd is not None
        while offset < len(data):
            if self._stop.is_set():
                return offset, True
            try:
                wrote = os.write(self._fd, data[offset:])
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    time.sleep(0.002)
                    continue
                if exc.errno == errno.EPIPE:
                    self._close_transport()
                    return offset, False
                raise
            if wrote <= 0:
                self._close_transport()
                return offset, False
            offset += wrote
        return offset, True

    def _write_all_file(self, data: memoryview, offset: int) -> tuple[int, bool]:
        assert self._file is not None
        fd = self._file.fileno()
        while offset < len(data):
            if self._stop.is_set():
                return offset, True
            try:
                wrote = os.write(fd, data[offset:])
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                if exc.errno == errno.EPIPE:
                    self._close_transport()
                    return offset, False
                raise
            if wrote <= 0:
                return offset, False
            offset += wrote
        return offset, True

    def _flush_inflight(self) -> bool:
        if self._inflight is None:
            return True
        data, offset = self._inflight
        if self._is_fifo:
            if not self._try_open_fifo():
                return True
            offset, ok = self._write_all_fd(data, offset)
        else:
            if not self._ensure_file_open():
                return False
            offset, ok = self._write_all_file(data, offset)
        if offset >= len(data):
            self.packets_written += 1
            self.bytes_written += len(data)
            self._inflight = None
            return ok
        self._inflight = (data, offset)
        return ok

    def _run(self) -> None:
        while not self._stop.is_set():
            if self._inflight is not None:
                if not self._flush_inflight():
                    time.sleep(0.01)
                continue
            try:
                packet = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if packet is None:
                break
            self._inflight = (memoryview(packet), 0)
            while self._inflight is not None and not self._stop.is_set():
                if not self._flush_inflight():
                    time.sleep(0.01)
        while self._inflight is not None and not self._stop.is_set():
            if not self._flush_inflight():
                break


class FrameSink:
    """Wall-clock emitter for optional RGB24 video and/or signed-8 stereo PCM."""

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
        self._video_writer: _PacketWriter | None = None
        self._audio_writer: _PacketWriter | None = None
        if config.path is not None:
            self._video_writer = _PacketWriter(config.path, is_fifo=_is_fifo(config.path), name="video")
        if config.audio_path is not None:
            self._audio_writer = _PacketWriter(
                config.audio_path,
                is_fifo=_is_fifo(config.audio_path),
                name="audio",
            )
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
        if self._video_writer is not None:
            self._video_writer.start()
        if self._audio_writer is not None:
            self._audio_writer.start()
        self._thread = threading.Thread(target=self._run, name="frame-sink-clock", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._video_writer is not None:
            self._video_writer.stop()
        if self._audio_writer is not None:
            self._audio_writer.stop()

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
            if self._video_writer is not None:
                with self._lock:
                    frame = self._latest
                if frame is not None and self._frame_size != 0:
                    dropped_before = self._video_writer.packets_dropped
                    self._video_writer.submit(frame)
                    if self._video_writer.packets_dropped > dropped_before:
                        self.frames_dropped += self._video_writer.packets_dropped - dropped_before
                    self.frames_emitted = self._video_writer.packets_written
            if self._audio_writer is not None:
                pcm_n = self._pcm_bytes_for_tick()
                pcm = self._take_pcm_emit_buffer(pcm_n)
                self._audio_writer.submit(pcm)
                self.pcm_emitted_bytes += len(pcm)

    @property
    def video_writer(self) -> _PacketWriter | None:
        return self._video_writer

    @property
    def audio_writer(self) -> _PacketWriter | None:
        return self._audio_writer


def _is_fifo(path: Path) -> bool:
    try:
        import stat

        return stat.S_ISFIFO(path.stat().st_mode)
    except OSError:
        return False


def write_stream_status(path: Path | None, payload: dict) -> None:
    """Atomically replace ``path`` with JSON (temp file + fsync + rename)."""
    if path is None:
        return
    import json
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, separators=(",", ":")))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise