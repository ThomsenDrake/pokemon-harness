"""Optional wall-clock media sinks for live A/V pipelines.

One **clock thread** defines the shared timeline (~59.73 Hz): each period emits one
whole RGB24 frame (hold-last while idle) and one whole signed-8 stereo PCM chunk
(queued game samples first, silence only when the PCM queue is empty). **Per-output
writer threads** own transport: nonblocking FIFO open (``ENXIO`` = no reader yet),
interruptible completion of each packet without tearing, ``EPIPE`` drops the
in-flight remainder so a new reader starts on a packet boundary. The emulator only
updates in-memory buffers; it never waits on I/O.
"""
from __future__ import annotations

import errno
import fcntl
import logging
import os
import queue
import select
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path


GB_CGB_FPS = 59.727500569606
DEFAULT_SAMPLE_RATE = 48_000
# Cap queued PCM from emulation (~2 s stereo s8).
_MAX_PENDING_PCM_BYTES = DEFAULT_SAMPLE_RATE * 2 * 2 * 2
_WRITER_QUEUE_DEPTH = 2
_NO_READER_BACKOFF_S = 0.05
_WRITE_POLL_S = 0.1
_STOP_FLUSH_S = 0.25
# Default Linux pipe capacity is 65536, smaller than one 160x144 RGB24 frame (69120).
# A nonblocking write then leaves a partial frame in the FIFO if the reader pauses.
_FIFO_PIPE_SIZE = 262144
_log = logging.getLogger(__name__)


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
        self._wake_r: int | None = None
        self._wake_w: int | None = None
        self._stop_at = 0.0
        self.packets_written = 0
        self.packets_dropped = 0
        self.packets_shed_held = 0
        self.packets_shed_distinct = 0
        self.packets_shed_held_with_reader = 0
        self.packets_shed_distinct_with_reader = 0
        self.packets_abandoned = 0
        self.bytes_written = 0
        self._last_queued: bytes | None = None
        self._file_opened_once = False

    def start(self) -> None:
        if self._thread is not None:
            return
        if not self._is_fifo:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        wake_r, wake_w = os.pipe()
        os.set_blocking(wake_r, False)
        os.set_blocking(wake_w, False)
        self._wake_r = wake_r
        self._wake_w = wake_w
        self._thread = threading.Thread(target=self._run, name=f"sink-{self._name}", daemon=True)
        self._thread.start()

    def submit(self, packet: bytes, *, wait: bool = True) -> None:
        if not packet:
            return
        if not wait:
            self._submit_nonblocking(packet)
            return
        if self._is_fifo and not self._reader_connected():
            self._submit_nonblocking(packet)
            return
        while not self._stop.is_set():
            try:
                self._queue.put(packet, timeout=0.05)
                self._last_queued = packet
                return
            except queue.Full:
                if self._reader_connected():
                    continue
                self._drop_oldest_queued()

    def try_enqueue(self, packet: bytes) -> bool:
        try:
            self._queue.put_nowait(packet)
            self._last_queued = packet
            return True
        except queue.Full:
            return False

    def _submit_nonblocking(self, packet: bytes) -> None:
        try:
            self._queue.put_nowait(packet)
            self._last_queued = packet
            return
        except queue.Full:
            self._drop_oldest_queued(incoming=packet)
        try:
            self._queue.put_nowait(packet)
            self._last_queued = packet
        except queue.Full:
            self._record_shed(packet, self._last_queued)

    def request_stop(self) -> None:
        if not self._stop.is_set():
            self._stop_at = time.monotonic()
        self._stop.set()
        self._wake()

    def _stopping_expired(self) -> bool:
        return self._stop.is_set() and (time.monotonic() - self._stop_at) >= _STOP_FLUSH_S

    def stop(self) -> None:
        self.request_stop()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            self._drop_oldest_queued()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                _log.warning("sink-%s writer thread still alive after stop", self._name)
            else:
                self._thread = None
        self._close_transport()
        self._close_wake()

    def _reader_connected(self) -> bool:
        if not self._is_fifo:
            return True
        return self._fd is not None

    def _drop_oldest_queued(self, incoming: bytes | None = None) -> None:
        try:
            dropped = self._queue.get_nowait()
        except queue.Empty:
            return
        if dropped is not None:
            self._record_shed(dropped, incoming if incoming is not None else self._last_queued)

    def _record_shed(self, dropped: bytes, kept: bytes | None) -> None:
        self.packets_dropped += 1
        held = kept is not None and dropped == kept
        if held:
            self.packets_shed_held += 1
            if self._reader_connected():
                self.packets_shed_held_with_reader += 1
        else:
            self.packets_shed_distinct += 1
            if self._reader_connected():
                self.packets_shed_distinct_with_reader += 1

    def _wake(self) -> None:
        fd = self._wake_w
        if fd is None:
            return
        try:
            os.write(fd, b"\x00")
        except OSError:
            pass

    def _drain_wake(self) -> None:
        fd = self._wake_r
        if fd is None:
            return
        while True:
            try:
                if not os.read(fd, 64):
                    break
            except BlockingIOError:
                break
            except OSError:
                break

    def _close_wake(self) -> None:
        for attr in ("_wake_r", "_wake_w"):
            fd = getattr(self, attr)
            if fd is None:
                continue
            try:
                os.close(fd)
            except OSError:
                pass
            setattr(self, attr, None)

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

    def _backoff(self) -> None:
        deadline = time.monotonic() + _NO_READER_BACKOFF_S
        while not self._stop.is_set() and time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            wake_r = self._wake_r
            if wake_r is None:
                time.sleep(min(remaining, _NO_READER_BACKOFF_S))
                break
            try:
                ready, _, _ = select.select([wake_r], [], [], max(0.0, remaining))
            except (OSError, ValueError):
                time.sleep(min(remaining, _NO_READER_BACKOFF_S))
                break
            if ready:
                self._drain_wake()
                break

    def _try_open_fifo(self) -> bool:
        if self._fd is not None:
            return True
        fd = os.open(self._path, os.O_WRONLY | os.O_NONBLOCK)
        pipe_size_cmd = getattr(fcntl, "F_SETPIPE_SZ", None)
        if pipe_size_cmd is not None:
            try:
                fcntl.fcntl(fd, pipe_size_cmd, _FIFO_PIPE_SIZE)
            except OSError:
                pass
        self._fd = fd
        return True

    def _reader_gone(self) -> bool:
        fd = self._fd
        if fd is None or not self._is_fifo:
            return False
        poller = select.poll()
        try:
            poller.register(fd, select.POLLOUT | select.POLLERR | select.POLLHUP)
            events = poller.poll(0)
        except (OSError, ValueError):
            return True
        for _poll_fd, ev in events:
            if ev & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
                return True
        return False

    def _drop_if_reader_gone(self) -> None:
        if not self._reader_gone():
            return
        # Closing the writer discards unread FIFO bytes so the next reader starts empty.
        self._close_transport()
        self._drop_inflight()

    def _ensure_file_open(self) -> bool:
        if self._file is not None:
            return True
        mode = "ab" if self._file_opened_once else "wb"
        self._file = self._path.open(mode, buffering=0)
        self._file_opened_once = True
        return True

    def _wait_writable(self, fd: int) -> bool:
        """Return True when fd can accept a write. False means stop or transport loss."""
        wake_r = self._wake_r
        readers = [wake_r] if wake_r is not None else []
        while not self._stopping_expired():
            try:
                readable, writable, _exceptional = select.select(
                    readers, [fd], [], _WRITE_POLL_S
                )
            except (OSError, ValueError):
                self._close_transport()
                return False
            if readable:
                self._drain_wake()
            if writable:
                return True
            if self._stopping_expired():
                return False
        return False

    def _drop_inflight(self) -> None:
        if self._inflight is None:
            return
        self.packets_dropped += 1
        self.packets_abandoned += 1
        self._inflight = None

    def _write_all_fd(self, data: memoryview, offset: int) -> tuple[int, bool]:
        """Returns (new_offset, transport_ok). transport_ok False => reader lost."""
        assert self._fd is not None
        fd = self._fd
        while offset < len(data):
            if self._stopping_expired():
                return offset, False
            if not self._wait_writable(fd):
                return offset, False
            try:
                wrote = os.write(fd, data[offset:])
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                if exc.errno in (errno.EPIPE, errno.ECONNRESET, errno.EBADF):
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
            if self._stopping_expired():
                return offset, False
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
            try:
                opened = self._try_open_fifo()
            except OSError as exc:
                if exc.errno in (errno.ENXIO, errno.ENOENT, errno.EAGAIN, errno.EWOULDBLOCK):
                    return False
                raise
            if not opened:
                return False
            offset, ok = self._write_all_fd(data, offset)
        else:
            if not self._ensure_file_open():
                return False
            offset, ok = self._write_all_file(data, offset)
        if not ok:
            # Reader lost mid-packet. Drop the remainder so the next reader starts aligned.
            self._drop_inflight()
            return False
        if offset >= len(data):
            self.packets_written += 1
            self.bytes_written += len(data)
            self._inflight = None
            return True
        self._inflight = (data, offset)
        return True

    def _run(self) -> None:
        while not self._stopping_expired():
            try:
                self._run_once()
            except Exception:
                _log.exception("sink-%s writer error; closing and retrying", self._name)
                self._close_transport()
                self._drop_inflight()
                self._backoff()
        # Finish the in-flight packet if the reader is still draining; otherwise drop it.
        if self._inflight is not None:
            self._flush_inflight()
        self._drop_inflight()

    def _run_once(self) -> None:
        self._drop_if_reader_gone()
        if self._inflight is not None:
            if not self._flush_inflight():
                self._backoff()
            return
        try:
            packet = self._queue.get(timeout=0.05)
        except queue.Empty:
            return
        if packet is None:
            self.request_stop()
            return
        self._inflight = (memoryview(packet), 0)
        if not self._flush_inflight():
            self._backoff()


class FrameSink:
    """Wall-clock emitter for optional RGB24 video and/or signed-8 stereo PCM."""

    def __init__(self, config: FrameSinkConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._latest: bytes | None = None
        self._frame_size = 0
        self._pending_pcm = bytearray()
        self._audio_sample_accum = 0.0
        self._silence_chunk = b""
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._video_writer: _PacketWriter | None = None
        self._audio_writer: _PacketWriter | None = None
        self._video_backlog: deque[bytes] = deque()
        self._last_video_queued: bytes | None = None
        if config.path is not None:
            self._video_writer = _PacketWriter(
                config.path,
                is_fifo=_is_fifo(config.path),
                name="video",
            )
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
        if self._video_writer is not None:
            self._video_writer.request_stop()
        if self._audio_writer is not None:
            self._audio_writer.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if not self._thread.is_alive():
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
            self.pcm_submitted_bytes += len(data)
            overflow = len(self._pending_pcm) - _MAX_PENDING_PCM_BYTES
            if overflow > 0:
                if overflow % 2:
                    overflow += 1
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
            if len(self._pending_pcm) >= nbytes:
                chunk = bytes(self._pending_pcm[:nbytes])
                del self._pending_pcm[:nbytes]
                return chunk
            if not self._pending_pcm:
                return self._silence_chunk
            chunk = bytes(self._pending_pcm)
            self._pending_pcm.clear()
            return chunk + b"\x00" * (nbytes - len(chunk))

    def _submit_video(self, frame: bytes) -> None:
        writer = self._video_writer
        if writer is None:
            return
        dropped_before = writer.packets_dropped
        self._pump_video_backlog()
        last = self._last_video_queued
        if last is not None and frame == last:
            # Held-frame repeat. Shed it only when the writer is already behind.
            if self._video_backlog or writer._queue.full():
                writer._record_shed(frame, frame)
            elif not writer.try_enqueue(frame):
                writer._record_shed(frame, frame)
        else:
            self._video_backlog.append(frame)
            self._last_video_queued = frame
            self._pump_video_backlog()
        if writer.packets_dropped > dropped_before:
            self.frames_dropped += writer.packets_dropped - dropped_before
        self.frames_emitted = writer.packets_written

    def _pump_video_backlog(self) -> None:
        writer = self._video_writer
        if writer is None:
            return
        while self._video_backlog:
            if not writer.try_enqueue(self._video_backlog[0]):
                return
            self._video_backlog.popleft()

    def _run(self) -> None:
        interval = 1.0 / self._config.fps
        next_at = time.perf_counter()
        while not self._stop.is_set():
            now = time.perf_counter()
            if now < next_at:
                time.sleep(min(next_at - now, interval))
                continue
            next_at += interval
            if self._audio_writer is not None:
                pcm_n = self._pcm_bytes_for_tick()
                pcm = self._take_pcm_emit_buffer(pcm_n)
                # Audio is never dropped while a reader is connected; backpressure the clock.
                self._audio_writer.submit(pcm, wait=True)
                self.pcm_emitted_bytes += len(pcm)
            if self._video_writer is not None:
                with self._lock:
                    frame = self._latest
                if frame is not None and self._frame_size != 0:
                    self._submit_video(frame)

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

    from env.stream_privacy import sanitize_status_payload

    payload = sanitize_status_payload(payload)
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
