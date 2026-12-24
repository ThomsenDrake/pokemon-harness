"""Hold-last A/V feeder between the harness FIFOs and ffmpeg.

The stream process owns this feeder. It opens the harness RGB/PCM FIFOs
``O_RDWR`` so a harness restart never delivers EOF. A clock thread emits the
newest complete frame (or the last one) at a constant rate, pads audio with
silence, and writes to ffmpeg-facing FIFOs that stay open for the life of
the stream.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import os
import queue
import signal
import stat
import sys
import threading
import time
from pathlib import Path

from env.frame_sink import DEFAULT_SAMPLE_RATE, GB_CGB_FPS

FRAME_WIDTH = 160
FRAME_HEIGHT = 144
FRAME_SIZE = FRAME_WIDTH * FRAME_HEIGHT * 3
BLACK_FRAME = bytes(FRAME_SIZE)
_FIFO_PIPE_SIZE = 262144
_IDLE_RESET_S = 0.25
_MAX_AUDIO_BYTES = DEFAULT_SAMPLE_RATE * 2 * 2  # ~1s stereo s8
ALIVE_TRUE = "1"
ALIVE_FALSE = "0"


def ensure_fifo(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not stat.S_ISFIFO(path.stat().st_mode):
            raise RuntimeError(f"refusing to replace non-FIFO path: {path}")
        return
    os.mkfifo(path, 0o600)


def write_source_alive(path: Path | None, alive: bool) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(ALIVE_TRUE if alive else ALIVE_FALSE, encoding="utf-8")
    os.replace(tmp, path)


def source_is_alive(path: Path | None) -> bool:
    if path is None:
        return True
    try:
        return path.read_text(encoding="utf-8").strip() != ALIVE_FALSE
    except OSError:
        return True


class FifoHold:
    """Keep a FIFO open O_RDWR so readers never see EOF when the writer exits."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fd = -1
        self._buf = bytearray()
        self._last_rx = 0.0

    def open(self) -> None:
        ensure_fifo(self.path)
        fd = os.open(self.path, os.O_RDWR | os.O_NONBLOCK)
        pipe_size_cmd = getattr(fcntl, "F_SETPIPE_SZ", None)
        if pipe_size_cmd is not None:
            try:
                fcntl.fcntl(fd, pipe_size_cmd, _FIFO_PIPE_SIZE)
            except OSError:
                pass
        self.fd = fd
        self._last_rx = time.monotonic()

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = -1

    def drain(self) -> None:
        if self.fd < 0:
            return
        got = False
        while True:
            try:
                chunk = os.read(self.fd, 65536)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise
            if not chunk:
                break
            self._buf.extend(chunk)
            got = True
        now = time.monotonic()
        if got:
            self._last_rx = now
        elif self._buf and (now - self._last_rx) >= _IDLE_RESET_S:
            # Drop a torn packet so the next writer starts on a boundary.
            self._buf.clear()

    def take(self, size: int) -> bytes | None:
        if len(self._buf) < size:
            return None
        packet = bytes(self._buf[:size])
        del self._buf[:size]
        return packet

    def take_upto(self, size: int) -> bytes:
        if size <= 0 or not self._buf:
            return b""
        n = min(size, len(self._buf))
        packet = bytes(self._buf[:n])
        del self._buf[:n]
        return packet

    @property
    def idle_s(self) -> float:
        return time.monotonic() - self._last_rx


class StreamFeeder:
    def __init__(
        self,
        *,
        video_in: Path,
        audio_in: Path | None,
        video_out: Path,
        audio_out: Path | None,
        fps: float,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        alive_path: Path | None = None,
        stale_after_s: float = 0.5,
    ) -> None:
        self.video_in = FifoHold(video_in)
        self.audio_in = FifoHold(audio_in) if audio_in is not None else None
        self.video_out = video_out
        self.audio_out = audio_out
        self.fps = fps
        self.sample_rate = sample_rate
        self.alive_path = alive_path
        self.stale_after_s = stale_after_s
        self.last_frame = BLACK_FRAME
        self.frames_emitted = 0
        self.fresh_frames = 0
        self._pcm_frac = 0.0
        self._stop = threading.Event()
        self._video_out_fd = -1
        self._audio_out_fd = -1

    def start_inputs(self) -> None:
        self.video_in.open()
        if self.audio_in is not None:
            self.audio_in.open()
        write_source_alive(self.alive_path, False)

    def stop(self) -> None:
        self._stop.set()
        self.video_in.close()
        if self.audio_in is not None:
            self.audio_in.close()
        for attr in ("_video_out_fd", "_audio_out_fd"):
            fd = getattr(self, attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, -1)

    def pcm_bytes_for_tick(self) -> int:
        samples = self.sample_rate / self.fps
        self._pcm_frac += samples
        whole = int(self._pcm_frac)
        self._pcm_frac -= whole
        return whole * 2

    def pump_inputs(self) -> bool:
        """Pull complete packets. Return True if a fresh video frame arrived."""
        self.video_in.drain()
        fresh = False
        while True:
            frame = self.video_in.take(FRAME_SIZE)
            if frame is None:
                break
            self.last_frame = frame
            self.fresh_frames += 1
            fresh = True
        if self.audio_in is not None:
            self.audio_in.drain()
            overflow = len(self.audio_in._buf) - _MAX_AUDIO_BYTES
            if overflow > 0:
                del self.audio_in._buf[:overflow]
        alive = self.video_in.idle_s < self.stale_after_s
        write_source_alive(self.alive_path, alive)
        return fresh

    def next_audio_packet(self) -> bytes:
        need = self.pcm_bytes_for_tick()
        if self.audio_in is None:
            return b"\x00" * need
        got = self.audio_in.take_upto(need)
        if len(got) < need:
            got += b"\x00" * (need - len(got))
        return got

    def run(self) -> None:
        self.start_inputs()
        # Video and audio writers run independently so a full pipe on one
        # input cannot stall the other while ffmpeg probes or encodes.
        video_q: queue.Queue[bytes | None] = queue.Queue(maxsize=2)
        audio_q: queue.Queue[bytes | None] = queue.Queue(maxsize=8)
        writer_failed = threading.Event()

        def _writer(path: Path, pending: queue.Queue[bytes | None], attr: str) -> None:
            try:
                fd = _open_fifo_write(path, self._stop)
            except RuntimeError:
                writer_failed.set()
                return
            setattr(self, attr, fd)
            try:
                while not self._stop.is_set():
                    try:
                        packet = pending.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if packet is None:
                        break
                    if not _write_all(fd, packet, self._stop):
                        writer_failed.set()
                        break
            finally:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, attr, -1)

        video_thread = threading.Thread(
            target=_writer,
            args=(self.video_out, video_q, "_video_out_fd"),
            name="feeder-video-out",
            daemon=True,
        )
        video_thread.start()
        audio_thread = None
        if self.audio_out is not None:
            audio_thread = threading.Thread(
                target=_writer,
                args=(self.audio_out, audio_q, "_audio_out_fd"),
                name="feeder-audio-out",
                daemon=True,
            )
            audio_thread.start()
        interval = 1.0 / self.fps
        next_at = time.perf_counter()
        try:
            while not self._stop.is_set() and not writer_failed.is_set():
                now = time.perf_counter()
                if now < next_at:
                    time.sleep(min(next_at - now, interval))
                    continue
                next_at += interval
                if next_at < time.perf_counter() - interval:
                    next_at = time.perf_counter()
                self.pump_inputs()
                _enqueue_latest(video_q, self.last_frame)
                self.frames_emitted += 1
                if self.audio_out is not None:
                    _enqueue_latest(audio_q, self.next_audio_packet())
        finally:
            self._stop.set()
            _enqueue_latest(video_q, None)
            if self.audio_out is not None:
                _enqueue_latest(audio_q, None)
            video_thread.join(timeout=1.0)
            if audio_thread is not None:
                audio_thread.join(timeout=1.0)
            write_source_alive(self.alive_path, False)
            self.stop()


def _open_fifo_write(path: Path, stop: threading.Event) -> int:
    ensure_fifo(path)
    while not stop.is_set():
        try:
            fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ENXIO, errno.ENOENT, errno.EAGAIN, errno.EWOULDBLOCK):
                stop.wait(0.05)
                continue
            raise
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
        pipe_size_cmd = getattr(fcntl, "F_SETPIPE_SZ", None)
        if pipe_size_cmd is not None:
            try:
                fcntl.fcntl(fd, pipe_size_cmd, _FIFO_PIPE_SIZE)
            except OSError:
                pass
        return fd
    raise RuntimeError("feeder stopped before FIFO reader attached")


def _enqueue_latest(pending: queue.Queue[bytes | None], packet: bytes | None) -> None:
    try:
        pending.put_nowait(packet)
        return
    except queue.Full:
        try:
            pending.get_nowait()
        except queue.Empty:
            pass
    try:
        pending.put_nowait(packet)
    except queue.Full:
        pass


def _write_all(fd: int, data: bytes, stop: threading.Event) -> bool:
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        if stop.is_set():
            return False
        try:
            wrote = os.write(fd, view[offset:])
        except BrokenPipeError:
            return False
        except OSError:
            return False
        if wrote <= 0:
            return False
        offset += wrote
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hold-last livestream A/V feeder")
    parser.add_argument("--video-in", required=True)
    parser.add_argument("--audio-in", default="")
    parser.add_argument("--video-out", required=True)
    parser.add_argument("--audio-out", default="")
    parser.add_argument("--fps", type=float, default=float(os.environ.get("POKEMON_STREAM_FEED_FPS", "60")))
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=int(os.environ.get("POKEMON_AUDIO_SAMPLE_RATE", str(DEFAULT_SAMPLE_RATE))),
    )
    parser.add_argument(
        "--alive-path",
        default=os.environ.get("POKEMON_STREAM_SOURCE_ALIVE_PATH", ""),
    )
    args = parser.parse_args(argv)

    feeder = StreamFeeder(
        video_in=Path(args.video_in),
        audio_in=Path(args.audio_in) if str(args.audio_in).strip() else None,
        video_out=Path(args.video_out),
        audio_out=Path(args.audio_out) if str(args.audio_out).strip() else None,
        fps=args.fps if args.fps > 0 else GB_CGB_FPS,
        sample_rate=args.sample_rate,
        alive_path=Path(args.alive_path) if str(args.alive_path).strip() else None,
    )

    def _stop(signum: int, _frame: object) -> None:
        feeder._stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        feeder.run()
    except RuntimeError:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
