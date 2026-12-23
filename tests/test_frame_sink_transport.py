"""Transport robustness for wall-clock frame/audio sinks."""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from env.emulator import SCREEN_HEIGHT, SCREEN_WIDTH
from env.frame_sink import FrameSink, FrameSinkConfig, _PacketWriter

FRAME_BYTES = SCREEN_WIDTH * SCREEN_HEIGHT * 3
ROOT = Path(__file__).resolve().parents[1]


def _make_small_pipe() -> tuple[int, int]:
    read_fd, write_fd = os.pipe()
    try:
        fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, 4096)
    except OSError:
        pass
    fl = fcntl.fcntl(write_fd, fcntl.F_GETFL)
    fcntl.fcntl(write_fd, fcntl.F_SETFL, fl | os.O_NONBLOCK)
    return read_fd, write_fd


def test_slow_reader_keeps_frame_alignment() -> None:
    read_fd, write_fd = _make_small_pipe()
    collected = bytearray()
    stop_read = threading.Event()

    def reader() -> None:
        while not stop_read.is_set():
            try:
                chunk = os.read(read_fd, 400)
            except BlockingIOError:
                time.sleep(0.001)
                continue
            if not chunk:
                break
            collected.extend(chunk)

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    writer = _PacketWriter(Path("/dev/null"), is_fifo=True, name="v")
    writer._fd = os.dup(write_fd)
    flags = fcntl.fcntl(writer._fd, fcntl.F_GETFL)
    fcntl.fcntl(writer._fd, fcntl.F_SETFL, flags & ~os.O_NONBLOCK)
    writer.start()
    try:
        for i in range(6):
            writer.submit(bytes([i + 1]) * FRAME_BYTES)
        deadline = time.monotonic() + 10.0
        while writer.packets_written < 6 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        writer.stop()
        stop_read.set()
        os.close(write_fd)
        os.close(read_fd)
        t.join(timeout=2.0)

    assert writer.packets_written >= 2
    assert len(collected) % FRAME_BYTES == 0
    assert len(collected) >= FRAME_BYTES * writer.packets_written - FRAME_BYTES


def test_video_continues_without_audio_reader(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    audio_fifo = tmp_path / "a.pcm"
    os.mkfifo(video_fifo)
    os.mkfifo(audio_fifo)
    collected = bytearray()
    stop_read = threading.Event()
    reader_ready = threading.Event()

    def reader() -> None:
        fd = os.open(video_fifo, os.O_RDONLY)
        reader_ready.set()
        try:
            while not stop_read.is_set():
                chunk = os.read(fd, FRAME_BYTES)
                if not chunk:
                    break
                collected.extend(chunk)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(
        FrameSinkConfig(
            path=video_fifo,
            fps=60.0,
            enabled=True,
            audio_path=audio_fifo,
            sample_rate=4800,
        )
    )
    frame = bytes([7] * FRAME_BYTES)
    sink.start()
    reader_ready.wait(timeout=2.0)
    try:
        sink.submit_rgb24(frame)
        time.sleep(0.5)
    finally:
        t0 = time.monotonic()
        sink.stop()
        stop_read.set()
        thread.join(timeout=2.0)
        assert time.monotonic() - t0 < 1.5
    frames = len(collected) // FRAME_BYTES
    assert frames >= 20, f"video cadence collapsed without an audio reader: {frames} frames in 0.5s"
    assert sink.video_writer is not None
    assert sink.video_writer.packets_written >= 20


def test_audio_reader_detach_and_reattach(tmp_path: Path) -> None:
    video_path = tmp_path / "v.rgb"
    audio_fifo = tmp_path / "a.fifo"
    os.mkfifo(audio_fifo)
    sink = FrameSink(
        FrameSinkConfig(path=video_path, fps=80.0, enabled=True, audio_path=audio_fifo, sample_rate=4800)
    )
    frame = bytes([3] * FRAME_BYTES)
    audio_chunks: list[bytes] = []

    def read_audio_once() -> bytes:
        with open(audio_fifo, "rb") as handle:
            return handle.read(8000)

    sink.start()
    try:
        sink.submit_rgb24(frame)
        reader1 = threading.Thread(target=lambda: audio_chunks.append(read_audio_once()), daemon=True)
        reader1.start()
        time.sleep(0.2)
        sink.submit_rgb24(frame)
        reader1.join(timeout=2.0)
        time.sleep(0.1)
        reader2 = threading.Thread(target=lambda: audio_chunks.append(read_audio_once()), daemon=True)
        reader2.start()
        sink.submit_rgb24(frame)
        time.sleep(0.25)
        reader2.join(timeout=2.0)
    finally:
        sink.stop()
    assert video_path.stat().st_size >= FRAME_BYTES
    assert sum(len(c) for c in audio_chunks) > 0
    assert sink.video_writer is not None
    assert sink.video_writer.packets_written >= 2


def test_dual_fifo_stream_preview_starts(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    audio_fifo = tmp_path / "a.pcm.fifo"
    out_mp4 = tmp_path / "out.mp4"
    os.mkfifo(video_fifo)
    os.mkfifo(audio_fifo)
    env = {
        **os.environ,
        "POKEMON_AUDIO_SINK": str(audio_fifo),
        "POKEMON_STREAM_DURATION": "3",
    }
    preview = str(ROOT / "scripts" / "stream_preview.sh")
    ffmpeg = subprocess.Popen([preview, str(video_fifo), str(out_mp4)], env=env)
    time.sleep(0.3)
    sink = FrameSink(
        FrameSinkConfig(
            path=video_fifo,
            fps=30.0,
            enabled=True,
            audio_path=audio_fifo,
            sample_rate=4800,
        )
    )
    frame = bytes([5] * FRAME_BYTES)
    sink.start()
    try:
        sink.submit_rgb24(frame)
        time.sleep(3.2)
    finally:
        sink.stop()
    time.sleep(0.3)
    if ffmpeg.poll() is None:
        ffmpeg.send_signal(signal.SIGINT)
        ffmpeg.wait(timeout=10)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-hide_banner", "-show_streams", str(out_mp4)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "h264" in probe.stdout
    assert "aac" in probe.stdout


def test_stop_returns_promptly_with_no_fifo_reader(tmp_path: Path) -> None:
    fifo = tmp_path / "blocked.fifo"
    os.mkfifo(fifo)
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=100.0, enabled=True))
    sink.start()
    sink.submit_rgb24(bytes([0] * FRAME_BYTES))
    time.sleep(0.05)
    t0 = time.monotonic()
    sink.stop()
    assert time.monotonic() - t0 < 2.5


def _open_fifo_reader(path: Path) -> int:
    return os.open(path, os.O_RDONLY)


def test_idle_clock_drains_queued_pcm_instead_of_silence(tmp_path: Path) -> None:
    audio_fifo = tmp_path / "idle.pcm.fifo"
    os.mkfifo(audio_fifo)
    collected = bytearray()
    stop_read = threading.Event()
    reader_ready = threading.Event()

    def reader() -> None:
        fd = _open_fifo_reader(audio_fifo)
        reader_ready.set()
        try:
            while not stop_read.is_set():
                try:
                    chunk = os.read(fd, 4096)
                except BlockingIOError:
                    time.sleep(0.001)
                    continue
                if not chunk:
                    break
                collected.extend(chunk)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(
        FrameSinkConfig(path=None, fps=50.0, enabled=True, audio_path=audio_fifo, sample_rate=1000)
    )
    sink.start()
    reader_ready.wait(timeout=2.0)
    burst = b"\x11\x22" * 200
    try:
        sink.submit_pcm_s8(burst)
        # Several wall-clock ticks with no new PCM. Leftover burst samples must keep draining.
        time.sleep(0.25)
    finally:
        sink.stop()
        stop_read.set()
        thread.join(timeout=2.0)
    nonzero = sum(1 for b in collected if b != 0)
    assert nonzero >= 300, f"queued PCM was discarded on idle ticks; nonzero={nonzero}"


def test_slow_audio_reader_does_not_drop_packets(tmp_path: Path) -> None:
    audio_fifo = tmp_path / "slow.pcm.fifo"
    os.mkfifo(audio_fifo)
    stop_read = threading.Event()

    def reader() -> None:
        fd = _open_fifo_reader(audio_fifo)
        try:
            try:
                fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, 4096)
            except OSError:
                pass
            while not stop_read.is_set():
                chunk = os.read(fd, 32)
                if not chunk:
                    break
                time.sleep(0.02)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(
        FrameSinkConfig(path=None, fps=150.0, enabled=True, audio_path=audio_fifo, sample_rate=48000)
    )
    sink.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            sink.submit_pcm_s8(b"\x07\x08" * 200)
            time.sleep(0.004)
        assert sink.audio_writer is not None
        assert sink.audio_writer.packets_dropped == 0
        assert sink.audio_writer.packets_written >= 1
    finally:
        sink.stop()
        stop_read.set()
        thread.join(timeout=2.0)


def test_reconnect_after_partial_frame_starts_aligned(tmp_path: Path) -> None:
    video_fifo = tmp_path / "partial.rgb.fifo"
    os.mkfifo(video_fifo)
    first = bytearray()

    def partial_reader() -> None:
        fd = _open_fifo_reader(video_fifo)
        try:
            while len(first) < 1000:
                chunk = os.read(fd, 1000 - len(first))
                if not chunk:
                    break
                first.extend(chunk)
        finally:
            os.close(fd)

    first_thread = threading.Thread(target=partial_reader, daemon=True)
    first_thread.start()
    writer = _PacketWriter(video_fifo, is_fifo=True, name="v")
    writer.start()
    writer.submit(bytes([0xAB]) * FRAME_BYTES)
    first_thread.join(timeout=2.0)
    time.sleep(0.15)
    assert len(first) == 1000

    second = bytearray()
    second_ready = threading.Event()

    def full_reader() -> None:
        fd = _open_fifo_reader(video_fifo)
        second_ready.set()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and len(second) < FRAME_BYTES:
                chunk = os.read(fd, FRAME_BYTES - len(second))
                if not chunk:
                    break
                second.extend(chunk)
        finally:
            os.close(fd)

    second_thread = threading.Thread(target=full_reader, daemon=True)
    second_thread.start()
    second_ready.wait(timeout=2.0)
    writer.submit(bytes([0xCD]) * FRAME_BYTES)
    second_thread.join(timeout=2.0)
    writer.stop()
    assert len(second) >= FRAME_BYTES
    frame = bytes(second[:FRAME_BYTES])
    assert frame == bytes([0xCD]) * FRAME_BYTES


def test_stop_unblocks_writer_stuck_on_full_pipe(tmp_path: Path) -> None:
    fifo = tmp_path / "stuck.fifo"
    os.mkfifo(fifo)
    hold = threading.Event()
    opened = threading.Event()

    def stuck_reader() -> None:
        fd = _open_fifo_reader(fifo)
        opened.set()
        hold.wait(timeout=10.0)
        os.close(fd)

    thread = threading.Thread(target=stuck_reader, daemon=True)
    thread.start()
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=60.0, enabled=True))
    sink.start()
    opened.wait(timeout=2.0)
    sink.submit_rgb24(bytes([1] * FRAME_BYTES))
    time.sleep(0.3)
    writer_thread = sink.video_writer._thread if sink.video_writer is not None else None
    t0 = time.monotonic()
    sink.stop()
    elapsed = time.monotonic() - t0
    hold.set()
    thread.join(timeout=2.0)
    assert elapsed < 1.0, f"stop() took {elapsed:.3f}s with a stuck reader"
    assert writer_thread is not None
    assert not writer_thread.is_alive()


def test_no_reader_writer_does_not_busy_loop(tmp_path: Path) -> None:
    fifo = tmp_path / "noreader.fifo"
    os.mkfifo(fifo)
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=60.0, enabled=True))
    sink.start()
    sink.submit_rgb24(bytes([2] * FRAME_BYTES))
    time.sleep(0.1)
    assert sink.video_writer is not None
    writer_thread = sink.video_writer._thread
    assert writer_thread is not None
    tid = writer_thread.native_id
    assert tid is not None

    def cpu_ticks(native_id: int) -> int:
        stat = Path(f"/proc/self/task/{native_id}/stat").read_text().split()
        return int(stat[13]) + int(stat[14])

    ticks0 = cpu_ticks(tid)
    t0 = time.monotonic()
    time.sleep(0.5)
    ticks1 = cpu_ticks(tid)
    elapsed = time.monotonic() - t0
    cpu_s = (ticks1 - ticks0) / os.sysconf("SC_CLK_TCK")
    sink.stop()
    pct = 100.0 * cpu_s / elapsed
    assert pct < 25.0, f"writer CPU {pct:.1f}% with no FIFO reader"


def test_unexpected_open_error_does_not_kill_writer(tmp_path: Path) -> None:
    bad = tmp_path / "not_a_fifo"
    bad.mkdir()
    writer = _PacketWriter(bad, is_fifo=True, name="bad")
    writer.start()
    try:
        writer.submit(b"\x00" * 64)
        time.sleep(0.25)
        assert writer._thread is not None
        assert writer._thread.is_alive()
    finally:
        writer.stop()


def test_backpressure_sheds_only_held_frame_repeats(tmp_path: Path) -> None:
    fifo = tmp_path / "held.rgb.fifo"
    os.mkfifo(fifo)
    collected = bytearray()
    stop_read = threading.Event()
    reader_ready = threading.Event()

    def reader() -> None:
        fd = _open_fifo_reader(fifo)
        reader_ready.set()
        try:
            try:
                fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, 4096)
            except OSError:
                pass
            while not stop_read.is_set():
                chunk = os.read(fd, 2048)
                if not chunk:
                    break
                collected.extend(chunk)
                time.sleep(0.002)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=80.0, enabled=True))
    sink.start()
    reader_ready.wait(timeout=2.0)
    distinct = [bytes([i + 1]) * FRAME_BYTES for i in range(6)]
    try:
        sink.submit_rgb24(bytes([9]) * FRAME_BYTES)
        time.sleep(0.2)
        for frame in distinct:
            sink.submit_rgb24(frame)
            time.sleep(0.05)
        time.sleep(0.3)
        assert sink.video_writer is not None
        assert sink.video_writer.packets_shed_distinct == 0
        assert sink.video_writer.packets_shed_distinct_with_reader == 0
        assert sink.video_writer.packets_shed_held_with_reader >= 1
    finally:
        sink.stop()
        stop_read.set()
        thread.join(timeout=2.0)
    seen = {
        bytes(collected[i : i + FRAME_BYTES])
        for i in range(0, len(collected) - FRAME_BYTES + 1, FRAME_BYTES)
    }
    for frame in distinct:
        assert frame in seen


def test_fast_reader_does_not_shed_distinct_frames(tmp_path: Path) -> None:
    fifo = tmp_path / "fast.rgb.fifo"
    os.mkfifo(fifo)
    collected = bytearray()
    stop_read = threading.Event()
    reader_ready = threading.Event()

    def reader() -> None:
        fd = _open_fifo_reader(fifo)
        reader_ready.set()
        try:
            while not stop_read.is_set():
                chunk = os.read(fd, FRAME_BYTES)
                if not chunk:
                    break
                collected.extend(chunk)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=60.0, enabled=True))
    sink.start()
    reader_ready.wait(timeout=2.0)
    distinct = [bytes([i + 1]) * FRAME_BYTES for i in range(8)]
    try:
        for frame in distinct:
            sink.submit_rgb24(frame)
            time.sleep(0.04)
        time.sleep(0.2)
        assert sink.video_writer is not None
        assert sink.video_writer.packets_shed_distinct == 0
        assert sink.video_writer.packets_shed_distinct_with_reader == 0
    finally:
        sink.stop()
        stop_read.set()
        thread.join(timeout=2.0)
    seen = {
        bytes(collected[i : i + FRAME_BYTES])
        for i in range(0, len(collected) - FRAME_BYTES + 1, FRAME_BYTES)
    }
    for frame in distinct:
        assert frame in seen


def test_no_reader_does_not_shed_distinct_frames(tmp_path: Path) -> None:
    fifo = tmp_path / "noreader-distinct.fifo"
    os.mkfifo(fifo)
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=80.0, enabled=True))
    sink.start()
    distinct = [bytes([i + 11]) * FRAME_BYTES for i in range(5)]
    try:
        for frame in distinct:
            sink.submit_rgb24(frame)
            time.sleep(0.05)
        time.sleep(0.15)
        assert sink.video_writer is not None
        assert sink.video_writer.packets_shed_distinct == 0
    finally:
        sink.stop()


def test_fifo_open_succeeds_without_f_setpipe_sz(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "nopipe.fifo"
    os.mkfifo(fifo)
    monkeypatch.delattr("env.frame_sink.fcntl.F_SETPIPE_SZ", raising=False)
    reader_ready = threading.Event()
    got = bytearray()

    def reader() -> None:
        fd = _open_fifo_reader(fifo)
        reader_ready.set()
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and len(got) < FRAME_BYTES:
                chunk = os.read(fd, FRAME_BYTES - len(got))
                if not chunk:
                    break
                got.extend(chunk)
        finally:
            os.close(fd)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=30.0, enabled=True))
    sink.start()
    reader_ready.wait(timeout=2.0)
    try:
        sink.submit_rgb24(bytes([4]) * FRAME_BYTES)
        thread.join(timeout=2.0)
    finally:
        sink.stop()
    assert len(got) >= FRAME_BYTES
    assert sink.video_writer is not None
    assert sink.video_writer._thread is None or sink.video_writer._thread.is_alive() is False


def test_file_sink_retry_does_not_truncate_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = tmp_path / "capture.rgb"
    sink = FrameSink(FrameSinkConfig(path=out, fps=40.0, enabled=True))
    sink.start()
    first = bytes([3]) * FRAME_BYTES
    later = bytes([8]) * FRAME_BYTES
    sink.submit_rgb24(first)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and (not out.exists() or out.stat().st_size < FRAME_BYTES):
        time.sleep(0.02)
    sink.submit_rgb24(later)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and out.stat().st_size < FRAME_BYTES * 3:
        time.sleep(0.02)
    assert out.stat().st_size >= FRAME_BYTES * 3
    prefix = out.read_bytes()
    assert prefix.startswith(first)
    real_write = os.write
    failed = {"done": False}

    def flaky_write(fd: int, data: bytes) -> int:
        if not failed["done"] and sink.video_writer is not None and sink.video_writer._file is not None:
            if fd == sink.video_writer._file.fileno():
                failed["done"] = True
                raise OSError(28, "No space left on device")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", flaky_write)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and not failed["done"]:
        time.sleep(0.02)
    assert failed["done"]
    time.sleep(0.2)
    monkeypatch.setattr(os, "write", real_write)
    time.sleep(0.15)
    sink.stop()
    after = out.read_bytes()
    assert after.startswith(first)
    assert after.startswith(prefix)
    assert len(after) >= len(prefix)
