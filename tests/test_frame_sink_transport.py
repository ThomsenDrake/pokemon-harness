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
    video_path = tmp_path / "v.rgb"
    audio_fifo = tmp_path / "a.pcm"
    os.mkfifo(audio_fifo)
    sink = FrameSink(
        FrameSinkConfig(
            path=video_path,
            fps=200.0,
            enabled=True,
            audio_path=audio_fifo,
            sample_rate=4800,
        )
    )
    frame = bytes([7] * FRAME_BYTES)
    sink.start()
    try:
        sink.submit_rgb24(frame)
        time.sleep(0.15)
        sink.submit_rgb24(frame)
        time.sleep(0.15)
    finally:
        t0 = time.monotonic()
        sink.stop()
        assert time.monotonic() - t0 < 1.5
    assert video_path.stat().st_size >= FRAME_BYTES
    assert sink.video_writer is not None
    assert sink.video_writer.packets_written >= 1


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