from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from env.stream_feeder import FRAME_SIZE, StreamFeeder, ensure_fifo

ROOT = Path(__file__).resolve().parents[1]


def _solid(color: tuple[int, int, int]) -> bytes:
    return bytes(color) * (FRAME_SIZE // 3)


def test_feeder_holds_last_frame_when_writer_disappears_and_resumes(tmp_path: Path) -> None:
    video_in = tmp_path / "in.rgb.fifo"
    audio_in = tmp_path / "in.pcm.fifo"
    video_out = tmp_path / "out.rgb.fifo"
    audio_out = tmp_path / "out.pcm.fifo"
    alive = tmp_path / "source_alive"
    for path in (video_in, audio_in, video_out, audio_out):
        ensure_fifo(path)

    feeder = StreamFeeder(
        video_in=video_in,
        audio_in=audio_in,
        video_out=video_out,
        audio_out=audio_out,
        fps=30.0,
        sample_rate=4800,
        alive_path=alive,
        stale_after_s=0.2,
    )
    thread = threading.Thread(target=feeder.run, name="feeder", daemon=True)
    thread.start()

    received: list[bytes] = []
    stop_reader = threading.Event()

    def _reader() -> None:
        fd = os.open(video_out, os.O_RDONLY)
        audio_fd = os.open(audio_out, os.O_RDONLY)
        try:
            os.set_blocking(audio_fd, False)
            while not stop_reader.is_set():
                buf = bytearray()
                while len(buf) < FRAME_SIZE and not stop_reader.is_set():
                    chunk = os.read(fd, FRAME_SIZE - len(buf))
                    if not chunk:
                        return
                    buf.extend(chunk)
                if len(buf) == FRAME_SIZE:
                    received.append(bytes(buf))
                try:
                    os.read(audio_fd, 4096)
                except BlockingIOError:
                    pass
        finally:
            os.close(fd)
            os.close(audio_fd)

    reader = threading.Thread(target=_reader, name="reader", daemon=True)
    reader.start()

    blue = _solid((0, 0, 255))
    green = _solid((0, 255, 0))
    writer = os.open(video_in, os.O_WRONLY)
    audio_writer = os.open(audio_in, os.O_WRONLY)
    try:
        os.write(writer, blue)
        os.write(audio_writer, b"\x10\x10" * 160)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(frame == blue for frame in received):
            os.write(writer, blue)
            time.sleep(0.03)
        assert any(frame == blue for frame in received), "feeder never emitted the live frame"
    finally:
        os.close(writer)
        os.close(audio_writer)

    gap_start = len(received)
    time.sleep(0.8)
    gap_frames = received[gap_start:]
    assert len(gap_frames) >= 15, f"feeder stalled after writer exit: {len(gap_frames)} frames"
    assert all(frame == blue for frame in gap_frames[-10:])
    assert alive.read_text(encoding="utf-8").strip() == "0"

    writer = os.open(video_in, os.O_WRONLY)
    try:
        resume_at = len(received)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and not any(frame == green for frame in received[resume_at:]):
            os.write(writer, green)
            time.sleep(0.03)
        assert any(frame == green for frame in received[resume_at:]), "feeder did not resume after writer returned"
        assert alive.read_text(encoding="utf-8").strip() == "1"
    finally:
        os.close(writer)
        stop_reader.set()
        feeder._stop.set()
        thread.join(timeout=2)
        reader.join(timeout=2)


def test_compose_file_output_survives_producer_restart(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    audio_fifo = tmp_path / "a.pcm.fifo"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "restart.mp4"
    os.mkfifo(video_fifo)
    os.mkfifo(audio_fifo)
    os.mkfifo(overlay_fifo)
    status_path.write_text(
        '{"location":"Pallet Town","action":"wait","reasoning":"hold"}',
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "POKEMON_AUDIO_SINK": str(audio_fifo),
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_DURATION": "6",
        "POKEMON_STREAM_HOLD_LAST": "1",
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "60",
        "POKEMON_AUDIO_SAMPLE_RATE": "4800",
        "TMPDIR": str(tmp_path),
    }
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_fifo), str(out_mp4)],
        env=env,
        start_new_session=True,
    )
    frame = bytes([40, 80, 160] * 160 * 144)

    def _pump(seconds: float) -> None:
        writer = os.open(video_fifo, os.O_WRONLY)
        audio = os.open(audio_fifo, os.O_WRONLY)
        deadline = time.monotonic() + seconds
        try:
            while time.monotonic() < deadline:
                os.write(writer, frame)
                os.write(audio, b"\x10\x10" * 40)
                time.sleep(1 / 60)
        finally:
            os.close(writer)
            os.close(audio)

    try:
        time.sleep(0.4)
        _pump(1.5)
        time.sleep(1.5)
        _pump(1.5)
        rc = proc.wait(timeout=12)
    except Exception:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        raise
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate,nb_frames",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "json",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = __import__("json").loads(probe.stdout)
    stream = payload["streams"][0]
    rate = stream["avg_frame_rate"]
    num, den = rate.split("/")
    fps = float(num) / float(den)
    assert abs(fps - 60.0) < 0.4
    times = [float(frame["pts_time"]) for frame in payload["frames"] if "pts_time" in frame]
    assert len(times) >= 300
    deltas = [b - a for a, b in zip(times, times[1:])]
    assert deltas
    assert max(deltas) < 0.04
    assert min(deltas) > 0.01


def test_feeder_keeps_audio_flowing_when_video_pipe_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_in = tmp_path / "in.rgb.fifo"
    audio_in = tmp_path / "in.pcm.fifo"
    video_out = tmp_path / "out.rgb.fifo"
    audio_out = tmp_path / "out.pcm.fifo"
    for path in (video_in, audio_in, video_out, audio_out):
        ensure_fifo(path)

    real_fcntl = fcntl.fcntl

    def _no_enlarge(fd: int, cmd: int, arg: int = 0):
        if cmd == getattr(fcntl, "F_SETPIPE_SZ", -1):
            raise OSError("pipe enlarge disabled")
        return real_fcntl(fd, cmd, arg)

    monkeypatch.setattr("env.stream_feeder.fcntl.fcntl", _no_enlarge)

    feeder = StreamFeeder(
        video_in=video_in,
        audio_in=audio_in,
        video_out=video_out,
        audio_out=audio_out,
        fps=30.0,
        sample_rate=4800,
    )
    thread = threading.Thread(target=feeder.run, name="feeder", daemon=True)
    thread.start()

    audio_bytes = bytearray()
    stop_reader = threading.Event()
    video_fd = os.open(video_out, os.O_RDONLY)
    audio_fd = os.open(audio_out, os.O_RDONLY)
    os.set_blocking(audio_fd, False)

    def _drain_audio() -> None:
        while not stop_reader.is_set():
            try:
                chunk = os.read(audio_fd, 4096)
            except BlockingIOError:
                time.sleep(0.01)
                continue
            if not chunk:
                return
            audio_bytes.extend(chunk)

    reader = threading.Thread(target=_drain_audio, name="audio-reader", daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and len(audio_bytes) < 1600:
            time.sleep(0.02)
        assert len(audio_bytes) >= 1600, "audio stalled while the unread video pipe filled"
    finally:
        stop_reader.set()
        feeder._stop.set()
        os.close(video_fd)
        os.close(audio_fd)
        thread.join(timeout=2)
        reader.join(timeout=2)


def test_file_fifo_compose_exits_on_producer_eof(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "eof.mp4"
    os.mkfifo(video_fifo)
    os.mkfifo(overlay_fifo)
    status_path.write_text(
        '{"location":"Pallet Town","action":"wait","reasoning":"hold"}',
        encoding="utf-8",
    )
    env = {
        **os.environ,
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "30",
        "TMPDIR": str(tmp_path),
    }
    env.pop("POKEMON_STREAM_HOLD_LAST", None)
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_fifo), str(out_mp4)],
        env=env,
        start_new_session=True,
    )
    frame = bytes([40, 80, 160] * 160 * 144)
    try:
        writer = os.open(video_fifo, os.O_WRONLY)
        try:
            for _ in range(24):
                os.write(writer, frame)
        finally:
            os.close(writer)
        rc = proc.wait(timeout=15)
    except Exception:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        raise
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
