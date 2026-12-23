from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from env.frame_sink import FrameSink, FrameSinkConfig, write_stream_status
from env.stream_rtmp import (
    RTMP_FPS,
    RTMP_GOP,
    join_rtmp_url,
    redact_text,
    redacted_publish_args,
    require_rtmp_env,
    rtmp_output_args,
)

ROOT = Path(__file__).resolve().parents[1]
DUMMY_KEY = "dummy-stream-key-do-not-leak-9f3a"
DUMMY_URL = "rtmp://127.0.0.1:1/live/"


def test_join_rtmp_url_strips_trailing_slash() -> None:
    assert join_rtmp_url("rtmps://ingest.example/app/", "abc") == "rtmps://ingest.example/app/abc"
    assert join_rtmp_url("rtmps://ingest.example/app", "abc") == "rtmps://ingest.example/app/abc"


def test_require_rtmp_env_names_missing_variable_only() -> None:
    try:
        require_rtmp_env(url="", key=DUMMY_KEY)
        raise AssertionError("expected missing URL to fail")
    except Exception as exc:
        assert str(exc) == "X_RTMP_URL is not set"
        assert DUMMY_KEY not in str(exc)
    try:
        require_rtmp_env(url=DUMMY_URL, key="  ")
        raise AssertionError("expected missing key to fail")
    except Exception as exc:
        assert str(exc) == "X_STREAM_KEY is not set"
        assert DUMMY_URL not in str(exc)


def test_redact_text_hides_key_and_joined_url() -> None:
    joined = join_rtmp_url(DUMMY_URL, DUMMY_KEY)
    raw = f"Failed to connect to {joined} with key {DUMMY_KEY}"
    cleaned = redact_text(raw, DUMMY_URL, DUMMY_KEY)
    assert DUMMY_KEY not in cleaned
    assert joined not in cleaned
    assert "[redacted]" in cleaned


def test_rtmp_output_args_match_x_encode_settings() -> None:
    args = rtmp_output_args(with_audio=True)
    joined = " ".join(args)
    assert "libx264" in args
    assert "veryfast" in args
    assert "yuv420p" in args
    assert str(RTMP_GOP) in args
    assert RTMP_GOP == RTMP_FPS * 2
    assert "4000k" in args
    assert "aac" in args
    assert "48000" in args
    assert "flv" in args
    assert "0" in args  # scenecut / sc_threshold
    assert DUMMY_KEY not in joined


def _compose_env(**extra: str) -> dict[str, str]:
    env = {
        **os.environ,
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "X_RTMP_URL": DUMMY_URL,
        "X_STREAM_KEY": DUMMY_KEY,
        "POKEMON_AUDIO_SINK": "/tmp/unused-audio.fifo",
    }
    env.update(extra)
    return env


def test_print_args_never_include_stream_key() -> None:
    proc = subprocess.run(
        [str(ROOT / "scripts" / "stream_compose.sh"), "--print-args"],
        env=_compose_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    assert DUMMY_KEY not in combined
    assert join_rtmp_url(DUMMY_URL, DUMMY_KEY) not in combined
    assert "libx264" in proc.stdout
    assert "veryfast" in proc.stdout
    assert "flv" in proc.stdout
    assert "aac" in proc.stdout
    printed = [line for line in proc.stdout.splitlines() if line]
    assert printed == redacted_publish_args(with_audio=True)


def test_missing_rtmp_url_names_variable_without_value() -> None:
    env = _compose_env()
    env.pop("X_RTMP_URL")
    proc = subprocess.run(
        [str(ROOT / "scripts" / "stream_compose.sh"), "unused.fifo", "rtmp"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0
    assert "X_RTMP_URL" in combined
    assert DUMMY_KEY not in combined


def test_missing_stream_key_names_variable_without_value() -> None:
    env = _compose_env()
    env.pop("X_STREAM_KEY")
    proc = subprocess.run(
        [str(ROOT / "scripts" / "stream_rtmp.sh"), "unused.fifo"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode != 0
    assert "X_STREAM_KEY" in combined
    assert DUMMY_URL.rstrip("/") not in combined or "X_STREAM_KEY" in combined
    assert DUMMY_KEY not in combined


def test_bash_xtrace_does_not_leak_stream_key() -> None:
    proc = subprocess.run(
        ["bash", "-x", str(ROOT / "scripts" / "stream_compose.sh"), "--print-args"],
        env=_compose_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined
    assert DUMMY_KEY not in combined
    assert join_rtmp_url(DUMMY_URL, DUMMY_KEY) not in combined


def test_failed_rtmp_push_redacts_key_and_exits_nonzero(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    audio_fifo = tmp_path / "a.pcm.fifo"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    os.mkfifo(video_fifo)
    os.mkfifo(audio_fifo)
    os.mkfifo(overlay_fifo)
    write_stream_status(status_path, {"location": "Pallet Town", "action": "wait", "reasoning": "hold"})
    env = _compose_env(
        POKEMON_AUDIO_SINK=str(audio_fifo),
        POKEMON_STREAM_STATUS_PATH=str(status_path),
        POKEMON_STREAM_OVERLAY_FIFO=str(overlay_fifo),
        POKEMON_FRAME_SINK_FPS="30",
        POKEMON_AUDIO_SAMPLE_RATE="4800",
        TMPDIR=str(tmp_path),
    )
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_fifo), "rtmp"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    sink = FrameSink(
        FrameSinkConfig(
            path=video_fifo,
            fps=30.0,
            enabled=True,
            audio_path=audio_fifo,
            sample_rate=4800,
        )
    )
    frame = bytes([40, 80, 160] * 160 * 144)
    sink.start()
    try:
        deadline = time.monotonic() + 45
        while proc.poll() is None and time.monotonic() < deadline:
            sink.submit_rgb24(frame)
            sink.submit_pcm_s8(b"\x10\x10" * 160)
            time.sleep(0.05)
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            raise AssertionError("RTMP compose did not exit after ingest connection failures")
        stdout, stderr = proc.communicate(timeout=5)
    finally:
        sink.stop()
    combined = (stdout or "") + (stderr or "")
    assert proc.returncode not in (0, None)
    assert DUMMY_KEY not in combined
    assert join_rtmp_url(DUMMY_URL, DUMMY_KEY) not in combined
    leftover = subprocess.run(["pgrep", "-af", "ffmpeg"], capture_output=True, text=True)
    assert str(tmp_path) not in leftover.stdout
    leftover_py = subprocess.run(["pgrep", "-af", "env.stream_rtmp"], capture_output=True, text=True)
    assert str(tmp_path) not in leftover_py.stdout
