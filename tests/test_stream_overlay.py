from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import time
from pathlib import Path

from env.frame_sink import FrameSink, FrameSinkConfig, GB_CGB_FPS, write_stream_status
from env.stream_overlay import (
    StatusReader,
    layout_for,
    load_font,
    parse_stream_status,
    placeholder_status,
    render_overlay,
    wrap_text,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_valid_status() -> None:
    raw = json.dumps(
        {
            "location": "Viridian City",
            "badges": ["Boulder"],
            "party_hp": [{"name": "Sparky", "hp": 12, "max_hp": 20, "level": 9}],
            "action": "heal at the center",
            "reasoning": "HP is low.",
            "model": "stub",
        }
    )
    status = parse_stream_status(raw)
    assert status is not None
    assert status.location == "Viridian City"
    assert status.badges == ("Boulder",)
    assert status.party[0].name == "Sparky"
    assert status.party[0].level == 9
    assert status.action == "heal at the center"


def test_parse_rejects_malformed_payloads() -> None:
    assert parse_stream_status(None) is None
    assert parse_stream_status("") is None
    assert parse_stream_status("{") is None
    assert parse_stream_status("[]") is None
    assert parse_stream_status(b"\xff\xfe") is None


def test_parse_tolerates_wrong_field_types() -> None:
    status = parse_stream_status(
        json.dumps(
            {
                "location": 12,
                "badges": "Boulder",
                "party_hp": {"name": "nope"},
                "action": None,
                "reasoning": ["ignored"],
            }
        )
    )
    assert status is not None
    assert status.location == "12"
    assert status.badges == ("Boulder",)
    assert status.party == ()
    assert status.action == "—"
    assert status.reasoning == "Waiting for agent status…"


def test_status_reader_keeps_last_good_on_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    reader = StatusReader(path=path)
    write_stream_status(path, {"location": "Pallet Town", "action": "wait", "reasoning": "go"})
    assert reader.poll().location == "Pallet Town"
    path.write_bytes(b"\xff\xfe not utf-8")
    kept = reader.poll()
    assert kept.location == "Pallet Town"


def test_status_reader_keeps_last_good(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    reader = StatusReader(path=path)
    assert reader.poll().placeholder is True

    write_stream_status(path, {"location": "Pallet Town", "action": "walk north", "reasoning": "go"})
    first = reader.poll()
    assert first.location == "Pallet Town"
    assert first.placeholder is False

    path.write_text("{not json", encoding="utf-8")
    kept = reader.poll()
    assert kept.location == "Pallet Town"
    assert kept.action == "walk north"

    path.unlink()
    missing = reader.poll()
    assert missing.location == "Pallet Town"


def test_write_stream_status_is_atomic_json(tmp_path: Path) -> None:
    path = tmp_path / "overlay.json"
    write_stream_status(path, {"location": "Route 1", "party_hp": []})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["location"] == "Route 1"
    leftovers = list(tmp_path.glob("overlay.json*.tmp"))
    assert leftovers == []


def test_wrap_text_breaks_and_truncates() -> None:
    font = load_font(16, bold=False)
    lines = wrap_text("alpha beta gamma delta epsilon zeta eta theta", font, max_width=90, max_lines=2)
    assert 1 <= len(lines) <= 2
    assert all(font.getlength(line) <= 90 + 1 for line in lines)
    long = wrap_text("supercalifragilisticexpialidocious " * 8, font, max_width=80, max_lines=3)
    assert len(long) == 3
    assert long[-1].endswith("…")
    assert wrap_text("", font, 80, 3) == [""]


def test_wrap_text_hard_breaks_unspaced_token() -> None:
    font = load_font(16, bold=False)
    token = "A" * 80
    lines = wrap_text(token, font, max_width=60, max_lines=4)
    assert len(lines) >= 2
    assert all(font.getlength(line.rstrip("…")) <= 60 + 1 for line in lines)


def test_render_overlay_placeholder_and_filled() -> None:
    placeholder = render_overlay(placeholder_status())
    assert placeholder.size == (1280, 720)
    assert placeholder.mode == "RGBA"
    layout = layout_for()
    hole = placeholder.getpixel((layout.game_x + 8, layout.game_y + 8))
    assert isinstance(hole, tuple)
    assert hole[3] == 0

    filled = parse_stream_status(
        json.dumps(
            {
                "location": "Pewter City",
                "badges": ["Boulder", "Cascade"],
                "party_hp": [
                    {"name": "Sparky", "hp": 4, "max_hp": 20, "level": 12},
                    {"name": "Bird", "hp": 18, "max_hp": 18, "level": 10},
                ],
                "action": "enter the gym",
                "reasoning": "Brock is next. Keep Pidgey healthy and lead with the water type.",
            }
        )
    )
    assert filled is not None
    image = render_overlay(filled)
    assert image.size == (1280, 720)
    # Side panel stays opaque.
    panel = image.getpixel((layout.panel_x + 20, layout.panel_y + 20))
    assert isinstance(panel, tuple)
    assert panel[3] == 255


def test_layout_1080p_uses_integer_scale() -> None:
    layout = layout_for(1920, 1080)
    assert layout.scale == 6
    assert layout.game_w == 960
    assert layout.game_h == 864


def test_compose_script_muxes_short_av(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    audio_fifo = tmp_path / "a.pcm.fifo"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "compose.mp4"
    os.mkfifo(video_fifo)
    os.mkfifo(audio_fifo)
    os.mkfifo(overlay_fifo)
    write_stream_status(
        status_path,
        {
            "location": "Pallet Town",
            "badges": [],
            "party_hp": [],
            "action": "press A",
            "reasoning": "Advance the title screen.",
        },
    )
    env = {
        **os.environ,
        "POKEMON_AUDIO_SINK": str(audio_fifo),
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_DURATION": "2",
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "30",
        "POKEMON_AUDIO_SAMPLE_RATE": "4800",
    }
    compose = str(ROOT / "scripts" / "stream_compose.sh")
    proc = subprocess.Popen([compose, str(video_fifo), str(out_mp4)], env=env)
    time.sleep(0.4)

    # FrameSink opens FIFOs lazily so ffmpeg can attach both inputs without a
    # blocking-open deadlock in the test process.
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
        sink.submit_rgb24(frame)
        sink.submit_pcm_s8(b"\x10\x10" * 160)
        time.sleep(2.3)
        sink.submit_rgb24(frame)
        sink.submit_pcm_s8(b"\x10\x10" * 160)
    finally:
        sink.stop()

    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-hide_banner", "-show_streams", str(out_mp4)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "h264" in probe.stdout
    assert "aac" in probe.stdout
    assert "1280" in probe.stdout
    assert "720" in probe.stdout


def test_overlay_writer_reopens_after_reader_disconnect(tmp_path: Path) -> None:
    fifo = tmp_path / "overlay.fifo"
    os.mkfifo(fifo)
    proc = subprocess.Popen(
        [
            str(ROOT / ".venv" / "bin" / "python"),
            "-m",
            "env.stream_overlay",
            "--fifo",
            str(fifo),
            "--fps",
            "30",
        ],
        cwd=str(ROOT),
    )
    frame_size = 1280 * 720 * 4

    def _read_frame(reader) -> bytes:
        buf = bytearray()
        while len(buf) < frame_size:
            chunk = reader.read(frame_size - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    try:
        with open(fifo, "rb", buffering=0) as reader:
            first = _read_frame(reader)
        assert len(first) == frame_size
        time.sleep(0.2)
        with open(fifo, "rb", buffering=0) as reader:
            second = _read_frame(reader)
        assert len(second) == frame_size
        assert proc.poll() is None
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
            raise AssertionError("overlay writer stayed alive after SIGTERM")


def test_overlay_writer_exits_when_cancelled_before_reader(tmp_path: Path) -> None:
    fifo = tmp_path / "overlay.fifo"
    os.mkfifo(fifo)
    proc = subprocess.Popen(
        [
            str(ROOT / ".venv" / "bin" / "python"),
            "-m",
            "env.stream_overlay",
            "--fifo",
            str(fifo),
            "--fps",
            "30",
        ],
        cwd=str(ROOT),
    )
    time.sleep(0.3)
    proc.send_signal(signal.SIGTERM)
    try:
        rc = proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)
        raise AssertionError("overlay writer stayed blocked on FIFO open after SIGTERM")
    assert rc == 0


def _rate(value: str) -> float:
    if "/" in value:
        num, den = value.split("/", 1)
        return float(num) / float(den)
    return float(value)


def _video_only_compose(tmp_path: Path, *, fps: str | None, frames: int = 30) -> Path:
    video_path = tmp_path / "capture.rgb"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "video_only.mp4"
    frame = bytes([40, 80, 160] * 160 * 144)
    video_path.write_bytes(frame * frames)
    os.mkfifo(overlay_fifo)
    write_stream_status(status_path, {"location": "Reds House 2F", "action": "wait", "reasoning": "Scripted placeholder"})
    env = {
        **os.environ,
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
    }
    if fps is None:
        env.pop("POKEMON_FRAME_SINK_FPS", None)
    else:
        env["POKEMON_FRAME_SINK_FPS"] = fps
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_path), str(out_mp4)],
        env=env,
    )
    try:
        rc = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError("video-only compose did not exit after gameplay EOF")
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    return out_mp4


def test_compose_default_fps_matches_frame_sink(tmp_path: Path) -> None:
    out_mp4 = _video_only_compose(tmp_path, fps=None, frames=45)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert abs(_rate(stream["r_frame_rate"]) - GB_CGB_FPS) < 1e-6
    assert abs(_rate(stream["avg_frame_rate"]) - GB_CGB_FPS) < 0.05


def test_compose_explicit_fps_override(tmp_path: Path) -> None:
    out_mp4 = _video_only_compose(tmp_path, fps="30", frames=30)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert abs(_rate(stream["r_frame_rate"]) - 30.0) < 1e-6


def test_compose_video_only_exits_on_game_eof(tmp_path: Path) -> None:
    video_path = tmp_path / "capture.rgb"
    overlay_fifo = tmp_path / "o.rgba.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "video_only.mp4"
    frame = bytes([40, 80, 160] * 160 * 144)
    video_path.write_bytes(frame * 45)
    os.mkfifo(overlay_fifo)
    write_stream_status(status_path, {"location": "Reds House 2F", "action": "wait", "reasoning": "Scripted placeholder"})
    env = {
        **os.environ,
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_OVERLAY_FIFO": str(overlay_fifo),
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "30",
    }
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_path), str(out_mp4)],
        env=env,
    )
    try:
        rc = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise AssertionError("video-only compose did not exit after gameplay EOF")
    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    probe = subprocess.run(
        ["ffprobe", "-hide_banner", "-show_streams", str(out_mp4)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "h264" in probe.stdout


def test_default_hud_fifo_is_private(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "compose.mp4"
    os.mkfifo(video_fifo)
    write_stream_status(status_path, {"location": "Reds House 2F", "action": "wait", "reasoning": "hold"})
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "30",
    }
    env.pop("POKEMON_STREAM_OVERLAY_FIFO", None)
    old_umask = os.umask(0o022)
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_fifo), str(out_mp4)],
        env=env,
        start_new_session=True,
    )
    fifo = None
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            matches = list(tmp_path.glob("pokemon_overlay.*/hud.rgba.fifo"))
            if matches:
                fifo = matches[0]
                break
            time.sleep(0.05)
        assert fifo is not None, "compose did not create a private HUD FIFO"
        assert stat.S_IMODE(fifo.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(fifo.stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    leftovers = list(tmp_path.glob("pokemon_overlay.*"))
    assert leftovers == []


def test_compose_cancel_before_reader_removes_fifo(tmp_path: Path) -> None:
    video_fifo = tmp_path / "v.rgb.fifo"
    status_path = tmp_path / "status.json"
    out_mp4 = tmp_path / "compose.mp4"
    os.mkfifo(video_fifo)
    write_stream_status(status_path, {"location": "Reds House 2F", "action": "wait", "reasoning": "hold"})
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "POKEMON_STREAM_STATUS_PATH": str(status_path),
        "POKEMON_STREAM_PYTHON": str(ROOT / ".venv" / "bin" / "python"),
        "POKEMON_FRAME_SINK_FPS": "30",
    }
    env.pop("POKEMON_STREAM_OVERLAY_FIFO", None)
    proc = subprocess.Popen(
        [str(ROOT / "scripts" / "stream_compose.sh"), str(video_fifo), str(out_mp4)],
        env=env,
        start_new_session=True,
    )
    deadline = time.monotonic() + 5
    fifo = None
    while time.monotonic() < deadline:
        matches = list(tmp_path.glob("pokemon_overlay.*/hud.rgba.fifo"))
        if matches:
            fifo = matches[0]
            break
        time.sleep(0.05)
    assert fifo is not None
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        raise AssertionError("compose cleanup hung after cancel before any FIFO reader")
    assert not fifo.exists()
    assert list(tmp_path.glob("pokemon_overlay.*")) == []
    leftover = subprocess.run(["pgrep", "-af", "ffmpeg"], capture_output=True, text=True)
    assert str(tmp_path) not in leftover.stdout
