#!/usr/bin/env python3
"""Live-FIFO ROM proof for frame/audio sink transport.

Boots a locally built pret ROM, drives ffmpeg from both FIFOs, inserts model-like
think pauses, kills and restarts ffmpeg mid-run, and prints transport metrics.
Set PROOF_FILE_SINKS=1 to keep the older file-sink capture path.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.emulator import SCREEN_HEIGHT, SCREEN_WIDTH, create_emulator  # noqa: E402
from env.frame_sink import FrameSink, FrameSinkConfig  # noqa: E402
from env.paths import default_rom_path  # noqa: E402

FRAME_BYTES = SCREEN_WIDTH * SCREEN_HEIGHT * 3
BUTTONS = ("A", "RIGHT", "DOWN", "LEFT", "B", "UP", "START")


def main() -> None:
    if os.environ.get("PROOF_FILE_SINKS", "").strip() == "1":
        _run_file_sink_proof()
        return
    _run_live_fifo_proof()


def _rom_path() -> Path:
    rom = Path(os.environ.get("POKEMON_ROM_PATH", "") or (default_rom_path() or ""))
    if not rom.is_file():
        raise SystemExit(f"ROM not found: {rom} (build with scripts/setup_pokered.sh)")
    return rom


def _work_dir() -> Path:
    work_env = os.environ.get("PROOF_WORK_DIR", "").strip()
    if work_env:
        work = Path(work_env).resolve()
        work.mkdir(parents=True, exist_ok=True)
        return work
    return Path(tempfile.mkdtemp(prefix="pokemon_sink_proof_"))


def _run_file_sink_proof() -> None:
    rom = _rom_path()
    duration_s = float(os.environ.get("PROOF_DURATION_S", "30"))
    hold_s = float(os.environ.get("PROOF_HOLD_S", "4"))
    hold_at_s = float(os.environ.get("PROOF_HOLD_AT_S", "8"))
    work = _work_dir()
    video_path = work / "capture.rgb"
    audio_path = work / "capture.pcm"
    out_mp4 = Path(os.environ.get("PROOF_OUT_MP4", work / "preview_rom.mp4"))
    preview = ROOT / "scripts" / "stream_preview.sh"
    video_path.unlink(missing_ok=True)
    audio_path.unlink(missing_ok=True)
    os.environ["POKEMON_FRAME_SINK"] = str(video_path)
    os.environ["POKEMON_AUDIO_SINK"] = str(audio_path)
    emu = create_emulator(rom, Path("roms/pokeblue.sym") if Path("roms/pokeblue.sym").is_file() else None)
    started = time.monotonic()
    hold_done = False
    try:
        while time.monotonic() - started < duration_s:
            elapsed = time.monotonic() - started
            if not hold_done and elapsed >= hold_at_s:
                time.sleep(hold_s)
                hold_done = True
                continue
            if elapsed < hold_at_s:
                emu.tick(90)
            elif elapsed < 18:
                emu.press("A", 8)
                time.sleep(0.02)
            else:
                emu.tick(45)
                if int(elapsed) % 2 == 0:
                    emu.press("RIGHT", 8)
    finally:
        emu.stop()
    subprocess.run([str(preview), str(video_path), str(out_mp4)], env={**os.environ}, check=True)
    print(f"Recorded {out_mp4} from {rom} (hold {hold_s}s at t={hold_at_s}s)")
    _print_av_metrics(out_mp4)


def _run_live_fifo_proof() -> None:
    rom = _rom_path()
    duration_s = float(os.environ.get("PROOF_DURATION_S", "65"))
    restart_at_s = float(os.environ.get("PROOF_RESTART_AT_S", "22"))
    sample_rate = int(os.environ.get("POKEMON_AUDIO_SAMPLE_RATE", "48000"))
    work = _work_dir()
    artifacts = Path(os.environ.get("PROOF_ARTIFACT_DIR", "/opt/cursor/artifacts"))
    artifacts.mkdir(parents=True, exist_ok=True)

    print("== transport checks ==")
    stop_s, writer_alive = _measure_stop_latency(work)
    cpu_pct = _measure_no_reader_cpu(work)
    print(f"stop_latency_s={stop_s:.3f} writer_alive_after_stop={writer_alive}")
    print(f"no_reader_cpu_pct={cpu_pct:.1f}")

    print("== idle-gap probe ==")
    gap_stats = _measure_think_pause_gaps(rom, work, sample_rate)
    print(
        "think_pause_gaps "
        f"count={gap_stats['gap_count']} "
        f"total_s={gap_stats['gap_total_s']:.3f} "
        f"nonzero_after_burst_bytes={gap_stats['nonzero_after_burst']}"
    )

    print("== live ffmpeg ROM run ==")
    live = _run_ffmpeg_rom(rom, work, artifacts, duration_s, restart_at_s, sample_rate)
    print(
        "live_ffmpeg "
        f"duration_s={live['duration_s']:.2f} "
        f"audio_packets_dropped={live['audio_packets_dropped']} "
        f"audio_packets_dropped_including_restarts={live['audio_packets_dropped_including_restarts']} "
        f"video_packets_dropped={live['video_packets_dropped']} "
        f"video_shed_held={live['video_shed_held']} "
        f"video_shed_distinct={live['video_shed_distinct']} "
        f"video_shed_held_while_reading={live['video_shed_held_while_reading']} "
        f"video_shed_distinct_while_reading={live['video_shed_distinct_while_reading']} "
        f"video_packets_abandoned={live['video_packets_abandoned']} "
        f"pcm_dropped_bytes={live['pcm_dropped_bytes']} "
        f"restart_aligned={live['restart_aligned']} "
        f"ffmpeg_corrupt={live['ffmpeg_corrupt']}"
    )
    _print_av_metrics(live["mp4_after"])
    print(f"clip={live['clip']}")
    print(f"restart_png={live['png']}")
    print(f"work={work}")


def _measure_stop_latency(work: Path) -> tuple[float, bool]:
    fifo = work / "stuck.fifo"
    if fifo.exists():
        fifo.unlink()
    os.mkfifo(fifo)
    hold = threading.Event()
    opened = threading.Event()

    def stuck_reader() -> None:
        fd = os.open(fifo, os.O_RDONLY)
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
    writer = sink.video_writer._thread if sink.video_writer is not None else None
    t0 = time.monotonic()
    sink.stop()
    elapsed = time.monotonic() - t0
    hold.set()
    thread.join(timeout=2.0)
    alive = bool(writer is not None and writer.is_alive())
    return elapsed, alive


def _measure_no_reader_cpu(work: Path) -> float:
    fifo = work / "noreader.fifo"
    if fifo.exists():
        fifo.unlink()
    os.mkfifo(fifo)
    sink = FrameSink(FrameSinkConfig(path=fifo, fps=60.0, enabled=True))
    sink.start()
    sink.submit_rgb24(bytes([2] * FRAME_BYTES))
    time.sleep(0.1)
    writer = sink.video_writer._thread if sink.video_writer is not None else None
    if writer is None or writer.native_id is None:
        sink.stop()
        raise SystemExit("video writer thread missing")
    tid = writer.native_id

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
    return 100.0 * cpu_s / elapsed


def _measure_think_pause_gaps(rom: Path, work: Path, sample_rate: int) -> dict[str, float]:
    video = work / "gap.rgb.fifo"
    audio = work / "gap.pcm.fifo"
    for path in (video, audio):
        if path.exists():
            path.unlink()
        os.mkfifo(path)

    audio_bytes = bytearray()
    stop_read = threading.Event()
    readers_ready = threading.Event()
    ready_count = {"n": 0}
    ready_lock = threading.Lock()

    def mark_ready() -> None:
        with ready_lock:
            ready_count["n"] += 1
            if ready_count["n"] >= 2:
                readers_ready.set()

    def read_video() -> None:
        fd = os.open(video, os.O_RDONLY)
        mark_ready()
        try:
            while not stop_read.is_set():
                chunk = os.read(fd, FRAME_BYTES)
                if not chunk:
                    break
        finally:
            os.close(fd)

    def read_audio() -> None:
        fd = os.open(audio, os.O_RDONLY)
        mark_ready()
        try:
            while not stop_read.is_set():
                chunk = os.read(fd, 4096)
                if not chunk:
                    break
                audio_bytes.extend(chunk)
        finally:
            os.close(fd)

    vt = threading.Thread(target=read_video, daemon=True)
    at = threading.Thread(target=read_audio, daemon=True)
    vt.start()
    at.start()

    os.environ["POKEMON_FRAME_SINK"] = str(video)
    os.environ["POKEMON_AUDIO_SINK"] = str(audio)
    os.environ["POKEMON_AUDIO_SAMPLE_RATE"] = str(sample_rate)
    emu = create_emulator(rom, Path("roms/pokeblue.sym") if Path("roms/pokeblue.sym").is_file() else None)
    readers_ready.wait(timeout=3.0)
    pause_marks: list[tuple[int, int]] = []
    try:
        emu.tick(180)
        for i in range(4):
            for _ in range(8):
                emu.press(BUTTONS[i % len(BUTTONS)], 8)
            start = len(audio_bytes)
            time.sleep(3.0)
            pause_marks.append((start, len(audio_bytes)))
    finally:
        emu.stop()
        stop_read.set()
        vt.join(timeout=2.0)
        at.join(timeout=2.0)

    gap_count = 0
    gap_total = 0.0
    nonzero_after_burst = 0
    bytes_per_s = sample_rate * 2
    for start, end in pause_marks:
        window = bytes(audio_bytes[start:end])
        nonzero_after_burst += sum(1 for b in window[: bytes_per_s] if b != 0)
        run = 0
        for b in window:
            if b == 0:
                run += 1
            else:
                if run >= bytes_per_s // 5:
                    gap_count += 1
                    gap_total += run / bytes_per_s
                run = 0
        if run >= bytes_per_s // 5:
            gap_count += 1
            gap_total += run / bytes_per_s
    return {
        "gap_count": float(gap_count),
        "gap_total_s": gap_total,
        "nonzero_after_burst": float(nonzero_after_burst),
    }


def _run_ffmpeg_rom(
    rom: Path,
    work: Path,
    artifacts: Path,
    duration_s: float,
    restart_at_s: float,
    sample_rate: int,
) -> dict[str, object]:
    video = work / "live.rgb.fifo"
    audio = work / "live.pcm.fifo"
    for path in (video, audio):
        if path.exists():
            path.unlink()
        os.mkfifo(path)

    preview = ROOT / "scripts" / "stream_preview.sh"
    env = {
        **os.environ,
        "POKEMON_AUDIO_SINK": str(audio),
        "POKEMON_AUDIO_SAMPLE_RATE": str(sample_rate),
        "POKEMON_FRAME_SINK_FPS": os.environ.get("POKEMON_FRAME_SINK_FPS", "59.73"),
    }
    mp4_before = work / "before_restart.mp4"
    mp4_after = work / "after_restart.mp4"
    clip = artifacts / "frame_sink_live_clip.mp4"
    png = artifacts / "frame_sink_restart_frame.png"

    ff, err_before = _start_ffmpeg(preview, video, mp4_before, env)
    os.environ["POKEMON_FRAME_SINK"] = str(video)
    os.environ["POKEMON_AUDIO_SINK"] = str(audio)
    os.environ["POKEMON_AUDIO_SAMPLE_RATE"] = str(sample_rate)
    emu = create_emulator(rom, Path("roms/pokeblue.sym") if Path("roms/pokeblue.sym").is_file() else None)
    sink = getattr(emu, "_sink")
    started = time.monotonic()
    restarted = False
    ff_after = None
    err_after: list[str] = []
    audio_dropped_while_reading = 0
    audio_drop_baseline = 0
    video_shed_held_while_reading = 0
    video_shed_distinct_while_reading = 0
    video_shed_baseline_held = 0
    video_shed_baseline_distinct = 0
    try:
        step = 0
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= duration_s:
                break
            if not restarted and elapsed >= restart_at_s:
                if sink.audio_writer is not None:
                    audio_dropped_while_reading += sink.audio_writer.packets_dropped - audio_drop_baseline
                if sink.video_writer is not None:
                    video_shed_held_while_reading += (
                        sink.video_writer.packets_shed_held - video_shed_baseline_held
                    )
                    video_shed_distinct_while_reading += (
                        sink.video_writer.packets_shed_distinct - video_shed_baseline_distinct
                    )
                _stop_ffmpeg(ff)
                err_before.extend(_drain_stderr(ff))
                ff_after, err_after = _start_ffmpeg(preview, video, mp4_after, env)
                restarted = True
                time.sleep(0.4)
                if sink.audio_writer is not None:
                    audio_drop_baseline = sink.audio_writer.packets_dropped
                if sink.video_writer is not None:
                    video_shed_baseline_held = sink.video_writer.packets_shed_held
                    video_shed_baseline_distinct = sink.video_writer.packets_shed_distinct
            # Burst like a model acting, then pause like a model thinking.
            for _ in range(6):
                emu.press(BUTTONS[step % len(BUTTONS)], 8)
                step += 1
            emu.tick(30)
            pause = 2.0 + (step % 4) * 0.75
            time.sleep(pause)
        if sink.audio_writer is not None:
            audio_dropped_while_reading += sink.audio_writer.packets_dropped - audio_drop_baseline
        if sink.video_writer is not None:
            video_shed_held_while_reading += sink.video_writer.packets_shed_held - video_shed_baseline_held
            video_shed_distinct_while_reading += (
                sink.video_writer.packets_shed_distinct - video_shed_baseline_distinct
            )
    finally:
        emu.stop()
        if ff_after is not None:
            _stop_ffmpeg(ff_after)
            err_after.extend(_drain_stderr(ff_after))
        else:
            _stop_ffmpeg(ff)
            err_before.extend(_drain_stderr(ff))

    target = mp4_after if mp4_after.is_file() else mp4_before
    if target.is_file():
        clip.write_bytes(target.read_bytes())
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(target), "-frames:v", "1", str(png)],
            check=True,
        )
    corrupt = any(
        ("corrupt" in line.lower()) or ("packet size" in line.lower()) or ("Invalid buffer" in line)
        for line in err_before + err_after
    )
    aligned = png.is_file() and png.stat().st_size > 100 and not corrupt
    audio_dropped = sink.audio_writer.packets_dropped if sink.audio_writer is not None else -1
    video_dropped = sink.video_writer.packets_dropped if sink.video_writer is not None else -1
    video_shed_held = sink.video_writer.packets_shed_held if sink.video_writer is not None else -1
    video_shed_distinct = sink.video_writer.packets_shed_distinct if sink.video_writer is not None else -1
    return {
        "duration_s": time.monotonic() - started,
        "audio_packets_dropped": audio_dropped_while_reading,
        "audio_packets_dropped_including_restarts": audio_dropped,
        "video_packets_dropped": video_dropped,
        "video_shed_held": video_shed_held,
        "video_shed_distinct": video_shed_distinct,
        "video_shed_held_while_reading": video_shed_held_while_reading,
        "video_shed_distinct_while_reading": video_shed_distinct_while_reading,
        "video_packets_abandoned": sink.video_writer.packets_abandoned if sink.video_writer is not None else -1,
        "pcm_dropped_bytes": sink.pcm_dropped_bytes,
        "restart_aligned": aligned,
        "ffmpeg_corrupt": corrupt,
        "mp4_after": target,
        "clip": clip,
        "png": png,
    }


def _start_ffmpeg(
    preview: Path, video: Path, out_mp4: Path, env: dict[str, str]
) -> tuple[subprocess.Popen[str], list[str]]:
    proc = subprocess.Popen(
        [str(preview), str(video), str(out_mp4)],
        env=env,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.3)
    return proc, []


def _stop_ffmpeg(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=3)


def _drain_stderr(proc: subprocess.Popen[str]) -> list[str]:
    if proc.stderr is None:
        return []
    try:
        text = proc.stderr.read()
    except Exception:
        return []
    return text.splitlines()


def _print_av_metrics(mp4: Path) -> None:
    import json

    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,duration,start_time",
            "-of",
            "json",
            str(mp4),
        ],
        text=True,
    )
    data = json.loads(out)
    v_d = v_s = a_d = a_s = 0.0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            v_d = float(stream.get("duration") or 0)
            v_s = float(stream.get("start_time") or 0)
        elif stream.get("codec_type") == "audio":
            a_d = float(stream.get("duration") or 0)
            a_s = float(stream.get("start_time") or 0)
    print(
        f"ffprobe: video duration={v_d:.3f}s start={v_s:.6f} | "
        f"audio duration={a_d:.3f}s start={a_s:.6f} | "
        f"duration_delta_ms={(a_d - v_d) * 1000:.2f}"
    )


if __name__ == "__main__":
    main()
