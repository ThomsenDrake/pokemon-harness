"""RTMP publish helpers: join ingest URL, redact secrets, run ffmpeg.

The stream key and joined publish URL stay in this process. Callers pass
ffmpeg input/filter arguments only; this module appends encode settings.
ffmpeg writes FLV to a pipe; the RTMP client reads the destination from a
credential file or the environment and never places the key on argv.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence

from env.rtmp_client import RtmpError, publish_flv, read_rtmp_secrets

# 60 fps keeps the ~59.73 Hz Game Boy source instead of dropping every other frame.
RTMP_FPS = 60
RTMP_GOP = RTMP_FPS * 2  # keyframe every 2 seconds
RTMP_VIDEO_BITRATE = "4000k"
RTMP_VIDEO_BUFSIZE = "8000k"
RTMP_AUDIO_BITRATE = "128k"
RTMP_AUDIO_RATE = "48000"
# Bound RTMP/RTMPS socket IO so a stalled ingest handshake becomes a failed attempt.
RTMP_IO_TIMEOUT_US = 8_000_000
REDACTED = "[redacted]"


class MissingStreamEnv(ValueError):
    """Raised when X_RTMP_URL or X_STREAM_KEY is absent. Message names the variable only."""


def require_rtmp_env(
    url: str | None = None,
    key: str | None = None,
) -> tuple[str, str]:
    try:
        return read_rtmp_secrets(url=url, key=key)
    except RtmpError as exc:
        raise MissingStreamEnv(str(exc)) from exc


def join_rtmp_url(url: str, key: str) -> str:
    return f"{url.rstrip('/')}/{key}"


def publish_protocol_args(url: str) -> list[str]:
    """FFmpeg protocol flags. Keep these off the URL so the join stays url/key."""
    args = ["-rw_timeout", str(RTMP_IO_TIMEOUT_US)]
    if url.lower().startswith("rtmps://"):
        args.extend(["-tls_verify", "1"])
    return args


def secret_values(url: str, key: str) -> tuple[str, ...]:
    joined = join_rtmp_url(url, key)
    values = [joined, key]
    # Longest first so the joined URL is replaced before the bare key.
    unique: list[str] = []
    for value in values:
        if value and value not in unique:
            unique.append(value)
    unique.sort(key=len, reverse=True)
    return tuple(unique)


def redact_text(text: str, url: str, key: str) -> str:
    redacted = text
    for secret in secret_values(url, key):
        redacted = redacted.replace(secret, REDACTED)
    return redacted


def rtmp_output_args(*, with_audio: bool) -> list[str]:
    args = [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "zerolatency",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-g",
        str(RTMP_GOP),
        "-keyint_min",
        str(RTMP_GOP),
        "-sc_threshold",
        "0",
        "-x264-params",
        f"keyint={RTMP_GOP}:min-keyint={RTMP_GOP}:scenecut=0",
        "-b:v",
        RTMP_VIDEO_BITRATE,
        "-maxrate",
        RTMP_VIDEO_BITRATE,
        "-bufsize",
        RTMP_VIDEO_BUFSIZE,
        "-r",
        str(RTMP_FPS),
    ]
    if with_audio:
        args.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                RTMP_AUDIO_BITRATE,
                "-ar",
                RTMP_AUDIO_RATE,
                "-ac",
                "2",
            ]
        )
    args.extend(["-f", "flv", "-flvflags", "no_duration_filesize"])
    return args


def redacted_publish_args(*, with_audio: bool, url: str | None = None) -> list[str]:
    raw_url = os.environ.get("X_RTMP_URL", "") if url is None else url
    return [
        *rtmp_output_args(with_audio=with_audio),
        *publish_protocol_args(raw_url),
        f"{REDACTED}/{REDACTED}",
    ]


class _StreamRedactor:
    """Replace secrets even when they span read boundaries."""

    def __init__(self, secrets: Sequence[str]) -> None:
        encoded = [secret.encode("utf-8") for secret in secrets if secret]
        encoded.sort(key=len, reverse=True)
        self._secrets = encoded
        self._hold = max((len(secret) for secret in encoded), default=1) - 1
        self._pending = b""
        self._replacement = REDACTED.encode("utf-8")

    def feed(self, chunk: bytes) -> bytes:
        self._pending += chunk
        self._pending = self._replace(self._pending)
        if self._hold <= 0:
            out, self._pending = self._pending, b""
            return out
        if len(self._pending) <= self._hold:
            return b""
        out = self._pending[: -self._hold]
        self._pending = self._pending[-self._hold :]
        return out

    def flush(self) -> bytes:
        out = self._replace(self._pending)
        self._pending = b""
        return out

    def _replace(self, data: bytes) -> bytes:
        for secret in self._secrets:
            data = data.replace(secret, self._replacement)
        return data


def run_ffmpeg(ffmpeg_argv: Sequence[str], *, url: str, key: str, with_audio: bool) -> int:
    if not ffmpeg_argv:
        raise SystemExit("ffmpeg arguments are required")
    cmd = [*ffmpeg_argv, *rtmp_output_args(with_audio=with_audio), "pipe:1"]
    redactor = _StreamRedactor(secret_values(url, key))
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def _stop_ffmpeg() -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=1.0)

    def _forward(signum: int, _frame: object) -> None:
        _stop_ffmpeg()

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        while True:
            chunk = proc.stderr.read(4096)
            if not chunk:
                break
            out = redactor.feed(chunk)
            if out:
                sys.stderr.buffer.write(out)
                sys.stderr.buffer.flush()
        tail = redactor.flush()
        if tail:
            sys.stderr.buffer.write(tail)
            sys.stderr.buffer.flush()

    previous_int = signal.signal(signal.SIGINT, _forward)
    previous_term = signal.signal(signal.SIGTERM, _forward)
    stderr_thread = threading.Thread(target=_drain_stderr, name="ffmpeg-stderr", daemon=True)
    stderr_thread.start()
    assert proc.stdout is not None
    publish_error = False
    try:
        publish_flv(proc.stdout, url, key)
        rc = int(proc.wait())
        return rc if rc != 0 else 0
    except (RtmpError, OSError, TimeoutError):
        publish_error = True
        _stop_ffmpeg()
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)
        if proc.poll() is None:
            _stop_ffmpeg()
        stderr_thread.join(timeout=1.0)
        if publish_error:
            sys.stderr.write("RTMP publish failed\n")
            sys.stderr.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RTMP publish helper")
    parser.add_argument("--check", action="store_true", help="Validate X_RTMP_URL and X_STREAM_KEY")
    parser.add_argument("--print-args", action="store_true", help="Print redacted RTMP output args")
    parser.add_argument("--with-audio", action="store_true")
    parser.add_argument("--run-ffmpeg", action="store_true")
    parser.add_argument("ffmpeg_argv", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    try:
        url, key = require_rtmp_env()
    except MissingStreamEnv as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.check:
        return 0

    if args.print_args:
        for item in redacted_publish_args(with_audio=args.with_audio):
            print(item)
        return 0

    if args.run_ffmpeg:
        ffmpeg_argv = list(args.ffmpeg_argv)
        if ffmpeg_argv and ffmpeg_argv[0] == "--":
            ffmpeg_argv = ffmpeg_argv[1:]
        if not ffmpeg_argv:
            print("ffmpeg arguments are required", file=sys.stderr)
            return 1
        return run_ffmpeg(ffmpeg_argv, url=url, key=key, with_audio=args.with_audio)

    parser.error("specify --check, --print-args, or --run-ffmpeg")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
