#!/usr/bin/env bash
# Composite Game Boy RGB24 + overlay HUD (+ optional PCM) to a local H.264/AAC file
# or to an RTMP ingest. File mode is the default. Pass `rtmp` as the second argument
# (or use scripts/stream_rtmp.sh) to publish with X_RTMP_URL and X_STREAM_KEY.
# Never echo, log, or write the stream key or joined publish URL.
set -euo pipefail

# Drop xtrace before any secret expansion. `bash -x` would otherwise print the key.
case $- in
  *x*) set +x ;;
esac

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
SINK="${1:-${POKEMON_FRAME_SINK:-/tmp/pokemon.rgb.fifo}}"
OUT="${2:-/tmp/pokemon_compose.mp4}"
AUDIO_SINK="${POKEMON_AUDIO_SINK:-}"
STATUS_PATH="${POKEMON_STREAM_STATUS_PATH:-}"
OVERLAY_FIFO="${POKEMON_STREAM_OVERLAY_FIFO:-}"
WIDTH="${POKEMON_FRAME_SINK_WIDTH:-160}"
HEIGHT="${POKEMON_FRAME_SINK_HEIGHT:-144}"
AUDIO_RATE="${POKEMON_AUDIO_SAMPLE_RATE:-48000}"
OUT_W="${POKEMON_STREAM_WIDTH:-1280}"
OUT_H="${POKEMON_STREAM_HEIGHT:-720}"
DURATION="${POKEMON_STREAM_DURATION:-}"
PYTHON="${POKEMON_STREAM_PYTHON:-}"
PRINT_ARGS="${POKEMON_STREAM_PRINT_ARGS:-}"

MODE=file
if [[ "$OUT" == "rtmp" || "$OUT" == "--rtmp" ]]; then
  MODE=rtmp
fi
if [[ "${1:-}" == "--print-args" || "${2:-}" == "--print-args" || "${3:-}" == "--print-args" ]]; then
  PRINT_ARGS=1
  if [[ "${1:-}" == "--print-args" ]]; then
    SINK="${POKEMON_FRAME_SINK:-/tmp/pokemon.rgb.fifo}"
  fi
  MODE=rtmp
fi

if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if [[ "$MODE" == "rtmp" ]]; then
  if ! "$PYTHON" -m env.stream_rtmp --check; then
    exit 1
  fi
fi

if [[ -n "$PRINT_ARGS" ]]; then
  AUDIO_FLAG=()
  if [[ -n "$AUDIO_SINK" ]]; then
    AUDIO_FLAG=(--with-audio)
  fi
  "$PYTHON" -m env.stream_rtmp --print-args "${AUDIO_FLAG[@]}"
  exit 0
fi

# Same cadence as FrameSinkConfig: POKEMON_FRAME_SINK_FPS or GB_CGB_FPS.
FPS="$("$PYTHON" -c "import os; from env.frame_sink import GB_CGB_FPS; print(os.environ.get('POKEMON_FRAME_SINK_FPS', GB_CGB_FPS))")"

# Live FIFOs are created here so the stream can start before the harness.
if [[ ! -e "$SINK" ]]; then
  mkfifo -m 600 "$SINK"
fi
if [[ ! -p "$SINK" && ! -f "$SINK" ]]; then
  echo "Video sink not found: $SINK (create with: mkfifo \"$SINK\")" >&2
  exit 1
fi
if [[ -n "$AUDIO_SINK" && ! -e "$AUDIO_SINK" ]]; then
  mkfifo -m 600 "$AUDIO_SINK"
fi
if [[ -n "$AUDIO_SINK" && ! -p "$AUDIO_SINK" && ! -f "$AUDIO_SINK" ]]; then
  echo "Audio sink not found: $AUDIO_SINK (create with: mkfifo \"$AUDIO_SINK\")" >&2
  exit 1
fi
if [[ "$MODE" == "rtmp" && -z "$AUDIO_SINK" ]]; then
  echo "RTMP publish requires POKEMON_AUDIO_SINK" >&2
  exit 1
fi

# Hold-last is required for the live RTMP push. File recordings keep the
# previous EOF behavior unless POKEMON_STREAM_HOLD_LAST=1 is set.
USE_FEEDER=0
if [[ -p "$SINK" ]]; then
  if [[ "$MODE" == "rtmp" || "${POKEMON_STREAM_HOLD_LAST:-}" == "1" ]]; then
    USE_FEEDER=1
  fi
fi
FEED_FPS="$FPS"
if [[ "$USE_FEEDER" -eq 1 && "$MODE" == "rtmp" ]]; then
  FEED_FPS=60
fi

eval "$("$PYTHON" -m env.stream_overlay --layout-env --width "$OUT_W" --height "$OUT_H")"

CREATED_OVERLAY_FIFO=0
CREATED_OVERLAY_DIR=""
if [[ -z "$OVERLAY_FIFO" ]]; then
  CREATED_OVERLAY_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pokemon_overlay.XXXXXX")"
  chmod 700 "$CREATED_OVERLAY_DIR"
  OVERLAY_FIFO="$CREATED_OVERLAY_DIR/hud.rgba.fifo"
  mkfifo -m 600 "$OVERLAY_FIFO"
  CREATED_OVERLAY_FIFO=1
elif [[ ! -p "$OVERLAY_FIFO" ]]; then
  mkfifo -m 600 "$OVERLAY_FIFO"
fi

DURATION_ARGS=()
if [[ -n "$DURATION" ]]; then
  DURATION_ARGS=(-t "$DURATION")
fi

# Live FIFOs are fully specified by -f/-pix_fmt/-video_size/-ar/-ac. ffmpeg's
# default audio probe still reads ~5s of PCM before encoding starts; the
# wall-clock sink then stalls once the reader stops draining, and the RTMP
# publisher freezes after a couple of seconds. Skip that probe.
RAW_PROBE=(-probesize 32 -analyzeduration 0)

OVERLAY_PID=""
FEEDER_PID=""
FFMPEG_PID=""
STOPPING=0
FEEDER_RGB=""
FEEDER_PCM=""
ALIVE_PATH=""
CREATED_FEEDER_DIR=""
_stop_pid() {
  local pid="$1"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  kill "$pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
_stop_group() {
  local pid="$1"
  if [[ -z "$pid" ]]; then
    return 0
  fi
  kill -TERM -- "-$pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ! kill -0 "$pid" 2>/dev/null && ! kill -0 -- "-$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
cleanup() {
  set +e
  STOPPING=1
  if [[ "$MODE" == "rtmp" ]]; then
    _stop_group "$FFMPEG_PID"
  else
    _stop_pid "$FFMPEG_PID"
  fi
  _stop_pid "$FEEDER_PID"
  _stop_pid "$OVERLAY_PID"
  if [[ -n "$CREATED_OVERLAY_DIR" ]]; then
    rm -rf "$CREATED_OVERLAY_DIR"
  elif [[ "$CREATED_OVERLAY_FIFO" -eq 1 ]]; then
    rm -f "$OVERLAY_FIFO"
  fi
  if [[ -n "$CREATED_FEEDER_DIR" ]]; then
    rm -rf "$CREATED_FEEDER_DIR"
  fi
}
trap cleanup EXIT
trap 'STOPPING=1; exit 130' INT
trap 'STOPPING=1; exit 143' TERM

_start_overlay() {
  if [[ -n "$OVERLAY_PID" ]] && kill -0 "$OVERLAY_PID" 2>/dev/null; then
    return 0
  fi
  # Overlay writer repeats the last RGBA HUD; it never touches the game FIFO.
  # RTMP output is 60 fps; keep the HUD writer on the sink cadence so frames stay paired.
  "$PYTHON" -m env.stream_overlay \
    --status "$STATUS_PATH" \
    --fifo "$OVERLAY_FIFO" \
    --width "$OUT_W" \
    --height "$OUT_H" \
    --fps "$FEED_FPS" \
    >/dev/null &
  OVERLAY_PID=$!
}

_start_feeder() {
  if [[ "$USE_FEEDER" -eq 0 ]]; then
    return 0
  fi
  if [[ -n "$FEEDER_PID" ]] && kill -0 "$FEEDER_PID" 2>/dev/null; then
    return 0
  fi
  if [[ -z "$CREATED_FEEDER_DIR" ]]; then
    CREATED_FEEDER_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pokemon_feeder.XXXXXX")"
    chmod 700 "$CREATED_FEEDER_DIR"
    FEEDER_RGB="$CREATED_FEEDER_DIR/feed.rgb.fifo"
    FEEDER_PCM="$CREATED_FEEDER_DIR/feed.pcm.fifo"
    ALIVE_PATH="$CREATED_FEEDER_DIR/source_alive"
    mkfifo -m 600 "$FEEDER_RGB"
    if [[ -n "$AUDIO_SINK" ]]; then
      mkfifo -m 600 "$FEEDER_PCM"
    fi
    export POKEMON_STREAM_SOURCE_ALIVE_PATH="$ALIVE_PATH"
  fi
  local AUDIO_IN_ARGS=()
  local AUDIO_OUT_ARGS=()
  if [[ -n "$AUDIO_SINK" ]]; then
    AUDIO_IN_ARGS=(--audio-in "$AUDIO_SINK")
    AUDIO_OUT_ARGS=(--audio-out "$FEEDER_PCM")
  fi
  "$PYTHON" -m env.stream_feeder \
    --video-in "$SINK" \
    "${AUDIO_IN_ARGS[@]}" \
    --video-out "$FEEDER_RGB" \
    "${AUDIO_OUT_ARGS[@]}" \
    --fps "$FEED_FPS" \
    --sample-rate "$AUDIO_RATE" \
    --alive-path "$ALIVE_PATH" \
    >/dev/null &
  FEEDER_PID=$!
}

# Game is integer-scaled with nearest-neighbor, then the HUD is overlaid.
# Overlay input is RGBA so the game window can stay transparent.
FILTER="[0:v]scale=${GAME_W}:${GAME_H}:flags=neighbor,pad=${OVERLAY_W}:${OVERLAY_H}:${GAME_X}:${GAME_Y}:${PAD_COLOR}[base];[1:v]format=rgba[ov];[base][ov]overlay=0:0:format=auto:shortest=1,format=yuv420p[v]"
RTMP_FILTER="[0:v]scale=${GAME_W}:${GAME_H}:flags=neighbor,pad=${OVERLAY_W}:${OVERLAY_H}:${GAME_X}:${GAME_Y}:${PAD_COLOR}[base];[1:v]format=rgba[ov];[base][ov]overlay=0:0:format=auto:shortest=1,fps=60,format=yuv420p[v]"

_video_input() {
  if [[ "$USE_FEEDER" -eq 1 ]]; then
    printf '%s' "$FEEDER_RGB"
  else
    printf '%s' "$SINK"
  fi
}

_audio_input() {
  if [[ "$USE_FEEDER" -eq 1 ]]; then
    printf '%s' "$FEEDER_PCM"
  else
    printf '%s' "$AUDIO_SINK"
  fi
}

_start_ffmpeg_file() {
  # Output target: local file. RTMP publish uses the branch below.
  local FFMPEG_OUT=(-c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p)
  local VIDEO_IN AUDIO_IN
  VIDEO_IN="$(_video_input)"
  AUDIO_IN="$(_audio_input)"
  if [[ -n "$AUDIO_SINK" ]]; then
    ffmpeg -hide_banner -loglevel info -y \
      "${RAW_PROBE[@]}" -thread_queue_size 512 \
      "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FEED_FPS" -i "$VIDEO_IN" \
      "${RAW_PROBE[@]}" -thread_queue_size 512 \
      -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FEED_FPS" -i "$OVERLAY_FIFO" \
      "${RAW_PROBE[@]}" -thread_queue_size 512 \
      "${DURATION_ARGS[@]}" -f s8 -ar "$AUDIO_RATE" -ac 2 -i "$AUDIO_IN" \
      -filter_complex "$FILTER" -map "[v]" -map 2:a \
      "${FFMPEG_OUT[@]}" -c:a aac -b:a 128k -shortest \
      "$OUT" &
  else
    ffmpeg -hide_banner -loglevel info -y \
      "${RAW_PROBE[@]}" -thread_queue_size 512 \
      "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FEED_FPS" -i "$VIDEO_IN" \
      "${RAW_PROBE[@]}" -thread_queue_size 512 \
      -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FEED_FPS" -i "$OVERLAY_FIFO" \
      -filter_complex "$FILTER" -map "[v]" \
      "${FFMPEG_OUT[@]}" \
      "$OUT" &
  fi
  FFMPEG_PID=$!
}

_start_ffmpeg_rtmp() {
  # Encode settings and the publish URL are appended by env.stream_rtmp so this
  # shell never expands X_STREAM_KEY onto an ffmpeg argv that xtrace could print.
  # ffmpeg pushes RTMP/RTMPS itself. stderr is redacted before it is logged.
  # New session so cleanup can reap the wrapper and ffmpeg together if the
  # encoder is blocked on a FIFO open and the wrapper is killed.
  local VIDEO_IN AUDIO_IN
  VIDEO_IN="$(_video_input)"
  AUDIO_IN="$(_audio_input)"
  setsid "$PYTHON" -m env.stream_rtmp --with-audio --run-ffmpeg -- \
    ffmpeg -hide_banner -loglevel warning -stats -nostdin -y \
    "${RAW_PROBE[@]}" -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FEED_FPS" -i "$VIDEO_IN" \
    "${RAW_PROBE[@]}" -thread_queue_size 512 \
    -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FEED_FPS" -i "$OVERLAY_FIFO" \
    "${RAW_PROBE[@]}" -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f s8 -ar "$AUDIO_RATE" -ac 2 -i "$AUDIO_IN" \
    -filter_complex "$RTMP_FILTER" -map "[v]" -map 2:a &
  FFMPEG_PID=$!
}

_start_feeder
_start_overlay

if [[ "$MODE" == "file" ]]; then
  _start_ffmpeg_file
  wait "$FFMPEG_PID"
  exit $?
fi

# RTMP: reconnect the publisher if the ingest drops. The emulator keeps writing
# FIFOs; this process restarts ffmpeg (overlay writer reopens its FIFO). After
# repeated failures that never stay up, exit nonzero so a supervisor can restart
# this script. Cleanup always reaps ffmpeg/overlay so FIFO readers are not left wedged.
MAX_FAILURES=5
# Handshake IO timeout is 8s, so a stalled attempt lasts longer than that.
# Reset the failure count only after a publish that stayed up past startup+timeout.
STAY_UP_SECONDS=20
failures=0
backoff=1
while true; do
  if [[ "$STOPPING" -eq 1 ]]; then
    exit 143
  fi
  _start_feeder
  _start_overlay
  started_at="$(date +%s)"
  _start_ffmpeg_rtmp
  set +e
  wait "$FFMPEG_PID"
  rc=$?
  set -e
  FFMPEG_PID=""
  if [[ "$STOPPING" -eq 1 ]]; then
    exit "$rc"
  fi
  if [[ "$rc" -eq 0 ]]; then
    exit 0
  fi
  elapsed=$(( $(date +%s) - started_at ))
  if [[ "$elapsed" -ge "$STAY_UP_SECONDS" ]]; then
    failures=0
    backoff=1
  else
    failures=$((failures + 1))
  fi
  if [[ "$failures" -ge "$MAX_FAILURES" ]]; then
    echo "RTMP push failed after ${failures} attempts" >&2
    exit "$rc"
  fi
  echo "RTMP push dropped; reconnecting" >&2
  sleep "$backoff"
  if [[ "$backoff" -lt 8 ]]; then
    backoff=$((backoff * 2))
  fi
done
