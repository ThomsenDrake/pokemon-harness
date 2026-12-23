#!/usr/bin/env bash
# Composite Game Boy RGB24 + overlay HUD (+ optional PCM) to a local H.264/AAC file.
# Later RTMP work can swap the output block below; this script writes a file only.
# Do not echo X_RTMP_URL or X_STREAM_KEY if those variables are present in the environment.
set -euo pipefail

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

if [[ -z "$PYTHON" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON="$ROOT_DIR/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

# Same cadence as FrameSinkConfig: POKEMON_FRAME_SINK_FPS or GB_CGB_FPS.
FPS="$("$PYTHON" -c "import os; from env.frame_sink import GB_CGB_FPS; print(os.environ.get('POKEMON_FRAME_SINK_FPS', GB_CGB_FPS))")"

if [[ ! -p "$SINK" && ! -f "$SINK" ]]; then
  echo "Video sink not found: $SINK (create with: mkfifo \"$SINK\")" >&2
  exit 1
fi
if [[ -n "$AUDIO_SINK" && ! -p "$AUDIO_SINK" && ! -f "$AUDIO_SINK" ]]; then
  echo "Audio sink not found: $AUDIO_SINK (create with: mkfifo \"$AUDIO_SINK\")" >&2
  exit 1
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

OVERLAY_PID=""
FFMPEG_PID=""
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
cleanup() {
  set +e
  _stop_pid "$FFMPEG_PID"
  _stop_pid "$OVERLAY_PID"
  if [[ -n "$CREATED_OVERLAY_DIR" ]]; then
    rm -rf "$CREATED_OVERLAY_DIR"
  elif [[ "$CREATED_OVERLAY_FIFO" -eq 1 ]]; then
    rm -f "$OVERLAY_FIFO"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Overlay writer repeats the last RGBA HUD; it never touches the game FIFO.
"$PYTHON" -m env.stream_overlay \
  --status "$STATUS_PATH" \
  --fifo "$OVERLAY_FIFO" \
  --width "$OUT_W" \
  --height "$OUT_H" \
  --fps "$FPS" \
  >/dev/null &
OVERLAY_PID=$!

# Game is integer-scaled with nearest-neighbor, then the HUD is overlaid.
# Overlay input is RGBA so the game window can stay transparent.
FILTER="[0:v]scale=${GAME_W}:${GAME_H}:flags=neighbor,pad=${OVERLAY_W}:${OVERLAY_H}:${GAME_X}:${GAME_Y}:${PAD_COLOR}[base];[1:v]format=rgba[ov];[base][ov]overlay=0:0:format=auto:shortest=1,format=yuv420p[v]"

# Output target: local file for this change. A later RTMP swap belongs here.
FFMPEG_OUT=(-c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p)

if [[ -n "$AUDIO_SINK" ]]; then
  ffmpeg -hide_banner -loglevel info -y \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
    -thread_queue_size 512 \
    -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FPS" -i "$OVERLAY_FIFO" \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f s8 -ar "$AUDIO_RATE" -ac 2 -i "$AUDIO_SINK" \
    -filter_complex "$FILTER" -map "[v]" -map 2:a \
    "${FFMPEG_OUT[@]}" -c:a aac -b:a 128k -shortest \
    "$OUT" &
else
  ffmpeg -hide_banner -loglevel info -y \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
    -thread_queue_size 512 \
    -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FPS" -i "$OVERLAY_FIFO" \
    -filter_complex "$FILTER" -map "[v]" \
    "${FFMPEG_OUT[@]}" \
    "$OUT" &
fi
FFMPEG_PID=$!
wait "$FFMPEG_PID"
exit $?
