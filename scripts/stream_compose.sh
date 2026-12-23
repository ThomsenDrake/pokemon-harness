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
FPS="${POKEMON_FRAME_SINK_FPS:-59.73}"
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
if [[ -z "$OVERLAY_FIFO" ]]; then
  OVERLAY_FIFO="$(mktemp -u "${TMPDIR:-/tmp}/pokemon_overlay.XXXXXX.fifo")"
  mkfifo "$OVERLAY_FIFO"
  CREATED_OVERLAY_FIFO=1
elif [[ ! -p "$OVERLAY_FIFO" ]]; then
  mkfifo "$OVERLAY_FIFO"
fi

DURATION_ARGS=()
if [[ -n "$DURATION" ]]; then
  DURATION_ARGS=(-t "$DURATION")
fi

OVERLAY_PID=""
cleanup() {
  if [[ -n "$OVERLAY_PID" ]] && kill -0 "$OVERLAY_PID" 2>/dev/null; then
    kill "$OVERLAY_PID" 2>/dev/null || true
    wait "$OVERLAY_PID" 2>/dev/null || true
  fi
  if [[ "$CREATED_OVERLAY_FIFO" -eq 1 ]]; then
    rm -f "$OVERLAY_FIFO"
  fi
}
trap cleanup EXIT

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
FILTER="[0:v]scale=${GAME_W}:${GAME_H}:flags=neighbor,pad=${OVERLAY_W}:${OVERLAY_H}:${GAME_X}:${GAME_Y}:${PAD_COLOR}[base];[1:v]format=rgba[ov];[base][ov]overlay=0:0:format=auto,format=yuv420p[v]"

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
    "$OUT"
else
  ffmpeg -hide_banner -loglevel info -y \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
    -thread_queue_size 512 \
    -f rawvideo -pix_fmt rgba -video_size "${OVERLAY_W}x${OVERLAY_H}" -framerate "$FPS" -i "$OVERLAY_FIFO" \
    -filter_complex "$FILTER" -map "[v]" \
    "${FFMPEG_OUT[@]}" \
    "$OUT"
fi
