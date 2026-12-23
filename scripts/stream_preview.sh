#!/usr/bin/env bash
# Read raw RGB24 (and optional signed-8 stereo PCM) from frame/audio sinks and write H.264+AAC MP4.
# Production (t5600): keep encode light — 160x144 in, nearest-neighbor scale optional.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SINK="${1:-${POKEMON_FRAME_SINK:-/tmp/pokemon.rgb.fifo}}"
OUT="${2:-/tmp/pokemon_preview.mp4}"
AUDIO_SINK="${POKEMON_AUDIO_SINK:-}"
WIDTH="${POKEMON_FRAME_SINK_WIDTH:-160}"
HEIGHT="${POKEMON_FRAME_SINK_HEIGHT:-144}"
FPS="${POKEMON_FRAME_SINK_FPS:-59.73}"
AUDIO_RATE="${POKEMON_AUDIO_SAMPLE_RATE:-48000}"
SCALE="${POKEMON_STREAM_SCALE:-}" # e.g. 640:576 for nearest-neighbor upscale
# Optional wall-time cap (proof scripts); live streams omit this and end when writers close.
DURATION="${POKEMON_STREAM_DURATION:-}"
DURATION_ARGS=()
if [[ -n "$DURATION" ]]; then
  DURATION_ARGS=(-t "$DURATION")
fi

if [[ ! -p "$SINK" && ! -f "$SINK" ]]; then
  echo "Video sink not found: $SINK (create with: mkfifo \"$SINK\")" >&2
  exit 1
fi
if [[ -n "$AUDIO_SINK" && ! -p "$AUDIO_SINK" && ! -f "$AUDIO_SINK" ]]; then
  echo "Audio sink not found: $AUDIO_SINK (create with: mkfifo \"$AUDIO_SINK\")" >&2
  exit 1
fi

FFMPEG_VF=()
if [[ -n "$SCALE" ]]; then
  FFMPEG_VF=(-vf "scale=${SCALE}:flags=neighbor")
fi

if [[ -n "$AUDIO_SINK" ]]; then
  exec ffmpeg -hide_banner -loglevel warning -y \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
    -thread_queue_size 512 \
    "${DURATION_ARGS[@]}" -f s8 -ar "$AUDIO_RATE" -ac 2 -i "$AUDIO_SINK" \
    "${FFMPEG_VF[@]}" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
    -c:a aac -b:a 128k -shortest \
    "$OUT"
fi

exec ffmpeg -hide_banner -loglevel warning -y \
  -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
  "${FFMPEG_VF[@]}" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  "$OUT"