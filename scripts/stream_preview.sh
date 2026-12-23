#!/usr/bin/env bash
# Read raw RGB24 from a frame sink (FIFO or file) and write a local H.264 preview.
# Production (t5600): keep encode light — 160x144 in, nearest-neighbor scale optional.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SINK="${1:-${POKEMON_FRAME_SINK:-/tmp/pokemon.rgb.fifo}}"
OUT="${2:-/tmp/pokemon_preview.mp4}"
WIDTH="${POKEMON_FRAME_SINK_WIDTH:-160}"
HEIGHT="${POKEMON_FRAME_SINK_HEIGHT:-144}"
FPS="${POKEMON_FRAME_SINK_FPS:-59.73}"
SCALE="${POKEMON_STREAM_SCALE:-}" # e.g. 640:576 for nearest-neighbor upscale

if [[ ! -p "$SINK" && ! -f "$SINK" ]]; then
  echo "Sink not found: $SINK (create with: mkfifo \"$SINK\")" >&2
  exit 1
fi

FFMPEG_VF=()
if [[ -n "$SCALE" ]]; then
  FFMPEG_VF=(-vf "scale=${SCALE}:flags=neighbor")
fi

exec ffmpeg -hide_banner -loglevel warning -y \
  -f rawvideo -pix_fmt rgb24 -video_size "${WIDTH}x${HEIGHT}" -framerate "$FPS" -i "$SINK" \
  "${FFMPEG_VF[@]}" -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p \
  "$OUT"