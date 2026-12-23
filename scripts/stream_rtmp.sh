#!/usr/bin/env bash
# Push the composited 720p A/V stream to the RTMP ingest in X_RTMP_URL / X_STREAM_KEY.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SINK="${1:-${POKEMON_FRAME_SINK:-/tmp/pokemon.rgb.fifo}}"
exec "$ROOT_DIR/scripts/stream_compose.sh" "$SINK" rtmp
