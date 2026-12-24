#!/usr/bin/env bash
# RTMP compositor for chonk-stream.service.
# Loads X_RTMP_URL and X_STREAM_KEY from systemd credentials; never prints them.
set -euo pipefail

case $- in
  *x*) set +x ;;
esac

CHONK_HOME="${CHONK_HOME:-/home/[REDACTED]/chonk}" # pragma: allowlist secret
APP_DIR="${CHONK_APP_DIR:-$CHONK_HOME/app}"
VENV_DIR="${CHONK_VENV_DIR:-$CHONK_HOME/venv}"
RUNTIME_DIR="${CHONK_RUNTIME_DIR:-/run/chonk}"

_read_cred() {
  local name="$1"
  local path="${CREDENTIALS_DIRECTORY:-}/$name"
  if [[ -z "${CREDENTIALS_DIRECTORY:-}" || ! -f "$path" ]]; then
    echo "missing systemd credential: $name" >&2
    exit 1
  fi
  local value
  value="$(cat "$path")"
  value="${value%$'\n'}"
  value="${value%$'\r'}"
  if [[ -z "$value" ]]; then
    echo "empty systemd credential: $name" >&2
    exit 1
  fi
  printf '%s' "$value"
}

X_RTMP_URL="$(_read_cred chonk.x_rtmp_url)"
X_STREAM_KEY="$(_read_cred chonk.x_stream_key)"
export X_RTMP_URL X_STREAM_KEY
unset -f _read_cred

export POKEMON_FRAME_SINK="${POKEMON_FRAME_SINK:-$RUNTIME_DIR/pokemon.rgb.fifo}"
export POKEMON_AUDIO_SINK="${POKEMON_AUDIO_SINK:-$RUNTIME_DIR/pokemon.pcm.fifo}"
export POKEMON_STREAM_STATUS_PATH="${POKEMON_STREAM_STATUS_PATH:-$RUNTIME_DIR/status.json}"
export POKEMON_STREAM_OVERLAY_FIFO="${POKEMON_STREAM_OVERLAY_FIFO:-$RUNTIME_DIR/hud.rgba.fifo}"
export POKEMON_STREAM_PYTHON="${POKEMON_STREAM_PYTHON:-$VENV_DIR/bin/python}"

mkdir -p "$RUNTIME_DIR"
chmod 700 "$RUNTIME_DIR"

_ensure_fifo() {
  local path="$1"
  if [[ -p "$path" ]]; then
    return 0
  fi
  if [[ -e "$path" ]]; then
    echo "refusing to replace non-FIFO path: $path" >&2
    exit 1
  fi
  mkfifo -m 600 "$path"
}

_ensure_fifo "$POKEMON_FRAME_SINK"
_ensure_fifo "$POKEMON_AUDIO_SINK"
_ensure_fifo "$POKEMON_STREAM_OVERLAY_FIFO"

cd "$APP_DIR"
exec "$APP_DIR/scripts/stream_compose.sh" "$POKEMON_FRAME_SINK" rtmp
