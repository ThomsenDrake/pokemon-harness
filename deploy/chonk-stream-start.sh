#!/usr/bin/env bash
# RTMP compositor for chonk-stream.service.
# Loads X_RTMP_URL and X_STREAM_KEY from systemd credentials; never prints them.
set -euo pipefail

case $- in
  *x*) set +x ;;
esac

CHONK_HOME="${CHONK_HOME:-/home/dt-admin/chonk}" # pragma: allowlist secret
APP_DIR="${CHONK_APP_DIR:-$CHONK_HOME/app}"
VENV_DIR="${CHONK_VENV_DIR:-$CHONK_HOME/venv}"
RUNTIME_DIR="${CHONK_RUNTIME_DIR:-/run/chonk}"

# Confirm credential files exist. The publisher reads them from
# CREDENTIALS_DIRECTORY; this shell never exports or prints the values.
for _cred_name in chonk.x_rtmp_url chonk.x_stream_key; do
  _cred_path="${CREDENTIALS_DIRECTORY:-}/$_cred_name"
  if [[ -z "${CREDENTIALS_DIRECTORY:-}" || ! -s "$_cred_path" ]]; then
    echo "missing systemd credential: $_cred_name" >&2
    exit 1
  fi
done
unset _cred_name _cred_path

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
