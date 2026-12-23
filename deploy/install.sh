#!/usr/bin/env bash
# Idempotent install of chonk-* systemd units for the Pokemon harness stream.
# Touches only ~/chonk, /etc/systemd/system/chonk-*, and (read-only check)
# /etc/credstore.encrypted/chonk.*. Never starts or stops unrelated units.
set -euo pipefail

case $- in
  *x*) set +x ;;
esac

CHONK_USER="${CHONK_USER:-dt-admin}" # pragma: allowlist secret
CHONK_GROUP="${CHONK_GROUP:-$CHONK_USER}"
CHONK_HOME="${CHONK_HOME:-/home/${CHONK_USER}/chonk}"
APP_DIR="$CHONK_HOME/app"
VENV_DIR="$CHONK_HOME/venv"
ROMS_DIR="$CHONK_HOME/roms"
ENV_FILE="$CHONK_HOME/chonk.env"
UNIT_DIR="/etc/systemd/system"
CRED_DIR="/etc/credstore.encrypted"
SYM_URL="${POKEMON_SYM_URL:-https://raw.githubusercontent.com/pret/pokered/symbols/pokeblue.sym}"
EXPECTED_SHA1="d7037c83e1ae5b39bde3c30787637ba1d4c48ce2"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$(id -u)" -eq 0 ]]; then
  SUDO=()
  RUN_AS=(sudo -u "$CHONK_USER" -H)
elif [[ "$(id -un)" == "$CHONK_USER" ]]; then
  SUDO=(sudo)
  RUN_AS=()
else
  echo "run as $CHONK_USER or root" >&2
  exit 1
fi

_as_chonk() {
  if [[ ${#RUN_AS[@]} -eq 0 ]]; then
    "$@"
  else
    "${RUN_AS[@]}" "$@"
  fi
}

if ! id "$CHONK_USER" >/dev/null 2>&1; then
  echo "user $CHONK_USER does not exist" >&2
  exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required" >&2
  exit 1
fi
if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "python3 venv/ensurepip is required (Debian: python3.13-venv)" >&2
  exit 1
fi
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg is required" >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required" >&2
  exit 1
fi

for cred in chonk.mistral_api_key chonk.x_rtmp_url chonk.x_stream_key; do
  if ! "${SUDO[@]}" test -f "$CRED_DIR/$cred"; then
    echo "missing encrypted credential: $CRED_DIR/$cred" >&2
    echo "create credentials first; see deploy/README.md" >&2
    exit 1
  fi
done

_as_chonk mkdir -p "$APP_DIR" "$VENV_DIR" "$ROMS_DIR"
_as_chonk chmod 700 "$CHONK_HOME" "$ROMS_DIR"

# Keep a checkout at ~/chonk/app. Copy from this tree when install is run
# from somewhere else; never copy ROM files.
if [[ "$(realpath "$ROOT_DIR")" != "$(realpath "$APP_DIR")" ]]; then
  if command -v rsync >/dev/null 2>&1; then
    _as_chonk rsync -a \
      --exclude '.venv/' \
      --exclude 'roms/' \
      --exclude 'runs/' \
      --exclude 'states/' \
      --exclude 'logs/' \
      --exclude 'ui/node_modules/' \
      --exclude '__pycache__/' \
      "$ROOT_DIR/" "$APP_DIR/"
  else
    echo "rsync is required to copy the checkout to $APP_DIR" >&2
    exit 1
  fi
fi

_as_chonk chmod 755 "$APP_DIR/deploy/install.sh" \
  "$APP_DIR/deploy/chonk-harness-start.sh" \
  "$APP_DIR/deploy/chonk-stream-start.sh" \
  "$APP_DIR/deploy/chonk_gym_agent.py"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  _as_chonk python3 -m venv "$VENV_DIR"
fi
_as_chonk "$VENV_DIR/bin/python" -m pip install --upgrade pip
_as_chonk "$VENV_DIR/bin/python" -m pip install -e "$APP_DIR"

# pret pokeblue.sym is a public symbols file, never a ROM.
SYM_PATH="$ROMS_DIR/pokeblue.sym"
if [[ ! -f "$SYM_PATH" ]]; then
  tmp_sym="$(_as_chonk mktemp "$ROMS_DIR/pokeblue.sym.XXXXXX")"
  curl -fsSL "$SYM_URL" -o "$tmp_sym"
  if ! grep -qE '^[0-9A-Fa-f]{2}:[0-9A-Fa-f]{4} ' "$tmp_sym"; then
    rm -f "$tmp_sym"
    echo "downloaded file does not look like a pret .sym: $SYM_URL" >&2
    exit 1
  fi
  if grep -aq $'\xCE\xED\x66\x66' "$tmp_sym"; then
    rm -f "$tmp_sym"
    echo "refusing to install a ROM-like file as pokeblue.sym" >&2
    exit 1
  fi
  _as_chonk install -m 644 "$tmp_sym" "$SYM_PATH"
  rm -f "$tmp_sym"
fi

ROM_PATH="$ROMS_DIR/pokeblue.gb"
if [[ ! -f "$ROM_PATH" ]]; then
  echo "place the ROM at $ROM_PATH (mode 600) before install" >&2
  echo "this script never downloads a ROM" >&2
  exit 1
fi
_as_chonk chmod 600 "$ROM_PATH"
if [[ -f "$ROMS_DIR/pokeblue.sav" ]]; then
  _as_chonk chmod 600 "$ROMS_DIR/pokeblue.sav"
fi

actual_sha1="$(sha1sum "$ROM_PATH" | awk '{print $1}')"
if [[ "$actual_sha1" != "$EXPECTED_SHA1" ]]; then
  echo "warning: $ROM_PATH SHA1 is $actual_sha1 (expected $EXPECTED_SHA1 for pret/US Blue)" >&2
fi

_render() {
  local src="$1"
  local dest="$2"
  sed -e "s|@CHONK_USER@|${CHONK_USER}|g" -e "s|@CHONK_HOME@|${CHONK_HOME}|g" "$src" > "$dest"
}

if [[ ! -f "$ENV_FILE" ]]; then
  rendered_env="$(_as_chonk mktemp "$CHONK_HOME/chonk.env.XXXXXX")"
  _render "$APP_DIR/deploy/chonk.env.example" "$rendered_env"
  _as_chonk install -m 600 "$rendered_env" "$ENV_FILE"
  rm -f "$rendered_env"
fi

rendered_harness="$(mktemp)"
rendered_stream="$(mktemp)"
_render "$APP_DIR/deploy/systemd/chonk-harness.service" "$rendered_harness"
_render "$APP_DIR/deploy/systemd/chonk-stream.service" "$rendered_stream"
"${SUDO[@]}" install -m 644 "$rendered_harness" "$UNIT_DIR/chonk-harness.service"
"${SUDO[@]}" install -m 644 "$rendered_stream" "$UNIT_DIR/chonk-stream.service"
rm -f "$rendered_harness" "$rendered_stream"
"${SUDO[@]}" systemctl daemon-reload
"${SUDO[@]}" systemctl enable --now chonk-harness.service
"${SUDO[@]}" systemctl enable --now chonk-stream.service
"${SUDO[@]}" systemctl restart chonk-harness.service
"${SUDO[@]}" systemctl restart chonk-stream.service

echo "installed chonk-harness.service and chonk-stream.service"
echo "health: curl -sf http://127.0.0.1:8000/api/health"
echo "logs:   journalctl -u chonk-harness -u chonk-stream -f"
