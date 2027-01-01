#!/usr/bin/env bash
# Supervised backend + gym agent for chonk-harness.service.
# Loads MISTRAL_API_KEY from systemd credentials; never prints secret values.
set -euo pipefail

case $- in
  *x*) set +x ;;
esac

CHONK_HOME="${CHONK_HOME:-/home/dt-admin/chonk}" # pragma: allowlist secret
APP_DIR="${CHONK_APP_DIR:-$CHONK_HOME/app}"
VENV_DIR="${CHONK_VENV_DIR:-$CHONK_HOME/venv}"
PYTHON="${VENV_DIR}/bin/python"
RUNTIME_DIR="${RUNTIME_DIRECTORY:-${CHONK_RUNTIME_DIR:-/run/chonk}}"
BACKEND_URL="http://127.0.0.1:8000"

if [[ ! -x "$PYTHON" ]]; then
  echo "venv python not found: $PYTHON" >&2
  exit 1
fi

_read_cred() {
  local name="$1"
  local path="${CREDENTIALS_DIRECTORY:-}/$name"
  if [[ -z "${CREDENTIALS_DIRECTORY:-}" || ! -f "$path" ]]; then
    echo "missing systemd credential: $name" >&2
    exit 1
  fi
  # Strip a single trailing newline if the encrypt input had one.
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

MISTRAL_API_KEY="$(_read_cred chonk.mistral_api_key)"
export MISTRAL_API_KEY
unset -f _read_cred

export POKEMON_LLM_PROVIDER="${POKEMON_LLM_PROVIDER:-mistral}"
export POKEMON_AGENT_MODEL="${POKEMON_AGENT_MODEL:-mistral-5-flash}"
export POKEMON_BUDGET_USD="${POKEMON_BUDGET_USD:-500}"
export POKEMON_ROM_PATH="${POKEMON_ROM_PATH:-$CHONK_HOME/roms/pokeblue.gb}"
export POKEMON_SYM_PATH="${POKEMON_SYM_PATH:-$CHONK_HOME/roms/pokeblue.sym}"
export POKEMON_FRAME_SINK="${POKEMON_FRAME_SINK:-$RUNTIME_DIR/pokemon.rgb.fifo}"
export POKEMON_AUDIO_SINK="${POKEMON_AUDIO_SINK:-$RUNTIME_DIR/pokemon.pcm.fifo}"
export POKEMON_STREAM_STATUS_PATH="${POKEMON_STREAM_STATUS_PATH:-$RUNTIME_DIR/status.json}"
export POKEMON_LOAD_STATE="${POKEMON_LOAD_STATE:-}"
if [[ -z "${POKEMON_SAV_PATH:-}" && -f "$CHONK_HOME/roms/pokeblue.sav" ]]; then
  POKEMON_SAV_PATH="$CHONK_HOME/roms/pokeblue.sav"
fi
export POKEMON_SAV_PATH="${POKEMON_SAV_PATH:-}"
export POKEMON_SAV_WRITEBACK_PATH="${POKEMON_SAV_WRITEBACK_PATH:-}"
export POKEMON_SAV_WRITEBACK_INTERVAL_SEC="${POKEMON_SAV_WRITEBACK_INTERVAL_SEC:-60}"
POKEMON_HOLD_AT_TITLE="${POKEMON_HOLD_AT_TITLE:-0}"

_is_truthy() {
  local val="${1:-}"
  val="${val#"${val%%[![:space:]]*}"}"
  val="${val%"${val##*[![:space:]]}"}"
  val="$(printf '%s' "$val" | tr '[:upper:]' '[:lower:]')"
  case "$val" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

if [[ -n "$POKEMON_SAV_PATH" && ! -f "$POKEMON_SAV_PATH" ]]; then
  echo "battery save not found: $POKEMON_SAV_PATH" >&2
  exit 1
fi

if [[ ! -f "$POKEMON_ROM_PATH" ]]; then
  echo "ROM not found: $POKEMON_ROM_PATH" >&2
  exit 1
fi
if [[ ! -f "$POKEMON_SYM_PATH" ]]; then
  echo "symbol file not found: $POKEMON_SYM_PATH" >&2
  exit 1
fi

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

UVICORN_PID=""
AGENT_PID=""

_stop_pid() {
  local pid="$1"
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  kill "$pid" 2>/dev/null || true
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid" 2>/dev/null || true
      return 0
    fi
    sleep 0.2
  done
  kill -9 "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}

cleanup() {
  set +e
  _stop_pid "$AGENT_PID"
  _stop_pid "$UVICORN_PID"
}
trap cleanup EXIT
trap 'exit 143' INT TERM

cd "$APP_DIR"

"$PYTHON" -m uvicorn env.app:app --host 127.0.0.1 --port 8000 &
UVICORN_PID=$!

deadline=$((SECONDS + 30))
until curl -sf "$BACKEND_URL/api/health" >/dev/null 2>&1; do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    echo "uvicorn exited before becoming healthy" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "timed out waiting for $BACKEND_URL/api/health" >&2
    exit 1
  fi
  sleep 0.2
done

# The registry reuses a Gym Agent id across process restarts. Wait until
# updated_at changes so Play is not sent to a stale disconnected record.
prev_updated="$("$PYTHON" - <<'PY'
import json, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/api/harness/list", timeout=2) as resp:
        records = json.load(resp)
except Exception:
    records = []
for record in records:
    if record.get("name") == "Gym Agent":
        print(record.get("updated_at") or "")
        break
PY
)"

"$PYTHON" "$APP_DIR/deploy/chonk_gym_agent.py" &
AGENT_PID=$!

harness_id=""
deadline=$((SECONDS + 30))
while [[ -z "$harness_id" ]]; do
  if ! kill -0 "$AGENT_PID" 2>/dev/null; then
    echo "gym agent exited before registering" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "timed out waiting for gym agent registration" >&2
    exit 1
  fi
  harness_id="$(PREV_UPDATED="$prev_updated" "$PYTHON" - <<'PY'
import json, os, urllib.request
prev = os.environ.get("PREV_UPDATED", "")
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/api/harness/list", timeout=2) as resp:
        records = json.load(resp)
except Exception:
    raise SystemExit(0)
for record in records:
    hid = record.get("id")
    updated = record.get("updated_at") or ""
    if record.get("name") == "Gym Agent" and hid and updated and updated != prev:
        print(hid)
        break
PY
)"
  if [[ -z "$harness_id" ]]; then
    sleep 0.2
  fi
done

if _is_truthy "$POKEMON_HOLD_AT_TITLE"; then
  start_payload="$("$PYTHON" -c 'import json, sys; print(json.dumps({"harness_id": sys.argv[1]}))' "$harness_id")"
  if ! curl -sf -X POST "$BACKEND_URL/api/run/start" \
    -H "Content-Type: application/json" -d "$start_payload" >/dev/null; then
    echo "failed to start emulator run for title hold" >&2
    exit 1
  fi
  if ! curl -sf -X POST "$BACKEND_URL/api/speed" \
    -H "Content-Type: application/json" -d '{"mode":"1x"}' >/dev/null; then
    echo "failed to set emulator speed to 1x for title hold" >&2
    exit 1
  fi
else
  # Empty body: backend uses POKEMON_ROM_PATH. Do not log secrets.
  if ! curl -sf -X POST "$BACKEND_URL/api/harness/${harness_id}/play" \
    -H "Content-Type: application/json" -d '{}' >/dev/null; then
    echo "failed to start gym agent play" >&2
    exit 1
  fi
fi

deadline=$((SECONDS + 30))
until "$PYTHON" -c 'import json,urllib.request; h=json.load(urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2)); raise SystemExit(0 if h.get("active_run") else 1)'; do
  if ! kill -0 "$AGENT_PID" 2>/dev/null; then
    echo "gym agent exited before the run started" >&2
    exit 1
  fi
  if (( SECONDS >= deadline )); then
    echo "timed out waiting for the emulator run to start" >&2
    exit 1
  fi
  sleep 0.2
done

if _is_truthy "$POKEMON_HOLD_AT_TITLE"; then
  echo "chonk-harness ready (holding at Title Screen; GymAgent idle with 0 LLM calls; POST $BACKEND_URL/api/harness/${harness_id}/play to adopt emulator and start agent)"
else
  echo "chonk-harness ready (gym agent playing)"
fi

# Exit if either child dies so systemd can restart the whole unit.
while true; do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    echo "uvicorn exited" >&2
    wait "$UVICORN_PID" || true
    exit 1
  fi
  if ! kill -0 "$AGENT_PID" 2>/dev/null; then
    echo "gym agent exited" >&2
    wait "$AGENT_PID" || true
    exit 1
  fi
  sleep 1
done
