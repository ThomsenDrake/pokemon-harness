# Chonk systemd deploy

Runs the harness and the 720p RTMP stream as `chonk-*` systemd units on a
Debian 13 host. Units survive reboot, restart after a crash, and keep secrets
in systemd credentials rather than a plaintext environment file.

This tree is installed by you on the host. Layout:

| Path | Purpose |
|---|---|
| `/home/dt-admin/chonk/app` | git checkout | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/venv` | `python3 -m venv` + pip | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/roms/pokeblue.gb` | ROM, mode 600 | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/roms/pokeblue.sav` | Gen 1 battery save (`POKEMON_SAV_PATH`) | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/roms/pokeblue.sav.live` | periodic/stop SRAM writeback; loaded on boot when newer and valid; original `.sav` stays unchanged | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/roms/pokeblue.sav.memory.json` | Gym Agent notes/walls/maps/milestones keyed to the last battery save (`POKEMON_AGENT_MEMORY_PATH` overrides). Live notes use `.memory.json.live` | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/roms/pokeblue.sym` | pret RAM labels (`POKEMON_SYM_PATH`) | <!-- pragma: allowlist secret -->
| `/home/dt-admin/chonk/chonk.env` | non-secret settings, including `POKEMON_BUDGET_USD` | <!-- pragma: allowlist secret -->
| `/run/chonk/` | runtime FIFOs and overlay status, mode 0700; owned by the stream unit |
| `/etc/systemd/system/chonk-harness.service` | backend + gym agent |
| `/etc/systemd/system/chonk-stream.service` | hold-last compositor + RTMP publisher |
| `/etc/credstore.encrypted/chonk.*` | host-key encrypted credentials |

Units run as `dt-admin`. They write only under `~/chonk` and `/run/chonk`. <!-- pragma: allowlist secret -->
They do not manage other services or LUKS volumes.

## ROM and symbols

`env/gamestate.py` needs pret's `pokeblue.sym` to read badges, party HP, and
map names. That file is a public symbols artifact, not a ROM:

```
https://raw.githubusercontent.com/pret/pokered/symbols/pokeblue.sym
```

`deploy/install.sh` downloads it to `~/chonk/roms/pokeblue.sym` when missing
and sets `POKEMON_SYM_PATH` to that path. RGBDS is not required on the host.

The matching ROM is US Pokemon Blue, SHA1
`d7037c83e1ae5b39bde3c30787637ba1d4c48ce2`. Copy your dump to
`~/chonk/roms/pokeblue.gb` (`chmod 600`). Install never downloads a ROM.

Set `POKEMON_SAV_PATH=/home/[REDACTED]/chonk/roms/pokeblue.sav` in `chonk.env`. <!-- pragma: allowlist secret -->
The harness reads that 32 KiB file into cartridge RAM before boot. PyBoy does
not load a `.sav` beside the ROM: with no `ram_file`, it only auto-loads
`<rom>.ram` (`pokeblue.gb.ram` here). The backend never passed `ram_file`, so
`pokeblue.sav` was ignored. A later savestate load also replaces cartridge
RAM, which hides CONTINUE even if SRAM was present at boot.

The original `.sav` is opened read-only. Cartridge RAM is written atomically
to `POKEMON_SAV_WRITEBACK_PATH`, default `pokeblue.sav.live` next to the
source, every `POKEMON_SAV_WRITEBACK_INTERVAL_SEC` seconds (default 60) and
on clean emulator stop. Restarting the unit loads the `.live` file when it
is a valid Gen 1 save and newer than the source; otherwise it loads
`POKEMON_SAV_PATH`. The save stem must match the ROM stem (`pokeblue.sav` with `pokeblue.gb`); another ROM leaves that file unused.

Leave `POKEMON_LOAD_STATE` empty. A savestate restore (`/api/load-state`,
including the default `bedroom` checkpoint) replaces cartridge RAM. When
`POKEMON_SAV_PATH` is set, startup skips that checkpoint so CONTINUE still
sees the battery save. Reset stops the run; the next Play constructs a new
emulator and uses the same boot selection. An explicit later checkpoint
load still restores that savestate's RAM.

## One-time credentials

Secrets must not live in `chonk.env`, the unit files, or shell history.
Create host-key-bound encrypted credentials from stdin:

```bash
sudo systemd-creds setup
sudo install -d -m 0700 /etc/credstore.encrypted

# Prefer a silent prompt so the value is not typed into history:
read -rsp 'MISTRAL_API_KEY: ' MISTRAL_API_KEY; echo
printf %s "$MISTRAL_API_KEY" | sudo systemd-creds encrypt --name=chonk.mistral_api_key - /etc/credstore.encrypted/chonk.mistral_api_key
unset MISTRAL_API_KEY

read -rsp 'X_RTMP_URL: ' X_RTMP_URL; echo
printf %s "$X_RTMP_URL" | sudo systemd-creds encrypt --name=chonk.x_rtmp_url - /etc/credstore.encrypted/chonk.x_rtmp_url
unset X_RTMP_URL

read -rsp 'X_STREAM_KEY: ' X_STREAM_KEY; echo
printf %s "$X_STREAM_KEY" | sudo systemd-creds encrypt --name=chonk.x_stream_key - /etc/credstore.encrypted/chonk.x_stream_key
unset X_STREAM_KEY
```

`--name=` must match the credential filename. systemd refuses to load an
encrypted blob whose embedded name differs from the file name, so the
`chonk.` prefix is part of both. systemd decrypts them into
`$CREDENTIALS_DIRECTORY` for that unit only. The start scripts export the
secret into the service process environment and never print it. The stream
start script reads `X_RTMP_URL` and `X_STREAM_KEY` from those files.
`env.stream_rtmp` joins the publish URL in-process and passes it to native
ffmpeg. The key is on ffmpeg argv and is visible only to the service user
and root. `ProtectProc=invisible` hides that argv from other users. ffmpeg
stderr is redacted before it reaches the journal.

## Install

On the host, as `dt-admin` (passwordless sudo): <!-- pragma: allowlist secret -->

```bash
# checkout
mkdir -p ~/chonk
git clone --branch pokemon-harness <repo-url> ~/chonk/app   # or copy an existing checkout

# ROM (never fetched by install)
install -d -m 700 ~/chonk/roms
install -m 600 /path/to/pokeblue.gb ~/chonk/roms/pokeblue.gb
# battery save used by POKEMON_SAV_PATH:
# install -m 600 /path/to/pokeblue.sav ~/chonk/roms/pokeblue.sav

# credentials (see above), then:
~/chonk/app/deploy/install.sh
```

`install.sh` is idempotent. It creates the venv with `python3 -m venv`,
installs the package with that venv's pip, fetches `pokeblue.sym` if needed,
writes the `chonk-*.service` units with this host user and `~/chonk` filled
in, runs `daemon-reload`, and `enable --now` / restart of those two units.

Host packages: `python3.13-venv`, `ffmpeg` with libx264, `curl`, `rsync`.
No uv and no system-wide pip.

Default budget in the unit and `chonk.env` is `POKEMON_BUDGET_USD=500`.
Edit `~/chonk/chonk.env` and restart `chonk-harness` to change it. When the
run spend reaches the budget, the gym agent emits `budget_exceeded`, stops
LLM calls, and returns to idle. The systemd unit stays up; it does not
crash-loop. The emulator session and frame sink keep running so the stream
stays alive.

If the Mistral key is missing or the API errors, the gym agent emits
`llm_error` and skips the turn. The harness process stays up.

## Update

```bash
cd ~/chonk/app
git pull
~/chonk/venv/bin/python -m pip install -e ~/chonk/app
sudo systemctl restart chonk-harness.service
```

`git pull` alone is enough for editable Python code; reinstall if
`pyproject.toml` dependencies changed. After the one-time stream switchover
below, restart **only** `chonk-harness` for gameplay updates. Restarting the
harness must not restart the stream.

### One-time switchover (stream stays independent of harness restarts)

This change edits both unit files. `daemon-reload` is required. Switching
over needs **one** final `chonk-stream` restart; that restart drops the
current RTMP session. After it, harness restarts leave the broadcast up.

```bash
cd ~/chonk/app
git pull
~/chonk/venv/bin/python -m pip install -e ~/chonk/app
# install.sh writes the new units, but do not let a casual update restart
# the live stream twice. Render and install units, then:
sudo systemctl daemon-reload
sudo systemctl restart chonk-stream.service
sudo systemctl restart chonk-harness.service
```

Confirm the stream unit is no longer bound to the harness:

```bash
systemctl show chonk-stream.service -p Requires -p BindsTo -p PartOf -p Wants -p After
systemctl restart chonk-harness.service
systemctl is-active chonk-stream.service   # must stay active
```

## Logs and health

```bash
journalctl -u chonk-harness -u chonk-stream -f
journalctl -u 'chonk-*' -n 100 --no-pager

systemctl status chonk-harness.service chonk-stream.service
curl -sf http://127.0.0.1:8000/api/health
curl -sf http://127.0.0.1:8000/api/harness/list
ls -l /run/chonk
```

The backend listens on `127.0.0.1:8000` only.

## Unit relationship

`chonk-harness.service` starts uvicorn, the gym agent, and
`POST /api/harness/<id>/play`. It writes RGB/PCM into FIFOs under `/run/chonk`.

`chonk-stream.service` owns `/run/chonk`, holds those FIFOs open, and feeds
ffmpeg at a constant 60 fps. If the harness writer disappears, the feeder
repeats the last frame and silent audio so the RTMP push never sees EOF.
The overlay keeps the last `status.json` and shows `chonk is rebooting` in
the thoughts panel until fresh frames return.

The units use `Wants=` / `After=` only. Restarting or crashing
`chonk-harness` does **not** stop `chonk-stream`. `chonk-stream` keeps
`Restart=always` with `StartLimitIntervalSec=0`.

## Hardening

Both units set `NoNewPrivileges=yes`, `ProtectSystem=strict`,
`ProtectHome=read-only`, `PrivateTmp=yes`, and `ReadWritePaths=` limited to
`/home/dt-admin/chonk` and `/run/chonk`. <!-- pragma: allowlist secret -->
`chonk-stream.service` also sets `ProtectProc=invisible` and
`ProcSubset=pid` so other users cannot read ffmpeg argv. The stream key is
visible only to the service user and root.
