# Live A/V frame sink

Optional wall-clock RGB24 video and signed-8 stereo PCM for RTMP/overlay pipelines (see `env/frame_sink.py`).

## Enable

```bash
export POKEMON_FRAME_SINK=/run/pokemon.rgb.fifo   # mkfifo first for live ffmpeg
export POKEMON_AUDIO_SINK=/run/pokemon.pcm.fifo   # optional; same wall-clock cadence as video
export POKEMON_FRAME_SINK_FPS=59.73                # default: Game Boy ~59.73 Hz
export POKEMON_AUDIO_SAMPLE_RATE=48000             # PyBoy default
```

The backend wraps the emulator in `FrameSinkEmulator` when either variable is set. One **clock thread** emits at a fixed wall-clock rate; separate **writer threads** own each FIFO/file, complete whole packets without tearing, open FIFOs with `O_NONBLOCK` (`ENXIO` = no reader yet), and reopen after `EPIPE`. The emulator only pushes the latest framebuffer and PCM chunks on each `tick()`; it never blocks on I/O. While the agent is thinking and the emulator is idle, video **holds the last frame** and audio **emits silence** at that cadence.

PyBoy 2.x (`sound_emulated=True`, 48 kHz): each `tick()` appends that frame's `sound.ndarray` (signed 8-bit stereo). A fractional sample accumulator matches PCM duration to the video frame rate over long runs; excess PCM from max-speed bursts is dropped from the front of the queue.

Real-ROM proof: `uv run python scripts/frame_sink_rom_proof.py` (requires `roms/pokeblue.gbc` from `scripts/setup_pokered.sh`) pipes through `scripts/stream_preview.sh` (H.264 + AAC when audio is set).

Preview encode (CPU-friendly for t5600):

```bash
mkfifo /run/pokemon.rgb.fifo /run/pokemon.pcm.fifo
export POKEMON_FRAME_SINK=/run/pokemon.rgb.fifo
export POKEMON_AUDIO_SINK=/run/pokemon.pcm.fifo
./scripts/dev.sh   # in another terminal
./scripts/stream_preview.sh /run/pokemon.rgb.fifo /tmp/preview.mp4
```

Optional nearest-neighbor upscale: `POKEMON_STREAM_SCALE=640:576 ./scripts/stream_preview.sh …`

## Overlay compositor

`scripts/stream_compose.sh` reads the RGB24 sink, optional PCM sink, and `POKEMON_STREAM_STATUS_PATH`, then writes a local 1280×720 H.264/AAC file. The Game Boy picture is integer-scaled 4× with nearest-neighbor (640×576) at the sink frame rate (default `GB_CGB_FPS`, 59.727500569606, or `POKEMON_FRAME_SINK_FPS` when set). A Python writer (`python -m env.stream_overlay`) redraws an RGBA HUD only when the status JSON changes and repeats the last overlay frame on its FIFO so ffmpeg never waits on Pillow. Missing, malformed, or invalid UTF-8 status keeps the last good HUD (placeholder before the first valid file). The default HUD FIFO is created `0600` inside a private temp directory.

```bash
mkfifo /run/pokemon.rgb.fifo /run/pokemon.pcm.fifo
export POKEMON_FRAME_SINK=/run/pokemon.rgb.fifo
export POKEMON_AUDIO_SINK=/run/pokemon.pcm.fifo
export POKEMON_STREAM_STATUS_PATH=/run/pokemon_status.json
./scripts/dev.sh   # in another terminal
./scripts/stream_compose.sh /run/pokemon.rgb.fifo /tmp/compose.mp4
```

`POKEMON_STREAM_WIDTH` / `POKEMON_STREAM_HEIGHT` may be `1920`×`1080` (6× scale). 1280×720 is the default: on this compositor graph, unpaced encode stayed well above realtime at 720p and only ~1.6× at 1080p on a 4-core VM, which is too little headroom for an older t5600 CPU.

File output stays the default (`./scripts/stream_compose.sh fifo out.mp4`). Live publish is `./scripts/stream_rtmp.sh fifo` or `./scripts/stream_compose.sh fifo rtmp`.

## RTMP publish (X Media Studio)

Set the ingest from the environment; the publisher joins them as `${X_RTMP_URL%/}/${X_STREAM_KEY}`:

```bash
export X_RTMP_URL=rtmps://ingest.example/app
export X_STREAM_KEY=...
export POKEMON_FRAME_SINK=/run/pokemon.rgb.fifo
export POKEMON_AUDIO_SINK=/run/pokemon.pcm.fifo
export POKEMON_STREAM_STATUS_PATH=/run/pokemon_status.json
./scripts/stream_rtmp.sh /run/pokemon.rgb.fifo
```

The key and joined URL are never printed, logged, or written to disk. `scripts/stream_compose.sh` drops `bash -x` before touching those variables. `deploy/chonk-stream-start.sh` reads `X_RTMP_URL` and `X_STREAM_KEY` from `$CREDENTIALS_DIRECTORY`. `python -m env.stream_rtmp --run-ffmpeg` joins the publish URL in-process and passes it to native ffmpeg (`-f flv`, `-rw_timeout`, `-tls_verify 1` for `rtmps://`). ffmpeg stderr is piped through a redactor so `Output #0, flv, to ...` and error lines cannot leak the key into the journal. Missing `X_RTMP_URL` or `X_STREAM_KEY` fails with a message that names the variable only. `POKEMON_STREAM_PRINT_ARGS=1 ./scripts/stream_compose.sh --print-args` prints the encode args with the destination replaced by `[redacted]/[redacted]`. The joined URL is on ffmpeg argv and is visible only to the service user and root (`ProtectProc=invisible`).

Each raw FIFO input is opened with `-probesize 32 -analyzeduration 0`. The format is already fully specified; ffmpeg's default audio probe otherwise reads about five seconds of live PCM before encoding, which stalls the wall-clock sink and freezes the publisher.

RTMP output is 1280×720 H.264 (`libx264`, `veryfast`, CPU), `yuv420p`, 60 fps, keyframe every 2 seconds (`-g 120`, `-keyint_min 120`, scene cut off), 4000 kbps CBR-ish (`maxrate`/`bufsize`), AAC 128 kbps 48 kHz stereo, FLV mux. 60 fps is used because the Game Boy sink is ~59.73 Hz and X accepts 60 fps; 30 fps would drop every other source frame. 4000 kbps sits in the 2500–4500 kbps range that still holds realtime on an older multi-core Xeon. File-output mode keeps the previous ultrafast encode at the sink frame rate.

Live RTMP FIFO inputs go through `env.stream_feeder`. File recordings keep EOF-driven capture unless `POKEMON_STREAM_HOLD_LAST=1`. The feeder opens the harness RGB/PCM FIFOs `O_RDWR`, so a harness restart never delivers EOF to ffmpeg. While no fresh frames arrive it repeats the last frame at a constant rate and pads audio with silence. Overlay status keeps the last good HUD and shows `chonk is rebooting` until frames resume. Status text is allowlisted and sanitized before it is written or rendered: paths, URLs, hosts, key-like tokens, and tracebacks never reach the HUD; error dumps become `chonk is thinking...`.

If the RTMP connection drops, this process restarts ffmpeg and keeps the overlay writer and feeder alive so the emulator does not need to restart. FIFO writers reopen when the new reader appears. Native ffmpeg times out a stalled ingest after 8 seconds (`-rw_timeout`) so it counts as a failed attempt. A publish that stays up at least 20 seconds resets the failure count; shorter attempts, including handshake timeouts, do not. After five consecutive short failures, the script exits nonzero. A supervisor can then restart the publisher. SIGINT/SIGTERM reaps the publisher process group, including ffmpeg blocked on FIFO open, so readers are not left wedged. `rtmps://` destinations enable TLS peer verification. `POKEMON_STREAM_DURATION` still caps a run for proofs; a clean ffmpeg exit (duration) ends the script with status 0. File-capture inputs that are regular files still end on EOF.

Real-ROM overlay proof: `uv run python scripts/stream_compose_rom_proof.py` (needs `roms/pokeblue.gbc` and `roms/pokeblue.sym`). The proof drives scripted buttons through title, Oak intro, and the bedroom. Status JSON location/badges/party HP come from `env.gamestate.read_game_status`; `action` is the button just pressed; `reasoning` is labeled as a scripted placeholder. Until a map is entered after New Game or Continue, the reader reports location `title screen` and empty party/badges — boot `wCurMap` is 0, which would otherwise look like Pallet Town. The session check uses `wStatusFlags6` bit 0 (`BIT_GAME_TIMER_COUNTING`), `wCurMapTileset` bit 7 (`BIT_NO_PREVIOUS_MAP`), and `wCurMapHeight`, because a cartridge save restores the timer bit on the main menu and New Game keeps that bit through Oak's speech before `LoadMapHeader` runs. Sprite updates are ignored: Gen 1 writes `$ff` to `wUpdateSpritesEnabled` during battle wipes and Pokecenter heals.

## Overlay status JSON

When `POKEMON_STREAM_STATUS_PATH` is set, the gym agent writes a small JSON file each turn (location, current goal label, badges, party HP with optional level, last action, reasoning snippet). Writes use a temp file, `fsync`, and `rename` so readers never see a partial document. The writer allowlists those fields and redacts path-like, URL-like, host, and key-like text. LLM failures write `chonk is thinking...` instead of the error body.

Schema:

```json
{
  "location": "Pallet Town",
  "map_id": 0,
  "goal": "Reach Viridian City",
  "badges": ["Boulder"],
  "party_hp": [{"name": "Sparky", "hp": 18, "max_hp": 20, "level": 5}],
  "action": "walk north",
  "reasoning": "Leave town toward Route 1.",
  "model": "stub"
}
```

## ROM and `.sym` (retail Blue)

`env/gamestate.py` reads badges, party HP, and map names via labels from a `.sym` file.

| Variable | Purpose |
|---|---|
| `POKEMON_ROM_PATH` | Absolute path to Drake's retail ROM (not committed) |
| `POKEMON_SYM_PATH` | Absolute path to the label file (e.g. pret's `pokeblue.sym`) |
| `POKEMON_SAV_PATH` | Optional 32 KiB Gen 1 battery save loaded into cartridge RAM before boot when its stem matches the ROM |
| `POKEMON_AGENT_MEMORY_PATH` | Optional Gym Agent memory file (notes, walls, visited maps, milestones). Default `<POKEMON_SAV_PATH>.memory.json`. Live notes use `<memory>.live`; the committed file stays keyed to the last in-game save |
| `POKEMON_SAV_WRITEBACK_PATH` | Where in-game SRAM is written (default `<sav>.live`). Loaded on boot when valid and newer than the source |
| `POKEMON_SAV_WRITEBACK_INTERVAL_SEC` | Seconds between atomic SRAM writebacks (default `60`; `0` disables the interval, stop still writes) |
| `POKEMON_INGAME_SAVE_INTERVAL_SEC` | Seconds between Gym Agent START→SAVE writes while a matching Gen 1 battery save is loaded (default `1800`; `0` disables) |
| `POKEMON_STOP_AFTER_BADGE` | Stop the Gym Agent after a badge or Champion (`1`). Unset/`0` keeps the stream playing toward the next goal |

pret's `pokeblue.sym` matches ROMs that pass `make compare` in [pret/pokered](https://github.com/pret/pokered) — i.e. the US retail **Pokemon Blue Version 1.0** SHA1:

```
pokeblue.gbc  d7037c83e1ae5b39bde3c30787637ba1d4c48ce2
```

Verify a retail dump with `sha1sum your.gb` against that value (or build locally with `scripts/setup_pokered.sh` and `make compare`). EU revisions or bad dumps will not match; RAM labels would be wrong without a matching sym/ROM pair.

RGBDS is only needed to **build** ROM+sym from source on dev machines. On t5600 with Drake's ROM, set `POKEMON_ROM_PATH` + `POKEMON_SYM_PATH` to the pret `pokeblue.sym` copied beside the repo; no RGBDS required.

## Mistral (Chonk stream)

```bash
export POKEMON_LLM_PROVIDER=mistral
export MISTRAL_API_KEY=...
export POKEMON_AGENT_MODEL=<mistral-model-id>   # Drake sets 5 Flash id here
export POKEMON_MAX_COMPLETION_TOKENS=1024         # default cap per completion
```

Gym agent turn budget (see `harness.llm.gym_agent_llm_turn_budget()`): up to 10 history turns (text), **one PNG screenshot** per turn, tools attached, `max_tokens` default 1024, `reasoning.effort=low` when supported.

## Headless gym agent (systemd / Chonk)

Host units, credentials, and install steps: [deploy/README.md](../deploy/README.md).

The UI sends `POST /api/harness/{id}/play`; the agent process is `python -m harness.examples.gym_agent` (see `agents.yaml`). With `POKEMON_ROM_PATH` set, **omit** `rom` on play so the backend uses the configured ROM even when other ROMs exist under `roms/`.

```bash
# Example unit `ExecStart` + one-shot play (backend already on :8000):
export POKEMON_ROM_PATH=/path/to/pokeblue.gbc
export POKEMON_SYM_PATH=/path/to/pokeblue.sym
export POKEMON_LLM_PROVIDER=mistral
export MISTRAL_API_KEY=...
export POKEMON_AGENT_MODEL=<mistral-model-id>

python -m harness.examples.gym_agent
# After the agent registers, trigger play (no ROM in body → configured default):
curl -s -X POST "http://127.0.0.1:8000/api/harness/${HARNESS_ID}/play" \
  -H 'Content-Type: application/json' -d '{}'
```

To pin the configured ROM explicitly from the launcher API, pass `"rom": "@configured"`.