# Pokémon LLM Harness

When an agent gets stuck, rewind to the turn where it went wrong. You can
inspect the screen, the exact prompt, the tool call and the result side by side.
Then branch from a checkpoint and try a different instruction.

![Gameplay and the corresponding agent trace](docs/assets/demo-page.png)

## What a checkpoint saves

Restoring the emulator alone leaves the agent with memories of events that
haven’t happened yet. A checkpoint pairs the game state with the agent’s
history and notes. When you rewind, both go back to the same turn.

The harness reads the player’s location, party and battle state from game
memory. A trace keeps the screenshot for inspection. The agent’s conversation
uses short turn summaries so it doesn’t accumulate a screenshot per move.

## Where the agent gets stuck

In the [June 2026 Fire Red runs](docs/bench/fire-red-post-analysis.md), two
models reached Route 1. Neither reached Viridian City. A wild encounter can
interrupt a route, and a button press during battle can look like a failed
attempt to move. If the agent records a wall there, its map is wrong even
after the battle ends.

The harness ignores battle inputs when recording walls. You can use the
replay timeline to inspect the turns around an encounter and see what the
agent tried next.

![Checkpoints and the replay timeline](docs/assets/demo-page-2.png)

## Quick start

Requirements: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Node.js + npm, and RGBDS (to build local Red/Blue-compatible ROMs from source). macOS, Linux, and WSL are supported; native Windows is unverified (use WSL).

```bash
# 1. Install RGBDS (macOS)
brew install rgbds

# 2. One-time setup: installs deps, builds local ROM binaries, creates the bedroom save state
scripts/setup.sh

# 3. Run the stack
scripts/dev.sh
```

Then open `http://localhost:5173`, click **Launch** next to an agent in the Agents panel, pick a game, and click **Start**. Agent stdout/stderr lands in `logs/<agent>.log`.

To add or remove agents, edit `agents.yaml`:

```yaml
agents:
  - name: my_agent
    module: harness.examples.my_agent
    description: One line shown in the UI.
```

## The Gym Agent (mission: Boulder Badge)

The bundled `gym_agent` plays toward gym badges and the Elite Four. By default it keeps going after a badge; set `POKEMON_STOP_AFTER_BADGE=1` to stop the way benchmarks do.
It tracks walls and notes across turns and uses tools for movement and battles.
The [supervisor](harness/meta.py) checks milestones against game memory,
records checkpoints and can roll back a stalled run.

Set `POKEMON_AGENT_MODEL` to choose the starting model and
`POKEMON_ESCALATION_MODEL` to choose a fallback.

## Build your own agent

Subclass `PokemonAgent`, set a name, and implement `run()`:

```python
from harness import PokemonAgent

class FirstAgent(PokemonAgent):
    name = "First Agent"
    model = "qwen/qwen3.6-flash"

    def run(self) -> None:
        while not self.should_stop():
            with self.turn(goal="leave the bedroom"):
                state = self.state()
                self.emit("observation", {"pokemon": state["pokemon"]})
                self.emit("decision", {"action": "RIGHT", "reasoning": "Moving toward the exit."})
                self.press("RIGHT")

if __name__ == "__main__":
    FirstAgent().serve()
```

A fuller working template is in `harness/examples/first_agent.py`. The main helpers inside `run()`:

| Method | Description |
|---|---|
| `screenshot_bytes()` / `screenshot(path)` | Current game screen as PNG bytes / to a file |
| `state()` | Current game state: map, position, party, screen hash |
| `press(button)` | Press A / B / UP / DOWN / LEFT / RIGHT / START / SELECT |
| `sequence(steps)` | Run button/wait steps as one atomic sequence |
| `save_state(name)` / `load_state(name)` | Save / load a run-local or shared checkpoint |
| `emit(type, payload)` | Add a structured event to the trace UI |
| `turn(goal=...)` | Context manager grouping one logical agent step (auto trace correlation) |
| `should_stop()` | Check whether the UI asked the agent to stop |

Override `serialize_history()` / `restore_history(data)` if your agent has message history, memory, or planning state that should rewind with a checkpoint.

## LLM providers

`harness.llm.LLMClient` wraps provider calls with retry/backoff and normalized response/error payloads. The example agents use OpenRouter by default:

```python
from harness.llm import LLMClient, provider_from_env

llm = LLMClient(provider_from_env("openrouter"))
response = llm.chat(messages, model="qwen/qwen3.6-flash")
```

Built-in presets: `openrouter` (`OPENROUTER_API_KEY`, the default path), `openai` (`OPENAI_API_KEY`), `gemini` (`GEMINI_API_KEY`), `mistral` (`MISTRAL_API_KEY`, `https://api.mistral.ai/v1`). Select a preset with `POKEMON_LLM_PROVIDER`; set `POKEMON_AGENT_MODEL` to the provider's model id. The gym agent caps completions with `POKEMON_MAX_COMPLETION_TOKENS` (default `1024`; `POKEMON_LLM_MAX_TOKENS` is still accepted).

Retail ROM + RAM labels: `POKEMON_ROM_PATH` and `POKEMON_SYM_PATH` (see [docs/streaming.md](docs/streaming.md)). Live raw video sink: `POKEMON_FRAME_SINK` and `scripts/stream_preview.sh`.

Gen 1 battery save: set `POKEMON_SAV_PATH` to a 32 KiB `.sav` whose stem matches the ROM (`pokeblue.sav` with `pokeblue.gb`). The emulator loads it into cartridge RAM before boot so the main menu can show CONTINUE. If `POKEMON_SAV_WRITEBACK_PATH` (default `<sav>.live`) exists, is a valid Gen 1 save, and is newer than the source, that writeback is loaded instead. The source file is left unchanged. In-game SRAM is written atomically to the writeback path every `POKEMON_SAV_WRITEBACK_INTERVAL_SEC` seconds (default 60) and on emulator stop; unchanged RAM is skipped. A different ROM stem leaves that save unused. Loading a savestate replaces cartridge RAM, so a startup checkpoint is skipped while `POKEMON_SAV_PATH` is set. Reset starts a new emulator and uses the same boot selection, so a newer valid `.live` file is resumed. While a matching save is loaded, the Gym Agent also runs START→SAVE on a timer (`POKEMON_INGAME_SAVE_INTERVAL_SEC`, default 1800; `0` disables) so cartridge RAM actually changes between restarts. Agent notes, walls, visited maps, and milestones persist beside that save (`POKEMON_AGENT_MEMORY_PATH`, default `<sav>.memory.json`) so a harness restart does not wipe them.

Debian 13 host install (systemd units, credentials, reboot survival): [deploy/README.md](deploy/README.md).

## Pokemon Fire Red (optional)

Red and Blue use PyBoy. Fire Red uses mGBA and requires an additional setup step.

```bash
brew install cmake libpng pkg-config arm-none-eabi-binutils   # macOS build deps
scripts/setup_firered.sh
```

Afterwards "POKEMON FIRE" appears in the UI's game dropdown and becomes the default ROM, with a `bedroom-pokefirered` start state so agents skip the long intro.

## Offline stuck-loop replay

Replay the production Gym Agent from a PyBoy save-state without attaching to a
live harness, stream, or API server. The tool writes its own jsonl, a memory
copy, and `metrics.json` under `--out`. `--turns` defaults to 150 and cannot
exceed 500. Seed stale notes with `--memory` when you want the same scratchpad
the live run had. An explicit `--memory` seed is force-loaded even when its
play_time is a minute ahead of the savestate; live Continue still rejects that.
Replay needs the matching `.sym` labels file (beside the ROM,
or `--sym`); a missing file or missing RAM labels stops before any previous
`--out` results are replaced.

```bash
python -m harness.eval.replay \
    --state states/bill-house.state \
    --rom roms/pokeblue.gb \
    --turns 150 \
    --model mistral-5-flash \
    --out eval/bill-house \
    --memory roms/pokeblue.sav.memory.json
```

On a box with the app at `~/chonk/app` and the ROM at `~/chonk/roms/pokeblue.gb`:

```bash
cd ~/chonk/app
python -m harness.eval.replay \
    --state ~/chonk/eval/bill-house.state \
    --rom ~/chonk/roms/pokeblue.gb \
    --turns 150 \
    --model mistral-5-flash \
    --out ~/chonk/eval/bill-house-before \
    --memory ~/chonk/roms/pokeblue.sav.memory.json
```

Compare two metrics files:

```bash
python -m harness.eval.replay --compare eval/before/metrics.json eval/after/metrics.json
```

The process reads the same provider env vars as the live agent (`POKEMON_LLM_PROVIDER`,
`POKEMON_AGENT_MODEL`, and the matching API key). It never prints the key, and it
does not write the live save, memory, or `runs/` directory.

## Benchmark and share runs

Score how far models get on the journey, ranked by milestones reached then cost:

```bash
# Score runs that already happened (no backend needed):
uv run python scripts/bench.py score runs/<run-a> runs/<run-b> -o bench-results.json

# Live head-to-head (with scripts/dev.sh running), capped per model:
uv run python scripts/bench.py run --models openai/gpt-5-nano,google/gemini-2.5-flash-lite \
    --max-turns 120 --budget 0.50
```

See the [Fire Red results](bench-results-fire-red.md) and [run analysis](docs/bench/fire-red-post-analysis.md).

Export a run as a self-contained HTML file. Review the prompts and tool outputs before sharing it.

```bash
uv run python scripts/generate_trace_html.py runs/<run-id>   # writes runs/<run-id>/trace.html
```

## Useful commands

```bash
scripts/verify.sh                                      # backend tests + frontend production build
uv run python -m harness.replay runs/<run-id>/env.jsonl  # replay button actions from a recorded trace
```

See `docs/architecture.md` for the repository layout and full API shape, and `LESSONS.md` for the design lessons behind the game-state/LLM-context split.

## Legal boundary

This project does not download or distribute commercial ROM files. The setup script builds local ROM-compatible binaries from `pret/pokered` source for personal development; you are responsible for ensuring your use complies with applicable law. Generated ROMs, save states, traces, and cloned upstream source are local-only and git-ignored.

## License

Released under the [MIT License](LICENSE).
</content>
