# Headless Gym Agent A/B bench

This runner compares harness variants on the same starting state without
touching the live `chonk-harness` process. It does not start the API, the
stream, ffmpeg, or the overlay. Each trial copies the configured save and
memory files into its own directory and plays from a savestate.

Run it from a separate checkout, for example `~/chonk/bench`, while the live
unit keeps going.

## Command on the box

Load the same ROM and model settings the live harness uses. Do not print key
values.

```bash
cd ~/chonk/bench
set -a
source ~/chonk/chonk.env
set +a
# MISTRAL_API_KEY stays in the process environment; this README never echoes it.

python -m harness.bench run \
  --scenario bench/scenarios/vermilion-cut.json \
  --variant A \
  --trials 5 \
  --max-turns 80 \
  --out ~/chonk/bench-out/vermilion-cut-A
```

`--rom` and `--model` override `POKEMON_ROM_PATH` and `POKEMON_AGENT_MODEL`.
Trials run one after another unless `--parallel K` is set.

The Vermilion Cut scenario starts from
`states/agent-4fc1e0b1/pre-pr59.state` plus
`states/agent-4fc1e0b1/pre-pr59.memory.json`. Copy those snapshots into this
checkout before the first run. Success is a party member knowing Cut.

## Report

```bash
python -m harness.bench report --out ~/chonk/bench-out/vermilion-cut-A
```

`run` already writes the same files when the trials finish.

## Output layout

```
~/chonk/bench-out/vermilion-cut-A/
  report.md
  summary.json
  variant-A/
    trial-001/
      trial.json
      harness.jsonl
      env.jsonl
      memory.json
      memory.json.live
      live-copies/          # copies of the live save/memory files, if present
      pokeblue.sav          # trial battery save named after the ROM stem
      pokeblue.sav.live
      states/
    batch.json              # trial indexes from the latest successful batch
    trial-002/
      ...
```

A trial that hits `--max-turns` is a failure. First-turn metrics that never
fired are censored at that cap.

Variant `A` is the current Gym Agent. Later variants register in
`harness/bench/variants.py` and do not change this runner.
