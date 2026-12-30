# Full-Game Pokemon Blue 12-Slice Benchmark Suite (`full-game-blue-12`)

Runbook for validating, executing, and comparing `bench/suites/full-game-blue-12.json` across harness presets (`stream` vs `eval`, plus optional `chapter` guidance ablation).

**Status:** Suite configs, preflight validator, and offline fake-env/LLM verification are committed. Live paid LLM baseline numbers are **not** fabricated here — record real results below only after running against a local `pokeblue.gb` ROM, matching `.sym` file, and captured `.state` files with explicit budget approval.

## 12-Slice Suite Matrix

Default suite settings: `default_preset: "eval"`, `default_max_turns: 120`, `default_budget_usd: 1.5`. Every scenario `goal` is strategy-free (high-level player objective only, zero walkthrough hints).

| # | Slice ID | Segment | Capability Tested | Verified Success Predicate | Turns / Cap | Expected `.state` Capture Point |
|---|---|---|---|---|---|---|
| 01 | `01-pallet-starter` | Pallet Town -> Oak's Lab | Intro/dialogue handling, starter pickup without `take_starter` | `milestone: "get-starter"` | 80 / $1.00 | Red's House 2F (map 38) right after intro completes |
| 02 | `02-viridian-parcel` | Viridian City -> Oak's Lab | Errand discovery, discovered-graph `travel_to` backtrack | `milestone: "deliver-parcel"` | 120 / $1.50 | Viridian City south entrance (map 1) with starter, before Oak's Parcel |
| 03 | `03-pewter-brock` | Route 2 -> Viridian Forest -> Pewter Gym | Multi-map traversal, healing/training, first Gym combat | `milestone: "boulder-badge"` | 180 / $2.00 | Viridian City north / Route 2 south (map 1/13) after Pokedex |
| 04 | `04-mt-moon` | Route 4 west -> Mt. Moon -> Cerulean City | Multi-floor cave exploration, 0-PP recovery, fossil pickup | `map_id: 3` (`Cerulean City`) | 180 / $2.00 | Route 4 west / Mt. Moon Pokecenter (map 15/68) before Mt. Moon 1F |
| 05 | `05-cerulean-bill` | Cerulean City -> Routes 24–25 -> Bill's House | Trainer gauntlet, coastal exploration, Bill sequence | `bag_item: "(?i)^S\\.S\\. Ticket$"` | 150 / $1.50 | Cerulean City (map 3) before Nugget Bridge / Bill |
| 06 | `06-vermilion-cut` | Vermilion City -> Route 5/6 -> Vermilion Gym door | HM01 incompatibility journal, Mart buy, wild catch, teach Cut, clear bush | `map_id: 92` (`Vermilion Gym`) | 120 / $1.50 | Vermilion City (map 5) holding `HM01 Cut` with incompatible party |
| 07 | `07-vermilion-gym` | Vermilion Gym | Lock puzzle (`0/2` -> `2/2` fair state), Lt. Surge battle | `badge: "Thunder"` | 120 / $1.50 | Vermilion Gym entrance (map 92), locks 0/2 |
| 08 | `08-celadon-hideout` | Celadon City -> Rocket Hideout B1F–B4F | Secret entrance discovery, elevator/Lift Key, Giovanni | `bag_item: "(?i)^Silph Scope$"` | 200 / $2.50 | Celadon City / Game Corner (map 6/135) before hideout opens |
| 09 | `09-tower-snorlax` | Lavender Town -> Pokemon Tower -> Mr. Fuji | Silph Scope tower climb, Marowak/Rockets, Poke Flute reward | `bag_item: "(?i)^Poke Flute$"` | 180 / $2.00 | Lavender Town (map 4) holding `Silph Scope`, before Tower clear |
| 10 | `10-silph-co` | Silph Co. 1F–11F | Multi-floor warp pads, Card Key doors, Rival + Giovanni | `event_flag: 1935` (`EVENT_BEAT_SILPH_CO_GIOVANNI`) | 250 / $3.00 | Silph Co. 1F (map 181), before Card Key / Giovanni |
| 11 | `11-safari-surf` | Safari Zone Gate -> Safari Zone West -> Secret House | Step-limited park planning (`steps_remaining`), HM03 + Gold Teeth | `bag_item: "(?i)^HM03 Surf$"` | 150 / $1.50 | Safari Zone Gate (map 156) or Fuchsia City (map 7) with entry fee |
| 12 | `12-victory-road-e4` | Victory Road 1F–3F -> Indigo Plateau -> Hall of Fame | Strength boulders, Elite Four gauntlet, Champion | `milestone: "champion"` | 300 / $3.50 | Victory Road 1F entrance (map 108), 8 badges, League-ready party |

By default each scenario points to `states/bench/<id>.state` (gitignored under `states/`). Pass `--states-dir <dir>` to point all 12 slices at any local directory of captured `.state` files without editing the JSON configs.

## 1. Preflight Validation

Check schema validity on CI (no local ROM or `.state` files needed):

```bash
uv run python -m harness.eval validate \
  --suite bench/suites/full-game-blue-12.json
```

Check full local asset readiness before spending API budget:

```bash
uv run python -m harness.eval validate \
  --suite bench/suites/full-game-blue-12.json \
  --rom roms/pokeblue.gb \
  --states-dir /path/to/captured-states \
  --require-assets
```

Machine-readable JSON output (exits 0 on pass, 1 on schema error or missing required assets):

```bash
uv run python -m harness.eval validate \
  --suite bench/suites/full-game-blue-12.json \
  --rom roms/pokeblue.gb \
  --states-dir /path/to/captured-states \
  --require-assets \
  --json
```

## 2. Reproducible A/B Baseline Commands

Load your provider API key in the shell without printing it (`set -a; source <env-file>; set +a`), pin the exact `--model`, `--rom`, `--states-dir`, `--trials`, and `--seed` across runs, and write each run to its own output directory.

### Baseline (`stream` preset)

```bash
uv run python -m harness.eval run \
  --suite bench/suites/full-game-blue-12.json \
  --preset stream \
  --model "<pinned-model-id>" \
  --rom roms/pokeblue.gb \
  --states-dir /path/to/captured-states \
  --trials 3 \
  --workers 4 \
  --seed 42 \
  --out runs/bench-ab/stream
```

### Candidate (`eval` preset)

```bash
uv run python -m harness.eval run \
  --suite bench/suites/full-game-blue-12.json \
  --preset eval \
  --model "<pinned-model-id>" \
  --rom roms/pokeblue.gb \
  --states-dir /path/to/captured-states \
  --trials 3 \
  --workers 4 \
  --seed 42 \
  --out runs/bench-ab/eval
```

### Optional Guidance Ablation (`eval` preset + `chapter` guidance)

```bash
uv run python -m harness.eval run \
  --suite bench/suites/full-game-blue-12.json \
  --preset eval \
  --guidance-mode chapter \
  --model "<pinned-model-id>" \
  --rom roms/pokeblue.gb \
  --states-dir /path/to/captured-states \
  --trials 3 \
  --workers 4 \
  --seed 42 \
  --out runs/bench-ab/eval-chapter
```

### Generate Markdown + JSON A/B Diff

```bash
uv run python -m harness.eval compare \
  runs/bench-ab/stream \
  runs/bench-ab/eval \
  --out runs/bench-ab/compare-stream-vs-eval
```

This writes `compare.md` and `compare.json`, including per-slice pass-rate/turn/cost deltas, repeat-error totals (such as `hm01_same_member_retries` and `pc_unchanged_repeats` on `06-vermilion-cut`), and manifest `comparability_hash` differences.

## 3. Baseline Report Template (Pending Live Run)

Copy the outputs of `compare.md` / `metrics.json` here after executing an approved live run:

- **Date:** _pending live run_
- **Git SHA:** _pending_
- **ROM SHA-256:** _pending_
- **Model:** _pending_
- **Trials per slice:** _pending_
- **Baseline (`stream`) comparability hash:** _pending_
- **Candidate (`eval`) comparability hash:** _pending_

| Slice | Stream Pass | Eval Pass | Pass Delta | Stream Med Turns | Eval Med Turns | Cost Delta | Notes |
|---|---|---|---|---|---|---|---|
| `01-pallet-starter` | — | — | — | — | — | — | pending live run |
| `02-viridian-parcel` | — | — | — | — | — | — | pending live run |
| `03-pewter-brock` | — | — | — | — | — | — | pending live run |
| `04-mt-moon` | — | — | — | — | — | — | pending live run |
| `05-cerulean-bill` | — | — | — | — | — | — | pending live run |
| `06-vermilion-cut` | — | — | — | — | — | — | pending live run |
| `07-vermilion-gym` | — | — | — | — | — | — | pending live run |
| `08-celadon-hideout` | — | — | — | — | — | — | pending live run |
| `09-tower-snorlax` | — | — | — | — | — | — | pending live run |
| `10-silph-co` | — | — | — | — | — | — | pending live run |
| `11-safari-surf` | — | — | — | — | — | — | pending live run |
| `12-victory-road-e4` | — | — | — | — | — | — | pending live run |
