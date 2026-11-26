# Traffic-Aware Route Planning Using AIS Data

Seminar project: do traffic density and direction derived from historical AIS data make A* routes
closer to real vessel behavior? Region: Great Belt, Denmark; 7 days of DMA AIS data.
Full plan: [SEMINER_PLAN.md](SEMINER_PLAN.md). Progress: [PROGRESS.md](PROGRESS.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync
```

## Run the entire pipeline

```bash
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19 \
  && uv run python -m src.trajectories \
  && uv run python -m src.grid \
  && uv run python -m src.route \
  && uv run python -m src.figures --all
```

Optional extra step after `src.route`: the leakage-free hold-out evaluation
(`uv run python -m src.route --holdout`, see [Hold-out evaluation](#hold-out-evaluation)).

| Step | Module | Input | Output | Runtime |
|---|---|---|---|---|
| 1. Ingest | `src.ingest` | DMA daily ZIP (aisdata.ais.dk) | `data/clean/date=*/part.parquet`, `outputs/tables/ingest_log.csv` | ~47 s/day incl. download |
| 2. Trajectories | `src.trajectories` | `data/clean/` | `data/trajectories/points.parquet`, `summary.parquet`, `outputs/tables/cleaning_funnel.csv` | ~2.5 s |
| 3. Grid | `src.grid` | `data/trajectories/points.parquet` | `data/grid/grid.parquet` | 0.6 s |
| 4. Route | `src.route` | `data/grid/grid.parquet`, trajectories | `data/grid/routes.parquet`, `outputs/tables/route_metrics*.csv`, `sensitivity.csv` | ~12 s |
| 4b. Hold-out (optional) | `src.route --holdout` | trajectories (`points.parquet`, `summary.parquet`) | `data/grid/grid_train.parquet`, `outputs/tables/route_metrics_holdout*.csv`, `sensitivity_holdout.csv` | ~32 s (full run incl. sensitivity) |
| 5. Figures | `src.figures` | all of the above | `outputs/figures/fig01`-`fig09`, `outputs/tables/tab01_summary.csv` | not measured |

Notes:
- Ingest skips days that already have a Parquet file (use `--force` to reprocess).
- The raw ZIP/CSV is deleted after each day; each day needs ~3 GB of temporary disk.
- Raw CSV is never loaded fully into memory; DuckDB does the heavy work.

Other ingest and step options:

```bash
uv run python -m src.ingest --file aisdk-2026-10-19.zip                   # manually downloaded .zip/.csv
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19 --force   # reprocess existing days (a failed --force keeps the old Parquet and log row)
uv run python -m src.route --skip-sensitivity                             # skip the alpha_freq sensitivity sweep
uv run python -m src.route --holdout                                      # leakage-free hold-out evaluation (train grid, edge-grouped pairs)
uv run python -m src.route --holdout --skip-sensitivity                   # same, without the alpha_dir sensitivity sweep
uv run python -m src.route --holdout --out-grid g.parquet --out-by-group b.csv --out-all a.csv  # hold-out output paths
uv run python -m src.figures --eda                                        # fig01-fig05 + tab01 only
uv run python -m src.figures --final                                      # fig06-fig09 only
uv run python -m src.figures --holdout-fig                                # fig10 (hold-out groups) only; not part of --all
uv run python -m src.figures --all --out-dir some/dir                     # write figures elsewhere
```

`src.grid` accepts `--points` / `--out`; `src.route` accepts `--grid`, `--summary`, `--points`,
`--out-routes`, `--out-metrics`, `--out-summary`, `--out-sensitivity`; with `--holdout` it also
accepts `--out-grid`, `--out-by-group`, `--out-all` (`--out-metrics` and `--out-sensitivity` then name the
hold-out pair table and the alpha_dir sweep; it rejects `--grid`, `--out-routes`,
`--out-summary`); `src.trajectories` accepts
`--clean-dir`; `src.figures` also accepts `--table`. Defaults come from `src/config.py`.

## Tests and lint

```bash
uv run pytest -q -m "not slow"     # quick tests (synthetic data)
uv run pytest -q -m slow           # needs real data under data/ (run the pipeline first)
uv run ruff check .                # lint
```

## Pipeline

```mermaid
flowchart LR
    A["DMA daily ZIP<br>aisdata.ais.dk"] --> B["src.ingest<br>DuckDB: bbox, Class A, valid MMSI"]
    B --> C[("data/clean/date=*/part.parquet")]
    C --> D["src.trajectories<br>dedup, static fill, ship type, stationary,<br>speed above 50 kn, 30 min split,<br>short tracks, DP 50 m, EPSG:25832"]
    D --> E[("data/trajectories/<br>points.parquet + summary.parquet")]
    E --> F["src.grid<br>500 m cells, freq, mean_dir,<br>dir_strength, water mask count >= 2"]
    F --> G[("data/grid/grid.parquet")]
    G --> H["src.route<br>A*, A*+freq, A*+freq+dir, Fréchet"]
    H --> I[("data/grid/routes.parquet<br>outputs/tables/route_metrics*.csv<br>sensitivity.csv")]
    I --> J["src.figures"]
    E --> J
    J --> K[/"outputs/figures<br>fig01 - fig09"/]

    B -.-> L["ingest_log.csv"]
    D -.-> M["cleaning_funnel.csv"]
    J -.-> N["tab01_summary.csv"]
```

## Cost function

For each step into a destination cell:

```
cost = dist_m × (1 + α_freq × (1 − freq)) × (1 + α_dir × dir_penalty)
dir_penalty = dir_strength × (1 − cos(movement − mean_dir)) / 2
```

`freq` is the normalized traffic frequency of the cell, `mean_dir` its circular mean heading,
`dir_strength` the mean resultant length (0 = no preferred direction, 1 = one direction).
Both factors are >= 1, so the Euclidean heuristic stays admissible. With α = 0 all three methods
give the same route.

## Outputs

Figures in `outputs/figures/` (PNGs are gitignored; SVGs are committed):

| File | Content |
|---|---|
| `fig01_funnel` | Cleaning funnel: raw rows to DP points |
| `fig02_density` | AIS point density map |
| `fig03_tracks` | Sample trajectories by ship type |
| `fig04_dp` | Douglas-Peucker simplification example |
| `fig05_hourly` | Active ships per hour of day |
| `fig06_freq_grid` | Traffic frequency grid (water cells) with dominant-direction arrows |
| `fig07_routes_example` | Example routes of the three methods vs the real track |
| `fig08_metrics` | Box plots of Fréchet distance and path length per method |
| `fig09_sensitivity` | Path length vs Fréchet trade-off over α_freq (α_dir = 0) |

Tables in `outputs/tables/`: `ingest_log`, `cleaning_funnel`, `tab01_summary`, `route_metrics`,
`route_metrics_summary`, `sensitivity` (all `.csv`).

Hold-out tables (written by `src.route --holdout`):

| File | Content |
|---|---|
| `route_metrics_holdout.csv` | Balanced sample (15 pairs per group), one row per pair x method, with `group` and `snap_flag` |
| `route_metrics_holdout_by_group.csv` | Per group and ALL, per method: `n_pairs`, `n_found`, Fréchet and path length mean/median (km), `wins`, `ties`, `losses` vs A*, `wilcoxon_p`, `n_snap_flag` |
| `route_metrics_holdout_all.csv` | Robustness run: all candidate pairs (~109), one row per pair x method |
| `sensitivity_holdout.csv` | alpha_dir sweep (0, 0.5, 1, 2, 4) at alpha_freq = 2 on the train grid |

## Presentation

### Slide deck (reveal.js, Turkish, offline): `outputs/slides.html`

```
PYTHONPATH=. uv run python presentation/export_data.py presentation/data.json  # read-only export
python3 presentation/build_slides.py                                           # -> outputs/slides.html (needs Node for the KaTeX pre-render)
```

Open `outputs/slides.html` in a browser (works offline; no server needed). Keys: Left/Right, Space (next),
S (speaker notes), F (fullscreen), Esc (overview). Slide 12 (A* animation, `#/anim-astar`): Right/Space/N/PageDown step it
(20 steps; once it has finished they fall through to the next slide), P play/pause, R reset (on other slides P is
reveal's "previous"). Slide 14 (`#/anim-routes`): Right shows the next route.

Vendored in `presentation/vendor/` (both MIT): reveal.js 5.2.1 and KaTeX 0.16.22. Formulas are
pre-rendered at build time, so the deck needs no JS math at runtime.

Export (Node >= 22, Chrome, ffmpeg; no npm packages; raw CDP on an ephemeral port):

```
node presentation/record.js pdf [in.html] [out.pdf]   # -> outputs/slides.pdf (1920x1080 pages, animations in final state)
node presentation/record.js mp4 [in.html] [out.mp4]   # -> outputs/slides_anim.mp4 (animations 1 and 2, 25 fps)
```

`record.js` drives the deck closed-loop (waits for Reveal/fonts, steps animation 1 with Right presses until its counter reaches the total,
then steps the fragments) and fails with a clear error on timeout. Env overrides: `CHROME_BIN=/path/to/chrome`,
`FFMPEG_BIN=/path/to/ffmpeg`. Both outputs are regenerable and gitignored. Manual fallback if `record.js` fails:
1. Open `outputs/slides.html` in a browser, set the window or display to 1920x1080, press F.
2. Start QuickTime Player > File > New Screen Recording, select the screen portion.
3. On slide 12 press P (play), wait ~6 s, then go to slide 14 and press Right three times (about 2 s apart).
4. Stop the recording and trim it in QuickTime (Edit > Trim).
5. For the PDF, open `outputs/slides.html?print-pdf` in Chrome and print to PDF (margins none, background graphics on).

### Old scroll deck: `outputs/presentation.html`

`outputs/presentation.html` is still available: a single offline file (Turkish, scroll-driven, live A* in the browser).
Rebuild after the pipeline has run:

```
PYTHONPATH=. uv run python presentation/export_data.py presentation/data.json  # read-only export
node presentation/verify.js "$PWD/presentation"   # JS A*/Fréchet/DP vs Python: expect same 90/90, dp mismatch 0
python3 presentation/build.py                     # inlines CSS/JS/data/fig SVGs -> outputs/presentation.html
```

Sources: `deck.html` (template), `deck.css`, `deck.js` (scenes), `core.js` (A*, Fréchet, DP mirrored
from `src/`). `shoot.js` takes headless-Chrome screenshots. `data.json` is generated and gitignored.
Keys: ↓/↑, Space, PageDown/PageUp step through stops; F toggles fullscreen.

## Headline results (in-sample, 30 pairs)

Data funnel: 117.6M raw rows (7 days) -> 6.85M inside the bbox (Class A) -> 773 tracks from 416 ships
(19,880 points after DP at 50 m).

In-sample: the grid uses all 7 days and the 30 pairs come from the same tracks, so this is not a generalisation
result (see [Hold-out evaluation](#hold-out-evaluation)). Routes for 30 start/end pairs taken from real tracks
(selection threshold: chord >= 30 km; sampled chords 80-90 km):

| Method | Fréchet mean / median km | Path mean / median km | Mean freq (mechanism check, not a result) |
|---|---|---|---|
| astar | 3.14 / 2.75 | 100.6 / 101.2 | 0.51 |
| astar_freq | 2.91 / 3.15 | 101.6 / 102.0 | 0.85 |
| astar_freq_dir | 1.86 / 0.94 | 102.8 / 103.6 | 0.84 |

In-sample finding: frequency alone does not improve the median Fréchet distance; frequency plus direction
does. For generalisation use the hold-out results below.

## Hold-out evaluation

The headline table above is in-sample: the grid was built from all 7 days and the test pairs were
taken from the same tracks (leakage), and 27 of the 30 pairs were the same north-south Great Belt
corridor. `src.route --holdout` replaces it with a leakage-free, edge-grouped evaluation.

Run: `uv run python -m src.route --holdout` (add `--skip-sensitivity` to skip the alpha_dir sweep).

- **Temporal split** (timestamps are tz-naive, UTC): train = tracks with `end_time <= 2026-10-17 23:59:59`
  (13-17 Oct), test = tracks with `start_time >= 2026-10-18` (18-19 Oct). Tracks that span the
  17 -> 18 midnight go to neither set. Real data: 530 train, 229 test, 14 crossing.
- **Train grid**: built only from train points with the same `build_grid` and written to
  `data/grid/grid_train.parquet` (2439 water cells vs 2875 on the 7-day grid). `grid.parquet`
  and the other existing outputs are untouched. All routes and metrics use the train grid.
- **Candidate pairs** come from test tracks whose start and end lie within 0.03 deg of the bbox
  edge, with chord >= 20 km. Each endpoint is assigned to its nearest edge (N/S/E/W) and the pair to
  an edge group: S->N (57 candidates), N->S (34), WEST = {N->W, W->N, S->W, W->S} (18).
  East-connected pairs are dropped (the east edge snap distance is 12-24 km), and so are
  same-edge in/out pairs (ferry round trips).
- **Balanced sample**: 15 pairs per group, seed 42, one RNG per group -> 45 pairs. Robustness
  check: all ~109 candidates (`route_metrics_holdout_all.csv`).
- **Metrics** (on the train grid): Fréchet distance and path length, mean and median per group and
  ALL; wins / ties / losses of `astar_freq` and `astar_freq_dir` against A* (per pair); paired
  Wilcoxon signed-rank p-value (A* vs each method, scipy); `snap_flag` = endpoint snap distance
  > 2 km, counted per group. alpha_dir sensitivity (0, 0.5, 1, 2, 4) at alpha_freq = 2.

Hold-out results (test days 18-19 Oct, 45 balanced pairs, all 45 routes found per method; alpha_freq = 2,
alpha_dir = 1; `ALL` = the pooled 45 sampled pairs):

| Group | Median Fréchet km: astar | astar_freq | astar_freq_dir | Wilcoxon p: A* vs freq | A* vs freq+dir |
|---|---|---|---|---|---|
| S->N | 2.93 | 3.24 | 0.62 | 0.85 | 0.00031 |
| N->S | 2.63 | 2.33 | 0.68 | 0.055 | 0.00085 |
| WEST | 3.75 | 2.28 | 1.66 | 0.00012 | 0.0043 |
| ALL | 2.75 | 2.79 | 0.84 | 0.0022 | 1.5e-8 |

Wins / ties / losses vs A* by Fréchet distance (astar_freq | astar_freq_dir): S->N 8-0-7 | 13-0-2,
N->S 11-0-4 | 12-0-3, WEST 14-0-1 | 12-0-3, ALL 33-0-12 | 37-0-8. Mean Fréchet km (ALL): 3.18 / 2.64 / 1.57.
Median path length km (ALL): 101.01 / 101.43 / 102.25 (WEST is bimodal: mean about 70 km vs median
about 39 km, so read WEST path lengths by median).

Robustness (all 109 candidates, `route_metrics_holdout_all.csv`, own `pair_id` numbering; S->N 57,
N->S 34, WEST 18; all routes found): median Fréchet km 2.77 / 3.05 / 0.97 and mean 3.06 / 2.75 / 1.62
for astar / astar_freq / astar_freq_dir; astar_freq_dir beats A* on 85 of 109 pairs (Wilcoxon p 3.7e-14),
astar_freq on 67 (p 0.029).

alpha_dir sensitivity (alpha_freq = 2, pooled ALL, `sensitivity_holdout.csv`): mean Fréchet km for
alpha_dir 0 / 0.5 / 1 / 2 / 4 = 2.64 / 1.68 / 1.57 / 1.59 / 1.61; median 2.79 / 1.04 / 0.84 / 0.84 / 0.84.
The gain appears as soon as alpha_dir > 0 and is flat for alpha_dir >= 1.

Caveats on the statistics: pairs from the same corridor and the same days are not independent (many S->N
pairs share nearly identical A* paths, and their Fréchet distances differ mainly through the real track),
so the Wilcoxon p-values are approximate and optimistic (pseudo-replication). Frequency alone wins 33-12
against A* pooled, yet its pooled median is not lower (2.75 -> 2.79 km): wins count pairs, medians weigh size.
Median path length grows by +1.2% (101.01 -> 102.25 km, ALL, freq+dir vs A*) against +2.3% in-sample.

What held and what did not:
- Direction is what helps. The in-sample reading "frequency alone does not improve the median Fréchet
  distance" holds on S->N (median 2.93 -> 3.24 km, 8-0-7, p 0.85) and on the pooled median
  (2.75 -> 2.79 km), but frequency does help in WEST (3.75 -> 2.28 km) and N->S (2.63 -> 2.33 km,
  p 0.055, not significant at 0.05).
- The in-sample impression that the southbound direction was roughly flat (2.62 -> 2.55 km) did NOT
  hold out: N->S median 2.63 -> 0.68 km with direction (p 0.00085). No parameters were tuned after
  seeing these results.
- Snap flag (endpoint snap distance > 2 km): 1 pair in WEST (pair_id 34, end snap 2.12 km), 0 in
  S->N and N->S.

## Limitations

- Water mask is derived from AIS points only (cells with count >= 2); no bathymetry or coastline.
  It has 15 water components; routes use the largest.
- Single region (Great Belt) and only 7 days of data.
- Two-way lanes weaken a single circular mean direction per cell (busiest cells have
  dir_strength 0.02-0.24); direction bins would be a possible extension.
- Grid direction uses raw-point COG only; 30 route pairs, runtime from a single run.
- The 30-pair headline table is in-sample (grid and pairs from the same 7 days); use the hold-out
  results for generalisation claims.
- Hold-out: only 2 test days (18-19 Oct); the WEST group has only 18 candidates (15 sampled), so
  its estimates are noisy; East-connected and same-edge pairs are excluded, so results do not cover
  them; the train grid is built from 5 days, so some test routes may cross cells with no train
  traffic (the train grid has 2439 water cells; every train cell count is <= the 7-day count).
- Snap distance: pairs with an endpoint snap distance > 2 km are flagged (`snap_flag`) but not
  removed; check `n_snap_flag` per group before interpreting a group.

## Project layout

```
ais-seminar/
├── SEMINER_PLAN.md, CLAUDE.md, PROGRESS.md, README.md, pyproject.toml
├── src/
│   ├── config.py            # dates, bbox, paths, constants (single location)
│   ├── ingest.py            # download -> bbox slice -> Parquet -> delete raw
│   ├── trajectories.py      # clean -> trajectories -> DP
│   ├── grid.py              # grid, frequency, direction, water mask
│   ├── route.py             # A* and traffic-aware A*, metrics, hold-out evaluation
│   └── figures.py           # fig01-fig09, tab01
├── tests/                   # conftest.py (synthetic AIS fixtures), test_*.py
├── data/                    # gitignored: raw/, clean/, trajectories/, grid/
├── presentation/            # HTML deck sources + build scripts
└── outputs/
    ├── figures/
    ├── tables/
    └── presentation.html
```

## Data license

Contains data from the Danish Maritime Authority, used in accordance with the conditions for the
use of Danish public data.
