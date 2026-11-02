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

| Step | Module | Input | Output | Runtime |
|---|---|---|---|---|
| 1. Ingest | `src.ingest` | DMA daily ZIP (aisdata.ais.dk) | `data/clean/date=*/part.parquet`, `outputs/tables/ingest_log.csv` | ~47 s/day incl. download |
| 2. Trajectories | `src.trajectories` | `data/clean/` | `data/trajectories/points.parquet`, `summary.parquet`, `outputs/tables/cleaning_funnel.csv` | ~2.5 s |
| 3. Grid | `src.grid` | `data/trajectories/points.parquet` | `data/grid/grid.parquet` | 0.6 s |
| 4. Route | `src.route` | `data/grid/grid.parquet`, trajectories | `data/grid/routes.parquet`, `outputs/tables/route_metrics*.csv`, `sensitivity.csv` | ~12 s |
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
uv run python -m src.figures --eda                                        # fig01-fig05 + tab01 only
uv run python -m src.figures --final                                      # fig06-fig09 only
uv run python -m src.figures --all --out-dir some/dir                     # write figures elsewhere
```

`src.grid` accepts `--points` / `--out`; `src.route` accepts `--grid`, `--summary`, `--points`,
`--out-routes`, `--out-metrics`, `--out-summary`, `--out-sensitivity`; `src.trajectories` accepts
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

## Presentation

`outputs/presentation.html` is a single offline file (Turkish, scroll-driven, live A* in the browser).
Rebuild after the pipeline has run:

```
PYTHONPATH=. uv run python presentation/export_data.py presentation/data.json  # read-only export
node presentation/verify.js "$PWD/presentation"   # JS A*/Fréchet/DP vs Python: expect same 90/90, dp mismatch 0
python3 presentation/build.py                     # inlines CSS/JS/data/fig SVGs -> outputs/presentation.html
```

Sources: `deck.html` (template), `deck.css`, `deck.js` (scenes), `core.js` (A*, Fréchet, DP mirrored
from `src/`). `shoot.js` takes headless-Chrome screenshots. `data.json` is generated and gitignored.
Keys: ↓/↑, Space, PageDown/PageUp step through stops; F toggles fullscreen.

## Headline results

Data funnel: 117.6M raw rows (7 days) -> 6.85M inside the bbox (Class A) -> 773 tracks from 416 ships
(19,880 points after DP at 50 m).

Routes for 30 start/end pairs taken from real tracks (selection threshold: chord >= 30 km; sampled chords 80-90 km):

| Method | Fréchet mean / median km | Path mean / median km | Mean freq |
|---|---|---|---|
| astar | 3.14 / 2.75 | 100.6 / 101.2 | 0.51 |
| astar_freq | 2.91 / 3.15 | 101.6 / 102.0 | 0.85 |
| astar_freq_dir | 1.86 / 0.94 | 102.8 / 103.6 | 0.84 |

Frequency alone does not improve the median Fréchet distance; frequency plus direction does.

## Limitations

- Water mask is derived from AIS points only (cells with count >= 2); no bathymetry or coastline.
  It has 15 water components; routes use the largest.
- Single region (Great Belt) and only 7 days of data.
- Two-way lanes weaken a single circular mean direction per cell (busiest cells have
  dir_strength 0.02-0.24); direction bins would be a possible extension.
- Grid direction uses raw-point COG only; 30 route pairs, runtime from a single run.

## Project layout

```
ais-seminar/
├── SEMINER_PLAN.md, CLAUDE.md, PROGRESS.md, README.md, pyproject.toml
├── src/
│   ├── config.py            # dates, bbox, paths, constants (single location)
│   ├── ingest.py            # download -> bbox slice -> Parquet -> delete raw
│   ├── trajectories.py      # clean -> trajectories -> DP
│   ├── grid.py              # grid, frequency, direction, water mask
│   ├── route.py             # A* and traffic-aware A*, metrics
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
