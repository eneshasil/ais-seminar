# Traffic-Aware A* Route Planning from Historical AIS Data

Do traffic frequency and direction learned from historical AIS data make A* routes closer to how ships
actually sail? This project builds a 500 m traffic grid for the Great Belt (Storebælt, Denmark) from
7 days of open Danish Maritime Authority AIS data and compares plain A* with two traffic-aware variants
on a leakage-free hold-out set (grid from 13-17 Oct 2026, test tracks from 18-19 Oct). On the 45 balanced
test pairs, the median Fréchet distance to the real track falls from **2.75 km (A\*) to 0.84 km
(A\*+freq+dir)**; the traffic-aware route is closer on **37 of 45 pairs** (8 worse, paired Wilcoxon
p = 1.5e-8, optimistic, see [Limitations](#limitations)), and the median path grows by only **+1.2%**
(101.01 to 102.25 km). On all 109 candidate pairs the picture holds: median Fréchet 2.77 to 0.97 km,
85 of 109 pairs improve (p = 3.7e-14), median path +2.1% (101.43 to 103.58 km). Frequency alone is not
reliable; the direction term is what makes the difference.

Sources: `outputs/tables/route_metrics_holdout_by_group.csv` (rows `ALL,astar` and `ALL,astar_freq_dir`)
and `outputs/tables/route_metrics_holdout_all.csv` (per-pair rows, aggregated by method).

**Türkçe özet.** Bu proje, Büyük Belt (Danimarka) bölgesinin 7 günlük açık AIS verisinden 500 m'lik bir
trafik gridi kurar ve hücre başına trafik sıklığı ile baskın yönü A* maliyetine ekler. Grid yalnızca
13-17 Ekim günlerinden kurulup 18-19 Ekim'deki gerçek izlerle sınandığında, gerçek ize Fréchet mesafesinin
medyanı düz A*'ta 2,75 km iken sıklık ve yön terimli A*'ta 0,84 km'ye iner; 45 çiftin 37'sinde rota
gerçeğe yaklaşır, medyan yol uzunluğu ise yalnızca %1,2 artar. Sıklık tek başına güvenilir değildir
(güneyden kuzeye giden grupta sonucu kötüleştirir); farkı yaratan yön terimidir. Sonuçlar iki test günü ve
tek bölgeyle sınırlıdır.

This is a master's seminar project (YTU, Veri Bilimi ve Büyük Veri, VBL5001 Seminer) by Abdullah Enes
Haşıl. Original plan: [SEMINER_PLAN.md](SEMINER_PLAN.md) (historical). Phase log:
[PROGRESS.md](PROGRESS.md).

## What is and is not new

The multiplicative cost of distance × frequency × direction, with frequency inverted so that busy cells
are cheaper, follows Choi et al. (2026) and their HFDA* method. This project does not claim that idea.
What differs here:

- **Both multipliers are >= 1.** A step never costs less than its length, so the Euclidean heuristic stays
  admissible.
- **Direction term.** Each cell stores the circular mean of the AIS course over ground (COG) and its
  consistency weight `s` (mean resultant length, 0 to 1). The penalty is `s × (1 - cos(movement - mean_dir)) / 2`:
  zero along the dominant direction, and small where traffic has no consistent direction.
- **Weights scale the penalty.** `α_freq` and `α_dir` scale the two penalties; sensitivity sweeps are
  reported (α_freq in-sample, α_dir on the hold-out set).
- **Grid.** A uniform 500 m grid (EPSG:25832) with a water mask derived from AIS itself (cells crossed by
  at least 2 tracks).
- **Evaluation.** A train/test split by day, with edge-grouped start/end pairs and paired tests.

## Method in brief

Grid features (`src/grid.py`, per 500 m cell):

- `count`: number of distinct tracks crossing the cell.
- `freq = log(1 + count) / log(1 + max_count)`, in [0, 1].
- `mean_dir_deg`: circular mean of COG; `dir_strength`: mean resultant length in [0, 1].
- `is_water = count >= 2` (`MIN_WATER_COUNT`); routes use the largest connected water component.

Edge cost for an 8-neighbour step into a destination cell (`edge_cost_m` in `src/route.py`):

```
cost = dist_m × (1 + α_freq × (1 − freq)) × (1 + α_dir × dir_penalty)
dir_penalty = dir_strength × (1 − cos(move_dir − mean_dir)) / 2      (0 when mean_dir is undefined)
```

`freq` and `dir_strength` are clamped to [0, 1], so both factors are >= 1 and `cost >= dist_m`.
With α = 0 all variants give the same route.

The three variants (`METHODS` in `src/config.py`):

| Method | α_freq | α_dir |
|---|---|---|
| `astar` (plain A*) | 0 | 0 |
| `astar_freq` (A*+freq) | 2 | 0 |
| `astar_freq_dir` (A*+freq+dir) | 2 | 1 |

## Evaluation

`uv run python -m src.route --holdout` runs the leakage-free evaluation:

- **Temporal split** (timestamps tz-naive, UTC): the train grid is built only from tracks that end by
  17 Oct 23:59:59 (13-17 Oct); test tracks start on or after 18 Oct (18-19 Oct). Tracks that cross the
  17/18 midnight go to neither set. Real data: 530 train, 229 test, 14 crossing tracks. The train grid has
  2439 water cells (2875 on the 7-day grid).
- **Pairs**: start and end of test tracks that lie within 0.03° of the bbox edge, chord >= 20 km. Each
  pair gets an edge group: S->N (57 candidates), N->S (34), WEST = {N->W, W->N, S->W, W->S} (18).
  East-connected pairs (edge snap distance 12-24 km) and same-edge pairs (ferry round trips) are not
  evaluated.
- **Sample**: 15 pairs per group (seed 42), 45 in total; robustness run on all 109 candidates.
- **Metrics**: Fréchet distance to the real test track and path length; wins / ties / losses against A*
  per pair; paired Wilcoxon signed-rank test (scipy).

Hold-out results (`route_metrics_holdout_by_group.csv`; all 45 routes found per method; α_freq = 2, α_dir = 1):

| Group | Median Fréchet km: A* | A*+freq | A*+freq+dir | Wins-losses vs A*: freq | freq+dir | Wilcoxon p: freq | freq+dir | Median path km: A* / freq+dir |
|---|---|---|---|---|---|---|---|---|
| S->N | 2.93 | 3.24 | 0.62 | 8-7 | 13-2 | 0.85 | 0.00031 | 101.63 / 103.58 |
| N->S | 2.63 | 2.33 | 0.68 | 11-4 | 12-3 | 0.055 | 0.00085 | 101.22 / 102.05 |
| WEST | 3.75 | 2.28 | 1.66 | 14-1 | 12-3 | 0.00012 | 0.0043 | 38.01 / 39.59 |
| ALL | 2.75 | 2.79 | 0.84 | 33-12 | 37-8 | 0.0022 | 1.5e-8 | 101.01 / 102.25 |

No ties occurred. Mean Fréchet km (ALL): 3.18 / 2.64 / 1.57. WEST path lengths are bimodal (mean about
70 km, median about 39 km), so read them by median.

Findings:

- **Frequency alone is unreliable.** On S->N it makes routes worse (median 2.93 to 3.24 km, 8-7, p 0.85),
  and its pooled median does not drop (2.75 to 2.79 km) even though it wins 33 of 45 pairs: wins count
  pairs, medians weigh size. It helps in WEST (3.75 to 2.28 km) and somewhat in N->S (p 0.055).
- **Direction is what helps.** A*+freq+dir lowers the median in every group.
- **Robustness** (all 109 candidates, `route_metrics_holdout_all.csv`): median Fréchet km 2.77 / 3.05 / 0.97
  for A* / A*+freq / A*+freq+dir; A*+freq+dir beats A* on 85 of 109 pairs (p 3.7e-14), A*+freq on 67
  (p 0.029).
- **α_dir sensitivity** (α_freq = 2, ALL, `sensitivity_holdout.csv`): median Fréchet km for α_dir 0 / 0.5 /
  1 / 2 / 4 = 2.79 / 1.04 / 0.84 / 0.84 / 0.84. The gain appears as soon as α_dir > 0 and is flat for
  α_dir >= 1. No parameters were tuned after seeing these results.
- Snap flag (endpoint snap distance > 2 km): 1 pair in WEST (2.12 km), none in S->N or N->S.

### Earlier in-sample evaluation (30 pairs, kept for comparison)

The first evaluation (`src.route` without `--holdout`) used a grid built from all 7 days and 30 pairs taken
from the same tracks, so it is **not** a generalisation result (leakage), and 27 of the 30 pairs were the
same north-south corridor. It is kept only for comparison (`route_metrics.csv`, `route_metrics_summary.csv`):

| Method | Fréchet mean / median km | Path mean / median km |
|---|---|---|
| astar | 3.14 / 2.75 | 100.6 / 101.2 |
| astar_freq | 2.91 / 3.15 | 101.6 / 102.0 |
| astar_freq_dir | 1.86 / 0.94 | 102.8 / 103.6 |

Data funnel: 117.6M raw rows (7 days) to 6.85M inside the bbox (Class A) to 773 tracks from 416 ships
(19,880 points after Douglas-Peucker at 50 m).

## Limitations

- Only two test days (18-19 Oct) and one region (Great Belt); 7 days of data in total.
- The Wilcoxon p-values are optimistic: pairs share the same corridor and the same days, so they are not
  independent (many S->N pairs have nearly identical A* paths).
- The water mask is derived from AIS points only (cells with count >= 2); there is no coastline or
  bathymetry. It has 15 water components; routes use the largest.
- East-connected and same-edge pairs are not evaluated, so the results do not cover them. The WEST group
  has only 18 candidates, so its estimates are noisy.
- One circular mean direction per cell is weak in two-way lanes (busiest cells have `dir_strength`
  0.02-0.24); direction bins would be a possible extension.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+. Slides and their export need Node >= 22 and
Chrome.

```bash
uv sync
```

## Run the entire pipeline

```bash
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19 \
  && uv run python -m src.trajectories \
  && uv run python -m src.grid \
  && uv run python -m src.route \
  && uv run python -m src.route --holdout \
  && uv run python -m src.figures --all \
  && uv run python -m src.figures --holdout-fig
```

| Step | Module | Input | Output | Runtime |
|---|---|---|---|---|
| 1. Ingest | `src.ingest` | DMA daily ZIP (aisdata.ais.dk) | `data/clean/date=*/part.parquet`, `outputs/tables/ingest_log.csv` | ~47 s/day incl. download |
| 2. Trajectories | `src.trajectories` | `data/clean/` | `data/trajectories/points.parquet`, `summary.parquet`, `outputs/tables/cleaning_funnel.csv` | ~2.5 s |
| 3. Grid | `src.grid` | `data/trajectories/points.parquet` | `data/grid/grid.parquet` | 0.6 s |
| 4. Route (in-sample) | `src.route` | `data/grid/grid.parquet`, trajectories | `data/grid/routes.parquet`, `outputs/tables/route_metrics*.csv`, `sensitivity.csv` | ~12 s |
| 4b. Hold-out | `src.route --holdout` | trajectories (`points.parquet`, `summary.parquet`) | `data/grid/grid_train.parquet`, `outputs/tables/route_metrics_holdout*.csv`, `sensitivity_holdout.csv` | ~32 s (incl. sensitivity) |
| 5. Figures | `src.figures --all` / `--holdout-fig` | all of the above | `outputs/figures/fig01`-`fig09`, `outputs/tables/tab01_summary.csv` / `fig10` | not measured |

Notes:
- Ingest skips days that already have a Parquet file (use `--force` to reprocess).
- The raw ZIP/CSV is deleted after each day; each day needs ~3 GB of temporary disk.
- Raw CSV is never loaded fully into memory; DuckDB does the heavy work.

Other options:

```bash
uv run python -m src.ingest --file aisdk-2026-10-19.zip                   # manually downloaded .zip/.csv
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19 --force   # reprocess existing days (a failed --force keeps the old Parquet and log row)
uv run python -m src.route --skip-sensitivity                             # skip the alpha_freq sensitivity sweep
uv run python -m src.route --holdout --skip-sensitivity                   # hold-out without the alpha_dir sweep
uv run python -m src.route --holdout --out-grid g.parquet --out-by-group b.csv --out-all a.csv  # hold-out output paths
uv run python -m src.figures --eda                                        # fig01-fig05 + tab01 only
uv run python -m src.figures --final                                      # fig06-fig09 only
uv run python -m src.figures --holdout-fig                                # fig10 (hold-out groups) only; not part of --all
uv run python -m src.figures --all --out-dir some/dir                     # write figures elsewhere
```

`src.grid` accepts `--points` / `--out`; `src.route` accepts `--grid`, `--summary`, `--points`,
`--out-routes`, `--out-metrics`, `--out-summary`, `--out-sensitivity`; with `--holdout` it also accepts
`--out-grid`, `--out-by-group`, `--out-all` (`--out-metrics` and `--out-sensitivity` then name the hold-out
pair table and the alpha_dir sweep; it rejects `--grid`, `--out-routes`, `--out-summary`);
`src.trajectories` accepts `--clean-dir`; `src.figures` also accepts `--table`. Defaults come from
`src/config.py`.

```mermaid
flowchart LR
    A["DMA daily ZIP<br>aisdata.ais.dk"] --> B["src.ingest<br>DuckDB: bbox, Class A, valid MMSI"]
    B --> C[("data/clean/date=*/part.parquet")]
    C --> D["src.trajectories<br>dedup, static fill, ship type, stationary,<br>speed above 50 kn, 30 min split,<br>short tracks, DP 50 m, EPSG:25832"]
    D --> E[("data/trajectories/<br>points.parquet + summary.parquet")]
    E --> F["src.grid<br>500 m cells, freq, mean_dir,<br>dir_strength, water mask count >= 2"]
    F --> G[("data/grid/grid.parquet")]
    G --> H["src.route<br>A*, A*+freq, A*+freq+dir, Fréchet"]
    E --> HO["src.route --holdout<br>train grid 13-17 Oct,<br>test pairs 18-19 Oct, Wilcoxon"]
    H --> I[("data/grid/routes.parquet<br>outputs/tables/route_metrics*.csv<br>sensitivity.csv")]
    HO --> IH[("outputs/tables/<br>route_metrics_holdout*.csv<br>sensitivity_holdout.csv")]
    I --> J["src.figures"]
    IH --> J
    E --> J
    J --> K[/"outputs/figures<br>fig01 - fig10"/]

    B -.-> L["ingest_log.csv"]
    D -.-> M["cleaning_funnel.csv"]
    J -.-> N["tab01_summary.csv"]
```

## Slides

The seminar deck (Turkish, reveal.js) is `outputs/slides.html`: one self-contained HTML file that works
offline from `file://` (fonts, figures and data inlined; formulas pre-rendered with KaTeX at build time).
Build it after the pipeline has run:

```bash
PYTHONPATH=. uv run python presentation/export_data.py presentation/data.json  # read-only export (gitignored)
python3 presentation/build_slides.py . outputs/slides.html                     # needs Node for the KaTeX pre-render
```

Every number on the slides is read from the CSVs at build time, and the build fails if a claim on a
slide no longer matches the data (`check_claims` in `build_slides.py`).

Keys: Left/Right, Space (next), S (speaker notes), F (fullscreen), Esc (overview).

- A* animation (`#/anim-astar`): Right/Space/N/PageDown step it (20 steps; once finished they move to the
  next slide), P play/pause, R reset. On other slides P is reveal's "previous".
- Route animation (`#/anim-routes`): Right shows the next route.

PDF export (Node >= 22 and Chrome; no npm packages; raw CDP on an ephemeral port):

```bash
node presentation/record.js pdf outputs/slides.html outputs/slides.pdf       # 1920x1080 pages, animations in final state
node presentation/record.js mp4 outputs/slides.html outputs/slides_anim.mp4  # animations only, needs ffmpeg
```

Env overrides: `CHROME_BIN=/path/to/chrome`, `FFMPEG_BIN=/path/to/ffmpeg`. Both outputs are gitignored.
Fallback: open `outputs/slides.html?print-pdf` in Chrome and print to PDF (margins none, background
graphics on).

Vendored in `presentation/vendor/` (both MIT): reveal.js 5.2.1 and KaTeX 0.16.22.

An older scroll-driven deck (`outputs/presentation.html`, live A* in the browser) is still built by
`python3 presentation/build.py`; `node presentation/verify.js "$PWD/presentation"` checks its JS A*,
Fréchet and DP against Python.

## Repository layout

```
ais-seminar/
├── README.md, PROGRESS.md, SEMINER_PLAN.md   # docs, phase log, original plan
├── CLAUDE.md, .claude/                       # AI-assistant instructions, agents, hooks
├── pyproject.toml, uv.lock                   # dependencies (uv)
├── src/
│   ├── config.py        # all constants: dates, bbox, paths, thresholds, methods
│   ├── ingest.py        # download -> bbox slice -> daily Parquet -> delete raw
│   ├── trajectories.py  # cleaning, track splitting, Douglas-Peucker
│   ├── grid.py          # 500 m grid: count, freq, direction, water mask
│   ├── route.py         # A* and traffic-aware A*, metrics, hold-out evaluation
│   └── figures.py       # fig01-fig10, tab01
├── tests/               # pytest, synthetic AIS fixtures (slow tests need real data)
├── presentation/        # slide sources (slides.html/css/js), build and export scripts, vendor/
├── outputs/
│   ├── figures/         # SVG figures (PNGs gitignored)
│   ├── tables/          # CSV results
│   ├── slides.html      # built seminar deck
│   └── presentation.html  # older scroll deck
└── data/                # gitignored: raw/, clean/, trajectories/, grid/
```

## Tests and lint

```bash
uv run pytest -q -m "not slow"     # fast tests (synthetic data)
uv run pytest -q                   # all tests; slow ones need real data under data/ (run the pipeline first)
uv run ruff check .                # lint
```

## Data and credit

Contains data from the Danish Maritime Authority, used in accordance with the conditions for the use of
Danish public data. The raw AIS data (daily files from aisdata.ais.dk) is not stored in this repository;
`src.ingest` downloads it and keeps only the bbox slice locally under `data/` (gitignored).

## References

- Choi, S.-W., Roh, M., Yeo, I.-C., Yoo, W., Han, S. (2026). A route planning method for small ships based
  on historical AIS data. *Ocean Engineering*, 343, 123372. doi:10.1016/j.oceaneng.2025.123372
- Yang, T.-Y., Zou, L., Wu, Z.-X., Chen, W.-M. (2025). An improved A-star algorithm coupled with graph
  division and AIS data for ship path planning. *Ocean Engineering*, 330, 121234.
  doi:10.1016/j.oceaneng.2025.121234
- Deng, Y., Ren, Y. (2025). ADSRP: A DBSCAN-SNN framework for AIS-based ship route planning using
  spatiotemporal feature fusion. *Informatica*, 49(5), 397–410. doi:10.31449/inf.v49i5.8979
- Svøðstein, J., Kristmundsson, J. (2026). Data quality over algorithms: A multi-factor analysis of AIS
  vessel classification. *ICOIN 2026*, IEEE, 13–19.

## AI assistance

The project was developed with AI coding assistance (Claude Code); the agent definitions, hooks and the
phase-check skill are in `.claude/`. Code changes went through a separate reviewer agent, data-generating
steps were checked by a data-quality agent with independent recounts, and the orchestrating session re-ran
the tests and pipeline steps itself rather than trusting agent reports (see [PROGRESS.md](PROGRESS.md)).

## License

MIT, see [LICENSE](LICENSE). The AIS data is subject to the Danish Maritime Authority's conditions above.
