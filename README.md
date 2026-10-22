# Traffic-Aware Route Planning Using AIS Data

Seminar project: do traffic density and direction derived from historical AIS data make A* routes
closer to real vessel behavior? Region: Great Belt, Denmark; 7 days of DMA AIS data.
Full plan: [SEMINER_PLAN.md](SEMINER_PLAN.md). Progress: [PROGRESS.md](PROGRESS.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync
```

## Usage

```bash
uv run pytest -q -m "not slow"     # quick tests (synthetic data)
uv run ruff check .                # lint
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19   # pipeline (Phase 1+)
uv run python -m src.ingest --file aisdk-2026-10-19.zip            # manually downloaded .zip/.csv
uv run python -m src.ingest --start 2026-10-13 --end 2026-10-19 --force   # reprocess existing days (a failed --force keeps the old Parquet and log row)
```

## Pipeline

_Mermaid diagram added in Phase 5._

## Data license

Contains data from the Danish Maritime Authority, used in accordance with the conditions for the
use of Danish public data.
