"""Fixtures that generate synthetic AIS data in raw DMA CSV format (no real data needed)."""

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
import pytest

from src import config

DMA_COLUMNS = [
    "Timestamp",
    "Type of mobile",
    "MMSI",
    "Latitude",
    "Longitude",
    "Navigational status",
    "ROT",
    "SOG",
    "COG",
    "Heading",
    "IMO",
    "Callsign",
    "Name",
    "Ship type",
    "Cargo type",
    "Width",
    "Length",
    "Type of position fixing device",
    "Draught",
    "Destination",
    "ETA",
    "Data source type",
    "Size A",
    "Size B",
    "Size C",
    "Size D",
]
STATIC_COLUMNS = ["Name", "Ship type", "Width", "Length", "Draught"]

# mmsi, name, ship type, width (m), length (m), draught (m), start lat, start lon, cog (deg)
SHIPS = [
    (219000001, "NORD CARGO", "Cargo", 20, 140, 7.5, 55.00, 10.90, 0.0),
    (219000002, "BALTIC TANKER", "Tanker", 30, 180, 9.0, 55.70, 11.00, 180.0),
    (219000003, "BELT FERRY", "Passenger", 25, 160, 5.5, 55.30, 10.60, 90.0),
]
ROWS_PER_SHIP = 64  # 3 * 64 = 192 valid rows
N_DUPLICATES = 4
N_INVALID = 4  # 3 * 64 + 4 + 4 = 200 rows


def _ship_rows(ship: tuple, start: datetime, rng: np.random.Generator) -> list[dict]:
    mmsi, name, ship_type, width, length, draught, lat0, lon0, cog = ship
    sog_kn = 12.0
    step_s = 60
    step_m = sog_kn * 1852 / 3600 * step_s
    dlat = step_m * np.cos(np.radians(cog)) / 111_320
    dlon = step_m * np.sin(np.radians(cog)) / (111_320 * np.cos(np.radians(lat0)))
    rows = []
    for i in range(ROWS_PER_SHIP):
        has_static = i % 8 == 0  # static fields empty in most rows
        rows.append(
            {
                "Timestamp": (start + timedelta(seconds=i * step_s)).strftime(config.DMA_TIMESTAMP_FORMAT),
                "Type of mobile": config.MOBILE_TYPE,
                "MMSI": str(mmsi),
                "Latitude": f"{lat0 + i * dlat:.6f}",
                "Longitude": f"{lon0 + i * dlon:.6f}",
                "Navigational status": "Under way using engine" if i % 5 else "Unknown value",
                "ROT": "0.0",
                "SOG": f"{sog_kn + rng.normal(0, 0.3):.1f}",
                "COG": f"{cog:.1f}",
                "Heading": str(int(cog)) if i % 10 else str(config.INVALID_HEADING),
                "IMO": f"9{mmsi % 1_000_000:06d}",
                "Callsign": f"OX{mmsi % 1000:03d}",
                "Name": name if has_static else "",
                "Ship type": ship_type if has_static else ("Undefined" if i % 8 == 1 else ""),
                "Cargo type": "",
                "Width": str(width) if has_static else "",
                "Length": str(length) if has_static else "",
                "Type of position fixing device": "GPS" if has_static else "Undefined",
                "Draught": str(draught) if has_static else "",
                "Destination": "AARHUS" if has_static else "Unknown",
                "ETA": "",
                "Data source type": "AIS",
                "Size A": "",
                "Size B": "",
                "Size C": "",
                "Size D": "",
            }
        )
    return rows


@pytest.fixture
def synthetic_dma_df() -> pd.DataFrame:
    """200 raw rows for 3 ships in DMA format; all values are strings like in the CSV.

    Includes exact duplicate rows, lat=91/lon=181 rows, heading=511,
    empty static fields and "Undefined"/"Unknown" strings.
    """
    rng = np.random.default_rng(42)
    start = datetime.combine(config.END_DATE, time(8, 0))
    rows = [r for ship in SHIPS for r in _ship_rows(ship, start, rng)]

    # Same message received by several base stations -> exact duplicates
    rows += [dict(rows[i]) for i in (5, 70, 140, 141)][:N_DUPLICATES]

    # Unknown position: lat=91, lon=181
    for k in range(N_INVALID):
        bad = dict(rows[10 + k * ROWS_PER_SHIP // 2])
        bad["Latitude"] = f"{config.INVALID_LAT:.6f}"
        bad["Longitude"] = f"{config.INVALID_LON:.6f}"
        rows.append(bad)

    df = pd.DataFrame(rows, columns=DMA_COLUMNS)
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


@pytest.fixture
def synthetic_dma_csv(synthetic_dma_df, tmp_path):
    """Writes the synthetic data as a DMA-style CSV file and returns its path."""
    path = tmp_path / f"aisdk-{config.END_DATE.isoformat()}.csv"
    synthetic_dma_df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Phase 2: synthetic "clean Parquet" points (15 columns, as written by src.ingest)
# ---------------------------------------------------------------------------
CLEAN_COLUMNS = [
    "timestamp", "mmsi", "lat", "lon", "sog", "cog", "heading", "nav_status",
    "ship_type", "length", "width", "draught", "name", "imo", "mobile_type",
]  # fmt: skip

# Expected (rows, ships) after each cleaning step for synthetic_clean_df.
# Ships: 1 Cargo (dups + collisions), 2 Tanker (spike), 3 Passenger (stationary blocks),
# 4 Tug (type filter), 5 Cargo (40-min gap), 6 Cargo (8 points), 7 Passenger (12 points, ~1 km),
# 8 Cargo (single point).
CLEAN_EXPECTED = {
    "read": (297, 8),  # 60+3 dup+2 collision+1 NULL-position, 60, 60, 60, 30, 8, 12, 1
    "dedup": (292, 8),  # -3 exact duplicates, -2 (mmsi, timestamp) collisions
    "static_fill": (292, 8),
    "ship_type": (232, 7),  # Tug (60 rows) removed
    "stationary": (211, 7),  # ship 3: 10 Moored + 10 sog 0.3 rows removed; ship 1 NULL lat/lon row removed
    "speed": (210, 7),  # the single spike point of ship 2 removed
}
# Tracks of synthetic_clean_df: after the speed step 8 tracks (ships 1,2,3 one each; ship 5 two;
# ships 6,7,8 one each); after the short-track filter 5 tracks (ships 6,7,8 dropped); rows 189.
CLEAN_EXPECTED_TRACKS = {"tracks_split": 8, "short_tracks": 5}
CLEAN_EXPECTED_TRACK_ROWS = 189  # 60 + 59 + 40 + 15 + 15
CLEAN_SPIKE_MMSI = 219000002
CLEAN_SPIKE_INDEX = 30
CLEAN_TUG_MMSI = 219000004
CLEAN_START = datetime(2026, 10, 13, 8, 0, 0)


def _clean_track(
    mmsi, n, lat0, lon0, cog, ship_type, name, *, sog=12.0, start=CLEAN_START, i0=0, **static
) -> list[dict]:
    """n points, 1-min steps at `sog` knots on a constant course. Static fields in every 10th row."""
    step_m = sog * 1852 / 3600 * 60
    dlat = step_m * np.cos(np.radians(cog)) / 111_320
    dlon = step_m * np.sin(np.radians(cog)) / (111_320 * np.cos(np.radians(lat0)))
    rows = []
    for k in range(n):
        i = i0 + k
        has_static = k % 10 == 0
        rows.append(
            {
                "timestamp": start + timedelta(minutes=i),
                "mmsi": mmsi,
                "lat": lat0 + i * dlat,
                "lon": lon0 + i * dlon,
                "sog": sog,
                "cog": float(cog),
                "heading": float(cog),
                "nav_status": "Under way using engine",
                "ship_type": ship_type if has_static else ("Undefined" if k % 10 == 1 else None),
                "length": static.get("length", 140.0) if has_static else np.nan,
                "width": static.get("width", 20.0) if has_static else np.nan,
                "draught": static.get("draught", 7.5) if has_static else np.nan,
                "name": name if has_static else ("" if k % 10 == 2 else None),
                "imo": 9000000 + mmsi % 1000,
                "mobile_type": config.MOBILE_TYPE,
            }
        )
    return rows


@pytest.fixture
def synthetic_clean_df() -> pd.DataFrame:
    """Clean-Parquet-like points (15 columns) with Phase 2 edge cases; counts in CLEAN_EXPECTED.

    1 (219000001) Cargo: 60 points + 3 exact duplicates + 2 (mmsi, timestamp) collisions with a
      slightly different position (copies of points 20 and 21, lat +0.0001), plus 1 extra row
      (08:00 + 100 min) with NULL lat/lon (removed in the stationary step).
    2 (219000002) Tanker: 60 points heading south; point 30 is a spike (~0.5 deg south, ~1800 kn).
    3 (219000003) Passenger: 60 points; 20-29 nav_status Moored (sog 8), 30-39 sog 0.3 under way,
      point 5 has sog NULL (kept).
    4 (219000004) Tug: 60 points (removed by type filter).
    5 (219000005) Cargo: 15 points, 40-min gap, 15 points (2 tracks of 15 points).
    6 (219000006) Cargo: 8 points (< 10 points, but ~2.6 km).
    7 (219000007) Passenger: 12 points at 3 kn (~1 km, < 2 km).
    8 (219000008) Cargo: single point.
    Static fields are filled only in every 10th row; "Undefined"/"" appear in others.
    """
    rows: list[dict] = []
    r1 = _clean_track(219000001, 60, 55.00, 10.90, 0, "Cargo", "NORD CARGO")
    rows += r1
    rows += [dict(r1[i]) for i in (5, 6, 7)]
    for i in (20, 21):
        collision = dict(r1[i])
        collision["lat"] += 0.0001
        rows.append(collision)
    null_pos = dict(r1[0])
    null_pos.update(timestamp=CLEAN_START + timedelta(minutes=100), lat=np.nan, lon=np.nan)
    rows.append(null_pos)

    r2 = _clean_track(CLEAN_SPIKE_MMSI, 60, 55.70, 11.00, 180, "Tanker", "BALTIC TANKER", length=180.0)
    r2[CLEAN_SPIKE_INDEX]["lat"] -= 0.5
    rows += r2

    r3 = _clean_track(219000003, 60, 55.30, 10.60, 90, "Passenger", "BELT FERRY", length=160.0)
    for i in range(20, 30):
        r3[i]["nav_status"] = "Moored"
        r3[i]["sog"] = 8.0
    for i in range(30, 40):
        r3[i]["sog"] = 0.3
    r3[5]["sog"] = np.nan
    rows += r3

    rows += _clean_track(CLEAN_TUG_MMSI, 60, 55.10, 10.70, 45, "Tug", "TUGGY")
    rows += _clean_track(219000005, 15, 55.40, 10.80, 0, "Cargo", "GAP CARGO")
    rows += _clean_track(219000005, 15, 55.40, 10.80, 0, "Cargo", "GAP CARGO", i0=55)
    rows += _clean_track(219000006, 8, 55.20, 11.20, 270, "Cargo", "SHORT CARGO")
    rows += _clean_track(219000007, 12, 55.60, 10.70, 90, "Passenger", "SLOW PAX", sog=3.0)
    rows += _clean_track(219000008, 1, 55.50, 11.10, 0, "Cargo", "SINGLE")

    df = pd.DataFrame(rows, columns=CLEAN_COLUMNS)
    df["timestamp"] = df["timestamp"].astype("datetime64[us]")
    df["mmsi"] = df["mmsi"].astype("int64")
    df["imo"] = df["imo"].astype("int64")
    return df.sample(frac=1.0, random_state=0).reset_index(drop=True)


@pytest.fixture
def write_clean_parquet(tmp_path):
    """Returns a function (df, name='part.parquet') -> Path that writes df as Parquet via DuckDB."""
    import duckdb

    def _write(df: pd.DataFrame, name: str = "part.parquet"):
        path = tmp_path / name
        con = duckdb.connect()
        con.register("df_in", df)
        con.execute(f"COPY (SELECT * FROM df_in) TO '{path}' (FORMAT PARQUET)")
        con.close()
        return path

    return _write
