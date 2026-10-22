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
