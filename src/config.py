"""Single source of project constants: dates, region, paths, filters, thresholds."""

from datetime import date
from pathlib import Path

# --- Date range (inclusive) ---
START_DATE = date(2026, 10, 13)
END_DATE = date(2026, 10, 19)

# --- Region: Great Belt (lat_min, lat_max, lon_min, lon_max), degrees WGS84 ---
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 54.95, 55.75, 10.55, 11.35
BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

# --- Source ---
DMA_URL = "http://web.ais.dk/aisdata/aisdk-{date}.zip"  # date: YYYY-MM-DD
DMA_TIMESTAMP_FORMAT = "%d/%m/%Y %H:%M:%S"
DMA_CREDIT = (
    "Contains data from the Danish Maritime Authority, used in accordance with "
    "the conditions for the use of Danish public data."
)

# --- Paths ---
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
TRAJ_DIR = DATA_DIR / "trajectories"
GRID_DIR = DATA_DIR / "grid"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# --- Filters and invalid values ---
MOBILE_TYPE = "Class A"
SHIP_TYPES = ("Cargo", "Tanker", "Passenger")
NULL_STRINGS = ("Undefined", "Unknown")
INVALID_LAT = 91.0
INVALID_LON = 181.0
INVALID_HEADING = 511
MMSI_DIGITS = 9

# --- Projections ---
EPSG_WGS84 = 4326
EPSG_METRIC = 25832  # ETRS89 / UTM 32N, meters

# --- Phase 2: cleaning and trajectories ---
STATIONARY_SOG_KN = 0.5
STATIONARY_NAV_STATUS = ("Moored", "At anchor")
MAX_SPEED_KN = 50.0
TRACK_GAP_MIN = 30
MIN_TRACK_POINTS = 10
MIN_TRACK_LENGTH_M = 2000.0
DP_TOLERANCE_M = 50.0

# --- Phase 4: grid and routing ---
CELL_SIZE_M = 500.0
MIN_WATER_COUNT = 2
# method name -> (alpha_freq, alpha_dir)
METHODS = {
    "astar": (0.0, 0.0),
    "astar_freq": (2.0, 0.0),
    "astar_freq_dir": (2.0, 1.0),
}
SENSITIVITY_ALPHA_FREQ = (0.0, 0.5, 1.0, 2.0, 4.0)
N_ROUTE_PAIRS = 30
