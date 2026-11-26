"""Single source of project constants: dates, region, paths, filters, thresholds."""

from datetime import date
from pathlib import Path

# --- Date range (inclusive) ---
START_DATE = date(2026, 10, 13)
END_DATE = date(2026, 10, 19)

# --- Region: Great Belt (lat_min, lat_max, lon_min, lon_max), degrees WGS84 ---
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 54.95, 55.75, 10.55, 11.35
BBOX = (LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
MEAN_LAT_BBOX = (LAT_MIN + LAT_MAX) / 2

# --- Source ---
# date: YYYY-MM-DD. Old host web.ais.dk timed out on 2026-10-22; aisdata.ais.dk works.
DMA_URL = "http://aisdata.ais.dk/aisdk-{date}.zip"
DMA_FILENAME_REGEX = r"aisdk-(\d{4}-\d{2}-\d{2})"  # date part of the DMA file name
DOWNLOAD_TIMEOUT_S = 60
DOWNLOAD_BLOCK_BYTES = 1024 * 1024
DOWNLOAD_PROGRESS_BYTES = 50 * 1024 * 1024
DOWNLOAD_USER_AGENT = "Mozilla/5.0 (ais-seminar ingest)"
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
INGEST_LOG = TABLES_DIR / "ingest_log.csv"

# --- Filters and invalid values ---
MOBILE_TYPE = "Class A"
SHIP_TYPES = ("Cargo", "Tanker", "Passenger")
NULL_STRINGS = ("Undefined", "Unknown", "Unknown value")
INVALID_LAT = 91.0
INVALID_LON = 181.0
INVALID_HEADING = 511
MMSI_DIGITS = 9
MMSI_MIN = 10 ** (MMSI_DIGITS - 1)
MMSI_MAX = 10**MMSI_DIGITS - 1

# Standard column name -> normalized source names (lowercase, letters and digits only)
COLUMN_ALIASES = {
    "timestamp": ["timestamp", "basedatetime", "datetime", "time", "basedatetimeutc"],
    "mmsi": ["mmsi"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "long"],
    "sog": ["sog", "speedoverground"],
    "cog": ["cog", "courseoverground"],
    "heading": ["heading", "trueheading"],
    "nav_status": ["navigationalstatus", "status", "navstatus"],
    "ship_type": ["shiptype", "vesseltype"],
    "length": ["length"],
    "width": ["width"],
    "draught": ["draught", "draft"],
    "name": ["name", "vesselname"],
    "imo": ["imo"],
    "mobile_type": ["typeofmobile", "transceiverclass", "transceiver"],
}

# --- Phase 1: ingest ---
# Standard columns cast to DOUBLE / BIGINT; the rest stay VARCHAR (or timestamp)
DOUBLE_COLS = ("lat", "lon", "sog", "cog", "heading", "length", "width", "draught")
BIGINT_COLS = ("mmsi", "imo")
REQUIRED_COLS = ("timestamp", "mmsi", "lat", "lon", "mobile_type")
INGEST_LOG_FIELDS = (
    "date",
    "status",
    "raw_rows",
    "kept_rows",
    "n_ships",
    "bad_rows",
    "physical_lines",
    "seconds",
)
# Min share of raw rows with a parseable timestamp; below this the day is "suspect_empty"
MIN_TIMESTAMP_PARSE_RATE = 0.5
# Raw CSV read: latin-1 never fails on stray non-UTF-8 bytes in free-text fields
CSV_ENCODING = "latin-1"
MAX_LINE_SIZE_BYTES = 16 * 1024 * 1024  # DuckDB default 2 MB; avoid losing a day on one huge line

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
VARCHAR_NULL_COLS = ("ship_type", "nav_status", "name")  # NULL_STRINGS / "" -> NULL here
STATIC_FILL_COLS = ("ship_type", "length", "width", "draught", "name")  # per-MMSI mode fill
MAX_REJECT_STREAK = 3  # speed filter: reset anchor after this many consecutive rejections
KNOT_MS = 0.514444  # 1 knot in m/s
TRAJ_POINTS = TRAJ_DIR / "points.parquet"
TRAJ_SUMMARY = TRAJ_DIR / "summary.parquet"
CLEANING_FUNNEL = TABLES_DIR / "cleaning_funnel.csv"

# --- Phase 4: grid and routing ---
CELL_SIZE_M = 500.0
MIN_WATER_COUNT = 2
GRID_PATH = GRID_DIR / "grid.parquet"
GRID_DENSIFY_STEP_M = 125.0  # CELL_SIZE_M / 4
GRID_BOUNDARY_SAMPLES = 100  # points per bbox edge when projecting
# segments longer than this (m) are not densified (reporting gap: vessel path unknown)
GRID_MAX_GAP_M = 5000.0
# method name -> (alpha_freq, alpha_dir)
METHODS = {
    "astar": (0.0, 0.0),
    "astar_freq": (2.0, 0.0),
    "astar_freq_dir": (2.0, 1.0),
}
SENSITIVITY_ALPHA_FREQ = (0.0, 0.5, 1.0, 2.0, 4.0)
N_ROUTE_PAIRS = 30
ROUTES_PATH = GRID_DIR / "routes.parquet"
ROUTE_METRICS = TABLES_DIR / "route_metrics.csv"
ROUTE_METRICS_SUMMARY = TABLES_DIR / "route_metrics_summary.csv"
SENSITIVITY_TABLE = TABLES_DIR / "sensitivity.csv"
SENSITIVITY_ALPHA_DIR = 0.0  # isolates the frequency effect
ROUTE_PAIR_EDGE_DEG = 0.03  # start/end must lie this close (deg) to the bbox edge
ROUTE_PAIR_MIN_CHORD_M = 30000.0
ROUTE_PAIR_SEED = 42

# Leakage-free, edge-grouped hold-out evaluation (train: 13-17 Oct, test: 18-19 Oct)
HOLDOUT_TRAIN_END = "2026-10-17 23:59:59"  # tz-naive, treated as UTC
HOLDOUT_TEST_START = "2026-10-18"
HOLDOUT_MIN_CHORD_M = 20000.0
HOLDOUT_N_PER_GROUP = 15
HOLDOUT_SEED = 42
HOLDOUT_SNAP_FLAG_M = 2000.0  # snap distance (m) above which a pair is flagged
HOLDOUT_GROUPS = ("S->N", "N->S", "WEST")
HOLDOUT_EDGE_GROUPS = {  # (start_edge, end_edge) -> group label; other pairs are not evaluated
    ("S", "N"): "S->N",
    ("N", "S"): "N->S",
    ("N", "W"): "WEST",
    ("W", "N"): "WEST",
    ("S", "W"): "WEST",
    ("W", "S"): "WEST",
}
HOLDOUT_BASELINE_METHOD = "astar"
HOLDOUT_ALL_LABEL = "ALL"
HOLDOUT_TIE_TOL_KM = 1e-9  # |frechet diff| (km) counted as a tie vs the baseline
HOLDOUT_GRID_PATH = GRID_DIR / "grid_train.parquet"
ROUTE_METRICS_HOLDOUT = TABLES_DIR / "route_metrics_holdout.csv"
ROUTE_METRICS_HOLDOUT_BY_GROUP = TABLES_DIR / "route_metrics_holdout_by_group.csv"
ROUTE_METRICS_HOLDOUT_ALL = TABLES_DIR / "route_metrics_holdout_all.csv"
SENSITIVITY_HOLDOUT_ALPHA_DIR = (0.0, 0.5, 1.0, 2.0, 4.0)
SENSITIVITY_HOLDOUT_ALPHA_FREQ = 2.0
SENSITIVITY_HOLDOUT_TABLE = TABLES_DIR / "sensitivity_holdout.csv"
FRECHET_RESAMPLE_M = 250.0
N_EXAMPLE_ROUTES = 3

# --- Phase 3: figures ---
FIG_DPI = 300
FIG_SOURCE_NOTE = "Data: Danish Maritime Authority"
FIG_AXES_FONTSIZE = 11
FIG_TITLE_FONTSIZE = 13
FIG_NOTE_FONTSIZE = 8
FIG_TICK_FONTSIZE = 10
SHIP_TYPE_COLORS = {"Cargo": "#0072B2", "Tanker": "#D55E00", "Passenger": "#009E73"}  # Okabe-Ito
FIG_NEUTRAL_COLOR = "#555555"
FIG_ACCENT_COLOR = "#0072B2"
N_SAMPLE_TRACKS = 50
FIG_RANDOM_SEED = 42
DENSITY_BIN_DEG = 0.005
DENSITY_CMAP = "viridis"
DP_EXAMPLE_TRAJ_ID = None  # None = auto-pick (see figures.pick_dp_track)
DP_EXAMPLE_MIN_LENGTH_KM = 20.0
DP_ZOOM_MARGIN = 0.05  # fraction of track extent added on each side
TAB01_SUMMARY = TABLES_DIR / "tab01_summary.csv"
FIGURES_DECIMALS = 2
INGEST_OK_STATUS = "ok"
FIG_MAP_SIZE_IN = (6.0, 8.5)  # width, height (inches) of a bbox map at true aspect
FIG_MAP_CBAR_SIZE_IN = (7.5, 8.5)  # same, with a colorbar
FUNNEL_LABELS = {
    "dedup": "Tekrarlar silindi",
    "ship_type": "Cargo/Tanker/Passenger",
    "stationary": "Duran gemiler elendi",
    "speed": "Hız filtresi",
    "tracks_split": "Yörüngelere bölündü",
    "short_tracks": "Kısa yörüngeler elendi",
    "dp": "DP sadeleştirme",
}
FUNNEL_SKIP = ("read", "static_fill")  # read == bbox+Class A rows; static_fill == dedup rows

# --- Phase 5: final figures (fig06-fig09) ---
METHOD_LABELS = {"astar": "A*", "astar_freq": "A* + frekans", "astar_freq_dir": "A* + frekans + yön"}
METHOD_COLORS = {"astar": "#E69F00", "astar_freq": "#56B4E9", "astar_freq_dir": "#CC79A7"}  # Okabe-Ito
REAL_TRACK_COLOR = "#222222"
FREQ_CMAP = "magma_r"
QUIVER_STEP = 3  # arrow on every N-th water cell (row and col)
QUIVER_COLOR = "#0072B2"
QUIVER_ARROW_SCALE_CELLS = 3.0  # arrow length at dir_strength=1, in grid cells (<= QUIVER_STEP: no overlap)
QUIVER_WIDTH = 0.003  # shaft width, fraction of axes width
ROUTE_ZOOM_MARGIN = 0.1  # fraction of pair extent added on each side
ROUTE_MIN_MARGIN_DEG = 0.01  # margin (deg) when a pair extent is zero
ROUTE_PANEL_RATIO_CLIP = (0.15, 3.0)  # clamp of panel width/height ratio
ROUTE_WATER_COLOR = "#DCE9F2"
ROUTE_LINEWIDTHS = {"real": 1.8, "route": 1.6}
ROUTE_PANELS_SIZE_IN = (11.0, 7.5)
METRICS_FIG_SIZE_IN = (10.0, 5.5)
SENS_FIG_SIZE_IN = (7.5, 5.5)
HOLDOUT_FIG_NAME = "fig10_holdout_groups"
HOLDOUT_FIG_SIZE_IN = (12.0, 7.5)  # slide figure shown ~1100 px wide (1 pt ~ 1.27 px)
HOLDOUT_FIG_AXES_FONTSIZE = 20
HOLDOUT_FIG_TICK_FONTSIZE = 18
HOLDOUT_FIG_LABEL_FONTSIZE = 16  # bar value labels
HOLDOUT_FIG_BAR_WIDTH = 0.25
HOLDOUT_FIG_YHEADROOM = 1.2  # y max = tallest bar x this (legend row space)
SENS_MEDIAN_ALPHA = 0.45
SENS_MEDIAN_COLOR = "#D55E00"
M_PER_DEG_LAT = 111_320.0  # approx. meters per degree (cell polygons in lon/lat)

# --- Slides (Phase 7) ---
SLIDES_EXAMPLE_GROUPS = ("S->N", "N->S")
SLIDES_CHECK_TOL_KM = 1e-6  # recomputed hold-out example vs route_metrics_holdout.csv
SLIDES_HAND_STEP_M = 500.0
SLIDES_HAND_ALPHA_FREQ = 2.0
SLIDES_HAND_ALPHA_DIR = 1.0
# (label, freq, dir_strength s, move-vs-mean angle delta deg, direction penalty, expected cost m)
# mean_dir = 0; penalty = s * (1 - cos(delta)) / 2, so s = 0.8 with delta = 180 gives 0.8
SLIDES_HAND_CALC_ROWS = (
    ("dense same direction", 0.9, 1.0, 0.0, 0.0, 600.0),
    ("dense opposite", 0.9, 0.8, 180.0, 0.8, 1080.0),
    ("sparse", 0.2, 0.0, 0.0, 0.0, 1300.0),
)
