"""Phase 2: cleaning, track splitting and Douglas-Peucker simplification of AIS points.

Steps 1-4 run inside DuckDB (table `ais` in the given connection); steps 5-9 work on a pandas
DataFrame (after steps 1-4 only a small subset remains); `run` orchestrates all steps and `main`
is the CLI (`uv run python -m src.trajectories`).
Units: sog in knots, cog in degrees, x/y in meters (EPSG:25832), time differences in seconds,
track length in meters (summary: length_km in km).

Funnel pattern: every step function returns (rows, n_ships) measured right after the step
(`load_dedup` returns a dict with "read" and "dedup"). `run` builds cleaning_funnel.csv with the
steps: read, dedup, static_fill, ship_type, stationary, speed, tracks_split, short_tracks, dp.
The `tracks` column of the funnel is empty (NA) for the steps before splitting.
"""

import argparse
import sys
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from src import config

TABLE = "ais"
NUMERIC_STATIC_COLS = tuple(c for c in config.STATIC_FILL_COLS if c not in config.VARCHAR_NULL_COLS)


def _sql_list(values: Iterable[str]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def count(con: duckdb.DuckDBPyConnection, table: str = TABLE) -> tuple[int, int]:
    """Return (number of rows, number of distinct MMSI) of a table."""
    rows, ships = con.execute(f"SELECT count(*), count(DISTINCT mmsi) FROM {table}").fetchone()
    return int(rows), int(ships)


def load_dedup(
    con: duckdb.DuckDBPyConnection, paths: str | Path | Iterable[str | Path]
) -> dict[str, tuple[int, int]]:
    """Step 1: read Parquet file(s) into table `ais`, drop duplicates.

    1) exact duplicate rows are dropped (SELECT DISTINCT);
    2) exactly one row per (mmsi, timestamp) is kept (dt=0 makes speed undefined). The choice is
       deterministic: smallest (lat, lon, then the remaining columns). This is a conscious
       trade-off: the pick is arbitrary w.r.t. which position is correct; step 5 (speed filter)
       removes a wrong position later.
    Returns {"read": (rows, ships), "dedup": (rows, ships)}.
    """
    if isinstance(paths, str | Path):
        paths = [paths]
    paths = list(paths)
    if not paths:
        raise ValueError("load_dedup: no Parquet paths given")
    file_list = _sql_list(str(p) for p in paths)
    # hive_partitioning=false: otherwise DuckDB adds a virtual `date` column
    con.execute(
        f"CREATE OR REPLACE TABLE raw_ais AS "
        f"SELECT * FROM read_parquet([{file_list}], hive_partitioning=false)"
    )
    read = count(con, "raw_ais")
    con.execute(
        f"""
        CREATE OR REPLACE TABLE {TABLE} AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, row_number() OVER (
                PARTITION BY mmsi, timestamp
                ORDER BY lat, lon, sog, cog, heading, nav_status, ship_type, length, width,
                         draught, name, imo, mobile_type
            ) AS rn
            FROM (SELECT DISTINCT * FROM raw_ais)
        ) WHERE rn = 1
        """
    )
    con.execute("DROP TABLE raw_ais")
    return {"read": read, "dedup": count(con)}


def fill_static(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Step 2: null-like strings -> NULL, then fill static fields per MMSI with the mode.

    ship_type/nav_status/name: values in config.NULL_STRINGS and "" become NULL.
    length/width/draught <= 0 or NaN are treated as NULL first.
    ship_type, length, width, draught, name: the most frequent non-null value of the MMSI
    (tie: smallest value) is written to ALL rows of that MMSI. An MMSI with no non-null
    value keeps NULL.
    """
    null_list = _sql_list(config.NULL_STRINGS)
    for col in config.VARCHAR_NULL_COLS:
        con.execute(f"UPDATE {TABLE} SET {col} = NULL WHERE {col} IN ({null_list}) OR {col} = ''")
    # invalid numeric statics (<= 0 or NaN) are treated as NULL, otherwise a mode of 0 could win
    for col in NUMERIC_STATIC_COLS:
        con.execute(f"UPDATE {TABLE} SET {col} = NULL WHERE {col} <= 0 OR isnan(CAST({col} AS DOUBLE))")
    for col in config.STATIC_FILL_COLS:
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE mode_{col} AS
            SELECT mmsi, {col} AS val FROM (
                SELECT mmsi, {col}, row_number() OVER (
                    PARTITION BY mmsi ORDER BY count(*) DESC, {col} ASC
                ) AS rk
                FROM {TABLE} WHERE {col} IS NOT NULL GROUP BY mmsi, {col}
            ) WHERE rk = 1
            """
        )
    selects = ", ".join(f"m_{c}.val AS {c}" for c in config.STATIC_FILL_COLS)
    joins = " ".join(f"LEFT JOIN mode_{c} m_{c} ON m_{c}.mmsi = t.mmsi" for c in config.STATIC_FILL_COLS)
    cols_in_order = _columns(con)
    other = ", ".join(f"t.{c}" for c in cols_in_order if c not in config.STATIC_FILL_COLS)
    con.execute(f"CREATE OR REPLACE TEMP TABLE filled AS SELECT {other}, {selects} FROM {TABLE} t {joins}")
    order = ", ".join(cols_in_order)
    con.execute(f"CREATE OR REPLACE TABLE {TABLE} AS SELECT {order} FROM filled")
    con.execute("DROP TABLE filled")
    for col in config.STATIC_FILL_COLS:
        con.execute(f"DROP TABLE mode_{col}")
    return count(con)


def _columns(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE {TABLE}").fetchall()]


def filter_ship_type(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Step 3: keep ship_type in config.SHIP_TYPES (NULL ship_type is dropped)."""
    types = _sql_list(config.SHIP_TYPES)
    con.execute(f"DELETE FROM {TABLE} WHERE ship_type IS NULL OR ship_type NOT IN ({types})")
    return count(con)


def drop_stationary(con: duckdb.DuckDBPyConnection) -> tuple[int, int]:
    """Step 4: drop rows with sog < STATIONARY_SOG_KN (knots) or nav_status in STATIONARY_NAV_STATUS.

    Decision: a row with sog NULL is KEPT unless its nav_status is stationary (unknown speed is
    not evidence of being stationary; step 5 checks the speed from positions anyway).
    Also drops rows with NULL lat, lon or timestamp (a NaN position would poison the speed
    filter), so they are counted in this step of the funnel.
    """
    con.execute(
        f"DELETE FROM {TABLE} WHERE lat IS NULL OR lon IS NULL OR timestamp IS NULL "
        f"OR isnan(CAST(lat AS DOUBLE)) OR isnan(CAST(lon AS DOUBLE))"
    )
    con.execute(
        f"""
        DELETE FROM {TABLE}
        WHERE coalesce(sog < {config.STATIONARY_SOG_KN}, false)
           OR coalesce(nav_status IN ({_sql_list(config.STATIONARY_NAV_STATUS)}), false)
        """
    )
    return count(con)


def fetch_points(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Load only the needed columns of table `ais` (after step 4) into pandas, sorted.

    Do not use SELECT * for the pandas step: memory. Columns: mmsi, timestamp, lat, lon,
    sog (knots), cog (degrees), ship_type.
    """
    return con.execute(
        f"SELECT mmsi, timestamp, lat, lon, sog, cog, ship_type FROM {TABLE} ORDER BY mmsi, timestamp"
    ).df()


def to_metric(df: pd.DataFrame) -> pd.DataFrame:
    """Add x, y columns (meters, EPSG:25832) from lon/lat (degrees, EPSG:4326). Returns a copy."""
    transformer = Transformer.from_crs(config.EPSG_WGS84, config.EPSG_METRIC, always_xy=True)
    x, y = transformer.transform(df["lon"].to_numpy(), df["lat"].to_numpy())
    out = df.copy()
    out["x"] = np.asarray(x)
    out["y"] = np.asarray(y)
    return out


def drop_speed_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Step 5: remove points implying speed > MAX_SPEED_KN (knots) from the last KEPT point.

    Needs x, y (meters) and timestamp. Per MMSI, sorted by timestamp: speed_kn = distance_m /
    dt_s / KNOT_MS relative to the last kept point (anchor), not the previous raw point. The
    first point of each MMSI is accepted. After MAX_REJECT_STREAK consecutive rejections the next
    point is accepted and becomes the new anchor (guards against a bad first anchor); the old
    anchor (and any earlier kept points still too fast relative to the new one) is then removed,
    so no consecutive kept pair exceeds MAX_SPEED_KN. Rows with non-finite x/y or NULL timestamp
    are dropped first. The reset requires lookahead consistency (point i is not too fast relative
    to point i+1, or i is the last point of the MMSI), so isolated bursts of mutually inconsistent
    bad fixes stay rejected. Limitation: a burst of >= MAX_REJECT_STREAK+1 mutually consistent bad
    points still triggers a reset onto the bad points.
    Returns the kept rows, sorted by (mmsi, timestamp), index reset.
    """
    finite = np.isfinite(df["x"].to_numpy(dtype=float)) & np.isfinite(df["y"].to_numpy(dtype=float))
    df = df[finite & df["timestamp"].notna().to_numpy()]  # NaN position would poison the anchor
    df = df.sort_values(["mmsi", "timestamp"], kind="stable").reset_index(drop=True)
    n = len(df)
    if n == 0:
        return df
    mmsi = df["mmsi"].to_numpy()
    t = df["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9
    xs = df["x"].to_numpy(dtype=float).tolist()
    ys = df["y"].to_numpy(dtype=float).tolist()
    ts = t.tolist()
    starts = np.flatnonzero(np.r_[True, mmsi[1:] != mmsi[:-1]]).tolist() + [n]
    keep = np.zeros(n, dtype=bool)
    max_ms = config.MAX_SPEED_KN * config.KNOT_MS

    def too_fast(j: int, i: int) -> bool:
        # dist/dt > max_ms  <=>  dist^2 > (max_ms*dt)^2 (dt >= 0 after sorting)
        dx, dy = xs[i] - xs[j], ys[i] - ys[j]
        return dx * dx + dy * dy > (max_ms * (ts[i] - ts[j])) ** 2

    for s, e in zip(starts[:-1], starts[1:], strict=True):
        kept = [s]
        streak = 0
        for i in range(s + 1, e):
            if too_fast(kept[-1], i):
                if streak < config.MAX_REJECT_STREAK:
                    streak += 1
                    continue
                # lookahead: reset only if i agrees with its successor (or is the last point);
                # otherwise it is an isolated bad fix -> keep rejecting
                if i + 1 < e and too_fast(i, i + 1):
                    continue
                # reset: i becomes the new anchor; un-keep the old anchor and walk back while
                # the kept tail is still too fast relative to i (no kept pair > MAX_SPEED_KN)
                while kept and too_fast(kept[-1], i):
                    kept.pop()
            kept.append(i)
            streak = 0
        keep[kept] = True
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Steps 6-10: tracks, short-track filter, Douglas-Peucker, summary, outputs
# ---------------------------------------------------------------------------
POINT_COLS = (
    "traj_id", "mmsi", "timestamp", "lat", "lon", "x", "y", "sog", "cog", "ship_type", "is_kept_by_dp",
)  # fmt: skip
SUMMARY_COLS = (
    "traj_id", "mmsi", "ship_type", "n_points_raw", "n_points_dp", "start_time", "end_time",
    "duration_s", "length_km", "start_lat", "start_lon", "start_x", "start_y",
    "end_lat", "end_lon", "end_x", "end_y",
)  # fmt: skip
FUNNEL_STEPS = (
    "read", "dedup", "static_fill", "ship_type", "stationary", "speed",
    "tracks_split", "short_tracks", "dp",
)  # fmt: skip


def split_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Step 6: add traj_id = f"{mmsi}_{n}" (n from 0); a gap > TRACK_GAP_MIN minutes starts a new track.

    Sorted by (mmsi, timestamp); exactly TRACK_GAP_MIN minutes stays in the same track.
    """
    df = df.sort_values(["mmsi", "timestamp"], kind="stable").reset_index(drop=True)
    first_of_mmsi = df["mmsi"].ne(df["mmsi"].shift())
    gap = df["timestamp"].diff() > pd.Timedelta(minutes=config.TRACK_GAP_MIN)
    new_track = first_of_mmsi | gap
    n = new_track.groupby(df["mmsi"]).cumsum() - 1
    df["traj_id"] = df["mmsi"].astype(str) + "_" + n.astype(str)
    return df


def _step_dist_m(df: pd.DataFrame) -> pd.Series:
    """Euclidean distance (m) from the previous point of the same track; 0 for the first point."""
    same = df["traj_id"].eq(df["traj_id"].shift())
    dist = np.hypot(df["x"].diff(), df["y"].diff())
    return dist.where(same, 0.0)


def drop_short_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Step 7: drop tracks with < MIN_TRACK_POINTS points or path length < MIN_TRACK_LENGTH_M (m).

    Needs traj_id, x, y (meters); rows of a track must be contiguous (as from split_tracks).
    """
    if df.empty:
        return df
    n_points = df.groupby("traj_id")["x"].transform("size")
    length_m = _step_dist_m(df).groupby(df["traj_id"]).transform("sum")
    ok = (n_points >= config.MIN_TRACK_POINTS) & (length_m >= config.MIN_TRACK_LENGTH_M)
    return df[ok].reset_index(drop=True)


def simplify_tracks(df: pd.DataFrame) -> pd.DataFrame:
    """Step 8: Douglas-Peucker (DP_TOLERANCE_M meters) per track; adds bool column is_kept_by_dp.

    Shapely returns coordinates, so the raw and simplified coordinates are walked together;
    a raw point is kept when it equals the next simplified coordinate. The first and last
    point of every track are always kept. Rows of a track must be contiguous.
    """
    df = df.reset_index(drop=True)
    keep = np.zeros(len(df), dtype=bool)
    if df.empty:
        df["is_kept_by_dp"] = keep
        return df
    coords = df[["x", "y"]].to_numpy(dtype=float)
    ids = df["traj_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]]).tolist() + [len(df)]
    for s, e in zip(starts[:-1], starts[1:], strict=True):
        raw = coords[s:e]
        line = shapely.LineString(raw)
        simp = line.simplify(config.DP_TOLERANCE_M, preserve_topology=False)
        simp_xy = shapely.get_coordinates(simp)
        j = 0
        m = len(simp_xy)
        for i in range(e - s):
            if j < m and raw[i, 0] == simp_xy[j, 0] and raw[i, 1] == simp_xy[j, 1]:
                keep[s + i] = True
                j += 1
        keep[s] = True
        keep[e - 1] = True
    df["is_kept_by_dp"] = keep
    return df


def _empty_summary() -> pd.DataFrame:
    """Empty summary with explicit dtypes (so Parquet columns are not NULL-typed)."""
    dtypes = {
        "traj_id": "string", "mmsi": "int64", "ship_type": "string", "n_points_raw": "int64",
        "n_points_dp": "int64", "start_time": "datetime64[us]", "end_time": "datetime64[us]",
    }  # fmt: skip
    return pd.DataFrame({c: pd.Series(dtype=dtypes.get(c, "float64")) for c in SUMMARY_COLS})


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Step 9a: one row per traj_id (columns SUMMARY_COLS); length_km = raw path length / 1000."""
    if df.empty:
        return _empty_summary()
    df = df.assign(_step_m=_step_dist_m(df))
    g = df.groupby("traj_id", sort=False)
    # head(1)/tail(1) take the real first/last row (first()/last() would skip NULLs per column)
    first = g.head(1).set_index("traj_id")
    last = g.tail(1).set_index("traj_id")
    out = pd.DataFrame(
        {
            "mmsi": first["mmsi"],
            "ship_type": first["ship_type"],
            "n_points_raw": g.size(),
            "n_points_dp": g["is_kept_by_dp"].sum().astype("int64"),
            "start_time": first["timestamp"],
            "end_time": last["timestamp"],
            "duration_s": (last["timestamp"] - first["timestamp"]).dt.total_seconds(),
            "length_km": g["_step_m"].sum() / 1000.0,
            "start_lat": first["lat"],
            "start_lon": first["lon"],
            "start_x": first["x"],
            "start_y": first["y"],
            "end_lat": last["lat"],
            "end_lon": last["lon"],
            "end_x": last["x"],
            "end_y": last["y"],
        }
    )
    return out.reset_index()[list(SUMMARY_COLS)]


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = df[col].astype("datetime64[us]")  # microseconds, like ingest
    con = duckdb.connect()
    con.register("df_out", df)
    quoted = str(path).replace("'", "''")
    con.execute(f"COPY (SELECT * FROM df_out) TO '{quoted}' (FORMAT PARQUET)")
    con.close()


def write_outputs(
    points: pd.DataFrame,
    summary: pd.DataFrame,
    funnel: pd.DataFrame,
    points_path: Path | None = None,
    summary_path: Path | None = None,
    funnel_path: Path | None = None,
) -> None:
    """Step 9b/10: write points.parquet (POINT_COLS), summary.parquet and funnel CSV; creates dirs.

    Paths default to the config paths (read at call time).
    """
    points_path = points_path or config.TRAJ_POINTS
    summary_path = summary_path or config.TRAJ_SUMMARY
    funnel_path = funnel_path or config.CLEANING_FUNNEL
    for path in (points_path, summary_path, funnel_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    _write_parquet(points[list(POINT_COLS)], Path(points_path))
    _write_parquet(summary[list(SUMMARY_COLS)], Path(summary_path))
    funnel.to_csv(funnel_path, index=False)


def run(
    paths: Iterable[str | Path],
    points_path: Path | None = None,
    summary_path: Path | None = None,
    funnel_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run steps 1-10 on clean Parquet files; returns (funnel, summary).

    funnel columns: step, rows, ships, tracks. Output paths default to the config paths
    (read at call time).

    The `tracks` column is <NA> for steps before track splitting.
    """
    paths = [Path(p) for p in ([paths] if isinstance(paths, str | Path) else paths)]
    if not paths:
        raise FileNotFoundError("Temiz Parquet dosyasi yok; once `python -m src.ingest` calistirin.")
    con = duckdb.connect()
    try:
        counts = load_dedup(con, paths)
        steps: dict[str, tuple[int, int]] = {"read": counts["read"], "dedup": counts["dedup"]}
        steps["static_fill"] = fill_static(con)
        steps["ship_type"] = filter_ship_type(con)
        steps["stationary"] = drop_stationary(con)
        df = drop_speed_outliers(to_metric(fetch_points(con)))
    finally:
        con.close()
    steps["speed"] = (len(df), int(df["mmsi"].nunique()))
    df = split_tracks(df)
    tracks: dict[str, int | None] = dict.fromkeys(steps)
    steps["tracks_split"] = (len(df), int(df["mmsi"].nunique()))
    tracks["tracks_split"] = int(df["traj_id"].nunique())
    df = drop_short_tracks(df)
    steps["short_tracks"] = (len(df), int(df["mmsi"].nunique()))
    tracks["short_tracks"] = int(df["traj_id"].nunique())
    df = simplify_tracks(df)
    kept = df[df["is_kept_by_dp"]]
    steps["dp"] = (len(kept), int(kept["mmsi"].nunique()))
    tracks["dp"] = int(kept["traj_id"].nunique())
    summary = build_summary(df)
    funnel = pd.DataFrame(
        {
            "step": list(steps),
            "rows": [v[0] for v in steps.values()],
            "ships": [v[1] for v in steps.values()],
            "tracks": pd.array([tracks[k] for k in steps], dtype="Int64"),
        }
    )
    write_outputs(df, summary, funnel, points_path, summary_path, funnel_path)
    return funnel, summary


def partition_paths(clean_dir: Path) -> list[Path]:
    """Parquet files of date=YYYY-MM-DD partitions with START_DATE <= date <= END_DATE (sorted)."""
    out = []
    for path in sorted(Path(clean_dir).glob("date=*/part.parquet")):
        try:
            day = date.fromisoformat(path.parent.name.removeprefix("date="))
        except ValueError:
            continue
        if config.START_DATE <= day <= config.END_DATE:
            out.append(path)
    return out


def dp_reduction(summary: pd.DataFrame) -> tuple[float, float]:
    """Return (mean over tracks of 1 - n_dp/n_raw, total 1 - sum n_dp / sum n_raw) in percent."""
    if summary.empty:
        return 0.0, 0.0
    per_track = 1.0 - summary["n_points_dp"] / summary["n_points_raw"]
    total = 1.0 - summary["n_points_dp"].sum() / summary["n_points_raw"].sum()
    return float(per_track.mean() * 100), float(total * 100)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Temiz AIS noktalarindan yorungeleri cikar (Faz 2).")
    ap.add_argument("--clean-dir", type=Path, default=config.CLEAN_DIR)
    args = ap.parse_args(argv)
    paths = partition_paths(args.clean_dir)
    if not paths:
        print(
            f"Hata: {args.clean_dir} altinda {config.START_DATE}..{config.END_DATE} Parquet dosyasi yok.",
            file=sys.stderr,
        )
        return 1
    funnel, summary = run(paths, config.TRAJ_POINTS, config.TRAJ_SUMMARY, config.CLEANING_FUNNEL)
    print(funnel.to_string(index=False))
    mean_pct, total_pct = dp_reduction(summary)
    print(f"Yorunge sayisi: {len(summary)}")
    print(f"DP nokta azalmasi: ortalama (yorunge basina) %{mean_pct:.1f}, toplam %{total_pct:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
