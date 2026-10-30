"""Phase 4 (grid part): 500 m uniform grid in EPSG:25832 with per-cell traffic features.

Per cell: count (distinct trajectories), freq (log-normalised count), mean_dir_deg and
dir_strength (circular mean of COG). `run` writes data/grid/grid.parquet; `main` is the CLI
(`uv run python -m src.grid`).
Units: x/y and cell sizes in meters (EPSG:25832), cog / mean_dir_deg in degrees
(0 = north, clockwise). Row 0 = southernmost row, col 0 = westernmost column.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from src import config
from src.trajectories import _write_parquet

FULL_CIRCLE_DEG = 360.0
Extent = tuple[float, float, int, int]  # x0 (m), y0 (m), n_cols, n_rows

GRID_COLS = (
    "row",
    "col",
    "x_center",
    "y_center",
    "lon_center",
    "lat_center",
    "count",
    "freq",
    "mean_dir_deg",
    "dir_strength",
    "is_water",
)


def grid_extent_m() -> Extent:
    """Grid extent enclosing the bbox: (x0_m, y0_m, n_cols, n_rows), snapped to CELL_SIZE_M."""
    t = np.linspace(0.0, 1.0, config.GRID_BOUNDARY_SAMPLES)
    lats = config.LAT_MIN + t * (config.LAT_MAX - config.LAT_MIN)
    lons = config.LON_MIN + t * (config.LON_MAX - config.LON_MIN)
    edge_lat = np.concatenate([lats, lats, np.full_like(t, config.LAT_MIN), np.full_like(t, config.LAT_MAX)])
    edge_lon = np.concatenate([np.full_like(t, config.LON_MIN), np.full_like(t, config.LON_MAX), lons, lons])
    tr = Transformer.from_crs(config.EPSG_WGS84, config.EPSG_METRIC, always_xy=True)
    xs, ys = tr.transform(edge_lon, edge_lat)
    cell = config.CELL_SIZE_M
    x0 = float(np.floor(np.min(xs) / cell) * cell)
    y0 = float(np.floor(np.min(ys) / cell) * cell)
    x1 = float(np.ceil(np.max(xs) / cell) * cell)
    y1 = float(np.ceil(np.max(ys) / cell) * cell)
    return x0, y0, int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))


def cell_index(x, y, extent: Extent) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of points (x, y in m); -1 for both when outside the extent."""
    x0, y0, n_cols, n_rows = extent
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    col = np.floor((x - x0) / config.CELL_SIZE_M)
    row = np.floor((y - y0) / config.CELL_SIZE_M)
    ok = (col >= 0) & (col < n_cols) & (row >= 0) & (row < n_rows)  # NaN -> False
    col = np.where(ok, col, -1).astype(np.int64)
    row = np.where(ok, row, -1).astype(np.int64)
    return row, col


def densify_tracks(points: pd.DataFrame) -> pd.DataFrame:
    """Linear interpolation so spacing <= GRID_DENSIFY_STEP_M (m); returns traj_id, x, y.

    traj_id in the output is an integer code (factorized), enough for distinct counting.
    Points are sorted by timestamp within a track; nothing is interpolated across tracks.
    Segments longer than GRID_MAX_GAP_M (m) are not densified (only endpoints are kept).
    Rows with non-finite x/y are dropped first.
    """
    cols = {"traj_id": np.zeros(0, np.int32), "x": np.zeros(0), "y": np.zeros(0)}
    if len(points) == 0:
        return pd.DataFrame(cols)
    df = points[["traj_id", "timestamp", "x", "y"]]
    df = df[np.isfinite(df["x"].to_numpy(float)) & np.isfinite(df["y"].to_numpy(float))]
    if len(df) == 0:
        return pd.DataFrame(cols)
    df = df.sort_values(["traj_id", "timestamp"], kind="stable")
    tid = pd.factorize(df["traj_id"])[0].astype(np.int32)
    x = df["x"].to_numpy(float)
    y = df["y"].to_numpy(float)
    del df
    same = tid[1:] == tid[:-1]
    dx = np.diff(x)
    dy = np.diff(y)
    seg_len = np.hypot(dx, dy)
    raw = np.ceil(seg_len / config.GRID_DENSIFY_STEP_M) - 1
    raw = np.clip(np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0), 0, None)
    n_extra = np.where(same & (seg_len <= config.GRID_MAX_GAP_M), raw, 0).astype(np.int64)
    seg_idx = np.repeat(np.arange(len(dx)), n_extra)
    starts = np.cumsum(n_extra) - n_extra
    k = np.arange(n_extra.sum()) - np.repeat(starts, n_extra) + 1
    frac = k / (n_extra[seg_idx] + 1)
    return pd.DataFrame(
        {
            "traj_id": np.concatenate([tid, tid[seg_idx]]),
            "x": np.concatenate([x, x[seg_idx] + dx[seg_idx] * frac]),
            "y": np.concatenate([y, y[seg_idx] + dy[seg_idx] * frac]),
        }
    )


def cell_counts(points: pd.DataFrame, extent: Extent) -> pd.DataFrame:
    """Distinct trajectories per cell (densified points); columns row, col, count."""
    dense = densify_tracks(points)
    row, col = cell_index(dense["x"].to_numpy(), dense["y"].to_numpy(), extent)
    df = pd.DataFrame({"traj_id": dense["traj_id"].to_numpy(), "row": row, "col": col})
    df = df[df["row"] >= 0].drop_duplicates()
    out = df.groupby(["row", "col"]).size().rename("count").reset_index()
    return out.astype({"row": np.int64, "col": np.int64, "count": np.int64})


def cell_directions(points: pd.DataFrame, extent: Extent) -> pd.DataFrame:
    """Circular mean of COG (deg, 0 = north, clockwise) per cell from raw points with non-null cog.

    mean_dir_deg in [0, 360); dir_strength in [0, 1]. Limitation: two-way lanes cancel in the
    circular mean, so dir_strength is low there.
    """
    empty = pd.DataFrame(
        {
            "row": pd.Series(dtype=np.int64),
            "col": pd.Series(dtype=np.int64),
            "mean_dir_deg": [],
            "dir_strength": [],
        }
    )
    if len(points) == 0:
        return empty
    cog = points["cog"]
    pts = points[cog.notna() & (cog >= 0) & (cog < FULL_CIRCLE_DEG)]  # invalid cog ignored
    row, col = cell_index(pts["x"].to_numpy(), pts["y"].to_numpy(), extent)
    rad = np.radians(pts["cog"].to_numpy(float))
    df = pd.DataFrame({"row": row, "col": col, "s": np.sin(rad), "c": np.cos(rad)})
    df = df[df["row"] >= 0]
    if df.empty:
        return empty
    g = df.groupby(["row", "col"])[["s", "c"]].mean().reset_index()
    g["mean_dir_deg"] = np.degrees(np.arctan2(g["s"], g["c"])) % FULL_CIRCLE_DEG
    g["mean_dir_deg"] = np.where(g["mean_dir_deg"] >= FULL_CIRCLE_DEG, 0.0, g["mean_dir_deg"])
    g["dir_strength"] = np.clip(np.hypot(g["s"], g["c"]), 0.0, 1.0)
    return g[["row", "col", "mean_dir_deg", "dir_strength"]].astype({"row": np.int64, "col": np.int64})


def build_grid(points: pd.DataFrame, extent: Extent | None = None) -> pd.DataFrame:
    """All grid cells with features (GRID_COLS); points need traj_id, timestamp, x, y, cog.

    A water cell may still have mean_dir_deg NaN and dir_strength 0 when no raw point with a
    valid cog lies in it (counts come from densified tracks, directions from raw points).
    """
    extent = extent or grid_extent_m()
    x0, y0, n_cols, n_rows = extent
    rows, cols = np.divmod(np.arange(n_rows * n_cols), n_cols)
    grid = pd.DataFrame({"row": rows.astype(np.int64), "col": cols.astype(np.int64)})
    cell = config.CELL_SIZE_M
    grid["x_center"] = x0 + (grid["col"] + 0.5) * cell
    grid["y_center"] = y0 + (grid["row"] + 0.5) * cell
    tr = Transformer.from_crs(config.EPSG_METRIC, config.EPSG_WGS84, always_xy=True)
    lon, lat = tr.transform(grid["x_center"].to_numpy(), grid["y_center"].to_numpy())
    grid["lon_center"] = lon
    grid["lat_center"] = lat

    grid = grid.merge(cell_counts(points, extent), on=["row", "col"], how="left")
    grid["count"] = grid["count"].fillna(0).astype(np.int64)
    max_count = int(grid["count"].max()) if len(grid) else 0
    if max_count > 0:
        grid["freq"] = np.log1p(grid["count"]) / np.log1p(max_count)
    else:
        grid["freq"] = 0.0

    grid = grid.merge(cell_directions(points, extent), on=["row", "col"], how="left")
    grid["mean_dir_deg"] = grid["mean_dir_deg"].astype(float)
    grid["dir_strength"] = grid["dir_strength"].fillna(0.0).astype(float)
    grid["is_water"] = grid["count"] >= config.MIN_WATER_COUNT
    return grid[list(GRID_COLS)]


def run(points_path: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    """Read trajectory points, build the grid, write parquet (dirs created); returns the grid."""
    import duckdb

    points_path = points_path or config.TRAJ_POINTS
    out_path = out_path or config.GRID_PATH
    con = duckdb.connect()
    quoted = str(points_path).replace("'", "''")
    points = con.execute(f"SELECT traj_id, timestamp, x, y, cog FROM read_parquet('{quoted}')").df()
    con.close()
    grid = build_grid(points)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet(grid, out_path)
    print(
        f"Grid: {len(grid)} hucre, {int(grid['is_water'].sum())} su hucresi, "
        f"maks count = {int(grid['count'].max())} -> {out_path}"
    )
    return grid


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4: build the traffic grid")
    parser.add_argument("--points", type=Path, default=config.TRAJ_POINTS)
    parser.add_argument("--out", type=Path, default=config.GRID_PATH)
    args = parser.parse_args(argv)
    run(args.points, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
