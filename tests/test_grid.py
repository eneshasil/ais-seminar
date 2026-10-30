"""Tests for src/grid.py on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from src import config, grid

EXT = (0.0, 0.0, 10, 10)  # small extent: 10 x 10 cells


def _pts(rows):
    """rows: (traj_id, t, x, y, cog)"""
    df = pd.DataFrame(rows, columns=["traj_id", "t", "x", "y", "cog"])
    df["timestamp"] = pd.Timestamp("2026-10-13") + pd.to_timedelta(df.pop("t"), unit="s")
    return df


def test_extent_covers_corners():
    x0, y0, n_cols, n_rows = grid.grid_extent_m()
    tr = Transformer.from_crs(config.EPSG_WGS84, config.EPSG_METRIC, always_xy=True)
    for lat in (config.LAT_MIN, config.LAT_MAX):
        for lon in (config.LON_MIN, config.LON_MAX):
            x, y = tr.transform(lon, lat)
            assert x0 <= x <= x0 + n_cols * config.CELL_SIZE_M
            assert y0 <= y <= y0 + n_rows * config.CELL_SIZE_M
    assert x0 % config.CELL_SIZE_M == 0 and y0 % config.CELL_SIZE_M == 0
    assert 100 <= n_cols <= 115 and 175 <= n_rows <= 190


def test_cell_index_floor_and_outside():
    row, col = grid.cell_index([10.0, 1250.0, -1.0, 6000.0], [10.0, 600.0, 5.0, 5.0], EXT)
    assert list(col) == [0, 2, -1, -1]
    assert list(row) == [0, 1, -1, -1]


def test_count_single_track_once():
    p = _pts([("a", 0, 10, 10, 0), ("a", 1, 20, 20, 0), ("a", 2, 30, 30, 0)])
    c = grid.cell_counts(p, EXT)
    assert len(c) == 1 and c["count"].iloc[0] == 1


def test_count_two_tracks():
    p = _pts([("a", 0, 10, 10, 0), ("a", 1, 20, 20, 0), ("b", 0, 30, 30, 0)])
    assert grid.cell_counts(p, EXT)["count"].tolist() == [2]


def test_densify_fills_skipped_cell():
    p = _pts([("a", 0, 100, 250, 90), ("a", 1, 2200, 250, 90)])
    c = grid.cell_counts(p, EXT)
    assert sorted(c["col"].tolist()) == [0, 1, 2, 3, 4]
    d = grid.densify_tracks(p)
    assert np.all(np.diff(np.sort(d["x"].to_numpy())) <= config.GRID_DENSIFY_STEP_M + 1e-9)


def test_densify_no_bridge_between_tracks():
    p = _pts([("a", 0, 100, 250, 0), ("b", 0, 4100, 250, 0)])
    d = grid.densify_tracks(p)
    assert len(d) == 2
    assert len(grid.cell_counts(p, EXT)) == 2


def test_densify_empty():
    assert len(grid.densify_tracks(_pts([]))) == 0


def test_freq_range_and_max():
    p = _pts([("a", 0, 10, 10, 0), ("b", 0, 10, 10, 0), ("c", 0, 10, 10, 0), ("c", 1, 1500, 10, 0)])
    g = grid.build_grid(p, EXT)
    assert g["freq"].between(0, 1).all()
    assert g["freq"].max() == pytest.approx(1.0)


def test_empty_input_freq_zero():
    g = grid.build_grid(_pts([]), EXT)
    assert (g["freq"] == 0).all() and (g["count"] == 0).all()
    assert g["mean_dir_deg"].isna().all() and (g["dir_strength"] == 0).all()
    assert not g["is_water"].any()


def test_direction_wraparound():
    p = _pts([("a", 0, 10, 10, 350.0), ("b", 0, 20, 20, 10.0)])
    d = grid.cell_directions(p, EXT).iloc[0]
    assert min(d["mean_dir_deg"], 360 - d["mean_dir_deg"]) < 1e-6
    assert 0 <= d["mean_dir_deg"] < 360
    assert d["dir_strength"] == pytest.approx(np.cos(np.radians(10)))


def test_direction_opposite_cancels():
    p = _pts([("a", 0, 10, 10, 90.0), ("b", 0, 20, 20, 270.0)])
    assert grid.cell_directions(p, EXT)["dir_strength"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_direction_null_cog_ignored():
    p = _pts([("a", 0, 10, 10, 90.0), ("b", 0, 20, 20, np.nan)])
    d = grid.cell_directions(p, EXT).iloc[0]
    assert d["mean_dir_deg"] == pytest.approx(90.0) and d["dir_strength"] == pytest.approx(1.0)
    only_null = _pts([("a", 0, 10, 10, np.nan)])
    assert len(grid.cell_directions(only_null, EXT)) == 0


def test_is_water_threshold():
    p = _pts([("a", 0, 10, 10, 0), ("b", 0, 10, 10, 0), ("a", 1, 1010, 10, 0)])
    g = grid.build_grid(p, EXT).set_index(["row", "col"])
    assert config.MIN_WATER_COUNT == 2
    assert g.loc[(0, 0), "is_water"] and not g.loc[(0, 2), "is_water"]
    assert g.loc[(0, 2), "count"] == 1


def test_build_grid_shape_and_columns():
    g = grid.build_grid(_pts([("a", 0, 10, 10, 0)]), EXT)
    assert len(g) == 100
    assert not g.duplicated(["row", "col"]).any()
    assert list(g.columns) == list(grid.GRID_COLS)
    assert g["x_center"].iloc[0] == config.CELL_SIZE_M / 2


def test_run_end_to_end(tmp_path, write_clean_parquet):
    x0, y0, _, _ = grid.grid_extent_m()
    base_x, base_y = x0 + 5 * config.CELL_SIZE_M + 10, y0 + 5 * config.CELL_SIZE_M + 10
    rows = [(t, base_x + 50 * i, base_y, 90.0) for t in ("a", "b") for i in range(3)]
    df = pd.DataFrame(rows, columns=["traj_id", "x", "y", "cog"])
    df["timestamp"] = pd.Timestamp("2026-10-13") + pd.to_timedelta(np.tile(np.arange(3), 2), unit="s")
    src = write_clean_parquet(df, "points.parquet")
    out = tmp_path / "sub" / "grid.parquet"
    g = grid.run(src, out)
    assert out.exists()
    back = pd.read_parquet(out)
    assert len(back) == len(g) and back["is_water"].sum() == 1
    assert grid.main(["--points", str(src), "--out", str(out)]) == 0


def test_densify_unsorted_input_and_interleaved_tracks():
    p = _pts(
        [
            ("a", 1, 2200, 250, 90),
            ("b", 0, 100, 750, 90),
            ("a", 0, 100, 250, 90),
            ("b", 1, 100, 850, 90),
        ]
    )
    c = grid.cell_counts(p, EXT)
    a_cells = c[c["row"] == 0]
    assert sorted(a_cells["col"].tolist()) == [0, 1, 2, 3, 4]
    assert len(c[c["row"] == 1]) == 1  # b stays in one cell, no bridging to a


def test_cell_index_edges():
    x0, y0, n_cols, n_rows = EXT
    size = config.CELL_SIZE_M
    row, col = grid.cell_index(
        [n_cols * size, -1e-6, n_cols * size - 1e-6], [5.0, 5.0, n_rows * size - 1e-6], EXT
    )
    assert list(col) == [-1, -1, n_cols - 1]
    assert list(row) == [-1, -1, n_rows - 1]


def test_center_lonlat_inside_bbox():
    ext = grid.grid_extent_m()
    g = grid.build_grid(_pts([]), ext)
    mid = g[(g["row"] == ext[3] // 2) & (g["col"] == ext[2] // 2)].iloc[0]
    assert config.LAT_MIN < mid["lat_center"] < config.LAT_MAX
    assert config.LON_MIN < mid["lon_center"] < config.LON_MAX


def test_densify_nonfinite_dropped():
    p = _pts(
        [("a", 0, 100, 250, 0), ("a", 1, np.nan, 250, 0), ("a", 2, np.inf, 250, 0), ("a", 3, 700, 250, 0)]
    )
    d = grid.densify_tracks(p)
    assert np.isfinite(d[["x", "y"]].to_numpy()).all()
    assert len(d) >= 2
    assert len(grid.densify_tracks(_pts([("a", 0, np.nan, 1, 0)]))) == 0


def test_densify_long_gap_not_filled():
    p = _pts([("a", 0, 100, 250, 0), ("a", 1, 100 + config.GRID_MAX_GAP_M + 100, 250, 0)])
    assert len(grid.densify_tracks(p)) == 2


def test_densify_diagonal_spacing_and_multisegment():
    p = _pts([("a", 0, 0, 0, 0), ("a", 1, 1000, 1000, 0), ("a", 2, 1000, 2500, 0)])
    d = grid.densify_tracks(p)
    step = np.hypot(np.diff(d["x"].to_numpy()[:3]), 0)  # sanity: columns exist
    assert len(step) == 2
    # expected: segment 1 length 1414.2 -> 12 pieces (11 extra); segment 2 1500 -> 12 pieces (11 extra)
    assert len(d) == 3 + 11 + 11
    c = grid.cell_counts(p, EXT)
    assert {(0, 0), (1, 1), (2, 2)} <= set(zip(c["row"], c["col"], strict=True))
    assert (c["count"] == 1).all()


def test_cog_out_of_range_ignored():
    p = _pts([("a", 0, 10, 10, 90.0), ("b", 0, 20, 20, 400.0), ("c", 0, 30, 30, -5.0)])
    d = grid.cell_directions(p, EXT).iloc[0]
    assert d["mean_dir_deg"] == pytest.approx(90.0)


def test_run_direction_values(tmp_path, write_clean_parquet):
    x0, y0, _, _ = grid.grid_extent_m()
    bx, by = x0 + 5 * config.CELL_SIZE_M + 10, y0 + 5 * config.CELL_SIZE_M + 10
    df = pd.DataFrame(
        {
            "traj_id": ["a", "a", "b"],
            "x": [bx, bx + 20, bx],
            "y": [by, by, by],
            "cog": [90.0, 90.0, 90.0],
            "timestamp": pd.Timestamp("2026-10-13") + pd.to_timedelta([0, 1, 0], unit="s"),
        }
    )
    out = tmp_path / "grid.parquet"
    grid.run(write_clean_parquet(df, "p.parquet"), out)
    back = pd.read_parquet(out).set_index(["row", "col"])
    cell = back.loc[(5, 5)]
    assert cell["mean_dir_deg"] == pytest.approx(90.0)
    assert cell["dir_strength"] == pytest.approx(1.0)
    assert back["mean_dir_deg"].notna().sum() == 1
