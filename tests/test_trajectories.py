"""Phase 2 tests (synthetic data only; one slow test on real data)."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from src import config, trajectories
from tests.conftest import (
    CLEAN_EXPECTED,
    CLEAN_EXPECTED_TRACK_ROWS,
    CLEAN_EXPECTED_TRACKS,
    CLEAN_SPIKE_INDEX,
    CLEAN_SPIKE_MMSI,
    CLEAN_TUG_MMSI,
)


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


@pytest.fixture
def loaded(con, synthetic_clean_df, write_clean_parquet):
    path = write_clean_parquet(synthetic_clean_df)
    counts = trajectories.load_dedup(con, path)
    return con, counts


def test_count(loaded):
    con, _ = loaded
    assert trajectories.count(con) == CLEAN_EXPECTED["dedup"]


def test_load_dedup(loaded, con):
    _, counts = loaded
    assert counts["read"] == CLEAN_EXPECTED["read"]
    assert counts["dedup"] == CLEAN_EXPECTED["dedup"]
    dup = con.execute("SELECT count(*) FROM (SELECT 1 FROM ais GROUP BY mmsi, timestamp HAVING count(*) > 1)")
    assert dup.fetchone()[0] == 0
    # deterministic: the original (smaller lat) position wins over the collision copy
    lat_diff = con.execute(
        "SELECT max(lat) - min(lat) FROM ais WHERE mmsi = 219000001 AND timestamp = '2026-10-13 08:20:00'"
    ).fetchone()[0]
    assert lat_diff == 0


def test_load_dedup_accepts_several_paths(con, synthetic_clean_df, tmp_path):
    paths = []
    for k, part in enumerate((synthetic_clean_df.iloc[:100], synthetic_clean_df.iloc[100:])):
        p = tmp_path / f"p{k}.parquet"
        c = duckdb.connect()
        c.register("d", part)
        c.execute(f"COPY (SELECT * FROM d) TO '{p}' (FORMAT PARQUET)")
        paths.append(p)
    counts = trajectories.load_dedup(con, paths)
    assert counts["read"][0] == len(synthetic_clean_df)
    assert "date" not in [r[0] for r in con.execute("DESCRIBE ais").fetchall()]


def test_fill_static(loaded):
    con, _ = loaded
    assert trajectories.fill_static(con) == CLEAN_EXPECTED["static_fill"]
    rows = con.execute(
        "SELECT mmsi, count(*), count(DISTINCT ship_type), min(ship_type), min(name), min(length), "
        "count(length), count(name) FROM ais GROUP BY mmsi"
    ).fetchall()
    by_mmsi = {r[0]: r for r in rows}
    r1 = by_mmsi[219000001]
    assert r1[1] == r1[6] == r1[7] == 61  # every row of the MMSI filled
    assert (r1[2], r1[3], r1[4], r1[5]) == (1, "Cargo", "NORD CARGO", 140.0)
    assert by_mmsi[CLEAN_SPIKE_MMSI][5] == 180.0
    n_undefined = con.execute("SELECT count(*) FROM ais WHERE ship_type IN ('Undefined', '') OR name = ''")
    assert n_undefined.fetchone()[0] == 0


def test_fill_static_mode_and_tiebreak(con, write_clean_parquet, synthetic_clean_df):
    df = synthetic_clean_df[synthetic_clean_df["mmsi"] == 219000001].drop_duplicates(["mmsi", "timestamp"])
    df = df.iloc[:6].copy().reset_index(drop=True)
    df["ship_type"] = ["Cargo", "Tanker", "Tanker", "Undefined", None, "Unknown value"]
    df["name"] = ["B", "A", "", None, "B", "A"]  # tie B(2) vs A(2) -> smallest "A"
    trajectories.load_dedup(con, write_clean_parquet(df))
    trajectories.fill_static(con)
    assert con.execute("SELECT DISTINCT ship_type FROM ais").fetchall() == [("Tanker",)]
    assert con.execute("SELECT DISTINCT name FROM ais").fetchall() == [("A",)]


def test_filter_ship_type(loaded):
    con, _ = loaded
    trajectories.fill_static(con)
    assert trajectories.filter_ship_type(con) == CLEAN_EXPECTED["ship_type"]
    assert con.execute(f"SELECT count(*) FROM ais WHERE mmsi = {CLEAN_TUG_MMSI}").fetchone()[0] == 0
    types = {r[0] for r in con.execute("SELECT DISTINCT ship_type FROM ais").fetchall()}
    assert types <= set(config.SHIP_TYPES)


def test_drop_stationary(loaded):
    con, _ = loaded
    trajectories.fill_static(con)
    trajectories.filter_ship_type(con)
    assert trajectories.drop_stationary(con) == CLEAN_EXPECTED["stationary"]
    assert con.execute("SELECT count(*) FROM ais WHERE nav_status = 'Moored' OR sog < 0.5").fetchone()[0] == 0
    # sog NULL row (not stationary by status) is kept
    assert con.execute("SELECT count(*) FROM ais WHERE sog IS NULL").fetchone()[0] == 1
    assert con.execute("SELECT count(*) FROM ais WHERE lat IS NULL OR lon IS NULL").fetchone()[0] == 0


def _pipeline_df(loaded):
    con, _ = loaded
    trajectories.fill_static(con)
    trajectories.filter_ship_type(con)
    trajectories.drop_stationary(con)
    return trajectories.fetch_points(con)


def _max_consecutive_speed_kn(df: pd.DataFrame) -> float:
    worst = 0.0
    for _, g in df.sort_values(["mmsi", "timestamp"]).groupby("mmsi"):
        dist = np.hypot(g["x"].diff(), g["y"].diff()).to_numpy()[1:]
        dt = g["timestamp"].diff().dt.total_seconds().to_numpy()[1:]
        if len(dist):
            worst = max(worst, float(np.max(dist / dt / config.KNOT_MS)))
    return worst


def test_fetch_points(loaded):
    df = _pipeline_df(loaded)
    assert list(df.columns) == ["mmsi", "timestamp", "lat", "lon", "sog", "cog", "ship_type"]
    assert len(df) == CLEAN_EXPECTED["stationary"][0]
    assert df.equals(df.sort_values(["mmsi", "timestamp"]).reset_index(drop=True))


def test_to_metric(loaded):
    df = trajectories.to_metric(_pipeline_df(loaded))
    assert df["x"].between(600_000, 700_000).all()
    assert df["y"].between(6.09e6, 6.18e6).all()
    assert "x" not in _pipeline_df(loaded).columns  # input not modified


def test_drop_speed_outliers_removes_only_spike(loaded):
    df = trajectories.to_metric(_pipeline_df(loaded))
    out = trajectories.drop_speed_outliers(df)
    assert (len(out), out["mmsi"].nunique()) == CLEAN_EXPECTED["speed"]
    ship = df[df["mmsi"] == CLEAN_SPIKE_MMSI].sort_values("timestamp").reset_index(drop=True)
    spike_ts = ship.loc[CLEAN_SPIKE_INDEX, "timestamp"]
    kept = out[out["mmsi"] == CLEAN_SPIKE_MMSI]
    assert len(kept) == 59
    assert _max_consecutive_speed_kn(out) <= config.MAX_SPEED_KN
    assert spike_ts not in set(kept["timestamp"])
    assert ship.loc[CLEAN_SPIKE_INDEX + 1, "timestamp"] in set(kept["timestamp"])
    assert ship.loc[CLEAN_SPIKE_INDEX - 1, "timestamp"] in set(kept["timestamp"])


def _line(n_good: int, bad_first: bool) -> pd.DataFrame:
    """1-min steps, 370 m each along x; optionally the first point is 100 km off."""
    ts = pd.Timestamp("2026-10-13 08:00:00") + pd.to_timedelta(np.arange(n_good + 1), unit="min")
    x = 600_000.0 + 370.0 * np.arange(n_good + 1)
    if bad_first:
        x[0] += 100_000.0
    return pd.DataFrame({"mmsi": 1, "timestamp": ts, "x": x, "y": 6_100_000.0})


def test_anchor_reset_after_bad_first_point():
    out = trajectories.drop_speed_outliers(_line(9, bad_first=True))
    # the bad first anchor is removed on reset; good points are kept
    kept_idx = (out["timestamp"] - pd.Timestamp("2026-10-13 08:00:00")).dt.total_seconds() // 60
    assert kept_idx.astype(int).tolist() == list(range(config.MAX_REJECT_STREAK + 1, 10))
    assert _max_consecutive_speed_kn(out) <= config.MAX_SPEED_KN


def test_anchor_reset_good_anchor_then_outliers():
    df = _line(12, bad_first=False)
    df.loc[4:7, "x"] += 100_000.0  # 4 outliers (> MAX_REJECT_STREAK) after a good anchor
    out = trajectories.drop_speed_outliers(df)
    assert _max_consecutive_speed_kn(out) <= config.MAX_SPEED_KN
    # the 4 shifted points are followed by good points, so they are inconsistent with the next
    # point -> no reset, all 4 rejected, the 9 good points kept
    assert len(out) == 13 - 4
    short = _line(12, bad_first=False)
    short.loc[4:6, "x"] += 100_000.0  # only MAX_REJECT_STREAK outliers: all good points kept
    kept = trajectories.drop_speed_outliers(short)
    assert len(kept) == 13 - 3


def test_random_outlier_burst_keeps_good_run():
    df = _line(39, bad_first=False)  # 40 points
    for idx, shift in zip(range(30, 34), (100_000.0, -100_000.0, 200_000.0, -200_000.0), strict=True):
        df.loc[idx, "x"] += shift  # mutually inconsistent outliers (> 50 kn between them)
    out = trajectories.drop_speed_outliers(df)
    assert len(out) == 36
    assert set(out["timestamp"]) == set(df.drop(index=range(30, 34))["timestamp"])
    assert _max_consecutive_speed_kn(out) <= config.MAX_SPEED_KN


def test_consistent_burst_triggers_reset_with_invariant():
    df = _line(39, bad_first=False)
    df.loc[30:35, "x"] += 100_000.0  # 6 mutually consistent bad points (documented limitation)
    out = trajectories.drop_speed_outliers(df)
    assert _max_consecutive_speed_kn(out) <= config.MAX_SPEED_KN


def test_speed_boundary_knots():
    def two_points(speed_kn):
        d = speed_kn * config.KNOT_MS * 60
        ts = pd.Timestamp("2026-10-13 08:00:00") + pd.to_timedelta([0, 60], unit="s")
        return pd.DataFrame({"mmsi": 1, "timestamp": ts, "x": [0.0, d], "y": 0.0})

    assert len(trajectories.drop_speed_outliers(two_points(49.0))) == 2
    assert len(trajectories.drop_speed_outliers(two_points(51.0))) == 1


def test_speed_drops_nonfinite_positions():
    df = _line(5, bad_first=False)
    df.loc[0, "x"] = np.nan
    out = trajectories.drop_speed_outliers(df)
    assert len(out) == 5
    assert np.isfinite(out["x"]).all()


def test_speed_uses_last_kept_anchor_and_per_mmsi():
    good = _line(5, bad_first=False)
    other = good.copy()
    other["mmsi"] = 2
    other["y"] += 5_000_000.0  # far away, but a different ship: unaffected
    out = trajectories.drop_speed_outliers(pd.concat([other, good]))
    assert len(out) == 12
    assert out["mmsi"].tolist() == [1] * 6 + [2] * 6
    assert len(trajectories.drop_speed_outliers(good.iloc[:0])) == 0


def test_fill_static_invalid_numeric_is_null(con, write_clean_parquet, synthetic_clean_df):
    df = synthetic_clean_df[synthetic_clean_df["mmsi"] == 219000001].drop_duplicates(["mmsi", "timestamp"])
    df = df.iloc[:6].copy().reset_index(drop=True)
    df["ship_type"] = "Cargo"
    df["length"] = [0.0, 0.0, 0.0, 150.0, np.nan, -1.0]  # mode of valid values is 150, not 0
    df["width"] = 0.0  # only invalid -> stays NULL
    trajectories.load_dedup(con, write_clean_parquet(df))
    trajectories.fill_static(con)
    assert con.execute("SELECT DISTINCT length FROM ais").fetchall() == [(150.0,)]
    assert con.execute("SELECT count(width) FROM ais").fetchone()[0] == 0


def test_load_dedup_empty_paths_raises(con):
    with pytest.raises(ValueError):
        trajectories.load_dedup(con, [])


def test_empty_chain(con, synthetic_clean_df, write_clean_parquet):
    path = write_clean_parquet(synthetic_clean_df.iloc[:0])
    assert trajectories.load_dedup(con, path)["dedup"] == (0, 0)
    assert trajectories.fill_static(con) == (0, 0)
    assert trajectories.filter_ship_type(con) == (0, 0)
    assert trajectories.drop_stationary(con) == (0, 0)
    df = trajectories.to_metric(trajectories.fetch_points(con))
    assert len(trajectories.drop_speed_outliers(df)) == 0


def test_speed_drops_nat_timestamp():
    df = _line(5, bad_first=False)
    df.loc[2, "timestamp"] = pd.NaT
    out = trajectories.drop_speed_outliers(df)
    assert len(out) == 5
    assert out["timestamp"].notna().all()


def test_to_metric_known_distance():
    df = pd.DataFrame({"lat": [55.2, 55.3], "lon": [10.9, 10.9]})
    out = trajectories.to_metric(df)
    dx = abs(out.loc[1, "x"] - out.loc[0, "x"])
    dy = abs(out.loc[1, "y"] - out.loc[0, "y"])
    assert 11_000 < dy < 11_200  # 0.1 deg lat ~ 11.1 km northwards
    assert dx < 500  # lon equal -> almost no easting change (lon/lat swap guard)


def test_dedup_tie_is_deterministic(con, synthetic_clean_df, write_clean_parquet):
    base = synthetic_clean_df[synthetic_clean_df["mmsi"] == 219000001].iloc[:1]
    df = pd.concat([base, base], ignore_index=True)  # same mmsi, timestamp, lat, lon
    df["sog"] = [9.0, 7.0]
    counts = trajectories.load_dedup(con, write_clean_parquet(df))
    assert counts["read"][0] == 2
    assert counts["dedup"][0] == 1
    assert con.execute("SELECT sog FROM ais").fetchone()[0] == 7.0


# ---------------------------------------------------------------------------
# Steps 6-10
# ---------------------------------------------------------------------------
T0 = pd.Timestamp("2026-10-13 08:00:00")


def _pts(n=20, step_m=370.0, mmsi=1, gaps_s=None, t0=T0) -> pd.DataFrame:
    """n points along x with step_m spacing, 60 s apart (or custom gaps_s between points)."""
    dts = np.full(n, 60.0) if gaps_s is None else np.asarray(gaps_s, dtype=float)
    dts[0] = 0.0
    ts = t0 + pd.to_timedelta(np.cumsum(dts), unit="s")
    return pd.DataFrame(
        {
            "mmsi": mmsi,
            "timestamp": ts,
            "lat": 55.0,
            "lon": 11.0,
            "sog": 12.0,
            "cog": 90.0,
            "ship_type": "Cargo",
            "x": 600_000.0 + step_m * np.arange(n),
            "y": 6_100_000.0,
        }
    )


def test_split_tracks_gap_boundary():
    limit = config.TRACK_GAP_MIN * 60
    exact = trajectories.split_tracks(_pts(4, gaps_s=[0, 60, limit, 60]))
    assert exact["traj_id"].nunique() == 1
    over = trajectories.split_tracks(_pts(4, gaps_s=[0, 60, limit + 1, 60]))
    assert over["traj_id"].tolist() == ["1_0", "1_0", "1_1", "1_1"]


def test_split_tracks_per_mmsi_and_format():
    df = pd.concat([_pts(3, mmsi=219000002), _pts(3, mmsi=219000001)], ignore_index=True)
    out = trajectories.split_tracks(df)
    assert out["mmsi"].tolist() == [219000001] * 3 + [219000002] * 3
    assert out["traj_id"].unique().tolist() == ["219000001_0", "219000002_0"]


def test_split_tracks_empty():
    out = trajectories.split_tracks(_pts(3).iloc[:0])
    assert len(out) == 0 and "traj_id" in out.columns


def test_drop_short_tracks_rules():
    n_min = config.MIN_TRACK_POINTS
    few = _pts(n_min - 1, step_m=1000.0, mmsi=1)  # 9 points, 8 km -> dropped
    short = _pts(n_min, step_m=100.0, mmsi=2)  # 10 points, 0.9 km -> dropped
    ok = _pts(n_min, step_m=300.0, mmsi=3)  # 10 points, 2.7 km -> kept
    out = trajectories.drop_short_tracks(trajectories.split_tracks(pd.concat([few, short, ok])))
    assert out["mmsi"].unique().tolist() == [3]
    assert len(out) == n_min
    assert len(trajectories.drop_short_tracks(out.iloc[:0])) == 0


def _with_ids(df):
    df = df.copy()
    df["traj_id"] = "t_0"
    return df


def test_simplify_straight_noisy_line():
    rng = np.random.default_rng(0)
    df = _with_ids(_pts(200))
    df["y"] += rng.uniform(-10, 10, len(df))  # noise well below the tolerance
    out = trajectories.simplify_tracks(df)
    assert out["is_kept_by_dp"].sum() < 10
    assert out["is_kept_by_dp"].iloc[0] and out["is_kept_by_dp"].iloc[-1]


def test_simplify_keeps_corner():
    df = _with_ids(_pts(21))
    df.loc[11:, "y"] = 6_100_000.0 + 370.0 * np.arange(1, 11)
    df.loc[11:, "x"] = df.loc[10, "x"]  # turns 90 degrees at point 10
    out = trajectories.simplify_tracks(df)
    kept = np.flatnonzero(out["is_kept_by_dp"].to_numpy())
    assert kept.tolist() == [0, 10, 20]


def test_simplify_repeated_coordinates_and_two_tracks():
    a = _with_ids(_pts(6))
    a.loc[2:3, ["x", "y"]] = a.loc[1, ["x", "y"]].to_numpy()  # repeated identical coordinates
    b = _pts(5, mmsi=2)
    b["traj_id"] = "u_0"
    out = trajectories.simplify_tracks(pd.concat([a, b], ignore_index=True))
    flags = out["is_kept_by_dp"].to_numpy()
    assert flags[0] and flags[5] and flags[6] and flags[10]
    # greedy walk on repeated coordinates: first copy of the repeated point is the one kept
    assert flags[:6].tolist() == [True, False, False, False, False, True]
    assert flags[6:].tolist() == [True, False, False, False, True]
    assert flags.sum() == 4
    assert out["is_kept_by_dp"].dtype == bool
    assert len(trajectories.simplify_tracks(a.iloc[:0])) == 0


def test_build_summary_known_line():
    df = trajectories.simplify_tracks(_with_ids(_pts(11, step_m=500.0)))
    s = trajectories.build_summary(df)
    assert list(s.columns) == list(trajectories.SUMMARY_COLS)
    assert len(s) == 1
    row = s.iloc[0]
    assert row["n_points_raw"] == 11
    assert row["n_points_dp"] == 2
    assert row["length_km"] == pytest.approx(5.0)
    assert row["duration_s"] == 600.0
    assert row["start_x"] == 600_000.0 and row["end_x"] == 605_000.0
    assert row["ship_type"] == "Cargo"
    assert len(trajectories.build_summary(df.iloc[:0])) == 0


def test_write_outputs_creates_dirs(tmp_path):
    df = trajectories.simplify_tracks(_with_ids(_pts(11, step_m=500.0)))
    summary = trajectories.build_summary(df)
    funnel = pd.DataFrame({"step": ["read"], "rows": [1], "ships": [1]})
    pp, sp, fp = tmp_path / "a" / "p.parquet", tmp_path / "b" / "s.parquet", tmp_path / "c" / "f.csv"
    trajectories.write_outputs(df, summary, funnel, pp, sp, fp)
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pp}')").fetchall()]
    assert cols == list(trajectories.POINT_COLS)
    assert fp.read_text().splitlines()[0] == "step,rows,ships"


def test_dp_reduction():
    s = pd.DataFrame({"n_points_raw": [10, 100], "n_points_dp": [5, 10]})
    mean_pct, total_pct = trajectories.dp_reduction(s)
    assert mean_pct == pytest.approx(70.0)
    assert total_pct == pytest.approx((1 - 15 / 110) * 100)
    assert trajectories.dp_reduction(s.iloc[:0]) == (0.0, 0.0)


def _run_synthetic(synthetic_clean_df, write_clean_parquet, tmp_path):
    path = write_clean_parquet(synthetic_clean_df)
    out = tmp_path / "out"
    funnel, _ = trajectories.run(
        [path], out / "points.parquet", out / "summary.parquet", out / "tables" / "funnel.csv"
    )
    return funnel, out


def test_run_end_to_end(synthetic_clean_df, write_clean_parquet, tmp_path):
    funnel, out = _run_synthetic(synthetic_clean_df, write_clean_parquet, tmp_path)
    assert funnel["step"].tolist() == list(trajectories.FUNNEL_STEPS)
    assert (out / "tables" / "funnel.csv").read_text().splitlines()[0] == "step,rows,ships,tracks"
    rows = funnel["rows"].tolist()
    assert all(a >= b for a, b in zip(rows, rows[1:], strict=False))
    by_step = funnel.set_index("step")
    for step, expected in CLEAN_EXPECTED.items():
        assert (by_step.loc[step, "rows"], by_step.loc[step, "ships"]) == expected
    assert by_step.loc["tracks_split", "tracks"] == CLEAN_EXPECTED_TRACKS["tracks_split"]
    assert by_step.loc["short_tracks", "tracks"] == CLEAN_EXPECTED_TRACKS["short_tracks"]
    assert by_step.loc["short_tracks", "rows"] == CLEAN_EXPECTED_TRACK_ROWS
    assert by_step.loc["dp", "rows"] <= CLEAN_EXPECTED_TRACK_ROWS
    assert by_step.loc["dp", "rows"] >= 2 * CLEAN_EXPECTED_TRACKS["short_tracks"]

    con = duckdb.connect()
    pts = con.execute(f"SELECT * FROM read_parquet('{out / 'points.parquet'}')").df()
    summ = con.execute(f"SELECT * FROM read_parquet('{out / 'summary.parquet'}')").df()
    assert list(pts.columns) == list(trajectories.POINT_COLS)
    assert list(summ.columns) == list(trajectories.SUMMARY_COLS)
    assert len(pts) == CLEAN_EXPECTED_TRACK_ROWS
    assert len(summ) == CLEAN_EXPECTED_TRACKS["short_tracks"]
    assert (summ["n_points_raw"] >= config.MIN_TRACK_POINTS).all()  # no single-point tracks
    assert (summ["length_km"] * 1000 >= config.MIN_TRACK_LENGTH_M).all()
    assert (pts.groupby("traj_id")["is_kept_by_dp"].sum() >= 2).all()
    for _, g in pts.groupby("traj_id"):
        dist = np.hypot(g["x"].diff(), g["y"].diff()).to_numpy()[1:]
        dt = g["timestamp"].diff().dt.total_seconds().to_numpy()[1:]
        assert (dist / dt / config.KNOT_MS <= config.MAX_SPEED_KN).all()


def test_run_without_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        trajectories.run([], tmp_path / "p.parquet", tmp_path / "s.parquet", tmp_path / "f.csv")


def test_main_no_files(tmp_path, capsys):
    assert trajectories.main(["--clean-dir", str(tmp_path)]) == 1
    assert "Parquet" in capsys.readouterr().err


@pytest.mark.slow
def test_real_data_tracks(tmp_path):
    paths = sorted(config.CLEAN_DIR.glob("date=*/part.parquet"))
    if not paths:
        pytest.skip("no clean Parquet under config.CLEAN_DIR")
    out = tmp_path / "out"
    trajectories.run(paths, out / "p.parquet", out / "s.parquet", out / "f.csv")
    con = duckdb.connect()
    pts = con.execute(f"SELECT * FROM read_parquet('{out / 'p.parquet'}') ORDER BY traj_id, timestamp").df()
    summ = con.execute(f"SELECT * FROM read_parquet('{out / 's.parquet'}')").df()
    assert len(summ) >= 300
    assert (summ["n_points_raw"] >= config.MIN_TRACK_POINTS).all()
    dist = np.hypot(pts["x"].diff(), pts["y"].diff())
    dt = pts["timestamp"].diff().dt.total_seconds()
    same = pts["traj_id"].eq(pts["traj_id"].shift())
    speed_kn = (dist / dt / config.KNOT_MS)[same]
    assert speed_kn.max() <= config.MAX_SPEED_KN


def test_partition_paths_filters_date_range(tmp_path):
    inside = config.START_DATE.isoformat()
    for name in (inside, "2000-01-01", "date-garbage"):
        d = tmp_path / f"date={name}"
        d.mkdir()
        (d / "part.parquet").write_bytes(b"")
    got = trajectories.partition_paths(tmp_path)
    assert [p.parent.name for p in got] == [f"date={inside}"]


def test_run_all_tracks_dropped_has_typed_columns(synthetic_clean_df, write_clean_parquet, tmp_path):
    single = synthetic_clean_df[synthetic_clean_df["mmsi"] == 219000008]
    out = tmp_path / "out"
    funnel, summary = trajectories.run(
        [write_clean_parquet(single)], out / "p.parquet", out / "s.parquet", out / "f.csv"
    )
    assert funnel.set_index("step").loc["short_tracks", "rows"] == 0
    assert len(summary) == 0
    desc = duckdb.connect().execute(f"DESCRIBE SELECT * FROM read_parquet('{out / 's.parquet'}')").fetchall()
    types = {row[0]: row[1] for row in desc}
    assert types["n_points_raw"] == "BIGINT"
    assert types["length_km"] == "DOUBLE"
    assert types["start_time"] == "TIMESTAMP"
    assert types["traj_id"] == "VARCHAR"


def test_build_summary_first_last_not_null_skipping():
    df = trajectories.simplify_tracks(_with_ids(_pts(11, step_m=500.0)))
    df["ship_type"] = [None] + ["Cargo"] * 10
    assert pd.isna(trajectories.build_summary(df).loc[0, "ship_type"])


def test_main_success(synthetic_clean_df, tmp_path, monkeypatch, capsys):
    day = tmp_path / "clean" / f"date={config.START_DATE.isoformat()}"
    day.mkdir(parents=True)
    con = duckdb.connect()
    con.register("d", synthetic_clean_df)
    con.execute(f"COPY (SELECT * FROM d) TO '{day / 'part.parquet'}' (FORMAT PARQUET)")
    out = tmp_path / "out"
    monkeypatch.setattr(config, "TRAJ_POINTS", out / "points.parquet")
    monkeypatch.setattr(config, "TRAJ_SUMMARY", out / "summary.parquet")
    monkeypatch.setattr(config, "CLEANING_FUNNEL", out / "tables" / "funnel.csv")
    assert trajectories.main(["--clean-dir", str(tmp_path / "clean")]) == 0
    assert (out / "points.parquet").exists() and (out / "summary.parquet").exists()
    assert (out / "tables" / "funnel.csv").exists()
    text = capsys.readouterr().out
    assert "DP nokta azalmasi" in text and "short_tracks" in text
