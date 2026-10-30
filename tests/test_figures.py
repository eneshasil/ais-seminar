"""Phase 3 tests (synthetic data; one slow test on real data)."""

import math

import numpy as np
import pandas as pd
import pytest

from src import config, figures

MEAN_LAT = (config.LAT_MIN + config.LAT_MAX) / 2


def _assert_files(paths):
    assert {p.suffix for p in paths} == {".png", ".svg"}
    for p in paths:
        assert p.exists() and p.stat().st_size > 0


@pytest.fixture
def captured(monkeypatch):
    """Replace figures._save by a recorder so tests can inspect the built figure."""
    box = {}

    def fake_save(fig, name, out_dir):
        box["fig"], box["name"] = fig, name
        return []

    monkeypatch.setattr(figures, "_save", fake_save)
    return box


def _track(traj_id="t1", ship_type="Cargo", n=30, lon0=10.8, lat0=55.2):
    t = pd.date_range("2026-10-13", periods=n, freq="min")
    return pd.DataFrame(
        {
            "traj_id": traj_id,
            "timestamp": t,
            "lon": lon0 + np.linspace(0, 0.1, n),
            "lat": lat0 + 0.02 * np.sin(np.linspace(0, 3, n)),
            "ship_type": ship_type,
            "is_kept_by_dp": [i % 5 == 0 for i in range(n)],
        }
    )


def _summary():
    return pd.DataFrame(
        {
            "traj_id": ["a", "b", "c", "d"],
            "mmsi": [1, 1, 2, 3],
            "ship_type": ["Cargo", "Cargo", "Tanker", "Passenger"],
            "n_points_raw": [100, 100, 100, 100],
            "n_points_dp": [10, 50, 30, 40],
            "length_km": [30.0, 10.0, 25.0, 40.0],
        }
    )


def _log():
    return pd.DataFrame(
        {
            "status": ["ok", "ok", "failed"],
            "raw_rows": [1000, 2000, 9999],
            "kept_rows": [100, 200, 999],
        }
    )


def _funnel():
    return pd.DataFrame(
        {
            "step": ["read", "dedup", "static_fill", "dp"],
            "rows": [300, 200, 200, 20],
            "ships": [5, 5, 5, 5],
            "tracks": [np.nan, np.nan, np.nan, 7],
        }
    )


# ---------------------------------------------------------------- helpers
def test_save_writes_and_closes(tmp_path):
    import matplotlib.pyplot as plt

    fig, _ = plt.subplots()
    paths = figures._save(fig, "x", tmp_path / "sub")
    _assert_files(paths)
    assert not plt.fignum_exists(fig.number)


def test_map_axes_and_true_aspect():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    figures._map_axes(ax)
    assert ax.get_xlim() == (config.LON_MIN, config.LON_MAX)
    assert ax.get_ylim() == (config.LAT_MIN, config.LAT_MAX)
    assert ax.get_aspect() == pytest.approx(1 / math.cos(math.radians(MEAN_LAT)))
    assert ax.get_xlabel() == "Boylam (°)" and ax.get_ylabel() == "Enlem (°)"
    figures._set_true_aspect(ax, 0.0)
    assert ax.get_aspect() == pytest.approx(1.0)
    plt.close(fig)


# ---------------------------------------------------------------- figures
def test_fig_funnel(tmp_path):
    _assert_files(figures.fig_funnel(_log(), _funnel(), tmp_path))


def test_fig_funnel_content(captured):
    figures.fig_funnel(_log(), _funnel(), None)
    ax = captured["fig"].axes[0]
    widths = [p.get_width() for p in ax.patches]
    # only status == ok rows: raw 3000, kept 300; read/static_fill skipped; dedup 200; dp 20
    assert widths == [3000, 300, 200, 20]
    assert "2 gün" in ax.get_yticklabels()[0].get_text()
    assert "7 yörünge" in ax.get_yticklabels()[-1].get_text()


def test_fig_funnel_edge_cases(tmp_path, captured):
    funnel = _funnel()
    funnel.loc[funnel["step"] == "dp", "rows"] = 0  # 0-row step must not break the log axis
    figures.fig_funnel(_log(), funnel, None)
    assert [p.get_width() for p in captured["fig"].axes[0].patches] == [3000, 300, 200]
    # empty funnel: no "yörünge" suffix on the ingest label
    empty = pd.DataFrame(columns=["step", "rows", "ships", "tracks"])
    figures.fig_funnel(_log(), empty, None)
    labels = [t.get_text() for t in captured["fig"].axes[0].get_yticklabels()]
    assert all("yörünge" not in lab for lab in labels)
    with pytest.raises(ValueError):
        figures.fig_funnel(_log().assign(raw_rows=0, kept_rows=0), empty, tmp_path)


def test_fig_density(tmp_path):
    binned = pd.DataFrame({"lon_bin": [10.6, 10.7], "lat_bin": [55.0, 55.1], "n": [5, 100]})
    _assert_files(figures.fig_density(binned, tmp_path))


def test_fig_density_content(captured):
    binned = pd.DataFrame({"lon_bin": [10.6, 10.7], "lat_bin": [55.0, 55.1], "n": [5, 100]})
    figures.fig_density(binned, None)
    ax = captured["fig"].axes[0]
    arr = np.ma.masked_invalid(np.asarray(ax.collections[0].get_array()))
    b = config.DENSITY_BIN_DEG
    ix = round((10.6 - config.LON_MIN) / b)
    iy = round((55.0 - config.LAT_MIN) / b)
    nx = len(np.arange(config.LON_MIN, config.LON_MAX + b, b)) - 1
    arr = arr.reshape(-1, nx)
    assert arr[iy, ix] == 5
    assert arr.count() == 2
    assert ax.get_xlim() == (config.LON_MIN, config.LON_MAX)
    assert ax.get_ylim() == (config.LAT_MIN, config.LAT_MAX)
    assert ax.get_aspect() == pytest.approx(1 / math.cos(math.radians(MEAN_LAT)))
    assert captured["fig"].axes[1].get_ylabel() == "AIS konum sayısı (log)"


def test_fig_density_empty_and_custom_bin(tmp_path):
    empty = pd.DataFrame({"lon_bin": [], "lat_bin": [], "n": []})
    _assert_files(figures.fig_density(empty, tmp_path))
    one = pd.DataFrame({"lon_bin": [10.6], "lat_bin": [55.0], "n": [3]})
    _assert_files(figures.fig_density(one, tmp_path, bin_deg=0.01))


def test_fig_tracks(tmp_path):
    pts = pd.concat([_track("a", "Cargo"), _track("b", "Tanker", lat0=55.4)])
    _assert_files(figures.fig_tracks(pts, tmp_path))


def test_fig_tracks_content(captured):
    pts = pd.concat([_track("a", "Cargo"), _track("b", "Tanker", lat0=55.4)])
    figures.fig_tracks(pts, None)
    ax = captured["fig"].axes[0]
    assert len(ax.lines) == 2
    assert {ln.get_color() for ln in ax.lines} == {
        config.SHIP_TYPE_COLORS["Cargo"],
        config.SHIP_TYPE_COLORS["Tanker"],
    }
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Cargo", "Tanker"]
    assert ax.get_xlim() == (config.LON_MIN, config.LON_MAX)
    assert ax.get_aspect() == pytest.approx(1 / math.cos(math.radians(MEAN_LAT)))


def test_fig_tracks_empty(tmp_path, captured):
    empty = _track().iloc[0:0]
    figures.fig_tracks(empty, None)
    ax = captured["fig"].axes[0]
    assert ax.get_legend() is None and len(ax.lines) == 0


def test_fig_dp(tmp_path):
    _assert_files(figures.fig_dp(_track(), tmp_path))


def test_fig_dp_content(captured):
    figures.fig_dp(_track(), None)
    left, right = captured["fig"].axes
    assert left.get_title() == "Ham: 30 nokta"
    assert right.get_title() == f"DP sonrası ({config.DP_TOLERANCE_M:g} m): 6 nokta"
    assert left.get_xlim() == right.get_xlim()
    assert left.get_aspect() == pytest.approx(1 / math.cos(math.radians(55.2)), rel=1e-2)


def test_fig_dp_edge_cases(tmp_path):
    single = _track(n=1)
    _assert_files(figures.fig_dp(single, tmp_path))
    with pytest.raises(ValueError):
        figures.fig_dp(_track().iloc[0:0], tmp_path)
    nullable = _track().assign(is_kept_by_dp=[True, None] * 15)
    _assert_files(figures.fig_dp(nullable, tmp_path))


def _hourly():
    d1, d2 = pd.Timestamp("2026-10-13"), pd.Timestamp("2026-10-14")
    # hour 2 is absent on d2; hour 3 absent on both days
    return pd.DataFrame(
        {
            "date": [d1, d1, d1, d2, d2],
            "hour": [0, 1, 2, 0, 1],
            "n_ships": [4, 6, 2, 2, 8],
        }
    )


def test_fig_hourly(tmp_path):
    days = pd.date_range("2026-10-13", "2026-10-14")
    _assert_files(figures.fig_hourly(_hourly(), tmp_path, days))


def test_hourly_grid_fills_zero():
    days = pd.date_range("2026-10-13", "2026-10-14")
    pv = figures.hourly_grid(_hourly(), days)
    assert pv.shape == (2, 24)
    assert pv.loc["2026-10-14", 2] == 0 and pv[3].sum() == 0
    assert pv.loc["2026-10-13", 1] == 6


def test_fig_hourly_content(captured):
    days = pd.date_range("2026-10-13", "2026-10-15")  # 3rd day has no data at all
    figures.fig_hourly(_hourly(), None, days)
    ax = captured["fig"].axes[0]
    y = ax.lines[0].get_ydata()
    assert len(y) == 24
    assert y[0] == pytest.approx(2.0)  # (4 + 2 + 0) / 3
    assert y[2] == pytest.approx(2 / 3)  # absent hour counts as 0
    assert y[3] == 0
    assert ax.get_xlabel() == "Saat (UTC)" and ax.get_ylabel() == "Aktif gemi sayısı"
    band_min = ax.collections[0].get_paths()[0].vertices[:, 1].min()
    assert band_min == 0


def test_fig_hourly_empty(tmp_path):
    empty = pd.DataFrame({"date": [], "hour": [], "n_ships": []})
    _assert_files(figures.fig_hourly(empty, tmp_path, pd.date_range("2026-10-13", periods=2)))


# ---------------------------------------------------------------- table
def test_table_summary():
    stats = pd.DataFrame({"ship_type": ["Cargo", "Tanker", "Passenger"], "mean_sog_kn": [10.123, 8.0, 15.0]})
    tab = figures.table_summary(stats, _summary()).set_index("ship_type")
    assert tab.loc["Cargo", "n_ships"] == 1
    assert tab.loc["Cargo", "n_tracks"] == 2
    assert tab.loc["Cargo", "mean_track_length_km"] == 20.0
    assert tab.loc["Cargo", "mean_sog_kn"] == 10.12
    assert tab["n_tracks"].sum() == 4


def test_table_summary_edge_cases():
    stats = pd.DataFrame({"ship_type": ["Cargo"], "mean_sog_kn": [9.0]})
    tab = figures.table_summary(stats, _summary()).set_index("ship_type")
    assert tab.loc["Cargo", "mean_sog_kn"] == 9.0
    assert np.isnan(tab.loc["Tanker", "mean_sog_kn"])
    empty = figures.table_summary(stats, _summary().iloc[0:0])
    assert empty.empty and list(empty.columns) == [
        "ship_type",
        "n_ships",
        "n_tracks",
        "mean_sog_kn",
        "mean_track_length_km",
    ]


# ---------------------------------------------------------------- pick / sample
def test_pick_dp_track(monkeypatch):
    s = _summary()
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", None)
    # b is densest (5/km) but too short; among >=20 km: a=.33, c=1.2, d=1.0
    assert figures.pick_dp_track(s) == "c"
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", "d")
    assert figures.pick_dp_track(s) == "d"


def test_pick_dp_track_edge_cases(monkeypatch):
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", None)
    with pytest.raises(ValueError):
        figures.pick_dp_track(_summary().iloc[0:0])
    short = _summary().assign(length_km=[1.0, 2.0, 0.0, 4.0])  # none long enough, one zero length
    assert figures.pick_dp_track(short) == "b"  # 50/2 = 25 is the highest ratio
    zero = _summary().assign(length_km=[0.0, 0.0, 0.0, 0.0])
    assert figures.pick_dp_track(zero) in {"a", "b", "c", "d"}
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", "nope")
    with pytest.raises(ValueError):
        figures.pick_dp_track(_summary())


def test_sample_traj_ids_deterministic():
    s = pd.DataFrame({"traj_id": [f"t{i}" for i in range(100)]})
    a = figures.sample_traj_ids(s, 10)
    assert a == figures.sample_traj_ids(s, 10) and len(set(a)) == 10
    assert figures.sample_traj_ids(s.iloc[:3], 10) == ["t0", "t1", "t2"]


# ---------------------------------------------------------------- SQL / loaders
@pytest.fixture
def pts_parquet(tmp_path):
    df = pd.DataFrame(
        {
            "traj_id": ["a", "a", "b", "b", "c"],
            "mmsi": [1, 2, 1, 3, 1],
            "timestamp": pd.to_datetime(
                [
                    "2026-10-13 00:10",
                    "2026-10-13 00:50",
                    "2026-10-13 01:05",
                    "2026-10-14 00:20",
                    "2026-10-14 00:30",
                ]
            ),
            "lon": [10.601, 10.602, 10.601, 10.701, 10.702],
            "lat": [55.001, 55.002, 55.001, 55.101, 55.102],
            "sog": [10.0, None, 20.0, 5.0, 5.0],
            "ship_type": ["Cargo"] * 5,
            "is_kept_by_dp": [True, False, True, True, False],
        }
    )
    p = tmp_path / "pts.parquet"
    df.to_parquet(p)
    return p


def test_hourly_sql(pts_parquet):
    h = figures.hourly_sql(pts_parquet)
    got = {(str(r.date)[:10], r.hour): r.n_ships for r in h.itertuples()}
    assert got == {("2026-10-13", 0): 2, ("2026-10-13", 1): 1, ("2026-10-14", 0): 2}


def test_density_sql(pts_parquet):
    d = figures.density_sql(pts_parquet)
    assert d["n"].sum() == 5
    assert sorted(d["n"]) == [2, 3]
    coarse = figures.density_sql(pts_parquet, bin_deg=1.0)
    assert coarse["n"].tolist() == [5]


def test_sog_stats(pts_parquet):
    s = figures.sog_stats_sql(pts_parquet)
    assert s["mean_sog_kn"].iloc[0] == pytest.approx(10.0)  # NULL skipped


def test_load_points_for(pts_parquet):
    p = figures.load_points_for(pts_parquet, ["b", "a"])
    assert set(p["traj_id"]) == {"a", "b"}
    assert p["traj_id"].tolist() == ["a", "a", "b", "b"]
    for _, g in p.groupby("traj_id"):
        assert g["timestamp"].is_monotonic_increasing
    assert list(p.columns) == [
        "traj_id",
        "timestamp",
        "lat",
        "lon",
        "ship_type",
        "is_kept_by_dp",
    ]
    assert figures.load_points_for(pts_parquet, ["zzz"]).empty


def test_load_summary_and_csv_loaders(tmp_path):
    _summary().assign(extra=1).to_parquet(tmp_path / "s.parquet")
    s = figures.load_summary(tmp_path / "s.parquet")
    assert list(s.columns) == [
        "traj_id",
        "mmsi",
        "ship_type",
        "n_points_raw",
        "n_points_dp",
        "length_km",
    ]
    assert len(s) == 4
    _log().to_csv(tmp_path / "log.csv", index=False)
    _funnel().to_csv(tmp_path / "funnel.csv", index=False)
    assert len(figures.load_ingest_log(tmp_path / "log.csv")) == 3
    assert figures.load_funnel(tmp_path / "funnel.csv")["tracks"].iloc[-1] == 7


# ---------------------------------------------------------------- run_eda / main
@pytest.fixture
def synthetic_inputs(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    pts = pd.concat(
        [
            _track("a", "Cargo", n=40).assign(mmsi=1, sog=10.0),
            _track("b", "Tanker", n=40, lat0=55.4).assign(mmsi=2, sog=8.0),
        ]
    )
    pts.to_parquet(inp / "points.parquet")
    summ = pd.DataFrame(
        {
            "traj_id": ["a", "b"],
            "mmsi": [1, 2],
            "ship_type": ["Cargo", "Tanker"],
            "n_points_raw": [40, 40],
            "n_points_dp": [8, 8],
            "length_km": [30.0, 40.0],
        }
    )
    summ.to_parquet(inp / "summary.parquet")
    _log().to_csv(inp / "log.csv", index=False)
    _funnel().to_csv(inp / "funnel.csv", index=False)
    return inp


def test_run_eda_synthetic(tmp_path, synthetic_inputs, monkeypatch):
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", None)
    out = tmp_path / "out"
    paths = figures.run_eda(
        out,
        tmp_path / "tab.csv",
        points_path=synthetic_inputs / "points.parquet",
        summary_path=synthetic_inputs / "summary.parquet",
        ingest_log_path=synthetic_inputs / "log.csv",
        funnel_path=synthetic_inputs / "funnel.csv",
        days=[pd.Timestamp("2026-10-13")],
    )
    _assert_files([p for p in paths if p.suffix in (".png", ".svg")])
    names = sorted(p.stem for p in paths if p.suffix == ".png")
    assert names == [
        "fig01_funnel",
        "fig02_density",
        "fig03_tracks",
        "fig04_dp",
        "fig05_hourly",
    ]
    tab = pd.read_csv(tmp_path / "tab.csv")
    assert tab["n_tracks"].sum() == 2


def test_main_cli(tmp_path, monkeypatch, capsys):
    assert figures.main([]) == 1  # no --eda
    monkeypatch.setattr(config, "TRAJ_POINTS", tmp_path / "missing.parquet")
    assert figures.main(["--eda"]) == 1
    assert "yok" in capsys.readouterr().err


def test_main_eda_synthetic(tmp_path, synthetic_inputs, monkeypatch):
    monkeypatch.setattr(config, "TRAJ_POINTS", synthetic_inputs / "points.parquet")
    monkeypatch.setattr(config, "TRAJ_SUMMARY", synthetic_inputs / "summary.parquet")
    monkeypatch.setattr(config, "INGEST_LOG", synthetic_inputs / "log.csv")
    monkeypatch.setattr(config, "CLEANING_FUNNEL", synthetic_inputs / "funnel.csv")
    monkeypatch.setattr(config, "DP_EXAMPLE_TRAJ_ID", None)
    out, tab = tmp_path / "o", tmp_path / "t.csv"
    assert figures.main(["--eda", "--out-dir", str(out), "--table", str(tab)]) == 0
    assert (out / "fig01_funnel.png").exists() and tab.exists()


@pytest.mark.slow
def test_main_eda_real(tmp_path):
    if not config.TRAJ_POINTS.exists():
        pytest.skip("no real data")
    out, tab = tmp_path / "figs", tmp_path / "tab01.csv"
    assert figures.main(["--eda", "--out-dir", str(out), "--table", str(tab)]) == 0
    _assert_files([p for p in out.iterdir() if p.suffix in (".png", ".svg")])
    assert len(list(out.glob("*.png"))) == 5
    n_tracks = len(pd.read_parquet(config.TRAJ_SUMMARY, columns=["traj_id"]))
    assert pd.read_csv(tab)["n_tracks"].sum() == n_tracks
