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


# ================================================================ Phase 5: fig06-fig09
def _grid(nan_dir=False):
    rows = []
    for r in range(7):
        for c in range(7):
            lon, lat = 10.7 + 0.01 * c, 55.2 + 0.005 * r
            water = not (r == 6 and c == 6)
            rows.append(
                {
                    "row": r, "col": c, "x_center": 0.0, "y_center": 0.0,
                    "lon_center": lon, "lat_center": lat,
                    "count": 5, "freq": (r + c) / 12, "mean_dir_deg": np.nan if nan_dir else 45.0 * c,
                    "dir_strength": 0.5, "is_water": water,
                }
            )  # fmt: skip
    return pd.DataFrame(rows)


def _routes(methods=tuple(config.METHODS), pairs=(0, 1, 2)):
    rows = []
    for pid in pairs:
        for k, m in enumerate(methods):
            for i in range(5):
                rows.append(
                    {
                        "pair_id": pid, "traj_id": f"t{pid}", "method": m, "seq": i, "x": 0.0, "y": 0.0,
                        "lon": 10.7 + 0.02 * i, "is_example": True,
                        "lat": 55.1 + 0.1 * pid + 0.01 * k + 0.003 * i,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows)


def _real(pairs=(0, 1, 2)):
    # distinct latitude per pair so a wrong traj_id join is detectable
    return pd.concat([_track(f"t{p}", n=10, lon0=10.7, lat0=55.1 + 0.1 * p) for p in pairs])


def _metrics(n=4):
    rows = []
    for m in config.METHOD_LABELS:
        for i in range(n):
            rows.append(
                {"pair_id": i, "method": m, "found": i != 3, "frechet_km": 1.0 + i, "path_km": 90.0 + i}
            )
    return pd.DataFrame(rows)


def _sens():
    a = [0.0, 0.5, 1.0, 2.0, 4.0]
    return pd.DataFrame(
        {
            "alpha_freq": a, "n_found": 5, "frechet_km_mean": [3, 2.9, 2.8, 2.9, 3.0],
            "frechet_km_median": [2.8, 3.1, 3.1, 3.1, 3.1], "path_km_mean": [100, 101, 102, 103, 104],
            "path_km_median": [100, 101.5, 102, 103, 105],
        }
    )  # fmt: skip


def test_fig_freq_grid(tmp_path):
    _assert_files(figures.fig_freq_grid(_grid(), tmp_path))


def test_fig_freq_grid_quiver_count(captured):
    g = _grid()
    figures.fig_freq_grid(g, None)
    ax = captured["fig"].axes[0]
    q = [c for c in ax.get_children() if c.__class__.__name__ == "Quiver"][0]
    step = config.QUIVER_STEP
    expected = sum(
        1 for r in range(7) for c in range(7) if r % step == 0 and c % step == 0 and (r, c) != (6, 6)
    )
    assert len(q.U) == expected
    assert len(figures.quiver_cells(g)) == expected
    # arrows: (row 0, col 0)=0 deg, (0, 3)=135, (3, 0)=0, (3, 3)=135, (6, 0)=0, (6, 3)=135, (0, 6)=270, ...
    sel = figures.quiver_cells(g)
    theta = np.radians(sel["mean_dir_deg"].to_numpy())
    np.testing.assert_allclose(q.U, np.sin(theta) * sel["dir_strength"].to_numpy())
    np.testing.assert_allclose(q.V, np.cos(theta) * sel["dir_strength"].to_numpy())
    assert q.U[0] == pytest.approx(0.0, abs=1e-12) and q.V[0] > 0  # 0 deg = north
    assert (sel["mean_dir_deg"] == 135.0).any()
    i135 = int(np.argmax(sel["mean_dir_deg"].to_numpy() == 135.0))
    assert q.U[i135] > 0 and q.V[i135] < 0  # south-east
    i270 = int(np.argmax(sel["mean_dir_deg"].to_numpy() == 270.0))
    assert q.U[i270] < 0  # west
    assert ax.get_xlim() == (config.LON_MIN, config.LON_MAX)
    assert ax.get_aspect() == pytest.approx(1 / math.cos(math.radians(MEAN_LAT)))
    # water cells only in the mesh
    mesh = [c for c in ax.collections if c.__class__.__name__ == "PolyCollection"][0]
    assert len(mesh.get_array()) == 48


def test_fig_freq_grid_nan_dirs_and_step(tmp_path, captured, monkeypatch):
    figures.fig_freq_grid(_grid(nan_dir=True), None)
    ax = captured["fig"].axes[0]
    assert not [c for c in ax.get_children() if c.__class__.__name__ == "Quiver"]
    monkeypatch.setattr(config, "QUIVER_STEP", 1)
    assert len(figures.quiver_cells(_grid())) == 48


def test_fig_routes_example(tmp_path):
    _assert_files(figures.fig_routes_example(_routes(), _real(), tmp_path, _grid()))


def test_fig_routes_example_content(captured):
    figures.fig_routes_example(_routes(), _real(), None, _grid())
    fig = captured["fig"]
    panels = [a for a in fig.axes]
    assert len(panels) == 3
    assert all(len(a.lines) == 4 for a in panels)  # real + 3 methods
    expected_colors = [config.REAL_TRACK_COLOR, *[config.METHOD_COLORS[m] for m in config.METHODS]]
    for i, a in enumerate(panels):
        assert [ln.get_color() for ln in a.lines] == expected_colors
        real_lat = a.lines[0].get_ydata()
        assert real_lat.min() == pytest.approx(55.1 + 0.1 * i - 0.0, abs=0.03)  # own pair's track
        assert min(a.get_ylim()) < 55.1 + 0.1 * i < max(a.get_ylim()) + 0.03
    assert len(fig.legends) == 1 and len(fig.legends[0].get_texts()) == 4


def test_fig_routes_example_missing_method(captured):
    r = _routes()
    r = r[~((r["pair_id"] == 1) & (r["method"] == "astar_freq_dir"))]
    figures.fig_routes_example(r, _real(), None)
    counts = [len(a.lines) for a in captured["fig"].axes]
    assert counts == [4, 3, 4]


def test_fig_routes_example_no_real(captured):
    figures.fig_routes_example(_routes(pairs=(0,)), _real().iloc[0:0], None)
    assert len(captured["fig"].axes[0].lines) == 3


def test_fig_metrics(tmp_path):
    _assert_files(figures.fig_metrics(_metrics(), tmp_path))


def test_fig_metrics_content(captured):
    figures.fig_metrics(_metrics(), None)
    for ax in captured["fig"].axes:
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert len(labels) == 3 and all("n=3" in lab for lab in labels)  # not-found row dropped
    med_f = [ln.get_ydata()[0] for ln in captured["fig"].axes[0].lines[4::6]]  # matplotlib: 6 artists per box
    med_p = [ln.get_ydata()[0] for ln in captured["fig"].axes[1].lines[4::6]]
    assert med_f == [2.0] * 3 and med_p == [91.0] * 3  # found rows i=0,1,2 only
    labels = [t.get_text() for t in captured["fig"].axes[0].get_xticklabels()]
    assert [lab.split("\n")[0] for lab in labels] == [config.METHOD_LABELS[m] for m in config.METHODS]


def test_fig_metrics_empty(captured):
    figures.fig_metrics(_metrics().iloc[0:0], None)
    assert all("n=0" in t.get_text() for t in captured["fig"].axes[0].get_xticklabels())


def test_fig_metrics_empty_files(tmp_path):
    _assert_files(figures.fig_metrics(_metrics().iloc[0:0], tmp_path))


def test_fig_sensitivity(tmp_path):
    _assert_files(figures.fig_sensitivity(_sens(), tmp_path))


def test_fig_sensitivity_content(captured):
    figures.fig_sensitivity(_sens().sample(frac=1, random_state=1), None)
    ax = captured["fig"].axes[0]
    assert all(len(ln.get_xdata()) == 5 for ln in ax.lines)
    assert list(ax.lines[0].get_ydata()) == [3, 2.9, 2.8, 2.9, 3.0]  # y follows alpha order
    assert list(ax.lines[0].get_xdata()) == [100, 101, 102, 103, 104]  # alpha order
    assert ax.lines[1].get_alpha() == config.SENS_MEDIAN_ALPHA
    assert sorted(t.get_text() for t in ax.texts) == sorted(f"α={a:g}" for a in [0, 0.5, 1, 2, 4])
    assert len(ax.get_legend().get_texts()) == 2


def test_phase5_loaders(tmp_path):
    g = _grid()
    g.to_parquet(tmp_path / "g.parquet")
    assert len(figures.load_grid_df(tmp_path / "g.parquet")) == 49
    r = pd.concat([_routes(), _routes(pairs=(5,)).assign(is_example=False)])
    r.to_parquet(tmp_path / "r.parquet")
    lr = figures.load_routes(tmp_path / "r.parquet")
    assert set(lr["pair_id"]) == {0, 1, 2}
    _metrics().to_csv(tmp_path / "m.csv", index=False)
    _sens().to_csv(tmp_path / "s.csv", index=False)
    assert len(figures.load_route_metrics(tmp_path / "m.csv")) == 12
    assert len(figures.load_sensitivity(tmp_path / "s.csv")) == 5


@pytest.fixture
def final_inputs(tmp_path):
    inp = tmp_path / "fin"
    inp.mkdir()
    _grid().to_parquet(inp / "grid.parquet")
    _routes().to_parquet(inp / "routes.parquet")
    _real().assign(mmsi=1, sog=5.0).to_parquet(inp / "points.parquet")
    _metrics().to_csv(inp / "metrics.csv", index=False)
    _sens().to_csv(inp / "sens.csv", index=False)
    return inp


def _patch_final(monkeypatch, inp):
    monkeypatch.setattr(config, "GRID_PATH", inp / "grid.parquet")
    monkeypatch.setattr(config, "ROUTES_PATH", inp / "routes.parquet")
    monkeypatch.setattr(config, "TRAJ_POINTS", inp / "points.parquet")
    monkeypatch.setattr(config, "ROUTE_METRICS", inp / "metrics.csv")
    monkeypatch.setattr(config, "SENSITIVITY_TABLE", inp / "sens.csv")


def test_run_final_synthetic(tmp_path, final_inputs):
    paths = figures.run_final(
        tmp_path / "o",
        grid_path=final_inputs / "grid.parquet",
        routes_path=final_inputs / "routes.parquet",
        metrics_path=final_inputs / "metrics.csv",
        sens_path=final_inputs / "sens.csv",
        points_path=final_inputs / "points.parquet",
    )
    _assert_files(paths)
    assert sorted(p.stem for p in paths if p.suffix == ".png") == [
        "fig06_freq_grid", "fig07_routes_example", "fig08_metrics", "fig09_sensitivity",
    ]  # fmt: skip


def test_main_final_synthetic(tmp_path, final_inputs, monkeypatch):
    _patch_final(monkeypatch, final_inputs)
    out = tmp_path / "o"
    assert figures.main(["--final", "--out-dir", str(out)]) == 0
    assert len(list(out.glob("*.png"))) == 4 and len(list(out.glob("*.svg"))) == 4


def test_main_final_no_example_routes(tmp_path, final_inputs, monkeypatch, capsys):
    """Routes exist but none is an example -> fig07 ValueError -> main returns 1 with 'Hata'."""
    _routes().assign(is_example=False).to_parquet(final_inputs / "routes.parquet")
    _patch_final(monkeypatch, final_inputs)
    assert figures.main(["--final", "--out-dir", str(tmp_path / "o")]) == 1
    assert "Hata" in capsys.readouterr().err


def test_main_final_missing_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "TRAJ_POINTS", tmp_path / "p.parquet")
    (tmp_path / "p.parquet").write_bytes(b"")
    monkeypatch.setattr(config, "GRID_PATH", tmp_path / "missing.parquet")
    assert figures.main(["--final", "--out-dir", str(tmp_path / "o")]) == 1
    assert "Faz 4" in capsys.readouterr().err
    assert figures.main(["--all", "--out-dir", str(tmp_path / "o")]) == 1


@pytest.mark.slow
def test_main_all_real(tmp_path):
    needed = [
        config.TRAJ_POINTS, config.TRAJ_SUMMARY, config.GRID_PATH, config.ROUTES_PATH,
        config.ROUTE_METRICS, config.SENSITIVITY_TABLE, config.INGEST_LOG, config.CLEANING_FUNNEL,
    ]  # fmt: skip
    if not all(p.exists() for p in needed):
        pytest.skip("no real data")
    out, tab = tmp_path / "figs", tmp_path / "tab01.csv"
    assert figures.main(["--all", "--out-dir", str(out), "--table", str(tab)]) == 0
    _assert_files([p for p in out.iterdir() if p.suffix in (".png", ".svg")])
    assert len(list(out.glob("*.png"))) == 9 and len(list(out.glob("*.svg"))) == 9


def test_cell_polygons():
    one = pd.DataFrame({"lon_center": [10.8], "lat_center": [55.0]})
    (poly,) = figures._cell_polygons(one)
    h = poly[:, 1].max() - poly[:, 1].min()
    w = poly[:, 0].max() - poly[:, 0].min()
    assert h == pytest.approx(config.CELL_SIZE_M / config.M_PER_DEG_LAT)
    assert w * math.cos(math.radians(55.0)) == pytest.approx(h)  # square in metres
    assert poly.shape == (4, 2)
    assert figures._cell_polygons(one.iloc[0:0]) == []


def test_method_dicts_consistent():
    assert list(config.METHOD_LABELS) == list(config.METHODS)
    assert list(config.METHOD_COLORS) == list(config.METHODS)


def test_fig_routes_example_empty_raises(tmp_path):
    with pytest.raises(ValueError):
        figures.fig_routes_example(_routes().iloc[0:0], _real(), tmp_path)


def test_fig_routes_example_warns_missing_real(capsys, captured):
    figures.fig_routes_example(_routes(pairs=(0,)), _real().iloc[0:0], None)
    assert "Uyari" in capsys.readouterr().err


def test_fig_freq_grid_no_water(tmp_path):
    _assert_files(figures.fig_freq_grid(_grid().assign(is_water=False), tmp_path))


def test_fig_sensitivity_empty(tmp_path):
    _assert_files(figures.fig_sensitivity(_sens().iloc[0:0], tmp_path))


def _by_group():
    rows = []
    for gi, g in enumerate([*config.HOLDOUT_GROUPS, config.HOLDOUT_ALL_LABEL]):
        for mi, m in enumerate(config.METHODS):
            rows.append(
                {"group": g, "method": m, "n_pairs": 10 + gi, "n_found": 10 + gi,
                 "frechet_km_mean": 3.0, "frechet_km_median": 1.0 + gi + 0.1 * mi}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_fig_holdout_groups(tmp_path):
    paths = figures.fig_holdout_groups(_by_group(), tmp_path)
    _assert_files(paths)
    assert {p.stem for p in paths} == {config.HOLDOUT_FIG_NAME}


def test_fig_holdout_groups_content(captured):
    figures.fig_holdout_groups(_by_group(), None)
    ax = captured["fig"].axes[0]
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert ticks == ["S->N\nn=10", "N->S\nn=11", "WEST\nn=12", "ALL\nn=13"]
    assert ax.get_ylabel() == "Median Fréchet (km)"
    assert "1.00" in [t.get_text() for t in ax.texts] and len(ax.texts) == 12
    assert len(ax.get_legend().get_texts()) == 3


def test_load_holdout_by_group(tmp_path):
    _by_group().to_csv(tmp_path / "g.csv", index=False)
    assert len(figures.load_holdout_by_group(tmp_path / "g.csv")) == 12


def test_run_final_include_holdout_flag(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(figures, "load_grid_df", lambda p=None: None)
    monkeypatch.setattr(figures, "load_routes", lambda p=None: pd.DataFrame({"traj_id": []}))
    monkeypatch.setattr(figures, "load_points_for", lambda *a: None)
    for n in ("fig_freq_grid", "fig_routes_example", "fig_metrics", "fig_sensitivity"):
        monkeypatch.setattr(figures, n, lambda *a, **k: [])
    monkeypatch.setattr(figures, "load_route_metrics", lambda p=None: None)
    monkeypatch.setattr(figures, "load_sensitivity", lambda p=None: None)
    monkeypatch.setattr(figures, "load_holdout_by_group", lambda p=None: None)
    monkeypatch.setattr(figures, "fig_holdout_groups", lambda *a, **k: called.append(1) or [])
    figures.run_final(tmp_path)
    assert called == []
    figures.run_final(tmp_path, include_holdout=True)
    assert called == [1]


def test_main_holdout_fig_only(tmp_path, monkeypatch, capsys):
    out = tmp_path / "o"
    monkeypatch.setattr(config, "ROUTE_METRICS_HOLDOUT_BY_GROUP", tmp_path / "missing.csv")
    assert figures.main(["--holdout-fig", "--out-dir", str(out)]) == 1
    assert "Faz 6" in capsys.readouterr().err
    _by_group().to_csv(tmp_path / "g.csv", index=False)
    monkeypatch.setattr(config, "ROUTE_METRICS_HOLDOUT_BY_GROUP", tmp_path / "g.csv")
    assert figures.main(["--holdout-fig", "--out-dir", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        f"{config.HOLDOUT_FIG_NAME}.png",
        f"{config.HOLDOUT_FIG_NAME}.svg",
    ]
