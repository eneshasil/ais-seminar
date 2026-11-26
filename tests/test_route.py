"""Tests for src/route.py on synthetic grids (500 m cells, x0 = y0 = 0)."""

import math

import numpy as np
import pandas as pd
import pytest

from src import config, route
from src.trajectories import _write_parquet

CELL = config.CELL_SIZE_M


def _grid(n_rows=10, n_cols=10, water=None, freq=None, mean_dir=None, strength=None):
    shape = (n_rows, n_cols)
    return route.make_grid(
        np.zeros(shape) if freq is None else freq,
        np.full(shape, np.nan) if mean_dir is None else mean_dir,
        np.zeros(shape) if strength is None else strength,
        np.ones(shape, bool) if water is None else water,
    )


def test_astar_not_shorter_than_euclid():
    g = _grid(20, 20)
    for s, t in [
        ((0, 0), (19, 19)),
        ((0, 0), (0, 15)),
        ((3, 2), (4, 15)),
        ((5, 5), (6, 7)),
        ((2, 2), (17, 3)),
    ]:
        res = route.astar(g, s, t, 0.0, 0.0)
        euclid = CELL * math.hypot(t[0] - s[0], t[1] - s[1])
        assert res.length_m >= euclid - 1e-6
        assert res.cells[0] == s and res.cells[-1] == t
        # acik gridde tam optimum = octile mesafe
        dr, dc = abs(t[0] - s[0]), abs(t[1] - s[1])
        octile = CELL * (max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc))
        assert res.length_m == pytest.approx(octile)
    assert route.astar(g, (0, 0), (5, 5), 0, 0).length_m == pytest.approx(CELL * 5 * math.sqrt(2))


def _pairs_points(starts_ends):
    """pairs + straight-line points frames for route_metrics (x/y in m)."""
    rows, pts = [], []
    for i, ((sx, sy), (ex, ey)) in enumerate(starts_ends):
        rows.append(
            {
                "pair_id": i, "traj_id": f"t{i}", "start_x": sx, "start_y": sy,
                "end_x": ex, "end_y": ey, "length_km": 1.0,
            }
        )  # fmt: skip
        pts.append(
            pd.DataFrame(
                {
                    "traj_id": f"t{i}",
                    "timestamp": pd.Timestamp("2026-10-13") + pd.to_timedelta(np.arange(5), unit="min"),
                    "x": np.linspace(sx, ex, 5),
                    "y": np.linspace(sy, ey, 5),
                }
            )
        )
    return pd.DataFrame(rows), pd.concat(pts, ignore_index=True)


def test_alpha_zero_methods_identical():
    rng = np.random.default_rng(1)
    shape = (12, 12)
    g = _grid(*shape, freq=rng.random(shape), mean_dir=rng.random(shape) * 360, strength=rng.random(shape))
    pairs, pts = _pairs_points(
        [((250.0, 250.0), (11 * CELL + 250, 9 * CELL + 250)), ((250.0, 2250.0), (5750.0, 250.0))]
    )
    methods = {name: (0.0, 0.0) for name in config.METHODS}
    metrics, routes = route.route_metrics(g, pairs, pts, methods)
    assert metrics["found"].all() and len(metrics) == 2 * len(methods)
    for _, m in metrics.groupby("pair_id"):
        assert m["path_km"].nunique() == 1
    # pair 0: (0,0) -> (row 9, col 11), acik gridde octile uzunluk
    octile_km = CELL * (11 + (math.sqrt(2) - 1) * 9) / 1000
    g_open = _grid(*shape)
    assert route.astar(g_open, (0, 0), (9, 11), 0, 0).length_m / 1000 == pytest.approx(octile_km)
    assert metrics.loc[metrics["pair_id"] == 0, "path_km"].iloc[0] >= octile_km - 1e-9
    ref = _dijkstra_cost(g, (0, 0), (9, 11), 0.0, 0.0) / 1000
    assert metrics.loc[metrics["pair_id"] == 0, "path_km"].iloc[0] == pytest.approx(ref)
    for _, rt in routes.groupby("pair_id"):
        geoms = [grp[["x", "y"]].to_numpy() for _, grp in rt.groupby("method")]
        assert all(np.array_equal(geoms[0], x) for x in geoms)
    # esit olmayan alpha ile farkli sonuc cikabilmeli (test anlamsiz degil)
    uniform = _grid(*shape, freq=np.ones(shape))
    a = route.astar(uniform, (0, 0), (11, 9), *config.METHODS["astar"])
    b = route.astar(uniform, (0, 0), (11, 9), *config.METHODS["astar_freq"])
    assert a.cells == b.cells  # freq = 1 -> carpan 1


def test_edge_cost_factors_ge_one():
    rng = np.random.default_rng(0)
    for _ in range(500):
        d = rng.uniform(100, 1000)
        c = route.edge_cost_m(
            d, rng.random(), rng.random(), rng.uniform(0, 360), rng.uniform(0, 360),
            rng.uniform(0, 5), rng.uniform(0, 5),
        )  # fmt: skip
        assert c >= d - 1e-9


def _dijkstra_cost(g, start, goal, af, ad):
    """Referans: kaba Dijkstra (sadece test icin), edge_cost_m ile ayni maliyet."""
    import heapq

    dist = {start: 0.0}
    heap = [(0.0, start)]
    while heap:
        d, (r, c) = heapq.heappop(heap)
        if d > dist.get((r, c), math.inf):
            continue
        if (r, c) == goal:
            return d
        for dr, dc in route.NEIGHBOR_OFFSETS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < g.n_rows and 0 <= cc < g.n_cols and g.is_water[rr, cc]:
                w = route.edge_cost_m(
                    CELL * math.hypot(dr, dc), g.freq[rr, cc], g.dir_strength[rr, cc],
                    g.mean_dir_deg[rr, cc], route.move_bearing_deg(dr, dc), af, ad,
                )  # fmt: skip
                if d + w < dist.get((rr, cc), math.inf):
                    dist[(rr, cc)] = d + w
                    heapq.heappush(heap, (d + w, (rr, cc)))
    return math.inf


def test_astar_matches_dijkstra_weighted():
    shape = (14, 14)
    n_unreachable = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        mdir = rng.random(shape) * 360
        mdir[rng.random(shape) < 0.1] = np.nan
        water = rng.random(shape) < 0.8
        if seed % 2:
            water[:, 7] = False  # tam duvar: iki yaka birbirine ulasamaz
        g = _grid(
            *shape,
            water=water,
            freq=rng.random(shape),
            mean_dir=mdir,
            strength=rng.random(shape),
        )
        cells = list(zip(*np.nonzero(g.is_water), strict=True))
        pair_list = [
            tuple(tuple(int(v) for v in cells[k]) for k in rng.choice(len(cells), 2, replace=False))
            for _ in range(4)
        ]
        if seed % 2:
            left = next(c for c in cells if c[1] < 7)
            right = next(c for c in cells if c[1] > 7)
            pair_list.append((tuple(int(v) for v in left), tuple(int(v) for v in right)))
        for s, t in pair_list:
            for af, ad in ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (4.0, 3.0)):
                ref = _dijkstra_cost(g, s, t, af, ad)
                res = route.astar(g, s, t, af, ad)
                if math.isinf(ref):
                    n_unreachable += 1
                    assert res is None
                else:
                    assert res.cost == pytest.approx(ref)
    assert n_unreachable > 0  # 'yol yok' dali gercekten calisti


def test_astar_start_equals_goal():
    res = route.astar(_grid(3, 3), (1, 1), (1, 1), 2.0, 1.0)
    assert res.cells == [(1, 1)] and res.length_m == 0.0 and res.cost == 0.0


def test_wall_gap_and_full_wall_and_non_water_start():
    water = np.ones((9, 9), bool)
    water[:, 4] = False
    water[7, 4] = True  # gap
    g = _grid(9, 9, water=water)
    res = route.astar(g, (4, 0), (4, 8), 0, 0)
    assert (7, 4) in res.cells
    water[7, 4] = False
    g2 = _grid(9, 9, water=water)
    assert route.astar(g2, (4, 0), (4, 8), 0, 0) is None
    assert route.astar(g2, (4, 4), (4, 8), 0, 0) is None  # start kara
    assert route.astar(g2, (4, 0), (4, 4), 0, 0) is None  # hedef kara


def test_frequency_corridor():
    freq = np.zeros((9, 15))
    freq[0, :] = 1.0  # row 0 koridor
    g = _grid(9, 15, freq=freq)
    plain = route.astar(g, (4, 0), (4, 14), 0, 0)
    tw = route.astar(g, (4, 0), (4, 14), 2.0, 0.0)
    assert tw.length_m >= plain.length_m
    mf = lambda r: np.mean([freq[c] for c in r.cells])  # noqa: E731
    assert mf(tw) > mf(plain)
    assert any(c[0] == 0 for c in tw.cells)


def test_direction_penalty_and_nan():
    east = route.move_bearing_deg(0, 1)
    west = route.move_bearing_deg(0, -1)
    ce = route.edge_cost_m(500, 1.0, 1.0, 90.0, east, 0.0, 1.0)
    cw = route.edge_cost_m(500, 1.0, 1.0, 90.0, west, 0.0, 1.0)
    assert ce == pytest.approx(500) and cw == pytest.approx(1000)
    assert route.edge_cost_m(500, 1.0, 1.0, float("nan"), west, 0.0, 1.0) == pytest.approx(500)


def test_direction_lane_prefers_eastbound():
    mean_dir = np.full((5, 20), np.nan)
    mean_dir[0:3, :] = 90.0
    strength = np.zeros((5, 20))
    strength[0:3, :] = 1.0  # serit: satir 0-2; satir 3-4 serbest
    g = _grid(5, 20, mean_dir=mean_dir, strength=strength)
    east = route.astar(g, (1, 0), (1, 19), 0.0, 1.0)
    assert east.cost == pytest.approx(east.length_m)
    assert all(r <= 2 for r, _ in east.cells)
    west = route.astar(g, (1, 19), (1, 0), 0.0, 1.0)
    assert any(r >= 3 for r, _ in west.cells)  # batiya giden seritten cikar


def test_move_bearing_deg_compass():
    expect = {
        (1, 0): 0, (1, 1): 45, (0, 1): 90, (-1, 1): 135,
        (-1, 0): 180, (-1, -1): 225, (0, -1): 270, (1, -1): 315,
    }  # fmt: skip
    for (dr, dc), deg in expect.items():
        assert route.move_bearing_deg(dr, dc) == pytest.approx(deg)


def test_components_and_snap():
    water = np.zeros((6, 12), bool)
    water[1:3, 0:3] = True  # 6 hucre
    water[3:5, 8:12] = True  # 8 hucre, kose temasi yok
    g = _grid(6, 12, water=water)
    assert len(set(g.component[water])) == 2
    assert (g.component[~water] == -1).all()
    big = route.largest_component(g)
    assert big == g.component[3, 8]
    # (x,y) = sol altta 2. blob yakininda
    x, y = 9.5 * CELL, 3.5 * CELL
    assert route.snap_to_water(g, x, y) == (3, 9)
    near_small = route.snap_to_water(g, 2.5 * CELL, 1.5 * CELL)
    assert near_small == (1, 2)
    assert g.component[route.snap_to_water(g, 2.5 * CELL, 1.5 * CELL, component=big)] == big
    assert route.snap_to_water(g, 2.5 * CELL, 1.5 * CELL, component=big) == (3, 8)


def test_load_grid_roundtrip(tmp_path):
    rows, cols = np.divmod(np.arange(12), 4)
    df = pd.DataFrame(
        {
            "row": rows,
            "col": cols,
            "x_center": 1000 + (cols + 0.5) * CELL,
            "y_center": 2000 + (rows + 0.5) * CELL,
            "freq": np.linspace(0, 1, 12),
            "mean_dir_deg": np.where(rows == 0, np.nan, 45.0),
            "dir_strength": 0.5,
            "is_water": cols != 3,
        }
    )
    p = tmp_path / "g.parquet"
    _write_parquet(df, p)
    g = route.load_grid(p)
    assert (g.n_rows, g.n_cols, g.x0, g.y0) == (3, 4, 1000.0, 2000.0)
    assert g.freq[2, 3] == pytest.approx(1.0) and not g.is_water[1, 3]
    assert np.isnan(g.mean_dir_deg[0, 0]) and g.component[0, 0] == 0 and g.component[0, 3] == -1


def _summary(n, lat_off=0.0, chord=40000.0):
    return pd.DataFrame(
        {
            "traj_id": [f"t{i:03d}" for i in range(n)],
            "start_lat": config.LAT_MIN + 0.01,
            "start_lon": 11.0,
            "end_lat": config.LAT_MAX - 0.01 + lat_off,
            "end_lon": 11.0,
            "start_x": 0.0,
            "start_y": 0.0,
            "end_x": chord,
            "end_y": 0.0,
            "length_km": 45.0,
        }
    )


def test_select_pairs_filter_seed_and_short(capsys):
    s = _summary(10)
    bad_inner = _summary(2, lat_off=-0.3)
    bad_inner["traj_id"] = ["in0", "in1"]
    short = _summary(2, chord=1000.0)
    short["traj_id"] = ["sh0", "sh1"]
    allc = pd.concat([s, bad_inner, short], ignore_index=True)
    a = route.select_pairs(allc, 5, 7)
    b = route.select_pairs(allc, 5, 7)
    assert a["traj_id"].tolist() == b["traj_id"].tolist()
    assert a["traj_id"].is_monotonic_increasing and a["pair_id"].tolist() == list(range(5))
    assert set(a["traj_id"]) <= set(s["traj_id"])
    few = route.select_pairs(allc, 50, 7)
    assert len(few) == 10
    assert "UYARI" in capsys.readouterr().out


def test_resample_polyline():
    xy = np.array([[0.0, 0.0], [1000.0, 0.0], [1000.0, 700.0]])
    r = route.resample_polyline_m(xy, 250.0)
    assert (r[0] == xy[0]).all() and (r[-1] == xy[-1]).all()
    assert np.hypot(*np.diff(r, axis=0).T).max() <= 250.0 + 1e-9
    one = route.resample_polyline_m(np.array([[3.0, 4.0]]), 250.0)
    assert one.shape == (1, 2) and (one[0] == [3.0, 4.0]).all()


def test_frechet_km():
    a = np.column_stack([np.linspace(0, 10000, 50), np.zeros(50)])
    assert route.frechet_km(a, a) == pytest.approx(0.0)
    assert route.frechet_km(a, a + np.array([0.0, 1000.0])) == pytest.approx(1.0)


def test_summarize_metrics_counts_not_found():
    df = pd.DataFrame(
        {
            "method": ["a", "a", "b", "b"],
            "found": [True, False, True, True],
            "path_km": [10.0, np.nan, 5.0, 7.0],
            "frechet_km": [1.0, np.nan, 2.0, 4.0],
            "mean_freq": [0.5, np.nan, 0.2, 0.4],
            "n_expanded": [10, np.nan, 5, 7],
            "runtime_ms": [1.0, np.nan, 2.0, 3.0],
        }
    )
    s = route.summarize_metrics(df).set_index("method")
    assert s.loc["a", "n_found"] == 1 and s.loc["a", "n_not_found"] == 1 and s.loc["a", "n_pairs"] == 2
    assert s.loc["b", "frechet_km_mean"] == pytest.approx(3.0)
    assert s.loc["a", "path_km_mean"] == pytest.approx(10.0)


def _write_tiny(tmp_path, n_tracks=4):
    n_rows, n_cols = 8, 40
    rows, cols = np.divmod(np.arange(n_rows * n_cols), n_cols)
    df = pd.DataFrame(
        {
            "row": rows,
            "col": cols,
            "x_center": (cols + 0.5) * CELL,
            "y_center": (rows + 0.5) * CELL,
            "freq": np.where(rows == 1, 1.0, 0.1),
            "mean_dir_deg": 90.0,
            "dir_strength": 0.5,
            "is_water": True,
        }
    )
    _write_parquet(df, tmp_path / "grid.parquet")
    y = 4 * CELL
    summ = pd.DataFrame(
        {
            "traj_id": [f"t{i}" for i in range(n_tracks)],
            "start_lat": 54.96, "start_lon": 11.0, "end_lat": 55.74, "end_lon": 11.0,
            "start_x": 250.0, "start_y": y, "end_x": 19750.0, "end_y": y,
            "length_km": 20.0,
        }
    )  # fmt: skip
    _write_parquet(summ, tmp_path / "summary.parquet")
    xs = np.linspace(250.0, 19750.0, 30)
    pts = pd.concat(
        [
            pd.DataFrame(
                {
                    "traj_id": t,
                    "timestamp": pd.Timestamp("2026-10-13") + pd.to_timedelta(np.arange(30), unit="min"),
                    "x": xs,
                    "y": y,
                }
            )
            for t in summ["traj_id"]
        ]
    )
    _write_parquet(pts, tmp_path / "points.parquet")


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROUTE_PAIR_MIN_CHORD_M", 10000.0)
    _write_tiny(tmp_path)
    out = {k: tmp_path / f"{k}.out" for k in ("routes", "metrics", "summary", "sens")}
    metrics, routes = route.run(
        tmp_path / "grid.parquet", tmp_path / "summary.parquet", tmp_path / "points.parquet",
        out["routes"], out["metrics"], out["summary"], out["sens"], n_pairs=3,
    )  # fmt: skip
    assert len(metrics) == 3 * len(config.METHODS) and metrics["found"].all()
    assert metrics["frechet_km"].notna().all()
    assert len(pd.read_csv(out["metrics"])) == 9
    assert len(pd.read_csv(out["summary"])) == len(config.METHODS)
    assert len(pd.read_csv(out["sens"])) == len(config.SENSITIVITY_ALPHA_FREQ)
    r = pd.read_parquet(out["routes"])
    assert list(r.columns) == list(route.ROUTE_COLS)
    assert r.groupby(["pair_id", "method"]).ngroups == 9
    assert r.loc[r["is_example"], "pair_id"].nunique() == min(3, config.N_EXAMPLE_ROUTES)


@pytest.mark.slow
def test_real_data_three_pairs(tmp_path):
    grid = route.load_grid()
    summary = pd.read_parquet(config.TRAJ_SUMMARY)
    pairs = route.select_pairs(summary, 3)
    comp = route.largest_component(grid)
    s = route.snap_to_water(grid, pairs.loc[0, "start_x"], pairs.loc[0, "start_y"], comp)
    t = route.snap_to_water(grid, pairs.loc[0, "end_x"], pairs.loc[0, "end_y"], comp)
    res = route.astar(grid, s, t, 2.0, 1.0)
    assert res is not None
    print(f"A* runtime on real grid: {res.runtime_ms:.1f} ms, expanded {res.n_expanded}")
    metrics, _ = route.run(
        out_routes=tmp_path / "r.parquet",
        out_metrics=tmp_path / "m.csv",
        out_summary=tmp_path / "s.csv",
        out_sensitivity=tmp_path / "x.csv",
        n_pairs=3,
    )
    assert metrics["found"].all()
    assert np.isfinite(metrics["frechet_km"]).all()
    assert (metrics["frechet_km"] < 30).all()
    plain = metrics[metrics["method"] == "astar"]
    assert (plain["path_km"] >= plain["chord_km"] - 1e-9).all()


def test_edge_cost_clamps_inputs():
    # sinir disi girdiler maliyeti dist_m altina dusuremez
    assert route.edge_cost_m(500, 3.0, -1.0, 10.0, 80.0, 2.0, 1.0) >= 500
    assert route.edge_cost_m(500, -2.0, 5.0, 90.0, 270.0, 1.0, 1.0) == pytest.approx(500 * 2 * 2)


def test_astar_rejects_negative_alpha():
    with pytest.raises(ValueError):
        route.astar(_grid(3, 3), (0, 0), (2, 2), -1.0, 0.0)


def test_near_edge():
    lat = pd.Series([config.LAT_MIN + 0.01, 55.3, 55.3])
    lon = pd.Series([11.0, config.LON_MAX - 0.02, 11.0])
    assert route._near_edge(lat, lon).tolist() == [True, True, False]


def test_route_curve_prepends_and_appends_real_endpoints():
    g = _grid(3, 3)
    c = route._route_curve_m(g, [(0, 0), (0, 1)], (10.0, 20.0), (900.0, 30.0))
    assert c.shape == (4, 2)
    assert c[0].tolist() == [10.0, 20.0] and c[-1].tolist() == [900.0, 30.0]
    assert c[1].tolist() == [CELL / 2, CELL / 2] and c[2].tolist() == [1.5 * CELL, CELL / 2]


def test_example_pair_ids():
    rows = []
    for pid in range(6):
        for m in ("a", "b"):
            rows.append({"pair_id": pid, "method": m, "found": not (pid == 1 and m == "b")})
    ids = route._example_pair_ids(pd.DataFrame(rows), 2)
    assert ids == [0, 2, 3][: config.N_EXAMPLE_ROUTES] and 1 not in ids
    assert route._example_pair_ids(pd.DataFrame({"pair_id": [], "found": []}), 2) == []


def test_load_points_only_selected(tmp_path):
    pts = pd.DataFrame(
        {
            "traj_id": ["a", "a", "b", "c"],
            "timestamp": pd.Timestamp("2026-10-13"),
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": 0.0,
            "lat": 55.0,
        }
    )
    _write_parquet(pts, tmp_path / "p.parquet")
    out = route._load_points(tmp_path / "p.parquet", ["a", "c"])
    assert set(out["traj_id"]) == {"a", "c"} and len(out) == 3
    assert list(out.columns) == ["traj_id", "timestamp", "x", "y"]
    assert len(route._load_points(tmp_path / "p.parquet", [])) == 0


def test_run_sensitivity_rows_and_columns():
    g = _grid(8, 30, freq=np.where(np.arange(8)[:, None] == 0, 1.0, 0.0) * np.ones((8, 30)))
    pairs, pts = _pairs_points([((250.0, 2250.0), (14750.0, 2250.0))])
    out = route.run_sensitivity(g, pairs, pts)
    assert out["alpha_freq"].tolist() == list(config.SENSITIVITY_ALPHA_FREQ)
    assert list(out.columns) == [
        "alpha_freq", "n_found", "frechet_km_mean", "frechet_km_median", "path_km_mean", "path_km_median",
    ]  # fmt: skip
    assert (out["n_found"] == 1).all()
    assert out["path_km_mean"].is_monotonic_increasing  # koridora sapmak yolu uzatir
    assert route.run_sensitivity(g, pairs, pts, (1.0,)).shape[0] == 1


def test_snap_distances_in_metrics():
    g = _grid(4, 10)
    pairs, pts = _pairs_points([((250.0, 250.0), (4750.0, 250.0))])
    pairs.loc[0, "start_x"] = 250.0 - 100.0  # hucre merkezinden 100 m
    m, _ = route.route_metrics(g, pairs, pts, {"a": (0.0, 0.0)})
    assert m.loc[0, "snap_start_m"] == pytest.approx(100.0)
    assert m.loc[0, "snap_end_m"] == pytest.approx(0.0)


def test_empty_pairs_metrics_and_summary():
    g = _grid(3, 3)
    pairs, pts = _pairs_points([((250.0, 250.0), (750.0, 750.0))])
    m, r = route.route_metrics(g, pairs.iloc[:0], pts.iloc[:0])
    assert len(m) == 0 and list(m.columns) == list(route.METRIC_COLS) and len(r) == 0
    s = route.summarize_metrics(m)
    assert len(s) == 0 and "n_found" in s.columns


def test_run_no_pairs_raises_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROUTE_PAIR_MIN_CHORD_M", 1e9)  # kimse uygun degil
    _write_tiny(tmp_path)
    outs = [tmp_path / n for n in ("r.parquet", "m.csv", "s.csv", "x.csv")]
    with pytest.raises(ValueError, match="yorunge"):
        route.run(tmp_path / "grid.parquet", tmp_path / "summary.parquet", tmp_path / "points.parquet", *outs)
    assert not any(o.exists() for o in outs)
    args = ["--grid", str(tmp_path / "grid.parquet"), "--summary", str(tmp_path / "summary.parquet")]
    args += ["--points", str(tmp_path / "points.parquet")]
    for flag, o in zip(
        ("--out-routes", "--out-metrics", "--out-summary", "--out-sensitivity"), outs, strict=True
    ):
        args += [flag, str(o)]
    assert route.main(args) == 1
    assert not any(o.exists() for o in outs)


def test_main_with_tmp_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROUTE_PAIR_MIN_CHORD_M", 10000.0)
    _write_tiny(tmp_path)
    outs = {f: tmp_path / n for f, n in (("routes", "r.parquet"), ("metrics", "m.csv"), ("summary", "s.csv"))}
    args = ["--grid", str(tmp_path / "grid.parquet"), "--summary", str(tmp_path / "summary.parquet")]
    args += ["--points", str(tmp_path / "points.parquet"), "--skip-sensitivity"]
    for f, o in outs.items():
        args += [f"--out-{f}", str(o)]
    assert route.main(args) == 0
    assert all(o.exists() for o in outs.values())
    assert not (tmp_path / "sens.csv").exists()


# --- hold-out split / edge groups ---
_MID_LAT = (config.LAT_MIN + config.LAT_MAX) / 2
_MID_LON = (config.LON_MIN + config.LON_MAX) / 2
_EDGE_PT = {
    "N": (config.LAT_MAX, _MID_LON),
    "S": (config.LAT_MIN, _MID_LON),
    "W": (_MID_LAT, config.LON_MIN),
    "E": (_MID_LAT, config.LON_MAX),
}


def _hold_row(tid, s_edge, e_edge, chord_m=50000.0, start="2026-10-18 01:00", end="2026-10-18 02:00"):
    slat, slon = _EDGE_PT[s_edge]
    elat, elon = _EDGE_PT[e_edge]
    return {
        "traj_id": tid,
        "start_time": pd.Timestamp(start),
        "end_time": pd.Timestamp(end),
        "start_lat": slat,
        "start_lon": slon,
        "end_lat": elat,
        "end_lon": elon,
        "start_x": 0.0,
        "start_y": 0.0,
        "end_x": chord_m,
        "end_y": 0.0,
    }


def test_split_trajectories_disjoint_and_crossing():
    s = pd.DataFrame(
        [
            _hold_row("tr", "S", "N", start="2026-10-16 10:00", end="2026-10-16 12:00"),
            _hold_row("te", "S", "N", start="2026-10-18 10:00", end="2026-10-18 12:00"),
            _hold_row("cr", "S", "N", start="2026-10-17 23:00", end="2026-10-18 01:00"),
        ]
    )
    train, test, crossing = route.split_trajectories(s)
    assert set(train["traj_id"]) == {"tr"}
    assert set(test["traj_id"]) == {"te"}
    assert set(crossing["traj_id"]) == {"cr"}
    assert set(train["traj_id"]).isdisjoint(test["traj_id"])
    assert (train["end_time"] < pd.Timestamp("2026-10-18")).all()


def test_nearest_edge_labels():
    pts = [_EDGE_PT[k] for k in "NSEW"] + [(_MID_LAT, _MID_LON)]
    got = route.nearest_edge(pd.Series([p[0] for p in pts]), pd.Series([p[1] for p in pts]))
    assert list(got.iloc[:4]) == ["N", "S", "E", "W"]
    assert got.iloc[4] is None


def test_assign_edge_group_filters():
    rows = [
        _hold_row("a", "S", "N"),
        _hold_row("b", "N", "S"),
        _hold_row("w1", "N", "W"),
        _hold_row("w2", "W", "N"),
        _hold_row("w3", "S", "W"),
        _hold_row("w4", "W", "S"),
        _hold_row("e", "S", "E"),
        _hold_row("same", "N", "N"),
        _hold_row("short", "S", "N", chord_m=1000.0),
    ]
    out = route.assign_edge_group(pd.DataFrame(rows)).set_index("traj_id")
    assert set(out.index) == {"a", "b", "w1", "w2", "w3", "w4"}
    assert out.loc["a", "group"] == "S->N"
    assert out.loc["b", "group"] == "N->S"
    assert all(out.loc[k, "group"] == "WEST" for k in ["w1", "w2", "w3", "w4"])
    assert out.loc["a", "chord_m"] == pytest.approx(50000.0)


def test_sample_holdout_pairs():
    cand = pd.DataFrame(
        {
            "traj_id": ["t9", "t1", "t5", "t3", "t2"],
            "group": ["S->N", "S->N", "S->N", "WEST", "WEST"],
        }
    )
    a = route.sample_holdout_pairs(cand, n=2, seed=1)
    b = route.sample_holdout_pairs(cand, n=2, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.columns[0] == "pair_id"
    assert a["traj_id"].is_unique
    assert list(a["pair_id"]) == list(range(len(a)))
    assert a["group"].value_counts().to_dict() == {"S->N": 2, "WEST": 2}
    order = {g: i for i, g in enumerate(config.HOLDOUT_GROUPS)}
    keys = list(zip(a["group"].map(order), a["traj_id"], strict=True))
    assert keys == sorted(keys)
    one = route.sample_holdout_pairs(cand[cand["group"] != "WEST"], n=5, seed=1)
    assert len(one) == 3
    eq = route.sample_holdout_pairs(cand, n=3, seed=1)  # n == k for S->N
    assert (eq["group"] == "S->N").sum() == 3
    c = route.sample_holdout_pairs(cand.iloc[:0], n=2, seed=1)
    assert len(c) == 0


def test_nearest_edge_nan_corner_tie(monkeypatch):
    monkeypatch.setattr(config, "LAT_MIN", 50.0)  # exactly representable values: exact tie
    monkeypatch.setattr(config, "LAT_MAX", 60.0)
    monkeypatch.setattr(config, "LON_MIN", 8.0)
    monkeypatch.setattr(config, "LON_MAX", 18.0)
    nan = float("nan")
    lat = pd.Series([nan, 50.01, 50.015625, 55.0])
    lon = pd.Series([nan, 8.02, 8.015625, nan])
    got = route.nearest_edge(lat, lon)
    assert got.iloc[0] is None
    assert got.iloc[1] == "S"  # 0.01 from S beats 0.02 from W
    assert got.iloc[2] == "S"  # exact tie: N, S, E, W order -> S before W
    assert got.iloc[3] is None
    empty = route.nearest_edge(pd.Series([], dtype=float), pd.Series([], dtype=float))
    assert len(empty) == 0


def test_split_trajectories_boundaries():
    rows = [
        _hold_row("end_eq", "S", "N", start="2026-10-17 20:00", end=config.HOLDOUT_TRAIN_END),
        _hold_row("start_eq", "S", "N", start=config.HOLDOUT_TEST_START, end="2026-10-18 01:00"),
        _hold_row("just_after", "S", "N", start="2026-10-17 20:00", end="2026-10-17 23:59:59.5"),
        _hold_row("two_day", "S", "N", start="2026-10-18", end="2026-10-19"),
    ]
    s = pd.DataFrame(rows)
    train, test, crossing = route.split_trajectories(s)
    assert set(train["traj_id"]) == {"end_eq"}
    assert set(test["traj_id"]) == {"start_eq", "two_day"}
    assert set(crossing["traj_id"]) == {"just_after"}
    all_ids = list(train["traj_id"]) + list(test["traj_id"]) + list(crossing["traj_id"])
    assert len(all_ids) == len(s) and len(set(all_ids)) == len(s)
    e_train, e_test, e_cross = route.split_trajectories(s.iloc[:0])
    assert len(e_train) == len(e_test) == len(e_cross) == 0


def test_assign_edge_group_empty_and_chord_boundary():
    rows = [
        _hold_row("exact", "S", "N", chord_m=config.HOLDOUT_MIN_CHORD_M),
        _hold_row("nan_chord", "S", "N", chord_m=float("nan")),
    ]
    out = route.assign_edge_group(pd.DataFrame(rows))
    assert list(out["traj_id"]) == ["exact"]
    empty = route.assign_edge_group(pd.DataFrame(rows).iloc[:0])
    assert len(empty) == 0
    assert "group" in empty.columns


def test_sample_holdout_group_independent_of_other_groups():
    cand = pd.DataFrame({"traj_id": [f"a{i}" for i in range(10)], "group": "S->N"})
    other = pd.DataFrame({"traj_id": [f"w{i}" for i in range(7)], "group": "WEST"})
    a = route.sample_holdout_pairs(cand, n=3, seed=5)
    b = route.sample_holdout_pairs(pd.concat([cand, other]), n=3, seed=5)
    assert list(a["traj_id"]) == list(b[b["group"] == "S->N"]["traj_id"])


# --- hold-out summary / table / train grid ---
def _hmetrics(rows):
    """rows: (pair_id, group, {method: frechet}, snap_start, snap_end)."""
    out = []
    for pid, group, fr, ss, se in rows:
        for method, (af, ad) in config.METHODS.items():
            f = fr[method]
            out.append(
                {
                    "pair_id": pid, "traj_id": f"t{pid}", "method": method, "alpha_freq": af,
                    "alpha_dir": ad, "found": not np.isnan(f), "path_km": 10.0 + f,
                    "frechet_km": f, "snap_start_m": ss, "snap_end_m": se,
                    "group": group,
                }
            )  # fmt: skip
    df = pd.DataFrame(out)
    df["snap_flag"] = df[["snap_start_m", "snap_end_m"]].max(axis=1) > config.HOLDOUT_SNAP_FLAG_M
    return df


def test_summarize_holdout_counts_and_all_row():
    m = _hmetrics(
        [
            (0, "S->N", {"astar": 4.0, "astar_freq": 3.0, "astar_freq_dir": 4.0}, 0.0, 0.0),
            (1, "S->N", {"astar": 4.0, "astar_freq": 5.0, "astar_freq_dir": 2.0}, 0.0, 3000.0),
            (2, "S->N", {"astar": 6.0, "astar_freq": 5.0, "astar_freq_dir": 1.0}, 0.0, 0.0),
            (3, "WEST", {"astar": 2.0, "astar_freq": np.nan, "astar_freq_dir": 1.0}, 0.0, 0.0),
        ]
    )
    s = route.summarize_holdout(m)
    assert list(s.columns) == list(route.HOLDOUT_SUMMARY_COLS)
    assert len(s) == 12
    assert list(s["group"].unique()) == [*config.HOLDOUT_GROUPS, "ALL"]
    r = s.set_index(["group", "method"])
    base = r.loc[("S->N", "astar")]
    assert np.isnan(base["wins"]) and np.isnan(base["wilcoxon_p"])
    f = r.loc[("S->N", "astar_freq")]
    assert (f["wins"], f["ties"], f["losses"]) == (2, 0, 1)
    d = r.loc[("S->N", "astar_freq_dir")]
    assert (d["wins"], d["ties"], d["losses"]) == (2, 1, 0)
    assert f["frechet_km_mean"] == pytest.approx(13 / 3)
    assert f["frechet_km_median"] == pytest.approx(5.0)
    assert f["n_pairs"] == 3 and f["n_snap_flag"] == 1
    assert r.loc[("S->N", "astar"), "n_snap_flag"] == 1
    assert r.loc[("N->S", "astar"), "n_pairs"] == 0
    # WEST: astar_freq not found -> excluded from comparison
    w = r.loc[("WEST", "astar_freq")]
    assert w["n_found"] == 0 and w["wins"] + w["ties"] + w["losses"] == 0
    a = r.loc[("ALL", "astar_freq_dir")]
    assert a["n_pairs"] == 4 and (a["wins"], a["ties"], a["losses"]) == (3, 1, 0)
    assert r.loc[("ALL", "astar"), "n_snap_flag"] == 1


def test_summarize_holdout_wilcoxon():
    n = 8
    fr = [{"astar": 5.0 + i, "astar_freq": 4.0 + i * 0.9, "astar_freq_dir": 5.0 + i} for i in range(n)]
    m = _hmetrics([(i, "S->N", fr[i], 0.0, 0.0) for i in range(n)])
    r = route.summarize_holdout(m).set_index(["group", "method"])
    p = r.loc[("S->N", "astar_freq"), "wilcoxon_p"]
    assert 0.0 < p < 0.05
    assert np.isnan(r.loc[("S->N", "astar_freq_dir"), "wilcoxon_p"])  # all differences zero
    assert r.loc[("S->N", "astar_freq_dir"), "ties"] == n
    assert np.isnan(r.loc[("WEST", "astar_freq"), "wilcoxon_p"])  # empty group


def test_holdout_table_snap_flag_boundary():
    thr = config.HOLDOUT_SNAP_FLAG_M
    metrics = pd.DataFrame(
        {
            "pair_id": [0, 1, 2],
            "traj_id": ["a", "b", "c"],
            "method": "astar",
            "snap_start_m": [thr, thr + 1.0, 0.0],
            "snap_end_m": [0.0, 0.0, thr + 0.5],
        }
    )
    for c in route.METRIC_COLS:
        if c not in metrics.columns:
            metrics[c] = 0.0
    pairs = pd.DataFrame({"pair_id": [0, 1, 2], "group": ["S->N", "WEST", "N->S"]})
    t = route.holdout_table(metrics, pairs)
    assert list(t["snap_flag"]) == [False, True, True]
    assert list(t.columns[:2]) == ["pair_id", "group"] and t.columns[-1] == "snap_flag"
    assert list(t.columns[2:-1]) == [c for c in route.METRIC_COLS if c != "pair_id"]
    assert list(t["group"]) == ["S->N", "WEST", "N->S"]


def test_build_train_grid_ignores_non_train(tmp_path):
    from src import grid as grid_mod

    x0, y0, _, _ = grid_mod.grid_extent_m()

    def pts(tid, dx):
        return pd.DataFrame(
            {
                "traj_id": tid,
                "timestamp": pd.Timestamp("2026-10-13") + pd.to_timedelta(np.arange(20), unit="min"),
                "x": x0 + 5000.0 + dx + np.arange(20) * 100.0,
                "y": y0 + 5000.0,
                "cog": 90.0,
            }
        )

    allp = pd.concat([pts("train", 0.0), pts("other", 20000.0)], ignore_index=True)
    _write_parquet(allp, tmp_path / "p.parquet")
    out = tmp_path / "sub" / "g.parquet"
    g = route.build_train_grid(tmp_path / "p.parquet", ["train"], out)
    assert out.exists()
    ref = grid_mod.build_grid(pts("train", 0.0))
    pd.testing.assert_frame_equal(g.reset_index(drop=True), ref.reset_index(drop=True))
    both = grid_mod.build_grid(allp)
    assert both["freq"].sum() > g["freq"].sum()


def test_all_candidate_pairs_order():
    cand = pd.DataFrame(
        {"traj_id": ["b", "a", "c", "z"], "group": ["WEST", "N->S", "S->N", "S->N"], "pair_id": 9}
    )
    a = route._all_candidate_pairs(cand)
    assert list(a["traj_id"]) == ["c", "z", "a", "b"]
    assert list(a["pair_id"]) == [0, 1, 2, 3]


def test_run_holdout_value_error_returns_1(tmp_path, capsys):
    summ = pd.DataFrame([_hold_row("te", "S", "N")])  # no train tracks
    _write_parquet(summ, tmp_path / "s.parquet")
    args = ["--holdout", "--summary", str(tmp_path / "s.parquet"), "--points", str(tmp_path / "p.parquet")]
    args += ["--out-grid", str(tmp_path / "g.parquet")]
    assert route.main(args) == 1
    assert "HATA" in capsys.readouterr().out
    assert not (tmp_path / "g.parquet").exists()


def test_holdout_rejects_grid_flags(tmp_path):
    for flag in ("--grid", "--out-routes", "--out-summary"):
        with pytest.raises(SystemExit):
            route.main(["--holdout", flag, str(tmp_path / "x")])


def test_holdout_table_nan_snap_flagged():
    metrics = pd.DataFrame(
        {"pair_id": [0, 1], "traj_id": ["a", "b"], "method": "astar",
         "snap_start_m": [np.nan, 1.0], "snap_end_m": [np.nan, 5.0]}
    )  # fmt: skip
    for c in route.METRIC_COLS:
        if c not in metrics.columns:
            metrics[c] = 0.0
    pairs = pd.DataFrame({"pair_id": [0, 1], "group": ["S->N", "S->N"]})
    assert list(route.holdout_table(metrics, pairs)["snap_flag"]) == [True, False]


def test_edge_groups_config_consistent():
    assert set(config.HOLDOUT_EDGE_GROUPS.values()) == set(config.HOLDOUT_GROUPS)
    assert route._edge_group("S", "N") == "S->N" and route._edge_group("E", "N") is None


def test_run_holdout_sensitivity_shape():
    g = _grid(8, 40)
    pairs, points = _pairs_points([((250.0, 2000.0), (19750.0, 2000.0))])
    pairs["group"] = "S->N"
    s = route.run_holdout_sensitivity(g, pairs, points)
    assert list(s.columns) == list(route.HOLDOUT_SENS_COLS)
    n_alpha = len(config.SENSITIVITY_HOLDOUT_ALPHA_DIR)
    assert len(s) == n_alpha * (len(config.HOLDOUT_GROUPS) + 1)
    assert list(s["group"].unique()) == [*config.HOLDOUT_GROUPS, config.HOLDOUT_ALL_LABEL]
    assert (s[s["group"] == "S->N"]["n_found"] == 1).all()
    assert (s[s["group"] == "WEST"]["n_found"] == 0).all()


def test_run_holdout_end_to_end(tmp_path, monkeypatch):
    from src import grid as grid_mod

    monkeypatch.setattr(config, "HOLDOUT_MIN_CHORD_M", 10000.0)
    x0, y0, _, _ = grid_mod.grid_extent_m()

    def pts(tid, day):
        return pd.DataFrame(
            {
                "traj_id": tid,
                "timestamp": pd.Timestamp(day) + pd.to_timedelta(np.arange(30), unit="min"),
                "x": x0 + 5000.0 + np.arange(30) * 500.0,
                "y": y0 + 5000.0,
                "cog": 90.0,
            }
        )

    D1, D2 = "2026-10-14", "2026-10-18"
    rows = [
        _hold_row("tr", "S", "N", start="2026-10-14 01:00", end="2026-10-14 02:00"),
        _hold_row("tr2", "S", "N", start="2026-10-14 01:00", end="2026-10-14 02:00"),
        _hold_row("te1", "S", "N"),
        _hold_row("te2", "N", "S"),
    ]
    for r in rows:
        r.update(start_x=x0 + 5000.0, start_y=y0 + 5000.0, end_x=x0 + 19500.0, end_y=y0 + 5000.0)
        r["length_km"] = 15.0
    _write_parquet(pd.DataFrame(rows), tmp_path / "s.parquet")
    _write_parquet(
        pd.concat([pts(i, d) for i, d in [("tr", D1), ("tr2", D1), ("te1", D2), ("te2", D2)]]),
        tmp_path / "p.parquet",
    )
    outs = {k: tmp_path / f"{k}.csv" for k in ("m", "g", "a", "s")}
    by_group = route.run_holdout(
        tmp_path / "s.parquet", tmp_path / "p.parquet", tmp_path / "grid.parquet",
        outs["m"], outs["g"], outs["a"], outs["s"],
    )  # fmt: skip
    assert all(o.exists() for o in outs.values()) and (tmp_path / "grid.parquet").exists()
    assert list(by_group.columns) == list(route.HOLDOUT_SUMMARY_COLS)
    per_pair = pd.read_csv(outs["m"])
    assert set(per_pair["traj_id"]) == {"te1", "te2"} and "snap_flag" in per_pair.columns
    assert len(pd.read_csv(outs["a"])) == 2 * len(config.METHODS)
