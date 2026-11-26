"""Phase 4 (route part): plain A* vs traffic-aware A* on the 500 m grid.

Edge cost = dist_m * (1 + alpha_freq * (1 - freq)) * (1 + alpha_dir * dir_penalty), with the
destination cell's features; both factors are >= 1, so the Euclidean heuristic stays admissible.
`run` writes route metrics, a summary, a sensitivity table and route geometries; `main` is the CLI
(`uv run python -m src.route`).
Units: x/y, distances and cell sizes in meters (EPSG:25832) unless a name says _km; bearings and
mean_dir_deg in degrees (0 = north, clockwise). Row grows with y (north), col grows with x (east).
"""

import argparse
import heapq
import math
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import similaritymeasures
from pyproj import Transformer

from src import config
from src.trajectories import _write_parquet

FULL_CIRCLE_DEG = 360.0
M_PER_KM = 1000.0
Cell = tuple[int, int]

METRIC_COLS = (
    "pair_id",
    "traj_id",
    "method",
    "alpha_freq",
    "alpha_dir",
    "found",
    "path_km",
    "frechet_km",
    "mean_freq",
    "n_expanded",
    "runtime_ms",
    "n_cells",
    "real_km",
    "chord_km",
    "snap_other_component",
    "snap_start_m",
    "snap_end_m",
)
ROUTE_COLS = ("pair_id", "traj_id", "method", "seq", "x", "y", "lon", "lat", "is_example")
SUMMARY_VALUE_COLS = ("path_km", "frechet_km", "mean_freq", "n_expanded", "runtime_ms")

# 8 komsu: (d_row, d_col)
NEIGHBOR_OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass
class GridArrays:
    """Grid features as 2-D arrays of shape (n_rows, n_cols); extent in meters.

    Treat as immutable after construction: the flat-list cache is never invalidated.
    """

    freq: np.ndarray
    mean_dir_deg: np.ndarray
    dir_strength: np.ndarray
    is_water: np.ndarray
    x0: float
    y0: float
    n_cols: int
    n_rows: int
    component: np.ndarray  # int label per water cell (8-neighbour), -1 for non-water
    _flat: tuple | None = field(default=None, init=False, repr=False, compare=False)

    def flat_lists(self) -> tuple[list, list, list, list]:
        """Cached flat python lists (water, freq, mean_dir_deg, dir_strength) for fast A*."""
        if self._flat is None:
            self._flat = (
                self.is_water.ravel().tolist(),
                self.freq.ravel().tolist(),
                self.mean_dir_deg.ravel().tolist(),
                self.dir_strength.ravel().tolist(),
            )
        return self._flat

    @property
    def extent(self) -> tuple[float, float, int, int]:
        return self.x0, self.y0, self.n_cols, self.n_rows


@dataclass
class RouteResult:
    """A* result: cells (row, col), total cost (m, weighted), geometric length (m), effort."""

    cells: list[Cell]
    cost: float
    length_m: float
    n_expanded: int
    runtime_ms: float


def label_components(is_water: np.ndarray) -> np.ndarray:
    """8-neighbour connected components of water cells (BFS); labels 0.., -1 for non-water."""
    n_rows, n_cols = is_water.shape
    labels = np.full(is_water.shape, -1, dtype=np.int64)
    next_label = 0
    for r0, c0 in zip(*np.nonzero(is_water), strict=True):
        if labels[r0, c0] != -1:
            continue
        labels[r0, c0] = next_label
        queue = deque([(int(r0), int(c0))])
        while queue:
            r, c = queue.popleft()
            for dr, dc in NEIGHBOR_OFFSETS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < n_rows and 0 <= cc < n_cols and is_water[rr, cc] and labels[rr, cc] == -1:
                    labels[rr, cc] = next_label
                    queue.append((rr, cc))
        next_label += 1
    return labels


def make_grid(
    freq: np.ndarray,
    mean_dir_deg: np.ndarray,
    dir_strength: np.ndarray,
    is_water: np.ndarray,
    x0: float = 0.0,
    y0: float = 0.0,
) -> GridArrays:
    """GridArrays from 2-D arrays (row, col); computes component labels."""
    is_water = np.array(is_water, dtype=bool)
    n_rows, n_cols = is_water.shape
    return GridArrays(
        freq=np.array(freq, dtype=float),
        mean_dir_deg=np.array(mean_dir_deg, dtype=float),
        dir_strength=np.array(dir_strength, dtype=float),
        is_water=is_water,
        x0=float(x0),
        y0=float(y0),
        n_cols=n_cols,
        n_rows=n_rows,
        component=label_components(is_water),
    )


def load_grid(path: Path | None = None) -> GridArrays:
    """Read grid.parquet into 2-D arrays (extent from cell centres, meters)."""
    path = path or config.GRID_PATH
    df = pd.read_parquet(path)
    n_rows = int(df["row"].max()) + 1
    n_cols = int(df["col"].max()) + 1
    shape = (n_rows, n_cols)
    r = df["row"].to_numpy(np.int64)
    c = df["col"].to_numpy(np.int64)

    def fill(col: str, init, dtype) -> np.ndarray:
        arr = np.full(shape, init, dtype=dtype)
        arr[r, c] = df[col].to_numpy(dtype)
        return arr

    cell = config.CELL_SIZE_M
    first = df.iloc[0]
    x0 = float(first["x_center"] - (first["col"] + 0.5) * cell)
    y0 = float(first["y_center"] - (first["row"] + 0.5) * cell)
    return make_grid(
        fill("freq", 0.0, float),
        fill("mean_dir_deg", np.nan, float),
        fill("dir_strength", 0.0, float),
        fill("is_water", False, bool),
        x0,
        y0,
    )


def cell_center_m(grid: GridArrays, row, col):
    """Cell centre (x_m, y_m); works with scalars and arrays."""
    cell = config.CELL_SIZE_M
    return grid.x0 + (np.asarray(col) + 0.5) * cell, grid.y0 + (np.asarray(row) + 0.5) * cell


def move_bearing_deg(d_row: int, d_col: int) -> float:
    """Compass bearing (deg, 0 = north, clockwise) of a grid move; dx = d_col, dy = d_row."""
    return math.degrees(math.atan2(d_col, d_row)) % FULL_CIRCLE_DEG


def edge_cost_m(
    dist_m: float,
    freq: float,
    dir_strength: float,
    mean_dir_deg: float,
    move_dir_deg: float,
    alpha_freq: float,
    alpha_dir: float,
) -> float:
    """Weighted edge cost (m) using the destination cell's features.

    cost = dist_m * (1 + alpha_freq * (1 - freq)) * (1 + alpha_dir * dir_penalty)
    dir_penalty = dir_strength * (1 - cos(move_dir - mean_dir)) / 2, 0 when mean_dir is NaN.
    With freq, dir_strength in [0, 1] and alphas >= 0, both factors are >= 1, so
    cost >= dist_m and the Euclidean heuristic is admissible. freq and dir_strength are
    clamped to [0, 1] to keep this guarantee.
    """
    freq = min(max(freq, 0.0), 1.0)
    dir_strength = min(max(dir_strength, 0.0), 1.0)
    if math.isnan(mean_dir_deg):
        dir_penalty = 0.0
    else:
        diff = math.radians(move_dir_deg - mean_dir_deg)
        dir_penalty = dir_strength * (1.0 - math.cos(diff)) / 2.0
    return dist_m * (1.0 + alpha_freq * (1.0 - freq)) * (1.0 + alpha_dir * dir_penalty)


def astar(
    grid: GridArrays, start_rc: Cell, goal_rc: Cell, alpha_freq: float, alpha_dir: float
) -> RouteResult | None:
    """8-neighbour A* over water cells with Euclidean heuristic (m); None when no path.

    Diagonal corner cutting is allowed, consistent with the 8-neighbour component labelling.
    alpha_freq and alpha_dir must be >= 0 (admissible heuristic).
    """
    if alpha_freq < 0 or alpha_dir < 0:
        raise ValueError("alpha must be >= 0")
    n_rows, n_cols = grid.n_rows, grid.n_cols
    sr, sc = start_rc
    gr, gc = goal_rc
    for r, c in (start_rc, goal_rc):
        if not (0 <= r < n_rows and 0 <= c < n_cols) or not grid.is_water[r, c]:
            return None
    cell = config.CELL_SIZE_M
    moves = [(dr, dc, cell * math.hypot(dr, dc), move_bearing_deg(dr, dc)) for dr, dc in NEIGHBOR_OFFSETS]
    water, freq, mdir, strength = grid.flat_lists()

    def h(r: int, c: int) -> float:
        return cell * math.hypot(r - gr, c - gc)

    start = sr * n_cols + sc
    goal = gr * n_cols + gc
    t0 = time.perf_counter()
    best_g = {start: 0.0}
    parent: dict[int, int] = {}
    closed: set[int] = set()
    heap = [(h(sr, sc), 0.0, start)]
    n_expanded = 0
    while heap:
        _, g, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        closed.add(cur)
        n_expanded += 1
        if cur == goal:
            idxs = [cur]
            while idxs[-1] in parent:
                idxs.append(parent[idxs[-1]])
            idxs.reverse()
            cells = [divmod(i, n_cols) for i in idxs]
            length = sum(
                cell * math.hypot(b[0] - a[0], b[1] - a[1])
                for a, b in zip(cells[:-1], cells[1:], strict=True)
            )
            return RouteResult(cells, g, length, n_expanded, (time.perf_counter() - t0) * 1000.0)
        r, c = divmod(cur, n_cols)
        for dr, dc, dist, bearing in moves:
            rr, cc = r + dr, c + dc
            if not (0 <= rr < n_rows and 0 <= cc < n_cols):
                continue
            nxt = rr * n_cols + cc
            if not water[nxt] or nxt in closed:
                continue
            ng = g + edge_cost_m(dist, freq[nxt], strength[nxt], mdir[nxt], bearing, alpha_freq, alpha_dir)
            if ng < best_g.get(nxt, math.inf):
                best_g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + h(rr, cc), ng, nxt))
    return None


def largest_component(grid: GridArrays) -> int:
    """Label of the water component with the most cells (-1 when there is no water)."""
    labels = grid.component[grid.component >= 0]
    if labels.size == 0:
        return -1
    return int(np.bincount(labels).argmax())


def snap_to_water(grid: GridArrays, x_m: float, y_m: float, component: int | None = None) -> Cell:
    """Nearest water cell centre (Euclidean, m); restricted to `component` when given."""
    mask = grid.is_water if component is None else (grid.component == component)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("No water cell to snap to")
    cx, cy = cell_center_m(grid, rows, cols)
    k = int(np.argmin((cx - x_m) ** 2 + (cy - y_m) ** 2))
    return int(rows[k]), int(cols[k])


def _near_edge(lat: pd.Series, lon: pd.Series) -> pd.Series:
    d = config.ROUTE_PAIR_EDGE_DEG
    return (
        ((lat - config.LAT_MIN).abs() <= d)
        | ((lat - config.LAT_MAX).abs() <= d)
        | ((lon - config.LON_MIN).abs() <= d)
        | ((lon - config.LON_MAX).abs() <= d)
    )


def split_trajectories(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Temporal split (UTC, tz-naive) into (train, test, crossing).

    train: end_time <= HOLDOUT_TRAIN_END (inclusive); test: start_time >= HOLDOUT_TEST_START
    (inclusive). Tracks in neither (e.g. spanning the boundary, or ending a fraction of a second
    after HOLDOUT_TRAIN_END) are returned as crossing.
    """
    train_mask = summary["end_time"] <= pd.Timestamp(config.HOLDOUT_TRAIN_END)
    test_mask = summary["start_time"] >= pd.Timestamp(config.HOLDOUT_TEST_START)
    crossing_mask = ~(train_mask | test_mask)
    return summary[train_mask].copy(), summary[test_mask].copy(), summary[crossing_mask].copy()


def nearest_edge(lat: pd.Series, lon: pd.Series) -> pd.Series:
    """Label 'N'/'S'/'E'/'W' of the closest bbox edge; lat/lon in degrees (EPSG:4326).

    Distances are in degrees (not metres). Only points within ROUTE_PAIR_EDGE_DEG of some edge get
    a label, others (and NaN coordinates) get None. Exact ties resolve in N, S, E, W order.
    """
    dist = pd.DataFrame(
        {
            "N": (lat - config.LAT_MAX).abs(),
            "S": (lat - config.LAT_MIN).abs(),
            "E": (lon - config.LON_MAX).abs(),
            "W": (lon - config.LON_MIN).abs(),
        }
    )
    ok = dist.min(axis=1) <= config.ROUTE_PAIR_EDGE_DEG  # False for NaN
    label = pd.Series([None] * len(lat), index=lat.index, dtype=object)
    if ok.any():
        label[ok] = dist[ok].idxmin(axis=1)
    return label


def _edge_group(start_edge: str, end_edge: str) -> str | None:
    """Group label (one of HOLDOUT_GROUPS) for a start/end edge pair, None if not evaluated."""
    return config.HOLDOUT_EDGE_GROUPS.get((start_edge, end_edge))


def assign_edge_group(summary: pd.DataFrame) -> pd.DataFrame:
    """Add start_edge, end_edge, chord_m and group; start_x/end_x/start_y/end_y are EPSG:25832 m.

    chord_m is the straight start-end distance in m. Keeps rows with both edges, chord_m >=
    HOLDOUT_MIN_CHORD_M (NaN chords dropped) and group in HOLDOUT_GROUPS (E-touching and
    same-edge tracks dropped).
    """
    out = summary.copy()
    out["start_edge"] = nearest_edge(out["start_lat"], out["start_lon"])
    out["end_edge"] = nearest_edge(out["end_lat"], out["end_lon"])
    out["chord_m"] = np.hypot(out["end_x"] - out["start_x"], out["end_y"] - out["start_y"])
    out["group"] = pd.Series(
        [
            _edge_group(s, e) if isinstance(s, str) and isinstance(e, str) else None
            for s, e in zip(out["start_edge"], out["end_edge"], strict=True)
        ],
        index=out.index,
        dtype=object,
    )
    keep = out["group"].isin(config.HOLDOUT_GROUPS) & (out["chord_m"] >= config.HOLDOUT_MIN_CHORD_M)
    return out[keep].reset_index(drop=True)


def sample_holdout_pairs(cand: pd.DataFrame, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Seeded sample of min(n, k) tracks per group (HOLDOUT_GROUPS order), sorted by group then
    traj_id; pair_id 0..N-1 inserted as first column.

    Each group uses its own rng seeded [seed, group_index], so its draw does not depend on the
    sizes of the other groups.
    """
    n = config.HOLDOUT_N_PER_GROUP if n is None else n
    seed = config.HOLDOUT_SEED if seed is None else seed
    parts = []
    for i, group in enumerate(config.HOLDOUT_GROUPS):
        sub = cand[cand["group"] == group].sort_values("traj_id").reset_index(drop=True)
        if len(sub) == 0:
            continue
        idx = np.random.default_rng([seed, i]).choice(len(sub), size=min(n, len(sub)), replace=False)
        parts.append(sub.iloc[np.sort(idx)])
    pick = pd.concat(parts) if parts else cand.iloc[0:0]
    pick = pick.reset_index(drop=True)
    pick.insert(0, "pair_id", np.arange(len(pick)))
    return pick


def select_pairs(summary: pd.DataFrame, n: int | None = None, seed: int | None = None) -> pd.DataFrame:
    """Tracks crossing the region edge to edge (chord in m), seeded sample of n, sorted by traj_id.

    Adds pair_id 0..n-1. Returns all qualifying tracks (with a warning) when fewer than n.
    """
    n = config.N_ROUTE_PAIRS if n is None else n
    seed = config.ROUTE_PAIR_SEED if seed is None else seed
    chord = np.hypot(summary["end_x"] - summary["start_x"], summary["end_y"] - summary["start_y"])
    ok = (
        _near_edge(summary["start_lat"], summary["start_lon"])
        & _near_edge(summary["end_lat"], summary["end_lon"])
        & (chord >= config.ROUTE_PAIR_MIN_CHORD_M)
    )
    cand = summary[ok].reset_index(drop=True)
    if len(cand) < n:
        print(f"UYARI: yalnizca {len(cand)} uygun yorunge var (istenen {n}); hepsi kullaniliyor")
        pick = cand
    else:
        idx = np.random.default_rng(seed).choice(len(cand), size=n, replace=False)
        pick = cand.iloc[idx]
    pick = pick.sort_values("traj_id").reset_index(drop=True)
    pick.insert(0, "pair_id", np.arange(len(pick)))
    return pick


def resample_polyline_m(xy: np.ndarray, step_m: float) -> np.ndarray:
    """Equal arc-length resampling (spacing <= step_m, m); first and last points kept."""
    xy = np.asarray(xy, dtype=float)
    if len(xy) <= 1:
        return xy.copy()
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total == 0.0:
        return xy[[0, -1]].copy()
    s = np.linspace(0.0, total, int(math.ceil(total / step_m)) + 1)
    return np.column_stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])])


def frechet_km(a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    """Discrete Frechet distance (km) between two curves in meters, after resampling.

    Both curves are resampled to FRECHET_RESAMPLE_M. For a route curve the caller should
    prepend/append the real start/end points so snapping offsets are not read as shape difference.
    """
    a = resample_polyline_m(a_xy, config.FRECHET_RESAMPLE_M)
    b = resample_polyline_m(b_xy, config.FRECHET_RESAMPLE_M)
    return float(similaritymeasures.frechet_dist(a, b)) / M_PER_KM


def _route_curve_m(grid: GridArrays, cells: list[Cell], start_xy, end_xy) -> np.ndarray:
    """Cell-centre polyline with the real start and end points added at the ends (m)."""
    rows = np.array([c[0] for c in cells])
    cols = np.array([c[1] for c in cells])
    cx, cy = cell_center_m(grid, rows, cols)
    return np.vstack([np.asarray(start_xy, float), np.column_stack([cx, cy]), np.asarray(end_xy, float)])


def _snap_pair(grid: GridArrays, row: pd.Series, main_comp: int) -> tuple[Cell, Cell, bool, float, float]:
    """Snap start/end to the largest component.

    Returns (start_cell, end_cell, other_component_flag, snap_start_m, snap_end_m); the flag is
    True when the plain nearest water cell lay outside the largest component; snap distances in m.
    """
    s_xy = (row["start_x"], row["start_y"])
    e_xy = (row["end_x"], row["end_y"])
    s_plain = snap_to_water(grid, *s_xy)
    e_plain = snap_to_water(grid, *e_xy)
    other = bool(grid.component[s_plain] != main_comp or grid.component[e_plain] != main_comp)
    s_cell = snap_to_water(grid, *s_xy, component=main_comp)
    e_cell = snap_to_water(grid, *e_xy, component=main_comp)
    ds = math.hypot(*(np.subtract(cell_center_m(grid, *s_cell), s_xy)))
    de = math.hypot(*(np.subtract(cell_center_m(grid, *e_cell), e_xy)))
    return s_cell, e_cell, other, float(ds), float(de)


def _real_curves(points: pd.DataFrame) -> dict:
    """traj_id -> (n, 2) raw points (m) sorted by timestamp."""
    out = {}
    for tid, g in points.groupby("traj_id"):
        g = g.sort_values("timestamp", kind="stable")
        out[tid] = g[["x", "y"]].to_numpy(float)
    return out


def route_metrics(
    grid: GridArrays,
    pairs: pd.DataFrame,
    points: pd.DataFrame,
    methods: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A* per pair x method. Returns (metrics, routes).

    metrics: one row per pair x method (METRIC_COLS); metric values NaN when not found.
    routes: cell-centre geometry (ROUTE_COLS) for every found route, is_example flagged.
    pairs needs pair_id, traj_id, start/end x/y (m) and length_km; points needs traj_id,
    timestamp, x, y (m) of the raw tracks.
    """
    methods = methods or config.METHODS
    main_comp = largest_component(grid)
    curves = _real_curves(points)
    to_ll = Transformer.from_crs(config.EPSG_METRIC, config.EPSG_WGS84, always_xy=True)
    rows_out: list[dict] = []
    geoms: list[pd.DataFrame] = []
    for _, p in pairs.iterrows():
        start, goal, other, snap_s, snap_e = _snap_pair(grid, p, main_comp)
        s_xy = (p["start_x"], p["start_y"])
        e_xy = (p["end_x"], p["end_y"])
        chord_km = math.hypot(e_xy[0] - s_xy[0], e_xy[1] - s_xy[1]) / M_PER_KM
        real = curves.get(p["traj_id"])
        for name, (af, ad) in methods.items():
            res = astar(grid, start, goal, af, ad)
            row = {
                "pair_id": int(p["pair_id"]),
                "traj_id": p["traj_id"],
                "method": name,
                "alpha_freq": af,
                "alpha_dir": ad,
                "found": res is not None,
                "path_km": np.nan,
                "frechet_km": np.nan,
                "mean_freq": np.nan,
                "n_expanded": np.nan,
                "runtime_ms": np.nan,
                "n_cells": np.nan,
                "real_km": float(p["length_km"]),
                "chord_km": chord_km,
                "snap_other_component": other,
                "snap_start_m": snap_s,
                "snap_end_m": snap_e,
            }
            if res is not None:
                rr = np.array([c[0] for c in res.cells])
                cc = np.array([c[1] for c in res.cells])
                row.update(
                    path_km=res.length_m / M_PER_KM,
                    mean_freq=float(grid.freq[rr, cc].mean()),
                    n_expanded=res.n_expanded,
                    runtime_ms=res.runtime_ms,
                    n_cells=len(res.cells),
                )
                if real is not None and len(real) > 0:
                    row["frechet_km"] = frechet_km(real, _route_curve_m(grid, res.cells, s_xy, e_xy))
                x, y = cell_center_m(grid, rr, cc)
                lon, lat = to_ll.transform(x, y)
                geoms.append(
                    pd.DataFrame(
                        {
                            "pair_id": int(p["pair_id"]),
                            "traj_id": p["traj_id"],
                            "method": name,
                            "seq": np.arange(len(res.cells)),
                            "x": x,
                            "y": y,
                            "lon": lon,
                            "lat": lat,
                        }
                    )
                )
            rows_out.append(row)
    metrics = pd.DataFrame(rows_out, columns=list(METRIC_COLS))
    if geoms:
        routes = pd.concat(geoms, ignore_index=True)
    else:
        routes = pd.DataFrame({c: [] for c in ROUTE_COLS if c != "is_example"})
    routes["is_example"] = routes["pair_id"].isin(_example_pair_ids(metrics, len(methods)))
    return metrics, routes[list(ROUTE_COLS)]


def _example_pair_ids(metrics: pd.DataFrame, n_methods: int) -> list[int]:
    """First N_EXAMPLE_ROUTES pair_ids for which all methods found a route."""
    if metrics.empty:
        return []
    found = metrics[metrics["found"]].groupby("pair_id").size()
    return sorted(found[found == n_methods].index.tolist())[: config.N_EXAMPLE_ROUTES]


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Per method: n_pairs, n_found, n_not_found, mean and median of the metric columns."""
    rows = []
    cols = ["method", "n_pairs", "n_found", "n_not_found"]
    cols += [f"{c}_{a}" for c in SUMMARY_VALUE_COLS for a in ("mean", "median")]
    for method, g in df.groupby("method", sort=False):
        row = {
            "method": method,
            "n_pairs": len(g),
            "n_found": int(g["found"].sum()),
            "n_not_found": int((~g["found"].astype(bool)).sum()),
        }
        for col in SUMMARY_VALUE_COLS:
            row[f"{col}_mean"] = g[col].astype(float).mean()
            row[f"{col}_median"] = g[col].astype(float).median()
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)


def run_sensitivity(
    grid: GridArrays, pairs: pd.DataFrame, points: pd.DataFrame, alphas: tuple[float, ...] | None = None
) -> pd.DataFrame:
    """Mean/median Frechet (km) and path length (km) per alpha_freq (alpha_dir = SENSITIVITY_ALPHA_DIR)."""
    alphas = config.SENSITIVITY_ALPHA_FREQ if alphas is None else alphas
    rows = []
    for af in alphas:
        m, _ = route_metrics(grid, pairs, points, {"sens": (af, config.SENSITIVITY_ALPHA_DIR)})
        rows.append(
            {
                "alpha_freq": af,
                "n_found": int(m["found"].sum()),
                "frechet_km_mean": m["frechet_km"].mean(),
                "frechet_km_median": m["frechet_km"].median(),
                "path_km_mean": m["path_km"].mean(),
                "path_km_median": m["path_km"].median(),
            }
        )
    return pd.DataFrame(rows)


def _load_points(points_path: Path, traj_ids: list) -> pd.DataFrame:
    """Raw points of the selected tracks only (DuckDB filter)."""
    import duckdb

    if not traj_ids:
        return pd.DataFrame({"traj_id": [], "timestamp": [], "x": [], "y": []})
    ids = ", ".join("'" + str(t).replace("'", "''") + "'" for t in traj_ids)
    quoted = str(points_path).replace("'", "''")
    con = duckdb.connect()
    df = con.execute(
        f"SELECT traj_id, timestamp, x, y FROM read_parquet('{quoted}') "
        f"WHERE CAST(traj_id AS VARCHAR) IN ({ids})"
    ).df()
    con.close()
    return df


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run(
    grid_path: Path | None = None,
    summary_path: Path | None = None,
    points_path: Path | None = None,
    out_routes: Path | None = None,
    out_metrics: Path | None = None,
    out_summary: Path | None = None,
    out_sensitivity: Path | None = None,
    skip_sensitivity: bool = False,
    n_pairs: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select pairs, route with every method, write tables and geometries; returns (metrics, routes)."""
    summary_path = summary_path or config.TRAJ_SUMMARY
    points_path = points_path or config.TRAJ_POINTS
    out_routes = out_routes or config.ROUTES_PATH
    out_metrics = out_metrics or config.ROUTE_METRICS
    out_summary = out_summary or config.ROUTE_METRICS_SUMMARY
    out_sensitivity = out_sensitivity or config.SENSITIVITY_TABLE

    grid = load_grid(grid_path)
    summary = pd.read_parquet(summary_path)
    pairs = select_pairs(summary, n_pairs)
    if len(pairs) == 0:
        raise ValueError("Uygun yorunge cifti bulunamadi; hicbir dosya yazilmadi")
    points = _load_points(points_path, pairs["traj_id"].tolist())
    # traj_id tipi parquet'ten gelen ile ayni kalsin
    points["traj_id"] = points["traj_id"].astype(pairs["traj_id"].dtype)

    metrics, routes = route_metrics(grid, pairs, points)
    summ = summarize_metrics(metrics)
    out_routes.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet(routes, out_routes)
    _write_csv(metrics, out_metrics)
    _write_csv(summ, out_summary)
    if not skip_sensitivity:
        _write_csv(run_sensitivity(grid, pairs, points), out_sensitivity)

    n_other = int(metrics.drop_duplicates("pair_id")["snap_other_component"].sum())
    print(f"Rota: {len(pairs)} cift, {n_other} ciftte en yakin su hucresi ana bilesende degildi")
    one = metrics.drop_duplicates("pair_id")
    snap = np.concatenate([one["snap_start_m"], one["snap_end_m"]])
    print(f"  snap mesafesi: ort. {snap.mean():.0f} m, maks. {snap.max():.0f} m")
    for _, r in summ.iterrows():
        print(
            f"  {r['method']}: bulunan {r['n_found']}/{r['n_pairs']}, "
            f"ort. Frechet = {r['frechet_km_mean']:.2f} km, ort. uzunluk = {r['path_km_mean']:.1f} km"
        )
    return metrics, routes


HOLDOUT_SUMMARY_COLS = (
    "group",
    "method",
    "n_pairs",
    "n_found",
    "frechet_km_mean",
    "frechet_km_median",
    "path_km_mean",
    "path_km_median",
    "wins",
    "ties",
    "losses",
    "wilcoxon_p",
    "n_snap_flag",
)
HOLDOUT_SENS_COLS = (
    "group",
    "alpha_dir",
    "n_found",
    "frechet_km_mean",
    "frechet_km_median",
    "path_km_mean",
    "path_km_median",
)


def _query_tracks(points_path: Path, traj_ids: list, cols: str) -> pd.DataFrame:
    """Points of traj_ids only: ids are registered as a one-column table (no inline SQL list)."""
    import duckdb

    ids = pd.DataFrame({"traj_id": [str(t) for t in traj_ids]})
    quoted = str(points_path).replace("'", "''")
    con = duckdb.connect()
    con.register("sel_ids", ids)
    df = con.execute(
        f"SELECT {cols} FROM read_parquet('{quoted}') "
        "WHERE CAST(traj_id AS VARCHAR) IN (SELECT traj_id FROM sel_ids)"
    ).df()
    con.close()
    return df


def build_train_grid(points_path: Path, train_ids: list, out_path: Path) -> pd.DataFrame:
    """Grid (GRID_COLS) built only from the points of train_ids, written to out_path (dirs created).

    Memory: the DuckDB-filtered points are loaded as a DataFrame (like grid.run). points.parquet is
    the processed track table, not raw CSV: all 1.03 M rows x 5 columns take about 53 MB in
    pandas, the train subset less.
    """
    from src.grid import build_grid

    points = _query_tracks(points_path, train_ids, "traj_id, timestamp, x, y, cog")
    grid = build_grid(points)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_parquet(grid, out_path)
    print(f"Egitim gridi: {int(grid['is_water'].sum())} su hucresi -> {out_path}")
    return grid


def holdout_table(metrics: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Per-pair table: pair_id, group, rest of METRIC_COLS, snap_flag (max snap > HOLDOUT_SNAP_FLAG_M;
    NaN snap distance counts as flagged)."""
    out = metrics.merge(pairs[["pair_id", "group"]], on="pair_id", how="left")
    worst_snap_m = out[["snap_start_m", "snap_end_m"]].astype(float).fillna(np.inf).max(axis=1)
    out["snap_flag"] = worst_snap_m > config.HOLDOUT_SNAP_FLAG_M
    rest = [c for c in METRIC_COLS if c != "pair_id"]
    return out[["pair_id", "group", *rest, "snap_flag"]]


def _wilcoxon_p(base: np.ndarray, other: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    diff = base - other
    if np.count_nonzero(diff) < 2:
        return float("nan")
    try:
        return float(wilcoxon(base, other, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def summarize_holdout(metrics: pd.DataFrame) -> pd.DataFrame:
    """Long table per group (HOLDOUT_GROUPS + ALL) x method (METHODS order); see HOLDOUT_SUMMARY_COLS.

    "ALL" here pools exactly the pairs in `metrics` (in run_holdout: the sampled pairs, 45), unlike
    the *_all.csv table, which holds all candidates with its own pair_id numbering.
    n_found counts found routes of the method; wins/ties/losses and wilcoxon_p use only the
    comparable pairs (frechet_km finite for both the method and astar), so they may sum to less
    than n_found. Tie: |diff| <= HOLDOUT_TIE_TOL_KM, while scipy's wilcoxon drops exact-zero
    differences (zero_method default), so a near-zero non-tie still enters the test.
    n_snap_flag counts distinct snap-flagged pairs in the group regardless of found.
    """
    rows = []
    for group in (*config.HOLDOUT_GROUPS, config.HOLDOUT_ALL_LABEL):
        g = metrics if group == config.HOLDOUT_ALL_LABEL else metrics[metrics["group"] == group]
        n_snap = int(g.loc[g["snap_flag"].astype(bool), "pair_id"].nunique())
        base = g[g["method"] == config.HOLDOUT_BASELINE_METHOD].set_index("pair_id")
        for method in config.METHODS:
            m = g[g["method"] == method]
            row = {
                "group": group,
                "method": method,
                "n_pairs": int(m["pair_id"].nunique()),
                "n_found": int(m["found"].astype(bool).sum()),
                "frechet_km_mean": m["frechet_km"].astype(float).mean(),
                "frechet_km_median": m["frechet_km"].astype(float).median(),
                "path_km_mean": m["path_km"].astype(float).mean(),
                "path_km_median": m["path_km"].astype(float).median(),
                "wins": np.nan,
                "ties": np.nan,
                "losses": np.nan,
                "wilcoxon_p": np.nan,
                "n_snap_flag": n_snap,
            }
            if method != config.HOLDOUT_BASELINE_METHOD:
                both = pd.concat(
                    [base["frechet_km"].rename("b"), m.set_index("pair_id")["frechet_km"].rename("o")],
                    axis=1,
                    join="inner",
                ).astype(float).dropna()
                tie = np.isclose(both["o"], both["b"], rtol=0.0, atol=config.HOLDOUT_TIE_TOL_KM)
                row["ties"] = int(tie.sum())
                row["wins"] = int(((both["o"] < both["b"]) & ~tie).sum())
                row["losses"] = int(((both["o"] > both["b"]) & ~tie).sum())
                row["wilcoxon_p"] = _wilcoxon_p(both["b"].to_numpy(), both["o"].to_numpy())
            rows.append(row)
    return pd.DataFrame(rows, columns=list(HOLDOUT_SUMMARY_COLS))


def run_holdout_sensitivity(grid: GridArrays, pairs: pd.DataFrame, points: pd.DataFrame) -> pd.DataFrame:
    """Frechet/path (km) vs alpha_dir (alpha_freq = SENSITIVITY_HOLDOUT_ALPHA_FREQ) per group + ALL."""
    rows = []
    for ad in config.SENSITIVITY_HOLDOUT_ALPHA_DIR:
        m, _ = route_metrics(grid, pairs, points, {"sens": (config.SENSITIVITY_HOLDOUT_ALPHA_FREQ, ad)})
        m = m.merge(pairs[["pair_id", "group"]], on="pair_id", how="left")
        for group in (*config.HOLDOUT_GROUPS, config.HOLDOUT_ALL_LABEL):
            g = m if group == config.HOLDOUT_ALL_LABEL else m[m["group"] == group]
            rows.append(
                {
                    "group": group,
                    "alpha_dir": ad,
                    "n_found": int(g["found"].sum()),
                    "frechet_km_mean": g["frechet_km"].mean(),
                    "frechet_km_median": g["frechet_km"].median(),
                    "path_km_mean": g["path_km"].mean(),
                    "path_km_median": g["path_km"].median(),
                }
            )
    return pd.DataFrame(rows, columns=list(HOLDOUT_SENS_COLS))


def _all_candidate_pairs(cand: pd.DataFrame) -> pd.DataFrame:
    """All candidates sorted by group order then traj_id, with pair_id 0..N-1 as first column."""
    order = {g: i for i, g in enumerate(config.HOLDOUT_GROUPS)}
    out = cand.assign(_g=cand["group"].map(order)).sort_values(["_g", "traj_id"]).drop(columns="_g")
    out = out.reset_index(drop=True)
    if "pair_id" in out.columns:
        out = out.drop(columns="pair_id")
    out.insert(0, "pair_id", np.arange(len(out)))
    return out


def _points_for(points_path: Path, pairs: pd.DataFrame) -> pd.DataFrame:
    points = _query_tracks(points_path, pairs["traj_id"].tolist(), "traj_id, timestamp, x, y")
    points["traj_id"] = points["traj_id"].astype(pairs["traj_id"].dtype)
    return points


def run_holdout(
    summary_path: Path | None = None,
    points_path: Path | None = None,
    grid_out: Path | None = None,
    out_metrics: Path | None = None,
    out_by_group: Path | None = None,
    out_all: Path | None = None,
    out_sensitivity: Path | None = None,
    skip_sensitivity: bool = False,
) -> pd.DataFrame:
    """Hold-out run: train-only grid, route sampled test pairs; returns the by-group table.

    Two "ALL" meanings: out_by_group's ALL rows pool the sampled pairs (HOLDOUT_N_PER_GROUP per
    group); out_all is a per-pair table of every candidate with its own pair_id numbering (group
    order, then traj_id), not comparable by pair_id with out_metrics. Test tracks never enter the grid.
    """
    summary_path = summary_path or config.TRAJ_SUMMARY
    points_path = points_path or config.TRAJ_POINTS
    grid_out = grid_out or config.HOLDOUT_GRID_PATH
    out_metrics = out_metrics or config.ROUTE_METRICS_HOLDOUT
    out_by_group = out_by_group or config.ROUTE_METRICS_HOLDOUT_BY_GROUP
    out_all = out_all or config.ROUTE_METRICS_HOLDOUT_ALL
    out_sensitivity = out_sensitivity or config.SENSITIVITY_HOLDOUT_TABLE

    summary = pd.read_parquet(summary_path)
    train, test, crossing = split_trajectories(summary)
    print(f"Yorunge: egitim {len(train)}, test {len(test)}, sinir kesen {len(crossing)}")
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Egitim veya test kumesi bos; hicbir dosya yazilmadi")
    cand = assign_edge_group(test)
    sampled = sample_holdout_pairs(cand)
    if len(sampled) == 0:
        raise ValueError("Uygun test cifti bulunamadi; hicbir dosya yazilmadi")

    build_train_grid(points_path, train["traj_id"].tolist(), grid_out)
    grid = load_grid(grid_out)
    for g in config.HOLDOUT_GROUPS:
        print(f"  {g}: aday {int((cand['group'] == g).sum())}, ornek {int((sampled['group'] == g).sum())}")

    points = _points_for(points_path, sampled)
    metrics, _ = route_metrics(grid, sampled, points)
    table = holdout_table(metrics, sampled)
    by_group = summarize_holdout(table)
    _write_csv(table, out_metrics)
    _write_csv(by_group, out_by_group)

    all_pairs = _all_candidate_pairs(cand)
    all_metrics, _ = route_metrics(grid, all_pairs, _points_for(points_path, all_pairs))
    all_table = holdout_table(all_metrics, all_pairs)
    _write_csv(all_table, out_all)
    print(f"Tum adaylar ({len(all_pairs)} cift), medyan Frechet (km):")
    med = all_table.groupby(["group", "method"], sort=False)["frechet_km"].median()
    for (g, meth), v in med.items():
        print(f"  {g:>5} {meth:<15} {v:.2f}")

    if not skip_sensitivity:
        _write_csv(run_holdout_sensitivity(grid, sampled, points), out_sensitivity)

    one = table.drop_duplicates("pair_id")
    for g in config.HOLDOUT_GROUPS:
        print(f"  {g}: snap_flag {int(one.loc[one['group'] == g, 'snap_flag'].sum())}")
    for _, r in by_group.iterrows():
        p = "-" if pd.isna(r["wilcoxon_p"]) else f"{r['wilcoxon_p']:.4f}"
        print(
            f"  {r['group']:>5} {r['method']:<15} bulunan {r['n_found']}/{r['n_pairs']}, "
            f"Frechet ort. {r['frechet_km_mean']:.2f} / med. {r['frechet_km_median']:.2f} km, "
            f"wilcoxon p = {p}"
        )
    return by_group


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4: plain vs traffic-aware A* routes")
    parser.add_argument("--grid", type=Path, default=None)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--points", type=Path, default=None)
    parser.add_argument("--out-routes", type=Path, default=None)
    parser.add_argument(
        "--out-metrics", type=Path, default=None, help="per-pair metrics CSV (--holdout: sampled test pairs)"
    )
    parser.add_argument("--out-summary", type=Path, default=None)
    parser.add_argument(
        "--out-sensitivity", type=Path, default=None, help="sensitivity CSV (--holdout: alpha_dir sweep)"
    )
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--holdout", action="store_true", help="leakage-free hold-out evaluation")
    parser.add_argument("--out-grid", type=Path, default=None, help="--holdout: train grid output")
    parser.add_argument("--out-by-group", type=Path, default=None, help="--holdout: by-group summary CSV")
    parser.add_argument("--out-all", type=Path, default=None, help="--holdout: all-candidates CSV")
    args = parser.parse_args(argv)
    if args.holdout:
        for flag in ("grid", "out_routes", "out_summary"):
            if getattr(args, flag) is not None:
                parser.error(f"--{flag.replace('_', '-')} cannot be used with --holdout (see --out-grid)")
    try:
        if args.holdout:
            run_holdout(
                args.summary,
                args.points,
                args.out_grid,
                args.out_metrics,
                args.out_by_group,
                args.out_all,
                args.out_sensitivity,
                args.skip_sensitivity,
            )
            return 0
        run(
            args.grid,
            args.summary,
            args.points,
            args.out_routes,
            args.out_metrics,
            args.out_summary,
            args.out_sensitivity,
            args.skip_sensitivity,
        )
    except ValueError as exc:
        print(f"HATA: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
