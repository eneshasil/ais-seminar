"""Read-only export of pipeline results into a compact JSON for the presentation.

Run from the repo root: uv run python <this file> <out.json>
Reads data/ and outputs/; writes only the given JSON path.
"""

import json
import math
import sys

import duckdb
import numpy as np
import pandas as pd

from src import config, figures, route

out_path = sys.argv[1]

# --- grid ---
def compact_grid(grid_path):
    """Compact grid dict (see header of core.js) of a grid parquet; also returns (x0, y0, n_cols)."""
    g = pd.read_parquet(grid_path).sort_values(["row", "col"])
    n_rows = int(g["row"].max()) + 1
    n_cols = int(g["col"].max()) + 1
    x0 = float(g["x_center"].min() - config.CELL_SIZE_M / 2)
    y0 = float(g["y_center"].min() - config.CELL_SIZE_M / 2)
    w = g[g["is_water"]]
    out_grid = {
        "x0": x0,
        "y0": y0,
        "nRows": n_rows,
        "nCols": n_cols,
        "cell": config.CELL_SIZE_M,
        "maxCount": int(g["count"].max()),
        "w_idx": (w["row"] * n_cols + w["col"]).astype(int).tolist(),
        "w_count": w["count"].astype(int).tolist(),
        "w_freq": [float(v) for v in w["freq"]],
        "w_dir": [None if pd.isna(v) else float(v) for v in w["mean_dir_deg"]],
        "w_str": [float(v) for v in w["dir_strength"]],
        "one_idx": (g[(g["count"] == 1)]["row"] * n_cols + g[(g["count"] == 1)]["col"]).astype(int).tolist(),
    }
    ga_ = route.load_grid(grid_path)
    comp = route.largest_component(ga_)
    rc_ = np.nonzero(ga_.component == comp)
    out_grid["main_comp"] = [int(r * n_cols + c) for r, c in zip(*rc_, strict=True)]
    return out_grid, x0, y0, n_cols


grid, x0, y0, n_cols = compact_grid(config.GRID_PATH)

# --- all tracks, DP points (for animation) ---
with duckdb.connect() as con:
    pts = con.execute(
        "SELECT traj_id, ship_type, epoch(timestamp) AS t, x, y FROM read_parquet(?) "
        "WHERE is_kept_by_dp ORDER BY traj_id, timestamp",
        [str(config.TRAJ_POINTS)],
    ).df()
t_min = float(pts["t"].min())
type_codes = {"Cargo": 0, "Tanker": 1, "Passenger": 2}
tracks = []
for _tid, tg in pts.groupby("traj_id", sort=True):
    tracks.append(
        [
            type_codes[tg["ship_type"].iloc[0]],
            np.round((tg["x"] - x0) / 10).astype(int).tolist(),
            np.round((tg["y"] - y0) / 10).astype(int).tolist(),
            np.round((tg["t"] - t_min) / 10).astype(int).tolist(),
        ]
    )

# --- DP example track (raw) ---
summary = figures.load_summary()
dp_id = figures.pick_dp_track(summary)
with duckdb.connect() as con:
    dpp = con.execute(
        "SELECT x, y, is_kept_by_dp FROM read_parquet(?) WHERE traj_id = ? ORDER BY timestamp",
        [str(config.TRAJ_POINTS), dp_id],
    ).df()
dp = {
    "id": dp_id,
    "x": [round(v - x0, 1) for v in dpp["x"]],
    "y": [round(v - y0, 1) for v in dpp["y"]],
    "kept": dpp["is_kept_by_dp"].astype(int).tolist(),
}

# --- route pairs ---
routes = pd.read_parquet(config.ROUTES_PATH).sort_values(["pair_id", "method", "seq"])
metrics = pd.read_csv(config.ROUTE_METRICS)
pair_ids = sorted(routes["pair_id"].unique())
traj_ids = routes.groupby("pair_id")["traj_id"].first()
real = route._real_curves(route._load_points(config.TRAJ_POINTS, traj_ids.tolist()))
pairs = []
for pid in pair_ids:
    tid = traj_ids[pid]
    rc = real[tid]
    rs = route.resample_polyline_m(rc, config.FRECHET_RESAMPLE_M)
    p = {
        "id": int(pid),
        "traj": tid,
        "type": summary.set_index("traj_id").loc[tid, "ship_type"],
        "start": [round(rc[0, 0] - x0, 1), round(rc[0, 1] - y0, 1)],
        "end": [round(rc[-1, 0] - x0, 1), round(rc[-1, 1] - y0, 1)],
        "real": [[round(a - x0, 1), round(b - y0, 1)] for a, b in rs],
        "routes": {},
        "m": {},
    }
    for meth, rg in routes[routes["pair_id"] == pid].groupby("method"):
        cols = ((rg["x"] - x0) / config.CELL_SIZE_M - 0.5).round().astype(int)
        rows_ = ((rg["y"] - y0) / config.CELL_SIZE_M - 0.5).round().astype(int)
        p["routes"][meth] = (rows_ * n_cols + cols).tolist()
    for _, r in metrics[metrics["pair_id"] == pid].iterrows():
        p["m"][r["method"]] = {
            "path": round(r["path_km"], 3),
            "fr": round(r["frechet_km"], 3),
            "freq": round(r["mean_freq"], 3),
            "exp": int(r["n_expanded"]),
        }
    pairs.append(p)

# --- hourly ---
hourly = figures.hourly_grid(
    figures.hourly_sql(config.TRAJ_POINTS),
    pd.date_range(config.START_DATE, config.END_DATE),
)

# --- leakage-free hold-out (optional: skipped when CSVs do not exist yet) ---
METHODS = ("astar", "astar_freq", "astar_freq_dir")
GROUPS = (*config.HOLDOUT_GROUPS, "ALL")


def _long_summary(df):
    """Per group (+ALL) x method mean/median Frechet and path length (km) from per-pair rows."""
    rows = []
    for grp in GROUPS:
        sub = df if grp == "ALL" else df[df["group"] == grp]
        for meth in METHODS:
            f = sub[(sub["method"] == meth) & (sub["found"].astype(bool))]
            rows.append(
                {
                    "group": grp,
                    "n_pairs": int(sub["pair_id"].nunique()),
                    "method": meth,
                    "n_found": int(len(f)),
                    "frechet_km_mean": float(f["frechet_km"].mean()) if len(f) else None,
                    "frechet_km_median": float(f["frechet_km"].median()) if len(f) else None,
                    "path_km_mean": float(f["path_km"].mean()) if len(f) else None,
                    "path_km_median": float(f["path_km"].median()) if len(f) else None,
                }
            )
    return rows


def _records(df):
    """Round to 3 decimals except p-values (3 significant digits, so 1.5e-8 survives)."""
    df = df.copy()
    for c in df.columns:
        if c == "wilcoxon_p":
            df[c] = df[c].map(lambda v: float(f"{v:.3g}") if pd.notna(v) else v)
        elif df[c].dtype.kind == "f":
            df[c] = df[c].round(3)
    return json.loads(df.to_json(orient="records"))


holdout = {}
_by_group, _all, _sens, _pairs = (
    config.ROUTE_METRICS_HOLDOUT_BY_GROUP,
    config.ROUTE_METRICS_HOLDOUT_ALL,
    config.SENSITIVITY_HOLDOUT_TABLE,
    config.ROUTE_METRICS_HOLDOUT,
)
if _by_group.exists():
    holdout["holdout_by_group"] = _records(pd.read_csv(_by_group))
else:
    print(f"WARNING: {_by_group} missing, skipping holdout_by_group")
if _all.exists():
    _all_df = pd.read_csv(_all)
    holdout["holdout_all_by_group"] = _records(pd.DataFrame(_long_summary(_all_df)))
    holdout["holdout_all_pairs"] = int(_all_df["pair_id"].nunique())
    if config.HOLDOUT_GRID_PATH.exists():
        _gt = pd.read_parquet(config.HOLDOUT_GRID_PATH, columns=["is_water"])
        holdout["water_cells_train"] = int(_gt["is_water"].sum())
        holdout["water_cells_full"] = len(grid["w_idx"])
else:
    print(f"WARNING: {_all} missing, skipping holdout_all_by_group")
if _sens.exists():
    holdout["holdout_sens"] = _records(pd.read_csv(_sens))
else:
    print(f"WARNING: {_sens} missing, skipping holdout_sens")
if _pairs.exists():
    _p = pd.read_csv(_pairs)
    holdout["holdout_counts"] = {
        "n_pairs": int(_p["pair_id"].nunique()),
        "per_group": {g: int(_p[_p["group"] == g]["pair_id"].nunique()) for g in config.HOLDOUT_GROUPS},
    }
else:
    print(f"WARNING: {_pairs} missing, skipping holdout_counts")

# --- hold-out example pair on the TRAIN grid, hand-calc table, meta ---
EXTRA = {}
if config.HOLDOUT_GRID_PATH.exists() and _pairs.exists():
    hgrid, hx0, hy0, hn_cols = compact_grid(config.HOLDOUT_GRID_PATH)
    EXTRA["holdout_grid"] = hgrid

    # secim kurali: S->N / N->S, freq kotulesir, freq_dir en iyi; en buyuk (freq - freq_dir) farki
    hm = pd.read_csv(_pairs)
    fr = hm.pivot(index="pair_id", columns="method", values="frechet_km")
    grp = hm.drop_duplicates("pair_id").set_index("pair_id")["group"]
    fr = fr.assign(group=grp).dropna()
    gap = fr["astar_freq"] - fr["astar_freq_dir"]
    ok = (
        fr["group"].isin(config.SLIDES_EXAMPLE_GROUPS)
        & (fr["astar_freq"] > fr["astar"])
        & (fr["astar_freq_dir"] < fr[["astar", "astar_freq"]].min(axis=1))
    )
    if ok.any():
        cand_ = gap[ok]
    else:
        print("WARNING: no pair satisfies the example rule, falling back to largest astar - astar_freq_dir")
        cand_ = (fr["astar"] - fr["astar_freq_dir"])[fr["group"].isin(config.SLIDES_EXAMPLE_GROUPS)]
    best = cand_.max()
    ex_pid = int(sorted(cand_[cand_ == best].index)[0])  # tie-break: smallest pair_id

    full_summary = pd.read_parquet(config.TRAJ_SUMMARY)
    train_s, test_s, cross_s = route.split_trajectories(full_summary)
    cand_all = route.assign_edge_group(test_s)
    sampled = route.sample_holdout_pairs(cand_all)
    one = sampled[sampled["pair_id"] == ex_pid]
    assert len(one) == 1, f"pair_id {ex_pid} not in resampled hold-out pairs"
    h_ga = route.load_grid(config.HOLDOUT_GRID_PATH)
    h_pts = route._points_for(config.TRAJ_POINTS, one)
    h_metrics, h_routes = route.route_metrics(h_ga, one, h_pts)
    ref = hm[hm["pair_id"] == ex_pid].set_index("method")
    for _, r in h_metrics.iterrows():
        for col in ("frechet_km", "path_km"):
            assert abs(r[col] - ref.loc[r["method"], col]) < config.SLIDES_CHECK_TOL_KM, (
                f"hold-out recompute mismatch {ex_pid} {r['method']} {col}: "
                f"{r[col]} vs {ref.loc[r['method'], col]}"
            )
    tid = one["traj_id"].iloc[0]
    rc = route._real_curves(h_pts)[tid]
    rs = route.resample_polyline_m(rc, config.FRECHET_RESAMPLE_M)
    ex = {
        "id": ex_pid,
        "traj": tid,
        "group": str(one["group"].iloc[0]),
        "type": str(one["ship_type"].iloc[0]),
        "start": [round(rc[0, 0] - hx0, 1), round(rc[0, 1] - hy0, 1)],
        "end": [round(rc[-1, 0] - hx0, 1), round(rc[-1, 1] - hy0, 1)],
        "real": [[round(a - hx0, 1), round(b - hy0, 1)] for a, b in rs],
        "routes": {},
        "m": {},
    }
    for meth, rg in h_routes.sort_values(["method", "seq"]).groupby("method"):
        cols = ((rg["x"] - hx0) / config.CELL_SIZE_M - 0.5).round().astype(int)
        rows_ = ((rg["y"] - hy0) / config.CELL_SIZE_M - 0.5).round().astype(int)
        ex["routes"][meth] = (rows_ * hn_cols + cols).tolist()
    for _, r in h_metrics.iterrows():
        ex["m"][r["method"]] = {
            "path": round(r["path_km"], 3),
            "fr": round(r["frechet_km"], 3),
            "freq": round(r["mean_freq"], 3),
            "exp": int(r["n_expanded"]),
        }
    EXTRA["holdout_example"] = ex
    print(
        "holdout example:",
        ex_pid,
        ex["group"],
        {m: round(float(ref.loc[m, "frechet_km"]), 3) for m in METHODS},
    )

    EXTRA["holdout_meta"] = {
        "train_end": config.HOLDOUT_TRAIN_END,
        "test_start": config.HOLDOUT_TEST_START,
        "n_train": int(len(train_s)),
        "n_test": int(len(test_s)),
        "n_crossing": int(len(cross_s)),
        "candidates": {g: int((cand_all["group"] == g).sum()) for g in config.HOLDOUT_GROUPS},
    }
else:
    print("WARNING: hold-out grid or metrics missing, skipping holdout_grid/example/meta")

# --- hand-calc table (edge_cost_m) ---
hand_calc = []
for label, f, s_, delta_deg, pen, expected in config.SLIDES_HAND_CALC_ROWS:
    cost = route.edge_cost_m(
        config.SLIDES_HAND_STEP_M, f, s_, 0.0, delta_deg,
        config.SLIDES_HAND_ALPHA_FREQ, config.SLIDES_HAND_ALPHA_DIR,
    )
    assert abs(cost - expected) < 1e-6, f"hand_calc {label}: {cost} != {expected}"
    hand_calc.append({"label": label, "step": config.SLIDES_HAND_STEP_M, "freq": f, "pen": pen,
                      "alpha_freq": config.SLIDES_HAND_ALPHA_FREQ, "alpha_dir": config.SLIDES_HAND_ALPHA_DIR,
                      "cost": round(cost, 3)})
EXTRA["hand_calc"] = hand_calc

out = {
    **holdout,
    **EXTRA,
    "grid": grid,
    "tracks": tracks,
    "t0": t_min,
    "dp": dp,
    "pairs": pairs,
    "hourly": {
        "mean": hourly.mean().round(2).tolist(),
        "min": hourly.min().tolist(),
        "max": hourly.max().tolist(),
    },
    "funnel": pd.read_csv(config.CLEANING_FUNNEL).fillna(-1).to_dict("records"),
    "ingest": pd.read_csv(config.INGEST_LOG).to_dict("records"),
    "tab01": pd.read_csv(config.TAB01_SUMMARY).to_dict("records"),
    "summary": pd.read_csv(config.ROUTE_METRICS_SUMMARY).round(3).to_dict("records"),
    "sens": pd.read_csv(config.SENSITIVITY_TABLE).round(3).to_dict("records"),
}
with open(out_path, "w") as f:
    json.dump(
        out,
        f,
        separators=(",", ":"),
        allow_nan=False,
        default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else str(o),
    )
print(
    "tracks",
    len(tracks),
    "pairs",
    len(pairs),
    "water",
    len(grid["w_idx"]),
    "dp",
    dp_id,
    len(dp["x"]),
    sum(dp["kept"]),
)
