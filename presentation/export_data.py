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
g = pd.read_parquet(config.GRID_PATH).sort_values(["row", "col"])
n_rows = int(g["row"].max()) + 1
n_cols = int(g["col"].max()) + 1
x0 = float(g["x_center"].min() - config.CELL_SIZE_M / 2)
y0 = float(g["y_center"].min() - config.CELL_SIZE_M / 2)
w = g[g["is_water"]]
grid = {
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
ga = route.load_grid()
main_comp = route.largest_component(ga)
grid["main_comp"] = [int(r * n_cols + c) for r, c in zip(*np.nonzero(ga.component == main_comp), strict=True)]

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

out = {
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
