"""Phase 3/5: EDA figures (fig01-fig05), summary table (tab01), final figures (fig06-fig09).

Loaders (`load_*`, `*_sql`) read Parquet/CSV via DuckDB; plotters take DataFrames and `out_dir`
so they can be tested on synthetic data. CLI: `uv run python -m src.figures --eda | --final | --all`.
Units: lon/lat in degrees, sog in knots, length_km in km, DP tolerance in meters.
"""

import argparse
import math
import sys
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from src import config  # noqa: E402


# ---------------------------------------------------------------- helpers
def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.labelsize": config.FIG_AXES_FONTSIZE,
            "axes.titlesize": config.FIG_TITLE_FONTSIZE,
            "xtick.labelsize": config.FIG_TICK_FONTSIZE,
            "ytick.labelsize": config.FIG_TICK_FONTSIZE,
            "legend.fontsize": config.FIG_TICK_FONTSIZE,
            "font.size": config.FIG_AXES_FONTSIZE,
        }
    )


def _save(fig, name: str, out_dir: Path) -> list[Path]:
    """Save fig as PNG (FIG_DPI) and SVG into out_dir; close fig; return the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=config.FIG_DPI, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _add_source_note(fig) -> None:
    fig.text(
        0.99,
        0.005,
        config.FIG_SOURCE_NOTE,
        ha="right",
        va="top",
        fontsize=config.FIG_NOTE_FONTSIZE,
        color=config.FIG_NEUTRAL_COLOR,
    )


def _set_true_aspect(ax, lat_mean: float) -> None:
    ax.set_aspect(1.0 / math.cos(math.radians(lat_mean)))


def _map_axes(ax) -> None:
    """lon/lat axes with config bbox limits and true aspect."""
    ax.set_xlabel("Boylam (°)")
    ax.set_ylabel("Enlem (°)")
    ax.set_xlim(config.LON_MIN, config.LON_MAX)
    ax.set_ylim(config.LAT_MIN, config.LAT_MAX)
    _set_true_aspect(ax, config.MEAN_LAT_BBOX)


# ---------------------------------------------------------------- loaders
def load_ingest_log(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(config.INGEST_LOG if path is None else path)


def load_funnel(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(config.CLEANING_FUNNEL if path is None else path)


def load_summary(path: Path | None = None) -> pd.DataFrame:
    path = config.TRAJ_SUMMARY if path is None else path
    with duckdb.connect() as con:
        return con.execute(
            "SELECT traj_id, mmsi, ship_type, n_points_raw, n_points_dp, length_km FROM read_parquet(?)",
            [str(path)],
        ).df()


def density_sql(points_path: Path, bin_deg: float | None = None) -> pd.DataFrame:
    """Point counts per lon/lat bin. Returns columns lon_bin, lat_bin (bin lower edge, deg), n."""
    bin_deg = config.DENSITY_BIN_DEG if bin_deg is None else bin_deg
    with duckdb.connect() as con:
        df = con.execute(
            "SELECT floor(lon / $b)::BIGINT AS ix, floor(lat / $b)::BIGINT AS iy, count(*) AS n "
            "FROM read_parquet($p) GROUP BY ix, iy",
            {"b": bin_deg, "p": str(points_path)},
        ).df()
    df["lon_bin"] = df["ix"] * bin_deg
    df["lat_bin"] = df["iy"] * bin_deg
    return df[["lon_bin", "lat_bin", "n"]]


def hourly_sql(points_path: Path) -> pd.DataFrame:
    """Distinct MMSI per (UTC date, hour). Columns: date, hour, n_ships.

    Only (date, hour) cells with at least one point appear; `fig_hourly` fills the rest with 0.
    """
    with duckdb.connect() as con:
        return con.execute(
            "SELECT CAST(timestamp AS DATE) AS date, hour(timestamp) AS hour, "
            "count(DISTINCT mmsi) AS n_ships FROM read_parquet(?) GROUP BY 1, 2 ORDER BY 1, 2",
            [str(points_path)],
        ).df()


def sog_stats_sql(points_path: Path) -> pd.DataFrame:
    """Mean SOG (knots, NULL skipped) per ship_type. Columns: ship_type, mean_sog_kn."""
    with duckdb.connect() as con:
        return con.execute(
            "SELECT ship_type, avg(sog) AS mean_sog_kn FROM read_parquet(?) GROUP BY ship_type",
            [str(points_path)],
        ).df()


def sample_traj_ids(summary: pd.DataFrame, n: int = config.N_SAMPLE_TRACKS) -> list[str]:
    """Deterministic sample (FIG_RANDOM_SEED) of n traj_ids (all if fewer)."""
    ids = sorted(summary["traj_id"])
    rng = np.random.default_rng(config.FIG_RANDOM_SEED)
    k = min(n, len(ids))
    return [ids[i] for i in sorted(rng.choice(len(ids), size=k, replace=False))]


def load_points_for(points_path: Path, traj_ids: list[str]) -> pd.DataFrame:
    """Raw points of the given trajectories only, ordered by traj_id and timestamp."""
    with duckdb.connect() as con:
        con.register("ids", pd.DataFrame({"traj_id": list(traj_ids)}, dtype="object"))
        return con.execute(
            "SELECT p.traj_id, p.timestamp, p.lat, p.lon, p.ship_type, p.is_kept_by_dp "
            "FROM read_parquet(?) p JOIN ids USING (traj_id) ORDER BY p.traj_id, p.timestamp",
            [str(points_path)],
        ).df()


def pick_dp_track(summary: pd.DataFrame) -> str:
    """DP_EXAMPLE_TRAJ_ID if set (must exist in summary), else the track with the highest
    n_points_dp / length_km among tracks with length_km >= DP_EXAMPLE_MIN_LENGTH_KM."""
    if summary.empty:
        raise ValueError("pick_dp_track: summary is empty")
    if config.DP_EXAMPLE_TRAJ_ID is not None:
        if config.DP_EXAMPLE_TRAJ_ID not in set(summary["traj_id"]):
            raise ValueError(f"DP_EXAMPLE_TRAJ_ID={config.DP_EXAMPLE_TRAJ_ID!r} is not in the summary")
        return config.DP_EXAMPLE_TRAJ_ID
    cand = summary[summary["length_km"] >= config.DP_EXAMPLE_MIN_LENGTH_KM]
    if cand.empty:
        cand = summary
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (cand["n_points_dp"] / cand["length_km"]).replace([np.inf, -np.inf], np.nan)
    ratio = ratio.fillna(-np.inf)
    return str(cand.loc[ratio.idxmax(), "traj_id"])


# ---------------------------------------------------------------- figures
def fig_funnel(ingest_log: pd.DataFrame, funnel: pd.DataFrame, out_dir: Path) -> list[Path]:
    _apply_style()
    log = ingest_log
    if "status" in log.columns:
        log = log[log["status"] == config.INGEST_OK_STATUS]
    labels = [f"Ham satırlar ({len(log)} gün)", "Bölge + Class A"]
    values = [int(log["raw_rows"].sum()), int(log["kept_rows"].sum())]
    steps = funnel[~funnel["step"].isin(config.FUNNEL_SKIP)] if len(funnel) else funnel
    step_labels = []
    for _, r in steps.iterrows():
        step_labels.append((config.FUNNEL_LABELS.get(r["step"], r["step"]), int(r["rows"])))
    if len(funnel) and funnel["tracks"].notna().any() and step_labels:
        n_tracks = int(funnel["tracks"].dropna().iloc[-1])
        step_labels[-1] = (f"{step_labels[-1][0]}\n({n_tracks:,} yörünge)", step_labels[-1][1])
    for lab, v in step_labels:
        labels.append(lab)
        values.append(v)
    keep = [i for i, v in enumerate(values) if v > 0]  # log axis cannot show 0-row steps
    if not keep:
        raise ValueError("fig_funnel: no positive row counts to plot")
    labels = [labels[i] for i in keep]
    values = [values[i] for i in keep]
    title_tracks = ""
    if len(funnel) and funnel["tracks"].notna().any():
        title_tracks = f"{int(funnel['tracks'].dropna().iloc[-1]):,} yörüngeye "
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(values))
    ax.barh(y, values, color=config.FIG_ACCENT_COLOR)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(min(values) / 3, max(values) * 8)
    for yi, v in zip(y, values, strict=True):
        ax.text(v * 1.15, yi, f"{v:,}", va="center", fontsize=config.FIG_TICK_FONTSIZE)
    ax.set_xlabel("Satır sayısı (log ölçek)")
    ax.set_title(f"Ham AIS kayıtları temizleme adımlarıyla {title_tracks}indirildi.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig01_funnel", out_dir)


def fig_density(binned: pd.DataFrame, out_dir: Path, bin_deg: float | None = None) -> list[Path]:
    """Log-scale density map; `bin_deg` must match the one used in `density_sql`."""
    _apply_style()
    b = config.DENSITY_BIN_DEG if bin_deg is None else bin_deg
    lon0 = np.arange(config.LON_MIN, config.LON_MAX + b, b)
    lat0 = np.arange(config.LAT_MIN, config.LAT_MAX + b, b)
    grid = np.full((len(lat0) - 1, len(lon0) - 1), np.nan)
    ix = np.floor((binned["lon_bin"].to_numpy() - config.LON_MIN) / b + 1e-6).astype(int)
    iy = np.floor((binned["lat_bin"].to_numpy() - config.LAT_MIN) / b + 1e-6).astype(int)
    ok = (ix >= 0) & (ix < grid.shape[1]) & (iy >= 0) & (iy < grid.shape[0])
    grid[iy[ok], ix[ok]] = binned["n"].to_numpy()[ok]
    fig, ax = plt.subplots(figsize=config.FIG_MAP_CBAR_SIZE_IN)
    vmax = np.nanmax(grid) if np.isfinite(grid).any() else 1
    mesh = ax.pcolormesh(
        lon0,
        lat0,
        grid,
        norm=LogNorm(vmin=1, vmax=max(vmax, 2)),
        cmap=config.DENSITY_CMAP,
        rasterized=True,  # keeps the SVG small; axes and text stay vector
    )
    cb = fig.colorbar(mesh, ax=ax, shrink=0.8)
    cb.set_label("AIS konum sayısı (log)")
    _map_axes(ax)
    ax.set_title("Trafik yoğunluğu ana seyir koridorlarında toplanıyor.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig02_density", out_dir)


def fig_tracks(points: pd.DataFrame, out_dir: Path) -> list[Path]:
    _apply_style()
    fig, ax = plt.subplots(figsize=config.FIG_MAP_SIZE_IN)
    for _, g in points.groupby("traj_id"):
        ax.plot(
            g["lon"],
            g["lat"],
            color=config.SHIP_TYPE_COLORS.get(g["ship_type"].iloc[0], config.FIG_NEUTRAL_COLOR),
            lw=1.0,
            alpha=0.8,
        )
    present = set(points["ship_type"])
    handles = [
        plt.Line2D([], [], color=c, lw=2, label=t) for t, c in config.SHIP_TYPE_COLORS.items() if t in present
    ]
    if handles:
        ax.legend(handles=handles, title="Gemi tipi", loc="upper right", bbox_to_anchor=(1.0, 0.88))
    _map_axes(ax)
    n = points["traj_id"].nunique()
    ax.set_title(f"Rastgele {n} yörünge gemi tipine göre renklendirildi.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig03_tracks", out_dir)


def fig_dp(track: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Raw vs DP-simplified single track. Axes are zoomed to the track extent (not the config
    bbox) because this is a close-up; aspect is still true (1/cos(mean lat))."""
    if track.empty:
        raise ValueError("fig_dp: track has no points")
    _apply_style()
    track = track.sort_values("timestamp")
    kept = track[track["is_kept_by_dp"].fillna(False).astype(bool)]
    lon, lat = track["lon"], track["lat"]
    mx = (lon.max() - lon.min()) * config.DP_ZOOM_MARGIN or config.DENSITY_BIN_DEG
    my = (lat.max() - lat.min()) * config.DP_ZOOM_MARGIN or config.DENSITY_BIN_DEG
    fig, axes = plt.subplots(1, 2, figsize=(8, 9), sharex=True, sharey=True)
    panels = [
        (track, f"Ham: {len(track):,} nokta"),
        (kept, f"DP sonrası ({config.DP_TOLERANCE_M:g} m): {len(kept):,} nokta"),
    ]
    for ax, (df, title) in zip(axes, panels, strict=True):
        ax.plot(df["lon"], df["lat"], "-", color=config.FIG_NEUTRAL_COLOR, lw=0.8)
        ax.plot(df["lon"], df["lat"], "o", color=config.SHIP_TYPE_COLORS["Tanker"], ms=2.5)
        ax.set_title(title)
        ax.set_xlabel("Boylam (°)")
        ax.set_xlim(lon.min() - mx, lon.max() + mx)
        ax.set_ylim(lat.min() - my, lat.max() + my)
        _set_true_aspect(ax, float(lat.mean()))
    axes[0].set_ylabel("Enlem (°)")
    fig.suptitle(
        "DP sadeleştirmesi yörünge biçimini koruyup nokta sayısını azaltıyor.",
        fontsize=config.FIG_TITLE_FONTSIZE,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig04_dp", out_dir)


def hourly_grid(hourly: pd.DataFrame, days) -> pd.DataFrame:
    """Full (day x hour 0-23) matrix of distinct-ship counts; absent cells are 0."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(days))).normalize()
    if hourly.empty:
        return pd.DataFrame(0.0, index=idx, columns=range(24))
    h = hourly.assign(date=pd.to_datetime(hourly["date"]).dt.normalize())
    pv = h.pivot_table(index="date", columns="hour", values="n_ships", aggfunc="max")
    return pv.reindex(index=idx, columns=range(24)).fillna(0)


def fig_hourly(hourly: pd.DataFrame, out_dir: Path, days=None) -> list[Path]:
    """Mean line and min-max band of active ships per UTC hour over `days` (default: the
    configured date range). Hours with no ship on a day count as 0."""
    _apply_style()
    if days is None:
        days = pd.date_range(config.START_DATE, config.END_DATE)
    pv = hourly_grid(hourly, days)
    g = pd.DataFrame({"mean": pv.mean(), "min": pv.min(), "max": pv.max()})
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(g.index, g["min"], g["max"], color=config.FIG_ACCENT_COLOR, alpha=0.2, label="Min–maks")
    ax.plot(g.index, g["mean"], "o-", color=config.FIG_ACCENT_COLOR, label="Gün ortalaması")
    ax.set_xticks(range(24))
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Saat (UTC)")
    ax.set_ylabel("Aktif gemi sayısı")
    ax.legend(loc="lower right")
    ax.set_title("Aktif gemi sayısı gün içinde saatlere göre dalgalanıyor.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig05_hourly", out_dir)


# ---------------------------------------------------------------- Phase 5 loaders
def load_grid_df(path: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(config.GRID_PATH if path is None else path)


def load_routes(path: Path | None = None) -> pd.DataFrame:
    """Example route rows only (is_example), ordered by pair_id, method, seq."""
    df = pd.read_parquet(config.ROUTES_PATH if path is None else path, filters=[("is_example", "==", True)])
    return df.sort_values(["pair_id", "method", "seq"]).reset_index(drop=True)


def load_route_metrics(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(config.ROUTE_METRICS if path is None else path)


def load_holdout_by_group(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(config.ROUTE_METRICS_HOLDOUT_BY_GROUP if path is None else path)


def load_sensitivity(path: Path | None = None) -> pd.DataFrame:
    return pd.read_csv(config.SENSITIVITY_TABLE if path is None else path)


def _cell_polygons(water: pd.DataFrame) -> list[np.ndarray]:
    """Approximate lon/lat rectangles of CELL_SIZE_M around each cell centre (degrees)."""
    half = config.CELL_SIZE_M / 2
    lat = water["lat_center"].to_numpy()
    dlat = half / config.M_PER_DEG_LAT
    dlon = half / (config.M_PER_DEG_LAT * np.cos(np.radians(lat)))
    lon = water["lon_center"].to_numpy()
    return [
        np.array([[x - dx, y - dlat], [x + dx, y - dlat], [x + dx, y + dlat], [x - dx, y + dlat]])
        for x, y, dx in zip(lon, lat, dlon, strict=True)
    ]


def quiver_cells(grid: pd.DataFrame, step: int | None = None) -> pd.DataFrame:
    """Water cells that get an arrow: every `step`-th row and col, direction not NaN."""
    step = config.QUIVER_STEP if step is None else step
    sel = grid[grid["is_water"].astype(bool) & (grid["row"] % step == 0) & (grid["col"] % step == 0)]
    return sel[sel["mean_dir_deg"].notna() & sel["dir_strength"].notna()]


def fig_freq_grid(grid: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Traffic frequency of water cells with dominant-direction arrows (length ~ dir_strength)."""
    _apply_style()
    water = grid[grid["is_water"].astype(bool)]
    fig, ax = plt.subplots(figsize=config.FIG_MAP_CBAR_SIZE_IN)
    pc = PolyCollection(
        _cell_polygons(water),
        array=water["freq"].to_numpy(),
        cmap=config.FREQ_CMAP,
        edgecolors="face",
        linewidths=0.2,
        rasterized=True,  # keeps the SVG small
    )
    pc.set_clim(0, 1)
    ax.add_collection(pc)
    cb = fig.colorbar(pc, ax=ax, shrink=0.8)
    cb.set_label("Göreli trafik frekansı (0–1)")
    _map_axes(ax)
    q = quiver_cells(grid)
    if len(q):
        theta = np.radians(q["mean_dir_deg"].to_numpy())  # compass bearing -> east/north components
        strength = q["dir_strength"].to_numpy()
        cell_frac = (
            config.CELL_SIZE_M / (config.M_PER_DEG_LAT * math.cos(math.radians(config.MEAN_LAT_BBOX)))
        ) / (config.LON_MAX - config.LON_MIN)
        ax.quiver(
            q["lon_center"],
            q["lat_center"],
            np.sin(theta) * strength,
            np.cos(theta) * strength,
            angles="uv",
            scale_units="width",
            scale=1.0 / (config.QUIVER_ARROW_SCALE_CELLS * cell_frac),
            width=config.QUIVER_WIDTH,
            color=config.QUIVER_COLOR,
            pivot="mid",
        )
    ax.set_title("Trafik sık kullanılan koridorlarda yoğunlaşıyor ve baskın yönler belirgin.")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig06_freq_grid", out_dir)


def fig_routes_example(
    routes: pd.DataFrame,
    real_points: pd.DataFrame,
    out_dir: Path,
    grid: pd.DataFrame | None = None,
) -> list[Path]:
    """One panel per example pair: real track and the planned routes of each method."""
    _apply_style()
    if routes.empty:
        raise ValueError("fig_routes_example: no example routes")
    pair_ids = sorted(routes["pair_id"].unique())
    polys = None
    if grid is not None and len(grid):
        polys = _cell_polygons(grid[grid["is_water"].astype(bool)])
    # extents first: panel widths follow the true-aspect width/height ratio of each pair
    panels = []
    for pid in pair_ids:
        rp = routes[routes["pair_id"] == pid]
        real = real_points[real_points["traj_id"] == rp["traj_id"].iloc[0]].sort_values("timestamp")
        if real.empty:
            print(f"Uyari: {rp['traj_id'].iloc[0]} icin gercek yorunge yok (cift {pid}).", file=sys.stderr)
        lon_all = np.concatenate([rp["lon"].to_numpy(), real["lon"].to_numpy()])
        lat_all = np.concatenate([rp["lat"].to_numpy(), real["lat"].to_numpy()])
        mx = (lon_all.max() - lon_all.min()) * config.ROUTE_ZOOM_MARGIN or config.ROUTE_MIN_MARGIN_DEG
        my = (lat_all.max() - lat_all.min()) * config.ROUTE_ZOOM_MARGIN or config.ROUTE_MIN_MARGIN_DEG
        xlim = (lon_all.min() - mx, lon_all.max() + mx)
        ylim = (lat_all.min() - my, lat_all.max() + my)
        ratio = (xlim[1] - xlim[0]) * math.cos(math.radians(lat_all.mean())) / (ylim[1] - ylim[0])
        panels.append((pid, rp, real, xlim, ylim, float(lat_all.mean()), ratio))
    n = len(panels)
    lo, hi = config.ROUTE_PANEL_RATIO_CLIP
    ratios = [min(max(p[6], lo), hi) for p in panels]
    fig, axes = plt.subplots(
        1, n, figsize=config.ROUTE_PANELS_SIZE_IN, squeeze=False, gridspec_kw={"width_ratios": ratios}
    )
    for ax, (pid, rp, real, xlim, ylim, lat_mean, _) in zip(axes[0], panels, strict=True):
        if polys is not None:
            ax.add_collection(
                PolyCollection(polys, facecolors=config.ROUTE_WATER_COLOR, edgecolors="none", rasterized=True)
            )
        if len(real):
            ax.plot(
                real["lon"],
                real["lat"],
                color=config.REAL_TRACK_COLOR,
                lw=config.ROUTE_LINEWIDTHS["real"],
                ls="--",
                zorder=3,
            )
        for method in config.METHODS:
            r = rp[rp["method"] == method].sort_values("seq")
            if r.empty:
                continue
            ax.plot(
                r["lon"],
                r["lat"],
                color=config.METHOD_COLORS[method],
                lw=config.ROUTE_LINEWIDTHS["route"],
                zorder=4,
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        _set_true_aspect(ax, lat_mean)
        ax.set_xlabel("Boylam (°)")
        ax.set_title(f"Çift {int(pid) + 1}", fontsize=config.FIG_AXES_FONTSIZE)
        ax.tick_params(axis="x", labelrotation=45)
    axes[0][0].set_ylabel("Enlem (°)")
    handles = [
        plt.Line2D(
            [],
            [],
            color=config.REAL_TRACK_COLOR,
            lw=config.ROUTE_LINEWIDTHS["real"],
            ls="--",
            label="Gerçek yörünge",
        )
    ]
    handles += [
        plt.Line2D([], [], color=config.METHOD_COLORS[m], lw=2, label=lab)
        for m, lab in ((k, config.METHOD_LABELS[k]) for k in config.METHODS)
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.03)
    )
    fig.suptitle(
        "Üç örnek çiftte planlanan rotalar gerçek yörüngeyle karşılaştırıldı.",
        fontsize=config.FIG_TITLE_FONTSIZE,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.97))
    _add_source_note(fig)
    return _save(fig, "fig07_routes_example", out_dir)


def fig_metrics(metrics: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Box plots of Frechet distance and path length per method (found routes only)."""
    _apply_style()
    found = metrics[metrics["found"].astype(bool)] if len(metrics) else metrics
    methods = list(config.METHODS)
    fig, axes = plt.subplots(1, 2, figsize=config.METRICS_FIG_SIZE_IN)
    for ax, col, ylabel in zip(
        axes, ("frechet_km", "path_km"), ("Fréchet mesafesi (km)", "Rota uzunluğu (km)"), strict=True
    ):
        data = [found.loc[found["method"] == m, col].dropna().to_numpy() for m in methods]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "black"})
        for patch, m in zip(bp["boxes"], methods, strict=True):
            patch.set_facecolor(config.METHOD_COLORS[m])
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels(
            [f"{config.METHOD_LABELS[m]}\n(n={len(d)})" for m, d in zip(methods, data, strict=True)]
        )
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "Yöntemler gerçek yörüngeye uzaklık ve rota uzunluğu açısından karşılaştırıldı.",
        fontsize=config.FIG_TITLE_FONTSIZE,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _add_source_note(fig)
    return _save(fig, "fig08_metrics", out_dir)


def fig_sensitivity(sens: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Trade-off path length vs Frechet distance, points joined in alpha order."""
    _apply_style()
    s = sens.sort_values("alpha_freq")
    fig, ax = plt.subplots(figsize=config.SENS_FIG_SIZE_IN)
    series = [
        ("path_km_mean", "frechet_km_mean", "Ortalama", 1.0),
        ("path_km_median", "frechet_km_median", "Medyan", config.SENS_MEDIAN_ALPHA),
    ]
    colors = (config.FIG_ACCENT_COLOR, config.SENS_MEDIAN_COLOR)
    for (xc, yc, label, alpha), color in zip(series, colors, strict=True):
        ax.plot(s[xc], s[yc], "o-", color=color, alpha=alpha, label=label)
    for a, x, y in zip(s["alpha_freq"], s["path_km_mean"], s["frechet_km_mean"], strict=True):
        ax.annotate(
            f"α={a:g}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=config.FIG_TICK_FONTSIZE
        )
    ax.set_xlabel("Ortalama rota uzunluğu (km)")
    ax.set_ylabel("Fréchet mesafesi (km)")
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    ax.set_title("Frekans ağırlığına göre rota uzunluğu ve gerçeğe uzaklık birlikte değişiyor.")
    ax.title.set_wrap(True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, "fig09_sensitivity", out_dir)


def fig_holdout_groups(by_group: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Grouped bars of median Frechet distance (km) per hold-out group x method, n pairs under ticks."""
    _apply_style()
    plt.rcParams.update(
        {
            "axes.labelsize": config.HOLDOUT_FIG_AXES_FONTSIZE,
            "xtick.labelsize": config.HOLDOUT_FIG_TICK_FONTSIZE,
            "ytick.labelsize": config.HOLDOUT_FIG_TICK_FONTSIZE,
            "legend.fontsize": config.HOLDOUT_FIG_TICK_FONTSIZE,
        }
    )
    groups = [*config.HOLDOUT_GROUPS, config.HOLDOUT_ALL_LABEL]
    methods = list(config.METHODS)
    w = config.HOLDOUT_FIG_BAR_WIDTH
    fig, ax = plt.subplots(figsize=config.HOLDOUT_FIG_SIZE_IN)
    for j, m in enumerate(methods):
        vals = []
        for g in groups:
            v = by_group.loc[(by_group["group"] == g) & (by_group["method"] == m), "frechet_km_median"]
            vals.append(float(v.iloc[0]) if len(v) else np.nan)
        x = np.arange(len(groups)) + (j - (len(methods) - 1) / 2) * w
        bars = ax.bar(x, vals, w, color=config.METHOD_COLORS[m], label=config.METHOD_LABELS[m])
        for b, v in zip(bars, vals, strict=True):
            if not np.isnan(v):
                ax.annotate(
                    f"{v:.{config.FIGURES_DECIMALS}f}",
                    (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    fontsize=config.HOLDOUT_FIG_LABEL_FONTSIZE,
                )
    ticks = []
    for g in groups:
        n = by_group.loc[by_group["group"] == g, "n_pairs"]
        ticks.append(f"{g}\nn={int(n.iloc[0]) if len(n) else 0}")
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(ticks)
    ax.set_ylabel("Median Fréchet (km)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    top = float(np.nanmax(by_group["frechet_km_median"])) if len(by_group) else 1.0
    ax.set_ylim(0, top * config.HOLDOUT_FIG_YHEADROOM)  # room for the legend row
    ax.legend(loc="upper center", ncol=len(methods), frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _add_source_note(fig)
    return _save(fig, config.HOLDOUT_FIG_NAME, out_dir)


def table_summary(sog_stats: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """One row per ship_type: n_ships, n_tracks, mean_sog_kn, mean_track_length_km.

    A ship_type without SOG stats gets NaN mean_sog_kn.
    """
    g = summary.groupby("ship_type").agg(
        n_ships=("mmsi", "nunique"),
        n_tracks=("traj_id", "nunique"),
        mean_track_length_km=("length_km", "mean"),
    )
    sog = (
        sog_stats.set_index("ship_type")["mean_sog_kn"]
        if len(sog_stats)
        else pd.Series(dtype=float, name="mean_sog_kn")
    )
    out = g.join(sog.rename("mean_sog_kn")).reset_index()
    out = out[["ship_type", "n_ships", "n_tracks", "mean_sog_kn", "mean_track_length_km"]]
    return out.round(
        {
            "mean_sog_kn": config.FIGURES_DECIMALS,
            "mean_track_length_km": config.FIGURES_DECIMALS,
        }
    )


# ---------------------------------------------------------------- CLI
def run_eda(
    out_dir: Path | None = None,
    table_path: Path | None = None,
    *,
    points_path: Path | None = None,
    summary_path: Path | None = None,
    ingest_log_path: Path | None = None,
    funnel_path: Path | None = None,
    days=None,
) -> list[Path]:
    """Build fig01-fig05 and tab01. All paths default to config values (read at call time)."""
    out_dir = config.FIGURES_DIR if out_dir is None else out_dir
    table_path = config.TAB01_SUMMARY if table_path is None else table_path
    points_path = config.TRAJ_POINTS if points_path is None else points_path
    paths: list[Path] = []
    summary = load_summary(summary_path)
    paths += fig_funnel(load_ingest_log(ingest_log_path), load_funnel(funnel_path), out_dir)
    paths += fig_density(density_sql(points_path), out_dir)
    paths += fig_tracks(load_points_for(points_path, sample_traj_ids(summary)), out_dir)
    paths += fig_dp(load_points_for(points_path, [pick_dp_track(summary)]), out_dir)
    paths += fig_hourly(hourly_sql(points_path), out_dir, days)
    tab = table_summary(sog_stats_sql(points_path), summary)
    table_path = Path(table_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(table_path, index=False)
    print(tab.to_string(index=False))
    return paths + [table_path]


def run_final(
    out_dir: Path | None = None,
    *,
    grid_path: Path | None = None,
    routes_path: Path | None = None,
    metrics_path: Path | None = None,
    sens_path: Path | None = None,
    points_path: Path | None = None,
    include_holdout: bool = False,
    holdout_path: Path | None = None,
) -> list[Path]:
    """Build fig06-fig09 (+ fig10 if include_holdout). Paths default to config values (read at call time)."""
    out_dir = config.FIGURES_DIR if out_dir is None else out_dir
    points_path = config.TRAJ_POINTS if points_path is None else points_path
    grid = load_grid_df(grid_path)
    routes = load_routes(routes_path)
    traj_ids = sorted(routes["traj_id"].unique())
    real = load_points_for(points_path, traj_ids)
    paths: list[Path] = []
    paths += fig_freq_grid(grid, out_dir)
    paths += fig_routes_example(routes, real, out_dir, grid)
    paths += fig_metrics(load_route_metrics(metrics_path), out_dir)
    paths += fig_sensitivity(load_sensitivity(sens_path), out_dir)
    if include_holdout:
        paths += fig_holdout_groups(load_holdout_by_group(holdout_path), out_dir)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EDA ve final sekilleri (Faz 3, Faz 5).")
    ap.add_argument("--eda", action="store_true", help="fig01-fig05 ve tab01 uret")
    ap.add_argument("--final", action="store_true", help="fig06-fig09 uret")
    ap.add_argument("--all", action="store_true", help="--eda ve --final birlikte")
    ap.add_argument("--holdout-fig", action="store_true", help="yalnizca fig10 (hold-out gruplari) uret")
    ap.add_argument("--out-dir", type=Path, default=None, help="sekil klasoru (varsayilan: config)")
    ap.add_argument("--table", type=Path, default=None, help="tab01 yolu (varsayilan: config)")
    args = ap.parse_args(argv)
    do_eda, do_final = args.eda or args.all, args.final or args.all
    if args.holdout_fig and not (do_eda or do_final):
        if not config.ROUTE_METRICS_HOLDOUT_BY_GROUP.exists():
            print(f"Hata: {config.ROUTE_METRICS_HOLDOUT_BY_GROUP} yok (once Faz 6).", file=sys.stderr)
            return 1
        out_dir = config.FIGURES_DIR if args.out_dir is None else args.out_dir
        for p in fig_holdout_groups(load_holdout_by_group(), out_dir):
            print(p)
        return 0
    if not (do_eda or do_final):
        ap.print_help()
        return 1
    required = []
    if do_eda:
        required.append((config.TRAJ_POINTS, "Faz 2"))
    if do_final:
        required += [
            (config.TRAJ_POINTS, "Faz 2"),
            (config.GRID_PATH, "Faz 4"),
            (config.ROUTES_PATH, "Faz 4"),
            (config.ROUTE_METRICS, "Faz 4"),
            (config.SENSITIVITY_TABLE, "Faz 4"),
        ]
    for path, phase in required:
        if not Path(path).exists():
            print(f"Hata: {path} yok (once {phase}).", file=sys.stderr)
            return 1
    paths: list[Path] = []
    try:
        if do_eda:
            paths += run_eda(args.out_dir, args.table)
        if do_final:
            paths += run_final(args.out_dir)
    except ValueError as e:
        print(f"Hata: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
