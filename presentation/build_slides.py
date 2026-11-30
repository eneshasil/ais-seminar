"""Build the reveal.js slide deck as ONE offline HTML file.

Usage (repo root): python3 presentation/build_slides.py [repo] [out.html]
Inlines reveal.js, notes plugin, KaTeX (formulas pre-rendered via node), fonts (base64),
data.json (needed keys only, result tables re-read from the CSVs at full precision),
figures and constants from src/config.py.
"""

import base64
import csv
import importlib.util
import json
import pathlib
import re
import subprocess
import sys

here = pathlib.Path(__file__).parent

# Formulas pre-rendered with KaTeX: placeholder name -> (tex, display mode)
FORMULAS = {
    "cost": (
        r"c = d\,\bigl(1+\alpha_f\,(1-f)\bigr)\,\bigl(1+\alpha_d\,p\bigr),"
        r"\qquad p = s\,\frac{1-\cos\Delta\theta}{2}",
        True,
    ),
    "d": (r"d", False),
    "f": (r"f", False),
    "s": (r"s", False),
    "dtheta": (r"\Delta\theta", False),
    "af": (r"\alpha_f", False),
    "ad": (r"\alpha_d", False),
    "frechet": (
        r"d_F(P,Q)=\inf_{\alpha,\beta}\ \max_{t\in[0,1]}\ \bigl\lVert P(\alpha(t))-Q(\beta(t))\bigr\rVert",
        True,
    ),
}
DATA_KEYS = [
    "holdout_by_group", "holdout_all_by_group", "holdout_all_pairs", "holdout_sens",
    "holdout_counts", "holdout_meta", "hand_calc", "holdout_grid", "holdout_example",
    "water_cells_train", "water_cells_full", "funnel", "ingest", "summary",
]
# s-sens: ALL median must fall by at least this fraction from alpha_d=0 to the first alpha_d > 0
CLAIM_SENS_MIN_DROP_FRAC = 0.5
CLAIM_SENS_FLAT_TOL_KM = 0.1  # s-sens: ALL medians for alpha_d >= 1 stay within this (km) of their minimum
CLAIM_DROP_PCT = 70  # s-result wording "yaklaşık %70": the build fails if the data no longer says so


def render_katex(katex_dir: pathlib.Path, tex: str, display: bool) -> str:
    code = (
        "const k=require(process.argv[1]);"
        "process.stdout.write(k.renderToString(process.argv[2],"
        "{displayMode:process.argv[3]==='1',throwOnError:true}))"
    )
    res = subprocess.run(
        ["node", "-e", code, str(katex_dir / "katex.min.js"), tex, "1" if display else "0"],
        capture_output=True, text=True, check=True,
    )
    return res.stdout


def b64(path: pathlib.Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def load_config(repo: pathlib.Path) -> dict:
    spec = importlib.util.spec_from_file_location("cfg_for_slides", repo / "src/config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {
        "LAT_MIN": mod.LAT_MIN, "LAT_MAX": mod.LAT_MAX,
        "LON_MIN": mod.LON_MIN, "LON_MAX": mod.LON_MAX,
        "START_DATE": mod.START_DATE.isoformat(), "END_DATE": mod.END_DATE.isoformat(),
        "MIN_WATER_COUNT": mod.MIN_WATER_COUNT,
        "CELL_SIZE_M": mod.CELL_SIZE_M,
        "METHOD_COLORS": mod.METHOD_COLORS,
        "METHODS": {k: list(v) for k, v in mod.METHODS.items()},
        "HOLDOUT_N_PER_GROUP": mod.HOLDOUT_N_PER_GROUP,
        "HOLDOUT_FIG_NAME": mod.HOLDOUT_FIG_NAME,
        "HOLDOUT_GROUPS": list(mod.HOLDOUT_GROUPS),
        "N_HOLDOUT_GROUPS": len(mod.HOLDOUT_GROUPS),
        "_paths": {
            "by_group": str(mod.ROUTE_METRICS_HOLDOUT_BY_GROUP),
            "sens": str(mod.SENSITIVITY_HOLDOUT_TABLE),
            "pairs": str(mod.ROUTE_METRICS_HOLDOUT),
            "summary": str(mod.ROUTE_METRICS_SUMMARY),
        },
    }


def read_csv_records(path: pathlib.Path) -> list[dict]:
    """CSV -> list of dicts; numeric fields as float (full precision), empty as None."""
    if not path.exists():
        raise SystemExit(f"missing table {path}: run the pipeline first")
    out = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rec = {}
            for k, v in row.items():
                if v == "":
                    rec[k] = None
                    continue
                try:
                    rec[k] = float(v)
                except ValueError:
                    rec[k] = v
            out.append(rec)
    return out


def apply_full_precision(data: dict, paths: dict) -> dict:
    """data.json rounds to 3 dp (double rounding on slides): override from the CSVs."""
    data["holdout_by_group"] = read_csv_records(pathlib.Path(paths["by_group"]))
    data["holdout_sens"] = read_csv_records(pathlib.Path(paths["sens"]))
    data["summary"] = read_csv_records(pathlib.Path(paths["summary"]))
    ex = data["holdout_example"]
    for r in read_csv_records(pathlib.Path(paths["pairs"])):
        if int(r["pair_id"]) == ex["id"]:
            ex["m"][r["method"]] = {
                "path": r["path_km"], "fr": r["frechet_km"], "freq": r["mean_freq"],
                "exp": int(r["n_expanded"]),
            }
    absent = sorted(set(ex.get("routes", ex["m"])) - set(ex["m"]))
    if absent:
        raise SystemExit(f"{paths['pairs']}: no row for pair {ex['id']} methods {absent}")
    return data


def check_claims(data: dict) -> None:
    """Fail the build if a slide title/wording claim no longer holds for the data."""
    rows = {(r["group"], r["method"]): r["frechet_km_median"] for r in data["holdout_by_group"]}
    methods = ("astar", "astar_freq", "astar_freq_dir")
    allm = {m: rows[("ALL", m)] for m in methods}
    if min(allm, key=allm.get) != "astar_freq_dir":
        raise SystemExit(f"claim broken (s-result): ALL medians {allm}: A*+freq+dir is not the lowest")
    drop = (allm["astar"] - allm["astar_freq_dir"]) / allm["astar"]
    if round(drop * 100) != CLAIM_DROP_PCT:
        raise SystemExit(
            f"claim broken (s-result): drop is {drop * 100:.1f}%, wording says ~{CLAIM_DROP_PCT}%"
        )
    path = {r["method"]: r.get("path_km_median") for r in data["holdout_by_group"] if r["group"] == "ALL"}
    if not path.get("astar") or not path.get("astar_freq_dir"):
        raise SystemExit(f"claim check (s-concl): path_km_median missing for ALL astar/dir: {path}")
    if not 0 < (path["astar_freq_dir"] - path["astar"]) / path["astar"] < 0.05:
        raise SystemExit(f"claim broken (s-concl): path length change not in (0, 5%): {path}")
    sens = sorted(
        (r["alpha_dir"], r["frechet_km_median"]) for r in data["holdout_sens"] if r["group"] == "ALL"
    )
    if len(sens) < 3 or sens[0][0] != 0:
        raise SystemExit(f"claim check (s-sens): need ALL rows starting at alpha_d=0, got {sens}")
    if (sens[0][1] - sens[1][1]) / sens[0][1] < CLAIM_SENS_MIN_DROP_FRAC:
        raise SystemExit(f"claim broken (s-sens): no sharp drop at the first alpha_d > 0: {sens}")
    flat = [v for al, v in sens if al >= 1]
    if flat and max(flat) - min(flat) > CLAIM_SENS_FLAT_TOL_KM:
        raise SystemExit(f"claim broken (s-sens): ALL median not flat for alpha_d >= 1: {sens}")
    groups = [g for g in {r["group"] for r in data["holdout_by_group"]} if g != "ALL"]
    worse = sorted(g for g in groups if rows[(g, "astar_freq")] > rows[(g, "astar")])
    if worse != ["S->N"] or rows[("WEST", "astar_freq")] >= rows[("WEST", "astar")]:
        raise SystemExit(
            f"claim broken (s-freq): freq-only worse in {worse}, expected exactly ['S->N'], WEST better"
        )


def fonts_css(reveal_dir: pathlib.Path) -> str:
    d = reveal_dir / "theme/fonts/source-sans-pro"
    spec = [("regular", 400, "normal"), ("italic", 400, "italic"),
            ("semibold", 600, "normal"), ("semibolditalic", 600, "italic")]
    return "\n".join(
        f"@font-face{{font-family:'Source Sans Pro';font-weight:{w};font-style:{st};"
        f"src:url(data:font/woff;base64,{b64(d / f'source-sans-pro-{n}.woff')}) format('woff');}}"
        for n, w, st in spec
    )


def katex_css(katex_dir: pathlib.Path) -> str:
    css = (katex_dir / "katex.min.css").read_text()
    css = re.sub(r',url\([^)]*\.woff\) format\("woff"\)', "", css)
    css = re.sub(r',url\([^)]*\.ttf\) format\("truetype"\)', "", css)
    css = re.sub(
        r"url\(fonts/([^)]*\.woff2)\)",
        lambda m: f"url(data:font/woff2;base64,{b64(katex_dir / 'fonts' / m.group(1))})",
        css,
    )
    if re.search(r"url\((?!data:)", css):
        raise SystemExit("katex css still has a non-data url()")
    return css


def safe_js(text: str) -> str:
    """Make text safe inside an inline <script> (case-insensitive </script)."""
    return re.sub(r"</(script)", r"<\\/\1", text, flags=re.IGNORECASE)


def safe_css(text: str) -> str:
    """Make text safe inside an inline <style> (case-insensitive </style)."""
    return re.sub(r"</(style)", r"<\\/\1", text, flags=re.IGNORECASE)


def build(repo: pathlib.Path, out: pathlib.Path) -> None:
    vendor = here / "vendor"
    reveal, katex = vendor / "reveal-5.2.1", vendor / "katex-0.16.22"
    html = (here / "slides.html").read_text()
    cfg = load_config(repo)
    paths = cfg.pop("_paths")
    raw = json.loads((here / "data.json").read_text())
    missing = [k for k in DATA_KEYS if k not in raw]
    if missing:
        raise SystemExit(
            f"data.json lacks keys {missing}: run "
            "`PYTHONPATH=. uv run python presentation/export_data.py presentation/data.json`"
        )
    data = apply_full_precision({k: raw[k] for k in DATA_KEYS}, paths)
    check_claims(data)
    fig_files = {"holdout": cfg["HOLDOUT_FIG_NAME"]}  # s-funnel is an inline SVG
    figs = {
        k: "data:image/svg+xml;base64," + b64(repo / f"outputs/figures/{n}.svg") for k, n in fig_files.items()
    }
    colors = cfg["METHOD_COLORS"]
    color_css = (
        f":root{{--c-astar:{colors['astar']};--c-freq:{colors['astar_freq']};"
        f"--c-dir:{colors['astar_freq_dir']};}}"
    )
    css = safe_css("\n".join([
        (reveal / "reset.css").read_text(),
        (reveal / "reveal.css").read_text(),
        re.sub(r"@import url\([^)]*\);", "", (reveal / "theme/white.css").read_text()),
        fonts_css(reveal), katex_css(katex), color_css,
        (here / "slides.css").read_text(),
    ]))
    for name, (tex, display) in FORMULAS.items():
        marker = f"{{{{K:{name}}}}}"
        assert marker in html, marker
        html = html.replace(marker, render_katex(katex, tex, display))
    for name, ds in figs.items():
        marker = f"{{{{FIG:{name}}}}}"
        assert marker in html, marker
        html = html.replace(marker, ds)
    parts = {
        "/*__CSS__*/": css,
        "/*__REVEAL__*/": safe_js((reveal / "reveal.js").read_text()),
        "/*__NOTES__*/": safe_js((reveal / "plugin/notes/notes.js").read_text()),
        "/*__CORE__*/": safe_js((here / "core.js").read_text()),
        "/*__CFG__*/": safe_js(json.dumps(cfg)),
        "/*__DATA__*/": safe_js(json.dumps(data, separators=(",", ":"))),
        "/*__JS__*/": safe_js((here / "slides.js").read_text()),
    }
    for key, value in parts.items():
        assert key in html, key
        html = html.replace(key, value)
    # offline guard: no remote resource loads (plain <a href> links to the repo are allowed)
    assert not re.search(r"""(src=|<link\b[^>]*href=)["']https?://""", html)
    out.write_text(html)
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")


def main(argv: list[str]) -> None:
    repo = pathlib.Path(argv[1]) if len(argv) > 1 else here.parent
    out = pathlib.Path(argv[2]) if len(argv) > 2 else repo / "outputs/slides.html"
    build(repo, out)


if __name__ == "__main__":
    main(sys.argv)
