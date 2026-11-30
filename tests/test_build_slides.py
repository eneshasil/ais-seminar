"""Tests for presentation/build_slides.py (synthetic inputs only)."""

import importlib.util
import json
import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_slides", ROOT / "presentation/build_slides.py")
bs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bs)  # import has no side effects (main guard)


def test_safe_js_escapes_case_insensitively():
    out = bs.safe_js("a</script>b</SCRIPT >c</ScRiPt")
    assert "</script" not in out.lower()
    assert out.count("<\\/") == 3
    assert bs.safe_js("no tags here") == "no tags here"


def test_safe_css_escapes_style_close():
    out = bs.safe_css("x{}</style><b>/*</STYLE*/")
    assert "</style" not in out.lower()


def _fake_katex(tmp_path):
    d = tmp_path / "katex"
    (d / "fonts").mkdir(parents=True)
    for n in ("A", "B"):
        (d / "fonts" / f"K_{n}.woff2").write_bytes(b"w2" + n.encode())
    (d / "katex.min.css").write_text(
        "@font-face{src:url(fonts/K_A.woff2) format(\"woff2\"),url(fonts/K_A.woff) format(\"woff\"),"
        "url(fonts/K_A.ttf) format(\"truetype\")}"
        "@font-face{src:url(fonts/K_B.woff2) format(\"woff2\"),url(fonts/K_B.woff) format(\"woff\"),"
        "url(fonts/K_B.ttf) format(\"truetype\")}"
    )
    return d


def test_katex_css_inlines_fonts_and_drops_legacy(tmp_path):
    css = bs.katex_css(_fake_katex(tmp_path))
    assert "fonts/" not in css and ".ttf" not in css and ".woff)" not in css
    assert css.count("data:font/woff2;base64,") == 2
    assert "http" not in css


def test_katex_css_rejects_remaining_external_url(tmp_path):
    d = _fake_katex(tmp_path)
    (d / "katex.min.css").write_text("@font-face{src:url(https://x/y.woff2) format(\"woff2\")}")
    with pytest.raises(SystemExit):
        bs.katex_css(d)


def test_fonts_css_base64_only(tmp_path):
    d = tmp_path / "reveal/theme/fonts/source-sans-pro"
    d.mkdir(parents=True)
    for n in ("regular", "italic", "semibold", "semibolditalic"):
        (d / f"source-sans-pro-{n}.woff").write_bytes(b"x")
    css = bs.fonts_css(tmp_path / "reveal")
    assert css.count("@font-face") == 4
    assert "http" not in css and "url(./" not in css


def test_load_config_from_synthetic_repo(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/config.py").write_text(
        "from datetime import date\nfrom pathlib import Path\n"
        "LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 1.0, 2.0, 3.0, 4.0\n"
        "START_DATE = date(2026, 1, 1)\nEND_DATE = date(2026, 1, 7)\nMIN_WATER_COUNT = 2\n"
        "CELL_SIZE_M = 500.0\nMETHOD_COLORS = {'astar': '#111111'}\nMETHODS = {'astar': (0.0, 0.0)}\n"
        "HOLDOUT_N_PER_GROUP = 15\nHOLDOUT_FIG_NAME = 'fig10'\n"
        "HOLDOUT_GROUPS = ('S->N', 'N->S', 'WEST')\n"
        "ROUTE_METRICS_HOLDOUT_BY_GROUP = Path('a.csv')\nSENSITIVITY_HOLDOUT_TABLE = Path('b.csv')\n"
        "ROUTE_METRICS_HOLDOUT = Path('c.csv')\nROUTE_METRICS_SUMMARY = Path('d.csv')\n"
    )
    cfg = bs.load_config(tmp_path)
    assert cfg["HOLDOUT_FIG_NAME"] == "fig10"
    assert cfg["START_DATE"] == "2026-01-01" and cfg["N_HOLDOUT_GROUPS"] == 3
    assert cfg["METHODS"] == {"astar": [0.0, 0.0]} and cfg["_paths"]["sens"] == "b.csv"


def test_read_csv_records_full_precision(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("group,method,v,p\nALL,astar,1.6648000000000001,\nWEST,x,2,0.5\n")
    rows = bs.read_csv_records(p)
    assert rows[0]["v"] == 1.6648000000000001 and rows[0]["p"] is None
    assert rows[1]["group"] == "WEST" and rows[1]["v"] == 2.0
    with pytest.raises(SystemExit):
        bs.read_csv_records(tmp_path / "missing.csv")


def test_apply_full_precision_overrides(tmp_path):
    (tmp_path / "g.csv").write_text("group,method,frechet_km_median\nALL,astar,1.66484\n")
    (tmp_path / "s.csv").write_text("group,alpha_dir,frechet_km_median\nALL,0.5,0.123456\n")
    (tmp_path / "m.csv").write_text("method,frechet_km_median\nastar,2.7489\n")
    (tmp_path / "p.csv").write_text(
        "pair_id,method,path_km,frechet_km,mean_freq,n_expanded\n2,astar,101.6,2.5801,0.5131,1239\n3,astar,1,1,1,1\n"
    )
    paths = {k: str(tmp_path / f) for k, f in
             {"by_group": "g.csv", "sens": "s.csv", "summary": "m.csv", "pairs": "p.csv"}.items()}
    data = bs.apply_full_precision({"holdout_example": {"id": 2, "m": {}, "routes": {"astar": []}}}, paths)
    assert data["holdout_by_group"][0]["frechet_km_median"] == 1.66484
    assert data["holdout_example"]["m"]["astar"] == {"path": 101.6, "fr": 2.5801, "freq": 0.5131, "exp": 1239}
    assert data["summary"][0]["frechet_km_median"] == 2.7489
    with pytest.raises(SystemExit, match="no row"):
        two = {"holdout_example": {"id": 2, "m": {}, "routes": {"astar": [], "astar_freq": []}}}
        bs.apply_full_precision(two, paths)


def _claim_data(sn_freq=3.2, west_freq=2.3, all_dir=0.83):
    def r(g, m, v):
        return {"group": g, "method": m, "frechet_km_median": v,
                "path_km_median": 100.0 * (1.012 if m == "astar_freq_dir" else 1.0)}
    rows = []
    for g, a, f, d in (("S->N", 2.9, sn_freq, 0.6), ("N->S", 2.6, 2.3, 0.7), ("WEST", 3.7, west_freq, 1.6),
                       ("ALL", 2.75, 2.79, all_dir)):
        rows += [r(g, "astar", a), r(g, "astar_freq", f), r(g, "astar_freq_dir", d)]
    sens = [{"group": "ALL", "alpha_dir": a, "frechet_km_median": v}
            for a, v in ((0.0, 2.79), (0.5, 1.04), (1.0, 0.84), (2.0, 0.84), (4.0, 0.85))]
    return {"holdout_by_group": rows, "holdout_sens": sens}


def test_check_claims_pass_and_fail():
    bs.check_claims(_claim_data())
    with pytest.raises(SystemExit, match="s-freq"):
        bs.check_claims(_claim_data(sn_freq=2.0))       # S->N no longer worse
    with pytest.raises(SystemExit, match="s-freq"):
        bs.check_claims(_claim_data(west_freq=4.0))     # WEST worse too
    with pytest.raises(SystemExit, match="s-result"):
        bs.check_claims(_claim_data(all_dir=2.0))       # drop no longer ~70 %


def test_check_claims_missing_path_and_sens():
    data = _claim_data()
    for r in data["holdout_by_group"]:
        if r["group"] == "ALL" and r["method"] == "astar":
            r["path_km_median"] = None
    with pytest.raises(SystemExit, match="path_km_median missing"):
        bs.check_claims(data)
    flat = _claim_data()
    flat["holdout_sens"][-1]["frechet_km_median"] = 1.5
    with pytest.raises(SystemExit, match="s-sens"):
        bs.check_claims(flat)
    nodrop = _claim_data()
    nodrop["holdout_sens"][1]["frechet_km_median"] = 2.7
    with pytest.raises(SystemExit, match="s-sens"):
        bs.check_claims(nodrop)


def test_check_claims_path_length():
    data = _claim_data()
    for r in data["holdout_by_group"]:
        if r["group"] == "ALL" and r["method"] == "astar_freq_dir":
            r["path_km_median"] = 130.0
    with pytest.raises(SystemExit, match="s-concl"):
        bs.check_claims(data)


@pytest.mark.skipif(shutil.which("node") is None or not (ROOT / "presentation/vendor/katex-0.16.22").exists(),
                    reason="needs node and vendored katex")
def test_render_katex_inline():
    html = bs.render_katex(ROOT / "presentation/vendor/katex-0.16.22", r"\alpha_f", False)
    assert "katex" in html


def test_all_data_num_paths_resolve(tmp_path):
    """Every data-num path in slides.html resolves against data.json/config (node resolver smoke test)."""
    if shutil.which("node") is None or not (ROOT / "presentation/data.json").exists():
        pytest.skip("needs node and presentation/data.json")
    html = (ROOT / "presentation/slides.html").read_text()
    paths = sorted(set(re.findall(r'data-num="([^"]+)"', html)))
    js = (ROOT / "presentation/slides.js").read_text()
    resolver = js[js.index("const H = ") : js.index("function fillNumbers")]
    cfg = bs.load_config(ROOT)
    cfg.pop("_paths")
    script = tmp_path / "check.js"
    script.write_text(
        f"const fs=require('fs');const CFG={json.dumps(cfg)};"
        f"const DATA=JSON.parse(fs.readFileSync({json.dumps(str(ROOT / 'presentation/data.json'))}));"
        f"{resolver}"
        f"const bad=[];for(const p of {json.dumps(paths)}){{try{{const v=resolve(p);"
        "if(v===undefined||v===null||Number.isNaN(v))bad.push(p)}catch(e){bad.push(p)}}"
        "console.log(JSON.stringify(bad))"
    )
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == []


def test_deck_structure_matches_current_slides():
    """slides.html has the current section ids (dividers, s-frechet) and no removed appendix slides."""
    html = (ROOT / "presentation/slides.html").read_text()
    ids = re.findall(r'<section id="([^"]+)"', html)
    assert len(ids) == len(set(ids))
    for sid in ("s-title", "d-giris", "d-lit", "d-metod", "d-bulgu", "d-sonuc", "s-funnel", "s-cost",
                "anim-astar", "s-frechet", "s-split", "anim-routes", "s-result", "s-freq", "s-sens",
                "s-concl", "s-limits", "s-refs", "s-thanks"):
        assert sid in ids, sid
    for gone in ("s-appendix", "a-leak", "a-water", "a-frechet"):
        assert gone not in ids, gone
    assert not hasattr(bs, "FUNNEL_FIG")
    for sid in ("s-contrib", "s-thanks"):
        section = html[html.index(f'<section id="{sid}"'):]
        section = section[: section.index("</section>")]
        assert 'href="https://github.com/eneshasil/ais-seminar"' in section, sid
