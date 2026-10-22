"""Tests for src.ingest using synthetic DMA data (no network, no real data)."""

import csv
import http.client
import io
import os
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src import config, ingest
from tests.conftest import DMA_COLUMNS

STD_COLUMNS = list(config.COLUMN_ALIASES)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    raw, clean, log = tmp_path / "raw", tmp_path / "clean", tmp_path / "tables" / "ingest_log.csv"
    raw.mkdir()
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(config, "CLEAN_DIR", clean)
    monkeypatch.setattr(config, "INGEST_LOG", log)
    return raw, clean, log


def _no_download(*_a, **_k):
    raise AssertionError("download must not be called")


def _make_zip(df: pd.DataFrame, path) -> None:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{path.stem}.csv", buf.getvalue())


def _read(day: date) -> pd.DataFrame:
    return pd.read_parquet(config.CLEAN_DIR / f"date={day}" / "part.parquet")


def _row(template: pd.Series, **changes) -> dict:
    d = template.to_dict()
    d.update(changes)
    return d


def test_normalize_name():
    assert ingest.normalize_name("# Timestamp") == "timestamp"
    assert ingest.normalize_name("Type of mobile") == "typeofmobile"


def test_build_rename_dma_header():
    rename = ingest.build_rename(DMA_COLUMNS)
    assert rename["Timestamp"] == "timestamp"
    assert rename["Type of mobile"] == "mobile_type"
    assert rename["Latitude"] == "lat"
    assert rename["Navigational status"] == "nav_status"
    assert set(rename.values()) == set(STD_COLUMNS)
    assert ingest.build_rename(["# Timestamp", "MMSI"]) == {"# Timestamp": "timestamp", "MMSI": "mmsi"}


def test_extract_csv(tmp_path, synthetic_dma_df):
    zpath = tmp_path / "aisdk-2026-10-19.zip"
    _make_zip(synthetic_dma_df, zpath)
    out = ingest.extract_csv(zpath, tmp_path / "out")
    assert out.name == "aisdk-2026-10-19.csv"
    assert len(pd.read_csv(out)) == len(synthetic_dma_df)


def test_extract_csv_rejects_zip_without_csv(tmp_path):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("readme.txt", "x")
    with pytest.raises(ValueError):
        ingest.extract_csv(zpath, tmp_path / "out")


def test_ingest_csv_missing_required_column(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Foo,Bar\n1,2\n")
    with pytest.raises(ValueError, match="eslenemedi"):
        ingest.ingest_csv(p, tmp_path / "o.parquet")


def test_process_day_end_to_end(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    raw, _, log = dirs
    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    day = config.END_DATE
    zpath = tmp_path / f"aisdk-{day}.zip"
    _make_zip(synthetic_dma_df, zpath)

    row = ingest.process_day(day, zpath)
    ingest.update_log(row)

    assert row["status"] == "ok"
    assert (row["raw_rows"], row["kept_rows"], row["n_ships"]) == (200, 196, 3)
    assert row["bad_rows"] == 0
    df = _read(day)
    assert list(df.columns) == STD_COLUMNS
    assert len(df) == 196
    assert df["lat"].between(config.LAT_MIN, config.LAT_MAX).all()
    assert df["lon"].between(config.LON_MIN, config.LON_MAX).all()
    assert not (df["lat"] == config.INVALID_LAT).any()
    assert not (df["heading"] == config.INVALID_HEADING).any()
    assert df["heading"].isna().any()
    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert list(raw.iterdir()) == []
    assert zpath.exists()
    with open(log, newline="") as f:
        logged = list(csv.DictReader(f))
    assert len(logged) == 1
    assert (logged[0]["status"], logged[0]["raw_rows"], logged[0]["kept_rows"]) == ("ok", "200", "196")
    assert logged[0]["n_ships"] == "3"


def test_process_day_csv_input_kept(dirs, synthetic_dma_csv, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    row = ingest.process_day(config.END_DATE, synthetic_dma_csv)
    assert row["kept_rows"] == 196
    assert synthetic_dma_csv.exists()


def test_filters_and_decimal_comma(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    t = synthetic_dma_df.iloc[0]
    extra = [
        _row(t, MMSI="219000001", Latitude="56.5", Longitude="10.9"),  # bbox disi
        _row(t, MMSI="219000001", Latitude="55.3", Longitude="12.5"),  # bbox disi
        _row(t, MMSI="219000001", **{"Type of mobile": "Class B"}),
        _row(t, MMSI="21900001"),  # 8 hane
        _row(t, MMSI="2190000011"),  # 10 hane
        _row(t, MMSI="777000001", Latitude="55,3", Longitude="10,9"),  # tirnakli ondalik virgul
        _row(t, MMSI="777000002", Timestamp="not a date"),
    ]
    df = pd.concat([synthetic_dma_df, pd.DataFrame(extra)], ignore_index=True)
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(df, zpath)

    row = ingest.process_day(config.END_DATE, zpath)
    out = _read(config.END_DATE)
    # pandas'in tirnakladigi "55,3" tek alan olarak okunur, ondalik virgul 55.3 olur
    assert row["raw_rows"] == 207 and row["bad_rows"] == 0
    assert row["kept_rows"] == 197
    assert set(out["mmsi"]) == {219000001, 219000002, 219000003, 777000001}
    comma = out[out["mmsi"] == 777000001].iloc[0]
    assert comma["lat"] == pytest.approx(55.3) and comma["lon"] == pytest.approx(10.9)
    assert set(out["mobile_type"]) == {config.MOBILE_TYPE}
    # Phase 2 isleri yapilmaz: "Undefined" metni ve tekrarlar korunur
    assert (out["ship_type"] == "Undefined").any()
    assert out.duplicated().any()


def test_second_run_skips(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    _, clean, log = dirs
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(synthetic_dma_df, zpath)
    assert ingest.main(["--file", str(zpath)]) == 0

    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    assert ingest.main(["--file", str(zpath)]) == 0
    assert ingest.process_day(config.END_DATE) is None
    assert ingest.main(["--start", str(config.END_DATE), "--end", str(config.END_DATE)]) == 0
    with open(log, newline="") as f:
        assert len(list(csv.DictReader(f))) == 1
    assert (clean / f"date={config.END_DATE}" / "part.parquet").exists()


def test_download_404_does_not_stop_other_days(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    raw, clean, log = dirs
    day1, day2 = date(2026, 10, 18), date(2026, 10, 19)

    def fake_urlopen(req, timeout=None):
        url = req.full_url
        if day1.isoformat() in url:
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        # ikinci gun icin yerel zip'i servis et
        zpath = tmp_path / "served.zip"
        _make_zip(synthetic_dma_df, zpath)
        data = zpath.read_bytes()

        class Resp(io.BytesIO):
            headers = {"Content-Length": str(len(data))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return Resp(data)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert ingest.main(["--start", str(day1), "--end", str(day2)]) == 0

    with open(log, newline="") as f:
        logged = {r["date"]: r for r in csv.DictReader(f)}
    assert logged[day1.isoformat()]["status"] == "download_failed"
    assert logged[day2.isoformat()]["status"] == "ok"
    assert not (clean / f"date={day1}").exists()
    assert (clean / f"date={day2}" / "part.parquet").exists()
    assert list(raw.iterdir()) == []  # ne .part ne zip ne csv


def test_download_error_on_urlerror(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(ingest.DownloadError):
        ingest.download("http://example.invalid/aisdk-2026-10-19.zip", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_skips_existing(tmp_path, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    f = tmp_path / "aisdk-2026-10-19.zip"
    with zipfile.ZipFile(f, "w") as zf:
        zf.writestr("a.csv", "x")
    assert ingest.download("http://example.invalid/aisdk-2026-10-19.zip", tmp_path) == f


def test_error_status_cleans_raw(dirs, tmp_path):
    raw, _, _ = dirs
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("a.csv", "Foo,Bar\n1,2\n")  # zorunlu sutunlar yok
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == "error"
    assert list(raw.iterdir()) == []
    assert ingest.main(["--file", str(zpath)]) == 1


def test_all_outside_bbox_is_suspect_empty(dirs, tmp_path, synthetic_dma_df):
    df = synthetic_dma_df.copy()
    df["Latitude"] = "40.0"
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(df, zpath)
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == "suspect_empty" and row["raw_rows"] == 200 and row["kept_rows"] == 0
    assert not (config.CLEAN_DIR / f"date={config.END_DATE}" / "part.parquet").exists()
    assert not list(config.CLEAN_DIR.rglob("*.tmp"))
    assert ingest.main(["--file", str(zpath)]) == 1


def test_unparseable_timestamp_not_cached_and_rerun_reprocesses(dirs, tmp_path, synthetic_dma_df):
    day = config.END_DATE
    bad = synthetic_dma_df.copy()
    bad["Timestamp"] = "2026-10-19T08:00:00"  # beklenmeyen format
    zpath = tmp_path / f"aisdk-{day}.zip"
    _make_zip(bad, zpath)
    row = ingest.process_day(day, zpath)
    assert row["status"] == "suspect_empty"
    assert not (config.CLEAN_DIR / f"date={day}" / "part.parquet").exists()

    _make_zip(synthetic_dma_df, zpath)  # duzeltilmis dosya
    row = ingest.process_day(day, zpath)
    assert row["status"] == "ok" and row["kept_rows"] == 196


def test_empty_raw_not_cached(dirs, tmp_path, synthetic_dma_df):
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(synthetic_dma_df.iloc[0:0], zpath)  # sadece baslik
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == "empty_raw" and row["raw_rows"] == 0
    assert not (config.CLEAN_DIR / f"date={config.END_DATE}" / "part.parquet").exists()


def test_malformed_rows_exact_counts(dirs, tmp_path, synthetic_dma_df):
    buf = io.StringIO()
    synthetic_dma_df.to_csv(buf, index=False)
    lines = buf.getvalue().splitlines()
    inval = f"{config.INVALID_LAT:.6f}"
    good = next(ln for ln in lines[1:] if inval not in ln)
    name_idx = DMA_COLUMNS.index("Name")
    fields = good.split(",")
    fields[name_idx] = '"BAD NAME'  # tirnakla baslayan alan: satirlar yutulmamali
    stray = ",".join(fields)
    lines.insert(50, ",".join(["x"] * (len(DMA_COLUMNS) + 5)))  # fazla alan -> bad
    lines.insert(100, "a,b,c")  # eksik alan -> bad
    lines.insert(150, stray)  # gecerli sayida alan -> okunur
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(f"{zpath.stem}.csv", "\n".join(lines) + "\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == "ok"
    assert row["bad_rows"] == 2
    assert row["raw_rows"] == 201  # 200 + stray satir, bozuk 2 satir haric
    assert row["physical_lines"] == 203
    assert row["kept_rows"] == 197  # 196 + stray
    out = _read(config.END_DATE)
    assert (out["name"] == '"BAD NAME').sum() == 1


def _csv_lines(df: pd.DataFrame) -> list[str]:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().splitlines()


def _zip_text(path, text: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"{path.stem}.csv", text)


def test_comma_in_name_with_empty_tail_is_bad_not_kept(dirs, tmp_path, synthetic_dma_df):
    lines = _csv_lines(synthetic_dma_df)
    inval = f"{config.INVALID_LAT:.6f}"
    good = next(ln for ln in lines[1:] if inval not in ln)
    fields = good.split(",")
    assert fields[-4:] == [""] * 4  # bos Size A-D kuyrugu
    fields[DMA_COLUMNS.index("Name")] = "ACME, LTD"  # fazladan virgul -> 27 alan
    lines.insert(30, ",".join(fields))
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _zip_text(zpath, "\n".join(lines) + "\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == "ok"
    assert (row["raw_rows"], row["bad_rows"], row["kept_rows"]) == (200, 1, 196)
    assert not _read(config.END_DATE)["name"].isin(["ACME", "ACME, LTD"]).any()


def test_quoted_fields_rfc4180(dirs, tmp_path, synthetic_dma_df):
    lines = _csv_lines(synthetic_dma_df)
    inval = f"{config.INVALID_LAT:.6f}"
    good = next(ln for ln in lines[1:] if inval not in ln)
    idx = {c: DMA_COLUMNS.index(c) for c in ("MMSI", "Name", "Ship type", "Destination")}

    def make(mmsi, name, dest="", ship="Tanker"):
        f = good.split(",")
        f[idx["MMSI"]], f[idx["Name"]], f[idx["Ship type"]], f[idx["Destination"]] = mmsi, name, ship, dest
        return ",".join(f)

    new = [
        make("888000001", '"ACME, LTD"'),  # virgullu ad, bos kuyruk
        make("888000002", "PLAIN", '"KOCAELE,TURKEY"'),  # virgullu destination
        make("888000003", '"FOO"'),  # virgulsuz tirnakli alan
        make("888000004", '"SAY ""HI"""'),  # "" kacisi
        make("888000005", "ACME, LTD"),  # tirnaksiz fazladan virgul -> bad
    ]
    lines[10:10] = new
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _zip_text(zpath, "\n".join(lines) + "\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert (row["status"], row["raw_rows"], row["bad_rows"], row["kept_rows"]) == ("ok", 204, 1, 200)
    out = _read(config.END_DATE).set_index("mmsi")
    assert out.loc[888000001, "name"] == "ACME, LTD"
    assert out.loc[888000001, "ship_type"] == "Tanker"
    assert out.loc[888000002, "name"] == "PLAIN"
    assert out.loc[888000003, "name"] == "FOO"
    assert out.loc[888000004, "name"] == 'SAY "HI"'
    assert 888000005 not in out.index


def test_quote_edge_cases_exact(tmp_path):
    head = "Timestamp,Type of mobile,MMSI,Latitude,Longitude,Name,Note\n"
    pre = "19/10/2026 08:00:00,Class A,"

    def row(mmsi, name, note="n"):
        return f"{pre}{mmsi},55.3,10.9,{name},{note}\n"

    rows = [
        row(300000001, '"x"'),  # normal tirnakli
        row(300000002, '"b"c'),  # kapanis tirnagindan sonra cop -> bad
        row(300000003, '""'),  # bos tirnakli alan -> NULL
        row(300000004, 'a"b'),  # alan ortasinda tirnak -> aynen kalir
        row(300000005, '"b,c"', "n5"),  # tirnakli virgul, sonraki sutun yerinde
        ',Class A,300000006,55.3,10.9,"x",n\n',  # bastaki bos alan -> bad (guvenli)
        row(300000007, '"b"x"y"'),  # -> bad
    ]
    csv_path = tmp_path / "q.csv"
    csv_path.write_text(head + "".join(rows))
    out_path = tmp_path / "q.parquet"
    stats = ingest.ingest_csv(csv_path, out_path)
    assert (stats["raw_rows"], stats["bad_rows"], stats["kept_rows"]) == (4, 3, 4)
    df = pd.read_parquet(out_path).set_index("mmsi")
    assert df.loc[300000001, "name"] == "x"
    assert pd.isna(df.loc[300000003, "name"])
    assert df.loc[300000004, "name"] == 'a"b'
    assert df.loc[300000005, "name"] == "b,c"
    assert set(df.index) == {300000001, 300000003, 300000004, 300000005}


def test_quoted_destination_keeps_later_columns(dirs, tmp_path, synthetic_dma_df):
    lines = _csv_lines(synthetic_dma_df)
    inval = f"{config.INVALID_LAT:.6f}"
    good = next(ln for ln in lines[1:] if inval not in ln)
    f = good.split(",")
    f[DMA_COLUMNS.index("MMSI")] = "888000009"
    f[DMA_COLUMNS.index("Ship type")] = "Passenger"
    f[DMA_COLUMNS.index("Destination")] = '"KOCAELE,TURKEY"'
    f[DMA_COLUMNS.index("Length")] = "123"
    f[DMA_COLUMNS.index("Draught")] = "6.5"
    lines.insert(5, ",".join(f))
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _zip_text(zpath, "\n".join(lines) + "\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert (row["raw_rows"], row["bad_rows"], row["kept_rows"]) == (201, 0, 197)
    r = _read(config.END_DATE).set_index("mmsi").loc[888000009]
    assert r["ship_type"] == "Passenger" and r["length"] == 123 and r["draught"] == 6.5


def test_failed_force_keeps_old_parquet_and_log(dirs, tmp_path, synthetic_dma_df):
    _, clean, log = dirs
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(synthetic_dma_df, zpath)
    assert ingest.main(["--file", str(zpath)]) == 0
    part = clean / f"date={config.END_DATE}" / "part.parquet"
    old_bytes, old_log = part.read_bytes(), log.read_text()

    bad = synthetic_dma_df.copy()
    bad["Timestamp"] = "garbage"
    _make_zip(bad, zpath)
    assert ingest.main(["--file", str(zpath), "--force"]) == 1
    assert part.read_bytes() == old_bytes
    assert log.read_text() == old_log


def test_force_reprocesses_and_replaces(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    _, clean, log = dirs
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(synthetic_dma_df, zpath)
    assert ingest.main(["--file", str(zpath)]) == 0
    monkeypatch.setattr(urllib.request, "urlopen", _no_download)
    part = clean / f"date={config.END_DATE}" / "part.parquet"
    part.write_bytes(b"stale")
    assert ingest.process_day(config.END_DATE, zpath) is None  # force yok -> atlanir
    assert part.read_bytes() == b"stale"
    assert ingest.main(["--file", str(zpath), "--force"]) == 0
    assert len(_read(config.END_DATE)) == 196
    assert not list(part.parent.glob("*.tmp"))
    with open(log, newline="") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_crlf_file(dirs, tmp_path, synthetic_dma_df):
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _zip_text(zpath, "\r\n".join(_csv_lines(synthetic_dma_df)) + "\r\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert (row["status"], row["raw_rows"], row["bad_rows"], row["kept_rows"]) == ("ok", 200, 0, 196)
    out = _read(config.END_DATE)
    assert not out["draught"].isna().all()
    assert not out["mobile_type"].str.contains("\r").any()


def test_blank_line_mid_file_ignored(dirs, tmp_path, synthetic_dma_df):
    lines = _csv_lines(synthetic_dma_df)
    lines.insert(40, "")
    lines.insert(90, "")
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _zip_text(zpath, "\n".join(lines) + "\n")
    row = ingest.process_day(config.END_DATE, zpath)
    assert (row["status"], row["raw_rows"], row["bad_rows"], row["kept_rows"]) == ("ok", 200, 0, 196)


def test_header_with_bom_and_hash(tmp_path):
    p = tmp_path / "h.csv"
    p.write_bytes("\ufeff# Timestamp,MMSI\r\n1,2\r\n".encode())
    assert ingest._read_header(p) == ["# Timestamp", "MMSI"]


@pytest.mark.parametrize(("n_good", "expected"), [(80, "suspect_empty"), (120, "ok")])
def test_timestamp_parse_rate_threshold(dirs, tmp_path, synthetic_dma_df, n_good, expected):
    df = synthetic_dma_df.copy()
    df.loc[df.index[n_good:], "Timestamp"] = "garbage"
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(df, zpath)
    row = ingest.process_day(config.END_DATE, zpath)
    assert row["status"] == expected
    assert (config.CLEAN_DIR / f"date={config.END_DATE}" / "part.parquet").exists() == (expected == "ok")


def test_local_write_oserror_is_error_not_download_failed(dirs, monkeypatch):
    class Resp(io.BytesIO):
        headers = {"Content-Length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FullDisk:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def write(self, _buf):
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Resp(b"abc"))
    monkeypatch.setattr(ingest, "open", lambda *a, **k: FullDisk(), raising=False)
    row = ingest.process_day(config.END_DATE)
    assert row["status"] == "error"
    assert list(dirs[0].iterdir()) == []


def test_heading_511_in_input_becomes_null(dirs, tmp_path, synthetic_dma_df):
    assert (synthetic_dma_df["Heading"] == str(config.INVALID_HEADING)).any()
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(synthetic_dma_df, zpath)
    ingest.process_day(config.END_DATE, zpath)
    df = _read(config.END_DATE)
    valid_in = synthetic_dma_df["Latitude"] != f"{config.INVALID_LAT:.6f}"
    expected_null = ((synthetic_dma_df["Heading"] == "511") & valid_in).sum()
    assert expected_null > 0
    assert df["heading"].isna().sum() == expected_null
    assert not (df["heading"] == config.INVALID_HEADING).any()


def test_bbox_boundaries_inclusive_and_nan_is_null(dirs, tmp_path, synthetic_dma_df):
    t = synthetic_dma_df.iloc[0]
    extra = [
        _row(t, MMSI="555000001", Latitude=str(config.LAT_MIN), Longitude=str(config.LON_MIN)),
        _row(t, MMSI="555000002", Latitude=str(config.LAT_MAX), Longitude=str(config.LON_MAX)),
        _row(t, MMSI="555000003", SOG="nan", COG="inf", **{"Type of mobile": " Class A "}),
    ]
    df = pd.concat([synthetic_dma_df, pd.DataFrame(extra)], ignore_index=True)
    zpath = tmp_path / f"aisdk-{config.END_DATE}.zip"
    _make_zip(df, zpath)
    ingest.process_day(config.END_DATE, zpath)
    out = _read(config.END_DATE)
    assert {555000001, 555000002, 555000003} <= set(out["mmsi"])
    nan_row = out[out["mmsi"] == 555000003].iloc[0]
    assert pd.isna(nan_row["sog"]) and pd.isna(nan_row["cog"])


def test_corrupt_leftover_zip_is_redownloaded(dirs, tmp_path, synthetic_dma_df, monkeypatch):
    raw, _, _ = dirs
    day = config.END_DATE
    (raw / f"aisdk-{day}.zip").write_bytes(b"truncated garbage")
    good = tmp_path / "good.zip"
    _make_zip(synthetic_dma_df, good)
    data = good.read_bytes()
    calls = []

    class Resp(io.BytesIO):
        headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake(req, timeout=None):
        calls.append(req.full_url)
        return Resp(data)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    row = ingest.process_day(day)
    assert calls and row["status"] == "ok" and row["kept_rows"] == 196
    assert list(raw.iterdir()) == []


def test_truncated_download_and_incomplete_read(tmp_path, monkeypatch):
    class Short(io.BytesIO):
        headers = {"Content-Length": "100"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Short(b"abc"))
    with pytest.raises(ingest.DownloadError):
        ingest.download("http://example.invalid/aisdk-2026-10-19.zip", tmp_path)

    def boom(*_a, **_k):
        raise http.client.IncompleteRead(b"x")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(ingest.DownloadError):
        ingest.download("http://example.invalid/aisdk-2026-10-19.zip", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_main_start_after_end_is_argparse_error(dirs):
    with pytest.raises(SystemExit) as e:
        ingest.main(["--start", "2026-10-19", "--end", "2026-10-13"])
    assert e.value.code == 2


def test_update_log_tolerates_old_schema(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("date,status,raw_rows\n2026-10-13,ok,5\n")
    ingest.update_log({"date": "2026-10-14", "status": "ok", "raw_rows": 1, "bad_rows": 2}, log)
    with open(log, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["date"] for r in rows] == ["2026-10-13", "2026-10-14"]
    assert rows[0]["bad_rows"] == "" and rows[1]["bad_rows"] == "2"


def test_update_log_upsert_sorted(tmp_path):
    log = tmp_path / "log.csv"
    base = {"status": "ok", "raw_rows": 1, "kept_rows": 1, "n_ships": 1, "seconds": 0.1}
    ingest.update_log({"date": "2026-10-14", **base}, log)
    ingest.update_log({"date": "2026-10-13", **base}, log)
    ingest.update_log({"date": "2026-10-14", **{**base, "status": "error"}}, log)
    with open(log, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["date"] for r in rows] == ["2026-10-13", "2026-10-14"]
    assert rows[1]["status"] == "error"


def test_day_from_filename():
    assert ingest._day_from_filename(Path("x/aisdk-2026-10-19.zip")) == date(2026, 10, 19)
    with pytest.raises(ValueError):
        ingest._day_from_filename(Path("foo.zip"))


def test_daterange():
    days = list(ingest._daterange(config.START_DATE, config.END_DATE))
    assert len(days) == 7 and days[1] - days[0] == timedelta(days=1)


@pytest.mark.slow
def test_real_csv_ingest(tmp_path):
    real = os.environ.get("AIS_REAL_CSV")
    if not real or not Path(real).exists():
        pytest.skip("AIS_REAL_CSV not set")
    stats = ingest.ingest_csv(Path(real), tmp_path / "part.parquet")
    print(stats)
    assert stats["bad_rows"] / max(stats["raw_rows"], 1) < 0.001
    assert stats["kept_rows"] > 0


@pytest.mark.slow
def test_real_clean_parquet():
    path = config.CLEAN_DIR / f"date={config.END_DATE}" / "part.parquet"
    if not path.exists():
        pytest.skip("real data not ingested")
    # hive_partitioning=false: aksi halde DuckDB klasör adından fazladan 'date' sütunu ekler
    df = duckdb.sql(f"SELECT * FROM read_parquet('{path}', hive_partitioning=false)").df()
    assert len(df) > 0
    assert list(df.columns) == STD_COLUMNS
    assert df["lat"].between(config.LAT_MIN, config.LAT_MAX).all()
    assert df["lon"].between(config.LON_MIN, config.LON_MAX).all()
    assert not (df["lat"] == config.INVALID_LAT).any()
