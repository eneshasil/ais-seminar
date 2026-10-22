"""Phase 1: DMA gunluk AIS ZIP indir -> DuckDB ile bbox'a kes -> Parquet yaz -> ham dosyalari sil.

Raw CSV is never loaded into memory (or pandas); all heavy work is done by DuckDB.
Units: lat/lon in degrees (WGS84), sog in knots, cog/heading in degrees, durations in seconds.
"""

import argparse
import csv
import http.client
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import duckdb

from src import config


class DownloadError(Exception):
    """Raised when a daily file cannot be downloaded (HTTP error, network error)."""


def normalize_name(col: str) -> str:
    """Lowercase and strip non-alphanumerics, e.g. '# Timestamp' -> 'timestamp'."""
    return re.sub(r"[^a-z0-9]", "", str(col).lower())


def build_rename(columns) -> dict[str, str]:
    """Map source column names to standard names (config.COLUMN_ALIASES); first match wins."""
    rename: dict[str, str] = {}
    used: set[str] = set()
    for col in columns:
        norm = normalize_name(col)
        for std, candidates in config.COLUMN_ALIASES.items():
            if std not in used and norm in candidates:
                rename[col] = std
                used.add(std)
                break
    return rename


def download(url: str, dest_dir: Path) -> Path:
    """Download url into dest_dir via a .part file.

    An existing file is reused only if it is a valid ZIP; otherwise it is re-downloaded.
    The final size is checked against Content-Length. Any HTTP/network failure -> DownloadError.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / url.rsplit("/", 1)[1]
    if dest.exists() and dest.stat().st_size > 0:
        if zipfile.is_zipfile(dest):
            print(f"Zaten var, indirme atlandi: {dest}")
            return dest
        print(f"Bozuk/eksik dosya silindi, yeniden indirilecek: {dest}")
        dest.unlink()
    print(f"Indiriliyor: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": config.DOWNLOAD_USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=config.DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as f:
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            done = 0
            next_report = config.DOWNLOAD_PROGRESS_BYTES
            while True:
                buf = resp.read(config.DOWNLOAD_BLOCK_BYTES)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if done >= next_report:
                    total = f" / {total_bytes / 1e6:,.0f} MB" if total_bytes else ""
                    print(f"  {done / 1e6:,.0f} MB{total}")
                    next_report += config.DOWNLOAD_PROGRESS_BYTES
        if total_bytes and done != total_bytes:
            raise DownloadError(f"Eksik indirme ({done} / {total_bytes} bayt): {url}")
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"HTTP {e.code}: {url}") from e
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as e:
        tmp.unlink(missing_ok=True)
        raise DownloadError(f"Baglanti hatasi ({e!r}): {url}") from e
    except OSError:  # yerel yazma hatasi (disk dolu vb.) -> DownloadError degil, "error"
        tmp.unlink(missing_ok=True)
        raise
    except DownloadError:
        tmp.unlink(missing_ok=True)
        raise
    tmp.rename(dest)
    print(f"Indirildi: {dest} ({dest.stat().st_size / 1e6:,.0f} MB)")
    return dest


def extract_csv(zip_path: Path, dest_dir: Path) -> Path:
    """Stream-copy the single .csv member of zip_path into dest_dir; returns the CSV path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"ZIP icinde tam olarak 1 CSV bekleniyordu, bulunan: {members}")
        out = dest_dir / Path(members[0]).name  # yalnizca dosya adi (zip-slip korumasi)
        part = out.with_name(out.name + ".part")
        try:
            with zf.open(members[0]) as src, open(part, "wb") as dst:
                shutil.copyfileobj(src, dst)
            part.replace(out)
        finally:
            part.unlink(missing_ok=True)
    return out


def _sql_str(value: str) -> str:
    """Single-quoted SQL string literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _sql_ident(name: str) -> str:
    """Double-quoted SQL identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def _std_expr(std: str, source_col: str | None) -> str:
    """SQL expression producing the typed standard column from the all-varchar source column."""
    if std == "timestamp":
        if source_col is None:
            return "CAST(NULL AS TIMESTAMP)"
        return f"try_strptime({_sql_ident(source_col)}, {_sql_str(config.DMA_TIMESTAMP_FORMAT)})"
    if std in config.BIGINT_COLS:
        if source_col is None:
            return "CAST(NULL AS BIGINT)"
        return f"TRY_CAST({_sql_ident(source_col)} AS BIGINT)"
    if std in config.DOUBLE_COLS:
        if source_col is None:
            return "CAST(NULL AS DOUBLE)"
        # Ondalik virgul guvenli: "55,3" -> 55.3
        cast = f"TRY_CAST(replace({_sql_ident(source_col)}, ',', '.') AS DOUBLE)"
        expr = f"CASE WHEN isfinite({cast}) THEN {cast} END"  # 'nan'/'inf' -> NULL
        if std == "heading":
            return f"NULLIF({expr}, {config.INVALID_HEADING})"
        return expr
    if source_col is None:
        return "CAST(NULL AS VARCHAR)"
    return _sql_ident(source_col)


def _read_header(csv_path: Path) -> list[str]:
    """First line of the CSV only (UTF-8 BOM tolerated), split on commas; DMA CSV is unquoted."""
    with open(csv_path, encoding="utf-8-sig", errors="replace", newline="") as f:
        line = f.readline().rstrip("\r\n")
    return [c.strip() for c in line.split(",")] if line else []


# Quote-aware CSV field splitter: quoted field ("" escapes a quote) or plain field
_QUOTED_SPLIT_REGEX = r'(?:^|,)("(?:[^"]|"")*"|[^,]*)'


def _lines_source(csv_path: Path) -> str:
    """read_csv exposing every data line as ONE VARCHAR column (delimiter never occurs, no CSV quoting).

    The header line is skipped. Splitting is done in SQL so field counts can be checked strictly.
    """
    return (
        f"read_csv({_sql_str(str(csv_path))}, columns={{'line': 'VARCHAR'}}, auto_detect=false, "
        "delim='\\x01', quote='', escape='', header=true, "
        f"encoding='{config.CSV_ENCODING}', max_line_size={config.MAX_LINE_SIZE_BYTES})"
    )


def ingest_csv(csv_path: Path, out_path: Path) -> dict:
    """Slice one raw DMA CSV to the Great Belt bbox and write Parquet (DuckDB only).

    Every line is read as one string and split in SQL. DMA quotes fields containing commas
    (RFC 4180 style, "" escapes a quote): lines without '"' are split on ','; lines with '"' use
    a quote-aware regex split and each quoted field is unquoted. Only lines with exactly
    len(header) fields are good; others are bad_rows (never padded or truncated).
    Blank lines are ignored; a trailing CR (CRLF files) is stripped.

    Keeps Class A, 9-digit MMSI, valid timestamp and lat/lon (degrees) inside config bbox.
    No dedupe or ship-type filtering here (Phase 2), so n_ships is counted before dedupe.

    Returns raw_rows (good lines), kept_rows, n_ships, bad_rows, physical_lines (all lines
    including blank) and status. The Parquet is written only when status == "ok". "empty_raw"
    (no good rows) and "suspect_empty" (nothing kept, or timestamp parse rate below
    config.MIN_TIMESTAMP_PARSE_RATE) write nothing so the day is retried later. Note a genuinely
    empty bbox day is therefore also reported suspect_empty and retried.
    """
    header = _read_header(csv_path)
    n_cols = len(header)
    rename = build_rename(header)
    by_std = {std: col for col, std in rename.items()}
    missing = [c for c in config.REQUIRED_COLS if c not in by_std]
    if missing:
        raise ValueError(f"Zorunlu sutunlar eslenemedi: {missing}. Dosyadaki sutunlar: {header}")

    fields = ", ".join(f"nullif(p[{i + 1}], '') AS {_sql_ident(c)}" for i, c in enumerate(header))
    select_list = ", ".join(f"{_std_expr(std, by_std.get(std))} AS {std}" for std in config.COLUMN_ALIASES)
    where = " AND ".join(
        [
            f"trim(mobile_type) = {_sql_str(config.MOBILE_TYPE)}",
            f"mmsi BETWEEN {config.MMSI_MIN} AND {config.MMSI_MAX}",
            "timestamp IS NOT NULL",
            "lat IS NOT NULL",
            "lon IS NOT NULL",
            f"lat <> {config.INVALID_LAT!r}",
            f"lon <> {config.INVALID_LON!r}",
            f"lat BETWEEN {config.LAT_MIN!r} AND {config.LAT_MAX!r}",
            f"lon BETWEEN {config.LON_MIN!r} AND {config.LON_MAX!r}",
        ]
    )
    # Tirnakli satirlarda ham alanlar satirin tamamini tuketmeli (regex onceki eslesmeye bagli degil);
    # tuketmiyorsa bos liste -> alan sayisi tutmaz -> bad_rows
    quoted = "'\"'"  # SQL literal '"'
    unquote = (
        "lambda f: CASE WHEN length(f) >= 2 AND starts_with(f, '\"') AND ends_with(f, '\"') "
        "THEN replace(substr(f, 2, length(f) - 2), '\"\"', '\"') ELSE f END"
    )
    typed = f"""
        SELECT is_blank, is_good, {select_list} FROM (
            SELECT is_blank, (NOT is_blank AND len(p) = {n_cols}) AS is_good, {fields} FROM (
                SELECT is_blank,
                    CASE WHEN has_quote THEN
                        CASE WHEN length(line) =
                                list_sum(list_transform(rf, lambda x: length(x))) + len(rf) - 1
                            THEN list_transform(rf, {unquote}) ELSE [] END
                    ELSE rf END AS p
                FROM (
                    SELECT line = '' AS is_blank, contains(line, {quoted}) AS has_quote, line,
                        CASE WHEN contains(line, {quoted})
                            THEN regexp_extract_all(line, {_sql_str(_QUOTED_SPLIT_REGEX)}, 1)
                            ELSE string_split(line, ',') END AS rf
                    FROM (
                        SELECT rtrim(coalesce(line, ''), chr(13)) AS line FROM {_lines_source(csv_path)}
                    )
                )
            )
        )"""

    con = duckdb.connect()
    try:
        # Gecis 1: tek taramada tum sayilar
        physical, blank, raw_rows, bad_rows, ts_ok, kept_rows, n_ships = con.execute(
            "SELECT count(*), count(*) FILTER (WHERE is_blank), count(*) FILTER (WHERE is_good), "
            "count(*) FILTER (WHERE NOT is_good AND NOT is_blank), "
            "count(timestamp) FILTER (WHERE is_good), "
            f"count(*) FILTER (WHERE is_good AND {where}), "
            f"count(DISTINCT mmsi) FILTER (WHERE is_good AND {where}) FROM ({typed})"
        ).fetchall()[0]
        stats = {
            "raw_rows": int(raw_rows),
            "kept_rows": int(kept_rows),
            "n_ships": int(n_ships),
            "bad_rows": int(bad_rows),
            "physical_lines": int(physical),
            "status": "ok",
        }
        if raw_rows == 0:
            stats["status"] = "empty_raw"
            return stats
        if kept_rows == 0 or ts_ok / raw_rows < config.MIN_TIMESTAMP_PARSE_RATE:
            stats["status"] = "suspect_empty"
            return stats

        # Gecis 2: parquet yaz
        std_cols = ", ".join(config.COLUMN_ALIASES)
        query = f"SELECT {std_cols} FROM ({typed}) WHERE is_good AND {where}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_name(out_path.name + ".tmp")
        try:
            con.execute(f"COPY ({query}) TO {_sql_str(str(tmp))} (FORMAT parquet)")
            tmp.replace(out_path)  # atomik: yarim dosya asla part.parquet olmaz
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        con.close()
    return stats


def _day_from_filename(path: Path) -> date:
    """Parse YYYY-MM-DD from a file name like aisdk-2026-10-19.zip."""
    m = re.search(config.DMA_FILENAME_REGEX, path.name)
    if not m:
        raise ValueError(f"Dosya adindan tarih okunamadi (aisdk-YYYY-MM-DD bekleniyor): {path.name}")
    return date.fromisoformat(m.group(1))


def process_day(day: date, file: Path | None = None, force: bool = False) -> dict | None:
    """Download (or use `file`), slice and write the day's Parquet; returns the log row.

    Returns None if the day's Parquet already exists (skipped, nothing downloaded), unless
    force=True, which reprocesses and atomically replaces the existing Parquet.
    """
    out_path = config.CLEAN_DIR / f"date={day}" / "part.parquet"
    if out_path.exists() and not force:
        print(f"{day}: zaten var, atlandi")
        return None

    t0 = time.monotonic()
    row = {"date": day.isoformat(), "status": "ok", "raw_rows": 0, "kept_rows": 0}
    row.update(n_ships=0, bad_rows=0, physical_lines=0)
    created: list[Path] = []  # sadece pipeline'in urettigi RAW_DIR dosyalari silinir
    try:
        if file is None:
            url = config.DMA_URL.format(date=day.isoformat())
            zip_path = config.RAW_DIR / url.rsplit("/", 1)[1]
            created.append(zip_path)
            created.append(zip_path.with_suffix(zip_path.suffix + ".part"))
            download(url, config.RAW_DIR)
        else:
            zip_path = file
        if zip_path.suffix.lower() == ".zip":
            created.append(config.RAW_DIR / (zip_path.stem + ".csv"))  # beklenen ad (kismi dosya icin)
            csv_path = extract_csv(zip_path, config.RAW_DIR)
            created.append(csv_path)
        else:
            csv_path = zip_path
        stats = ingest_csv(csv_path, out_path)
        row.update(stats)
        if stats["status"] != "ok":
            print(
                f"{day}: UYARI {stats['status']} (ham {stats['raw_rows']:,}, "
                f"tutulan {stats['kept_rows']:,}); parquet yazilmadi"
            )
    except DownloadError as e:
        print(f"{day}: indirilemedi, atlandi ({e})")
        row["status"] = "download_failed"
    except Exception as e:  # noqa: BLE001 - tek gun hatasi digerlerini durdurmasin
        print(f"{day}: HATA ({type(e).__name__}: {e})")
        row["status"] = "error"
    finally:
        for p in created:
            p.unlink(missing_ok=True)
    row["seconds"] = round(time.monotonic() - t0, 1)
    return row


def update_log(row: dict, log_path: Path | None = None) -> None:
    """Upsert `row` by date into the ingest log CSV, sorted by date (no duplicate dates)."""
    log_path = config.INGEST_LOG if log_path is None else log_path
    rows: dict[str, dict] = {}
    if log_path.exists():
        with open(log_path, newline="") as f:
            rows = {r["date"]: r for r in csv.DictReader(f) if r.get("date")}
    rows[str(row["date"])] = {k: row.get(k, "") for k in config.INGEST_LOG_FIELDS}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = log_path.with_name(log_path.name + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=config.INGEST_LOG_FIELDS)
        writer.writeheader()
        writer.writerows({k: rows[d].get(k, "") for k in config.INGEST_LOG_FIELDS} for d in sorted(rows))
    tmp.replace(log_path)


def _daterange(start: date, end: date):
    for i in range((end - start).days + 1):
        yield start + timedelta(days=i)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DMA AIS verisini indir, bbox'a kes, Parquet yaz.")
    ap.add_argument("--start", type=date.fromisoformat, default=config.START_DATE)
    ap.add_argument("--end", type=date.fromisoformat, default=config.END_DATE)
    ap.add_argument("--force", action="store_true", help="Parquet varsa bile gunu yeniden isle")
    ap.add_argument("--file", type=Path, help="Elle indirilmis aisdk-YYYY-MM-DD.zip veya .csv")
    args = ap.parse_args(argv)
    if args.start > args.end:
        ap.error(f"--start ({args.start}) --end ({args.end}) tarihinden sonra olamaz")

    if args.file is not None:
        if not args.file.exists():
            ap.error(f"Dosya bulunamadi: {args.file}")
        try:
            jobs = [(_day_from_filename(args.file), args.file)]
        except ValueError as e:
            ap.error(str(e))
    else:
        jobs = [(d, None) for d in _daterange(args.start, args.end)]

    any_error = False
    for day, file in jobs:
        had_old = (config.CLEAN_DIR / f"date={day}" / "part.parquet").exists()
        row = process_day(day, file, force=args.force)
        if row is None:
            continue
        any_error |= row["status"] in ("error", "empty_raw", "suspect_empty")
        if args.force and had_old and row["status"] != "ok":
            # Basarisiz --force: eski parquet ve eski log satiri korunur
            print(f"{row['date']}: UYARI --force basarisiz ({row['status']}); eski parquet ve log korundu")
            continue
        update_log(row)
        print(
            f"{row['date']}: {row['status']} | ham satir {row['raw_rows']:,} | "
            f"tutulan {row['kept_rows']:,} | hatali satir {row['bad_rows']:,} | "
            f"gemi {row['n_ships']:,} | {row['seconds']} sn"
        )
    return 1 if any_error else 0


if __name__ == "__main__":
    sys.exit(main())
