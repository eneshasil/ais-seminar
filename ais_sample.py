#!/usr/bin/env python3
"""
ais_sample.py  -  Downloads a day’s worth of raw AIS data, converts it to standard columns,
trims it to a specific region if desired, and takes a sample.

Setup (one-time):
    pip install pandas zstandard pyarrow

Sources:
    dma  : Danish Maritime Authority. Daily ZIP file containing a single CSV file.
    noaa : U.S. Marine Cadastre. Daily .csv.zst (approximately 150–300 MB).

Usage examples:
    # 1) First, just look at the columns and the first 10 rows
    python ais_sample.py --source dma --date 2025-03-04 --peek

    # 2) Vessel-based sampling: 5% of vessels, with ALL waypoints for those vessels
    #    (this is the correct method for trajectory analysis)
    python ais_sample.py --source dma --date 2025-03-04 --vessel-frac 0.05

    # 3) Region-based cross-section + row-based random sampling (1% of rows)
    python ais_sample.py --source dma --date 2025-03-04 --bbox storebaelt --row-frac 0.01

    # 4) Using a file you manually downloaded from the browser
    python ais_sample.py --file aisdk-2025-03-04.zip --vessel-frac 0.05

    # 5) Region defined by your own coordinates (lat_min lat_max lon_min lon_max)
    python ais_sample.py --file aisdk-2025-03-04.zip --bbox 55.0 55.7 10.6 11.3

Output: CSV (opens in Excel) and, if available, Parquet files in the data/sample/ folder.
"""

import argparse
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

URLS = {
    # If the DMA address changes: https://www.dma.dk/safety-at-sea/navigational-information/ais-data
    "dma": "http://web.ais.dk/aisdata/aisdk-{date}.zip",
    # NOAA directory list: https://noaaocm.blob.core.windows.net/ais/csv2/csv2024/index.html
    "noaa": "https://noaaocm.blob.core.windows.net/ais/csv2/csv{year}/ais-{date}.csv.zst",
}

# (lat_min, lat_max, lon_min, lon_max) - approximate boxes; narrow them down as needed
BBOX = {
    "marmara": (40.25, 41.10, 26.60, 29.95),
    "izmit": (40.65, 40.80, 29.25, 29.95),
    "storebaelt": (
        54.95,
        55.75,
        10.55,
        11.35,
    ),  # Great Belt: narrow, shallow, with TSS (similar to the Marmara Sea)
    "oresund": (55.35, 56.15, 12.40, 13.05),
    "kattegat": (56.00, 57.75, 10.50, 12.90),
}

# Standard column name -> names that will appear in the sources (lowercase, letters and numbers only)
STD = {
    "timestamp": ["timestamp", "basedatetime", "datetime", "time", "basedatetimeutc"],
    "mmsi": ["mmsi"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "long"],
    "sog": ["sog", "speedoverground"],
    "cog": ["cog", "courseoverground"],
    "heading": ["heading", "trueheading"],
    "nav_status": ["navigationalstatus", "status", "navstatus"],
    "ship_type": ["shiptype", "vesseltype"],
    "length": ["length"],
    "width": ["width"],
    "draught": ["draught", "draft"],
    "name": ["name", "vesselname"],
    "imo": ["imo"],
    "mobile_type": ["typeofmobile", "transceiverclass", "transceiver"],
}
NUMERIC = ["mmsi", "lat", "lon", "sog", "cog", "heading", "length", "width", "draught"]
CHUNK = 500_000


def norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def build_rename(columns) -> dict:
    rename, used = {}, set()
    for col in columns:
        n = norm(col)
        for std, cands in STD.items():
            if std not in used and n in cands:
                rename[col] = std
                used.add(std)
                break
    return rename


def download(source: str, date: str, outdir: Path) -> Path:
    url = URLS[source].format(date=date, year=date[:4])
    outdir.mkdir(parents=True, exist_ok=True)
    dest = outdir / url.rsplit("/", 1)[1]
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Zaten var, indirme atlandı: {dest}")
        return dest
    print(f"İndiriliyor: {url}")
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (ais_sample.py)"}
    )
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done, step = 0, 50 * 1024 * 1024
            nxt = step
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if done >= nxt:
                    pct = f" / {total / 1e6:,.0f} MB" if total else ""
                    print(f"  {done / 1e6:,.0f} MB{pct}")
                    nxt += step
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        sys.exit(
            f"İndirilemedi (HTTP {e.code}). Bu tarih için dosya yok ya da adres değişmiş olabilir.\n"
            f"Dosyayı tarayıcıdan indirip --file ile ver. Denenen adres: {url}"
        )
    except urllib.error.URLError as e:
        tmp.unlink(missing_ok=True)
        sys.exit(
            f"Bağlantı hatası: {e.reason}. İnternet bağlantını ya da adresi kontrol et."
        )
    tmp.rename(dest)
    print(f"İndirildi: {dest} ({dest.stat().st_size / 1e6:,.0f} MB)")
    return dest


def check_zstd(path: Path):
    if str(path).endswith(".zst"):
        try:
            import zstandard  # noqa: F401
        except ImportError:
            sys.exit(
                "Bu dosya .zst sıkıştırmalı. Önce şunu çalıştır: pip install zstandard"
            )


def parse_time(s: pd.Series) -> pd.Series:
    first = s.dropna().astype(str).head(1)
    if not first.empty and re.match(
        r"^\d{2}/\d{2}/\d{4}", first.iloc[0]
    ):  # DMA: 04/03/2025 00:00:00
        return pd.to_datetime(s, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    return pd.to_datetime(s, errors="coerce")


def tidy(chunk: pd.DataFrame, rename: dict) -> pd.DataFrame:
    df = chunk.rename(columns=rename)[list(rename.values())]
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "timestamp" in df:
        df["timestamp"] = parse_time(df["timestamp"])
    return df


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    ok = (
        df["mmsi"].between(100_000_000, 999_999_999)
        & df["lat"].between(-90, 90)
        & df["lon"].between(-180, 180)
    )
    if "timestamp" in df:
        ok &= df["timestamp"].notna()
    return df[ok]


def vessel_mask(mmsi: pd.Series, frac: float, seed: int) -> pd.Series:
    # The same MMSI leads to the same result in every case: all waypoints for the selected vessel are returned.
    h = (mmsi.astype("int64") * 2654435761 + seed) % (2**32)
    return h < int(frac * 2**32)


def main():
    ap = argparse.ArgumentParser(
        description="Ham AIS dosyasından okunur örneklem çıkarır."
    )
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", choices=URLS.keys(), help="İndirilecek kaynak")
    g.add_argument(
        "--file", type=Path, help="Elle indirilmiş dosya (.zip, .csv, .csv.zst, .gz)"
    )
    ap.add_argument("--date", help="YYYY-AA-GG (--source ile gerekli)")
    ap.add_argument(
        "--peek", action="store_true", help="Sadece sütunları ve ilk 10 satırı göster"
    )
    ap.add_argument(
        "--bbox",
        nargs="+",
        help=f"Hazır bölge ({', '.join(BBOX)}) ya da 4 sayı: lat_min lat_max lon_min lon_max",
    )
    ap.add_argument(
        "--vessel-frac", type=float, help="Gemi bazlı örneklem oranı, ör. 0.05"
    )
    ap.add_argument(
        "--row-frac", type=float, help="Satır bazlı rastgele örneklem oranı, ör. 0.01"
    )
    ap.add_argument(
        "--no-clean",
        action="store_true",
        help="Geçersiz MMSI/koordinat temizliğini kapat",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--max-chunks",
        type=int,
        help="Deneme için sadece ilk N parçayı (500 bin satır) oku",
    )
    ap.add_argument("--out", type=Path, default=Path("data/sample"))
    a = ap.parse_args()

    if a.source:
        if not a.date:
            ap.error("--source ile --date de ver (ör. --date 2025-03-04)")
        path = download(a.source, a.date, Path("data/raw"))
    else:
        path = a.file
        if not path.exists():
            sys.exit(f"Dosya bulunamadı: {path}")
    check_zstd(path)

    raw_cols = pd.read_csv(path, nrows=0, compression="infer").columns
    rename = build_rename(raw_cols)
    missing = [c for c in ("mmsi", "lat", "lon") if c not in rename.values()]
    if missing:
        sys.exit(
            f"Zorunlu sütunlar eşlenemedi: {missing}\nDosyadaki sütunlar: {list(raw_cols)}"
        )

    if a.peek:
        head = pd.read_csv(path, nrows=10, compression="infer", low_memory=False)
        print(f"\nDosya: {path}\nHam sütunlar ({len(raw_cols)}):")
        for c in raw_cols:
            print(f"  {c!r:40} -> {rename.get(c, '(kullanılmıyor)')}")
        pd.set_option("display.width", 250, "display.max_columns", 50)
        print("\nİlk 10 satır (standart sütunlarla):")
        print(tidy(head, rename).to_string(index=False))
        return

    bbox = None
    if a.bbox:
        if len(a.bbox) == 1:
            if a.bbox[0] not in BBOX:
                ap.error(
                    f"Bilinmeyen bölge: {a.bbox[0]}. Seçenekler: {', '.join(BBOX)}"
                )
            bbox = BBOX[a.bbox[0]]
        elif len(a.bbox) == 4:
            bbox = tuple(float(x) for x in a.bbox)
        else:
            ap.error("--bbox ya tek bir ad ya da 4 sayı almalı")

    stats = dict(read=0, clean=0, bbox=0, kept=0)
    parts = []
    reader = pd.read_csv(
        path,
        chunksize=CHUNK,
        compression="infer",
        low_memory=False,
        usecols=list(rename.keys()),
    )
    for i, chunk in enumerate(reader):
        if a.max_chunks and i >= a.max_chunks:
            break
        stats["read"] += len(chunk)
        df = tidy(chunk, rename)
        if not a.no_clean:
            df = basic_clean(df)
        stats["clean"] += len(df)
        if bbox:
            la0, la1, lo0, lo1 = bbox
            df = df[df["lat"].between(la0, la1) & df["lon"].between(lo0, lo1)]
        stats["bbox"] += len(df)
        if a.vessel_frac:
            df = df[vessel_mask(df["mmsi"], a.vessel_frac, a.seed)]
        if a.row_frac:
            df = df.sample(frac=a.row_frac, random_state=a.seed + i)
        stats["kept"] += len(df)
        parts.append(df)
        print(f"  parça {i + 1}: okunan {stats['read']:,}  tutulan {stats['kept']:,}")

    out = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=list(rename.values()))
    )
    sort_cols = [c for c in ("mmsi", "timestamp") if c in out]
    out = out.drop_duplicates().sort_values(sort_cols).reset_index(drop=True)

    a.out.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"(\.csv)?(\.zip|\.zst|\.gz)?$", "", path.name)
    csv_path = a.out / f"{stem}_sample.csv"
    out.to_csv(csv_path, index=False)
    saved = [str(csv_path)]
    try:
        pq = a.out / f"{stem}_sample.parquet"
        out.to_parquet(pq, index=False)
        saved.append(str(pq))
    except Exception:
        pass

    print("\n=== ÖZET ===")
    print(f"Okunan satır          : {stats['read']:,}")
    print(f"Temizlik sonrası      : {stats['clean']:,}")
    if bbox:
        print(f"Bölge {bbox} içinde: {stats['bbox']:,}")
    print(f"Örneklemde satır      : {len(out):,}")
    print(f"Örneklemde gemi (MMSI): {out['mmsi'].nunique():,}")
    if "timestamp" in out and len(out):
        print(
            f"Zaman aralığı         : {out['timestamp'].min()}  ->  {out['timestamp'].max()}"
        )
    if "ship_type" in out and len(out):
        print("\nEn sık gemi tipleri:")
        print(out["ship_type"].value_counts().head(8).to_string())
    if len(out):
        pts = out.groupby("mmsi").size()
        print(
            f"\nGemi başına nokta: medyan {pts.median():.0f}, en az {pts.min()}, en çok {pts.max()}"
        )
        pd.set_option("display.width", 250, "display.max_columns", 50)
        print("\nİlk 5 satır:")
        print(out.head().to_string(index=False))
    print("\nKaydedildi:", *saved, sep="\n  ")


if __name__ == "__main__":
    main()
