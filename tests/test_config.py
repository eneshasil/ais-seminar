"""Sanity tests for config constants and the synthetic DMA fixture."""

import pandas as pd

from src import config
from tests.conftest import DMA_COLUMNS, N_DUPLICATES, N_INVALID, STATIC_COLUMNS


def test_bbox_is_ordered_and_valid():
    assert -90 < config.LAT_MIN < config.LAT_MAX < 90
    assert -180 < config.LON_MIN < config.LON_MAX < 180
    assert config.BBOX == (config.LAT_MIN, config.LAT_MAX, config.LON_MIN, config.LON_MAX)


def test_date_range_is_seven_days():
    assert (config.END_DATE - config.START_DATE).days + 1 == 7


def test_dma_url_format():
    day = config.END_DATE.isoformat()
    url = config.DMA_URL.format(date=day)
    assert url.endswith(f"/aisdk-{day}.zip")


def test_route_cost_factors_not_below_one():
    # cost factors (1 + alpha * x) with x in [0, 1] stay >= 1 only if alpha >= 0
    for alpha_freq, alpha_dir in config.METHODS.values():
        assert alpha_freq >= 0 and alpha_dir >= 0
    assert all(a >= 0 for a in config.SENSITIVITY_ALPHA_FREQ)


def test_synthetic_fixture_shape(synthetic_dma_df):
    df = synthetic_dma_df
    assert len(df) == 200
    assert list(df.columns) == DMA_COLUMNS
    assert df["MMSI"].nunique() == 3
    assert df["MMSI"].str.len().eq(config.MMSI_DIGITS).all()


def test_synthetic_fixture_has_known_issues(synthetic_dma_df):
    df = synthetic_dma_df
    assert df.duplicated().sum() == N_DUPLICATES
    assert len(df.drop_duplicates()) == len(df) - N_DUPLICATES
    assert (df["Latitude"].astype(float) == config.INVALID_LAT).sum() == N_INVALID
    assert (df["Longitude"].astype(float) == config.INVALID_LON).sum() == N_INVALID
    assert (df["Heading"] == str(config.INVALID_HEADING)).sum() >= 1
    for col in STATIC_COLUMNS:
        assert (df[col] == "").mean() > 0.5
    assert df.isin(list(config.NULL_STRINGS)).any().any()


def test_synthetic_valid_points_inside_bbox(synthetic_dma_df):
    lat = synthetic_dma_df["Latitude"].astype(float)
    lon = synthetic_dma_df["Longitude"].astype(float)
    valid = lat != config.INVALID_LAT
    assert lat[valid].between(config.LAT_MIN, config.LAT_MAX).all()
    assert lon[valid].between(config.LON_MIN, config.LON_MAX).all()


def test_synthetic_csv_roundtrip(synthetic_dma_csv):
    df = pd.read_csv(synthetic_dma_csv, dtype=str, keep_default_na=False)
    assert len(df) == 200
    assert pd.to_datetime(df["Timestamp"], format=config.DMA_TIMESTAMP_FORMAT).notna().all()
