"""binance provider against synthetic fixtures: pagination, open-bar filter, failover, contract validation."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from binance_source import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FetchError, FixtureTransport, HttpFetcher
from qsp_core.quality import validate

FIX = Path(__file__).parent / "fixtures"
T0 = pd.Timestamp("2026-01-01", tz="UTC")


@pytest.fixture
def fetcher(monkeypatch):
    monkeypatch.setattr(provider, "KLINE_LIMIT", 3)  # the fixture pages hold three bars
    return HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=1, min_interval=0)


def test_klines_paginate_and_drop_the_open_bar(fetcher):
    df = provider.klines(fetcher, "TESTUSDT", T0, T0 + pd.Timedelta(minutes=20))
    assert list(df["event_time"]) == [T0 + pd.Timedelta(minutes=m) for m in (5, 10, 15, 20)]  # bar closes
    assert (df["knowledge_time"] == df["event_time"]).all()
    assert df["close"].iloc[0] == pytest.approx(50006.0)
    valid, quarantine = validate("crypto.spot.ohlcv", frame_to_table(df, CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]))
    assert valid.num_rows == 4 and quarantine.num_rows == 0


def test_spot_fails_over_to_the_second_host(fetcher):
    df = provider.klines(fetcher, "FAILOVER", T0 + pd.Timedelta(minutes=10), T0 + pd.Timedelta(minutes=20))
    assert len(df) == 2


def test_client_errors_do_not_fail_over(fetcher):
    with pytest.raises(FetchError) as exc:
        provider.klines(fetcher, "NOSUCH", T0, T0 + pd.Timedelta(minutes=20))
    assert exc.value.status == 400


def test_funding_floors_settlement_jitter_and_is_decimal(fetcher):
    df = provider.funding(fetcher, "TESTUSDT", T0 - pd.Timedelta(hours=1), T0 + pd.Timedelta(days=1))
    assert list(df["event_time"]) == [T0, T0 + pd.Timedelta(hours=8)]
    assert df["funding_rate"].tolist() == pytest.approx([0.0001, -0.000025])
    valid, quarantine = validate("crypto.perp.funding", frame_to_table(df, CAPABILITY_SCHEMAS["crypto.perp.funding"]))
    assert valid.num_rows == 2 and quarantine.num_rows == 0
