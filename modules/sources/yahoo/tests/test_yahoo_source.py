"""yahoo provider against synthetic fixtures: session timestamps, null rows, running session, adjusted close."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FixtureTransport, HttpFetcher
from qsp_core.quality import validate
from yahoo_source import provider
from yahoo_source.universes import yahoo_ticker

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture
def fetcher():
    return HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=0, min_interval=0)


def test_daily_bars_are_stamped_at_the_session_close(fetcher):
    now = pd.Timestamp("2026-01-08 18:00", tz="UTC")  # the 8 January session is still running
    df = provider.daily_bars(fetcher, "TEST", pd.Timestamp("2026-01-01", tz="UTC"), now)
    assert list(df["event_time"]) == [
        pd.Timestamp("2026-01-05 21:00", tz="UTC"),
        pd.Timestamp("2026-01-06 21:00", tz="UTC"),
    ]
    assert (df["knowledge_time"] == df["event_time"]).all()
    assert df["adj_close"].tolist() == pytest.approx([100.5, 102.0])  # dividend-adjusted, not the raw close
    valid, quarantine = validate("equities.us.ohlcv", frame_to_table(df, CAPABILITY_SCHEMAS["equities.us.ohlcv"]))
    assert valid.num_rows == 2 and quarantine.num_rows == 0


def test_closed_sessions_after_the_close_are_included(fetcher):
    now = pd.Timestamp("2026-01-09 00:00", tz="UTC")
    df = provider.daily_bars(fetcher, "TEST", pd.Timestamp("2026-01-01", tz="UTC"), now)
    assert len(df) == 3  # 5, 6 and 8 January; the 7th has no print


def test_unknown_symbol_raises(fetcher):
    with pytest.raises(ValueError, match="No data found"):
        provider.daily_bars(fetcher, "GONE", pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-09", tz="UTC"))


def test_yahoo_ticker_preserves_international_exchange_suffixes():
    assert yahoo_ticker("BRK.B") == "BRK-B"
    assert yahoo_ticker("BF.B") == "BF-B"
    assert yahoo_ticker("VWCE.DE") == "VWCE.DE"
    assert yahoo_ticker("IWDA.AS") == "IWDA.AS"
    assert yahoo_ticker("AZN.L") == "AZN.L"
    assert yahoo_ticker("EWG2.DE") == "EWG2.SG"
    assert yahoo_ticker("7203.T") == "7203.T"
    assert yahoo_ticker("NOVO-B.CO") == "NOVO-B.CO"
    assert yahoo_ticker("AAPL") == "AAPL"


def test_gbp_pence_quotes_are_scaled_to_pounds():
    assert provider.normalize_currency("GBp") == ("GBP", 0.01)
    assert provider.normalize_currency("GBX") == ("GBP", 0.01)
    assert provider.normalize_currency("gbx") == ("GBP", 0.01)
    assert provider.normalize_currency("ZAc") == ("ZAR", 0.01)
    assert provider.normalize_currency("ILA") == ("ILS", 0.01)
    assert provider.normalize_currency("EUR") == ("EUR", 1.0)
    assert provider.normalize_currency(None) == ("USD", 1.0)

    ts = int(pd.Timestamp("2026-01-05 16:00", tz="UTC").timestamp())
    body = {
        "chart": {
            "error": None,
            "result": [
                {
                    "meta": {"currency": "GBp", "gmtoffset": 0},
                    "timestamp": [ts],
                    "indicators": {
                        "quote": [
                            {
                                "open": [13600.0],
                                "high": [13750.0],
                                "low": [13550.0],
                                "close": [13660.0],
                                "volume": [123456.0],
                            }
                        ],
                        "adjclose": [{"adjclose": [13625.0]}],
                    },
                }
            ],
        }
    }
    now = pd.Timestamp("2026-01-06 00:00", tz="UTC")
    df = provider.parse_chart(body, "AZN.L", now)
    assert len(df) == 1
    assert df["open"].iloc[0] == pytest.approx(136.0)
    assert df["high"].iloc[0] == pytest.approx(137.5)
    assert df["low"].iloc[0] == pytest.approx(135.5)
    assert df["close"].iloc[0] == pytest.approx(136.6)
    assert df["adj_close"].iloc[0] == pytest.approx(136.25)
    assert df["volume"].iloc[0] == pytest.approx(123456.0)
