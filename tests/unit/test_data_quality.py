"""Unit tests for the causal calendar-aware freshness, split & minor-unit data-quality guardian."""

from __future__ import annotations

import pandas as pd
from qsp_core.data_quality import (
    audit_market_data_quality,
    infer_exchange_calendar,
    validate_isin_iso6166,
)


def test_infer_exchange_calendar_and_isin_luhn() -> None:
    assert infer_exchange_calendar("VWCE.DE") == "XETRA"
    assert infer_exchange_calendar("ASML.AS") == "EURONEXT"
    assert infer_exchange_calendar("AZN.L") == "LSE"
    assert infer_exchange_calendar("BTCUSDT", "crypto.spot.ohlcv") == "CRYPTO_24_7"
    assert infer_exchange_calendar("AAPL") == "NYSE_NASDAQ"

    assert validate_isin_iso6166("IE00BK5BQT80") is True  # VWCE.DE
    assert validate_isin_iso6166("US0378331005") is True  # AAPL
    assert validate_isin_iso6166("US0378331006") is False


def test_calendar_staleness_and_weekend_no_false_positive() -> None:
    """Weekend closures across Xetra must not trigger stale flags; a 5-session laggard must."""
    dates = pd.bdate_range("2026-11-02", periods=10, tz="UTC")
    rows = []
    for d in dates:
        rows.append({"symbol": "VWCE.DE", "event_time": d, "knowledge_time": d, "close": 120.0})
    for d in dates[:5]:
        rows.append({"symbol": "STALE.DE", "event_time": d, "knowledge_time": d, "close": 50.0})
    # Crypto runs on Saturday/Sunday — separate calendar head must not flag Xetra Friday close!
    for d in pd.date_range("2026-11-02", periods=14, freq="1D", tz="UTC"):
        rows.append({"symbol": "BTCUSDT", "event_time": d, "knowledge_time": d, "close": 90_000.0})

    res = audit_market_data_quality(pd.DataFrame(rows), as_of="2026-11-16T00:00:00Z", stale_session_limit=3)
    assert res["status"] == "warning"
    assert res["stale_symbols_count"] == 1
    assert res["stale_symbols"][0]["symbol"] == "STALE.DE"
    assert res["stale_symbols"][0]["sessions_behind"] == 5
    assert res["calendars"]["XETRA"]["stale_count"] == 1
    assert res["calendars"]["CRYPTO_24_7"]["stale_count"] == 0


def test_split_and_minor_unit_detection_with_bitemporal_cutoff() -> None:
    """Detect 1:4 unadjusted split & 100x GBp->GBP jump while ignoring cliffs after as_of."""
    dates = pd.bdate_range("2026-10-01", periods=10, tz="UTC")
    rows = []
    for i, d in enumerate(dates):
        # 1:4 unadjusted split at bar 4
        c_split = 400.0 if i < 4 else 100.0
        # 100x minor-unit jump at bar 5
        c_gbp = 10_000.0 if i < 5 else 100.0
        # Future split strictly after bar 6 (must be invisible at as_of = dates[6])
        c_fut = 200.0 if i < 8 else 100.0
        # Single-bar spike that reverts on next bar (must NOT trigger suspect_cliffs)
        c_rev = 300.0 if i == 3 else 100.0
        rows.append({"symbol": "SPLIT", "event_time": d, "knowledge_time": d, "close": c_split})
        rows.append({"symbol": "UNIT.L", "event_time": d, "knowledge_time": d, "close": c_gbp})
        rows.append({"symbol": "FUT", "event_time": d, "knowledge_time": d, "close": c_fut})
        rows.append({"symbol": "REV", "event_time": d, "knowledge_time": d, "close": c_rev})

    ref = pd.DataFrame(
        [
            {"symbol": "SPLIT", "knowledge_time": dates[0], "isin": "US0378331006", "currency": "USD", "ter": 0.0},
            {"symbol": "UNIT.L", "knowledge_time": dates[0], "isin": "GB0009895292", "currency": "GBP", "ter": 0.05},
        ]
    )
    res_cut = audit_market_data_quality(pd.DataFrame(rows), as_of=dates[6], reference_df=ref)
    classes = {c["symbol"]: c["classification"] for c in res_cut["suspect_cliffs"]}
    assert classes == {
        "SPLIT": "unadjusted_split_suspect",
        "UNIT.L": "minor_unit_gbp_gbx_jump",
    }
    assert "FUT" not in classes
    assert "REV" not in classes
    assert res_cut["reference_warnings_count"] == 2
