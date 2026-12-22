"""Unit tests for qsp_core.regime (M8.5 Overview Regime Pulse)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qsp_core.regime import regime_pulse


def test_rate_pick_respects_knowledge_time_cutoff() -> None:
    as_of = pd.Timestamp("2026-06-15T12:00:00Z")
    us = pd.DataFrame(
        {
            "symbol": ["DTB3", "DTB3", "TBILL13W"],
            "event_time": [
                pd.Timestamp("2026-06-13T00:00:00Z"),
                pd.Timestamp("2026-06-15T00:00:00Z"),
                pd.Timestamp("2026-06-14T00:00:00Z"),
            ],
            "knowledge_time": [
                pd.Timestamp("2026-06-14T00:00:00Z"),
                pd.Timestamp("2026-06-16T00:00:00Z"),  # future knowledge_time -> must be ignored
                pd.Timestamp("2026-06-15T00:00:00Z"),
            ],
            "value": [0.0425, 0.0999, 0.0410],
        }
    )
    eu = pd.DataFrame(
        {
            "symbol": ["ESTR", "ESTR"],
            "event_time": [pd.Timestamp("2026-06-13T00:00:00Z"), pd.Timestamp("2026-06-15T00:00:00Z")],
            "knowledge_time": [pd.Timestamp("2026-06-14T00:00:00Z"), pd.Timestamp("2026-06-16T00:00:00Z")],
            "value": [0.029, 0.088],
        }
    )
    out = regime_pulse(us, eu, pd.DataFrame(), pd.DataFrame(), as_of)
    assert out["us_rf"] is not None
    assert out["us_rf"]["series"] == "DTB3"
    assert out["us_rf"]["value"] == pytest.approx(0.0425)
    assert out["eu_rf"] is not None
    assert out["eu_rf"]["series"] == "ESTR"
    assert out["eu_rf"]["value"] == pytest.approx(0.029)


def test_funding_crowding_long_annualized_exact() -> None:
    as_of = pd.Timestamp("2026-06-30T00:00:00Z")
    times = pd.date_range(as_of - pd.Timedelta(days=10), as_of, freq="8h")
    funding = pd.DataFrame(
        {
            "symbol": ["BTCUSDT"] * len(times),
            "event_time": times,
            "knowledge_time": times,
            "funding_rate": [0.0001] * len(times),
        }
    )
    out = regime_pulse(pd.DataFrame(), pd.DataFrame(), funding, pd.DataFrame(), as_of)
    f = out["funding"]
    assert f is not None
    assert f["window_days"] == 21
    assert f["annualized"] == pytest.approx(0.1095, abs=1e-12)
    assert f["crowding"] == "crowded_long"
    assert f["n"] == len(times)


def test_vol_regime_stressed_on_recent_spike() -> None:
    rng = np.random.default_rng(42)
    r_calm = rng.normal(0.0, 0.01, size=232)
    r_stress = rng.normal(0.0, 0.03, size=20)
    # Ensure exact realized ratios match regime cleanly
    r_calm = r_calm / np.std(r_calm, ddof=1) * 0.01
    r_stress = r_stress / np.std(r_stress, ddof=1) * 0.03
    rets = np.concatenate([r_calm, r_stress])
    prices = 100.0 * np.exp(np.cumsum(np.concatenate([[0.0], rets])))
    days = pd.date_range("2025-10-01", periods=len(prices), freq="1D", tz="UTC")
    crypto = pd.DataFrame({"symbol": "BTCUSDT", "event_time": days, "knowledge_time": days, "close": prices})
    out = regime_pulse(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), crypto, days[-1])
    v = out["vol"]
    assert v is not None
    assert v["symbol"] == "BTCUSDT"
    assert v["calendar"] == 365
    assert v["regime"] == "stressed"
    assert v["ratio"] > 1.25


def test_empty_inputs_return_all_none() -> None:
    as_of = pd.Timestamp("2026-06-30T00:00:00Z")
    out = regime_pulse(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), as_of)
    assert out == {"us_rf": None, "eu_rf": None, "funding": None, "vol": None, "dsp": None}


def test_short_crypto_history_returns_vol_none() -> None:
    days = pd.date_range("2026-05-01", periods=40, freq="1D", tz="UTC")
    crypto = pd.DataFrame(
        {
            "symbol": "ETHUSDT",
            "event_time": days,
            "knowledge_time": days,
            "close": np.linspace(100.0, 120.0, len(days)),
        }
    )
    out = regime_pulse(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), crypto, days[-1])
    assert out["vol"] is None
