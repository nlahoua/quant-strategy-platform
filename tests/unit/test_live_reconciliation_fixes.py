"""Unit tests for live-data reconciliation engineering fixes (tax_de, UCITS holdings, FX currency precedence)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qsp_core.arrowio import frame_to_table
from qsp_core.bitemporal import PointInTimeView
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.csv_import import validate_isin_checksum
from qsp_core.portfolio import etf_overlap
from qsp_core.quality import validate
from qsp_core.tax_de import (
    BASISZINS_BY_YEAR,
    _fund_category,
    analyze_portfolio_tax_de,
    basiszins_for_year,
    compute_vorabpauschale,
    estimate_order_tax_impact,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "sources" / "etf-holdings" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "sources" / "reference-data" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "strategies" / "strat-macro-etf-rotator" / "src"))


def test_tax_de_basiszins_by_year_and_fund_categories() -> None:
    assert BASISZINS_BY_YEAR[2023] == pytest.approx(0.0255)
    assert BASISZINS_BY_YEAR[2024] == pytest.approx(0.0229)
    assert BASISZINS_BY_YEAR[2025] == pytest.approx(0.0253)
    assert BASISZINS_BY_YEAR[2026] == pytest.approx(0.0320)
    assert basiszins_for_year(2022) == pytest.approx(-0.0005)
    assert basiszins_for_year(2026) == pytest.approx(0.0320)

    # 2022 negative Basiszins => 0 EUR Vorabpauschale; 2026 3.20% => positive Vorabpauschale.
    vp22 = compute_vorabpauschale(10_000.0, 11_000.0, tax_year=2022, fund_category="equity_etf")
    assert vp22["tax_due_eur"] == 0.0
    vp26 = compute_vorabpauschale(10_000.0, 11_000.0, tax_year=2026, fund_category="equity_etf")
    expected_26 = 10_000.0 * 0.0320 * 0.70 * 0.70 * 0.26375
    assert vp26["tax_due_eur"] == pytest.approx(expected_26, abs=1e-4)

    # XEON.DE: money-market ETF => 0% Teilfreistellung, Vorabpauschale applies.
    assert _fund_category("etf", "EUR Overnight Rate Swap ETF", "XEON.DE") == "money_market_etf"
    vp_mm = compute_vorabpauschale(10_000.0, 11_000.0, tax_year=2026, fund_category="money_market_etf")
    assert vp_mm["teilfreistellung_rate"] == 0.0
    assert vp_mm["tax_due_eur"] == pytest.approx(10_000.0 * 0.0320 * 0.70 * 0.26375, abs=1e-4)

    # EWG2.DE: physical Gold ETC => 0% Teilfreistellung, 0 EUR Vorabpauschale.
    assert _fund_category("etf", "EUWAX Gold II Physical Gold ETC", "EWG2.DE") == "commodity_etc"
    vp_etc = compute_vorabpauschale(10_000.0, 12_000.0, tax_year=2026, fund_category="commodity_etc")
    assert vp_etc["gross_vorabpauschale_eur"] == 0.0
    assert vp_etc["tax_due_eur"] == 0.0

    holdings = [
        {
            "symbol": "VWCE.DE",
            "asset_class": "etf",
            "name": "All-World Equity ETF",
            "value_eur": 10_000.0,
            "unrealized_return_pct": 25.0,
            "ter": 0.0022,
        },
        {
            "symbol": "XEON.DE",
            "asset_class": "etf",
            "name": "EUR Overnight Rate Swap ETF",
            "value_eur": 5_000.0,
            "unrealized_return_pct": 5.0,
            "ter": 0.0010,
        },
        {
            "symbol": "EWG2.DE",
            "asset_class": "etf",
            "name": "EUWAX Gold II Physical Gold ETC",
            "value_eur": 5_000.0,
            "unrealized_return_pct": 20.0,
            "ter": 0.0,
        },
    ]
    res = analyze_portfolio_tax_de(holdings, tax_year=2026, pauschbetrag_eur=1000.0)
    by_sym = {p["symbol"]: p for p in res["positions"]}
    assert res["tax_year"] == 2026
    assert res["basiszins"] == pytest.approx(0.0320)
    assert by_sym["VWCE.DE"]["teilfreistellung_rate"] == pytest.approx(0.30)
    assert by_sym["XEON.DE"]["teilfreistellung_rate"] == pytest.approx(0.0)
    assert by_sym["XEON.DE"]["vorabpauschale_tax_eur"] > 0.0
    assert by_sym["EWG2.DE"]["teilfreistellung_rate"] == pytest.approx(0.0)
    assert by_sym["EWG2.DE"]["vorabpauschale_tax_eur"] == 0.0
    assert by_sym["EWG2.DE"]["dist_gross_eur"] == 0.0

    # Sell order tax impact respects 0% TF on XEON.DE and EWG2.DE.
    impact = estimate_order_tax_impact(
        [
            {
                "symbol": "XEON.DE",
                "asset_class": "etf",
                "name": "EUR Overnight Rate Swap ETF",
                "delta_eur": -1000.0,
                "realized_gain_eur": 100.0,
            },
            {
                "symbol": "EWG2.DE",
                "asset_class": "etf",
                "name": "EUWAX Gold II Physical Gold ETC",
                "delta_eur": -1000.0,
                "realized_gain_eur": 200.0,
            },
        ],
        pauschbetrag_remaining_eur=0.0,
    )
    assert impact["taxable_gain_total_eur"] == pytest.approx(300.0, abs=1e-4)


def test_reference_data_and_real_ucits_holdings() -> None:
    from etf_holdings_source.provider import real_ucits_holdings_catalog
    from reference_data_source.main import build_catalog

    ref = build_catalog().set_index("symbol")
    assert ref.loc["ZPRV.DE", "currency"] == "EUR"
    assert ref.loc["IS3N.DE", "currency"] == "EUR"
    assert ref.loc["EWG2.DE", "isin"] == "DE000EWG2LD7"
    assert float(ref.loc["EWG2.DE", "ter"]) == 0.0
    assert float(ref.loc["VWCE.DE", "ter"]) == pytest.approx(0.0014)
    assert float(ref.loc["IWDA.AS", "ter"]) == pytest.approx(0.0020)
    assert float(ref.loc["XEON.DE", "ter"]) == pytest.approx(0.0010)
    assert float(ref.loc["EXV6.DE", "ter"]) == pytest.approx(0.0046)

    eh = real_ucits_holdings_catalog(pd.Timestamp("2026-12-01", tz="UTC"))
    valid, q = validate("etf.holdings", frame_to_table(eh, CAPABILITY_SCHEMAS["etf.holdings"]))
    assert valid.num_rows == len(eh) and q.num_rows == 0

    # Zero synthetic placeholders remain.
    bad_placeholders = {"DM01", "EM01", "EUB00", "USV00"}
    assert bad_placeholders.isdisjoint(set(eh["holding_symbol"]))

    # Weights sum to 1.0 per ETF and all non-empty ISINs pass ISO-6166 Luhn checksum.
    for sym, grp in eh.groupby("symbol"):
        assert float(grp["weight"].sum()) == pytest.approx(1.0, abs=1e-6), sym
    for isin in eh["holding_isin"]:
        if isin:
            assert validate_isin_checksum(isin), f"Invalid ISIN: {isin}"

    ov = etf_overlap(eh[eh["symbol"] == "VWCE.DE"], eh[eh["symbol"] == "IWDA.AS"])
    assert ov["weight_overlap"] > 0.80


def test_macro_etf_rotator_prefers_ohlcv_quote_currency_and_is_causal() -> None:
    from strat_macro_etf_rotator import logic

    dates = pd.bdate_range("2024-01-02", periods=180, tz="UTC") + pd.Timedelta(hours=21)
    rng = np.random.default_rng(11)
    syms = ["VWCE.DE", "IS3N.DE", "ZPRV.DE", "XEON.DE"]
    rows = []
    for i, sym in enumerate(syms):
        rets = rng.normal(0.0003 + 0.0001 * i, 0.008 if sym != "XEON.DE" else 0.0005, len(dates))
        px = 50.0 * np.cumprod(1.0 + rets)
        for ts, p in zip(dates, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "open": p,
                    "high": p * 1.005,
                    "low": p * 0.995,
                    "close": p,
                    "adj_close": p,
                    "volume": 100000.0,
                    "currency": "EUR",  # Actual Xetra quote currency is EUR
                }
            )
    ohlcv = pd.DataFrame(rows)
    # Deliberately pass stale reference currency="USD" for IS3N.DE and ZPRV.DE.
    ref_df = pd.DataFrame(
        [
            {"symbol": "VWCE.DE", "asset_class": "etf", "currency": "EUR", "ter": 0.0022},
            {"symbol": "IS3N.DE", "asset_class": "etf", "currency": "USD", "ter": 0.0018},
            {"symbol": "ZPRV.DE", "asset_class": "etf", "currency": "USD", "ter": 0.0030},
            {"symbol": "XEON.DE", "asset_class": "etf", "currency": "EUR", "ter": 0.0010},
        ]
    )
    # Huge USD/EUR swing that would corrupt EUR returns if reference currency="USD" were wrongly applied.
    fx_rates = np.linspace(1.05, 1.35, len(dates))
    fx_df = pd.DataFrame(
        {
            "symbol": "USD",
            "event_time": dates,
            "knowledge_time": dates,
            "rate": fx_rates,
        }
    )
    estr_df = pd.DataFrame({"symbol": "ESTR", "event_time": dates, "knowledge_time": dates, "value": 0.025})

    as_of = dates[-1]
    res_with_fx = logic.run(PointInTimeView(ohlcv, as_of), ref_df=ref_df, fx_df=fx_df, estr_df=estr_df)
    res_no_fx = logic.run(PointInTimeView(ohlcv, as_of), ref_df=ref_df, fx_df=None, estr_df=estr_df)
    pd.testing.assert_frame_equal(res_with_fx["book"], res_no_fx["book"], check_exact=False, atol=1e-12)

    # Future perturbation invariance strictly <= 1e-12.
    cutoff = dates[150]
    ohlcv_pert = ohlcv.copy()
    mask = ohlcv_pert["event_time"] > cutoff
    ohlcv_pert.loc[mask, ["open", "high", "low", "close", "adj_close"]] *= 3.0
    res_pert = logic.run(PointInTimeView(ohlcv_pert, as_of), ref_df=ref_df, fx_df=fx_df, estr_df=estr_df)
    b1 = res_with_fx["book"][res_with_fx["book"]["ts"] <= cutoff].reset_index(drop=True)
    b2 = res_pert["book"][res_pert["book"]["ts"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(b1, b2, check_exact=False, atol=1e-12)


def test_fx_return_translation_and_live_reconciliation_evidence() -> None:
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location(
        "run_live_reconciliation", ROOT / "scripts" / "run_live_reconciliation.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_live_reconciliation"] = mod
    spec.loader.exec_module(mod)

    # Exact multiplicative unhedged USD -> EUR return identity (ECB EUR/USD = USD per 1 EUR).
    # Day 0: FX=1.00, r_USD=0.00 -> r_EUR=0.00
    # Day 1: FX=1.10 (EUR strengthens +10%), r_USD=+0.10 -> (1.10)*(1.00/1.10)-1 == 0.00
    # Day 2: FX=0.99 (EUR weakens -10%), r_USD=0.00 -> (1.00)*(1.10/0.99)-1 == +1/9
    idx = pd.date_range("2026-01-01", periods=3, freq="D", tz="UTC")
    r_usd = pd.Series([0.0, 0.10, 0.0], index=idx)
    fx = pd.Series([1.00, 1.10, 0.99], index=idx)
    r_eur = mod.translate_usd_returns_to_eur(r_usd, fx)
    assert r_eur.iloc[0] == pytest.approx(0.0, abs=1e-12)
    assert r_eur.iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert r_eur.iloc[2] == pytest.approx(1.0 / 9.0, abs=1e-12)

    # EStG §20 Abs. 6 loss-offsetting pool regression: break-even round-trip must incur 0.00% phantom tax.
    be_idx = pd.date_range("2025-01-02", periods=5, freq="B", tz="UTC")
    be_ret = pd.Series([0.0, -0.10, 1.0 / 9.0, -0.10, 1.0 / 9.0], index=be_idx)
    be_to = pd.Series([0.0, 2.0, 2.0, 2.0, 2.0], index=be_idx)  # 100% sell churn each day
    be_at, drag = mod._apply_de_tax_drag(be_ret, be_to, tf_rate=0.0, is_buy_hold=False, vorab_weight=0.0)
    assert drag == pytest.approx(0.0, abs=1e-6)
    assert float((1.0 + be_at).prod() - 1.0) == pytest.approx(0.0, abs=1e-9)

    ev_path = ROOT / "docs" / "evidence" / "live_data_reconciliation.json"
    raw = ev_path.read_text(encoding="utf-8")
    assert "C:\\Users" not in raw and "user_real_portfolio" not in raw
    doc = json.loads(raw)
    assert doc["summary"]["sources_ok"] == 9
    assert doc["summary"]["all_web_checks_passed"] is True
    assert doc["summary"]["causality_violations_total"] == 0
    assert doc["oos_params_status"] == "FROZEN"
    ids = {row["id"] for row in doc["eur_benchmarks_and_oos"]}
    for must in ("VWCE.DE", "60_40_EUR", "XEON.DE", "allocator", "portfolio-optimizer", "strat-macro-etf-rotator"):
        assert must in ids


def test_preaggregate_crypto_daily_parity_and_causality() -> None:
    sel_src = str(ROOT / "modules" / "universe" / "selector" / "src")
    if sel_src not in sys.path:
        sys.path.insert(0, sel_src)
    from universe_selector import logic as sel_logic
    from universe_selector import main as sel_main

    as_of = pd.Timestamp("2026-12-20T12:00:00Z")
    raw_crypto = pd.DataFrame(
        [
            # Day 1: two 5m bars + one revised duplicate bar
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-19T10:00:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-19T10:01:00Z"),
                "close": 90000.0,
                "volume": 10.0,
            },
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-19T10:05:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-19T10:06:00Z"),
                "close": 90500.0,
                "volume": 5.0,
            },
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-19T10:05:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-19T10:10:00Z"),
                "close": 90600.0,
                "volume": 7.0,
            },
            # Day 2: valid morning bar, future event bar, and late-knowledge bar (must be excluded)
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-20T11:55:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-20T11:56:00Z"),
                "close": 91000.0,
                "volume": 3.0,
            },
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-20T12:05:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-20T12:06:00Z"),
                "close": 99999.0,
                "volume": 100.0,
            },
            {
                "symbol": "BTCUSDT",
                "event_time": pd.Timestamp("2026-12-20T11:50:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-20T12:30:00Z"),
                "close": 88888.0,
                "volume": 50.0,
            },
        ]
    )
    fx = pd.DataFrame(
        [
            {
                "symbol": "USD",
                "event_time": pd.Timestamp("2026-12-19T15:00:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-19T15:00:00Z"),
                "rate": 1.07,
            },
            {
                "symbol": "USD",
                "event_time": pd.Timestamp("2026-12-20T15:00:00Z"),
                "knowledge_time": pd.Timestamp("2026-12-20T15:00:00Z"),
                "rate": 1.08,
            },
        ]
    )
    empty_eq = pd.DataFrame()
    daily = sel_main._preaggregate_crypto_daily(raw_crypto, as_of)
    assert len(daily) == 2
    assert float(daily["close"].max()) == pytest.approx(91000.0)

    px_raw, dv_raw = sel_logic.build_eur_prices(empty_eq, raw_crypto, fx, as_of)
    px_daily, dv_daily = sel_logic.build_eur_prices(empty_eq, daily, fx, as_of)
    pd.testing.assert_frame_equal(px_raw, px_daily, check_exact=True)
    pd.testing.assert_frame_equal(dv_raw, dv_daily, check_exact=True)
