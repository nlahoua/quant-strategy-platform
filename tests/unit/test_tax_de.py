"""Unit tests for the causal German FIFO tax-lot & dual loss-pool engine (`qsp_core.tax_de`)."""

from __future__ import annotations

import pandas as pd
import pytest
from qsp_core.tax_de import (
    ABGELTUNGSTEUER_SOLI,
    BASISZINS_BY_YEAR,
    VORABPAUSCHALE_FACTOR,
    simulate_fifo_tax_lots_de,
)


def test_fifo_lot_order_consumes_oldest_lot_first() -> None:
    """Selling half a stock position must match the older low-cost lot before the newer high-cost lot."""
    dates = pd.to_datetime(["2024-01-02", "2024-02-01", "2024-03-01"], utc=True)
    prices = pd.DataFrame({"AAPL": [100.0, 200.0, 200.0]}, index=dates)
    # Bar 0: buy 50% (5000 EUR = 50 shares @ 100 EUR)
    # Bar 1: equity = 5000 cash + 10000 AAPL = 15000 EUR -> buy more up to 100% (~25 shares @ 200 EUR)
    # Bar 2: sell down to 50% (37.5 shares @ 200 EUR -> must match ALL 37.5 shares from Lot 1 @ 100 EUR!)
    weights = pd.DataFrame({"AAPL": [0.5, 1.0, 0.5]}, index=dates)

    res = simulate_fifo_tax_lots_de(
        prices,
        weights,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"AAPL": "stock"},
        pauschbetrag_eur=0.0,
    )
    # Under FIFO, selling 37.5 shares @ 200 EUR against Lot 1 @ 100 EUR yields gain = 3,750 EUR.
    # Under average cost ((50*100 + 25*200)/75 = 133.33), gain would only be 2,500 EUR.
    expected_tax = 3_750.0 * ABGELTUNGSTEUER_SOLI
    assert res["capital_gains_tax_paid_eur"] == pytest.approx(expected_tax, abs=1e-2)
    assert res["vorabpauschale_tax_paid_eur"] == 0.0
    assert res["ending_equity_loss_pool_eur"] == 0.0


def test_dual_loss_pool_asymmetry_stock_vs_etf() -> None:
    """EStG §20 Abs. 6: stock loss cannot offset ETF gain, whereas ETF loss offsets stock gain."""
    dates = pd.to_datetime(["2024-01-02", "2024-02-01", "2024-03-01", "2024-04-01"], utc=True)

    # Case A: Stock loss (-2,000 EUR) followed by equity-ETF gain (+2,000 EUR * 0.70 = 1,400 taxable)
    px_a = pd.DataFrame({"AAPL": [100.0, 60.0, 60.0, 60.0], "VWCE.DE": [100.0, 100.0, 140.0, 140.0]}, index=dates)
    tw_a = pd.DataFrame({"AAPL": [0.5, 0.0, 0.0, 0.0], "VWCE.DE": [0.0, 0.5, 0.0, 0.0]}, index=dates)
    res_a = simulate_fifo_tax_lots_de(
        px_a,
        tw_a,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"AAPL": "stock", "VWCE.DE": "fund"},
        symbol_teilfreistellung={"VWCE.DE": 0.30},
        pauschbetrag_eur=0.0,
    )
    # Stock loss pool remains untouched at 2,000 EUR; ETF gain is taxed in full (after 30% TF).
    assert res_a["ending_equity_loss_pool_eur"] == pytest.approx(2_000.0, abs=1e-2)
    assert res_a["capital_gains_tax_paid_eur"] == pytest.approx((1_600.0 * 0.70) * ABGELTUNGSTEUER_SOLI, abs=1e-2)

    # Case B: ETF loss (5000 -> 3000 => -2000 raw * 0.70 = -1400 general pool) followed by stock gain (+1400)
    px_b = pd.DataFrame({"VWCE.DE": [100.0, 60.0, 60.0, 60.0], "AAPL": [100.0, 100.0, 135.0, 135.0]}, index=dates)
    tw_b = pd.DataFrame({"VWCE.DE": [0.5, 0.0, 0.0, 0.0], "AAPL": [0.0, 0.5, 0.0, 0.0]}, index=dates)
    res_b = simulate_fifo_tax_lots_de(
        px_b,
        tw_b,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"AAPL": "stock", "VWCE.DE": "fund"},
        symbol_teilfreistellung={"VWCE.DE": 0.30},
        pauschbetrag_eur=0.0,
    )
    # ETF loss goes into general loss pool and fully shields the 1,400 EUR stock gain!
    assert res_b["capital_gains_tax_paid_eur"] == pytest.approx(0.0, abs=1e-6)
    assert res_b["ending_general_loss_pool_eur"] == pytest.approx(0.0, abs=1e-2)


def test_vorabpauschale_step_up_prevents_double_taxation() -> None:
    """Taxed Vorabpauschale at year-end must step up lot basis so total tax on sale equals gain*(1-TF)*rate."""
    dates = pd.to_datetime(["2024-01-02", "2024-12-30", "2025-01-02", "2025-01-10"], utc=True)
    # 10,000 EUR invested at 100 -> rises to 11,000 EUR (gain = 1,000 EUR) in 2024, sold flat in Jan 2025.
    prices = pd.DataFrame({"VWCE.DE": [100.0, 110.0, 110.0, 110.0]}, index=dates)
    weights = pd.DataFrame({"VWCE.DE": [1.0, 1.0, 0.0, 0.0]}, index=dates)

    res = simulate_fifo_tax_lots_de(
        prices,
        weights,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"VWCE.DE": "fund"},
        symbol_teilfreistellung={"VWCE.DE": 0.30},
        pauschbetrag_eur=0.0,
    )
    expected_vp_gross = 10_000.0 * BASISZINS_BY_YEAR[2024] * VORABPAUSCHALE_FACTOR  # 160.30 EUR
    expected_vp_tax = expected_vp_gross * 0.70 * ABGELTUNGSTEUER_SOLI
    expected_total_tax = 1_000.0 * 0.70 * ABGELTUNGSTEUER_SOLI

    assert res["vorabpauschale_tax_paid_eur"] == pytest.approx(expected_vp_tax, abs=1e-2)
    assert res["total_tax_paid_eur"] == pytest.approx(expected_total_tax, abs=1e-2)
    assert res["capital_gains_tax_paid_eur"] == pytest.approx(expected_total_tax - expected_vp_tax, abs=1e-2)


def test_annual_pauschbetrag_reset_and_causal_prefix_invariance() -> None:
    """Sparer-Pauschbetrag resets each Jan 1, and future price shocks cannot alter earlier equity values."""
    dates = pd.to_datetime(
        ["2024-01-02", "2024-06-03", "2024-12-30", "2025-01-02", "2025-06-02", "2025-07-01"],
        utc=True,
    )
    px_base = pd.DataFrame({"AAPL": [100.0, 120.0, 120.0, 120.0, 144.0, 144.0]}, index=dates)
    px_pert = px_base.copy()
    px_pert.iloc[-1, 0] = 500.0  # Extreme shock strictly after bar 4

    # Year 2024: 50% of 10k (50 shares @ 100) sold at 120 -> gain = 1,000 EUR <= 1,000 allowance -> 0 tax.
    # Re-enter 50% of 11k (5.5k @ 120), sell at 144 -> gain = 1,100 EUR -> 100 EUR taxable in 2025.
    tw = pd.DataFrame({"AAPL": [0.5, 0.0, 0.5, 0.5, 0.0, 0.0]}, index=dates)
    r_base = simulate_fifo_tax_lots_de(
        px_base,
        tw,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"AAPL": "stock"},
        pauschbetrag_eur=1_000.0,
    )
    r_pert = simulate_fifo_tax_lots_de(
        px_pert,
        tw,
        initial_capital_eur=10_000.0,
        fee_bps=0.0,
        fixed_order_fee_eur=0.0,
        min_trade_eur=0.0,
        symbol_asset_type={"AAPL": "stock"},
        pauschbetrag_eur=1_000.0,
    )
    # Year 2024: 0 EUR tax (absorbed by 1,000 EUR Sparer-Pauschbetrag)
    assert r_base["annual_ledger"][0]["capital_gains_tax_eur"] == pytest.approx(0.0, abs=1e-6)
    # Year 2025: gain = 1,100 EUR - 1,000 EUR fresh allowance = 100 EUR taxable
    assert r_base["annual_ledger"][1]["capital_gains_tax_eur"] == pytest.approx(100.0 * ABGELTUNGSTEUER_SOLI, abs=1e-2)
    # Strictly causal prefix invariance before the future perturbation at bar 5
    pd.testing.assert_series_equal(r_base["equity_eur"].iloc[:5], r_pert["equity_eur"].iloc[:5])
