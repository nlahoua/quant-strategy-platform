"""Trend + carry on perpetual futures – pure strategy logic (no I/O).

Hypothesis: slow time-series momentum (EMA crossover) earns a premium; tilting against crowded funding
(short when longs pay a lot) adds a carry component. Positions are volatility-targeted and only
rebalanced when the target moves by more than a no-trade band, so turnover stays low.

P&L of a perpetual position = price return + funding cash flow (longs pay ``funding_rate`` at each
8-hour settlement, shorts receive it).

Validation (M3): the same run evaluates the grid ``GRID`` (fast x slow EMA span, the 6 trials the manifest
declares). Costs: square-root impact from trailing daily volatility and dollar volume; benchmark = the equal-weight
universe of perpetuals (price only), rebalanced daily.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from qsp_core import stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, funding_carry, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes

DEFAULTS = {
    "fast_days": 20,
    "slow_days": 80,
    "carry_weight": 0.35,
    "carry_lookback_days": 90,
    "target_vol": 0.40,  # annualised, per asset
    "max_leverage": 2.0,
    "band": 0.10,  # no-trade band on the target weight
}

GRID = {"fast_days": [10, 20], "slow_days": [60, 80, 120]}


def grid(params: dict) -> list[dict]:
    """Every configuration of ``GRID`` with the remaining parameters fixed at ``params``."""
    return [{**params, "fast_days": f, "slow_days": s} for f in GRID["fast_days"] for s in GRID["slow_days"]]


def daily(panel: pd.DataFrame, how: str = "last") -> pd.DataFrame:
    """Daily bars labelled at the 00:00 UTC close. Fixed '24h' bins: pandas' calendar '1D' with right-closed
    bins appends an empty bin after the last observation (a future timestamp)."""
    grouped = panel.resample("24h", label="right", closed="right")
    out = grouped.last() if how == "last" else grouped.sum(min_count=1)
    # a day that has not closed yet (live data ends mid-day) has no daily bar: its label would lie in the future
    return out[out.index <= panel.index.max()]


def run(
    prices: PointInTimeView,
    funding: PointInTimeView,
    params: dict | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
) -> dict:
    p = {**DEFAULTS, **(params or {})}
    fund_daily = daily(funding.panel("funding_rate", vintage="first_release"), how="sum")
    symbols = [s for s in fund_daily.columns]  # perps only: assets with a funding market
    close_sig = daily(prices.panel("close", vintage="first_release"))[symbols]
    close_pnl = daily(prices.panel("close", vintage="latest"))[symbols]
    volume = daily(prices.panel("volume", vintage="first_release"), how="sum")[symbols].reindex(close_sig.index)
    fund_daily = fund_daily.reindex(close_sig.index).fillna(0.0)
    if cancelled():
        raise InterruptedError("run cancelled")

    returns = close_pnl.pct_change().fillna(0.0)
    carry_flow = funding_carry(fund_daily)  # per unit of long position
    # every configuration is scored on the same calendar: from the longest warm-up of the grid on
    warmup = max([p["slow_days"], *(GRID["slow_days"] if with_grid else [])])
    valid = returns.index >= close_sig.index[0] + pd.Timedelta(days=warmup)
    impact = SquareRootImpact(
        sigma=trailing_daily_vol(close_sig, bars_per_day=1, window_days=30),
        adv=trailing_adv(close_sig, volume, bars_per_day=1),
    )
    raw_target = _raw_target(close_sig, fund_daily, p)
    weights = _apply_band(raw_target, p["band"])
    book = run_backtest(
        weights[valid], returns[valid], carry=carry_flow[valid], impact=impact, benchmark=returns.mean(axis=1)[valid]
    )
    trials = []
    if with_grid:
        for cfg in grid(p):
            if cancelled():
                raise InterruptedError("run cancelled")
            w = target_weights(close_sig, fund_daily, cfg)
            trials.append({"params": cfg, "book": run_backtest(w[valid], returns[valid], carry=carry_flow[valid])})
    w_held = weights[valid].shift(1).fillna(0.0)
    price_trend_pnl = float((w_held * returns[valid]).sum().sum())
    funding_pnl = float((w_held * carry_flow[valid]).sum().sum())
    pnl_denom = abs(price_trend_pnl) + abs(funding_pnl)
    carry_pnl_share = float(funding_pnl / pnl_denom) if pnl_denom > 0 else 0.0
    realized_ann_vol = float(book["gross_return"].std(ddof=1) * np.sqrt(365.0)) if len(book) > 1 else None
    tvol = float(p["target_vol"])
    vol_target_ratio = float(realized_ann_vol / tvol) if realized_ann_vol is not None and tvol > 0 else None
    funding_basis_capture_bps_yr = float(funding_pnl / max(len(book) / 365.0, 1e-9) * 1e4)
    w_to = float(weights[valid].diff().abs().sum().sum())
    raw_to = float(raw_target[valid].diff().abs().sum().sum())
    band_turnover_saved_pct = float(1.0 - w_to / max(raw_to, 1e-12))
    mean_to = float(book["turnover"].mean())
    avg_holding_days = float(2.0 * book["gross_exposure"].mean() / max(mean_to, 1e-12)) if mean_to > 0 else None
    crowd = fund_daily[valid].abs().mean(axis=1)
    crowd_med = float(crowd.median()) if len(crowd) else 0.0
    gross_s = book["gross_return"]
    hi_r = gross_s[crowd >= crowd_med].to_numpy(dtype=float)
    lo_r = gross_s[crowd < crowd_med].to_numpy(dtype=float)
    hi_sr = float(stats.sharpe(hi_r, 365.0)) if hi_r.size > 1 else None
    lo_sr = float(stats.sharpe(lo_r, 365.0)) if lo_r.size > 1 else None
    return {
        "book": book,
        "signals": weight_changes(weights[valid]),
        "trials": trials,
        "diagnostics": {
            "rebalances": int((book["turnover"] > 0).sum()),
            "price_trend_pnl": price_trend_pnl,
            "funding_pnl": funding_pnl,
            "carry_pnl_share": carry_pnl_share,
            "realized_ann_vol": realized_ann_vol,
            "vol_target_ratio": vol_target_ratio,
            "funding_basis_capture_bps_yr": funding_basis_capture_bps_yr,
            "band_turnover_saved_pct": band_turnover_saved_pct,
            "avg_holding_days": avg_holding_days,
            "high_funding_sharpe": hi_sr if hi_sr is not None and np.isfinite(hi_sr) else None,
            "low_funding_sharpe": lo_sr if lo_sr is not None and np.isfinite(lo_sr) else None,
            "avg_gross_exposure": float(book["gross_exposure"].mean()),
        },
    }


def _raw_target(close_sig: pd.DataFrame, fund_daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Unbanded vol-targeted trend + carry target (causal: data up to t)."""
    symbols = list(close_sig.columns)
    logp = np.log(close_sig)
    trend = logp.ewm(span=p["fast_days"], adjust=False).mean() - logp.ewm(span=p["slow_days"], adjust=False).mean()
    r_daily = close_sig.pct_change()
    vol = r_daily.ewm(span=30, adjust=False, min_periods=20).std() * np.sqrt(365.0)
    trend_signal = np.tanh(trend / (vol / np.sqrt(365.0) * np.sqrt(p["slow_days"])))

    roll = fund_daily.rolling(p["carry_lookback_days"], min_periods=30)
    carry_z = ((fund_daily - roll.mean()) / roll.std()).clip(-2, 2) / 2.0
    raw = (1.0 - p["carry_weight"]) * trend_signal - p["carry_weight"] * carry_z
    target = (raw * (p["target_vol"] / vol)).clip(-p["max_leverage"], p["max_leverage"]) / len(symbols)
    return target.fillna(0.0)


def _apply_band(target: pd.DataFrame, band: float) -> pd.DataFrame:
    """No-trade band: only move to the new target when it drifted far enough."""
    symbols = list(target.columns)
    w = np.zeros_like(target.to_numpy())
    cur = np.zeros(len(symbols))
    for i, row in enumerate(target.to_numpy()):
        move = np.abs(row - cur) > band / len(symbols)
        cur = np.where(move, row, cur)
        w[i] = cur
    return pd.DataFrame(w, index=target.index, columns=symbols)


def target_weights(close_sig: pd.DataFrame, fund_daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Vol-targeted trend + carry target, moved only outside the no-trade band (causal: data up to t)."""
    return _apply_band(_raw_target(close_sig, fund_daily, p), p["band"])
