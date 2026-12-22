"""Causal Ehlers 2-pole SuperSmoother + perpetual funding carry (M09 offspring).

Promoted from ``strat-trend-carry`` via ``OP_DSP_FILTER_SWAP`` during the deterministic
zero-LLM pre-cutoff mutation campaign (``M09-TC-SUPERSMOOTHER``).

Pure strategy logic (no I/O):
* Signals read strictly ``first_release`` daily UTC close, volume, and funding rate.
* P&L reads ``latest`` daily UTC close plus funding cash flow ``carry = -funding_rate``.
* Dual causal 2-pole Ehlers SuperSmoother low-pass filters (``scipy.signal.sosfilt`` via
  ``qsp_core.dsp.causal_iir_lowpass(..., kind='supersmoother')``) replace lagged dual-EMA
  smoothing to reduce phase-lag whipsaws.
* Strict single-asset guardrail ``|w_{i,t}| <= 0.25`` and per-asset L1 no-trade deadband.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from qsp_core import dsp, stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, funding_carry, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes

DEFAULTS = {
    "fast_period": 16.0,
    "slow_period": 64.0,
    "carry_weight": 0.25,
    "carry_lookback_days": 90,
    "vol_span": 30,
    "target_vol": 0.25,
    "max_weight": 0.25,
    "band": 0.04,
}

GRID = {"fast_period": [12.0, 16.0], "slow_period": [48.0, 64.0]}


def grid(params: dict) -> list[dict]:
    """Every configuration of the 4-trial ``GRID`` with remaining parameters fixed."""
    return [{**params, "fast_period": f, "slow_period": s} for f in GRID["fast_period"] for s in GRID["slow_period"]]


def daily(panel: pd.DataFrame, how: str = "last") -> pd.DataFrame:
    """Daily bars labelled at the 00:00 UTC close using fixed 24h bins (no future label)."""
    if panel.empty:
        return panel.copy()
    grouped = panel.resample("24h", label="right", closed="right")
    out = grouped.last() if how == "last" else grouped.sum(min_count=1)
    return out[out.index <= panel.index.max()]


def _supersmoother_crossover(close_sig: pd.DataFrame, fast_period: float, slow_period: float) -> pd.DataFrame:
    """Strictly causal 2-pole Ehlers SuperSmoother crossover on log-prices via ``sosfilt``."""
    fp = max(4.0, float(fast_period))
    sp = max(fp + 4.0, float(slow_period))
    logp = np.log(close_sig.astype(float).where(close_sig > 0.0))
    out = pd.DataFrame(np.nan, index=close_sig.index, columns=close_sig.columns, dtype=float)
    for col in close_sig.columns:
        s = logp[col].to_numpy(dtype=float)
        ok = np.isfinite(s)
        if int(ok.sum()) < max(16, int(sp // 2)):
            continue
        first_i = int(np.argmax(ok))
        # Causal ffill strictly after first valid bar to keep sosfilt state continuous;
        # output is masked back to finite raw bars below.
        seg = pd.Series(s[first_i:]).ffill().to_numpy(dtype=float)
        ss_fast = np.asarray(dsp.causal_iir_lowpass(seg, cutoff_period=fp, kind="supersmoother"), dtype=float)
        ss_slow = np.asarray(dsp.causal_iir_lowpass(seg, cutoff_period=sp, kind="supersmoother"), dtype=float)
        diff = np.where(ok[first_i:], ss_fast - ss_slow, np.nan)
        out.iloc[first_i:, out.columns.get_loc(col)] = diff
    return out


def _phase_lag_gain_days(fast_period: float, slow_period: float) -> float:
    """Analytical mid-band group-delay reduction of SuperSmoother vs matched-span EMA (days)."""
    ema_fast_gd = max(0.0, (float(fast_period) - 1.0) / 2.0)
    ema_slow_gd = max(0.0, (float(slow_period) - 1.0) / 2.0)
    ss_fast_gd = math.sqrt(2.0) * float(fast_period) / (2.0 * math.pi)
    ss_slow_gd = math.sqrt(2.0) * float(slow_period) / (2.0 * math.pi)
    ema_diff = 0.5 * (ema_fast_gd + ema_slow_gd)
    ss_diff = 0.5 * (ss_fast_gd + ss_slow_gd)
    return float(max(0.0, ema_diff - ss_diff))


def _raw_target(close_sig: pd.DataFrame, fund_daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Unbanded vol-targeted Ehlers SuperSmoother + funding carry target (strictly causal)."""
    symbols = list(close_sig.columns)
    if not symbols or close_sig.empty:
        return pd.DataFrame(0.0, index=close_sig.index, columns=symbols)

    trend = _supersmoother_crossover(close_sig, float(p["fast_period"]), float(p["slow_period"]))
    r_daily = close_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    vol_span = max(10, int(p.get("vol_span", 30)))
    vol_daily = r_daily.ewm(span=vol_span, adjust=False, min_periods=max(10, vol_span // 2)).std()
    vol_ann = vol_daily * math.sqrt(365.0)
    norm = (vol_daily * math.sqrt(float(p["slow_period"]))).clip(lower=1e-6)
    ss_signal = np.tanh(trend / norm)

    lb = max(20, int(p.get("carry_lookback_days", 90)))
    roll = fund_daily.rolling(lb, min_periods=min(30, lb // 2))
    carry_z = ((fund_daily - roll.mean()) / roll.std(ddof=1).clip(lower=1e-10)).clip(-2.0, 2.0) / 2.0
    carry_z = carry_z.fillna(0.0)

    cw = max(0.0, min(1.0, float(p["carry_weight"])))
    raw = (1.0 - cw) * ss_signal - cw * carry_z
    cap = min(0.25, max(1e-4, float(p.get("max_weight", 0.25))))
    scale = float(p["target_vol"]) / vol_ann.clip(lower=1e-4)
    target = (raw * scale / max(1, len(symbols))).clip(-cap, cap)
    valid = close_sig.notna() & np.isfinite(close_sig.to_numpy(dtype=float))
    return target.where(valid, 0.0).fillna(0.0)


def _apply_band(target: pd.DataFrame, band: float, max_weight: float = 0.25) -> pd.DataFrame:
    """Per-asset L1 no-trade deadband keeping positions bounded by ``|w_i| <= 0.25``."""
    symbols = list(target.columns)
    arr = target.to_numpy(dtype=float)
    out = np.zeros_like(arr)
    cur = np.zeros(len(symbols), dtype=float)
    cap = min(0.25, max(1e-4, float(max_weight)))
    db = max(0.0, float(band))
    for i, row in enumerate(arr):
        move = (np.abs(row - cur) > db) | (np.abs(row) <= 1e-12)
        cur = np.clip(np.where(move, row, cur), -cap, cap)
        out[i] = cur
    return pd.DataFrame(out, index=target.index, columns=symbols)


def target_weights(close_sig: pd.DataFrame, fund_daily: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Vol-targeted SuperSmoother + carry weights after per-asset L1 deadband."""
    return _apply_band(_raw_target(close_sig, fund_daily, p), float(p["band"]), float(p.get("max_weight", 0.25)))


def run(
    prices: PointInTimeView,
    funding: PointInTimeView,
    params: dict | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
) -> dict:
    p = {**DEFAULTS, **(params or {})}
    fund_daily = daily(funding.panel("funding_rate", vintage="first_release"), how="sum")
    symbols = [s for s in fund_daily.columns]
    close_sig = daily(prices.panel("close", vintage="first_release"))[symbols]
    close_pnl = daily(prices.panel("close", vintage="latest"))[symbols]
    volume = daily(prices.panel("volume", vintage="first_release"), how="sum")[symbols].reindex(close_sig.index)
    fund_daily = fund_daily.reindex(close_sig.index).fillna(0.0)
    if cancelled():
        raise InterruptedError("run cancelled")

    returns = close_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    carry_flow = funding_carry(fund_daily)  # -funding_rate per unit of long position
    warmup = int(max([float(p["slow_period"]), *(GRID["slow_period"] if with_grid else [])]))
    valid = returns.index >= close_sig.index[0] + pd.Timedelta(days=warmup)

    impact = SquareRootImpact(
        sigma=trailing_daily_vol(close_sig, bars_per_day=1, window_days=30),
        adv=trailing_adv(close_sig, volume, bars_per_day=1),
    )
    raw_target = _raw_target(close_sig, fund_daily, p)
    weights = _apply_band(raw_target, float(p["band"]), float(p.get("max_weight", 0.25)))
    book = run_backtest(
        weights[valid],
        returns[valid],
        carry=carry_flow[valid],
        impact=impact,
        benchmark=returns.mean(axis=1)[valid],
        lag=1,
    )

    trials = []
    if with_grid:
        for cfg in grid(p):
            if cancelled():
                raise InterruptedError("run cancelled")
            w = target_weights(close_sig, fund_daily, cfg)
            trials.append(
                {
                    "params": cfg,
                    "book": run_backtest(w[valid], returns[valid], carry=carry_flow[valid], lag=1),
                }
            )

    w_held = weights[valid].shift(1).fillna(0.0)
    price_trend_pnl = float((w_held * returns[valid]).sum().sum())
    funding_pnl = float((w_held * carry_flow[valid]).sum().sum())
    pnl_denom = abs(price_trend_pnl) + abs(funding_pnl)
    carry_pnl_share = float(funding_pnl / pnl_denom) if pnl_denom > 0 else 0.0
    realized_ann_vol = float(book["gross_return"].std(ddof=1) * math.sqrt(365.0)) if len(book) > 1 else None
    funding_basis_capture_bps_yr = float(funding_pnl / max(len(book) / 365.0, 1e-9) * 1e4)
    w_to = float(weights[valid].diff().abs().sum().sum())
    raw_to = float(raw_target[valid].diff().abs().sum().sum())
    band_turnover_saved_pct = float(1.0 - w_to / max(raw_to, 1e-12)) if raw_to > 1e-12 else 0.0
    mean_to = float(book["turnover"].mean())
    avg_holding_days = float(2.0 * book["gross_exposure"].mean() / max(mean_to, 1e-12)) if mean_to > 0 else None
    phase_gain = _phase_lag_gain_days(float(p["fast_period"]), float(p["slow_period"]))

    last_weights = (
        {str(k): float(v) for k, v in weights[valid].iloc[-1].items() if abs(float(v)) > 1e-9}
        if len(weights[valid])
        else {}
    )
    sr_gross = float(stats.sharpe(book["gross_return"].to_numpy(dtype=float), 365.0)) if len(book) > 1 else None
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
            "funding_basis_capture_bps_yr": funding_basis_capture_bps_yr,
            "band_turnover_saved_pct": band_turnover_saved_pct,
            "avg_holding_days": avg_holding_days,
            "phase_lag_gain_days": phase_gain,
            "avg_gross_exposure": float(book["gross_exposure"].mean()),
            "gross_sharpe": sr_gross if sr_gross is not None and math.isfinite(sr_gross) else None,
            "last_weights": last_weights,
        },
    }
