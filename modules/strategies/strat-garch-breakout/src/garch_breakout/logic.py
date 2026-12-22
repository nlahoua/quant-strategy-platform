"""GARCH volatility breakout – pure strategy logic (no I/O).

Hypothesis: an hourly move that is large *relative to the GARCH forecast of its volatility* carries
short-horizon continuation. Enter in the direction of the shock, hold for ``hold_hours``.

Causality:
* GARCH(1,1) parameters are refitted weekly on the trailing window **as known at the refit time**
  (``PointInTimeView.panel_as_of``), so a later revision never leaks into an earlier fit.
* Between refits the conditional variance is filtered forward bar by bar: the forecast for hour t uses
  returns up to t-1 only.
* Signals use the first-release (real-time) vintage; P&L is marked on the latest revised prices.
* The engine executes a decision taken at the close of t at t+1.

Validation (M3): the same run evaluates the whole grid ``GRID`` (threshold x holding period, the 12 trials the
manifest declares). The GARCH forecast does not depend on these two parameters, so it is computed once.
Costs: square-root impact from trailing hourly volatility and dollar volume; benchmark = the equal-weight
universe, rebalanced every bar.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from qsp_core import metrics
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes

DEFAULTS = {
    "threshold": 2.0,  # breakout size in forecast sigmas
    "hold_hours": 6,
    "refit_days": 7,
    "window_days": 60,
}

GRID = {"threshold": [1.5, 2.0, 2.5, 3.0], "hold_hours": [3, 6, 12]}


def grid(params: dict) -> list[dict]:
    """Every configuration of ``GRID`` with the remaining parameters fixed at ``params``."""
    return [{**params, "threshold": t, "hold_hours": h} for t in GRID["threshold"] for h in GRID["hold_hours"]]


def _fit_garch(returns: np.ndarray) -> tuple[float, float, float]:
    """(omega, alpha, beta) of a zero-mean GARCH(1,1) with Student-t errors, on returns in percent."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(returns * 100.0, mean="Zero", vol="GARCH", p=1, q=1, dist="t", rescale=False).fit(
            disp="off", show_warning=False
        )
    p = res.params
    return float(p["omega"]) / 1e4, float(p["alpha[1]"]), float(p["beta[1]"])


def hourly(panel: pd.DataFrame) -> pd.DataFrame:
    """5-minute close panel -> hourly closes labelled at the hour's close. An hour that has not closed yet (data
    ending mid-hour, as live data does) has no bar: its label would lie in the future."""
    out = panel.resample("1h", label="right", closed="right").last()
    return out[out.index <= panel.index.max()]


def positions(z: np.ndarray, threshold: float, hold_hours: int) -> np.ndarray:
    """Enter in the direction of a shock beyond ``threshold`` sigmas, hold for ``hold_hours`` bars."""
    pos = np.zeros(z.size)
    remaining = 0
    side = 0.0
    for i in range(z.size):
        if np.isfinite(z[i]) and abs(z[i]) > threshold:
            side, remaining = float(np.sign(z[i])), int(hold_hours)
        pos[i] = side if remaining > 0 else 0.0
        remaining = max(remaining - 1, 0)
    return pos


def hourly_sum(panel: pd.DataFrame) -> pd.DataFrame:
    """5-minute volumes -> hourly sums labelled at the hour's close (only closed hours)."""
    out = panel.resample("1h", label="right", closed="right").sum(min_count=1)
    return out[out.index <= panel.index.max()]


def run(view: PointInTimeView, params: dict | None = None, cancelled=lambda: False, with_grid: bool = True) -> dict:
    p = {**DEFAULTS, **(params or {})}
    as_of = view.as_of
    # vintage used for signals: first release (what a live system saw at each bar)
    first = hourly(view.panel("close", vintage="first_release"))
    pnl_close = hourly(view.panel("close", vintage="latest"))
    symbols = list(pnl_close.columns)
    r_sig = np.log(first).diff()
    start = r_sig.index[0] + pd.Timedelta(days=p["window_days"])
    refit_times = pd.date_range(start.ceil("1D"), as_of, freq=f"{p['refit_days']}D")

    sigma_fc = pd.DataFrame(np.nan, index=r_sig.index, columns=symbols)
    fits: list[dict] = []
    for sym in symbols:
        r = r_sig[sym].to_numpy()
        idx = r_sig.index
        var_fc = np.full(r.size, np.nan)
        for k, t_fit in enumerate(refit_times):
            if cancelled():
                raise InterruptedError("run cancelled")
            # exact vintage at the refit time, trailing window only
            vintage = hourly(view.panel_as_of("close", t_fit)[[sym]])[sym]
            window = np.log(vintage).diff().loc[t_fit - pd.Timedelta(days=p["window_days"]) : t_fit].dropna()
            omega, alpha, beta = _fit_garch(window.to_numpy())
            fits.append({"symbol": sym, "t": t_fit.isoformat(), "omega": omega, "alpha": alpha, "beta": beta})
            lo = int(idx.searchsorted(t_fit, side="right"))
            hi = int(idx.searchsorted(refit_times[k + 1], side="right")) if k + 1 < len(refit_times) else r.size
            var = float(np.nanvar(window.to_numpy()))
            prev = float(window.iloc[-1])
            for i in range(lo, hi):  # forecast for bar i uses information up to bar i-1
                var = omega + alpha * prev * prev + beta * var
                var_fc[i] = var
                prev = r[i] if np.isfinite(r[i]) else 0.0
        sigma_fc[sym] = np.sqrt(var_fc)
    z = r_sig / sigma_fc

    def weights_for(cfg: dict) -> pd.DataFrame:
        w = pd.DataFrame(0.0, index=r_sig.index, columns=symbols)
        for sym in symbols:
            w[sym] = positions(z[sym].to_numpy(), cfg["threshold"], cfg["hold_hours"]) / len(symbols)
        return w

    weights = weights_for(p)
    returns = pnl_close.pct_change().fillna(0.0)
    valid = returns.index >= start
    # costs: inputs known before each bar (signal vintage, lagged inside the estimators)
    volume = hourly_sum(view.panel("volume", vintage="first_release"))[symbols].reindex(first.index)
    impact = SquareRootImpact(
        sigma=trailing_daily_vol(first, bars_per_day=24), adv=trailing_adv(first, volume, bars_per_day=24)
    )
    benchmark = returns.mean(axis=1)
    book = run_backtest(weights[valid], returns[valid], impact=impact, benchmark=benchmark[valid])
    signals = weight_changes(weights[valid])
    trials = []
    if with_grid:
        for cfg in grid(p):
            if cancelled():
                raise InterruptedError("run cancelled")
            trials.append({"params": cfg, "book": run_backtest(weights_for(cfg)[valid], returns[valid])})
    vol_diag = _vol_forecast_diagnostics(r_sig[valid], sigma_fc[valid], r_sig)
    trades = int((book["turnover"] > 0).sum())
    active_gross = book.loc[book["gross_exposure"] > 0, "gross_return"]
    w_lag = weights[valid].shift(1).fillna(0.0)
    pnl_mat = w_lag * returns[valid]
    long_gross_pnl = float(pnl_mat.where(w_lag > 0, 0.0).sum().sum())
    short_gross_pnl = float(pnl_mat.where(w_lag < 0, 0.0).sum().sum())
    side_denom = abs(long_gross_pnl) + abs(short_gross_pnl)
    converged = [f["omega"] > 0 and f["alpha"] >= 0 and f["beta"] >= 0 and (f["alpha"] + f["beta"]) < 1.0 for f in fits]
    return {
        "book": book,
        "signals": signals,
        "trials": trials,
        "diagnostics": {
            "refits": len(fits),
            "mean_alpha": float(np.mean([f["alpha"] for f in fits])) if fits else None,
            "mean_beta": float(np.mean([f["beta"] for f in fits])) if fits else None,
            "convergence_rate": float(np.mean(converged)) if fits else None,
            "mean_persistence": float(np.mean([f["alpha"] + f["beta"] for f in fits])) if fits else None,
            "trades": trades,
            "trades_per_day": float(trades / max(len(book) / 24.0, 1e-9)),
            "mean_trade_gross_bps": float((book["gross_return"].sum() / max(book["turnover"].sum(), 1e-12)) * 1e4),
            "mean_bar_active_gross_bps": float(active_gross.mean() * 1e4) if len(active_gross) else None,
            "long_gross_pnl": long_gross_pnl,
            "short_gross_pnl": short_gross_pnl,
            "long_pnl_share": float(long_gross_pnl / side_denom) if side_denom > 0 else 0.0,
            "short_pnl_share": float(short_gross_pnl / side_denom) if side_denom > 0 else 0.0,
            **vol_diag,
        },
    }


def _ewma_var_causal(r_full: pd.Series, lam: float = 0.94) -> pd.Series:
    """Strictly causal EWMA variance: h[t] = lam * h[t-1] + (1 - lam) * r[t-1]^2."""
    arr = r_full.to_numpy(dtype=float)
    out = np.full(arr.size, np.nan)
    h = np.nan
    for t in range(1, arr.size):
        prev = arr[t - 1]
        if np.isfinite(prev):
            r2_prev = prev * prev
            if np.isfinite(h):
                h = lam * h + (1.0 - lam) * r2_prev
            elif r2_prev > 0.0:
                h = r2_prev
        if np.isfinite(h):
            out[t] = h
    return pd.Series(out, index=r_full.index)


def _vol_forecast_diagnostics(
    r_valid: pd.DataFrame, sigma_valid: pd.DataFrame, r_full: pd.DataFrame
) -> dict[str, float | None]:
    """QLIKE, MSE, Mincer-Zarnowitz R^2 and Diebold-Mariano NW t-stat vs causal EWMA(0.94)."""
    empty: dict[str, float | None] = {"qlike": None, "mse": None, "mz_r2": None, "dm_t_vs_ewma": None}
    if r_valid.empty:
        return empty
    h_fc = (sigma_valid**2).to_numpy(dtype=float)
    rv = (r_valid**2).to_numpy(dtype=float)
    h_ewma = np.column_stack(
        [_ewma_var_causal(r_full[sym], 0.94).reindex(r_valid.index).to_numpy(dtype=float) for sym in r_valid.columns]
    )
    mask = np.isfinite(h_fc) & (h_fc > 0.0) & np.isfinite(h_ewma) & (h_ewma > 0.0) & np.isfinite(rv)
    if not mask.any():
        return empty
    with np.errstate(divide="ignore", invalid="ignore"):
        qlike_g = np.where(
            mask, np.log(np.where(mask, h_fc, 1.0)) + np.where(mask, rv, 0.0) / np.where(mask, h_fc, 1.0), np.nan
        )
        qlike_e = np.where(
            mask, np.log(np.where(mask, h_ewma, 1.0)) + np.where(mask, rv, 0.0) / np.where(mask, h_ewma, 1.0), np.nan
        )
    qlike = float(np.mean(qlike_g[mask]))
    mse = float(np.mean((rv[mask] - h_fc[mask]) ** 2))
    mz_reg = metrics.ols_newey_west(rv[mask], h_fc[mask])
    mz_r2 = float(mz_reg.r2) if np.isfinite(mz_reg.r2) else None
    has_any = mask.any(axis=1)
    d_bar = np.nanmean(qlike_g[has_any] - qlike_e[has_any], axis=1)
    d_valid = d_bar[np.isfinite(d_bar)]
    dm_t: float | None = None
    if d_valid.size > 2:
        dm_reg = metrics.ols_newey_west(d_valid, np.empty((d_valid.size, 0)))
        if np.isfinite(dm_reg.t[0]):
            dm_t = float(dm_reg.t[0])
    return {"qlike": qlike, "mse": mse, "mz_r2": mz_r2, "dm_t_vs_ewma": dm_t}
