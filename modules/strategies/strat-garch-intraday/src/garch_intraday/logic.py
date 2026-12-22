"""Course Strategy S3: Daily GARCH(1,1) volatility regime + 5-minute intraday technicals (no I/O).

Hypothesis:
    When the one-day-ahead GARCH(1,1) variance forecast deviates strongly from trailing rolling
    variance (the *prediction premium*), a volatility regime shift is underway. Combining this
    daily regime direction with 5-minute intraday oversold/overbought technical confirmation
    (Wilder RSI + Bollinger Bands) produces intraday mean-reversion entries flattened before
    the UTC session boundary (zero overnight inventory).

Modes (Tutorial vs. Hardened):
    * ``tutorial``: unscaled positions, full-sample z-score of the prediction premium
      (deliberate look-ahead), non-causal in-sample GARCH fit, no session-end flattening,
      no volatility targeting.
    * ``hardened``: strictly causal ``PointInTimeView.panel_as_of`` weekly Student-t GARCH(1,1)
      refits, causal rolling z-score (ddof=1), 5-min Wilder RSI (n=20) & Bollinger Bands
      (n=20, k=2.0, ddof=0), UTC session-end flattening via ``qsp_core.engine.flatten_at``,
      GARCH volatility targeting, execution ``lag >= 1``, square-root market impact, and
      full 9-configuration grid evaluation for DSR / CSCV-PBO accounting.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from arch import arch_model
from qsp_core import features, metrics, sim, stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, trailing_adv, trailing_daily_vol
from qsp_core.engine import breakeven_cost_bps, flatten_at, run_backtest, session_ends, weight_changes

BARS_PER_DAY = 288
ANNUAL_DAYS = 365.0
POST_PUB_START = pd.Timestamp("2023-11-01", tz="UTC")

DEFAULTS: dict[str, Any] = {
    "prem_z": 1.0,
    "rsi_band": 30.0,
    "window_days": 180,
    "prem_window_days": 90,
    "refit_days": 7,
    "rsi_n": 20,
    "bb_n": 20,
    "bb_k": 2.0,
    "target_vol": 0.25,
    "max_leverage": 1.0,
    "mode": "hardened",
}

GRID: dict[str, list[float]] = {
    "prem_z": [0.75, 1.0, 1.5],
    "rsi_band": [25.0, 30.0, 35.0],
}


@dataclass(frozen=True)
class Flags:
    causal_garch: bool
    causal_zscore: bool
    session_flatten: bool
    vol_target: bool


TUTORIAL = Flags(causal_garch=False, causal_zscore=False, session_flatten=False, vol_target=False)
HARDENED = Flags(causal_garch=True, causal_zscore=True, session_flatten=True, vol_target=True)

WATERFALL: tuple[tuple[str, Flags], ...] = (
    ("tutorial: full-sample GARCH & z-score, no flatten, no vol-target", TUTORIAL),
    ("+ causal rolling GARCH(1,1) refits (panel_as_of)", Flags(True, False, False, False)),
    ("+ causal prediction-premium z-score (ddof=1)", Flags(True, True, False, False)),
    ("+ UTC session-end flattening (zero overnight)", Flags(True, True, True, False)),
    ("+ GARCH volatility targeting (hardened)", HARDENED),
)


def grid(params: dict[str, Any]) -> list[dict[str, Any]]:
    """Every configuration in ``GRID`` with remaining parameters fixed at ``params``."""
    return [{**params, "prem_z": pz, "rsi_band": rb} for pz in GRID["prem_z"] for rb in GRID["rsi_band"]]


def _fit_garch(returns: np.ndarray) -> tuple[float, float, float, float, bool]:
    """Fit zero-mean Student-t GARCH(1,1) on daily returns (scaled by 100, ``rescale=False``).

    Returns ``(omega, alpha, beta, nu, converged_ok)`` with ``omega`` converted back to raw
    variance units (``/ 1e4``). Non-converged or non-stationary fits fall back to stationary
    variance weights while flagging ``converged_ok = False``.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    s2 = float(np.var(r, ddof=1)) if r.size >= 2 else 1e-4
    s2 = max(s2, 1e-10)
    if r.size < 40:
        return s2 * 0.06, 0.06, 0.88, 6.0, False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(r * 100.0, mean="zero", vol="garch", p=1, q=1, dist="t", rescale=False).fit(
                disp="off", show_warning=False
            )
        p = res.params
        omega = float(p["omega"]) / 1e4
        alpha = float(p["alpha[1]"])
        beta = float(p["beta[1]"])
        nu = float(p.get("nu", 6.0))
        ok = (
            int(getattr(res, "convergence_flag", 1)) == 0
            and np.isfinite(omega)
            and np.isfinite(alpha)
            and np.isfinite(beta)
            and omega > 0.0
            and alpha >= 0.0
            and beta >= 0.0
            and (alpha + beta) < 1.0
        )
        if ok:
            return omega, alpha, beta, nu, True
    except Exception:
        pass
    return s2 * 0.06, 0.06, 0.88, 6.0, False


def _daily_close(panel: pd.DataFrame) -> pd.DataFrame:
    """5-minute close panel -> closed 24h UTC daily closes labelled at 00:00 UTC."""
    out = panel.resample("24h", label="right", closed="right").last()
    return out[out.index <= panel.index.max()]


def _daily_realized_var(r_5m: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Sum of squared 5-min log returns per UTC day, aligned to close-labelled ``daily_index``."""
    shifted = (r_5m.index - pd.Timedelta(microseconds=1)).floor("1D") + pd.Timedelta(days=1)
    rv = (r_5m**2).groupby(shifted).sum(min_count=1)
    return rv.reindex(daily_index)


def _ewma_var_causal(r_full: pd.Series, lam: float = 0.94) -> pd.Series:
    """Strictly causal EWMA variance: h[d] = lam * h[d-1] + (1 - lam) * r[d-1]^2."""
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
    h_fc: pd.DataFrame,
    rv: pd.DataFrame,
    r_daily_full: pd.DataFrame,
    roll_window: int,
) -> dict[str, float | None]:
    """QLIKE, MSE, Mincer-Zarnowitz R^2 and Diebold-Mariano NW t-stats vs EWMA(0.94) and Rolling Variance."""
    empty: dict[str, float | None] = {
        "qlike": None,
        "mse": None,
        "mz_r2": None,
        "dm_t_vs_ewma": None,
        "dm_t_vs_rolling": None,
    }
    if h_fc.empty or rv.empty:
        return empty

    idx = h_fc.index.intersection(rv.index)
    cols = [c for c in h_fc.columns if c in rv.columns]
    if len(idx) < 5 or not cols:
        return empty

    h_g = h_fc.loc[idx, cols].to_numpy(dtype=float)
    rv_a = rv.loc[idx, cols].to_numpy(dtype=float)
    h_ewma = np.column_stack(
        [_ewma_var_causal(r_daily_full[sym], 0.94).reindex(idx).to_numpy(dtype=float) for sym in cols]
    )
    h_roll_df = r_daily_full[cols].rolling(roll_window, min_periods=max(roll_window // 3, 20)).var(ddof=1).shift(1)
    h_roll = h_roll_df.reindex(idx).to_numpy(dtype=float)

    mask = (
        np.isfinite(h_g)
        & (h_g > 0.0)
        & np.isfinite(rv_a)
        & (rv_a >= 0.0)
        & np.isfinite(h_ewma)
        & (h_ewma > 0.0)
        & np.isfinite(h_roll)
        & (h_roll > 0.0)
    )
    if int(mask.sum()) < 5:
        return empty

    with np.errstate(divide="ignore", invalid="ignore"):
        safe_g = np.where(mask, h_g, 1.0)
        safe_e = np.where(mask, h_ewma, 1.0)
        safe_r = np.where(mask, h_roll, 1.0)
        safe_rv = np.where(mask, rv_a, 0.0)
        qlike_g = np.where(mask, np.log(safe_g) + safe_rv / safe_g, np.nan)
        qlike_e = np.where(mask, np.log(safe_e) + safe_rv / safe_e, np.nan)
        qlike_r = np.where(mask, np.log(safe_r) + safe_rv / safe_r, np.nan)

    qlike = float(np.mean(qlike_g[mask]))
    mse = float(np.mean((rv_a[mask] - h_g[mask]) ** 2))
    mz_reg = metrics.ols_newey_west(rv_a[mask], h_g[mask])
    mz_r2 = float(mz_reg.r2) if np.isfinite(mz_reg.r2) else None

    def _dm_t(other: np.ndarray) -> float | None:
        has_any = mask.any(axis=1)
        d_bar = np.nanmean(qlike_g[has_any] - other[has_any], axis=1)
        d_valid = d_bar[np.isfinite(d_bar)]
        if d_valid.size <= 2:
            return None
        dm_reg = metrics.ols_newey_west(d_valid, np.empty((d_valid.size, 0)))
        return float(dm_reg.t[0]) if np.isfinite(dm_reg.t[0]) else None

    return {
        "qlike": qlike,
        "mse": mse,
        "mz_r2": mz_r2,
        "dm_t_vs_ewma": _dm_t(qlike_e),
        "dm_t_vs_rolling": _dm_t(qlike_r),
    }


def _intraday_positions(
    day_codes: np.ndarray,
    day_sig: np.ndarray,
    intra_sig: np.ndarray,
    flatten_mask: np.ndarray | None,
) -> np.ndarray:
    """Fast intraday state machine: enter on daily/intraday agreement, hold through UTC day."""
    n = day_codes.size
    pos = np.zeros(n, dtype=float)
    cur = 0.0
    prev_day = -1
    for i in range(n):
        d = day_codes[i]
        if d != prev_day:
            cur = 0.0 if flatten_mask is not None else cur
            prev_day = d
        if flatten_mask is not None and flatten_mask[i]:
            cur = 0.0
        elif cur == 0.0:
            ds = day_sig[i]
            if ds != 0.0 and ds == intra_sig[i]:
                cur = ds
        pos[i] = cur
    return pos


def _daily_book(book_5m: pd.DataFrame) -> pd.DataFrame:
    """Compound 5-minute gross returns to UTC daily buckets matching compare.py's convention."""
    bucket = (book_5m.index - pd.Timedelta(microseconds=1)).floor("1D")
    return book_5m.groupby(bucket).agg(
        gross_return=(
            "gross_return",
            lambda s: float(np.expm1(np.sum(np.log(np.maximum(1.0 + s.to_numpy(dtype=float), 1e-9))))),
        ),
        turnover=("turnover", "sum"),
    )


def _ann_stats(daily_gross: pd.Series) -> tuple[float | None, float | None]:
    r = daily_gross.dropna().to_numpy(dtype=float)
    if r.size < 2:
        return None, None
    sr = stats.sharpe(r, ANNUAL_DAYS)
    cg = stats.cagr(r, ANNUAL_DAYS)
    return (
        float(sr) if np.isfinite(sr) else None,
        float(cg) if np.isfinite(cg) else None,
    )


def _fit_daily_garch_forecasts(
    view: PointInTimeView,
    daily_close: pd.DataFrame,
    r_daily: pd.DataFrame,
    window_days: int,
    refit_days: int,
    causal: bool,
    cancelled=lambda: False,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Produce daily one-step-ahead conditional variance forecast ``h_fc`` aligned at bar close.

    ``h_fc.loc[d_label]`` is computed strictly from information up to ``d_label`` (if ``causal``)
    and forecasts the variance of the *next* UTC day (labelled ``d_label + 1D``).
    """
    symbols = list(daily_close.columns)
    d_idx = daily_close.index
    h_fc = pd.DataFrame(np.nan, index=d_idx, columns=symbols)
    fits: list[dict[str, Any]] = []
    if len(d_idx) <= window_days + 2:
        return h_fc, fits

    if not causal:
        # Tutorial mode: single full-sample GARCH fit (deliberate look-ahead)
        for sym in symbols:
            r = r_daily[sym].to_numpy(dtype=float)
            omega, alpha, beta, nu, ok = _fit_garch(r)
            fits.append(
                {
                    "symbol": sym,
                    "t": d_idx[-1].isoformat(),
                    "omega": omega,
                    "alpha": alpha,
                    "beta": beta,
                    "nu": nu,
                    "converged_ok": ok,
                }
            )
            var = float(np.nanvar(r)) if np.isfinite(r).any() else 1e-4
            out = np.full(r.size, np.nan)
            for i in range(r.size):
                prev = r[i] if np.isfinite(r[i]) else 0.0
                var = omega + alpha * prev * prev + beta * var
                out[i] = var
            h_fc[sym] = out
        return h_fc, fits

    start = d_idx[0] + pd.Timedelta(days=window_days)
    as_of = view.as_of
    refit_times = pd.date_range(start.ceil("1D"), min(as_of, d_idx[-1]), freq=f"{refit_days}D")
    # Build first-release daily cache only when revisions do not affect t_fit
    revs = view.revisions()
    rev_times = revs["knowledge_time"] if not revs.empty else None

    for sym in symbols:
        r_arr = r_daily[sym].to_numpy(dtype=float)
        var_arr = np.full(r_arr.size, np.nan)
        for k, t_fit in enumerate(refit_times):
            if cancelled():
                raise InterruptedError("run cancelled")
            win_start = t_fit - pd.Timedelta(days=window_days + 2)
            has_rev = rev_times is not None and bool((rev_times <= t_fit).any())
            if has_rev:
                vintage_5m = view.panel_as_of("close", t_fit)[[sym]].loc[win_start:t_fit]
                vintage_d = _daily_close(vintage_5m)[sym]
            else:
                vintage_d = daily_close[sym].loc[win_start:t_fit]
            win = np.log(vintage_d).diff().dropna().iloc[-window_days:]
            if win.size < 40:
                continue
            omega, alpha, beta, nu, ok = _fit_garch(win.to_numpy(dtype=float))
            fits.append(
                {
                    "symbol": sym,
                    "t": t_fit.isoformat(),
                    "omega": omega,
                    "alpha": alpha,
                    "beta": beta,
                    "nu": nu,
                    "converged_ok": ok,
                }
            )
            lo = int(d_idx.searchsorted(t_fit, side="left"))
            hi = int(d_idx.searchsorted(refit_times[k + 1], side="left")) if k + 1 < len(refit_times) else r_arr.size
            win_arr = win.to_numpy(dtype=float)
            # Filter causally through win[:-1] so var entering r_arr[lo] equals h_{d|d-1} at t_fit
            var = float(np.nanvar(win_arr))
            for r_prev in win_arr[:-1]:
                rp = float(r_prev) if np.isfinite(r_prev) else 0.0
                var = omega + alpha * rp * rp + beta * var
            for i in range(lo, hi):
                prev = r_arr[i] if np.isfinite(r_arr[i]) else 0.0
                var = omega + alpha * prev * prev + beta * var
                var_arr[i] = var
        h_fc[sym] = var_arr
    return h_fc, fits


def _regime_signal_daily(
    h_fc: pd.DataFrame,
    r_daily: pd.DataFrame,
    window_days: int,
    prem_window_days: int,
    prem_z: float,
    causal_zscore: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute prediction premium z-score and daily regime signal aligned to the *next* UTC day.

    Returns ``(day_sig_next, h_next)`` where index ``d_label`` holds the value used during the
    UTC day ending at ``d_label`` (shifted forward by 1 daily bar from the forecast close).
    """
    roll_var = r_daily.rolling(window_days, min_periods=max(window_days // 3, 20)).var(ddof=1)
    prem = (h_fc - roll_var) / roll_var.where(roll_var > 0.0, np.nan)
    if causal_zscore:
        mu = prem.rolling(prem_window_days, min_periods=max(prem_window_days // 3, 20)).mean()
        sd = prem.rolling(prem_window_days, min_periods=max(prem_window_days // 3, 20)).std(ddof=1)
        z_prem = (prem - mu) / sd.where(sd > 0.0, np.nan)
    else:
        # Tutorial mode: full-sample mean/std (deliberate look-ahead)
        mu = prem.mean()
        sd = prem.std(ddof=1)
        z_prem = (prem - mu) / sd.where(sd > 0.0, np.nan)
    sig = pd.DataFrame(0.0, index=prem.index, columns=prem.columns)
    sig = sig.where(~(z_prem > prem_z), -1.0)
    sig = sig.where(~(z_prem < -prem_z), 1.0)
    # Shift by 1 daily close so forecast at d_close drives bars of UTC day (d_close, d_close + 1D]
    return sig.shift(1).fillna(0.0), h_fc.shift(1)


def _compute_weights(
    day_sig_next: pd.DataFrame,
    h_next: pd.DataFrame,
    intra_sig_by_sym: dict[str, np.ndarray],
    bar_index: pd.DatetimeIndex,
    bar_day_labels: pd.DatetimeIndex,
    symbols: list[str],
    flags: Flags,
    flatten_mask: np.ndarray,
    target_vol: float,
    max_leverage: float,
) -> pd.DataFrame:
    n_sym = max(len(symbols), 1)
    day_codes = bar_day_labels.asi8
    w = pd.DataFrame(0.0, index=bar_index, columns=symbols)
    fm = flatten_mask if flags.session_flatten else None

    for sym in symbols:
        ds = day_sig_next[sym].reindex(bar_day_labels).fillna(0.0).to_numpy(dtype=float)
        pos = _intraday_positions(day_codes, ds, intra_sig_by_sym[sym], fm)
        if flags.vol_target:
            hv = h_next[sym].reindex(bar_day_labels).to_numpy(dtype=float)
            ann_vol = np.sqrt(np.maximum(hv, 1e-12)) * np.sqrt(ANNUAL_DAYS)
            scale = np.where(np.isfinite(hv) & (hv > 0.0), np.minimum(target_vol / ann_vol, max_leverage), 0.0)
            w[sym] = (pos / n_sym) * scale
        else:
            w[sym] = pos / n_sym

    if flags.session_flatten:
        w = flatten_at(w, flatten_mask)
    return w


def run(
    view: PointInTimeView,
    params: dict[str, Any] | None = None,
    *,
    rates_view: PointInTimeView | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
    with_waterfall: bool = True,
) -> dict[str, Any]:
    p = {**DEFAULTS, **(params or {})}
    mode = str(p.get("mode", "hardened")).lower()
    flags = TUTORIAL if mode == "tutorial" else HARDENED

    close_sig = view.panel("close", vintage="first_release")
    close_pnl = view.panel("close", vintage="latest")
    symbols = list(close_pnl.columns)
    idx = close_pnl.index
    if len(idx) < BARS_PER_DAY * 10 or not symbols:
        empty_book = pd.DataFrame(
            {
                "gross_return": pd.Series(dtype=float),
                "turnover": pd.Series(dtype=float),
                "gross_exposure": pd.Series(dtype=float),
                "net_exposure": pd.Series(dtype=float),
            }
        )
        return {"book": empty_book, "signals": pd.DataFrame(), "trials": [], "diagnostics": {}}

    # Daily closes & 5-min returns
    daily_close = _daily_close(close_sig[symbols])
    r_daily = np.log(daily_close).diff()
    r_5m_sig = np.log(close_sig[symbols]).diff()
    returns_5m = close_pnl[symbols].pct_change().fillna(0.0)
    rv_daily = _daily_realized_var(r_5m_sig, daily_close.index)

    # Bar -> UTC day close label matching daily_close.index
    bar_day_labels = (idx - pd.Timedelta(microseconds=1)).floor("1D") + pd.Timedelta(days=1)
    # Flatten at both 23:55 (floor("1D") end) and 00:00 ((ts - 1us).floor("1D") end)
    flatten_mask = session_ends(idx, "1D") | session_ends(idx - pd.Timedelta(microseconds=1), "1D")

    # Intraday technicals (cached across the grid per rsi_band)
    rsi_df = features.rsi(close_sig[symbols], int(p["rsi_n"]))
    bb_lo, _, bb_hi = features.bollinger(close_sig[symbols], int(p["bb_n"]), float(p["bb_k"]))

    def _intra_signals(rsi_band: float) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for sym in symbols:
            c = close_sig[sym]
            rs = rsi_df[sym]
            long_ok = (rs < rsi_band) & (c < bb_lo[sym])
            short_ok = (rs > (100.0 - rsi_band)) & (c > bb_hi[sym])
            arr = np.zeros(len(idx), dtype=float)
            arr[long_ok.to_numpy(dtype=bool, na_value=False)] = 1.0
            arr[short_ok.to_numpy(dtype=bool, na_value=False)] = -1.0
            out[sym] = arr
        return out

    # GARCH forecasts (cached for causal and non-causal if waterfall runs)
    h_causal, fits = _fit_daily_garch_forecasts(
        view,
        daily_close,
        r_daily,
        int(p["window_days"]),
        int(p["refit_days"]),
        causal=flags.causal_garch,
        cancelled=cancelled,
    )
    day_sig_next, h_next = _regime_signal_daily(
        h_causal,
        r_daily,
        int(p["window_days"]),
        int(p["prem_window_days"]),
        float(p["prem_z"]),
        causal_zscore=flags.causal_zscore,
    )

    intra_main = _intra_signals(float(p["rsi_band"]))
    weights = _compute_weights(
        day_sig_next,
        h_next,
        intra_main,
        idx,
        bar_day_labels,
        symbols,
        flags,
        flatten_mask,
        float(p["target_vol"]),
        float(p["max_leverage"]),
    )

    start_bar = idx[0] + pd.Timedelta(days=int(p["window_days"]))
    valid = returns_5m.index >= start_bar
    if not valid.any():
        valid = pd.Series(True, index=returns_5m.index).to_numpy()

    # Square-root impact from causal 5-min trailing volatility & ADV
    volume = view.panel("volume", vintage="first_release")[symbols].reindex(idx)
    impact: SquareRootImpact | None = None
    try:
        sig_est = trailing_daily_vol(close_sig[symbols], bars_per_day=BARS_PER_DAY)
        adv_est = trailing_adv(close_sig[symbols], volume, bars_per_day=BARS_PER_DAY)
        impact = SquareRootImpact(sigma=sig_est, adv=adv_est)
        book = run_backtest(
            weights[valid],
            returns_5m[valid],
            impact=impact,
            benchmark=returns_5m.mean(axis=1)[valid],
        )
    except ValueError:
        impact = None
        book = run_backtest(weights[valid], returns_5m[valid], benchmark=returns_5m.mean(axis=1)[valid])

    signals = weight_changes(weights[valid])

    # Delay test (lag=2)
    book_lag2 = run_backtest(weights[valid], returns_5m[valid], lag=2)
    delay_sr, _ = _ann_stats(_daily_book(book_lag2)["gross_return"])

    # Grid trials (reuses the single GARCH forecast pass)
    trials: list[dict[str, Any]] = []
    if with_grid:
        intra_cache: dict[float, dict[str, np.ndarray]] = {float(p["rsi_band"]): intra_main}
        for cfg in grid(p):
            if cancelled():
                raise InterruptedError("run cancelled")
            rb = float(cfg["rsi_band"])
            if rb not in intra_cache:
                intra_cache[rb] = _intra_signals(rb)
            ds_cfg, hn_cfg = _regime_signal_daily(
                h_causal,
                r_daily,
                int(cfg["window_days"]),
                int(cfg["prem_window_days"]),
                float(cfg["prem_z"]),
                causal_zscore=flags.causal_zscore,
            )
            w_cfg = _compute_weights(
                ds_cfg,
                hn_cfg,
                intra_cache[rb],
                idx,
                bar_day_labels,
                symbols,
                flags,
                flatten_mask,
                float(cfg["target_vol"]),
                float(cfg["max_leverage"]),
            )
            trials.append({"params": cfg, "book": run_backtest(w_cfg[valid], returns_5m[valid])})

    # Tutorial -> Hardened waterfall (on daily compounded gross returns)
    wf_rows: list[dict[str, Any]] = []
    if with_waterfall:
        h_tut = None
        for label, wf_flags in WATERFALL:
            if wf_flags.causal_garch == flags.causal_garch:
                h_use = h_causal
            else:
                if h_tut is None:
                    h_tut, _ = _fit_daily_garch_forecasts(
                        view,
                        daily_close,
                        r_daily,
                        int(p["window_days"]),
                        int(p["refit_days"]),
                        causal=wf_flags.causal_garch,
                        cancelled=cancelled,
                    )
                h_use = h_tut
            ds_wf, hn_wf = _regime_signal_daily(
                h_use,
                r_daily,
                int(p["window_days"]),
                int(p["prem_window_days"]),
                float(p["prem_z"]),
                causal_zscore=wf_flags.causal_zscore,
            )
            w_wf = _compute_weights(
                ds_wf,
                hn_wf,
                intra_main,
                idx,
                bar_day_labels,
                symbols,
                wf_flags,
                flatten_mask,
                float(p["target_vol"]),
                float(p["max_leverage"]),
            )
            b_wf = _daily_book(run_backtest(w_wf[valid], returns_5m[valid]))
            sr_wf, cg_wf = _ann_stats(b_wf["gross_return"])
            wf_rows.append({"step": label, "sharpe": sr_wf, "cagr": cg_wf})

    # Forecast accuracy strictly out-of-sample against 5-min Realized Variance
    vol_diag = _vol_forecast_diagnostics(h_next, rv_daily, r_daily, int(p["window_days"]))

    # Trade & side attribution
    w_lag = weights[valid].shift(1).fillna(0.0)
    pnl_mat = w_lag * returns_5m[valid]
    long_gross_pnl = float(pnl_mat.where(w_lag > 0, 0.0).sum().sum())
    short_gross_pnl = float(pnl_mat.where(w_lag < 0, 0.0).sum().sum())
    side_denom = abs(long_gross_pnl) + abs(short_gross_pnl)

    daily_bk = _daily_book(book)
    n_days = max(len(daily_bk), 1)
    trades = int((book["turnover"] > 1e-12).sum())
    round_trips = float(book["turnover"].sum() / 2.0)
    gross_sum = float(book["gross_return"].sum())
    mean_trade_gross_bps = float((gross_sum / max(round_trips, 1e-12)) * 1e4) if round_trips > 0 else 0.0
    be_bps = breakeven_cost_bps(book["gross_return"].to_numpy(), book["turnover"].to_numpy())
    if not np.isfinite(be_bps):
        be_bps = 0.0

    # Post-publication slice on daily compounded gross returns (2023-11+)
    pp_cut = POST_PUB_START if daily_bk.index.tz is not None else POST_PUB_START.tz_localize(None)
    pp_daily = daily_bk.loc[daily_bk.index >= pp_cut, "gross_return"]
    pp_sr, _ = _ann_stats(pp_daily) if len(pp_daily) >= 20 else (None, None)

    mean_rf_annual: float | None = None
    if rates_view is not None:
        rf_df = rates_view.panel("value", vintage="first_release")
        if not rf_df.empty:
            col = "DTB3" if "DTB3" in rf_df.columns else rf_df.columns[0]
            rf_s = rf_df[col].dropna()
            if not rf_s.empty:
                mean_rf_annual = float(rf_s.mean())

    conv_flags = [bool(f["converged_ok"]) for f in fits]
    diagnostics: dict[str, Any] = {
        "mode": mode,
        "refits": len(fits),
        "convergence_rate": float(np.mean(conv_flags)) if conv_flags else None,
        "mean_alpha": float(np.mean([f["alpha"] for f in fits])) if fits else None,
        "mean_beta": float(np.mean([f["beta"] for f in fits])) if fits else None,
        "mean_persistence": float(np.mean([f["alpha"] + f["beta"] for f in fits])) if fits else None,
        "trades": trades,
        "round_trips": round_trips,
        "trades_per_day": float(trades / n_days),
        "mean_trade_gross_bps": mean_trade_gross_bps,
        "breakeven_cost_bps": float(be_bps),
        "long_gross_pnl": long_gross_pnl,
        "short_gross_pnl": short_gross_pnl,
        "long_pnl_share": float(long_gross_pnl / side_denom) if side_denom > 0 else 0.0,
        "short_pnl_share": float(short_gross_pnl / side_denom) if side_denom > 0 else 0.0,
        "delay_test_sharpe": delay_sr,
        "post_publication_gross_sharpe": pp_sr,
        "mean_rf_annual": mean_rf_annual,
        **vol_diag,
    }
    if with_waterfall:
        diagnostics["waterfall"] = wf_rows

    return {
        "book": book,
        "signals": signals,
        "trials": trials,
        "diagnostics": diagnostics,
    }


def validate_estimator(seed: int = 2026, n_days: int = 1200) -> dict[str, Any]:
    """Validate Student-t GARCH(1,1) parameter recovery on ``sim.generate_garch_regimes``."""
    data = sim.generate_garch_regimes(seed=seed, n_days=n_days)
    truth = data["_truth"]
    ohlcv = data["crypto.spot.ohlcv"]

    # 1. Stationary GARCH(1,1) parameter recovery
    stat_px = ohlcv[ohlcv["symbol"] == "REGIME_STAT"].set_index("event_time")[["close"]].sort_index()
    stat_daily = _daily_close(stat_px)["close"]
    stat_r = np.log(stat_daily).diff().dropna().to_numpy(dtype=float)
    omega_hat, alpha_hat, beta_hat, nu_hat, conv_ok = _fit_garch(stat_r)
    t_stat: sim.GarchRegimeTruth = truth["REGIME_STAT"]
    err_alpha = abs(alpha_hat - t_stat.alpha)
    err_beta = abs(beta_hat - t_stat.beta)
    err_pers = abs((alpha_hat + beta_hat) - (t_stat.alpha + t_stat.beta))

    # 2. Markov-switching regime variance tracking via rolling causal GARCH(1,1)
    mk_px = (
        ohlcv[ohlcv["symbol"] == "REGIME_MARKOV"]
        .set_index("event_time")[["close"]]
        .sort_index()
        .rename(columns={"close": "REGIME_MARKOV"})
    )
    mk_daily = _daily_close(mk_px)
    mk_r = np.log(mk_daily).diff()
    view_mk = PointInTimeView(
        ohlcv[ohlcv["symbol"] == "REGIME_MARKOV"].copy(),
        pd.Timestamp(ohlcv["event_time"].max()),
    )
    h_fc_mk, mk_fits = _fit_daily_garch_forecasts(view_mk, mk_daily, mk_r, window_days=180, refit_days=7, causal=True)
    # Align forecast at d_close (predicting next day) with true h_d shifted to close label
    true_h = truth["daily_h"]["REGIME_MARKOV"].copy()
    true_h.index = true_h.index + pd.Timedelta(days=1)
    aligned = pd.concat([h_fc_mk["REGIME_MARKOV"].shift(1).rename("fc"), true_h.rename("truth")], axis=1).dropna()
    corr = float(aligned["fc"].corr(aligned["truth"])) if len(aligned) >= 50 else float("nan")
    mz = metrics.ols_newey_west(aligned["truth"].to_numpy(), aligned["fc"].to_numpy()) if len(aligned) >= 50 else None
    mz_r2 = float(mz.r2) if mz is not None and np.isfinite(mz.r2) else float("nan")

    passed = bool(
        conv_ok
        and err_alpha <= 0.055
        and err_beta <= 0.075
        and err_pers <= 0.030
        and np.isfinite(corr)
        and corr >= 0.65
        and np.isfinite(mz_r2)
        and mz_r2 > 0.25
    )
    return {
        "seed": seed,
        "n_days": n_days,
        "stationary": {
            "true_alpha": t_stat.alpha,
            "est_alpha": alpha_hat,
            "err_alpha": err_alpha,
            "true_beta": t_stat.beta,
            "est_beta": beta_hat,
            "err_beta": err_beta,
            "true_persistence": t_stat.alpha + t_stat.beta,
            "est_persistence": alpha_hat + beta_hat,
            "err_persistence": err_pers,
            "true_omega": t_stat.omega_calm,
            "est_omega": omega_hat,
            "est_nu": nu_hat,
            "converged_ok": conv_ok,
        },
        "markov_tracking": {
            "n_refits": len(mk_fits),
            "convergence_rate": float(np.mean([bool(f["converged_ok"]) for f in mk_fits])) if mk_fits else 0.0,
            "n_aligned": len(aligned),
            "corr_fc_vs_true_h": corr,
            "mz_r2_vs_true_h": mz_r2,
        },
        "tolerances": {
            "err_alpha_max": 0.055,
            "err_beta_max": 0.075,
            "err_persistence_max": 0.030,
            "corr_min": 0.65,
            "mz_r2_min": 0.25,
        },
        "passed": passed,
    }
