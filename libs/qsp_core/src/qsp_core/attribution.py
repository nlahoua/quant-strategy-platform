"""Fama-French 5 + Momentum Factor Attribution with Newey-West HAC t-stats (M11.9, Gate G19, E36).

Matches ``statsmodels`` OLS ``cov_type="HAC"`` Bartlett kernel with finite-sample DoF adjustment
(``<= 1e-10`` parity) using pure NumPy/SciPy (zero extra containers).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

FF5_MOM_COLS: tuple[str, ...] = ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")


def _newey_west_cov(X: np.ndarray, resid: np.ndarray, maxlags: int, use_correction: bool = True) -> np.ndarray:
    """Compute Bartlett-kernel Newey-West (1987) HAC covariance matrix of OLS coefficients."""
    t_obs, k_cols = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    scores = X * resid[:, None]  # (T, K)
    s_mat = scores.T @ scores
    lags = max(0, min(int(maxlags), t_obs - 1))
    for ell in range(1, lags + 1):
        w = 1.0 - ell / (lags + 1.0)
        gamma = scores[ell:].T @ scores[:-ell]
        s_mat += w * (gamma + gamma.T)
    cov = xtx_inv @ s_mat @ xtx_inv
    if use_correction and t_obs > k_cols:
        cov *= t_obs / float(t_obs - k_cols)
    return cov


def ff5_mom_attribution(
    returns: pd.Series,
    factors: pd.DataFrame,
    *,
    periods_per_year: float = 252.0,
    nw_lags: int | None = None,
    rolling_window: int = 126,
    excess_already: bool = False,
) -> dict[str, Any]:
    """Run FF5+Momentum OLS regression with Newey-West HAC standard errors and t-statistics.

    ``factors`` may be indexed by date or contain an ``event_time`` column; columns are matched
    case-insensitively (e.g. ``Mkt-RF`` / ``mkt_rf``, ``RF`` / ``rf``).
    """
    if returns is None or len(returns) < 15 or factors is None or factors.empty:
        return {"ok": False, "reason": "insufficient observations", "n_obs": 0, "factors": {}}

    fac = factors.copy()
    if {"symbol", "value"}.issubset(fac.columns) and "event_time" in fac.columns:
        sort_cols = [c for c in ("event_time", "knowledge_time") if c in fac.columns]
        fac = fac.sort_values(sort_cols).drop_duplicates(["symbol", "event_time"], keep="last")
        fac = fac.pivot(index="event_time", columns="symbol", values="value")
        fac.index = pd.DatetimeIndex(pd.to_datetime(fac.index, utc=True)).floor("1D")
    elif "event_time" in fac.columns:
        fac = fac.sort_values("event_time").drop_duplicates("event_time", keep="last")
        fac.index = pd.DatetimeIndex(pd.to_datetime(fac["event_time"], utc=True)).floor("1D")
    else:
        fac.index = pd.DatetimeIndex(pd.to_datetime(fac.index, utc=True)).floor("1D")
    fac = fac[~fac.index.duplicated(keep="last")]

    ret_s = returns.copy()
    ret_s.index = pd.DatetimeIndex(pd.to_datetime(ret_s.index, utc=True)).floor("1D")
    ret_s = ret_s[~ret_s.index.duplicated(keep="last")]

    col_map: dict[str, str] = {}
    for c in fac.columns:
        norm = str(c).strip().lower().replace("_", "-").replace(" ", "")
        if norm in ("umd", "wml"):
            norm = "mom"
        col_map[norm] = c

    use_cols: list[tuple[str, str]] = []
    for canon in FF5_MOM_COLS:
        key = canon.lower().replace("_", "-")
        if key in col_map:
            use_cols.append((canon, col_map[key]))
    if not use_cols:
        return {"ok": False, "reason": "no matching FF5/Mom factor columns", "n_obs": 0, "factors": {}}

    rf_col = col_map.get("rf")
    idx = ret_s.index.intersection(fac.index).sort_values()
    if len(idx) < max(15, len(use_cols) + 5):
        return {"ok": False, "reason": "insufficient aligned dates", "n_obs": len(idx), "factors": {}}

    y = ret_s.reindex(idx).to_numpy(dtype=float)
    if not excess_already and rf_col is not None:
        rf = pd.to_numeric(fac.reindex(idx)[rf_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        y = y - rf
    x_raw = np.column_stack(
        [
            pd.to_numeric(fac.reindex(idx)[orig], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            for _, orig in use_cols
        ]
    )
    finite = np.isfinite(y) & np.all(np.isfinite(x_raw), axis=1)
    y = y[finite]
    x_raw = x_raw[finite]
    idx = idx[finite]
    t_obs = y.shape[0]
    if t_obs < len(use_cols) + 5:
        return {"ok": False, "reason": "insufficient finite observations", "n_obs": t_obs, "factors": {}}

    X = np.column_stack([np.ones(t_obs, dtype=float), x_raw])
    k_cols = X.shape[1]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (t_obs - 1.0) / max(t_obs - k_cols, 1)

    lags = int(nw_lags) if nw_lags is not None else max(1, math.floor(4.0 * (t_obs / 100.0) ** (2.0 / 9.0)))
    cov = _newey_west_cov(X, resid, maxlags=lags, use_correction=True)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    t_stats = np.where(se > 1e-18, beta / se, 0.0)
    dof = max(1, t_obs - k_cols)
    p_vals = 2.0 * (1.0 - scipy_stats.t.cdf(np.abs(t_stats), df=dof))

    factor_out: dict[str, dict[str, float]] = {}
    for j, (canon, _) in enumerate(use_cols, start=1):
        factor_out[canon] = {
            "beta": round(float(beta[j]), 8),
            "se": round(float(se[j]), 8),
            "t_stat": round(float(t_stats[j]), 6),
            "p_value": round(float(p_vals[j]), 8),
        }

    # Compact rolling alpha / Mkt-RF summary (last 20 windows).
    rolling: list[dict[str, Any]] = []
    rw = max(30, int(rolling_window))
    if t_obs >= rw:
        step = max(1, (t_obs - rw) // 16)
        for end in range(rw, t_obs + 1, step):
            xs = X[end - rw : end]
            ys = y[end - rw : end]
            with np.errstate(all="ignore"):
                try:
                    b_r, *_ = np.linalg.lstsq(xs, ys, rcond=None)
                    rolling.append(
                        {
                            "date": idx[end - 1].strftime("%Y-%m-%d"),
                            "alpha_ann": round(float(b_r[0] * periods_per_year), 6),
                            "mkt_beta": round(float(b_r[1]), 6),
                        }
                    )
                except np.linalg.LinAlgError:
                    continue

    return {
        "ok": True,
        "n_obs": t_obs,
        "nw_lags": lags,
        "periods_per_year": float(periods_per_year),
        "alpha_period": round(float(beta[0]), 10),
        "alpha_ann": round(float(beta[0] * periods_per_year), 8),
        "alpha_se_period": round(float(se[0]), 10),
        "alpha_t_hac": round(float(t_stats[0]), 6),
        "alpha_p_value": round(float(p_vals[0]), 8),
        "r2": round(float(r2), 8),
        "adj_r2": round(float(adj_r2), 8),
        "resid_vol_ann": round(float(np.std(resid, ddof=k_cols) * math.sqrt(periods_per_year)), 8),
        "factors": factor_out,
        "rolling": rolling[-20:],
    }
