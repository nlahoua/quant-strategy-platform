"""Performance statistics, Probabilistic / Deflated Sharpe Ratio and LTTB downsampling.

References
----------
* Bailey, D. H. & López de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. J. of Risk 15(2).
  (Probabilistic Sharpe Ratio)
* Bailey, D. H. & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias,
  Backtest Overfitting and Non-Normality. J. of Portfolio Management 40(5).
* Steinarsson, S. (2013). Downsampling Time Series for Visual Representation (LTTB). MSc thesis, Univ. of Iceland.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats as sps

EULER_GAMMA = 0.5772156649015329


def _clean(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return r[np.isfinite(r)]


def sharpe_per_period(r: np.ndarray) -> float:
    r = _clean(r)
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else float("nan")


def sharpe(r: np.ndarray, periods_per_year: float) -> float:
    return sharpe_per_period(r) * math.sqrt(periods_per_year)


def moments(r: np.ndarray) -> tuple[float, float]:
    """Sample skewness and (non-excess) kurtosis."""
    r = _clean(r)
    if r.size < 4 or r.std() == 0:
        return 0.0, 3.0
    return float(sps.skew(r, bias=False)), float(sps.kurtosis(r, fisher=False, bias=False))


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true per-period Sharpe exceeds ``sr_benchmark``."""
    r = _clean(r)
    n = r.size
    sr = sharpe_per_period(r)
    if n < 4 or not math.isfinite(sr):
        return float("nan")
    skew, kurt = moments(r)
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    z = (sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(sps.norm.cdf(z))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """E[max SR] of ``n_trials`` independent null strategies (false strategy theorem)."""
    if n_trials <= 1:
        return 0.0
    a = sps.norm.ppf(1.0 - 1.0 / n_trials)
    b = sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1.0 - EULER_GAMMA) * a + EULER_GAMMA * b)


def deflated_sharpe(r: np.ndarray, n_trials: int = 1, var_sr: float | None = None) -> float:
    """DSR = PSR against the Sharpe ratio expected from the best of ``n_trials`` null strategies.

    ``var_sr`` is the cross-sectional variance of the trials' per-period Sharpe estimates. When unknown
    it defaults to the sampling variance of a null Sharpe estimate, 1 / (T - 1).
    """
    r = _clean(r)
    if r.size < 4:
        return float("nan")
    if var_sr is None:
        var_sr = 1.0 / (r.size - 1)
    return probabilistic_sharpe(r, expected_max_sharpe(n_trials, var_sr))


# --------------------------------------------------------------------------------------------------
# Classic metrics
# --------------------------------------------------------------------------------------------------


def equity_curve(r: np.ndarray) -> np.ndarray:
    return np.cumprod(1.0 + np.nan_to_num(np.asarray(r, dtype=float)))


def drawdown(r: np.ndarray) -> np.ndarray:
    eq = equity_curve(r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return eq / peak - 1.0


def max_drawdown(r: np.ndarray) -> float:
    dd = drawdown(r)
    return float(dd.min()) if dd.size else 0.0


def longest_drawdown(r: np.ndarray) -> int:
    dd = drawdown(r)
    longest = cur = 0
    for v in dd:
        cur = cur + 1 if v < 0 else 0
        longest = max(longest, cur)
    return longest


def cagr(r: np.ndarray, periods_per_year: float) -> float:
    r = _clean(r)
    if r.size == 0:
        return float("nan")
    total = float(np.prod(1.0 + r))
    if total <= 0:
        return -1.0
    return total ** (periods_per_year / r.size) - 1.0


def kpis(
    r: np.ndarray,
    periods_per_year: float,
    rf: np.ndarray | None = None,
    n_trials: int = 1,
    var_sr: float | None = None,
) -> dict[str, Any]:
    """Scorecard metrics of a (net) return series. Sharpe-type ratios use excess returns over ``rf``."""
    r = np.nan_to_num(np.asarray(r, dtype=float))
    ex = r - (np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else 0.0)
    downside = ex[ex < 0]
    dd_vol = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2))) if ex.size else float("nan")
    skew, kurt = moments(ex)
    var95 = float(np.quantile(r, 0.05)) if r.size else float("nan")
    tail = r[r <= var95]
    mdd = max_drawdown(r)
    growth = cagr(r, periods_per_year)
    out: dict[str, Any] = {
        "n_obs": int(r.size),
        "cagr": growth,
        "ann_vol": float(r.std(ddof=1) * math.sqrt(periods_per_year)) if r.size > 1 else float("nan"),
        "sharpe": sharpe(ex, periods_per_year),
        "sortino": float(ex.mean() / dd_vol * math.sqrt(periods_per_year)) if dd_vol > 0 else float("nan"),
        "max_drawdown": mdd,
        "calmar": float(growth / abs(mdd)) if mdd < 0 else float("nan"),
        "longest_drawdown_periods": longest_drawdown(r),
        "skew": skew,
        "kurtosis": kurt,
        "var_95": var95,
        "cvar_95": float(tail.mean()) if tail.size else float("nan"),
        "hit_rate": float((r > 0).mean()) if r.size else float("nan"),
        "psr": probabilistic_sharpe(ex),
        "dsr": deflated_sharpe(ex, n_trials, var_sr),
        "n_trials": n_trials,
        "downside_obs": int(downside.size),
    }
    out["verdict"] = traffic_light(out["dsr"])
    return out


def traffic_light(dsr: float, green: float = 0.95, yellow: float = 0.50) -> str:
    if not math.isfinite(dsr):
        return "grey"
    return "green" if dsr >= green else "yellow" if dsr >= yellow else "red"


# --------------------------------------------------------------------------------------------------
# LTTB
# --------------------------------------------------------------------------------------------------


def lttb(x: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """Largest-Triangle-Three-Buckets downsampling. Keeps first/last points and visual extrema."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n_out >= n or n_out < 3:
        return x, y
    edges = np.linspace(1, n - 1, n_out - 1)  # n_out - 2 buckets between first and last point
    if n <= 16 * n_out:
        m = n_out - 2
        e_int = edges.astype(np.int64)
        lo_l = e_int[:m].tolist()
        hi_l = np.maximum(e_int[1 : m + 1], e_int[:m] + 1).tolist()
        nlo_arr = e_int[1 : m + 1]
        nhi_arr = np.empty(m, dtype=np.int64)
        if m > 1:
            nhi_arr[:-1] = e_int[2:]
        nhi_arr[-1] = n
        nlo_l = nlo_arr.tolist()
        nhi_l = np.maximum(nhi_arr, nlo_arr + 1).tolist()
        xl = x.tolist()
        yl = y.tolist()
        out_idx = [0] * n_out
        out_idx[-1] = n - 1
        a = 0
        for i in range(m):
            lo, hi = lo_l[i], hi_l[i]
            nlo, nhi = nlo_l[i], nhi_l[i]
            inv_cnt = 1.0 / (nhi - nlo)
            cx = sum(xl[nlo:nhi]) * inv_cnt
            cy = sum(yl[nlo:nhi]) * inv_cnt
            ax, ay = xl[a], yl[a]
            d_acx = ax - cx
            d_cay = cy - ay
            best_j = lo
            best_area = -1.0
            for j in range(lo, hi):
                area = abs(d_acx * (yl[j] - ay) - (ax - xl[j]) * d_cay)
                if area > best_area:
                    best_area = area
                    best_j = j
            a = best_j
            out_idx[i + 1] = a
        sel = np.asarray(out_idx, dtype=np.int64)
        return x[sel], y[sel]
    idx = np.empty(n_out, dtype=np.int64)
    idx[0], idx[-1] = 0, n - 1
    a = 0
    for i in range(n_out - 2):
        lo, hi = int(edges[i]), int(edges[i + 1])
        hi = max(hi, lo + 1)
        nlo, nhi = int(edges[i + 1]), int(edges[i + 2]) if i + 2 < edges.size else n
        nhi = max(nhi, nlo + 1)
        cx, cy = x[nlo:nhi].mean(), y[nlo:nhi].mean()  # average of the next bucket
        ax, ay = x[a], y[a]
        bx, by = x[lo:hi], y[lo:hi]
        area = np.abs((ax - cx) * (by - ay) - (ax - bx) * (cy - ay))
        a = lo + int(np.argmax(area))
        idx[i + 1] = a
    return x[idx], y[idx]
