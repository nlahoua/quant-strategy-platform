"""The scorecard KPIs of PLAN section 8, computed from a return series and its backtest decomposition.

Conventions: returns are simple per-period returns; ``periods_per_year`` annualises; Sharpe-type ratios use excess
returns over ``rf`` when given. Every function accepts arrays with NaNs and ignores non-finite values where that is
the documented behaviour of the estimator.

Parity: the overlapping metrics are tested against ``quantstats`` (tests/unit/test_metrics_parity.py) to 1e-9.

References
----------
* Lo, A. W. (2002). The Statistics of Sharpe Ratios. Financial Analysts Journal 58(4).
* Newey, W. K. & West, K. D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation
  Consistent Covariance Matrix. Econometrica 55(3).
* Politis, D. N. & Romano, J. P. (1994). The Stationary Bootstrap. JASA 89(428).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats as sps

from . import stats

# --------------------------------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------------------------------


def _finite(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    return r[np.isfinite(r)]


def var_historical(r: np.ndarray, level: float = 0.95) -> float:
    """Historical value at risk: the (1-level) quantile of the returns (a negative number for a loss)."""
    r = _finite(r)
    return float(np.quantile(r, 1.0 - level)) if r.size else float("nan")


def cvar_historical(r: np.ndarray, level: float = 0.95) -> float:
    """Expected shortfall: mean of the returns at or below the historical VaR."""
    r = _finite(r)
    if not r.size:
        return float("nan")
    tail = r[r <= var_historical(r, level)]
    return float(tail.mean()) if tail.size else float("nan")


def var_parametric(r: np.ndarray, level: float = 0.95) -> float:
    """Gaussian (variance-covariance) VaR: mu + sigma * z_(1-level)."""
    r = _finite(r)
    if r.size < 2:
        return float("nan")
    return float(r.mean() + r.std(ddof=1) * sps.norm.ppf(1.0 - level))


def tail_ratio(r: np.ndarray) -> float:
    """|95th percentile| / |5th percentile|: how much larger the right tail is than the left."""
    r = _finite(r)
    if not r.size:
        return float("nan")
    lo = abs(float(np.percentile(r, 5)))
    return abs(float(np.percentile(r, 95))) / lo if lo > 0 else float("nan")


def downside_deviation(r: np.ndarray, periods_per_year: float, mar: float = 0.0) -> float:
    """Annualised root mean square of the shortfalls below ``mar`` (all observations in the denominator)."""
    r = _finite(r)
    if not r.size:
        return float("nan")
    return float(math.sqrt(np.mean(np.minimum(r - mar, 0.0) ** 2)) * math.sqrt(periods_per_year))


def ulcer_index(r: np.ndarray) -> float:
    """Root mean square of the percentage drawdowns (depth and duration of the pain)."""
    dd = stats.drawdown(r)
    return float(math.sqrt(np.mean(dd**2))) if dd.size else float("nan")


# --------------------------------------------------------------------------------------------------
# Relative to a benchmark
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Regression:
    """OLS with Newey-West (HAC) standard errors. ``coef[0]`` is the intercept."""

    coef: np.ndarray
    se: np.ndarray
    t: np.ndarray
    r2: float
    n: int
    lags: int

    def as_dict(self, names: list[str]) -> dict[str, Any]:
        labels = ["alpha", *names]
        return {
            "coef": dict(zip(labels, self.coef.tolist(), strict=True)),
            "t_nw": dict(zip(labels, self.t.tolist(), strict=True)),
            "r2": self.r2,
            "n": self.n,
            "nw_lags": self.lags,
        }


def newey_west_lags(n: int) -> int:
    """Rule of thumb floor(4 (T/100)^(2/9)) (Newey & West 1994)."""
    return math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)) if n > 0 else 0


def ols_newey_west(y: np.ndarray, x: np.ndarray, lags: int | None = None) -> Regression:
    """Regress ``y`` on a constant and the columns of ``x``; Bartlett-kernel HAC covariance."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y, x = y[keep], x[keep]
    n, k = x.shape[0], x.shape[1] + 1
    if n <= k:
        nan = np.full(k, np.nan)
        return Regression(nan, nan, nan, float("nan"), n, 0)
    design = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    resid = y - design @ beta
    lags = newey_west_lags(n) if lags is None else lags
    u = design * resid[:, None]
    s = u.T @ u
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        g = u[lag:].T @ u[:-lag]
        s += w * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, beta / se, np.nan)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / tss if tss > 0 else float("nan")
    return Regression(beta, se, t, r2, n, lags)


def relative(r: np.ndarray, bench: np.ndarray, periods_per_year: float, rf: np.ndarray | None = None) -> dict[str, Any]:
    """CAPM alpha/beta (Newey-West t), information ratio, tracking error, up/down capture, correlation."""
    r = np.asarray(r, dtype=float)
    b = np.asarray(bench, dtype=float)
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else np.zeros_like(r)
    keep = np.isfinite(r) & np.isfinite(b)
    r, b, f = r[keep], b[keep], f[keep]
    if r.size < 3:
        return {}
    reg = ols_newey_west(r - f, b - f)
    active = r - b
    te = float(active.std(ddof=1) * math.sqrt(periods_per_year))
    up, down = b > 0, b < 0
    return {
        "alpha_ann": float(reg.coef[0] * periods_per_year),
        "alpha_t_nw": float(reg.t[0]),
        "beta": float(reg.coef[1]),
        "beta_t_nw": float(reg.t[1]),
        "r2": reg.r2,
        "correlation": float(np.corrcoef(r, b)[0, 1]) if r.std() > 0 and b.std() > 0 else float("nan"),
        "tracking_error": te,
        "information_ratio": float(active.mean() * periods_per_year / te) if te > 0 else float("nan"),
        "up_capture": float(r[up].mean() / b[up].mean()) if up.any() else float("nan"),
        "down_capture": float(r[down].mean() / b[down].mean()) if down.any() else float("nan"),
        "benchmark_max_drawdown": stats.max_drawdown(b),
        "benchmark_cagr": stats.cagr(b, periods_per_year),
    }


def factor_regression(
    r: np.ndarray, factors: np.ndarray, names: list[str], periods_per_year: float, rf: np.ndarray | None = None
) -> dict[str, Any]:
    """Multi-factor alpha (e.g. FF5 + momentum) with Newey-West t-values; alpha annualised."""
    r = np.asarray(r, dtype=float)
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else 0.0
    reg = ols_newey_west(r - f, factors)
    out = reg.as_dict(names)
    out["alpha_ann"] = float(reg.coef[0] * periods_per_year)
    return out


# --------------------------------------------------------------------------------------------------
# Statistical robustness
# --------------------------------------------------------------------------------------------------


def sharpe_t_stat(r: np.ndarray) -> float:
    """t-value of the mean excess return (iid): SR_per_period * sqrt(T)."""
    r = _finite(r)
    sr = stats.sharpe_per_period(r)
    return float(sr * math.sqrt(r.size)) if math.isfinite(sr) else float("nan")


def sharpe_se_lo(r: np.ndarray, periods_per_year: float, lags: int | None = None) -> float:
    """Approximate standard error of the annualised Sharpe ratio under serial correlation (after Lo 2002).

    Annualising multiplies the per-period Sharpe by eta(q) = q / sqrt(q + 2 sum_k (q-k) rho_k) (Lo's eq. 16);
    with no autocorrelation this is sqrt(q). Autocorrelations beyond ``lags`` are taken as zero. The iid
    delta-method standard error of the per-period Sharpe, sqrt((1 + SR^2 / 2) / T), is scaled by the same factor.
    Lo's full GMM variance is not used, so read the result as an approximation that captures the first-order
    effect: positive autocorrelation inflates an annualised Sharpe and its uncertainty is understated by sqrt(q).
    """
    r = _finite(r)
    n = r.size
    sr = stats.sharpe_per_period(r)
    if n < 4 or not math.isfinite(sr):
        return float("nan")
    q = periods_per_year
    lags = newey_west_lags(n) if lags is None else lags
    x = r - r.mean()
    denom = float((x * x).sum())
    rho = [float((x[k:] * x[:-k]).sum() / denom) for k in range(1, lags + 1)] if denom > 0 else []
    adj = 1.0 + 2.0 * sum((1.0 - (k + 1) / q) * rho_k for k, rho_k in enumerate(rho))
    eta = math.sqrt(q) / math.sqrt(max(adj, 1e-12))
    return float(eta * math.sqrt((1.0 + 0.5 * sr * sr) / n))


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1 by the stationary bootstrap: blocks of geometric length, wrapping around."""
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    jumps = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for i in range(1, n):
        idx[i] = starts[i] if jumps[i] else (idx[i - 1] + 1) % n
    return idx


def bootstrap_sharpe_ci(
    r: np.ndarray,
    periods_per_year: float,
    n_boot: int = 1000,
    level: float = 0.95,
    mean_block: float | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile confidence interval of the annualised Sharpe ratio from a stationary bootstrap (seeded)."""
    r = _finite(r)
    n = r.size
    if n < 10 or n_boot <= 0:
        return {"lo": float("nan"), "hi": float("nan"), "n_boot": 0, "mean_block": float("nan")}
    block = mean_block if mean_block is not None else max(1.0, n ** (1.0 / 3.0))
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        s = r[stationary_bootstrap_indices(n, block, rng)]
        sd = s.std(ddof=1)
        out[b] = s.mean() / sd * math.sqrt(periods_per_year) if sd > 0 else np.nan
    a = (1.0 - level) / 2.0
    return {
        "lo": float(np.nanquantile(out, a)),
        "hi": float(np.nanquantile(out, 1.0 - a)),
        "n_boot": n_boot,
        "mean_block": float(block),
    }


# --------------------------------------------------------------------------------------------------
# Implementability
# --------------------------------------------------------------------------------------------------


def implementability(
    gross: np.ndarray,
    turnover: np.ndarray,
    gross_exposure: np.ndarray,
    net_exposure: np.ndarray,
    periods_per_year: float,
    cost_bps: float,
) -> dict[str, float]:
    """Turnover, holding period, cost drag, break-even costs and market exposure from the backtest decomposition."""
    g = np.nan_to_num(np.asarray(gross, float))
    t = np.nan_to_num(np.asarray(turnover, float))
    ge = np.nan_to_num(np.asarray(gross_exposure, float))
    ne = np.nan_to_num(np.asarray(net_exposure, float))
    n = max(g.size, 1)
    years = n / periods_per_year
    per_bar_one_way = t.mean() / 2.0 if t.size else 0.0
    breakeven = float(g.sum() / t.sum() * 1e4) if t.sum() > 0 else float("inf")
    return {
        "ann_turnover": float(t.sum() / years) if years > 0 else float("nan"),
        "holding_period_bars": float(ge.mean() / per_bar_one_way) if per_bar_one_way > 0 else float("inf"),
        "cost_drag_ann": float(cost_bps / 1e4 * t.sum() / years) if years > 0 else float("nan"),
        "breakeven_cost_bps": breakeven,
        "breakeven_ratio": breakeven / cost_bps if cost_bps > 0 else float("inf"),
        "avg_gross_exposure": float(ge.mean()) if ge.size else float("nan"),
        "avg_net_exposure": float(ne.mean()) if ne.size else float("nan"),
        "time_in_market": float((ge > 0).mean()) if ge.size else float("nan"),
    }


def capacity_curve(
    gross: np.ndarray,
    turnover: np.ndarray,
    impact_unit: np.ndarray,
    periods_per_year: float,
    cost_bps: float,
    aums: list[float] | None = None,
    rf: np.ndarray | None = None,
) -> dict[str, Any]:
    """Net Sharpe as a function of capital under square-root impact, and the capacity where it halves.

    Capacity is reported as the smallest AUM on a log grid at which the net Sharpe falls to half of its value
    without impact (``None`` if it never does on the grid, or if the strategy has no edge to begin with).
    """
    from .costs import net_returns

    aums = aums or [float(x) for x in np.logspace(4, 10, 25)]
    f = np.nan_to_num(np.asarray(rf, float)) if rf is not None else 0.0
    base_net = net_returns(gross, turnover, cost_bps)
    base = stats.sharpe(base_net - f, periods_per_year)
    points = []
    capacity = None
    for a in aums:
        net = net_returns(gross, turnover, cost_bps, impact_unit=impact_unit, aum=a)
        sr = stats.sharpe(net - f, periods_per_year)
        points.append({"aum": a, "sharpe": sr, "impact_drag_ann": float(np.mean(base_net - net) * periods_per_year)})
        if capacity is None and math.isfinite(base) and base > 0 and math.isfinite(sr) and sr <= base / 2.0:
            capacity = a
    return {
        "sharpe_no_impact": base,
        "capacity_half_sharpe": capacity,
        # already halved at the smallest capital on the grid: the true capacity is lower still
        "below_grid": capacity is not None and capacity <= aums[0],
        "points": points,
    }


# --------------------------------------------------------------------------------------------------
# Scorecard verdict (PLAN section 8)
# --------------------------------------------------------------------------------------------------

# (green_at_or_better, yellow_at_or_better, direction): direction +1 = higher is better, -1 = lower is better
THRESHOLDS: dict[str, tuple[float, float, int]] = {
    "psr": (0.95, 0.80, +1),
    "dsr": (0.95, 0.50, +1),
    "oos_is_sharpe": (0.5, 0.2, +1),
    "breakeven_ratio": (3.0, 1.5, +1),
    "pbo": (0.2, 0.5, -1),
    "mdd_vs_benchmark": (1.0, 1.5, -1),
}


def light(metric: str, value: float | None) -> str:
    """Traffic light of one criterion: green / yellow / red, grey when the value is unavailable."""
    if value is None or not math.isfinite(value):
        return "grey"
    green, yellow, direction = THRESHOLDS[metric]
    if direction > 0:
        return "green" if value >= green else "yellow" if value >= yellow else "red"
    return "green" if value <= green else "yellow" if value <= yellow else "red"


def verdict(values: dict[str, float | None]) -> dict[str, Any]:
    """Per-criterion lights and the investment-committee decision.

    ``fund`` needs every available criterion green, ``reject`` follows from any red one (an unproven edge is not
    an edge), everything else is ``watch``. The headline light stays the Deflated Sharpe, as in M0.
    """
    lights = {k: light(k, values.get(k)) for k in THRESHOLDS}
    available = [v for v in lights.values() if v != "grey"]
    if not available:
        decision = "insufficient_data"
    elif "red" in available:
        decision = "reject"
    elif all(v == "green" for v in available):
        decision = "fund"
    else:
        decision = "watch"
    return {"criteria": lights, "headline": lights["dsr"], "decision": decision}


# --------------------------------------------------------------------------------------------------
# Everything at once
# --------------------------------------------------------------------------------------------------


def full_kpis(
    net: np.ndarray,
    periods_per_year: float,
    *,
    rf: np.ndarray | None = None,
    benchmark: np.ndarray | None = None,
    n_trials: int = 1,
    var_sr: float | None = None,
    gross: np.ndarray | None = None,
    turnover: np.ndarray | None = None,
    gross_exposure: np.ndarray | None = None,
    net_exposure: np.ndarray | None = None,
    cost_bps: float = 0.0,
    bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """The section-8 scorecard of one strategy, grouped by category (JSON-ready, NaN-free is up to the caller)."""
    r = np.nan_to_num(np.asarray(net, dtype=float))
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else np.zeros_like(r)
    ex = r - f
    mdd = stats.max_drawdown(r)
    growth = stats.cagr(r, periods_per_year)
    skew, kurt = stats.moments(ex)
    out: dict[str, Any] = {
        "performance": {
            "cagr": growth,
            "ann_return": float(r.mean() * periods_per_year),
            "ann_vol": float(r.std(ddof=1) * math.sqrt(periods_per_year)) if r.size > 1 else float("nan"),
            "sharpe": stats.sharpe(ex, periods_per_year),
            "sortino": _sortino(ex, periods_per_year),
            "calmar": float(growth / abs(mdd)) if mdd < 0 else float("nan"),
            "max_drawdown": mdd,
            "longest_drawdown_periods": stats.longest_drawdown(r),
            "hit_rate": float((r > 0).mean()) if r.size else float("nan"),
        },
        "risk": {
            "var_95": var_historical(r, 0.95),
            "cvar_95": cvar_historical(r, 0.95),
            "var_99": var_historical(r, 0.99),
            "cvar_99": cvar_historical(r, 0.99),
            "skew": skew,
            "kurtosis": kurt,
            "tail_ratio": tail_ratio(r),
            "downside_deviation": downside_deviation(ex, periods_per_year),
            "ulcer_index": ulcer_index(r),
        },
        "robustness": {
            "psr": stats.probabilistic_sharpe(ex),
            "dsr": stats.deflated_sharpe(ex, n_trials, var_sr),
            "n_trials": n_trials,
            "var_sr_trials": var_sr,
            "sharpe_t": sharpe_t_stat(ex),
            "sharpe_se_lo": sharpe_se_lo(ex, periods_per_year),
            "sharpe_ci95": bootstrap_sharpe_ci(ex, periods_per_year, n_boot=bootstrap, seed=seed),
        },
        "n_obs": int(r.size),
        "periods_per_year": periods_per_year,
    }
    if benchmark is not None:
        out["relative"] = relative(r, np.asarray(benchmark, float), periods_per_year, rf=f)
    if gross is not None and turnover is not None:
        ge = gross_exposure if gross_exposure is not None else np.zeros_like(r)
        ne = net_exposure if net_exposure is not None else np.zeros_like(r)
        out["implementability"] = implementability(gross, turnover, ge, ne, periods_per_year, cost_bps)
    return out


def _sortino(ex: np.ndarray, periods_per_year: float) -> float:
    dd = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2))) if ex.size else float("nan")
    return float(ex.mean() / dd * math.sqrt(periods_per_year)) if dd > 0 else float("nan")
