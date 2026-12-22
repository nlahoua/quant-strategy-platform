"""One call from a backtest decomposition to the full evaluation: scorecard, walk-forward, PBO, capacity, verdict.

The data-hub gathers the inputs from the results store; everything that decides a number lives here, so the
whole evaluation is testable offline and identical wherever it runs (service, CLI, notebook).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import diagnostics, math_spec, metrics, report, stats, validation
from .costs import net_returns


@dataclass
class Inputs:
    module_id: str
    index: pd.DatetimeIndex
    gross: np.ndarray
    turnover: np.ndarray
    periods_per_year: float
    bucket: str
    cost_bps: float
    label: str = ""
    color: str | None = None
    risk_scale: float = 1.0
    aum: float = 0.0
    gross_exposure: np.ndarray | None = None
    net_exposure: np.ndarray | None = None
    impact_unit: np.ndarray | None = None
    benchmark: np.ndarray | None = None
    benchmark_label: str | None = None
    rf: np.ndarray | None = None
    trials_gross: pd.DataFrame | None = None  # T x N gross returns of the grid, aligned on ``index``
    trials_turnover: pd.DataFrame | None = None
    # precomputed alternatives (the data-hub compounds bar returns into buckets in SQL; these keep the scorecard,
    # the walk-forward and the cost scenarios on exactly the same numbers)
    net: np.ndarray | None = None
    trials_net: pd.DataFrame | None = None  # T x N net (not excess) returns of the grid at ``cost_bps``
    scenarios: list[tuple[str, float, np.ndarray]] | None = None
    trial_summary: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    param_grid: dict[str, dict[str, Any]] | None = None
    bootstrap: int = 1000
    factors: pd.DataFrame | None = None  # T x K factor returns aligned on ``index`` (NaN = not yet published)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def factor_attribution(net: np.ndarray, rf: np.ndarray, factors: pd.DataFrame | None, ppy: float) -> dict[str, Any]:
    """Regress the strategy's excess return on Fama-French five factors + momentum (Newey-West t-values).

    Answers "is the strategy only a disguised factor?": loadings with |t| > 2 name the factors it rides, the
    annualised alpha is what is left, and R² is the share of the variance the factors explain."""
    if factors is None or factors.shape[1] == 0:
        return {}
    known = factors.notna().all(axis=1).to_numpy()
    if known.sum() < 60:
        return {}
    names = [str(c) for c in factors.columns]
    out = metrics.factor_regression(net[known], factors.to_numpy(float)[known], names, ppy, rf=rf[known])
    t = out["t_nw"]
    out["significant"] = [n for n in names if t.get(n) is not None and math.isfinite(t[n]) and abs(t[n]) > 2.0]
    out["alpha_t"] = t.get("alpha")
    out["start"] = str(factors.index[known][0])
    out["end"] = str(factors.index[known][-1])
    out["model"] = "FF5 + MOM, " + ("daily" if ppy > 100 else "per period") + ", Newey-West HAC"
    return out


def trials_net(inp: Inputs) -> pd.DataFrame | None:
    """Net excess returns of every grid configuration at the selected costs."""
    if inp.trials_net is not None:
        if inp.trials_net.shape[1] < 2:
            return None
        net = inp.trials_net.reindex(inp.index).fillna(0.0)
    else:
        if inp.trials_gross is None or inp.trials_gross.shape[1] < 2:
            return None
        g = inp.trials_gross.reindex(inp.index).fillna(0.0)
        t = (inp.trials_turnover if inp.trials_turnover is not None else g * 0.0).reindex(inp.index).fillna(0.0)
        net = inp.risk_scale * (g - inp.cost_bps / 1e4 * t)
    if inp.rf is not None:
        net = net.sub(np.nan_to_num(inp.rf), axis=0)
    return net


def pbo_splits(n: int) -> int:
    """16 blocks (12 870 splits) when every block holds at least 8 periods, fewer for short histories."""
    for s in (16, 12, 10, 8, 6, 4):
        if n >= 8 * s:
            return s
    return 2


def _post_publication_slice(index: pd.DatetimeIndex, net: np.ndarray, rf: np.ndarray, ppy: float) -> dict[str, Any]:
    cutoff = pd.Timestamp("2023-11-01")
    idx = index.tz_convert("UTC").tz_localize(None) if index.tz is not None else index
    mask = idx >= cutoff
    n = int(np.sum(mask))
    if n < 20:
        return {}
    r = np.nan_to_num(np.asarray(net, dtype=float))[mask]
    f = np.nan_to_num(np.asarray(rf, dtype=float))[mask]
    sub_idx = index[mask]
    return {
        "start": str(sub_idx.min()),
        "end": str(sub_idx.max()),
        "n": n,
        "sharpe": stats.sharpe(r - f, ppy),
        "cagr": stats.cagr(r, ppy),
        "max_drawdown": stats.max_drawdown(r),
    }


def evaluate(inp: Inputs) -> dict[str, Any]:
    ppy = inp.periods_per_year
    if inp.net is not None:
        net = np.nan_to_num(np.asarray(inp.net, dtype=float))
    else:
        net = net_returns(inp.gross, inp.turnover, inp.cost_bps, inp.risk_scale, inp.impact_unit, inp.aum)
    rf = np.nan_to_num(inp.rf) if inp.rf is not None else np.zeros_like(net)
    tsum = inp.trial_summary or {}
    k = metrics.full_kpis(
        net,
        ppy,
        rf=rf,
        benchmark=inp.benchmark,
        n_trials=int(tsum.get("n_trials", 1)),
        var_sr=tsum.get("var_sr"),
        gross=inp.risk_scale * np.asarray(inp.gross, float),
        turnover=inp.risk_scale * np.asarray(inp.turnover, float),
        gross_exposure=inp.gross_exposure,
        net_exposure=inp.net_exposure,
        cost_bps=inp.cost_bps,
        bootstrap=inp.bootstrap,
    )
    matrix = trials_net(inp)
    wf: dict[str, Any] = {}
    pbo: dict[str, Any] = {}
    if matrix is not None:
        windows = validation.default_windows(len(matrix), ppy)
        wf = validation.walk_forward(matrix, windows, ppy)
        wf.pop("oos_path", None)
        pbo = validation.cscv_pbo(matrix, n_splits=pbo_splits(len(matrix)), periods_per_year=ppy)
    capacity: dict[str, Any] = {}
    if inp.impact_unit is not None and float(np.nansum(inp.impact_unit)) > 0:
        capacity = metrics.capacity_curve(
            inp.risk_scale * np.asarray(inp.gross, float),
            inp.risk_scale * np.asarray(inp.turnover, float),
            inp.risk_scale**1.5 * np.asarray(inp.impact_unit, float),
            ppy,
            inp.cost_bps,
            rf=rf,
        )
    rel = k.get("relative", {})
    bench_mdd = rel.get("benchmark_max_drawdown")
    mdd = k["performance"]["max_drawdown"]
    criteria_values = {
        "psr": k["robustness"]["psr"],
        "dsr": k["robustness"]["dsr"],
        "oos_is_sharpe": wf.get("oos_is_sharpe"),
        "breakeven_ratio": k.get("implementability", {}).get("breakeven_ratio"),
        "pbo": pbo.get("pbo"),
        "mdd_vs_benchmark": abs(mdd) / abs(bench_mdd) if bench_mdd and bench_mdd < 0 else None,
    }
    scenarios = []
    pairs = inp.scenarios or [
        (name, c, net_returns(inp.gross, inp.turnover, c, inp.risk_scale, inp.impact_unit, inp.aum))
        for name, c in (("frictionless", 0.0), ("base", inp.cost_bps), ("stress 2×", 2 * inp.cost_bps))
    ]
    for name, c, n_c in pairs:
        n_c = np.nan_to_num(np.asarray(n_c, dtype=float))
        scenarios.append(
            {"name": name, "cost_bps": c, "sharpe": stats.sharpe(n_c - rf, ppy), "cagr": stats.cagr(n_c, ppy)}
        )
    fold_stab = diagnostics.fold_stability(wf, matrix, param_grid=inp.param_grid, periods_per_year=ppy)
    regime_dec = diagnostics.regime_decomposition(net, rf=rf, periods_per_year=ppy, benchmark=inp.benchmark)
    doc = {
        "module_id": inp.module_id,
        "label": inp.label or inp.module_id,
        "color": inp.color,
        "cost_bps": inp.cost_bps,
        "risk_scale": inp.risk_scale,
        "aum": inp.aum,
        "period": {
            "start": str(inp.index.min()),
            "end": str(inp.index.max()),
            "n": len(inp.index),
            "bucket": inp.bucket,
            "periods_per_year": ppy,
        },
        "kpis": k,
        "walk_forward": wf,
        "pbo": pbo,
        "fold_stability": fold_stab,
        "regime_decomposition": regime_dec,
        "capacity": capacity,
        "factor_attribution": factor_attribution(net, rf, inp.factors, ppy),
        "cost_scenarios": scenarios,
        "criteria_values": criteria_values,
        "verdict": metrics.verdict(criteria_values),
        "trials": tsum,
        "benchmark_label": inp.benchmark_label,
        "provenance": inp.provenance,
        "params": inp.params,
        "diagnostics": inp.diagnostics,
        "post_publication": _post_publication_slice(inp.index, net, rf, ppy),
        "generated_at": report.now_iso(),
        "series": {
            "t": [str(t) for t in inp.index],
            "net": net.tolist(),
            "rf": rf.tolist(),
            "benchmark": np.asarray(inp.benchmark, float).tolist() if inp.benchmark is not None else None,
        },
    }
    if inp.module_id in math_spec.MATH_SPEC_IDS:
        doc["math_spec"] = math_spec.build_math_spec(inp.module_id, doc)
    return clean(doc)


def clean(v: Any) -> Any:
    """JSON-safe: non-finite floats become None, numpy scalars become Python numbers."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return [clean(x) for x in v.tolist()]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, float | np.floating):
        f = float(v)
        return f if math.isfinite(f) else None
    return v
