"""Vectorised backtest engine for portfolio (daily) and intraday strategies.

Execution semantics (the single most important convention of the platform):

* ``weights`` at index ``t`` are *decided* at the close of bar ``t`` with information known at ``t``.
* They are *executed* at the start of bar ``t + lag`` (``lag >= 1``, default 1) and earn the return of that bar
  onwards. ``lag = 2`` is the delay test: how much of the edge survives a one-bar slower execution?
* Turnover ``sum |w_t - w_{t-1}|`` is charged in the bar in which the trade is executed.
* Intraday strategies flatten at session ends: a decision of zero at the last bar of a session is enforced by
  :func:`flatten_at`, so no position is held across the break.
* Cost models live in :mod:`qsp_core.costs`. The engine only reports the inputs they need per bar
  (``turnover`` for linear costs, ``impact_unit`` for square-root impact), so costs stay query-time parameters.

The naive loop in ``tests/unit/test_engine.py`` is the reference implementation; parity is property-tested to
1e-12 on random portfolios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import SquareRootImpact
from .costs import net_returns as _net_returns


def run_backtest(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    carry: pd.DataFrame | None = None,
    *,
    lag: int = 1,
    impact: SquareRootImpact | None = None,
    benchmark: pd.Series | None = None,
) -> pd.DataFrame:
    """Portfolio path of target ``weights`` over bar ``returns``.

    ``carry`` (optional) holds per-bar cash flows per unit of position, e.g. negative funding paid by longs.
    Returns a frame indexed like ``returns`` with ``gross_return, turnover, gross_exposure, net_exposure`` and,
    when requested, ``impact_unit`` (see :mod:`qsp_core.costs`) and ``benchmark_return``.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1: a decision at the close of t cannot trade before t+1")
    cols = returns.columns
    weights = weights.reindex(index=returns.index, columns=cols).fillna(0.0)
    held = weights.shift(lag).fillna(0.0)  # position during bar t was decided at the close of t-lag
    r = returns.fillna(0.0)
    gross = (held * r).sum(axis=1)
    if carry is not None:
        gross = gross + (held * carry.reindex(index=returns.index, columns=cols).fillna(0.0)).sum(axis=1)
    trades = held.diff()
    if len(held):
        trades.iloc[0] = held.iloc[0]
    out = pd.DataFrame(
        {
            "gross_return": gross.astype(float),
            "turnover": trades.abs().sum(axis=1).astype(float),
            "gross_exposure": held.abs().sum(axis=1).astype(float),
            "net_exposure": held.sum(axis=1).astype(float),
        },
        index=returns.index,
    )
    if impact is not None:
        out["impact_unit"] = impact.unit(trades)
    if benchmark is not None:
        out["benchmark_return"] = benchmark.reindex(returns.index).fillna(0.0).astype(float)
    return out


def flatten_at(weights: pd.DataFrame, session_end: pd.Series | np.ndarray) -> pd.DataFrame:
    """Force the decision to zero at every bar flagged as a session end (intraday: flat overnight)."""
    mask = np.asarray(session_end, dtype=bool)
    if mask.shape[0] != len(weights):
        raise ValueError("session_end must have one flag per bar")
    out = weights.copy()
    out.loc[mask] = 0.0
    return out


def session_ends(index: pd.DatetimeIndex, session: str = "1D") -> np.ndarray:
    """Flags the last bar of each session (calendar bucket of length ``session``)."""
    bucket = index.floor(session)
    nxt = np.append(bucket[1:], pd.NaT)
    return np.asarray(bucket != nxt)


def net_returns(gross: np.ndarray, turnover: np.ndarray, cost_bps: float, risk_scale: float = 1.0) -> np.ndarray:
    """Linear cost model: net = risk_scale * (gross - cost_bps/1e4 * turnover). See :func:`qsp_core.costs.net_returns`
    for square-root impact on top."""
    return _net_returns(gross, turnover, cost_bps, risk_scale)


def breakeven_cost_bps(gross: np.ndarray, turnover: np.ndarray) -> float:
    """Cost per unit turnover (bps) at which the mean net return is zero."""
    t = float(np.nansum(turnover))
    return float(np.nansum(gross) / t * 1e4) if t > 0 else float("inf")


def weight_changes(weights: pd.DataFrame) -> pd.DataFrame:
    """Long-format signal log (ts, symbol, weight) containing only the bars where a target weight changes."""
    changed = weights.diff().fillna(weights) != 0
    w = weights.where(changed)
    w.index.name = "ts"
    long = w.reset_index().melt(id_vars="ts", var_name="symbol", value_name="weight").dropna()
    return long.sort_values(["ts", "symbol"]).reset_index(drop=True)


def holding_period(weights: pd.DataFrame) -> float:
    """Average holding period in bars: mean gross exposure divided by mean one-way turnover per bar."""
    held = weights.fillna(0.0)
    one_way = held.diff().fillna(held).abs().sum(axis=1).mean() / 2.0  # the first entry is a trade too
    exposure = held.abs().sum(axis=1).mean()
    return float(exposure / one_way) if one_way > 0 else float("inf")
