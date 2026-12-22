"""__MODULE_ID__ – pure strategy logic. Replace the body of ``run``; keep the signature.

Rules of the platform (enforced, not just documented):
* read data only through the ``PointInTimeView`` you are given – asking beyond ``as_of`` raises
* weights at index t are decided at the close of t and executed at t+1 by ``run_backtest``
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView
from qsp_core.engine import run_backtest, weight_changes

DEFAULTS = {"lookback_days": 30}


def daily(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily closes labelled at the 00:00 UTC close; a day that has not closed yet (live data) has no bar."""
    out = panel.resample("24h", label="right", closed="right").last()
    return out[out.index <= panel.index.max()]


def run(view: PointInTimeView, params: dict | None = None, cancelled=lambda: False) -> dict:
    p = {**DEFAULTS, **(params or {})}
    signal_close = daily(view.panel("close", vintage="first_release"))
    pnl_close = daily(view.panel("close", vintage="latest"))
    momentum = np.log(signal_close).diff(p["lookback_days"])
    weights = np.sign(momentum).fillna(0.0) / signal_close.shape[1]
    returns = pnl_close.pct_change().fillna(0.0)
    start = returns.index[0] + pd.Timedelta(days=p["lookback_days"])
    valid = returns.index >= start
    book = run_backtest(weights[valid], returns[valid])
    return {"book": book, "signals": weight_changes(weights[valid]), "diagnostics": {"symbols": signal_close.shape[1]}}
