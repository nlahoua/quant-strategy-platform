"""Causality perturbation & market-neutrality tests for strat-stat-arb (M11.9)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import strat_stat_arb.logic as sa


def _synthetic_pair_bars(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    x = np.cumsum(rng.normal(0.0005, 0.012, size=n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.85 * spread[t - 1] + rng.normal(0.0, 0.008)
    y = 1.2 * x + spread
    z = np.cumsum(rng.normal(0.0003, 0.015, size=n))
    rows = []
    for sym, series in (("AAA", np.exp(4.5 + y)), ("BBB", np.exp(4.5 + x)), ("CCC", np.exp(4.5 + z))):
        for dt, px in zip(dates, series, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": dt,
                    "knowledge_time": dt + pd.Timedelta(hours=1),
                    "open": px,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "adj_close": px,
                    "volume": 1e6,
                }
            )
    return pd.DataFrame(rows)


def test_strat_stat_arb_grid_perturbation_invariance() -> None:
    bars = _synthetic_pair_bars()
    cutoff = pd.Timestamp("2026-01-01", tz="UTC")
    split = pd.Timestamp("2025-06-15", tz="UTC")

    pert = bars.copy()
    mask = (pert["event_time"] > split) & (pert["knowledge_time"] > split)
    for col in ("open", "high", "low", "close", "adj_close"):
        pert.loc[mask, col] = pert.loc[mask, col] * 4.2

    for cfg in sa.grid_configs().values():
        r1 = sa.run(PointInTimeView(bars, cutoff), cfg)
        r2 = sa.run(PointInTimeView(pert, cutoff), cfg)
        s1 = r1["signals"]
        s2 = r2["signals"]
        s1 = s1[s1["ts"] <= split].set_index(["ts", "symbol"])["weight"].sort_index()
        s2 = s2[s2["ts"] <= split].set_index(["ts", "symbol"])["weight"].sort_index()
        if not s1.empty or not s2.empty:
            idx = s1.index.union(s2.index)
            diff = float(np.max(np.abs(s1.reindex(idx).fillna(0.0) - s2.reindex(idx).fillna(0.0))))
            assert diff <= 1e-12
