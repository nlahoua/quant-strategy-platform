"""Template tests: the strategy runs and is causal (scrambling the future leaves past signals unchanged)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from __PACKAGE__ import logic
from qsp_core import sim
from qsp_core.bitemporal import PointInTimeView


def test_runs_and_is_causal():
    m = sim.generate_market(5, n_days=120, inject_faults=False)["crypto.spot.ohlcv"]
    as_of = m["event_time"].max()
    cut = m["event_time"].min() + pd.Timedelta(days=80)
    base = logic.run(PointInTimeView(m, as_of))["signals"]
    late = m["event_time"] > cut
    m2 = m.copy()
    m2.loc[late, "close"] *= np.random.default_rng(0).uniform(0.5, 1.5, late.sum())
    pert = logic.run(PointInTimeView(m2, as_of))["signals"]
    pd.testing.assert_frame_equal(
        base[base.ts <= cut].reset_index(drop=True), pert[pert.ts <= cut].reset_index(drop=True)
    )
