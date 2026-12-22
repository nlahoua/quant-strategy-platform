import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qsp_core import sim, stats


def test_basic_metrics():
    r = np.full(365, 0.001)
    assert stats.max_drawdown(r) == 0
    assert stats.cagr(r, 365) == pytest.approx(1.001**365 - 1)
    path = np.array([0.1, -0.5, 0.2])
    assert stats.max_drawdown(path) == pytest.approx(-0.5)


def test_psr_dsr_properties():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, 1000)
    psr = stats.probabilistic_sharpe(r)
    assert 0.5 < psr < 1
    assert stats.deflated_sharpe(r, n_trials=1) == pytest.approx(psr)
    assert stats.deflated_sharpe(r, n_trials=100) < stats.deflated_sharpe(r, n_trials=10) < psr


def test_expected_max_sharpe_matches_monte_carlo():
    rng = np.random.default_rng(5)
    n, var = 20, 0.01
    mc = rng.normal(0, math.sqrt(var), (20000, n)).max(axis=1).mean()
    assert stats.expected_max_sharpe(n, var) == pytest.approx(mc, rel=0.03)


@settings(max_examples=40, deadline=None)
@given(st.integers(min_value=10, max_value=400), st.integers(min_value=3, max_value=60), st.integers(0, 2**31))
def test_lttb_keeps_endpoints_and_size(n, k, seed):
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=float)
    y = rng.normal(size=n).cumsum()
    sx, _sy = stats.lttb(x, y, k)
    assert sx[0] == x[0] and sx[-1] == x[-1]
    assert len(sx) == min(n, k) if k >= 3 else len(sx) == n
    assert np.all(np.diff(sx) > 0)


def test_calibration_gate():
    res = sim.calibrate(2026, n=400)
    lo, hi = res["band"]
    assert lo <= res["null_green_rate"] <= hi
    assert res["power"] >= 0.95
    assert res["best_of_green_dsr"] <= 0.05 < res["best_of_green_uncorrected"]
