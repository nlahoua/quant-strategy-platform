"""Scorecard metrics against quantstats (PLAN section 9: parity <= 1e-9).

quantstats is an independent, widely used implementation. Where the two libraries define a metric differently, the
test pins the exact relation instead of hiding it:

* Ulcer index: quantstats divides the squared drawdowns by n - 1, Martin's original definition (ours) by n.
* Information ratio: quantstats reports the per-period value, ours is annualised (x sqrt(periods per year)).
* Win rate: quantstats ignores flat periods; ours counts them as "not a win". Equal on series without zeros.

Install the pinned reference with ``uv sync --group parity``; the test is skipped without it.
"""

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qsp_core import metrics, stats

qs = pytest.importorskip("quantstats")
warnings.filterwarnings("ignore", module="quantstats")

P = 365.0
TOL = 1e-9


def series(seed: int, n: int, drift: float, scale: float) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    r = pd.Series(rng.standard_t(4, n) * scale + drift, index=idx)
    r.iloc[0] = abs(r.iloc[0])  # quantstats measures drawdowns from the first close, ours from the start capital
    r[r == 0] = 1e-6
    b = pd.Series(rng.normal(drift / 2, scale * 1.2, n), index=idx)
    return r, b


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=TOL, abs_tol=TOL)


@settings(max_examples=25, deadline=None)
@given(
    st.integers(0, 2**31),
    st.integers(min_value=120, max_value=900),
    st.floats(min_value=-0.002, max_value=0.003),
    st.floats(min_value=0.002, max_value=0.04),
)
def test_scorecard_matches_quantstats(seed, n, drift, scale):
    r, b = series(seed, n, drift, scale)
    a, ab = r.to_numpy(), b.to_numpy()
    k = metrics.full_kpis(a, P, benchmark=ab, bootstrap=0)
    perf, risk, rel = k["performance"], k["risk"], k["relative"]
    assert close(perf["sharpe"], qs.stats.sharpe(r, periods=P))
    assert close(perf["sortino"], qs.stats.sortino(r, periods=P))
    assert close(perf["max_drawdown"], qs.stats.max_drawdown(r))
    assert close(perf["ann_vol"], qs.stats.volatility(r, periods=P))
    assert close(perf["cagr"], qs.stats.cagr(r, periods=P))
    assert close(perf["calmar"], qs.stats.calmar(r, periods=P))
    assert close(perf["hit_rate"], qs.stats.win_rate(r))
    assert close(risk["skew"], qs.stats.skew(r))
    assert close(risk["kurtosis"] - 3.0, qs.stats.kurtosis(r))
    assert close(risk["tail_ratio"], qs.stats.tail_ratio(r))
    assert close(metrics.var_parametric(a), qs.stats.value_at_risk(r))
    assert close(risk["ulcer_index"] * math.sqrt(n / (n - 1)), qs.stats.ulcer_index(r))
    assert close(rel["information_ratio"], qs.stats.information_ratio(r, b) * math.sqrt(P))
    greeks = qs.stats.greeks(r, b, periods=P)
    assert close(rel["beta"], greeks["beta"])
    assert close(rel["alpha_ann"], greeks["alpha"])
    assert close(float(np.prod(1 + a) - 1), qs.stats.comp(r))
    assert close(stats.max_drawdown(a), qs.stats.max_drawdown(r))
