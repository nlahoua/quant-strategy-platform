"""Engine parity against a deliberately naive loop (the reference implementation)."""

import itertools

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qsp_core.costs import SquareRootImpact
from qsp_core.engine import (
    breakeven_cost_bps,
    flatten_at,
    holding_period,
    net_returns,
    run_backtest,
    session_ends,
    weight_changes,
)


def naive(weights, returns, lag=1, carry=None, sigma=None, adv=None, y=1.0):
    """The reference: one bar at a time, no vectorisation, no pandas."""
    n, k = returns.shape
    gross, turnover, impact = np.zeros(n), np.zeros(n), np.zeros(n)
    held_prev = np.zeros(k)
    for t in range(n):
        held = weights[t - lag] if t >= lag else np.zeros(k)  # decided at t-lag, earns bar t
        gross[t] = float(np.dot(held, returns[t]))
        if carry is not None:
            gross[t] += float(np.dot(held, carry[t]))
        trade = held - held_prev
        turnover[t] = float(np.abs(trade).sum())
        if sigma is not None:
            impact[t] = sum(y * sigma[t, i] * abs(trade[i]) ** 1.5 / np.sqrt(adv[t, i]) for i in range(k))
        held_prev = held
    return gross, turnover, impact


@settings(max_examples=60, deadline=None)
@given(
    st.integers(min_value=2, max_value=60),
    st.integers(min_value=1, max_value=5),
    st.integers(min_value=1, max_value=3),
    st.integers(0, 2**31),
)
def test_parity_with_naive_loop(n, k, lag, seed):
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (n, k))
    r = rng.normal(0, 0.02, (n, k))
    c = rng.normal(0, 1e-4, (n, k))
    sigma = rng.uniform(0.01, 0.05, (n, k))
    adv = rng.uniform(1e6, 1e9, (n, k))
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    frame = lambda a: pd.DataFrame(a, idx)  # noqa: E731
    book = run_backtest(frame(w), frame(r), frame(c), lag=lag, impact=SquareRootImpact(frame(sigma), frame(adv)))
    g, t, imp = naive(w, r, lag, c, sigma, adv)
    assert np.max(np.abs(book["gross_return"].to_numpy() - g)) <= 1e-12
    assert np.max(np.abs(book["turnover"].to_numpy() - t)) <= 1e-12
    assert np.max(np.abs(book["impact_unit"].to_numpy() - imp)) <= 1e-12


def test_delay_and_intraday_helpers():
    idx = pd.date_range("2025-01-01", periods=4, freq="1D", tz="UTC")
    r = pd.DataFrame({"A": [0.1, 0.2, 0.3, 0.4]}, idx)
    w = pd.DataFrame({"A": [1.0, 0.0, 0.0, 0.0]}, idx)
    assert run_backtest(w, r, lag=2)["gross_return"].tolist() == [0.0, 0.0, 0.3, 0.0]
    with pytest.raises(ValueError):
        run_backtest(w, r, lag=0)
    hours = pd.date_range("2025-01-01 21:00", periods=6, freq="1h", tz="UTC")
    ends = session_ends(hours)
    assert ends.tolist() == [False, False, True, False, False, True]
    flat = flatten_at(pd.DataFrame({"A": 1.0}, hours), ends)
    assert flat["A"].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        flatten_at(flat, ends[:3])
    # a position held for H bars and then closed: holding period H
    w = pd.DataFrame({"A": ([1.0] * 5 + [0.0] * 5) * 4})
    assert holding_period(w) == pytest.approx(5.0)
    assert holding_period(w * 0) == float("inf")
    log = weight_changes(pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]}, idx))
    assert log["weight"].tolist() == [1.0, 0.0]


def test_impact_refuses_unknown_liquidity_and_reports_benchmark():
    idx = pd.date_range("2025-01-01", periods=3, freq="1D", tz="UTC")
    r = pd.DataFrame({"A": [0.01, 0.02, 0.03]}, idx)
    w = pd.DataFrame({"A": [1.0, 1.0, 0.0]}, idx)
    unknown = SquareRootImpact(pd.DataFrame({"A": np.nan}, idx), pd.DataFrame({"A": np.nan}, idx))
    with pytest.raises(ValueError, match="no volatility"):
        run_backtest(w, r, impact=unknown)
    book = run_backtest(w, r, benchmark=r["A"])
    assert book["benchmark_return"].tolist() == [0.01, 0.02, 0.03]


def test_zero_signal_earns_nothing_and_costs_are_monotone():
    idx = pd.date_range("2025-01-01", periods=50, freq="1D", tz="UTC")
    r = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (50, 2)), idx)
    book = run_backtest(pd.DataFrame(0.0, idx, r.columns), r)
    assert book["gross_return"].abs().sum() == 0 and book["turnover"].sum() == 0
    w = pd.DataFrame(np.sign(np.random.default_rng(2).normal(size=(50, 2))), idx)
    b = run_backtest(w, r)
    nets = [net_returns(b["gross_return"], b["turnover"], c).sum() for c in (0, 5, 10, 25)]
    assert all(a >= b_ for a, b_ in itertools.pairwise(nets))
    be = breakeven_cost_bps(b["gross_return"], b["turnover"])
    assert abs(net_returns(b["gross_return"], b["turnover"], be).sum()) < 1e-12


def test_execution_is_next_bar():
    idx = pd.date_range("2025-01-01", periods=3, freq="1D", tz="UTC")
    r = pd.DataFrame({"A": [0.10, 0.20, 0.30]}, idx)
    w = pd.DataFrame({"A": [1.0, 0.0, 0.0]}, idx)  # decided at close of day 0
    book = run_backtest(w, r)
    assert book["gross_return"].tolist() == [0.0, 0.20, 0.0]
