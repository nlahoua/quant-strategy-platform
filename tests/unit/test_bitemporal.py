"""Point-in-time views: exact vintages, hard look-ahead barrier, strategy causality by perturbation."""

import numpy as np
import pandas as pd
import pytest
from qsp_core.bitemporal import LookAheadError, PointInTimeView, latest_as_of


def frame():
    et = pd.date_range("2025-01-01", periods=10, freq="1h", tz="UTC")
    df = pd.DataFrame({"symbol": "X", "event_time": et, "knowledge_time": et, "close": np.arange(10.0)})
    rev = df.iloc[[3]].copy()
    rev["knowledge_time"] = rev["event_time"] + pd.Timedelta(hours=4)
    rev["close"] = 33.0
    return pd.concat([df, rev], ignore_index=True)


def test_vintages():
    df = frame()
    view = PointInTimeView(df, df["knowledge_time"].max())
    t_before = df["event_time"][3] + pd.Timedelta(hours=1)
    t_after = df["event_time"][3] + pd.Timedelta(hours=5)
    assert view.frame_as_of(t_before).set_index("event_time")["close"].iloc[3] == 3.0
    assert view.frame_as_of(t_after).set_index("event_time")["close"].iloc[3] == 33.0
    assert view.first_release()["close"].iloc[3] == 3.0
    for t in (t_before, t_after):
        exact = view.frame_as_of(t).pivot(index="event_time", columns="symbol", values="close")
        fast = view.panel_as_of("close", t)
        pd.testing.assert_frame_equal(exact, fast, check_names=False, check_freq=False)
        pd.testing.assert_frame_equal(view.frame_as_of(t), latest_as_of(df, t), check_dtype=False)


def test_barriers():
    df = frame()
    t = df["event_time"][5]
    with pytest.raises(LookAheadError):  # barrier 1 breached: future rows handed to the view
        PointInTimeView(df, t)
    known = df[(df["event_time"] <= t) & (df["knowledge_time"] <= t)]
    view = PointInTimeView(known, t)
    with pytest.raises(LookAheadError):  # barrier 2: asking beyond as_of
        view.frame_as_of(t + pd.Timedelta(minutes=1))


@pytest.mark.parametrize("strategy", ["garch", "trend"])
def test_strategies_are_causal_under_perturbation(strategy):
    """Scramble everything after a cut-off: decisions up to the cut-off must not change."""
    from qsp_core import sim

    market = sim.generate_market(11, n_days=200, inject_faults=False, start=pd.Timestamp("2025-09-01", tz="UTC"))
    ohlcv, funding = market["crypto.spot.ohlcv"], market["crypto.perp.funding"]
    as_of = ohlcv["event_time"].max()
    cut = pd.Timestamp("2026-02-01", tz="UTC")

    def scramble(df, col):
        df = df.copy()
        late = df["event_time"] > cut
        rng = np.random.default_rng(0)
        df.loc[late, col] = df.loc[late, col].to_numpy() * rng.uniform(0.5, 1.5, late.sum())
        return df

    def run(o, f):
        if strategy == "garch":
            from garch_breakout import logic

            return logic.run(PointInTimeView(o, as_of), {"window_days": 30, "refit_days": 14})
        from trend_carry import logic

        return logic.run(PointInTimeView(o, as_of), PointInTimeView(f, as_of), {"slow_days": 40})

    base = run(ohlcv, funding)
    pert = run(scramble(scramble(ohlcv, "close"), "volume"), scramble(funding, "funding_rate"))
    a = base["signals"][base["signals"]["ts"] <= cut].reset_index(drop=True)
    b = pert["signals"][pert["signals"]["ts"] <= cut].reset_index(drop=True)
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b)
    # M3: the whole book (impact inputs, benchmark) and every grid configuration are causal as well
    pd.testing.assert_frame_equal(base["book"].loc[:cut], pert["book"].loc[:cut])
    assert {"impact_unit", "benchmark_return"} <= set(base["book"].columns)
    assert len(base["trials"]) == {"garch": 12, "trend": 6}[strategy]
    for t_base, t_pert in zip(base["trials"], pert["trials"], strict=True):
        assert t_base["params"] == t_pert["params"]
        pd.testing.assert_frame_equal(t_base["book"].loc[:cut], t_pert["book"].loc[:cut])
