"""Unit, alpha-recovery & publication-lag perturbation tests for strat-residual-momentum."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView
from strat_residual_momentum import logic


def _synthetic_fixture(n_days: int = 380, n_syms: int = 26, seed: int = 13, factor_lag_days: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_days, tz="UTC")
    mkt = rng.normal(0.0004, 0.01, size=n_days)
    rows = []
    for i in range(n_syms):
        sym = f"EQ{i:02d}"
        beta = 0.6 + 0.05 * i
        alpha = (i - n_syms / 2) * 0.00025
        eps = rng.normal(alpha, 0.011, size=n_days)
        px = 100.0 * np.cumprod(1.0 + beta * mkt + eps)
        for d, p in zip(dates, px, strict=True):
            rows.append(
                {
                    "symbol": sym,
                    "event_time": d,
                    "knowledge_time": d,
                    "open": float(p),
                    "high": float(p * 1.005),
                    "low": float(p * 0.995),
                    "close": float(p),
                    "adj_close": float(p),
                    "volume": 250_000.0,
                }
            )
    bars = pd.DataFrame(rows)
    lag = pd.Timedelta(days=factor_lag_days)
    fac_rows = []
    for d, m in zip(dates, mkt, strict=True):
        fac_rows.append({"symbol": "MKT_RF", "event_time": d, "knowledge_time": d + lag, "value": float(m)})
        fac_rows.append({"symbol": "RF", "event_time": d, "knowledge_time": d + lag, "value": 0.0001})
    factors = pd.DataFrame(fac_rows)
    univ = pd.DataFrame(
        [
            {"symbol": f"EQ{i:02d}", "event_time": dates[0], "knowledge_time": dates[0], "member": True}
            for i in range(n_syms)
        ]
    )
    return bars, factors, univ, dates


def test_perturbation_invariance_all_grid_configs() -> None:
    bars, factors, univ, dates = _synthetic_fixture()
    cut_date = dates[310]
    as_of = dates[-1]
    bars_pert = bars.copy()
    bars_pert.loc[bars_pert["event_time"] > cut_date, ["close", "adj_close"]] *= 1.37

    view_base = PointInTimeView(bars, as_of)
    view_pert = PointInTimeView(bars_pert, as_of)
    for gcfg in logic.grid_configs().values():
        p = {**logic.DEFAULTS, **gcfg}
        r_base = logic.run(view_base, p, univ_df=univ, factors_df=factors)
        r_pert = logic.run(view_pert, p, univ_df=univ, factors_df=factors)
        b0 = r_base["book"][r_base["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        b1 = r_pert["book"][r_pert["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        assert np.allclose(b0, b1, atol=1e-12, rtol=0.0)
        if not r_base["signals"].empty:
            assert float(r_base["signals"]["weight"].abs().max()) <= 0.10 + 1e-12


def test_publication_lag_and_unit_perturbation_invariance() -> None:
    bars, factors, univ, dates = _synthetic_fixture(factor_lag_days=60)
    cut_date = dates[310]
    # Keep knowledge_time <= as_of (barrier 1) while perturbing rows with knowledge_time > cut_date
    as_of = dates[-1] + pd.Timedelta(days=65)
    fac_pert = factors.copy()
    fac_pert.loc[fac_pert["knowledge_time"] > cut_date, "value"] *= -2.5
    fac_pert.loc[fac_pert["event_time"] == dates[-1], "value"] = 0.40

    view = PointInTimeView(bars, as_of)
    for gcfg in logic.grid_configs().values():
        p = {**logic.DEFAULTS, **gcfg}
        r0 = logic.run(view, p, univ_df=univ, factors_df=factors)
        r1 = logic.run(view, p, univ_df=univ, factors_df=fac_pert)
        b0 = r0["book"][r0["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        b1 = r1["book"][r1["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        assert np.allclose(b0, b1, atol=1e-12, rtol=0.0)


def test_alpha_spread_recovery_nonzero_residual_t() -> None:
    rng = np.random.default_rng(42)
    n_days = 340
    n_syms = 24
    dates = pd.bdate_range("2020-01-02", periods=n_days, tz="UTC")
    mkt = rng.normal(0.0003, 0.01, size=n_days)
    rows = []
    for i in range(n_syms):
        # Identical beta=1.0, strong monotonic alpha spread from -0.004 to +0.004/day
        alpha = -0.004 + (0.008 * i / (n_syms - 1))
        eps = rng.normal(alpha, 0.006, size=n_days)
        px = 100.0 * np.cumprod(1.0 + 1.0 * mkt + eps)
        for d, p in zip(dates, px, strict=True):
            rows.append(
                {
                    "symbol": f"A{i:02d}",
                    "event_time": d,
                    "knowledge_time": d,
                    "open": float(p),
                    "high": float(p * 1.002),
                    "low": float(p * 0.998),
                    "close": float(p),
                    "adj_close": float(p),
                    "volume": 500_000.0,
                }
            )
    bars = pd.DataFrame(rows)
    fac = pd.DataFrame(
        [
            {"symbol": "MKT_RF", "event_time": d, "knowledge_time": d, "value": float(m)}
            for d, m in zip(dates, mkt, strict=True)
        ]
        + [{"symbol": "RF", "event_time": d, "knowledge_time": d, "value": 0.0} for d in dates]
    )
    univ = pd.DataFrame(
        [
            {"symbol": f"A{i:02d}", "event_time": dates[0], "knowledge_time": dates[0], "member": True}
            for i in range(n_syms)
        ]
    )
    res = logic.run(PointInTimeView(bars, dates[-1]), logic.DEFAULTS, univ_df=univ, factors_df=fac)
    assert res["diagnostics"]["residual_t_top20"] is not None
    assert res["diagnostics"]["residual_t_top20"] > 1.5
    last_sigs = res["signals"][res["signals"]["ts"] == res["signals"]["ts"].max()]
    assert "A23" in set(last_sigs["symbol"])
    assert "A00" not in set(last_sigs["symbol"])


def test_outputs_diagnostics_and_grid_trials() -> None:
    bars, factors, univ, dates = _synthetic_fixture()
    res = logic.run(PointInTimeView(bars, dates[-1]), logic.DEFAULTS, univ_df=univ, factors_df=factors)
    diag = res["diagnostics"]
    assert diag["active_names_avg"] > 5
    assert diag["mean_selected_beta"] is not None
    assert diag["residual_t_top20"] is not None and abs(diag["residual_t_top20"]) > 0.1
    assert len(diag["waterfall"]) == 3
    assert res["trials"]["config_id"].nunique() == 4
    assert not res["book"].empty
    assert not res["signals"].empty
