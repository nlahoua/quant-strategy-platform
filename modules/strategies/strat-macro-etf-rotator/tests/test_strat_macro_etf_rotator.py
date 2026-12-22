"""Unit & bit-identical future/publication-lag perturbation tests for strat-macro-etf-rotator."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView
from strat_macro_etf_rotator import logic


def _synthetic_fixture(n_days: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days, tz="UTC")
    syms = ["EQ_GLOBAL", "EQ_EM", "GOLD_ETC", "CASH_ETF"]
    drifts = [0.0005, 0.0003, 0.0002, 0.0001]
    vols = [0.011, 0.014, 0.009, 0.0005]
    rows = []
    for sym, mu, sd in zip(syms, drifts, vols, strict=True):
        rets = rng.normal(mu, sd, size=n_days)
        px = 100.0 * np.cumprod(1.0 + rets)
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
                    "volume": 100_000.0,
                }
            )
    bars = pd.DataFrame(rows)
    ref = pd.DataFrame(
        [
            {"symbol": "EQ_GLOBAL", "asset_class": "etf", "currency": "EUR", "ter": 0.0020},
            {"symbol": "EQ_EM", "asset_class": "etf", "currency": "USD", "ter": 0.0018},
            {"symbol": "GOLD_ETC", "asset_class": "etf", "currency": "EUR", "ter": 0.0015},
            {"symbol": "CASH_ETF", "asset_class": "etf", "currency": "EUR", "ter": 0.0010},
        ]
    )
    fx = pd.DataFrame(
        [
            {
                "symbol": "USD",
                "event_time": d,
                "knowledge_time": d + pd.Timedelta(hours=24),
                "rate": 1.08 + 0.02 * np.sin(i / 25),
            }
            for i, d in enumerate(dates)
        ]
    )
    estr = pd.DataFrame(
        [
            {"symbol": "ESTR", "event_time": d, "knowledge_time": d + pd.Timedelta(hours=24), "value": 0.03}
            for d in dates
        ]
    )
    return bars, ref, fx, estr, dates


def test_perturbation_invariance_all_grid_configs() -> None:
    bars, ref, fx, estr, dates = _synthetic_fixture()
    cut_date = dates[170]
    as_of = dates[-1]
    bars_pert = bars.copy()
    bars_pert.loc[bars_pert["event_time"] > cut_date, ["close", "adj_close"]] *= 1.45

    view_base = PointInTimeView(bars, as_of)
    view_pert = PointInTimeView(bars_pert, as_of)
    for gcfg in logic.grid_configs().values():
        p = {**logic.DEFAULTS, **gcfg}
        r_base = logic.run(view_base, p, ref_df=ref, fx_df=fx, estr_df=estr)
        r_pert = logic.run(view_pert, p, ref_df=ref, fx_df=fx, estr_df=estr)
        b0 = r_base["book"][r_base["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        b1 = r_pert["book"][r_pert["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        assert np.allclose(b0, b1, atol=1e-12, rtol=0.0)
        assert float(r_base["signals"]["weight"].abs().max()) <= 0.25 + 1e-12


def test_auxiliary_publication_lag_and_unit_perturbation_invariance() -> None:
    bars, ref, fx, estr, dates = _synthetic_fixture()
    cut_date = dates[170]
    as_of = dates[-1]
    # Perturb rows whose knowledge_time is strictly after cut_date (even if event_time <= cut_date)
    # AND set an extreme future ESTR value (0.35) to verify zero global nanmax auto-scaling leak.
    fx_pert = fx.copy()
    fx_pert.loc[fx_pert["knowledge_time"] > cut_date, "rate"] *= 1.50
    estr_pert = estr.copy()
    estr_pert.loc[estr_pert["knowledge_time"] > cut_date, "value"] = 0.09
    estr_pert.loc[estr_pert["event_time"] == dates[-1], "value"] = 0.35

    view = PointInTimeView(bars, as_of)
    for gcfg in logic.grid_configs().values():
        p = {**logic.DEFAULTS, **gcfg}
        r0 = logic.run(view, p, ref_df=ref, fx_df=fx, estr_df=estr)
        r1 = logic.run(view, p, ref_df=ref, fx_df=fx_pert, estr_df=estr_pert)
        b0 = r0["book"][r0["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        b1 = r1["book"][r1["book"]["ts"] <= cut_date]["gross_return"].to_numpy()
        assert np.allclose(b0, b1, atol=1e-12, rtol=0.0)


def test_outputs_diagnostics_and_grid_trials() -> None:
    bars, ref, fx, estr, dates = _synthetic_fixture()
    res = logic.run(PointInTimeView(bars, dates[-1]), logic.DEFAULTS, ref_df=ref, fx_df=fx, estr_df=estr)
    diag = res["diagnostics"]
    assert diag["etf_count"] == 4
    assert diag["hindsight_universe"] is True
    assert len(diag["waterfall"]) == 3
    assert res["trials"]["config_id"].nunique() == 4
    assert not res["book"].empty
    assert not res["signals"].empty
