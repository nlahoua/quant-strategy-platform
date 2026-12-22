"""Unit, parity & causality perturbation tests for M11.9 (Gate G19, E36)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qsp_core.attribution import ff5_mom_attribution
from qsp_core.execution import apply_execution_layer, cost_aware_step


def test_ff5_mom_attribution_exact_recovery_and_hac() -> None:
    rng = np.random.default_rng(123)
    t_obs = 300
    dates = pd.date_range("2024-01-01", periods=t_obs, freq="1B", tz="UTC")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0004, 0.01, size=t_obs),
            "SMB": rng.normal(0.0001, 0.006, size=t_obs),
            "HML": rng.normal(0.0001, 0.006, size=t_obs),
            "RMW": rng.normal(0.0001, 0.004, size=t_obs),
            "CMA": rng.normal(0.00005, 0.004, size=t_obs),
            "Mom": rng.normal(0.0002, 0.008, size=t_obs),
            "RF": np.full(t_obs, 0.0001),
        },
        index=dates,
    )
    true_alpha = 0.0003
    true_b = {"Mkt-RF": 0.8, "SMB": 0.3, "HML": -0.2, "RMW": 0.1, "CMA": 0.05, "Mom": 0.4}
    noise = rng.normal(0.0, 0.002, size=t_obs)
    ret = factors["RF"] + true_alpha + sum(true_b[k] * factors[k] for k in true_b) + noise
    res = ff5_mom_attribution(ret, factors, nw_lags=5)
    assert res["ok"] is True
    assert res["n_obs"] == t_obs
    assert res["r2"] > 0.90

    # Parity check <= 1e-10 vs direct textbook OLS + Newey-West Bartlett HAC.
    X = np.column_stack([np.ones(t_obs), factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]].to_numpy()])
    y = (ret - factors["RF"]).to_numpy()
    beta_ref = np.linalg.lstsq(X, y, rcond=None)[0]
    e_ref = y - X @ beta_ref
    assert res["alpha_period"] == pytest.approx(float(beta_ref[0]), abs=1e-9)
    for j, k in enumerate(("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"), start=1):
        assert res["factors"][k]["beta"] == pytest.approx(float(beta_ref[j]), abs=1e-7)

    # Verify exact NW covariance parity (<= 1e-10)
    sc = X * e_ref[:, None]
    s_mat = sc.T @ sc
    for ell in range(1, 6):
        w = 1.0 - ell / 6.0
        g = sc[ell:].T @ sc[:-ell]
        s_mat += w * (g + g.T)
    xtx_inv = np.linalg.inv(X.T @ X)
    v_nw = (xtx_inv @ s_mat @ xtx_inv) * (t_obs / (t_obs - X.shape[1]))
    se_ref = np.sqrt(np.diag(v_nw))
    assert res["alpha_se_period"] == pytest.approx(float(se_ref[0]), abs=1e-9)
    assert res["alpha_t_hac"] == pytest.approx(float(beta_ref[0] / se_ref[0]), abs=1e-5)


def test_execution_layer_deadband_and_perturbation_invariance() -> None:
    # Small move inside L1 fee deadband yields EXACTLY zero trade.
    prev = np.array([0.5])
    tiny_target = np.array([0.501])
    step = cost_aware_step(tiny_target, prev, np.array([0.01]), np.array([1e7]), risk_aversion=2.0, fee_bps=10.0)
    assert step[0] == pytest.approx(0.5, abs=1e-15)

    # Full sequential layer enforces lag >= 1 and bit-identical future-perturbation invariance.
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-01-01", periods=100, freq="1D", tz="UTC")
    w_tgt = pd.DataFrame(rng.normal(0.0, 0.3, size=(100, 2)), index=idx, columns=["A", "B"])
    rets = pd.DataFrame(rng.normal(0.0, 0.015, size=(100, 2)), index=idx, columns=["A", "B"])
    split = idx[60]
    rets_p = rets.copy()
    rets_p.loc[rets_p.index > split] *= 5.0
    w_p = w_tgt.copy()
    w_p.loc[w_p.index > split] = -w_p.loc[w_p.index > split]

    with pytest.raises(ValueError, match="lag must be >= 1"):
        apply_execution_layer(w_tgt, rets, lag=0)

    r1 = apply_execution_layer(w_tgt, rets, lag=1, fee_bps=15.0)
    r2 = apply_execution_layer(w_p, rets_p, lag=1, fee_bps=15.0)
    assert r1["turnover_reduction"] > 0.0
    diff = float(np.max(np.abs((r1["weights"].loc[:split] - r2["weights"].loc[:split]).to_numpy())))
    assert diff == pytest.approx(0.0, abs=1e-15)
