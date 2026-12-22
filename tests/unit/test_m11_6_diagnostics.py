"""Unit, reference-parity (<= 1e-12), and causal perturbation tests for qsp_core.diagnostics (M11.6)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from qsp_core import diagnostics, evaluate, metrics, validation
from scipy import stats as sps


def _textbook_jkm_lw(x: np.ndarray, y: np.ndarray, lags: int) -> dict[str, float]:
    """Independent textbook loop reference for JKM (2003) and Ledoit-Wolf (2008) Section 3.1."""
    t = len(x)
    mu_x = sum(float(v) for v in x) / t
    mu_y = sum(float(v) for v in y) / t
    var_x_s = sum((float(v) - mu_x) ** 2 for v in x) / (t - 1)
    var_y_s = sum((float(v) - mu_y) ** 2 for v in y) / (t - 1)
    cov_xy_s = sum((float(x[i]) - mu_x) * (float(y[i]) - mu_y) for i in range(t)) / (t - 1)
    sd_x = math.sqrt(var_x_s)
    sd_y = math.sqrt(var_y_s)
    rho = cov_xy_s / (sd_x * sd_y)
    sr_x = mu_x / sd_x
    sr_y = mu_y / sd_y
    delta = sr_x - sr_y

    theta = (2.0 * (1.0 - rho) + 0.5 * (sr_x**2 + sr_y**2 - 2.0 * sr_x * sr_y * rho**2)) / t
    jkm_se = math.sqrt(theta)
    jkm_z = delta / jkm_se
    jkm_p = 2.0 * float(sps.norm.cdf(-abs(jkm_z)))

    g_x = sum(float(v) ** 2 for v in x) / t
    g_y = sum(float(v) ** 2 for v in y) / t
    vx_pop = g_x - mu_x**2
    vy_pop = g_y - mu_y**2
    grad = np.array(
        [
            g_x / (vx_pop**1.5),
            -g_y / (vy_pop**1.5),
            -0.5 * mu_x / (vx_pop**1.5),
            0.5 * mu_y / (vy_pop**1.5),
        ],
        dtype=float,
    )
    rows = [[float(x[i]) - mu_x, float(y[i]) - mu_y, float(x[i]) ** 2 - g_x, float(y[i]) ** 2 - g_y] for i in range(t)]
    v_mat = np.asarray(rows, dtype=float)
    psi = np.zeros((4, 4), dtype=float)
    for i in range(t):
        psi += np.outer(v_mat[i], v_mat[i])
    psi /= t
    for j in range(1, lags + 1):
        gj = np.zeros((4, 4), dtype=float)
        for i in range(j, t):
            gj += np.outer(v_mat[i], v_mat[i - j])
        gj /= t
        w = 1.0 - j / (lags + 1.0)
        psi += w * (gj + gj.T)
    var_f = float(grad @ psi @ grad) / t
    lw_se = math.sqrt(var_f * ((t - 1.0) / t))
    lw_z = delta / lw_se
    lw_p = 2.0 * float(sps.norm.cdf(-abs(lw_z)))
    return {
        "delta": delta,
        "jkm_se": jkm_se,
        "jkm_z": jkm_z,
        "jkm_p": jkm_p,
        "lw_se": lw_se,
        "lw_z": lw_z,
        "lw_p": lw_p,
    }


def test_sharpe_diff_parity_vs_textbook_loop() -> None:
    rng = np.random.default_rng(42)
    n = 400
    f = rng.normal(0.0, 0.01, n)
    r_a = 0.0008 + 0.6 * f + rng.normal(0.0, 0.008, n)
    r_b = 0.0002 + 0.3 * f + rng.normal(0.0, 0.009, n)
    rf = np.full(n, 0.0001)

    lags = metrics.newey_west_lags(n)
    got = diagnostics.sharpe_diff_test(r_a, r_b, rf=rf, periods_per_year=252.0, lags=lags)
    ref = _textbook_jkm_lw(r_a - rf, r_b - rf, lags=lags)

    assert abs(got["delta_sr_per"] - ref["delta"]) <= 1e-12
    assert abs(got["jkm_se_per"] - ref["jkm_se"]) <= 1e-12
    assert abs(got["jkm_z"] - ref["jkm_z"]) <= 1e-12
    assert abs(got["jkm_p_value"] - ref["jkm_p"]) <= 1e-12
    assert abs(got["lw_hac_se_per"] - ref["lw_se"]) <= 1e-12
    assert abs(got["lw_hac_z"] - ref["lw_z"]) <= 1e-12
    assert abs(got["lw_hac_p_value"] - ref["lw_p"]) <= 1e-12
    assert got["lw_hac_lags"] == lags


def test_sharpe_diff_identical_series() -> None:
    rng = np.random.default_rng(7)
    r = rng.normal(0.0005, 0.01, 250)
    res = diagnostics.sharpe_diff_test(r, r.copy(), periods_per_year=252.0)
    assert res["delta_sr_per"] == 0.0
    assert res["jkm_z"] == 0.0
    assert res["jkm_p_value"] == 1.0
    assert res["lw_hac_z"] == 0.0
    assert res["lw_hac_p_value"] == 1.0
    assert res["ci95_ann"] == [0.0, 0.0]
    assert res["significant_5pct"] is False


def test_sharpe_diff_gaussian_lags0_matches_jkm_limit() -> None:
    rng = np.random.default_rng(123)
    n = 15000
    r_a = rng.normal(0.0004, 0.01, n)
    r_b = rng.normal(0.0001, 0.01, n)
    res = diagnostics.sharpe_diff_test(r_a, r_b, periods_per_year=252.0, lags=0)
    assert abs(res["lw_hac_se_per"] - res["jkm_se_per"]) / res["jkm_se_per"] < 0.03


def test_regime_decomposition_is_strictly_causal_under_future_perturbation() -> None:
    rng = np.random.default_rng(99)
    n = 420
    cutoff = 240
    net_a = rng.normal(0.0003, 0.01, n)
    bench_a = rng.normal(0.0002, 0.012, n)
    rf_a = np.full(n, 0.0001)

    net_b = net_a.copy()
    bench_b = bench_a.copy()
    # Perturb everything strictly from cutoff onward
    net_b[cutoff:] += rng.normal(0.05, 0.08, n - cutoff)
    bench_b[cutoff:] += rng.normal(-0.04, 0.09, n - cutoff)

    # Check causal label sequences at every bar t < cutoff are bit-identical
    vol_a = diagnostics._causal_vol_regimes(bench_a)
    vol_b = diagnostics._causal_vol_regimes(bench_b)
    assert vol_a[:cutoff] == vol_b[:cutoff]

    spec_a = diagnostics._causal_spectral_regimes(bench_a)
    spec_b = diagnostics._causal_spectral_regimes(bench_b)
    assert spec_a[:cutoff] == spec_b[:cutoff]

    # Boundary bar t == cutoff must also remain identical (depends strictly on 0..cutoff-1)
    assert vol_a[cutoff] == vol_b[cutoff]
    assert spec_a[cutoff] == spec_b[cutoff]

    # Prefix decomposition matches full decomposition on prefix slice
    dec_a = diagnostics.regime_decomposition(net_a[:cutoff], rf=rf_a[:cutoff], benchmark=bench_a[:cutoff])
    dec_b = diagnostics.regime_decomposition(net_b[:cutoff], rf=rf_a[:cutoff], benchmark=bench_b[:cutoff])
    assert dec_a["causal"] is True
    assert dec_a["lag"] == 1
    for bucket in ("calm", "normal", "stressed"):
        assert dec_a["vol_regimes"][bucket]["n_obs"] == dec_b["vol_regimes"][bucket]["n_obs"]
        assert dec_a["vol_regimes"][bucket]["sharpe"] == dec_b["vol_regimes"][bucket]["sharpe"]
    for bucket in ("structured", "mixed", "noisy"):
        assert dec_a["spectral_regimes"][bucket]["n_obs"] == dec_b["spectral_regimes"][bucket]["n_obs"]
        assert dec_a["spectral_regimes"][bucket]["sharpe"] == dec_b["spectral_regimes"][bucket]["sharpe"]


def test_fold_stability_and_param_drift_parity() -> None:
    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=500, freq="B")
    cfg_data = {
        "c1": rng.normal(0.0005, 0.01, len(idx)),
        "c2": rng.normal(0.0008, 0.012, len(idx)),
        "c3": rng.normal(0.0001, 0.009, len(idx)),
        "c4": rng.normal(0.0006, 0.011, len(idx)),
    }
    mat = pd.DataFrame(cfg_data, index=idx)
    grid = {
        "c1": {"lookback": 20, "z_entry": 1.0},
        "c2": {"lookback": 40, "z_entry": 1.5},
        "c3": {"lookback": 60, "z_entry": 2.0},
        "c4": {"lookback": 80, "z_entry": 2.5},
    }
    wins = validation.default_windows(len(mat), 252.0)
    wf = validation.walk_forward(mat, wins, 252.0)
    wf.pop("oos_path", None)

    fs = diagnostics.fold_stability(wf, mat, param_grid=grid, periods_per_year=252.0)
    assert fs["n_folds"] == len(wf["windows"])
    assert fs["n_switches"] == wf["n_switches"]
    assert 0.0 <= fs["parameter_stability"] <= 1.0
    assert abs(fs["parameter_stability"] + fs["switch_rate"] - 1.0) <= 1e-12
    assert 0.0 < fs["median_oos_rank_pct"] < 1.0
    assert "lookback" in fs["param_drift"]
    assert "z_entry" in fs["param_drift"]
    assert len(fs["param_drift"]["lookback"]["values"]) == fs["n_folds"]


def test_multi_strategy_regime_correlations() -> None:
    rng = np.random.default_rng(55)
    idx = pd.date_range("2021-01-01", periods=320, freq="B")
    mkt = rng.normal(0.0002, 0.01, len(idx))
    # Inject a stressed burst
    mkt[200:250] = rng.normal(-0.004, 0.035, 50)
    df = pd.DataFrame(
        {
            "s1": 0.7 * mkt + rng.normal(0, 0.006, len(idx)),
            "s2": 0.5 * mkt + rng.normal(0, 0.007, len(idx)),
            "s3": -0.2 * mkt + rng.normal(0, 0.008, len(idx)),
        },
        index=idx,
    )
    out = diagnostics.multi_strategy_regime_correlations(df, reference_series=mkt)
    assert out["full"]["causal"] is True
    assert out["calm_normal"]["causal"] is True
    assert out["stressed"]["causal"] is True
    assert out["left_tail_10pct"]["causal"] is False
    assert out["full"]["n_obs"] == len(idx)
    assert out["stressed"]["n_obs"] > 0
    assert out["calm_normal"]["n_obs"] > 0
    assert out["left_tail_10pct"]["n_obs"] >= 32
    for key in ("full", "calm_normal", "stressed", "left_tail_10pct"):
        mat = out[key]["matrix"]
        assert len(mat) == 3 and len(mat[0]) == 3
        for i in range(3):
            assert abs(mat[i][i] - 1.0) <= 1e-12


def test_evaluate_attaches_diagnostics() -> None:
    rng = np.random.default_rng(2025)
    idx = pd.date_range("2020-01-01", periods=360, freq="B")
    gross = rng.normal(0.0005, 0.01, len(idx))
    turn = np.full(len(idx), 0.05)
    bench = rng.normal(0.0003, 0.012, len(idx))
    trials = pd.DataFrame(
        {
            "a": gross + rng.normal(0, 0.002, len(idx)),
            "b": gross + rng.normal(0, 0.003, len(idx)),
            "c": gross - 0.0002 + rng.normal(0, 0.002, len(idx)),
        },
        index=idx,
    )
    inp = evaluate.Inputs(
        module_id="strat-trend-carry",
        index=idx,
        gross=gross,
        turnover=turn,
        periods_per_year=252.0,
        bucket="1d",
        cost_bps=10.0,
        benchmark=bench,
        trials_net=trials,
        param_grid={"a": {"lb": 20}, "b": {"lb": 40}, "c": {"lb": 60}},
        bootstrap=0,
    )
    doc = evaluate.evaluate(inp)
    assert "fold_stability" in doc
    assert "regime_decomposition" in doc
    assert doc["fold_stability"]["n_folds"] > 0
    assert doc["regime_decomposition"]["causal"] is True
    assert doc["regime_decomposition"]["reference_source"] == "benchmark"
    assert doc["regime_decomposition"]["tail_correlation"] is not None


def test_champion_challenger_diff_structure() -> None:
    rng = np.random.default_rng(31)
    idx = pd.date_range("2021-01-01", periods=500, freq="B")
    r_a = rng.normal(0.0007, 0.01, len(idx))
    r_b = rng.normal(0.0002, 0.011, len(idx))
    out = diagnostics.champion_challenger_diff(
        idx, r_a, r_b, "Champion", "Challenger", periods_per_year=252.0, max_points=120
    )
    assert out["test"]["n_obs"] == 500
    assert len(out["relative_wealth"]["ratio"]) == 120
    assert out["kpis_champion"]["sharpe"] == pytest.approx(out["test"]["sr_a_ann"], rel=1e-12)
    assert out["kpis_challenger"]["sharpe"] == pytest.approx(out["test"]["sr_b_ann"], rel=1e-12)
