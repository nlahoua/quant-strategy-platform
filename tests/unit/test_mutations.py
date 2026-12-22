"""Unit tests for deterministic structural mutation engine (qsp_core.mutations)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qsp_core import mutations as mut


def _synth_prices(n_days: int = 240, n_assets: int = 8, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n_days, tz="UTC")
    drifts = np.linspace(0.0001, 0.0012, n_assets)
    rets = rng.normal(drifts, 0.012, size=(n_days, n_assets))
    px = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(px, index=idx, columns=[f"S{i}" for i in range(n_assets)])


def _pert(df: pd.DataFrame, cut: int = 170, factor: float = 1.43) -> pd.DataFrame:
    out = df.copy()
    out.iloc[cut:] = out.iloc[cut:] * factor
    return out


def test_operator_catalog_complete_and_unique() -> None:
    ids = [op["operator_id"] for op in mut.MUTATION_OPERATORS]
    assert ids == [
        "OP_DSP_FILTER_SWAP",
        "OP_ORTHOGONAL_DECOMP",
        "OP_REGIME_GATE",
        "OP_CROSS_SOURCE_ETF_MAP",
        "OP_FRICTION_TAX_HYSTERESIS",
        "OP_ABLATION_PRUNE",
    ]
    assert len(set(ids)) == 6


def test_dsp_filter_swap_causal_and_capped() -> None:
    px = _synth_prices()
    for kind in ("supersmoother", "butterworth", "bessel", "kalman"):
        w0 = mut.op_dsp_filter_swap(px, filter_kind=kind, fast_period=12.0, slow_period=40.0, max_weight=0.25)
        w1 = mut.op_dsp_filter_swap(_pert(px), filter_kind=kind, fast_period=12.0, slow_period=40.0, max_weight=0.25)
        diff = float((w0.iloc[:170] - w1.iloc[:170]).abs().to_numpy().max())
        assert diff <= 1e-12, f"{kind} leaked future perturbation: {diff}"
        assert float(w0.abs().to_numpy().max()) <= 0.25 + 1e-12


def test_orthogonal_decomp_causal_and_capped() -> None:
    px = _synth_prices()
    ret0 = px.pct_change().fillna(0.0)
    ret1 = _pert(px).pct_change().fillna(0.0)
    fac0 = ret0.mean(axis=1)
    fac1 = ret1.mean(axis=1)

    for mode in ("capm_residual", "modwt_slow", "modwt_reversion"):
        w0 = mut.op_orthogonal_decomp(ret0, fac0, mode=mode, window=60, skip=5, top_k=4, max_weight=0.20)
        w1 = mut.op_orthogonal_decomp(ret1, fac1, mode=mode, window=60, skip=5, top_k=4, max_weight=0.20)
        diff = float((w0.iloc[:170] - w1.iloc[:170]).abs().to_numpy().max())
        assert diff <= 1e-12, f"{mode} leaked future perturbation: {diff}"
        assert float(w0.abs().to_numpy().max()) <= 0.20 + 1e-12


def test_regime_gate_causal_and_bounded() -> None:
    px = _synth_prices(n_days=220, n_assets=6)
    ret0 = px.pct_change().fillna(0.0)
    ret1 = _pert(px, cut=160).pct_change().fillna(0.0)
    base_w = pd.DataFrame(0.15, index=px.index, columns=px.columns)

    for gkind in ("cusum_entropy", "mst_compression", "macro_rate"):
        w0, g0 = mut.op_regime_gate(base_w, ret0, gate_kind=gkind, window=45, floor_scale=0.10)
        w1, g1 = mut.op_regime_gate(base_w, ret1, gate_kind=gkind, window=45, floor_scale=0.10)
        assert float((g0.iloc[:160] - g1.iloc[:160]).abs().max()) <= 1e-12, f"{gkind} leaked future!"
        assert float((w0.iloc[:160] - w1.iloc[:160]).abs().to_numpy().max()) <= 1e-12
        assert float(g0.min()) >= 0.10 - 1e-12
        assert float(g0.max()) <= 1.0 + 1e-12


def test_cross_source_etf_map_respects_knowledge_time() -> None:
    idx = pd.bdate_range("2022-01-03", periods=80, tz="UTC")
    stock_w = pd.DataFrame({"AAPL": 0.20, "MSFT": 0.20}, index=idx)
    eh0 = pd.DataFrame(
        [
            {
                "symbol": "ETF1",
                "holding_symbol": "AAPL",
                "weight": 0.6,
                "event_time": idx[0],
                "knowledge_time": idx[10],
            },
            {
                "symbol": "ETF1",
                "holding_symbol": "MSFT",
                "weight": 0.4,
                "event_time": idx[0],
                "knowledge_time": idx[50],
            },
        ]
    )
    eh1 = eh0.copy()
    eh1.loc[1, "weight"] = 0.99  # Future publication at idx[50]
    w0 = mut.op_cross_source_etf_map(stock_w, etf_holdings_df=eh0, max_weight=0.25)
    w1 = mut.op_cross_source_etf_map(stock_w, etf_holdings_df=eh1, max_weight=0.25)
    assert float((w0.iloc[:50] - w1.iloc[:50]).abs().to_numpy().max()) == 0.0
    assert float(w0.iloc[:10]["ETF1"].abs().max()) == 0.0  # Not known yet before idx[10]!
    assert float(w0.iloc[10]["ETF1"]) == pytest.approx(0.12, abs=1e-9)  # 0.6 * 0.20

    # Secondary-source sign confirmation mode
    conf = pd.DataFrame({"AAPL": 1.0, "MSFT": -1.0}, index=idx)
    wc = mut.op_cross_source_etf_map(stock_w, confirm_panel=conf, max_weight=0.25)
    assert float(wc["AAPL"].iloc[0]) == pytest.approx(0.20, abs=1e-9)
    assert float(wc["MSFT"].iloc[0]) == 0.0


def test_friction_tax_hysteresis_causal_and_reduces_turnover() -> None:
    px = _synth_prices(n_days=200, n_assets=5)
    ret0 = px.pct_change().fillna(0.0)
    ret1 = _pert(px, cut=140).pct_change().fillna(0.0)
    rng = np.random.default_rng(7)
    raw_w = pd.DataFrame(rng.uniform(0.0, 0.24, size=(200, 5)), index=px.index, columns=px.columns)

    w0 = mut.op_friction_tax_hysteresis(raw_w, ret0, fee_bps=10.0, risk_aversion=3.0, max_weight=0.25, long_only=True)
    w1 = mut.op_friction_tax_hysteresis(raw_w, ret1, fee_bps=10.0, risk_aversion=3.0, max_weight=0.25, long_only=True)
    assert float((w0.iloc[:140] - w1.iloc[:140]).abs().to_numpy().max()) <= 1e-12
    assert float(w0.abs().to_numpy().max()) <= 0.25 + 1e-12
    assert float(w0.diff().abs().to_numpy()[1:].sum()) < float(raw_w.diff().abs().to_numpy()[1:].sum())


def test_ablation_prune_enforces_negative_delta_k() -> None:
    px = _synth_prices(n_days=60, n_assets=4)
    w, dk = mut.op_ablation_prune(
        lambda p: pd.DataFrame(p["w"], index=px.index, columns=px.columns),
        {"w": 0.1, "extra": 5},
        {"extra": 0},
        parent_param_count=4,
        child_param_count=3,
    )
    assert dk == -1
    assert float(w.iloc[0, 0]) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="delta_k < 0"):
        mut.op_ablation_prune(
            lambda p: pd.DataFrame(0.0, index=px.index, columns=px.columns),
            {"w": 0.1},
            {},
            parent_param_count=3,
            child_param_count=3,
        )


def test_parameter_plateau_check_smooth_vs_fragile_vs_pure_shift() -> None:
    # Smooth concave plateau around (20, 60)
    def smooth_fn(p: dict[str, int | float]) -> float:
        return 1.0 - 0.0005 * (p["fast"] - 20) ** 2 - 0.00005 * (p["slow"] - 60) ** 2

    ok = mut.parameter_plateau_check(smooth_fn, {"fast": 20, "slow": 60}, structural_change=True)
    assert ok["passed"] is True
    assert ok["is_fragile_peak"] is False
    assert ok["plateau_stability_score"] >= 0.70

    # Sharp isolated needle spike at (20, 60)
    def spike_fn(p: dict[str, int | float]) -> float:
        return 1.8 if (p["fast"] == 20 and p["slow"] == 60) else -0.1

    bad = mut.parameter_plateau_check(spike_fn, {"fast": 20, "slow": 60}, structural_change=True)
    assert bad["passed"] is False
    assert bad["is_fragile_peak"] is True
    assert bad["reason"] == "fragile_peak"

    # Pure parameter shift without structural change must always fail
    shifted = mut.parameter_plateau_check(smooth_fn, {"fast": 20, "slow": 60}, structural_change=False)
    assert shifted["passed"] is False
    assert shifted["reason"] == "pure_parameter_shift_forbidden"


def test_two_path_selection_classifier_all_outcomes() -> None:
    parent = {"after_tax_sharpe": 0.50, "dsr": 0.80, "ann_turnover": 12.0, "max_drawdown": -0.22}
    plateau_ok = {"passed": True, "reason": "stable_plateau"}

    # Path 1: CHAMPION_UPGRADE (corr_parent > 0.85, better after-tax SR & lower turnover)
    up = {
        "after_tax_sharpe": 0.65,
        "net_sharpe": 0.80,
        "dsr": 0.88,
        "ann_turnover": 6.0,
        "max_drawdown": -0.16,
        "active_obs": 200,
        "max_abs_weight": 0.20,
    }
    d1 = mut.classify_mutation(
        parent_metrics=parent,
        mutant_metrics=up,
        plateau=plateau_ok,
        corr_parent=0.92,
        max_corr_others=0.40,
        perturbation_max_diff=0.0,
    )
    assert d1.classification == "CHAMPION_UPGRADE"

    # Path 2: ORTHOGONAL_OFFSPRING (max_corr_all <= 0.75, positive DSR, low PBO, allocator delta)
    off = {
        "after_tax_sharpe": 0.70,
        "net_sharpe": 0.90,
        "dsr": 0.91,
        "ann_turnover": 3.0,
        "max_drawdown": -0.10,
        "active_obs": 200,
        "max_abs_weight": 0.25,
    }
    d2 = mut.classify_mutation(
        parent_metrics=parent,
        mutant_metrics=off,
        plateau=plateau_ok,
        corr_parent=0.42,
        max_corr_others=0.38,
        perturbation_max_diff=0.0,
        pbo=0.20,
        alloc_delta_sr=0.18,
    )
    assert d2.classification == "ORTHOGONAL_OFFSPRING"

    # Dead zone clone (0.75 < max_corr_all <= 0.85) -> REJECTED_MUTANT
    d3 = mut.classify_mutation(
        parent_metrics=parent,
        mutant_metrics=off,
        plateau=plateau_ok,
        corr_parent=0.80,
        max_corr_others=0.30,
        perturbation_max_diff=0.0,
        pbo=0.20,
        alloc_delta_sr=0.18,
    )
    assert d3.classification == "REJECTED_MUTANT"
    assert d3.reason == "redundant_clone_deadzone"

    # Fragile peak -> REJECTED_MUTANT
    d4 = mut.classify_mutation(
        parent_metrics=parent,
        mutant_metrics=off,
        plateau={"passed": False, "reason": "fragile_peak"},
        corr_parent=0.40,
        max_corr_others=0.30,
        perturbation_max_diff=0.0,
    )
    assert d4.classification == "REJECTED_MUTANT"
    assert d4.reason == "fragile_peak"


def test_german_tax_etf_teilfreistellung_vs_direct_equity_and_diff() -> None:
    px = _synth_prices(n_days=260, n_assets=4, seed=99)
    ret = px.pct_change().fillna(0.0)
    w = pd.DataFrame(0.25, index=px.index, columns=px.columns)
    m_eq = mut.evaluate_after_cost_and_de_tax(w, ret, asset_class="equity", cost_bps=10.0, n_trials=4)
    m_etf = mut.evaluate_after_cost_and_de_tax(w, ret, asset_class="etf", cost_bps=10.0, n_trials=4)
    assert m_etf["teilfreistellung_rate"] == pytest.approx(0.30)
    assert m_eq["teilfreistellung_rate"] == pytest.approx(0.0)
    assert m_etf["tax_drag_ann"] < m_eq["tax_drag_ann"]

    code, diff, ast_ok = mut.render_mutation_code_and_diff(
        "strat-cluster-momentum", "mut-s1-etf", "OP_CROSS_SOURCE_ETF_MAP", {"k": 4}, {"k": 4, "etf_map": True}
    )
    assert ast_ok is True
    assert "OP_CROSS_SOURCE_ETF_MAP" in code
    assert "+    operator = 'OP_CROSS_SOURCE_ETF_MAP'" in diff


def test_datahub_mutation_endpoints_auth_and_schema(monkeypatch, tmp_path) -> None:
    from data_hub import main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "ADMIN_TOKEN", "test-admin-tok")
    monkeypatch.setattr(main, "VIEWER_TOKEN", "test-viewer-tok")
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "_mutation_runtime_path", lambda: tmp_path / "mutations" / "campaign.json")
    monkeypatch.setattr(main, "_upsert_rnd_catalog", lambda entries: None)

    anon = TestClient(main.app)
    viewer = TestClient(main.app, headers={"Authorization": "Bearer test-viewer-tok"})
    admin = TestClient(main.app, headers={"Authorization": "Bearer test-admin-tok"})

    assert anon.get("/v1/mutations/campaign").status_code == 401
    camp = viewer.get("/v1/mutations/campaign")
    assert camp.status_code == 200
    body = camp.json()
    assert body["app_llm_calls"] == 0
    assert body["app_llm_tokens"] == 0
    assert len(body["operators"]) == 6
    assert body["summary"]["total"] >= 10

    # POST requires admin token
    assert viewer.post(
        "/v1/mutations/run",
        json={"parent_id": "strat-trend-carry", "operator_id": "OP_DSP_FILTER_SWAP", "cost_bps": 10.0},
    ).status_code in (401, 403)

    # Stub heavy execution for fast unit check of admin POST contract
    fake_entry = {
        "mutation_id": "RT-TEST-01",
        "catalog_id": "RT-TEST-01",
        "parent_id": "strat-trend-carry",
        "operator_id": "OP_DSP_FILTER_SWAP",
        "classification": "ORTHOGONAL_OFFSPRING",
        "classification_reason": "orthogonal_positive_dsr_and_portfolio_gain",
    }
    monkeypatch.setattr(main, "_execute_deterministic_mutation", lambda p, o, c: fake_entry)
    resp = admin.post(
        "/v1/mutations/run",
        json={"parent_id": "strat-trend-carry", "operator_id": "OP_DSP_FILTER_SWAP", "cost_bps": 10.0},
    )
    assert resp.status_code == 200
    rbody = resp.json()
    assert rbody["app_llm_calls"] == 0
    assert rbody["entry"]["mutation_id"] == "RT-TEST-01"


def test_op_crossover_blend_causal_perturbation_and_cap() -> None:
    px0 = _synth_prices(n_days=220, n_assets=8, seed=17)
    px1 = _pert(px0, cut=150, factor=1.85)
    ret0 = px0.pct_change().fillna(0.0)
    ret1 = px1.pct_change().fillna(0.0)
    wa0 = mut.op_dsp_filter_swap(px0, filter_kind="supersmoother", fast_period=12.0, slow_period=40.0, max_weight=0.20)
    wa1 = mut.op_dsp_filter_swap(px1, filter_kind="supersmoother", fast_period=12.0, slow_period=40.0, max_weight=0.20)
    wb0 = mut.op_orthogonal_decomp(ret0, ret0.mean(axis=1), mode="capm_residual", window=50, skip=5, top_k=4)
    wb1 = mut.op_orthogonal_decomp(ret1, ret1.mean(axis=1), mode="capm_residual", window=50, skip=5, top_k=4)

    w0 = mut.op_crossover_blend(wa0, wb0, ret0, vol_window=45, blend_tilt=0.50, max_weight=0.20, long_only=True)
    w1 = mut.op_crossover_blend(wa1, wb1, ret1, vol_window=45, blend_tilt=0.50, max_weight=0.20, long_only=True)
    diff = float((w0.iloc[:150] - w1.iloc[:150]).abs().to_numpy().max())
    assert diff <= 1e-12, f"op_crossover_blend leaked future perturbation: {diff}"
    assert float(w0.abs().to_numpy().max()) <= 0.20 + 1e-12
    assert float(w0.min().min()) >= 0.0

    # Smooth plateau check over crossover parameters
    from qsp_core import engine, stats

    def _sr(p: dict[str, int | float]) -> float:
        w = mut.op_crossover_blend(
            wa0,
            wb0,
            ret0,
            vol_window=int(p["vol_window"]),
            blend_tilt=float(p["blend_tilt"]),
            max_weight=0.20,
            long_only=True,
        )
        bt = engine.run_backtest(w, ret0, lag=1)
        net = engine.net_returns(bt["gross_return"].to_numpy(), bt["turnover"].to_numpy(), cost_bps=5.0)
        return float(stats.sharpe(net, 252.0))

    plat = mut.parameter_plateau_check(_sr, {"vol_window": 45, "blend_tilt": 0.50}, structural_change=True)
    assert plat["neighbors_tested"] > 0


def test_multi_generation_chain_validation_and_depth_cap() -> None:
    assert mut.operator_meta("OP_CROSSOVER_BLEND")["badge"] == "Crossover A×B"
    assert len(mut.ALL_EVOLUTION_OPERATORS) == 7
    assert mut.compute_lineage_generation([0]) == 1
    assert mut.compute_lineage_generation([1]) == 2
    assert mut.compute_lineage_generation([2, 0]) == 3
    assert mut.compute_lineage_generation([3]) == 4
    with pytest.raises(ValueError, match="max_mutation_generation_exceeded"):
        mut.compute_lineage_generation([4])

    ok, reason = mut.validate_operator_chain(["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"])
    assert ok is True and reason == "ok"

    bad_dup, r_dup = mut.validate_operator_chain(["OP_REGIME_GATE", "OP_REGIME_GATE"])
    assert bad_dup is False and r_dup == "duplicate_consecutive_operator"

    ok_x, _ = mut.validate_operator_chain(["OP_CROSSOVER_BLEND", "OP_CROSSOVER_BLEND"])
    assert ok_x is True

    bad_len, r_len = mut.validate_operator_chain(
        [
            "OP_DSP_FILTER_SWAP",
            "OP_ORTHOGONAL_DECOMP",
            "OP_REGIME_GATE",
            "OP_FRICTION_TAX_HYSTERESIS",
            "OP_ABLATION_PRUNE",
        ]
    )
    assert bad_len is False and r_len == "max_mutation_generation_exceeded"

    code, diff, ast_ok = mut.render_mutation_code_and_diff(
        "M11-G2-M02-REGIME",
        "M16-G3-M11-TAX-HYST",
        "OP_FRICTION_TAX_HYSTERESIS",
        {"parent": "M11"},
        {"ra": 500.0},
        operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"],
        parent_ids=["M11-G2-M02-REGIME"],
        generation=3,
    )
    assert ast_ok is True
    assert "generation = 3" in code
    assert "OP_ORTHOGONAL_DECOMP" in code and "OP_REGIME_GATE" in code
    assert "+    generation = 3" in diff


def test_crossover_preserves_parent_a_correlation_when_parent_b_stronger() -> None:
    """Regression test for R8-B1: near-clone of weaker Parent A must still be caught even when Parent B > Parent A."""
    import importlib.util
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "run_mutation_campaign", Path(__file__).resolve().parents[2] / "scripts" / "run_mutation_campaign.py"
    )
    assert spec is not None and spec.loader is not None
    camp_mod = importlib.util.module_from_spec(spec)
    sys.modules["run_mutation_campaign"] = camp_mod
    spec.loader.exec_module(camp_mod)

    idx = pd.bdate_range("2019-01-02", periods=220, tz="UTC")
    rng = np.random.default_rng(123)
    # Parent A: weaker return stream (correlated ~0.99 with child!)
    ret_a = rng.normal(0.0004, 0.010, size=(220, 4))
    # Parent B: stronger orthogonal return stream
    ret_b = rng.normal(0.0012, 0.010, size=(220, 4))
    cols_a = ["A0", "A1", "A2", "A3"]
    cols_b = ["B0", "B1", "B2", "B3"]
    all_cols = cols_a + cols_b
    ret_pnl = pd.DataFrame(np.hstack([ret_a, ret_b]), index=idx, columns=all_cols)
    wa = pd.DataFrame(0.20, index=idx, columns=cols_a).reindex(columns=all_cols, fill_value=0.0)
    wb = pd.DataFrame(0.20, index=idx, columns=cols_b).reindex(columns=all_cols, fill_value=0.0)
    # Child is 98% Parent A + 2% Parent B -> near-clone of Parent A
    w_child = 0.98 * wa + 0.02 * wb

    entry = camp_mod._build_entry(
        mut_id="TEST-R8-B1",
        title="R8-B1 Regression",
        parent_id="PARENT_A",
        parent_ids=["PARENT_A", "PARENT_B"],
        root_parent_id="PARENT_A",
        generation=2,
        evolution_mode="crossover",
        operator_id="OP_CROSSOVER_BLEND",
        operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_CROSSOVER_BLEND"],
        cutoff_iso="2021-12-31T23:59:59Z",
        asset_class="equity",
        parent_w=wa,
        mutant_w=w_child,
        parent_ret_pnl=ret_pnl,
        mutant_ret_pnl=ret_pnl,
        parent_carry=None,
        mutant_carry=None,
        secondary_parent_w=wb,
        secondary_parent_ret_pnl=ret_pnl,
        parent_params={"parent_a": "PARENT_A", "parent_b": "PARENT_B"},
        mutant_params={"blend": 0.98},
        core_params={"vol_window": 60, "blend_tilt": 0.50},
        eval_sr_neighbor_fn=lambda _: 0.5,
        pert_diff=0.0,
        delta_params=1,
        ppy=252.0,
        all_existing_rets={},
        factors_df=pd.DataFrame(),
        alloc_ret=pd.Series(dtype=float),
        ledger=None,
        snap="test",
        record_ledger=False,
        hypothesis="Regression check for R8-B1",
    )
    assert entry["most_correlated_id"] == "PARENT_A"
    assert entry["corr_parent"] is not None and entry["corr_parent"] > 0.95
    assert entry["classification"] == "REJECTED_MUTANT"


def test_recommend_trial_budget_monotonic_and_bounded() -> None:
    short_small = mut.recommend_trial_budget(n_obs=365, n_assets=2, periods_per_year=365.0, existing_ledger_trials=10)
    med_etf = mut.recommend_trial_budget(n_obs=1008, n_assets=21, periods_per_year=252.0, existing_ledger_trials=8)
    long_us = mut.recommend_trial_budget(n_obs=1764, n_assets=500, periods_per_year=252.0, existing_ledger_trials=8)

    assert short_small["n_family_max"] <= med_etf["n_family_max"] <= long_us["n_family_max"]
    assert 2 <= short_small["n_family_max"] <= 64
    assert 2 <= long_us["n_family_max"] <= 64
    assert short_small["sr0_hurdle_at_max"] <= short_small["max_sr0_allowance"] + 1e-4
    assert med_etf["sr0_hurdle_at_max"] <= med_etf["max_sr0_allowance"] + 1e-4
    assert long_us["sr0_hurdle_at_max"] <= long_us["max_sr0_allowance"] + 1e-4
    assert mut.expected_max_sharpe(1) == 0.0
    assert mut.expected_max_sharpe(10) < mut.expected_max_sharpe(36)


def test_translate_prices_to_eur_strictly_causal_and_exact() -> None:
    idx = pd.bdate_range("2024-01-02", periods=60, tz="UTC")
    px = pd.DataFrame(
        {
            "SAP.DE": np.linspace(150.0, 180.0, 60),
            "AAPL": np.linspace(180.0, 210.0, 60),
            "AZN.L": np.linspace(100.0, 120.0, 60),
            "UNKNOWN": np.linspace(10.0, 12.0, 60),
        },
        index=idx,
    )
    fx0 = pd.DataFrame(
        {
            "USD": np.linspace(1.08, 1.12, 60),
            "GBP": np.linspace(0.84, 0.86, 60),
        },
        index=idx,
    )
    # Remove first 5 FX dates to verify NO bfill leak!
    fx_gap = fx0.iloc[5:].copy()
    ccy = {"SAP.DE": "EUR", "AAPL": "USD", "AZN.L": "GBP", "UNKNOWN": "BRL"}
    tr0 = mut.translate_prices_to_eur(px, ccy, fx_gap)
    assert tr0["AAPL"].iloc[:5].isna().all()
    assert np.allclose(tr0["SAP.DE"], px["SAP.DE"])
    assert tr0["UNKNOWN"].isna().all()

    # Future FX perturbation at t >= 40 must NOT affect t < 40
    fx1 = fx_gap.copy()
    fx1.iloc[35:] = fx1.iloc[35:] * 1.50
    tr1 = mut.translate_prices_to_eur(px, ccy, fx1)
    diff = (tr0.iloc[:40] - tr1.iloc[:40]).abs().to_numpy(dtype=float)
    assert float(np.nanmax(diff)) <= 1e-12

    # Exact identity: r_EUR,t = (1 + r_USD,t) * (FX_{t-1} / FX_t) - 1
    tr_full = mut.translate_prices_to_eur(px, ccy, fx0)
    r_eur = tr_full["AAPL"].pct_change().iloc[1:]
    r_usd = px["AAPL"].pct_change().iloc[1:]
    r_check = (1.0 + r_usd) * (fx0["USD"].shift(1).iloc[1:] / fx0["USD"].iloc[1:]) - 1.0
    assert float((r_eur - r_check).abs().max()) <= 1e-12


def test_evaluate_after_cost_and_de_tax_exposure_weighted_tf() -> None:
    idx = pd.bdate_range("2023-01-02", periods=120, tz="UTC")
    rets = pd.DataFrame(0.001, index=idx, columns=["VWCE.DE", "XEON.DE", "EWG2.DE", "SAP.DE"])
    w = pd.DataFrame({"VWCE.DE": 0.25, "XEON.DE": 0.25, "EWG2.DE": 0.25, "SAP.DE": 0.25}, index=idx)
    tf_map = {"VWCE.DE": 0.30, "XEON.DE": 0.0, "EWG2.DE": 0.0, "SAP.DE": 0.0}
    res = mut.evaluate_after_cost_and_de_tax(w, rets, asset_class="etf", symbol_teilfreistellung=tf_map)
    assert res["teilfreistellung_rate"] == pytest.approx(0.075, abs=1e-9)

    res_all_eq_etf = mut.evaluate_after_cost_and_de_tax(
        pd.DataFrame({"VWCE.DE": 0.25, "XEON.DE": 0.0, "EWG2.DE": 0.0, "SAP.DE": 0.0}, index=idx),
        rets,
        asset_class="etf",
        symbol_teilfreistellung=tf_map,
    )
    assert res_all_eq_etf["teilfreistellung_rate"] == pytest.approx(0.30, abs=1e-9)


def test_sanitize_seed_profile_strips_frozen_oos() -> None:
    from qsp_core import rnd

    dirty = {
        "seed_id": "strat-macro-etf-rotator",
        "title": "Macro ETF",
        "frozen_oos_sharpe": 2.4,
        "frozen_oos": {"cagr": 0.35},
        "oos_return": 0.12,
        "code": "def weights(view, params=None):\n    return None\n",
    }
    clean = rnd.sanitize_seed_profile(dirty, "2024-12-31T23:59:59Z")
    assert "frozen_oos_sharpe" not in clean
    assert "frozen_oos" not in clean
    assert "oos_return" not in clean
    assert clean["seed_id"] == "strat-macro-etf-rotator"


def test_classify_mutation_rejects_valley_recovery_below_root_champion() -> None:
    """Multi-gen rebound over a degraded G2 parent must be rejected when still below G0 root champion."""
    parent_m = {"net_sharpe": 0.12, "after_tax_sharpe": 0.08, "dsr": 0.03, "ann_turnover": 2.0, "max_drawdown": -0.25}
    mutant_m = {
        "net_sharpe": 0.60,
        "after_tax_sharpe": 0.54,
        "dsr": 0.21,
        "ann_turnover": 1.2,
        "max_drawdown": -0.15,
        "active_obs": 900,
        "max_abs_weight": 0.15,
    }
    root_m = {"after_tax_sharpe": 0.76, "active_obs": 900}
    plat = {"passed": True, "plateau_stability_score": 0.98, "reason": "stable_plateau"}

    # Without root_metrics, appears as CHAMPION_UPGRADE over degraded G2 parent
    dec_no_root = mut.classify_mutation(
        parent_metrics=parent_m,
        mutant_metrics=mutant_m,
        plateau=plat,
        corr_parent=0.92,
        max_corr_others=0.40,
        perturbation_max_diff=0.0,
    )
    assert dec_no_root.classification == "CHAMPION_UPGRADE"

    # With root_metrics, rejected as valley recovery below G0 root champion
    dec_with_root = mut.classify_mutation(
        parent_metrics=parent_m,
        mutant_metrics=mutant_m,
        plateau=plat,
        corr_parent=0.92,
        max_corr_others=0.40,
        perturbation_max_diff=0.0,
        root_metrics=root_m,
    )
    assert dec_with_root.classification == "REJECTED_MUTANT"
    assert dec_with_root.reason == "below_root_champion"
