"""Milestone M8 unit, analytical parity, Hypothesis property, causality & Privacy Invariant 13 tests."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from portfolio_optimizer import logic as opt_logic
from qsp_core import math_spec, portfolio, sim
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.quality import validate
from universe_selector import logic as sel_logic

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------------
# Analytical parity tests
# ---------------------------------------------------------------------------------------------------


def test_two_asset_min_variance_analytical_parity() -> None:
    s1, s2, rho = 0.15, 0.25, 0.30
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    expected_w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    alloc = portfolio.min_variance(cov, lower=0.0, upper=1.0)
    assert alloc.ok
    assert np.isclose(alloc.weights[0], expected_w1, atol=1e-9)
    assert np.isclose(alloc.weights[1], 1.0 - expected_w1, atol=1e-9)


def test_diagonal_erc_matches_inverse_vol() -> None:
    vols = np.array([0.10, 0.20, 0.30, 0.40])
    cov = np.diag(vols**2)
    erc = portfolio.equal_risk_contribution_bounded(cov)
    iv = portfolio.inverse_vol(cov)
    assert erc.ok and iv.ok
    assert np.allclose(erc.weights, iv.weights, atol=1e-7)


def test_black_litterman_no_views_recovers_market_weights() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 4))
    cov = (a @ a.T) / 100.0 + np.eye(4) * 0.01
    w_mkt = np.array([0.45, 0.25, 0.20, 0.10])
    alloc, pi, _ = portfolio.black_litterman(cov, w_mkt, risk_aversion=2.5, lower=0.0, upper=1.0)
    assert alloc.ok
    assert np.allclose(pi, 2.5 * cov @ w_mkt, atol=1e-12)
    assert np.allclose(alloc.weights, w_mkt, atol=1e-7)


def test_ledoit_wolf_parity_vs_sklearn() -> None:
    sklearn_cov = pytest.importorskip("sklearn.covariance")
    rng = np.random.default_rng(42)
    x = rng.normal(0.0005, 0.015, size=(120, 6))
    lw_qsp, sh_qsp = portfolio.ledoit_wolf(x)
    lw_sk, sh_sk = sklearn_cov.ledoit_wolf(x)
    assert np.isclose(sh_qsp, sh_sk, atol=1e-10)
    assert np.allclose(lw_qsp, lw_sk, atol=1e-10)


# ---------------------------------------------------------------------------------------------------
# Hypothesis property tests for all 5 optimizers + discrete EUR trade filter (Gate G9)
# ---------------------------------------------------------------------------------------------------


@st.composite
def _rebalance_case(draw):
    n = draw(st.integers(min_value=4, max_value=8))
    method = draw(st.sampled_from(list(portfolio.OPTIMIZER_METHODS)))
    seed = draw(st.integers(min_value=1, max_value=10_000))
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n)) * 0.08
    cov = a @ a.T + np.eye(n) * 0.015
    mu = rng.normal(0.07, 0.04, size=n)
    cur = np.array([draw(st.floats(min_value=0.0, max_value=2500.0)) for _ in range(n)], dtype=float)
    # Guarantee at least one non-zero tradable asset, one core_hold, and one non_tradable lock.
    statuses = ["tradable"] * n
    statuses[0] = "core_hold"
    statuses[-1] = "non_tradable"
    cur[0] = max(cur[0], 500.0)
    cur[1] = max(cur[1], 1000.0)
    cur[-1] = 0.0 if draw(st.booleans()) else 250.0
    inflow = float(draw(st.floats(min_value=0.0, max_value=1000.0)))
    return method, n, cur, statuses, mu, cov, inflow


@settings(max_examples=40, deadline=None)
@given(case=_rebalance_case())
def test_hypothesis_rebalance_constraints_all_methods(case) -> None:
    method, n, cur, statuses, mu, cov, inflow = case
    syms = [f"S{i}" for i in range(n)]
    classes = ["etf" if i == 0 else "equity" for i in range(n)]
    ret_pct = np.full(n, 15.0)
    fee = 1.0
    min_delta = 50.0
    res = portfolio.solve_rebalance(
        syms,
        cur,
        statuses,
        classes,
        ret_pct,
        method,
        mu,
        cov,
        rf=0.02,
        cash_inflow_eur=inflow,
        fixed_fee_eur=fee,
        min_rebalance_delta_eur=min_delta,
        max_weight=0.45,
    )
    assert abs(res["budget_out_eur"] - res["budget_in_eur"]) <= 1e-4
    active = 0
    for i, row in enumerate(res["positions"]):
        delta = row["target_eur"] - row["current_eur"]
        if statuses[i] == "non_tradable":
            assert abs(delta) <= 1e-6
        elif statuses[i] == "core_hold":
            assert delta >= -1e-6
        if abs(delta) > 1e-6:
            assert abs(delta) >= min_delta - 0.02
            active += 1
    assert active == res["trade_count"]
    assert abs(res["total_fees_eur"] - active * fee) <= 1e-6


def test_dust_positions_never_churned() -> None:
    syms = ["VWCE.DE", "EQ1", "EQ2", "DUST1", "DUST2"]
    cur = np.array([2500.0, 2000.0, 2000.0, 14.0, 16.0])
    statuses = ["core_hold", "tradable", "tradable", "tradable", "tradable"]
    classes = ["etf", "equity", "equity", "equity", "equity"]
    cov = np.eye(5) * 0.04
    mu = np.array([0.08, 0.07, 0.07, 0.07, 0.07])
    res = portfolio.solve_rebalance(
        syms,
        cur,
        statuses,
        classes,
        np.zeros(5),
        "erc",
        mu,
        cov,
        min_rebalance_delta_eur=50.0,
        fixed_fee_eur=1.0,
        max_weight=0.60,
    )
    by_sym = {p["symbol"]: p for p in res["positions"]}
    for p in by_sym.values():
        assert p["delta_eur"] == 0.0 or abs(p["delta_eur"]) >= 50.0 - 0.02


def test_realized_gain_formula_exact() -> None:
    syms = ["A", "B"]
    cur = np.array([1200.0, 800.0])
    res = portfolio.solve_rebalance(
        syms,
        cur,
        ["tradable", "tradable"],
        ["equity", "equity"],
        np.array([20.0, 0.0]),  # A has +20% unrealized gain -> gain fraction = 0.2/1.2 = 1/6
        "equal_weight",
        np.array([0.05, 0.05]),
        np.eye(2) * 0.04,
        fixed_fee_eur=1.0,
        min_rebalance_delta_eur=50.0,
        max_weight=0.80,
    )
    a = next(p for p in res["positions"] if p["symbol"] == "A")
    sell_amt = max(-a["delta_eur"], 0.0)
    assert sell_amt > 100.0
    assert abs(a["realized_gain_eur"] - round(sell_amt * 0.2 / 1.2, 2)) <= 0.05


# ---------------------------------------------------------------------------------------------------
# Simulator ground truth: schemas, planted 87% overlap & travel cluster
# ---------------------------------------------------------------------------------------------------


def test_m8_simulator_schemas_overlap_and_cluster() -> None:
    g = sim.generate_global_portfolio(2026)
    for cap, df in g.items():
        valid, q = validate(cap, frame_to_table(df, CAPABILITY_SCHEMAS[cap]))
        assert valid.num_rows == len(df) and q.num_rows == 0, cap

    eh = g["etf.holdings"]
    ov = portfolio.etf_overlap(eh[eh["symbol"] == "VWCE.DE"], eh[eh["symbol"] == "IWDA.AS"])
    assert abs(ov["weight_overlap"] - sim.M8_PLANTED_OVERLAP) <= 0.01

    demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    h_df = pd.DataFrame(demo["positions"])
    as_of = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
    analysis = sel_logic.analyze_portfolio(
        h_df,
        g["equities.global.ohlcv"],
        None,
        g["fx.eur.reference"],
        eh,
        g["instruments.reference"],
        as_of,
    )
    assert any(
        {"LHA.DE", "AF.PA", "BKNG", "ABNB"}.issubset(set(c["symbols"])) for c in analysis["correlation_clusters"]
    )


def test_screener_future_perturbation_causality() -> None:
    g = sim.generate_global_portfolio(2026)
    cutoff = pd.Timestamp("2025-06-30 23:59:59", tz="UTC")
    demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    h_df = pd.DataFrame(demo["positions"])
    base = sel_logic.screen_universe(
        g["equities.global.ohlcv"], None, g["fx.eur.reference"], g["instruments.reference"], h_df, cutoff
    )
    pert = g["equities.global.ohlcv"].copy()
    mask = pert["event_time"] > cutoff
    pert.loc[mask, ["open", "high", "low", "close", "adj_close"]] *= 5.0
    after = sel_logic.screen_universe(pert, None, g["fx.eur.reference"], g["instruments.reference"], h_df, cutoff)
    assert base == after


def test_walk_forward_future_perturbation_causality() -> None:
    g = sim.generate_global_portfolio(2026)
    end_ts = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
    cutoff_day = pd.Timestamp("2024-06-28", tz="UTC")
    demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    h_df = pd.DataFrame(demo["positions"])

    rets_base = opt_logic.build_eur_returns(g["equities.global.ohlcv"], None, g["fx.eur.reference"], end_ts)
    eq_pert = g["equities.global.ohlcv"].copy()
    mask = eq_pert["event_time"] > pd.Timestamp("2024-06-28 23:59:59", tz="UTC")
    eq_pert.loc[mask, ["open", "high", "low", "close", "adj_close"]] *= 4.0
    rets_pert = opt_logic.build_eur_returns(eq_pert, None, g["fx.eur.reference"], end_ts)

    params = {"default_method": "erc", "lookback_days": 126, "grid_lookbacks": [126]}
    r1 = opt_logic.run_walk_forward(
        h_df, rets_base, g["macro.eu.rates"], g["etf.holdings"], g["instruments.reference"], params
    )
    r2 = opt_logic.run_walk_forward(
        h_df, rets_pert, g["macro.eu.rates"], g["etf.holdings"], g["instruments.reference"], params
    )

    s1 = r1["signals"][r1["signals"]["ts"] <= cutoff_day].reset_index(drop=True)
    s2 = r2["signals"][r2["signals"]["ts"] <= cutoff_day].reset_index(drop=True)
    assert not s1.empty
    pd.testing.assert_frame_equal(s1, s2, check_exact=True)
    b1 = r1["book"][r1["book"]["ts"] <= cutoff_day].reset_index(drop=True)
    b2 = r2["book"][r2["book"]["ts"] <= cutoff_day].reset_index(drop=True)
    pd.testing.assert_frame_equal(b1, b2, check_exact=True)


def test_math_spec_portfolio_optimizer_registered() -> None:
    assert "portfolio-optimizer" in math_spec.MATH_SPEC_IDS
    spec = math_spec.build_math_spec("portfolio-optimizer")
    assert spec["calendar"] == 252
    assert len(spec["sections"]) == 5
    assert len(spec["kpis"]) >= 9


def test_portfolio_optimizer_propose_all_methods() -> None:
    g = sim.generate_global_portfolio(2026)
    cutoff = pd.Timestamp("2026-11-30 23:59:59", tz="UTC")
    demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    h_df = pd.DataFrame(demo["positions"])
    rets = opt_logic.build_eur_returns(g["equities.global.ohlcv"], None, g["fx.eur.reference"], cutoff)
    out = opt_logic.propose(
        h_df, rets, g["macro.eu.rates"], g["etf.holdings"], g["instruments.reference"], cutoff, cash_inflow_eur=250.0
    )
    assert out["hindsight_universe"] is True
    methods = [p["method"] for p in out["proposals"]]
    for m in ("hold_current", "equal_weight", "markowitz", "min_variance", "max_sharpe", "erc", "black_litterman"):
        assert m in methods


def test_privacy_invariant_13_no_private_holdings_in_tracked_files() -> None:
    priv_path = ROOT / "config" / "portfolios" / "user_real_portfolio.toml"
    if not priv_path.is_file():
        pytest.skip("no local private portfolio file")
    priv = tomllib.loads(priv_path.read_text(encoding="utf-8"))
    # Only check distinctive names that are NOT also generic public benchmark names in demo_portfolio.toml.
    demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    demo_names = {str(p.get("name", "")).lower() for p in demo["positions"]}
    distinctive = [
        str(p["name"]).strip()
        for p in priv.get("positions", [])
        if len(str(p.get("name", "")).strip()) >= 14 and str(p["name"]).strip().lower() not in demo_names
    ]
    scan_dirs = [
        ROOT / "modules" / "sources" / "reference-data",
        ROOT / "modules" / "universe" / "selector",
        ROOT / "modules" / "meta" / "portfolio-optimizer",
        ROOT / "tools" / "qsp_cli" / "src",
        ROOT / "config" / "portfolios" / "demo_portfolio.toml",
    ]
    for target in scan_dirs:
        files = (
            [target]
            if target.is_file()
            else [f for f in target.rglob("*") if f.is_file() and f.suffix in (".py", ".toml", ".json", ".md")]
        )
        for f in files:
            txt = f.read_text(encoding="utf-8", errors="ignore")
            for name in distinctive:
                assert name not in txt, f"Privacy Invariant 13 violation in {f}: leaked private name"


def test_private_portfolio_read_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ADR 0018 & Privacy Invariant 13: viewer/module tokens cannot see or select is_private portfolios."""
    from data_hub import main as dh_main
    from data_hub.store import Store
    from fastapi.testclient import TestClient

    monkeypatch.setattr(dh_main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dh_main, "store", Store(tmp_path))
    monkeypatch.setattr(dh_main, "ADMIN_TOKEN", "test-admin-tok")
    monkeypatch.setattr(dh_main, "VIEWER_TOKEN", "test-viewer-tok")
    monkeypatch.setattr(dh_main, "VERIFY_LEASES", False)

    async def _fake_resolve(token: str) -> dict[str, object] | None:
        if token == "test-module-tok":
            return {"module_id": "universe-selector", "read_ceiling": None}
        return None

    monkeypatch.setattr(dh_main, "_resolve_lease", _fake_resolve)
    dh_main._reader_cache.clear()

    client = TestClient(dh_main.app)
    admin_hdr = {"Authorization": "Bearer test-admin-tok"}
    viewer_hdr = {"Authorization": "Bearer test-viewer-tok"}
    mod_hdr = {"Authorization": "Bearer test-module-tok"}

    demo_payload = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
    r_demo = client.post("/v1/portfolio/import", json=demo_payload, headers=admin_hdr)
    assert r_demo.status_code == 200
    assert r_demo.json()["portfolio_id"] == "demo_main"
    assert r_demo.json()["is_private"] is False

    priv_payload = {
        "portfolio": {
            "id": "user_synthetic_test",
            "base_currency": "EUR",
            "valuation_date": "2026-11-30",
            "is_private": True,
        },
        "positions": [
            {
                "symbol": "SYNTH.DE",
                "name": "Synthetic Private Holding",
                "asset_class": "equity",
                "status": "tradable",
                "value_eur": 1234.56,
                "currency": "EUR",
            }
        ],
    }
    r_priv = client.post("/v1/portfolio/import", json=priv_payload, headers=admin_hdr)
    assert r_priv.status_code == 200
    assert r_priv.json()["is_private"] is True
    as_of = r_priv.json()["knowledge_time"]

    # Viewer default stays on demo_main and hides private portfolio IDs.
    r_vm = client.get("/v1/portfolio/meta", params={"as_of": as_of}, headers=viewer_hdr)
    assert r_vm.status_code == 200
    vm = r_vm.json()
    assert vm["portfolio_id"] == "demo_main"
    assert vm["is_private"] is False
    assert "user_synthetic_test" not in vm["available_portfolios"]

    # Explicit private requests by viewer or module lease token are refused with 403.
    for hdr in (viewer_hdr, mod_hdr):
        assert (
            client.get(
                "/v1/portfolio/meta",
                params={"as_of": as_of, "portfolio_id": "user_synthetic_test"},
                headers=hdr,
            ).status_code
            == 403
        )
        assert (
            client.get(
                "/v1/datasets/portfolio.holdings",
                params={"as_of": as_of, "portfolio_id": "user_synthetic_test", "format": "json"},
                headers=hdr,
            ).status_code
            == 403
        )

    # Viewer/module default dataset reads return ONLY demo_main rows.
    for hdr in (viewer_hdr, mod_hdr):
        r_vh = client.get(
            "/v1/datasets/portfolio.holdings",
            params={"as_of": as_of, "format": "json"},
            headers=hdr,
        )
        assert r_vh.status_code == 200
        rows = r_vh.json()["data"]
        assert rows
        assert {row["portfolio_id"] for row in rows} == {"demo_main"}

    # Admin sees both portfolios and can read the private portfolio explicitly.
    r_am = client.get(
        "/v1/portfolio/meta",
        params={"as_of": as_of, "portfolio_id": "user_synthetic_test"},
        headers=admin_hdr,
    )
    assert r_am.status_code == 200
    assert "user_synthetic_test" in r_am.json()["available_portfolios"]
    assert "demo_main" in r_am.json()["available_portfolios"]

    r_ah = client.get(
        "/v1/datasets/portfolio.holdings",
        params={"as_of": as_of, "portfolio_id": "user_synthetic_test", "format": "json"},
        headers=admin_hdr,
    )
    assert r_ah.status_code == 200
    ah_rows = r_ah.json()["data"]
    assert len(ah_rows) == 1
    assert ah_rows[0]["portfolio_id"] == "user_synthetic_test"
    assert ah_rows[0]["symbol"] == "SYNTH.DE"
