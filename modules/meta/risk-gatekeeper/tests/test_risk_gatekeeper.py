"""Unit tests for the risk-gatekeeper module (M11.8)."""

from __future__ import annotations

import numpy as np
from qsp_core.risk_gate import RiskLimits, evaluate_risk_gate


def test_risk_gate_approves_clean_order() -> None:
    rng = np.random.default_rng(7)
    rets = rng.normal(0.0005, 0.008, size=120)
    res = evaluate_risk_gate(
        [{"symbol": "VWCE.DE", "current_eur": 1000.0, "delta_eur": 200.0, "asset_class": "etf"}],
        portfolio_returns=rets,
        adv_eur_map={"VWCE.DE": 10_000_000.0},
        sector_weights={"Information Technology": 0.22},
        max_etf_overlap=0.30,
        limits=RiskLimits(),
        as_of="2026-11-30T00:00:00Z",
    )
    assert res["decision"] == "approved"
    assert res["approved_orders"][0]["delta_eur"] == 200.0


def test_risk_gate_vetoes_and_throttles_breaches() -> None:
    crash = np.array([-0.08] * 10 + [0.001] * 30)
    res = evaluate_risk_gate(
        [{"symbol": "AAPL", "current_eur": 1000.0, "delta_eur": 500.0, "asset_class": "equity"}],
        portfolio_returns=crash,
        adv_eur_map={"AAPL": 4000.0},
        sector_weights={"Information Technology": 0.45},
        max_etf_overlap=0.72,
        limits=RiskLimits(),
        as_of="2026-11-30T00:00:00Z",
    )
    assert res["decision"] == "vetoed"
    assert res["approved_orders"][0]["delta_eur"] == 0.0
    assert len(res["veto_reasons"]) >= 3
