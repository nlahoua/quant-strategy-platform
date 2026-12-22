"""Unit tests for M11.8 (Gate G18, E35): risk_gate boundaries & static HTML Committee Dossier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from qsp_core import report
from qsp_core.risk_gate import RiskLimits, evaluate_risk_gate, historical_cvar, max_drawdown_mag


def test_risk_gate_all_five_limits() -> None:
    # 1. CVaR & Max-Drawdown veto
    bad_rets = np.array([-0.09] * 5 + [0.002] * 35)
    assert historical_cvar(bad_rets, 0.99) > 0.045
    assert max_drawdown_mag(bad_rets) > 0.20
    vetoed = evaluate_risk_gate(
        [{"symbol": "AAPL", "current_eur": 1000.0, "delta_eur": 400.0}],
        portfolio_returns=bad_rets,
        limits=RiskLimits(),
    )
    assert vetoed["decision"] == "vetoed"
    assert vetoed["throttle_factor"] == 0.0

    # 2. ADV throttle (no hard veto)
    calm = np.array([0.001, -0.001] * 40)
    throttled = evaluate_risk_gate(
        [{"symbol": "SMALL", "current_eur": 500.0, "delta_eur": 800.0}],
        portfolio_returns=calm,
        adv_eur_map={"SMALL": 5000.0},  # 5% ADV = 250 EUR
        limits=RiskLimits(max_adv_pct=0.05),
    )
    assert throttled["decision"] == "throttled"
    assert throttled["approved_orders"][0]["delta_eur"] == 250.0

    # 3. Tail correlation throttle
    rng = np.random.default_rng(1)
    common = rng.normal(0.0, 0.01, size=100)
    df = pd.DataFrame({"A": common, "B": common * 0.98 + rng.normal(0.0, 0.001, size=100)})
    tc = evaluate_risk_gate(
        [{"symbol": "A", "current_eur": 500.0, "delta_eur": 200.0}],
        portfolio_returns=calm,
        asset_returns=df,
        limits=RiskLimits(max_tail_corr=0.85),
    )
    assert tc["decision"] == "throttled"
    assert tc["throttle_factor"] <= 0.5


def test_dossier_html_zero_script_and_escaped() -> None:
    html_out = report.dossier_html(
        {
            "generated_at": "2026-12-21T00:00:00Z",
            "mode": "online",
            "snapshot_hash": "abcdef1234567890",
            "as_of": "2026-12-21T00:00:00Z",
            "portfolio": {"portfolio_id": "demo_main"},
            "strategies": [
                {
                    "module_id": "strat-test",
                    "label": "Test <script>alert(1)</script>",
                    "cagr": 0.12,
                    "ann_vol": 0.10,
                    "sharpe": 1.2,
                    "max_drawdown": -0.08,
                    "dsr": 0.96,
                    "n_trials": 12,
                    "verdict": "green",
                }
            ],
            "gatekeeper": {
                "decision": "approved",
                "checks": [{"rule": "cvar_99", "value": 0.02, "limit": 0.045, "ok": True}],
            },
            "trial_ledger": {"intact": True, "n_trials": 42, "head_hash": "deadbeef1234"},
            "benchmarks": {"Stack RAM": "4.4 GiB"},
        }
    )
    assert "<script" not in html_out.lower()
    assert "<svg" in html_out
    assert "Model calculation, not investment advice." in html_out
    assert "demo_main" in html_out
    assert "&lt;script&gt;" in html_out
