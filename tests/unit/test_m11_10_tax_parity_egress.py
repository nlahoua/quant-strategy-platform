"""Unit tests for M11.10 (Gate G20, E37): tax_de, replay parity checker & Stage-2 egress overlay."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from qsp_cli.conformance import hardening_issues
from qsp_core.parity import check_replay_parity
from qsp_core.tax_de import (
    ABGELTUNGSTEUER_SOLI,
    analyze_portfolio_tax_de,
    compute_vorabpauschale,
)

ROOT = Path(__file__).resolve().parents[2]


def test_tax_de_vorabpauschale_and_teilfreistellung() -> None:
    # 10,000 EUR equity ETF, Basiszins 2.29%, gain +1,000 EUR, 0 distribution
    vp = compute_vorabpauschale(10_000.0, 11_000.0, distributions_eur=0.0, basiszins=0.0229, fund_category="equity_etf")
    expected_base = 10_000.0 * 0.0229 * 0.70  # 160.30
    assert vp["basisertrag_eur"] == pytest.approx(expected_base, abs=1e-4)
    assert vp["taxable_vorabpauschale_eur"] == pytest.approx(expected_base * 0.70, abs=1e-4)
    assert vp["tax_due_eur"] == pytest.approx(expected_base * 0.70 * ABGELTUNGSTEUER_SOLI, abs=1e-4)

    # Full synthetic demo portfolio tax analysis
    holdings = [
        {
            "symbol": "VWCE.DE",
            "asset_class": "etf",
            "name": "All-World Equity ETF",
            "value_eur": 5000.0,
            "unrealized_return_pct": 25.0,
            "ter": 0.0022,
        },
        {
            "symbol": "AAPL",
            "asset_class": "equity",
            "name": "Apple Inc.",
            "value_eur": 2000.0,
            "unrealized_return_pct": 50.0,
            "ter": 0.0,
        },
    ]
    res = analyze_portfolio_tax_de(holdings, pauschbetrag_eur=1000.0, pauschbetrag_used_eur=0.0)
    assert res["disclaimer"] == "Model calculation, not tax or investment advice."
    assert res["pauschbetrag_remaining_eur"] == pytest.approx(1000.0)
    assert res["annual_ter_drag_eur"] == pytest.approx(11.0, abs=0.01)
    assert res["annual_dist_net_eur"] > 0.0
    # VWCE gain = 1000 * 0.70 = 700; AAPL gain = 666.67 * 1.0 = 666.67 -> total taxable = 1366.67
    assert res["taxable_gain_after_tf_eur"] == pytest.approx(1366.67, abs=0.05)


def test_replay_parity_checker() -> None:
    shadow = {"as_of": "2026-12-01T00:00:00Z", "snapshot_hash": "abc", "weights": {"A": 0.6, "B": 0.4}}
    exact = check_replay_parity(shadow, {"A": 0.6, "B": 0.4}, tol=1e-12)
    assert exact["passed"] is True
    assert exact["status"] == "exact_parity"

    rev = check_replay_parity(
        shadow,
        {"A": 0.62, "B": 0.38},
        tol=1e-12,
        vendor_revisions=[{"symbol": "A", "field": "adj_close", "delta": 0.02}],
    )
    assert rev["passed"] is False
    assert rev["status"] == "vendor_revision_detected"
    assert rev["max_abs_diff"] == pytest.approx(0.02, abs=1e-12)


def test_egress_stage2_overlay_hardened() -> None:
    path = ROOT / "deploy" / "overlays" / "docker-compose.egress-enforced.yml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    svc = spec["services"]["egress-proxy"]
    assert hardening_issues("egress-proxy", svc) == []
    assert svc["networks"] == ["qsp_egress"]
    assert svc["labels"]["io.qsp.role"] == "overlay"
