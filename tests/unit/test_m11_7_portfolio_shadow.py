"""Unit & Hypothesis property tests for M11.7 (Gate G17, E34): Buy-Only, Stress, CSV, Shadow Journal."""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from qsp_core.csv_import import import_csv_file, parse_broker_csv
from qsp_core.portfolio import lookthrough_stress_test, solve_rebalance
from qsp_core.shadow import ShadowJournal

ROOT = Path(__file__).resolve().parents[2]
CSV_DIR = ROOT / "tests" / "fixtures" / "broker_csv"


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=8),
    inflow=st.floats(min_value=0.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_buy_only_property_invariants(n: int, inflow: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    syms = [f"A{i}" for i in range(n)]
    cur = rng.uniform(50.0, 2000.0, size=n)
    statuses = ["non_tradable" if i == n - 1 and n > 2 else "tradable" for i in range(n)]
    ac = ["equity"] * n
    ret_pct = rng.uniform(-20.0, 40.0, size=n)
    mu = rng.normal(0.08, 0.04, size=n)
    a = rng.normal(0.0, 0.01, size=(60, n))
    cov = np.cov(a.T) + np.eye(n) * 1e-4

    res = solve_rebalance(
        syms,
        cur,
        statuses,
        ac,
        ret_pct,
        "erc",
        mu,
        cov,
        cash_inflow_eur=inflow,
        fixed_fee_eur=1.0,
        min_rebalance_delta_eur=50.0,
        buy_only=True,
    )
    assert res["buy_only"] is True
    for row in res["positions"]:
        # Zero sales & zero realized tax
        assert row["delta_eur"] >= -1e-9
        assert row["realized_gain_eur"] == pytest.approx(0.0, abs=1e-9)
        if row["status"] == "non_tradable":
            assert row["delta_eur"] == pytest.approx(0.0, abs=1e-9)
        elif abs(row["delta_eur"]) > 1e-6:
            assert row["delta_eur"] >= 50.0 - 1e-6
    assert res["budget_out_eur"] == pytest.approx(res["budget_in_eur"], abs=1e-4)
    assert res["total_fees_eur"] == pytest.approx(res["trade_count"] * 1.0, abs=1e-9)


def test_lookthrough_stress_test_causal_fx() -> None:
    holdings = pd.DataFrame(
        [
            {
                "symbol": "VWCE.DE",
                "asset_class": "etf",
                "sector": "Multi-Sector",
                "currency": "USD",
                "value_eur": 6000.0,
            },
            {
                "symbol": "SAP.DE",
                "asset_class": "equity",
                "sector": "Information Technology",
                "currency": "EUR",
                "value_eur": 3000.0,
            },
            {
                "symbol": "SIMBTC",
                "asset_class": "crypto",
                "sector": "Digital Assets",
                "currency": "USD",
                "value_eur": 1000.0,
            },
        ]
    )
    eh = pd.DataFrame(
        [
            {
                "symbol": "VWCE.DE",
                "holding_symbol": "AAPL",
                "weight": 0.5,
                "sector": "Information Technology",
                "currency": "USD",
                "event_time": pd.Timestamp("2026-01-01", tz="UTC"),
                "knowledge_time": pd.Timestamp("2026-01-02", tz="UTC"),
            },
            {
                "symbol": "VWCE.DE",
                "holding_symbol": "NESN.SW",
                "weight": 0.5,
                "sector": "Consumer Staples",
                "currency": "CHF",
                "event_time": pd.Timestamp("2026-01-01", tz="UTC"),
                "knowledge_time": pd.Timestamp("2026-01-02", tz="UTC"),
            },
        ]
    )
    fx = pd.DataFrame(
        [
            {
                "quote": "USD",
                "rate": 1.10,
                "event_time": pd.Timestamp("2026-01-01", tz="UTC"),
                "knowledge_time": pd.Timestamp("2026-01-02", tz="UTC"),
            }
        ]
    )
    out = lookthrough_stress_test(holdings, eh, fx, as_of="2026-06-01T00:00:00Z")
    assert out["disclaimer"] == "Model calculation, not investment advice."
    assert out["eur_usd_spot"] == pytest.approx(1.10, abs=1e-6)
    ids = {s["id"] for s in out["scenarios"]}
    assert ids == {"covid_2020", "rate_shock_2022", "us_tech_minus_25", "eur_usd_plus_10", "btc_minus_40"}
    # EUR/USD +10% hits USD slice = 3000 (50% VWCE) + 1000 (SIMBTC) = 4000 EUR => 4000 * (1/1.1 - 1)
    fx_sc = next(s for s in out["scenarios"] if s["id"] == "eur_usd_plus_10")
    assert fx_sc["pnl_eur"] == pytest.approx(4000.0 * (1.0 / 1.10 - 1.0), abs=0.02)


@pytest.mark.parametrize(
    "fname,expected_broker",
    [
        ("trade_republic.csv", "trade_republic"),
        ("scalable.csv", "scalable"),
        ("ing.csv", "ing"),
    ],
)
def test_offline_broker_csv_importers(tmp_path: Path, fname: str, expected_broker: str) -> None:
    src = CSV_DIR / fname
    out = tmp_path / "imported.toml"
    parsed = parse_broker_csv(src.read_text(encoding="utf-8-sig"), broker="auto", portfolio_id="demo_csv_test")
    assert parsed["broker"] == expected_broker
    res = import_csv_file(src, out, broker="auto", portfolio_id="demo_csv_test")
    assert res["positions"] >= 3
    loaded = tomllib.loads(out.read_text(encoding="utf-8"))
    assert loaded["portfolio"]["id"] == "demo_csv_test"
    assert len(loaded["positions"]) == res["positions"]
    if expected_broker == "ing":
        assert any("missing ISIN" in w for w in res["warnings"])


def test_shadow_journal_hash_chain_and_cusum(tmp_path: Path) -> None:
    j = ShadowJournal(tmp_path / "shadow")
    j.record(
        as_of="2026-11-01T00:00:00Z",
        data_mode="online",
        snapshot_hash="snap1",
        merkle_root="merkle1",
        weights={"A": 0.5, "B": 0.5},
        cusum_drift_ref=0.05,
        cusum_threshold=0.25,
    )
    j.record(
        as_of="2026-11-02T00:00:00Z",
        data_mode="online",
        snapshot_hash="snap2",
        merkle_root="merkle2",
        weights={"A": 0.7, "B": 0.3},  # L1 drift = 0.40 -> cusum = 0.35 >= 0.25 alarm!
        cusum_drift_ref=0.05,
        cusum_threshold=0.25,
    )
    st = j.verify_and_status()
    assert st["chain_intact"] is True
    assert st["entries"] == 2
    assert st["broker_connected"] is False
    assert st["latest"]["l1_drift"] == pytest.approx(0.4, abs=1e-9)
    assert st["latest"]["cusum_alarm"] is True

    # Tampering must break chain integrity check.
    txt = j.path.read_text(encoding="utf-8").replace("0.7", "0.8", 1)
    j.path.write_text(txt, encoding="utf-8")
    assert j.verify_and_status()["chain_intact"] is False


def test_ops_shadow_endpoints_auth_and_idempotency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from data_hub import main as dh_main
    from fastapi.testclient import TestClient

    monkeypatch.setattr(dh_main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dh_main, "ADMIN_TOKEN", "adm-shadow-test")
    monkeypatch.setattr(dh_main, "VIEWER_TOKEN", "vw-shadow-test")
    monkeypatch.setattr(dh_main, "VERIFY_LEASES", False)
    dh_main._DAILY_CHECK_CACHE.clear()

    # Keep store.runs() / state() isolated to a clean local tmp store
    from data_hub.store import Store

    monkeypatch.setattr(dh_main, "store", Store(tmp_path))
    client = TestClient(dh_main.app)

    # Viewer GET returns 200 with both incubating sleeves
    r_get = client.get("/v1/ops/shadow", headers={"Authorization": "Bearer vw-shadow-test"})
    assert r_get.status_code == 200
    body = r_get.json()
    assert body["broker_connected"] is False
    assert body["live_orders_enabled"] is False
    assert [s["module_id"] for s in body["sleeves"]] == ["strat-macro-etf-rotator", "strat-residual-momentum"]
    assert body["master_journal"]["observed_days"] == 0

    # Viewer POST must be rejected (401/403)
    r_deny = client.post("/v1/ops/shadow/record", headers={"Authorization": "Bearer vw-shadow-test"}, json={})
    assert r_deny.status_code in (401, 403)

    # Admin POST appends Day 1 across master + both sleeve journals
    r_rec = client.post(
        "/v1/ops/shadow/record",
        headers={"Authorization": "Bearer adm-shadow-test"},
        json={"as_of": "2026-12-22T00:00:00Z"},
    )
    assert r_rec.status_code == 200
    st1 = r_rec.json()
    assert st1["master_journal"]["entries"] == 1
    assert st1["master_journal"]["observed_days"] == 1
    assert st1["master_journal"]["chain_intact"] is True
    assert all(s["observed_days"] == 1 and s["chain_intact"] for s in st1["sleeves"])

    # Duplicate same-day call without force is idempotent (no double-count)
    r_dup = client.post(
        "/v1/ops/shadow/record",
        headers={"Authorization": "Bearer adm-shadow-test"},
        json={"as_of": "2026-12-22T12:00:00Z"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["master_journal"]["entries"] == 1

    # daily-check exposes shadow fields cleanly
    r_dc = client.get("/v1/ops/daily-check", headers={"Authorization": "Bearer vw-shadow-test"})
    assert r_dc.status_code == 200
    dc = r_dc.json()
    assert dc["shadow_days"] == 1
    assert dc["shadow_intact"] is True
    assert dc["shadow_cusum_alarm"] is False
