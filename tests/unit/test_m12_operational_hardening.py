"""Unit tests for overnight operational hardening (Cycle 1: atomic crash-resilient ledgers & JSON store)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from data_hub.store import Store, _read_json
from qsp_core.shadow import ShadowJournal
from qsp_core.trials import LedgerCorrupted, TrialLedger


def test_trial_ledger_atomic_write_and_nul_tail_recovery(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger")
    ledger.record(
        "strat-test",
        [{"params": {"win": 10}, "sharpe": 0.42, "n_obs": 252}],
        {"run_id": "r1", "snapshot_hash": "snap1", "data_mode": "simulated"},
    )
    assert ledger.verify("strat-test") == 1
    assert not list((tmp_path / "ledger").glob("*.tmp"))

    # Simulate Docker/WSL2 crash leaving trailing NUL bytes after valid JSONL line.
    p = ledger.path("strat-test")
    p.write_bytes(p.read_bytes() + b"\x00" * 128 + b"\n")
    ledger._cache.clear()
    assert ledger.verify("strat-test") == 1

    # Appending new record cleanly replaces file atomically without trailing NULs.
    ledger.record(
        "strat-test",
        [{"params": {"win": 20}, "sharpe": 0.55, "n_obs": 252}],
        {"run_id": "r2", "snapshot_hash": "snap1", "data_mode": "simulated"},
    )
    assert b"\x00" not in p.read_bytes()
    assert ledger.verify("strat-test") == 2


def test_trial_ledger_still_detects_mid_chain_tampering(tmp_path: Path) -> None:
    ledger = TrialLedger(tmp_path / "ledger")
    ledger.record(
        "strat-tamper",
        [{"params": {"k": 1}, "sharpe": 0.1, "n_obs": 100}],
        {"run_id": "r1", "snapshot_hash": "s1", "data_mode": "simulated"},
    )
    p = ledger.path("strat-tamper")
    row = json.loads(p.read_text(encoding="utf-8").strip())
    row["sharpe"] = 9.9
    p.write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")
    ledger._cache.clear()
    with pytest.raises(LedgerCorrupted):
        ledger.verify("strat-tamper")


def test_shadow_journal_atomic_write_nul_tail_and_nan_guard(tmp_path: Path) -> None:
    journal = ShadowJournal(tmp_path / "shadow")
    journal.record(
        as_of="2026-12-01T00:00:00Z",
        data_mode="online",
        snapshot_hash="snap-a",
        merkle_root="m-a",
        weights={"A": 0.5, "B": 0.5},
    )
    assert not list((tmp_path / "shadow").glob("*.tmp"))

    with pytest.raises(ValueError, match="non-finite"):
        journal.record(
            as_of="2026-12-02T00:00:00Z",
            data_mode="online",
            snapshot_hash="snap-a",
            merkle_root="m-a",
            weights={"A": float("nan"), "B": 0.5},
        )

    journal.path.write_bytes(journal.path.read_bytes() + b"\x00" * 64 + b"\n")
    status = journal.verify_and_status()
    assert status["chain_intact"] is True
    assert status["entries"] == 1

    journal.record(
        as_of="2026-12-02T00:00:00Z",
        data_mode="online",
        snapshot_hash="snap-b",
        merkle_root="m-b",
        weights={"A": 0.7, "B": 0.3},
    )
    assert b"\x00" not in journal.path.read_bytes()
    assert journal.verify_and_status()["entries"] == 2
    assert journal.verify_and_status()["chain_intact"] is True


def test_store_read_json_ignores_empty_or_nul_envelope(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.json"
    empty_file.write_bytes(b"")
    assert _read_json(empty_file, default={"ok": False}) == {"ok": False}

    nul_file = tmp_path / "nul.json"
    nul_file.write_bytes(b"\x00" * 32)
    assert _read_json(nul_file) is None

    store = Store(tmp_path / "data")
    crashed_dir = store.root / "results" / "rnd-crashed"
    crashed_dir.mkdir(parents=True, exist_ok=True)
    (crashed_dir / "envelope.json").write_bytes(b"")
    assert store.runs() == []


def test_tax_de_pro_rata_negative_basiszins_church_tax_and_loss_pools() -> None:
    from qsp_core.tax_de import (
        analyze_portfolio_tax_de,
        compute_vorabpauschale,
        effective_abgeltungsteuer_rate,
        estimate_order_tax_impact,
    )

    # Zero / negative Basiszins yields zero Vorabpauschale tax.
    vp_neg = compute_vorabpauschale(10_000.0, 12_000.0, basiszins=-0.005)
    assert vp_neg["basisertrag_eur"] == 0.0
    assert vp_neg["tax_due_eur"] == 0.0

    # InvStG §18 Abs. 2: purchased in July (month 7) => 6/12 pro-rata.
    vp_full = compute_vorabpauschale(10_000.0, 12_000.0, basiszins=0.0229, purchase_month=1)
    vp_july = compute_vorabpauschale(10_000.0, 12_000.0, basiszins=0.0229, purchase_month=7)
    assert vp_july["months_held"] == 6.0
    assert vp_july["basisertrag_eur"] == pytest.approx(vp_full["basisertrag_eur"] * 0.5, abs=1e-4)

    # Statutory church tax formula: k=0.09 => 27.9951%.
    assert effective_abgeltungsteuer_rate(0.0) == pytest.approx(0.26375, abs=1e-6)
    assert effective_abgeltungsteuer_rate(0.09) == pytest.approx((0.25 / 1.0225) * 1.145, abs=1e-6)

    # Equity loss pool offsets ONLY direct equity gains, NEVER ETF gains.
    holdings = [
        {
            "symbol": "VWCE.DE",
            "asset_class": "etf",
            "name": "World ETF",
            "value_eur": 10_000.0,
            "unrealized_return_pct": 25.0,
        },
    ]
    res = analyze_portfolio_tax_de(
        holdings, equity_loss_pool_eur=5000.0, general_loss_pool_eur=400.0, pauschbetrag_eur=1000.0
    )
    assert res["equity_loss_pool_remaining_eur"] == pytest.approx(5000.0, abs=0.01)
    # Taxable ETF gain = 2000 * 0.7 = 1400; general pool cuts 400 => 1000 left; allowance cuts 1000 => 0 tax.
    assert res["general_loss_pool_remaining_eur"] == pytest.approx(0.0, abs=0.01)
    assert res["taxable_gain_after_pools_eur"] == pytest.approx(1000.0, abs=0.05)
    assert res["tax_if_fully_liquidated_eur"] == pytest.approx(0.0, abs=0.01)

    impact = estimate_order_tax_impact(
        [
            {
                "symbol": "VWCE.DE",
                "asset_class": "etf",
                "name": "World ETF",
                "delta_eur": -2000.0,
                "realized_gain_eur": 1000.0,
            },
            {"symbol": "AAPL", "asset_class": "equity", "delta_eur": 500.0, "realized_gain_eur": 0.0},
        ],
        pauschbetrag_remaining_eur=200.0,
    )
    # Taxable = 1000 * 0.7 = 700; minus 200 allowance = 500 * 0.26375 = 131.88 EUR.
    assert impact["estimated_tax_total_eur"] == pytest.approx(131.88, abs=0.02)
    assert impact["per_symbol_tax_eur"]["AAPL"] == 0.0


def test_csv_import_isin_luhn_duplicates_and_qty_price_checks() -> None:
    from qsp_core.csv_import import parse_broker_csv, validate_isin_checksum

    assert validate_isin_checksum("US0378331005") is True  # Apple
    assert validate_isin_checksum("IE00B4L5Y983") is True  # iShares Core MSCI World
    assert validate_isin_checksum("US0378331006") is False  # bad check digit

    csv_text = "\n".join(
        [
            "Name;ISIN;Symbol;Stück;Kurs;Kurswert;Rendite",
            "Apple Inc.;US0378331005;AAPL;2;100,00;250,00;10,0",
            "Bad Check;US0378331006;BAD;1;100,00;100,00;0,0",
            "Apple Dup;US0378331005;AAPL;1;100,00;100,00;0,0",
        ]
    )
    doc = parse_broker_csv(csv_text, broker="auto", portfolio_id="demo_diag")
    diag = doc["diagnostics"]
    assert diag["valid_isin_count"] == 2
    assert diag["duplicate_keys"] == ["US0378331005"]
    assert any("ISO-6166 check digit" in w for w in doc["warnings"])
    assert any("duplicate holding key" in w for w in doc["warnings"])
    assert any("shares*price" in w for w in doc["warnings"])


def test_replay_parity_timezone_dst_and_non_finite_guard() -> None:
    from qsp_core.parity import check_replay_parity

    res_tz = check_replay_parity(
        {"as_of": "2026-07-01T14:00:00+02:00", "snapshot_hash": "s1", "weights": {"A": 0.4, "B": 0.6}},
        {"A": 0.4, "B": 0.6},
    )
    assert res_tz["passed"] is True
    assert res_tz["as_of"] == "2026-07-01T12:00:00Z"

    res_nan = check_replay_parity(
        {"as_of": "2026-07-01T12:00:00Z", "snapshot_hash": "s1", "weights": {"A": float("nan")}},
        {"A": 0.4},
    )
    assert res_nan["passed"] is False
    assert res_nan["status"] == "non_finite_weight"
    assert res_nan["non_finite"] == ["shadow:A"]


def test_tax_aware_rebalance_reduces_sell_tax_and_conserves_budget() -> None:
    import numpy as np
    from qsp_core.portfolio import solve_rebalance
    from qsp_core.tax_de import estimate_order_tax_impact

    syms = ["HI_GAIN", "LOW_GAIN", "UNDER"]
    cur = np.array([5000.0, 2000.0, 500.0])
    statuses = ["tradable", "tradable", "tradable"]
    ac = ["equity", "equity", "etf"]
    ret_pct = np.array([150.0, 2.0, 0.0])
    mu = np.array([0.06, 0.08, 0.09])
    cov = np.diag([0.04, 0.04, 0.03])

    naive = solve_rebalance(
        syms, cur, statuses, ac, ret_pct, "equal_weight", mu, cov, cash_inflow_eur=0.0, tax_aware=False
    )
    aware = solve_rebalance(
        syms,
        cur,
        statuses,
        ac,
        ret_pct,
        "equal_weight",
        mu,
        cov,
        cash_inflow_eur=0.0,
        tax_aware=True,
        pauschbetrag_remaining_eur=100.0,
    )
    assert aware["tax_aware"] is True
    assert aware["budget_out_eur"] == pytest.approx(aware["budget_in_eur"], abs=1e-4)
    tax_naive = estimate_order_tax_impact(naive["positions"], pauschbetrag_remaining_eur=100.0)[
        "estimated_tax_total_eur"
    ]
    tax_aware = estimate_order_tax_impact(aware["positions"], pauschbetrag_remaining_eur=100.0)[
        "estimated_tax_total_eur"
    ]
    assert tax_aware < tax_naive
    hi_row = next(p for p in aware["positions"] if p["symbol"] == "HI_GAIN")
    assert hi_row["delta_eur"] >= -1e-9
