"""Live verification suite for Milestone M11.7 (Gate G17, E34):
Buy-Only Savings-Plan Router, Look-Through Macro & FX Stress Test, Offline Broker CSV Importer & Shadow Journal.

Writes ``docs/evidence/m11_7-verification.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
from qsp_core.shadow import ShadowJournal

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_7-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def main() -> None:
    print("== QSP Milestone M11.7 / Gate G17 Verification ==\n")

    with httpx.Client(base_url=HTTP_BASE, timeout=45.0) as client:
        ctx = client.get("/api/control/v1/context")
        ctx_body = ctx.json() if ctx.status_code == 200 else {}
        as_of = str(ctx_body.get("as_of") or "2026-12-21T00:00:00Z")

        # 1. Live Buy-Only savings-plan router
        pr = client.post(
            "/api/modules/portfolio-optimizer/v1/propose",
            json={
                "as_of": as_of,
                "portfolio_id": "demo_main",
                "cash_inflow_eur": 1000.0,
                "fixed_fee_eur": 1.0,
                "min_rebalance_delta_eur": 50.0,
                "buy_only": True,
                "methods": ["min_variance"],
            },
        )
        pr_body = pr.json() if pr.status_code == 200 else {}
        methods = pr_body.get("proposals") or pr_body.get("methods") or []
        m0 = next((p for p in methods if p.get("method") == "min_variance"), methods[0] if methods else {})
        orders = m0.get("positions") or m0.get("orders") or []
        neg_deltas = [o for o in orders if float(o.get("delta_eur") or 0.0) < -1e-6]
        buy_deltas = [float(o.get("delta_eur") or 0.0) for o in orders if float(o.get("delta_eur") or 0.0) > 1e-6]
        total_buy = sum(buy_deltas)
        fees = float(
            m0.get("total_fees_eur") if m0.get("total_fees_eur") is not None else m0.get("estimated_fees_eur") or 0.0
        )
        residual = float(
            m0.get("cash_residual_eur")
            if m0.get("cash_residual_eur") is not None
            else m0.get("residual_cash_eur") or 0.0
        )
        min_ok = all(d >= 50.0 - 1e-6 for d in buy_deltas)
        budget_ok = abs((total_buy + fees + residual) - 1000.0) <= 0.05
        check(
            "BUY_ONLY",
            "live /v1/propose buy_only=True yields 0 sales, >=50 EUR buys & exact 1000 EUR budget",
            pr.status_code == 200
            and m0.get("buy_only") is True
            and len(buy_deltas) >= 1
            and len(neg_deltas) == 0
            and min_ok
            and budget_ok,
            (
                f"HTTP {pr.status_code} buys={len(buy_deltas)} sells={len(neg_deltas)} "
                f"sum={total_buy:.2f} fee={fees:.2f} cash={residual:.2f}"
            ),
        )

        # 2. Live causal Look-Through Macro & FX Stress Test (enforces mandatory as_of -> 400)
        st400 = client.get("/api/modules/universe-selector/v1/stress", params={"portfolio_id": "demo_main"})
        st = client.get(
            "/api/modules/universe-selector/v1/stress", params={"as_of": as_of, "portfolio_id": "demo_main"}
        )
        st_body = st.json() if st.status_code == 200 else {}
        scenarios = st_body.get("scenarios") or []
        disc = str(st_body.get("disclaimer") or "")
        worst_eur = min((float(s.get("pnl_eur") or 0.0) for s in scenarios), default=0.0)
        check(
            "STRESS",
            "live /v1/stress enforces as_of (400), returns 5 causal scenarios & permanent disclaimer",
            st400.status_code == 400
            and st.status_code == 200
            and len(scenarios) == 5
            and worst_eur < 0.0
            and "not investment advice" in disc.lower(),
            f"missing={st400.status_code} HTTP {st.status_code} n_scenarios={len(scenarios)} worst_eur={worst_eur:.2f}",
        )

    # 3. Offline networkless broker CSV importer across TR/Scalable/ING fixtures into temp dir
    fixtures = {
        "trade_republic": ROOT / "tests" / "fixtures" / "broker_csv" / "trade_republic.csv",
        "scalable": ROOT / "tests" / "fixtures" / "broker_csv" / "scalable.csv",
        "ing": ROOT / "tests" / "fixtures" / "broker_csv" / "ing.csv",
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for broker, csv_path in fixtures.items():
            out_toml = tmp_path / f"demo_{broker}.toml"
            proc = subprocess.run(
                [
                    "uv",
                    "run",
                    "--offline",
                    "qsp",
                    "portfolio",
                    "import-csv",
                    str(csv_path),
                    "--broker",
                    broker,
                    "--out",
                    str(out_toml),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            ok = proc.returncode == 0 and out_toml.is_file() and "[portfolio]" in out_toml.read_text(encoding="utf-8")
            check(
                "CSV_IMPORT",
                f"offline qsp portfolio import-csv ({broker}) -> valid TOML",
                ok,
                f"exit={proc.returncode}",
            )

        # 4. Local append-only SHA-256 hash-chained Forward Paper Shadow Journal + CUSUM alarm
        sj = ShadowJournal(tmp_path / "shadow")
        for i in range(6):
            sj.record(
                as_of=f"2026-12-0{i + 1}T00:00:00Z",
                data_mode="online",
                snapshot_hash="snap_demo",
                merkle_root="m" * 64,
                weights={"SPY": 0.6, "GLD": 0.4}
                if i < 2
                else {"SPY": 0.9 if i % 2 == 0 else 0.1, "GLD": 0.1 if i % 2 == 0 else 0.9},
                cusum_drift_ref=0.05,
                cusum_threshold=0.25,
            )
        st_j = sj.verify_and_status()
        latest = st_j.get("latest") or {}
        check(
            "SHADOW",
            "SHA-256 shadow journal hash chain intact & CUSUM alarm triggers on persistent drift",
            st_j["chain_intact"] is True and st_j["entries"] == 6 and bool(latest.get("cusum_alarm")),
            (
                f"entries={st_j['entries']} intact={st_j['chain_intact']} "
                f"cusum={latest.get('cusum_stat')} alarm={latest.get('cusum_alarm')}"
            ),
        )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.7",
        "gate": "G17",
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
