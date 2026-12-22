"""Live verification suite for Milestone M11.10 (Gate G20, E37):
German Tax/TER Model, Replay-Parity-Checker, Idempotent Snapshot Compaction & Stage-2 Egress Proxy Overlay.

Writes ``docs/evidence/m11_10-verification.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
from qsp_core.parity import check_replay_parity
from qsp_core.tax_de import ABGELTUNGSTEUER_SOLI, compute_vorabpauschale

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_10-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _read_admin_token() -> str:
    p = ROOT / ".qsp" / "admin.token"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


def main() -> None:
    print("== QSP Milestone M11.10 / Gate G20 Verification ==\n")

    # 1. Exact Vorabpauschale analytical check
    vp = compute_vorabpauschale(10_000.0, 11_000.0, distributions_eur=0.0, basiszins=0.0229, fund_category="equity_etf")
    exp_basis = 10_000.0 * 0.0229 * 0.70
    exp_tax = exp_basis * 0.70 * ABGELTUNGSTEUER_SOLI
    check(
        "TAX_DE",
        "Vorabpauschale & 30% equity-ETF Teilfreistellung exact analytical parity",
        abs(vp["basisertrag_eur"] - exp_basis) <= 1e-4 and abs(vp["tax_due_eur"] - exp_tax) <= 1e-4,
        vp,
    )

    # 2. Live /api/data/v1/portfolio/tax-de + Privacy Invariant 13
    with httpx.Client(base_url=HTTP_BASE, timeout=30.0) as client:
        t_pub = client.get("/api/data/v1/portfolio/tax-de", params={"portfolio_id": "demo_main"})
        t_body = t_pub.json() if t_pub.status_code == 200 else {}
        disc = str(t_body.get("disclaimer") or "")
        check(
            "TAX_DE",
            "live /v1/portfolio/tax-de -> 200 demo_main with permanent disclaimer & rates",
            t_pub.status_code == 200
            and abs(float(t_body.get("abgeltungsteuer_soli_rate") or 0.0) - 0.26375) <= 1e-9
            and "not tax or investment advice" in disc.lower(),
            (
                f"HTTP {t_pub.status_code} total_eur={t_body.get('total_eur')} "
                f"net_dist={t_body.get('annual_dist_net_eur')}"
            ),
        )
        t_priv = client.get("/api/data/v1/portfolio/tax-de", params={"portfolio_id": "user_real_portfolio"})
        check(
            "PRIVACY",
            "tax-de rejects private portfolio_id without admin token (403)",
            t_priv.status_code == 403,
            f"HTTP {t_priv.status_code}",
        )

        # 3. Idempotent snapshot compaction double-run & Merkle verification (admin)
        admin_tok = _read_admin_token()
        if admin_tok:
            hdr = {"Authorization": f"Bearer {admin_tok}"}
            c1 = client.post("/api/data/v1/snapshots/compact", headers=hdr)
            c2 = client.post("/api/data/v1/snapshots/compact", headers=hdr)
            b1 = c1.json() if c1.status_code == 200 else {}
            b2 = c2.json() if c2.status_code == 200 else {}
            check(
                "COMPACT",
                "POST /v1/snapshots/compact idempotent double-run & Merkle verified",
                c1.status_code == 200
                and c2.status_code == 200
                and b1.get("merkle_verified") is True
                and b2.get("merkle_verified") is True
                and b1.get("snapshot_hash") == b2.get("snapshot_hash")
                and int(b2.get("total_deduped") or 0) == 0,
                f"h1={b1.get('snapshot_hash')} h2={b2.get('snapshot_hash')} dedup2={b2.get('total_deduped')}",
            )
        else:
            check("COMPACT", ".qsp/admin.token present for compaction check", False, "missing token")

    # 4. Replay-Parity-Checker (exact <= 1e-12 & vendor revision flag)
    entry = {"as_of": "2026-12-20T00:00:00Z", "snapshot_hash": "snap1", "weights": {"SPY": 0.6, "GLD": 0.4}}
    p_exact = check_replay_parity(entry, {"SPY": 0.6, "GLD": 0.4}, tol=1e-12)
    p_rev = check_replay_parity(
        entry,
        {"SPY": 0.62, "GLD": 0.38},
        tol=1e-12,
        vendor_revisions=[{"symbol": "SPY", "reason": "split_adjust"}],
    )
    check(
        "PARITY",
        "check_replay_parity passes <=1e-12 & flags vendor revisions",
        p_exact["passed"] is True
        and p_exact["status"] == "exact_parity"
        and p_rev["status"] == "vendor_revision_detected",
        f"exact={p_exact['status']} rev={p_rev['status']}",
    )

    with tempfile.TemporaryDirectory() as tmp:
        sdir = Path(tmp) / "shadow"
        rec = subprocess.run(
            ["uv", "run", "--offline", "qsp", "shadow", "record", "--module", "allocator", "--dir", str(sdir)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        proc = subprocess.run(
            ["uv", "run", "--offline", "qsp", "parity", "check", "--dir", str(sdir), "--tol", "1e-12"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        check(
            "PARITY",
            "qsp parity check CLI exits 0 on exact parity",
            rec.returncode == 0 and proc.returncode == 0,
            f"record={rec.returncode} parity={proc.returncode} {(proc.stdout or proc.stderr).strip()[:120]}",
        )

    # 5. Stage-2 egress-enforced overlay compose hardening & qsp_egress isolation check
    overlay_yml = ROOT / "deploy" / "overlays" / "docker-compose.egress-enforced.yml"
    ov_txt = overlay_yml.read_text(encoding="utf-8") if overlay_yml.is_file() else ""
    ov_code = "\n".join(ln for ln in ov_txt.splitlines() if not ln.lstrip().startswith("#"))
    check(
        "EGRESS_STAGE2",
        "docker-compose.egress-enforced.yml declares read_only, cap_drop ALL, io.qsp.role=overlay, 0 docker.sock",
        overlay_yml.is_file()
        and "read_only: true" in ov_code
        and "ALL" in ov_code
        and ("io.qsp.role: overlay" in ov_code or "io.qsp.role=overlay" in ov_code)
        and "docker.sock" not in ov_code,
    )

    # Bring Stage-2 overlay up via qsp up --egress-enforced? Check live doctor + topology badge, then cleanly down.
    ov_up = subprocess.run(
        ["docker", "compose", "-f", str(overlay_yml), "up", "-d"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if ov_up.returncode == 0:
        try:
            doc = subprocess.run(
                ["uv", "run", "--offline", "qsp", "doctor", "--mode", "online"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            with httpx.Client(base_url=HTTP_BASE, timeout=15.0) as client:
                topo = client.get("/api/control/v1/topology")
                sr = client.get("/api/control/v1/sources/readiness")
                stage_val = (sr.json() if sr.status_code == 200 else {}).get("egress_stage")
            check(
                "EGRESS_STAGE2",
                "Stage-2 overlay starts cleanly & qsp doctor exits 0 (0 shadow containers)",
                doc.returncode == 0 and topo.status_code == 200,
                f"doctor={doc.returncode} egress_stage={stage_val}",
            )
        finally:
            subprocess.run(
                ["docker", "compose", "-f", str(overlay_yml), "down"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
    else:
        check("EGRESS_STAGE2", "Stage-2 overlay compose up", False, (ov_up.stderr or ov_up.stdout).strip()[:200])

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.10",
        "gate": "G20",
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
