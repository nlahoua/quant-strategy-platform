"""Live verification suite for Milestone M11.8 (Gate G18, E35):
Hot-Pluggable Risk Gatekeeper (qsp_compute only) & 1-Click Static Investment Committee Dossier.

Writes ``docs/evidence/m11_8-verification.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_8-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _stack_mem_gib() -> float:
    proc = subprocess.run(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    total_mib = 0.0
    for line in (proc.stdout or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) < 2 or not parts[0].startswith("qsp-"):
            continue
        used = parts[1].split("/", 1)[0].strip()
        if used.endswith("GiB"):
            total_mib += float(used[:-3]) * 1024.0
        elif used.endswith("MiB"):
            total_mib += float(used[:-3])
        elif used.endswith("KiB"):
            total_mib += float(used[:-3]) / 1024.0
    return total_mib / 1024.0


def main() -> None:
    print("== QSP Milestone M11.8 / Gate G18 Verification ==\n")

    # 1. Container hardening & network isolation of risk-gatekeeper
    insp = subprocess.run(
        ["docker", "inspect", "qsp-risk-gatekeeper"],
        capture_output=True,
        text=True,
        check=False,
    )
    if insp.returncode == 0:
        info = json.loads(insp.stdout)[0]
        hc = info.get("HostConfig") or {}
        nets = sorted((info.get("NetworkSettings") or {}).get("Networks", {}).keys())
        mounts = [m.get("Source", "") for m in (info.get("Mounts") or [])]
        mem_mb = int(hc.get("Memory") or 0) / (1024 * 1024)
        ok_hard = (
            hc.get("ReadonlyRootfs") is True
            and "ALL" in (hc.get("CapDrop") or [])
            and any("no-new-privileges" in str(x) for x in (hc.get("SecurityOpt") or []))
            and mem_mb <= 256.5
            and all("docker.sock" not in m for m in mounts)
            and nets == ["qsp_compute"]
        )
        check(
            "ISOLATION",
            "risk-gatekeeper hardened (read_only, cap_drop ALL, <=256m, 0 docker.sock, qsp_compute only)",
            ok_hard,
            f"nets={nets} mem={mem_mb:.0f}MiB ro={hc.get('ReadonlyRootfs')}",
        )
    else:
        check("ISOLATION", "qsp-risk-gatekeeper container running", False, insp.stderr.strip())

    # 2. Live risk-gatekeeper checks (approve, ADV throttle, CVaR/MaxDD/sector/overlap veto) & /v1/vetoes
    with httpx.Client(base_url=HTTP_BASE, timeout=30.0) as client:
        ctx = client.get("/api/control/v1/context")
        as_of = str((ctx.json() if ctx.status_code == 200 else {}).get("as_of") or "2026-12-21T00:00:00Z")

        # Clean approval
        r_ok = client.post(
            "/api/modules/risk-gatekeeper/v1/check",
            json={
                "as_of": as_of,
                "portfolio_id": "demo_main",
                "orders": [
                    {"symbol": "SPY", "delta_eur": 200.0, "current_eur": 1000.0, "target_eur": 1200.0, "action": "buy"}
                ],
                "adv_eur_map": {"SPY": 50_000_000.0},
                "sector_weights": {"Broad": 0.25},
                "max_etf_overlap": 0.2,
                "persist": False,
            },
        )
        check(
            "GATEKEEPER",
            "clean order approved via live risk-gatekeeper",
            r_ok.status_code == 200 and r_ok.json().get("decision") == "approved",
            r_ok.json().get("decision") if r_ok.status_code == 200 else r_ok.status_code,
        )

        # ADV throttle
        r_adv = client.post(
            "/api/modules/risk-gatekeeper/v1/check",
            json={
                "as_of": as_of,
                "orders": [
                    {"symbol": "ILLIQ", "delta_eur": 1000.0, "current_eur": 0.0, "target_eur": 1000.0, "action": "buy"}
                ],
                "adv_eur_map": {"ILLIQ": 10_000.0},
                "max_adv_pct": 0.05,
                "persist": False,
            },
        )
        check(
            "GATEKEEPER",
            "ADV liquidity breach throttles order",
            r_adv.status_code == 200 and r_adv.json().get("decision") == "throttled",
            f"decision={r_adv.json().get('decision') if r_adv.status_code == 200 else r_adv.status_code}",
        )

        # Sector + ETF overlap + CVaR-99 hard veto
        bad_rets = [-0.08] * 10 + [0.005] * 40
        r_veto = client.post(
            "/api/modules/risk-gatekeeper/v1/check",
            json={
                "as_of": as_of,
                "orders": [
                    {"symbol": "AAPL", "delta_eur": 500.0, "current_eur": 1000.0, "target_eur": 1500.0, "action": "buy"}
                ],
                "portfolio_returns": bad_rets,
                "sector_weights": {"Technology": 0.55},
                "max_etf_overlap": 0.78,
                "persist": False,
            },
        )
        v_body = r_veto.json() if r_veto.status_code == 200 else {}
        check(
            "GATEKEEPER",
            "CVaR-99 / sector / ETF overlap breaches trigger hard veto & record audit",
            r_veto.status_code == 200
            and v_body.get("decision") == "vetoed"
            and len(v_body.get("veto_reasons") or []) >= 2,
            f"decision={v_body.get('decision')} reasons={v_body.get('veto_reasons')}",
        )

        # Causal GET /v1/vetoes (missing as_of -> 400; valid as_of >= knowledge_time -> 200)
        veto_400 = client.get("/api/modules/risk-gatekeeper/v1/vetoes")
        veto_as_of = (datetime.now(UTC) + timedelta(minutes=2)).isoformat()
        veto_200 = client.get("/api/modules/risk-gatekeeper/v1/vetoes", params={"as_of": veto_as_of})
        check(
            "GATEKEEPER",
            "GET /v1/vetoes enforces mandatory as_of (400) & lists causal vetoes (200)",
            veto_400.status_code == 400 and veto_200.status_code == 200 and int(veto_200.json().get("count") or 0) >= 1,
            (
                f"missing={veto_400.status_code} valid={veto_200.status_code} "
                f"count={veto_200.json().get('count') if veto_200.status_code == 200 else 0}"
            ),
        )

        # 3. 1-Click Static Single-File HTML Investment Committee Dossier
        dos = client.get("/api/data/v1/dossier", params={"portfolio_id": "demo_main"})
        dos_csp = dos.headers.get("content-security-policy", "")
        dos_html = dos.text
        check(
            "DOSSIER",
            "GET /api/data/v1/dossier -> 200 static HTML, 0 <script>, inline SVG, CSP default-src 'none'",
            dos.status_code == 200
            and "<script" not in dos_html.lower()
            and "<svg" in dos_html.lower()
            and "default-src 'none'" in dos_csp
            and "user_real_portfolio" not in dos_html,
            f"HTTP {dos.status_code} bytes={len(dos_html)} csp={dos_csp}",
        )
        dos_priv = client.get("/api/data/v1/dossier", params={"portfolio_id": "user_real_portfolio"})
        check(
            "PRIVACY",
            "dossier refuses non-demo_main portfolio_id with HTTP 403 (Invariant 13)",
            dos_priv.status_code == 403,
            f"HTTP {dos_priv.status_code}",
        )

    # 4. qsp dossier CLI smoke test
    with tempfile.TemporaryDirectory() as tmp:
        out_html = Path(tmp) / "dossier.html"
        proc = subprocess.run(
            ["uv", "run", "--offline", "qsp", "dossier", "--out", str(out_html)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        txt = out_html.read_text(encoding="utf-8") if out_html.is_file() else ""
        check(
            "DOSSIER",
            "qsp dossier writes standalone zero-script HTML",
            proc.returncode == 0 and "<script" not in txt.lower() and "<svg" in txt.lower(),
            f"exit={proc.returncode} bytes={len(txt)}",
        )

    # 5. Stack RAM budget
    ram_gib = _stack_mem_gib()
    check(
        "RESOURCES", "total stack RAM < 5.0 GiB with risk-gatekeeper active", 0.1 < ram_gib < 5.0, f"{ram_gib:.2f} GiB"
    )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.8",
        "gate": "G18",
        "stack_ram_gib": round(ram_gib, 3),
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
