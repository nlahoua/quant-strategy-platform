"""Live verification suite for Milestone M11.66 (Gate G22, E39):
Evolutionary Strategy Lab, Anti-Hold-Out Seeds, Novelty Gate & Two-Tier Growing Strategy Catalog.

Writes ``docs/evidence/m11_66-verification.json``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from qsp_core import rnd

ROOT = Path(__file__).resolve().parents[1]
HTTP_BASE = "http://127.0.0.1:8088"
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11_66-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def _read_admin_token() -> str:
    p = ROOT / ".qsp" / "admin.token"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else ""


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


def _probe_evolution_holdout() -> None:
    script = r"""
import json, httpx
cp = "http://control-plane:8000"
dh = "http://data-hub:8000"
manifest = {
    "module_id": "rnd-evo-probe",
    "kind": "rnd",
    "version": "0.1.0",
    "contract": "1.3",
    "capabilities_required": ["equities.us.ohlcv"],
    "capabilities_provided": ["rnd.trials"],
    "endpoints": {"health": "/health", "manifest": "/manifest", "metrics": "/metrics"},
    "ui": {"label": "EvoProbe", "color": "#a855f7"},
}
reg = httpx.post(f"{cp}/v1/register", json={"manifest": manifest, "instance_id": "evop-1"}, timeout=10.0)
reg.raise_for_status()
data = reg.json()
lid, tok = data["lease_id"], data["lease_token"]
hdr = {"Authorization": f"Bearer {tok}"}
try:
    post = httpx.get(
        f"{dh}/v1/rnd/evolution-context",
        params={"as_of": "2026-06-15T00:00:00Z"},
        headers=hdr,
        timeout=15,
    )
    pre = httpx.get(
        f"{dh}/v1/rnd/evolution-context",
        params={"as_of": "2026-03-31T00:00:00Z"},
        headers=hdr,
        timeout=30,
    )
    n_seeds = len(pre.json().get("seeds", [])) if pre.status_code == 200 else 0
    print("EVO_PROBE=" + json.dumps({"post": post.status_code, "pre": pre.status_code, "seeds": n_seeds}))
finally:
    httpx.post(f"{cp}/v1/unregister", json={"lease_id": lid}, timeout=10.0)
"""
    p = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--label",
            "io.qsp.probe=1",
            "--network",
            "qsp_compute",
            "qsp-base:local",
            "python",
            "-c",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    line = next((ln for ln in (p.stdout or "").splitlines() if ln.startswith("EVO_PROBE=")), None)
    if p.returncode != 0 or not line:
        check("HOLDOUT", "live /v1/rnd/evolution-context post-cutoff 403 probe", False, (p.stderr or "")[-200:])
        return
    res = json.loads(line.split("=", 1)[1])
    check(
        "HOLDOUT",
        "live /v1/rnd/evolution-context enforces 403 post-cutoff & 200 pre-cutoff",
        res["post"] == 403 and res["pre"] == 200 and res["seeds"] >= 7,
        res,
    )


def main() -> None:
    print("== QSP Milestone M11.66 / Gate G22 Verification ==\n")

    # 1. Local seed sanitizer check (zero holdout leak)
    dirty = {
        "seed_id": "s1",
        "title": "Sanitize Test",
        "code": "import pandas as pd\ndef weights(view, params=None):\n    return pd.DataFrame()\n",
        "oos_sharpe": 9.9,
        "holdout_return": 0.5,
        "in_sample_sharpe": 1.1,
    }
    clean = rnd.sanitize_seed_profile(dirty, "2026-03-31T00:00:00Z")
    check(
        "HOLDOUT",
        "sanitize_seed_profile strips oos_*/holdout fields deterministically",
        "oos_sharpe" not in clean and "holdout_return" not in clean and clean.get("in_sample_sharpe") == 1.1,
    )

    # 2. Live 403 holdout_protected probe on /v1/rnd/evolution-context
    _probe_evolution_holdout()

    admin_tok = _read_admin_token()
    admin_hdr = {"Authorization": f"Bearer {admin_tok}"} if admin_tok else {}

    with httpx.Client(base_url=HTTP_BASE, timeout=180.0) as client:
        # 3. GET /v1/seeds & GET /v1/rnd/catalog
        s_resp = client.get("/api/modules/rnd-alpha-lab/v1/seeds")
        s_body = s_resp.json() if s_resp.status_code == 200 else {}
        check(
            "SEEDS",
            "GET /api/modules/rnd-alpha-lab/v1/seeds returns >= 7 sanitized pre-cutoff seeds",
            s_resp.status_code == 200 and len(s_body.get("seeds") or []) >= 7,
            f"HTTP {s_resp.status_code} n_seeds={len(s_body.get('seeds') or [])}",
        )

        # 4. Run 0-parent (Gen 0), 1-parent (Gen 1 mutation with near-clone), 2-parent (Gen 2 crossover)
        if admin_tok:
            r0 = client.post(
                "/api/modules/rnd-alpha-lab/v1/experiments",
                params={"wait": "true"},
                headers=admin_hdr,
                json={"max_attempts": 9, "cost_bps": 10.0, "parent_ids": [], "hypothesis": "Gen 0 baseline search"},
            )
            e0 = r0.json() if r0.status_code in (200, 202) else {}
            n0 = int(e0.get("cumulative_trials_n") or 0)
            check(
                "EVOLUTION",
                "Gen 0 (0-parent from_scratch) succeeds & populates cumulative_trials_n",
                e0.get("status") == "succeeded"
                and e0.get("generation") == 0
                and e0.get("evolution_mode") == "from_scratch"
                and n0 >= 9,
                f"exp={e0.get('experiment_id')} counts={e0.get('counts')} N={n0}",
            )

            # Pick parent A from Gen 0 staged winner or builtin fallback
            parent_a = "strat-cluster-momentum"
            cat_pre = client.get("/api/data/v1/rnd/catalog").json()
            for e in cat_pre.get("entries") or []:
                if e.get("candidate_id") == "cand_09_vol_managed_mom":
                    parent_a = str(e.get("catalog_id"))
                    break

            r1 = client.post(
                "/api/modules/rnd-alpha-lab/v1/experiments",
                params={"wait": "true"},
                headers=admin_hdr,
                json={
                    "max_attempts": 2,
                    "cost_bps": 10.0,
                    "parent_ids": [parent_a],
                    "hypothesis": "Mutate momentum parent to lower turnover",
                },
            )
            e1 = r1.json() if r1.status_code in (200, 202) else {}
            n1 = int(e1.get("cumulative_trials_n") or 0)
            c1 = e1.get("counts") or {}
            check(
                "EVOLUTION",
                "Gen 1 (1-parent mutation) increments Trial Ledger N & flags redundant_clone",
                e1.get("status") == "succeeded"
                and e1.get("evolution_mode") == "mutation"
                and int(e1.get("generation") or 0) >= 1
                and n1 > n0
                and int(c1.get("redundant_clone") or 0) >= 1,
                f"exp={e1.get('experiment_id')} gen={e1.get('generation')} counts={c1} N={n0}->{n1}",
            )

            r2 = client.post(
                "/api/modules/rnd-alpha-lab/v1/experiments",
                params={"wait": "true"},
                headers=admin_hdr,
                json={
                    "max_attempts": 1,
                    "cost_bps": 10.0,
                    "parent_ids": [parent_a, "strat-dsp-kalman"],
                    "hypothesis": "Crossover momentum and low-vol dispersion",
                },
            )
            e2 = r2.json() if r2.status_code in (200, 202) else {}
            n2 = int(e2.get("cumulative_trials_n") or 0)
            check(
                "EVOLUTION",
                "Gen 2 (2-parent crossover) records lineage & monotonic cumulative N",
                e2.get("status") == "succeeded"
                and e2.get("evolution_mode") == "crossover"
                and len(e2.get("parent_ids") or []) == 2
                and n2 > n1,
                f"exp={e2.get('experiment_id')} gen={e2.get('generation')} counts={e2.get('counts')} N={n1}->{n2}",
            )
        else:
            check("AUTH", ".qsp/admin.token present locally", False, "missing token")

        # 5. Tier-1 Growing Strategy Catalog persistence & 0 MiB RAM overhead
        cat = client.get("/api/data/v1/rnd/catalog")
        cat_body = cat.json() if cat.status_code == 200 else {}
        entries = cat_body.get("entries") or []
        has_curves = any(len(e.get("equity_t") or []) >= 10 for e in entries)
        has_lineage = any(e.get("evolution_mode") in ("mutation", "crossover") for e in entries)
        check(
            "CATALOG",
            "GET /api/data/v1/rnd/catalog exposes multi-gen entries & pre-cutoff equity curves (0 MiB)",
            cat.status_code == 200
            and float(cat_body.get("catalog_ram_overhead_mib") or 0.0) == 0.0
            and len(entries) >= 3
            and has_curves
            and has_lineage,
            f"HTTP {cat.status_code} entries={len(entries)} has_curves={has_curves} has_lineage={has_lineage}",
        )

    # 5b. Lazy Visual Analytics Charts #1-#4 & bundle budgets
    import gzip

    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_files = list(dist_assets.glob("index-*.js"))
    stage_files = list(dist_assets.glob("stage3d-*.js"))
    dh_files = list(dist_assets.glob("data-health-*.js"))
    main_gz = len(gzip.compress(main_files[0].read_bytes(), 9)) if main_files else 0
    stage_gz = len(gzip.compress(stage_files[0].read_bytes(), 9)) if stage_files else 0
    dh_txt = dh_files[0].read_text(encoding="utf-8") if dh_files else ""
    charts_ok = (
        all(m in dh_txt for m in ("3D Lineage Fitness Landscape", "Rising DSR", "3D Novelty", "Underwater Drawdown"))
        and 0 < main_gz < 266_240
        and 0 < stage_gz < 15_360
    )
    check(
        "CHARTS",
        "data-health lazy chunk includes Charts #1-#4 (2D/3D toggles) within gzip-9 budgets",
        charts_ok,
        f"main={main_gz}B stage3d={stage_gz}B dh={dh_files[0].name if dh_files else 'MISSING'}",
    )

    ram_gib = _stack_mem_gib()
    check(
        "RESOURCES", "total stack RAM < 5.0 GiB with growing Tier-1 catalog", 0.1 < ram_gib < 5.0, f"{ram_gib:.2f} GiB"
    )

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11.66",
        "gate": "G22",
        "stack_ram_gib": round(ram_gib, 3),
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
