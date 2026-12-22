"""Milestone M8.5 live verification & Gate G13 audit script.

Verifies the Executive Bento Overview cockpit, 3D Spatial UI bundle budgets,
causal regime pulse endpoint, allocator last_risk_contributions, operator boundary,
static honesty checks, Privacy Invariant 13, and idle compare latency.
Saves machine-readable evidence to ``docs/evidence/m8_5-verification.json``.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8088"
OUT_JSON = ROOT / "docs" / "evidence" / "m8_5-verification.json"

MAIN_BUDGET = 266_240
WORKER_BUDGET = 614_400
STAGE3D_BUDGET = 15_360

ADMIN_TOK = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
VIEWER_TOK = (ROOT / ".qsp" / "viewer.token").read_text(encoding="utf-8").strip()
ADMIN_HDR = {"Authorization": f"Bearer {ADMIN_TOK}"}
VIEWER_HDR = {"Authorization": f"Bearer {VIEWER_TOK}"}

RESULTS: list[dict[str, Any]] = []
EVIDENCE: dict[str, Any] = {"milestone": "M8.5", "gate": "G13", "checks": RESULTS}


def check(name: str, ok: bool, detail: Any = None) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f" :: {detail}" if detail is not None else ""))
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})


def _gz_size(path: Path) -> int:
    return len(gzip.compress(path.read_bytes(), compresslevel=9))


def main() -> None:
    now = datetime.now(UTC).isoformat()

    # (b) Bundle gzip budgets
    assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_files = sorted(assets.glob("index-*.js"))
    worker_files = sorted(assets.glob("layout.worker-*.js"))
    stage_files = sorted(assets.glob("stage3d-*.js"))
    overview_files = sorted(assets.glob("overview-*.js"))
    main_gz = _gz_size(main_files[0]) if main_files else -1
    worker_gz = _gz_size(worker_files[0]) if worker_files else -1
    stage_gz = _gz_size(stage_files[0]) if stage_files else -1
    overview_gz = _gz_size(overview_files[0]) if overview_files else -1
    EVIDENCE["bundles_gzip_bytes"] = {
        "index": main_gz,
        "layout_worker": worker_gz,
        "stage3d": stage_gz,
        "overview": overview_gz,
    }
    check(f"bundle main gzip {main_gz} B < {MAIN_BUDGET} B", 0 < main_gz < MAIN_BUDGET, main_gz)
    check(f"bundle layout.worker gzip {worker_gz} B < {WORKER_BUDGET} B", 0 < worker_gz < WORKER_BUDGET, worker_gz)
    check(f"bundle stage3d gzip {stage_gz} B < {STAGE3D_BUDGET} B", 0 < stage_gz < STAGE3D_BUDGET, stage_gz)
    check("bundle overview chunk emitted (code-split)", overview_gz > 0, overview_gz)

    # (g) Static honesty check (no Math.random / mock / lorem)
    forbidden = ("math.random", "mock", "lorem")
    honesty_hits: list[str] = []
    for rel in ("services/ui-workbench/src/overview.tsx", "services/ui-workbench/src/stage3d.ts"):
        txt = (ROOT / rel).read_text(encoding="utf-8").lower()
        for tok in forbidden:
            if tok in txt:
                honesty_hits.append(f"{rel}:{tok}")
    check(
        "static honesty: zero Math.random/mock/lorem in overview.tsx & stage3d.ts", len(honesty_hits) == 0, honesty_hits
    )

    # (h) dist/ contains no user_real_portfolio string
    dist_dir = ROOT / "services" / "ui-workbench" / "dist"
    priv_hits: list[str] = []
    for f in dist_dir.rglob("*"):
        if (
            f.is_file()
            and f.suffix in (".js", ".css", ".html", ".json")
            and "user_real_portfolio" in f.read_text(encoding="utf-8", errors="ignore")
        ):
            priv_hits.append(str(f.relative_to(ROOT)))
    check("Privacy Invariant 13: zero user_real_portfolio in dist/", len(priv_hits) == 0, priv_hits)

    with httpx.Client(base_url=BASE, timeout=60.0) as client:
        # (a) Root HTML served
        r_root = client.get("/")
        check(
            "GET / returns 200 HTML",
            r_root.status_code == 200 and "text/html" in r_root.headers.get("content-type", ""),
            r_root.status_code,
        )

        # (c) Viewer live data checks
        r_sum = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
        strats = r_sum.json().get("strategies", []) if r_sum.status_code == 200 else []
        check(
            "viewer GET /compare/summary 200 with >= 5 strategies",
            r_sum.status_code == 200 and len(strats) >= 5,
            len(strats),
        )

        r_val = client.get("/api/data/v1/compare/validation", headers=VIEWER_HDR)
        check("viewer GET /compare/validation 200", r_val.status_code == 200, r_val.status_code)

        r_dh = client.get("/api/data/v1/health/data", headers=VIEWER_HDR)
        ledgers = r_dh.json().get("ledgers", {}) if r_dh.status_code == 200 else {}
        all_intact = bool(ledgers) and all(bool(v.get("intact")) for v in ledgers.values())
        check(
            "viewer GET /health/data 200 with all ledgers intact",
            r_dh.status_code == 200 and all_intact,
            {k: v.get("intact") for k, v in ledgers.items()},
        )

        r_al = client.get("/api/data/v1/evaluation/allocator", headers=VIEWER_HDR)
        al = r_al.json() if r_al.status_code == 200 else {}
        diag = al.get("diagnostics") or {}
        lw = diag.get("last_weights") or {}
        lrc = diag.get("last_risk_contributions") or {}
        rc_sum = sum(float(v) for v in lrc.values()) if lrc else 0.0
        check(
            "allocator evaluation has non-empty last_weights & last_risk_contributions (sum ~ 1)",
            r_al.status_code == 200 and bool(lw) and bool(lrc) and abs(rc_sum - 1.0) <= 1e-6,
            {"rc_sum": round(rc_sum, 10), "n": len(lrc)},
        )
        EVIDENCE["allocator"] = {
            "sharpe": (al.get("kpis") or {}).get("performance", {}).get("sharpe"),
            "dsr": (al.get("kpis") or {}).get("robustness", {}).get("dsr"),
            "sharpe_delta_vs_1n": diag.get("sharpe_delta_vs_1n"),
            "last_weights": lw,
            "last_risk_contributions": lrc,
            "rc_sum": rc_sum,
        }

        r_topo = client.get("/api/control/v1/topology")
        tsum = r_topo.json().get("summary", {}) if r_topo.status_code == 200 else {}
        check(
            "topology 200 with 0 probe violations & 0 shadow containers",
            r_topo.status_code == 200 and tsum.get("probe_violations") == 0 and tsum.get("shadow_containers") == 0,
            tsum,
        )

        r_an = client.get("/api/modules/universe-selector/v1/analyze", params={"as_of": now})
        an_pid = ((r_an.json() or {}).get("meta") or {}).get("portfolio_id") if r_an.status_code == 200 else None
        check(
            "universe-selector /v1/analyze 200 on demo_main", r_an.status_code == 200 and an_pid == "demo_main", an_pid
        )

        # (d) Regime pulse endpoint
        r_reg_no = client.get("/api/data/v1/overview/regime", headers=VIEWER_HDR)
        check("GET /overview/regime without as_of -> 400", r_reg_no.status_code == 400, r_reg_no.status_code)

        r_reg = client.get("/api/data/v1/overview/regime", params={"as_of": now}, headers=VIEWER_HDR)
        reg = r_reg.json() if r_reg.status_code == 200 else {}
        us_val = (reg.get("us_rf") or {}).get("value")
        vol = reg.get("vol") or {}
        vol_ok = (
            isinstance(vol.get("ratio"), (int, float))
            and math.isfinite(vol["ratio"])
            and vol.get("regime") in {"calm", "normal", "stressed"}
        )
        check(
            "GET /overview/regime?as_of=now 200 with finite us_rf & vol regime",
            r_reg.status_code == 200 and isinstance(us_val, (int, float)) and math.isfinite(us_val) and vol_ok,
            {"us_rf": reg.get("us_rf"), "eu_rf": reg.get("eu_rf"), "vol": vol, "funding": reg.get("funding")},
        )
        EVIDENCE["regime_pulse"] = reg

        # (e) Privacy boundary checks (without importing any private file)
        r_pm = client.get("/api/data/v1/portfolio/meta", params={"as_of": now}, headers=VIEWER_HDR)
        pm = r_pm.json() if r_pm.status_code == 200 else {}
        avail = pm.get("available_portfolios") or []
        check(
            "viewer /portfolio/meta defaults to demo_main with zero user_* IDs",
            r_pm.status_code == 200
            and pm.get("portfolio_id") == "demo_main"
            and not any(str(p).startswith("user_") for p in avail),
            {"portfolio_id": pm.get("portfolio_id"), "available": avail},
        )
        r_pm_priv = client.get(
            "/api/data/v1/portfolio/meta",
            params={"as_of": now, "portfolio_id": "user_private_probe"},
            headers=VIEWER_HDR,
        )
        check(
            "viewer /portfolio/meta?portfolio_id=user_private_probe -> 403",
            r_pm_priv.status_code == 403,
            r_pm_priv.status_code,
        )

        # (i) Idle steady-state latency probe: 3 warm-up + 20 timed calls BEFORE mutating pipeline run
        for _ in range(3):
            client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
        times_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            r_lat = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
            assert r_lat.status_code == 200
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = statistics.median(times_ms)
        p95 = sorted(times_ms)[int(0.95 * (len(times_ms) - 1))]
        EVIDENCE["compare_summary_latency_ms"] = {"p50": round(p50, 1), "p95": round(p95, 1), "n": len(times_ms)}
        check(f"compare/summary idle p95 {p95:.1f} ms < 200 ms", p95 < 200.0, f"p50={p50:.1f}ms p95={p95:.1f}ms")

        # (f) Operator boundary & 1-click DAG run
        r_op_v = client.post(
            "/api/control/v1/pipeline/run", json={"modules": ["allocator"], "refresh": False}, headers=VIEWER_HDR
        )
        check("viewer POST /pipeline/run -> 401", r_op_v.status_code == 401, r_op_v.status_code)

        r_op_a = client.post(
            "/api/control/v1/pipeline/run", json={"modules": ["allocator"], "refresh": False}, headers=ADMIN_HDR
        )
        pipe_id = r_op_a.json().get("pipeline_id") if r_op_a.status_code == 202 else None
        final_status = None
        if pipe_id:
            deadline = time.monotonic() + 300.0
            while time.monotonic() < deadline:
                r_st = client.get(f"/api/control/v1/pipeline/{pipe_id}")
                st = r_st.json() if r_st.status_code == 200 else {}
                final_status = st.get("status")
                if final_status and final_status != "running":
                    break
                time.sleep(1.0)
        check(
            "admin POST /pipeline/run allocator -> 202 -> succeeded",
            r_op_a.status_code == 202 and final_status == "succeeded",
            {"pipe_id": pipe_id, "status": final_status},
        )

    passed = sum(1 for r in RESULTS if r["ok"])
    total = len(RESULTS)
    EVIDENCE["summary"] = {"passed": passed, "total": total, "all_passed": passed == total}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(EVIDENCE, indent=2), encoding="utf-8")
    print(f"\nM8.5 Gate G13 Summary: {passed}/{total} PASS -> {OUT_JSON.relative_to(ROOT)}")
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
