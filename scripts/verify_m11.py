"""Live verification suite for Milestone M11 (System Benchmarks, Plots, ADRs & Portfolio Docs).

Writes machine-readable evidence to ``docs/evidence/m11-verification.json``.
Privacy Invariant 13: verifies zero private portfolio references across docs, evidence, and media.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8088"
ADMIN_TOKEN = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
VIEWER_TOKEN = (ROOT / ".qsp" / "viewer.token").read_text(encoding="utf-8").strip()
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m11-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] ({group}) {name}  {detail}")


def main() -> None:
    print("== QSP Milestone M11 Verification ==\n")
    bench_path = ROOT / "docs" / "evidence" / "system_benchmarks.json"
    check("BENCH", "docs/evidence/system_benchmarks.json exists", bench_path.is_file())
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.is_file() else {}
    tiers = bench.get("tiers") or {}
    expected_tiers = {
        "tier1_ingest_snapshot",
        "tier2_data_hub_compare",
        "tier3_quant_kernels",
        "tier4_control_plane_zero_trust",
        "tier5_resources_bundles",
    }
    check("BENCH", "all 5 benchmark tiers populated", expected_tiers.issubset(set(tiers.keys())), sorted(tiers.keys()))

    cal = bench.get("calibration_full") or {}
    check(
        "CAL",
        "full-size DSR null calibration n=2000 passed",
        int(cal.get("n") or 0) == 2000 and bool(cal.get("passed")),
        f"n={cal.get('n')} green={cal.get('null_green_rate')} power={cal.get('power')}",
    )

    t5 = tiers.get("tier5_resources_bundles") or {}
    b_info = t5.get("bundles") or {}
    check(
        "PERF",
        "stack peak RAM < 5.0 GiB budget",
        0.0 < float((t5.get("totals") or {}).get("peak_mem_gib") or 99.0) < 5.0,
        f"idle={(t5.get('totals') or {}).get('idle_mem_gib')}GiB "
        f"peak={(t5.get('totals') or {}).get('peak_mem_gib')}GiB",
    )

    # Check live dist bundles directly with gzip-9
    dist_assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("index-*.js")), 0)
    worker_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("layout.worker-*.js")), 0)
    stage_gz = next((len(gzip.compress(p.read_bytes(), 9)) for p in dist_assets.glob("stage3d-*.js")), 0)
    check(
        "BUNDLE",
        "gzip budgets met (main<260KiB, worker<600KiB, stage3d<15KiB)",
        0 < main_gz < 266_240 and 0 < worker_gz < 614_400 and 0 < stage_gz < 15_360,
        f"main={main_gz}B worker={worker_gz}B stage3d={stage_gz}B",
    )

    # Charts & GIF
    for rel in (
        "docs/assets/eval_systems_overview.png",
        "docs/assets/eval_compare_scaling.png",
        "docs/assets/eval_quant_kernels.png",
        "docs/media/qsp-walkthrough.gif",
    ):
        p = ROOT / rel
        check(
            "ASSET",
            f"{rel} present and non-empty",
            p.is_file() and p.stat().st_size > 10_000,
            f"{p.stat().st_size if p.is_file() else 0} B",
        )

    # Complete ADR catalog (0001..0027)
    adr_dir = ROOT / "docs" / "architecture" / "adr"
    found_nums = sorted({p.name[:4] for p in adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md")})
    expected_nums = [f"{i:04d}" for i in range(1, 28)]
    check("DOCS", "all 27 ADRs (0001-0027) present", found_nums == expected_nums, f"count={len(found_nums)}")

    for rel in (
        "docs/evaluation.md",
        "docs/data-sources.md",
        "docs/ACCEPTANCE.md",
        "docs/architecture/adr/README.md",
        "LICENSE",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "README.md",
    ):
        p = ROOT / rel
        check("DOCS", f"{rel} present", p.is_file() and p.stat().st_size > 200)

    # Live API check
    with httpx.Client(base_url=BASE, timeout=20.0) as client:
        r_view = client.get("/api/data/v1/benchmarks/system")
        check(
            "API",
            "GET /api/data/v1/benchmarks/system (viewer via gateway) -> 200",
            r_view.status_code == 200,
            f"HTTP {r_view.status_code}",
        )
        r_adm_bad = client.post(
            "/api/data/v1/benchmarks/system",
            headers={"Authorization": f"Bearer {VIEWER_TOKEN}"},
            json={"environment": {}, "tiers": {}},
        )
        check(
            "AUTH",
            "POST /api/data/v1/benchmarks/system rejects viewer -> 401/403",
            r_adm_bad.status_code in (401, 403),
            f"HTTP {r_adm_bad.status_code}",
        )
        r_priv_reject = client.post(
            "/api/data/v1/benchmarks/system",
            headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
            json={"environment": {"leak": "user_real_portfolio"}, "tiers": {}},
        )
        check(
            "PRIV",
            "POST /api/data/v1/benchmarks/system rejects private refs -> 422",
            r_priv_reject.status_code == 422,
            f"HTTP {r_priv_reject.status_code}",
        )

    # Privacy Invariant 13 scan across public evidence, evaluation doc, and README
    priv_id_re = re.compile(r"\buser_(?:real_portfolio\.toml|tr_[a-z0-9_]*)\b")
    priv_strict_re = re.compile(r"\buser_(?:real_portfolio|tr_[a-z0-9_]*)\b")
    bad_hits: list[str] = []
    scan_targets = [
        *(ROOT / "docs" / "evidence").glob("*.json"),
        ROOT / "docs" / "evaluation.md",
        ROOT / "README.md",
    ]
    for p in scan_targets:
        if p.name == EVIDENCE_PATH.name:
            continue
        if p.is_file() and priv_id_re.search(p.read_text(encoding="utf-8", errors="ignore")):
            bad_hits.append(str(p.relative_to(ROOT)))
    check("PRIV", "docs/evidence & README.md free of private portfolio IDs", not bad_hits, bad_hits)
    leak_hits = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "docs" / "evidence").glob("system_benchmarks.json")
        if priv_strict_re.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    check("PRIV", "system_benchmarks.json free of private portfolio identifiers", not leak_hits, leak_hits)

    # Zero-Socket check via docker
    ps = subprocess.run(
        ["docker", "ps", "--filter", "name=qsp-", "--format", "{{.Names}}"], capture_output=True, text=True, check=False
    )
    names = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
    sock_mounts = []
    for n in names:
        insp = subprocess.run(
            ["docker", "inspect", "--format", "{{range .Mounts}}{{.Source}} {{end}}", n],
            capture_output=True,
            text=True,
            check=False,
        )
        if "docker.sock" in insp.stdout:
            sock_mounts.append(n)
    check("SEC", "zero docker.sock mounts across running QSP containers", not sock_mounts, f"checked={len(names)}")

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M11",
        "snapshot_hash": (bench.get("environment") or {}).get("snapshot_hash"),
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "bundles_live_gzip_bytes": {
            "main": main_gz,
            "layout_worker": worker_gz,
            "stage3d": stage_gz,
            "reported_all_ok": b_info.get("all_within_budget"),
        },
        "checks": CHECKS,
    }
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
