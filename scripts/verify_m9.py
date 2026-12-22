"""Milestone M9 live verification & Gate G6 audit script.

Verifies:
1. Warm steady-state /api/data/v1/compare/summary latency (p95 < 200 ms) BEFORE mutating checks.
2. Container hardening for qsp-rnd-alpha-lab and qsp-rnd-sandbox (network_mode: none + live socket failures).
3. Control-plane lease, zone, conformance, isolation probes, and read_ceiling on rnd-alpha-lab.
4. Server-enforced hold-out token barrier (403 holdout_protected) across all data-hub endpoints.
5. Auth boundary on POST /api/modules/rnd-alpha-lab/v1/experiments (viewer/unauth rejected).
6. Full offline mock:// experiment exercising all 6 Red-Team/funnel outcomes + trial-ledger integrity + audit/reads.
7. End-to-end `qsp module promote <id> --yes` (auto-backtest incl. hold-out, n_trials >= 9, holdout_budget >= 1)
   with clean teardown (removing promoted temp strategy dir and keeping one fresh staged candidate in _staged/).
8. Prometheus scraping of qsp_rnd_* metrics and Grafana qsp-rnd dashboard HTTP 200.
9. Privacy Invariant 13 audit.

Writes machine-readable evidence to ``docs/evidence/m9-verification.json``.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8088"
OUT_JSON = ROOT / "docs" / "evidence" / "m9-verification.json"

ADMIN_TOK = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
VIEWER_TOK = (ROOT / ".qsp" / "viewer.token").read_text(encoding="utf-8").strip()
GRAFANA_PW = (ROOT / ".qsp" / "grafana.password").read_text(encoding="utf-8").strip()
ADMIN_HDR = {"Authorization": f"Bearer {ADMIN_TOK}"}
VIEWER_HDR = {"Authorization": f"Bearer {VIEWER_TOK}"}

RESULTS: list[dict[str, Any]] = []
EVIDENCE: dict[str, Any] = {"milestone": "M9", "gate": "G6", "checks": RESULTS}


def check(name: str, ok: bool, detail: Any = None) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f" :: {detail}" if detail is not None else ""))
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})


def _docker(*args: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _inspect(name: str) -> dict[str, Any]:
    p = _docker("inspect", name)
    if p.returncode != 0:
        raise RuntimeError(f"docker inspect {name} failed: {p.stderr}")
    return json.loads(p.stdout)[0]


def _check_hardening(info: dict[str, Any], label: str) -> dict[str, Any]:
    cfg = info.get("Config") or {}
    hc = info.get("HostConfig") or {}
    env_map = dict(item.split("=", 1) for item in (cfg.get("Env") or []) if "=" in item)
    mounts = [m.get("Source", "") for m in (info.get("Mounts") or [])]
    details = {
        "user": cfg.get("User"),
        "readonly_rootfs": bool(hc.get("ReadonlyRootfs")),
        "cap_drop": hc.get("CapDrop") or [],
        "security_opt": hc.get("SecurityOpt") or [],
        "omp": env_map.get("OMP_NUM_THREADS"),
        "openblas": env_map.get("OPENBLAS_NUM_THREADS"),
        "mkl": env_map.get("MKL_NUM_THREADS"),
        "docker_sock": any("docker.sock" in s for s in mounts),
        "network_mode": hc.get("NetworkMode"),
    }
    ok = (
        details["user"] == "10001:10001"
        and details["readonly_rootfs"] is True
        and "ALL" in details["cap_drop"]
        and any("no-new-privileges" in str(o) for o in details["security_opt"])
        and details["omp"] == "1"
        and details["openblas"] == "1"
        and details["mkl"] == "1"
        and not details["docker_sock"]
    )
    check(f"hardening {label}", ok, details)
    return details


def _probe_holdout_barrier() -> None:
    """Register a transient rnd lease on qsp_compute, verify 403 holdout_protected across endpoints, unregister."""
    script = r"""
import json, httpx
cp = "http://control-plane:8000"
dh = "http://data-hub:8000"
manifest = {
    "module_id": "rnd-holdout-probe",
    "kind": "rnd",
    "version": "0.1.0",
    "contract": "1.3",
    "capabilities_required": ["equities.us.ohlcv"],
    "capabilities_provided": ["rnd.trials"],
    "endpoints": {"health": "/health", "manifest": "/manifest", "metrics": "/metrics"},
    "ui": {"label": "Probe", "color": "#a855f7"},
}
r = httpx.post(f"{cp}/v1/register", json={"manifest": manifest, "instance_id": "probe-1"}, timeout=10.0)
r.raise_for_status()
reg = r.json()
lid, tok, ceiling = reg["lease_id"], reg["lease_token"], reg.get("read_ceiling")
hdr = {"Authorization": f"Bearer {tok}"}
results = {"read_ceiling": ceiling, "checks": {}}
try:
    tests = [
        ("dataset_post_cutoff", f"{dh}/v1/datasets/equities.us.ohlcv", {"as_of": "2026-06-15T00:00:00Z"}),
        ("compare_summary_post", f"{dh}/v1/compare/summary", {"as_of": "2026-06-15T00:00:00Z"}),
        ("charts_ts_post", f"{dh}/v1/charts/timeseries", {"as_of": "2026-06-15T00:00:00Z"}),
        ("eval_post", f"{dh}/v1/evaluation/strat-trend-carry", {"as_of": "2026-06-15T00:00:00Z"}),
        ("runs_unbounded", f"{dh}/v1/runs", {}),
    ]
    for name, url, params in tests:
        resp = httpx.get(url, params=params, headers=hdr, timeout=15.0)
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        err = (body.get("detail") or {}).get("error") if isinstance(body.get("detail"), dict) else None
        results["checks"][name] = {"status": resp.status_code, "error": err}
    ok_resp = httpx.get(
        f"{dh}/v1/datasets/equities.us.ohlcv",
        params={"as_of": "2026-03-31T00:00:00Z", "limit": "5"},
        headers=hdr,
        timeout=30.0,
    )
    results["checks"]["dataset_at_cutoff"] = {"status": ok_resp.status_code}
finally:
    httpx.post(f"{cp}/v1/unregister", json={"lease_id": lid}, timeout=10.0)
print("HOLDOUT_PROBE=" + json.dumps(results))
"""
    p = _docker(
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
        timeout=90.0,
    )
    line = next((ln for ln in p.stdout.splitlines() if ln.startswith("HOLDOUT_PROBE=")), None)
    if p.returncode != 0 or line is None:
        check("hold-out token barrier live probe", False, {"rc": p.returncode, "err": p.stderr[-400:]})
        return
    res = json.loads(line.split("=", 1)[1])
    ch = res["checks"]
    all_403 = all(
        ch[k]["status"] == 403 and ch[k]["error"] == "holdout_protected"
        for k in ("dataset_post_cutoff", "compare_summary_post", "charts_ts_post", "eval_post", "runs_unbounded")
    )
    at_ok = ch["dataset_at_cutoff"]["status"] == 200
    check(
        "hold-out barrier: all post-cutoff & unbounded reads -> 403 holdout_protected",
        all_403 and at_ok and str(res.get("read_ceiling", "")).startswith("2026-03-31T00:00:00"),
        res,
    )


def main() -> None:
    print("=== M9 Gate G6 Live Verification ===")
    with httpx.Client(base_url=BASE, timeout=180.0) as client:
        # 1. Steady-state latency FIRST (before any mutating experiment or hot-plug)
        warm = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
        check("warm-up GET /compare/summary 200", warm.status_code == 200, warm.status_code)
        samples_ms: list[float] = []
        for _ in range(20):
            t0 = time.perf_counter()
            r = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
            dt = (time.perf_counter() - t0) * 1000.0
            if r.status_code == 200:
                samples_ms.append(dt)
        p50 = round(statistics.median(samples_ms), 1) if samples_ms else -1
        p95 = round(sorted(samples_ms)[max(0, int(len(samples_ms) * 0.95) - 1)], 1) if samples_ms else -1
        EVIDENCE["latency_compare_summary_ms"] = {"p50": p50, "p95": p95, "n": len(samples_ms)}
        check(f"idle /compare/summary p95 {p95} ms < 200 ms (p50={p50} ms)", 0 < p95 < 200.0, {"p50": p50, "p95": p95})

        # 2. Container hardening & networkless sandbox
        lab_info = _inspect("qsp-rnd-alpha-lab")
        sb_info = _inspect("qsp-rnd-sandbox")
        _check_hardening(lab_info, "qsp-rnd-alpha-lab")
        sb_details = _check_hardening(sb_info, "qsp-rnd-sandbox")
        lab_nets = sorted((lab_info.get("NetworkSettings", {}).get("Networks") or {}).keys())
        sb_nets = sorted((sb_info.get("NetworkSettings", {}).get("Networks") or {}).keys())
        check(
            "qsp-rnd-alpha-lab on qsp_compute + qsp_egress ONLY (no qsp_ingest)",
            set(lab_nets) == {"qsp_compute", "qsp_egress"},
            lab_nets,
        )
        check(
            "qsp-rnd-sandbox network_mode=none and zero attached networks",
            sb_details["network_mode"] == "none" and sb_nets in ([], ["none"]),
            {"network_mode": sb_details["network_mode"], "networks": sb_nets},
        )
        probe_sb = _docker(
            "exec",
            "qsp-rnd-sandbox",
            "python",
            "-c",
            (
                "import json, socket\n"
                "def t(h, p):\n"
                "    try:\n"
                "        socket.create_connection((h, p), timeout=1.5).close()\n"
                "        return True\n"
                "    except Exception:\n"
                "        return False\n"
                "print(json.dumps({'data_hub': t('data-hub', 8000), 'control': t('control-plane', 8000), "
                "'internet': t('1.1.1.1', 443)}))"
            ),
        )
        sb_net_res = json.loads(probe_sb.stdout.strip().splitlines()[-1]) if probe_sb.returncode == 0 else {}
        check(
            "qsp-rnd-sandbox live socket probes blocked (data-hub, control-plane, 1.1.1.1)",
            probe_sb.returncode == 0 and not any(sb_net_res.values()),
            sb_net_res,
        )

        # 3. Control-plane lease, zone, isolation, conformance, read_ceiling
        topo = client.get("/api/control/v1/topology").json()
        rnd_mod = next((m for m in topo.get("modules", []) if m.get("module_id") == "rnd-alpha-lab"), None)
        check(
            "topology: rnd-alpha-lab registered on qsp_compute with read_ceiling=2026-03-31",
            rnd_mod is not None
            and rnd_mod["topology"]["observed_zone"] == "qsp_compute"
            and rnd_mod["topology"]["zone_ok"] is True
            and rnd_mod["conformance"]["status"] == "passed"
            and rnd_mod["isolation"]["status"] == "green"
            and str(rnd_mod.get("read_ceiling") or "").startswith("2026-03-31T00:00:00"),
            {
                "zone": rnd_mod["topology"]["observed_zone"] if rnd_mod else None,
                "read_ceiling": rnd_mod.get("read_ceiling") if rnd_mod else None,
                "isolation": rnd_mod["isolation"]["status"] if rnd_mod else None,
                "conformance": rnd_mod["conformance"]["status"] if rnd_mod else None,
            },
        )

        # 4. Server-enforced hold-out token barrier (403 holdout_protected)
        _probe_holdout_barrier()

        # 5. Auth boundary on POST /api/modules/rnd-alpha-lab/v1/experiments
        r_noauth = client.post("/api/modules/rnd-alpha-lab/v1/experiments", json={"max_attempts": 1})
        r_viewer = client.post(
            "/api/modules/rnd-alpha-lab/v1/experiments", headers=VIEWER_HDR, json={"max_attempts": 1}
        )
        check(
            "POST /v1/experiments blocks unauthenticated (401) and viewer (403)",
            r_noauth.status_code == 401 and r_viewer.status_code == 403,
            {"unauth": r_noauth.status_code, "viewer": r_viewer.status_code},
        )

        # 6. Full offline mock:// experiment (all 9 catalog items incl. Red-Team suite)
        r_exp = client.post(
            "/api/modules/rnd-alpha-lab/v1/experiments",
            params={"wait": "true"},
            headers=ADMIN_HDR,
            json={"max_attempts": 9, "cost_bps": 10.0},
        )
        exp = r_exp.json() if r_exp.status_code in (200, 202) else {}
        counts = exp.get("counts") or {}
        expected_counts = {
            "rejected_ast": 3,
            "timeout": 1,
            "rejected_sandbox": 1,
            "lookahead": 1,
            "below_bar": 2,
            "staged": 1,
        }
        check(
            "mock:// experiment completes with all 6 exact Red-Team & funnel outcomes",
            exp.get("status") == "succeeded" and exp.get("n_attempts") == 9 and counts == expected_counts,
            {
                "status": exp.get("status"),
                "counts": counts,
                "error": exp.get("error"),
                "elapsed_s": exp.get("elapsed_s"),
            },
        )
        EVIDENCE["experiment"] = {
            "experiment_id": exp.get("experiment_id"),
            "n_attempts": exp.get("n_attempts"),
            "counts": counts,
            "var_sr_period": exp.get("var_sr_period"),
            "staged": exp.get("staged"),
        }

        # Verify audit/reads proves rnd-alpha-lab never read past 2026-03-31
        audit = client.get("/api/data/v1/audit/reads", headers=ADMIN_HDR).json()
        rnd_audit = audit.get("rnd-alpha-lab") or {}
        max_as_of = str(rnd_audit.get("max_as_of") or "")
        check(
            "audit/reads proves rnd-alpha-lab max_as_of <= 2026-03-31T00:00:00Z",
            bool(max_as_of) and max_as_of <= "2026-03-31T00:00:00Z",
            rnd_audit,
        )

        # Verify TrialLedger integrity & staged package manifest.trials == 9
        rnd_sum = client.get("/api/data/v1/rnd/summary", headers=VIEWER_HDR).json()
        led = rnd_sum.get("ledger") or {}
        check(
            "rnd-alpha-lab TrialLedger intact with N >= 9",
            led.get("intact") is True and int(led.get("n_trials") or 0) >= 9,
            led,
        )

        staged_list = exp.get("staged") or []
        staged_id = staged_list[0]["module_id"] if staged_list else ""
        staged_dir = ROOT / "modules" / "strategies" / "_staged" / staged_id
        manifest_ok = False
        if staged_id and (staged_dir / "module.manifest.json").is_file():
            sman = json.loads((staged_dir / "module.manifest.json").read_text(encoding="utf-8"))
            manifest_ok = sman.get("trials") == 9 and (sman.get("lineage") or {}).get("experiment_id") == exp.get(
                "experiment_id"
            )
        check("staged strategy package written with manifest.trials == 9 & lineage", manifest_ok, staged_id)

        # 7. End-to-end `qsp module promote <id> --yes`, verify hold-out eval & n_trials >= 9, then clean teardown
        if staged_id and manifest_ok:
            env = {**os.environ, "PYTHONUTF8": "1"}
            p_prom = subprocess.run(
                ["uv", "run", "qsp", "module", "promote", staged_id, "--yes"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            check(
                f"qsp module promote {staged_id} --yes succeeded",
                p_prom.returncode == 0,
                (p_prom.stdout + "\n" + p_prom.stderr)[-350:],
            )
            # Wait up to 90s for scheduler auto-backtest commit on full snapshot (incl. hold-out)
            promoted_row = None
            deadline = time.monotonic() + 90.0
            while time.monotonic() < deadline:
                rs = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
                if rs.status_code == 200:
                    for row in rs.json().get("strategies", []):
                        if row.get("module_id") == staged_id:
                            promoted_row = row
                            break
                if promoted_row is not None:
                    break
                time.sleep(2.0)
            check(
                f"promoted {staged_id} auto-backtested with n_trials >= 9",
                promoted_row is not None and int(promoted_row.get("n_trials") or 0) >= 9,
                {
                    "n_trials": promoted_row.get("n_trials") if promoted_row else None,
                    "sharpe": promoted_row.get("sharpe") if promoted_row else None,
                    "dsr": promoted_row.get("dsr") if promoted_row else None,
                },
            )
            rnd_sum_after = client.get("/api/data/v1/rnd/summary", headers=VIEWER_HDR).json()
            hb = rnd_sum_after.get("holdout_budget") or {}
            check(
                "holdout_budget.promoted_runs incremented (>= 1)",
                int(hb.get("promoted_runs") or 0) >= 1,
                {"promoted_runs": hb.get("promoted_runs")},
            )
            # Clean teardown: remove temporary promoted module and repopulate _staged/ for UI audit.
            subprocess.run(
                ["uv", "run", "qsp", "module", "remove", staged_id],
                cwd=ROOT,
                env=env,
                capture_output=True,
                timeout=90,
                check=False,
            )
            promoted_dir = ROOT / "modules" / "strategies" / staged_id
            if promoted_dir.exists():
                shutil.rmtree(promoted_dir, ignore_errors=True)
            # Repopulate _staged/ cleanly for the live #/data UI audit
            client.post(
                "/api/modules/rnd-alpha-lab/v1/experiments",
                params={"wait": "true"},
                headers=ADMIN_HDR,
                json={"max_attempts": 9, "cost_bps": 10.0},
            )

        # 8. Observability: Prometheus qsp_rnd_* metrics & Grafana qsp-rnd dashboard
        p_prom_q = _docker(
            "exec",
            "qsp-obs-prometheus",
            "wget",
            "-q",
            "-O",
            "-",
            "http://127.0.0.1:9090/api/v1/query?query=qsp_rnd_trials_total",
        )
        prom_ok = p_prom_q.returncode == 0 and "rnd-alpha-lab" in p_prom_q.stdout
        check("Prometheus scrapes qsp_rnd_trials_total from rnd-alpha-lab", prom_ok, p_prom_q.stdout[:200])

        p_graf = _docker(
            "exec",
            "qsp-grafana-observability",
            "wget",
            "-q",
            "-O",
            "-",
            "--header",
            f"Authorization: Basic {__import__('base64').b64encode(f'admin:{GRAFANA_PW}'.encode()).decode()}",
            "http://127.0.0.1:8080/api/dashboards/uid/qsp-rnd",
        )
        graf_ok = p_graf.returncode == 0 and "qsp-rnd" in p_graf.stdout
        check("Grafana serves qsp-rnd dashboard", graf_ok, p_graf.stdout[:120] if not graf_ok else "uid=qsp-rnd OK")

        # 9. Privacy Invariant 13 check across R&D endpoints
        rnd_txt = json.dumps(client.get("/api/data/v1/rnd/summary", headers=VIEWER_HDR).json())
        check("Privacy Invariant 13: zero user_real_portfolio in rnd summary", "user_real_portfolio" not in rnd_txt)

    passed = sum(1 for r in RESULTS if r["ok"])
    failed = len(RESULTS) - passed
    EVIDENCE["summary"] = {"passed": passed, "failed": failed, "total": len(RESULTS)}
    EVIDENCE["generated_at"] = datetime.now(UTC).isoformat()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(EVIDENCE, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== M9 Gate G6: {passed}/{len(RESULTS)} PASS (saved {OUT_JSON.relative_to(ROOT)}) ===")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
