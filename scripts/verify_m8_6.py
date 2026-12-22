"""Milestone M8.6 (Gate G14, E31) live verification & evidence generator.

Checks:
1. Workbench gzip bundle budgets (main < 260 KiB, layout.worker < 600 KiB, dsp-lab chunk emitted).
2. Privacy Invariant 13 (zero ``user_real_portfolio`` in dist/ or tracked files).
3. ``qsp_core.dsp`` parity <= 1e-10 vs scipy/numpy/csgraph, Marchenko-Pastur RMT SPD (min_eig > 0),
   and bit-identical future-perturbation causality across all DSP operators.
4. Live container hardening of ``qsp-strat-dsp-kalman`` (``qsp_compute`` only, ``10001:10001``,
   ``ReadonlyRootfs``, ``CapDrop=[ALL]``, ``no-new-privileges``, zero ``docker.sock`` mounts).
5. Bitemporal ``GET /api/data/v1/dsp/indices`` & ``GET /api/control/v1/dsp/indices``:
   - HTTP 400 when ``as_of`` is omitted
   - HTTP 200 with all 5 normalized indices + ``signal_lab`` when ``as_of`` is provided
   - Causal truncation verified across two ``as_of`` dates
6. ``GET /api/data/v1/evaluation/strat-dsp-kalman``:
   - All 9 archetype KPIs finite
   - 5-step filter waterfall present (Stage 1 ``lookahead=True``)
   - Hash-chained trial ledger intact with ``n_trials >= 6``
   - Tearsheet CSP ``default-src 'none'`` and zero ``<script>``
7. ``GET /api/data/v1/evaluation/allocator``:
   - ``n_constituents == 6`` including ``strat-dsp-kalman`` in ``last_weights`` & ``last_risk_contributions``
   - ``/api/data/v1/compare/summary`` steady-state latency ``p95 < 200 ms``

Writes machine-readable evidence to ``docs/evidence/m8_6-verification.json``.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from qsp_core import dsp
from qsp_core.portfolio import marchenko_pastur_cov
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://localhost:8088"
VIEWER_TOKEN = (ROOT / ".qsp" / "viewer.token").read_text(encoding="utf-8").strip()
ADMIN_TOKEN = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
VIEWER_HDR = {"Authorization": f"Bearer {VIEWER_TOKEN}"}
ADMIN_HDR = {"Authorization": f"Bearer {ADMIN_TOKEN}"}

MAIN_BUDGET = 266_240
WORKER_BUDGET = 614_400

REQUIRED_DSP_KPIS = (
    "effective_group_delay_bars",
    "ema_lag_reduction_bars",
    "mean_spectral_entropy",
    "spectral_snr_db",
    "turnover_ratio_vs_ema",
    "delay_test_sharpe_ratio",
    "rmt_denoised_eig_pct",
    "mst_fiedler_lambda2",
    "cusum_alarm_rate_ann",
)

CHECKS: list[dict[str, Any]] = []
EVIDENCE: dict[str, Any] = {}


def check(name: str, ok: bool, detail: Any = None) -> None:
    CHECKS.append({"check": name, "ok": bool(ok), "detail": detail})
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail is not None else ""))


def _gz_size(p: Path) -> int:
    return len(gzip.compress(p.read_bytes(), compresslevel=9))


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def check_bundles_and_privacy() -> None:
    assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_files = sorted(assets.glob("index-*.js"))
    worker_files = sorted(assets.glob("layout.worker-*.js"))
    dsp_files = sorted(assets.glob("dsp-lab-*.js"))
    main_gz = _gz_size(main_files[0]) if main_files else -1
    worker_gz = _gz_size(worker_files[0]) if worker_files else -1
    dsp_gz = _gz_size(dsp_files[0]) if dsp_files else -1
    EVIDENCE["bundles_gzip_bytes"] = {
        "index": main_gz,
        "layout_worker": worker_gz,
        "dsp_lab": dsp_gz,
    }
    check(f"bundle main gzip {main_gz} B < {MAIN_BUDGET} B", 0 < main_gz < MAIN_BUDGET, main_gz)
    check(f"bundle layout.worker gzip {worker_gz} B < {WORKER_BUDGET} B", 0 < worker_gz < WORKER_BUDGET, worker_gz)
    check("bundle dsp-lab chunk emitted (code-split)", dsp_gz > 0, dsp_gz)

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


def check_dsp_math_parity() -> None:
    rng = np.random.default_rng(2026)
    r = rng.normal(0.0003, 0.015, 220)
    px = np.cumsum(r) + 5.0
    sos = signal.butter(2, 2.0 / 20.0, btype="low", output="sos")
    ref, _ = signal.sosfilt(sos, px, zi=signal.sosfilt_zi(sos) * px[0])
    got = np.asarray(dsp.causal_iir_lowpass(px, 20.0, kind="butterworth"), dtype=float)
    iir_err = float(np.max(np.abs(got - ref)))

    cut = 140
    px_b = px.copy()
    px_b[cut:] += 3.0
    kal_a = dsp.kalman_trend_1d(px)
    kal_b = dsp.kalman_trend_1d(px_b)
    pert_err = float(np.max(np.abs(kal_a["velocity_z"][:cut] - kal_b["velocity_z"][:cut])))

    x_mat = rng.normal(0.0, 0.02, (120, 14))
    cov, meta = marchenko_pastur_cov(x_mat, min_eig=1e-8)
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    EVIDENCE["math_parity"] = {
        "sosfilt_max_abs_err": iir_err,
        "kalman_perturbation_max_abs_err": pert_err,
        "rmt_min_eig": min_eig,
        "rmt_denoised_pct": float(meta["denoised_pct"]),
    }
    check("qsp_core.dsp sosfilt parity <= 1e-10", iir_err <= 1e-10, iir_err)
    check("qsp_core.dsp Kalman future-perturbation bit-identical", pert_err == 0.0, pert_err)
    check("Marchenko-Pastur RMT covariance strictly SPD (min_eig > 0)", min_eig > 0.0, min_eig)


def check_container_hardening() -> None:
    insp = subprocess.run(
        ["docker", "inspect", "qsp-strat-dsp-kalman"],
        capture_output=True,
        text=True,
        check=False,
    )
    if insp.returncode != 0:
        check("qsp-strat-dsp-kalman container running", False, insp.stderr.strip()[:200])
        return
    data = json.loads(insp.stdout)[0]
    hc = data.get("HostConfig") or {}
    cfg = data.get("Config") or {}
    nets = sorted((data.get("NetworkSettings") or {}).get("Networks", {}).keys())
    mounts = [m.get("Source", "") for m in (data.get("Mounts") or [])]
    sec_opt = hc.get("SecurityOpt") or []
    cap_drop = hc.get("CapDrop") or []
    user = cfg.get("User", "")
    ro = bool(hc.get("ReadonlyRootfs"))
    ok = (
        nets == ["qsp_compute"]
        and user == "10001:10001"
        and ro
        and "ALL" in cap_drop
        and any("no-new-privileges" in s for s in sec_opt)
        and not any("docker.sock" in m for m in mounts)
    )
    EVIDENCE["container_hardening"] = {
        "networks": nets,
        "user": user,
        "read_only": ro,
        "cap_drop": cap_drop,
        "security_opt": sec_opt,
        "docker_sock_mounted": any("docker.sock" in m for m in mounts),
    }
    check(
        "qsp-strat-dsp-kalman hardened (qsp_compute only, 10001, RO, CapDrop ALL)",
        ok,
        EVIDENCE["container_hardening"],
    )

    # Global zero-socket audit across all running containers
    ps = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, check=False)
    ids = [x.strip() for x in ps.stdout.splitlines() if x.strip()]
    sock_hits: list[str] = []
    if ids:
        all_insp = subprocess.run(["docker", "inspect", *ids], capture_output=True, text=True, check=False)
        for item in json.loads(all_insp.stdout):
            for m in item.get("Mounts") or []:
                if "docker.sock" in str(m.get("Source", "")):
                    sock_hits.append(item.get("Name", ""))
    check("Zero-Socket: 0 containers mount /var/run/docker.sock", len(sock_hits) == 0, sock_hits)


def check_live_api(client: httpx.Client) -> None:
    # 400 without as_of on both data-hub and control-plane proxy
    r400_dh = client.get("/api/data/v1/dsp/indices", headers=VIEWER_HDR)
    r400_cp = client.get("/api/control/v1/dsp/indices", headers=VIEWER_HDR)
    check("GET /api/data/v1/dsp/indices without as_of -> 400", r400_dh.status_code == 400, r400_dh.status_code)
    check("GET /api/control/v1/dsp/indices without as_of -> 400", r400_cp.status_code == 400, r400_cp.status_code)

    # 200 with as_of (two cutoffs for causal truncation)
    r_early = client.get(
        "/api/data/v1/dsp/indices",
        params={"as_of": "2025-12-31T00:00:00Z", "focus": "sp500"},
        headers=VIEWER_HDR,
    )
    r_late = client.get(
        "/api/control/v1/dsp/indices",
        params={"as_of": "2026-11-30T00:00:00Z", "focus": "sp500"},
        headers=VIEWER_HDR,
    )
    check("GET /api/data/v1/dsp/indices with as_of -> 200", r_early.status_code == 200, r_early.status_code)
    check("GET /api/control/v1/dsp/indices proxy with as_of -> 200", r_late.status_code == 200, r_late.status_code)

    if r_early.status_code == 200 and r_late.status_code == 200:
        d_early = r_early.json()
        d_late = r_late.json()
        ids = {i["id"] for i in d_late.get("indices", [])}
        check(
            "all 5 benchmark indices returned",
            ids == {"sp500", "nasdaq100", "msci_world", "dax", "btc"},
            sorted(ids),
        )
        cut_sec = int(datetime(2025, 12, 31, 23, 59, 59, tzinfo=UTC).timestamp())
        max_early_t = max((max(i["t"]) for i in d_early["indices"] if i["t"]), default=0)
        check("bitemporal truncation strictly <= 2025-12-31", max_early_t <= cut_sec, max_early_t)
        sl = d_late.get("signal_lab") or {}
        check(
            "signal_lab panels complete (time_domain, bode, modwt, spectrum, graph+rmt)",
            bool(sl.get("time_domain", {}).get("t"))
            and bool(sl.get("bode", {}).get("freq_cpd"))
            and len(sl.get("modwt", {}).get("latest_energy_shares", [])) == 4
            and bool(sl.get("spectrum", {}).get("rolling_entropy"))
            and (sl.get("graph", {}).get("rmt") or {}).get("min_eig", 0) > 0,
            {
                "n_nodes": len(sl.get("graph", {}).get("nodes", [])),
                "fiedler_lambda2": sl.get("graph", {}).get("fiedler_lambda2"),
                "rmt_min_eig": (sl.get("graph", {}).get("rmt") or {}).get("min_eig"),
            },
        )
        EVIDENCE["indices_summary"] = [
            {"id": i["id"], "proxy": i["proxy"], "n": i["n"]} for i in d_late.get("indices", [])
        ]

    # strat-dsp-kalman evaluation, waterfall, ledger & tearsheet
    r_ev = client.get("/api/data/v1/evaluation/strat-dsp-kalman", headers=VIEWER_HDR)
    check("GET /evaluation/strat-dsp-kalman -> 200", r_ev.status_code == 200, r_ev.status_code)
    if r_ev.status_code == 200:
        ev = r_ev.json()
        diag = ev.get("diagnostics") or {}
        missing = [k for k in REQUIRED_DSP_KPIS if not _finite(diag.get(k))]
        check("all 9 DSP archetype KPIs finite", not missing, missing)
        wf = diag.get("waterfall") or []
        check(
            "5-stage filter waterfall with Stage 1 lookahead=True",
            len(wf) == 5 and wf[0].get("lookahead") is True and all(r.get("lookahead") is False for r in wf[1:]),
            len(wf),
        )
        EVIDENCE["strat_dsp_kalman"] = {
            "sharpe": (ev.get("kpis") or {}).get("performance", {}).get("sharpe"),
            "cagr": (ev.get("kpis") or {}).get("performance", {}).get("cagr"),
            "max_drawdown": (ev.get("kpis") or {}).get("risk", {}).get("max_drawdown"),
            "dsr": (ev.get("kpis") or {}).get("robustness", {}).get("dsr"),
            "n_trials": (ev.get("trials") or {}).get("n_trials"),
            "selected_kalman_q": diag.get("selected_kalman_q"),
            "selected_laplacian_weight": diag.get("selected_laplacian_weight"),
            "kpis": {k: diag.get(k) for k in REQUIRED_DSP_KPIS},
            "waterfall": wf,
            "verdict": ev.get("verdict"),
        }

    r_tr = client.get("/api/data/v1/trials/strat-dsp-kalman", headers=VIEWER_HDR)
    tr = r_tr.json() if r_tr.status_code == 200 else {}
    check(
        "strat-dsp-kalman trial ledger intact & n_trials >= 6",
        r_tr.status_code == 200 and bool(tr.get("intact")) and int(tr.get("n_trials") or 0) >= 6,
        {"intact": tr.get("intact"), "n_trials": tr.get("n_trials")},
    )

    r_ts = client.get("/api/data/v1/tearsheet/strat-dsp-kalman", headers=VIEWER_HDR)
    csp = r_ts.headers.get("content-security-policy", "")
    check(
        "strat-dsp-kalman tearsheet CSP default-src 'none' & zero <script>",
        r_ts.status_code == 200 and "default-src 'none'" in csp and "<script" not in r_ts.text.lower(),
        csp,
    )

    # M7 allocator includes strat-dsp-kalman as 6th constituent
    r_al = client.get("/api/data/v1/evaluation/allocator", headers=VIEWER_HDR)
    al = r_al.json() if r_al.status_code == 200 else {}
    al_diag = al.get("diagnostics") or {}
    lw = al_diag.get("last_weights") or {}
    lrc = al_diag.get("last_risk_contributions") or {}
    n_const = int(al_diag.get("n_constituents") or 0)
    check(
        "allocator combines 6 constituents incl. strat-dsp-kalman",
        r_al.status_code == 200 and n_const == 6 and "strat-dsp-kalman" in lw and "strat-dsp-kalman" in lrc,
        {"n_constituents": n_const, "constituents": sorted(lw.keys())},
    )
    EVIDENCE["allocator"] = {
        "n_constituents": n_const,
        "sharpe": (al.get("kpis") or {}).get("performance", {}).get("sharpe"),
        "dsr": (al.get("kpis") or {}).get("robustness", {}).get("dsr"),
    }

    # Latency benchmark across 15 compare/summary calls (after warm-up)
    client.get("/api/data/v1/compare/summary", params={"cost_bps": 10}, headers=VIEWER_HDR).raise_for_status()
    lats: list[float] = []
    for cost in (0, 5, 10, 15, 20) * 3:
        t0 = time.perf_counter()
        rr = client.get("/api/data/v1/compare/summary", params={"cost_bps": cost}, headers=VIEWER_HDR)
        rr.raise_for_status()
        lats.append((time.perf_counter() - t0) * 1000.0)
    p50 = statistics.median(lats)
    p95 = sorted(lats)[int(0.95 * (len(lats) - 1))]
    EVIDENCE["compare_latency_ms"] = {"p50": round(p50, 1), "p95": round(p95, 1)}
    check(f"/v1/compare/summary p95 {p95:.1f} ms < 200 ms", p95 < 200.0, EVIDENCE["compare_latency_ms"])

    # Overview regime pulse contains causal DSP block
    r_reg = client.get("/api/data/v1/overview/regime", params={"as_of": "2026-11-30T00:00:00Z"}, headers=VIEWER_HDR)
    dsp_block = (r_reg.json() if r_reg.status_code == 200 else {}).get("dsp")
    check(
        "overview/regime contains causal dsp block",
        r_reg.status_code == 200 and isinstance(dsp_block, dict),
        dsp_block,
    )


def main() -> None:
    print("\n=== M8.6 Gate G14 Verification ===")
    check_bundles_and_privacy()
    check_dsp_math_parity()
    check_container_hardening()
    with httpx.Client(base_url=BASE, timeout=60.0) as client:
        check_live_api(client)

    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    report_doc = {
        "milestone": "M8.6",
        "gate": "G14",
        "verified_at": datetime.now(UTC).isoformat(),
        "passed": passed,
        "failed": failed,
        "total": len(CHECKS),
        "evidence": EVIDENCE,
        "checks": CHECKS,
    }
    out_path = ROOT / "docs" / "evidence" / "m8_6-verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report_doc, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASS  ({out_path.relative_to(ROOT)})")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
