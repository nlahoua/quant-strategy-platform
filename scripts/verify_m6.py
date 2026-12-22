"""M6 acceptance: strat-garch-intraday (S3) estimator recovery, simulated gate, real Binance 5-min gate & latency.

    uv run python scripts/verify_m6.py

M6_EST   GARCH(1,1) parameter recovery on independent garch-regimes (seed=2026 + 3-seed mean check).
M6_CONF  Static conformance, runtime registration on qsp_compute only, isolation probes green.
M6_SIM   Simulated pipeline run, 9-trial intact TrialLedger, /v1/math-specs + /v1/evaluation KPIs,
         5-step waterfall, strict CSP tearsheet, time-travel as_of bit-identity, and p95 < 200 ms.
M6_LIVE  Real Binance 5-min evaluation (hybrid mode, keyless BTCUSDT/ETHUSDT) populating [LIVE] KPIs,
         then restoring platform cleanly to simulated mode.

Writes docs/evidence/m6-verification.json. Exit code 0 only if every check passes.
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

for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "qsp_cli" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "strategies" / "strat-garch-intraday" / "src"))

from garch_intraday import logic as s3_logic  # noqa: E402
from qsp_cli import conformance  # noqa: E402
from qsp_cli.config import Config  # noqa: E402

MOD = "strat-garch-intraday"
CFG = Config(ROOT)
BASE = f"http://127.0.0.1:{CFG.web_port}"
REQUIRED_SECTIONS = ("filtration", "estimators", "optimization", "execution_costs", "bias_decomposition")
REQUIRED_KPIS = (
    "qlike",
    "mse",
    "mz_r2",
    "dm_t_vs_ewma",
    "dm_t_vs_rolling",
    "convergence_rate",
    "trades_per_day",
    "mean_trade_gross_bps",
    "breakeven_cost_bps",
    "long_pnl_share",
    "short_pnl_share",
)
MAIN_BUDGET = 266_240
WORKER_BUDGET = 614_400

RESULTS: list[dict[str, Any]] = []


def check(gate: str, name: str, ok: bool, detail: Any = "") -> bool:
    RESULTS.append({"gate": gate, "check": name, "passed": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    extra = f"  ({detail})" if detail != "" else ""
    print(f"  [{mark}] {gate}: {name}{extra}")
    return bool(ok)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def run_pipeline(client: httpx.Client, modules: list[str] | None, refresh: bool = False) -> dict[str, Any]:
    r = client.post("/api/control/v1/pipeline/run", json={"modules": modules, "refresh": refresh})
    r.raise_for_status()
    pid = r.json()["pipeline_id"]
    while True:
        p = client.get(f"/api/control/v1/pipeline/{pid}").json()
        if p["status"] != "running":
            return p
        time.sleep(0.5)


def gate_est() -> dict[str, Any]:
    print("\nM6_EST  GARCH(1,1) estimator recovery on garch-regimes")
    res = s3_logic.validate_estimator(seed=2026, n_days=1200)
    check("M6_EST", "seed=2026 estimator recovery within tolerances", res["passed"], res["stationary"])
    multi = [s3_logic.validate_estimator(seed=s, n_days=1200) for s in (2026, 7, 42)]
    mean_alpha = float(np.mean([r["stationary"]["est_alpha"] for r in multi]))
    mean_beta = float(np.mean([r["stationary"]["est_beta"] for r in multi]))
    mean_pers = float(np.mean([r["stationary"]["est_persistence"] for r in multi]))
    mean_ok = abs(mean_alpha - 0.10) <= 0.020 and abs(mean_beta - 0.85) <= 0.030 and abs(mean_pers - 0.95) <= 0.015
    check(
        "M6_EST",
        "3-seed mean unbiasedness (alpha, beta, persistence)",
        mean_ok,
        {"mean_alpha": round(mean_alpha, 4), "mean_beta": round(mean_beta, 4), "mean_pers": round(mean_pers, 4)},
    )
    return {"seed_2026": res, "multi_seed_mean": {"alpha": mean_alpha, "beta": mean_beta, "persistence": mean_pers}}


def gate_conf(client: httpx.Client) -> dict[str, Any]:
    print("\nM6_CONF  conformance, zone isolation & bundle budgets")
    issues = conformance.module_issues(ROOT / "modules" / "strategies" / MOD, ROOT)
    check("M6_CONF", "static manifest & compose conformance", not issues, issues)
    topo = client.get("/api/control/v1/topology").json()
    mods = {m["module_id"]: m for m in (topo.get("modules") or [])}
    check("M6_CONF", f"{MOD} registered with active lease", MOD in mods, sorted(mods))
    if MOD in mods:
        m = mods[MOD]
        obs_zone = (m.get("topology") or {}).get("observed_zone")
        iso_status = (m.get("isolation") or {}).get("status")
        check("M6_CONF", "registered from qsp_compute", obs_zone == "qsp_compute", obs_zone)
        check("M6_CONF", "runtime isolation probes green", iso_status == "green", iso_status)
    assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_gz = len(gzip.compress(next(assets.glob("index-*.js")).read_bytes(), 9))
    worker_gz = len(gzip.compress(next(assets.glob("layout.worker-*.js")).read_bytes(), 9))
    check("M6_CONF", f"main gzip {main_gz} B < {MAIN_BUDGET} B", main_gz < MAIN_BUDGET, main_gz)
    check("M6_CONF", f"layout.worker gzip {worker_gz} B < {WORKER_BUDGET} B", worker_gz < WORKER_BUDGET, worker_gz)
    return {"main_gz": main_gz, "worker_gz": worker_gz}


def _extract_eval_summary(doc: dict[str, Any]) -> dict[str, Any]:
    ms = doc.get("math_spec") or {}
    kpi_map = {k["key"]: k.get("measured") for k in ms.get("kpis") or []}
    return {
        "sharpe": (doc.get("kpis") or {}).get("performance", {}).get("sharpe"),
        "cagr": (doc.get("kpis") or {}).get("performance", {}).get("cagr"),
        "max_drawdown": (doc.get("kpis") or {}).get("performance", {}).get("max_drawdown"),
        "psr": (doc.get("kpis") or {}).get("robustness", {}).get("psr"),
        "dsr": (doc.get("kpis") or {}).get("robustness", {}).get("dsr"),
        "n_trials": (doc.get("trials") or {}).get("n_trials"),
        "verdict": (doc.get("verdict") or {}).get("decision"),
        "post_publication": doc.get("post_publication") or {},
        "archetype_kpis": {k: kpi_map.get(k) for k in REQUIRED_KPIS},
        "waterfall": (doc.get("diagnostics") or {}).get("waterfall") or [],
        "delay_test_sharpe": (doc.get("diagnostics") or {}).get("delay_test_sharpe"),
        "mean_alpha": (doc.get("diagnostics") or {}).get("mean_alpha"),
        "mean_beta": (doc.get("diagnostics") or {}).get("mean_beta"),
        "mean_persistence": (doc.get("diagnostics") or {}).get("mean_persistence"),
        "trades": (doc.get("diagnostics") or {}).get("trades"),
        "round_trips": (doc.get("diagnostics") or {}).get("round_trips"),
        "data_mode": (doc.get("provenance") or {}).get("data_mode"),
        "data_origin": (doc.get("provenance") or {}).get("data_origin"),
    }


def gate_sim(client: httpx.Client) -> dict[str, Any]:
    print("\nM6_SIM  simulated run, trial ledger, math-spec, CSP tearsheet & p95 latency")
    st_res = client.put("/api/data/v1/state/mode", json={"mode": "simulated"})
    check("M6_SIM", "set simulated mode -> 200", st_res.status_code == 200, st_res.status_code)
    p = run_pipeline(client, [MOD], refresh=False)
    check("M6_SIM", f"simulated pipeline succeeded for {MOD}", p["status"] == "succeeded", p["status"])

    tr = client.get(f"/api/data/v1/trials/{MOD}").json()
    check(
        "M6_SIM",
        "trial ledger intact with >= 9 distinct configs",
        tr.get("intact") is True and int(tr.get("n_trials", 0)) >= 9,
        {"intact": tr.get("intact"), "n_trials": tr.get("n_trials"), "lines": tr.get("lines")},
    )

    er = client.get(f"/api/data/v1/evaluation/{MOD}")
    check("M6_SIM", f"/v1/evaluation/{MOD} -> 200", er.status_code == 200, er.status_code)
    doc = er.json()
    ms = doc.get("math_spec") or {}
    sec_ids = [s.get("id") for s in ms.get("sections") or []]
    check(
        "M6_SIM",
        "math_spec exposes all 5 derivation sections",
        all(s in sec_ids for s in REQUIRED_SECTIONS),
        sec_ids,
    )
    kpi_map = {k["key"]: k for k in ms.get("kpis") or []}
    finite_kpis = {k: kpi_map[k]["value_sim"] for k in REQUIRED_KPIS if k in kpi_map}
    check(
        "M6_SIM",
        "all 11 required [SIM] archetype KPIs finite",
        len(finite_kpis) == len(REQUIRED_KPIS) and all(_finite(v) for v in finite_kpis.values()),
        {k: round(float(v), 5) if _finite(v) else v for k, v in finite_kpis.items()},
    )
    wf = (doc.get("diagnostics") or {}).get("waterfall") or []
    check("M6_SIM", "5-step tutorial->hardened waterfall emitted", len(wf) == 5, len(wf))

    ts = client.get(f"/api/data/v1/tearsheet/{MOD}")
    csp = ts.headers.get("content-security-policy", "")
    check(
        "M6_SIM",
        "tearsheet strict CSP & zero <script>",
        ts.status_code == 200 and "default-src 'none'" in csp and "<script" not in ts.text.lower(),
        csp,
    )

    # Time-travel causality check on /v1/compare/summary
    t_mid = "2026-03-01T00:00:00Z"
    s1 = client.get("/api/data/v1/compare/summary", params={"modules": MOD, "as_of": t_mid}).json()
    s2 = client.get("/api/data/v1/compare/summary", params={"modules": MOD, "as_of": t_mid}).json()
    check("M6_SIM", "time-travel as_of summary deterministic", s1 == s2, t_mid)

    # Warm-up + 20-request p95 latency probe on /v1/compare/summary
    client.get("/api/data/v1/compare/summary").raise_for_status()
    lat_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        rr = client.get("/api/data/v1/compare/summary")
        rr.raise_for_status()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p95 = sorted(lat_ms)[int(0.95 * len(lat_ms)) - 1]
    check("M6_SIM", f"/v1/compare/summary p95 {p95:.1f} ms < 200 ms", p95 < 200.0, round(p95, 1))
    return {
        "evaluation": _extract_eval_summary(doc),
        "trials": {"intact": tr.get("intact"), "n_trials": tr.get("n_trials"), "lines": tr.get("lines")},
        "compare_summary_p95_ms": round(p95, 2),
        "compare_summary_median_ms": round(statistics.median(lat_ms), 2),
    }


def gate_live(client: httpx.Client) -> dict[str, Any]:
    print("\nM6_LIVE  real Binance 5-min data (hybrid mode, keyless)")
    prev_mode = client.get("/api/data/v1/state").json()["mode"]
    mods_before = {m["module_id"] for m in client.get("/api/control/v1/modules").json()}
    added_binance = False
    live_doc: dict[str, Any] | None = None
    used_mode = "hybrid"
    try:
        st_res = client.put("/api/data/v1/state/mode", json={"mode": "hybrid"})
        if st_res.status_code != 200:
            check("M6_LIVE", "switch to hybrid mode -> 200", False, st_res.status_code)
            return {}
        snaps = client.get("/api/data/v1/health/data").json()
        active_hash = snaps.get("active_snapshot")
        active_snap = next((s for s in (snaps.get("snapshots") or []) if s.get("snapshot_hash") == active_hash), None)
        snap_caps = (active_snap or {}).get("capabilities") or {}
        has_crypto = bool(snap_caps.get("crypto.spot.ohlcv"))
        if not has_crypto:
            if "binance" not in mods_before:
                add_proc = subprocess.run(
                    [sys.executable, "-m", "qsp_cli", "module", "add", "binance"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if add_proc.returncode == 0:
                    added_binance = True
                else:
                    check("M6_LIVE", "qsp module add binance succeeded", False, add_proc.stderr[-300:])
                    return {}
            p_ref = run_pipeline(client, [MOD], refresh=True)
            check("M6_LIVE", "hybrid refresh + S3 run succeeded", p_ref["status"] == "succeeded", p_ref["status"])
        else:
            p_run = run_pipeline(client, [MOD], refresh=False)
            check(
                "M6_LIVE",
                "hybrid S3 run succeeded on Binance snapshot",
                p_run["status"] == "succeeded",
                p_run["status"],
            )
        er = client.get(f"/api/data/v1/evaluation/{MOD}")
        check("M6_LIVE", f"/v1/evaluation/{MOD} (hybrid/Binance) -> 200", er.status_code == 200, er.status_code)
        if er.status_code == 200:
            live_doc = er.json()
            ms = live_doc.get("math_spec") or {}
            kpi_map = {k["key"]: k for k in ms.get("kpis") or []}
            live_vals = {k: kpi_map[k]["value_live"] for k in REQUIRED_KPIS if k in kpi_map}
            check(
                "M6_LIVE",
                "all 11 required [LIVE] archetype KPIs finite",
                len(live_vals) == len(REQUIRED_KPIS) and all(_finite(v) for v in live_vals.values()),
                {k: round(float(v), 5) if _finite(v) else v for k, v in live_vals.items()},
            )
            used_mode = (live_doc.get("provenance") or {}).get("data_mode") or "hybrid"
    finally:
        if added_binance:
            try:
                rm_proc = subprocess.run(
                    [sys.executable, "-m", "qsp_cli", "module", "remove", "binance"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if rm_proc.returncode != 0:
                    tail = rm_proc.stderr[-200:]
                    print(f"  [WARN] M6_LIVE: qsp module remove binance rc={rm_proc.returncode}: {tail}")
            except Exception as exc:
                print(f"  [WARN] M6_LIVE: qsp module remove binance failed: {exc}")
        try:
            rst = client.put("/api/data/v1/state/mode", json={"mode": prev_mode})
            check("M6_LIVE", f"restore mode to {prev_mode} -> 200", rst.status_code == 200, rst.status_code)
        except Exception as exc:
            check("M6_LIVE", f"restore mode to {prev_mode} -> 200", False, str(exc))
    return {"mode": used_mode, "evaluation": _extract_eval_summary(live_doc)} if live_doc else {}


def main() -> int:
    token = CFG.admin_token()
    with httpx.Client(base_url=BASE, timeout=180.0, headers={"Authorization": f"Bearer {token}"}) as client:
        est_info = gate_est()
        conf_info = gate_conf(client)
        sim_info = gate_sim(client)
        live_info = gate_live(client)

    passed = all(r["passed"] for r in RESULTS)
    ev_path = ROOT / "docs" / "evidence" / "m6-verification.json"
    out = {
        "milestone": "M6",
        "module_id": MOD,
        "verified_at": datetime.now(UTC).isoformat(),
        "passed": passed,
        "estimator_validation": est_info,
        "conformance": conf_info,
        "simulated": sim_info,
        "live_binance": live_info,
        "checks": RESULTS,
    }
    ev_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    n_ok = sum(1 for r in RESULTS if r["passed"])
    print(f"\nM6 verification: {n_ok}/{len(RESULTS)} checks passed -> {ev_path.relative_to(ROOT)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
