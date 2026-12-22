"""M7 acceptance: allocator (S4) math parity, conformance, 2-stage DAG, hot-plug adaptation, real hybrid gate & latency.

    uv run python scripts/verify_m7.py

M7_MATH_PARITY  Analytical ERC/Inv-Vol/HRP/Ledoit-Wolf parity (<= 1e-10 vs scikit-learn).
M7_CONF         Static manifest & compose conformance, qsp_compute lease & green probes, acyclic DAG, bundle budgets.
M7_SIM          Full Stage 1 -> Stage 2 simulated pipeline, 6-trial intact TrialLedger, 11 archetype KPIs,
                5-step waterfall, strict CSP tearsheet, GET /v1/datasets/strategy.returns 400 without as_of,
                and /v1/compare/summary p95 < 200 ms.
M7_HOTPLUG      Temporarily stop & restart strat-garch-intraday, verify allocator dynamically adapts N -> N-1 -> N.
M7_LIVE         Hybrid real-market evaluation (keyless Binance crypto + simulated equities/rates) for [LIVE] KPIs,
                then restoring simulated mode cleanly in finally.

Writes docs/evidence/m7-verification.json. Exit code 0 only if every check passes.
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

from qsp_cli import conformance  # noqa: E402
from qsp_cli.config import Config  # noqa: E402
from qsp_core import portfolio  # noqa: E402

MOD = "allocator"
CFG = Config(ROOT)
BASE = f"http://127.0.0.1:{CFG.web_port}"
REQUIRED_SECTIONS = ("filtration", "estimators", "optimization", "execution_costs", "bias_decomposition")
REQUIRED_KPIS = (
    "n_constituents",
    "effective_n",
    "avg_pairwise_corr",
    "diversification_ratio",
    "rc_dispersion",
    "allocator_turnover_ann",
    "viability_gate_active_share",
    "optimizer_fallback_rate",
    "sharpe_delta_vs_1n",
    "sharpe_delta_vs_best",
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


def gate_math_parity() -> dict[str, Any]:
    print("\nM7_MATH_PARITY  analytical ERC / Inv-Vol / HRP & Ledoit-Wolf parity")
    vols = np.array([0.05, 0.10, 0.20, 0.40])
    cov_diag = np.diag(vols**2)
    iv = portfolio.inverse_vol(cov_diag)
    erc = portfolio.equal_risk_contribution(cov_diag)
    hrp = portfolio.hierarchical_risk_parity(cov_diag)
    diag_err = float(np.max(np.abs(erc.weights - iv.weights)))
    check(
        "M7_MATH_PARITY", "ERC == Inv-Vol on diagonal cov (<= 1e-8)", erc.ok and diag_err <= 1e-8, round(diag_err, 12)
    )
    check(
        "M7_MATH_PARITY",
        "HRP weights non-negative & sum to 1",
        hrp.ok and abs(float(hrp.weights.sum()) - 1.0) <= 1e-12 and bool(np.all(hrp.weights >= 0.0)),
        [round(float(x), 4) for x in hrp.weights],
    )
    corr = np.array(
        [
            [1.0, 0.8, 0.1, -0.2],
            [0.8, 1.0, 0.15, -0.1],
            [0.1, 0.15, 1.0, 0.05],
            [-0.2, -0.1, 0.05, 1.0],
        ]
    )
    cov = np.outer(vols, vols) * corr
    erc_corr = portfolio.equal_risk_contribution(cov)
    rc_disp = portfolio.rc_dispersion(erc_corr.weights, cov)
    check("M7_MATH_PARITY", "ERC equalizes risk contributions (disp <= 1e-6)", rc_disp <= 1e-6, round(rc_disp, 10))
    lw_info: dict[str, Any] = {}
    try:
        from sklearn.covariance import ledoit_wolf as sk_lw

        rng = np.random.default_rng(123)
        x = rng.normal(0.0, 0.01, size=(120, 5))
        c1, s1 = portfolio.ledoit_wolf(x)
        c2, s2 = sk_lw(x)
        cov_err = float(np.max(np.abs(c1 - c2)))
        sh_err = float(abs(s1 - s2))
        check(
            "M7_MATH_PARITY",
            "Ledoit-Wolf parity vs scikit-learn (<= 1e-10)",
            cov_err <= 1e-10 and sh_err <= 1e-10,
            {"cov_err": cov_err, "shrink_err": sh_err},
        )
        lw_info = {"cov_err": cov_err, "shrink_err": sh_err}
    except ImportError:
        check("M7_MATH_PARITY", "scikit-learn installed for LW parity", False, "missing sklearn")
    return {"diag_erc_vs_iv_err": diag_err, "corr_rc_disp": rc_disp, "lw_parity": lw_info}


def gate_conf(client: httpx.Client) -> dict[str, Any]:
    print("\nM7_CONF  conformance, zone isolation, acyclic graph & bundle budgets")
    issues = conformance.module_issues(ROOT / "modules" / "meta" / MOD, ROOT)
    check("M7_CONF", "static manifest & compose conformance", not issues, issues)
    topo = client.get("/api/control/v1/topology").json()
    mods = {m["module_id"]: m for m in (topo.get("modules") or [])}
    check("M7_CONF", f"{MOD} registered with active lease", MOD in mods, sorted(mods))
    if MOD in mods:
        m = mods[MOD]
        obs_zone = (m.get("topology") or {}).get("observed_zone")
        iso_status = (m.get("isolation") or {}).get("status")
        prov = m.get("capabilities_provided") or []
        req = m.get("capabilities_required") or []
        check("M7_CONF", "registered from qsp_compute", obs_zone == "qsp_compute", obs_zone)
        check("M7_CONF", "runtime isolation probes green", iso_status == "green", iso_status)
        check(
            "M7_CONF",
            "acyclic capability split (strategy.returns -> portfolio.target_weights)",
            "strategy.returns" in req and "portfolio.target_weights" in prov and "strategy.returns" not in prov,
            {"required": req, "provided": prov},
        )
    assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_gz = len(gzip.compress(next(assets.glob("index-*.js")).read_bytes(), 9))
    worker_gz = len(gzip.compress(next(assets.glob("layout.worker-*.js")).read_bytes(), 9))
    check("M7_CONF", f"main gzip {main_gz} B < {MAIN_BUDGET} B", main_gz < MAIN_BUDGET, main_gz)
    check("M7_CONF", f"layout.worker gzip {worker_gz} B < {WORKER_BUDGET} B", worker_gz < WORKER_BUDGET, worker_gz)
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
        "constituents": (doc.get("diagnostics") or {}).get("constituents") or [],
        "last_weights": (doc.get("diagnostics") or {}).get("last_weights") or {},
        "waterfall": (doc.get("diagnostics") or {}).get("waterfall") or [],
        "sharpe_1n_net_base": (doc.get("diagnostics") or {}).get("sharpe_1n_net_base"),
        "sharpe_best_net_base": (doc.get("diagnostics") or {}).get("sharpe_best_net_base"),
        "constituent_sharpes_net_base": (doc.get("diagnostics") or {}).get("constituent_sharpes_net_base") or {},
        "data_mode": (doc.get("provenance") or {}).get("data_mode"),
        "data_origin": (doc.get("provenance") or {}).get("data_origin"),
    }


def gate_sim(client: httpx.Client) -> dict[str, Any]:
    print("\nM7_SIM  full Stage 1 -> Stage 2 simulated pipeline, ledger, math-spec, CSP tearsheet & p95")
    st_res = client.put("/api/data/v1/state/mode", json={"mode": "simulated"})
    check("M7_SIM", "set simulated mode -> 200", st_res.status_code == 200, st_res.status_code)

    no_asof = client.get("/api/data/v1/datasets/strategy.returns")
    check(
        "M7_SIM",
        "GET /v1/datasets/strategy.returns without as_of -> 400",
        no_asof.status_code == 400,
        no_asof.status_code,
    )

    p = run_pipeline(client, None, refresh=False)
    check("M7_SIM", "full simulated pipeline succeeded", p["status"] == "succeeded", p["status"])
    check("M7_SIM", "allocator ran in full pipeline", MOD in (p.get("runs") or {}), sorted(p.get("runs") or {}))

    tr = client.get(f"/api/data/v1/trials/{MOD}").json()
    check(
        "M7_SIM",
        "trial ledger intact with >= 6 distinct configs",
        tr.get("intact") is True and int(tr.get("n_trials", 0)) >= 6,
        {"intact": tr.get("intact"), "n_trials": tr.get("n_trials"), "lines": tr.get("lines")},
    )

    er = client.get(f"/api/data/v1/evaluation/{MOD}")
    check("M7_SIM", f"/v1/evaluation/{MOD} -> 200", er.status_code == 200, er.status_code)
    doc = er.json()
    ms = doc.get("math_spec") or {}
    sec_ids = [s.get("id") for s in ms.get("sections") or []]
    check("M7_SIM", "math_spec exposes all 5 sections", all(s in sec_ids for s in REQUIRED_SECTIONS), sec_ids)
    kpi_map = {k["key"]: k for k in ms.get("kpis") or []}
    missing_kpis = [k for k in REQUIRED_KPIS if k not in kpi_map or not _finite(kpi_map[k].get("value_sim"))]
    check("M7_SIM", "all 10 core archetype KPIs finite in [SIM]", not missing_kpis, missing_kpis)

    wf = (doc.get("diagnostics") or {}).get("waterfall") or []
    check("M7_SIM", "5-step waterfall present", len(wf) == 5, len(wf))

    topo_mods = client.get("/api/control/v1/topology").json().get("modules") or []
    expected_n = sum(1 for m in topo_mods if m.get("kind") == "strategy")
    n_const = int((doc.get("diagnostics") or {}).get("n_constituents") or 0)
    check(
        "M7_SIM",
        f"allocator combined all {expected_n} registered strategies (>= 5)",
        expected_n >= 5 and n_const == expected_n,
        {"n_const": n_const, "expected_n": expected_n},
    )

    ts_resp = client.get(f"/api/data/v1/tearsheet/{MOD}")
    csp = ts_resp.headers.get("content-security-policy", "")
    check(
        "M7_SIM",
        "tearsheet CSP default-src 'none' & zero <script>",
        ts_resp.status_code == 200 and "default-src 'none'" in csp and "<script" not in ts_resp.text.lower(),
        csp,
    )

    # Latency benchmark across 15 compare/summary calls (after 1 warm-up call) with allocator included
    client.get("/api/data/v1/compare/summary", params={"cost_bps": 10}).raise_for_status()
    latencies: list[float] = []
    for cost in (0, 5, 10, 15, 20) * 3:
        t0 = time.perf_counter()
        rr = client.get("/api/data/v1/compare/summary", params={"cost_bps": cost})
        rr.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    p50 = statistics.median(latencies)
    p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
    check(
        "M7_SIM",
        f"/v1/compare/summary p95 {p95:.1f} ms < 200 ms",
        p95 < 200.0,
        {"p50_ms": round(p50, 1), "p95_ms": round(p95, 1)},
    )

    summary = _extract_eval_summary(doc)
    summary["compare_latency_ms"] = {"p50": round(p50, 1), "p95": round(p95, 1)}
    return summary


def gate_hotplug(client: httpx.Client) -> dict[str, Any]:
    print("\nM7_HOTPLUG  remove/re-add strat-garch-intraday and verify allocator adapts N -> N-1 -> N")
    topo0 = client.get("/api/control/v1/topology").json().get("modules") or []
    base_n = sum(1 for m in topo0 if m.get("kind") == "strategy")
    removed = False
    n_after_remove = 0
    try:
        subprocess.run(
            [sys.executable, "-m", "qsp_cli", "module", "remove", "strat-garch-intraday"], cwd=ROOT, check=True
        )
        removed = True
        # Wait briefly for lease unregister
        for _ in range(20):
            mods = {m["module_id"] for m in (client.get("/api/control/v1/topology").json().get("modules") or [])}
            if "strat-garch-intraday" not in mods:
                break
            time.sleep(0.5)
        p4 = run_pipeline(client, [MOD], refresh=False)
        check(
            "M7_HOTPLUG",
            f"allocator re-run succeeded with {base_n - 1} strategies",
            p4["status"] == "succeeded",
            p4["status"],
        )
        n_after_remove = int(
            (client.get(f"/api/data/v1/evaluation/{MOD}").json().get("diagnostics") or {}).get("n_constituents") or 0
        )
        check(
            "M7_HOTPLUG",
            f"n_constituents adapted {base_n} -> {base_n - 1}",
            n_after_remove == base_n - 1,
            n_after_remove,
        )
    finally:
        if removed:
            subprocess.run(
                [sys.executable, "-m", "qsp_cli", "module", "add", "strat-garch-intraday"], cwd=ROOT, check=True
            )
            for _ in range(60):
                topo = client.get("/api/control/v1/topology").json()
                mods = {m["module_id"]: m for m in (topo.get("modules") or [])}
                if (
                    "strat-garch-intraday" in mods
                    and (mods["strat-garch-intraday"].get("isolation") or {}).get("status") == "green"
                ):
                    break
                time.sleep(1.0)
    p5 = run_pipeline(client, [MOD], refresh=False)
    check("M7_HOTPLUG", "allocator re-run succeeded after re-add", p5["status"] == "succeeded", p5["status"])
    n_after_readd = int(
        (client.get(f"/api/data/v1/evaluation/{MOD}").json().get("diagnostics") or {}).get("n_constituents") or 0
    )
    check(
        "M7_HOTPLUG",
        f"n_constituents adapted {base_n - 1} -> {base_n}",
        n_after_readd == base_n,
        n_after_readd,
    )
    return {"n_after_remove": n_after_remove, "n_after_readd": n_after_readd}


def gate_live(client: httpx.Client) -> dict[str, Any]:
    print("\nM7_LIVE  hybrid real-data gate (keyless Binance crypto + simulated equities/rates)")
    prev_mode = client.get("/api/data/v1/state").json()["mode"]
    binance_added = False
    try:
        st = client.put(
            "/api/data/v1/state/mode",
            json={
                "mode": "hybrid",
                "routing": {"crypto.spot.ohlcv": "binance", "crypto.perp.funding": "binance"},
            },
        )
        check("M7_LIVE", "switch to hybrid mode -> 200", st.status_code == 200, st.status_code)
        health = client.get("/api/data/v1/health/data").json()
        active_hash = health.get("active_snapshot")
        active_snap = next((s for s in (health.get("snapshots") or []) if s.get("snapshot_hash") == active_hash), None)
        has_crypto = bool(((active_snap or {}).get("capabilities") or {}).get("crypto.spot.ohlcv"))
        if has_crypto:
            p = run_pipeline(client, None, refresh=False)
        else:
            topo = client.get("/api/control/v1/topology").json()
            mods = {m["module_id"] for m in (topo.get("modules") or [])}
            if "binance" not in mods:
                res = subprocess.run(
                    [sys.executable, "-m", "qsp_cli", "module", "add", "binance"],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    check("M7_LIVE", "qsp module add binance succeeded", False, res.stderr[-300:])
                    return {"skipped": True, "reason": res.stderr[:200]}
                binance_added = True
                for _ in range(60):
                    mods = {
                        m["module_id"] for m in (client.get("/api/control/v1/topology").json().get("modules") or [])
                    }
                    if "binance" in mods:
                        break
                    time.sleep(1.0)
            p = run_pipeline(client, None, refresh=True)
        check("M7_LIVE", "hybrid pipeline succeeded", p["status"] == "succeeded", p.get("error") or p["status"])
        er = client.get(f"/api/data/v1/evaluation/{MOD}")
        check("M7_LIVE", f"/v1/evaluation/{MOD} in hybrid -> 200", er.status_code == 200, er.status_code)
        doc = er.json()
        kpi_map = {k["key"]: k for k in (doc.get("math_spec") or {}).get("kpis") or []}
        live_vals = {k: kpi_map[k].get("value_live") for k in REQUIRED_KPIS if k in kpi_map}
        missing_live = [k for k in REQUIRED_KPIS if not _finite(live_vals.get(k))]
        check("M7_LIVE", "all 10 core archetype KPIs finite in [LIVE/hybrid]", not missing_live, missing_live)
        return _extract_eval_summary(doc)
    finally:
        client.put("/api/data/v1/state/mode", json={"mode": prev_mode})
        if binance_added:
            subprocess.run(
                [sys.executable, "-m", "qsp_cli", "module", "remove", "binance"],
                cwd=ROOT,
                check=False,
            )


def main() -> int:
    admin_tok = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
    headers = {"Authorization": f"Bearer {admin_tok}"}
    with httpx.Client(base_url=BASE, headers=headers, timeout=180.0) as client:
        math_res = gate_math_parity()
        conf_res = gate_conf(client)
        sim_res = gate_sim(client)
        hot_res = gate_hotplug(client)
        live_res = gate_live(client)

    passed = sum(1 for r in RESULTS if r["passed"])
    total = len(RESULTS)
    out = {
        "generated_at": datetime.now(UTC).isoformat(),
        "passed": passed,
        "total": total,
        "ok": passed == total,
        "math_parity": math_res,
        "conformance": conf_res,
        "sim": sim_res,
        "hotplug": hot_res,
        "live": live_res,
        "checks": RESULTS,
    }
    out_path = ROOT / "docs" / "evidence" / "m7-verification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nM7 Verification: {passed}/{total} PASS  -> {out_path}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
