"""Milestone M8 live verification & Gate G9 audit script.

Runs strictly against ``config/portfolios/demo_portfolio.toml`` (Privacy Invariant 13).
Saves machine-readable evidence to ``docs/evidence/m8-verification.json``.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8088"
OUT_JSON = ROOT / "docs" / "evidence" / "m8-verification.json"

ADMIN_TOK = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
VIEWER_TOK = (ROOT / ".qsp" / "viewer.token").read_text(encoding="utf-8").strip()
ADMIN_HDR = {"Authorization": f"Bearer {ADMIN_TOK}"}
VIEWER_HDR = {"Authorization": f"Bearer {VIEWER_TOK}"}

RESULTS: list[dict[str, Any]] = []
EVIDENCE: dict[str, Any] = {"milestone": "M8", "gate": "G9", "checks": RESULTS}


def check(name: str, ok: bool, detail: Any = None) -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f" :: {detail}" if detail is not None else ""))
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})


def sh(*args: str, check_rc: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=check_rc)


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=60.0) as client:
        # 1. Demo portfolio import & plausibility warnings
        demo = tomllib.loads((ROOT / "config" / "portfolios" / "demo_portfolio.toml").read_text(encoding="utf-8"))
        r_imp = client.post("/api/data/v1/portfolio/import", json=demo, headers=ADMIN_HDR)
        check("demo portfolio import 200", r_imp.status_code == 200, r_imp.status_code)
        meta = r_imp.json()
        # Query at current UTC timestamp so the just-imported bitemporal revision is causally visible.
        as_of = datetime.now(UTC).isoformat()
        EVIDENCE["demo_import"] = {
            k: meta.get(k)
            for k in (
                "portfolio_id",
                "position_count",
                "authoritative_total_eur",
                "stated_total_eur",
                "discrepancy_eur",
                "missing_isin_count",
                "quarantined_zero_count",
                "warnings",
            )
        }
        check(
            "demo import detects +150.00 EUR discrepancy",
            abs(float(meta.get("discrepancy_eur") or 0.0) - 150.0) <= 0.01,
            meta.get("discrepancy_eur"),
        )
        check(
            "demo import detects missing ISIN (SIMBTC)",
            meta.get("missing_isin_count") == 1,
            meta.get("missing_isin_count"),
        )
        check(
            "demo import quarantines 3 non_tradable at 0.00 EUR",
            meta.get("quarantined_zero_count") == 3,
            meta.get("quarantined_zero_count"),
        )

        # 2. Auth & causality barriers
        check(
            "missing as_of on /v1/screen -> 400",
            client.get("/api/modules/universe-selector/v1/screen").status_code == 400,
        )
        check(
            "missing as_of on /v1/analyze -> 400",
            client.get("/api/modules/universe-selector/v1/analyze").status_code == 400,
        )
        check(
            "missing as_of on /v1/propose -> 400",
            client.post("/api/modules/portfolio-optimizer/v1/propose", json={}).status_code == 400,
        )
        check(
            "missing as_of on /v1/portfolio/meta -> 400",
            client.get("/api/data/v1/portfolio/meta", headers=VIEWER_HDR).status_code == 400,
        )
        check(
            "viewer blocked on POST /v1/basket -> 403",
            client.post(
                "/api/modules/universe-selector/v1/basket",
                json={"action": "add", "symbols": ["XEON.DE"]},
                headers=VIEWER_HDR,
            ).status_code
            in (401, 403),
        )
        check(
            "viewer blocked on POST /v1/portfolio/import -> 401/403",
            client.post("/api/data/v1/portfolio/import", json=demo, headers=VIEWER_HDR).status_code in (401, 403),
        )

        # 3. Capabilities & topology flows
        caps = client.get("/api/control/v1/capabilities").json()
        provided = caps.get("provided") or {}
        check(
            "universe.active_basket in capabilities",
            "universe-selector" in (provided.get("universe.active_basket") or []),
            provided.get("universe.active_basket"),
        )
        check(
            "portfolio.holdings in capabilities",
            bool(provided.get("portfolio.holdings")),
            provided.get("portfolio.holdings"),
        )
        topo = client.get("/api/control/v1/topology").json()
        flows = {(f["from"], f["to"], f["kind"]) for f in topo.get("flows") or []}
        check(
            "topology includes universe-selector & portfolio-optimizer result flows",
            ("universe-selector", "qsp-data-hub", "result") in flows
            and ("portfolio-optimizer", "qsp-data-hub", "result") in flows,
        )

        # 4. Planted ETF overlap (87.0% +- 1 pp) & travel correlation cluster
        r_an = client.get(
            "/api/modules/universe-selector/v1/analyze", params={"as_of": as_of, "portfolio_id": "demo_main"}
        )
        check("universe-selector /v1/analyze 200", r_an.status_code == 200, r_an.status_code)
        an = r_an.json()
        ov_pair = next(
            (o for o in an.get("etf_overlaps") or [] if {o["etf_a"], o["etf_b"]} == {"VWCE.DE", "IWDA.AS"}),
            None,
        )
        ov_val = float(ov_pair["weight_overlap"]) if ov_pair else -1.0
        EVIDENCE["etf_overlap"] = ov_pair
        check("planted VWCE.DE <-> IWDA.AS overlap 87% +- 1 pp", abs(ov_val - 0.87) <= 0.01, f"{ov_val:.4f}")
        clusters = an.get("correlation_clusters") or []
        EVIDENCE["correlation_clusters"] = clusters
        check(
            "planted Aviation & Travel cluster detected",
            any({"LHA.DE", "AF.PA", "BKNG", "ABNB"}.issubset(set(c["symbols"])) for c in clusters),
            clusters,
        )

        # 5. Screener low-corr ETF filter
        r_scr = client.get(
            "/api/modules/universe-selector/v1/screen",
            params={"as_of": as_of, "asset_class": "etf", "max_corr": "0.45", "portfolio_id": "demo_main"},
        )
        check("screener /v1/screen 200", r_scr.status_code == 200, r_scr.status_code)
        scr = r_scr.json()
        items = scr.get("items") or []
        EVIDENCE["low_corr_etfs"] = [
            {"symbol": x["symbol"], "corr": x["corr_to_portfolio"], "ter": x["ter"]} for x in items
        ]
        check(
            "low-corr ETF screener strictly <= 0.45 and finds XEON.DE & EWG2.DE",
            bool(items)
            and all(x["asset_class"] == "etf" and float(x["corr_to_portfolio"]) <= 0.45 + 1e-6 for x in items)
            and {"XEON.DE", "EWG2.DE"}.issubset({x["symbol"] for x in items}),
            [x["symbol"] for x in items],
        )

        # 6. Bitemporal active basket add -> visible -> remove
        r_add = client.post(
            "/api/modules/universe-selector/v1/basket",
            json={"action": "add", "symbols": ["XEON.DE"], "note": "verify_m8"},
            headers=ADMIN_HDR,
        )
        check("admin POST /v1/basket add 200", r_add.status_code == 200, r_add.status_code)
        r_b1 = client.get("/api/modules/universe-selector/v1/basket", params={"as_of": "2030-01-01T00:00:00Z"}).json()
        check("active basket contains XEON.DE after add", "XEON.DE" in (r_b1.get("symbols") or []), r_b1.get("symbols"))
        r_rm = client.post(
            "/api/modules/universe-selector/v1/basket",
            json={"action": "remove", "symbols": ["XEON.DE"], "note": "verify_m8_cleanup"},
            headers=ADMIN_HDR,
        )
        check("admin POST /v1/basket remove 200", r_rm.status_code == 200, r_rm.status_code)
        r_b2 = client.get("/api/modules/universe-selector/v1/basket", params={"as_of": "2030-01-01T00:00:00Z"}).json()
        check(
            "active basket excludes XEON.DE after remove",
            "XEON.DE" not in (r_b2.get("symbols") or []),
            r_b2.get("symbols"),
        )

        # 7. All 5 optimizer proposals + constraints verification
        r_prop = client.post(
            "/api/modules/portfolio-optimizer/v1/propose",
            json={"as_of": as_of, "portfolio_id": "demo_main", "cash_inflow_eur": 250.0},
        )
        check("portfolio-optimizer /v1/propose 200", r_prop.status_code == 200, r_prop.status_code)
        prop_doc = r_prop.json()
        props = prop_doc.get("proposals") or []
        methods = [p["method"] for p in props]
        required_methods = {
            "hold_current",
            "equal_weight",
            "markowitz",
            "min_variance",
            "max_sharpe",
            "erc",
            "black_litterman",
        }
        check("all 5 optimizers + 2 baselines returned", required_methods.issubset(set(methods)), methods)
        constraints_ok = True
        proposal_summary = []
        for p in props:
            bad_pos = []
            for pos in p["positions"]:
                d = float(pos["delta_eur"])
                if pos["status"] == "non_tradable" and abs(d) > 1e-4:
                    bad_pos.append((pos["symbol"], "non_tradable", d))
                if pos["status"] == "core_hold" and d < -1e-4:
                    bad_pos.append((pos["symbol"], "core_hold_sold", d))
                if 1e-4 < abs(d) < 49.98:
                    bad_pos.append((pos["symbol"], "sub_50_trade", d))
            fee_ok = abs(float(p["total_fees_eur"]) - int(p["trade_count"]) * 1.0) <= 1e-4
            bud_ok = abs(float(p["budget_out_eur"]) - float(p["budget_in_eur"])) <= 1e-2
            if bad_pos or not fee_ok or not bud_ok:
                constraints_ok = False
            proposal_summary.append(
                {
                    "method": p["method"],
                    "trade_count": p["trade_count"],
                    "trades_suppressed": p["trades_suppressed"],
                    "total_fees_eur": p["total_fees_eur"],
                    "ex_ante_vol": round(float(p["ex_ante_vol"]), 4),
                    "diversification_ratio": round(float(p["diversification_ratio"]), 4),
                    "effective_n": round(float(p["effective_n"]), 4),
                    "etf_overlap_pct": p["etf_overlap_pct"],
                    "realized_gain_total_eur": p["realized_gain_total_eur"],
                    "ok": not bad_pos and fee_ok and bud_ok,
                }
            )
        EVIDENCE["proposals"] = proposal_summary
        check("all 5 optimizer proposals obey discrete & status constraints", constraints_ok, proposal_summary)

        # 8. Walk-forward evaluation, trial ledger, tearsheet & math spec
        ev = client.get("/api/data/v1/evaluation/portfolio-optimizer", headers=VIEWER_HDR)
        check("evaluation/portfolio-optimizer 200", ev.status_code == 200, ev.status_code)
        ev_doc = ev.json() if ev.status_code == 200 else {}
        diag = ev_doc.get("diagnostics") or {}
        EVIDENCE["walk_forward"] = {
            "hindsight_universe": diag.get("hindsight_universe"),
            "diversification_ratio": diag.get("diversification_ratio"),
            "rc_dispersion": diag.get("rc_dispersion"),
            "effective_n": diag.get("effective_n"),
            "etf_overlap_pct": diag.get("etf_overlap_pct"),
            "max_sector_weight": diag.get("max_sector_weight"),
            "trades_suppressed": diag.get("trades_suppressed"),
            "delta_sharpe_vs_ew": diag.get("delta_sharpe_vs_ew"),
            "sharpe": ((ev_doc.get("kpis") or {}).get("performance") or {}).get("sharpe"),
            "cagr": ((ev_doc.get("kpis") or {}).get("performance") or {}).get("cagr"),
            "max_drawdown": ((ev_doc.get("kpis") or {}).get("performance") or {}).get("max_drawdown"),
            "dsr": ((ev_doc.get("kpis") or {}).get("robustness") or {}).get("dsr"),
            "psr": ((ev_doc.get("kpis") or {}).get("robustness") or {}).get("psr"),
            "verdict": (ev_doc.get("verdict") or {}).get("decision"),
        }
        check(
            "walk-forward flags hindsight_universe=true",
            diag.get("hindsight_universe") is True,
            diag.get("hindsight_universe"),
        )

        tr = client.get("/api/data/v1/trials/portfolio-optimizer", headers=VIEWER_HDR).json()
        EVIDENCE["trial_ledger"] = {
            "intact": tr.get("intact"),
            "n_trials": tr.get("n_trials"),
            "lines": tr.get("lines"),
        }
        check(
            "trial ledger intact with n_trials >= 10", bool(tr.get("intact")) and int(tr.get("n_trials") or 0) >= 10, tr
        )

        ts = client.get("/api/data/v1/tearsheet/portfolio-optimizer", headers=VIEWER_HDR)
        check(
            "CSP tearsheet 200 with zero <script>",
            ts.status_code == 200
            and "<script" not in ts.text.lower()
            and "default-src 'none'" in ts.headers.get("content-security-policy", ""),
        )
        ms = client.get("/api/data/v1/math-specs/portfolio-optimizer", headers=VIEWER_HDR)
        check(
            "math-specs/portfolio-optimizer 200 with 5 sections",
            ms.status_code == 200 and len(ms.json().get("sections") or []) == 5,
        )

        # 9. Compare-engine latency probe (10 samples)
        lats = []
        for _ in range(10):
            t0 = time.perf_counter()
            r = client.get("/api/data/v1/compare/summary", headers=VIEWER_HDR)
            assert r.status_code == 200
            lats.append((time.perf_counter() - t0) * 1000.0)
        p50 = statistics.median(lats)
        p95 = sorted(lats)[int(0.95 * (len(lats) - 1))]
        EVIDENCE["compare_latency_ms"] = {"p50": round(p50, 1), "p95": round(p95, 1)}
        check("compare/summary p95 < 200 ms", p95 < 200.0, f"p50={p50:.1f}ms p95={p95:.1f}ms")

        # 10. Hot-plug cycle for universe-selector
        sh("uv", "run", "qsp", "module", "remove", "universe-selector")
        r_gone = client.get("/api/modules/universe-selector/health")
        check("hot-plug remove -> gateway 404 module_not_installed", r_gone.status_code == 404, r_gone.status_code)
        t0 = time.perf_counter()
        sh("uv", "run", "qsp", "module", "add", "universe-selector")
        t_add = round(time.perf_counter() - t0, 2)
        mods = {m["module_id"] for m in client.get("/api/control/v1/modules").json()}
        EVIDENCE["hotplug_universe_add_s"] = t_add
        check("hot-plug re-add restores universe-selector", "universe-selector" in mods, f"{t_add}s")

        # 11. Privacy Invariant 13 live check
        priv_path = ROOT / "config" / "portfolios" / "user_real_portfolio.toml"
        leaked = []
        if priv_path.is_file():
            priv = tomllib.loads(priv_path.read_text(encoding="utf-8"))
            demo_names = {str(p.get("name", "")).lower() for p in demo["positions"]}
            distinctive = [
                str(p["name"]).strip()
                for p in priv.get("positions", [])
                if len(str(p.get("name", "")).strip()) >= 14 and str(p["name"]).strip().lower() not in demo_names
            ]
            metrics_txt = client.get("/api/modules/portfolio-optimizer/metrics").text
            logs_txt = sh("docker", "logs", "--tail", "200", "qsp-data-hub", check_rc=False).stdout
            logs_txt += sh("docker", "logs", "--tail", "200", "qsp-portfolio-optimizer", check_rc=False).stdout
            ev_txt = json.dumps(EVIDENCE)
            for nm in distinctive:
                if nm in metrics_txt or nm in logs_txt or nm in ev_txt:
                    leaked.append("REDACTED_MATCH")
        EVIDENCE["privacy_invariant_13"] = {"leaks": len(leaked)}
        check("Privacy Invariant 13: 0 private leaks in metrics/logs/evidence", len(leaked) == 0, len(leaked))

    passed = sum(1 for r in RESULTS if r["ok"])
    total = len(RESULTS)
    EVIDENCE["summary"] = {"passed": passed, "total": total, "all_passed": passed == total}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(EVIDENCE, indent=2), encoding="utf-8")
    print(f"\nM8 Gate G9 Summary: {passed}/{total} PASS -> {OUT_JSON.relative_to(ROOT)}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
