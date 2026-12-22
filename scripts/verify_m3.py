"""M3 acceptance: the research core (costs, KPIs, validation, trial registry, tearsheet) against the live platform.

    uv run qsp up && uv run qsp run --no-refresh
    uv sync --group parity                              # quantstats, the independent reference for gate K
    uv run python scripts/verify_m3.py                  # all gates, writes docs/evidence/m3-verification.json
    uv run python scripts/verify_m3.py K I              # selected gates only (no evidence file)

K  KPI parity        the served section-8 scorecard is recomputed from its own JSON with the local qsp_core
                     (<= 1e-9) and against quantstats; scorecard DSR == decision DSR (same calendar, same N)
T  trial registry    hash-chained ledger intact, N == grid size >= declaration; a deterministic re-run adds
                     evaluations but no trials and leaves the scorecard unchanged; `qsp trials` verifies the chain
V  validation        CSCV over all C(16,8) = 12 870 splits, walk-forward OOS/IS, committee decision per strategy;
                     time travel: an evaluation as of a past date ends on or before that date
I  impact & costs    square-root impact present; Sharpe falls monotonically with capital; frictionless >= base >=
                     stress; capacity curve and break-even cost reported
TS tearsheet         tearsheet through the gateway with the injected viewer token: 200, strict CSP, no script,
                     no external reference; `qsp tearsheet --json` writes HTML + KPI JSON; output deterministic
P  latency           cost / capital slider round trip p95 < 200 ms; validation, evaluation and tearsheet timed

Exit code 0 only if every gate passes. The scorecard is not changed: the re-run in T reproduces the same results.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_m0_demo as v0

sys.path.insert(0, str(v0.ROOT / "libs" / "qsp_core" / "src"))
from qsp_core import metrics

ROOT, CFG, HTTP = v0.ROOT, v0.CFG, v0.HTTP
check, sh, qsp, wait = v0.check, v0.sh, v0.qsp, v0.wait
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE

GARCH, TREND = "strat-garch-breakout", "strat-trend-carry"
STRATEGIES = (GARCH, TREND)
DATA = "/api/data/v1"
TOL = 1e-9


def skip(gate: str, name: str, why: str) -> None:
    RESULTS.append({"gate": gate, "check": name, "passed": True, "skipped": True, "detail": why})
    print(f"  \033[33mSKIP\033[0m  {gate}  {name}  – {why}")


# The M3 gates are about these two strategies: pin the selection, so modules added later (S1 in M4, on another
# calendar) do not change the numbers this script verifies.
SELECTION = {"modules": ",".join(STRATEGIES)}


def get(path: str, **params: Any) -> Any:
    if path.startswith(("/compare", "/charts")):
        params = {**SELECTION, **params}
    r = HTTP.get(DATA + path, params=params)
    r.raise_for_status()
    return r.json()


def rows(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {s["module_id"]: s for s in doc["strategies"]}


def flat(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        elif isinstance(v, list | tuple):
            out.update({f"{key}[{i}]": x for i, x in enumerate(v)})
        else:
            out[key] = v
    return out


def diff(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, list[str]]:
    """Largest relative deviation over the numeric keys of ``a`` and the keys that differ in kind."""
    worst, bad = 0.0, []
    for k, x in a.items():
        y = b.get(k)
        if x is None or y is None or isinstance(x, bool | str):
            if x != y:
                bad.append(k)
            continue
        d = abs(float(x) - float(y)) / max(1.0, abs(float(x)))
        worst = max(worst, d)
        if d > TOL:
            bad.append(k)
    return worst, bad


def timed(fn, n: int) -> dict[str, float]:
    lat = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    return {"p50": round(statistics.median(lat), 1), "p95": round(lat[max(0, math.ceil(0.95 * n) - 1)], 1), "n": n}


# ---------------------------------------------------------------------------------------------------
# K – KPI parity
# ---------------------------------------------------------------------------------------------------


def gate_k() -> None:
    print("\nK  KPI parity")
    summary, val = rows(get("/compare/summary")), rows(get("/compare/validation"))
    for m in STRATEGIES:
        doc = get(f"/evaluation/{m}")
        s = doc["series"]
        net, rf = np.asarray(s["net"], float), np.asarray(s["rf"], float)
        bench = np.asarray(s["benchmark"], float) if s.get("benchmark") else None
        local = metrics.full_kpis(
            net,
            doc["period"]["periods_per_year"],
            rf=rf,
            benchmark=bench,
            n_trials=int(doc["trials"]["n_trials"]),
            var_sr=doc["trials"]["var_sr"],
            bootstrap=1000,
        )
        cats = ("performance", "risk", "robustness", "relative")
        served = flat({c: doc["kpis"][c] for c in cats})
        worst, bad = diff(served, flat({c: local[c] for c in cats}))
        EVIDENCE.setdefault("kpi_parity", {})[m] = {"keys": len(served), "max_rel_dev": worst}
        check("K", f"{m}: {len(served)} served KPIs recomputed from the JSON (≤ 1e-9)", not bad, bad or worst)
        need = {"performance", "risk", "robustness", "relative", "implementability"}
        check("K", f"{m}: all five section-8 KPI categories present", need <= set(doc["kpis"]), sorted(doc["kpis"]))
        try:
            import pandas as pd
            import quantstats as qs
        except ImportError:
            skip("K", f"{m}: quantstats parity", "run `uv sync --group parity` first")
        else:
            ppy = doc["period"]["periods_per_year"]
            r = pd.Series(net, index=pd.DatetimeIndex(s["t"]))
            ex = r - rf
            perf, risk = doc["kpis"]["performance"], doc["kpis"]["risk"]
            pairs = {
                "sharpe": (perf["sharpe"], qs.stats.sharpe(ex, periods=ppy)),
                "ann_vol": (perf["ann_vol"], qs.stats.volatility(r, periods=ppy)),
                # higher moments of the excess series: the same moments that enter PSR / DSR
                "skew": (risk["skew"], qs.stats.skew(ex)),
                "excess kurtosis": (risk["kurtosis"] - 3.0, qs.stats.kurtosis(ex)),
                "compounded return": (float(np.prod(1 + net) - 1), qs.stats.comp(r)),
            }
            if net[0] > 0:  # quantstats measures drawdowns from the first close, qsp_core from the start capital
                pairs["max_drawdown"] = (perf["max_drawdown"], qs.stats.max_drawdown(r))
            dev = {k: abs(a - b) / max(1.0, abs(a)) for k, (a, b) in pairs.items()}
            EVIDENCE["kpi_parity"][m]["quantstats_max_rel_dev"] = max(dev.values())
            check(
                "K",
                f"{m}: {len(pairs)} KPIs match quantstats {qs.__version__} (≤ 1e-9)",
                max(dev.values()) <= TOL,
                {k: f"{v:.1e}" for k, v in dev.items()},
            )
        sd, vd = summary[m]["dsr"], val[m]["dsr"]
        check("K", f"{m}: scorecard DSR == decision DSR ({sd:.4f})", math.isclose(sd, vd, abs_tol=1e-12), vd)


# ---------------------------------------------------------------------------------------------------
# T – trial registry
# ---------------------------------------------------------------------------------------------------


def gate_t() -> None:
    print("\nT  trial registry")
    before = {m: get(f"/trials/{m}") for m in STRATEGIES}
    grid = {m: rows(get("/compare/summary"))[m]["trials"]["grid_size"] for m in STRATEGIES}
    for m, t in before.items():
        check("T", f"{m}: ledger hash chain intact ({t['lines']} lines)", t["intact"], t["head"][:12])
        check(
            "T",
            f"{m}: N = {t['n_trials']} == grid size {grid[m]} ≥ declared {t['declared']}",
            t["n_trials"] == grid[m] >= t["declared"],
        )
    sharpe_before = rows(get("/compare/summary"))[GARCH]["sharpe"]
    pipe = v0.pipeline([GARCH], refresh=False)
    after = get(f"/trials/{GARCH}")
    b = before[GARCH]
    EVIDENCE["rerun"] = {
        "pipeline": pipe["pipeline_id"],
        "status": pipe["status"],
        "evaluations": [b["evaluations"], after["evaluations"]],
        "n_trials": [b["n_trials"], after["n_trials"]],
    }
    check("T", f"re-run of {GARCH} succeeded", pipe["status"] == "succeeded", pipe["pipeline_id"])
    check(
        "T",
        f"re-run adds evaluations ({b['evaluations']} → {after['evaluations']}) "
        f"but no trials (N = {after['n_trials']})",
        after["evaluations"] == b["evaluations"] + grid[GARCH] and after["n_trials"] == b["n_trials"],
    )
    check("T", "chain still intact, head moved", after["intact"] and after["head"] != b["head"], after["head"][:12])
    sharpe_after = rows(get("/compare/summary"))[GARCH]["sharpe"]
    check("T", "deterministic re-run: scorecard Sharpe unchanged", sharpe_after == sharpe_before, sharpe_after)
    p = qsp("trials", GARCH, check=False)
    check("T", "`qsp trials` verifies the chain (exit 0)", p.returncode == 0, p.stdout.strip().splitlines()[-1:])


# ---------------------------------------------------------------------------------------------------
# V – validation
# ---------------------------------------------------------------------------------------------------


def gate_v() -> None:
    print("\nV  validation")
    val = rows(get("/compare/validation"))
    EVIDENCE["validation"] = val
    for m in STRATEGIES:
        doc = get(f"/evaluation/{m}")
        pbo, wf = doc["pbo"], doc["walk_forward"]
        check(
            "V",
            f"{m}: CSCV over {pbo.get('n_combinations')} splits (S = {pbo.get('n_splits')}, {pbo.get('n_configs')} "
            f"configs), PBO = {pbo.get('pbo'):.3f}",
            pbo.get("n_combinations") == math.comb(pbo.get("n_splits", 0), pbo.get("n_splits", 0) // 2) > 0,
        )
        check("V", f"{m}: walk-forward with {len(wf.get('windows', []))} OOS windows", len(wf.get("windows", [])) >= 2)
        row = val[m]
        check(
            "V",
            f"{m}: committee decision '{row['decision']}' from six criteria",
            row["decision"] in {"fund", "watch", "reject", "insufficient_data"} and len(row["criteria"]) == 6,
            row["criteria"],
        )
    check("V", "GARCH grid is not overfit (PBO < 0.2)", val[GARCH]["pbo"] < 0.2, val[GARCH]["pbo"])
    check("V", "CSCV uses all C(16,8) = 12 870 splits", get(f"/evaluation/{GARCH}")["pbo"]["n_combinations"] == 12870)
    as_of = "2026-06-01T00:00:00Z"
    tt = get(f"/evaluation/{GARCH}", as_of=as_of)
    end = tt["period"]["end"]
    check("V", f"time travel: evaluation as of {as_of[:10]} ends {end[:10]}", end <= as_of.replace("T", " ")[:19], end)


# ---------------------------------------------------------------------------------------------------
# I – impact, costs & capacity
# ---------------------------------------------------------------------------------------------------


def gate_i() -> None:
    print("\nI  impact, costs & capacity")
    by_aum = {a: rows(get("/compare/summary", aum=a)) for a in (0, 1e6, 1e8)}
    for m in STRATEGIES:
        s0 = by_aum[0][m]
        check("I", f"{m}: square-root impact inputs published", s0["has_impact_model"])
        sh_ = [by_aum[a][m]["sharpe"] for a in (0, 1e6, 1e8)]
        check(
            "I",
            f"{m}: Sharpe falls with capital $0 / $1 m / $100 m: " + " / ".join(f"{x:.2f}" for x in sh_),
            sh_[0] > sh_[1] > sh_[2],
        )
        doc = get(f"/evaluation/{m}")
        sc = {x["name"]: x["sharpe"] for x in doc["cost_scenarios"]}
        names = list(sc)
        check(
            "I",
            f"{m}: cost scenarios " + " ≥ ".join(f"{n} {sc[n]:.2f}" for n in names),
            all(sc[a] >= sc[b] for a, b in itertools.pairwise(names)),
        )
        cap = doc["capacity"]
        check(
            "I",
            f"{m}: capacity curve ({len(cap.get('points', []))} points), half-Sharpe capital "
            f"{cap.get('capacity_half_sharpe')}" + (" (below the grid)" if cap.get("below_grid") else ""),
            len(cap.get("points", [])) >= 5 and "below_grid" in cap,
        )
        be = s0["breakeven_cost_bps"]
        check("I", f"{m}: break-even cost {be:.1f} bps reported", be is not None and be > 0)
        EVIDENCE.setdefault("costs", {})[m] = {
            "sharpe_by_aum": dict(zip(("0", "1e6", "1e8"), sh_, strict=True)),
            "cost_scenarios": sc,
            "capacity_half_sharpe": cap.get("capacity_half_sharpe"),
            "below_grid": cap.get("below_grid"),
            "breakeven_cost_bps": be,
        }


# ---------------------------------------------------------------------------------------------------
# TS – tearsheet & report
# ---------------------------------------------------------------------------------------------------

EXTERNAL = re.compile(r"""(?:src|href|url)\s*[=(]\s*["']?\s*(?:https?:)?//""", re.I)


def gate_ts() -> None:
    print("\nTS tearsheet & report")
    edge = httpx.Client(base_url=v0.BASE, timeout=120)  # no token: the gateway injects the viewer token
    r = edge.get(f"{DATA}/tearsheet/{GARCH}")
    page = r.text
    ctype = r.headers.get("content-type")
    check("TS", "tearsheet through the gateway as viewer: 200 text/html", r.status_code == 200, ctype)
    csp = r.headers.get("content-security-policy", "")
    check("TS", "strict CSP (default-src 'none')", csp.startswith("default-src 'none'") and "script" not in csp, csp)
    check("TS", "no script, no external reference", "<script" not in page.lower() and not EXTERNAL.search(page))
    check("TS", "Cache-Control: no-store", r.headers.get("cache-control") == "no-store")
    EVIDENCE["tearsheet"] = {"bytes": len(r.content), "csp": csp}
    for needle in ("Walk-forward", "PBO", "Capacity", "Provenance"):
        check("TS", f"tearsheet contains '{needle}'", needle.lower() in page.lower())
    p = qsp("tearsheet", GARCH, "--json", check=False)
    html, js = ROOT / ".qsp" / "reports" / f"{GARCH}.html", ROOT / ".qsp" / "reports" / f"{GARCH}.json"
    ok = p.returncode == 0 and html.exists() and js.exists()
    body = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    check("TS", "`qsp tearsheet --json` writes HTML + KPI JSON (git-ignored .qsp/reports)", ok, p.stderr.strip()[-200:])
    check("TS", "KPI JSON carries the run manifest, not the raw series", "manifest" in body and "series" not in body)
    a, b = get(f"/evaluation/{GARCH}"), get(f"/evaluation/{GARCH}")
    for d in (a, b):
        d.pop("generated_at", None)
        d.get("manifest", {}).pop("generated_at", None)
    check("TS", "evaluation is deterministic (identical apart from generated_at)", a == b)


# ---------------------------------------------------------------------------------------------------
# P – latency
# ---------------------------------------------------------------------------------------------------


def gate_p() -> None:
    print("\nP  latency")
    aums = (0, 1e6, 1e7, 1e8)
    # a fresh risk scale per run: the data-hub caches frames by parameters, so a repeated run would measure warm
    # caches. Within one step the scorecard and the curves share the parameters, as in the workbench.
    scale = 1.0 + time.time_ns() % 997 / 1e6

    def slider(i: int) -> None:
        q = {"cost_bps": i % 26, "aum": aums[i % len(aums)], "risk_scale": scale, **SELECTION}
        HTTP.get(f"{DATA}/compare/summary", params=q).raise_for_status()
        HTTP.get(f"{DATA}/charts/timeseries", params={**q, "max_points": 1200}).raise_for_status()

    lat = EVIDENCE["slider_roundtrip_ms"] = timed(slider, 40)
    check("P", "cost / capital slider round trip (summary + curves) p95 < 200 ms", lat["p95"] < 200, lat)
    for name, path in (
        ("validation", "/compare/validation"),
        ("evaluation", f"/evaluation/{GARCH}"),
        ("tearsheet", f"/tearsheet/{GARCH}"),
    ):
        t = EVIDENCE[f"{name}_ms"] = timed(
            lambda i, p=path: HTTP.get(DATA + p, params={"cost_bps": 10 + i % 5, **SELECTION}), 8
        )
        check("P", f"{name} timed (p50 {t['p50']} ms, p95 {t['p95']} ms; budget 5 s)", t["p95"] < 5000, t)


GATES = {"K": gate_k, "T": gate_t, "V": gate_v, "I": gate_i, "TS": gate_ts, "P": gate_p}


def main() -> int:
    t0 = time.time()
    args = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    missing = set(STRATEGIES) - {r["module_id"] for r in get("/runs")}
    if missing:
        print(f"no results for {sorted(missing)} – run `uv run qsp run --no-refresh` first")
        return 1
    for name in args or list(GATES):
        try:
            GATES[name]()
        except Exception as exc:
            check(name, f"{name} executed without errors", False, f"{exc.__class__.__name__}: {exc}")
    gate_status = {
        g: all(x["passed"] for x in RESULTS if x["gate"] == g) for g in dict.fromkeys(x["gate"] for x in RESULTS)
    }
    passed = all(x["passed"] for x in RESULTS)
    result = {
        "verified_at": datetime.now(UTC).isoformat(),
        "duration_s": round(time.time() - t0, 1),
        "passed": passed,
        "gates": gate_status,
        "skipped": [x["check"] for x in RESULTS if x.get("skipped")],
        "checks": RESULTS,
        "evidence": EVIDENCE,
        "environment": sh(
            "docker",
            "info",
            "--format",
            "{{.OperatingSystem}} | {{.KernelVersion}} | {{.NCPU}} CPU | server {{.ServerVersion}}",
        ).stdout.strip(),
    }
    if not args:
        path = ROOT / "docs" / "evidence" / "m3-verification.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M3 CHECKS PASSED" if passed else "SOME M3 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
