"""M4 acceptance: course strategy S1 (cluster momentum) on the synthetic US equity market, against the live platform.

    uv run qsp up && uv run qsp run                     # the refresh adds the equity market to the snapshot
    uv run python scripts/verify_m4.py                  # all gates, writes docs/evidence/m4-verification.json
    uv run python scripts/verify_m4.py EQ FA              # selected gates only (no evidence file)

EQ  equity data    the snapshot carries equities.us.{ohlcv,universe,factors} next to crypto; the crypto partitions are
                   bit-identical to M3; the universe is point in time (200 members after every review, later events
                   invisible at an earlier as_of), delisted names stop trading and are missing from today's list;
                   the factor library is published with its lag
S1  strategy S1    run succeeded with 6 trials in the ledger; tutorial → hardened waterfall (5 steps) on the course
                   window; configuration chosen on the research window only, hold-out from 2022 reported apart;
                   model KPIs (silhouette, ARI, optimiser fallback rate, effective N) in range; online mode does not
                   schedule S1 (no keyless universe source), the simulated mode does
TT  time travel    S1 run as of the research end reproduces the full run's book up to that date bit for
                   bit (decisions never used later data); the deterministic full re-run restores the scorecard
FA  factors        FF5 + MOM attribution of S1 from the run's own snapshot (Newey-West): complete, and the answer
                   to "is the ML strategy only a disguised momentum factor?" is recorded
CAL calendars      crypto-only selection reproduces the M3 scorecard exactly (365 periods a year); the mixed selection
                   runs on the equity sessions (252), crypto weekends compounded into Monday (growth preserved);
                   scorecard DSR == decision DSR on the mixed calendar
TS1 tearsheet      S1 tearsheet through the gateway: strict CSP, factor attribution and the waterfall rendered
LAT latency        slider round trip with three strategies p95 < 200 ms; S1 evaluation and validation timed

Exit code 0 only if every gate passes.
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow.ipc as ipc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_m0_demo as v0
import verify_m3 as v3

ROOT, HTTP = v0.ROOT, v0.HTTP
check, sh, wait = v0.check, v0.sh, v0.wait
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE
rows, timed = v3.rows, v3.timed

S1, GARCH, TREND = "strat-cluster-momentum", "strat-garch-breakout", "strat-trend-carry"
CRYPTO = (GARCH, TREND)
DATA = "/api/data/v1"
EQUITY_CAPS = ("equities.us.ohlcv", "equities.us.universe", "equities.us.factors")
# partition digests of the M3 snapshot e4b49d22 (qsp.lock before M4): the equity market must not touch them
M3_CRYPTO_PARTITIONS = {
    "crypto.perp.funding": [
        "9b42663b4370e6fd6f8dd1ba8fa769d4db01afa7ab9956a032e38bb637035db1",
        "cd0c8b6582c517a3962b061625d4f6e29be1f6340688df0bdda846f54ba59ea3",
    ],
    "crypto.spot.ohlcv": [
        "0fbe044c47d9295b0eed731e10b2334f002e3cc7f2fae6af16e7e6b243e7ff6d",
        "111f6094d4a4197af509359ae51c0b9667ee0dd13a3d59ab53e5532fa45e4d5e",
        "295e1bf1cf282b3f1e130c8b99188151b615b6ee5dc8d358eaf782527d961776",
    ],
}
RESEARCH_END = "2021-12-31T23:59:59Z"
# the M3 scorecard of the two crypto strategies (docs/evidence/m3-verification.json as of M3, snapshot e4b49d22)
M3_SCORECARD = {
    GARCH: {"sharpe": 2.075151896326685, "dsr": 0.12820482002092193},
    TREND: {"sharpe": 0.45761442644401473, "dsr": 0.6278932517770949},
}


def get(path: str, **params: Any) -> Any:
    r = HTTP.get(DATA + path, params=params)
    r.raise_for_status()
    return r.json()


def dataset(cap: str, as_of: str, **params: Any) -> pd.DataFrame:
    r = HTTP.get(f"{DATA}/datasets/{cap}", params={"as_of": as_of, "limit": 100_000, **params})
    r.raise_for_status()
    return ipc.open_stream(io.BytesIO(r.content)).read_all().to_pandas()


def active_snapshot() -> dict[str, Any]:
    state = get("/state")
    return get(f"/snapshots/{state['active_snapshots'][state['mode']]}")


def latest_run(module_id: str) -> dict[str, Any]:
    snap = active_snapshot()["snapshot_hash"]
    runs = [r for r in get("/runs", module_id=module_id) if r["snapshot_hash"] == snap]
    return runs[-1]


def pipeline(modules: list[str], as_of: str | None = None) -> dict[str, Any]:
    body = {"modules": modules, "refresh": False, "as_of": as_of}
    pid = HTTP.post("/api/control/v1/pipeline/run", json=body).json()["pipeline_id"]
    while True:
        p = HTTP.get(f"/api/control/v1/pipeline/{pid}").json()
        if p["status"] != "running":
            return p
        time.sleep(1.0)


def members_after_replay(uni: pd.DataFrame) -> list[int]:
    members: set[str] = set()
    sizes = []
    for _, day in uni.sort_values(["event_time", "member"]).groupby("event_time"):
        for row in day.itertuples():
            (members.add if row.member else members.discard)(row.symbol)
        sizes.append(len(members))
    return sizes


# ---------------------------------------------------------------------------------------------------
# D – data
# ---------------------------------------------------------------------------------------------------


def gate_d() -> None:
    print("\nEQ  equity data")
    snap = active_snapshot()
    caps = snap["capabilities"]
    check("EQ", "snapshot carries the three equity capabilities", set(EQUITY_CAPS) <= set(caps), sorted(caps))
    same = {cap: caps.get(cap, {}).get("partitions") == digests for cap, digests in M3_CRYPTO_PARTITIONS.items()}
    check("EQ", "crypto partitions bit-identical to the M3 snapshot (own seed stream)", all(same.values()), same)
    as_of = snap["max_event_time"]
    uni = dataset("equities.us.universe", as_of, revisions="all")
    sizes = members_after_replay(uni)
    check("EQ", f"index has 200 members after each of {len(sizes)} membership dates", set(sizes) == {200}, set(sizes))
    lag = (uni["knowledge_time"] - uni["event_time"]).max()
    check("EQ", f"membership changes are known 0–3 days after they happen (max {lag})", lag <= pd.Timedelta(days=3))
    past = dataset("equities.us.universe", "2015-01-01T00:00:00Z", revisions="all")
    check(
        "EQ",
        "an earlier as_of hides later membership events (barrier 1)",
        len(past) < len(uni) and past["knowledge_time"].max() <= pd.Timestamp("2015-01-01", tz="UTC"),
        f"{len(past)} of {len(uni)} events",
    )
    today: set[str] = set()
    for row in uni.sort_values(["event_time", "member"]).itertuples():
        (today.add if row.member else today.discard)(row.symbol)
    removed = sorted(set(uni.loc[~uni["member"], "symbol"]))
    recent = dataset("equities.us.ohlcv", as_of, symbols=",".join(removed), start="2026-11-01T00:00:00Z")
    trading = set(recent["symbol"])
    delisted = [s for s in removed if s not in trading]
    EVIDENCE["universe"] = {
        "events": len(uni),
        "membership_dates": len(sizes),
        "removed": len(removed),
        "delisted": len(delisted),
        "members_today": len(today),
    }
    check(
        "EQ",
        f"{len(delisted)} delisted names stopped trading and are missing from today's list (survivorship)",
        len(delisted) >= 10 and not set(delisted) & today,
        delisted[:5],
    )
    f = dataset("equities.us.factors", "2020-06-30T00:00:00Z", revisions="all")
    last = f["event_time"].max()
    check(
        "EQ",
        f"factor library as of 2020-06-30 ends {last.date()} (publication lag ≥ 60 days)",
        last <= pd.Timestamp("2020-06-30", tz="UTC") - pd.Timedelta(days=60),
    )
    check("EQ", "factors FF5 + MOM + RF", set(f["symbol"]) == {"MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"})


# ---------------------------------------------------------------------------------------------------
# S – strategy S1
# ---------------------------------------------------------------------------------------------------


def gate_s() -> None:
    print("\nS1  strategy S1")
    run = latest_run(S1)
    diag = run["params"]["diagnostics"]
    EVIDENCE["s1_run"] = {"run_id": run["run_id"], "diagnostics": diag}
    ledger = get(f"/trials/{S1}")
    check(
        "S1",
        f"ledger: N = {ledger['n_trials']} == 6 configurations, chain intact",
        ledger["n_trials"] == 6 and ledger["intact"],
        ledger["head"][:12],
    )
    wf = diag.get("waterfall") or []
    check(
        "S1",
        "tutorial → hardened waterfall with 5 steps on the course window",
        len(wf) == 5 and wf[0]["step"].startswith("course setup") and all(w["sharpe"] is not None for w in wf),
        [round(w["sharpe"], 3) for w in wf],
    )
    check(
        "S1",
        f"survivorship bias visible: course setup Sharpe {wf[0]['sharpe']:.3f} > point-in-time {wf[1]['sharpe']:.3f}",
        wf[0]["sharpe"] > wf[1]["sharpe"],
    )
    sel = (diag["selected_k"], diag["selected_weighting"])
    check(
        "S1",
        f"configuration k={sel[0]}, {sel[1]} chosen on the research window only",
        sel[0] in (3, 4, 5) and sel[1] in ("max_sharpe", "equal") and "research window" in diag["selection"],
        diag["selection"],
    )
    check(
        "S1",
        f"hold-out from {str(diag['holdout_start'])[:10]} reported apart (Sharpe {diag['holdout_sharpe']:.2f})",
        str(diag["holdout_start"]) >= "2022-01-01" and diag["holdout_sharpe"] is not None,
    )
    kpis = {
        "silhouette": -1 <= diag["silhouette"] <= 1,
        "cluster_stability_ari": -1 <= diag["cluster_stability_ari"] <= 1,
        "optimizer_fallback_rate": 0 <= diag["optimizer_fallback_rate"] <= 1,
        "effective_n": diag["effective_n"] >= 5,
    }
    check(
        "S1",
        "model KPIs in range: silhouette, ARI, fallback rate, effective N ≥ 5",
        all(kpis.values()),
        {k: round(diag[k], 3) for k in kpis},
    )
    check(
        "S1",
        f"{diag['months']} monthly decisions, today's index has {diag['universe_today']} members",
        diag["months"] >= 120 and diag["universe_today"] == 200,
    )
    online = HTTP.get("/api/control/v1/capabilities", params={"data_mode": "online"}).json()
    simulated = HTTP.get("/api/control/v1/capabilities", params={"data_mode": "simulated"}).json()
    check(
        "S1",
        "data modes: S1 scheduled in simulated, not in online (no keyless universe source)",
        S1 in simulated["consumers"] and S1 not in online["consumers"],
        {"online_consumers": online["consumers"]},
    )


# ---------------------------------------------------------------------------------------------------
# C – causality (time travel)
# ---------------------------------------------------------------------------------------------------


def _series(run_id: str) -> pd.Series:
    doc = get(f"/evaluation/{S1}", runs=run_id, cost_bps=0)
    return pd.Series(doc["series"]["net"], index=pd.DatetimeIndex(doc["series"]["t"]))


def gate_c() -> None:
    print("\nTT  time travel (causality)")
    full = latest_run(S1)
    t0 = time.perf_counter()
    p = pipeline([S1], as_of=RESEARCH_END)
    dt = time.perf_counter() - t0
    check("TT", f"S1 run as of {RESEARCH_END[:10]} succeeded ({dt:.0f} s)", p["status"] == "succeeded", p["runs"])
    cut = latest_run(S1)
    a, b = _series(full["run_id"]), _series(cut["run_id"])
    a = a[a.index <= b.index.max()]
    same = len(a) == len(b) and bool((a.index == b.index).all()) and bool((a.to_numpy() == b.to_numpy()).all())
    EVIDENCE["time_travel"] = {"full": full["run_id"], "as_of_run": cut["run_id"], "rows_compared": len(b)}
    check(
        "TT",
        f"book up to the research end identical bit for bit ({len(b)} days)",
        same,
        float(np.max(np.abs(a.to_numpy() - b.to_numpy()))) if len(a) == len(b) else (len(a), len(b)),
    )
    p = pipeline([S1])
    after = latest_run(S1)
    c = _series(after["run_id"])
    full_s = _series(full["run_id"])
    check(
        "TT",
        "deterministic full re-run restores the scorecard",
        p["status"] == "succeeded" and c.equals(full_s),
        after["run_id"],
    )


# ---------------------------------------------------------------------------------------------------
# F – factor attribution
# ---------------------------------------------------------------------------------------------------


def gate_f() -> None:
    print("\nFA  factor attribution")
    doc = get(f"/evaluation/{S1}")
    fa = doc.get("factor_attribution") or {}
    names = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]
    check(
        "FA",
        "FF5 + MOM regression with Newey-West t-values",
        fa.get("coef") and list(fa["coef"])[1:] == names,
        fa.get("model"),
    )
    check(
        "FA",
        f"n = {fa.get('n')} daily observations from the run's snapshot",
        (fa.get("n") or 0) >= 2000,
        f"{str(fa.get('start'))[:10]} → {str(fa.get('end'))[:10]}",
    )
    mom, t = fa["coef"]["MOM"], fa["t_nw"]["MOM"]
    alpha, at = fa["alpha_ann"], fa["alpha_t"]
    EVIDENCE["factor_attribution"] = {
        "coef": fa["coef"],
        "t_nw": fa["t_nw"],
        "r2": fa["r2"],
        "alpha_ann": alpha,
        "significant": fa["significant"],
    }
    disguised = t > 2 and abs(at) < 2
    answer = (
        "yes – momentum explains it, no significant alpha left"
        if disguised
        else ("partly – significant momentum loading, alpha remains" if t > 2 else "no significant momentum loading")
    )
    EVIDENCE["factor_attribution"]["answer"] = answer
    check(
        "FA",
        f"MOM loading {mom:.3f} (t {t:.1f}), alpha {alpha:.2%} p.a. (t {at:.1f}), R² {fa['r2']:.2f}: {answer}",
        math.isfinite(mom) and math.isfinite(alpha),
    )
    market = fa["coef"]["MKT_RF"]
    check(
        "FA",
        f"long-only equity book carries market beta ({market:.2f}, t {fa['t_nw']['MKT_RF']:.1f})",
        market > 0.5 and fa["t_nw"]["MKT_RF"] > 2,
    )


# ---------------------------------------------------------------------------------------------------
# K – calendars
# ---------------------------------------------------------------------------------------------------


def gate_k() -> None:
    print("\nCAL calendars")
    ref = M3_SCORECARD
    crypto = {"modules": ",".join(CRYPTO)}
    s = get("/compare/summary", **crypto)
    got = rows(s)
    dev = {m: max(abs(got[m]["sharpe"] - ref[m]["sharpe"]), abs(got[m]["dsr"] - ref[m]["dsr"])) for m in CRYPTO}
    EVIDENCE["crypto_vs_m3"] = dev
    check(
        "CAL",
        "crypto-only selection: 365 periods a year, Sharpe and DSR equal to the M3 evidence (≤ 1e-12)",
        s["period"]["periods_per_year"] == 365.0 and max(dev.values()) <= 1e-12,
        dev,
    )
    both = {"modules": ",".join((*CRYPTO, S1))}
    mixed = get("/compare/summary", **both)
    eq = get(f"/evaluation/{S1}", cost_bps=10)
    n_sessions = sum(mixed["period"]["start"] <= t <= mixed["period"]["end"] for t in eq["series"]["t"])
    EVIDENCE["mixed_period"] = mixed["period"]
    check(
        "CAL",
        f"mixed selection on the equity sessions: {mixed['period']['n']} rows, 252 periods a year",
        mixed["period"]["periods_per_year"] == 252.0 and mixed["period"]["n"] == n_sessions,
        mixed["period"],
    )
    full = {x["module_id"]: x for x in get("/charts/timeseries", **crypto, cost_bps=10, max_points=5000)["series"]}
    aligned = {x["module_id"]: x for x in get("/charts/timeseries", **both, cost_bps=10, max_points=5000)["series"]}
    worst = 0.0
    for m in CRYPTO:
        t = pd.to_datetime(full[m]["equity"]["t"], unit="s")
        v = pd.Series(full[m]["equity"]["v"], index=t)
        ta = pd.to_datetime(aligned[m]["equity"]["t"], unit="s")
        start, end = ta[0], ta[-1]
        before = v[v.index < start]
        g_full = v[end] / (before.iloc[-1] if len(before) else 1.0)
        g_mixed = aligned[m]["equity"]["v"][-1]
        worst = max(worst, abs(g_mixed / g_full - 1))
    EVIDENCE["weekend_compounding_max_rel_dev"] = worst
    check(
        "CAL",
        "crypto growth over the common period preserved (weekends compounded into Monday)",
        worst < 1e-9,
        f"{worst:.1e}",
    )
    val = rows(get("/compare/validation", **both))
    d = {m: abs(rows(mixed)[m]["dsr"] - val[m]["dsr"]) for m in (*CRYPTO, S1)}
    check("CAL", "scorecard DSR == decision DSR on the mixed calendar", max(d.values()) <= 1e-12, d)


# ---------------------------------------------------------------------------------------------------
# TS – tearsheet
# ---------------------------------------------------------------------------------------------------


def gate_ts() -> None:
    print("\nTS1 tearsheet")
    viewer = httpx.Client(base_url=v0.BASE, timeout=60)
    r = viewer.get(f"{DATA}/tearsheet/{S1}")
    page, csp = r.text, r.headers.get("content-security-policy", "")
    check(
        "TS1",
        "S1 tearsheet as viewer through the gateway: 200, strict CSP, no script",
        r.status_code == 200 and csp.startswith("default-src 'none'") and "<script" not in page.lower(),
        r.status_code,
    )
    for needle in ("Factor attribution", "MOM", "Model diagnostics", "waterfall", "course setup", "holdout sharpe"):
        check("TS1", f"tearsheet contains '{needle}'", needle.lower() in page.lower())
    (ROOT / ".qsp" / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / ".qsp" / "reports" / f"{S1}-tearsheet.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------------------------------
# P – latency
# ---------------------------------------------------------------------------------------------------


def gate_p() -> None:
    print("\nLAT latency")
    aums = (0, 1e6, 1e7, 1e8)
    # a fresh risk scale per run: the data-hub caches frames by parameters, so a repeated run would measure warm
    # caches. Within one step the scorecard and the curves share the parameters, as in the workbench.
    scale = 1.0 + time.time_ns() % 997 / 1e6

    sel = ",".join((*CRYPTO, S1))  # pinned: later milestones add strategies to the default selection

    def slider(i: int) -> None:
        q = {"modules": sel, "cost_bps": i % 26, "aum": aums[i % len(aums)], "risk_scale": scale}
        HTTP.get(f"{DATA}/compare/summary", params=q).raise_for_status()
        HTTP.get(f"{DATA}/charts/timeseries", params={**q, "max_points": 1200}).raise_for_status()

    slider(0)
    lat = EVIDENCE["slider_roundtrip_ms"] = timed(slider, 40)
    check("LAT", "slider round trip with three strategies p95 < 200 ms", lat["p95"] < 200, lat)
    for name, path in (
        ("validation", f"/compare/validation?modules={sel}"),
        ("evaluation S1", f"/evaluation/{S1}"),
        ("tearsheet S1", f"/tearsheet/{S1}"),
    ):
        t = EVIDENCE[f"{name}_ms"] = timed(lambda i, p=path: HTTP.get(DATA + p, params={"cost_bps": 10 + i % 5}), 6)
        check("LAT", f"{name} timed (p50 {t['p50']} ms, p95 {t['p95']} ms; budget 5 s)", t["p95"] < 5000, t)


# gate names are unique across milestones (M2 has C and S, M3 has K, TS and P)
GATES = {"EQ": gate_d, "S1": gate_s, "TT": gate_c, "FA": gate_f, "CAL": gate_k, "TS1": gate_ts, "LAT": gate_p}


def main() -> int:
    t0 = time.time()
    args = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    if not [r for r in get("/runs", module_id=S1) if r["snapshot_hash"] == active_snapshot()["snapshot_hash"]]:
        print(f"no {S1} result on the active snapshot – run `uv run qsp run` first")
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
        path = ROOT / "docs" / "evidence" / "m4-verification.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M4 CHECKS PASSED" if passed else "SOME M4 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
