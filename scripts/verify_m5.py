"""M5 acceptance: course strategy S2 (attention) on synthetic Wikipedia page views, against the live platform.

    uv run qsp up && uv run qsp run                     # the refresh adds the page views to the snapshot
    uv run python scripts/verify_m5.py                  # all gates, writes docs/evidence/m5-verification.json
    uv run python scripts/verify_m5.py AT FA2           # selected gates only (no evidence file)

AT   attention data  the snapshot carries alt.attention.pageviews; every partition of the M4 snapshot (crypto,
                     equities, factors, rates) is bit-identical (own seed stream); a day's views are published 36 h
                     later and an earlier as_of hides them; coverage gaps exist (names without an article)
S2   strategy S2     run succeeded with 6 trials in the ledger; the signal KPIs are reported: Spearman IC with
                     t-value and IC-IR, decay over 1–3 months, quintile spread, coverage ratio, concentration per
                     variant; the waterfall (4 steps) and the honest finding of the course's eleven months (Sharpe
                     interval, PSR) are published; configuration chosen on the research window, hold-out apart;
                     S2 scheduled in the simulated mode, not online (no keyless price source for equities)
TT2  time travel     S2 run as of the research end reproduces the full run's book up to that date bit for bit; the
                     deterministic full re-run restores the scorecard
FA2  factors         FF5 + MOM attribution of S2: is attention a disguised factor? (answer recorded)
TS2  tearsheet       S2 tearsheet through the gateway: strict CSP, IC table, decay, quintiles, honest finding
LAT2 latency         slider round trip with four strategies p95 < 200 ms; S2 evaluation and tearsheet timed

Exit code 0 only if every gate passes.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_m0_demo as v0
import verify_m3 as v3
import verify_m4 as v4

ROOT, HTTP = v0.ROOT, v0.HTTP
check, sh = v0.check, v0.sh
RESULTS, EVIDENCE = v0.RESULTS, v0.EVIDENCE
rows, timed = v3.rows, v3.timed
get, dataset, active_snapshot, latest_run, pipeline = v4.get, v4.dataset, v4.active_snapshot, v4.latest_run, v4.pipeline

S2 = "strat-sentiment"
STRATEGIES = ("strat-garch-breakout", "strat-trend-carry", "strat-cluster-momentum", S2)
DATA = v4.DATA
RESEARCH_END = v4.RESEARCH_END
# sha256 of the sorted partition digests per capability in the M4 snapshot b77965917bd0 (qsp.lock before M5)
M4_PARTITIONS = {
    "crypto.perp.funding": "4050299da7c66cf92c8aa8483832803ad05ed222ef73bab90ea93fcdae2d0993",
    "crypto.spot.ohlcv": "e40953b1d1f8245dcaf215f15d2e593f07fa3241e6b66a7a207ac625c577e783",
    "equities.us.factors": "dc017a7a9e1d25d6c9354a01113d55d61064094405c035ad8e0f6fe009118421",
    "equities.us.ohlcv": "3e0f11155cb3d63352cdbba0230334e51ab48f97a0b02786e3935a2e7c32c722",
    "equities.us.universe": "b18465e7708163852ecaafe009342529cc4eae398029da0b4f0f435ccc1f3b91",
    "macro.us.rates": "0574d398656fc3124c879b460f8f95b434b51101acbd3eb2ef9a10022a3281e9",
}
SAMPLE = [f"EQ{i:03d}" for i in range(1, 261, 13)]  # 20 names


def digest(partitions: list[str]) -> str:
    return hashlib.sha256(json.dumps(sorted(partitions)).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------
# AT – attention data
# ---------------------------------------------------------------------------------------------------


def gate_at() -> None:
    print("\nAT  attention data")
    snap = active_snapshot()
    caps = snap["capabilities"]
    pv = caps.get("alt.attention.pageviews", {})
    check("AT", "snapshot carries alt.attention.pageviews", bool(pv), sorted(caps))
    same = {cap: digest(caps.get(cap, {}).get("partitions", [])) == d for cap, d in M4_PARTITIONS.items()}
    check(
        "AT",
        "all M4 partitions bit-identical: crypto, equities, factors, rates (own seed stream)",
        all(same.values()),
        same,
    )
    as_of = snap["max_event_time"]
    df = dataset("alt.attention.pageviews", as_of, symbols=",".join(SAMPLE), revisions="all")
    lag = (df["knowledge_time"] - df["event_time"]).unique()
    check(
        "AT",
        f"{len(df)} rows of {df['symbol'].nunique()} sample names: each day published 36 h later, stamped at 00:00",
        len(lag) == 1
        and lag[0] == pd.Timedelta(hours=36)
        and bool((df["event_time"] == df["event_time"].dt.normalize()).all()),
        [str(x) for x in lag],
    )
    start = df["event_time"].min()
    check(
        "AT",
        f"history from {start.date()} (Wikimedia's per-article API starts 2015-07), views ≥ 0",
        start == pd.Timestamp("2015-07-01", tz="UTC") and (df["views"] >= 0).all(),
    )
    cut = "2020-01-01T00:00:00Z"
    early = dataset("alt.attention.pageviews", cut, symbols=",".join(SAMPLE[:3]))
    last = early["event_time"].max()
    check(
        "AT",
        f"as of {cut[:10]} the last visible day is {last.date()} (barrier 1 with the publication lag)",
        last == pd.Timestamp("2019-12-30", tz="UTC") and early["knowledge_time"].max() <= pd.Timestamp(cut),
    )
    names_with_views = len(pv.get("partitions", []))
    names = len(caps["equities.us.ohlcv"]["partitions"])
    EVIDENCE["pageviews"] = {
        "partitions": names_with_views,
        "equity_names": names,
        "rows": pv.get("rows"),
        "sample_rows": len(df),
    }
    check(
        "AT",
        f"coverage gaps: {names - names_with_views} of {names} names have no article",
        0 < names - names_with_views < 0.15 * names,
    )


# ---------------------------------------------------------------------------------------------------
# S2 – strategy
# ---------------------------------------------------------------------------------------------------


def gate_s2() -> None:
    print("\nS2  strategy S2")
    run = latest_run(S2)
    diag = run["params"]["diagnostics"]
    EVIDENCE["s2_run"] = {"run_id": run["run_id"], "diagnostics": diag}
    ledger = get(f"/trials/{S2}")
    check(
        "S2",
        f"ledger: N = {ledger['n_trials']} == 6 configurations, chain intact",
        ledger["n_trials"] == 6 and ledger["intact"],
        ledger["head"][:12],
    )
    check(
        "S2",
        f"research IC {diag['ic_mean']:.3f} (t {diag['ic_t']:.1f}, IC-IR {diag['ic_ir']:.2f}, "
        f"{diag['ic_months']} months, hit rate {diag['ic_hit_rate']:.0%}): the planted effect is found",
        diag["ic_mean"] > 0 and diag["ic_t"] > 2 and diag["ic_months"] >= 60,
    )
    decay = [d["ic_mean"] for d in diag["ic_decay"]]
    check(
        "S2",
        "signal decays over 1–3 months: IC " + " → ".join(f"{x:.3f}" for x in decay),
        len(decay) == 3 and decay[0] > decay[1] > decay[2],
    )
    q = [x["mean_return"] for x in diag["quintile_monthly_return"]]
    check(
        "S2",
        f"quintile spread Q5−Q1 {diag['quintile_spread_annual']:.1%} p.a. (t {diag['quintile_spread_t']:.1f}), "
        "top quintile above bottom",
        len(q) == 5 and q[4] > q[0] and diag["quintile_spread_annual"] > 0,
        [round(x, 4) for x in q],
    )
    check(
        "S2",
        f"coverage ratio {diag['coverage_ratio']:.1%} of point-in-time members have a signal",
        0.7 < diag["coverage_ratio"] < 1.0,
    )
    conc = {c["variant"]: c for c in diag["concentration_by_variant"]}
    check(
        "S2",
        f"top-5 concentration: best five stock-months carry {conc['top5']['top5_stock_months_pnl_share']:.0%} of "
        f"the top-5 book's P&L (long-short {conc['long_short']['top5_stock_months_pnl_share']:.0%})",
        set(conc) == {"top5", "top10", "long_short"} and abs(conc["top5"]["effective_n"] - 5.0) < 1e-9,
    )
    wf = diag.get("waterfall") or []
    check(
        "S2",
        "tutorial → hardened waterfall with 4 steps (course window and research window)",
        len(wf) == 4 and wf[0]["step"].startswith("course setup") and all(w["sharpe_research"] is not None for w in wf),
        [(round(w["sharpe_course_window"], 2), round(w["sharpe_research"], 2), round(w["ic_research"], 3)) for w in wf],
    )
    check(
        "S2",
        f"the course's engagement level carries little information: research IC {wf[0]['ic_research']:.3f} vs "
        f"{wf[-1]['ic_research']:.3f} for abnormal attention",
        wf[-1]["ic_research"] > 2 * wf[0]["ic_research"],
    )
    hf = {h["setup"].split(" ")[0]: h for h in diag["honest_finding_course_window"]}
    course = hf["course"]
    check(
        "S2",
        f"honest finding: {course['months']} monthly returns give Sharpe {course['sharpe_annual']:.2f} with a 95 % "
        f"interval [{course['sharpe_lower_95']:.2f}, {course['sharpe_upper_95']:.2f}], "
        f"PSR {course['psr_vs_zero']:.2f}",
        course["months"] == 11 and course["sharpe_upper_95"] - course["sharpe_lower_95"] > 2.0,
        {k: hf[k]["sharpe_annual"] for k in hf},
    )
    check(
        "S2",
        f"{diag['selected_variant']}, {diag['selected_window_days']}-day window chosen on the research window only",
        diag["selected_variant"] in ("top5", "top10", "long_short") and "research window" in diag["selection"],
        diag["selection"],
    )
    check(
        "S2",
        f"hold-out from {str(diag['holdout_start'])[:10]} reported apart (Sharpe {diag['holdout_sharpe']:.2f}, "
        f"IC {diag['holdout_ic_mean']:.3f})",
        str(diag["holdout_start"]) >= "2022-01-01" and diag["holdout_sharpe"] is not None,
    )
    val = rows(get("/compare/validation", modules=S2))[S2]
    EVIDENCE["s2_decision"] = val
    check(
        "S2",
        f"committee decision at 10 bps: {val['decision']} (DSR {val['dsr']:.3f}, OOS/IS {val['oos_is_sharpe']:.2f}, "
        f"PBO {val['pbo']:.2f})",
        val["decision"] in ("adopt", "watch", "reject"),
        val["criteria"],
    )
    online = HTTP.get("/api/control/v1/capabilities", params={"data_mode": "online"}).json()
    simulated = HTTP.get("/api/control/v1/capabilities", params={"data_mode": "simulated"}).json()
    check(
        "S2",
        "data modes: S2 scheduled in simulated, not in online (equity prices need a keyed or contact-bound source)",
        S2 in simulated["consumers"] and S2 not in online["consumers"],
        {"online_consumers": online["consumers"]},
    )


# ---------------------------------------------------------------------------------------------------
# TT2 – time travel
# ---------------------------------------------------------------------------------------------------


def _series(run_id: str) -> pd.Series:
    doc = get(f"/evaluation/{S2}", runs=run_id, cost_bps=0)
    return pd.Series(doc["series"]["net"], index=pd.DatetimeIndex(doc["series"]["t"]))


def gate_tt2() -> None:
    print("\nTT2 time travel (causality)")
    full = latest_run(S2)
    t0 = time.perf_counter()
    p = pipeline([S2], as_of=RESEARCH_END)
    dt = time.perf_counter() - t0
    check("TT2", f"S2 run as of {RESEARCH_END[:10]} succeeded ({dt:.0f} s)", p["status"] == "succeeded", p["runs"])
    cut = latest_run(S2)
    a, b = _series(full["run_id"]), _series(cut["run_id"])
    a = a[a.index <= b.index.max()]
    same = len(a) == len(b) and bool((a.index == b.index).all()) and bool((a.to_numpy() == b.to_numpy()).all())
    EVIDENCE["time_travel"] = {"full": full["run_id"], "as_of_run": cut["run_id"], "rows_compared": len(b)}
    check(
        "TT2",
        f"book up to the research end identical bit for bit ({len(b)} days)",
        same,
        float(np.max(np.abs(a.to_numpy() - b.to_numpy()))) if len(a) == len(b) else (len(a), len(b)),
    )
    p = pipeline([S2])
    after = latest_run(S2)
    check(
        "TT2",
        "deterministic full re-run restores the scorecard",
        p["status"] == "succeeded" and _series(after["run_id"]).equals(_series(full["run_id"])),
        after["run_id"],
    )


# ---------------------------------------------------------------------------------------------------
# FA2 – factor attribution
# ---------------------------------------------------------------------------------------------------


def gate_fa2() -> None:
    print("\nFA2 factor attribution")
    fa = get(f"/evaluation/{S2}").get("factor_attribution") or {}
    check(
        "FA2",
        f"FF5 + MOM regression, n = {fa.get('n')} days from the run's snapshot",
        bool(fa.get("coef")) and (fa.get("n") or 0) >= 2000,
        fa.get("model"),
    )
    sig = fa.get("significant") or []
    alpha, at = fa["alpha_ann"], fa["alpha_t"]
    answer = (
        "no – no factor loads significantly, the alpha remains"
        if not sig and at > 2
        else f"partly – significant loadings on {', '.join(sig)}"
        if sig
        else "no factor loading, but no significant alpha either"
    )
    EVIDENCE["factor_attribution"] = {
        "coef": fa["coef"],
        "t_nw": fa["t_nw"],
        "r2": fa["r2"],
        "alpha_ann": alpha,
        "significant": sig,
        "answer": answer,
    }
    check(
        "FA2",
        f"alpha {alpha:.2%} p.a. (t {at:.1f}), R² {fa['r2']:.3f}, MOM t {fa['t_nw']['MOM']:.1f}: {answer}",
        math.isfinite(alpha),
    )
    check(
        "FA2",
        f"the published book is market-neutral when long-short (beta {fa['coef']['MKT_RF']:.3f})",
        EVIDENCE.get("s2_run", {}).get("diagnostics", {}).get("selected_variant", "long_short") != "long_short"
        or abs(fa["coef"]["MKT_RF"]) < 0.1,
    )


# ---------------------------------------------------------------------------------------------------
# TS2 – tearsheet
# ---------------------------------------------------------------------------------------------------


def gate_ts2() -> None:
    print("\nTS2 tearsheet")
    viewer = httpx.Client(base_url=v0.BASE, timeout=60)
    r = viewer.get(f"{DATA}/tearsheet/{S2}")
    page, csp = r.text, r.headers.get("content-security-policy", "")
    check(
        "TS2",
        "S2 tearsheet as viewer through the gateway: 200, strict CSP, no script",
        r.status_code == 200 and csp.startswith("default-src 'none'") and "<script" not in page.lower(),
        r.status_code,
    )
    for needle in (
        "Factor attribution",
        "ic mean",
        "ic decay",
        "quintile monthly return",
        "honest finding course window",
        "concentration by variant",
        "course setup",
    ):
        check("TS2", f"tearsheet contains '{needle}'", needle.lower() in page.lower())
    (ROOT / ".qsp" / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / ".qsp" / "reports" / f"{S2}-tearsheet.html").write_text(page, encoding="utf-8")


# ---------------------------------------------------------------------------------------------------
# LAT2 – latency
# ---------------------------------------------------------------------------------------------------


def gate_lat2() -> None:
    print("\nLAT2 latency")
    aums = (0, 1e6, 1e7, 1e8)
    scale = 1.0 + time.time_ns() % 997 / 1e6  # fresh parameters: cold frame cache, as in verify_m4
    sel = ",".join(STRATEGIES)

    def slider(i: int) -> None:
        q = {"modules": sel, "cost_bps": i % 26, "aum": aums[i % len(aums)], "risk_scale": scale}
        HTTP.get(f"{DATA}/compare/summary", params=q).raise_for_status()
        HTTP.get(f"{DATA}/charts/timeseries", params={**q, "max_points": 1200}).raise_for_status()

    slider(0)
    lat = EVIDENCE["slider_roundtrip_ms"] = timed(slider, 40)
    check("LAT2", "slider round trip with four strategies p95 < 200 ms", lat["p95"] < 200, lat)
    for name, path in (("evaluation S2", f"/evaluation/{S2}"), ("tearsheet S2", f"/tearsheet/{S2}")):
        t = EVIDENCE[f"{name}_ms"] = timed(lambda i, p=path: HTTP.get(DATA + p, params={"cost_bps": 10 + i % 5}), 6)
        check("LAT2", f"{name} timed (p50 {t['p50']} ms, p95 {t['p95']} ms; budget 5 s)", t["p95"] < 5000, t)


# gate names are unique across milestones
GATES = {"AT": gate_at, "S2": gate_s2, "TT2": gate_tt2, "FA2": gate_fa2, "TS2": gate_ts2, "LAT2": gate_lat2}


def main() -> int:
    t0 = time.time()
    args = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    try:
        HTTP.get("/healthz").raise_for_status()
    except httpx.HTTPError:
        print("platform not reachable – run `uv run qsp up` first")
        return 1
    if not [r for r in get("/runs", module_id=S2) if r["snapshot_hash"] == active_snapshot()["snapshot_hash"]]:
        print(f"no {S2} result on the active snapshot – run `uv run qsp run` first")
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
        path = ROOT / "docs" / "evidence" / "m5-verification.json"
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nevidence → {path.relative_to(ROOT)}")
    print("\n" + "  ".join(f"{g}: {'PASS' if ok else 'FAIL'}" for g, ok in gate_status.items()))
    print("ALL M5 CHECKS PASSED" if passed else "SOME M5 CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
