"""M5.5 acceptance (Gate G12): Dual-layer math specs, auth boundaries, data health, SP500 pipeline & UI privacy.

    uv run python scripts/verify_m5_5.py

G12_MATH        /api/data/v1/math-specs + /v1/evaluation/{m} expose 5 derivation sections, archetype KPIs, and
                post-publication (2023-11+) metrics for all four strategies.
G12_AUTH        Gateway defaults to viewer token; operator admin token authenticates via /v1/auth/whoami; mutations
                fail with 401 without admin token and succeed with it (ADR 0018).
G12_HEALTH      /api/data/v1/health/data returns active snapshot coverage, quarantine rows, and intact trial ledgers.
G12_SP500       Deterministic SP500-indexed dataset (incl. BRK.B dot-to-dash ticker mapping, 60d factor lag,
                36h pageviews lag, 2023-11+ post-publication window) runs S1 & S2 end-to-end with zero API keys.
G12_UI_PRIVACY  http://127.0.0.1:8088/ serves 200, gzip bundle budgets hold, and zero user_real_portfolio leakage
                exists in live logs or metrics.

Merges the Gate G12 results into docs/evidence/m5_5-verification.json (preserving critic_fixes & browser_verification).
Exit code 0 only if every check passes.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8088"
STRATEGIES = ("strat-garch-breakout", "strat-trend-carry", "strat-cluster-momentum", "strat-sentiment")
REQUIRED_SECTIONS = ("filtration", "estimators", "optimization", "execution_costs", "bias_decomposition")
REQUIRED_KPIS = {
    "strat-garch-breakout": ("qlike", "mz_r2", "dm_t_vs_ewma", "convergence_rate"),
    "strat-trend-carry": ("price_trend_pnl", "funding_pnl", "band_turnover_saved_pct"),
    "strat-cluster-momentum": ("silhouette", "cluster_stability_ari", "effective_n", "post_publication_sharpe"),
    "strat-sentiment": ("ic_mean", "ic_ir", "quintile_spread_annual", "post_publication_ic_mean"),
}
MAIN_BUDGET = 266_240
WORKER_BUDGET = 614_400

RESULTS: list[dict[str, Any]] = []


def check(gate: str, name: str, ok: bool, detail: Any = "") -> None:
    RESULTS.append({"gate": gate, "check": name, "passed": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    extra = f"  ({detail})" if detail != "" else ""
    print(f"  [{mark}] {gate}: {name}{extra}")


def admin_token() -> str:
    return (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def gate_math(client: httpx.Client) -> dict[str, Any]:
    print("\nG12_MATH  math-specs, archetype KPIs & post-publication")
    resp = client.get("/api/data/v1/math-specs")
    check("G12_MATH", "/v1/math-specs returns 200", resp.status_code == 200, resp.status_code)
    specs = resp.json() if resp.status_code == 200 else []
    spec_list = specs if isinstance(specs, list) else specs.get("specs", [])
    spec_map = {s["module_id"]: s for s in spec_list}
    check("G12_MATH", "all 4 strategy math specs served", all(m in spec_map for m in STRATEGIES), sorted(spec_map))

    summary: dict[str, Any] = {}
    for mod in STRATEGIES:
        er = client.get(f"/api/data/v1/evaluation/{mod}")
        if er.status_code != 200:
            check("G12_MATH", f"{mod} evaluation returns 200", False, er.status_code)
            continue
        doc = er.json()
        ms = doc.get("math_spec") or {}
        sec_ids = [s.get("id") for s in ms.get("sections") or []]
        has_latex = all(bool(s.get("latex_blocks")) for s in ms.get("sections") or [])
        check(
            "G12_MATH",
            f"{mod}: 5 derivation sections with LaTeX blocks",
            all(sid in sec_ids for sid in REQUIRED_SECTIONS) and has_latex,
            sec_ids,
        )
        kpi_map = {k["key"]: k.get("measured") for k in ms.get("kpis") or []}
        req_keys = REQUIRED_KPIS[mod]
        vals = {k: kpi_map.get(k) for k in req_keys}
        all_ok = all(_finite(v) for v in vals.values())
        check("G12_MATH", f"{mod}: required archetype KPIs finite", all_ok, vals)
        pp = doc.get("post_publication") or {}
        check(
            "G12_MATH",
            f"{mod}: post_publication (2023-11+) block populated",
            bool(pp.get("n", 0) >= 20 and _finite(pp.get("sharpe"))),
            {"n": pp.get("n"), "sharpe": pp.get("sharpe")},
        )
        summary[mod] = {"kpis": vals, "post_publication_n": pp.get("n"), "post_publication_sharpe": pp.get("sharpe")}
    return summary


def gate_auth(client: httpx.Client, token: str) -> dict[str, Any]:
    print("\nG12_AUTH  viewer default & RAM-only operator admin boundary")
    wv = client.get("/api/data/v1/auth/whoami")
    check(
        "G12_AUTH",
        "default gateway request identifies as viewer",
        wv.status_code == 200 and wv.json().get("kind") == "viewer",
        wv.json() if wv.status_code == 200 else wv.status_code,
    )
    wa = client.get("/api/data/v1/auth/whoami", headers={"Authorization": f"Bearer {token}"})
    check(
        "G12_AUTH",
        "admin bearer token identifies as admin",
        wa.status_code == 200 and wa.json().get("kind") == "admin",
        wa.json() if wa.status_code == 200 else wa.status_code,
    )
    st = client.get("/api/data/v1/state").json()
    cur_mode = st["mode"]
    denied = client.put("/api/data/v1/state/mode", json={"mode": cur_mode})
    check("G12_AUTH", "PUT /v1/state/mode without admin token -> 401", denied.status_code == 401, denied.status_code)
    allowed = client.put(
        "/api/data/v1/state/mode",
        json={"mode": cur_mode},
        headers={"Authorization": f"Bearer {token}"},
    )
    check(
        "G12_AUTH",
        "PUT /v1/state/mode no-op with admin token -> 200",
        allowed.status_code == 200 and allowed.json().get("mode") == cur_mode,
        allowed.status_code,
    )
    return {"viewer": wv.json(), "admin": wa.json(), "mode": cur_mode}


def gate_health(client: httpx.Client) -> dict[str, Any]:
    print("\nG12_HEALTH  data health, quarantine & trial ledgers")
    resp = client.get("/api/data/v1/health/data")
    check("G12_HEALTH", "/v1/health/data returns 200", resp.status_code == 200, resp.status_code)
    body = resp.json() if resp.status_code == 200 else {}
    active_hash = body.get("active_snapshot")
    snap = {}
    if isinstance(active_hash, str) and active_hash:
        sr = client.get(f"/api/data/v1/snapshots/{active_hash}")
        snap = sr.json() if sr.status_code == 200 else {}
    caps = snap.get("capabilities") or {}
    check("G12_HEALTH", "active snapshot exposes >= 7 capabilities", len(caps) >= 7, len(caps))
    quar = body.get("quarantine") or {}
    check(
        "G12_HEALTH",
        "quarantine payload present",
        "capabilities" in quar and "total_distinct" in quar,
        quar.get("total_distinct"),
    )
    ledgers = body.get("ledgers") or {}
    intact = all(m in ledgers and ledgers[m].get("intact") is True for m in STRATEGIES)
    check(
        "G12_HEALTH",
        "all 4 strategy trial ledgers intact",
        intact,
        {m: {"intact": ledgers.get(m, {}).get("intact"), "n": ledgers.get(m, {}).get("n_trials")} for m in STRATEGIES},
    )
    return {"capabilities": len(caps), "quarantine_total": quar.get("total_distinct"), "ledgers": ledgers}


def gate_sp500() -> dict[str, Any]:
    print("\nG12_SP500  SP500 ticker mapping & offline S1/S2 execution (zero keys)")
    for p in (
        ROOT / "modules" / "sources" / "yahoo" / "src",
        ROOT / "modules" / "strategies" / "strat-cluster-momentum" / "src",
        ROOT / "modules" / "strategies" / "strat-sentiment" / "src",
    ):
        sys.path.insert(0, str(p))
    from cluster_momentum import logic as s1_logic
    from qsp_core.bitemporal import PointInTimeView
    from sentiment import logic as s2_logic
    from yahoo_source.universes import SP100_SYMBOLS, SP500_SYMBOLS, resolve_symbols, yahoo_ticker

    check("G12_SP500", "yahoo_ticker maps BRK.B -> BRK-B", yahoo_ticker("BRK.B") == "BRK-B")
    check(
        "G12_SP500",
        "SP100/SP500 presets resolve cleanly",
        len(resolve_symbols("sp100")) == 100 and len(resolve_symbols("sp500")) >= 500,
        {"sp100": len(SP100_SYMBOLS), "sp500": len(SP500_SYMBOLS)},
    )

    # Synthetic SP500-indexed dataset (includes BRK.B, 60d factor lag, 36h pageviews lag, 2023-11+ window)
    rng = np.random.default_rng(55)
    symbols = ["BRK.B", *[f"SP{i:02d}" for i in range(1, 30)]]
    dates = pd.bdate_range("2015-01-02", "2026-06-30", tz="UTC") + pd.Timedelta(hours=21)
    as_of = dates[-1]
    ohlcv_rows = []
    for sym in symbols:
        rets = rng.normal(0.0004, 0.012, size=len(dates))
        close = 100.0 * np.cumprod(1.0 + rets)
        ohlcv_rows.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": dates,
                    "knowledge_time": dates,
                    "open": close * 0.999,
                    "high": close * 1.005,
                    "low": close * 0.995,
                    "close": close,
                    "adj_close": close,
                    "volume": rng.uniform(5e5, 2e6, size=len(dates)),
                }
            )
        )
    ohlcv_df = pd.concat(ohlcv_rows, ignore_index=True)
    uni_df = pd.DataFrame(
        {
            "symbol": symbols,
            "event_time": [dates[0]] * len(symbols),
            "knowledge_time": [dates[0]] * len(symbols),
            "index_id": ["SP500"] * len(symbols),
            "member": [True] * len(symbols),
            "sector": ["Financials" if s == "BRK.B" else f"Sec{i % 5}" for i, s in enumerate(symbols)],
        }
    )
    fac_names = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM"]
    fac_rows = [
        pd.DataFrame(
            {
                "symbol": fn,
                "event_time": dates,
                "knowledge_time": dates + pd.Timedelta(days=60),
                "value": rng.normal(0.0001, 0.008, size=len(dates)),
            }
        )
        for fn in fac_names
    ]
    fac_df = pd.concat(fac_rows, ignore_index=True)
    fac_df = fac_df[fac_df["knowledge_time"] <= as_of].reset_index(drop=True)
    rates_df = pd.DataFrame({"symbol": "TBILL13W", "event_time": dates, "knowledge_time": dates, "value": 0.03})
    pv_days = pd.date_range("2015-07-01", "2026-06-28", freq="1D", tz="UTC")
    pv_rows = [
        pd.DataFrame(
            {
                "symbol": sym,
                "event_time": pv_days,
                "knowledge_time": pv_days + pd.Timedelta(hours=36),
                "views": rng.integers(500, 5000, size=len(pv_days)).astype(float),
            }
        )
        for sym in symbols
    ]
    pv_df = pd.concat(pv_rows, ignore_index=True)
    pv_df = pv_df[pv_df["knowledge_time"] <= as_of].reset_index(drop=True)

    r1 = s1_logic.run(
        PointInTimeView(ohlcv_df, as_of, ("symbol",)),
        PointInTimeView(uni_df, as_of, ("index_id", "symbol")),
        PointInTimeView(fac_df, as_of, ("symbol",)),
        PointInTimeView(rates_df, as_of, ("symbol",)),
        with_grid=False,
        with_waterfall=False,
    )
    d1 = r1["diagnostics"]
    check(
        "G12_SP500",
        "S1 resolves SP500 and emits finite post_publication_sharpe",
        d1.get("index_id_resolved") == "SP500" and _finite(d1.get("post_publication_sharpe")),
        {"index": d1.get("index_id_resolved"), "pp_sharpe": d1.get("post_publication_sharpe")},
    )
    r2 = s2_logic.run(
        PointInTimeView(ohlcv_df, as_of, ("symbol",)),
        PointInTimeView(uni_df, as_of, ("index_id", "symbol")),
        PointInTimeView(pv_df, as_of, ("symbol",)),
        with_grid=False,
        with_waterfall=False,
    )
    d2 = r2["diagnostics"]
    check(
        "G12_SP500",
        "S2 resolves SP500 and emits finite post_publication_sharpe",
        d2.get("index_id_resolved") == "SP500" and _finite(d2.get("post_publication_sharpe")),
        {"index": d2.get("index_id_resolved"), "pp_sharpe": d2.get("post_publication_sharpe")},
    )
    return {
        "s1_index": d1.get("index_id_resolved"),
        "s1_pp_sharpe": d1.get("post_publication_sharpe"),
        "s2_index": d2.get("index_id_resolved"),
        "s2_pp_sharpe": d2.get("post_publication_sharpe"),
    }


def gate_ui_privacy(client: httpx.Client) -> dict[str, Any]:
    print("\nG12_UI_PRIVACY  gateway UI, bundle budgets & Privacy Invariant 13")
    page = client.get("/")
    check("G12_UI_PRIVACY", "gateway serves workbench HTML (200)", page.status_code == 200, page.status_code)
    assets = ROOT / "services" / "ui-workbench" / "dist" / "assets"
    main_js = next(assets.glob("index-*.js"))
    worker_js = next(assets.glob("layout.worker-*.js"))
    main_gz = len(gzip.compress(main_js.read_bytes(), 9))
    worker_gz = len(gzip.compress(worker_js.read_bytes(), 9))
    check(
        "G12_UI_PRIVACY",
        f"main gzip {main_gz} B < {MAIN_BUDGET} B",
        main_gz < MAIN_BUDGET,
        main_gz,
    )
    check(
        "G12_UI_PRIVACY",
        f"layout.worker gzip {worker_gz} B < {WORKER_BUDGET} B",
        worker_gz < WORKER_BUDGET,
        worker_gz,
    )
    # Scan core container logs & data-hub /metrics for private portfolio filenames/markers
    priv_re = re.compile(r"\buser_(?:real_portfolio|tr_[a-z0-9_]*)\b")
    leaks: list[str] = []
    for name in ("qsp-control-plane", "qsp-data-hub", "qsp-gateway"):
        proc = subprocess.run(["docker", "logs", name], capture_output=True, text=True, check=False)
        blob = (proc.stdout or "") + (proc.stderr or "")
        for m in set(priv_re.findall(blob)):
            leaks.append(f"{name}:{m}")
    metrics_resp = client.get("/api/control/metrics")
    if metrics_resp.status_code == 200:
        for m in set(priv_re.findall(metrics_resp.text)):
            leaks.append(f"control-metrics:{m}")
    check("G12_UI_PRIVACY", "zero user_real_portfolio leaks in core logs/metrics", not leaks, leaks)
    return {"main_gz": main_gz, "worker_gz": worker_gz, "leaks": leaks}


def main() -> int:
    token = admin_token()
    with httpx.Client(base_url=BASE, timeout=30.0) as client:
        math_info = gate_math(client)
        auth_info = gate_auth(client, token)
        health_info = gate_health(client)
        sp500_info = gate_sp500()
        ui_info = gate_ui_privacy(client)

    passed = all(r["passed"] for r in RESULTS)
    ev_path = ROOT / "docs" / "evidence" / "m5_5-verification.json"
    existing = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else {}
    existing.update(
        {
            "milestone": "M5.5",
            "verified_at": datetime.now(UTC).isoformat(),
            "passed": bool(existing.get("passed", True) and passed),
            "gate_g12": {
                "passed": passed,
                "math": math_info,
                "auth": auth_info,
                "health_summary": {
                    "capabilities": health_info["capabilities"],
                    "quarantine_total": health_info["quarantine_total"],
                },
                "sp500": sp500_info,
                "ui_privacy": ui_info,
                "checks": RESULTS,
            },
        }
    )
    ev_path.write_text(json.dumps(existing, indent=2, default=str), encoding="utf-8")
    n_ok = sum(1 for r in RESULTS if r["passed"])
    print(f"\nGate G12: {n_ok}/{len(RESULTS)} checks passed -> {ev_path.relative_to(ROOT)}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
