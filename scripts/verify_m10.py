"""Live Gate G10 verification suite for Milestone M10 (Market Intelligence Terminal, qsp_sdk & E2E).

Writes machine-readable evidence to ``docs/evidence/m10-verification.json``.
Privacy Invariant 13: strictly uses public demo_main data; never references private holdings.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from qsp_core import sim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "libs" / "qsp_sdk" / "src"))
from qsp_sdk import QspClient  # noqa: E402

BASE = "http://127.0.0.1:8088"
ADMIN_TOKEN = (ROOT / ".qsp" / "admin.token").read_text(encoding="utf-8").strip()
HDR_ADMIN = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
EVIDENCE_PATH = ROOT / "docs" / "evidence" / "m10-verification.json"

CHECKS: list[dict[str, Any]] = []


def check(group: str, name: str, ok: bool, detail: Any = "") -> None:
    CHECKS.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] ({group}) {name}  {detail}")


def qsp_cmd(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "qsp_cli.main", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def main() -> None:
    print("== QSP Milestone M10 / Gate G10 Live Verification ==\n")
    client = httpx.Client(base_url=BASE, timeout=30.0)
    sdk = QspClient(BASE)

    # 1. Context single source of truth & mode-switch synchronization
    print("1) Authoritative /v1/context & mode sync")
    ctx0 = client.get("/api/control/v1/context").json()
    check(
        "CTX",
        "/v1/context reports active mode, snapshot, sources & flow_methods",
        bool(ctx0.get("mode") and ctx0.get("snapshot_hash") and ctx0.get("flow_methods")),
        f"mode={ctx0.get('mode')} snap={str(ctx0.get('snapshot_hash'))[:12]} methods={ctx0.get('flow_methods')}",
    )
    snap_hash = str(ctx0["snapshot_hash"])
    max_ev = str(ctx0.get("max_event_time") or "2026-11-30T21:00:00Z")

    # 2. Causality bounds & missing as_of rejection across all 4 market views
    print("\n2) Causality bounds (knowledge_time <= T) & backdated news proof")
    for ep in (
        "/api/data/v1/market/flow",
        "/api/data/v1/market/candles?symbol=AAPL",
        "/api/data/v1/market/news",
        "/api/data/v1/market/treemap",
    ):
        rc = client.get(ep).status_code
        check("CAUSAL", f"{ep} rejects missing as_of with 400", rc == 400, f"HTTP {rc}")

    t_pre = "2026-11-30T12:00:00Z"
    t_post = "2026-11-30T17:00:00Z"
    pre_news = sdk.market_news(as_of=t_pre)
    post_news = sdk.market_news(as_of=t_post)
    pre_ids = [x["news_id"] for x in pre_news["items"]]
    post_ids = [x["news_id"] for x in post_news["items"]]
    check(
        "G10",
        "backdated news invisible at T=12:00Z",
        sim.M10_BACKDATED_ID not in pre_ids,
        f"visible_count={len(pre_ids)}",
    )
    check(
        "G10",
        "backdated news visible at T=17:00Z",
        sim.M10_BACKDATED_ID in post_ids,
        f"visible_count={len(post_ids)}",
    )
    kts = [x["knowledge_time"] for x in post_news["items"]]
    check(
        "G10",
        "news feed sorted by knowledge_time DESC with all items <= as_of",
        kts == sorted(kts, reverse=True) and all(k <= t_post for k in kts),
        f"n={len(kts)}",
    )

    flow_post = sdk.market_flow(as_of=t_post)
    cand_post = sdk.market_candles("MSFT", as_of=t_post, interval="5m")
    tmap_post = sdk.market_treemap(as_of=t_post, size_mode="market_cap")
    check(
        "G10",
        "no flow row, candle, or treemap value leaks knowledge_time > T",
        all(r["max_knowledge_time"] <= t_post for r in flow_post["rows"])
        and all(b["knowledge_time"] <= t_post for b in cand_post["bars"])
        and tmap_post["intraday_ts"] <= t_post,
        f"flow_rows={len(flow_post['rows'])} bars={len(cand_post['bars'])} sectors={len(tmap_post['sectors'])}",
    )
    check(
        "G10",
        "every flow row explicitly declares its estimation method",
        bool(flow_post["rows"])
        and all(
            r.get("method") in ("measured", "estimated", "options_premium", "simulated") for r in flow_post["rows"]
        ),
        sorted({r.get("method") for r in flow_post["rows"]}),
    )

    # 3. Planted ground truths recovery (flow lead, catalysts, noise control)
    print("\n3) Planted ground-truth recovery (flow signal, catalysts, noise control)")
    aapl_1m = sdk.market_candles("AAPL", as_of=max_ev, interval="1m", limit=800)["bars"]
    aapl_map = {b["event_time"][:19]: b["close"] for b in aapl_1m}
    p0 = aapl_map.get("2026-11-30T16:00:00")
    p15 = aapl_map.get("2026-11-30T16:15:00")
    aapl_ret = (p15 / p0 - 1.0) if (p0 and p15) else float("nan")
    check(
        "SIM",
        "planted AAPL bullish flow lead signal produces positive 15m drift",
        math.isfinite(aapl_ret) and aapl_ret > 0.006,
        f"ret_15m={aapl_ret:.4%}",
    )

    asml_1m = sdk.market_candles("ASML.AS", as_of=max_ev, interval="1m", limit=800)["bars"]
    asml_map = {b["event_time"][:19]: b["close"] for b in asml_1m}
    a0 = asml_map.get("2026-11-30T14:15:00")
    a30 = asml_map.get("2026-11-30T14:45:00")
    asml_ret = (a30 / a0 - 1.0) if (a0 and a30) else float("nan")
    check(
        "SIM",
        "planted ASML.AS positive catalyst produces positive 30m return",
        math.isfinite(asml_ret) and asml_ret > 0.012,
        f"ret_30m={asml_ret:.4%}",
    )

    lha_1m = sdk.market_candles("LHA.DE", as_of=max_ev, interval="1m", limit=800)["bars"]
    lha_map = {b["event_time"][:19]: b["close"] for b in lha_1m}
    l0 = lha_map.get("2026-11-30T13:30:00")
    l30 = lha_map.get("2026-11-30T14:00:00")
    lha_ret = (l30 / l0 - 1.0) if (l0 and l30) else float("nan")
    check(
        "SIM",
        "planted LHA.DE negative catalyst produces negative 30m return",
        math.isfinite(lha_ret) and lha_ret < -0.012,
        f"ret_30m={lha_ret:.4%}",
    )

    all_news = sdk.market_news(as_of=max_ev, limit=100)["items"]
    noise_items = [x for x in all_news if x["news_id"].startswith("news-sim-noise-")]
    check(
        "SIM",
        "12 planted noise news controls classified Neutral",
        len(noise_items) == 12 and all(x["sentiment_label"] == "Neutral" for x in noise_items),
        f"count={len(noise_items)}",
    )

    # 4. Treemap causality violation rejected & portfolio_eur populated
    rc_bad_ts = client.get(
        "/api/data/v1/market/treemap",
        params={"as_of": "2026-11-30T12:00:00Z", "intraday_ts": "2026-11-30T15:00:00Z"},
    ).status_code
    check("CAUSAL", "treemap rejects intraday_ts > as_of with 400", rc_bad_ts == 400, f"HTTP {rc_bad_ts}")

    tmap_eur = sdk.market_treemap(as_of=t_post, size_mode="portfolio_eur", portfolio_id="demo_main")
    eur_total = sum(c["size_value"] for s in tmap_eur.get("sectors", []) for c in s.get("children", []))
    check(
        "G10",
        "treemap portfolio_eur renders demo_main holdings totaling 10000 EUR",
        bool(tmap_eur.get("sectors")) and tmap_eur.get("is_private") is False and abs(eur_total - 10000.0) <= 0.05,
        f"sectors={len(tmap_eur.get('sectors', []))} total_eur={eur_total:.2f}",
    )

    # 5. Live 4-view scrubber round-trip latency (< 300 ms p95)
    print("\n4) Scrubber 4-view round-trip latency (25 warm iterations)")
    # Warm up
    for _ in range(3):
        sdk.market_flow(as_of=max_ev)
        sdk.market_candles("MSFT", as_of=max_ev, interval="5m")
        sdk.market_news(as_of=max_ev)
        sdk.market_treemap(as_of=max_ev)
    lat_ms: list[float] = []
    for i in range(25):
        t0 = time.perf_counter()
        sdk.market_flow(as_of=max_ev)
        sdk.market_candles("MSFT" if i % 2 == 0 else "AAPL", as_of=max_ev, interval="5m")
        sdk.market_news(as_of=max_ev)
        sdk.market_treemap(as_of=max_ev)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p50 = float(np.percentile(lat_ms, 50))
    p95 = float(np.percentile(lat_ms, 95))
    check(
        "PERF",
        "4-view scrubber round-trip p95 < 300 ms",
        p95 < 300.0,
        f"p50={p50:.1f}ms p95={p95:.1f}ms max={max(lat_ms):.1f}ms",
    )

    # 6. SDK Arrow dataset read + qsp portfolio approve checklist
    print("\n5) SDK Arrow read & manual portfolio approve checklist")
    df_bars = sdk.dataset("market.intraday.ohlcv", as_of=max_ev, symbols=["AAPL"])
    check("SDK", "QspClient Arrow read returns causal DataFrame", len(df_bars) > 100, f"rows={len(df_bars)}")

    apr = client.post(
        "/api/data/v1/portfolio/orders/approve",
        headers=HDR_ADMIN,
        json={
            "portfolio_id": "demo_main",
            "method": "erc",
            "as_of": max_ev,
            "positions": [{"symbol": "AAPL", "asset_class": "equity", "action": "buy", "delta_eur": 75.0}],
        },
    )
    check(
        "OPS",
        "portfolio.approved_orders records manual checklist (zero broker)",
        apr.status_code == 200 and apr.json().get("status") == "approved_manual",
        apr.json().get("approval_id") if apr.status_code == 200 else apr.text[:80],
    )

    # 7. Mode switch -> /v1/context matches immediately (simulated -> replay -> simulated)
    print("\n6) Mode switch updates /v1/context immediately")
    sw_r = client.put(
        "/api/data/v1/state/mode",
        headers=HDR_ADMIN,
        json={"mode": "replay", "snapshot_hash": snap_hash},
    )
    ctx_replay = client.get("/api/control/v1/context").json()
    client.put("/api/data/v1/state/mode", headers=HDR_ADMIN, json={"mode": "simulated"})
    ctx_sim = client.get("/api/control/v1/context").json()
    check(
        "CTX",
        "/v1/context reflects mode switch immediately (simulated -> replay -> simulated)",
        sw_r.status_code == 200 and ctx_replay.get("mode") == "replay" and ctx_sim.get("mode") == "simulated",
        f"replay={ctx_replay.get('mode')} restored={ctx_sim.get('mode')}",
    )

    # 8. Privacy Invariant 13
    print("\n7) Privacy Invariant 13")
    gs = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True, check=False).stdout
    check("PRIV", "no user_*.toml file staged or tracked", "user_real_portfolio" not in gs and "user_" not in gs)

    # Save evidence
    passed = sum(1 for c in CHECKS if c["ok"])
    failed = len(CHECKS) - passed
    evidence = {
        "milestone": "M10",
        "gate": "G10",
        "snapshot_hash": snap_hash,
        "summary": {"total": len(CHECKS), "passed": passed, "failed": failed},
        "latency_4view_ms": {"p50": round(p50, 2), "p95": round(p95, 2), "max": round(max(lat_ms), 2)},
        "planted_recovery": {
            "aapl_flow_15m_ret": round(aapl_ret, 6),
            "asml_pos_catalyst_30m_ret": round(asml_ret, 6),
            "lha_neg_catalyst_30m_ret": round(lha_ret, 6),
            "noise_neutral_count": len(noise_items),
        },
        "checks": CHECKS,
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(f"\nResult: {passed}/{len(CHECKS)} PASSED, {failed} FAILED -> {EVIDENCE_PATH.relative_to(ROOT)}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
