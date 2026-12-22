"""Service-layer TestClient tests for M11.65-M11.10 endpoints (data-hub + control-plane)."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest
from fastapi.testclient import TestClient
from qsp_core import sim
from qsp_core.arrowio import frame_to_table, table_to_ipc
from qsp_core.contract import (
    CAPABILITY_SCHEMAS,
    PORTFOLIO_APPROVED_ORDERS_SCHEMA,
    RETURNS_SCHEMA,
    SIGNALS_SCHEMA,
)


def test_datahub_m11_65_to_10_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    from data_hub import main

    admin_hdr = {"Authorization": "Bearer test-admin-token"}
    monkeypatch.setattr(main, "VIEWER_TOKEN", "viewer-tok")
    viewer_hdr = {"Authorization": "Bearer viewer-tok"}

    anon = TestClient(main.app)
    admin = TestClient(main.app, headers=admin_hdr)
    viewer = TestClient(main.app, headers=viewer_hdr)
    ingest = TestClient(main.ingest_app)

    # Seed a small simulated snapshot + factors + strategy returns
    mkt = sim.generate_market(
        2026,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=80,
        inject_faults=False,
    )
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "m11-svc-sim"},
    ).json()
    for cap, df in mkt.items():
        if df.empty:
            continue
        if "symbol" in df.columns:
            for _, part in df.groupby("symbol"):
                ingest.post(
                    f"/v1/ingest/{cap}",
                    content=table_to_ipc(
                        frame_to_table(part, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]}
                    ),
                )
        else:
            ingest.post(
                f"/v1/ingest/{cap}",
                content=table_to_ipc(frame_to_table(df, CAPABILITY_SCHEMAS[cap]), {"session_id": sess["session_id"]}),
            )
    # Ingest synthetic equities.us.factors so /v1/portfolio/attribution runs full FF5+Mom regression
    f_dates = pd.date_range("2025-01-02", periods=60, freq="1D", tz="UTC")
    fac_rows = []
    for f_idx, (sym, val) in enumerate(
        (
            ("MKT_RF", 0.0005),
            ("SMB", 0.0001),
            ("HML", -0.0001),
            ("RMW", 0.0002),
            ("CMA", 0.0001),
            ("MOM", 0.0003),
            ("RF", 0.0001),
        )
    ):
        for i, dt in enumerate(f_dates):
            fac_rows.append(
                {
                    "symbol": sym,
                    "event_time": dt,
                    "knowledge_time": dt,
                    "value": val + 0.005 * (((i * (f_idx + 2) + f_idx * 3) % 11) - 5) / 10.0,
                }
            )
    fac_df = pd.DataFrame(fac_rows)
    ingest.post(
        "/v1/ingest/equities.us.factors",
        content=table_to_ipc(
            frame_to_table(fac_df, CAPABILITY_SCHEMAS["equities.us.factors"]),
            {"session_id": sess["session_id"]},
        ),
    )
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = admin.post("/v1/snapshots/commit", json={"data_mode": "simulated"}).json()["snapshot_hash"]

    # Seed two strategies for compare/diff + attribution + dossier
    for idx_m, mid in enumerate(("strat-alpha-a", "strat-trend-carry")):
        rets = [0.001 + 0.004 * (((i + idx_m) % 5) - 2) / 5.0 for i in range(60)]
        book = pd.DataFrame(
            {"ts": f_dates, "gross_return": rets, "turnover": 0.05, "gross_exposure": 1.0, "net_exposure": 1.0}
        )
        sig = pd.DataFrame({"ts": f_dates[:1], "symbol": ["SIMBTC"], "weight": [1.0]})
        env = {
            "module_id": mid,
            "module_version": "0.1.0",
            "data_mode": "simulated",
            "snapshot_hash": snap,
            "rng_seed": 2026,
            "as_of": "2025-03-20T00:00:00+00:00",
            "run_id": f"m11-svc-{mid}",
            "created_at": "2026-12-21T00:00:00+00:00",
            "trials": 1,
            "params": {},
        }
        assert (
            admin.post(
                "/v1/results",
                params={"kind": "signals"},
                content=table_to_ipc(frame_to_table(sig, SIGNALS_SCHEMA), env),
            ).status_code
            == 200
        )
        assert (
            admin.post(
                "/v1/results",
                params={"kind": "returns"},
                content=table_to_ipc(frame_to_table(book, RETURNS_SCHEMA), env),
            ).status_code
            == 200
        )

    # 1. M11.65: GET /v1/settings (viewer safe, zero plaintext secrets)
    assert anon.get("/v1/settings").status_code == 401
    rs = viewer.get("/v1/settings")
    assert rs.status_code == 200
    sbody = rs.json()
    assert {"sources", "key_vault", "token_economics", "quant_defaults", "fx_eur_usd"} <= set(sbody)
    assert len(sbody["sources"]) >= 9
    assert "test-admin-token" not in rs.text

    # 2. M11.8: POST /v1/results?kind=approved_orders & GET /v1/portfolio/orders
    order_ts = pd.Timestamp("2025-03-20T00:00:00Z")
    ord_tbl = pa.Table.from_pylist(
        [
            {
                "approval_id": "rg-test01",
                "portfolio_id": "demo_main",
                "method": "risk_gatekeeper",
                "symbol": "SPY",
                "event_time": order_ts,
                "knowledge_time": order_ts,
                "asset_class": "etf",
                "action": "buy",
                "current_eur": 1000.0,
                "target_eur": 1200.0,
                "delta_eur": 200.0,
                "estimated_fee_eur": 1.0,
                "status": "approved_gatekeeper",
                "is_private": False,
            }
        ],
        schema=PORTFOLIO_APPROVED_ORDERS_SCHEMA,
    )
    ord_env = {
        "module_id": "risk-gatekeeper",
        "module_version": "0.1.0",
        "module_kind": "risk_gatekeeper",
        "data_mode": "replay",
        "snapshot_hash": "internal",
        "rng_seed": None,
        "as_of": order_ts.isoformat(),
        "run_id": "rg-test01",
        "created_at": order_ts.isoformat(),
        "trials": 1,
        "params": {"decision": "approved"},
    }
    assert (
        admin.post(
            "/v1/results", params={"kind": "approved_orders"}, content=table_to_ipc(ord_tbl, ord_env)
        ).status_code
        == 200
    )
    ro = viewer.get("/v1/portfolio/orders", params={"as_of": "2025-03-25T00:00:00Z", "portfolio_id": "demo_main"})
    assert ro.status_code == 200 and ro.json()["count"] >= 1

    # 3. M11.8: GET /v1/dossier (demo_main static HTML vs 403 on private)
    rd = viewer.get("/v1/dossier", params={"portfolio_id": "demo_main"})
    assert rd.status_code == 200
    assert "<script" not in rd.text.lower()
    assert "<svg" in rd.text.lower()
    assert "default-src 'none'" in rd.headers.get("content-security-policy", "")
    assert viewer.get("/v1/dossier", params={"portfolio_id": "user_private"}).status_code == 403

    # 4. M11.9: GET /v1/portfolio/attribution (400 missing as_of, 200 valid)
    assert viewer.get("/v1/portfolio/attribution").status_code == 400
    ra = viewer.get(
        "/v1/portfolio/attribution",
        params={"as_of": "2025-03-25T00:00:00Z", "module_id": "strat-alpha-a"},
    )
    assert ra.status_code == 200 and ra.json()["module_id"] == "strat-alpha-a"

    # 5. M11.10: GET /v1/portfolio/tax-de (demo_main vs 403 private)
    rtax = viewer.get("/v1/portfolio/tax-de", params={"portfolio_id": "demo_main"})
    assert rtax.status_code == 200
    assert "not tax or investment advice" in rtax.json()["disclaimer"].lower()
    assert viewer.get("/v1/portfolio/tax-de", params={"portfolio_id": "user_real_portfolio"}).status_code == 403

    # 6. M11.6: GET /v1/compare/diff (200 + 404 on unknown) — before snapshot compaction advances head hash
    df_ok = viewer.get(
        "/v1/compare/diff",
        params={
            "champion": "strat-alpha-a",
            "challenger": "strat-trend-carry",
            "data_mode": "simulated",
            "allow_mixed_modes": "true",
            "calendar_policy": "union_ffill",
        },
    )
    assert df_ok.status_code == 200, df_ok.text
    assert "diff" in df_ok.json()
    assert (
        viewer.get("/v1/compare/diff", params={"champion": "missing", "challenger": "strat-alpha-a"}).status_code == 404
    )

    # 7. M11.10: POST /v1/snapshots/compact (admin idempotent double-run)
    assert viewer.post("/v1/snapshots/compact").status_code in (401, 403)
    c1 = admin.post("/v1/snapshots/compact")
    c2 = admin.post("/v1/snapshots/compact")
    assert c1.status_code == 200 and c1.json()["merkle_verified"] is True
    assert c2.status_code == 200 and c2.json()["merkle_verified"] is True
    assert c2.json()["total_deduped"] == 0


def test_control_plane_m11_endpoints() -> None:
    from control_plane import main as cp_main

    client = TestClient(cp_main.app)

    assert client.get("/health").status_code == 200
    mods = client.get("/v1/modules")
    assert mods.status_code == 200 and isinstance(mods.json(), list)

    topo = client.get("/v1/topology")
    assert topo.status_code == 200 and "zones" in topo.json()

    ctx = client.get("/v1/context")
    assert ctx.status_code == 200 and "mode" in ctx.json()

    caps = client.get("/v1/capabilities")
    assert caps.status_code == 200

    sr = client.get("/v1/sources/readiness")
    assert sr.status_code == 200
    sr_body = sr.json()
    assert "egress_stage" in sr_body and "sources" in sr_body

    # gateway/authorize rejects unknown module
    assert (
        client.get("/v1/gateway/authorize", headers={"X-Original-URI": "/api/modules/unknown/v1/health"}).status_code
        == 403
    )


def test_egress_proxy_covers_all_manifest_hosts_and_ollama_port_pin() -> None:
    """Blocker B1 & B2 regression checks: Stage-2 allowlist parity + host.docker.internal:11434 pin."""
    import importlib.util
    import json
    from pathlib import Path

    from qsp_core.settings_spec import validate_llm_egress_url

    proxy_path = Path(__file__).resolve().parents[2] / "deploy" / "overlays" / "egress_proxy.py"
    spec = importlib.util.spec_from_file_location("egress_proxy", proxy_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    manifests = list((Path(__file__).resolve().parents[2] / "modules").rglob("module.manifest.json"))
    declared = {
        h
        for mp in manifests
        for h in ((json.loads(mp.read_text(encoding="utf-8")).get("egress") or {}).get("allow") or [])
    }
    assert declared, "expected declared egress.allow hosts in modules"
    missing = [h for h in sorted(declared) if not mod.host_allowed(h)]
    assert missing == [], f"egress_proxy missing manifest hosts: {missing}"
    assert frozenset({443, 80}) == mod.ALLOWED_CONNECT_PORTS

    ok_ollama, _, _ = validate_llm_egress_url("http://host.docker.internal:11434/v1", [])
    bad_port, _, _ = validate_llm_egress_url("http://host.docker.internal:8000/internal", [])
    bad_ext_port, _, _ = validate_llm_egress_url("https://api.openai.com:8443/v1", ["api.openai.com"])
    assert ok_ollama is True
    assert bad_port is False
    assert bad_ext_port is False
