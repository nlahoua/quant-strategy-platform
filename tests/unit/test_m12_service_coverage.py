"""Additional service-layer coverage tests for data-hub and control-plane endpoints."""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qsp_core import sim
from qsp_core.arrowio import frame_to_table, table_to_ipc
from qsp_core.contract import CAPABILITY_SCHEMAS, RETURNS_SCHEMA, SIGNALS_SCHEMA


def _seed_simulated_snapshot(admin: TestClient, ingest: TestClient) -> str:
    mkt = sim.generate_market(
        2026,
        start=pd.Timestamp("2025-01-01", tz="UTC"),
        n_days=70,
        inject_faults=False,
    )
    sess = ingest.post(
        "/v1/ingest/sessions/open",
        json={"module_id": "simulator", "data_mode": "simulated", "rng_seed": 2026, "run_id": "m12-cov-sim"},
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
    ingest.post("/v1/ingest/sessions/close", json={"session_id": sess["session_id"]})
    snap = admin.post("/v1/snapshots/commit", json={"data_mode": "simulated"}).json()["snapshot_hash"]
    f_dates = pd.date_range("2025-01-02", periods=55, freq="1D", tz="UTC")
    rets = [0.001 + 0.003 * ((i % 5) - 2) / 5.0 for i in range(55)]
    book = pd.DataFrame(
        {"ts": f_dates, "gross_return": rets, "turnover": 0.04, "gross_exposure": 1.0, "net_exposure": 1.0}
    )
    sig = pd.DataFrame({"ts": f_dates[:1], "symbol": ["SIMBTC"], "weight": [1.0]})
    env = {
        "module_id": "strat-trend-carry",
        "module_version": "0.1.0",
        "data_mode": "simulated",
        "snapshot_hash": snap,
        "rng_seed": 2026,
        "as_of": "2025-03-10T00:00:00+00:00",
        "run_id": "m12-cov-strat",
        "created_at": "2026-12-22T00:00:00+00:00",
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
    return str(snap)


def test_datahub_ops_mutations_specs_and_benchmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    from data_hub import main

    monkeypatch.setattr(main, "VIEWER_TOKEN", "viewer-tok")
    anon = TestClient(main.app)
    viewer = TestClient(main.app, headers={"Authorization": "Bearer viewer-tok"})
    admin = TestClient(main.app, headers={"Authorization": "Bearer test-admin-token"})
    ingest = TestClient(main.ingest_app)

    snap = _seed_simulated_snapshot(admin, ingest)

    # /v1/auth/whoami (401, viewer, admin)
    assert anon.get("/v1/auth/whoami").status_code == 401
    assert viewer.get("/v1/auth/whoami").json()["kind"] == "viewer"
    assert admin.get("/v1/auth/whoami").json()["kind"] == "admin"

    # /v1/health/data, /v1/state, /v1/snapshots, /v1/quarantine, /v1/runs
    assert viewer.get("/v1/health/data").status_code == 200
    assert viewer.get("/v1/state").status_code == 200
    assert viewer.get("/v1/snapshots").status_code == 200
    assert viewer.get(f"/v1/snapshots/{snap}").status_code == 200
    assert viewer.get("/v1/quarantine").status_code == 200
    assert viewer.get("/v1/runs").status_code == 200
    assert viewer.get("/v1/datasets/crypto.spot.ohlcv").status_code == 400
    assert viewer.get("/v1/datasets/crypto.spot.ohlcv", params={"as_of": "2025-03-10T00:00:00Z"}).status_code == 200
    assert (
        viewer.get("/v1/datasets/crypto.spot.ohlcv/revisions", params={"as_of": "2025-03-10T00:00:00Z"}).status_code
        == 200
    )

    # /v1/math-specs (all + single + 404)
    specs = viewer.get("/v1/math-specs")
    assert specs.status_code == 200 and isinstance(specs.json(), list)
    assert viewer.get("/v1/math-specs/strat-trend-carry").status_code == 200
    assert viewer.get("/v1/math-specs/nonexistent-mod").status_code == 404

    # /v1/ops/data-quality (cold + warm cached + explicit as_of) & /v1/ops/daily-check
    dq1 = viewer.get("/v1/ops/data-quality")
    dq2 = viewer.get("/v1/ops/data-quality")
    dq3 = viewer.get("/v1/ops/data-quality", params={"as_of": "2025-03-10T00:00:00Z"})
    assert dq1.status_code == 200 and dq2.status_code == 200 and dq3.status_code == 200
    dc = viewer.get("/v1/ops/daily-check")
    assert dc.status_code == 200 and "status" in dc.json()

    # /v1/ops/shadow & /v1/ops/shadow/record
    assert viewer.get("/v1/ops/shadow").status_code == 200
    assert viewer.post("/v1/ops/shadow/record").status_code in (401, 403)
    rec = admin.post("/v1/ops/shadow/record", json={})
    assert rec.status_code in (200, 400, 422)

    # /v1/tearsheet, /v1/evaluation, /v1/trials, /v1/compare/*
    ts = viewer.get("/v1/tearsheet/strat-trend-carry")
    assert ts.status_code == 200 and "<script" not in ts.text.lower()
    assert viewer.get("/v1/tearsheet/nonexistent-mod").status_code == 404
    assert viewer.get("/v1/evaluation/strat-trend-carry").status_code == 200
    assert viewer.get("/v1/trials/strat-trend-carry").status_code == 200
    assert viewer.get("/v1/compare/summary").status_code == 200
    assert viewer.get("/v1/compare/validation").status_code == 200
    assert viewer.get("/v1/compare/correlations").status_code == 200
    assert viewer.get("/v1/charts/timeseries").status_code == 200
    assert viewer.get("/v1/overview/regime").status_code == 400
    assert viewer.get("/v1/overview/regime", params={"as_of": "2025-03-10T00:00:00Z"}).status_code == 200
    assert viewer.get("/v1/dsp/indices", params={"as_of": "2025-03-10T00:00:00Z"}).status_code == 200
    assert viewer.get("/v1/stats/calibration").status_code in (200, 404)

    # /v1/portfolio/tax-de with BMF years & loss pools
    tax22 = viewer.get(
        "/v1/portfolio/tax-de",
        params={
            "portfolio_id": "demo_main",
            "bmf_year": 2022,
            "equity_loss_pool_eur": 250.0,
            "general_loss_pool_eur": 100.0,
        },
    )
    tax26 = viewer.get(
        "/v1/portfolio/tax-de", params={"portfolio_id": "demo_main", "bmf_year": 2026, "used_pauschbetrag_eur": 400.0}
    )
    assert tax22.status_code == 200 and tax26.status_code == 200
    assert tax22.json().get("basiszins_pct", 0.0) <= 0.0 or tax22.json().get("vorabpauschale_tax_eur", 0.0) == 0.0

    # /v1/reconciliation/live & /v1/mutations/*
    assert viewer.get("/v1/reconciliation/live").status_code == 200
    assert viewer.get("/v1/mutations/campaign").status_code == 200
    assert viewer.post(
        "/v1/mutations/run", json={"parent_id": "strat-trend-carry", "operator_id": "BAD_OP"}
    ).status_code in (401, 403)
    assert (
        admin.post("/v1/mutations/run", json={"parent_id": "strat-trend-carry", "operator_id": "BAD_OP"}).status_code
        == 422
    )
    assert (
        admin.post("/v1/mutations/run", json={"parent_id": "", "operator_id": "OP_ABLATION_PRUNE"}).status_code == 422
    )

    # /v1/benchmarks/system (GET + POST validation + privacy 422)
    assert viewer.get("/v1/benchmarks/system").status_code == 200
    assert admin.post("/v1/benchmarks/system", json={"bad": True}).status_code == 422
    assert (
        admin.post(
            "/v1/benchmarks/system",
            json={"environment": {"note": "user_real_portfolio"}, "tiers": {}},
        ).status_code
        == 422
    )
    assert (
        admin.post(
            "/v1/benchmarks/system",
            json={"environment": {"os": "linux"}, "tiers": {"tier1": {}}, "generated_at": "2026-12-22T00:00:00Z"},
        ).status_code
        == 200
    )

    # /v1/rnd/* & /v1/audit/reads
    assert viewer.get("/v1/rnd/summary").status_code == 200
    assert viewer.get("/v1/rnd/evolution-context").status_code == 400
    assert viewer.get("/v1/rnd/evolution-context", params={"as_of": "2025-03-10T00:00:00Z"}).status_code in (200, 403)
    assert viewer.get("/v1/rnd/catalog").status_code == 200
    assert admin.post("/v1/rnd/catalog/nonexistent-id/archive").status_code == 404
    assert viewer.get("/v1/audit/reads").status_code in (401, 403)
    assert admin.get("/v1/audit/reads").status_code == 200


def test_control_plane_lease_gateway_events_and_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    from control_plane import main as cp_main
    from control_plane.events import EventBus, sse
    from control_plane.scheduler import Pipeline

    monkeypatch.setattr(cp_main, "ADMIN_TOKEN", "cp-admin-tok")
    admin_hdr = {"Authorization": "Bearer cp-admin-tok"}
    client = TestClient(cp_main.app)
    lease_client = TestClient(cp_main.lease_app)

    # Lease-only listener
    assert lease_client.get("/health").status_code == 200
    assert lease_client.get("/v1/topology").status_code == 404

    manifest = {
        "module_id": "strat-cov-test",
        "kind": "strategy",
        "version": "0.1.0",
        "contract": "1.2",
        "description": "Coverage test strategy",
        "capabilities_required": ["crypto.spot.ohlcv"],
        "capabilities_provided": ["strategy.returns", "strategy.signals"],
        "data_modes": ["simulated"],
        "port": 8080,
        "endpoints": {
            "health": "/health",
            "manifest": "/manifest",
            "metrics": "/metrics",
            "run": "/v1/run",
        },
        "resources": {"cpus": 0.5, "memory": "256m"},
        "topology": {
            "compose_project": "qsp-mod-strat-cov-test",
            "networks": ["qsp_compute"],
            "containers": [{"name": "qsp-strat-cov-test", "role": "main", "networks": ["qsp_compute"]}],
        },
        "ui": {"label": "Cov Test", "color": "#2563eb", "panels": []},
    }
    reg = lease_client.post("/v1/register", json={"manifest": manifest, "instance_id": "cov-1"})
    assert reg.status_code == 201, reg.text
    lease_id = reg.json()["lease_id"]
    lease_tok = reg.json()["lease_token"]
    tok_hdr = {"Authorization": f"Bearer {lease_tok}"}

    # Heartbeat (green + red probe transition)
    hb = lease_client.post(
        "/v1/heartbeat",
        headers=tok_hdr,
        json={"lease_id": lease_id, "probes": {"status": "green", "results": [{"name": "hub", "ok": True}]}},
    )
    assert hb.status_code == 200
    hb_red = lease_client.post(
        "/v1/heartbeat",
        headers=tok_hdr,
        json={"lease_id": lease_id, "probes": {"status": "red", "results": [{"name": "inet", "ok": False}]}},
    )
    assert hb_red.status_code == 200

    # Verify / resolve / module lookup / gateway authorize / prometheus targets / pipelines / metrics
    assert (
        client.post("/v1/leases/verify", json={"module_id": "strat-cov-test", "lease_token": lease_tok}).status_code
        == 204
    )
    assert (
        client.post("/v1/leases/verify", json={"module_id": "strat-cov-test", "lease_token": "wrong"}).status_code
        == 403
    )
    assert client.post("/v1/leases/resolve", json={"lease_token": lease_tok}).status_code == 200
    assert client.get("/v1/modules/strat-cov-test").status_code == 200
    assert client.get("/v1/modules/missing-mod").status_code == 404
    assert client.get("/v1/prometheus/targets").status_code == 200
    assert (
        client.get(
            "/v1/gateway/authorize", headers={"X-Original-URI": "/api/modules/strat-cov-test/v1/health"}
        ).status_code
        == 204
    )
    assert client.get("/v1/dsp/indices").status_code == 400
    assert client.get("/v1/dsp/indices", params={"as_of": "2025-03-10T00:00:00Z"}).status_code == 401
    assert client.get("/v1/pipelines").status_code == 200
    assert client.get("/v1/pipeline/missing").status_code == 404
    assert client.get("/metrics").status_code == 200
    assert (
        client.post(
            "/v1/topology/shadow",
            headers=admin_hdr,
            json={"checked_at": "2026-12-22T00:00:00Z", "networks": ["qsp_compute"], "containers": []},
        ).status_code
        == 204
    )
    assert client.post("/v1/sources/fred/key", json={"api_key": ""}).status_code in (401, 403)
    assert client.post("/v1/sources/fred/key", headers=admin_hdr, json={"api_key": ""}).status_code in (200, 422, 503)

    # Unregister
    assert (
        lease_client.request("DELETE", "/v1/unregister", headers=tok_hdr, json={"lease_id": lease_id}).status_code
        == 204
    )
    assert (
        lease_client.request("DELETE", "/v1/unregister", headers=tok_hdr, json={"lease_id": lease_id}).status_code
        == 404
    )

    # EventBus + SSE helper
    bus = EventBus(history=5)
    loop = asyncio.new_event_loop()
    try:
        bus.bind(loop)
        q = bus.subscribe()
        for i in range(6):
            bus.publish("ping", {"i": i})
        assert len(bus.history) == 5
        loop.run_until_complete(asyncio.sleep(0))
        item = q.get_nowait()
        assert "event: ping" in sse(item)
        bus.unsubscribe(q)
    finally:
        loop.close()

    # Pipeline helper + resolve_capabilities
    from control_plane.registry import Registry
    from control_plane.scheduler import resolve_capabilities
    from qsp_core.contract import ModuleManifest

    p = Pipeline(pipeline_id="p1", modules=["strat-cov-test"], refresh=False)
    p.step("start", count=1)
    assert p.steps and p.steps[0]["step"] == "start"
    reg_tmp = Registry(ttl=15.0)
    src_m = ModuleManifest.model_validate(
        {
            "module_id": "sim-cov",
            "kind": "source",
            "version": "0.1.0",
            "contract": "1.2",
            "description": "sim",
            "capabilities_required": [],
            "capabilities_provided": ["crypto.spot.ohlcv", "macro.us.rates"],
            "data_modes": ["simulated"],
            "port": 8080,
            "endpoints": {
                "health": "/health",
                "manifest": "/manifest",
                "metrics": "/metrics",
                "refresh": "/v1/refresh",
            },
            "resources": {"cpus": 0.5, "memory": "256m"},
            "topology": {
                "compose_project": "qsp-mod-sim-cov",
                "networks": ["qsp_ingest"],
                "containers": [{"name": "qsp-sim-cov", "role": "main", "networks": ["qsp_ingest"]}],
            },
            "ui": {"label": "Sim", "color": "#888888", "panels": []},
        }
    )
    reg_tmp.register(src_m, "s1", source_ip="10.230.20.20", observed_zone="qsp_ingest")
    reg_tmp.register(
        ModuleManifest.model_validate(manifest), "c1", source_ip="10.230.10.20", observed_zone="qsp_compute"
    )
    g_sim = resolve_capabilities(reg_tmp.leases(), "simulated")
    g_hyb = resolve_capabilities(reg_tmp.leases(), "hybrid", {"crypto.spot.ohlcv": "sim-cov"})
    assert "crypto.spot.ohlcv" in g_sim["provided"] and "crypto.spot.ohlcv" in g_hyb["provided"]
