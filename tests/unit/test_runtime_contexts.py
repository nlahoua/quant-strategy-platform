"""Module SDK on the host: data-hub client, strategy and source job contexts, the module app's endpoints.

The data-hub is an ``httpx.MockTransport`` that records every request, so the tests see exactly what a module puts
on the wire: the order of result writes, the envelope (with the M3 parameter grid) and the Arrow schemas.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from qsp_core import ingest, runtime
from qsp_core.arrowio import frame_to_table, ipc_to_table, table_to_ipc
from qsp_core.contract import CAPABILITY_SCHEMAS, RefreshRequest, RunRequest
from qsp_core.trials import config_id

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = runtime.load_manifest(ROOT / "modules/strategies/strat-garch-breakout/module.manifest.json")
SOURCE = runtime.load_manifest(ROOT / "modules/sources/binance/module.manifest.json")


class FakeHub:
    def __init__(self, fail: str | None = None) -> None:
        self.calls: list[tuple[str, str, dict, bytes]] = []
        self.fail = fail

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.calls.append((request.method, path, dict(request.url.params), request.content))
        if self.fail and self.fail in path:
            return httpx.Response(422, text="nope")
        if path.startswith("/v1/datasets/"):
            df = pd.DataFrame({"symbol": ["X"], "event_time": [pd.Timestamp("2025-01-01", tz="UTC")]})
            df["knowledge_time"] = df["event_time"]
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = 1.0
            return httpx.Response(
                200, content=table_to_ipc(frame_to_table(df, CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]))
            )
        if path == "/v1/results":
            return httpx.Response(200, json={"kind": request.url.params["kind"]})
        if path.startswith("/v1/ingest/sessions/open"):
            return httpx.Response(200, json={"session_id": "s-1"})
        if path.startswith("/v1/ingest/coverage/"):
            return httpx.Response(200, json={"symbols": {"BTCUSDT": "2026-01-01T00:00:00Z"}})
        if path.startswith("/v1/ingest/"):
            return httpx.Response(200, json={"accepted": 2, "quarantined": 0, "note": "x"})
        return httpx.Response(404)


def make(manifest, fail=None, **kw):
    hub = FakeHub(fail)
    rt = runtime.ModuleRuntime(manifest, **kw)
    rt.datahub = runtime.DataHubClient("http://hub", transport=httpx.MockTransport(hub.handler))
    rt.lease_token = "lease"
    return rt, hub


def run_request(**kw) -> RunRequest:
    base = {"run_id": "r1", "snapshot_hash": "a" * 64, "data_mode": "simulated", "as_of": "2026-01-01T00:00:00"}
    return RunRequest(**{**base, **kw})


def book(n=5) -> pd.DataFrame:
    idx = pd.date_range("2025-01-01", periods=n, freq="1D", tz="UTC")
    return pd.DataFrame(
        {"gross_return": 0.001, "turnover": 0.1, "gross_exposure": 1.0, "net_exposure": 1.0, "impact_unit": 1e-7},
        index=idx,
    )


def test_strategy_context_reads_causally_and_publishes_trials_first():
    rt, hub = make(STRATEGY)
    ctx = runtime.StrategyContext(rt, run_request(), runtime.JobState("r1", "run"))
    assert ctx.as_of.tzinfo is not None  # naive as_of is read as UTC
    df = ctx.dataset("crypto.spot.ohlcv")
    assert len(df) == 1 and hub.calls[0][2]["as_of"].startswith("2026-01-01")
    with pytest.raises(PermissionError):
        ctx.dataset("crypto.perp.funding")  # not declared by this strategy
    sig = pd.DataFrame({"ts": book().index[:1], "symbol": ["X"], "weight": [1.0]})
    cfgs = [{"threshold": 2.0}, {"threshold": 3.0}]
    ctx.publish(book(), sig, {"threshold": 2.0}, {"trades": 1}, trials=[{"params": c, "book": book()} for c in cfgs])
    kinds = [c[2]["kind"] for c in hub.calls if c[1] == "/v1/results"]
    assert kinds == ["trials", "signals", "returns"]  # returns commit the run, so they come last
    tables = {c[2]["kind"]: ipc_to_table(c[3]) for c in hub.calls if c[1] == "/v1/results"}
    trials_table, env = tables["trials"]
    assert set(env["params"]["grid"]) == {config_id(c) for c in cfgs} and env["trials"] == STRATEGY.trials
    assert trials_table.num_rows == 10 and "impact_unit" in tables["returns"][0].column_names
    assert tables["returns"][1] == env  # one envelope for the whole run


def test_publish_failures_and_cancellation_surface():
    rt, _ = make(STRATEGY, fail="/v1/results")
    job = runtime.JobState("r1", "run")
    ctx = runtime.StrategyContext(rt, run_request(), job)
    sig = pd.DataFrame({"ts": book().index[:1], "symbol": ["X"], "weight": [1.0]})
    with pytest.raises(RuntimeError, match="rejected"):
        ctx.publish(book(), sig, {}, {})
    job.cancel.set()
    assert ctx.cancelled()
    with pytest.raises(runtime.Cancelled):
        ctx.check_cancelled()
    rt.lease_token = None
    with pytest.raises(RuntimeError, match="no lease"):
        rt.require_token()


def test_source_context_session_coverage_and_batches():
    rt, hub = make(SOURCE)
    req = RefreshRequest(run_id="r2", data_mode="online", capabilities=["crypto.spot.ohlcv"])
    job = runtime.JobState("r2", "refresh")
    ctx = runtime.SourceContext(rt, req, job)
    assert ctx.module_id == "binance" and ctx.wants("crypto.spot.ohlcv") and not ctx.wants("crypto.perp.funding")
    assert ctx.open("append") == "s-1"
    assert ctx.coverage("crypto.spot.ohlcv")["BTCUSDT"] == pd.Timestamp("2026-01-01", tz="UTC")
    rows = pd.DataFrame(
        {
            "symbol": "BTCUSDT",
            "event_time": pd.date_range("2025-01-01", periods=5, freq="5min", tz="UTC"),
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
        }
    )
    rows["knowledge_time"] = rows["event_time"]
    total = ctx.push_frame("crypto.spot.ohlcv", rows, chunk_rows=2)
    assert total == {"accepted": 6, "quarantined": 0}  # three batches of at most two rows
    assert ctx.stats["crypto.spot.ohlcv"]["accepted"] == 6
    assert ctx.push_frame("crypto.spot.ohlcv", rows.iloc[:0]) == {}
    with pytest.raises(PermissionError):
        ctx.push("equities.us.ohlcv", frame_to_table(rows.iloc[:0], CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]))
    ctx.close()
    assert hub.calls[-1][1] == "/v1/ingest/sessions/close"
    job.cancel.set()
    with pytest.raises(runtime.Cancelled):
        ctx.push("crypto.spot.ohlcv", frame_to_table(rows, CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]))


@pytest.mark.parametrize("fail", ["/v1/ingest/crypto", "/v1/ingest/coverage", "/v1/ingest/sessions"])
def test_ingest_errors_are_raised(fail):
    rt, _ = make(SOURCE, fail=fail)
    ctx = runtime.SourceContext(rt, RefreshRequest(run_id="r", data_mode="online"), runtime.JobState("r", "x"))
    rows = frame_to_table(
        pd.DataFrame(columns=[f.name for f in CAPABILITY_SCHEMAS["crypto.spot.ohlcv"]]),
        CAPABILITY_SCHEMAS["crypto.spot.ohlcv"],
    )
    with pytest.raises(RuntimeError):
        if "sessions" in fail:
            ctx.open()
        elif "coverage" in fail:
            ctx.coverage("crypto.spot.ohlcv")
        else:
            ctx.push("crypto.spot.ohlcv", rows)


def wait_for(pred, timeout=5.0):
    t0 = time.monotonic()
    while not pred():
        assert time.monotonic() - t0 < timeout, "timeout"
        time.sleep(0.02)


def test_module_app_endpoints_and_job_lifecycle():
    calls = []

    def on_run(ctx: runtime.StrategyContext) -> dict:
        calls.append(ctx.request.run_id)
        if ctx.request.params.get("boom"):
            raise ValueError("bad parameter")
        if ctx.request.params.get("slow"):
            while not ctx.cancelled():
                time.sleep(0.01)
            ctx.check_cancelled()
        return {"ok": True}

    rt, _ = make(STRATEGY, on_run=on_run)
    app = TestClient(runtime.create_app(rt))  # no context manager: no lease loop against a real control-plane
    assert app.get("/health").json() == {"status": "ok", "registered": False}
    assert app.get("/manifest").json()["module_id"] == STRATEGY.module_id
    assert app.get("/metrics").status_code == 200
    body = json.loads(run_request(run_id="ok-1").model_dump_json())
    assert app.post("/v1/run", json=body).status_code == 403  # only the control-plane holds the lease token
    auth = {"Authorization": "Bearer lease"}
    assert app.post("/v1/run", json=body, headers=auth).status_code == 202
    wait_for(lambda: rt.jobs["ok-1"].status != "running")
    assert app.get("/v1/runs/ok-1").json()["result"] == {"ok": True}
    assert app.get("/v1/runs/unknown").status_code == 404
    boom = {**body, "run_id": "boom-1", "params": {"boom": True}}
    app.post("/v1/run", json=boom, headers=auth)
    wait_for(lambda: rt.jobs["boom-1"].status != "running")
    assert rt.jobs["boom-1"].status == "failed" and "bad parameter" in rt.jobs["boom-1"].error
    slow = {**body, "run_id": "slow-1", "params": {"slow": True}}
    app.post("/v1/run", json=slow, headers=auth)
    assert app.post("/v1/run", json={**body, "run_id": "x"}, headers=auth).status_code == 409  # one job at a time
    rt.jobs["slow-1"].cancel.set()
    wait_for(lambda: rt.jobs["slow-1"].status != "running")
    assert rt.jobs["slow-1"].status == "cancelled"
    assert len(app.get("/v1/runs").json()) == 3
    rt.draining = True
    assert app.post("/v1/run", json={**body, "run_id": "late"}, headers=auth).status_code == 503
    assert app.get("/health").json()["status"] == "draining"


def test_source_app_and_egress_policy(monkeypatch):
    rt, _ = make(SOURCE, on_refresh=lambda ctx: {"refreshed": ctx.request.data_mode})
    app = TestClient(runtime.create_app(rt))
    body = {"run_id": "f1", "data_mode": "online"}
    assert app.post("/v1/refresh", json=body, headers={"Authorization": "Bearer lease"}).status_code == 202
    wait_for(lambda: rt.jobs["f1"].status != "running")
    assert rt.jobs["f1"].result == {"refreshed": "online"}
    before = ingest.egress_allowlist()
    try:
        runtime.install_egress_policy(SOURCE)
        assert set(ingest.egress_allowlist() or ()) == set(SOURCE.egress.allow)
        open_manifest = SOURCE.model_copy(update={"egress": None})
        runtime.install_egress_policy(open_manifest)  # warns, leaves the policy as it was
    finally:
        ingest.set_egress_allowlist(before)
    runtime.configure_logging()
    assert np.isfinite(rt.heartbeat_s)
