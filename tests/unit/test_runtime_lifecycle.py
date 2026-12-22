"""Module SDK lifecycle against a fake control-plane: re-registration after a control-plane restart, backoff
while it is down, cooperative draining on SIGTERM, isolation probes via the heartbeat, the lease-agent gate."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx
import pytest
from fastapi import HTTPException
from qsp_core import runtime
from qsp_core.contract import ModuleManifest
from qsp_core.lease_agent import LeaseAgent

MANIFEST = ModuleManifest.model_validate(
    {"module_id": "strat-sdk", "kind": "strategy", "version": "0.1.0", "ui": {"label": "sdk"}}
)


class FakeControlPlane:
    """Minimal registry behind httpx.MockTransport. ``down`` makes every call fail with a connect error."""

    def __init__(self, probes: list[dict] | None = None) -> None:
        self.leases: set[str] = set()
        self.registrations = 0
        self.heartbeats: list[dict] = []
        self.unregistered: list[str] = []
        self.down = 0
        self.probes = probes or []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            self.down -= 1
            raise httpx.ConnectError("control-plane down", request=request)
        path = request.url.path
        if path == "/v1/register":
            self.registrations += 1
            lease = f"lease-{self.registrations}"
            self.leases.add(lease)
            return httpx.Response(201, json={"lease_id": lease, "lease_token": f"tok-{lease}", "probes": self.probes})
        body = json.loads(request.content or b"{}")
        if path == "/v1/heartbeat":
            if body["lease_id"] not in self.leases:
                return httpx.Response(404, json={"detail": "unknown lease"})
            self.heartbeats.append(body)
            return httpx.Response(200, json={"ttl_seconds": 15})
        if path == "/v1/unregister":
            self.unregistered.append(body["lease_id"])
            self.leases.discard(body["lease_id"])
            return httpx.Response(204)
        return httpx.Response(404)


def make(cp: FakeControlPlane) -> runtime.ModuleRuntime:
    rt = runtime.ModuleRuntime(MANIFEST, transport=httpx.MockTransport(cp.handler))
    rt.heartbeat_s = 0.02
    return rt


async def until(pred, timeout: float = 5.0) -> None:
    t0 = time.monotonic()
    while not pred():
        if time.monotonic() - t0 > timeout:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


def test_reregisters_after_control_plane_restart() -> None:
    cp = FakeControlPlane()
    rt = make(cp)

    async def scenario() -> None:
        task = asyncio.create_task(rt.lease_loop())
        await until(lambda: len(cp.heartbeats) >= 2)
        cp.leases.clear()  # control-plane restarted: the volatile registry forgot every lease
        await until(lambda: cp.registrations == 2 and len(cp.heartbeats) >= 4)
        rt.draining = True
        await task

    asyncio.run(scenario())
    assert rt.lease_id == "lease-2"


def test_backoff_with_jitter_while_control_plane_is_down(monkeypatch) -> None:
    cp = FakeControlPlane()
    cp.down = 4
    rt = make(cp)
    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)
        await real_sleep(0)

    monkeypatch.setattr(runtime.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(runtime.random, "random", lambda: 0.5)  # jitter factor 1.0

    async def scenario() -> None:
        task = asyncio.create_task(rt.lease_loop())
        await until(lambda: cp.registrations == 1)
        rt.draining = True
        await task

    asyncio.run(scenario())
    backoff = [x for x in sleeps if x >= 0.1]  # the test helper's own 10 ms polls are not backoff
    assert backoff[:4] == [0.5, 1.0, 2.0, 4.0]  # exponential, capped at 8 s, jitter 0.5x–1.5x


def test_draining_cancels_the_job_and_unregisters() -> None:
    cp = FakeControlPlane()
    rt = make(cp)
    started = []

    def slow_job(job: runtime.JobState) -> dict:
        started.append(True)
        while True:  # cooperative: a real strategy calls ctx.check_cancelled() between steps
            if job.cancel.is_set():
                raise runtime.Cancelled()
            time.sleep(0.01)

    async def scenario() -> runtime.JobState:
        task = asyncio.create_task(rt.lease_loop())
        await until(lambda: rt.lease_id is not None)
        job = rt.start_job("run-1", "run", slow_job)
        await until(lambda: bool(started))
        await rt.drain(timeout=5)
        await task
        return job

    job = asyncio.run(scenario())
    assert job.status == "cancelled"  # no half-written results
    assert cp.unregistered == ["lease-1"]
    with pytest.raises(HTTPException) as exc:  # draining modules accept no new work
        rt.authorize("Bearer tok-lease-1")
    assert exc.value.status_code in (403, 503)


def test_isolation_probe_report_travels_with_the_heartbeat() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    open_port = listener.getsockname()[1]
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    closed_port = closed.getsockname()[1]
    closed.close()
    probes = [
        {"name": "positive control", "host": "127.0.0.1", "port": open_port, "expect": "reachable"},
        {"name": "must be blocked", "host": "127.0.0.1", "port": closed_port, "expect": "blocked"},
    ]
    cp = FakeControlPlane(probes)
    rt = make(cp)

    async def scenario() -> None:
        task = asyncio.create_task(rt.lease_loop())
        await until(lambda: any("probes" in h for h in cp.heartbeats))
        rt.draining = True
        await task

    try:
        asyncio.run(scenario())
        leak = runtime.run_probes([{**probes[0], "expect": "blocked"}])  # unexpectedly reachable
    finally:
        listener.close()
    assert leak["status"] == "red" and leak["results"][0]["reachable"]
    report = next(h["probes"] for h in cp.heartbeats if "probes" in h)
    assert report["status"] == "green" and len(report["results"]) == 2
    # an expectation that does not hold turns the report red
    assert runtime.run_probes([{**probes[1], "expect": "reachable"}])["status"] == "red"


def test_lease_agent_holds_the_lease_only_while_targets_are_healthy() -> None:
    cp = FakeControlPlane()
    healthy = {"up": False}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "grafana":
            return httpx.Response(200 if healthy["up"] else 503)
        return cp.handler(request)

    agent = LeaseAgent(MANIFEST, ["http://grafana:8080/api/health"], transport=httpx.MockTransport(handler))
    agent.heartbeat_s = 0.02

    async def scenario() -> None:
        task = asyncio.create_task(agent.lease_loop())
        await asyncio.sleep(0.1)
        assert cp.registrations == 0  # foreign image not healthy yet: no lease, gateway keeps the route closed
        healthy["up"] = True
        await until(lambda: agent.lease_id is not None)
        healthy["up"] = False
        await until(lambda: cp.unregistered == ["lease-1"])
        agent.draining = True
        await task

    asyncio.run(scenario())


def test_probe_stuck_in_name_resolution_is_reported_not_dropped(monkeypatch) -> None:
    """A probe still resolving at the deadline appears in the report as not reachable (it did not connect)."""
    gate = threading.Event()
    calls: list[str] = []

    def slow(host: str, port: int, timeout: float) -> bool:
        calls.append(host)
        if host == "slow-dns" and calls.count(host) == 1:  # only the first, parallel attempt hangs
            gate.wait(5)
        return False

    monkeypatch.setattr(runtime, "_reachable", slow)
    probes = [
        {"name": "other zone", "host": "slow-dns", "port": 8000, "expect": "blocked"},
        {"name": "fast", "host": "fast", "port": 8000, "expect": "blocked"},
    ]
    try:
        report = runtime.run_probes(probes, deadline=0.3)
    finally:
        gate.set()
    assert report["status"] == "green"
    assert [r["name"] for r in report["results"]] == ["other zone", "fast"]
    assert report["results"][0]["error"] == "deadline" and report["results"][0]["reachable"] is False
    # a positive control that never answered is red (after its single retry)
    monkeypatch.setattr(runtime.time, "sleep", lambda s: None)
    gate.clear()
    calls.clear()
    try:
        red = runtime.run_probes([{**probes[0], "expect": "reachable"}], deadline=0.3)
    finally:
        gate.set()
    assert red["status"] == "red" and red["results"][0]["retried"] is True
