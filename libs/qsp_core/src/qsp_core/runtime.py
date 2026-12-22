"""Module SDK – everything a module needs to be a good citizen of the platform.

* registration with a TTL lease, heartbeats, re-registration with exponential backoff + jitter
* runtime isolation probes: the platform hands out the probe list of the module's zone with the lease; the
  results travel with the heartbeat (operational telemetry – the network itself stays the boundary)
* graceful draining on SIGTERM: stop accepting work, cancel the running job cooperatively, unregister
* ``/health``, ``/manifest``, ``/metrics``; ``/v1/run`` (strategies) or ``/v1/refresh`` (sources)
* a causal data client for the data-hub (``as_of`` is mandatory) and a result publisher

A strategy module is therefore ~30 lines of glue around its pure logic (see ``templates/strategy``).
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import gc
import json
import logging
import os
import random
import socket
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pyarrow as pa
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .arrowio import ARROW_MEDIA_TYPE, frame_to_table, ipc_to_table, table_to_ipc
from .contract import SIGNALS_SCHEMA, TRIALS_SCHEMA, ModuleManifest, RefreshRequest, RunRequest, returns_schema
from .trials import config_id

log = logging.getLogger("qsp.runtime")

RUNS = Counter("qsp_module_runs_total", "Jobs executed by this module", ["module_id", "status"])
RUN_SECONDS = Histogram(
    "qsp_module_run_duration_seconds", "Job duration", ["module_id"], buckets=(1, 2, 5, 10, 20, 40, 80, 160)
)
REGISTERED = Gauge("qsp_module_registered", "1 while this module holds a valid lease", ["module_id"])
REREGISTRATIONS = Counter("qsp_module_reregistrations_total", "Lease re-acquisitions", ["module_id"])


def _now() -> datetime:
    return datetime.now(UTC)


class Cancelled(Exception):
    pass


def trim_process_memory() -> None:
    """Return freed Python, PyArrow pool, and glibc heap arenas to the OS."""
    gc.collect()
    with contextlib.suppress(Exception):
        pa.default_memory_pool().release_unused()
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


# --------------------------------------------------------------------------------------------------
# Data-hub client (causal reads, result writes)
# --------------------------------------------------------------------------------------------------


class DataHubClient:
    def __init__(self, base_url: str, timeout: float = 120.0, transport: httpx.BaseTransport | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        limits = httpx.Limits(max_keepalive_connections=4, max_connections=10, keepalive_expiry=2.5)
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport, limits=limits)

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(3):
            try:
                return self._http.request(method, url, **kwargs)
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(0.25 * (3**attempt))
        raise RuntimeError("unreachable")

    def dataset(
        self,
        capability: str,
        as_of: datetime,
        lease_token: str,
        snapshot: str | None = None,
        revisions: str = "all",
        symbols: list[str] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """All rows with event_time <= as_of AND knowledge_time <= as_of (barrier 1, enforced server-side).

        Every read carries the module's lease token: the data-hub attributes and audits reads per module and
        enforces per-token read ceilings (hold-out protection of the R&D module)."""
        params: dict[str, Any] = {"as_of": pd.Timestamp(as_of).isoformat(), "revisions": revisions}
        if snapshot:
            params["snapshot"] = snapshot
        if symbols:
            params["symbols"] = ",".join(symbols)
        if extra_params:
            params.update({k: v for k, v in extra_params.items() if v is not None})
        resp = self._request(
            "GET",
            f"/v1/datasets/{capability}",
            params=params,
            headers={"Authorization": f"Bearer {lease_token}"},
        )
        resp.raise_for_status()
        raw = resp.content
        del resp
        table, _ = ipc_to_table(raw)
        del raw
        df = table.to_pandas(self_destruct=True)
        del table
        with contextlib.suppress(Exception):
            pa.default_memory_pool().release_unused()
        return df

    def portfolio_meta(self, as_of: datetime, lease_token: str, portfolio_id: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"as_of": pd.Timestamp(as_of).isoformat()}
        if portfolio_id:
            params["portfolio_id"] = portfolio_id
        resp = self._request(
            "GET", "/v1/portfolio/meta", params=params, headers={"Authorization": f"Bearer {lease_token}"}
        )
        resp.raise_for_status()
        return resp.json()

    def publish_basket(self, table: pa.Table, envelope: dict[str, Any], lease_token: str) -> dict[str, Any]:
        resp = self._request(
            "POST",
            "/v1/results",
            params={"kind": "basket"},
            content=table_to_ipc(table, envelope),
            headers={"Content-Type": ARROW_MEDIA_TYPE, "Authorization": f"Bearer {lease_token}"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"data-hub rejected basket: {resp.status_code} {resp.text}")
        return resp.json()

    def publish(self, kind: str, table: pa.Table, envelope: dict[str, Any], lease_token: str) -> dict:
        resp = self._request(
            "POST",
            "/v1/results",
            params={"kind": kind},
            content=table_to_ipc(table, envelope),
            headers={"Content-Type": ARROW_MEDIA_TYPE, "Authorization": f"Bearer {lease_token}"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"data-hub rejected {kind}: {resp.status_code} {resp.text}")
        return resp.json()

    def ingest(self, capability: str, table: pa.Table, envelope: dict[str, Any], lease_token: str) -> dict:
        resp = self._request(
            "POST",
            f"/v1/ingest/{capability}",
            content=table_to_ipc(table, envelope),
            headers={"Content-Type": ARROW_MEDIA_TYPE, "Authorization": f"Bearer {lease_token}"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"data-hub rejected ingest of {capability}: {resp.status_code} {resp.text}")
        return resp.json()

    def coverage(self, capability: str, module_id: str, data_mode: str, lease_token: str) -> dict[str, Any]:
        resp = self._request(
            "GET",
            f"/v1/ingest/coverage/{capability}",
            params={"module_id": module_id, "data_mode": data_mode},
            headers={"Authorization": f"Bearer {lease_token}"},
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"data-hub coverage of {capability} failed: {resp.status_code} {resp.text}")
        return resp.json()

    def ingest_session(self, action: str, body: dict[str, Any], lease_token: str) -> dict:
        resp = self._request(
            "POST", f"/v1/ingest/sessions/{action}", json=body, headers={"Authorization": f"Bearer {lease_token}"}
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"data-hub session {action} failed: {resp.status_code} {resp.text}")
        return resp.json()


# --------------------------------------------------------------------------------------------------
# Job contexts handed to module code
# --------------------------------------------------------------------------------------------------


@dataclass
class JobState:
    run_id: str
    kind: str
    status: str = "running"  # running | succeeded | failed | cancelled
    started_at: datetime = field(default_factory=_now)
    finished_at: datetime | None = None
    error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "kind": self.kind,
            "status": self.status,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "error": self.error,
            "result": self.result,
        }


class StrategyContext:
    """What a strategy sees: causal data access bounded by ``as_of`` and a publisher with provenance."""

    def __init__(self, module: ModuleRuntime, req: RunRequest, job: JobState) -> None:
        self._m = module
        self.request = req
        self.job = job
        as_of = pd.Timestamp(req.as_of)
        self.as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
        self.params = req.params

    def dataset(self, capability: str, revisions: str = "all") -> pd.DataFrame:
        if capability not in self._m.manifest.capabilities_required:
            raise PermissionError(f"{capability} is not declared in capabilities_required")
        self.check_cancelled()
        return self._m.datahub.dataset(
            capability,
            self.as_of,
            self._m.require_token(),
            snapshot=self.request.snapshot_hash,
            revisions=revisions,
        )

    def check_cancelled(self) -> None:
        if self.job.cancel.is_set():
            raise Cancelled()

    def cancelled(self) -> bool:
        return self.job.cancel.is_set()

    def envelope(self, params: dict[str, Any]) -> dict[str, Any]:
        m = self._m.manifest
        return {
            "module_id": m.module_id,
            "module_version": m.version,
            "data_mode": self.request.data_mode,
            "snapshot_hash": self.request.snapshot_hash,
            "rng_seed": self.request.rng_seed,
            "as_of": self.as_of.isoformat(),
            "run_id": self.request.run_id,
            "created_at": _now().isoformat(),
            "trials": m.trials,
            "params": params,
        }

    def publish(
        self,
        book: pd.DataFrame,
        signals: pd.DataFrame,
        params: dict[str, Any],
        diagnostics: dict,
        trials: list[dict[str, Any]] | None = None,
    ) -> dict:
        """Write trials, signals, then returns (returns commit the run). Book index = bar timestamps.

        ``trials`` (optional): the parameter grid evaluated in this run, as ``{"params": {...}, "book": frame}``
        dicts. Every configuration is recorded in the platform's trial ledger, so the Deflated Sharpe counts it.
        """
        token = self._m.require_token()
        env = self.envelope(params)
        env["params"] = {**params, "diagnostics": diagnostics}
        if trials:
            grid = {config_id(t["params"]): t["params"] for t in trials}
            env["params"]["grid"] = grid
            frames = []
            for t in trials:
                b = t["book"][["gross_return", "turnover"]].copy()
                b.index.name = "ts"
                b = b.reset_index()
                b["config_id"] = config_id(t["params"])
                frames.append(b)
            self._m.datahub.publish("trials", frame_to_table(pd.concat(frames), TRIALS_SCHEMA), env, token)
        book = book.copy()
        book.index.name = "ts"
        returns_table = frame_to_table(book.reset_index(), returns_schema(list(book.columns)))
        signals_table = frame_to_table(signals, SIGNALS_SCHEMA)
        self._m.datahub.publish("signals", signals_table, env, token)
        return self._m.datahub.publish("returns", returns_table, env, token)


class SourceContext:
    """What a source sees: an ingest session on the data-hub's ingest listener.

    ``write="replace"`` (deterministic sources such as the simulator): the session's partitions replace the head
    of each capability it delivers. ``write="append"`` (online sources): the session adds to the head; the
    data-hub drops rows it already knows unchanged and stamps changed values as revisions."""

    def __init__(self, module: ModuleRuntime, req: RefreshRequest, job: JobState) -> None:
        self._m = module
        self.request = req
        self.job = job
        self.session_id: str | None = None
        self.stats: dict[str, dict[str, int]] = {}

    @property
    def module_id(self) -> str:
        return self._m.manifest.module_id

    def wants(self, capability: str) -> bool:
        """Whether this refresh asks for a capability (the scheduler may route only some of them here)."""
        return not self.request.capabilities or capability in self.request.capabilities

    def open(self, write: str = "replace") -> str:
        res = self._m.datahub.ingest_session(
            "open",
            {
                "module_id": self._m.manifest.module_id,
                "data_mode": self.request.data_mode,
                "rng_seed": self.request.rng_seed,
                "run_id": self.request.run_id,
                "write": write,
            },
            self._m.require_token(),
        )
        self.session_id = res["session_id"]
        return self.session_id

    def coverage(self, capability: str) -> dict[str, pd.Timestamp]:
        """Latest event_time per symbol this module has published for a capability (incremental fetches)."""
        res = self._m.datahub.coverage(capability, self.module_id, self.request.data_mode, self._m.require_token())
        return {sym: pd.Timestamp(ts) for sym, ts in (res.get("symbols") or {}).items()}

    def push(self, capability: str, table: pa.Table) -> dict:
        if capability not in self._m.manifest.capabilities_provided:
            raise PermissionError(f"{capability} is not declared in capabilities_provided")
        if self.job.cancel.is_set():
            raise Cancelled()
        env = {
            "session_id": self.session_id,
            "module_id": self._m.manifest.module_id,
            "module_version": self._m.manifest.version,
        }
        res = self._m.datahub.ingest(capability, table, env, self._m.require_token())
        agg = self.stats.setdefault(capability, {})
        for k, v in res.items():
            if isinstance(v, int):
                agg[k] = agg.get(k, 0) + v
        return res

    def push_frame(self, capability: str, df: pd.DataFrame, chunk_rows: int = 100_000) -> dict[str, int]:
        """Convenience for sources: cast a frame to the contract schema and push it in bounded batches (one
        partition each). Empty frames are skipped. Returns the summed ingest result."""
        from .contract import CAPABILITY_SCHEMAS

        total: dict[str, int] = {}
        if df is None or df.empty:
            return total
        schema = CAPABILITY_SCHEMAS[capability]
        for start in range(0, len(df), chunk_rows):
            res = self.push(capability, frame_to_table(df.iloc[start : start + chunk_rows], schema))
            for k, v in res.items():
                if isinstance(v, int):
                    total[k] = total.get(k, 0) + v
        return total

    def close(self) -> dict:
        return self._m.datahub.ingest_session("close", {"session_id": self.session_id}, self._m.require_token())


# --------------------------------------------------------------------------------------------------
# Runtime isolation probes (PLAN 3.11)
# --------------------------------------------------------------------------------------------------


def _reachable(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:  # refused, unreachable, timeout, DNS failure: all count as "not reachable"
        return False


def run_probes(probes: list[dict[str, Any]], timeout: float = 1.5, deadline: float = 10.0) -> dict[str, Any]:
    """TCP-connect every target of the platform-defined probe list (in parallel) and compare to the expectation.

    ``expect`` is ``blocked`` (must not connect) or ``reachable`` (positive control: proves the probe itself
    works, so "blocked" results are not an artefact of a broken network stack).

    ``timeout`` bounds the TCP connect; name resolution is not bounded by it, and Docker's embedded DNS can take
    seconds to answer NXDOMAIN for a host on a network the module is not attached to while several modules start.
    ``deadline`` bounds the whole probe: a target that has not connected by then is reported as not reachable
    (``error: "deadline"``) instead of silently missing from the report."""
    results: list[dict[str, Any] | None] = [None] * len(probes)

    def one(i: int, p: dict[str, Any]) -> None:
        reachable = _reachable(p["host"], int(p["port"]), timeout)
        results[i] = {**p, "reachable": reachable, "ok": reachable == (p["expect"] == "reachable")}

    threads = [threading.Thread(target=one, args=(i, p), daemon=True) for i, p in enumerate(probes)]
    for t in threads:
        t.start()
    end = time.monotonic() + deadline
    for t in threads:
        t.join(max(0.0, end - time.monotonic()))
    report: list[dict[str, Any]] = []
    for i, p in enumerate(probes):
        r = results[i]  # snapshot: a thread past its deadline may still write later, the report does not change
        if r is None:
            r = {**p, "reachable": False, "ok": p["expect"] != "reachable", "error": "deadline"}
        report.append(r)
    # A failed positive control can be a timeout under load (several modules starting at once): retry it once
    # with a longer timeout. A "blocked" target that connected is a real violation and is never retried.
    for i, r in enumerate(report):
        if not r["ok"] and r["expect"] == "reachable":
            time.sleep(1.0)
            reachable = _reachable(r["host"], int(r["port"]), timeout * 2)
            report[i] = {**r, "reachable": reachable, "ok": reachable, "retried": True}
    return {
        "status": "green" if report and all(r["ok"] for r in report) else "red",
        "checked_at": _now().isoformat(),
        "results": report,
    }


# --------------------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------------------


class ModuleRuntime:
    def __init__(
        self,
        manifest: ModuleManifest,
        on_run: Callable[[StrategyContext], dict] | None = None,
        on_refresh: Callable[[SourceContext], dict] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.manifest = manifest
        self.on_run = on_run
        self.on_refresh = on_refresh
        self.control_url = os.environ.get("QSP_CONTROL_URL", "http://control-plane:8000").rstrip("/")
        default_hub = "http://data-hub:8001" if manifest.kind == "source" else "http://data-hub:8000"
        self.datahub = DataHubClient(os.environ.get("QSP_DATAHUB_URL", default_hub))
        self.heartbeat_s = float(os.environ.get("QSP_HEARTBEAT_SECONDS", "5"))
        self.probe_interval_s = float(os.environ.get("QSP_PROBE_INTERVAL_SECONDS", "300"))
        self.instance_id = f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}"
        self.lease_id: str | None = None
        self.lease_token: str | None = None
        self.read_ceiling: str | None = None
        self.draining = False
        self.jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._transport = transport  # injectable for tests (httpx.MockTransport)
        self.probes: list[dict[str, Any]] = []
        self._probe_report: dict[str, Any] | None = None  # sent with the next heartbeat
        self._probe_due = 0.0

    # ---- lease management ------------------------------------------------------------------
    def require_token(self) -> str:
        if not self.lease_token:
            raise RuntimeError("module holds no lease")
        return self.lease_token

    async def _register(self, client: httpx.AsyncClient) -> None:
        resp = await client.post(
            f"{self.control_url}/v1/register",
            json={"manifest": self.manifest.model_dump(mode="json"), "instance_id": self.instance_id},
        )
        resp.raise_for_status()
        body = resp.json()
        self.lease_id, self.lease_token = body["lease_id"], body["lease_token"]
        self.read_ceiling = body.get("read_ceiling")
        self.probes = body.get("probes") or []
        self._probe_due = 0.0  # probe right after (re-)registration
        REGISTERED.labels(self.manifest.module_id).set(1)
        log.info("registered lease=%s ttl=%ss probes=%d", self.lease_id, body.get("ttl_seconds"), len(self.probes))

    async def ready(self, client: httpx.AsyncClient) -> bool:
        """Hook: hold (or give up) the lease only while this returns True. The lease-agent overrides it."""
        return True

    async def _maybe_probe(self) -> None:
        if not self.probes or time.monotonic() < self._probe_due:
            return
        self._probe_due = time.monotonic() + self.probe_interval_s
        self._probe_report = await asyncio.to_thread(run_probes, self.probes)
        if self._probe_report["status"] != "green":
            log.error("isolation probe violation: %s", [r for r in self._probe_report["results"] if not r["ok"]])

    async def lease_loop(self) -> None:
        backoff = 0.5
        async with httpx.AsyncClient(timeout=3.0, transport=self._transport) as client:
            while not self.draining:
                try:
                    if not await self.ready(client):
                        if self.lease_id is not None:
                            log.warning("not ready: giving up the lease")
                            await self.unregister()
                        await asyncio.sleep(self.heartbeat_s)
                        continue
                    if self.lease_id is None:
                        await self._register(client)
                        backoff = 0.5
                    else:
                        await self._maybe_probe()
                        beat: dict[str, Any] = {"lease_id": self.lease_id}
                        if self._probe_report is not None:
                            beat["probes"] = self._probe_report
                        resp = await client.post(
                            f"{self.control_url}/v1/heartbeat",
                            json=beat,
                            headers={"Authorization": f"Bearer {self.lease_token}"},
                        )
                        if resp.status_code in (401, 404, 410):  # lease unknown, e.g. control-plane restarted
                            log.warning("lease lost (%s), re-registering", resp.status_code)
                            self.lease_id = self.lease_token = None
                            REGISTERED.labels(self.manifest.module_id).set(0)
                            REREGISTRATIONS.labels(self.manifest.module_id).inc()
                            continue
                        resp.raise_for_status()
                        self._probe_report = None  # delivered
                    await asyncio.sleep(self.heartbeat_s)
                except (httpx.HTTPError, KeyError) as exc:
                    sleep = min(backoff, 8.0) * (0.5 + random.random())
                    log.warning("control-plane unavailable (%s); retry in %.1fs", exc.__class__.__name__, sleep)
                    await asyncio.sleep(sleep)
                    backoff = min(backoff * 2, 8.0)

    async def unregister(self) -> None:
        if not self.lease_id:
            return
        with contextlib.suppress(httpx.HTTPError):
            async with httpx.AsyncClient(timeout=2.0, transport=self._transport) as client:
                await client.request(
                    "DELETE",
                    f"{self.control_url}/v1/unregister",
                    json={"lease_id": self.lease_id},
                    headers={"Authorization": f"Bearer {self.lease_token}"},
                )
        log.info("unregistered lease=%s", self.lease_id)
        REGISTERED.labels(self.manifest.module_id).set(0)
        self.lease_id = None

    # ---- jobs --------------------------------------------------------------------------------
    def authorize(self, authorization: str | None) -> None:
        """Only the control-plane knows this module's lease token, so only it can trigger jobs."""
        if not self.lease_token or authorization != f"Bearer {self.lease_token}":
            raise HTTPException(status_code=403, detail="invalid lease token")
        if self.draining:
            raise HTTPException(status_code=503, detail="module is draining")

    def start_job(self, run_id: str, kind: str, fn: Callable[[JobState], dict]) -> JobState:
        with self._lock:
            if any(j.status == "running" for j in self.jobs.values()):
                raise HTTPException(status_code=409, detail="a job is already running")
            job = JobState(run_id=run_id, kind=kind)
            self.jobs[run_id] = job

        def target() -> None:
            t0 = time.perf_counter()
            try:
                job.result = fn(job) or {}
                job.status = "succeeded"
            except Cancelled:
                job.status = "cancelled"
            except Exception as exc:  # surfaced via /v1/runs/{id}
                log.exception("job %s failed", run_id)
                job.status, job.error = "failed", f"{exc.__class__.__name__}: {exc}"
            finally:
                job.finished_at = _now()
                RUNS.labels(self.manifest.module_id, job.status).inc()
                RUN_SECONDS.labels(self.manifest.module_id).observe(time.perf_counter() - t0)
                trim_process_memory()

        threading.Thread(target=target, name=f"job-{run_id}", daemon=True).start()
        return job

    async def drain(self, timeout: float = 10.0) -> None:
        self.draining = True
        for job in self.jobs.values():
            if job.status == "running":
                job.cancel.set()
        deadline = time.monotonic() + timeout
        while any(j.status == "running" for j in self.jobs.values()) and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
        await self.unregister()


def create_app(
    runtime: ModuleRuntime,
    configure_app: Callable[[FastAPI, ModuleRuntime], None] | None = None,
    health_extra: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    m = runtime.manifest

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        task = asyncio.create_task(runtime.lease_loop())
        try:
            yield
        finally:
            log.info("SIGTERM received: draining")
            await runtime.drain()
            task.cancel()

    app = FastAPI(title=m.module_id, version=m.version, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        out: dict[str, Any] = {
            "status": "draining" if runtime.draining else "ok",
            "registered": runtime.lease_id is not None,
        }
        if health_extra is not None:
            with contextlib.suppress(Exception):
                extra = health_extra()
                if isinstance(extra, dict):
                    out.update(extra)
        return out

    @app.get("/manifest")
    def manifest() -> dict:
        return m.model_dump(mode="json")

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/runs")
    def runs() -> list[dict]:
        return [j.public() for j in runtime.jobs.values()]

    @app.get("/v1/runs/{run_id}")
    def run_status(run_id: str) -> dict:
        job = runtime.jobs.get(run_id)
        if not job:
            raise HTTPException(status_code=404, detail="unknown run")
        return job.public()

    if runtime.on_run is not None:

        @app.post("/v1/run", status_code=202)
        def run(req: RunRequest, authorization: str | None = Header(None)) -> dict:
            runtime.authorize(authorization)
            job = runtime.start_job(
                req.run_id,
                "run",
                lambda job: runtime.on_run(StrategyContext(runtime, req, job)),  # type: ignore[misc]
            )
            return job.public()

    if runtime.on_refresh is not None:

        @app.post("/v1/refresh", status_code=202)
        def refresh(req: RefreshRequest, authorization: str | None = Header(None)) -> dict:
            runtime.authorize(authorization)
            job = runtime.start_job(
                req.run_id,
                "refresh",
                lambda job: runtime.on_refresh(SourceContext(runtime, req, job)),  # type: ignore[misc]
            )
            return job.public()

    if configure_app is not None:
        configure_app(app, runtime)

    return app


def load_manifest(path: str | Path | None = None) -> ModuleManifest:
    path = Path(path or os.environ.get("QSP_MANIFEST", "/app/module.manifest.json"))
    return ModuleManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))


def configure_logging() -> None:
    logging.basicConfig(
        level=os.environ.get("QSP_LOG_LEVEL", "INFO"),
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )


def install_egress_policy(manifest: ModuleManifest) -> None:
    """Contract 1.2: the SDK's HTTP client only reaches the hosts the manifest declares (E19 stage 1)."""
    from . import ingest

    if manifest.egress is not None:
        ingest.set_egress_allowlist(manifest.egress.allow)
        log.info("egress allowlist: %s", ", ".join(manifest.egress.allow))
    elif manifest.topology is not None and "qsp_egress" in manifest.topology.networks:
        log.warning("module joins qsp_egress without egress.allow – outbound hosts are not restricted by the SDK")


def serve(
    on_run: Callable[[StrategyContext], dict] | None = None,
    on_refresh: Callable[[SourceContext], dict] | None = None,
    manifest_path: str | None = None,
    manifest: ModuleManifest | None = None,
    configure_app: Callable[[FastAPI, ModuleRuntime], None] | None = None,
    health_extra: Callable[[], dict[str, Any]] | None = None,
) -> None:
    """Entry point of every module container."""
    configure_logging()
    manifest = manifest or load_manifest(manifest_path)
    install_egress_policy(manifest)
    runtime = ModuleRuntime(manifest, on_run=on_run, on_refresh=on_refresh)
    uvicorn.run(
        create_app(runtime, configure_app=configure_app, health_extra=health_extra),
        host="0.0.0.0",
        port=runtime.manifest.port,
        log_level="warning",
        timeout_graceful_shutdown=15,
    )
