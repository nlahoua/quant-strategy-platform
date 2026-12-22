"""control-plane: lease registry, HTTP service discovery, event stream, route authorisation, scheduler,
zero-socket topology (observed zones, isolation probes, conformance) and the metrics proxy for ingest modules."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, ValidationError
from qsp_core.contract import HOME_ZONE, ModuleManifest

from . import topology
from .events import EventBus, sse
from .registry import Lease, LeaseConflict, Registry
from .scheduler import Scheduler, resolve_capabilities

log = logging.getLogger("qsp.control-plane")

ADMIN_TOKEN = os.environ.get("QSP_ADMIN_TOKEN", "")
DATAHUB_URL = os.environ.get("QSP_DATAHUB_URL", "http://data-hub:8000")
TTL = float(os.environ.get("QSP_LEASE_TTL", "15"))
HEARTBEAT = float(os.environ.get("QSP_HEARTBEAT_SECONDS", "5"))
REAP_INTERVAL = float(os.environ.get("QSP_REAP_INTERVAL", "1"))
AUTO_RUN = os.environ.get("QSP_AUTO_RUN", "true").lower() == "true"
RND_CUTOFF = os.environ.get("QSP_RND_TRAIN_CUTOFF_AS_OF", "")
METRICS_PROXY_MAX_BYTES = 4 * 2**20

# label "module_kind", not "kind": Prometheus attaches the registry's own target label "kind" to every series
MODULES = Gauge("qsp_registry_modules", "Registered modules", ["module_kind"])
EXPIRATIONS = Counter("qsp_lease_expirations_total", "Leases removed by the reaper")
REGISTRATIONS = Counter("qsp_registrations_total", "Successful registrations", ["module_kind"])
ISOLATION_VIOLATIONS = Counter(
    "qsp_isolation_violations_total", "Isolation probe failures and zone mismatches", ["module", "reason"]
)
CONFORMANCE = Gauge("qsp_module_conformance", "1 if the module passed its contract endpoint checks", ["module"])
PROBES_GREEN = Gauge("qsp_isolation_probes_green", "1 if the latest isolation probe report is green", ["module"])
PROXY_SCRAPES = Counter("qsp_metrics_proxy_requests_total", "Metrics proxied for ingest-zone modules", ["result"])

registry = Registry(ttl=TTL, heartbeat=HEARTBEAT)
bus = EventBus()
scheduler = Scheduler(registry, bus, DATAHUB_URL, ADMIN_TOKEN, AUTO_RUN)
core_health = topology.CoreHealth()
shadow_report: dict[str, Any] | None = None


def _spawn(coro_factory) -> None:
    loop = bus._loop
    if loop is not None:
        loop.call_soon_threadsafe(lambda: loop.create_task(coro_factory()))


def _on_registry_event(event: str, lease: Lease) -> None:
    bus.publish(event, lease.public(registry.ttl, registry.clock()))
    if event == "module_expired":
        EXPIRATIONS.inc()
    if event in ("module_removed", "module_expired"):
        for g in (CONFORMANCE, PROBES_GREEN):
            with contextlib.suppress(KeyError):
                g.remove(lease.module_id)
    if event in ("module_added", "module_changed"):
        if event == "module_added":
            REGISTRATIONS.labels(lease.manifest.kind).inc()
            _spawn(lambda: scheduler.on_module_added(lease))
        _spawn(lambda: _conformance(lease))
        expected = HOME_ZONE[lease.manifest.kind]
        if lease.observed_zone and lease.observed_zone != expected:
            _violation(lease, "zone_mismatch", f"registered from {lease.observed_zone}, expected {expected}")
    if event in ("module_added", "module_removed", "module_expired"):
        _spawn(_publish_context_changed)


def _violation(lease: Lease, reason: str, detail: Any) -> None:
    ISOLATION_VIOLATIONS.labels(lease.module_id, reason).inc()
    log.error("isolation violation %s: %s %s", lease.module_id, reason, detail)
    bus.publish("isolation_violation", {"module_id": lease.module_id, "reason": reason, "detail": detail})


async def _conformance(lease: Lease) -> None:
    result = await topology.check_conformance(lease)
    if registry.get(lease.module_id) is not lease:
        return  # replaced or gone meanwhile
    lease.conformance = result
    CONFORMANCE.labels(lease.module_id).set(1 if result["status"] == "passed" else 0)
    bus.publish("module_conformance", {"module_id": lease.module_id, **result})
    if result["status"] != "passed":
        log.error("module %s failed conformance: %s", lease.module_id, result["checks"])


registry.subscribe(_on_registry_event)


async def _reaper() -> None:
    while True:
        await asyncio.sleep(REAP_INTERVAL)
        registry.reap()
        counts: dict[str, int] = {}
        for lease in registry.leases():
            counts[lease.manifest.kind] = counts.get(lease.manifest.kind, 0) + 1
        for kind in ("source", "strategy", "allocator", "risk_gatekeeper", "rnd", "observability", "universe"):
            MODULES.labels(kind).set(counts.get(kind, 0))


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    bus.bind(asyncio.get_running_loop())
    tasks = [asyncio.create_task(_reaper()), asyncio.create_task(core_health.loop())]
    yield
    for t in tasks:
        t.cancel()


app = FastAPI(title="qsp control-plane", version="0.1.0", lifespan=lifespan)


def _bearer(authorization: str | None) -> str | None:
    if authorization and authorization.startswith("Bearer "):
        return authorization[7:]
    return None


def require_admin(authorization: str | None = Header(None)) -> None:
    token = _bearer(authorization)
    if not ADMIN_TOKEN or token is None or not secrets.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="admin token required")


# ---- registration -----------------------------------------------------------------------------


class RegisterBody(BaseModel):
    manifest: dict[str, Any]
    instance_id: str


class LeaseBody(BaseModel):
    lease_id: str


class HeartbeatBody(BaseModel):
    lease_id: str
    probes: dict[str, Any] | None = None  # isolation probe report (telemetry, see topology.probes_for)


def _read_ceiling(manifest: ModuleManifest) -> datetime | None:
    """Hold-out barrier: an R&D module only ever reads data known up to train_cutoff_as_of (fail closed)."""
    if manifest.kind != "rnd":
        return None
    if not RND_CUTOFF:
        raise HTTPException(status_code=422, detail="rnd modules need [rnd] train_cutoff_as_of in qsp.toml")
    return datetime.fromisoformat(RND_CUTOFF.replace("Z", "+00:00"))


@app.post("/v1/register", status_code=201)
def register(body: RegisterBody, request: Request) -> dict:
    try:
        manifest = ModuleManifest.model_validate(body.manifest)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"manifest rejected: {exc.errors()}") from exc
    source_ip = request.client.host if request.client else None
    probes = topology.probes_for(manifest)
    try:
        lease = registry.register(
            manifest,
            body.instance_id,
            source_ip=source_ip,
            observed_zone=topology.zone_of(source_ip),
            probes=probes,
            read_ceiling=_read_ceiling(manifest),
        )
    except LeaseConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "lease_id": lease.lease_id,
        "lease_token": lease.lease_token,
        "ttl_seconds": registry.ttl,
        "heartbeat_seconds": registry.heartbeat,
        "probes": probes,
        "observed_zone": lease.observed_zone,
        "read_ceiling": lease.read_ceiling.isoformat() if lease.read_ceiling else None,
    }


@app.post("/v1/heartbeat")
def heartbeat(body: HeartbeatBody, request: Request, authorization: str | None = Header(None)) -> dict:
    lease = registry.heartbeat_lease(body.lease_id, _bearer(authorization))
    if lease is None:
        raise HTTPException(status_code=404, detail="unknown lease – register again")
    ip = request.client.host if request.client else None
    zone = topology.zone_of(ip)
    if zone and zone != lease.observed_zone:  # a lease must not wander between zones
        lease.source_ip, lease.observed_zone = ip, zone
        expected = HOME_ZONE[lease.manifest.kind]
        if zone != expected:
            _violation(lease, "zone_mismatch", f"heartbeat from {zone}, expected {expected}")
    if body.probes is not None:
        previous = (lease.probe_report or {}).get("status")
        lease.probe_report = body.probes
        green = body.probes.get("status") == "green"
        PROBES_GREEN.labels(lease.module_id).set(1 if green else 0)
        if not green and previous != "red":
            failed = [r.get("name") for r in body.probes.get("results", []) if not r.get("ok")]
            _violation(lease, "probe_failed", failed)
        bus.publish("module_probed", {"module_id": lease.module_id, "status": body.probes.get("status")})
    return {"ttl_seconds": registry.ttl}


@app.delete("/v1/unregister", status_code=204)
def unregister(body: LeaseBody, authorization: str | None = Header(None)) -> Response:
    if registry.unregister(body.lease_id, _bearer(authorization)) is None:
        raise HTTPException(status_code=404, detail="unknown lease")
    return Response(status_code=204)


class VerifyBody(BaseModel):
    module_id: str
    lease_token: str


# ---- lease-only listener (qsp_ingest) ------------------------------------------------------------
# The control-plane is dual-homed (compute + ingest, ADR 0004 / E19). On qsp_ingest it answers ONLY the
# lease lifecycle: sources and the simulator can register, heartbeat and unregister, nothing else. The
# full API (topology, registry, pipeline, auth) is bound to the compute address only. Same pattern as the
# data-hub's two listeners; both apps share one process, one registry and one event loop.

LEASE_PATHS = ("/v1/register", "/v1/heartbeat", "/v1/unregister")

lease_app = FastAPI(
    title="qsp control-plane · lease listener", version="0.1.0", docs_url=None, redoc_url=None, openapi_url=None
)
lease_app.post("/v1/register", status_code=201)(register)
lease_app.post("/v1/heartbeat")(heartbeat)
lease_app.delete("/v1/unregister", status_code=204)(unregister)


@lease_app.get("/health")
def lease_health() -> dict:
    return {"status": "ok", "scope": "lease"}


@app.post("/v1/leases/verify", status_code=204)
def verify(body: VerifyBody) -> Response:
    """Used by the data-hub to check that a result writer really is the module it claims to be."""
    if not registry.verify(body.module_id, body.lease_token):
        raise HTTPException(status_code=403, detail="lease token does not match module_id")
    return Response(status_code=204)


class ResolveBody(BaseModel):
    lease_token: str


@app.post("/v1/leases/resolve")
def resolve(body: ResolveBody) -> dict:
    """Used by the data-hub to attribute a read to a module and apply its read ceiling."""
    lease = registry.by_token(body.lease_token)
    if lease is None:
        raise HTTPException(status_code=403, detail="unknown lease token")
    return {
        "module_id": lease.module_id,
        "kind": lease.manifest.kind,
        "read_ceiling": lease.read_ceiling.isoformat() if lease.read_ceiling else None,
    }


# ---- discovery ----------------------------------------------------------------------------------


@app.get("/v1/modules")
def modules() -> list[dict]:
    return registry.public()


@app.get("/v1/modules/{module_id}")
def module(module_id: str) -> dict:
    lease = registry.get(module_id)
    if lease is None:
        raise HTTPException(status_code=404, detail="module not registered")
    return lease.public(registry.ttl, registry.clock())


@app.get("/v1/prometheus/targets")
def prometheus_targets() -> list[dict]:
    """Prometheus ``http_sd_configs`` format.

    Prometheus lives in qsp_compute only. Modules of the ingest zone are therefore scraped through the
    control-plane (which sits in both internal networks): target ``control-plane:8000`` with
    ``__metrics_path__ = /v1/metrics/proxy/<module_id>``."""
    core = [
        {"targets": ["control-plane:8000"], "labels": {"module_id": "control-plane", "kind": "core", "zone": "core"}},
        {"targets": ["data-hub:8000"], "labels": {"module_id": "data-hub", "kind": "core", "zone": "core"}},
    ]
    mods = []
    for lease in registry.leases():
        m = lease.manifest
        zone = HOME_ZONE[m.kind]
        labels = {"module_id": m.module_id, "kind": m.kind, "version": m.version, "zone": zone}
        if zone == "qsp_compute":
            labels["__metrics_path__"] = m.endpoints.metrics
            mods.append({"targets": [lease.address], "labels": labels})
        else:
            labels["__metrics_path__"] = f"/v1/metrics/proxy/{m.module_id}"
            mods.append({"targets": ["control-plane:8000"], "labels": labels})
    return core + mods


@app.get("/v1/metrics/proxy/{module_id}")
async def metrics_proxy(module_id: str) -> Response:
    """Pass through the declared metrics path of a registered module – GET only, size and time limited,
    no free choice of target (the address comes from the registry)."""
    lease = registry.get(module_id)
    if lease is None:
        PROXY_SCRAPES.labels("unknown_module").inc()
        raise HTTPException(status_code=404, detail="module not registered")
    url = f"http://{lease.address}{lease.manifest.endpoints.metrics}"
    try:
        async with httpx.AsyncClient(timeout=3.0) as client, client.stream("GET", url) as resp:
            chunks, size = [], 0
            async for chunk in resp.aiter_bytes():
                size += len(chunk)
                if size > METRICS_PROXY_MAX_BYTES:
                    PROXY_SCRAPES.labels("too_large").inc()
                    raise HTTPException(status_code=502, detail="metrics exposition too large")
                chunks.append(chunk)
            status = resp.status_code
    except httpx.HTTPError as exc:
        PROXY_SCRAPES.labels("unreachable").inc()
        raise HTTPException(status_code=502, detail=f"{module_id} unreachable: {exc.__class__.__name__}") from exc
    PROXY_SCRAPES.labels("ok" if status == 200 else "error").inc()
    return Response(b"".join(chunks), status_code=status, media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/sources/readiness")
async def sources_readiness() -> dict[str, Any]:
    """Query registered sources' /health for strictly masked key_status & egress allowlists (M11.65).

    Returns zero plaintext secret or contact bytes; control-plane sits on qsp_ingest so data-hub stays isolated.
    """
    out: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=2.0) as client:
        for lease in registry.leases():
            m = lease.manifest
            if m.kind != "source":
                continue
            entry: dict[str, Any] = {
                "module_id": m.module_id,
                "registered": True,
                "version": m.version,
                "capabilities_provided": list(m.capabilities_provided),
                "data_modes": list(m.data_modes),
                "egress_allow": list(m.egress.allow) if m.egress else [],
                "key_status": {},
                "universe_preset": None,
            }
            try:
                r = await client.get(f"http://{lease.address}{m.endpoints.health}")
                if r.status_code == 200:
                    payload = r.json()
                    if isinstance(payload.get("key_status"), dict):
                        entry["key_status"] = payload["key_status"]
                    if payload.get("universe_preset"):
                        entry["universe_preset"] = str(payload["universe_preset"])
            except Exception:
                pass
            out[m.module_id] = entry
    return {
        "sources": out,
        "egress_stage": "network_stage_2"
        if any(
            str(c.get("class")) == "overlay" and "qsp-egress-proxy" in str(c.get("name"))
            for c in (shadow_report or {}).get("containers", [])
        )
        else "sdk_stage_1",
    }


class FredKeyBody(BaseModel):
    fred_api_key: str | None = None
    wipe: bool = False


@app.post("/v1/sources/fred/key", dependencies=[Depends(require_admin)])
async def set_fred_key(body: FredKeyBody) -> dict[str, Any]:
    """Forward a write-only volatile RAM FRED_API_KEY override (or wipe) to the live fred source module."""
    lease = next((x for x in registry.leases() if x.manifest.module_id == "fred"), None)
    if lease is None:
        raise HTTPException(503, "fred source module is not registered")
    if not body.wipe:
        cleaned = (body.fred_api_key or "").strip()
        if len(cleaned) < 8:
            raise HTTPException(400, "FRED_API_KEY must be at least 8 characters (or set wipe=true)")
        payload: dict[str, Any] = {"fred_api_key": cleaned, "wipe": False}
    else:
        payload = {"fred_api_key": None, "wipe": True}
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            r = await client.post(f"http://{lease.address}/v1/settings", json=payload)
        except Exception as exc:
            raise HTTPException(502, f"fred module unreachable: {type(exc).__name__}") from exc
    if r.status_code >= 400:
        raise HTTPException(502, f"fred rejected settings update ({r.status_code})")
    return r.json()


@app.get("/v1/topology")
def get_topology() -> dict:
    """The live architecture map: zones, core, modules (declared + observed), flows, shadow containers."""
    return topology.build(registry.leases(), registry.ttl, registry.clock(), core_health, shadow_report)


class ShadowBody(BaseModel):
    checked_at: str
    networks: list[str]
    containers: list[dict[str, Any]]


@app.post("/v1/topology/shadow", status_code=204, dependencies=[Depends(require_admin)])
def post_shadow(body: ShadowBody) -> Response:
    """Host-side reconciliation by ``qsp doctor`` (docker network inspect): containers on QSP networks that
    neither registered nor appear in a manifest."""
    global shadow_report
    shadow_report = {**body.model_dump(), "source": "qsp doctor (host side)"}
    shadow_only = [c for c in body.containers if c.get("class", "shadow") == "shadow"]
    if shadow_only:
        event = {"module_id": None, "reason": "shadow_containers", "detail": shadow_only}
        bus.publish("isolation_violation", event)
    return Response(status_code=204)


async def build_context() -> dict[str, Any]:
    """Single source of truth for active mode, snapshot, routing, sources, flow methods, and max event time."""
    mode = "simulated"
    routing: dict[str, str] = {}
    snap_hash: str | None = None
    rng_seed: int | None = None
    frozen = False
    max_event_time: str | None = None
    max_knowledge_time: str | None = None
    snap_caps: dict[str, Any] = {}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            st_resp = await client.get(f"{DATAHUB_URL}/v1/state", headers=scheduler.admin)
            st = st_resp.json() if st_resp.status_code == 200 else {}
            mode = str(st.get("mode") or "simulated")
            routing = dict(st.get("routing") or {})
            rng_seed = st.get("rng_seed")
            snap_hash = st.get("replay_snapshot") if mode == "replay" else (st.get("active_snapshots") or {}).get(mode)
            if snap_hash:
                s_resp = await client.get(f"{DATAHUB_URL}/v1/snapshots/{snap_hash}", headers=scheduler.admin)
                if s_resp.status_code == 200:
                    sm = s_resp.json()
                    frozen = bool(sm.get("frozen"))
                    max_event_time = sm.get("max_event_time")
                    if rng_seed is None:
                        rng_seed = sm.get("rng_seed")
                    snap_caps = dict(sm.get("capabilities") or {})
                    kt_candidates = [sm.get("created_at")] + [
                        meta.get("max_knowledge_time") for meta in snap_caps.values() if isinstance(meta, dict)
                    ]
                    best_dt: datetime | None = None
                    for raw_ts in [max_event_time, *kt_candidates]:
                        if not raw_ts or not isinstance(raw_ts, str):
                            continue
                        with contextlib.suppress(ValueError):
                            dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
                            if dt.tzinfo is None:
                                dt = dt.replace(tzinfo=UTC)
                            dt = dt.astimezone(UTC)
                            if best_dt is None or dt > best_dt:
                                best_dt = dt
                    if best_dt is not None:
                        if best_dt.microsecond > 0:
                            best_dt = best_dt.replace(microsecond=0) + timedelta(seconds=1)
                        max_knowledge_time = best_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass

    graph = resolve_capabilities(registry.leases(), mode, routing)
    sources_map: dict[str, Any] = {}
    for cap, meta in sorted(snap_caps.items()):
        if isinstance(meta, dict):
            sources_map[cap] = (
                meta.get("sources_by_partition") if meta.get("sources_by_partition") else meta.get("source")
            )
    for cap, who in sorted((graph.get("provided") or {}).items()):
        if cap not in sources_map:
            sources_map[cap] = who[0] if len(who) == 1 else who

    flow_meta = snap_caps.get("market.flow.aggregates") or {}
    flow_by_part = flow_meta.get("sources_by_partition") or {}
    flow_methods: dict[str, str] = {}
    if flow_by_part:
        for part, src in sorted(flow_by_part.items()):
            if src == "simulator":
                flow_methods[part] = "simulated"
            elif src == "binance":
                flow_methods[part] = "measured"
            elif src == "yahoo":
                flow_methods[part] = "estimated"
            else:
                flow_methods[part] = str(src)
    elif mode == "simulated":
        flow_methods = {"crypto": "simulated", "equity": "simulated", "etf": "simulated"}
    else:
        flow_parts = (graph.get("partitions_provided") or {}).get("market.flow.aggregates") or {}
        for part, who in sorted(flow_parts.items()):
            src = who[0] if who else "unknown"
            flow_methods[part] = (
                "simulated"
                if src == "simulator"
                else "measured"
                if src == "binance"
                else "estimated"
                if src == "yahoo"
                else src
            )

    causal_head = max_knowledge_time or max_event_time
    return {
        "mode": mode,
        "snapshot_hash": snap_hash,
        "rng_seed": rng_seed,
        "frozen": frozen,
        "max_event_time": max_event_time,
        "max_knowledge_time": causal_head,
        "as_of": causal_head,
        "routing": routing,
        "sources": sources_map,
        "flow_methods": flow_methods,
        "registered_modules": sorted(lease.module_id for lease in registry.leases()),
    }


async def _publish_context_changed() -> None:
    try:
        ctx = await build_context()
        bus.publish("context_changed", ctx)
    except Exception:
        log.debug("failed to publish context_changed", exc_info=True)


@app.get("/v1/context")
async def get_context() -> dict[str, Any]:
    """Authoritative platform context consumed by the Workbench header/footer and SDK."""
    return await build_context()


@app.post("/v1/internal/context-notify", dependencies=[Depends(require_admin)])
async def notify_context_changed() -> dict[str, Any]:
    """Publish a fresh ``context_changed`` SSE event after mode/snapshot updates in data-hub."""
    ctx = await build_context()
    bus.publish("context_changed", ctx)
    return ctx


@app.get("/v1/capabilities")
async def capabilities(data_mode: str | None = None) -> dict:
    routing: dict[str, str] = {}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{DATAHUB_URL}/v1/state", headers=scheduler.admin)
            state = resp.json()
        routing = state.get("routing") or {}
        data_mode = data_mode or state["mode"]
    except Exception:
        data_mode = data_mode or "simulated"
    return resolve_capabilities(registry.leases(), data_mode, routing)


@app.get("/v1/gateway/authorize")
def gateway_authorize(x_original_uri: str = Header("")) -> Response:
    """nginx ``auth_request``: is the module behind /api/modules/<id>/ currently registered?"""
    parts = x_original_uri.split("?")[0].split("/")
    module_id = parts[3] if len(parts) > 3 and parts[1] == "api" and parts[2] == "modules" else ""
    if module_id and registry.get(module_id) is not None:
        return Response(status_code=204)
    return Response(status_code=403)


@app.get("/v1/dsp/indices")
async def dsp_indices_proxy(
    request: Request,
    as_of: str | None = None,
    authorization: str | None = Header(None),
) -> Response:
    """Forward bitemporal DSP index requests to data-hub preserving caller attribution (M8.6).

    Never injects ADMIN_TOKEN so R&D leases cannot bypass hold-out ceiling checks.
    """
    if not as_of:
        raise HTTPException(status_code=400, detail="as_of is mandatory: reads are bounded by what was known then")
    if _bearer(authorization) is None:
        raise HTTPException(status_code=401, detail="token required: every read is attributed (admin, viewer, lease)")
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.get(
                f"{DATAHUB_URL}/v1/dsp/indices",
                params=dict(request.query_params),
                headers={"Authorization": authorization or ""},
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail=f"data-hub unreachable: {exc.__class__.__name__}") from exc
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        media_type=resp.headers.get("content-type", "application/json"),
    )


@app.get("/v1/events")
async def events(request: Request, replay: int = 0) -> StreamingResponse:
    queue = bus.subscribe()

    async def stream():
        try:
            yield "retry: 2000\n\n"
            snapshot = {"id": 0, "event": "registry_snapshot", "data": {"modules": registry.public()}}
            yield sse(snapshot)
            for item in list(bus.history)[-replay:] if replay else []:
                yield sse(item)
            while not await request.is_disconnected():
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield sse(item)
                except TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


# ---- admin: pipeline, modes, snapshots ------------------------------------------------------------


class PipelineBody(BaseModel):
    modules: list[str] | None = None
    refresh: bool = True
    as_of: str | None = None


@app.post("/v1/pipeline/run", status_code=202, dependencies=[Depends(require_admin)])
async def pipeline_run(body: PipelineBody) -> dict:
    pipe = scheduler.start(modules=body.modules, refresh=body.refresh, as_of=body.as_of)
    return {"pipeline_id": pipe.pipeline_id}


@app.get("/v1/pipeline/{pipeline_id}")
def pipeline_status(pipeline_id: str) -> dict:
    pipe = scheduler.pipelines.get(pipeline_id)
    if pipe is None:
        raise HTTPException(status_code=404, detail="unknown pipeline")
    return pipe.__dict__


@app.get("/v1/pipelines")
def pipelines() -> list[dict]:
    return [p.__dict__ for p in list(scheduler.pipelines.values())[-20:]]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "modules": len(registry.leases())}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def run() -> None:
    logging.basicConfig(
        level=os.environ.get("QSP_LOG_LEVEL", "INFO"),
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )
    if not ADMIN_TOKEN:
        raise SystemExit("QSP_ADMIN_TOKEN must be set")
    asyncio.run(serve())


class _Server(uvicorn.Server):
    """Signal handling is done once for all listeners (see ``serve``)."""

    def install_signal_handlers(self) -> None:  # uvicorn < 0.29
        pass

    @contextlib.contextmanager
    def capture_signals(self):  # uvicorn >= 0.29
        yield


async def serve() -> None:
    """Full API on the compute address; lease-only API on the ingest address (both port 8000, so every
    module keeps ``http://control-plane:8000`` and Docker DNS picks the listener of the shared network).

    Without ``QSP_COMPUTE_BIND``/``QSP_INGEST_BIND`` (local development) the full API listens on 0.0.0.0
    and no lease listener is started."""
    compute_bind = os.environ.get("QSP_COMPUTE_BIND", "0.0.0.0")
    ingest_bind = os.environ.get("QSP_INGEST_BIND", "")
    servers = [_Server(uvicorn.Config(app, host=compute_bind, port=8000, log_level="warning"))]
    if ingest_bind:
        servers.append(_Server(uvicorn.Config(lease_app, host=ingest_bind, port=8000, log_level="warning")))
    loop = asyncio.get_running_loop()
    import signal

    def stop_all() -> None:  # one signal stops every listener together
        for srv in servers:
            srv.should_exit = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_all)
    log.info("full API %s:8000, lease-only listener %s", compute_bind, f"{ingest_bind}:8000" if ingest_bind else "off")
    await asyncio.gather(*(srv.serve() for srv in servers))


if __name__ == "__main__":
    run()
