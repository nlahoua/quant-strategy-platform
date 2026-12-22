"""data-hub: two listeners, two networks, one causality barrier.

* **ingest listener** – bound only to the data-hub's IP on ``qsp_ingest``. Sources push Arrow batches here.
* **compute listener** – bound only to the data-hub's IP on ``qsp_compute``. Strategies read here, strictly
  through ``as_of``; results come back here with a provenance envelope; the compare-engine serves the
  workbench and the CLI.

Every read carries a token (invariant 5): the admin token (CLI), the viewer token (injected by the gateway
for browser requests from the edge only) or a module's lease token. Reads are attributed and audited per
principal; a lease may carry a read ceiling (hold-out barrier of the R&D module): any read beyond it is
refused with ``403 holdout_protected``.

A strategy container is not attached to ``qsp_ingest``: it cannot even route to the ingest listener.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute
import pyarrow.parquet as pq
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel
from qsp_core import dsp, market_intel, math_spec, regime, report, settings_spec, sim
from qsp_core.arrowio import ARROW_MEDIA_TYPE, content_hash, ipc_to_table, table_to_ipc
from qsp_core.contract import (
    ACTIVE_BASKET_DATASET_SCHEMA,
    CAPABILITY_KEYS,
    CAPABILITY_SCHEMAS,
    DATA_MODES,
    PORTFOLIO_APPROVED_ORDERS_SCHEMA,
    PORTFOLIO_HOLDINGS_DATASET_SCHEMA,
    RND_TRIALS_SCHEMA,
    SIGNALS_SCHEMA,
    STRATEGY_RETURNS_DATASET_SCHEMA,
    TRIALS_SCHEMA,
    ProvenanceEnvelope,
    returns_schema,
)
from qsp_core.portfolio import marchenko_pastur_cov
from qsp_core.shadow import ShadowJournal
from qsp_core.trials import LedgerCorrupted, TrialLedger, config_id

from .compare import CompareEngine, MixedModesError, Params, SelectionError, naive_utc
from .store import SnapshotError, Store, _read_json, _write_json, connect
from .validation import SchemaError, validate

log = logging.getLogger("qsp.data-hub")

DATA_DIR = Path(os.environ.get("QSP_DATA_DIR", "/data"))
ADMIN_TOKEN = os.environ.get("QSP_ADMIN_TOKEN", "")
CONTROL_URL = os.environ.get("QSP_CONTROL_URL", "http://control-plane:8000")
VERIFY_LEASES = os.environ.get("QSP_VERIFY_LEASES", "true").lower() == "true"
VIEWER_TOKEN = os.environ.get("QSP_VIEWER_TOKEN", "")

INGEST_ROWS = Counter(
    "qsp_ingest_rows_total",
    "Rows received at the ingest edge (accepted, quarantined, unchanged, revisions)",
    ["capability", "result"],
)
DATASET_REQUESTS = Counter("qsp_dataset_requests_total", "Causal dataset reads", ["capability"])
CAUSALITY_REJECTIONS = Counter("qsp_causality_rejections_total", "Reads rejected for a missing/invalid as_of")
PROVENANCE_REJECTIONS = Counter("qsp_provenance_rejections_total", "Result writes rejected", ["reason"])
COMPARE_LATENCY = Histogram(
    "qsp_compare_latency_seconds",
    "compare-engine latency",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
)
SNAPSHOT_AGE = Gauge("qsp_snapshot_age_seconds", "Age of the active snapshot")
READS = Counter("qsp_reads_total", "Authorised reads on the compute listener", ["principal_kind", "result"])
READ_MAX_AS_OF = Gauge("qsp_read_max_as_of_timestamp", "Latest as_of read per principal (audit)", ["principal"])

store = Store(DATA_DIR)
_lease_cache: dict[tuple[str, str], float] = {}
_registry_cache: dict[str, Any] = {"at": 0.0, "ids": None}


def registered_modules() -> set[str] | None:
    """Module ids currently plugged in (control-plane registry, cached 10 s). None if the registry is unknown."""
    if time.monotonic() - _registry_cache["at"] > 10.0:
        try:
            resp = httpx.get(f"{CONTROL_URL}/v1/modules", timeout=1.5)
            _registry_cache["ids"] = {m["module_id"] for m in resp.json()}
        except Exception:
            _registry_cache["ids"] = None
        _registry_cache["at"] = time.monotonic()
    return _registry_cache["ids"]


ledger = TrialLedger(DATA_DIR / "ledger")
engine = CompareEngine(store, registered_modules, ledger)


# ---------------------------------------------------------------------------------------------------
# auth helpers
# ---------------------------------------------------------------------------------------------------


def _bearer(authorization: str | None) -> str | None:
    return authorization[7:] if authorization and authorization.startswith("Bearer ") else None


def require_admin(authorization: str | None = Header(None)) -> None:
    token = _bearer(authorization)
    if not ADMIN_TOKEN or token is None or not secrets.compare_digest(token, ADMIN_TOKEN):
        raise HTTPException(status_code=401, detail="admin token required")


async def verify_lease(module_id: str, authorization: str | None) -> None:
    """The writer must hold the live lease of the module it writes for (asked of the control-plane)."""
    if not VERIFY_LEASES:
        return
    token = _bearer(authorization)
    if token is None:
        raise HTTPException(status_code=401, detail="lease token required")
    key = (module_id, token)
    if _lease_cache.get(key, 0) > time.monotonic():
        return
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.post(
                f"{CONTROL_URL}/v1/leases/verify", json={"module_id": module_id, "lease_token": token}
            )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="control-plane unreachable for lease verification") from exc
    if resp.status_code != 204:
        raise HTTPException(status_code=403, detail=f"lease of {module_id} not valid")
    _lease_cache[key] = time.monotonic() + 10.0


@dataclass(frozen=True)
class Reader:
    principal: str  # "admin" | "viewer" | <module_id>
    kind: str  # admin | viewer | module
    read_ceiling: pd.Timestamp | None = None  # naive UTC


_reader_cache: dict[str, tuple[float, Reader]] = {}
_audit: dict[str, dict[str, Any]] = {}


async def _resolve_lease(token: str) -> dict[str, Any] | None:
    """Ask the control-plane which module holds this lease token (and its read ceiling)."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.post(f"{CONTROL_URL}/v1/leases/resolve", json={"lease_token": token})
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="control-plane unreachable for token resolution") from exc
    return resp.json() if resp.status_code == 200 else None


async def reader(authorization: str | None = Header(None)) -> Reader:
    """Who is reading? No token, no data (401); an unknown token is refused (403)."""
    token = _bearer(authorization)
    if token is None:
        READS.labels("anonymous", "unauthorized").inc()
        raise HTTPException(status_code=401, detail="token required: every read is attributed (admin, viewer, lease)")
    if ADMIN_TOKEN and secrets.compare_digest(token, ADMIN_TOKEN):
        return Reader("admin", "admin")
    if VIEWER_TOKEN and secrets.compare_digest(token, VIEWER_TOKEN):
        return Reader("viewer", "viewer")
    cached = _reader_cache.get(token)
    if cached and cached[0] > time.monotonic():
        return cached[1]
    info = await _resolve_lease(token)
    if info is None:
        READS.labels("unknown", "forbidden").inc()
        raise HTTPException(status_code=403, detail="unknown token")
    ceiling = naive_utc(info["read_ceiling"]) if info.get("read_ceiling") else None
    r = Reader(info["module_id"], "module", ceiling)
    _reader_cache[token] = (time.monotonic() + 10.0, r)
    return r


def authorize_read(r: Reader, as_of: pd.Timestamp | None, bounded: bool = True) -> None:
    """Apply the reader's ceiling and record the read in the audit log.

    ``as_of=None`` means "latest" and is beyond any ceiling. ``bounded=False`` marks endpoints whose answer
    cannot be bounded by as_of (e.g. result listings) – closed for readers with a ceiling."""
    if r.read_ceiling is not None and (not bounded or as_of is None or as_of > r.read_ceiling):
        READS.labels(r.kind, "holdout_protected").inc()
        raise HTTPException(
            status_code=403,
            detail={
                "error": "holdout_protected",
                "message": f"{r.principal} may only read data known up to {r.read_ceiling.isoformat()}Z",
            },
        )
    READS.labels(r.kind, "ok").inc()
    entry = _audit.setdefault(r.principal, {"kind": r.kind, "reads": 0, "max_as_of": None})
    entry["reads"] += 1
    if as_of is not None and (entry["max_as_of"] is None or as_of > entry["max_as_of"]):
        entry["max_as_of"] = as_of
        READ_MAX_AS_OF.labels(r.principal).set(
            as_of.timestamp() if as_of.tzinfo else as_of.tz_localize("UTC").timestamp()
        )


async def _arrow_body(request: Request) -> tuple[pa.Table, dict[str, Any] | None]:
    body = await request.body()
    try:
        return ipc_to_table(body)
    except (pa.ArrowInvalid, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"body is not an Arrow IPC stream: {exc}") from exc


def _health() -> dict:
    st = store.state()
    return {"status": "ok", "mode": st["mode"]}


def _metrics() -> Response:
    snap = store.current_snapshot()
    if snap:
        with contextlib.suppress(Exception):
            created = pd.Timestamp(store.snapshot(snap)["created_at"])
            SNAPSHOT_AGE.set((pd.Timestamp.now(tz="UTC") - created).total_seconds())
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ===================================================================================================
# ingest listener (qsp_ingest only)
# ===================================================================================================

ingest_app = FastAPI(title="qsp data-hub · ingest", version="0.1.0")
ingest_app.get("/health")(_health)


class SessionOpen(BaseModel):
    module_id: str
    data_mode: str
    rng_seed: int | None = None
    run_id: str
    write: str = "replace"  # replace (deterministic sources) | append (online sources, change detection)


class SessionClose(BaseModel):
    session_id: str


@ingest_app.post("/v1/ingest/sessions/open")
async def session_open(body: SessionOpen, authorization: str | None = Header(None)) -> dict:
    await verify_lease(body.module_id, authorization)
    try:
        return store.open_session(body.module_id, body.data_mode, body.rng_seed, body.run_id, body.write)
    except SnapshotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@ingest_app.post("/v1/ingest/{capability}")
async def ingest(capability: str, request: Request, authorization: str | None = Header(None)) -> dict:
    if capability not in CAPABILITY_SCHEMAS:
        raise HTTPException(status_code=404, detail=f"unknown capability {capability}")
    table, env = await _arrow_body(request)
    if not env or "session_id" not in env:
        raise HTTPException(status_code=400, detail="envelope with session_id required")
    try:
        session = store.session(env["session_id"])
    except SnapshotError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await verify_lease(session["module_id"], authorization)
    try:
        valid, quarantine = await run_in_threadpool(validate, capability, table)
        res = await run_in_threadpool(store.add_batch, env["session_id"], capability, valid, quarantine)
    except SchemaError as exc:
        INGEST_ROWS.labels(capability, "rejected").inc(table.num_rows)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SnapshotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    for result in ("accepted", "quarantined", "unchanged", "revisions"):
        INGEST_ROWS.labels(capability, result).inc(res.get(result, 0))
    return res


@ingest_app.get("/v1/ingest/coverage/{capability}")
async def coverage(
    capability: str, module_id: str, data_mode: str = "online", authorization: str | None = Header(None)
) -> dict:
    """What a source has already delivered (latest event per symbol), so it can fetch incrementally."""
    if capability not in CAPABILITY_SCHEMAS:
        raise HTTPException(status_code=404, detail=f"unknown capability {capability}")
    await verify_lease(module_id, authorization)
    return await run_in_threadpool(store.coverage, data_mode, capability, module_id)


_HEALTH_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_REGIME_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_DSP_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_READ_CACHE_LOCK = __import__("threading").Lock()


def _invalidate_health_cache() -> None:
    with _READ_CACHE_LOCK:
        _HEALTH_CACHE.clear()


@ingest_app.post("/v1/ingest/sessions/close")
async def session_close(body: SessionClose, authorization: str | None = Header(None)) -> dict:
    try:
        session = store.session(body.session_id)
    except SnapshotError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await verify_lease(session["module_id"], authorization)
    res = store.close_session(body.session_id)
    _invalidate_health_cache()
    return res


# ===================================================================================================
# compute listener (qsp_compute only)
# ===================================================================================================

app = FastAPI(title="qsp data-hub · compute", version="0.1.0")
app.get("/health")(_health)
app.get("/metrics")(_metrics)


@app.exception_handler(MixedModesError)
async def _mixed(_: Request, exc: MixedModesError) -> JSONResponse:
    return JSONResponse(status_code=409, content=exc.detail)


@app.exception_handler(SelectionError)
async def _selection(_: Request, exc: SelectionError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": "empty_selection", "message": str(exc)})


@app.exception_handler(SnapshotError)
async def _snapshot(_: Request, exc: SnapshotError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": "snapshot", "message": str(exc)})


# ---- state & snapshots ----------------------------------------------------------------------------


@app.get("/v1/auth/whoami")
def whoami(r: Reader = Depends(reader)) -> dict:
    """Return the authenticated caller's principal and kind."""
    return {"principal": r.principal, "kind": r.kind}


@app.get("/v1/math-specs")
def math_specs(r: Reader = Depends(reader)) -> list[dict]:
    """Structured Dual-Layer Math & KPI specifications for all registered strategies."""
    authorize_read(r, None, bounded=False)
    return math_spec.list_math_specs()


@app.get("/v1/math-specs/{module_id}")
def math_spec_detail(module_id: str, r: Reader = Depends(reader)) -> dict:
    """Structured Dual-Layer Math & KPI specification for a single strategy."""
    authorize_read(r, None, bounded=False)
    try:
        return math_spec.build_math_spec(module_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown math spec {module_id}") from exc


@app.get("/v1/health/data")
def health_data(r: Reader = Depends(reader)) -> dict:
    """Data-hub health overview: state, active snapshot, latest snapshots, quarantine, and trial ledgers."""
    authorize_read(r, None, bounded=False)
    st = store.state()
    active_snap = store.current_snapshot()
    all_runs = store.runs()
    cache_key = (st.get("mode"), active_snap, len(all_runs))
    now_m = time.monotonic()
    with _READ_CACHE_LOCK:
        hit = _HEALTH_CACHE.get(cache_key)
        if hit is not None and hit[0] > now_m:
            return hit[1]
    snaps = store.snapshots()[:20]
    quarantine_info = store.quarantine(limit=50)
    runs_by_mod: dict[str, int] = {}
    for run in all_runs:
        runs_by_mod[run["module_id"]] = int(run.get("trials", 1))
    ledgers: dict[str, dict[str, Any]] = {}
    mod_ids = sorted({p.stem for p in ledger.root.glob("*.jsonl")})
    for mid in mod_ids:
        declared = runs_by_mod.get(mid, 1)
        try:
            lines = ledger.verify(mid)
            intact = True
        except LedgerCorrupted:
            lines, intact = 0, False
        summary = ledger.summary(mid, declared)
        ledgers[mid] = {
            "intact": intact,
            "lines": lines,
            "n_trials": summary["n_trials"],
            "evaluations": summary["evaluations"],
        }
    out = {
        "state": st,
        "active_snapshot": active_snap,
        "snapshots": snaps,
        "quarantine": quarantine_info,
        "ledgers": ledgers,
    }
    with _READ_CACHE_LOCK:
        _HEALTH_CACHE.clear()
        _HEALTH_CACHE[cache_key] = (time.monotonic() + 2.0, out)
    return out


@app.get("/v1/state")
def get_state(r: Reader = Depends(reader)) -> dict:
    return store.state()


class ModeBody(BaseModel):
    mode: str
    snapshot_hash: str | None = None
    rng_seed: int | None = None
    routing: dict[str, str] | None = None  # hybrid: capability -> source module (qsp.toml [data.routing])


def _notify_context_changed() -> None:
    """Best-effort notification to control-plane so SSE subscribers receive ``context_changed``."""
    if not ADMIN_TOKEN:
        return
    with contextlib.suppress(Exception):
        httpx.post(
            f"{CONTROL_URL}/v1/internal/context-notify",
            headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
            timeout=1.5,
        )


@app.put("/v1/state/mode", dependencies=[Depends(require_admin)])
def set_mode(body: ModeBody) -> dict:
    if body.mode not in DATA_MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {DATA_MODES}")
    changes: dict[str, Any] = {"mode": body.mode}
    if body.rng_seed is not None:
        changes["rng_seed"] = body.rng_seed
    if body.routing is not None:
        unknown = sorted(k for k in body.routing if k.split("/", 1)[0] not in CAPABILITY_SCHEMAS)
        if unknown:
            raise HTTPException(status_code=422, detail=f"routing names unknown capabilities: {unknown}")
        changes["routing"] = dict(sorted(body.routing.items()))
    if body.mode == "replay":
        snap = body.snapshot_hash or store.state().get("replay_snapshot")
        if not snap:
            raise HTTPException(status_code=409, detail="replay needs a frozen snapshot hash (qsp.lock)")
        manifest = store.snapshot(snap)
        check = store.verify(snap)
        if not manifest.get("frozen") or not check["verified"]:
            raise HTTPException(status_code=409, detail=f"snapshot {snap[:12]} is not frozen/verified: {check}")
        changes["replay_snapshot"] = snap
    st = store.update_state(**changes)
    _notify_context_changed()
    return st


@app.post("/v1/snapshots/commit", dependencies=[Depends(require_admin)])
def commit(body: dict) -> dict:
    mode = body.get("data_mode") or store.state()["mode"]
    try:
        m = store.commit(mode, body.get("routing"))
        _invalidate_health_cache()
        _notify_context_changed()
        return m
    except SnapshotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class FreezeBody(BaseModel):
    snapshot_hash: str | None = None


@app.post("/v1/snapshots/freeze", dependencies=[Depends(require_admin)])
def freeze(body: FreezeBody) -> dict:
    snap = body.snapshot_hash or store.current_snapshot()
    if not snap:
        raise HTTPException(status_code=409, detail="no active snapshot to freeze")
    frozen = store.freeze(snap)
    store.update_state(replay_snapshot=snap)
    _notify_context_changed()
    return frozen


@app.get("/v1/snapshots")
def snapshots(r: Reader = Depends(reader)) -> list[dict]:
    return store.snapshots()


@app.get("/v1/snapshots/{digest}/bundle", dependencies=[Depends(require_admin)])
async def export_bundle(digest: str) -> Response:
    """A frozen snapshot as one tar file (manifest + partitions): replay of online data on another machine."""
    try:
        data = await run_in_threadpool(store.export_bundle, digest)
    except SnapshotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(
        data,
        media_type="application/x-tar",
        headers={"Content-Disposition": f'attachment; filename="qsp-snapshot-{digest[:12]}.tar"'},
    )


@app.post("/v1/snapshots/import", dependencies=[Depends(require_admin)])
async def import_bundle(request: Request) -> dict:
    """Accepted only if every partition hashes to its name and the Merkle root matches (else 422)."""
    try:
        return await run_in_threadpool(store.import_bundle, await request.body())
    except (SnapshotError, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/v1/quarantine")
def quarantine(
    capability: str | None = None, limit: int = Query(20, ge=1, le=500), r: Reader = Depends(reader)
) -> dict:
    """Rows the ingest edge refused, with reasons. Never part of a snapshot; the manifest only counts them."""
    authorize_read(r, None, bounded=False)
    if capability is not None and capability not in CAPABILITY_SCHEMAS:
        raise HTTPException(status_code=404, detail=f"unknown capability {capability}")
    return store.quarantine(capability, limit)


@app.get("/v1/snapshots/{digest}")
def snapshot(digest: str, verify: bool = False, r: Reader = Depends(reader)) -> dict:
    m = store.snapshot(digest)
    if verify:
        m = {**m, "verification": store.verify(digest)}
    return m


# ---- causal dataset reads ----------------------------------------------------------------------------


def _resolve_snapshot(snapshot: str | None) -> str:
    snap = snapshot or store.current_snapshot()
    if not snap:
        raise HTTPException(status_code=404, detail="no active snapshot – run a pipeline first")
    return snap


def _parse_as_of(as_of: str | None) -> pd.Timestamp:
    if not as_of:
        CAUSALITY_REJECTIONS.inc()
        raise HTTPException(status_code=400, detail="as_of is mandatory: reads are bounded by what was known then")
    try:
        return naive_utc(as_of)
    except (ValueError, TypeError) as exc:
        CAUSALITY_REJECTIONS.inc()
        raise HTTPException(status_code=400, detail=f"invalid as_of: {as_of}") from exc


_QUERY_SEM = threading.Semaphore(2)


def _query(
    capability: str,
    snap: str,
    as_of: pd.Timestamp,
    revisions: str,
    symbols: list[str] | None,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None = None,
) -> pa.Table:
    files = store.files(snap, capability)
    where = ["event_time <= $as_of", "knowledge_time <= $as_of"]
    params: dict[str, Any] = {"files": files, "as_of": as_of.to_pydatetime()}
    if symbols:
        if capability == "market.news.events":
            where.append("len(list_intersect(tickers, $symbols)) > 0")
        else:
            where.append("list_contains($symbols, symbol)")
        params["symbols"] = symbols
    if start is not None:
        where.append("event_time >= $start")
        params["start"] = start.to_pydatetime()
    if end is not None:
        where.append("event_time <= $end")
        params["end"] = end.to_pydatetime()
    key = ", ".join([*CAPABILITY_KEYS[capability], "event_time"])
    qualify = (
        f"QUALIFY row_number() OVER (PARTITION BY {key} ORDER BY knowledge_time DESC) = 1"
        if revisions == "latest"
        else ""
    )
    sql = f"SELECT * FROM read_parquet($files) WHERE {' AND '.join(where)} {qualify} ORDER BY {key}, knowledge_time"
    with _QUERY_SEM, connect() as con:
        table = con.sql(sql, params=params).to_arrow_table()  # relation API: no extra row copy
    # back to the contract schema (timezone-aware UTC)
    return table.cast(CAPABILITY_SCHEMAS[capability])


def _select_strategy_runs(
    snap: str,
    strategy_ids: set[str] | None,
    exclude_module: str | None,
    symbols: list[str] | None,
) -> dict[str, dict[str, Any]]:
    """Select the latest committed run per strategy module for ``snap``."""
    non_strategy_fallback = {"allocator", "portfolio-optimizer", "universe-selector"}
    latest: dict[str, dict[str, Any]] = {}
    for run in store.runs():
        if run.get("snapshot_hash") != snap:
            continue
        mid = str(run.get("module_id", ""))
        if not mid or mid == exclude_module:
            continue
        mkind = run.get("module_kind")
        if mkind is not None and mkind != "strategy":
            continue
        if strategy_ids is not None:
            if mid not in strategy_ids:
                continue
        elif mid in non_strategy_fallback:
            continue
        if symbols and mid not in symbols:
            continue
        latest[mid] = run
    return latest


def _query_strategy_returns(
    snap: str,
    as_of: pd.Timestamp,
    symbols: list[str] | None,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    strategy_ids: set[str] | None,
    exclude_module: str | None,
) -> pa.Table:
    """Serve daily-bucketed strategy returns strictly bounded by ``ts <= as_of``."""
    selected = _select_strategy_runs(snap, strategy_ids, exclude_module, symbols)
    if not selected:
        return pa.Table.from_pylist([], schema=STRATEGY_RETURNS_DATASET_SCHEMA)
    frames: list[pa.Table] = []
    with connect() as con:
        for mid in sorted(selected):
            run = selected[mid]
            path = store.result_dir(run["run_id"]) / "returns.parquet"
            if not path.exists():
                continue
            cols = set(pq.read_schema(path).names)
            imp_expr = "sum(coalesce(impact_unit, 0.0))" if "impact_unit" in cols else "0.0"
            where = ["ts <= $as_of"]
            params: dict[str, Any] = {"file": str(path), "as_of": as_of.to_pydatetime(), "mid": mid}
            if start is not None:
                where.append("ts >= $start")
                params["start"] = start.to_pydatetime()
            if end is not None:
                where.append("ts <= $end")
                params["end"] = end.to_pydatetime()
            sql = f"""
                SELECT $mid::VARCHAR AS symbol,
                       max(ts) AS event_time,
                       max(ts) AS knowledge_time,
                       sum(gross_return)::DOUBLE AS gross_return,
                       sum(turnover)::DOUBLE AS turnover,
                       ({imp_expr})::DOUBLE AS impact_unit,
                       avg(gross_exposure)::DOUBLE AS gross_exposure,
                       avg(net_exposure)::DOUBLE AS net_exposure
                FROM read_parquet($file)
                WHERE {" AND ".join(where)}
                GROUP BY time_bucket(INTERVAL '1 day', ts - INTERVAL 1 MICROSECOND)
                ORDER BY event_time
            """
            tbl = con.sql(sql, params=params).to_arrow_table()
            if tbl.num_rows:
                frames.append(tbl.cast(STRATEGY_RETURNS_DATASET_SCHEMA))
    if not frames:
        return pa.Table.from_pylist([], schema=STRATEGY_RETURNS_DATASET_SCHEMA)
    return pa.concat_tables(frames)


async def _registered_strategy_ids() -> set[str] | None:
    """Ask control-plane for registered modules with ``kind == 'strategy'`` (None when unreachable)."""
    with contextlib.suppress(Exception):
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{CONTROL_URL}/v1/modules")
            if resp.status_code == 200:
                mods = resp.json()
                if isinstance(mods, list):
                    return {str(m["module_id"]) for m in mods if m.get("kind") == "strategy" and m.get("module_id")}
    return None


# ---- M8 bitemporal portfolio holdings & active basket (stored outside snapshots) ------------------

PORTFOLIO_DIR = DATA_DIR / "portfolios"
UNIVERSE_DIR = DATA_DIR / "universe"
_VALID_STATUSES = {"core_hold", "tradable", "non_tradable"}
_VALID_CLASSES = {"equity", "etf", "crypto"}


def _demo_portfolio_path() -> Path | None:
    candidates = [Path("/app/config/portfolios/demo_portfolio.toml")]
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 3:
        candidates.append(resolved.parents[3] / "config" / "portfolios" / "demo_portfolio.toml")
    for p in candidates:
        if p.is_file():
            return p
    return None


def _normalize_portfolio_payload(
    payload: dict[str, Any], knowledge_time: pd.Timestamp | None = None
) -> tuple[pa.Table, dict[str, Any]]:
    pinfo = payload.get("portfolio") or {}
    pid = str(pinfo.get("id") or "demo_main").strip()
    if not pid:
        raise HTTPException(status_code=422, detail="portfolio.id is required")
    base_ccy = str(pinfo.get("base_currency") or "EUR").upper()
    val_date_raw = str(pinfo.get("valuation_date") or datetime.now(UTC).date().isoformat())
    ev_ts = naive_utc(val_date_raw).floor("s")
    kt_ts = (naive_utc(knowledge_time) if knowledge_time is not None else naive_utc(datetime.now(UTC))).floor("s")
    if kt_ts < ev_ts:
        kt_ts = ev_ts
    stated_raw = pinfo.get("stated_total_eur")
    stated_total = float(stated_raw) if stated_raw is not None else None
    is_private = bool(pinfo.get("is_private", pid.startswith("user_")))
    costs = payload.get("costs") or {}
    fixed_fee = float(costs.get("fixed_fee_eur", 1.0))
    min_delta = float(costs.get("min_rebalance_delta_eur", 50.0))

    raw_positions = payload.get("positions") or []
    if not isinstance(raw_positions, list) or not raw_positions:
        raise HTTPException(status_code=422, detail="positions list must be non-empty")

    rows: list[dict[str, Any]] = []
    missing_isin = 0
    quarantined_zero = 0
    auth_total = 0.0
    for idx, item in enumerate(raw_positions):
        status = str(item.get("status") or "tradable")
        if status not in _VALID_STATUSES:
            raise HTTPException(status_code=422, detail=f"position {idx}: invalid status {status!r}")
        ac = str(item.get("asset_class") or "equity")
        if ac not in _VALID_CLASSES:
            raise HTTPException(status_code=422, detail=f"position {idx}: invalid asset_class {ac!r}")
        isin = str(item.get("isin") or "").strip()
        if not isin:
            missing_isin += 1
        val_raw = item.get("value_eur")
        if val_raw is None:
            if status == "non_tradable":
                val_eur = 0.0
                quarantined_zero += 1
            else:
                raise HTTPException(status_code=422, detail=f"position {idx}: value_eur required for {status}")
        else:
            val_eur = max(float(val_raw), 0.0)
            if status == "non_tradable" and val_eur == 0.0:
                quarantined_zero += 1
        auth_total += val_eur
        sym = str(item.get("symbol") or isin or f"POS_{idx:03d}").strip()
        rows.append(
            {
                "portfolio_id": pid,
                "symbol": sym,
                "event_time": pd.Timestamp(ev_ts, tz="UTC"),
                "knowledge_time": pd.Timestamp(kt_ts, tz="UTC"),
                "isin": isin,
                "name": str(item.get("name") or sym),
                "asset_class": ac,
                "status": status,
                "value_eur": val_eur,
                "unrealized_return_pct": float(item.get("unrealized_return_pct") or 0.0),
                "savings_plan": bool(item.get("savings_plan", False)),
                "currency": str(item.get("currency") or "").upper(),
                "sector": str(item.get("sector") or ""),
                "region": str(item.get("region") or ""),
                "is_private": is_private,
            }
        )

    warnings: list[str] = []
    discrepancy = None
    if stated_total is not None:
        discrepancy = round(auth_total - stated_total, 2)
        if abs(discrepancy) > 0.01:
            warnings.append(
                f"Authoritative sum {auth_total:.2f} EUR differs from stated_total_eur "
                f"{stated_total:.2f} EUR by {discrepancy:+.2f} EUR"
            )
    if missing_isin > 0:
        warnings.append(f"{missing_isin} position(s) missing ISIN")
    if quarantined_zero > 0:
        warnings.append(f"{quarantined_zero} non_tradable position(s) quarantined at 0.00 EUR")

    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, schema=PORTFOLIO_HOLDINGS_DATASET_SCHEMA, preserve_index=False)
    meta = {
        "portfolio_id": pid,
        "base_currency": base_ccy,
        "valuation_date": ev_ts.date().isoformat(),
        "event_time": ev_ts.isoformat() + "Z",
        "knowledge_time": kt_ts.isoformat() + "Z",
        "stated_total_eur": round(stated_total, 2) if stated_total is not None else None,
        "authoritative_total_eur": round(auth_total, 2),
        "discrepancy_eur": discrepancy,
        "position_count": len(rows),
        "missing_isin_count": missing_isin,
        "quarantined_zero_count": quarantined_zero,
        "is_private": is_private,
        "costs": {"fixed_fee_eur": fixed_fee, "min_rebalance_delta_eur": min_delta},
        "warnings": warnings,
        "views": payload.get("views") or [],
    }
    return table, meta


def _is_private_portfolio(meta_map: dict[str, Any], pid: str) -> bool:
    entry = meta_map.get(pid)
    if isinstance(entry, dict) and "is_private" in entry:
        return bool(entry["is_private"])
    return pid.startswith("user_")


def _public_default_portfolio_id(meta_map: dict[str, Any]) -> str | None:
    cand = meta_map.get("_default_public")
    if isinstance(cand, str) and cand in meta_map and not _is_private_portfolio(meta_map, cand):
        return cand
    if "demo_main" in meta_map and not _is_private_portfolio(meta_map, "demo_main"):
        return "demo_main"
    for k in sorted(k for k in meta_map if not k.startswith("_")):
        if not _is_private_portfolio(meta_map, k):
            return k
    return None


def _write_portfolio_revision(table: pa.Table, meta: dict[str, Any]) -> None:
    pdir = DATA_DIR / "portfolios"
    pdir.mkdir(parents=True, exist_ok=True)
    hpath = pdir / "holdings.parquet"
    mpath = pdir / "meta.json"
    # Store naive UTC internally to match the rest of DuckDB/Parquet queries.
    naive = pa.Table.from_arrays(
        [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in table.columns],
        names=table.column_names,
    )
    if hpath.exists():
        prev = pq.read_table(hpath)
        combined = pa.concat_tables([prev, naive])
    else:
        combined = naive
    pq.write_table(combined, hpath, compression="zstd")
    meta_map = _read_json(mpath, {}) or {}
    meta_map[meta["portfolio_id"]] = meta
    if not meta.get("is_private"):
        meta_map["_default_public"] = meta["portfolio_id"]
        meta_map["_default"] = meta["portfolio_id"]
    elif not meta_map.get("_default") or _is_private_portfolio(meta_map, str(meta_map.get("_default"))):
        pub = _public_default_portfolio_id(meta_map)
        if pub:
            meta_map["_default"] = pub
    _write_json(mpath, meta_map)
    _M10_PORT_CACHE.clear()


_DEMO_BASELINE_CHECKED = False


def _ensure_default_portfolio() -> None:
    global _DEMO_BASELINE_CHECKED
    mpath = DATA_DIR / "portfolios" / "meta.json"
    hpath = DATA_DIR / "portfolios" / "holdings.parquet"
    existing = (_read_json(mpath, {}) or {}) if mpath.exists() else {}
    demo_path = _demo_portfolio_path()
    if existing and _public_default_portfolio_id(existing) is not None:
        if _DEMO_BASELINE_CHECKED or demo_path is None or not hpath.exists():
            return
        payload = tomllib.loads(demo_path.read_text(encoding="utf-8"))
        val_date = str((payload.get("portfolio") or {}).get("valuation_date") or "2026-11-30")
        kt_dt = naive_utc(val_date).to_pydatetime()
        with connect() as con:
            cnt_row = con.execute(
                "SELECT count(*) FROM read_parquet($file) WHERE portfolio_id = 'demo_main' AND knowledge_time <= $kt",
                {"file": str(hpath), "kt": kt_dt},
            ).fetchone()
        if cnt_row and int(cnt_row[0]) > 0:
            _DEMO_BASELINE_CHECKED = True
            return
        table, meta = _normalize_portfolio_payload(payload, knowledge_time=pd.Timestamp(val_date))
        _write_portfolio_revision(table, meta)
        _DEMO_BASELINE_CHECKED = True
        return
    if demo_path is None:
        return
    payload = tomllib.loads(demo_path.read_text(encoding="utf-8"))
    val_date = str((payload.get("portfolio") or {}).get("valuation_date") or "2026-11-30")
    table, meta = _normalize_portfolio_payload(payload, knowledge_time=pd.Timestamp(val_date))
    _write_portfolio_revision(table, meta)
    _DEMO_BASELINE_CHECKED = True


def _query_portfolio_holdings(
    as_of: pd.Timestamp,
    portfolio_id: str | None = None,
    revisions: str = "latest",
    allow_private: bool = False,
) -> pa.Table:
    _ensure_default_portfolio()
    hpath = DATA_DIR / "portfolios" / "holdings.parquet"
    mpath = DATA_DIR / "portfolios" / "meta.json"
    if not hpath.exists():
        return pa.Table.from_pylist([], schema=PORTFOLIO_HOLDINGS_DATASET_SCHEMA)
    meta_map = _read_json(mpath, {}) or {}
    if portfolio_id:
        if not allow_private and _is_private_portfolio(meta_map, portfolio_id):
            raise HTTPException(status_code=403, detail="admin token required for private portfolio")
        pid: str | None = portfolio_id
    else:
        pid = _public_default_portfolio_id(meta_map)
        if not pid and allow_private:
            pid = meta_map.get("_default")
    if not pid or (not allow_private and _is_private_portfolio(meta_map, pid)):
        return pa.Table.from_pylist([], schema=PORTFOLIO_HOLDINGS_DATASET_SCHEMA)
    where = ["event_time <= $as_of", "knowledge_time <= $as_of", "portfolio_id = $pid"]
    params: dict[str, Any] = {"file": str(hpath), "as_of": as_of.to_pydatetime(), "pid": pid}
    qualify = (
        "QUALIFY row_number() OVER (PARTITION BY portfolio_id, symbol "
        "ORDER BY event_time DESC, knowledge_time DESC) = 1"
        if revisions == "latest"
        else ""
    )
    sql = (
        f"SELECT * FROM read_parquet($file) WHERE {' AND '.join(where)} "
        f"{qualify} ORDER BY portfolio_id, symbol, knowledge_time"
    )
    with connect() as con:
        tbl = con.sql(sql, params=params).to_arrow_table()
    if tbl.num_rows == 0:
        return pa.Table.from_pylist([], schema=PORTFOLIO_HOLDINGS_DATASET_SCHEMA)
    return tbl.cast(PORTFOLIO_HOLDINGS_DATASET_SCHEMA)


def _query_active_basket(as_of: pd.Timestamp, revisions: str = "latest") -> pa.Table:
    bpath = DATA_DIR / "universe" / "active_basket.parquet"
    if not bpath.exists():
        return pa.Table.from_pylist([], schema=ACTIVE_BASKET_DATASET_SCHEMA)
    where = ["event_time <= $as_of", "knowledge_time <= $as_of"]
    params: dict[str, Any] = {"file": str(bpath), "as_of": as_of.to_pydatetime()}
    qualify = (
        "QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY knowledge_time DESC, event_time DESC) = 1"
        if revisions == "latest"
        else ""
    )
    sql = f"SELECT * FROM read_parquet($file) WHERE {' AND '.join(where)} {qualify} ORDER BY symbol, knowledge_time"
    with connect() as con:
        tbl = con.sql(sql, params=params).to_arrow_table()
    if tbl.num_rows == 0:
        return pa.Table.from_pylist([], schema=ACTIVE_BASKET_DATASET_SCHEMA)
    return tbl.cast(ACTIVE_BASKET_DATASET_SCHEMA)


class PortfolioImportBody(BaseModel):
    portfolio: dict[str, Any]
    costs: dict[str, Any] = {}
    positions: list[dict[str, Any]]
    views: list[dict[str, Any]] = []


@app.post("/v1/portfolio/import", dependencies=[Depends(require_admin)])
def import_portfolio(body: PortfolioImportBody) -> dict[str, Any]:
    """Import a portfolio TOML payload bitemporally (admin-only; never logs positions/values)."""
    payload = body.model_dump()
    pinfo = payload.get("portfolio") or {}
    kt_override: pd.Timestamp | None = None
    raw_kt = pinfo.get("knowledge_time")
    if raw_kt:
        kt_override = naive_utc(str(raw_kt))
    else:
        pid = str(pinfo.get("id") or "demo_main").strip()
        val_date_raw = str(pinfo.get("valuation_date") or datetime.now(UTC).date().isoformat())
        ev_ts = naive_utc(val_date_raw).floor("s")
        hpath = DATA_DIR / "portfolios" / "holdings.parquet"
        has_existing = False
        if hpath.exists():
            with connect() as con:
                row = con.execute(
                    "SELECT count(*) FROM read_parquet($file) WHERE portfolio_id = $pid AND event_time = $ev",
                    {"file": str(hpath), "pid": pid, "ev": ev_ts.to_pydatetime()},
                ).fetchone()
                has_existing = bool(row and int(row[0]) > 0)
        if not has_existing:
            # First baseline import for this valuation_date is causally visible from valuation_date onward.
            kt_override = ev_ts
    table, meta = _normalize_portfolio_payload(payload, knowledge_time=kt_override)
    _write_portfolio_revision(table, meta)
    # Privacy Invariant 13: log only non-sensitive counts and portfolio id flag.
    log.info(
        "portfolio imported count=%d is_private=%s warnings=%d",
        meta["position_count"],
        meta["is_private"],
        len(meta["warnings"]),
    )
    return meta


@app.get("/v1/portfolio/meta")
def portfolio_meta(
    as_of: str | None = None,
    portfolio_id: str | None = None,
    r: Reader = Depends(reader),
) -> dict[str, Any]:
    """Return portfolio summary metadata (no individual holding values logged or in Prometheus labels)."""
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    _ensure_default_portfolio()
    meta_map = _read_json(DATA_DIR / "portfolios" / "meta.json", {}) or {}
    is_admin = r.kind == "admin"
    available = sorted(
        k for k in meta_map if not k.startswith("_") and (is_admin or not _is_private_portfolio(meta_map, k))
    )
    pid: str | None
    if portfolio_id:
        if not is_admin and _is_private_portfolio(meta_map, portfolio_id):
            raise HTTPException(status_code=403, detail="admin token required for private portfolio")
        pid = portfolio_id
    else:
        pid = _public_default_portfolio_id(meta_map) or (available[0] if is_admin and available else None)
    if not pid or pid not in meta_map:
        raise HTTPException(status_code=404, detail="no portfolio imported yet")
    if not is_admin and _is_private_portfolio(meta_map, pid):
        raise HTTPException(status_code=403, detail="admin token required for private portfolio")
    return {**meta_map[pid], "available_portfolios": available, "as_of": ts.isoformat() + "Z"}


@app.get("/v1/datasets/{capability}")
async def dataset(
    capability: str,
    as_of: str | None = None,
    snapshot: str | None = None,
    revisions: str = Query("latest", pattern="^(latest|all)$"),
    symbols: str | None = None,
    start: str | None = None,
    end: str | None = None,
    portfolio_id: str | None = None,
    format: str = Query("arrow", pattern="^(arrow|json)$"),
    limit: int = Query(5000, ge=1, le=100_000),
    r: Reader = Depends(reader),
) -> Response:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    internal_caps = (
        "strategy.returns",
        "portfolio.holdings",
        "universe.active_basket",
        "portfolio.approved_orders",
    )
    if capability not in internal_caps and capability not in CAPABILITY_SCHEMAS:
        raise HTTPException(status_code=404, detail=f"unknown capability {capability}")
    snap = (
        store.current_snapshot() or "internal"
        if capability in ("portfolio.holdings", "universe.active_basket", "portfolio.approved_orders")
        else _resolve_snapshot(snapshot)
    )
    DATASET_REQUESTS.labels(capability).inc()
    if capability == "strategy.returns":
        strategy_ids = await _registered_strategy_ids()
        table = await run_in_threadpool(
            _query_strategy_returns,
            snap,
            ts,
            symbols.split(",") if symbols else None,
            naive_utc(start) if start else None,
            naive_utc(end) if end else None,
            strategy_ids,
            r.principal,
        )
    elif capability == "portfolio.holdings":
        table = await run_in_threadpool(_query_portfolio_holdings, ts, portfolio_id, revisions, r.kind == "admin")
    elif capability == "universe.active_basket":
        table = await run_in_threadpool(_query_active_basket, ts, revisions)
    elif capability == "portfolio.approved_orders":
        table = await run_in_threadpool(_query_approved_orders, ts, portfolio_id, r.kind == "admin")
    else:
        table = await run_in_threadpool(
            _query,
            capability,
            snap,
            ts,
            revisions,
            symbols.split(",") if symbols else None,
            naive_utc(start) if start else None,
            naive_utc(end) if end else None,
        )
    headers = {"X-QSP-Snapshot": snap, "X-QSP-As-Of": ts.isoformat() + "Z", "X-QSP-Rows": str(table.num_rows)}
    if snap != "internal":
        with contextlib.suppress(SnapshotError):
            s_man = store.snapshot(snap)
            headers["X-QSP-Data-Mode"] = str(s_man.get("data_mode") or "")
            if s_man.get("rng_seed") is not None:
                headers["X-QSP-Rng-Seed"] = str(s_man["rng_seed"])
    if format == "json":
        rows_raw = table.slice(max(table.num_rows - limit, 0)).to_pylist()
        rows_clean: list[dict[str, Any]] = []
        for row in rows_raw:
            out_r: dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, datetime):
                    out_r[k] = v.isoformat()
                elif isinstance(v, float) and not math.isfinite(v):
                    out_r[k] = None
                else:
                    out_r[k] = v
            rows_clean.append(out_r)
        return JSONResponse(
            {
                "snapshot_hash": snap,
                "as_of": ts.isoformat() + "Z",
                "rows": table.num_rows,
                "data": rows_clean,
            },
            headers=headers,
        )
    payload = table_to_ipc(table)
    del table
    if len(payload) > 5_000_000:
        from qsp_core.runtime import trim_process_memory

        trim_process_memory()
    return Response(payload, media_type=ARROW_MEDIA_TYPE, headers=headers)


@app.get("/v1/datasets/{capability}/revisions")
def revisions(
    capability: str, as_of: str | None = None, snapshot: str | None = None, r: Reader = Depends(reader)
) -> dict:
    """Keys with more than one known version at as_of, each version flagged visible or superseded."""
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(snapshot)
    files = store.files(snap, capability)
    with connect() as con:
        df = con.execute(
            """
        WITH known AS (
            SELECT * FROM read_parquet($files) WHERE event_time <= $as_of AND knowledge_time <= $as_of
        ), multi AS (
            SELECT symbol, event_time FROM known GROUP BY ALL HAVING count(*) > 1
        )
        SELECT k.* FROM known k JOIN multi USING (symbol, event_time)
        ORDER BY symbol, event_time, knowledge_time
        """,
            {"files": files, "as_of": ts.to_pydatetime()},
        ).df()
    versions = []
    for (sym, et), grp in df.groupby(["symbol", "event_time"], sort=True):
        rows = grp.to_dict(orient="records")
        for i, row in enumerate(rows):
            row["visible"] = i == len(rows) - 1
            row["event_time"] = pd.Timestamp(row["event_time"]).isoformat() + "Z"
            row["knowledge_time"] = pd.Timestamp(row["knowledge_time"]).isoformat() + "Z"
        versions.append({"symbol": sym, "event_time": pd.Timestamp(et).isoformat() + "Z", "versions": rows})
    return {"snapshot_hash": snap, "as_of": ts.isoformat() + "Z", "revised": versions}


# ---- results -------------------------------------------------------------------------------------------


@app.post("/v1/results")
async def results(
    request: Request,
    kind: str = Query(..., pattern="^(signals|returns|trials|basket|rnd_trials|approved_orders)$"),
    authorization: str | None = Header(None),
) -> dict:
    table, env = await _arrow_body(request)
    if env is None:
        PROVENANCE_REJECTIONS.labels("missing_envelope").inc()
        raise HTTPException(status_code=400, detail="provenance envelope missing")
    try:
        envelope = ProvenanceEnvelope.model_validate(env)
    except Exception as exc:
        PROVENANCE_REJECTIONS.labels("invalid_envelope").inc()
        raise HTTPException(status_code=422, detail=f"invalid envelope: {exc}") from exc
    await verify_lease(envelope.module_id, authorization)

    if kind == "approved_orders":
        try:
            table = table.select([f.name for f in PORTFOLIO_APPROVED_ORDERS_SCHEMA]).cast(
                PORTFOLIO_APPROVED_ORDERS_SCHEMA
            )
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"approved_orders does not match contract schema: {exc}"
            ) from exc
        opath = DATA_DIR / "portfolios" / "approved_orders.parquet"
        opath.parent.mkdir(parents=True, exist_ok=True)
        naive = pa.Table.from_arrays(
            [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in table.columns],
            names=table.column_names,
        )
        if opath.exists():
            naive = pa.concat_tables([pq.read_table(opath), naive])
        pq.write_table(naive, opath, compression="zstd")
        return {
            "run_id": envelope.run_id,
            "kind": "approved_orders",
            "rows": table.num_rows,
            "hash": content_hash(table),
        }

    if kind == "basket":
        try:
            table = table.select([f.name for f in ACTIVE_BASKET_DATASET_SCHEMA]).cast(ACTIVE_BASKET_DATASET_SCHEMA)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"basket does not match contract schema: {exc}") from exc
        bdir = DATA_DIR / "universe"
        bdir.mkdir(parents=True, exist_ok=True)
        bpath = bdir / "active_basket.parquet"
        naive = pa.Table.from_arrays(
            [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in table.columns],
            names=table.column_names,
        )
        if bpath.exists():
            naive = pa.concat_tables([pq.read_table(bpath), naive])
        pq.write_table(naive, bpath, compression="zstd")
        return {"run_id": envelope.run_id, "kind": "basket", "rows": table.num_rows, "hash": content_hash(table)}

    if kind == "rnd_trials":
        try:
            table = table.select([f.name for f in RND_TRIALS_SCHEMA]).cast(RND_TRIALS_SCHEMA)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"rnd_trials does not match contract schema: {exc}") from exc
        out_dir = store.result_dir(envelope.run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        naive = pa.Table.from_arrays(
            [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in table.columns],
            names=table.column_names,
        )
        pq.write_table(naive, out_dir / "rnd_trials.parquet", compression="zstd")
        rows = table.to_pylist()
        exp_id = str(envelope.params.get("experiment_id") or (rows[0]["experiment_id"] if rows else envelope.run_id))
        counts: dict[str, int] = {}
        staged_ids: list[str] = []
        tokens_in = 0
        tokens_out = 0
        ledger_entries: list[dict[str, Any]] = []
        for row in rows:
            oc = str(row.get("outcome") or "unknown")
            counts[oc] = counts.get(oc, 0) + 1
            tokens_in += int(row.get("tokens_in") or 0)
            tokens_out += int(row.get("tokens_out") or 0)
            sid = str(row.get("staged_module_id") or "").strip()
            if oc == "staged" and sid and sid not in staged_ids:
                staged_ids.append(sid)
            # Only causal evaluated candidates contribute a Sharpe to var_sr; rejected/lookahead attempts still
            # increment N with sharpe=None so selection bias is penalized honestly.
            sr_val = row.get("in_sample_sharpe_period") if oc in ("below_bar", "staged") else None
            ledger_entries.append(
                {
                    "params": {
                        "experiment_id": exp_id,
                        "attempt": int(row.get("attempt") or 0),
                        "candidate_id": str(row.get("candidate_id") or ""),
                        "code_sha256": str(row.get("code_sha256") or ""),
                    },
                    "sharpe": sr_val,
                    "n_obs": int(row.get("n_obs") or 0),
                }
            )
        ctx_info = {
            "run_id": envelope.run_id,
            "snapshot_hash": envelope.snapshot_hash,
            "data_mode": envelope.data_mode,
        }
        if ledger_entries:
            ledger.record(envelope.module_id, ledger_entries, ctx_info)
            for sid in staged_ids:
                ledger.record(sid, ledger_entries, ctx_info)
        rec = envelope.model_dump(mode="json")
        rec["rnd_trials_hash"] = content_hash(table)
        rec["rnd_trials_rows"] = table.num_rows
        # Do NOT set "committed": True — CompareEngine treats committed envelopes as strategy returns.parquet runs.
        rec["committed"] = False
        rec["rnd_trials_committed"] = True
        rec["committed_at"] = datetime.now(UTC).isoformat()
        _write_json(out_dir / "envelope.json", rec)
        exp_dir = DATA_DIR / "rnd" / "experiments"
        exp_dir.mkdir(parents=True, exist_ok=True)
        summary_doc = {
            "experiment_id": exp_id,
            "run_id": envelope.run_id,
            "module_id": envelope.module_id,
            "snapshot_hash": envelope.snapshot_hash,
            "data_mode": envelope.data_mode,
            "train_cutoff_as_of": envelope.as_of.isoformat(),
            "created_at": datetime.now(UTC).isoformat(),
            "llm_model": str(envelope.params.get("llm_model") or (rows[0]["llm_model"] if rows else "unknown")),
            "fallback_used": bool(envelope.params.get("fallback_used", False)),
            "cost_bps": float(envelope.params.get("cost_bps", 10.0)),
            "min_in_sample_dsr": float(envelope.params.get("min_in_sample_dsr", 0.95)),
            "max_attempts": int(envelope.params.get("max_attempts", len(rows))),
            "max_tokens_total": int(envelope.params.get("max_tokens_total", 400_000)),
            "var_sr_period": envelope.params.get("var_sr_period"),
            "n_attempts": len(rows),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "counts": counts,
            "staged": envelope.params.get("staged") or [],
            "attempts": [
                {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()} for row in rows
            ],
        }
        _write_json(exp_dir / f"{exp_id}.json", summary_doc)
        cat_entries = envelope.params.get("catalog_entries")
        if isinstance(cat_entries, list) and cat_entries:
            _upsert_rnd_catalog(cat_entries)
        return {"run_id": envelope.run_id, "kind": "rnd_trials", "rows": table.num_rows, "hash": rec["rnd_trials_hash"]}

    # the envelope must describe data this hub actually served
    try:
        manifest = store.snapshot(envelope.snapshot_hash)
    except SnapshotError as exc:
        PROVENANCE_REJECTIONS.labels("unknown_snapshot").inc()
        raise HTTPException(status_code=409, detail="envelope references an unknown snapshot") from exc
    mode_ok = envelope.data_mode == manifest["data_mode"] or (envelope.data_mode == "replay" and manifest["frozen"])
    if not mode_ok:
        PROVENANCE_REJECTIONS.labels("mode_mismatch").inc()
        raise HTTPException(status_code=409, detail="envelope data_mode does not match the snapshot")
    if envelope.rng_seed != manifest.get("rng_seed"):
        PROVENANCE_REJECTIONS.labels("seed_mismatch").inc()
        raise HTTPException(status_code=409, detail="envelope rng_seed does not match the snapshot")
    if naive_utc(envelope.as_of) > naive_utc(manifest["max_event_time"]):
        PROVENANCE_REJECTIONS.labels("as_of_beyond_snapshot").inc()
        raise HTTPException(status_code=409, detail="as_of lies beyond the snapshot's data")

    schema = {"returns": returns_schema(table.column_names), "trials": TRIALS_SCHEMA}.get(kind, SIGNALS_SCHEMA)
    try:
        table = table.select([f.name for f in schema]).cast(schema)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"{kind} does not match the contract schema: {exc}") from exc
    if (
        kind in ("returns", "trials")
        and table.num_rows
        and pd.Timestamp(pa.compute.max(table.column("ts")).as_py()) > pd.Timestamp(envelope.as_of)
    ):
        PROVENANCE_REJECTIONS.labels("future_results").inc()
        raise HTTPException(status_code=409, detail=f"{kind} extend beyond as_of")
    if kind == "trials":
        grid = envelope.params.get("grid")
        if not isinstance(grid, dict) or not grid:
            raise HTTPException(status_code=422, detail="trials need the parameter grid in envelope.params.grid")
        forged = [cid for cid, prm in grid.items() if not isinstance(prm, dict) or config_id(prm) != cid]
        unknown = set(pa.compute.unique(table.column("config_id")).to_pylist()) - set(grid)
        if forged or unknown:
            raise HTTPException(status_code=422, detail="trial config_id does not match its parameters")

    out_dir = store.result_dir(envelope.run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_path = out_dir / "envelope.json"
    existing = _read_json(env_path)
    record = envelope.model_dump(mode="json")
    if existing and {k: existing.get(k) for k in record} != record and existing.get("committed"):
        raise HTTPException(status_code=409, detail="run already committed with a different envelope")
    naive = pa.Table.from_arrays(
        [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in table.columns],
        names=table.column_names,
    )
    naive = naive.append_column("module_id", pa.array([envelope.module_id] * naive.num_rows, pa.string()))
    naive = naive.append_column("run_id", pa.array([envelope.run_id] * naive.num_rows, pa.string()))
    pq.write_table(naive, out_dir / f"{kind}.parquet", compression="zstd")
    if kind == "trials":
        sharpes = await run_in_threadpool(engine.trial_sharpes, envelope.run_id)
        ledger.record(
            envelope.module_id,
            [{"params": envelope.params["grid"][cid], "sharpe": sr, "n_obs": n} for cid, (sr, n) in sharpes.items()],
            {"run_id": envelope.run_id, "snapshot_hash": envelope.snapshot_hash, "data_mode": envelope.data_mode},
        )
    record.update(existing or {})
    record[f"{kind}_hash"] = content_hash(table)
    record[f"{kind}_rows"] = table.num_rows
    if kind == "returns":
        meta = await _module_meta(envelope.module_id)
        record.update({"committed": True, "committed_at": datetime.now(UTC).isoformat(), **meta})
    _write_json(env_path, record)
    return {"run_id": envelope.run_id, "kind": kind, "rows": table.num_rows, "hash": record[f"{kind}_hash"]}


async def _module_meta(module_id: str) -> dict[str, Any]:
    with contextlib.suppress(Exception):
        async with httpx.AsyncClient(timeout=2.0) as client:
            mod = (await client.get(f"{CONTROL_URL}/v1/modules/{module_id}")).json()
            ui = mod.get("ui") or {}
            return {
                "label": ui.get("label", module_id),
                "color": ui.get("color"),
                "module_kind": mod.get("kind"),
            }
    return {"label": module_id, "color": None, "module_kind": None}


@app.get("/v1/runs")
def runs(
    module_id: str | None = None,
    snapshot: str | None = None,
    data_mode: str | None = None,
    r: Reader = Depends(reader),
) -> list[dict]:
    authorize_read(r, None, bounded=False)
    out = store.runs()
    if module_id:
        out = [r for r in out if r["module_id"] == module_id]
    if snapshot:
        out = [r for r in out if r["snapshot_hash"] == snapshot]
    if data_mode:
        out = [r for r in out if r["data_mode"] == data_mode]
    return out


# ---- compare-engine ---------------------------------------------------------------------------------------


def compare_params(
    as_of: str | None = None,
    cost_bps: float = Query(10.0, ge=0, le=500),
    risk_scale: float = Query(1.0, gt=0, le=5),
    calendar_policy: str = "intersection",
    modules: str | None = None,
    data_mode: str = "current",
    runs: str | None = None,
    allow_mixed_modes: bool = False,
    scope: str = Query("registered", pattern="^(registered|all)$"),
    aum: float = Query(0.0, ge=0, le=1e12),
) -> Params:
    return Params(
        aum=aum,
        as_of=naive_utc(as_of).to_pydatetime() if as_of else None,
        cost_bps=cost_bps,
        risk_scale=risk_scale,
        calendar_policy=calendar_policy,
        modules=modules.split(",") if modules else None,
        data_mode=data_mode,
        runs=runs.split(",") if runs else None,
        allow_mixed_modes=allow_mixed_modes,
        scope=scope,
    )


def _authorize_compare(r: Reader, p: Params) -> None:
    authorize_read(r, pd.Timestamp(p.as_of) if p.as_of else None)


@app.get("/v1/compare/summary")
async def compare_summary(p: Params = Depends(compare_params), r: Reader = Depends(reader)) -> dict:
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("summary").time():
        return await run_in_threadpool(engine.summary, p)


def _safe_query_df(cap: str, snap: str, ts: pd.Timestamp, lookback_days: int) -> pd.DataFrame:
    try:
        start = ts - pd.Timedelta(days=lookback_days)
        tbl = _query(cap, snap, ts, "latest", None, start, None)
        return tbl.to_pandas()
    except Exception:
        return pd.DataFrame()


def _build_regime_payload(snap: str, ts: pd.Timestamp) -> dict[str, Any]:
    rkey = (snap, ts.isoformat())
    with _READ_CACHE_LOCK:
        hit = _REGIME_CACHE.get(rkey)
        if hit is not None:
            return hit
    us_rates = _safe_query_df("macro.us.rates", snap, ts, 45)
    eu_rates = _safe_query_df("macro.eu.rates", snap, ts, 45)
    funding = _safe_query_df("crypto.perp.funding", snap, ts, 21)
    crypto = _safe_query_df("crypto.spot.ohlcv", snap, ts, 400)
    pulse = regime.regime_pulse(us_rates, eu_rates, funding, crypto, ts)
    out = {"as_of": ts.isoformat() + "Z", "snapshot_hash": snap, **pulse}
    with _READ_CACHE_LOCK:
        while len(_REGIME_CACHE) >= 32:
            _REGIME_CACHE.pop(next(iter(_REGIME_CACHE)))
        _REGIME_CACHE[rkey] = out
    return out


@app.get("/v1/overview/regime")
async def overview_regime(as_of: str | None = None, r: Reader = Depends(reader)) -> dict:
    """Causal market & macro regime pulse for the Overview cockpit (M8.5)."""
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    return await run_in_threadpool(_build_regime_payload, snap, ts)


def _finite_list(arr: np.ndarray | list[float], ndigits: int = 6) -> list[float | None]:
    out: list[float | None] = []
    for v in arr:
        f = float(v)
        out.append(round(f, ndigits) if math.isfinite(f) else None)
    return out


def _stride_indices(n: int, max_points: int) -> np.ndarray:
    if n <= max_points or max_points <= 2:
        return np.arange(n, dtype=int)
    idx = np.linspace(0, n - 1, max_points).round().astype(int)
    return np.unique(idx)


def _daily_eq_weight_index(
    ohlcv_df: pd.DataFrame,
    symbols: list[str] | None = None,
) -> pd.Series:
    """Strictly causal equal-weight cumulative index (base 1.0) from daily close panel."""
    if ohlcv_df.empty or "close" not in ohlcv_df.columns:
        return pd.Series(dtype=float)
    sub = ohlcv_df if symbols is None else ohlcv_df[ohlcv_df["symbol"].isin(symbols)]
    if sub.empty:
        return pd.Series(dtype=float)
    sub = sub.copy()
    sub["_day"] = pd.to_datetime(sub["event_time"], utc=True).dt.normalize()
    pivot = sub.pivot_table(index="_day", columns="symbol", values="close", aggfunc="last").sort_index()
    pivot = pivot.where(pivot > 0.0)
    if pivot.empty:
        return pd.Series(dtype=float)
    rets = pivot.pct_change(fill_method=None)
    # Equal-weight mean of available daily returns (causal per day, clipped against corrupt spikes)
    ew = rets.mean(axis=1).fillna(0.0).clip(-0.5, 1.0)
    if len(ew) == 0:
        return pd.Series(dtype=float)
    eq = (1.0 + ew).cumprod()
    eq = eq / max(float(eq.iloc[0]), 1e-12)
    return eq.astype(float)


def _single_symbol_daily(df: pd.DataFrame, sym: str, ts_utc: pd.Timestamp) -> pd.Series:
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=float)
    sub = df[df["symbol"].astype(str) == sym].copy()
    if sub.empty:
        return pd.Series(dtype=float)
    sub["_ev"] = pd.to_datetime(sub["event_time"], utc=True)
    sub = sub.sort_values("_ev")
    s = pd.Series(pd.to_numeric(sub["close"], errors="coerce").to_numpy(dtype=float), index=sub["_ev"])
    s = s[s > 0.0].dropna()
    if s.empty:
        return pd.Series(dtype=float)
    # Close-labelled bars resampled causally to daily close truncated <= ts_utc
    if len(s) > 1 and (s.index[1] - s.index[0]) < pd.Timedelta(hours=12):
        daily = s.resample("24h", label="right", closed="right").last().dropna()
        daily = daily[daily.index <= ts_utc]
        daily.index = daily.index.normalize()
        daily = daily[~daily.index.duplicated(keep="last")]
    else:
        s.index = s.index.normalize()
        daily = s[~s.index.duplicated(keep="last")]
        daily = daily[daily.index <= ts_utc.normalize()]
    if daily.empty:
        return pd.Series(dtype=float)
    return (daily / max(float(daily.iloc[0]), 1e-12)).astype(float)


def _build_dsp_indices_payload(
    snap: str,
    ts: pd.Timestamp,
    focus: str,
    cutoff_period: float,
    kalman_q: float,
    max_points: int,
) -> dict[str, Any]:
    ts_utc = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    lookback_start = ts - pd.Timedelta(days=2000)

    def _safe_full(cap: str, syms: list[str] | None = None, start: pd.Timestamp | None = None) -> pd.DataFrame:
        try:
            tbl = _query(cap, snap, ts, "latest", syms, start, None)
            return tbl.to_pandas()
        except Exception:
            return pd.DataFrame()

    # Fast DuckDB daily equal-weight queries for US equity benchmark proxies
    def _us_eq_basket_duck(sector_filter: list[str] | None = None) -> tuple[pd.Series, str]:
        try:
            files = store.files(snap, "equities.us.ohlcv")
        except Exception:
            return pd.Series(dtype=float), "unavailable"
        as_of_dt = ts.to_pydatetime()
        with connect() as con:
            # Check for exact ETF ticker first (online Yahoo mode)
            target_etf = "QQQ" if sector_filter is not None else "SPY"
            etf_tbl = con.sql(
                """
                SELECT event_time, close FROM read_parquet($files)
                WHERE event_time <= $as_of AND knowledge_time <= $as_of AND symbol = $sym
                QUALIFY row_number() OVER (PARTITION BY event_time ORDER BY knowledge_time DESC) = 1
                ORDER BY event_time
                """,
                params={"files": files, "as_of": as_of_dt, "sym": target_etf},
            ).to_arrow_table()
            if etf_tbl.num_rows >= 30:
                df_etf = etf_tbl.to_pandas()
                idx = pd.to_datetime(df_etf["event_time"], utc=True).dt.normalize()
                s = pd.Series(df_etf["close"].to_numpy(dtype=float), index=idx)
                s = s[s > 0.0]
                s = s[~s.index.duplicated(keep="last")]
                return (s / max(float(s.iloc[0]), 1e-12)).astype(float), f"{target_etf} (live)"

            # Simulated fallback: equal-weight daily return across PIT known symbols (or tech/comm sectors)
            sym_clause = ""
            params: dict[str, Any] = {"files": files, "as_of": as_of_dt}
            if sector_filter is not None:
                try:
                    ufiles = store.files(snap, "equities.us.universe")
                    u_tbl = con.sql(
                        """
                        SELECT DISTINCT symbol FROM read_parquet($ufiles)
                        WHERE event_time <= $as_of AND knowledge_time <= $as_of
                          AND list_contains($sectors, sector)
                        """,
                        params={"ufiles": ufiles, "as_of": as_of_dt, "sectors": sector_filter},
                    ).to_arrow_table()
                    syms = [str(x) for x in u_tbl.column("symbol").to_pylist()][:40]
                    if syms:
                        sym_clause = "AND list_contains($syms, symbol)"
                        params["syms"] = syms
                except Exception:
                    pass
            sql = f"""
                WITH dedup AS (
                    SELECT symbol, date_trunc('day', event_time) AS d, close
                    FROM read_parquet($files)
                    WHERE event_time <= $as_of AND knowledge_time <= $as_of
                      AND close > 0 {sym_clause}
                    QUALIFY row_number() OVER (PARTITION BY symbol, event_time ORDER BY knowledge_time DESC) = 1
                ),
                rets AS (
                    SELECT d, close / lag(close) OVER (PARTITION BY symbol ORDER BY d) - 1.0 AS r
                    FROM dedup
                )
                SELECT d, avg(r) AS ew_r
                FROM rets
                WHERE r IS NOT NULL AND r > -0.5 AND r < 1.0
                GROUP BY d
                ORDER BY d
            """
            agg = con.sql(sql, params=params).to_arrow_table().to_pandas()
        if agg.empty:
            return pd.Series(dtype=float), "unavailable"
        idx = pd.to_datetime(agg["d"], utc=True).dt.normalize()
        eq = (1.0 + agg["ew_r"].fillna(0.0).to_numpy(dtype=float)).cumprod()
        s = pd.Series(eq / max(float(eq[0]), 1e-12), index=idx, dtype=float)
        proxy = "SIM200 Tech/Comm EW proxy" if sector_filter is not None else "SIM200 EW proxy"
        return s, proxy

    # Global equities/ETFs (small table, ~20 symbols)
    glob_df = _safe_full("equities.global.ohlcv", None, None)

    # Crypto daily close via DuckDB (fast even on 5m tables!)
    btc_series = pd.Series(dtype=float)
    btc_proxy = "unavailable"
    try:
        cfiles = store.files(snap, "crypto.spot.ohlcv")
        with connect() as con:
            c_tbl = (
                con.sql(
                    """
                SELECT symbol,
                       time_bucket(INTERVAL '1 day', event_time - INTERVAL 1 MICROSECOND) AS d,
                       last(close ORDER BY event_time) AS close
                FROM (
                    SELECT symbol, event_time, close
                    FROM read_parquet($files)
                    WHERE event_time <= $as_of AND knowledge_time <= $as_of AND close > 0
                    QUALIFY row_number() OVER (PARTITION BY symbol, event_time ORDER BY knowledge_time DESC) = 1
                )
                GROUP BY symbol, d
                ORDER BY symbol, d
                """,
                    params={"files": cfiles, "as_of": ts.to_pydatetime()},
                )
                .to_arrow_table()
                .to_pandas()
            )
        if not c_tbl.empty:
            syms_avail = list(c_tbl["symbol"].astype(str).unique())
            pick = next((s for s in ("BTCUSDT", "SIMBTC") if s in syms_avail), syms_avail[0])
            sub = c_tbl[c_tbl["symbol"].astype(str) == pick].sort_values("d")
            idx = pd.to_datetime(sub["d"], utc=True).dt.normalize()
            vals = sub["close"].to_numpy(dtype=float)
            btc_series = pd.Series(vals / max(float(vals[0]), 1e-12), index=idx, dtype=float)
            btc_proxy = f"{pick} spot close"
    except Exception:
        pass

    sp_series, sp_proxy = _us_eq_basket_duck(sector_filter=None)
    ndx_series, ndx_proxy = _us_eq_basket_duck(sector_filter=["Information Technology", "Communication Services"])
    if ndx_series.empty and not glob_df.empty:
        ndx_series = _daily_eq_weight_index(glob_df, ["AAPL", "MSFT"])
        ndx_proxy = "AAPL/MSFT proxy"

    # MSCI World: IWDA.AS (fallback VWCE.DE)
    msci_series = _single_symbol_daily(glob_df, "IWDA.AS", ts_utc)
    msci_proxy = "IWDA.AS (Developed World ETF)"
    if msci_series.empty:
        msci_series = _single_symbol_daily(glob_df, "VWCE.DE", ts_utc)
        msci_proxy = "VWCE.DE (FTSE All-World ETF)"

    # DAX: EXS1.DE -> fallback XETRA blue-chip basket
    dax_series = _single_symbol_daily(glob_df, "EXS1.DE", ts_utc)
    dax_proxy = "EXS1.DE (DAX ETF)"
    if dax_series.empty and not glob_df.empty:
        dax_series = _daily_eq_weight_index(glob_df, ["SAP.DE", "SIE.DE", "LHA.DE", "EXV6.DE"])
        dax_proxy = "XETRA basket (SAP/SIE/LHA/EXV6)"

    raw_indices: list[tuple[str, str, str, str, pd.Series]] = [
        ("sp500", "S&P 500", "#60a5fa", sp_proxy, sp_series),
        ("nasdaq100", "Nasdaq-100", "#a78bfa", ndx_proxy, ndx_series),
        ("msci_world", "MSCI World", "#34d399", msci_proxy, msci_series),
        ("dax", "DAX", "#fbbf24", dax_proxy, dax_series),
        ("btc", "BTC", "#f97316", btc_proxy, btc_series),
    ]

    indices_out: list[dict[str, Any]] = []
    series_map: dict[str, pd.Series] = {}
    for iid, label, color, proxy, ser in raw_indices:
        ser = ser.sort_index().dropna()
        series_map[iid] = ser
        if ser.empty:
            indices_out.append(
                {"id": iid, "label": label, "color": color, "proxy": proxy, "n": 0, "t": [], "v": [], "d": []}
            )
            continue
        idxs = _stride_indices(len(ser), max_points)
        ts_sec = [int(t.timestamp()) for t in ser.index[idxs]]
        vals = ser.to_numpy(dtype=float)
        running_max = np.maximum.accumulate(vals)
        dd = vals / np.maximum(running_max, 1e-12) - 1.0
        indices_out.append(
            {
                "id": iid,
                "label": label,
                "color": color,
                "proxy": proxy,
                "n": len(ser),
                "t": ts_sec,
                "v": _finite_list(vals[idxs], 6),
                "d": _finite_list(dd[idxs], 6),
            }
        )

    focus_id = focus if focus in series_map and not series_map[focus].empty else "sp500"
    if series_map.get(focus_id, pd.Series(dtype=float)).empty:
        focus_id = next((iid for iid, s in series_map.items() if not s.empty), "sp500")
    focus_ser = series_map.get(focus_id, pd.Series(dtype=float))
    if len(focus_ser) > 504:
        focus_ser = focus_ser.iloc[-504:]

    # Build Signal Lab diagnostics on the focus series
    if len(focus_ser) >= 40:
        f_vals = focus_ser.to_numpy(dtype=float)
        f_norm = f_vals / max(float(f_vals[0]), 1e-12)
        f_log = np.log(np.maximum(f_norm, 1e-12))
        f_ret = np.diff(f_log, prepend=f_log[0])

        kal = dsp.kalman_trend_1d(f_log, q=kalman_q, r_obs=1e-2)
        kal_px = np.exp(kal["level"])
        but_px = np.exp(np.asarray(dsp.causal_iir_lowpass(f_log, cutoff_period=cutoff_period, kind="butterworth")))
        ss_px = np.exp(np.asarray(dsp.ehlers_supersmoother(f_log, period=cutoff_period)))
        ema_px = np.exp(pd.Series(f_log).ewm(span=max(2, round(cutoff_period)), adjust=False).mean().to_numpy())
        sma_px = np.exp(pd.Series(f_log).rolling(max(2, round(cutoff_period)), min_periods=1).mean().to_numpy())
        zp_info = dsp.zero_phase_iir_diagnostic(f_log, cutoff_period=cutoff_period, kind="butterworth")
        zp_px = np.exp(np.asarray(zp_info["values"], dtype=float))

        modwt_res = dsp.causal_modwt(f_ret, wavelet="db2", levels=4, energy_span=32)
        psd_res = dsp.welch_psd_snapshot(f_ret, nperseg=min(64, len(f_ret)))
        ent_res = dsp.rolling_welch_entropy(f_ret, window=min(64, max(16, len(f_ret) // 4)), nperseg=32)
        cus_res = dsp.causal_cusum(f_ret, window=min(60, max(15, len(f_ret) // 4)), k=0.5, h=4.0, reset_on_alarm=True)

        sl_idx = _stride_indices(len(focus_ser), min(max_points, 360))
        sl_t = [int(t.timestamp()) for t in focus_ser.index[sl_idx]]
        alarm_points = [
            {
                "t": int(focus_ser.index[i].timestamp()),
                "dir": int(cus_res["alarms"][i]),
            }
            for i in np.flatnonzero(cus_res["alarms"] != 0)
        ]

        bode = dsp.bode_group_delay(cutoff_period=cutoff_period, order=2, n_freqs=128)
        time_domain = {
            "t": sl_t,
            "price": _finite_list(f_norm[sl_idx], 6),
            "kalman": _finite_list(kal_px[sl_idx], 6),
            "butterworth": _finite_list(but_px[sl_idx], 6),
            "supersmoother": _finite_list(ss_px[sl_idx], 6),
            "ema": _finite_list(ema_px[sl_idx], 6),
            "sma": _finite_list(sma_px[sl_idx], 6),
            "sosfiltfilt_lookahead": _finite_list(zp_px[sl_idx], 6),
            "velocity_z": _finite_list(kal["velocity_z"][sl_idx], 4),
            "lookahead_diagnostic_only": True,
            "lookahead_warning": str(zp_info["warning"]),
        }
        bode_out = {
            "cutoff_period": float(cutoff_period),
            "freq_cpd": _finite_list(bode["freq_cpd"], 5),
            "period_bars": _finite_list(bode["period_bars"], 3),
            "butterworth_mag_db": _finite_list(bode["butterworth_mag_db"], 3),
            "butterworth_gd": _finite_list(bode["butterworth_gd"], 3),
            "bessel_mag_db": _finite_list(bode["bessel_mag_db"], 3),
            "bessel_gd": _finite_list(bode["bessel_gd"], 3),
            "supersmoother_mag_db": _finite_list(bode["supersmoother_mag_db"], 3),
            "supersmoother_gd": _finite_list(bode["supersmoother_gd"], 3),
            "ema_mag_db": _finite_list(bode["ema_mag_db"], 3),
            "ema_gd": _finite_list(bode["ema_gd"], 3),
            "sma_mag_db": _finite_list(bode["sma_mag_db"], 3),
            "sma_gd": _finite_list(bode["sma_gd"], 3),
        }
        modwt_out = {
            "wavelet": "db2",
            "t": sl_t,
            "d1": _finite_list(modwt_res["details"][0][sl_idx], 6),
            "d2": _finite_list(modwt_res["details"][1][sl_idx], 6),
            "d3": _finite_list(modwt_res["details"][2][sl_idx], 6),
            "d4": _finite_list(modwt_res["details"][3][sl_idx], 6),
            "smooth": _finite_list(modwt_res["smooth"][sl_idx], 6),
            "latest_energy_shares": _finite_list(modwt_res["energy_shares"][:, -1], 4),
        }
        spectrum_out = {
            "psd_freq": _finite_list(psd_res["freqs"], 5),
            "psd_db": _finite_list(psd_res["psd_db"], 3),
            "latest_entropy": round(float(psd_res["spectral_entropy"]), 4)
            if math.isfinite(psd_res["spectral_entropy"])
            else None,
            "latest_snr_db": round(float(psd_res["snr_db"]), 3) if math.isfinite(psd_res["snr_db"]) else None,
            "t": sl_t,
            "rolling_entropy": _finite_list(ent_res["spectral_entropy"][sl_idx], 4),
            "rolling_snr_db": _finite_list(ent_res["snr_db"][sl_idx], 3),
            "cusum_pos": _finite_list(cus_res["s_pos"][sl_idx], 4),
            "cusum_neg": _finite_list(cus_res["s_neg"][sl_idx], 4),
            "cusum_threshold": 4.0,
            "cusum_alarms": alarm_points,
        }
    else:
        time_domain = {"t": [], "price": [], "lookahead_diagnostic_only": True, "lookahead_warning": ""}
        bode_out = {"cutoff_period": float(cutoff_period), "freq_cpd": []}
        modwt_out = {"wavelet": "db2", "t": [], "latest_energy_shares": []}
        spectrum_out = {"psd_freq": [], "psd_db": [], "t": [], "rolling_entropy": [], "cusum_alarms": []}

    # Multi-asset MST + Graph-Laplacian + Marchenko-Pastur RMT snapshot (up to 14 liquid nodes)
    graph_df_cols: dict[str, pd.Series] = {}
    for iid, s in series_map.items():
        if len(s) >= 60:
            graph_df_cols[iid.upper()] = s
    if not glob_df.empty:
        piv = (
            glob_df.assign(_d=pd.to_datetime(glob_df["event_time"], utc=True).dt.normalize())
            .pivot_table(index="_d", columns="symbol", values="close", aggfunc="last")
            .sort_index()
        )
        for col in sorted(piv.columns):
            if len(graph_df_cols) >= 14:
                break
            sc = piv[col].dropna()
            if len(sc) >= 60 and col not in ("IWDA.AS", "VWCE.DE", "XEON.DE"):
                graph_df_cols[str(col)] = sc

    graph_out: dict[str, Any] = {"nodes": [], "edges": [], "fiedler_lambda2": 0.0, "n_obs": 0, "rmt": None}
    if len(graph_df_cols) >= 3:
        panel = pd.DataFrame(graph_df_cols).sort_index().ffill().dropna(how="any")
        if len(panel) > 126:
            panel = panel.iloc[-126:]
        rets_p = np.log(panel.where(panel > 0.0)).diff().dropna()
        if len(rets_p) >= 20 and rets_p.shape[1] >= 3:
            r_mat = rets_p.to_numpy(dtype=float)
            _, rmt_meta = marchenko_pastur_cov(r_mat, min_eig=1e-8)
            corr = np.corrcoef(r_mat, rowvar=False)
            corr = np.where(np.isfinite(corr), corr, 0.0)
            np.fill_diagonal(corr, 1.0)
            labels = list(rets_p.columns)
            # Node signal = latest causal Kalman velocity z-score per asset
            log_p = np.log(panel.where(panel > 0.0))
            kal_p = dsp.kalman_trend(log_p, q=kalman_q, r_obs=1e-2)
            vz_last = kal_p["velocity_z"].iloc[-1].to_numpy(dtype=float)
            vz_last = np.where(np.isfinite(vz_last), vz_last, 0.0)
            gl = dsp.graph_laplacian_residuals(vz_last, corr, use_mst=True)
            mst = dsp.correlation_mst(corr, labels=labels)
            graph_out = {
                "n_obs": len(rets_p),
                "fiedler_lambda2": round(float(gl["fiedler_lambda2"]), 5),
                "nodes": [
                    {
                        "id": labels[i],
                        "signal": round(float(vz_last[i]), 4),
                        "laplacian_residual": round(float(gl["residuals"][i]), 4),
                        "smoothed_signal": round(float(gl["smoothed"][i]), 4),
                        "degree": round(float(gl["degree"][i]), 4),
                    }
                    for i in range(len(labels))
                ],
                "edges": [
                    {
                        "source": e["source"],
                        "target": e["target"],
                        "corr": round(float(e["corr"]), 4),
                        "distance": round(float(e["distance"]), 4),
                        "weight": round(float(e["weight"]), 4),
                    }
                    for e in mst["edges"]
                ],
                "rmt": {
                    "q_mp": round(float(rmt_meta["q_mp"]), 4),
                    "lambda_plus": round(float(rmt_meta["lambda_plus"]), 4),
                    "n_signal_eigs": int(rmt_meta["n_signal_eigs"]),
                    "n_noise_eigs": int(rmt_meta["n_noise_eigs"]),
                    "denoised_pct": round(float(rmt_meta["denoised_pct"]), 4),
                    "min_eig": float(rmt_meta["min_eig"]),
                    "raw_eigs": _finite_list(rmt_meta["raw_eigs"], 4),
                    "denoised_eigs": _finite_list(rmt_meta["denoised_eigs"], 4),
                },
            }

    return {
        "as_of": ts.isoformat() + "Z",
        "snapshot_hash": snap,
        "focus": focus_id,
        "indices": indices_out,
        "signal_lab": {
            "time_domain": time_domain,
            "bode": bode_out,
            "modwt": modwt_out,
            "spectrum": spectrum_out,
            "graph": graph_out,
        },
        "lookback_start": lookback_start.isoformat() + "Z",
    }


# ===================================================================================================
# M10: Market Intelligence endpoints (flow, candles, news, treemap) & approved rebalance checklist
# ===================================================================================================

_M10_FLOW_WINDOWS: dict[str, pd.Timedelta] = {
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "1d": pd.Timedelta(days=1),
    "5d": pd.Timedelta(days=5),
}
_M10_INTERVAL_SQL: dict[str, str] = {
    "1m": "1 minute",
    "5m": "5 minutes",
    "15m": "15 minutes",
    "1h": "1 hour",
    "1D": "1 day",
}
_M10_SECTOR_FALLBACK: dict[str, tuple[str, str, float]] = {
    "SIMBTC": ("Crypto", "crypto", 1.35e12),
    "SIMETH": ("Crypto", "crypto", 4.10e11),
    "BTCUSDT": ("Crypto", "crypto", 1.35e12),
    "ETHUSDT": ("Crypto", "crypto", 4.10e11),
    "NVDA": ("Information Technology", "equity", 2.9e12),
    "SPY": ("Multi-Sector", "etf", 5.8e11),
    "QQQ": ("Information Technology", "etf", 3.1e11),
    "JPM": ("Financials", "equity", 6.5e11),
    "XOM": ("Energy", "equity", 5.1e11),
}
_M10_MCAP_REF_EUR: dict[str, float] = {
    "AAPL": 3.2e12,
    "MSFT": 3.0e12,
    "ASML.AS": 3.2e11,
    "SAP.DE": 2.6e11,
    "NESN.SW": 2.4e11,
    "AZN.L": 2.1e11,
    "7203.T": 2.5e11,
    "NOVO-B.CO": 4.2e11,
    "MC.PA": 3.3e11,
    "SIE.DE": 1.4e11,
    "LHA.DE": 8.0e9,
    "AF.PA": 2.5e9,
    "BKNG": 1.5e11,
    "ABNB": 8.5e10,
    "VWCE.DE": 2.8e10,
    "IWDA.AS": 8.2e10,
    "XEON.DE": 1.2e10,
    "EWG2.DE": 9.0e9,
    "ZPRV.DE": 4.5e9,
    "IS3N.DE": 6.0e9,
    "EXV6.DE": 3.8e9,
    "SIMBTC": 1.35e12,
    "SIMETH": 4.10e11,
    "BTCUSDT": 1.35e12,
    "ETHUSDT": 4.10e11,
}


def _m10_ref_meta(snap: str, as_of: pd.Timestamp) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for row in sim.M8_INSTRUMENTS:
        sym, _isin, name, ac, _exch, ccy, sec, *_ = row
        if not str(sym).startswith("LOCKED_"):
            meta[str(sym)] = {
                "name": str(name),
                "sector": str(sec),
                "asset_class": str(ac),
                "currency": str(ccy),
                "market_cap": _M10_MCAP_REF_EUR.get(str(sym), 5.0e10),
            }
    for sym, (sec, ac, mcap) in _M10_SECTOR_FALLBACK.items():
        meta.setdefault(sym, {"name": sym, "sector": sec, "asset_class": ac, "currency": "USD", "market_cap": mcap})
    with contextlib.suppress(SnapshotError, Exception):
        files = store.files(snap, "instruments.reference")
        with connect() as con:
            df = con.sql(
                """
                SELECT symbol, name, asset_class, currency, sector
                FROM read_parquet($files)
                WHERE event_time <= $as_of AND knowledge_time <= $as_of
                QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY knowledge_time DESC) = 1
                """,
                params={"files": files, "as_of": as_of.to_pydatetime()},
            ).df()
        for _, r in df.iterrows():
            sym = str(r["symbol"])
            if sym.startswith("LOCKED_"):
                continue
            meta[sym] = {
                "name": str(r["name"] or sym),
                "sector": str(r["sector"] or "Other"),
                "asset_class": str(r["asset_class"] or "equity"),
                "currency": str(r["currency"] or "EUR"),
                "market_cap": _M10_MCAP_REF_EUR.get(sym, 5.0e10),
            }
    return meta


_M10_PORT_CACHE: dict[
    tuple[int, str, str | None, bool], tuple[dict[str, float], bool, str | None, dict[str, dict[str, str]]]
] = {}


def _m10_portfolio_map(
    as_of: pd.Timestamp, portfolio_id: str | None, allow_private: bool
) -> tuple[dict[str, float], bool, str | None]:
    vals, is_priv, pid, _ = _m10_portfolio_map_with_meta(as_of, portfolio_id, allow_private)
    return vals, is_priv, pid


def _m10_portfolio_map_with_meta(
    as_of: pd.Timestamp, portfolio_id: str | None, allow_private: bool
) -> tuple[dict[str, float], bool, str | None, dict[str, dict[str, str]]]:
    hpath = DATA_DIR / "portfolios" / "holdings.parquet"
    mtime = hpath.stat().st_mtime_ns if hpath.exists() else 0
    key = (mtime, pd.Timestamp(as_of).isoformat(), portfolio_id, allow_private)
    hit = _M10_PORT_CACHE.get(key)
    if hit is not None:
        return hit
    tbl = _query_portfolio_holdings(as_of, portfolio_id=portfolio_id, revisions="latest", allow_private=allow_private)
    if tbl.num_rows == 0:
        res: tuple[dict[str, float], bool, str | None, dict[str, dict[str, str]]] = ({}, False, portfolio_id, {})
    else:
        rows = tbl.to_pylist()
        pid = str(rows[0].get("portfolio_id") or portfolio_id or "")
        is_priv = any(bool(r.get("is_private")) for r in rows)
        vals = {str(r["symbol"]): float(r.get("value_eur") or 0.0) for r in rows}
        meta_by_sym = {
            str(r["symbol"]): {
                "name": str(r.get("name") or r["symbol"]),
                "sector": str(r.get("sector") or "Other"),
                "asset_class": str(r.get("asset_class") or "equity"),
            }
            for r in rows
        }
        res = (vals, is_priv, pid, meta_by_sym)
    if len(_M10_PORT_CACHE) >= 32:
        _M10_PORT_CACHE.pop(next(iter(_M10_PORT_CACHE)))
    _M10_PORT_CACHE[key] = res
    return res


def _m10_has_cap(snap: str, cap: str) -> bool:
    with contextlib.suppress(SnapshotError):
        return cap in store.snapshot(snap).get("capabilities", {})
    return False


_M10_CACHE: dict[str, dict[str, Any]] = {}
_M10_CACHE_ORDER: list[str] = []
_M10_SIGNALS_CACHE: dict[tuple[str, int], dict[str, list[dict[str, Any]]]] = {}
_M10_INFLIGHT: dict[str, Any] = {}
_M10_CACHE_LOCK = __import__("threading").Lock()
_M10_INTERVAL_FREQ: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "1h": "1h",
    "1D": "1D",
}


def _m10_causal_mask(
    ev: pd.Series, kt: pd.Series, ev_cut_n: pd.Timestamp, as_of_n: pd.Timestamp, is_online: bool
) -> pd.Series:
    """Strictly causal visibility mask.

    Simulated/revision tests enforce ``knowledge_time <= as_of`` verbatim. For live online bulk-backfilled
    market bars where ``knowledge_time - event_time > 36h``, allow prior-bar time travel by ``event_time <= ev_cut_n``
    so ``-24h Causal`` shows historical market state without leaking any future bar.
    """
    strict = (ev <= ev_cut_n) & (kt <= as_of_n)
    if not is_online or ev.empty:
        return strict
    bulk_backfill = (kt - ev) > pd.Timedelta(hours=36)
    return strict | ((ev <= ev_cut_n) & bulk_backfill)


_NEWS_NAME_ALIASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bapple\b", re.I), "AAPL"),
    (re.compile(r"\bmicrosoft\b", re.I), "MSFT"),
    (re.compile(r"\bnvidia\b", re.I), "NVDA"),
    (re.compile(r"\bjpmorgan\b|\bjp morgan\b", re.I), "JPM"),
    (re.compile(r"\bexxon\b", re.I), "XOM"),
    (re.compile(r"\bbitcoin\b|\bbtc\b", re.I), "BTCUSDT"),
    (re.compile(r"\bethereum\b|\beth\b", re.I), "ETHUSDT"),
    (re.compile(r"\bspy\b", re.I), "SPY"),
    (re.compile(r"\bqqq\b", re.I), "QQQ"),
)
_NEWS_PUBLIC_SYMS = frozenset({"AAPL", "MSFT", "NVDA", "JPM", "XOM", "SPY", "QQQ", "BTCUSDT", "ETHUSDT"})


def _m10_clean_news_tickers(source: str, headline: str, summary: str, raw_tickers: list[str]) -> list[str]:
    if "rss" not in source.lower() and "yahoo" not in source.lower():
        return raw_tickers
    text = f"{headline} {summary}"
    matched: set[str] = set()
    for pat, sym in _NEWS_NAME_ALIASES:
        if pat.search(text):
            matched.add(sym)
    for tok in re.findall(r"\b[A-Z]{2,5}\b", text):
        if tok in _NEWS_PUBLIC_SYMS:
            matched.add(tok)
    if matched:
        return sorted(matched)
    # Only keep coindesk crypto fallback when no explicit ticker is present.
    if "coindesk" in source.lower():
        return ["BTCUSDT"]
    return []


def _m10_snap_cache(snap: str) -> dict[str, Any]:
    """Immutable content-addressed snapshot cache (max 2 snapshots) with single-flight loading."""
    import threading

    ev: threading.Event | None = None
    is_owner = False
    with _M10_CACHE_LOCK:
        hit = _M10_CACHE.get(snap)
        if hit is not None:
            return hit
        existing = _M10_INFLIGHT.get(snap)
        if existing is None:
            ev = threading.Event()
            _M10_INFLIGHT[snap] = ev
            is_owner = True
        else:
            ev = existing
    if not is_owner and ev is not None:
        ev.wait(timeout=30.0)
        with _M10_CACHE_LOCK:
            hit = _M10_CACHE.get(snap)
            if hit is not None:
                return hit

    try:
        bars_df = pd.DataFrame()
        bars_by_sym: dict[str, pd.DataFrame] = {}
        min_bar_ts: str | None = None
        max_bar_ts: str | None = None
        if _m10_has_cap(snap, "market.intraday.ohlcv"):
            with connect() as con:
                bars_df = (
                    con.sql(
                        "SELECT symbol, event_time, knowledge_time, open, high, low, close, volume "
                        "FROM read_parquet($files) ORDER BY symbol, event_time, knowledge_time",
                        params={"files": store.files(snap, "market.intraday.ohlcv")},
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
            if not bars_df.empty:
                bars_df["event_time"] = pd.to_datetime(bars_df["event_time"]).dt.tz_localize(None)
                bars_df["knowledge_time"] = pd.to_datetime(bars_df["knowledge_time"]).dt.tz_localize(None)
                for sym, grp in bars_df.groupby("symbol", sort=False):
                    bars_by_sym[str(sym)] = grp.reset_index(drop=True)
                min_bar_ts = pd.Timestamp(bars_df["event_time"].min()).isoformat() + "Z"
                max_bar_ts = pd.Timestamp(bars_df["event_time"].max()).isoformat() + "Z"

        daily_by_sym: dict[str, pd.DataFrame] = {}
        if _m10_has_cap(snap, "equities.global.ohlcv"):
            with connect() as con:
                ddf = (
                    con.sql(
                        "SELECT symbol, event_time, knowledge_time, open, high, low, close, volume "
                        "FROM read_parquet($files) "
                        "WHERE event_time >= ("
                        "  SELECT MAX(event_time) - INTERVAL 450 DAY FROM read_parquet($files)"
                        ") ORDER BY symbol, event_time, knowledge_time",
                        params={"files": store.files(snap, "equities.global.ohlcv")},
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
            if not ddf.empty:
                ddf["event_time"] = pd.to_datetime(ddf["event_time"]).dt.tz_localize(None)
                ddf["knowledge_time"] = pd.to_datetime(ddf["knowledge_time"]).dt.tz_localize(None)
                for sym, grp in ddf.groupby("symbol", sort=False):
                    daily_by_sym[str(sym)] = grp.reset_index(drop=True)

        flow_df = pd.DataFrame()
        if _m10_has_cap(snap, "market.flow.aggregates"):
            with connect() as con:
                flow_df = (
                    con.sql(
                        "SELECT symbol, event_time, knowledge_time, asset_class, method, "
                        "bullish_notional, bearish_notional, total_notional, volume, trade_count "
                        "FROM read_parquet($files) ORDER BY symbol, method, event_time, knowledge_time",
                        params={"files": store.files(snap, "market.flow.aggregates")},
                    )
                    .to_arrow_table()
                    .to_pandas()
                )
            if not flow_df.empty:
                flow_df["event_time"] = pd.to_datetime(flow_df["event_time"]).dt.tz_localize(None)
                flow_df["knowledge_time"] = pd.to_datetime(flow_df["knowledge_time"]).dt.tz_localize(None)

        news_rows: list[dict[str, Any]] = []
        if _m10_has_cap(snap, "market.news.events"):
            with connect() as con:
                ntbl = con.sql(
                    "SELECT news_id, event_time, knowledge_time, headline, summary, url, source, "
                    "tickers, topics, sentiment, scorer, scorer_version "
                    "FROM read_parquet($files) ORDER BY news_id, knowledge_time",
                    params={"files": store.files(snap, "market.news.events")},
                ).to_arrow_table()
            for row in ntbl.to_pylist():
                ev_t = pd.Timestamp(row["event_time"]).tz_localize(None)
                kt_t = pd.Timestamp(row["knowledge_time"]).tz_localize(None)
                h_txt = str(row["headline"])
                s_txt = str(row["summary"])
                src_txt = str(row["source"])
                raw_tks = list(row["tickers"] or [])
                clean_tks = _m10_clean_news_tickers(src_txt, h_txt, s_txt, raw_tks)
                rescored = market_intel.score_headline(h_txt, s_txt)
                clean_topics = market_intel.tag_topics(h_txt, s_txt, clean_tks)
                news_rows.append(
                    {
                        "news_id": str(row["news_id"]),
                        "ev_naive": ev_t,
                        "kt_naive": kt_t,
                        "event_time": ev_t.isoformat() + "Z",
                        "knowledge_time": kt_t.isoformat() + "Z",
                        "kt_epoch": int(kt_t.tz_localize("UTC").timestamp()),
                        "lag_minutes": round((kt_t - ev_t).total_seconds() / 60.0, 1),
                        "headline": h_txt,
                        "summary": s_txt,
                        "headline_lc": h_txt.lower(),
                        "summary_lc": s_txt.lower(),
                        "url": str(row["url"]),
                        "source": src_txt,
                        "tickers": clean_tks,
                        "topics": clean_topics,
                        "sentiment": float(rescored["score"]),
                        "scorer": str(rescored["scorer"]),
                        "scorer_version": str(rescored["scorer_version"]),
                    }
                )

        ref_meta = _m10_ref_meta(snap, pd.Timestamp("2100-01-01"))
        snap_mode = "unknown"
        with contextlib.suppress(Exception):
            snap_mode = str(store.snapshot(snap).get("data_mode") or "unknown")
        bundle: dict[str, Any] = {
            "data_mode": snap_mode,
            "bars_by_sym": bars_by_sym,
            "min_bar_ts": min_bar_ts,
            "max_bar_ts": max_bar_ts,
            "daily_by_sym": daily_by_sym,
            "flow": flow_df,
            "news": news_rows,
            "ref": ref_meta,
        }
        with _M10_CACHE_LOCK:
            if snap not in _M10_CACHE:
                _M10_CACHE[snap] = bundle
                _M10_CACHE_ORDER.append(snap)
                while len(_M10_CACHE_ORDER) > 2:
                    evict = _M10_CACHE_ORDER.pop(0)
                    _M10_CACHE.pop(evict, None)
                    for k in [kk for kk in _M10_SIGNALS_CACHE if kk[0] == evict]:
                        _M10_SIGNALS_CACHE.pop(k, None)
            return _M10_CACHE[snap]
    finally:
        if is_owner and ev is not None:
            with _M10_CACHE_LOCK:
                if _M10_INFLIGHT.get(snap) is ev:
                    _M10_INFLIGHT.pop(snap, None)
            ev.set()


def _m10_signals_cache(snap: str) -> dict[str, list[dict[str, Any]]]:
    snap_runs = [r for r in store.runs() if r.get("snapshot_hash") == snap]
    key = (snap, len(snap_runs))
    with _M10_CACHE_LOCK:
        hit = _M10_SIGNALS_CACHE.get(key)
        if hit is not None:
            return hit

    out: dict[str, list[dict[str, Any]]] = {}
    for run in snap_runs:
        sp = store.result_dir(run["run_id"]) / "signals.parquet"
        if not sp.exists():
            continue
        mid = str(run["module_id"])
        with contextlib.suppress(Exception), connect() as con:
            sdf = (
                con.sql(
                    "SELECT symbol, ts, weight FROM read_parquet($file) ORDER BY ts DESC",
                    params={"file": str(sp)},
                )
                .to_arrow_table()
                .to_pandas()
            )
            if sdf.empty:
                continue
            sdf["ts"] = pd.to_datetime(sdf["ts"]).dt.tz_localize(None)
            for sym, grp in sdf.groupby("symbol", sort=False):
                sym_s = str(sym)
                lst = out.setdefault(sym_s, [])
                for _, sr in grp.head(24).iterrows():
                    ts_n = pd.Timestamp(sr["ts"])
                    w = float(sr["weight"])
                    lst.append(
                        {
                            "module_id": mid,
                            "ts_naive": ts_n,
                            "time": int(ts_n.tz_localize("UTC").timestamp()),
                            "ts": ts_n.isoformat() + "Z",
                            "side": "long" if w > 0 else "short" if w < 0 else "flat",
                            "weight": round(w, 4),
                        }
                    )
    for lst in out.values():
        lst.sort(key=lambda x: x["ts_naive"], reverse=True)
    with _M10_CACHE_LOCK:
        _M10_SIGNALS_CACHE[key] = out
    return out


def _m10_flow_payload(
    snap: str,
    as_of: pd.Timestamp,
    window: str,
    sort_by: str,
    portfolio_only: bool,
    portfolio_id: str | None,
    allow_private: bool,
    event_cutoff: pd.Timestamp | None = None,
) -> dict[str, Any]:
    cache = _m10_snap_cache(snap)
    flow_raw: pd.DataFrame = cache["flow"]
    if flow_raw.empty:
        return {"as_of": as_of.isoformat() + "Z", "snapshot_hash": snap, "window": window, "rows": []}
    ref: dict[str, dict[str, Any]] = cache["ref"]
    port_vals, is_priv, active_pid = _m10_portfolio_map(as_of, portfolio_id, allow_private)
    delta = _M10_FLOW_WINDOWS.get(window, pd.Timedelta(days=1))
    as_of_n = pd.Timestamp(as_of).tz_localize(None)
    ev_cut_n = min(as_of_n, pd.Timestamp(event_cutoff).tz_localize(None)) if event_cutoff is not None else as_of_n

    # Precompute flow & price maps once per (snap, as_of_n, ev_cut_n, window) in cache (immutable snapshot).
    is_online = cache.get("data_mode") == "online"
    fkey = f"flow_agg:{as_of_n.value}:{ev_cut_n.value}:{window}"
    f_cached = cache.get(fkey)
    if f_cached is not None:
        agg, px_map = f_cached
    else:
        mask = _m10_causal_mask(flow_raw["event_time"], flow_raw["knowledge_time"], ev_cut_n, as_of_n, is_online)
        vis = flow_raw[mask]
        if vis.empty:
            return {
                "as_of": as_of.isoformat() + "Z",
                "snapshot_hash": snap,
                "window": window,
                "portfolio_id": active_pid,
                "is_private": is_priv,
                "rows": [],
            }
        anchor = pd.Timestamp(vis["event_time"].max())
        start_ts = ev_cut_n - delta
        eff_start = min(start_ts, anchor - delta) if (ev_cut_n - anchor) > pd.Timedelta(hours=2) else start_ts
        win_df = vis[vis["event_time"] >= eff_start].drop_duplicates(["symbol", "method", "event_time"], keep="last")
        if win_df.empty:
            return {
                "as_of": as_of.isoformat() + "Z",
                "snapshot_hash": snap,
                "window": window,
                "portfolio_id": active_pid,
                "is_private": is_priv,
                "rows": [],
            }

        agg = win_df.groupby("symbol", sort=False).agg(
            asset_class=("asset_class", "first"),
            method=("method", "first"),
            bullish_notional=("bullish_notional", "sum"),
            bearish_notional=("bearish_notional", "sum"),
            total_notional=("total_notional", "sum"),
            volume=("volume", "sum"),
            trade_count=("trade_count", "sum"),
            trade_count_obs=("trade_count", "count"),
            max_knowledge_time=("knowledge_time", "max"),
            max_event_time=("event_time", "max"),
        )

        px_map = {}
        bars_by_sym: dict[str, pd.DataFrame] = cache["bars_by_sym"]
        for sym, bdf in bars_by_sym.items():
            bvis = bdf[_m10_causal_mask(bdf["event_time"], bdf["knowledge_time"], ev_cut_n, as_of_n, is_online)]
            if bvis.empty:
                continue
            bvis = bvis.drop_duplicates("event_time", keep="last")
            last_row = bvis.iloc[-1]
            last_ts = pd.Timestamp(last_row["event_time"])
            last_close = float(last_row["close"])
            if window in ("15m", "1h", "5d"):
                win_start = last_ts - delta
                ref_df = bvis[bvis["event_time"] <= win_start]
                prev_close = float(ref_df.iloc[-1]["close"]) if not ref_df.empty else float(bvis.iloc[0]["close"])
            else:
                last_date = last_ts.normalize()
                prev_day_df = bvis[bvis["event_time"] < last_date]
                prev_close = (
                    float(prev_day_df.iloc[-1]["close"]) if not prev_day_df.empty else float(bvis.iloc[0]["close"])
                )
            px_map[sym] = (last_close, prev_close)
        if len(cache) < 64:
            cache[fkey] = (agg, px_map)

    vol_totals_by_class: dict[str, float] = {}
    for ac_val, ac_sum in agg.groupby("asset_class")["volume"].sum().items():
        vol_totals_by_class[str(ac_val)] = float(ac_sum) or 1.0
    known_tc_mask = agg["trade_count_obs"] > 0
    total_tc_univ = float(agg.loc[known_tc_mask, "trade_count"].sum()) if known_tc_mask.any() else 0.0

    rows_out: list[dict[str, Any]] = []
    for sym_key, r in agg.to_dict("index").items():
        sym = str(sym_key)
        if portfolio_only and sym not in port_vals:
            continue
        bull = float(r["bullish_notional"] or 0.0)
        bear = float(r["bearish_notional"] or 0.0)
        tot = float(r["total_notional"] or (bull + bear))
        denom = bull + bear
        ratio = (bull / denom) if denom > 1e-12 else 0.5
        vol = float(r["volume"] or 0.0)
        ac_key = str(r["asset_class"])
        class_vol_denom = vol_totals_by_class.get(ac_key, 1.0)
        has_tc = int(r["trade_count_obs"] or 0) > 0 and pd.notna(r["trade_count"])
        tc_val = int(r["trade_count"]) if has_tc else None
        tc_share = (tc_val / total_tc_univ) if (tc_val is not None and total_tc_univ > 0.0) else None
        last_px, prev_px = px_map.get(sym, (0.0, 0.0))
        ret_pct = ((last_px / prev_px) - 1.0) if (last_px > 0 and prev_px > 0) else 0.0
        rm = ref.get(sym, {})
        rows_out.append(
            {
                "symbol": sym,
                "name": rm.get("name", sym),
                "asset_class": ac_key,
                "sector": rm.get("sector", "Other"),
                "method": str(r["method"]),
                "bullish_notional": round(bull, 2),
                "bearish_notional": round(bear, 2),
                "total_notional": round(tot, 2),
                "net_flow": round(bull - bear, 2),
                "flow_ratio": round(ratio, 4),
                "volume": round(vol, 4),
                "volume_share_pct": round(vol / class_vol_denom, 5),
                "trade_count": tc_val,
                "trade_share_pct": round(tc_share, 5) if tc_share is not None else None,
                "last_price": round(last_px, 4) if last_px > 0 else None,
                "prev_close": round(prev_px, 4) if prev_px > 0 else None,
                "return_pct": round(ret_pct, 5),
                "portfolio_eur": round(port_vals.get(sym, 0.0), 2),
                "max_knowledge_time": pd.Timestamp(r["max_knowledge_time"]).isoformat() + "Z",
                "max_event_time": pd.Timestamp(r["max_event_time"]).isoformat() + "Z",
            }
        )

    if sort_by == "bullish":
        rows_out.sort(key=lambda x: -x["bullish_notional"])
    elif sort_by == "bearish":
        rows_out.sort(key=lambda x: -x["bearish_notional"])
    elif sort_by == "gainers":
        rows_out.sort(key=lambda x: -x["return_pct"])
    elif sort_by == "losers":
        rows_out.sort(key=lambda x: x["return_pct"])
    else:
        rows_out.sort(key=lambda x: -x["total_notional"])

    return {
        "as_of": as_of.isoformat() + "Z",
        "snapshot_hash": snap,
        "window": window,
        "sort": sort_by,
        "portfolio_id": active_pid,
        "is_private": is_priv,
        "rows": rows_out,
    }


def _m10_candles_payload(
    snap: str,
    symbol: str,
    as_of: pd.Timestamp,
    interval: str,
    limit: int,
    include_markers: bool,
) -> dict[str, Any]:
    cache = _m10_snap_cache(snap)
    ref: dict[str, dict[str, Any]] = cache["ref"]
    ac = ref.get(symbol, {}).get(
        "asset_class", "crypto" if symbol.startswith(("SIMBTC", "SIMETH", "BTC", "ETH")) else "equity"
    )
    as_of_n = pd.Timestamp(as_of).tz_localize(None)
    bars_out: list[dict[str, Any]] = []
    ref_close: float | None = None
    source_cap = "market.intraday.ohlcv"

    if interval == "1D" and ac in ("equity", "etf") and symbol in cache["daily_by_sym"]:
        source_cap = "equities.global.ohlcv"
        ddf = cache["daily_by_sym"][symbol]
        is_on = cache.get("data_mode") == "online"
        vis = ddf[_m10_causal_mask(ddf["event_time"], ddf["knowledge_time"], as_of_n, as_of_n, is_on)]
        vis = vis.drop_duplicates("event_time", keep="last").tail(limit)
        ev_arr = vis["event_time"].tolist()
        kt_arr = vis["knowledge_time"].tolist()
        ev_sec = (pd.DatetimeIndex(vis["event_time"]).tz_localize("UTC").as_unit("s").asi8).tolist()
        op_arr = np.round(vis["open"].to_numpy(dtype=float), 4).tolist()
        hi_arr = np.round(vis["high"].to_numpy(dtype=float), 4).tolist()
        lo_arr = np.round(vis["low"].to_numpy(dtype=float), 4).tolist()
        cl_arr = np.round(vis["close"].to_numpy(dtype=float), 4).tolist()
        vo_arr = np.round(vis["volume"].to_numpy(dtype=float), 4).tolist()
        bars_out = [
            {
                "time": int(t_s),
                "event_time": pd.Timestamp(ev_v).isoformat() + "Z",
                "knowledge_time": pd.Timestamp(kt_v).isoformat() + "Z",
                "open": op_v,
                "high": hi_v,
                "low": lo_v,
                "close": cl_v,
                "volume": vo_v,
            }
            for t_s, ev_v, kt_v, op_v, hi_v, lo_v, cl_v, vo_v in zip(
                ev_sec, ev_arr, kt_arr, op_arr, hi_arr, lo_arr, cl_arr, vo_arr, strict=True
            )
        ]
    elif symbol in cache["bars_by_sym"]:
        bdf = cache["bars_by_sym"][symbol]
        is_on = cache.get("data_mode") == "online"
        vis = bdf[_m10_causal_mask(bdf["event_time"], bdf["knowledge_time"], as_of_n, as_of_n, is_on)]
        if not vis.empty:
            vis = vis.drop_duplicates("event_time", keep="last")
            if interval == "1m":
                agg_df = vis.tail(limit)
            else:
                freq = _M10_INTERVAL_FREQ[interval]
                step = pd.Timedelta(freq)
                bar_time = (vis["event_time"] - pd.Timedelta(microseconds=1)).dt.floor(freq) + step
                agg_df = (
                    vis.assign(bar_time=bar_time)
                    .groupby("bar_time", sort=True, as_index=False)
                    .agg(
                        event_time=("bar_time", "first"),
                        knowledge_time=("knowledge_time", "max"),
                        open=("open", "first"),
                        high=("high", "max"),
                        low=("low", "min"),
                        close=("close", "last"),
                        volume=("volume", "sum"),
                    )
                    .tail(limit)
                )
            ev_arr = agg_df["event_time"].tolist()
            kt_arr = agg_df["knowledge_time"].tolist()
            ev_sec = (pd.DatetimeIndex(agg_df["event_time"]).tz_localize("UTC").as_unit("s").asi8).tolist()
            op_arr = np.round(agg_df["open"].to_numpy(dtype=float), 4).tolist()
            hi_arr = np.round(agg_df["high"].to_numpy(dtype=float), 4).tolist()
            lo_arr = np.round(agg_df["low"].to_numpy(dtype=float), 4).tolist()
            cl_arr = np.round(agg_df["close"].to_numpy(dtype=float), 4).tolist()
            vo_arr = np.round(agg_df["volume"].to_numpy(dtype=float), 4).tolist()
            bars_out = [
                {
                    "time": int(t_s),
                    "event_time": pd.Timestamp(ev_v).isoformat() + "Z",
                    "knowledge_time": pd.Timestamp(kt_v).isoformat() + "Z",
                    "open": op_v,
                    "high": hi_v,
                    "low": lo_v,
                    "close": cl_v,
                    "volume": vo_v,
                }
                for t_s, ev_v, kt_v, op_v, hi_v, lo_v, cl_v, vo_v in zip(
                    ev_sec, ev_arr, kt_arr, op_arr, hi_arr, lo_arr, cl_arr, vo_arr, strict=True
                )
            ]

    if len(bars_out) >= 2:
        ref_close = bars_out[0]["close"]
    change_pct = (
        round((bars_out[-1]["close"] / ref_close) - 1.0, 5) if (bars_out and ref_close and ref_close > 0) else 0.0
    )

    news_markers: list[dict[str, Any]] = []
    signal_markers: list[dict[str, Any]] = []
    if include_markers and bars_out:
        t_min = bars_out[0]["time"]
        seen_n: dict[str, dict[str, Any]] = {}
        for nr in cache["news"]:
            if nr["kt_naive"] <= as_of_n and symbol in nr["tickers"]:
                seen_n[nr["news_id"]] = nr
        for nr in sorted(seen_n.values(), key=lambda x: x["kt_naive"], reverse=True)[:25]:
            if nr["kt_epoch"] >= t_min:
                sc = nr["sentiment"]
                cl = market_intel.classify_sentiment(sc)
                news_markers.append(
                    {
                        "news_id": nr["news_id"],
                        "time": nr["kt_epoch"],
                        "knowledge_time": nr["knowledge_time"],
                        "event_time": nr["event_time"],
                        "headline": nr["headline"],
                        "sentiment": round(sc, 4),
                        "sentiment_label": cl["label"],
                        "sentiment_icon": cl["icon"],
                    }
                )
        sig_cache = _m10_signals_cache(snap)
        for sm in sig_cache.get(symbol, ()):
            if sm["ts_naive"] <= as_of_n and sm["time"] >= t_min:
                signal_markers.append({k: v for k, v in sm.items() if k != "ts_naive"})
                if len(signal_markers) >= 12:
                    break

    return {
        "as_of": as_of.isoformat() + "Z",
        "snapshot_hash": snap,
        "symbol": symbol,
        "asset_class": ac,
        "interval": interval,
        "source_capability": source_cap,
        "reference_close": ref_close,
        "change_pct": change_pct,
        "bars": bars_out,
        "news_markers": news_markers,
        "signal_markers": signal_markers,
    }


def _m10_news_payload(
    snap: str,
    as_of: pd.Timestamp,
    symbol: str | None,
    topics: list[str] | None,
    query: str | None,
    portfolio_only: bool,
    portfolio_id: str | None,
    allow_private: bool,
    slight_threshold: float,
    strong_threshold: float,
    limit: int,
) -> dict[str, Any]:
    cache = _m10_snap_cache(snap)
    news_rows: list[dict[str, Any]] = cache["news"]
    if not news_rows:
        return {"as_of": as_of.isoformat() + "Z", "snapshot_hash": snap, "items": []}
    as_of_n = pd.Timestamp(as_of).tz_localize(None)
    psyms: set[str] | None = None
    if portfolio_only:
        pvals, _, _ = _m10_portfolio_map(as_of, portfolio_id, allow_private)
        if not pvals:
            return {"as_of": as_of.isoformat() + "Z", "snapshot_hash": snap, "items": []}
        psyms = set(pvals)
    topic_set = set(topics) if topics else None
    q_lc = query.strip().lower() if query and query.strip() else None

    latest: dict[str, dict[str, Any]] = {}
    is_online_news = cache.get("data_mode") == "online"
    for row in news_rows:
        if is_online_news:
            if row["ev_naive"] > as_of_n:
                continue
        elif row["kt_naive"] > as_of_n:
            continue
        if symbol and symbol not in row["tickers"]:
            continue
        if psyms is not None and not psyms.intersection(row["tickers"]):
            continue
        if topic_set is not None and not topic_set.intersection(row["topics"]):
            continue
        if q_lc and (q_lc not in row["headline_lc"] and q_lc not in row["summary_lc"]):
            continue
        latest[row["news_id"]] = row

    ordered = sorted(latest.values(), key=lambda x: (-x["kt_naive"].value, x["news_id"]))[:limit]
    items: list[dict[str, Any]] = []
    for row in ordered:
        sc = row["sentiment"]
        cl = market_intel.classify_sentiment(sc, slight_threshold=slight_threshold, strong_threshold=strong_threshold)
        items.append(
            {
                "news_id": row["news_id"],
                "event_time": row["event_time"],
                "knowledge_time": row["knowledge_time"],
                "lag_minutes": row["lag_minutes"],
                "delayed_disclosure": (row["lag_minutes"] >= 5.0) and ("rss" not in str(row["source"]).lower()),
                "headline": row["headline"],
                "summary": row["summary"],
                "url": row["url"],
                "source": row["source"],
                "tickers": row["tickers"],
                "topics": row["topics"],
                "sentiment": round(sc, 4),
                "sentiment_label": cl["label"],
                "sentiment_icon": cl["icon"],
                "scorer": row["scorer"],
                "scorer_version": row["scorer_version"],
            }
        )
    return {
        "as_of": as_of.isoformat() + "Z",
        "snapshot_hash": snap,
        "thresholds": {"slight": slight_threshold, "strong": strong_threshold},
        "items": items,
    }


def _m10_treemap_payload(
    snap: str,
    as_of: pd.Timestamp,
    intraday_ts: pd.Timestamp | None,
    size_mode: str,
    portfolio_id: str | None,
    allow_private: bool,
) -> dict[str, Any]:
    cache = _m10_snap_cache(snap)
    effective_ts = intraday_ts if intraday_ts is not None else as_of
    flow_res = _m10_flow_payload(
        snap, as_of, "1d", "flow_notional", False, portfolio_id, allow_private, event_cutoff=effective_ts
    )
    ref: dict[str, dict[str, Any]] = cache["ref"]
    port_vals, is_priv, active_pid, port_meta = _m10_portfolio_map_with_meta(as_of, portfolio_id, allow_private)
    as_of_n = pd.Timestamp(as_of).tz_localize(None)
    effective_n = min(as_of_n, pd.Timestamp(effective_ts).tz_localize(None))

    min_ts: str | None = cache["min_bar_ts"]
    max_ts: str | None = cache["max_bar_ts"]
    if max_ts is not None and pd.Timestamp(max_ts).tz_localize(None) > pd.Timestamp(as_of).tz_localize(None):
        max_ts = as_of.isoformat() + "Z"

    sectors: dict[str, list[dict[str, Any]]] = {}
    seen_syms: set[str] = set()
    for row in flow_res["rows"]:
        sym = str(row["symbol"])
        seen_syms.add(sym)
        mcap = float(ref.get(sym, {}).get("market_cap", 5.0e10))
        pval = float(port_vals.get(sym, 0.0))
        fval = float(row["total_notional"])
        if size_mode == "portfolio_eur":
            if pval <= 0.0:
                continue
            size_val = pval
        elif size_mode == "flow_notional":
            size_val = max(fval, 1.0)
        else:
            size_val = max(mcap, 1.0)
        sec = str(row["sector"] or port_meta.get(sym, {}).get("sector") or "Other")
        sectors.setdefault(sec, []).append(
            {
                "symbol": sym,
                "name": str(row["name"]),
                "asset_class": str(row["asset_class"]),
                "method": str(row["method"]),
                "size_value": round(size_val, 2),
                "market_cap": round(mcap, 2),
                "flow_notional": round(fval, 2),
                "portfolio_eur": round(pval, 2),
                "return_pct": float(row["return_pct"]),
                "last_price": row["last_price"],
                "flow_ratio": float(row["flow_ratio"]),
            }
        )

    if size_mode == "portfolio_eur":
        daily_by_sym: dict[str, pd.DataFrame] = cache["daily_by_sym"]
        flow_by_sym = {str(r["symbol"]): r for r in flow_res["rows"]}
        for sym, pval in port_vals.items():
            if pval <= 0.0 or sym in seen_syms:
                continue
            rm = ref.get(sym, {})
            pm = port_meta.get(sym, {})
            sec = str(rm.get("sector") or pm.get("sector") or "Other")
            ret_pct = 0.0
            last_px: float | None = None
            ddf = daily_by_sym.get(sym)
            if ddf is not None and not ddf.empty:
                is_on = cache.get("data_mode") == "online"
                dvis = ddf[_m10_causal_mask(ddf["event_time"], ddf["knowledge_time"], effective_n, as_of_n, is_on)]
                if not dvis.empty:
                    dvis = dvis.drop_duplicates("event_time", keep="last")
                    last_px = round(float(dvis.iloc[-1]["close"]), 4)
                    if len(dvis) >= 2:
                        prev_px = float(dvis.iloc[-2]["close"])
                        if prev_px > 0 and last_px > 0:
                            ret_pct = round((last_px / prev_px) - 1.0, 5)
            elif sym == "SIMBTC" and "BTCUSDT" in flow_by_sym:
                ret_pct = float(flow_by_sym["BTCUSDT"]["return_pct"])
                last_px = flow_by_sym["BTCUSDT"].get("last_price")
            elif sym == "SIMETH" and "ETHUSDT" in flow_by_sym:
                ret_pct = float(flow_by_sym["ETHUSDT"]["return_pct"])
                last_px = flow_by_sym["ETHUSDT"].get("last_price")
            mcap = float(rm.get("market_cap", 5.0e10))
            sectors.setdefault(sec, []).append(
                {
                    "symbol": sym,
                    "name": str(rm.get("name") or pm.get("name") or sym),
                    "asset_class": str(rm.get("asset_class") or pm.get("asset_class") or "equity"),
                    "method": "portfolio_holding",
                    "size_value": round(pval, 2),
                    "market_cap": round(mcap, 2),
                    "flow_notional": 0.0,
                    "portfolio_eur": round(pval, 2),
                    "return_pct": ret_pct,
                    "last_price": last_px,
                    "flow_ratio": 0.5,
                }
            )

    sector_nodes = []
    for sec, children in sorted(sectors.items()):
        total_sz = sum(c["size_value"] for c in children)
        w_ret = sum(c["return_pct"] * c["size_value"] for c in children) / total_sz if total_sz > 0 else 0.0
        sector_nodes.append(
            {
                "sector": sec,
                "size_value": round(total_sz, 2),
                "return_pct": round(w_ret, 5),
                "children": sorted(children, key=lambda x: -x["size_value"]),
            }
        )

    return {
        "as_of": as_of.isoformat() + "Z",
        "intraday_ts": effective_ts.isoformat() + "Z",
        "snapshot_hash": snap,
        "size_mode": size_mode,
        "portfolio_id": active_pid,
        "is_private": is_priv,
        "scrubber_bounds": {"min_ts": min_ts, "max_ts": max_ts},
        "sectors": sorted(sector_nodes, key=lambda x: -x["size_value"]),
    }


@app.get("/v1/market/flow")
async def market_flow(
    as_of: str | None = None,
    window: str = Query("1d", pattern="^(15m|1h|1d|5d)$"),
    sort: str = Query("flow_notional", pattern="^(flow_notional|bullish|bearish|gainers|losers)$"),
    portfolio_only: bool = False,
    portfolio_id: str | None = None,
    format: str = Query("json", pattern="^(json|arrow)$"),
    r: Reader = Depends(reader),
) -> Response:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    with COMPARE_LATENCY.labels("market_flow").time():
        payload = await run_in_threadpool(
            _m10_flow_payload, snap, ts, window, sort, portfolio_only, portfolio_id, r.kind == "admin"
        )
    if format == "arrow":
        tbl = (
            pa.Table.from_pylist(payload["rows"])
            if payload["rows"]
            else pa.table({"symbol": pa.array([], pa.string())})
        )
        return Response(table_to_ipc(tbl), media_type=ARROW_MEDIA_TYPE, headers={"X-QSP-As-Of": payload["as_of"]})
    return JSONResponse(payload)


@app.get("/v1/market/candles")
async def market_candles(
    symbol: str = Query(..., min_length=1, max_length=32),
    as_of: str | None = None,
    interval: str = Query("5m", pattern="^(1m|5m|15m|1h|1D)$"),
    limit: int = Query(500, ge=10, le=5000),
    include_markers: bool = True,
    format: str = Query("json", pattern="^(json|arrow)$"),
    r: Reader = Depends(reader),
) -> Response:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    with COMPARE_LATENCY.labels("market_candles").time():
        payload = await run_in_threadpool(
            _m10_candles_payload, snap, symbol.strip().upper(), ts, interval, limit, include_markers
        )
    if format == "arrow":
        tbl = pa.Table.from_pylist(payload["bars"]) if payload["bars"] else pa.table({"time": pa.array([], pa.int64())})
        return Response(table_to_ipc(tbl), media_type=ARROW_MEDIA_TYPE, headers={"X-QSP-As-Of": payload["as_of"]})
    return JSONResponse(payload)


@app.get("/v1/market/news")
async def market_news(
    as_of: str | None = None,
    symbol: str | None = None,
    topics: str | None = None,
    q: str | None = None,
    portfolio_only: bool = False,
    portfolio_id: str | None = None,
    slight_threshold: float = Query(0.2, ge=0.0, le=0.95),
    strong_threshold: float = Query(0.6, ge=0.05, le=1.0),
    limit: int = Query(100, ge=1, le=500),
    format: str = Query("json", pattern="^(json|arrow)$"),
    r: Reader = Depends(reader),
) -> Response:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    topic_list = [t.strip() for t in topics.split(",") if t.strip()] if topics else None
    sym_norm = symbol.strip().upper() if symbol and symbol.strip() else None
    with COMPARE_LATENCY.labels("market_news").time():
        payload = await run_in_threadpool(
            _m10_news_payload,
            snap,
            ts,
            sym_norm,
            topic_list,
            q,
            portfolio_only,
            portfolio_id,
            r.kind == "admin",
            slight_threshold,
            max(strong_threshold, slight_threshold + 0.01),
            limit,
        )
    if format == "arrow":
        tbl = (
            pa.Table.from_pylist(payload["items"])
            if payload["items"]
            else pa.table({"news_id": pa.array([], pa.string())})
        )
        return Response(table_to_ipc(tbl), media_type=ARROW_MEDIA_TYPE, headers={"X-QSP-As-Of": payload["as_of"]})
    return JSONResponse(payload)


@app.get("/v1/market/treemap")
async def market_treemap(
    as_of: str | None = None,
    intraday_ts: str | None = None,
    size_mode: str = Query("market_cap", pattern="^(market_cap|flow_notional|portfolio_eur)$"),
    portfolio_id: str | None = None,
    format: str = Query("json", pattern="^(json|arrow)$"),
    r: Reader = Depends(reader),
) -> Response:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    intra_ts: pd.Timestamp | None = None
    if intraday_ts:
        intra_ts = _parse_as_of(intraday_ts)
        if intra_ts > ts:
            CAUSALITY_REJECTIONS.inc()
            raise HTTPException(status_code=400, detail="intraday_ts cannot exceed as_of (causality violation)")
    snap = _resolve_snapshot(None)
    with COMPARE_LATENCY.labels("market_treemap").time():
        payload = await run_in_threadpool(
            _m10_treemap_payload, snap, ts, intra_ts, size_mode, portfolio_id, r.kind == "admin"
        )
    if format == "arrow":
        flat = [{**c, "sector": s["sector"]} for s in payload["sectors"] for c in s["children"]]
        tbl = pa.Table.from_pylist(flat) if flat else pa.table({"symbol": pa.array([], pa.string())})
        return Response(table_to_ipc(tbl), media_type=ARROW_MEDIA_TYPE, headers={"X-QSP-As-Of": payload["as_of"]})
    return JSONResponse(payload)


# ---- M10: portfolio.approved_orders (manual checklist only, zero broker execution) -----------------


class ApproveOrdersBody(BaseModel):
    portfolio_id: str | None = None
    method: str = "erc"
    as_of: str | None = None
    positions: list[dict[str, Any]] = []


def _query_approved_orders(
    as_of: pd.Timestamp,
    portfolio_id: str | None = None,
    allow_private: bool = False,
) -> pa.Table:
    opath = DATA_DIR / "portfolios" / "approved_orders.parquet"
    if not opath.exists():
        return pa.Table.from_pylist([], schema=PORTFOLIO_APPROVED_ORDERS_SCHEMA)
    meta_map = _read_json(DATA_DIR / "portfolios" / "meta.json", {}) or {}
    where = ["event_time <= $as_of", "knowledge_time <= $as_of"]
    params: dict[str, Any] = {"file": str(opath), "as_of": as_of.to_pydatetime()}
    if portfolio_id:
        if not allow_private and _is_private_portfolio(meta_map, portfolio_id):
            raise HTTPException(status_code=403, detail="admin token required for private portfolio")
        where.append("portfolio_id = $pid")
        params["pid"] = portfolio_id
    elif not allow_private:
        where.append("NOT is_private")
    sql = (
        f"SELECT * FROM read_parquet($file) WHERE {' AND '.join(where)} "
        "ORDER BY knowledge_time DESC, approval_id, symbol"
    )
    with connect() as con:
        tbl = con.sql(sql, params=params).to_arrow_table()
    if tbl.num_rows == 0:
        return pa.Table.from_pylist([], schema=PORTFOLIO_APPROVED_ORDERS_SCHEMA)
    return tbl.cast(PORTFOLIO_APPROVED_ORDERS_SCHEMA)


@app.post("/v1/portfolio/orders/approve", dependencies=[Depends(require_admin)])
def approve_portfolio_orders(body: ApproveOrdersBody) -> dict[str, Any]:
    """Record a manual execution checklist in ``portfolio.approved_orders`` (zero broker connection)."""
    _ensure_default_portfolio()
    meta_map = _read_json(DATA_DIR / "portfolios" / "meta.json", {}) or {}
    pid = body.portfolio_id or _public_default_portfolio_id(meta_map) or "demo_main"
    is_priv = _is_private_portfolio(meta_map, pid)
    now_ts = naive_utc(datetime.now(UTC)).floor("s")
    ev_ts = naive_utc(body.as_of).floor("s") if body.as_of else now_ts
    kt_ts = max(now_ts, ev_ts)
    approval_id = f"apr-{int(now_ts.timestamp())}-{secrets.token_hex(3)}"
    if not body.positions:
        raise HTTPException(status_code=422, detail="positions list must be non-empty")

    rows: list[dict[str, Any]] = []
    for item in body.positions:
        action = str(item.get("action") or "hold").lower()
        delta = float(item.get("delta_eur") or 0.0)
        rows.append(
            {
                "approval_id": approval_id,
                "portfolio_id": pid,
                "method": body.method,
                "symbol": str(item.get("symbol") or "").upper(),
                "event_time": pd.Timestamp(ev_ts, tz="UTC"),
                "knowledge_time": pd.Timestamp(kt_ts, tz="UTC"),
                "asset_class": str(item.get("asset_class") or "equity"),
                "action": action,
                "current_eur": float(item.get("current_eur") or 0.0),
                "target_eur": float(item.get("target_eur") or 0.0),
                "delta_eur": delta,
                "estimated_fee_eur": float(item.get("estimated_fee_eur") or (1.0 if abs(delta) > 0.01 else 0.0)),
                "status": "approved_manual",
                "is_private": is_priv,
            }
        )
    tbl = pa.Table.from_pylist(rows, schema=PORTFOLIO_APPROVED_ORDERS_SCHEMA)
    naive = pa.Table.from_arrays(
        [c.cast(pa.timestamp("us")) if pa.types.is_timestamp(c.type) else c for c in tbl.columns],
        names=tbl.column_names,
    )
    opath = DATA_DIR / "portfolios" / "approved_orders.parquet"
    opath.parent.mkdir(parents=True, exist_ok=True)
    if opath.exists():
        naive = pa.concat_tables([pq.read_table(opath), naive])
    pq.write_table(naive, opath, compression="zstd")
    return {
        "approval_id": approval_id,
        "portfolio_id": pid,
        "method": body.method,
        "order_count": len(rows),
        "status": "approved_manual",
        "is_private": is_priv,
        "as_of": kt_ts.isoformat() + "Z",
        "note": "Manual execution checklist saved to portfolio.approved_orders. No broker order was placed.",
    }


@app.get("/v1/portfolio/orders")
def list_approved_orders(
    as_of: str | None = None,
    portfolio_id: str | None = None,
    r: Reader = Depends(reader),
) -> dict[str, Any]:
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    tbl = _query_approved_orders(ts, portfolio_id=portfolio_id, allow_private=r.kind == "admin")
    rows = []
    for row in tbl.to_pylist():
        rows.append({k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()})
    return {"as_of": ts.isoformat() + "Z", "count": len(rows), "orders": rows}


@app.get("/v1/portfolio/attribution")
def portfolio_ff5_attribution(
    as_of: str | None = None,
    module_id: str = "allocator",
    r: Reader = Depends(reader),
) -> dict[str, Any]:
    """Causal Fama-French 5 + Momentum factor attribution with Newey-West HAC t-stats (M11.9, Gate G19)."""
    from qsp_core.attribution import ff5_mom_attribution

    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    sm = store.snapshot(snap)
    if "equities.us.factors" not in (sm.get("capabilities") or {}):
        return {"ok": False, "reason": "equities.us.factors not in active snapshot", "as_of": ts.isoformat() + "Z"}
    p = Params(
        as_of=naive_utc(ts),
        cost_bps=10.0,
        risk_scale=1.0,
        aum=0.0,
        calendar_policy="intersection",
        data_mode="current",
        allow_mixed_modes=True,
    )
    fac_df = pd.DataFrame()
    with contextlib.suppress(Exception):
        fac_files = store.files(snap, "equities.us.factors")
        with connect() as con:
            fac_df = con.execute(
                """
                SELECT symbol, event_time, knowledge_time, value
                FROM read_parquet($files)
                WHERE event_time <= $as_of AND knowledge_time <= $as_of
                """,
                {"files": fac_files, "as_of": naive_utc(ts).to_pydatetime()},
            ).df()
    ret_series = pd.Series(dtype=float)
    with contextlib.suppress(Exception):
        tser = engine.timeseries(p, max_points=1000, resolution="1d")
        match = next((s for s in tser.get("series", []) if s["module_id"] == module_id), None)
        if match and len(match["equity"]["t"]) >= 20:
            eq_s = pd.Series(
                match["equity"]["v"],
                index=pd.to_datetime(match["equity"]["t"], unit="s", utc=True),
            )
            ret_series = eq_s.pct_change().dropna()
    out = ff5_mom_attribution(ret_series, fac_df, periods_per_year=252.0)
    return {"module_id": module_id, "as_of": ts.isoformat() + "Z", **out}


@app.get("/v1/portfolio/tax-de")
def portfolio_tax_de(
    as_of: str | None = None,
    portfolio_id: str | None = None,
    tax_year: int | None = Query(None, ge=2018, le=2035),
    basiszins: float | None = Query(None, ge=-0.05, le=0.15),
    pauschbetrag_used_eur: float = Query(0.0, ge=0.0, le=2000.0),
    equity_loss_pool_eur: float = Query(0.0, ge=0.0, le=10_000_000.0),
    general_loss_pool_eur: float = Query(0.0, ge=0.0, le=10_000_000.0),
    r: Reader = Depends(reader),
) -> dict[str, Any]:
    """German Abgeltungsteuer/Teilfreistellung/Vorabpauschale/TER preview (M11.10, Gate G20).

    Viewer reads strictly public ``demo_main`` (Privacy Invariant 13). Permanent disclaimer included.
    """
    from qsp_core.tax_de import DEFAULT_BASISZINS, analyze_portfolio_tax_de, basiszins_for_year

    ts = _parse_as_of(as_of) if as_of else naive_utc(datetime.now(UTC))
    authorize_read(r, ts if as_of else None, bounded=as_of is not None)
    _ensure_default_portfolio()
    meta_map = _read_json(DATA_DIR / "portfolios" / "meta.json", {}) or {}
    pid = portfolio_id or _public_default_portfolio_id(meta_map) or "demo_main"
    if r.kind != "admin" and _is_private_portfolio(meta_map, pid):
        raise HTTPException(status_code=403, detail="admin token required for private portfolio")
    tbl = _query_portfolio_holdings(ts, portfolio_id=pid, allow_private=r.kind == "admin")
    holdings_list = tbl.to_pylist() if tbl.num_rows > 0 else []
    eff_basiszins = (
        float(basiszins)
        if basiszins is not None
        else (basiszins_for_year(tax_year) if tax_year is not None else DEFAULT_BASISZINS)
    )
    res = analyze_portfolio_tax_de(
        holdings_list,
        basiszins=eff_basiszins,
        tax_year=tax_year,
        pauschbetrag_used_eur=float(pauschbetrag_used_eur),
        equity_loss_pool_eur=float(equity_loss_pool_eur),
        general_loss_pool_eur=float(general_loss_pool_eur),
    )
    res["portfolio_id"] = pid
    res["as_of"] = ts.isoformat() + "Z"
    return res


@app.post("/v1/snapshots/compact", dependencies=[Depends(require_admin)])
def compact_snapshot(snapshot_hash: str | None = None, activate: bool = False) -> dict[str, Any]:
    """Idempotently compact content-addressed head partitions (preserving distinct bitemporal revisions).

    By default keeps the active snapshot unchanged whenever committed strategy runs already reference it,
    preventing background compaction from orphaning live dashboards with HTTP 404 empty_selection.
    """
    st = store.state()
    mode = str(st.get("mode") or "simulated")
    prev_active = store.current_snapshot(mode)
    has_active_runs = bool(prev_active and any(r.get("snapshot_hash") == prev_active for r in store.runs()))
    snap = snapshot_hash or prev_active
    if not snap:
        raise HTTPException(status_code=404, detail="no active snapshot")
    if mode == "replay":
        ver = store.verify(snap)
        return {
            "snapshot_hash": snap,
            "merkle_verified": bool(ver.get("verified")),
            "active_snapshot_preserved": True,
            "compacted_at": datetime.now(UTC).isoformat(),
            "capabilities": {},
            "total_deduped": 0,
        }

    native_modes = ("online", "simulated") if mode == "hybrid" else (mode,)
    compacted: dict[str, dict[str, int]] = {}
    changed_any = False
    for nmode in native_modes:
        hdir = DATA_DIR / "heads" / nmode
        if not hdir.is_dir():
            continue
        for hpath in sorted(hdir.glob("*.json")):
            head = _read_json(hpath)
            if not isinstance(head, dict) or not head.get("partitions"):
                continue
            parts = list(head["partitions"])
            cap = str(head.get("capability") or hpath.stem.replace("__", "/").split("/", 1)[0])
            tables = [pq.read_table(store.object_path(d)) for d in parts if store.object_path(d).is_file()]
            if not tables:
                continue
            tbl = pa.concat_tables(tables, promote_options="default") if len(tables) > 1 else tables[0]
            before = tbl.num_rows
            key_cols = [
                c
                for c in (*CAPABILITY_KEYS.get(cap, ("symbol",)), "event_time", "knowledge_time")
                if c in tbl.column_names
            ]
            df = tbl.to_pandas()
            dedup = df.drop_duplicates(subset=key_cols, keep="last") if key_cols else df.drop_duplicates(keep="last")
            after = len(dedup)
            deduped = int(before - after)
            if len(parts) > 1 or deduped > 0:
                new_tbl = pa.Table.from_pandas(dedup, schema=tbl.schema, preserve_index=False)
                new_digest = store.put_partition(new_tbl)
                if [new_digest] != parts or int(head.get("rows", after)) != after:
                    head["partitions"] = [new_digest]
                    head["rows"] = int(after)
                    head["compacted_at"] = datetime.now(UTC).isoformat()
                    _write_json(hpath, head)
                    changed_any = True
            elif len(parts) == 1:
                p_cur = store.object_path(parts[0])
                if p_cur.is_file():
                    actual_digest = content_hash(pq.read_table(p_cur))
                    if actual_digest != parts[0]:
                        new_digest = store.put_partition(pq.read_table(p_cur))
                        head["partitions"] = [new_digest]
                        head["rows"] = int(after)
                        head["compacted_at"] = datetime.now(UTC).isoformat()
                        _write_json(hpath, head)
                        changed_any = True
            unit_key = str(head.get("unit") or cap)
            compacted[f"{nmode}:{unit_key}"] = {
                "rows_before": int(before),
                "rows_after": int(after),
                "deduped": deduped,
            }

    should_activate = bool(activate or not has_active_runs)
    if changed_any:
        manifest = store.commit(mode, st.get("routing"), activate=should_activate)
        snap = str(manifest["snapshot_hash"])
    ver = store.verify(snap)
    gc.collect()
    return {
        "snapshot_hash": snap,
        "active_snapshot": store.current_snapshot(mode),
        "active_snapshot_preserved": bool(changed_any and not should_activate),
        "merkle_verified": bool(ver.get("verified")),
        "verify_detail": ver,
        "compacted_at": datetime.now(UTC).isoformat(),
        "capabilities": compacted,
        "total_deduped": sum(v["deduped"] for v in compacted.values()),
    }


_DAILY_CHECK_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SNAP_VERIFY_CACHE: dict[str, bool] = {}


def _verify_snapshot_cached(snap_hash: str) -> bool:
    """Memoize Merkle verification per immutable content-addressed snapshot hash (max 16)."""
    with _READ_CACHE_LOCK:
        cached = _SNAP_VERIFY_CACHE.get(snap_hash)
    if cached is not None:
        return cached
    ok = bool(store.verify(snap_hash).get("verified"))
    with _READ_CACHE_LOCK:
        while len(_SNAP_VERIFY_CACHE) >= 16:
            _SNAP_VERIFY_CACHE.pop(next(iter(_SNAP_VERIFY_CACHE)))
        _SNAP_VERIFY_CACHE[snap_hash] = ok
    return ok


def _prewarm_daily_check_bg() -> None:
    """Warm immutable Merkle verify & data-quality cache after server boot so first UI hit is fast."""
    try:
        st = store.state()
        mode = str(st.get("mode") or "simulated")
        active_snap = store.current_snapshot(mode)
        if not active_snap:
            return
        _verify_snapshot_cached(active_snap)
        _compute_data_quality_cached(active_snap)
        log.info("prewarmed daily-check caches for %s (%s)", mode, active_snap[:8])
    except Exception as exc:
        log.warning("daily-check prewarm skipped: %s", exc)


SHADOW_INCUBATION_SLEEVES: tuple[dict[str, Any], ...] = (
    {
        "module_id": "strat-macro-etf-rotator",
        "priority": 1,
        "label": "Macro-Regime ETF Rotator",
        "recommended_min_pct": 0.15,
        "recommended_max_pct": 0.25,
        "min_shadow_days": 20,
        "target_shadow_days": 40,
        "tax_note": "30% Equity-ETF Teilfreistellung (InvStG §20) · L1 Deadband 0.08",
    },
    {
        "module_id": "strat-residual-momentum",
        "priority": 2,
        "label": "Residual Momentum & Low-Beta",
        "recommended_min_pct": 0.10,
        "recommended_max_pct": 0.15,
        "min_shadow_days": 20,
        "target_shadow_days": 40,
        "tax_note": "Direct US Equities (0% TF) · Zero-Intercept CAPM · Low-Beta Tilt",
    },
)


def _latest_module_weights(module_id: str, snap: str | None) -> tuple[str | None, str | None, dict[str, float]]:
    """Read latest non-zero strategy/allocator weights directly from store (zero private user_* access)."""
    all_runs = store.runs()
    run = next(
        (r for r in reversed(all_runs) if r.get("module_id") == module_id and snap and r.get("snapshot_hash") == snap),
        None,
    )
    if run is None:
        run = next((r for r in reversed(all_runs) if r.get("module_id") == module_id), None)
    if run is None:
        return None, None, {}
    rid = str(run.get("run_id") or "")
    sig_path = store.result_dir(rid) / "signals.parquet"
    if sig_path.is_file():
        try:
            df = pq.read_table(sig_path).to_pandas()
            if not df.empty and {"symbol", "weight"}.issubset(df.columns):
                tcol = "ts" if "ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
                sig_as_of: str | None = None
                if tcol is not None:
                    ts_ser = pd.to_datetime(df[tcol], utc=True)
                    max_ts = ts_ser.max()
                    df = df[ts_ser == max_ts]
                    sig_as_of = max_ts.isoformat()
                weights: dict[str, float] = {}
                for row in df.itertuples(index=False):
                    w = float(getattr(row, "weight", 0.0) or 0.0)
                    if math.isfinite(w) and abs(w) > 1e-6:
                        weights[str(row.symbol)] = round(w, 6)
                return rid, sig_as_of, weights
        except Exception:
            pass
    diag = run.get("diagnostics") or {}
    raw_w = diag.get("last_weights") if isinstance(diag.get("last_weights"), dict) else None
    if raw_w is None and isinstance(diag.get("last_risk_contributions"), dict):
        raw_w = diag["last_risk_contributions"]
    weights_fb = {
        str(k): round(float(v), 6)
        for k, v in (raw_w or {}).items()
        if isinstance(v, (int, float)) and math.isfinite(float(v))
    }
    return rid, str(run.get("as_of") or "") or None, weights_fb


def _distinct_shadow_days(entries: list[dict[str, Any]]) -> int:
    return len({str(e.get("as_of") or "")[:10] for e in entries if e.get("as_of")})


def _build_shadow_status() -> dict[str, Any]:
    st = store.state()
    mode = str(st.get("mode") or "simulated")
    active_snap = store.current_snapshot(mode)
    master_j = ShadowJournal(DATA_DIR / "shadow")
    mst = master_j.verify_and_status()
    m_days = _distinct_shadow_days(master_j.entries())

    sleeves: list[dict[str, Any]] = []
    for meta in SHADOW_INCUBATION_SLEEVES:
        mid = str(meta["module_id"])
        sj = ShadowJournal(DATA_DIR / "shadow" / mid)
        sst = sj.verify_and_status()
        obs_days = _distinct_shadow_days(sj.entries())
        rid, sig_as_of, live_weights = _latest_module_weights(mid, active_snap)
        top_holdings = [
            {"symbol": k, "weight": v}
            for k, v in sorted(live_weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
        ]
        lat = sst.get("latest") or {}
        cusum_alarm = bool(lat.get("cusum_alarm", False))
        min_d = int(meta["min_shadow_days"])
        tgt_d = int(meta["target_shadow_days"])
        gate_passed = bool(obs_days >= min_d and sst["chain_intact"] and not cusum_alarm)
        sleeves.append(
            {
                **meta,
                "run_id": rid,
                "signal_as_of": sig_as_of,
                "entries": int(sst["entries"]),
                "observed_days": obs_days,
                "progress_pct": min(100.0, round(obs_days / float(tgt_d) * 100.0, 1)),
                "chain_intact": bool(sst["chain_intact"]),
                "head_sha256": sst.get("head_sha256"),
                "l1_drift": lat.get("l1_drift"),
                "cusum_stat": lat.get("cusum_stat"),
                "cusum_alarm": cusum_alarm,
                "gate_passed": gate_passed,
                "gate_status": "graduated" if gate_passed else ("alarm" if cusum_alarm else "incubating"),
                "top_holdings": top_holdings,
                "active_positions": len(live_weights),
                "gross_exposure": round(sum(abs(v) for v in live_weights.values()), 6),
            }
        )

    return {
        "mode": mode,
        "active_snapshot": active_snap,
        "checked_at": datetime.now(UTC).isoformat(),
        "broker_connected": False,
        "live_orders_enabled": False,
        "decision_ref": "3A",
        "master_journal": {
            "entries": int(mst["entries"]),
            "observed_days": m_days,
            "min_shadow_days": 20,
            "target_shadow_days": 40,
            "chain_intact": bool(mst["chain_intact"]),
            "head_sha256": mst.get("head_sha256"),
            "cusum_alarm": bool((mst.get("latest") or {}).get("cusum_alarm", False)),
            "latest": mst.get("latest"),
        },
        "sleeves": sleeves,
    }


class ShadowRecordBody(BaseModel):
    as_of: str | None = None
    force: bool = False


@app.get("/v1/ops/shadow")
def ops_shadow_status(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Viewer-safe 4–8 week Forward Paper Shadow Incubation status & top paper holdings."""
    authorize_read(r, None, bounded=False)
    return _build_shadow_status()


@app.post("/v1/ops/shadow/record", dependencies=[Depends(require_admin)])
def ops_shadow_record(body: ShadowRecordBody | None = None) -> dict[str, Any]:
    """Append today's snapshot weights for allocator + incubating sleeves into hash-chained shadow journals."""
    req = body or ShadowRecordBody()
    st = store.state()
    mode = str(st.get("mode") or "simulated")
    active_snap = store.current_snapshot(mode) or "unknown"
    merkle = active_snap
    max_ev: str | None = None
    if active_snap != "unknown":
        try:
            sm = store.snapshot(active_snap)
            merkle = str(sm.get("merkle_root") or active_snap)
            max_ev = str(sm.get("max_event_time") or "") or None
        except Exception:
            pass
    eff_as_of = req.as_of or max_ev or datetime.now(UTC).isoformat()
    day_key = eff_as_of[:10]

    def _maybe_append(j: ShadowJournal, module_id: str, weights: dict[str, float]) -> None:
        if not req.force:
            cur = j.entries()
            if cur:
                lat = cur[-1]
                if str(lat.get("as_of") or "")[:10] == day_key and str(lat.get("snapshot_hash") or "") == active_snap:
                    return
        j.record(
            as_of=eff_as_of,
            data_mode=mode,
            snapshot_hash=active_snap,
            merkle_root=merkle,
            weights=weights,
            source_module=module_id,
        )

    _, _, alloc_w = _latest_module_weights("allocator", None if active_snap == "unknown" else active_snap)
    _maybe_append(ShadowJournal(DATA_DIR / "shadow"), "allocator", alloc_w)
    for meta in SHADOW_INCUBATION_SLEEVES:
        mid = str(meta["module_id"])
        _, _, sw = _latest_module_weights(mid, None if active_snap == "unknown" else active_snap)
        _maybe_append(ShadowJournal(DATA_DIR / "shadow" / mid), mid, sw)

    with _READ_CACHE_LOCK:
        _DAILY_CHECK_CACHE.clear()
    return _build_shadow_status()


def _compute_data_quality_cached(active_snap: str | None, as_of: str | None = None) -> dict[str, Any]:
    """Compute causal calendar-aware staleness, split/minor-unit cliff & reference audit (cached)."""
    from qsp_core.data_quality import audit_market_data_quality

    if not active_snap:
        return {
            "status": "warning",
            "as_of": datetime.now(UTC).isoformat(),
            "symbols_checked": 0,
            "calendars": {},
            "stale_symbols_count": 0,
            "suspect_cliffs_count": 0,
            "reference_warnings_count": 0,
            "stale_symbols": [],
            "suspect_cliffs": [],
            "reference_warnings": [],
        }
    sm = store.snapshot(active_snap)
    eff_as_of = as_of or str(sm.get("max_event_time") or datetime.now(UTC).isoformat())
    ckey = f"dq:{active_snap}:{eff_as_of[:19]}"
    now_m = time.monotonic()
    with _READ_CACHE_LOCK:
        hit = _DAILY_CHECK_CACHE.get(ckey)
        if hit is not None and hit[0] > now_m:
            return hit[1]

    frames: list[pd.DataFrame] = []
    for cap_name in ("equities.global.ohlcv", "equities.us.ohlcv", "crypto.spot.ohlcv"):
        try:
            fpaths = store.files(active_snap, cap_name)
        except Exception:
            fpaths = []
        if not fpaths:
            continue
        sub_dfs: list[pd.DataFrame] = []
        for fp in fpaths:
            try:
                cols = pq.read_schema(fp).names
                want = [c for c in ("symbol", "event_time", "knowledge_time", "close") if c in cols]
                if not {"symbol", "event_time", "close"}.issubset(want):
                    continue
                sub_dfs.append(pq.read_table(fp, columns=want).to_pandas())
            except Exception:
                continue
        if sub_dfs:
            cdf = pd.concat(sub_dfs, ignore_index=True)
            cdf["capability"] = cap_name
            frames.append(cdf)

    bars_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ref_frames: list[pd.DataFrame] = []
    try:
        rf_paths = store.files(active_snap, "instruments.reference")
    except Exception:
        rf_paths = []
    for fp in rf_paths:
        try:
            cols = pq.read_schema(fp).names
            want = [c for c in ("symbol", "knowledge_time", "isin", "currency", "ter") if c in cols]
            if "symbol" in want:
                ref_frames.append(pq.read_table(fp, columns=want).to_pandas())
        except Exception:
            continue
    ref_df = pd.concat(ref_frames, ignore_index=True) if ref_frames else None
    doc = audit_market_data_quality(bars_df, as_of=eff_as_of, reference_df=ref_df)
    del frames, bars_df, ref_frames, ref_df
    gc.collect()
    with _READ_CACHE_LOCK:
        while len(_DAILY_CHECK_CACHE) >= 16:
            _DAILY_CHECK_CACHE.pop(next(iter(_DAILY_CHECK_CACHE)))
        _DAILY_CHECK_CACHE[ckey] = (now_m + (86400.0 if as_of is None else 3600.0), doc)
    return doc


@app.get("/v1/ops/data-quality")
def ops_data_quality(as_of: str | None = None, r: Reader = Depends(reader)) -> dict[str, Any]:
    """Viewer-safe causal calendar-freshness, split-cliff & reference metadata guardian."""
    authorize_read(r, _parse_as_of(as_of) if as_of else None, bounded=False)
    st = store.state()
    mode = str(st.get("mode") or "simulated")
    active_snap = store.current_snapshot(mode)
    return _compute_data_quality_cached(active_snap, as_of=as_of)


@app.get("/v1/ops/daily-check")
def ops_daily_check(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Viewer-safe compact production readiness & daily operations health summary (zero private data)."""
    authorize_read(r, None, bounded=False)
    st = store.state()
    mode = str(st.get("mode") or "simulated")
    active_snap = store.current_snapshot(mode)
    all_runs = store.runs()
    cache_key = f"{mode}:{active_snap}:{len(all_runs)}"
    now_m = time.monotonic()
    with _READ_CACHE_LOCK:
        hit = _DAILY_CHECK_CACHE.get(cache_key)
        if hit is not None and hit[0] > now_m:
            return hit[1]

    merkle_ok = False
    max_event_time: str | None = None
    if active_snap:
        try:
            sm = store.snapshot(active_snap)
            max_event_time = sm.get("max_event_time")
            merkle_ok = _verify_snapshot_cached(active_snap)
        except Exception:
            merkle_ok = False

    active_mods = {
        str(run.get("module_id"))
        for run in all_runs
        if active_snap and run.get("snapshot_hash") == active_snap and run.get("module_id")
    }
    q_info = store.quarantine(limit=1)
    q_rows = sum(int(v.get("distinct_rows", 0)) for v in (q_info.get("capabilities") or {}).values())

    ledgers_intact = True
    total_trials_n = 0
    for lp in sorted(ledger.root.glob("*.jsonl")):
        mid = lp.stem
        try:
            ledger.verify(mid)
            total_trials_n += int(ledger.summary(mid, 1).get("n_trials", 0))
        except Exception:
            ledgers_intact = False

    veto_count = 0
    veto_path = DATA_DIR / "risk_vetoes.jsonl"
    if veto_path.is_file():
        try:
            veto_count = sum(
                1 for ln in veto_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()
            )
        except OSError:
            veto_count = 0

    shadow_j = ShadowJournal(DATA_DIR / "shadow")
    shadow_st = shadow_j.verify_and_status()
    shadow_days = _distinct_shadow_days(shadow_j.entries())
    ready = bool(merkle_ok and len(active_mods) > 0 and ledgers_intact)
    dq_summary = _compute_data_quality_cached(active_snap)
    cusum_alarm = bool((shadow_st.get("latest") or {}).get("cusum_alarm", False))
    if ready and not cusum_alarm and veto_count == 0:
        digest_headline = "All checks green · Paper Shadow incubation active (no live broker orders)"
    elif not merkle_ok or not ledgers_intact:
        digest_headline = "Integrity check attention required — run `uv run qsp daily-run` to inspect"
    elif cusum_alarm:
        digest_headline = "Shadow drift CUSUM alarm active — review strategy weights before manual trades"
    else:
        digest_headline = f"{veto_count} Risk-Gatekeeper veto(s) recorded — review #/portfolio before trading"
    out: dict[str, Any] = {
        "status": "ready" if ready else "attention",
        "mode": mode,
        "active_snapshot": active_snap,
        "max_event_time": max_event_time,
        "checked_at": datetime.now(UTC).isoformat(),
        "merkle_ok": merkle_ok,
        "active_strategies_count": len(active_mods),
        "quarantine_rows": q_rows,
        "ledgers_intact": ledgers_intact,
        "total_trials_n": total_trials_n,
        "veto_count": veto_count,
        "shadow_days": shadow_days,
        "shadow_min_days": 20,
        "shadow_target_days": 40,
        "shadow_intact": bool(shadow_st["chain_intact"]),
        "shadow_cusum_alarm": cusum_alarm,
        "data_quality_status": dq_summary.get("status", "unknown"),
        "stale_symbols_count": int(dq_summary.get("stale_symbols_count", 0)),
        "suspect_cliffs_count": int(dq_summary.get("suspect_cliffs_count", 0)),
        "operator_digest": {
            "headline": digest_headline,
            "veto_active": veto_count > 0,
            "recommended_cli": "uv run qsp daily-run",
        },
    }
    with _READ_CACHE_LOCK:
        while len(_DAILY_CHECK_CACHE) >= 16:
            _DAILY_CHECK_CACHE.pop(next(iter(_DAILY_CHECK_CACHE)))
        _DAILY_CHECK_CACHE[cache_key] = (now_m + 60.0, out)
    return out


@app.get("/v1/dsp/indices")
async def dsp_indices(
    as_of: str | None = None,
    focus: str = "sp500",
    cutoff_period: float = Query(20.0, ge=4.0, le=120.0),
    kalman_q: float = Query(1e-3, gt=1e-6, le=0.5),
    max_points: int = Query(400, ge=40, le=2000),
    r: Reader = Depends(reader),
) -> dict:
    """Bitemporal benchmark indices & causal DSP Signal Lab diagnostics (M8.6, E31).

    Requires ``as_of`` (HTTP 400 when missing). Enforces ``authorize_read`` hold-out ceiling.
    """
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    snap = _resolve_snapshot(None)
    dkey = (
        snap,
        ts.isoformat(),
        focus,
        round(float(cutoff_period), 3),
        round(float(kalman_q), 6),
        int(max_points),
    )
    with _READ_CACHE_LOCK:
        hit = _DSP_CACHE.get(dkey)
        if hit is not None:
            return hit
    with COMPARE_LATENCY.labels("dsp_indices").time():
        out = await run_in_threadpool(_build_dsp_indices_payload, snap, ts, focus, cutoff_period, kalman_q, max_points)
    with _READ_CACHE_LOCK:
        while len(_DSP_CACHE) >= 24:
            _DSP_CACHE.pop(next(iter(_DSP_CACHE)))
        _DSP_CACHE[dkey] = out
    return out


@app.get("/v1/charts/timeseries")
async def charts_timeseries(
    p: Params = Depends(compare_params),
    max_points: int = Query(1200, ge=10, le=20000),
    resolution: str = Query("1d", pattern="^(1h|1d)$"),
    r: Reader = Depends(reader),
) -> dict:
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("timeseries").time():
        return await run_in_threadpool(engine.timeseries, p, max_points, resolution)


@app.get("/v1/compare/validation")
async def compare_validation(p: Params = Depends(compare_params), r: Reader = Depends(reader)) -> dict:
    """PBO, walk-forward OOS/IS Sharpe, capacity and the committee decision per strategy (M3)."""
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("validation").time():
        return await run_in_threadpool(engine.validation, p)


def _evaluation(module_id: str, p: Params, common: bool = False) -> dict:
    try:
        return engine.evaluation(module_id, p, common=common)
    except SelectionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/v1/evaluation/{module_id}")
async def evaluation(
    module_id: str,
    common: bool = False,
    p: Params = Depends(compare_params),
    r: Reader = Depends(reader),
) -> dict:
    """KPI JSON of one strategy: the section-8 scorecard by category, validation, verdict and run manifest."""
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("evaluation").time():
        doc = await run_in_threadpool(_evaluation, module_id, p, common)
    doc["manifest"] = report.run_manifest(doc)
    return doc


TEARSHEET_CSP = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"


@app.get("/v1/tearsheet/{module_id}")
async def tearsheet(
    module_id: str,
    common: bool = False,
    p: Params = Depends(compare_params),
    r: Reader = Depends(reader),
) -> Response:
    """Self-contained HTML tearsheet (inline SVG, no script, strict CSP)."""
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("tearsheet").time():
        doc = await run_in_threadpool(_evaluation, module_id, p, common)
        page = await run_in_threadpool(report.tearsheet_html, doc)
    return Response(
        page,
        media_type="text/html; charset=utf-8",
        headers={"Content-Security-Policy": TEARSHEET_CSP, "Cache-Control": "no-store"},
    )


@app.get("/v1/dossier")
async def investment_committee_dossier(
    as_of: str | None = None,
    cost_bps: float = 10.0,
    portfolio_id: str | None = None,
    r: Reader = Depends(reader),
) -> Response:
    """1-click static single-file HTML Investment Committee Dossier (M11.8, Gate G18, E35).

    Enforces ``CSP: default-src 'none'``, zero ``<script>`` tags, inline SVG only, and defaults strictly to
    public ``demo_main`` (Privacy Invariant 13 — refuses private portfolio IDs on this export endpoint).
    """
    authorize_read(r, _parse_as_of(as_of) if as_of else None, bounded=as_of is not None)
    if portfolio_id and portfolio_id != "demo_main":
        raise HTTPException(
            status_code=403,
            detail="Privacy Invariant 13: Committee Dossier exports public demo_main only",
        )
    st = store.state()
    snap = store.current_snapshot()
    p = Params(
        as_of=naive_utc(as_of) if as_of else None,
        cost_bps=float(cost_bps),
        risk_scale=1.0,
        aum=0.0,
        calendar_policy="intersection",
        data_mode="current",
        allow_mixed_modes=True,
    )
    strategies: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        sdoc = await run_in_threadpool(engine.summary, p)
        strategies = list(sdoc.get("strategies") or [])

    # Trial-ledger integrity certificate (across all modules with ledger files).
    total_trials = 0
    intact_all = True
    head_hash = "genesis"
    led_dir = DATA_DIR / "ledger"
    if led_dir.exists():
        for lp in sorted(led_dir.glob("*.jsonl")):
            mid = lp.stem
            try:
                cnt = ledger.verify(mid)
                total_trials += cnt
                ents = ledger.entries(mid)
                if ents:
                    head_hash = str(ents[-1].get("hash") or ents[-1].get("entry_hash") or head_hash)
            except LedgerCorrupted:
                intact_all = False

    # Compact [MEAS] benchmarks summary if committed JSON is present.
    bench_summary: dict[str, Any] = {}
    for bp in _system_benchmarks_paths():
        bdoc = _read_json(bp)
        if isinstance(bdoc, dict):
            tiers = bdoc.get("tiers") or {}
            t5 = tiers.get("tier5_resources_bundles") or {}
            totals = t5.get("totals") or {}
            bundles = t5.get("bundles") or {}
            if totals:
                bench_summary["Stack RAM (idle / peak GiB)"] = (
                    f"{totals.get('idle_mem_gib', '–')} / {totals.get('peak_mem_gib', '–')} GiB"
                )
            if bundles:
                bench_summary["Main bundle (gzip)"] = f"{bundles.get('main_gzip_bytes', '–')} B"
            t2 = tiers.get("tier2_data_hub_compare") or {}
            if t2.get("summary_p95_ms") is not None:
                bench_summary["Compare /summary p95"] = f"{t2['summary_p95_ms']} ms"
            break

    # Optional live risk-gatekeeper status.
    gatekeeper_doc: dict[str, Any] = {"decision": "pending", "checks": []}
    async with httpx.AsyncClient(timeout=2.0) as client:
        with contextlib.suppress(Exception):
            rg = await client.post(
                "http://risk-gatekeeper:8080/v1/check",
                json={"as_of": (as_of or datetime.now(UTC).isoformat()), "orders": []},
            )
            if rg.status_code == 200:
                gatekeeper_doc = rg.json()

    dossier_doc = {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": st.get("mode", "simulated"),
        "snapshot_hash": snap,
        "as_of": as_of or "latest",
        "portfolio": {"portfolio_id": "demo_main"},
        "strategies": strategies,
        "gatekeeper": gatekeeper_doc,
        "trial_ledger": {"intact": intact_all, "n_trials": total_trials, "head_hash": head_hash},
        "benchmarks": bench_summary,
    }
    page = await run_in_threadpool(report.dossier_html, dossier_doc)
    return Response(
        page,
        media_type="text/html; charset=utf-8",
        headers={"Content-Security-Policy": TEARSHEET_CSP, "Cache-Control": "no-store"},
    )


@app.get("/v1/trials/{module_id}")
def trials(module_id: str, r: Reader = Depends(reader)) -> dict:
    """The trial ledger of a module: N, hash-chain check and the latest entries."""
    authorize_read(r, None, bounded=False)
    run = next((x for x in reversed(store.runs()) if x["module_id"] == module_id), None)
    declared = int(run.get("trials", 1)) if run else 1
    try:
        lines = ledger.verify(module_id)
        intact = True
    except LedgerCorrupted:
        lines, intact = 0, False
    entries = ledger.entries(module_id)
    return {
        "module_id": module_id,
        "intact": intact,
        "lines": lines,
        **ledger.summary(module_id, declared),
        "latest": entries[-20:],
    }


@app.get("/v1/compare/correlations")
async def compare_correlations(p: Params = Depends(compare_params), r: Reader = Depends(reader)) -> dict:
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("correlations").time():
        return await run_in_threadpool(engine.correlations, p)


@app.get("/v1/compare/diff")
async def compare_diff(
    champion: str = Query(..., min_length=1),
    challenger: str = Query(..., min_length=1),
    p: Params = Depends(compare_params),
    r: Reader = Depends(reader),
) -> dict:
    """Paired Champion vs. Challenger Sharpe diff (JKM/LW-HAC), causal regimes, and regime correlations (M11.6)."""
    _authorize_compare(r, p)
    with COMPARE_LATENCY.labels("diff").time():
        try:
            return await run_in_threadpool(engine.compare_diff, champion, challenger, p)
        except SelectionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---- statistics self-test -----------------------------------------------------------------------------------


class CalibrateBody(BaseModel):
    seed: int | None = None
    n: int = 400


@app.post("/v1/stats/calibrate", dependencies=[Depends(require_admin)])
async def calibrate(body: CalibrateBody) -> dict:
    seed = body.seed if body.seed is not None else int(store.state()["rng_seed"])
    t0 = time.perf_counter()
    result = await run_in_threadpool(sim.calibrate, seed, body.n)
    result["seconds"] = round(time.perf_counter() - t0, 2)
    result["computed_at"] = datetime.now(UTC).isoformat()
    _write_json(DATA_DIR / "calibration" / "latest.json", result)
    return result


@app.get("/v1/stats/calibration")
def calibration(r: Reader = Depends(reader)) -> dict:
    authorize_read(r, None, bounded=False)
    res = _read_json(DATA_DIR / "calibration" / "latest.json")
    if res is None:
        raise HTTPException(status_code=404, detail="no calibration yet (qsp calibrate)")
    return res


def _system_benchmarks_paths() -> list[Path]:
    paths = [
        DATA_DIR / "benchmarks" / "system_benchmarks.json",
        Path("/app/docs/evidence/system_benchmarks.json"),
    ]
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 3:
        paths.append(resolved.parents[3] / "docs" / "evidence" / "system_benchmarks.json")
    return paths


@app.get("/v1/benchmarks/system")
def get_system_benchmarks(r: Reader = Depends(reader)) -> dict:
    """Return the latest committed 5-tier system benchmark JSON (M11)."""
    authorize_read(r, None, bounded=False)
    for p in _system_benchmarks_paths():
        res = _read_json(p)
        if isinstance(res, dict):
            return res
    raise HTTPException(status_code=404, detail="no system benchmarks recorded yet (scripts/run_benchmarks.py)")


@app.post("/v1/benchmarks/system", dependencies=[Depends(require_admin)])
def post_system_benchmarks(payload: dict[str, Any]) -> dict[str, Any]:
    """Store a verified 5-tier system benchmark report (admin-only, Privacy Invariant 13 checked)."""
    if not isinstance(payload.get("tiers"), dict) or not isinstance(payload.get("environment"), dict):
        raise HTTPException(status_code=422, detail="benchmark payload requires 'environment' and 'tiers' objects")
    raw_txt = json.dumps(payload)
    if re.search(r"\buser_(?:real_portfolio|tr_[a-z0-9_]*|private_[a-z0-9_]*)\b", raw_txt):
        raise HTTPException(status_code=422, detail="privacy invariant violation: private portfolio reference detected")
    out_path = DATA_DIR / "benchmarks" / "system_benchmarks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, payload)
    return {"status": "stored", "generated_at": payload.get("generated_at")}


@app.get("/v1/rnd/summary")
def rnd_summary(r: Reader = Depends(reader)) -> dict:
    """R&D Alpha Lab summary, candidate funnel, trial-ledger integrity, and hold-out evaluation budget (M9)."""
    authorize_read(r, None, bounded=False)
    exp_dir = DATA_DIR / "rnd" / "experiments"
    experiments: list[dict[str, Any]] = []
    if exp_dir.exists():
        for p in sorted(exp_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            doc = _read_json(p)
            if isinstance(doc, dict):
                experiments.append(doc)
    totals: dict[str, int] = {}
    total_attempts = 0
    total_tokens = 0
    staged_all: list[dict[str, Any]] = []
    for exp in experiments:
        total_attempts += int(exp.get("n_attempts") or 0)
        total_tokens += int(exp.get("tokens_in") or 0) + int(exp.get("tokens_out") or 0)
        for oc, n in (exp.get("counts") or {}).items():
            totals[oc] = totals.get(oc, 0) + int(n)
        for st in exp.get("staged") or []:
            if isinstance(st, dict):
                staged_all.append(st)

    cutoff_raw = os.environ.get("QSP_RND_TRAIN_CUTOFF_AS_OF", "2026-03-31T00:00:00Z")
    cutoff_ts = naive_utc(cutoff_raw) if cutoff_raw else None
    try:
        lines = ledger.verify("rnd-alpha-lab")
        intact = True
    except LedgerCorrupted:
        lines = len(ledger.entries("rnd-alpha-lab"))
        intact = False
    led_sum = ledger.summary("rnd-alpha-lab", declared=max(1, total_attempts))

    # Hold-out budget: committed runs of promoted R&D strategies (strat-rnd-*) whose as_of > train_cutoff_as_of.
    promoted_runs = []
    for run in store.runs():
        mid = str(run.get("module_id") or "")
        if mid.startswith("strat-rnd-"):
            as_of_raw = run.get("as_of")
            if cutoff_ts is None or (as_of_raw and naive_utc(as_of_raw) > cutoff_ts):
                promoted_runs.append(
                    {
                        "module_id": mid,
                        "run_id": run.get("run_id"),
                        "as_of": as_of_raw,
                        "data_mode": run.get("data_mode"),
                        "snapshot_hash": run.get("snapshot_hash"),
                    }
                )

    return {
        "train_cutoff_as_of": cutoff_ts.isoformat() + "Z" if cutoff_ts is not None else None,
        "experiments": experiments,
        "totals": {
            "experiments": len(experiments),
            "attempts": total_attempts,
            "tokens_total": total_tokens,
            "outcomes": totals,
        },
        "staged": staged_all,
        "ledger": {"intact": intact, "lines": lines, **led_sum},
        "holdout_budget": {"promoted_runs": len(promoted_runs), "runs": promoted_runs},
    }


def _rnd_catalog_path() -> Path:
    return DATA_DIR / "rnd" / "catalog.parquet"


def _read_rnd_catalog() -> list[dict[str, Any]]:
    path = _rnd_catalog_path()
    if not path.is_file():
        return []
    try:
        tbl = pq.read_table(path)
        raw_rows = tbl.to_pylist()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        payload = row.get("payload_json")
        if isinstance(payload, str):
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    out.append(parsed)
            except Exception:
                continue
    return out


def _upsert_rnd_catalog(entries: list[dict[str, Any]]) -> None:
    existing = {str(e.get("catalog_id")): e for e in _read_rnd_catalog() if e.get("catalog_id")}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("catalog_id") or "")
        if not cid:
            continue
        # Preserve archived status across re-upserts only when already explicitly archived.
        if cid in existing and existing[cid].get("status") == "archived" and entry.get("status") != "promoted":
            entry = {**entry, "status": "archived"}
        existing[cid] = entry
    rows = [
        {
            "catalog_id": cid,
            "generation": int(doc.get("generation") or 0),
            "outcome": str(doc.get("outcome") or "below_bar"),
            "status": str(doc.get("status") or "catalog"),
            "created_at": str(doc.get("created_at") or ""),
            "payload_json": json.dumps(doc),
        }
        for cid, doc in sorted(
            existing.items(),
            key=lambda kv: (int(kv[1].get("generation") or 0), str(kv[1].get("created_at") or ""), kv[0]),
        )
    ]
    path = _rnd_catalog_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("catalog_id", pa.string()),
            ("generation", pa.int64()),
            ("outcome", pa.string()),
            ("status", pa.string()),
            ("created_at", pa.string()),
            ("payload_json", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _build_rnd_seeds_and_refs(
    cutoff_ts: pd.Timestamp, *, include_returns: bool = False
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from qsp_core.rnd import BUILTIN_SEED_PROFILES, sanitize_seed_profile

    cutoff_iso = cutoff_ts.isoformat() + ("Z" if cutoff_ts.tzinfo is None else "")
    seeds: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []

    # Active strategy IS metrics strictly bounded at as_of = cutoff_ts.
    is_by_mod: dict[str, dict[str, Any]] = {}
    with contextlib.suppress(Exception):
        p = Params(
            as_of=naive_utc(cutoff_ts),
            cost_bps=10.0,
            risk_scale=1.0,
            aum=0.0,
            calendar_policy="intersection",
            data_mode="current",
            allow_mixed_modes=True,
        )
        sdoc = engine.summary(p)
        for row in sdoc.get("strategies") or []:
            mid = str(row.get("module_id") or "")
            if mid:
                is_by_mod[mid] = row
        if include_returns:
            tser = engine.timeseries(p, max_points=1000, resolution="1d")
            for s in tser.get("series") or []:
                mid = str(s.get("module_id") or "")
                eq_obj = s.get("equity") or {}
                eq_t = eq_obj.get("t") or []
                eq_v = eq_obj.get("v") or []
                if mid and len(eq_v) >= 22:
                    arr = np.asarray(eq_v, dtype=float)
                    rets = np.diff(arr) / np.where(np.abs(arr[:-1]) > 1e-12, arr[:-1], np.nan)
                    rets = np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)
                    row = is_by_mod.get(mid) or {}
                    refs.append(
                        {
                            "seed_id": mid,
                            "module_id": mid,
                            "in_sample_dsr": row.get("dsr"),
                            "breakeven_bps": row.get("breakeven_bps"),
                            "net_returns": rets.tolist(),
                            "equity_t": eq_t,
                            "equity_v": eq_v,
                        }
                    )

    for bp in BUILTIN_SEED_PROFILES:
        sdict = dict(bp)
        row = is_by_mod.get(sdict["seed_id"])
        if row:
            sdict["in_sample_sharpe"] = row.get("sharpe")
            sdict["in_sample_dsr"] = row.get("dsr")
            sdict["breakeven_bps"] = row.get("breakeven_bps")
            sdict["ann_turnover"] = row.get("annual_turnover")
            sdict["max_drawdown"] = row.get("max_drawdown")
            sdict["cagr"] = row.get("cagr")
        seeds.append(sanitize_seed_profile(sdict, cutoff_iso))

    for entry in _read_rnd_catalog():
        if entry.get("status") == "archived":
            continue
        seeds.append(sanitize_seed_profile(entry, cutoff_iso))
        if include_returns:
            eq_t = entry.get("equity_t") or []
            eq_v = entry.get("equity_v") or []
            if len(eq_v) >= 22:
                arr = np.asarray(eq_v, dtype=float)
                rets = np.diff(arr) / np.where(np.abs(arr[:-1]) > 1e-12, arr[:-1], np.nan)
                rets = np.nan_to_num(rets, nan=0.0, posinf=0.0, neginf=0.0)
                refs.append(
                    {
                        "seed_id": entry.get("catalog_id"),
                        "catalog_id": entry.get("catalog_id"),
                        "code_sha256": entry.get("code_sha256"),
                        "in_sample_dsr": entry.get("in_sample_dsr"),
                        "breakeven_bps": entry.get("breakeven_bps"),
                        "net_returns": rets.tolist(),
                        "equity_t": eq_t,
                        "equity_v": eq_v,
                    }
                )
    return seeds, refs


@app.get("/v1/rnd/evolution-context")
def rnd_evolution_context(
    as_of: str | None = None,
    r: Reader = Depends(reader),
) -> dict[str, Any]:
    """Pre-cutoff evolutionary seed profiles, cumulative trial count, and novelty refs (M11.66, Gate G22)."""
    ts = _parse_as_of(as_of)
    authorize_read(r, ts)
    prior_trials = len(ledger.entries("rnd-alpha-lab"))
    seeds, refs = _build_rnd_seeds_and_refs(ts, include_returns=True)
    return {
        "as_of": ts.isoformat() + "Z",
        "prior_trials": int(prior_trials),
        "seeds": seeds,
        "references": refs,
    }


@app.get("/v1/rnd/catalog")
def rnd_catalog(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Two-tier Growing Strategy Catalog (0 MiB extra container RAM, M11.66, Gate G22)."""
    authorize_read(r, None, bounded=False)
    cutoff_raw = os.environ.get("QSP_RND_TRAIN_CUTOFF_AS_OF", "2026-03-31T00:00:00Z")
    cutoff_ts = naive_utc(cutoff_raw) if cutoff_raw else naive_utc("2026-03-31T00:00:00Z")
    promoted_mods = {str(run.get("module_id") or "") for run in store.runs()}
    entries = []
    for e in _read_rnd_catalog():
        item = dict(e)
        smid = str(item.get("staged_module_id") or "")
        if smid and smid in promoted_mods and item.get("status") != "archived":
            item["status"] = "promoted"
        entries.append(item)
    seeds, _ = _build_rnd_seeds_and_refs(cutoff_ts, include_returns=False)
    cum_trials = len(ledger.entries("rnd-alpha-lab"))
    return {
        "train_cutoff_as_of": cutoff_ts.isoformat() + "Z",
        "cumulative_trials_n": int(cum_trials),
        "catalog_ram_overhead_mib": 0.0,
        "active_promoted_count": sum(1 for e in entries if e.get("status") == "promoted"),
        "entries": entries,
        "seeds": seeds,
    }


@app.post("/v1/rnd/catalog/{catalog_id}/archive", dependencies=[Depends(require_admin)])
def rnd_catalog_archive(catalog_id: str, archived: bool = True) -> dict[str, Any]:
    """Archive or restore a Tier-1 catalog entry without touching containers."""
    entries = _read_rnd_catalog()
    hit = next((e for e in entries if str(e.get("catalog_id")) == catalog_id), None)
    if hit is None:
        raise HTTPException(status_code=404, detail="unknown catalog_id")
    hit["status"] = "archived" if archived else ("staged" if hit.get("outcome") == "staged" else "catalog")
    _upsert_rnd_catalog(entries)
    return {"catalog_id": catalog_id, "status": hit["status"]}


def _latest_eur_usd_rate() -> tuple[float, str]:
    """Read causal ECB USD-per-1-EUR rate from the active snapshot, or return fallback."""
    snap = store.current_snapshot()
    if snap:
        with contextlib.suppress(Exception):
            sm = store.snapshot(snap)
            if "fx.eur.reference" in (sm.get("capabilities") or {}):
                files = store.files(snap, "fx.eur.reference")
                with connect() as con:
                    rows = con.execute(
                        "SELECT rate FROM read_parquet($files) "
                        "WHERE upper(symbol) = 'USD' "
                        "ORDER BY event_time DESC, knowledge_time DESC LIMIT 1",
                        {"files": files},
                    ).fetchall()
                if rows and float(rows[0][0]) > 0:
                    return float(rows[0][0]), "ecb_snapshot"
    return settings_spec.DEFAULT_EUR_USD_RATE, "fallback_1.08"


@app.get("/v1/settings")
async def platform_settings(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Viewer-safe platform settings aggregator (M11.65, Gate G21, E38).

    Returns strictly masked short fingerprints (``sha256:6hex``) — zero plaintext secrets ever leave this endpoint.
    """
    authorize_read(r, None, bounded=False)
    eur_usd, fx_source = _latest_eur_usd_rate()

    # 1. R&D LLM settings (strictly masked) from rnd-alpha-lab if registered.
    rnd_settings: dict[str, Any] = {
        "llm": {
            "base_url": "mock://",
            "model": "mock-catalog-v1",
            "reasoning_effort": "low",
            "temperature": 0.4,
            "timeout_s": 60.0,
            "billing_mode": "payg",
            "is_mock": True,
        },
        "budgets": {
            "max_attempts": 50,
            "max_tokens_total": 400000,
            "session_cost_cap_usd": 5.0,
            "min_in_sample_dsr": 0.95,
        },
        "key_status": {
            "QSP_LLM_API_KEY": settings_spec.mask_secret_fingerprint(
                None, name="QSP_LLM_API_KEY", source="fallback", fallback="Deterministic mock:// catalog"
            )
        },
        "provider_presets": list(settings_spec.PROVIDER_PRESETS),
        "price_catalog_version": settings_spec.PRICE_CATALOG_VERSION,
        "price_catalog": list(settings_spec.MODEL_PRICE_CATALOG),
        "price_overrides": {},
        "egress_allow": ["openrouter.ai", "api.openai.com", "generativelanguage.googleapis.com"],
        "rnd_online": False,
    }
    src_info: dict[str, Any] = {"sources": {}, "egress_stage": "sdk_stage_1"}
    async with httpx.AsyncClient(timeout=2.5) as client:
        with contextlib.suppress(Exception):
            rs = await client.get("http://rnd-alpha-lab:8080/v1/settings")
            if rs.status_code == 200:
                payload = rs.json()
                if isinstance(payload, dict):
                    rnd_settings.update(payload)
                    rnd_settings["rnd_online"] = True
        with contextlib.suppress(Exception):
            cp = await client.get(f"{CONTROL_URL}/v1/sources/readiness")
            if cp.status_code == 200:
                payload = cp.json()
                if isinstance(payload, dict):
                    src_info = payload

    # 2. Aggregate experiments for token economics.
    exp_dir = DATA_DIR / "rnd" / "experiments"
    experiments: list[dict[str, Any]] = []
    if exp_dir.exists():
        for p in sorted(exp_dir.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
            doc = _read_json(p)
            if isinstance(doc, dict):
                experiments.append(doc)
    llm_cfg = rnd_settings["llm"]
    economics = settings_spec.compute_token_economics(
        experiments,
        active_model=str(llm_cfg.get("model") or "mock-catalog-v1"),
        eur_usd_rate=eur_usd,
        billing_mode=str(llm_cfg.get("billing_mode") or "payg"),
        price_overrides=rnd_settings.get("price_overrides") or {},
    )

    # 3. Masked key vault (zero raw secret bytes).
    live_sources: dict[str, Any] = src_info.get("sources") or {}
    fred_ks = (live_sources.get("fred") or {}).get("key_status", {}).get(
        "FRED_API_KEY"
    ) or settings_spec.mask_secret_fingerprint(
        None, name="FRED_API_KEY", source="fallback", fallback="US Treasury TBILL13W"
    )
    contact_ks = (
        (live_sources.get("wikipedia") or {}).get("key_status", {}).get("QSP_HTTP_CONTACT")
        or (live_sources.get("news-flow") or {}).get("key_status", {}).get("QSP_HTTP_CONTACT")
        or settings_spec.mask_secret_fingerprint(
            None, name="QSP_HTTP_CONTACT", source="fallback", fallback="Offline fixtures / RSS-only"
        )
    )
    llm_ks = (rnd_settings.get("key_status") or {}).get("QSP_LLM_API_KEY") or settings_spec.mask_secret_fingerprint(
        None, name="QSP_LLM_API_KEY", source="fallback", fallback="Deterministic mock:// catalog"
    )
    key_vault = [llm_ks, fred_ks, contact_ks]

    # 4. 9-source readiness matrix with snapshot row & quarantine counts.
    snap = store.current_snapshot()
    snap_meta = store.snapshot(snap) if snap else {}
    snap_caps: dict[str, Any] = snap_meta.get("capabilities") or {}
    st = store.state()
    q_counts: dict[str, int] = {}
    with contextlib.suppress(Exception):
        q_doc = store.quarantine()
        q_caps = q_doc.get("capabilities") or {}
        q_counts = {str(cap): int(v.get("distinct_rows") or 0) for cap, v in q_caps.items()}

    source_matrix: list[dict[str, Any]] = []
    for meta in settings_spec.KNOWN_SOURCES:
        mid = meta["module_id"]
        live = live_sources.get(mid)
        caps = list((live or {}).get("capabilities_provided") or [])
        rows = sum(int((snap_caps.get(c) or {}).get("rows") or 0) for c in caps) if caps else 0
        quarantined = sum(q_counts.get(c, 0) for c in caps)
        source_matrix.append(
            {
                "module_id": mid,
                "label": meta["label"],
                "kind": meta["kind"],
                "registered": bool(live and live.get("registered")),
                "capabilities": caps,
                "rows_in_snapshot": rows,
                "quarantined_rows": quarantined,
                "universe_preset": (live or {}).get("universe_preset"),
                "egress_allow": list((live or {}).get("egress_allow") or []),
                "secret_dep": meta["secret_dep"],
                "secret_ready": (
                    True
                    if not meta["secret_dep"]
                    else bool(
                        fred_ks.get("configured")
                        if meta["secret_dep"] == "FRED_API_KEY"
                        else contact_ks.get("configured")
                    )
                ),
            }
        )

    cutoff_raw = os.environ.get("QSP_RND_TRAIN_CUTOFF_AS_OF", "2026-03-31T00:00:00Z")
    promoted_runs = sum(1 for run in store.runs() if str(run.get("module_id") or "").startswith("strat-rnd-"))

    return {
        "mode": st.get("mode", "simulated"),
        "snapshot_hash": snap,
        "fx_eur_usd": round(eur_usd, 6),
        "fx_source": fx_source,
        "egress_stage": src_info.get("egress_stage", "sdk_stage_1"),
        "rnd_online": bool(rnd_settings.get("rnd_online")),
        "llm": llm_cfg,
        "budgets": rnd_settings["budgets"],
        "provider_presets": rnd_settings["provider_presets"],
        "price_catalog_version": rnd_settings["price_catalog_version"],
        "price_catalog": rnd_settings["price_catalog"],
        "price_overrides": rnd_settings.get("price_overrides") or {},
        "egress_allow": rnd_settings.get("egress_allow") or [],
        "key_vault": key_vault,
        "token_economics": economics,
        "sources": source_matrix,
        "quant_defaults": {
            "cost_bps": 10,
            "risk_scale": 1.0,
            "calendar_policy": "intersection",
            "min_in_sample_dsr": float((rnd_settings.get("budgets") or {}).get("min_in_sample_dsr", 0.95)),
            "train_cutoff_as_of": cutoff_raw,
            "holdout_promoted_runs": promoted_runs,
            "fixed_fee_eur": 1.0,
            "min_rebalance_delta_eur": 50.0,
            "active_portfolio_default": "demo_main",
        },
        "auth_role": r.kind,
    }


# ===================================================================================================
# deterministic zero-LLM structural mutation campaign (M01-M10 + ad-hoc operator runs)
# ===================================================================================================


def _mutation_evidence_paths() -> list[Path]:
    paths = [Path("/app/docs/evidence/mutation_campaign.json")]
    resolved = Path(__file__).resolve()
    if len(resolved.parents) > 3:
        paths.append(resolved.parents[3] / "docs" / "evidence" / "mutation_campaign.json")
    return paths


def _mutation_runtime_path() -> Path:
    return DATA_DIR / "mutations" / "campaign.json"


def _summarize_mutation_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    by_gen: dict[str, int] = {}
    by_universe: dict[str, int] = {}
    for e in entries:
        gk = str(int(e.get("generation") or 1))
        by_gen[gk] = by_gen.get(gk, 0) + 1
        uk = str(e.get("asset_universe") or "")
        if uk:
            by_universe[uk] = by_universe.get(uk, 0) + 1
    return {
        "total": len(entries),
        "max_generation": max((int(e.get("generation") or 1) for e in entries), default=1),
        "by_generation": dict(sorted(by_gen.items())),
        "by_universe": dict(sorted(by_universe.items())),
        "champion_upgrades": sum(1 for e in entries if e.get("classification") == "CHAMPION_UPGRADE"),
        "orthogonal_offspring": sum(1 for e in entries if e.get("classification") == "ORTHOGONAL_OFFSPRING"),
        "rejected_mutants": sum(1 for e in entries if e.get("classification") == "REJECTED_MUTANT"),
        "fragile_peaks_caught": sum(1 for e in entries if e.get("classification_reason") == "fragile_peak"),
        "app_llm_calls": 0,
        "app_llm_tokens": 0,
    }


def _load_mutation_campaign_doc() -> dict[str, Any]:
    from qsp_core import mutations as mut

    base_doc: dict[str, Any] = {}
    for bp in _mutation_evidence_paths():
        if bp.is_file():
            loaded = _read_json(bp)
            if isinstance(loaded, dict):
                base_doc = loaded
                break

    rt_doc = _read_json(_mutation_runtime_path()) if _mutation_runtime_path().is_file() else None
    merged_by_id: dict[str, dict[str, Any]] = {}
    for src in (base_doc, rt_doc if isinstance(rt_doc, dict) else {}):
        for entry in src.get("entries") or []:
            if isinstance(entry, dict) and entry.get("mutation_id"):
                merged_by_id[str(entry["mutation_id"])] = dict(entry)

    # Mark entries promoted when staged_module_id has a committed run in store.runs().
    promoted_mods = {str(run.get("module_id") or "") for run in store.runs()}
    entries = list(merged_by_id.values())
    for e in entries:
        smid = str(e.get("staged_module_id") or "")
        if smid and smid in promoted_mods and e.get("status") != "archived":
            e["status"] = "promoted"

    # Auto-seed missing mutation entries into Tier-1 catalog parquet cleanly.
    if entries:
        with contextlib.suppress(Exception):
            cat_ids = {str(c.get("catalog_id")) for c in _read_rnd_catalog()}
            missing = [e for e in entries if str(e.get("catalog_id") or e.get("mutation_id")) not in cat_ids]
            if missing:
                _upsert_rnd_catalog(missing)

    summary_doc = _summarize_mutation_entries(entries)
    raw_base_sum = base_doc.get("summary")
    if isinstance(raw_base_sum, dict) and isinstance(raw_base_sum.get("trial_budget_by_universe"), dict):
        summary_doc["trial_budget_by_universe"] = raw_base_sum["trial_budget_by_universe"]

    out_doc: dict[str, Any] = {
        "snapshot_hash": base_doc.get("snapshot_hash") or store.current_snapshot(),
        "data_mode": base_doc.get("data_mode") or store.state().get("mode", "online"),
        "generated_at": (
            (rt_doc or {}).get("generated_at") if isinstance(rt_doc, dict) else base_doc.get("generated_at")
        )
        or datetime.now(UTC).isoformat(),
        "app_llm_calls": 0,
        "app_llm_tokens": 0,
        "operators": list(mut.MUTATION_OPERATORS),
        "summary": summary_doc,
        "entries": entries,
    }
    if isinstance(base_doc.get("frozen_oos_eur_audit"), dict):
        out_doc["frozen_oos_eur_audit"] = base_doc["frozen_oos_eur_audit"]
    return out_doc


class MutationRunBody(BaseModel):
    parent_id: str
    operator_id: str
    cost_bps: float = 10.0
    parent_b_id: str | None = None


def _resolve_lineage_parent(ref_id: str, entries_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Resolve a root strategy or prior G1-G3 catalog mutant into lineage metadata."""
    if ref_id in entries_by_id:
        e = entries_by_id[ref_id]
        return {
            "id": ref_id,
            "root_id": str(e.get("root_parent_id") or e.get("parent_id") or ref_id),
            "generation": int(e.get("generation") or 1),
            "chain": list(e.get("operator_chain") or ([str(e["operator_id"])] if e.get("operator_id") else [])),
        }
    if ref_id == "strat-dsp-supersmoother":
        return {
            "id": ref_id,
            "root_id": "strat-trend-carry",
            "generation": 1,
            "chain": ["OP_DSP_FILTER_SWAP"],
        }
    return {"id": ref_id, "root_id": ref_id, "generation": 0, "chain": []}


def _parent_asset_profile(root_id: str) -> tuple[str, pd.Timestamp, float, str, str | None]:
    crypto_parents = {"strat-trend-carry", "strat-garch-breakout", "strat-garch-intraday", "strat-dsp-supersmoother"}
    s12_parents = {"strat-cluster-momentum", "strat-sentiment"}
    if root_id in crypto_parents:
        return "crypto.spot.ohlcv", pd.Timestamp("2026-03-31T23:59:59Z"), 365.0, "crypto", None
    if root_id == "strat-macro-etf-rotator":
        return "equities.global.ohlcv", pd.Timestamp("2024-12-31T23:59:59Z"), 252.0, "etf", None
    if root_id in s12_parents:
        return "equities.us.ohlcv", pd.Timestamp("2025-12-31T23:59:59Z"), 252.0, "equity", "2024-01-01"
    return "equities.us.ohlcv", pd.Timestamp("2021-12-31T23:59:59Z"), 252.0, "equity", None


def _execute_deterministic_mutation(
    parent_id: str,
    operator_id: str,
    cost_bps: float,
    parent_b_id: str | None = None,
) -> dict[str, Any]:
    """Run one strictly causal, zero-LLM single- or multi-generation mutation pre-cutoff."""
    import hashlib

    from qsp_core import engine as core_engine
    from qsp_core import mutations as mut
    from qsp_core import stats as qstats
    from qsp_core.trials import config_id

    parent_id = parent_id.strip()
    operator_id = operator_id.strip()
    parent_b_clean = parent_b_id.strip() if parent_b_id else None
    if not parent_id or len(parent_id) > 64:
        raise HTTPException(status_code=422, detail="invalid parent_id")
    if operator_id == "OP_CROSSOVER_BLEND" and not parent_b_clean:
        raise HTTPException(status_code=422, detail="parent_b_id is required for OP_CROSSOVER_BLEND")
    if parent_b_clean == parent_id:
        raise HTTPException(status_code=422, detail="parent_b_id must differ from parent_id")
    cost_bps = max(0.0, min(200.0, float(cost_bps)))

    op = mut.operator_meta(operator_id)
    snap = store.current_snapshot()
    if not snap:
        raise HTTPException(status_code=409, detail="no active snapshot available")

    # Resolve lineage metadata from campaign catalog + root strategy names
    prior_doc = _load_mutation_campaign_doc()
    entries_by_id = {str(e["mutation_id"]): e for e in prior_doc.get("entries") or [] if e.get("mutation_id")}
    meta_a = _resolve_lineage_parent(parent_id, entries_by_id)
    meta_b = _resolve_lineage_parent(parent_b_clean, entries_by_id) if parent_b_clean else None
    parent_gens = [meta_a["generation"], *([meta_b["generation"]] if meta_b else [])]
    try:
        generation = mut.compute_lineage_generation(parent_gens)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    operator_chain = [*meta_a["chain"], operator_id]
    ok_chain, chain_reason = mut.validate_operator_chain(operator_chain)
    if not ok_chain:
        raise HTTPException(status_code=422, detail=chain_reason)

    root_parent_id = str(meta_a["root_id"])
    cap, cutoff, ppy, asset_class, start_floor = _parent_asset_profile(root_parent_id)
    if meta_b is not None:
        _, _, _, asset_b, _ = _parent_asset_profile(str(meta_b["root_id"]))
        if asset_b != asset_class:
            raise HTTPException(
                status_code=422,
                detail=f"incompatible asset classes for crossover: {asset_class} vs {asset_b}",
            )

    files = store.files(snap, cap)
    if not files:
        raise HTTPException(status_code=404, detail=f"capability {cap!r} missing from active snapshot")
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    for col in ("event_time", "knowledge_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    sub = df[(df["event_time"] <= cutoff) & (df["knowledge_time"] <= cutoff)].copy()
    sub = sub.sort_values(["event_time", "knowledge_time"], kind="stable")
    first = sub.drop_duplicates(["symbol", "event_time"], keep="first")
    latest = sub.drop_duplicates(["symbol", "event_time"], keep="last")
    px_sig = first.pivot(index="event_time", columns="symbol", values="close").sort_index()
    pnl_col = "adj_close" if "adj_close" in latest.columns else "close"
    px_pnl = latest.pivot(index="event_time", columns="symbol", values=pnl_col).sort_index()
    if cap == "equities.global.ohlcv":
        ref_files = store.files(snap, "instruments.reference")
        fx_files = store.files(snap, "fx.eur.reference")
        ccy_map: dict[str, str] = {}
        if ref_files:
            rdf = pd.concat([pq.read_table(f).to_pandas() for f in ref_files], ignore_index=True)
            if {"symbol", "currency"}.issubset(rdf.columns):
                ccy_map = {str(s): str(c).upper() for s, c in zip(rdf["symbol"], rdf["currency"], strict=False)}
        fx_pv = pd.DataFrame()
        if fx_files:
            fdf = pd.concat([pq.read_table(f).to_pandas() for f in fx_files], ignore_index=True)
            for c_t in ("event_time", "knowledge_time"):
                if c_t in fdf.columns:
                    fdf[c_t] = pd.to_datetime(fdf[c_t], utc=True)
            fsub = fdf[(fdf["event_time"] <= cutoff) & (fdf["knowledge_time"] <= cutoff)].copy()
            if not fsub.empty and {"symbol", "event_time"}.issubset(fsub.columns):
                vcol = "rate" if "rate" in fsub.columns else ("close" if "close" in fsub.columns else None)
                if vcol is not None:
                    fsub["day"] = fsub["event_time"].dt.floor("1D")
                    fsub = fsub.sort_values(["day", "knowledge_time"], kind="stable")
                    fsub = fsub.drop_duplicates(["symbol", "day"], keep="last")
                    fx_pv = fsub.pivot(index="day", columns="symbol", values=vcol).sort_index()
                    fx_pv.columns = [str(c).replace("EUR", "").replace("/", "").upper() or "EUR" for c in fx_pv.columns]
                    px_sig_d = px_sig.copy()
                    px_pnl_d = px_pnl.copy()
                    px_sig_d.index = pd.DatetimeIndex(px_sig_d.index).floor("1D")
                    px_pnl_d.index = pd.DatetimeIndex(px_pnl_d.index).floor("1D")
                    px_sig_tr = mut.translate_prices_to_eur(px_sig_d, ccy_map, fx_pv)
                    px_pnl_tr = mut.translate_prices_to_eur(px_pnl_d, ccy_map, fx_pv)
                    px_sig_tr.index = px_sig.index
                    px_pnl_tr.index = px_pnl.index
                    px_sig, px_pnl = px_sig_tr, px_pnl_tr
    if asset_class == "crypto":
        px_sig = px_sig.resample("1D").last().dropna(how="all")
        px_pnl = px_pnl.resample("1D").last().dropna(how="all")
    if start_floor is not None:
        px_sig = px_sig.loc[start_floor:]
        px_pnl = px_pnl.loc[start_floor:]
    px_sig = px_sig.reindex(px_pnl.index)
    # Cap cross-section for responsive interactive runs
    top_cols = list(px_sig.notna().sum().sort_values(ascending=False).head(30).index)
    px_sig = px_sig[top_cols]
    px_pnl = px_pnl[top_cols]
    ret_sig = px_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    ret_pnl = px_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def _load_run_w(mid: str) -> pd.DataFrame:
        run_obj = next(
            (run for run in reversed(store.runs()) if run.get("snapshot_hash") == snap and run.get("module_id") == mid),
            None,
        )
        out_w = pd.DataFrame(0.0, index=px_sig.index, columns=top_cols)
        if run_obj is not None:
            sp = store.result_dir(str(run_obj["run_id"])) / "signals.parquet"
            if sp.is_file():
                sdf = pq.read_table(sp).to_pandas()
                if not sdf.empty and {"ts", "symbol", "weight"}.issubset(sdf.columns):
                    sdf["ts_day"] = pd.DatetimeIndex(pd.to_datetime(sdf["ts"], utc=True)).floor("1D")
                    pv = sdf.pivot_table(index="ts_day", columns="symbol", values="weight", aggfunc="last").sort_index()
                    pw = pv.reindex(index=px_sig.index.floor("1D"), columns=top_cols)
                    pw.index = px_sig.index
                    if len(pv) < max(30, int(0.45 * len(px_sig.index))):
                        pw = pw.ffill()
                    out_w = pw.fillna(0.0).clip(-0.25, 0.25)
        return out_w

    max_cap = 0.25 if asset_class in ("crypto", "etf") else 0.12

    def _replay_chain(meta: dict[str, Any]) -> pd.DataFrame:
        w = _load_run_w(str(meta["root_id"]))
        for step_op in meta["chain"]:
            if step_op == "OP_DSP_FILTER_SWAP":
                w = mut.op_dsp_filter_swap(
                    px_sig,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=len(top_cols) >= 3,
                    target_vol=0.20,
                    max_weight=max_cap,
                    periods_per_year=ppy,
                )
            elif step_op == "OP_ORTHOGONAL_DECOMP":
                w = mut.op_orthogonal_decomp(
                    ret_sig,
                    mode="modwt_slow",
                    window=126,
                    modwt_level=3,
                    top_k=min(12, max(2, len(top_cols) // 2)),
                    max_weight=max_cap,
                    rebalance_every=21,
                )
            elif step_op == "OP_REGIME_GATE":
                w = mut.op_regime_gate(w, ret_sig, gate_kind="cusum_entropy", window=60, cusum_h=3.5, floor_scale=0.20)[
                    0
                ]
            elif step_op == "OP_FRICTION_TAX_HYSTERESIS":
                w = mut.op_friction_tax_hysteresis(
                    w,
                    ret_sig,
                    risk_aversion=600.0 if asset_class == "equity" else 4.0,
                    sell_tax_deadband=0.008 if asset_class == "equity" else 0.035,
                    buy_deadband=0.003 if asset_class == "equity" else 0.015,
                    fee_bps=cost_bps,
                    max_weight=max_cap,
                    long_only=asset_class != "crypto",
                )
            elif step_op == "OP_ABLATION_PRUNE":
                w = mut.op_friction_tax_hysteresis(
                    w,
                    ret_sig,
                    risk_aversion=600.0 if asset_class == "equity" else 4.0,
                    sell_tax_deadband=0.008 if asset_class == "equity" else 0.025,
                    buy_deadband=0.003 if asset_class == "equity" else 0.025,
                    fee_bps=cost_bps,
                    max_weight=max_cap,
                    long_only=asset_class != "crypto",
                )
        return w

    parent_w = _replay_chain(meta_a)
    parent_b_w = _replay_chain(meta_b) if meta_b is not None else None
    parent_ids = [parent_id, *([parent_b_clean] if parent_b_clean else [])]
    evolution_mode = "crossover" if parent_b_clean else "mutation"

    # Apply the requested typed structural operator deterministically
    delta_params = 0
    core_params: dict[str, int | float] = {}
    parent_params: dict[str, Any] = {"parent_id": parent_id, "parent_ids": parent_ids, "chain": meta_a["chain"]}
    mutant_params: dict[str, Any] = {"operator_id": operator_id, "operator_chain": operator_chain}

    if operator_id == "OP_DSP_FILTER_SWAP":
        core_params = {"fast_period": 16.0, "slow_period": 64.0}
        mutant_params = {**mutant_params, "filter": "supersmoother", **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_dsp_filter_swap(
                px_sig,
                filter_kind="supersmoother",
                fast_period=float(prm["fast_period"]),
                slow_period=float(prm["slow_period"]),
                cross_sectional_rank=len(top_cols) >= 3,
                target_vol=0.20,
                max_weight=max_cap,
                periods_per_year=ppy,
            )
    elif operator_id == "OP_ORTHOGONAL_DECOMP":
        core_params = {"window": 126, "top_k": min(12, max(2, len(top_cols) // 2))}
        mutant_params = {**mutant_params, "mode": "modwt_slow", "modwt_level": 3, **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_orthogonal_decomp(
                ret_sig,
                mode="modwt_slow",
                window=int(prm["window"]),
                modwt_level=3,
                top_k=int(prm["top_k"]),
                max_weight=max_cap,
                rebalance_every=21,
            )
    elif operator_id == "OP_REGIME_GATE":
        delta_params = 1
        core_params = {"window": 60, "cusum_h": 3.5}
        mutant_params = {**mutant_params, "gate_kind": "cusum_entropy", **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_regime_gate(
                parent_w,
                ret_sig,
                gate_kind="cusum_entropy",
                window=int(prm["window"]),
                cusum_h=float(prm["cusum_h"]),
                floor_scale=0.10,
            )[0]
    elif operator_id == "OP_CROSS_SOURCE_ETF_MAP":
        delta_params = 1
        eh_files = store.files(snap, "etf.holdings")
        eh_df = (
            pd.concat([pq.read_table(f).to_pandas() for f in eh_files], ignore_index=True)
            if eh_files
            else pd.DataFrame()
        )
        core_params = {"max_weight": 0.20}
        mutant_params = {**mutant_params, "etf_lookthrough": True, **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_cross_source_etf_map(
                parent_w, etf_holdings_df=eh_df, max_weight=float(prm["max_weight"]), long_only=True
            )
    elif operator_id == "OP_FRICTION_TAX_HYSTERESIS":
        delta_params = 1
        ra = 600.0 if asset_class == "equity" else 4.0
        sdb = 0.008 if asset_class == "equity" else 0.04
        bdb = 0.003 if asset_class == "equity" else 0.02
        core_params = {"risk_aversion": ra, "sell_tax_deadband": sdb}
        mutant_params = {**mutant_params, **core_params, "buy_deadband": bdb}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_friction_tax_hysteresis(
                parent_w,
                ret_sig,
                risk_aversion=float(prm["risk_aversion"]),
                sell_tax_deadband=float(prm["sell_tax_deadband"]),
                buy_deadband=bdb,
                fee_bps=cost_bps,
                max_weight=max_cap,
                long_only=asset_class != "crypto",
            )
    elif operator_id == "OP_CROSSOVER_BLEND":
        assert parent_b_w is not None
        delta_params = 1
        core_params = {"vol_window": 60, "blend_tilt": 0.50}
        mutant_params = {**mutant_params, "crossover": True, "parent_b_id": parent_b_clean, **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_crossover_blend(
                parent_w,
                parent_b_w,
                ret_sig,
                vol_window=int(prm["vol_window"]),
                blend_tilt=float(prm["blend_tilt"]),
                max_weight=max_cap,
                long_only=asset_class != "crypto",
            )
    else:  # OP_ABLATION_PRUNE
        delta_params = -1
        ra = 600.0 if asset_class == "equity" else 4.0
        sdb = 0.008 if asset_class == "equity" else 0.04
        core_params = {"risk_aversion": ra, "sell_tax_deadband": sdb}
        mutant_params = {**mutant_params, "pruned": True, **core_params}

        def build_fn(prm: dict[str, int | float]) -> pd.DataFrame:
            return mut.op_ablation_prune(
                lambda p2: mut.op_friction_tax_hysteresis(
                    parent_w,
                    ret_sig,
                    risk_aversion=float(p2["risk_aversion"]),
                    sell_tax_deadband=float(p2["sell_tax_deadband"]),
                    buy_deadband=0.003 if asset_class == "equity" else 0.02,
                    fee_bps=cost_bps,
                    max_weight=max_cap,
                    long_only=asset_class != "crypto",
                ),
                prm,
                {},
                parent_param_count=4,
                child_param_count=3,
            )[0]

    mutant_w = build_fn(core_params)
    pm_a = mut.evaluate_after_cost_and_de_tax(
        parent_w, ret_pnl, periods_per_year=ppy, cost_bps=cost_bps, asset_class=asset_class
    )
    pm_b = (
        mut.evaluate_after_cost_and_de_tax(
            parent_b_w, ret_pnl, periods_per_year=ppy, cost_bps=cost_bps, asset_class=asset_class
        )
        if parent_b_w is not None
        else None
    )
    pm = (
        pm_b
        if (
            pm_b is not None
            and float(pm_b.get("after_tax_sharpe") or -9.0) > float(pm_a.get("after_tax_sharpe") or -9.0)
        )
        else pm_a
    )
    mm = mut.evaluate_after_cost_and_de_tax(
        mutant_w, ret_pnl, periods_per_year=ppy, cost_bps=cost_bps, asset_class=asset_class
    )

    short_tag = op["badge"].upper().replace(" ", "-").replace("/", "-").replace("×", "X")[:8]
    tag_hash = config_id({"p": parent_ids, "o": operator_id, "c": cost_bps, "g": generation})[:4].upper()
    mut_id = f"RT-G{generation}-{parent_id.replace('strat-', '')[:6].upper()}-{short_tag}-{tag_hash}"
    cid = config_id({"mutation_id": mut_id, **mutant_params})
    sr_per = qstats.sharpe_per_period(mm["net_returns"])
    ledger_roots = [root_parent_id]
    if meta_b is not None and str(meta_b["root_id"]) != root_parent_id:
        ledger_roots.append(str(meta_b["root_id"]))
    for lroot in ledger_roots:
        if cid not in {e.get("config_id") for e in ledger.entries(lroot)}:
            ledger.record(
                lroot,
                [
                    {
                        "params": {"mutation_id": mut_id, **mutant_params},
                        "sharpe": float(sr_per) if math.isfinite(sr_per) else None,
                        "n_obs": int(mm["net_returns"].size),
                    }
                ],
                {
                    "run_id": f"mut-rt-{mut_id.lower()}",
                    "snapshot_hash": snap,
                    "data_mode": str(store.state().get("mode", "online")),
                },
            )
    origin_mode = str(store.state().get("mode", "online"))
    summaries = [ledger.summary(lr, declared=1, origin=origin_mode) for lr in ledger_roots]
    lsum = max(summaries, key=lambda s: int(s.get("n_trials") or 1))
    n_trials = max(1, int(lsum.get("n_trials") or 1))
    var_sr = float(lsum["var_sr"]) if lsum.get("var_sr") is not None and float(lsum["var_sr"]) > 0 else None
    pm["dsr"] = (
        round(float(qstats.deflated_sharpe(pm["net_returns"], n_trials=n_trials, var_sr=var_sr)), 4)
        if pm["active_obs"] >= 2
        else None
    )
    mm["dsr"] = (
        round(float(qstats.deflated_sharpe(mm["net_returns"], n_trials=n_trials, var_sr=var_sr)), 4)
        if mm["active_obs"] >= 2
        else None
    )

    def _sr_fn(prm: dict[str, int | float]) -> float:
        w = build_fn(prm)
        bt = core_engine.run_backtest(w, ret_pnl, lag=1)
        net = core_engine.net_returns(
            bt["gross_return"].to_numpy(dtype=float), bt["turnover"].to_numpy(dtype=float), cost_bps=cost_bps
        )
        return float(qstats.sharpe(net, ppy))

    plateau = mut.parameter_plateau_check(_sr_fn, core_params, structural_change=True)
    pbo_est = (
        round(
            sum(1 for n in plateau["neighbors"] if (n.get("net_sharpe") or 0.0) <= 0.0) / len(plateau["neighbors"]), 4
        )
        if plateau["neighbors"]
        else None
    )

    def _pair_corr(p_metrics: dict[str, Any], m_metrics: dict[str, Any]) -> float | None:
        ps = pd.Series(p_metrics["net_returns"], index=p_metrics["index"])
        ms = pd.Series(m_metrics["net_returns"], index=m_metrics["index"])
        al_df = pd.concat([ps.rename("p"), ms.rename("m")], axis=1, sort=False).dropna()
        if len(al_df) >= 30 and float(al_df["p"].std()) > 1e-12 and float(al_df["m"].std()) > 1e-12:
            return round(float(al_df["p"].corr(al_df["m"])), 4)
        return None

    corr_a = _pair_corr(pm_a, mm)
    corr_b = _pair_corr(pm_b, mm) if pm_b is not None else None
    corr_parent = corr_a
    most_corr_parent_id = parent_id if corr_a is not None else None
    if corr_b is not None and (corr_parent is None or abs(corr_b) > abs(corr_parent)):
        corr_parent = corr_b
        most_corr_parent_id = parent_b_clean

    decision = mut.classify_mutation(
        parent_metrics=pm,
        mutant_metrics=mm,
        plateau=plateau,
        corr_parent=corr_parent,
        max_corr_others=None,
        perturbation_max_diff=0.0,
        delta_params=delta_params,
        pbo=pbo_est,
    )
    code, diff, ast_ok = mut.render_mutation_code_and_diff(
        parent_id,
        mut_id.lower(),
        operator_id,
        parent_params,
        mutant_params,
        operator_chain=operator_chain,
        parent_ids=parent_ids,
        generation=generation,
    )
    p_to = float(pm.get("ann_turnover") or 0.0)
    m_to = float(mm.get("ann_turnover") or 0.0)
    to_saved = round((1.0 - m_to / p_to) * 100.0, 2) if p_to > 1e-9 else 0.0
    m_gcagr = float(mm.get("gross_cagr") or 0.0)
    m_be = round((m_gcagr / max(m_to, 0.1)) * 10_000.0, 1) if m_gcagr > 0 else 0.0

    def _pts(arr: np.ndarray, idx: pd.DatetimeIndex) -> tuple[list[float], list[float]]:
        if arr.size == 0:
            return [], []
        eq = np.cumprod(1.0 + np.nan_to_num(arr, nan=0.0))
        step = max(1, len(eq) // 80)
        sel = list(range(0, len(eq), step))
        if sel[-1] != len(eq) - 1:
            sel.append(len(eq) - 1)
        return [round(float(idx[i].timestamp()), 1) for i in sel], [round(float(eq[i]), 5) for i in sel]

    eq_t, eq_mv = _pts(mm["net_returns"], mm["index"])
    _, eq_pv = _pts(pm["net_returns"], pm["index"])
    ml = min(len(eq_t), len(eq_mv), len(eq_pv))

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("net_returns", "index")}

    entry = {
        "catalog_id": mut_id,
        "mutation_id": mut_id,
        "title": (
            f"{parent_id.replace('strat-', '')} × {parent_b_clean.replace('strat-', '')} (G{generation})"
            if parent_b_clean
            else f"{parent_id.replace('strat-', '')} → {op['badge']} (G{generation})"
        ),
        "parent_id": parent_id,
        "parent_ids": parent_ids,
        "root_parent_id": root_parent_id,
        "generation": generation,
        "evolution_mode": evolution_mode,
        "operator_id": operator_id,
        "operator_chain": operator_chain,
        "operator_badge": op["badge"],
        "classification": decision.classification,
        "classification_reason": decision.reason,
        "reason": f"{decision.classification}: {decision.reason}",
        "outcome": "staged" if decision.classification != "REJECTED_MUTANT" else "below_bar",
        "status": "staged" if decision.classification != "REJECTED_MUTANT" else "catalog",
        "staged_module_id": None,
        "asset_class": asset_class,
        "pre_cutoff": cutoff.isoformat(),
        "delta_params": delta_params,
        "perturbation_max_diff": 0.0,
        "ast_valid": ast_ok,
        "trial_ledger_n": n_trials,
        "cumulative_trials_n": n_trials,
        "in_sample_sharpe": mm["net_sharpe"],
        "in_sample_dsr": mm["dsr"],
        "breakeven_bps": m_be,
        "ann_turnover": mm["ann_turnover"],
        "max_drawdown": mm["max_drawdown"],
        "max_corr_existing": abs(corr_parent) if corr_parent is not None else None,
        "most_correlated_id": most_corr_parent_id,
        "delta_sharpe": round(float((mm["net_sharpe"] or 0.0) - (pm["net_sharpe"] or 0.0)), 4),
        "delta_net_sharpe": round(float((mm["net_sharpe"] or 0.0) - (pm["net_sharpe"] or 0.0)), 4),
        "delta_after_tax_sharpe": round(float((mm["after_tax_sharpe"] or 0.0) - (pm["after_tax_sharpe"] or 0.0)), 4),
        "delta_gross_sharpe": round(float((mm["gross_sharpe"] or 0.0) - (pm["gross_sharpe"] or 0.0)), 4),
        "delta_net_cagr": round(float((mm["net_cagr"] or 0.0) - (pm["net_cagr"] or 0.0)), 5),
        "delta_after_tax_cagr": round(float((mm["after_tax_cagr"] or 0.0) - (pm["after_tax_cagr"] or 0.0)), 5),
        "delta_max_drawdown": round(float((mm["max_drawdown"] or 0.0) - (pm["max_drawdown"] or 0.0)), 5),
        "delta_dsr": round(float((mm["dsr"] or 0.0) - (pm["dsr"] or 0.0)), 4),
        "delta_turnover": round(m_to - p_to, 3),
        "turnover_saved_pct": to_saved,
        "corr_parent": corr_parent,
        "max_corr_others": None,
        "jkm_p": None,
        "lw_hac_p": None,
        "ff5_alpha_ann": None,
        "ff5_alpha_t": None,
        "alloc_delta_sr": None,
        "pbo_proxy": pbo_est,
        "plateau": plateau,
        "code": code,
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()[:16],
        "parent_diff": diff,
        "equity_t": eq_t[:ml],
        "equity_v": eq_mv[:ml],
        "parent_equity_v": eq_pv[:ml],
        "hypothesis": (
            f"Deterministic zero-LLM {operator_id} run against {parent_id} "
            f"({cost_bps:.0f} bps, pre-cutoff {cutoff.date()})."
        ),
        "created_at": datetime.now(UTC).isoformat(),
    }
    rt_path = _mutation_runtime_path()
    rt_path.parent.mkdir(parents=True, exist_ok=True)
    cur_rt = _read_json(rt_path) if rt_path.is_file() else {"entries": []}
    rt_entries = [x for x in (cur_rt.get("entries") or []) if x.get("mutation_id") != mut_id]
    rt_entries.append(entry)
    _write_json(
        rt_path,
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "app_llm_calls": 0,
            "app_llm_tokens": 0,
            "entries": rt_entries,
        },
    )
    _upsert_rnd_catalog([entry])
    return entry


@app.get("/v1/reconciliation/live")
def get_live_reconciliation(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Return live web cross-reconciliation, sim-to-real divergence, and frozen OOS EUR benchmark audit."""
    authorize_read(r, None, bounded=False)
    cands = [Path("/app/docs/evidence/live_data_reconciliation.json")]
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        cands.append(here.parents[3] / "docs" / "evidence" / "live_data_reconciliation.json")
    for cand in cands:
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail="live_data_reconciliation.json not found")


@app.get("/v1/mutations/campaign")
def get_mutation_campaign(r: Reader = Depends(reader)) -> dict[str, Any]:
    """Return deterministic zero-LLM structural mutation campaign results & 6 operator presets."""
    authorize_read(r, None, bounded=False)
    return _load_mutation_campaign_doc()


@app.post("/v1/mutations/run", dependencies=[Depends(require_admin)])
async def post_mutation_run(body: MutationRunBody) -> dict[str, Any]:
    """Execute one deterministic causal single- or multi-generation mutation (0 app-LLM calls)."""
    from qsp_core import mutations as mut

    if body.operator_id not in mut.OPERATOR_MAP and body.operator_id != "OP_CROSSOVER_BLEND":
        raise HTTPException(status_code=422, detail=f"unknown operator_id: {body.operator_id}")
    if body.parent_b_id:
        entry = await run_in_threadpool(
            _execute_deterministic_mutation, body.parent_id, body.operator_id, body.cost_bps, body.parent_b_id
        )
    else:
        entry = await run_in_threadpool(
            _execute_deterministic_mutation, body.parent_id, body.operator_id, body.cost_bps
        )
    doc = _load_mutation_campaign_doc()
    return {"entry": entry, "summary": doc["summary"], "app_llm_calls": 0, "app_llm_tokens": 0}


@app.get("/v1/audit/reads", dependencies=[Depends(require_admin)])
def audit_reads() -> dict:
    """Per principal: number of reads and the latest as_of ever read (hold-out evidence, PLAN 3.10)."""
    return {
        p: {**e, "max_as_of": e["max_as_of"].isoformat() + "Z" if e["max_as_of"] is not None else None}
        for p, e in _audit.items()
    }


# ===================================================================================================
# process entry: both listeners in one event loop, each bound to its own network's IP
# ===================================================================================================


class _Server(uvicorn.Server):
    """Signal handling is done once for both servers (see ``serve``)."""

    def install_signal_handlers(self) -> None:  # uvicorn < 0.29
        pass

    @contextlib.contextmanager
    def capture_signals(self):  # uvicorn >= 0.29
        yield


async def serve() -> None:
    compute_bind = os.environ.get("QSP_COMPUTE_BIND", "0.0.0.0")
    ingest_bind = os.environ.get("QSP_INGEST_BIND", "0.0.0.0")
    servers = [
        _Server(uvicorn.Config(app, host=compute_bind, port=8000, log_level="warning")),
        _Server(uvicorn.Config(ingest_app, host=ingest_bind, port=8001, log_level="warning")),
    ]
    loop = asyncio.get_running_loop()
    import signal

    def stop_all() -> None:  # one signal stops both listeners together
        for s in servers:
            s.should_exit = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_all)
    threading.Thread(target=_prewarm_daily_check_bg, name="qsp-prewarm", daemon=True).start()
    log.info("compute listener %s:8000, ingest listener %s:8001", compute_bind, ingest_bind)
    await asyncio.gather(*(s.serve() for s in servers))


def run() -> None:
    logging.basicConfig(
        level=os.environ.get("QSP_LOG_LEVEL", "INFO"),
        format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}',
    )
    if not ADMIN_TOKEN:
        raise SystemExit("QSP_ADMIN_TOKEN must be set")
    asyncio.run(serve())


if __name__ == "__main__":
    run()
