"""Event-driven scheduler: refresh sources -> commit snapshot -> run strategies (DAG from the capability graph)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from qsp_core.contract import PARTITIONED_CAPABILITIES

from .events import EventBus
from .registry import Lease, Registry

log = logging.getLogger("qsp.scheduler")

CORE_REQUIREMENTS = {"macro.us.rates"}  # the compare-engine needs a risk-free rate
INTERNAL_CAPS = {
    "strategy.returns",
    "strategy.signals",
    "portfolio.holdings",
    "universe.active_basket",
    "portfolio.approved_orders",
}
JOB_TIMEOUT_S = 1800.0  # an online backfill (years of 5-minute bars) can take several minutes


class PipelineError(RuntimeError):
    pass


@dataclass
class Pipeline:
    pipeline_id: str
    modules: list[str] | None
    refresh: bool
    status: str = "running"
    started_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    finished_at: str | None = None
    data_mode: str | None = None
    snapshot_hash: str | None = None
    as_of: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    runs: dict[str, dict[str, Any]] = field(default_factory=dict)
    error: str | None = None

    def step(self, name: str, **info: Any) -> None:
        self.steps.append({"step": name, "ts": datetime.now(UTC).isoformat(), **info})


def native_mode(lease: Lease) -> str:
    """The mode a source ingests in: simulated for offline generators, online for internet ingestors."""
    return "simulated" if "simulated" in lease.manifest.data_modes else "online"


def runs_in(lease: Lease, data_mode: str) -> bool:
    """A consumer declares the data modes it can run in (``data_modes``); e.g. a strategy whose universe source
    needs a contact address is not scheduled in online mode until that source is configured."""
    return data_mode in lease.manifest.data_modes


def resolve_capabilities(leases: list[Lease], data_mode: str, routing: dict[str, str] | None = None) -> dict[str, Any]:
    """Capability graph: who needs what, who provides it in ``data_mode``, what is missing – and the refresh plan
    (which source refreshes which capabilities in which native mode).

    hybrid: every routed capability comes from its routed source (in that source's native mode); everything else
    from the simulated sources. A route to a source that is not registered is reported as missing."""
    routing = routing or {}
    consumers = [
        lease
        for lease in leases
        if lease.manifest.kind in ("strategy", "allocator", "risk_gatekeeper", "universe") and runs_in(lease, data_mode)
    ]
    all_sources = {lease.module_id: lease for lease in leases if lease.manifest.kind == "source"}
    required: dict[str, list[str]] = {cap: ["platform"] for cap in CORE_REQUIREMENTS}
    for lease in consumers:
        for cap in lease.manifest.capabilities_required:
            if cap in INTERNAL_CAPS or cap.startswith("strategy."):
                continue  # produced inside the platform by strategies, data-hub or universe-selector
            required.setdefault(cap, []).append(lease.module_id)

    provided: dict[str, list[str]] = {}
    partitions_map: dict[str, dict[str, list[str]]] = {}
    plan: dict[str, dict[str, Any]] = {}
    if data_mode == "hybrid":
        for cap, module_id in sorted(routing.items()):
            base_cap, part_sel = cap.split("/", 1) if "/" in cap else (cap, None)
            src = all_sources.get(module_id)
            if src is None or base_cap not in src.manifest.capabilities_provided:
                continue
            if module_id not in provided.setdefault(base_cap, []):
                provided[base_cap].append(module_id)
            if base_cap in PARTITIONED_CAPABILITIES:
                parts = (
                    [part_sel]
                    if part_sel
                    else src.manifest.partitions_provided.get(base_cap) or list(PARTITIONED_CAPABILITIES[base_cap][1])
                )
                for p in parts:
                    partitions_map.setdefault(base_cap, {}).setdefault(p, []).append(module_id)
            item = plan.setdefault(
                module_id, {"module_id": module_id, "data_mode": native_mode(src), "capabilities": []}
            )
            if base_cap not in item["capabilities"]:
                item["capabilities"].append(base_cap)
        for src in all_sources.values():
            if "simulated" not in src.manifest.data_modes:
                continue
            caps = [c for c in src.manifest.capabilities_provided if c not in routing]
            for cap in caps:
                if src.module_id not in provided.setdefault(cap, []):
                    provided[cap].append(src.module_id)
                if cap in PARTITIONED_CAPABILITIES:
                    parts = src.manifest.partitions_provided.get(cap) or list(PARTITIONED_CAPABILITIES[cap][1])
                    for p in parts:
                        if f"{cap}/{p}" not in routing:
                            partitions_map.setdefault(cap, {}).setdefault(p, []).append(src.module_id)
            if caps:
                item = plan.setdefault(
                    src.module_id, {"module_id": src.module_id, "data_mode": "simulated", "capabilities": []}
                )
                item["capabilities"] += [c for c in caps if c not in item["capabilities"]]
    else:
        in_mode = [src for src in all_sources.values() if data_mode in src.manifest.data_modes]
        for src in in_mode:
            for cap in src.manifest.capabilities_provided:
                if src.module_id not in provided.setdefault(cap, []):
                    provided[cap].append(src.module_id)
                if cap in PARTITIONED_CAPABILITIES:
                    parts = src.manifest.partitions_provided.get(cap) or list(PARTITIONED_CAPABILITIES[cap][1])
                    for p in parts:
                        partitions_map.setdefault(cap, {}).setdefault(p, []).append(src.module_id)
        for src in in_mode:
            # One writer per capability (or per (capability, partition) for partitioned capabilities).
            caps = []
            for c in src.manifest.capabilities_provided:
                if c in PARTITIONED_CAPABILITIES:
                    parts = src.manifest.partitions_provided.get(c) or list(PARTITIONED_CAPABILITIES[c][1])
                    disjoint_ok = all(
                        len(partitions_map.get(c, {}).get(p, [])) == 1
                        or routing.get(f"{c}/{p}") == src.module_id
                        or routing.get(c) == src.module_id
                        for p in parts
                    )
                    if disjoint_ok or routing.get(c) == src.module_id:
                        caps.append(c)
                elif len(provided[c]) == 1 or routing.get(c) == src.module_id:
                    caps.append(c)
            if caps:
                full = len(caps) == len(src.manifest.capabilities_provided)
                plan[src.module_id] = {
                    "module_id": src.module_id,
                    "data_mode": data_mode,
                    "capabilities": None if full else caps,
                }
    # Surface internal platform/module-produced capabilities in the live capability graph.
    provided.setdefault("portfolio.holdings", ["data-hub"])
    provided.setdefault("portfolio.approved_orders", ["data-hub"])
    for lease in leases:
        if lease.manifest.kind == "universe":
            for cap in lease.manifest.capabilities_provided:
                provided.setdefault(cap, []).append(lease.module_id)
    conflicts: dict[str, list[str]] = {}
    if data_mode != "hybrid":
        for cap, who in provided.items():
            if len(who) <= 1 or routing.get(cap) in who:
                continue
            if cap in PARTITIONED_CAPABILITIES:
                for p, p_who in partitions_map.get(cap, {}).items():
                    if len(p_who) > 1 and routing.get(f"{cap}/{p}") not in p_who:
                        conflicts[f"{cap}/{p}"] = p_who
            else:
                conflicts[cap] = who
    missing = {cap: who for cap, who in required.items() if cap not in provided}
    return {
        "data_mode": data_mode,
        "routing": routing if data_mode == "hybrid" else {},
        "required": required,
        "provided": provided,
        "partitions_provided": partitions_map,
        "missing": missing,
        "conflicts": conflicts,
        "sources": list(plan),
        "plan": list(plan.values()),
        "consumers": [c.module_id for c in consumers],
    }


class Scheduler:
    def __init__(self, registry: Registry, bus: EventBus, datahub_url: str, admin_token: str, auto_run: bool):
        self.registry = registry
        self.bus = bus
        self.datahub_url = datahub_url.rstrip("/")
        self.admin = {"Authorization": f"Bearer {admin_token}"}
        self.auto_run = auto_run
        self.pipelines: dict[str, Pipeline] = {}
        self._lock = asyncio.Lock()

    # ---- data-hub helpers -------------------------------------------------------------------
    async def _hub(self, client: httpx.AsyncClient, method: str, path: str, **kw: Any) -> dict[str, Any]:
        resp = await client.request(method, f"{self.datahub_url}{path}", headers=self.admin, **kw)
        if resp.status_code >= 400:
            raise PipelineError(f"data-hub {method} {path}: {resp.status_code} {resp.text[:300]}")
        return resp.json()

    async def _job(self, client: httpx.AsyncClient, lease: Lease, endpoint: str, body: dict[str, Any]) -> dict:
        base = f"http://{lease.address}"
        headers = {"Authorization": f"Bearer {lease.lease_token}"}
        resp = await client.post(f"{base}{endpoint}", json=body, headers=headers)
        if resp.status_code >= 400:
            raise PipelineError(f"{lease.module_id} {endpoint}: {resp.status_code} {resp.text[:300]}")
        run_id = body["run_id"]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + JOB_TIMEOUT_S
        poll_errors = 0
        while loop.time() < deadline:
            await asyncio.sleep(0.5)
            try:
                r_poll = await client.get(f"{base}/v1/runs/{run_id}")
                r_poll.raise_for_status()
                status = r_poll.json()
                poll_errors = 0
            except httpx.HTTPError as exc:
                poll_errors += 1
                if poll_errors >= 6:
                    raise PipelineError(f"{lease.module_id} poll failed ({exc.__class__.__name__}): {exc}") from exc
                await asyncio.sleep(1.0)
                continue
            if status["status"] != "running":
                return status
        raise PipelineError(f"{lease.module_id} timed out")

    # ---- pipeline ---------------------------------------------------------------------------
    def start(self, modules: list[str] | None = None, refresh: bool = True, as_of: str | None = None) -> Pipeline:
        pipe = Pipeline(pipeline_id=uuid.uuid4().hex[:12], modules=modules, refresh=refresh)
        self.pipelines[pipe.pipeline_id] = pipe
        asyncio.get_running_loop().create_task(self._run(pipe, as_of))
        return pipe

    async def _run(self, pipe: Pipeline, as_of: str | None) -> None:
        self.bus.publish("pipeline_started", {"pipeline_id": pipe.pipeline_id, "modules": pipe.modules})
        async with self._lock:  # one pipeline at a time keeps snapshots and runs consistent
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    await self._execute(client, pipe, as_of)
                pipe.status = "succeeded" if all(r["status"] == "succeeded" for r in pipe.runs.values()) else "failed"
            except Exception as exc:
                log.exception("pipeline %s failed", pipe.pipeline_id)
                pipe.status, pipe.error = "failed", str(exc)
            finally:
                pipe.finished_at = datetime.now(UTC).isoformat()
                self.bus.publish(
                    "pipeline_finished",
                    {
                        "pipeline_id": pipe.pipeline_id,
                        "status": pipe.status,
                        "error": pipe.error,
                        "snapshot_hash": pipe.snapshot_hash,
                    },
                )

    async def _execute(self, client: httpx.AsyncClient, pipe: Pipeline, as_of: str | None) -> None:
        state = await self._hub(client, "GET", "/v1/state")
        mode = state["mode"]
        pipe.data_mode = mode
        leases = self.registry.leases()
        strategies = [lease for lease in leases if lease.manifest.kind in ("strategy", "allocator")]
        if pipe.modules:
            strategies = [lease for lease in strategies if lease.module_id in pipe.modules]
        for lease in [s for s in strategies if not runs_in(s, mode)]:
            pipe.step("skipped", module_id=lease.module_id, reason=f"does not run in data mode {mode}")
        strategies = [s for s in strategies if runs_in(s, mode)]

        if mode == "replay":
            snapshot = state.get("replay_snapshot")
            if not snapshot:
                raise PipelineError("replay mode needs a frozen snapshot (qsp snapshot freeze)")
            pipe.step("replay", snapshot_hash=snapshot)
        else:
            snapshot = state.get("active_snapshots", {}).get(mode)
            if pipe.refresh or not snapshot:
                graph = resolve_capabilities(leases, mode, state.get("routing") or {})
                if graph["missing"]:
                    raise PipelineError(f"unresolved capabilities in mode {mode}: {graph['missing']}")
                if graph["conflicts"]:
                    raise PipelineError(
                        f"several providers in mode {mode}: {graph['conflicts']} – pick one per capability in "
                        "qsp.toml [data.routing]"
                    )
                seed = state.get("rng_seed")

                async def refresh_one(item: dict[str, Any]) -> None:
                    src = self.registry.get(item["module_id"])
                    if src is None:
                        raise PipelineError(f"source {item['module_id']} disappeared before its refresh")
                    run_id = f"refresh-{uuid.uuid4().hex[:10]}"
                    self.bus.publish(
                        "source_refresh_started",
                        {"module_id": src.module_id, "run_id": run_id, "data_mode": item["data_mode"]},
                    )
                    body = {
                        "run_id": run_id,
                        "data_mode": item["data_mode"],
                        "rng_seed": seed if item["data_mode"] == "simulated" else None,
                        "capabilities": item["capabilities"],
                    }
                    res = await self._job(client, src, "/v1/refresh", body)
                    if res["status"] != "succeeded":
                        caps = set(item["capabilities"] or src.manifest.capabilities_provided)
                        if caps & set(graph["required"]):
                            raise PipelineError(f"source {src.module_id} failed: {res.get('error')}")
                        # nobody consumes what it provides: keep its last delivery and go on, visibly
                        pipe.step("refresh_failed", module_id=src.module_id, error=res.get("error"), required=False)
                        self.bus.publish(
                            "source_refresh_failed", {"module_id": src.module_id, "error": res.get("error")}
                        )
                        return
                    pipe.step("refresh", module_id=src.module_id, data_mode=item["data_mode"], result=res.get("result"))
                    self.bus.publish("source_refreshed", {"module_id": src.module_id, "run_id": run_id})

                # sources are independent of each other: refresh them concurrently (online fetches dominate)
                await asyncio.gather(*(refresh_one(item) for item in graph["plan"]))
                commit = await self._hub(client, "POST", "/v1/snapshots/commit", json={"data_mode": mode})
                snapshot = commit["snapshot_hash"]
                pipe.step("snapshot_committed", snapshot_hash=snapshot, quarantined=commit.get("quarantined"))
                self.bus.publish("snapshot_committed", {"snapshot_hash": snapshot, "data_mode": mode})
        pipe.snapshot_hash = snapshot
        manifest = await self._hub(client, "GET", f"/v1/snapshots/{snapshot}")
        run_as_of = as_of or manifest["max_event_time"]
        pipe.as_of = run_as_of
        in_snapshot = set(manifest.get("capabilities", {}))
        runnable = []
        for lease in strategies:
            lacking = sorted(
                c
                for c in lease.manifest.capabilities_required
                if c not in INTERNAL_CAPS and not c.startswith("strategy.") and c not in in_snapshot
            )
            if lacking:  # e.g. replay of a snapshot frozen before the module existed
                pipe.step("skipped", module_id=lease.module_id, reason=f"snapshot lacks {lacking}")
            else:
                runnable.append(lease)
        strategies = runnable

        async def run_one(lease: Lease) -> None:
            run_id = f"{lease.module_id}-{uuid.uuid4().hex[:8]}"
            pipe.runs[lease.module_id] = {"run_id": run_id, "status": "running"}
            self.bus.publish("run_started", {"module_id": lease.module_id, "run_id": run_id, "data_mode": mode})
            body = {
                "run_id": run_id,
                "snapshot_hash": snapshot,
                "data_mode": mode,
                "as_of": run_as_of,
                "rng_seed": manifest.get("rng_seed"),
                "params": {},
            }
            try:
                res = await self._job(client, lease, "/v1/run", body)
                pipe.runs[lease.module_id] = {"run_id": run_id, "status": res["status"], "error": res.get("error")}
            except Exception as exc:
                err_msg = str(exc) or exc.__class__.__name__
                pipe.runs[lease.module_id] = {"run_id": run_id, "status": "failed", "error": err_msg}
            self.bus.publish(
                "run_finished", {"module_id": lease.module_id, **pipe.runs[lease.module_id], "data_mode": mode}
            )

        stage1 = [lease for lease in strategies if lease.manifest.kind != "allocator"]
        stage2 = [lease for lease in strategies if lease.manifest.kind == "allocator"]
        if stage1:
            # Bound concurrent strategy fan-out to prevent 10+ simultaneous Arrow reads OOM-spiking data-hub.
            sem = asyncio.Semaphore(2)

            async def _run_bounded(lease: Lease) -> None:
                async with sem:
                    await run_one(lease)

            await asyncio.gather(*(_run_bounded(lease) for lease in stage1))
        if stage2:
            # Allocators consume strategy.returns written in stage 1 (DAG ordering).
            await asyncio.gather(*(run_one(lease) for lease in stage2))

    # ---- event-driven hot-plug ---------------------------------------------------------------
    async def on_module_added(self, lease: Lease) -> None:
        """A strategy that appears while a snapshot is active is backtested automatically."""
        if not self.auto_run or lease.manifest.kind not in ("strategy", "allocator"):
            return
        await asyncio.sleep(1.0)  # let the module finish its own startup
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                state = await self._hub(client, "GET", "/v1/state")
                snapshot = (
                    state.get("replay_snapshot")
                    if state["mode"] == "replay"
                    else state.get("active_snapshots", {}).get(state["mode"])
                )
                if not snapshot:
                    return
                runs = await self._hub(
                    client,
                    "GET",
                    "/v1/runs",
                    params={"module_id": lease.module_id, "snapshot": snapshot, "data_mode": state["mode"]},
                )
                if runs:
                    return  # already has results for this snapshot (e.g. re-registration)
        except Exception as exc:
            log.warning("auto-run check failed for %s: %s", lease.module_id, exc)
            return
        log.info("auto-run %s on snapshot %s", lease.module_id, snapshot[:12])
        self.start(modules=[lease.module_id], refresh=False)
