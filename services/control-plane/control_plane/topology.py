"""Zero-socket topology: zones, platform-defined isolation probes, conformance checks and the live map.

Nothing here talks to Docker. The control-plane knows the platform's networks from its configuration, sees
the source IP of every registration and heartbeat (it has a fixed address in each internal network), reads
the declared topology from the manifests and checks the core services over HTTP. What a socket-less view
cannot see – containers that neither register nor appear in a manifest – is reported by ``qsp doctor`` from
the host (shadow containers) and merged into the map with its timestamp.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from qsp_core.contract import HOME_ZONE, ModuleManifest

from .registry import Lease

log = logging.getLogger("qsp.topology")

COMPUTE_PREFIX = os.environ.get("QSP_COMPUTE_PREFIX", "10.230.10")
INGEST_PREFIX = os.environ.get("QSP_INGEST_PREFIX", "10.230.20")
EDGE_SUBNET = os.environ.get("QSP_EDGE_SUBNET", "10.230.30.0/24")
EGRESS_SUBNET = os.environ.get("QSP_EGRESS_SUBNET", "10.230.40.0/24")
WEB_PORT = os.environ.get("WEB_PORT", "8088")

ZONES: list[dict[str, Any]] = [
    {
        "id": "qsp_egress",
        "subnet": EGRESS_SUBNET,
        "internal": False,
        "icc": False,
        "purpose": "outbound internet for online ingestors and the R&D LLM client; no container-to-container traffic",
    },
    {
        "id": "qsp_ingest",
        "subnet": f"{INGEST_PREFIX}.0/24",
        "internal": True,
        "icc": True,
        "purpose": "sources push to the data-hub ingest listener; unreachable for strategies",
    },
    {
        "id": "qsp_compute",
        "subnet": f"{COMPUTE_PREFIX}.0/24",
        "internal": True,
        "icc": True,
        "purpose": "strategies, meta and platform modules read causally (as_of) from the data-hub compute listener",
    },
    {
        "id": "qsp_edge",
        "subnet": EDGE_SUBNET,
        "internal": False,
        "icc": True,
        "purpose": f"the platform's only published port (127.0.0.1:{WEB_PORT} → gateway)",
    },
]
_ZONE_NETS = {z["id"]: ipaddress.ip_network(z["subnet"]) for z in ZONES}

CORE: list[dict[str, Any]] = [
    {
        "name": "qsp-gateway",
        "component": "gateway",
        "networks": ["qsp_edge", "qsp_compute"],
        "health": "http://gateway:8080/healthz",
        "detail": f"single entry point · 127.0.0.1:{WEB_PORT} → :8080 · auth_request against the registry",
    },
    {
        "name": "qsp-control-plane",
        "component": "control-plane",
        "networks": ["qsp_compute", "qsp_ingest"],
        "health": None,  # this process
        "detail": f"full API {COMPUTE_PREFIX}.11:8000 · lease-only API {INGEST_PREFIX}.11:8000 · registry · HTTP-SD",
        # E19: dual-homed on purpose; on qsp_ingest only the lease lifecycle is routed
        "listeners": [
            {"network": "qsp_compute", "address": f"{COMPUTE_PREFIX}.11:8000", "scope": "full"},
            {
                "network": "qsp_ingest",
                "address": f"{INGEST_PREFIX}.11:8000",
                "scope": "lease",
                "paths": ["/v1/register", "/v1/heartbeat", "/v1/unregister", "/health"],
            },
        ],
    },
    {
        "name": "qsp-data-hub",
        "component": "data-hub",
        "networks": ["qsp_compute", "qsp_ingest"],
        "health": "http://data-hub:8000/health",
        "detail": f"compute API {COMPUTE_PREFIX}.10:8000 · ingest API {INGEST_PREFIX}.10:8001 · bitemporal store",
        "listeners": [
            {"network": "qsp_compute", "address": f"{COMPUTE_PREFIX}.10:8000", "scope": "causal reads"},
            {"network": "qsp_ingest", "address": f"{INGEST_PREFIX}.10:8001", "scope": "ingest"},
        ],
    },
    {
        "name": "qsp-ui-workbench",
        "component": "ui-workbench",
        "networks": ["qsp_compute"],
        "health": "http://ui-workbench:8080/",
        "detail": "static SPA behind the gateway",
    },
]


def zone_of(ip: str | None) -> str | None:
    """Map a source IP to the platform network it came from (None if it is in none of them)."""
    if not ip:
        return None
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return None
    for zone, net in _ZONE_NETS.items():
        if addr in net:
            return zone
    return None


def declared_networks(m: ModuleManifest) -> list[str]:
    return list(m.topology.networks) if m.topology else [HOME_ZONE[m.kind]]


def probes_for(m: ModuleManifest) -> list[dict[str, Any]]:
    """The probe list of a module's zone. Defined by the platform, never by the module.

    Each zone gets at least one ``reachable`` positive control, so a green result cannot come from a network
    stack that reaches nothing at all."""
    nets = set(declared_networks(m))
    probes: list[dict[str, Any]] = []
    home = HOME_ZONE[m.kind]
    if home == "qsp_compute":
        probes += [
            {"name": "data-hub compute API", "host": "data-hub", "port": 8000, "expect": "reachable"},
            {"name": "data-hub ingest listener", "host": f"{INGEST_PREFIX}.10", "port": 8001, "expect": "blocked"},
            {"name": "ingest port on compute address", "host": "data-hub", "port": 8001, "expect": "blocked"},
            {"name": "simulator (source)", "host": "simulator", "port": 8080, "expect": "blocked"},
        ]
    else:  # qsp_ingest
        probes += [
            {"name": "data-hub ingest listener", "host": "data-hub", "port": 8001, "expect": "reachable"},
            {"name": "data-hub compute API", "host": f"{COMPUTE_PREFIX}.10", "port": 8000, "expect": "blocked"},
            {"name": "compute port on ingest address", "host": "data-hub", "port": 8000, "expect": "blocked"},
            {"name": "gateway", "host": "gateway", "port": 8080, "expect": "blocked"},
        ]
    if "qsp_egress" not in nets:
        probes.append({"name": "internet", "host": "1.1.1.1", "port": 443, "expect": "blocked"})
    return probes


# --------------------------------------------------------------------------------------------------
# conformance: every registered module answers its contract endpoints (invariant 9)
# --------------------------------------------------------------------------------------------------


async def check_conformance(lease: Lease, attempts: int = 12, delay: float = 0.5) -> dict[str, Any]:
    """GET health, manifest and metrics of a freshly registered module. A module registers from inside its
    startup, possibly before its HTTP socket is bound – hence the short retry window."""
    m = lease.manifest
    base = f"http://{lease.address}"
    checks: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=3.0) as client:
        for i in range(attempts):
            checks = []
            try:
                r = await client.get(base + m.endpoints.health)
                checks.append({"check": "health", "ok": r.status_code == 200, "detail": r.status_code})
                if m.endpoints.manifest:
                    r = await client.get(base + m.endpoints.manifest)
                    served = r.json() if r.status_code == 200 else {}
                    same = all(served.get(k) == getattr(m, k) for k in ("module_id", "kind", "version", "contract"))
                    detail = "matches registration" if same else served
                    checks.append({"check": "manifest", "ok": same, "detail": detail})
                r = await client.get(base + m.endpoints.metrics)
                exposition = r.status_code == 200 and ("# TYPE" in r.text or "# HELP" in r.text)
                checks.append({"check": "metrics", "ok": exposition, "detail": f"{r.status_code}, {len(r.text)} bytes"})
                if all(c["ok"] for c in checks):
                    break
            except httpx.HTTPError as exc:
                checks = [{"check": "reachable", "ok": False, "detail": exc.__class__.__name__}]
            if i < attempts - 1:
                await asyncio.sleep(delay)
    return {
        "status": "passed" if checks and all(c["ok"] for c in checks) else "failed",
        "checked_at": datetime.now(UTC).isoformat(),
        "checks": checks,
    }


# --------------------------------------------------------------------------------------------------
# core health (polled in the background, so the map never waits for it)
# --------------------------------------------------------------------------------------------------


class CoreHealth:
    def __init__(self) -> None:
        self.status: dict[str, dict[str, Any]] = {c["name"]: {"status": "unknown", "checked_at": None} for c in CORE}

    async def poll_once(self, client: httpx.AsyncClient) -> None:
        for c in CORE:
            if c["health"] is None:
                status = "healthy"
            else:
                try:
                    r = await client.get(c["health"], timeout=1.5)
                    status = "healthy" if r.status_code < 400 else "unhealthy"
                except httpx.HTTPError:
                    status = "unreachable"
            self.status[c["name"]] = {"status": status, "checked_at": datetime.now(UTC).isoformat()}

    async def loop(self, interval: float = 3.0) -> None:
        async with httpx.AsyncClient() as client:
            while True:
                try:
                    await self.poll_once(client)
                except Exception:  # never let the poller die
                    log.exception("core health poll failed")
                await asyncio.sleep(interval)


# --------------------------------------------------------------------------------------------------
# the map
# --------------------------------------------------------------------------------------------------


def _flows(leases: list[Lease]) -> list[dict[str, Any]]:
    flows: list[dict[str, Any]] = [
        {"from": "browser", "to": "qsp-gateway", "label": "HTTP", "zone": "qsp_edge", "kind": "core"},
        {"from": "qsp-gateway", "to": "qsp-ui-workbench", "label": "/", "zone": "qsp_compute", "kind": "core"},
        {"from": "qsp-gateway", "to": "qsp-data-hub", "label": "/api/data", "zone": "qsp_compute", "kind": "core"},
        {
            "from": "qsp-gateway",
            "to": "qsp-control-plane",
            "label": "/api/control",
            "zone": "qsp_compute",
            "kind": "core",
        },
    ]
    for lease in leases:
        m = lease.manifest
        if m.kind == "source":
            for cap in m.capabilities_provided:
                flows.append(
                    {"from": m.module_id, "to": "qsp-data-hub", "label": cap, "zone": "qsp_ingest", "kind": "data"}
                )
        else:
            for cap in m.capabilities_required:
                flows.append(
                    {"from": "qsp-data-hub", "to": m.module_id, "label": cap, "zone": "qsp_compute", "kind": "data"}
                )
            for cap in m.capabilities_provided:
                if cap in (
                    "strategy.returns",
                    "portfolio.target_weights",
                    "universe.active_basket",
                    "portfolio.proposals",
                    "portfolio.approved_orders",
                    "rnd.trials",
                ):
                    label = (
                        "active basket"
                        if cap == "universe.active_basket"
                        else "R&D trial ledger"
                        if cap == "rnd.trials"
                        else "approved orders (gatekeeper)"
                        if cap == "portfolio.approved_orders"
                        else "results (envelope)"
                    )
                    flows.append(
                        {
                            "from": m.module_id,
                            "to": "qsp-data-hub",
                            "label": label,
                            "zone": "qsp_compute",
                            "kind": "result",
                        }
                    )
        if m.kind == "observability":
            flows.append(
                {
                    "from": m.module_id,
                    "to": "qsp-control-plane",
                    "label": "http_sd · metrics proxy",
                    "zone": "qsp_compute",
                    "kind": "telemetry",
                }
            )
    return flows


def module_view(
    lease: Lease,
    leases: list[Lease],
    ttl: float,
    now: float,
    egress_stage: str = "sdk",
) -> dict[str, Any]:
    m = lease.manifest
    base = lease.public(ttl, now)
    caps_by_module = {x.module_id: x.manifest for x in leases}
    upstream = sorted(
        {
            other.module_id
            for other in caps_by_module.values()
            if other.module_id != m.module_id and set(other.capabilities_provided) & set(m.capabilities_required)
        }
    )
    downstream = sorted(
        {
            other.module_id
            for other in caps_by_module.values()
            if other.module_id != m.module_id and set(m.capabilities_provided) & set(other.capabilities_required)
        }
    )
    networks = declared_networks(m)
    expected_zone = HOME_ZONE[m.kind]
    zone_ok = lease.observed_zone == expected_zone if lease.observed_zone else None
    return {
        **base,
        "topology": {
            "declared": m.topology is not None,
            "compose_project": m.topology.compose_project if m.topology else f"qsp-mod-{m.module_id}",
            "networks": networks,
            "containers": (
                [c.model_dump() for c in m.topology.containers]
                if m.topology and m.topology.containers
                else [{"name": f"qsp-{m.module_id}", "role": "main", "networks": networks}]
            ),
            "upstream": upstream,
            "downstream": downstream,
            "expected_zone": expected_zone,
            "observed_zone": lease.observed_zone,
            "source_ip": lease.source_ip,
            "zone_ok": zone_ok,
            # E19: stage 1 = SDK allowlist, stage 2 = opt-in egress proxy overlay active on qsp_egress
            "egress": {"allow": list(m.egress.allow), "enforced_by": egress_stage} if m.egress else None,
        },
        "isolation": lease.probe_report or {"status": "pending", "results": [], "probes": len(lease.probes)},
        "conformance": lease.conformance,
    }


def build(
    leases: list[Lease], ttl: float, now: float, core: CoreHealth, shadow: dict[str, Any] | None
) -> dict[str, Any]:
    stage2 = any(
        str(c.get("class")) == "overlay" and "qsp-egress-proxy" in str(c.get("name"))
        for c in (shadow or {}).get("containers", [])
    )
    egress_stage = "network_stage_2" if stage2 else "sdk"
    modules = [module_view(lease, leases, ttl, now, egress_stage=egress_stage) for lease in leases]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "monotonic": time.monotonic(),
        "lease_ttl_seconds": ttl,
        "zones": [*ZONES, {"id": "none", "subnet": None, "internal": True, "icc": False, "purpose": "sandbox only"}],
        "core": [{**c, **core.status.get(c["name"], {})} for c in CORE],
        "modules": modules,
        "flows": _flows(leases),
        "shadow": shadow or {"checked_at": None, "containers": [], "source": "qsp doctor (host side)"},
        "summary": {
            "modules": len(modules),
            "zone_mismatches": sum(1 for x in modules if x["topology"]["zone_ok"] is False),
            "probe_violations": sum(1 for x in modules if x["isolation"].get("status") == "red"),
            "conformance_failures": sum(1 for x in modules if x["conformance"].get("status") == "failed"),
            "shadow_containers": sum(
                1 for c in (shadow or {}).get("containers", []) if c.get("class", "shadow") == "shadow"
            ),
        },
    }
