# ADR 0016: A live topology view without the Docker socket

- **Status:** accepted (M1)
- **Date:** 2026-12-19

## Context

A CTO-grade platform should be able to show what is running, on which network, talking to whom, and whether
the isolation actually holds. The obvious way, Docker's API, is excluded by ADR 0003: no container mounts
`/var/run/docker.sock`. A map that only echoes what modules *declare* would prove nothing.

## Decision

The map is built from four independent sources. None of them needs the socket:

| Source | What it proves | Where |
|---|---|---|
| **Declared** topology in the manifest (contract 1.1: `compose_project`, `networks`, `containers` with roles) | intent; validated statically (home zone required, forbidden zones rejected, `sandbox` has no network) | `qsp_core.contract`, `qsp_cli.conformance` |
| **Observed** zone from the registration and heartbeat source IP | the container really sits on the subnet it claims; a mismatch raises `isolation_violation` | control-plane `topology.zone_of` |
| **Isolation probes**, defined by the platform per zone, run by the module SDK after registration and every 300 s, reported via heartbeat | reachability from *inside* the container: allowed peers connect, forbidden ones (other zone's listener, simulator, gateway, the internet without `qsp_egress`) do not. One positive control per zone, so "all blocked" cannot pass by accident | `topology.probes_for`, `runtime.run_probes` |
| **Conformance** check of `/health`, manifest and `/metrics` after each registration | the contract endpoints answer | `topology.check_conformance` |

Containers the registry does not know (**shadow containers**) are found on the *host*, where the socket
belongs: `qsp doctor` inspects the platform networks and posts the result to `POST /v1/topology/shadow`
(admin token). The workbench renders everything in the *Architecture & Network Map* tab (physical and
logical view, live heartbeat, probe details, SVG export) and refreshes over SSE.

## Consequences

- Gate G7 measures it: a hot-plugged module is on the map **2.9–3.4 s** after its container starts, its
  probes report green ≤ **0.03 s** later, it disappears **at once** on SIGTERM, and a rogue container attached to
  `qsp_compute` by hand is reported as a shadow.
- Probes are TCP connects from inside the module; they cannot detect a filtered-but-open path that only a
  packet capture would see. That is accepted: zoning is enforced by `internal` networks and per-network
  listeners, the probes *verify* it continuously.
- A module that is not built on `qsp_core` runs the **lease-agent sidecar** (`qsp_core.lease_agent`), which
  registers on its behalf and gates readiness on the target's health. The Grafana module uses it.

## Amendment (M2.5): map v2 and new facts in the topology

- The map is rendered by v2 ([ADR 0022](0022-network-map-v2-elk.md)): ELK.js layout in a Web Worker, Preact SVG
  renderer, and layout rules checked by code.
- `/v1/topology` additionally reports the control-plane's and the data-hub's **listeners** per network (scope
  `full` / `lease`, `causal reads` / `ingest`). For every module on `qsp_egress` it also reports the
  **egress allowlist** with `enforced_by: "sdk"` (contract 1.2, [ADR 0004](0004-zero-trust-networks.md)).
