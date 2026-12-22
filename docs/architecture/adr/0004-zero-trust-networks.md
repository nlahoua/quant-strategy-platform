# ADR 0004: Zero-trust networks and separate data-hub listeners

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

A backtest is only as trustworthy as its information boundary. Code that can reach the internet, or the
raw ingest path, can leak future information or exfiltrate data. Conventions do not enforce this; the
network does.

## Decision

Four fixed-name networks in 10.230.0.0/16. The range avoids the 172.30/16 range used by
`strangler-risk-platform`, whose network idea this repo builds on.

| Network | internal | Members | Purpose |
|---|---|---|---|
| `qsp_edge` | no | gateway | the **only** published port, `127.0.0.1:8088` |
| `qsp_compute` | **yes** | gateway, control-plane, data-hub (:8000), UI, **strategies** | causal read API, result writes |
| `qsp_ingest` | **yes** | control-plane, data-hub (:8001), **sources** | ingest sessions |
| `qsp_egress` | no | online sources (M2), `rnd` (planned) | the only path to the internet; `enable_icc=false` (M1) |

The data-hub runs **two uvicorn servers in one process**. Each binds to the data-hub's IP on exactly one
network. A strategy therefore cannot reach the ingest listener, even with the data-hub's IP address in
hand.

## Consequences

Gate G1 checks this from inside the containers:

- A strategy cannot reach the simulator (by DNS or TCP), the ingest listener (by IP or name), or the
  internet.
- The simulator cannot reach the internet, the strategies or the compute API.

Every container also runs with a read-only rootfs, `cap_drop: ALL`, `no-new-privileges`, a memory limit
and a non-root user.

## Amendment (M1)

- **No traffic between egress members.** `qsp_egress` is created with
  `com.docker.network.bridge.enable_icc=false`, so two online sources cannot talk to each other even though
  both reach the internet. `qsp up` recreates a legacy egress network if it was created without the option.
  Gate H proves it with a positive control: the same probe connects on an ordinary bridge and fails on
  `qsp_egress`.
- **Allowed zones per module kind** are part of contract 1.1 (`ALLOWED_NETWORKS`, `HOME_ZONE`) and are
  checked statically for every manifest and compose file, and at runtime by the isolation probes
  ([ADR 0016](0016-topology-without-the-socket.md)).
- Reads additionally need a token ([ADR 0018](0018-token-required-reads.md)); the network is no longer the
  only boundary.

## Amendment (M2.5, decision E19)

- **The control-plane is dual-homed on purpose, and says so.** It sits on `qsp_compute` and `qsp_ingest`
  because ingest modules must register and heartbeat. Until M2 one listener on `0.0.0.0:8000` served the whole
  API on both networks. Now there are two listeners in one process, the data-hub pattern: the **full API** is
  bound to the compute address (`10.230.10.11:8000`), a **lease-only API** to the ingest address
  (`10.230.20.11:8000`). The lease-only API routes `POST /v1/register`, `POST /v1/heartbeat`,
  `DELETE /v1/unregister` and a bare `/health`, and nothing else. Topology, registry, metrics, pipeline,
  gateway authorisation and the OpenAPI docs are not even routed there (404). Both listeners use port 8000, so
  every module keeps `http://control-plane:8000`, and Docker DNS selects the listener of the network the two
  share. The data-hub shares both networks with the control-plane and needs the full API (lease verify and
  resolve), so it addresses the compute IP explicitly instead of trusting DNS order.
  `scripts/verify_m2_5.py` (gate L) proves the restriction from inside `qsp-binance` and `qsp-simulator`, and
  checks the full API from a strategy.
- **Egress allowlist, stage 1 (contract 1.2).** Every module on `qsp_egress` declares `egress.allow`: exact
  host names, or `*.domain` for subdomains. The SDK's `HttpFetcher` refuses any other host before a
  connection is opened, also on a redirect hop, and the refusal is never retried. This is an **application
  control, not a network control**: `qsp_egress` itself still routes to any internet host, and a module that
  bypasses the SDK is not stopped. The map and the inspector label it "SDK" for that reason. Stage 2, an
  egress proxy with per-module pair networks that enforces the list on the network, is built only on request
  (E19).
