# ADR 0003: Discovery without the Docker socket (TTL leases, HTTP-SD, events)

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

The usual way to find containers dynamically is to mount `/var/run/docker.sock` into a discovery
service, as Traefik or Prometheus' docker_sd do. That socket is root on the host. A research platform
that runs third-party strategy code must not hand it to any container.

## Decision

**No container mounts the Docker socket.** Gate G1 checks this on every run. Instead, modules announce
themselves:

- **Register.** `POST /v1/register` with the module's manifest. The answer is a **lease** with a 15 s TTL
  and a token.
- **Heartbeat.** A heartbeat every 5 s renews the lease. A reaper expires stale leases every second.
  On a heartbeat failure the module re-registers with exponential backoff and jitter.
- **Shutdown.** On SIGTERM the module drains running jobs and calls `DELETE /v1/unregister`.
- **Consumers.**
  - Prometheus reads `GET /v1/prometheus/targets` (HTTP service discovery).
  - The gateway authorises module routes with `auth_request` against the registry and resolves the
    container through Docker's embedded DNS.
  - The UI and the scheduler subscribe to the SSE stream `GET /v1/events`.
- **Tokens.** The lease token also authorises the module's result writes to the data-hub, so a container
  that is not registered cannot publish results.

## Consequences

- Measured in G2: registration 2.4 s after container start, removal 0.8 s after SIGTERM, and expiry
  after SIGKILL ≤ 15.4 s.
- The registry is soft state. A control-plane restart is healed by the modules' re-registration.
- A module must implement the lease loop. `qsp_core.runtime.ModuleRuntime` does this, so strategy
  authors never see it.
