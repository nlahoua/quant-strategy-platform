# ADR 0001: Microkernel, each module its own compose project

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

One strategy per container was the starting requirement. The harder requirement is that strategies and
data sources can be **added and removed while the platform runs**, without editing a shared compose file
or restarting anything else.

A single `docker-compose.yml` with every service couples the lifecycles: `docker compose up` reconciles
the whole project. A module's absence then looks like drift, and one broken build blocks every service.

## Decision

- A small **core** (`gateway`, `control-plane`, `data-hub`, `ui-workbench`) is one compose project, `qsp-core`.
- Every module is **its own compose project**, `qsp-mod-<id>`. It joins the core only through
  fixed-name external networks.
- The CLI (`qsp`) drives both through an adapter interface:
  - `projects` (default) runs one project per module.
  - `include` renders a single generated compose file, with one profile per module. It is a fallback for
    environments where cross-project networking misbehaves. `qsp up` probes cross-project DNS and TCP
    first.

## Consequences

- `qsp module add|remove` touches exactly one project. Gate G2 shows registration ≤ 5 s, that a SIGKILL
  stays contained, and that all other containers stay healthy.
- Images, resource limits and hardening are declared per module, next to its code.
- The cost: the core cannot use `depends_on` towards modules. Discovery has to be dynamic (ADR 0003).
