# ADR 0012 — Gateway Routing via DNS and `auth_request`

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §3.2, §3.6

## Decision

The Nginx `gateway` (`qsp_edge` + `qsp_compute`, sole published host port `127.0.0.1:8088`) resolves module routes dynamically via Docker DNS (`resolver ... valid=2s`) and validates every `/api/modules/<id>/` request through `auth_request` against `control-plane` (cached 2 s). Browser edge requests receive the read-only `viewer.token` injected server-side; operator mutations require `.qsp/admin.token` held only in volatile browser RAM.

## Consequences

- Zero gateway reload and zero admin/push API on the edge container when modules hot-plug or crash.
- Compromised edge traffic cannot escalate beyond read-only viewer permissions.
