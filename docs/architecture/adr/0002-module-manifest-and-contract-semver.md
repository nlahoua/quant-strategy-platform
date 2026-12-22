# ADR 0002 — Module Manifest Schema and Contract SemVer

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §3.15, §12

## Decision

Every hot-pluggable module declares a validated `module.manifest.json` checked at registration time by `control-plane` and statically by `tests/conformance/test_module_conformance.py`. Contract versions follow SemVer (`1.0` core lifecycle → `1.1` `topology` block → `1.2` `egress.allow` → `1.3` `kind: "universe"`). Additive minor versions remain backward-compatible; breaking major versions are rejected on `/v1/register`.

## Consequences

- New modules can be scaffolded with `qsp module init` and discovered without editing core configs.
- Schema drift and missing hardening/egress declarations fail in CI before deployment.
