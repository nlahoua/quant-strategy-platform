# ADR 0021 — Private Portfolio Isolation (Privacy Invariant 13)

- **Status:** Accepted (Milestone M8, enforced across M8–M12)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` §3.14, E15, `GEMINI.md` §2

## Decision

Real user brokerage data (`config/portfolios/user_*.toml`, e.g. `user_real_portfolio.toml`) is strictly local and excluded from Git (`.gitignore`), Docker build contexts (`.dockerignore`), container images (`data-hub` copies only `demo_portfolio.toml`), logs, Prometheus labels, snapshots, public screenshots, GIFs, and benchmark reports. On read paths, `data-hub` separates `_default_public` from private IDs and refuses explicit non-admin access to private portfolios with `HTTP 403`. `POST /v1/benchmarks/system` rejects payloads containing private identifiers (`HTTP 422`).

## Consequences

- All CI tests, demos, screenshots, walkthrough media, and portfolio documentation run exclusively on synthetic `demo_portfolio.toml` (`demo_main`, `10,000.00 EUR`).
- Operators can inspect their local portfolio in the workbench only after unlocking with volatile RAM-only `.qsp/admin.token` (wiped immediately on lock).
