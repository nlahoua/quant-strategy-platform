# ADR 0013 — Offline-First Deterministic CI

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §10, §13

## Decision

GitHub Actions (`.github/workflows/ci.yml`) runs strictly offline against `simulated` and `replay` data with deterministic PRNG seeds, synthetic provider fixtures, and the `mock://` LLM catalog. Missing `.env` keys (`QSP_HTTP_CONTACT`, `FRED_API_KEY`, `QSP_LLM_API_KEY`) trigger clean deterministic fallbacks (`TBILL13W`, fixture/replay, `mock://`) rather than crashing CI or local demos.

## Consequences

- Zero flakiness from third-party API outages, rate limits, or missing credentials.
- Both Compose adapters (`projects` and `include`) are exercised deterministically in CI.
