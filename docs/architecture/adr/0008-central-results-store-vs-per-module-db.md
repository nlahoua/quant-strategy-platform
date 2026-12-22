# ADR 0008 — Central Results Store vs. Per-Module Databases

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §2.2, §3.20

## Decision

Strategy and allocator outputs (`returns`, `signals`, `trials`, `rnd_trials`) are written centrally via `POST /v1/results` into content-addressed, write-once Parquet partitions managed exclusively by `data-hub` (`qsp_datastore` volume). Optional 1:1 private module databases (`qsp_db_<module>`) remain supported in the module contract pattern for stateful extensions, while standard modules stay stateless.

## Consequences

- Cross-strategy comparisons, calendar harmonization, mixed-mode guards, and DSR trial accounting execute atomically over one consistent store.
- Strategy containers carry zero volume mounts and zero database credentials.
