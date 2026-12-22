# ADR 0015 — Meta-Allocator and Acyclic `strategy.returns` DAG

- **Status:** Accepted (Milestone M7)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` §3.9, §6.6, M7

## Decision

The `allocator` meta-module (`kind: allocator`, `qsp_compute`-only) reads constituent returns exclusively through the causal `GET /v1/datasets/strategy.returns` endpoint (mandatory `as_of`, excluding self and non-strategy modules) and publishes `portfolio.target_weights`. The `control-plane` scheduler runs in two deterministic stages: Stage 1 executes all registered strategies; Stage 2 executes meta-modules (`allocator`, `portfolio-optimizer`). `allocator` combines strategies via Inverse-Volatility, convex Spinu (2013) ERC, and López de Prado (2016) HRP (`1 / var` cluster variance), using `first_release()` signals vs. `latest()` P&L marking.

## Consequences

- Acyclic dataflow prevents circular dependencies when strategies hot-plug in or out (`n_constituents` adapts dynamically `6 → 5 → 6`).
- Meta-allocation faces the same TrialLedger (`N=6`), DSR, and committee rules as single strategies.
