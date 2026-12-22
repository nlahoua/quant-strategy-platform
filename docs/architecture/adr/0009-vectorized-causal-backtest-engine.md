# ADR 0009 — Own Vectorized Causal Backtest Engine

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §5, ADR 0023

## Decision

QSP implements a compact vectorized engine (`libs/qsp_core/src/qsp_core/engine.py`) rather than wrapping a monolithic framework. Execution enforces `lag >= 1` (close-decided weight trades at `t + lag`), session-end flattening (`flatten_at`), carry cash flows, and query-time linear + square-root market impact (`SquareRootImpact`). Every change is property-tested against a naive loop reference to `<= 1e-12` (Hypothesis).

## Consequences

- Zero hidden look-ahead semantics from third-party event loops.
- Sub-millisecond to low-millisecond backtest kernel latency and full control over `impact_unit` emission for interactive AUM sliders.
