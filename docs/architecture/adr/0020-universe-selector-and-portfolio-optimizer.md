# ADR 0020 — Universe Selector and Two-Stage Discrete Portfolio Optimizer

- **Status:** Accepted (Milestone M8, Gate G9)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` §3.13, §3.14, E14–E16

## Decision

`universe-selector` (`kind: universe`, Contract `1.3`, `qsp_compute`-only) provides causal screening, ETF constituent overlap detection, and correlation-cluster diagnostics, emitting bitemporal `universe.active_basket` revisions. `portfolio-optimizer` shares `qsp_core.portfolio` with `allocator` and offers five optimizers (`min_variance`, `markowitz`, `max_sharpe`, `equal_risk_contribution_bounded`, `black_litterman`) benchmarked against `1/N` and `hold_current`. Discrete rebalancing (`solve_rebalance`) enforces `non_tradable` (`Δ = 0`), `core_hold` (`Δ >= 0`), `min_rebalance_delta_eur = 50.0`, and `fixed_fee_eur = 1.0`. Manual order checklists live in `portfolio.approved_orders`; zero broker execution exists.

## Consequences

- Every optimizer proposal is checked by Hypothesis property tests for exact budget conservation and status/fee compliance.
- Confused-deputy protection validates caller admin tokens via `/v1/auth/whoami` before forwarding requests.
