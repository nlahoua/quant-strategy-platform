# ADR 0014 — Tutorial vs. Hardened Dual-Mode Waterfalls

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** `PLAN.md` §1, §6, M4–M6, M8.6

## Decision

Each strategy module publishes only its hardened causal book to the scorecard, while running toggleable course/unhardened shortcuts inside the same module to emit a structured `diagnostics.waterfall` (one switch at a time, including `sosfiltfilt` tagged `lookahead=True` solely as an ex-post diagnostic contrast in `strat-dsp-kalman`). The `#/research` `Tutorial vs. Hardened` view computes `Realism Δ` strictly on the same waterfall window, separate from the common `intersection`-calendar Scorecard Net SR.

## Consequences

- Every methodological shortcut (survivorship bias, publication lag, unstandardized features, missing session flatten, zero-phase leakage) is priced quantitatively without contaminating the platform scorecard.
