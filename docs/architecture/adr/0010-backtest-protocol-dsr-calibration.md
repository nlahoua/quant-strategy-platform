# ADR 0010: Backtest protocol, Deflated Sharpe and calibration on null models

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

A Sharpe ratio from the best of N tried variants is biased upwards, and "significant" thresholds are
meaningless unless they are calibrated. Most backtest stacks report a Sharpe and stop there.

## Decision

- **Engine invariants.**
  - A weight decided at *t* executes at *t + 1*.
  - Costs are charged per unit of turnover, in the bar where the trade executes.
  - Carry (funding) is an explicit cash flow.
  - Returns are measured **in excess of the snapshot's T-bill rate**.
- **Scorecard per strategy.**
  - Metrics: Sharpe, CAGR, volatility, maximum drawdown, turnover, **break-even cost**.
  - **PSR**: Bailey & López de Prado; accounts for skew and kurtosis.
  - **DSR**: deflated for the `trials` that each module declares in its manifest.
- **Verdict.**
  - Green: DSR ≥ 0.95.
  - Yellow: DSR ≥ 0.5.
  - Red: otherwise.
  - `qsp compare --min-dsr 0.95` turns this into a CI gate (exit code 2).
- **Self-test.** The statistics are calibrated on null models with known truth (seed 2026, n = 400 per
  experiment):
  - false-positive rate on pure noise;
  - selection bias of the best-of-20;
  - power at a planted Sharpe of 3.

## Consequences

Gate G5, measured:

- False positives: 5.25 %, inside the ±2σ band of 2.8–7.2 %. On heavy-tailed GARCH noise: 3.5 %.
- Best-of-20: 66 % "significant" uncorrected, **0.0 %** after the DSR. The DSR is conservative.
- Power: 100 %.

The reference strategy `strat-garch-breakout` shows why this matters. Its gross Sharpe is above 2, yet it
is only yellow at 10 bps and red at 25 bps.
