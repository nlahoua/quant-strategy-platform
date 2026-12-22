# ADR 0023: Own backtest engine and a capital-aware cost model

- **Status:** accepted (M3)
- **Date:** 2026-12-20

## Context

Backtest frameworks (backtrader, zipline, vectorbt) hide their execution semantics: when a signal trades, which
price it gets, how costs and carry are booked. A reviewer cannot check a Sharpe ratio without knowing them. M0 had a
minimal engine with flat costs. M3 needs intraday sessions, a delay test, carry, benchmarks and a cost model in which
capital matters, without giving up the property that every number can be verified.

Flat bps per unit of turnover make a strategy's Sharpe independent of its size. That is wrong for any strategy
that trades often in thin markets, which is exactly where backtests look best.

## Decision

- **Own engine, verified against a naive reference.** `qsp_core.engine.run_backtest` is vectorised;
  `tests/unit/test_engine.py` holds a deliberately naive loop that books every bar by hand. Hypothesis generates
  random portfolios with lag, carry and impact; both must agree to 1e-12. The scorecard metrics are checked against
  `quantstats` to 1e-9 (`tests/unit/test_metrics_parity.py`).
- **Execution semantics in the signature.** `lag ≥ 1` is enforced (a weight decided at *t* trades at *t + lag*);
  `flatten_at` / `session_ends` close intraday books; `carry` is an explicit cash flow; `impact` and `benchmark`
  are optional inputs that produce the optional result columns `impact_unit` and `benchmark_return`.
- **Cost decomposition that the scorecard can rescale.**
  `net_t = s · gross_t − s · c · turnover_t − s^1.5 · √A · impact_unit_t`. The strategy publishes the capital-free
  impact term once; the data-hub applies cost *c*, risk scale *s* and capital *A* in DuckDB at query time. Cost and
  capital sliders therefore need no re-run, and a stored result stays valid for every cost assumption.
- **Square-root impact with causal inputs.** `SquareRootImpact` uses 20-day trailing volatility and dollar volume,
  shifted by one bar. Missing liquidity data raise instead of being charged zero. Spreads are estimated with
  Abdi–Ranaldo as a plausibility check; funding enters as carry.
- **Contract additive.** `impact_unit` and `benchmark_return` are optional columns of the returns schema (the M0
  results stay valid); module contract and Data Contract versions are unchanged.

## Consequences

- The cost slider and the new capital slider stay interactive: summary plus 1 200-point curves p95 **161 ms** in
  `verify_m3.py` (budget 200 ms). A per-bar cache of the trial matrices keeps the grid statistics off the Parquet path
  on every slider step.
- Capital now changes the verdict. The M0 reference strategy `strat-garch-breakout` has a Sharpe of 2.08 at $0 and
  10 bps, −10.9 at $1 m and −21.5 at $100 m. On the simulator this is partly an artefact (its volumes do not scale with
  price, see `docs/methodology.md`, section 5); the mechanism is what matters.
- The engine is ours to maintain. The parity and property tests are the price of that, and they run in CI.
