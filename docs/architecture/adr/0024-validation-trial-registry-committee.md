# ADR 0024: Validation, trial registry and the committee decision

- **Status:** accepted (M3)
- **Date:** 2026-12-20

## Context

The M0 scorecard deflated each Sharpe ratio for the number of trials the module *declared* in its manifest, and it
assumed the null variance `1/(T−1)` for the dispersion of those trials. Both are claims the strategy author makes
about themselves. A declaration can be too low, and a grid whose configurations disagree strongly makes the best one
look better than `1/(T−1)` suggests. A single Sharpe ratio also says nothing about whether choosing the best
configuration in-sample carries over out-of-sample.

## Decision

- **Strategies publish their whole grid.** Next to the chosen book, a strategy publishes `trials.parquet`
  (`ts, config_id, gross_return, turnover` for every configuration) in the same envelope; `params.grid` maps each
  `config_id` (sha256 of the canonical parameter JSON, 16 hex) to its parameters. The data-hub refuses trials without
  a grid, ids that do not match their parameters and unknown ids (`422`). Publish order: trials, signals, returns.
- **Trial registry.** Each accepted trial set is appended to a hash-chained JSONL ledger per module. *N* in the DSR
  is the number of distinct configurations ever evaluated, at least the declared number. Re-running a grid adds
  evaluations, not trials; adding a configuration raises *N* for good. `GET /v1/trials/{module}` and `qsp trials`
  verify the chain.
- **var(SR) measured, not assumed.** The DSR uses the cross-sectional variance of the grid's per-period Sharpe
  ratios, computed live on the scorecard's calendar, costs and risk-free basis.
- **Validation on the trials matrix.** Walk-forward selection (1 year IS, 1 quarter OOS, 1 bar purge) and CSCV/PBO
  over all C(16, 8) = 12 870 splits run on the published grid, not on re-runs of the strategy. That keeps them
  cheap (vectorised: 0.05 s) and makes them identical for every strategy.
- **Committee decision.** Six criteria with traffic lights (PSR, DSR, OOS/IS, break-even ratio, PBO, drawdown vs.
  benchmark): `fund` only if all available are green, `reject` on any red, else `watch`. The scorecard decision uses
  the common calendar of the selection, so its DSR equals the scorecard DSR; the tearsheet uses the strategy's own
  calendar and states it.
- **Reports are static.** `/v1/evaluation/{module}` returns the KPI JSON with a run manifest (provenance,
  parameters, library version, ledger head); `/v1/tearsheet/{module}` renders one HTML file with inline SVG, no
  script and `default-src 'none'`. `qsp tearsheet` writes both to the git-ignored `.qsp/reports/`.

## Consequences

- The DSR became stricter, by design. `strat-garch-breakout` fell from 0.879 to **0.128** (N = 12, measured
  var(SR) 0.0087 against the old default 0.0016) and is now rejected, although its PBO is only 0.004 and its OOS/IS
  ratio 0.98. The grid's configurations differ so much in turnover that the best one is no longer surprising.
  `strat-trend-carry` is rejected for PSR 0.72 and PBO 0.56.
- Walk-forward on the trials matrix covers parameter selection, not model re-estimation inside each window. For
  model-based strategies (M4 onwards) the module itself must refit causally; `purged_kfold` is available for that.
- The ledger lives in the data volume. Deleting the volume resets *N*; the evaluation shows the ledger head, so a
  reset is visible in every tearsheet.
- Gate T of `scripts/verify_m3.py` checks that a deterministic re-run adds 12 evaluations and no trial and leaves
  the scorecard unchanged.
