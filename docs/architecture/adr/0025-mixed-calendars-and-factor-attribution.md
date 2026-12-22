# ADR 0025: Mixed calendars, annualisation by calendar density, factor attribution

- **Status:** accepted (M4)
- **Date:** 2026-12-20

## Context

Up to M3 every strategy traded crypto: one bar every day of the year, annualised with 365 periods. M4 adds the first
equity strategy (`strat-cluster-momentum`). It trades exchange sessions: no weekends, no holidays, about 252 rows a
year, bars labelled at the 21:00 UTC close.

The compare-engine's `intersection` policy kept only the rows on which every selected strategy reports. For a crypto
book next to an equity book, that silently **dropped every crypto weekend**: Saturday and Sunday P&L vanished from the
scorecard, and the Sharpe was annualised with 365 periods over a calendar that has 252. Both errors are invisible in
a dashboard. Both bias the comparison.

Course question for S1 (PLAN §6.2): *Is the ML strategy only a disguised momentum factor?* A scorecard that
reports alpha against the strategy's own benchmark cannot answer that.

## Decision

- **Align by compounding, not by dropping.** The common calendar is the set of rows on which every selected strategy
  reports. A bar between two common rows goes to the later one: returns are compounded, flows (gross, turnover,
  impact) summed, levels (exposures) averaged. Bars before the first or after the last common row are outside the
  common period. Weekend crypto P&L therefore appears on Monday. The growth over the common period is preserved
  exactly; `verify_m4` CAL checks it to 1e-9. Trials are aligned the same way, so the Deflated Sharpe's var(SR), the
  walk-forward and CSCV see the same calendar as the scorecard.
- **Single calendars stay bit for bit.** If every bar already lies on the common calendar, the frame is only
  reindexed. The crypto-only scorecard of M4 equals the M3 evidence to 1e-12 (`verify_m4` CAL).
- **Annualise by observed density.** Daily rows are 365 a year for crypto and 252 for an exchange calendar. The
  engine measures rows per year over the period and snaps to the nearer of the two. It does not trust a bucket
  label. Weekly and monthly buckets keep 52.14 and 12.
- **Risk-free rate per row covers the gap.** A Monday row earns the daily rate of Saturday, Sunday and Monday. The
  rate per year stays the same whichever calendar the rows follow.
- **Factor attribution from the run's own snapshot.** The evaluation regresses the strategy's daily excess return
  on Fama-French five factors plus momentum (`equities.us.factors`, the latest vintage known at `as_of`), with
  Newey-West t-values. Factor days are compounded onto the rows the same way. Rows after the last published factor
  day are left out: the library lags by about two months. The result is a section of the evaluation JSON and of the
  tearsheet for every strategy. A crypto strategy shows near-zero loadings, which is informative too.
- **Strategies declare the data modes they run in.** `data_modes` is no longer read for sources only. A strategy whose
  inputs have no keyless online source (S1 needs the Wikipedia index list, which needs a contact address,
  `QSP_HTTP_CONTACT`) declares `["simulated", "hybrid", "replay"]`. The scheduler then neither plans capabilities
  for it nor runs it in online mode. A replay of a snapshot frozen before the module existed skips it visibly
  (pipeline step `skipped`) instead of failing the pipeline.

## Consequences

- With S1 registered, the default scorecard (all strategies) runs on the equity sessions of the crypto period. The
  crypto strategies' Sharpe ratios move slightly, because their weekend returns are compounded into Monday rows. The
  growth and the annual rate are unchanged. A selection of the crypto strategies alone reproduces M3 exactly.
- A strategy's own evaluation and tearsheet always use its own calendar (S1: 2012–2026). The scorecard shows the
  common period. The workbench labels which calendar a number refers to.
- Compounding needs simple returns ≥ −100 %. Values are clipped at −1 + 1e-9 before the logarithm, the same
  convention as the SQL aggregation.
- `union_ffill` keeps its meaning: every row of every strategy, missing returns as zero. That is useful for
  plotting, wrong for a Sharpe across calendars.
