# Methodology

How the platform turns a strategy's returns into a scorecard, a tearsheet and a committee decision. Every number
below is computed by `libs/qsp_core`. The code is the reference; this page states the conventions and the reasons
behind them. The outputs are model calculations on the data shown, not investment advice.

## 1. Backtest conventions

- **Causality.** A strategy reads data only through `PointInTimeView`, which raises on any access to
  `knowledge_time > t`. The data-hub refuses reads without `as_of`. A perturbation test per strategy scrambles every
  input after a cut-off and requires the book (and every trial of the grid) before the cut-off to stay
  bit-identical.
- **Execution.** A weight decided at the close of bar *t* trades at *t + `lag`*, with `lag ≥ 1` enforced by the
  engine. The delay test re-runs with a larger `lag` to show how much of the edge survives a late fill.
- **Intraday.** `flatten_at` / `session_ends` force the book flat at session ends, so no position is carried
  through a gap that the strategy did not intend.
- **Returns.** Simple per-period returns. Scorecards are computed on the **common calendar** of the selected
  strategies (intersection by default); a tearsheet uses the strategy's own calendar and says so in its subtitle.
- **Mixed calendars (M4).** Crypto trades every day, equities trade sessions. The common calendar is the set of rows
  on which every selected strategy reports. A bar between two common rows goes to the later one: returns are
  compounded, gross return, turnover and impact summed, exposures averaged. A crypto weekend therefore shows up on
  Monday instead of disappearing. Trials are aligned the same way. A selection on one calendar is only reindexed and
  keeps its numbers bit for bit ([ADR 0025](architecture/adr/0025-mixed-calendars-and-factor-attribution.md)).
- **Annualisation.** Daily rows count 365 a year on a crypto calendar and 252 on an exchange calendar. The engine
  measures the row density of the period and snaps to the nearer of the two. Weekly and monthly buckets use 365/7
  and 12.
- **Excess returns.** Sharpe-type ratios, PSR, DSR and the higher moments (skew, kurtosis) use returns in excess
  of the snapshot's 3-month T-bill rate (FRED `DTB3`, else the Treasury 13-week bill). A calendar day earns the
  annual rate / 365, and a row earns every calendar day since the previous row (a Monday after a weekend: three).

## 2. Cost model

Net return of a bar, for risk scale *s*, linear cost *c* (bps per unit of turnover) and capital *A* in dollars:

```
net_t = s · gross_t − s · c/10⁴ · turnover_t − s^1.5 · √A · impact_unit_t
```

- **Linear costs** cover commission and half-spread. The cost slider and `--cost-bps` set *c*; the evaluation
  always reports three scenarios: frictionless (0), base (*c*) and stress (2*c*).
- **Square-root market impact** (Almgren et al. 2005, Tóth et al. 2011). A trade of `|Δw|` (fraction of capital)
  in an asset with daily volatility σ and average daily dollar volume ADV costs, per unit of capital,
  `Y · σ · |Δw| · √(|Δw| · A / ADV)` with `Y = 1`. The strategy publishes the capital-free part
  `impact_unit = Σ_assets Y · σ · |Δw|^1.5 / √ADV`; the scorecard multiplies by `√A`, so the capital slider needs
  no re-run.
- **Inputs are trailing and lagged.** σ and ADV are 20-day trailing estimates shifted by one bar
  (`trailing_daily_vol`, `trailing_adv`), so the cost of a trade at *t* uses nothing known after *t*. A trade in an
  asset without a volatility or volume estimate raises instead of being charged zero.
- **Spread estimate.** `rolling_spread` implements the Abdi–Ranaldo (2017) close-high-low estimator, averaging the
  squared two-day estimates before the square root and shifting by two bars. It is noisy when volatility is large
  relative to the spread; it serves as a plausibility check for *c*, not as a cost input.
- **Funding.** Perpetual-futures funding enters as an explicit carry cash flow on the position held through the
  settlement: per unit of position, `carry = −funding_rate` (longs pay a positive rate, shorts receive it).
- **Break-even cost** is the *c* at which the net mean return is zero: `Σ gross / Σ turnover · 10⁴` bps.

## 3. KPI catalogue

| Category | KPIs | Notes |
|---|---|---|
| Performance | CAGR, annualised return and volatility, Sharpe, Sortino, Calmar, max drawdown, longest drawdown, hit rate | max drawdown is measured from the starting capital |
| Risk | VaR and CVaR at 95 % / 99 % (historical), parametric VaR, skew, kurtosis, tail ratio, downside deviation, ulcer index | ulcer index after Martin (divides by *n*) |
| Robustness | PSR, DSR, N, var(SR) of the trials, Sharpe t-value, Lo (2002) standard error, 95 % stationary-bootstrap CI | bootstrap: 1 000 resamples, seed 0, mean block T^(1/3) |
| Relative | CAPM alpha and beta with Newey-West t-values, R², correlation, tracking error, information ratio, up/down capture, benchmark drawdown and CAGR | HAC lags `⌊4 (T/100)^(2/9)⌋`; IR annualised |
| Implementability | turnover p. a., holding period, cost drag, break-even cost and ratio, gross and net exposure, time in market, capacity | capacity in section 5 |
| Factor attribution (M4) | loadings on MKT_RF, SMB, HML, RMW, CMA and MOM with Newey-West t-values, annualised alpha and its t-value, R², list of loadings with \|t\| > 2 | daily excess returns on the factor library of the run's own snapshot (latest vintage known at `as_of`); rows after the last published factor day are left out |
| Model diagnostics | whatever the strategy publishes in `diagnostics` (S1: silhouette, ARI cluster stability, optimiser fallback rate, effective N = 1/HHI, the tutorial → hardened waterfall; S2: the signal KPIs below) | rendered generically in the tearsheet; text is escaped |
| Signal KPIs (M5, S2) | **Spearman IC**: rank correlation of the signal at a decision with the next month's return of the eligible names; its mean, t-value (mean / SE over months), **IC-IR** (mean / sd, monthly) and hit rate. **Decay**: the same IC against the return 2 and 3 months ahead. **Quintile spread**: Q5 − Q1 mean monthly return, annualised, with its t-value. **Coverage ratio**: eligible names with a signal / point-in-time members with a price. **Concentration**: effective N, the largest sector's share of the long book, and the share of the cumulative P&L earned by the five best stock-months | research window for selection, hold-out reported apart; months, not days, are the unit of evidence |
| Honest finding (M5) | Sharpe of *n* monthly returns, its 95 % interval from Lo's (2002) standard error with skew and kurtosis, the PSR against zero, and the number of months a Sharpe of that size would need for the interval to exclude zero | the course's own window (S2: eleven months) next to the benchmark and the hardened book |

**Parity.** The engine is checked against a naive loop reference (≤ 1e-12, Hypothesis). The scorecard metrics are
checked against `quantstats` 0.0.86 (≤ 1e-9, Hypothesis) in `tests/unit/test_metrics_parity.py`; where the two
libraries define a metric differently, the test pins the exact relation instead of hiding it (ulcer index × √(n/(n−1)),
IR × √periods, win rate without flat periods). `scripts/verify_m3.py` recomputes every served KPI from the
evaluation JSON with the local library and against `quantstats`.

## 4. Statistical robustness

- **PSR** (Bailey & López de Prado 2012): the probability that the true Sharpe exceeds zero, given the skew and
  kurtosis of the excess returns.
- **DSR** (Bailey & López de Prado 2014): the PSR against the Sharpe that the best of *N* null strategies would
  reach by luck, `SR* = √var(SR) · ((1 − γ) Φ⁻¹(1 − 1/N) + γ Φ⁻¹(1 − 1/(N e)))`.
  - *N* comes from the **trial registry**: the number of distinct configurations ever evaluated for the module,
    at least the number its manifest declares. Re-running the same grid does not raise *N*; adding a configuration
    does, forever.
  - var(SR) is the cross-sectional variance of the per-period Sharpe ratios of the run's grid, measured live on the
    same calendar, at the same costs and in excess of the same T-bill as the scorecard. Before M3 it defaulted to
    the sampling variance of a null Sharpe, `1/(T−1)`. A grid whose configurations disagree strongly (because they
    trade at very different turnover, for instance) now raises the bar accordingly; this made the M0 reference
    strategy's DSR drop from 0.88 to 0.13.
- **Walk-forward.** One year in-sample, one quarter out-of-sample, rolling by a quarter, one bar purged between
  them. In each window the configuration with the best in-sample Sharpe is traded out-of-sample. The ratio of
  out-of-sample to in-sample Sharpe measures how much of the selected performance survives; it is reported only
  when the in-sample Sharpe is positive.
- **CSCV / PBO** (Bailey, Borwein, López de Prado & Zhu 2017). The trials matrix is cut into *S* = 16 blocks
  (fewer for short histories, at least 8 periods per block); for every one of the C(16, 8) = 12 870 ways of choosing
  half the blocks as in-sample, the best in-sample configuration is ranked out-of-sample. PBO is the share of splits
  in which it lands in the bottom half. The computation is vectorised over all splits.
- **Purged k-fold** with an embargo is available in `qsp_core.validation` for model-based strategies (M4 onwards).

## 5. Capacity

The capacity curve evaluates the net Sharpe at 25 capital levels from $10 k to $10 bn (log grid) under the
square-root impact model. Capacity is the smallest capital at which the net Sharpe falls to half of its value
without impact. If that already happens at $10 k, the tearsheet reports "≤ $10 k (below the grid)".

**On simulated data, capacity is illustrative.** The simulator draws volumes independently of price, so the
noise asset `SIMNOISE` trades about $1 m a day while `SIMBTC` trades about $700 m. A strategy that trades the noise
asset therefore runs out of capacity almost at once. The simulator is pinned by snapshot `e4b49d22` and the M0
evidence, so its volumes stay as they are; real-data capacity comes with real volumes.

## 6. Committee decision

Six criteria, each with a traffic light (`qsp_core.metrics.THRESHOLDS`):

| Criterion | Green | Yellow | Red |
|---|---|---|---|
| PSR (Sharpe > 0) | ≥ 0.95 | 0.80–0.95 | < 0.80 |
| Deflated Sharpe | ≥ 0.95 | 0.50–0.95 | < 0.50 |
| OOS / IS Sharpe (walk-forward) | ≥ 0.5 | 0.2–0.5 | < 0.2 |
| Break-even cost / assumed cost | ≥ 3× | 1.5–3× | < 1.5× |
| PBO | ≤ 0.2 | 0.2–0.5 | > 0.5 |
| Max drawdown / benchmark max drawdown | ≤ 1× | ≤ 1.5× | > 1.5× |

- **fund**: every available criterion is green;
- **reject**: at least one criterion is red, because an unproven edge is not an edge;
- **watch**: otherwise;
- **insufficient data**: no criterion can be computed.

A criterion without data (grey) neither helps nor blocks. The headline light of the scorecard remains the DSR, as
in M0. `qsp compare --validate` adds PBO, OOS/IS and the decision; `qsp compare --min-dsr 0.95` is the CI gate.

## 6a. Course strategies: tutorial mode and hardened mode (M4)

Every course strategy is implemented twice in one module (PLAN §6). The **tutorial mode** follows the course and
keeps its shortcuts: today's index list, full-sample statistics, the cluster chosen by its position, sample
covariance, no costs. The **hardened mode** removes them one at a time: a point-in-time universe, causal features
with the factor library's publication lag, standardised features with the cluster chosen by its centroid, a
Ledoit-Wolf covariance, costs and a lag of one session. The tearsheet shows the path between the two as a
**waterfall**: one switch per step, gross, on the course window. Each step's Sharpe change is the price of one
shortcut.

The published book is the hardened mode. Its configuration (grid k ∈ {3, 4, 5} × max-Sharpe or equal weights) is
chosen on the research window up to 2021-12-31. The hold-out from 2022 is reported apart and never enters the
choice. All six configurations go to the trial ledger, so the DSR counts them.

S2 (M5) follows the same pattern with four switches: today's list → point-in-time membership, the engagement
*level* → **abnormal attention** (the window's mean log views as a z-score against the name's own preceding
windows of the past year), the whole month's data from a final file → only days published by the decision
(36 h lag), and a ten-month window → research 2016–2021 with a hold-out from 2022. Its waterfall reports each step
on the course window *and* the research window, because eleven monthly returns cannot rank four steps: the
"honest finding" row puts a confidence interval on the course's own evidence.

## 7. Reproducibility

- Every result carries a provenance envelope: data mode and origin, snapshot hash, RNG seed, module version, run id,
  `as_of`. The evaluation JSON adds a run manifest with the parameters, the `qsp_core` version and the head of the
  trial ledger.
- The trial ledger (`/data/ledger/<module>.jsonl`) is append-only and hash-chained: each line commits to the
  previous one; `qsp trials <module>` verifies the chain and exits with 1 if it is broken.
- The evaluation is deterministic: two requests with the same parameters return the same document apart from
  `generated_at`. The bootstrap uses a fixed seed.
- The tearsheet is a single HTML file with inline SVG, no script and a CSP of `default-src 'none'`; it can be
  archived and opened offline.

## References

- Almgren, Thum, Hauptmann & Li (2005): *Direct Estimation of Equity Market Impact.*
- Tóth, Lempérière, Deremble, de Lataillade, Kockelkoren & Bouchaud (2011): *Anomalous Price Impact and the
  Critical Nature of Liquidity in Financial Markets.*
- Abdi & Ranaldo (2017): *A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low Prices.*
- Bailey & López de Prado (2012): *The Sharpe Ratio Efficient Frontier.*
- Bailey & López de Prado (2014): *The Deflated Sharpe Ratio.*
- Bailey, Borwein, López de Prado & Zhu (2017): *The Probability of Backtest Overfitting.*
- Lo (2002): *The Statistics of Sharpe Ratios.*
- Politis & Romano (1994): *The Stationary Bootstrap.*
- Newey & West (1987, 1994): HAC covariance and automatic lag selection.
- Fama & French (2015): *A Five-Factor Asset Pricing Model*; Carhart (1997): *On Persistence in Mutual Fund
  Performance* (momentum factor).
- Ledoit & Wolf (2004): *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices.*
- Garman & Klass (1980): *On the Estimation of Security Price Volatilities from Historical Data.*
- Rousseeuw (1987): silhouettes; Hubert & Arabie (1985): adjusted Rand index.
- Da, Engelberg & Gao (2011): *In Search of Attention.* Journal of Finance 66(5).
- Grinold & Kahn (2000): *Active Portfolio Management* (information coefficient, IC-IR).
