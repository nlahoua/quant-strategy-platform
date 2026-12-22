# Memo: `strat-sentiment`, course strategy S2: attention as a return signal (v0.1.0)

**Committee decision at 10 bps: watch.** The hardened strategy, long the top and short the bottom quintile of
abnormal attention, earns a Sharpe of 1.51 net (CAGR 15.2 %, max drawdown −9.7 %) over 10.3 years with a market
beta of 0.00. The signal is real on this market: a research IC of 0.036 (t 4.3) that decays within three months,
and no factor explains it (alpha 12.3 % p.a., t 4.9, R² 0.003). Two criteria are yellow: the walk-forward keeps only
31 % of the in-sample Sharpe, and the PBO is 0.27. The course's own evidence, eleven monthly returns, gives a
Sharpe of 2.13 with a 95 % interval from 0.06 to 4.21: it cannot tell a skilled strategy from a lucky one, and the
course's signal is mostly company size.

## Hypothesis

Unusual attention to a stock predicts its return over the next month. Da, Engelberg & Gao (2011) measure attention
with Google search volume and find higher prices over the following weeks. The course ranks NASDAQ stocks by an
engagement ratio from social media (comments / likes, with a minimum activity), holds the top 5 for a month and
compares them with QQQ over about ten months.

## Data (simulated market, snapshot `de12ee77d169`)

| Capability | Vintage used for | Notes |
|---|---|---|
| `equities.us.ohlcv` | eligibility, impact: first release; P&L: latest | daily bars of 260 names, 2010-01 → 2026-11 |
| `equities.us.universe` | point-in-time membership | index SIM200, quarterly reviews, changes known 0–3 days later |
| `alt.attention.pageviews` | the signal | daily page views per company article from 2015-07-01, published 36 h after the day; 238 of 260 names have an article |

The course's data set (a static file of social-media engagement) is not public, so the parity test PLAN §6.2 asks
for cannot be run. The module rebuilds the course's design on the attention measure that is public, Wikipedia page
views; the online `wikipedia` source serves the same capability with the same schema. The simulator plants an
abnormal-attention effect with a known strength (loading 0.09 on the next month's residual return, 0.045 on the
month after) and makes the raw view count a function of company size (see the
[simulator memo](../../sources/simulator/MEMO.md)).

## Method

Both modes live in one module. Flags switch each shortcut on or off.

| Step | Tutorial mode (course) | Hardened mode (published) |
|---|---|---|
| Universe | today's index list for the whole history | members known at each month end |
| Signal | the **level** of attention: mean log views over the last 28 days | **abnormal attention**: that mean as a z-score against the means of the name's preceding windows over the past year (13 windows of 28 days or 26 of 14) |
| Data timing | every day up to the decision from the final file | only days published by the decision (36 h lag) |
| Minimum activity | mean daily views ≥ 50 | same |
| Portfolio | top 5, equal weights | grid: top 5, top 10, long-short quintiles × 14- or 28-day window |
| Window | ten months (03/2022 – 01/2023) | research 2016–2021, hold-out from 2022 |
| Execution | monthly, no costs | lag of one session; costs, square-root impact and benchmark applied by the platform |

**Configuration choice.** All six configurations are evaluated over the full history and recorded in the trial
ledger. The published one is the best gross Sharpe on the research window: **long-short quintiles, 14-day window**.
The baseline needs a year of history, so the first decision is 2016-07-29 and the research window holds 66 months.

## From the course to the hardened signal (waterfall, top 5, 28-day window, gross)

| Step | Sharpe, course window (11 months) | Sharpe, research 2016–2021 | IC, research |
|---|---|---|---|
| Course setup: today's list, engagement level, data of the whole month | 1.39 | 1.14 | 0.016 |
| + point-in-time index membership | 1.26 | 0.99 | 0.012 |
| + abnormal attention instead of its level | 0.25 | 0.95 | 0.038 |
| + publication lag of 36 h (the hardened signal) | 0.25 | 0.97 | 0.037 |

Read the two columns differently. On the research window the level of attention has an IC of 0.012 once the
universe is point in time: it ranks big companies first and forecasts almost nothing. Its Sharpe of about 1 is the
Sharpe of five large stocks in a rising market, close to the equal-weight index. Abnormal attention triples the IC.
On the course window the order of the steps reverses, and that is the lesson of eleven months: they cannot rank four
steps. The publication lag costs nothing here because the planted effect is monthly. With a signal of daily spikes
it would matter.

## The honest finding: eleven monthly returns

| Setup | Months | Sharpe | 95 % interval | PSR vs. 0 | Months needed for an interval above 0 |
|---|---|---|---|---|---|
| Course (top 5 by engagement level) | 11 | 2.13 | 0.06 … 4.21 | 0.98 | 13 |
| Benchmark (equal-weight index) | 11 | 0.85 | −1.30 … 3.00 | 0.78 | 66 |
| Hardened (published book, gross) | 11 | 2.87 | 0.73 … 5.00 | 1.00 | 8 |

The interval is Lo's (2002) standard error with skew and kurtosis. On eleven points the course's strategy "beats"
QQQ, but the interval spans four Sharpe units and includes the benchmark. The research-window IC of the same signal
(0.016) says the outperformance was the market and luck, not attention.

## Results (hardened, 2016-07-29 → 2026-11-30, 252 sessions a year)

| Cost | Sharpe | CAGR | Max DD | Turnover / yr | Break-even | PSR | DSR (N = 6) |
|---|---|---|---|---|---|---|---|
| 0 bps (gross) | 1.94 | 19.0 % | −8.9 % | 32.7× | 54 bps | 1.000 | 1.000 |
| **10 bps** | **1.51** | **15.2 %** | **−9.7 %** | 32.7× | 54 bps | 1.000 | 1.000 |
| 20 bps | 1.08 | 11.5 % | −11.3 % | 32.7× | 54 bps | 1.000 | 0.998 |

Equal-weight point-in-time index (benchmark) over the same period: CAGR 15.3 %, max drawdown −27.2 %. The book is
long-short with a gross exposure of 2: against the index its beta is 0.003 and its correlation 0.004, so the alpha
is the return (CAPM alpha 12.1 % p.a., Newey-West t 4.8). 95 % stationary-bootstrap
interval of the Sharpe: 0.89 to 2.09.

**Research window vs. hold-out (gross).** Sharpe 1.61 up to 2021, **2.92 from 2022**, hold-out IC 0.062 (t 5.7).
The hold-out is better than the research, which the planted effect does not explain; it is a reminder that five
years of hold-out are still a sample.

### Validation

| Criterion | Value | Light |
|---|---|---|
| PSR | 1.000 | green |
| Deflated Sharpe (N = 6, measured var(SR) 3.9e-4) | 1.000 | green |
| OOS / IS Sharpe (38 walk-forward windows) | 0.31 | yellow |
| Break-even / assumed cost | 5.4× | green |
| PBO (CSCV, 12 870 splits) | 0.27 | yellow |
| Max drawdown / benchmark | 0.36 | green |

### Signal KPIs (PLAN §6.2, research window, published configuration)

| KPI | Value | Reading |
|---|---|---|
| Spearman IC (mean over 66 months) | 0.036, t 4.3 | weak per month, strong over many months: the typical shape of a real anomaly |
| IC-IR (mean / sd, monthly) | 0.53 | about 1.8 annualised |
| IC hit rate | 67 % | one month in three the ranking points the wrong way |
| Decay: IC at 1 / 2 / 3 months | 0.036 / 0.015 / −0.008 | the information is used up within a quarter; a monthly rebalance is right |
| Quintile mean monthly returns Q1 … Q5 | 0.97 / 1.17 / 1.56 / 1.69 / 2.00 % | monotonic |
| Quintile spread Q5 − Q1 | 12.3 % p.a., t 3.7 | |
| Coverage ratio | 90.5 % | names without an article or without a year of history drop out |
| Monthly turnover | 2.8 (of a gross 2) | the portfolio is largely rebuilt every month: costs decide |

**Top-5 concentration.** The course holds five names. In the top-5 variant the five best stock-months earn 22 % of
the book's cumulative P&L and the largest sector holds a third of the book on average. The long-short book spreads
the same signal over 73 effective names: 6 % of its P&L comes from its five best stock-months, the largest sector is
17 % of the long side. The signal's information is spread thinly across the cross-section; five names sample it.

### Factor attribution (FF5 + MOM, daily, Newey-West, 2016-07 → 2026-10, n = 2 655)

| Factor | Loading | t |
|---|---|---|
| MKT_RF | 0.00 | 0.2 |
| SMB | −0.00 | −0.2 |
| HML | −0.03 | −1.5 |
| RMW | 0.05 | 1.9 |
| CMA | 0.02 | 0.6 |
| MOM | −0.03 | −1.0 |
| alpha p.a. | 12.3 % | 4.9 |

R² 0.003. *Is attention a disguised factor?* No: no loading is significant, momentum included, and the alpha stays.
That is what the simulator plants (attention loads on the *residual* return). On real data the same table is the
test that matters most: abnormal attention correlates with news, and news with momentum and size.

**Capacity.** Under square-root impact the Sharpe falls from 1.51 to 1.27 at $10 m and 0.76 at $100 m, and halves at
about $180 m: 33× turnover a year makes a long-short book of 80 names capacity-bound early (S1, at 13×, halves at
about $5 bn).

**In the comparison.** On the common calendar of all four strategies (2025-03-31 → 2026-11-30, 436 sessions) its
Sharpe is 2.17. The correlation of daily net returns is 0.00 with `strat-cluster-momentum`, −0.08 with
`strat-garch-breakout` and −0.03 with `strat-trend-carry`: the only market-neutral book on the scorecard.

## Mathematical Formulation

Full Dual-Layer specification: [`docs/strategies-math-and-kpis.md`](../../../docs/strategies-math-and-kpis.md#3-strat-sentiment-s2--cross-sectional-alt-data--attention). Equations match `src/sentiment/logic.py` and `qsp_core.math_spec` 1:1.

1. **Filtration ($\mathcal{F}_t$):** Month-end cross-sections mask Wikipedia pageviews with `known_ns <= t.value` ($\kappa(V_{i,d}) = d + 36\mathrm{h}$; decision-day views excluded) and use point-in-time index membership (`resolve_index_id`: `SIM200` / `SP500`).
2. **Abnormal attention estimator:** Log views $v_{i,d} = \ln(1 + \mathrm{views}_{i,d})$, current window mean $L_{i,t}$ over $w \in \{14, 28\}$ days ($\ge \lfloor w/2 \rfloor$ finite days), standardized against $n_b = \lfloor 364/w \rfloor$ preceding non-overlapping blocks (**`ddof = 1`**, $\ge \lfloor 0.7 n_b \rfloor$ valid blocks):
   $$z_{i,t} = \frac{L_{i,t} - \mu_{i,t}}{\sigma_{i,t}}, \qquad \mathrm{eligible}_{i,t} \iff M_{i,t}=1 \;\land\; \exp(L_{i,t})-1 \ge 50 \;\land\; |\mathcal{B}_i| \ge \lfloor 0.7\,n_b \rfloor$$
   Marginal forward returns for IC decay ($h \in \{1, 2, 3\}$): $r^{\mathrm{fwd}(h)}_{i,m} = C^{\mathrm{adj}}_{i,m+h}/C^{\mathrm{adj}}_{i,m+h-1} - 1$.
3. **Portfolio construction:** Stable descending sort (`np.argsort(-signal, kind="stable")`) across `variant` $\in \{\text{top5}, \text{top10}, \text{long\_short}\} \times w \in \{14, 28\}$ ($N = 6$ `[MEAS]`). Months with $< 10$ eligible names are skipped:
   $$w^{\mathrm{top}N}_{i,t} = \begin{cases} 1/N & i \in \mathrm{top}_N(z_{\cdot,t}) \\ 0 & \text{otherwise} \end{cases}, \qquad w^{\mathrm{LS}}_{i,t} = \begin{cases} +1/q & i \in Q_5 \\ -1/q & i \in Q_1 \\ 0 & \text{otherwise} \end{cases}, \quad q = \max(1, \lfloor M/5 \rfloor)$$
4. **Execution & costs:** Daily weights execute at $t + 1$ (`lag = 1`, $P = 252$), zero funding carry (borrow fees unmodeled), lagged 20-day volatility/ADV square-root impact (`bars_per_day = 1`):
   $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
5. **Bias decomposition & Lo (2002) SE:** Four cumulative switches isolate survivorship, size bias in level vs. abnormal z-score (`IC: 0.012 → 0.038` `[SIM]`), and 36 h lag. Monthly CI on the 11-month course window uses Lo's non-normal SE:
   $$\mathrm{SE}_{\mathrm{Lo}}(\widehat{\mathrm{SR}}_m) = \sqrt{\frac{1 - \hat{\gamma}_3\,\widehat{\mathrm{SR}}_m + \frac{\hat{\gamma}_4 - 1}{4}\,\widehat{\mathrm{SR}}_m^2}{n - 1}}$$

### Archetype-Specific Quality KPIs

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Spearman Rank IC (1m) | $\overline{\mathrm{IC}} = \frac{1}{M}\sum_{m=1}^{M}\rho_s(z_m, r_{m+1})$ | `>= 0.02` | `<= 0.00` (no skill) | `0.036` (res.) / `0.062` (HO) `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC $t$-statistic | $t_{\mathrm{IC}} = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}}\sqrt{M},\;\mathrm{ddof}=1$ | `>= 2.0` | `< 1.0` (noise) | `4.30` (res.) / `5.66` (HO) `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC Information Ratio | $\mathrm{IC\text{-}IR} = \overline{\mathrm{IC}} / s_{\mathrm{IC}}$ | `>= 0.25` | `<= 0.0` | `0.529` monthly `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC Decay (1 / 2 / 3 mo) | $\overline{\mathrm{IC}}_h = \mathrm{mean}_m \rho_s(z_m, r_{m+h})$ | Monotonic decay | Erratic / flat noise | `0.036 / 0.015 / -0.008` `[SIM]` (`m5`) / Pending `[LIVE]` |
| Q5−Q1 Spread (Annual) | $S_{Q5-Q1} = 12\,\overline{(r_{Q5,m} - r_{Q1,m})}$ | `>= 5%` | `<= 0%` | `12.3%` p.a. (`t=3.72`) `[SIM]` (`m5`) / Pending `[LIVE]` |
| Universe Coverage Ratio | $\frac{1}{M}\sum_m |\mathrm{eligible}_m| / |\mathrm{members}_m|$ | `>= 70%` | `< 50%` (missing alt-data) | `90.5%` `[SIM]` (`m5`) / Pending M5.5 `[LIVE]` |
| Max Sector Share (long) | $\max_s |\{i \in \mathrm{held}^+: \mathrm{sec}(i)=s\}|/|\mathrm{held}^+|$ | `<= 40%` | `> 70%` (sector bet) | `16.9%` LS (`33.6%` top5) `[SIM]` (`m5`) / Pending `[LIVE]` |
| Top-5 Stock-Months PnL | $\sum_{j=1}^5 \mathrm{PnL}_{(j)}^+ / \sum \mathrm{PnL}$ | `<= 50%` | `> 80%` (lottery driven) | `5.5%` LS (`22.3%` top5) `[SIM]` (`m5`) / Pending `[LIVE]` |
| Post-Pub IC Mean (`2023-11+`) | $\overline{\mathrm{IC}}_{\mathrm{PP}} = \mathrm{mean}_{m \ge \text{2023-11}}(\rho_s)$ | `>= 0.01` | `< 0.0` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Hybrid Sharpe (common cal.) | $\mathrm{SR}_{\mathrm{hyb}}$ (`252`/yr) | `>= 0.50` | `< 0.0` | `1.935` (DSR `0.965`, green) `[SIM]` (`m2`; simulated equity/attention inputs aligned on the m2 hybrid calendar with live Binance crypto) |

*Note (M5.5 Online S&P-500 & Fallback):* Online execution over real S&P 500 constituents requires `QSP_HTTP_CONTACT` (for Wikipedia point-in-time membership and Wikimedia pageviews) and `QSP_YAHOO_SYMBOLS=sp100|sp500` (cached incremental Yahoo backfill). Without `.env` contact/universe configuration, S2 keeps `data_modes = ["simulated", "hybrid", "replay"]` and falls back deterministically to verified `replay(online)` bundles or the `SIM200` snapshot.

## Risks

- **Synthetic edge.** The simulator plants the effect this strategy harvests, with a known strength. The numbers
  show that the pipeline finds it, prices it and does not mistake it for a factor. They do not show that attention
  predicts returns on the NASDAQ.
- **Turnover.** 33× a year. At 20 bps the Sharpe is 1.08; at 54 bps the gross edge is gone.
- **Walk-forward.** OOS/IS 0.31: quarter-long out-of-sample windows of a monthly signal hold three decisions each,
  so the ratio is noisy, but it is the weakest criterion.
- **Shorting.** The long-short book assumes that the bottom quintile can be borrowed at no fee. Small names with
  falling attention are not always cheap to borrow.
- **Online mode.** The `wikipedia` source serves real page views and an S&P 500 universe; prices for the equities
  come from Yahoo, which needs `QSP_HTTP_CONTACT` and a backfill of the whole index. Until then S2 declares
  `data_modes = ["simulated", "hybrid", "replay"]` and the scheduler does not plan it online.

## Decision

Watch. The signal passes every test of significance and survives costs and factor attribution, but the walk-forward
and the PBO say that the choice among six configurations is not yet stable. The next step is a less redundant grid
(the baseline length or the holding period instead of the window), which the trial ledger will count, and the first
run on real page views once the online equity prices are available.
