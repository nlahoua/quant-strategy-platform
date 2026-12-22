# Memo: `strat-cluster-momentum`, course strategy S1: K-Means on technical and factor features (v0.1.0)

**Committee decision at 10 bps: reject, on one criterion.** Over 14.6 years the hardened strategy earns a Sharpe of
1.17 (CAGR 20.7 %, max drawdown −22 %) against 1.04 for the equal-weight index (CAGR 16.4 %, −27 %). The DSR is
1.00 and the walk-forward keeps 74 % of the in-sample Sharpe. It fails the PBO (0.76). Its six configurations
differ so little (var(SR) 1e-5) that which one is best in-sample says nothing about out-of-sample. The rule
rejects that mechanically, and this memo keeps the rule (see *Decision*). The factor regression answers the course
question: the strategy is **not only** a disguised momentum factor, but momentum, quality and a market beta of 1.05
explain 85 % of its variance.

## Hypothesis

Stocks that cluster with high-RSI peers outperform in the following month. That is a momentum hypothesis dressed
as unsupervised learning. The course clusters the 150 most liquid S&P 500 members each month on technical
indicators and rolling factor betas, then holds the cluster whose centroid has the highest RSI.

## Data (simulated market, snapshot `b77965917bd0`)

| Capability | Vintage used for | Notes |
|---|---|---|
| `equities.us.ohlcv` | features: first release; P&L: latest | daily bars of 260 names, 2010-01 → 2026-11, close at 21:00 UTC |
| `equities.us.universe` | point-in-time membership | index SIM200: quarterly reviews, changes known 0–3 days later, 33 names delisted |
| `equities.us.factors` | rolling betas | FF5 + MOM, published with a 60-day lag |
| `macro.us.rates` | optimiser's risk-free rate | DTB3 as known at the decision date |

The simulator plants momentum (a persistent monthly drift per name) and survivorship: the weakest members leave
the index, and half of them are delisted after a decline. Today's index list hides those names.

## Method

Both modes live in one module, as PLAN §6 requires. Flags switch each shortcut on or off.

| Step | Tutorial mode (course) | Hardened mode (published) |
|---|---|---|
| Universe | today's index list for the whole history | members known at each month end (`membership` panel) |
| Liquidity | top 150 by 5-year mean dollar volume | same, computed causally |
| Features | Garman-Klass vol, RSI(20), Bollinger bands, ATR(14), MACD, dollar volume, returns over 1/2/3/6/9/12 months; ATR and MACD z-scored **on the full sample**, outliers clipped by per-stock full-history quantiles | ATR / close, MACD / close, Bollinger position and width; cross-sectional clipping at each month end |
| Factor betas | rolling 24-month betas, gaps filled with the **full-sample mean**, publication lag ignored | only factor months published by the decision date; a full 24-month window or no beta |
| Clusters | K-Means, k = 4, RSI start centroids (30/45/55/70); the cluster at position k−1 | features standardised per month; the cluster with the highest RSI centroid |
| Weights | max-Sharpe on 12 months of daily returns, sample covariance, fixed 2 % risk-free rate | max-Sharpe with Ledoit-Wolf covariance and the DTB3 known at that date, or equal weights |
| Bounds | lower = ½·(1/n), upper 10 % | same; infeasible bounds or no tangency portfolio → equal weights, counted as a fallback |
| Execution | weights held for the month, no costs | lag of one session; costs, square-root impact and benchmark applied by the platform |

**Configuration choice.** Grid k ∈ {3, 4, 5} × {max-Sharpe, equal}, all six evaluated over the full history and
recorded in the trial ledger. The published configuration is the best gross Sharpe on the research window up to
2021-12-31: **k = 3, equal weights**. The hold-out from 2022-01-03 never enters the choice.

**Building blocks.** `qsp_core.features`, `qsp_core.cluster` (Lloyd's K-Means, silhouette, adjusted Rand index) and
`qsp_core.portfolio` (Ledoit-Wolf, bounded max-Sharpe with an analytic gradient, effective N). K-Means, silhouette,
ARI and Ledoit-Wolf are tested against scikit-learn 1.10 to 1e-10 (`tests/unit/test_m4_core.py`).

## From the course to the hardened strategy (waterfall, course window 10/2017 – 08/2023, gross)

| Step | Sharpe | Change |
|---|---|---|
| Course setup: today's index list, full-sample statistics, cluster k−1, sample covariance | 1.112 | |
| + point-in-time index membership | 1.018 | **−0.094**: survivorship bias of today's list |
| + causal features and the factor publication lag | 1.074 | +0.056 |
| + standardised features, cluster chosen by its RSI centroid | 1.111 | +0.037 |
| + Ledoit-Wolf covariance (the hardened method) | 1.126 | +0.015 |

Today's index list is the shortcut with the largest effect: it removes the names that were dropped and delisted,
and with them the losses. The look-ahead in the features happens to *cost* Sharpe on this market. A shortcut is a
bias of unknown sign, not necessarily an inflation.

## Results (hardened, own calendar 2012-04-30 → 2026-11-30, 252 sessions a year)

| Cost | Sharpe | CAGR | Max DD | Turnover / yr | Break-even | PSR | DSR (N = 6) |
|---|---|---|---|---|---|---|---|
| 0 bps (gross) | 1.26 | 22.3 % | −22.2 % | 13.2× | 162 bps | 1.000 | 1.000 |
| **10 bps** | **1.17** | **20.7 %** | **−22.4 %** | 13.2× | 162 bps | 1.000 | 1.000 |
| 25 bps | 1.05 | 18.3 % | −24.5 % | 13.2× | 162 bps | 1.000 | 1.000 |

Equal-weight point-in-time index (benchmark): Sharpe 1.04, CAGR 16.4 %, max drawdown −27.2 %. Against it: CAPM alpha 3.2 % p.a.
(Newey-West t 2.2), beta 1.05, information ratio 0.69, correlation 0.93. 95 % stationary-bootstrap CI of the Sharpe
0.70 to 1.65.

**Research window vs. hold-out (gross).** Sharpe 1.37 up to 2021, **1.36 from 2022**, hold-out CAGR 20.6 %. The
selected configuration did not degrade after the cut.

### Validation

| Criterion | Value | Light |
|---|---|---|
| PSR | 1.000 | green |
| Deflated Sharpe (N = 6, measured var(SR) 1.1e-5) | 1.000 | green |
| OOS / IS Sharpe (56 walk-forward windows) | 0.74 | green |
| Break-even / assumed cost | 16× | green |
| PBO (CSCV, 12 870 splits) | 0.76 | red |
| Max drawdown / benchmark | 0.83 | green |

### Factor attribution (FF5 + MOM, daily, Newey-West, 2012-04 → 2026-10, n = 3 764)

| Factor | Loading | t |
|---|---|---|
| MKT_RF | 1.05 | 88.3 |
| SMB | −0.06 | −4.3 |
| HML | 0.09 | 6.5 |
| RMW | 0.21 | 13.6 |
| CMA | 0.06 | 2.9 |
| **MOM** | **0.22** | **13.9** |
| alpha p.a. | 8.5 % | 5.6 |

R² 0.85. *Is the ML strategy only a disguised momentum factor?* Partly. The momentum loading is large and highly
significant, and so is a quality tilt (RMW). An annual alpha of 8.5 % (t 5.6) remains after all six factors. The
plausible reading on this market: the cluster picks up the planted drift faster than a 12-2-month momentum
factor can. On real data this alpha is the first number to distrust.

### Model KPIs (PLAN §6.2)

| KPI | Value | Reading |
|---|---|---|
| Silhouette (mean over 176 months) | 0.14 | weak cluster structure: the features overlap |
| ARI cluster stability (month to month) | 0.09 | cluster memberships change a lot from one month to the next; the strategy's ~13× turnover comes from there |
| Optimiser fallback rate | 0.0 | the published configuration uses equal weights. The max-Sharpe variants fall back to equal weights in 0 / 8.5 / 20 % of months for k = 3 / 4 / 5: smaller clusters make the 10 % cap infeasible more often, or no name beats the T-bill |
| Effective N (1/HHI) | 40.7 | equal weights over an average cluster of 41 names. The max-Sharpe variant with k = 3 concentrates the same clusters into 18.6 effective names |

**Capacity.** Under square-root impact on simulated volumes the Sharpe falls from 1.17 to 1.15 at $10 m and 1.09
at $100 m, and halves at about $5 bn. Unlike the crypto simulator, the equity simulator derives dollar volume from
market capitalisation, so the order of magnitude is meaningful; the figure is still illustrative.

**In the comparison.** On the common calendar with the crypto strategies (2025-03-31 → 2026-11-30, 436 sessions)
its Sharpe is 0.74. The correlation of daily net returns is 0.04 with `strat-garch-breakout` and −0.08 with
`strat-trend-carry`.

## Mathematical Formulation

Full Dual-Layer specification: [`docs/strategies-math-and-kpis.md`](../../../docs/strategies-math-and-kpis.md#2-strat-cluster-momentum-s1--clustering--factor-equity). Equations match `src/cluster_momentum/logic.py` and `qsp_core.math_spec` 1:1.

1. **Filtration ($\mathcal{F}_t$):** Month-end decisions read `first_release` OHLCV, point-in-time index membership ($M_t$, resolved via `resolve_index_id` for `SIM200` / `SP500`), causal `DTB3` / `TBILL13W`, and FF5 factors whose month is fully published ($\max_{d\in m}\kappa(d) \le t$, ~60 d lag).
2. **Features & K-Means:** Top `top_n = 150` members by trailing 60-month average dollar volume (`min_periods = 12`). Garman–Klass uses `adj_close` (`logic.py:146`); RSI(20) & ATR(14)/close use Wilder RMA; MACD(12,26)/close uses `min_periods = 26`; Bollinger Bands use $\ln(1 + C^{\mathrm{adj}})$ with **`ddof = 0`**; multi-horizon returns $h \in \{1,2,3,6,9,12\}$ clip cross-sectionally at $[q_{0.005}, q_{0.995}]$:
   $$\mathrm{GK}_{i,t} = \tfrac{1}{2}\left(\ln\frac{H_{i,t}}{L_{i,t}}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C^{\mathrm{adj}}_{i,t}}{O_{i,t}}\right)^2, \qquad \mathrm{bb\_pos}_{i,t} = \frac{\ln(1+C^{\mathrm{adj}}_{i,t}) - (\mu_{20} - 2\sigma_{20})}{4\sigma_{20}}$$
   $$r^{(h)}_{i,m} = \left(1 + \mathrm{clip}_{[q_{0.005}, q_{0.995}]}(R^{(h)}_{i,m})\right)^{1/h} - 1, \qquad z_{i,j} = \mathrm{clip}\!\left(\frac{x_{i,j} - \mu_j}{\sigma_j},\,-3,\,3\right)$$
   Rolling 24-month FF5 betas (`min_obs = 24` in hardened mode) join the standardized panel. Deterministic Lloyd K-Means is seeded at standardized `TARGET_RSI[k]` (`[35,50,65]`, `[30,45,55,70]`, `[30,40,50,60,70]`) and picks $c^* = \arg\max_c \bar{z}_{c,\mathrm{RSI}}$.
3. **Portfolio optimization & fallback:** Over trailing `cov_months = 12` daily returns ($\ge 90\%$ finite), Ledoit–Wolf shrinkage covariance ($\times 252$) and geometric annualized $\hat{\mu}$ feed bounded SLSQP max-Sharpe (`lower = round(1/(2N), 3)`, `upper = 0.10`, `DTB3` as $r_f$). Infeasibility, $\max \hat{\mu}_i \le r_f$, or non-convergence falls back to `1/N`. Grid: $k \in \{3,4,5\} \times \{\text{max\_sharpe}, \text{equal}\}$ ($N = 6$ `[MEAS]`).
   $$\hat{\Sigma} = 252\left[(1-\delta)\hat{S} + \delta\,\bar{v}\,I\right], \qquad \max_w \frac{w^\top \hat{\mu} - r_f}{\sqrt{w^\top \hat{\Sigma} w}} \;\;\text{s.t.}\;\; \mathbf{1}^\top w = 1,\; \ell \le w_i \le 0.10$$
4. **Execution & costs:** Daily weights execute at $t + 1$ (`lag = 1`, $P = 252$), zero funding carry, lagged 20-day volatility/ADV square-root impact (`bars_per_day = 1`):
   $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
5. **Bias decomposition:** Five cumulative switches (`m4-verification.json`, `[SIM]`) quantify tutorial shortcuts on `2017-10` → `2023-08` (see waterfall above: `1.112 → 1.018 → 1.074 → 1.111 → 1.126`).

### Archetype-Specific Quality KPIs

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Mean Silhouette Score | $\bar{s} = \frac{1}{N}\sum_{i=1}^{N}\frac{b(i) - a(i)}{\max\{a(i), b(i)\}}$ | `[0.10, 0.50]` | `< 0.05` (weak separation) | `0.143` `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| Month-to-Month ARI | $\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - \mathbb{E}[\mathrm{RI}]}{\frac{1}{2}(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}) - \mathbb{E}[\mathrm{RI}]}$ | `[0.30, 0.90]` | `< 0.20` (unstable regime) | `0.087` `[SIM]` (`m4`, red) / Pending M5.5 `[LIVE]` |
| Optimizer Fallback Rate | $\frac{\#\{\mathrm{SLSQP\ failed\ or\ infeasible}\}}{M}$ | `<= 10%` | `> 30%` (frequent `1/N`) | `0.0%` eq / `0, 8.5, 20%` mS `[SIM]` / Pending `[LIVE]` |
| Effective $N$ ($1/\mathrm{HHI}$) | $N_{\mathrm{eff}} = \frac{(\sum_i |w_i|)^2}{\sum_i w_i^2}$ | `>= 10` | `< 5` (concentrated) | `40.68` eq / `18.6` mS `[SIM]` (`m4`) / Pending `[LIVE]` |
| FF5+MOM Factor $R^2$ | $R^2 = 1 - \frac{\sum_t \hat{\varepsilon}_t^2}{\sum_t (r_t - \bar{r})^2}$ | `[0.50, 0.90]` | `> 0.95` (pure factor beta) | `0.853` `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| FF5+MOM Alpha $t$ (NW) | $t_{\mathrm{NW}}(\hat{\alpha}) = \hat{\alpha} / \widehat{\mathrm{SE}}_{\mathrm{NW}}(\hat{\alpha})$ | `>= 2.0` | `< 0.0` | `5.60` (`8.52%` p.a.) `[SIM]` (`m4`) / Pending `[LIVE]` |
| Hold-Out Sharpe (`2022+`) | $\mathrm{SR}_{\mathrm{HO}} = (\bar{r}_{\mathrm{HO}}/s_{\mathrm{HO}})\sqrt{252}$ | `>= 0.50` | `< 0.0` | `1.357` `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| Post-Pub Sharpe (`2023-11+`) | $\mathrm{SR}_{\mathrm{PP}} = \frac{\overline{r^{\mathrm{net}}_{\mathrm{PP}} - r_f}}{s(r^{\mathrm{net}}_{\mathrm{PP}} - r_f)}\sqrt{252}$ | `>= 0.30` | `< 0.0` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Hybrid Sharpe (common cal.) | $\mathrm{SR}_{\mathrm{hyb}}$ (`252`/yr) | `>= 0.50` | `< 0.0` | `1.256` (DSR `0.910`, yellow) `[SIM]` (`m2`; simulated equity inputs aligned on the m2 hybrid calendar with live Binance crypto) |

*Note (M5.5 Online S&P-500 & Fallback):* Online execution over real S&P 500 constituents requires `QSP_HTTP_CONTACT` (for the Wikipedia point-in-time universe) and `QSP_YAHOO_SYMBOLS=sp100|sp500` (cached incremental Yahoo backfill), alongside keyless `kenneth-french` and `fred` (`TBILL13W` fallback when `FRED_API_KEY` is unset). Without `.env` keys/contact, S1 keeps `data_modes = ["simulated", "hybrid", "replay"]` and falls back deterministically to verified `replay(online)` bundles or the `SIM200` snapshot.

## Risks

- **Synthetic edge.** The simulator plants the momentum this strategy harvests. The numbers show that the pipeline
  finds it and prices it. They do not show that the course strategy works on the S&P 500.
- **Beta.** A beta of 1.05 and a correlation of 0.93 with the index: most of the return is market exposure. A
  drawdown of −22 % is a market drawdown.
- **Turnover from unstable clusters.** An ARI of 0.09 means the portfolio is largely rebuilt every month. The gross
  alpha against the index (4.5 % p.a.) is gone at about 35 bps per unit of turnover; at 25 bps it is 1.2 % (t 0.8).
- **Online mode.** S1 runs in simulated, hybrid and replay mode. The online universe needs the Wikipedia source and
  `QSP_HTTP_CONTACT`, and the Yahoo backfill would have to cover the whole index. Until then the module declares
  `data_modes = ["simulated", "hybrid", "replay"]` and the scheduler does not plan it online.

## Decision

Reject at the committee, on PBO alone, and keep the rule. A PBO of 0.76 among six near-identical configurations
says that the *choice among them* is noise, not that the strategy is noise: the DSR and the walk-forward speak for
the latter. Changing the threshold after seeing this result would be the very selection bias the committee exists to
prevent. The next step is a less redundant grid (for example the feature set or the holding period instead of k),
which the trial ledger will count against the strategy.
