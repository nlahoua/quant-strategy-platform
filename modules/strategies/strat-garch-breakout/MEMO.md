# Memo: `strat-garch-breakout`, GARCH volatility breakout (v0.1.0)

**Committee decision at 10 bps: reject.** It is very profitable before costs, and the parameter choice is
robust (PBO 0.004, out-of-sample Sharpe 98 % of in-sample). But the edge is cost-fragile, with break-even at about
19 bps per unit of turnover. The Deflated Sharpe Ratio (DSR) is only 0.13: the 12 configurations of its grid
disagree so much that the best of them is no surprise. Its capacity is negligible.

## Hypothesis

An hourly return that is large **relative to the volatility a GARCH(1,1) forecast for that hour**
carries short-horizon continuation. When |r_t / σ̂_t| > 2, the strategy enters in the direction of
the shock and holds for 6 hours.

This is the intraday GARCH idea from the course (strategy 3), reframed in two ways:

- The signal is a *volatility-normalised shock*, not a raw prediction-error rule.
- It is evaluated with the platform's bitemporal and multiple-testing machinery.

## Data

| Capability | Vintage used for | Notes |
|---|---|---|
| `crypto.spot.ohlcv` (5-min bars, SIMBTC / SIMETH / SIMNOISE) | signals: **first release**; P&L: **latest** | the injected revision (SIMBTC 2026-03-12 14:05, printed ×1.08 and corrected 48 h later) hits exactly this split |

In M0 the source is the `simulator`. SIMBTC carries a planted breakout-continuation mechanism. SIMNOISE
carries none: it is a built-in negative control.

## Method (causal by construction)

1. **Refits.** The 5-min data are resampled to hourly closes. GARCH(1,1) with Student-t errors is
   refitted **weekly** on a trailing 60-day window. The window is taken from the **exact vintage known
   at the refit time** (`PointInTimeView.panel_as_of`), so a later correction never leaks into an
   earlier fit.
2. **Forecasts between refits.** The variance is filtered forward bar by bar. The forecast for hour
   *t* uses returns up to *t − 1* only.
3. **Execution and costs.** A decision at the close of *t* executes at *t + 1* (engine invariant).
   Costs are charged per unit of turnover, in the bar where the trade executes.
4. **Causality test.** `tests/unit/test_bitemporal.py` perturbs every price after a cut-off and asserts
   that no weight before the cut-off changes.

## Results (simulated mode, snapshot `e4b49d222d2c`, common calendar 2025-03-31 → 2026-11-30, daily buckets)

| Cost | Sharpe (excess of T-bill) | CAGR | Max DD | DSR (N = 12) | Light |
|---|---|---|---|---|---|
| 0 bps (gross) | 4.64 | 304.6 % | −15.0 % | 1.000 | green |
| 5 bps | 3.35 | 175.1 % | −16.5 % | 0.945 | yellow |
| **10 bps** | **2.08** | **87.0 %** | **−19.7 %** | **0.128** | **red** |
| 25 bps | −1.66 | −41.3 % | −62.7 % | 0.000 | red |

- Turnover: about 770× per year; average holding period about 6 hours.
- PSR: 0.996. Break-even cost: 18.6 bps.
- Replay on the frozen snapshot reproduces the returns **bit for bit** (hash `fe7e6aee1b9f6ceb`).

Reproduce these results with `qsp compare --cost-bps 0|5|10|25 --validate`.

### Validation (M3)

| Criterion | Value | Light |
|---|---|---|
| PSR | 0.996 | green |
| Deflated Sharpe (N = 12, measured var(SR) 0.0087) | 0.128 | red |
| OOS / IS Sharpe (walk-forward, 1 y IS / 1 q OOS) | 0.98 | green |
| Break-even / assumed cost | 1.9× | yellow |
| PBO (CSCV, 12 870 splits) | 0.004 | green |
| Max drawdown / equal-weight benchmark | ≤ 1× | green |

- The DSR fell from 0.879 (M0) to 0.128. M0 assumed the null dispersion `1/(T−1)` for the trials; M3 measures it
  on the published grid. Hold periods of 3 to 12 hours trade at very different turnover, so the configurations'
  Sharpe ratios spread widely, and a Sharpe of 2 is what the best of 12 such variants reaches without skill.
- Own-calendar tearsheet (2025-01-30 → 2026-11-30): Sharpe 2.13, 95 % stationary-bootstrap CI 0.71–3.72, CAPM beta
  0.01, alpha 63 % p.a. with a Newey-West t-value of 2.8.
- **Capacity:** with square-root impact the Sharpe halves below $10 k of capital (−10.9 at $1 m, −21.5 at
  $100 m). On the simulator this is partly an artefact: `SIMNOISE` trades only about $1 m a day, because simulated
  volumes do not scale with price. The mechanism is right, the dollar figure is illustrative.

`uv run qsp tearsheet strat-garch-breakout` writes the full tearsheet to `.qsp/reports/`.

## Mathematical Formulation

Full Dual-Layer specification: [`docs/strategies-math-and-kpis.md`](../../../docs/strategies-math-and-kpis.md#4-strat-garch-breakout-s3--volatility--garch-breakout). Equations match `src/garch_breakout/logic.py` and `qsp_core.math_spec` 1:1.

1. **Filtration & resampling ($\mathcal{F}_t$):** 5-minute `first_release` closes resampled to closed hourly bars (`label="right", closed="right"`, truncated at latest bar). Weekly refits (`refit_days = 7`) read `panel_as_of("close", t_fit)` over `[t_fit - 60d, t_fit]`:
   $$r_{i,t} = \ln\frac{C^{\mathrm{first}}_{i,t}}{C^{\mathrm{first}}_{i,t-1}}, \qquad h_{i,t} = \mathbb{E}\!\left[r_{i,t}^2 \mid \mathcal{F}_{t-1}\right]$$
2. **GARCH(1,1)-$t$ estimator & EWMA benchmark:** Zero-mean Student-$t$ GARCH(1,1) fitted on percentage returns (`100 * r`, `rescale = False`); `omega` rescaled via `/ 1e4`; recursion initialized with `np.nanvar(window)` (`ddof = 0`):
   $$\omega = \frac{\hat{\omega}_{\%}}{10^4}, \quad h_{i,t} = \omega + \alpha\,r_{i,t-1}^2 + \beta\,h_{i,t-1}, \quad \hat{\sigma}_{i,t} = \sqrt{h_{i,t}}, \quad z_{i,t} = \frac{r_{i,t}}{\hat{\sigma}_{i,t}}$$
   $$h^{\mathrm{EWMA}}_{i,t} = 0.94\,h^{\mathrm{EWMA}}_{i,t-1} + 0.06\,r_{i,t-1}^2$$
3. **Position sizing & entry/hold rule:** Grid $\theta \in \{1.5, 2.0, 2.5, 3.0\} \times H \in \{3, 6, 12\}\text{ h}$ ($N = 12$ trials `[MEAS]`):
   $$p_{i,t} = \begin{cases} \mathrm{sign}(z_{i,t}) & |z_{i,t}| > \theta \text{ (reset timer } H\text{)} \\ p_{i,t-1} & \text{remaining} > 0 \\ 0 & \text{otherwise} \end{cases}, \qquad w_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}$$
4. **Execution, carry & market impact:** Hourly decisions at $t$ execute at $t + 1$ (`lag = 1`, $P = 365 \times 24 = 8{,}760$ bars/yr; daily scorecard $P = 365$). Spot crypto carries zero funding (`carry = 0`). Square-root impact uses lagged 20-day volatility and ADV (`bars_per_day = 24`):
   $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
5. **Forecast loss & multiple-testing controls:** $\mathrm{QLIKE}_t = \ln h_t + r_t^2 / h_t$, Diebold–Mariano Newey–West $t$-stat ($L = \lfloor 4(T/100)^{2/9} \rfloor$) on $\bar{d}_t = \mathrm{mean}_i(\mathrm{QLIKE}^{\mathrm{GARCH}}_{i,t} - \mathrm{QLIKE}^{\mathrm{EWMA}}_{i,t})$. Replacing M0's null variance $1/(T-1)$ with measured grid $\operatorname{Var}(\widehat{\mathrm{SR}}) = 0.0087$ `[SIM]` dropped DSR from `0.879` → `0.128` `[SIM]`.

### Archetype-Specific Quality KPIs

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| QLIKE Variance Loss | $\overline{\mathrm{QLIKE}} = \frac{1}{T}\sum_t(\ln h_t + r_t^2/h_t)$ | Lower is better | Worse than EWMA | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Variance Forecast MSE | $\mathrm{MSE} = \frac{1}{T}\sum_t (r_t^2 - h_t)^2$ | Lower is better | Spike / divergence | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Mincer–Zarnowitz $R^2$ | $r_t^2 = a + b\,h_t + \varepsilon_t$ | `>= 0.05` | `< 0.01` (uninformative) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Diebold–Mariano $t$ vs. EWMA | $\mathrm{DM} = \frac{\overline{\mathrm{QLIKE}_G - \mathrm{QLIKE}_E}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}}$ | `<= -1.96` | `> +1.96` (worse than EWMA) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| GARCH Convergence Rate | $\frac{\#\{\omega>0,\alpha\ge 0,\beta\ge 0,\alpha+\beta<1\}}{\#\mathrm{fits}}$ | `>= 95%` | `< 80%` (non-stationary) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Mean Persistence ($\alpha + \beta$) | $\overline{\alpha + \beta}$ | `[0.85, 0.99]` | `>= 1.00` (explosive) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Trades per Day | $\frac{\#\{\tau_t > 0\}}{T / 24}$ | `[0.5, 4.0]` | `> 8.0` (over-trading) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Break-Even Gross bps / Trade | $\mathrm{BE} = \frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t}\times 10^4$ | `>= 15 bps` | `< 5 bps` (eaten by fees) | `18.6 bps` `[SIM]` (`m3`) / Pending `[LIVE]` |
| Long / Short Gross PnL Share | $\frac{\mathrm{PnL}_{L/S}}{|\mathrm{PnL}_L| + |\mathrm{PnL}_S|}$ | `[-0.2, +0.9]` | Single-side extreme | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Net Sharpe / DSR (10 bps) | $\widehat{\mathrm{SR}}_{\mathrm{ann}}$ / $\mathrm{DSR}_{N=12}$ | `DSR >= 0.95` | `DSR < 0.50` (reject) | `2.08` / `0.128` `[SIM]` (`m3`); `-1.49` / `0.0001` (`6.07e-5`, PSR `0.033`) `[LIVE]` (`m2`) |
| PBO (CSCV, 12,870 splits) | $\frac{1}{|\mathcal{C}|}\sum_c \mathbf{1}\{\lambda_c \le 0\}$ | `<= 0.20` | `> 0.50` | `0.004` `[SIM]` (`m3`) / Pending `[LIVE]` |

*Note (M5.5 Online & Fallback):* Online execution uses the keyless `binance` source (no `QSP_HTTP_CONTACT` or `QSP_YAHOO_SYMBOLS=sp100|sp500` equity backfill required; Binance live result in `m2-verification.json`: Sharpe `-1.49` (`-1.4928`), CAGR `-36.3%`, Max DD `-57.5%`, PSR `0.033`, DSR `0.0001` (`6.07e-5`) `[LIVE]`). In offline or zero-key environments, `replay(online)` reproduces verified bundles bit-for-bit, or simulated snapshot `e4b49d222d2c` runs deterministically.

## Risks

- **Costs dominate.** A realistic taker fee plus slippage on a liquid crypto venue is 5–15 bps, which
  is right where the verdict flips. Market impact makes it worse with every dollar of capital (see capacity).
- **Planted mechanism.** On synthetic data the strategy recovers a mechanism we put there. The real
  test is M2's online mode (Binance), where no such guarantee exists.
- **Parameter search.** The module publishes its whole grid of 12 configurations with every run; the trial
  registry counts every configuration ever evaluated, so any extra search raises N automatically.

## Decision

Reject for capital; keep the module as the platform's reference strategy. It shows what the scorecard is for: a
gross Sharpe above 4 and a clean out-of-sample record are not treated as a result until they clear costs, selection
bias and capacity.
