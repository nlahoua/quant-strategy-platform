# Memo: `strat-trend-carry`, trend + funding carry on perpetuals (v0.1.0)

**Committee decision at 10 bps: reject.** It is cost-robust: break-even is about 75 bps, and turnover
is only about 12× per year. But the Sharpe of 0.46 over 20 months is too weak to separate from luck (PSR 0.72), and
the choice among its six parameter sets does not carry over out-of-sample (PBO 0.56).

## Hypothesis

Slow time-series momentum earns a premium. Tilting **against crowded funding** adds a carry component:
the strategy goes short when longs pay an unusually high rate. Positions are volatility-targeted, so
each asset contributes similar risk.

## Data

| Capability | Vintage used for | Notes |
|---|---|---|
| `crypto.spot.ohlcv` | signals: first release; P&L: latest | daily closes (fixed 24 h bins, labelled at 00:00 UTC) |
| `crypto.perp.funding` | signals and cash flow | 8-hourly settlement; longs pay `funding_rate`, shorts receive it |

Only assets with a funding market are traded.

## Method

- **Trend.** EMA(20) − EMA(80) of log prices, normalised by volatility and squashed with `tanh`. The grid
  (fast 10 / 20 days × slow 60 / 80 / 120 days) is published with every run; all six configurations share a
  120-day warm-up, so they are compared on the same days.
- **Carry.** The 90-day z-score of daily funding, clipped to ±2. Weight: 35 %.
- **Sizing.** Target volatility 40 % p.a. per asset, maximum leverage 2.
- **No-trade band.** A position only moves when its target drifts by more than 10 %. This band is why
  turnover stays low.
- **P&L.** Price return + funding cash flow. Funding is booked explicitly as `carry`, not hidden inside
  the return.

## Results (simulated mode, snapshot `e4b49d222d2c`, common calendar 2025-03-31 → 2026-11-30)

| Cost | Sharpe | CAGR | Max DD | Turnover / yr | Break-even | PSR | DSR (N = 6) |
|---|---|---|---|---|---|---|---|
| 0 bps (gross) | 0.59 | 8.9 % | −11.2 % | 12× | 74.9 bps | 0.780 | 0.696 |
| **10 bps** | **0.46** | **7.6 %** | **−11.8 %** | 12× | 74.9 bps | 0.724 | 0.628 |
| 25 bps | 0.25 | 5.7 % | −12.7 % | 12× | 74.9 bps | 0.628 | 0.518 |

### Validation (M3)

| Criterion | Value | Light |
|---|---|---|
| PSR | 0.724 | red |
| Deflated Sharpe (N = 6, measured var(SR) 0.00007) | 0.628 | yellow |
| OOS / IS Sharpe | – (in-sample Sharpe ≤ 0 in the walk-forward) | grey |
| Break-even / assumed cost | 7.5× | green |
| PBO (CSCV, 12 870 splits) | 0.56 | red |
| Max drawdown / equal-weight benchmark | ≤ 1× | green |

- The DSR is higher than in M0 (0.253): the six configurations behave alike, so the measured dispersion of their
  Sharpe ratios is far below the null default. The PSR and the PBO are what reject it.
- 95 % stationary-bootstrap CI of the Sharpe: −1.04 to 1.89. CAPM alpha 3.8 % p.a., Newey-West t-value 0.57.
- **Capacity:** the Sharpe halves at about $3 m of capital under square-root impact (0.32 at $1 m, −0.88 at
  $100 m), on simulated volumes.
- The common warm-up moved the start of its published book from 2025-02-19 to 2025-03-31, and with it the common
  calendar of the scorecard.

Its correlation with `strat-garch-breakout` is about −0.02 on daily net returns. That makes it a
diversifier, which is the input the allocator module (M7) is built to exploit.

## Mathematical Formulation

Full Dual-Layer specification: [`docs/strategies-math-and-kpis.md`](../../../docs/strategies-math-and-kpis.md#5-strat-trend-carry--vol-targeted-trend--funding-carry). Equations match `src/trend_carry/logic.py` and `qsp_core.math_spec` 1:1.

1. **Filtration & resampling ($\mathcal{F}_t$):** `first_release` spot closes, volumes, and 8-hourly perpetual funding settlements aggregated into fixed 24 h UTC bins (`label="right", closed="right"`, truncated at latest bar):
   $$f_{i,d} = \sum_{s \in d} \mathrm{funding\_rate}_{i,s} \quad (\text{3× 8h settlements / 24h bar})$$
2. **Trend & contrarian carry estimators:** EWMA volatility uses `span = 30, min_periods = 20` (bias-corrected std $\equiv \mathrm{ddof}=1$); carry z-score uses rolling 90 days (`min_periods = 30`, `ddof = 1`); $\lambda_c = 0.35$:
   $$\mathrm{trend}_{i,t} = \mathrm{EMA}_{\mathrm{fast}}(\ln C^{\mathrm{first}}_{i,t}) - \mathrm{EMA}_{\mathrm{slow}}(\ln C^{\mathrm{first}}_{i,t}), \qquad s^{\mathrm{trend}}_{i,t} = \tanh\!\left(\frac{\mathrm{trend}_{i,t}}{(\hat{\sigma}_{i,t}/\sqrt{365})\sqrt{L_{\mathrm{slow}}}}\right)$$
   $$z^{\mathrm{carry}}_{i,t} = \frac{1}{2}\,\mathrm{clip}\!\left(\frac{f_{i,t} - \bar{f}_{i,90}}{s_{f,i,90}},\,-2,\,2\right), \qquad \mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{trend}}_{i,t} - \lambda_c\,z^{\mathrm{carry}}_{i,t}$$
3. **Vol-targeting & no-trade band:** Per-asset target vol $\sigma^* = 0.40$ p.a., leverage cap $L_{\max} = 2.0$, no-trade band $b = 0.10$, shared 120-day warm-up across all 6 grid configs (`fast_days` $\in \{10, 20\} \times$ `slow_days` $\in \{60, 80, 120\}$, $N = 6$ `[MEAS]`):
   $$\tilde{w}_{i,t} = \frac{1}{N_{\mathrm{sym}}}\,\mathrm{clip}\!\left(\mathrm{raw}_{i,t}\cdot\frac{\sigma^*}{\hat{\sigma}_{i,t}},\,-L_{\max},\,L_{\max}\right), \qquad w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}| > b / N_{\mathrm{sym}} \\ w_{i,t-1} & \text{otherwise} \end{cases}$$
4. **Execution, carry & market impact:** Daily decisions execute at $t + 1$ (`lag = 1`, $P = 365$). Funding carry enters `gross_return` explicitly with sign **`carry = -funding_rate`** per unit long (`qsp_core.costs.funding_carry`). Square-root impact uses lagged 30-day vol and 20-day ADV (`bars_per_day = 1`):
   $$r^{\mathrm{gross}}_t = \sum_i w^{\mathrm{held}}_{i,t}\left(r_{i,t} - f_{i,t}\right), \qquad r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\,\mathrm{impact\_unit}_t$$
5. **Grid & regime controls:** Band turnover savings $1 - \sum|\Delta w|/\sum|\Delta\tilde{w}|$, gross PnL split ($\mathrm{PnL}_{\mathrm{trend}}$ vs. $\mathrm{PnL}_{\mathrm{carry}}$), and high-/low-funding crowding Sharpe split at $\mathrm{median}(|\bar{f}_t|)$. Measuring cross-sectional $\operatorname{Var}(\widehat{\mathrm{SR}}) = 0.00007$ `[SIM]` lifted DSR from `0.253` (M0) → `0.628` (M3) `[SIM]`.

### Archetype-Specific Quality KPIs

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Price Trend PnL | $\mathrm{PnL}_{\mathrm{trend}} = \sum_{t,i} w_{i,t-1}\,r_{i,t}$ | `> 0` | `< 0` (whipsaw loss) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Funding Carry PnL | $\mathrm{PnL}_{\mathrm{carry}} = \sum_{t,i} w_{i,t-1}(-f_{i,t})$ | `> 0` | `< 0` (paying funding) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Carry PnL Share | $\frac{\mathrm{PnL}_{\mathrm{carry}}}{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}$ | `[0.05, 0.70]` | `< -0.20` (funding drag) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Realized Ann. Volatility | $\mathrm{std}(r^{\mathrm{gross}},\,\mathrm{ddof}=1)\sqrt{365}$ | `[20%, 50%]` | `> 60%` (uncontrolled) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Realized / Target Vol Ratio | $\hat{\sigma}_{\mathrm{ann}} / \sigma^*$ | `[0.50, 1.20]` | `> 1.50` (vol overshoot) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Funding Capture (bps/yr) | $\frac{\mathrm{PnL}_{\mathrm{carry}}}{T / 365}\times 10^4$ | `>= 50 bps/yr` | `< 0 bps/yr` | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| No-Trade Band Savings | $1 - \frac{\sum|\Delta w|}{\sum|\Delta\tilde{w}|}$ | `>= 10%` | `< 0%` (ineffective band) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Average Holding Period | $H = \frac{2\,\overline{\mathrm{GE}}}{\overline{\tau}}$ | `[5, 90] d` | `< 2 d` (excessive churn) | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| High-/Low-Funding Sharpe | $\mathrm{SR}(r^{\mathrm{gross}}_t \mid |\bar{f}_t| \gtrless \mathrm{med})$ | `>= 0.30` | `< -0.50` | Pending M5.5 `[SIM]` / Pending `[LIVE]` |
| Break-Even Cost (bps) | $\frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t}\times 10^4$ | `>= 30 bps` | `< 15 bps` | `74.9 bps` `[SIM]` (`m3`) / Pending `[LIVE]` |
| Net Sharpe / PSR / DSR (10 bps) | $\widehat{\mathrm{SR}}_{\mathrm{ann}}$ / $\mathrm{PSR}$ / $\mathrm{DSR}_{N=6}$ | `PSR, DSR >= 0.95` | `PSR < 0.80` (reject) | `0.46 / 0.724 / 0.628` `[SIM]` (`m3`); `-0.38 / 0.312 / 0.185` `[LIVE]` (`m2`) |
| PBO (CSCV, 12,870 splits) | $\frac{1}{|\mathcal{C}|}\sum_c \mathbf{1}\{\lambda_c \le 0\}$ | `<= 0.20` | `> 0.50` (reject) | `0.556` `[SIM]` (`m3`) / Pending `[LIVE]` |

*Note (M5.5 Online & Fallback):* Online execution uses the keyless `binance` source (no `QSP_HTTP_CONTACT` or `QSP_YAHOO_SYMBOLS=sp100|sp500` equity backfill required; Binance live result in `m2-verification.json`: Sharpe `-0.38` (`-0.3832`), CAGR `-0.6%`, Max DD `-11.9%`, PSR `0.312`, DSR `0.185` `[LIVE]`). In offline or zero-key environments, `replay(online)` reproduces verified bundles bit-for-bit, or simulated snapshot `e4b49d222d2c` runs deterministically.

## Risks

- **Short sample.** 20 months is short for a slow trend signal. Significance needs years of data or
  many assets.
- **Funding regimes.** Funding regimes are not stationary.
- **Trial count.** The trial count (6) is small, and the registry enforces it: any configuration added later
  counts for good.

## Decision

Keep the module as the low-turnover, cost-robust counterweight in the comparison. The memo states
plainly that a positive but insignificant Sharpe is "not significant", not "promising".
