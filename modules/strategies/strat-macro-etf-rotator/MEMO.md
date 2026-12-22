# strat-macro-etf-rotator — Mathematical Derivation & Archetype KPIs

**Archetype:** Tax- & Fee-Efficient Cross-Asset Macro-Regime ETF Rotation (`calendar = 252`)
**Data Sources:** `equities.global.ohlcv`, `instruments.reference`, `fx.eur.reference`, `macro.eu.rates` (`€STR`)
**Epistemic Origin:** First-principles quant design (`0` app-LLM calls, `0` tokens).
**Estimator Version:** `v2_causal_asof_fx_estr` (per-bar `max(event_time, knowledge_time) <= bar_ts` via `merge_asof`, fixed decimal unit contracts, zero global `nanmax` auto-scaling).

## 1. Bitemporal Filtration & Dynamic EUR Universe

All ETF candidates are discovered dynamically from `instruments.reference` (`asset_class == "etf"` — zero hardcoded winner tickers). Non-EUR prices are converted causally using ECB `fx.eur.reference` (`foreign currency per 1 EUR`, aligned strictly via `max(event_time, knowledge_time) <= t`):

$$P^{\mathrm{EUR}}_{i,t} = \begin{cases} P^{\mathrm{first}}_{i,t} & c_i = \mathrm{EUR} \\ P^{\mathrm{first}}_{i,t} / \mathrm{FX}^{\mathrm{asof}}_{c_i/\mathrm{EUR},t} & c_i \neq \mathrm{EUR} \end{cases}, \qquad r^{\mathrm{netTER}}_{i,t} = \frac{P^{\mathrm{EUR},\mathrm{latest}}_{i,t}}{P^{\mathrm{EUR},\mathrm{latest}}_{i,t-1}} - 1 - \frac{\mathrm{TER}_i}{252}$$

Signals read strictly `first_release` prices (`knowledge_time <= t`); P&L uses `latest` adjusted prices with execution `lag = 1`.

## 2. Excess-Trend & Macro Regime Estimators

Over lookback $L \in \{63, 126\}$ trading days, compute risk-adjusted excess trend over the causal ECB €STR daily rate $r^{\mathrm{ESTR}}_t$ (decimal contract, `merge_asof` on `max(event_time, knowledge_time) <= t`):

$$\widehat{\mathrm{SR}}_{i,t}(L) = \frac{\bar{r}_{i,t-L:t} - \bar{r}^{\mathrm{ESTR}}_{t-L:t}}{\mathrm{sd}_{t-L:t}(r_i)\;(\mathrm{ddof}=1)} \sqrt{252}$$

Macro stress gate triggers whenever median cross-ETF realized volatility ratio spikes or 63-day €STR jumps sharply:

$$\mathrm{stressed}_t = \mathbf{1}\!\left[\mathrm{median}_i\!\left(\frac{\hat{\sigma}_{i,20,t}}{\hat{\sigma}_{i,126,t}}\right) > 1.25 \;\lor\; \left(r^{\mathrm{ESTR,ann}}_t - r^{\mathrm{ESTR,ann}}_{t-63}\right) > 0.005\right]$$

## 3. Defensive Rotation & Position Cap

The 2 lowest-volatility eligible ETFs ($\mathcal{D}_t$) are identified dynamically every rebalance date (`21` trading days). In calm regimes, inverse-volatility weights ($\hat{\sigma}_{i,126,t}$) are assigned across positive-excess-trend ETFs ($\mathcal{P}_t = \{j : \widehat{\mathrm{SR}}_{j,t} > 0\}$) subject to $0 \le w_i \le w_{\max} = 0.25$, filling any uninvested residual sequentially into $\mathcal{D}_t$ (also capped at `0.25`). In stressed regimes, $\mathcal{D}_t$ receives priority (`0.25` each) plus positive-trend hedges ($\widehat{\mathrm{SR}}_{i,t} > 0.2$, capped at `0.25` each until $\sum_i w^{\star}_{i,t} \le 1$):

$$w^{\star}_{i,t} = \mathrm{clip}\!\left(\frac{1/\hat{\sigma}_{i,126,t}}{\sum_{j \in \mathcal{P}_t} 1/\hat{\sigma}_{j,126,t}},\; 0,\; 0.25\right) \quad \text{(calm; residual } 1 - \sum w \text{ sequentially} \to \mathcal{D}_t\text{)}$$

$$w^{\star}_{i,t} = 0.25\;\mathbf{1}_{i \in \mathcal{D}_t} + 0.25\;\mathbf{1}_{i \notin \mathcal{D}_t \land \widehat{\mathrm{SR}}_{i,t} > 0.2} \quad \text{(stressed, } \sum_i w^{\star}_{i,t} \le 1\text{)}$$

Missing/halted bars immediately drop weight to `0` (zero zombie `.ffill()` positions).

## 4. Execution Costs & German Tax Deadband

An exact L1 no-trade deadband $\delta_{\mathrm{db}} \in \{0.04, 0.08\}$ suppresses marginal monthly weight changes to minimize broker fees, spread, and unnecessary German `Abgeltungsteuer+Soli` (`26.375%`, mitigated by `30%` equity-ETF `Teilfreistellung` under InvStG §20):

$$w_{i,t} = \begin{cases} w^{\star}_{i,t} & |w^{\star}_{i,t} - w_{i,t-1}| \ge \delta_{\mathrm{db}} \;\lor\; \neg\mathrm{valid}_{i,t} \\ w_{i,t-1} & \text{otherwise} \end{cases}$$

$$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\tau_t\right) - s^{3/2}\sqrt{A}\cdot\mathrm{impact\_unit}_t$$

## 5. Pre-Cutoff Empirical Evidence & Honest Caveats (v2 Post-Fix)

- `[LIVE]` **Pre-cutoff (`2021-01-04 .. 2024-12-31`, `docs/evidence/overnight_strategy_research.json`, `N = 8` incl. v1+v2):** `lookback_days = 126, deadband = 0.08` delivered net Sharpe **`+1.0699`** (after-tax est. **`+0.8751`**), CAGR **`+7.51%`** (`+6.13%` after DE tax), Max DD **`-8.93%`**, Turnover **`2.48x/yr`**, Breakeven **`311.91 bps`**, DSR **`0.9400`** (`dsr_family_21 = 0.9148`), PSR **`0.9835`**, CSCV PBO **`0.0857`**, `P(OOS loss) = 0.0143`, WF mean OOS SR **`+1.1778`** (`5/8` folds), `max |corr| = 0.4055`, `perturbation_max_diff = 0.0`.
- `[LIVE]` **Marginal S4 Allocator Blend:** `ΔSR = +0.5154` (`+0.2405 -> +0.7559`, **`LW-HAC p = 0.0233`**, **`JKM p = 0.0442`**), Max DD `-18.13% -> -11.59%`.
- **Honest Caveats:** `instruments.reference` carries `hindsight_universe: true` (curated global ETF set). Standalone FF5+Mom alpha is `+2.61%/yr` (`t = +0.91`, `R² = 0.1566`, `Mkt-RF beta = 0.1461`) — strong defensive rotation and statistically significant portfolio blend benefit, though standalone alpha `t`-stat is below `1.96`.

### Post-Integration Live Pipeline Verification (`strat-macro-etf-rotator-ad0f6006`)

- `[LIVE]` **Common-window `/api/data/v1/compare/summary` (`10 bps`):** **#1 of 11 modules** — `SR = +0.922`, `CAGR = +12.09%`, `MDD = -5.38%`, `DSR = 0.777`, `N = 8` (`intact = true`, `20` ledger lines).
- `[LIVE]` **Full-window `/api/data/v1/evaluation/strat-macro-etf-rotator` (`2021-01-04..2026-12-17`, excess over US T-Bill, `n = 1,528`):** `SR = +0.354`, `CAGR = +5.94%`, `MDD = -16.12%`, `PSR = 0.806`, `DSR = 0.776`, `PBO = 0.890` (`P(OOS loss) = 0.293`), `breakeven_ratio = 20.07×`, `FF5+Mom alpha = +0.85%/yr (t = +0.31, R² = 0.144)`, `headline = yellow`, `decision = reject` (honestly reported due to full-window CSCV PBO).
- `[LIVE]` **Archetype KPIs:** `etf_count = 7`, `stressed_regime_share = 29.85%`, `vol_ratio_latest = 1.3736`, `estr_rate_latest = 2.443%`, `deadband_turnover_saved = 16.62%`.
