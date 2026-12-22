# `strat-garch-intraday` (S3) — Research & Engineering Memo

**Status:** M6 Candidate · **Archetype:** Volatility Regime & Intraday Mean-Reversion · **Calendar:** 24/7 Spot Crypto (`365` days/year, `288` 5-min bars/day)  
**Source:** [`logic.py`](src/garch_intraday/logic.py) · **Capabilities:** `crypto.spot.ohlcv`, `macro.us.rates` · **Modes:** `simulated`, `online`, `hybrid`, `replay` · **Trial Grid:** `9` configs (`prem_z ∈ {0.75, 1.0, 1.5} × rsi_band ∈ {25, 30, 35}`)

---

## 1. Economic Hypothesis

When the one-day-ahead conditional variance forecast $\hat{h}_{i,d+1\mid d}$ from a Student-$t$ GARCH(1,1) model deviates materially from trailing rolling sample variance $s^2_{i,d}$, the market is likely entering or exiting a volatility regime. Conditioning 5-minute intraday oversold/overbought mean-reversion entries (**Wilder RSI** + **Bollinger Bands**) on that daily **prediction premium** avoids fighting expanding-volatility breakouts while flattening every position before the UTC midnight boundary (`zero overnight inventory`).

## 2. Tutorial vs. Hardened Design

| Dimension | Course / Tutorial Mode (`mode="tutorial"`) | Hardened Mode (`mode="hardened"`) |
|---|---|---|
| GARCH Refits | Single full-sample fit (look-ahead) | Weekly point-in-time refits (`panel_as_of("close", t_fit)`, `window_days=180`), recursion burned causally through `win[:-1]` |
| Convergence Guard | Ignored | Explicit `convergence_flag == 0` + $\alpha+\beta < 1$ stationarity check; fallback recorded |
| Prediction-Premium Z-Score | Full-sample mean & std (look-ahead) | Strictly causal rolling window (`prem_window_days=90`, `ddof=1`) |
| Overnight Risk | Held across day boundary | Flattened at `23:55` & `00:00` UTC via `qsp_core.engine.flatten_at` |
| Position Sizing | Unscaled `1 / N_sym` | GARCH volatility targeting (`target_vol=0.25`, `max_leverage=1.0`) |
| Execution & Costs | Frictionless | `lag = 1` (5-min bar; delay test `lag = 2`), linear bps + `SquareRootImpact` (`bars_per_day=288`) |
| Multiple Testing | Single run | Full 9-config grid logged in hash-chained `TrialLedger` for DSR & CSCV/PBO |

## 3. Estimator Validation (`garch-regimes`)

Before evaluating real Binance market data, `logic.validate_estimator(seed=2026, n_days=1200)` validates Student-$t$ GARCH(1,1) parameter recovery on the independent synthetic generator `sim.generate_garch_regimes` (`SeedSequence([seed, 6060])`, keeping `generate_market` / `de12ee77d169` bit-identical):

- **Stationary asset (`REGIME_STAT`):** True $\alpha = 0.10$, $\beta = 0.85$, $\nu = 6.0$, $\sigma_{\text{daily}} = 0.025$. Finite-sample single-seed bands (`n_days=1200`, Student-$t$ $\sim 2.5\sigma$): $|\hat{\alpha} - \alpha| \le 0.055$, $|\hat{\beta} - \beta| \le 0.075$, $|\hat{\alpha}+\hat{\beta} - (\alpha+\beta)| \le 0.030$, `converged_ok = True` (plus 3-seed mean unbiasedness: $|\bar{\alpha}-0.10| \le 0.020$, $|\bar{\beta}-0.85| \le 0.030$).
- **Markov-switching asset (`REGIME_MARKOV`):** Calm $\sigma_0 = 0.018$, stress $\sigma_1 = 0.045$, $p_{\text{stay}} = (0.985, 0.960)$, $\alpha = 0.08$, $\beta = 0.88$, $\nu = 5.0$. Acceptance bands: causal rolling forecast vs. true $h_d$ correlation $\ge 0.65$ and Mincer–Zarnowitz $R^2 > 0.25$.

## 4. Formal Mathematical Derivation (1:1 Code Parity)

### 4.1 Information Filtration & Causal State Space

$$\mathcal{F}_t = \left\{ P^{\mathrm{first}}_{i,\tau} : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}, \qquad d(t) = \lfloor t - 1\,\mu\mathrm{s}\rfloor_{\mathrm{1D}}$$

$$r^{\mathrm{daily}}_{i,d} = \ln\frac{C^{\mathrm{first}}_{i,d}}{C^{\mathrm{first}}_{i,d-1}}, \qquad RV_{i,d} = \sum_{t \in \mathcal{B}_d} r_{i,t}^2, \qquad |\mathcal{B}_d| = 288$$

### 4.2 Estimators & Signal Generation

$$\mathrm{arch\_model}(100\,r^{\mathrm{daily}}, \text{mean}=\text{zero}, \text{vol}=\text{garch}, p=1, q=1, \text{dist}=t, \text{rescale}=\text{False})$$

$$\hat{\omega} = \frac{\hat{\omega}_\%}{10^4}, \qquad \hat{h}_{i,d+1\mid d} = \hat{\omega} + \hat{\alpha}(r^{\mathrm{daily}}_{i,d})^2 + \hat{\beta}\hat{h}_{i,d\mid d-1}$$

$$\pi_{i,d} = \frac{\hat{h}_{i,d+1\mid d} - s^2_{i,d}}{s^2_{i,d}}, \qquad z^{\mathrm{prem}}_{i,d} = \frac{\pi_{i,d} - \bar{\pi}_{i,d}}{\mathrm{sd}_{W_\pi}(\pi_{i,d})} \quad (\mathrm{ddof}=1, W_\pi=90)$$

$$S^{\mathrm{day}}_{i,d+1} = \begin{cases} -1 & z^{\mathrm{prem}}_{i,d} > \theta_{\mathrm{prem}} \\ +1 & z^{\mathrm{prem}}_{i,d} < -\theta_{\mathrm{prem}} \\ 0 & \text{otherwise} \end{cases}, \qquad \mathrm{BB}_{i,t} = \mu_{20} \pm 2.0\,\sigma_{20}\; (\mathrm{ddof}=0)$$

### 4.3 Intraday State Machine, Vol-Targeting & Flattening

$$w^{\mathrm{raw}}_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}\min\!\left(\frac{\sigma_{\mathrm{target}}}{\hat{\sigma}_{i,d(t)}\sqrt{365}}, L_{\max}\right), \qquad \hat{\sigma}_{i,d(t)} = \sqrt{\hat{h}_{i,d(t)\mid d(t)-1}}, \qquad w_{i,t} = \mathrm{flatten\_at}\!\left(w^{\mathrm{raw}}_{i,t}, \text{end}_{23{:}55} \lor \text{end}_{00{:}00}\right)$$

### 4.4 Execution, Carry & Market Impact

$$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\frac{|\Delta w_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}, \qquad \mathrm{lag} \ge 1, \quad \mathrm{bars/day} = 288$$

### 4.5 Forecast Evaluation vs. 5-Minute Realized Variance

$$\mathrm{QLIKE}_{i,d} = \ln\hat{h}_{i,d} + \frac{RV_{i,d}}{\hat{h}_{i,d}}, \qquad \mathrm{DM}_b = \frac{\bar{d}_b}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d}_b)}, \qquad b \in \{\mathrm{EWMA}(0.94), \mathrm{Rolling}\}$$

## 5. Archetype-Specific Quality KPIs & Measured Evidence

*All figures trace directly to [`docs/evidence/m6-verification.json`](../../../docs/evidence/m6-verification.json) (`22/22` checks PASS, `/v1/compare/summary` p95 `68.6 ms`, full 5-strategy slider round-trip p95 `146.5 ms` in `m0-verification.json` `[MEAS]`).*

### 5.1 Estimator Validation (`garch-regimes`, `n_days=1200`, default `refit_days=7`)

| Metric | Ground Truth | Estimated (`seed=2026`) | 3-Seed Mean (`2026, 7, 42`) | Tolerance | Status |
|---|---|---|---|---|---|
| $\alpha$ (`REGIME_STAT`) | `0.1000` | `0.0513` (`err 0.0487`) | `0.0846` | `<= 0.055` / mean `<= 0.020` | PASS `[SIM]` |
| $\beta$ (`REGIME_STAT`) | `0.8500` | `0.9177` (`err 0.0677`) | `0.8764` | `<= 0.075` / mean `<= 0.030` | PASS `[SIM]` |
| $\alpha + \beta$ (`REGIME_STAT`) | `0.9500` | `0.9690` (`err 0.0190`) | `0.9610` | `<= 0.030` / mean `<= 0.015` | PASS `[SIM]` |
| $\nu$ (`REGIME_STAT`) | `6.0000` | `5.6850` | – | Converged | PASS `[SIM]` |
| Markov Variance Corr (`REGIME_MARKOV`, `146` refits) | – | `0.8523` | – | `>= 0.65` | PASS `[SIM]` |
| Markov MZ-$R^2$ (`REGIME_MARKOV`) | – | `0.7263` | – | `> 0.25` | PASS `[SIM]` |
| Markov Convergence Rate | – | `69.2%` | – | Stationarity fallback active | Reported honestly `[SIM]` |

### 5.2 Scorecard & Archetype KPIs (`10 bps` linear cost + `SquareRootImpact`)

| KPI | Target | Red Flag | Measured `[SIM]` (`de12ee77d169`) | Measured `[LIVE]` (`hybrid` / Binance) |
|---|---|---|---|---|
| Net Sharpe / CAGR / MDD | – | Reject if red | `-2.71` / `-11.0%` / `-16.2%` | `-0.88` / `-1.8%` / `-7.2%` |
| PSR / DSR (`N=9`) / Verdict | `DSR >= 0.95` | `DSR < 0.50` | `0.0005` / `3.17e-6` / **`reject`** | `0.1518` / `0.0340` / **`reject`** |
| Delay-Test Gross Sharpe (`lag=2`) | Retain edge | Collapse | `-1.175` | `+0.859` |
| `qlike` (vs 5-min RV) | Lower is better | Worse than EWMA/Rolling | `-5.5554` | `-6.1340` |
| `mse` (vs 5-min RV) | Lower is better | Spike / divergence | `3.260e-6` | `1.362e-6` |
| `mz_r2` (vs 5-min RV) | `>= 0.10` | `< 0.02` | `0.1050` (green) | **`0.1484`** (green) |
| `dm_t_vs_ewma` (NW HAC) | `<= -1.96` | `> 1.96` | `+2.29` (EWMA wins) | `+2.21` (EWMA wins) |
| `dm_t_vs_rolling` (NW HAC) | `<= -1.96` | `> 1.96` | **`-5.42`** (GARCH wins) | `-1.25` (GARCH better) |
| `convergence_rate` | `>= 95%` | `< 85%` | `93.2%` (yellow) | `92.9%` (yellow) |
| `trades_per_day` | `[0.1, 4.0] / d` | `> 10 / d` | `1.06 / d` (`583` trades) | `0.64 / d` (`346` trades) |
| `mean_trade_gross_bps` (per round-trip) | `>= 20 bps` | `< 10 bps` | `-26.98 bps` (red) | **`+15.45 bps`** (yellow) |
| `breakeven_cost_bps` (per turnover) | `>= 20 bps` | `< 10 bps` | `-13.49 bps` (red) | `+7.73 bps` (red `< 10 bps`) |
| `long_pnl_share` / `short_pnl_share` | `[0.20, 0.80]` | Single-sided | `-4.6%` / `-95.4%` | `-26.9%` / `+73.1%` |
| `post_publication_sharpe` (`2023-11+`, net excess) | `>= 0.30` | `< 0.0` | `-2.71` (`n=550`) | `-0.88` (`n=539`) |

### 5.3 Tutorial → Hardened Waterfall (Daily Compounded Gross Returns)

| Step | `[SIM]` Gross Sharpe | `[SIM]` Gross CAGR | `[LIVE]` Binance Gross Sharpe | `[LIVE]` Binance Gross CAGR |
|---|---|---|---|---|
| 1. Tutorial: full-sample GARCH & z-score, no flatten, no vol-target | `-0.680` | `-36.4%` | `+0.564` | `+17.3%` |
| 2. `+ causal rolling GARCH(1,1) refits (panel_as_of)` | `-0.602` | `-32.9%` | `-1.103` | `-19.1%` |
| 3. `+ causal prediction-premium z-score (ddof=1)` | `+2.572` | `+178.6%` | `-0.367` | `-6.9%` |
| 4. `+ UTC session-end flattening (zero overnight)` | `-1.353` | `-22.9%` | `+0.560` | `+6.3%` |
| 5. `+ GARCH volatility targeting (hardened)` | `-1.180` | `-6.5%` | **`+0.880`** | `+5.3%` |

### 5.4 Honest Real-Market Assessment & Negative Results

1. **Positive gross edge erased by fees:** On real Binance 5-minute `BTCUSDT`/`ETHUSDT` data (`539` days), the hardened strategy earns **gross Sharpe `+0.880`** (`+0.859` at `lag=2` delay!) and **`+15.45 bps` per round-trip** (`+7.73 bps` break-even per unit turnover). Under the platform's `10 bps` taker-fee assumption, net Sharpe turns negative (**`-0.878`**, verdict **`reject`**), demonstrating honest cost-aware alpha screening.
2. **GARCH vs. RiskMetrics EWMA(0.94):** Daily Student-$t$ GARCH(1,1) strongly beats trailing rolling sample variance on simulated data (`DM = -5.42`) and achieves solid Mincer–Zarnowitz explanatory power on real noisy 5-minute crypto RV (**`MZ-R² = 0.148`** `[LIVE]`). However, causal EWMA(0.94) still achieves slightly lower QLIKE loss (`DM = +2.21` `[LIVE]`, `+2.29` `[SIM]`), confirming that complex MLE refits do not automatically beat parsimonious RiskMetrics filtering.
3. **Non-stationarity fallback in regime-switching windows:** On `REGIME_MARKOV` (`seed=2026`, `refit_days=7`), `30.8%` of 180-day windows hit $\hat{\alpha}+\hat{\beta} \ge 1.0$, triggering the stationarity fallback cleanly (`converged_ok=False`) while keeping variance-tracking correlation at **`0.8523`**. On live Binance data, `92.9%` of weekly fits converged cleanly.
4. **Epistemic caveat on `hybrid` mode:** The `[LIVE]` Binance evaluation ran in `hybrid` mode where `crypto.spot.ohlcv` is live Binance 5-min data while `macro.us.rates` (`DTB3`) comes from the simulator snapshot (used only for the risk-free excess-return subtraction).
