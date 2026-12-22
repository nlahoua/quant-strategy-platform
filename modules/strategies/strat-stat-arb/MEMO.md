# Market-Neutral Cointegration Stat-Arb (`strat-stat-arb`) — Strategy Memo

## 1. Hypothesis & Archetype
Equities sharing economic exposure exhibit cointegrated log-price equilibria. Estimating dynamic hedge ratios with a **causal online 2D Kalman filter**, gating entries by **Engle–Granger ADF** and **Ornstein–Uhlenbeck half-life**, and applying a **convex $\ell_1 + \sqrt{\text{Impact}}$ no-trade buffer** targets market-neutral mean reversion ($|\beta_{\text{Mkt}}| \le 0.10$).

## 2. Information Filtration ($\mathcal{F}_t$) & Causality
- Reads `equities.us.ohlcv` exclusively through `PointInTimeView` (`knowledge_time <= t`, signals on `first_release`, P&L on `latest`).
- Execution strictly at `t + lag` (`lag >= 1`).
- Every configuration in the 2×2 grid (`entry_z` ∈ `{1.5, 2.0}`, `kalman_delta` ∈ `{1e-4, 5e-4}`) passes the bit-identical future-perturbation causality test and is recorded in `TrialLedger` (`N` counted in DSR).

## 3. Core Equations
- **Online Kalman Observation:** $y_t = \alpha_t + \beta_t x_t + \nu_t$, state transition $\theta_t = \theta_{t-1} + \omega_t$, $Q = \frac{\delta}{1-\delta} I_2$.
- **Ornstein–Uhlenbeck Half-Life:** $s_t = \phi s_{t-1} + \varepsilon_t \implies \tau_{1/2} = -\frac{\ln 2}{\ln \phi}$, gated to $\tau_{1/2} \in [2, 45]$ days.
- **Beta Neutralization:** $\tilde{\mathbf{w}}_t = \mathbf{w}_t - \frac{\mathbf{w}_t^\top \boldsymbol{\beta}_{\text{Mkt},t}}{\|\boldsymbol{\beta}_{\text{Mkt},t}\|_2^2} \boldsymbol{\beta}_{\text{Mkt},t}$, gross-capped to `gross_target`.
- **Execution Band (`qsp_core.execution`):** $\min_w \frac{\gamma}{2}\sigma_i^2(w_i - w_i^\star)^2 + \lambda_{\text{lin}}|\Delta w_i| + \lambda_{\text{imp}}\sigma_i |\Delta w_i|^{3/2}/\sqrt{\text{ADV}_i}$ with $\lambda_{\text{imp}} = c_{\text{imp}}\sqrt{A}$.

## 4. Archetype Quality KPIs (`252` d/yr)
| KPI | LaTeX Formula | Healthy Range | Failure Mode / Red Flag | Measured `[LIVE]` (`76b1216f49c3`) |
|---|---|---|---|---|
| Engle-Granger ADF $t$-stat (`adf_t_stat`) | $\hat{\gamma}/\mathrm{SE}(\hat{\gamma})$ | `<= -2.2` | `> -1.5` (non-stationary) | `null` (no pair passed gate) |
| OU Half-Life (`ou_half_life_days`) | $\tau_{1/2} = -\ln(2)/\ln(\phi)$ | `[2, 45] d` | `> 60 d` (slow reversion) | `null` (no pair passed gate) |
| Kalman $\beta_t$ Drift (`kalman_beta_drift`) | $\|\beta_t - \beta_{t-L}\|$ | `< 0.25` | `> 0.60` (regime break) | `0.000` |
| Ex-Post Market $\beta$ (`ex_post_market_beta`) | $\mathrm{Cov}(r_p, r_m)/\mathrm{Var}(r_m)$ | `\|beta\| <= 0.10` | `\|beta\| > 0.25` | **`-0.0419`** (neutrality held) |
| No-Trade Turnover Saved (`no_trade_turnover_saved`) | $1 - \bar{\tau}_{\mathrm{exec}}/\bar{\tau}_{\mathrm{raw}}$ | `>= 15%` | `< 5%` (fee churning) | **`99.59%`** |
| Candidate Cointegrated Pairs (`pairs_active`) | $\|\mathcal{P}_{\mathrm{active}}\|$ | `>= 1` | `0` (no eligible pairs) | **`0`** of `15` scanned (red flag) |

## 5. Honest `[LIVE]` Evaluation & Risk Note
On the compacted `[online]` snapshot `76b1216f49c3` (`calendar_policy=union_ffill`, `n_obs = 3,009`, `n_trials = 4` hash-chained ledger `ed7f9ae4a7c0...`): net **Sharpe `-0.9514`**, **CAGR `-1.30%`**, **Max DD `-22.55%`**, `ann_turnover = 0.238`, `PSR = 0.0009`, `DSR = 3.70e-7`, `FF5+MOM alpha_ann = -2.36%` (`t_nw = -2.64`, `n = 2,975`), committee verdict **`reject`**. Strictly reporting `pairs_active = 0` out of `15` scanned mega-cap pairs surfaces genuine non-stationarity instead of masking fallback trades. Hot-pluggable opt-in module (`mem_limit: 384m`, `0 docker.sock`, `qsp_compute` only) preserving `< 5.0 GiB` default stack RAM (`4.07 GiB` `[MEAS]` in `docs/evidence/m11_9-verification.json`). Model calculation, not investment advice.
