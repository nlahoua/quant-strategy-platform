# strat-residual-momentum — Mathematical Derivation & Archetype KPIs

**Archetype:** Idiosyncratic Zero-Intercept CAPM Residual Momentum & Quality Low-Beta (`calendar = 252`)
**Data Sources:** `equities.us.ohlcv`, `equities.us.universe` (PIT S&P 500), `equities.us.factors` (`MKT_RF`, `RF`), `macro.us.rates` (`TBILL13W`)
**References:** Blitz, Huij & Martens (2011), *Residual Momentum*, J. Empirical Finance; Frazzini & Pedersen (2014), *Betting Against Beta*, JFE.
**Epistemic Origin:** First-principles quant design (`0` app-LLM calls, `0` tokens).
**Estimator Version:** `v2_zero_intercept_capm_causal_kt` (zero-intercept CAPM residual preserving idiosyncratic drift $\alpha_i$, per-bar `max(event_time, knowledge_time) <= t` publication-lag gating, fixed decimal unit contracts, zero full-sample fallbacks).

## 1. Bitemporal Filtration & PIT Membership

Signals use strictly `first_release` prices (`knowledge_time <= t`), per-bar publication-gated factors/rates (`max(event_time, knowledge_time) <= t`), and PIT S&P 500 membership (`equities.us.universe`, no full-sample coverage fallback). P&L marks against `latest` adjusted close with execution `lag = 1`. Missing or halted bars drop weight to `0` (zero `.ffill()` zombie positions):

$$\mathcal{F}_t = \left\{ X_{i,\tau} : \tau \le t \;\land\; \max\!\left(\mathrm{event\_time}(X_{i,\tau}),\;\mathrm{knowledge\_time}(X_{i,\tau})\right) \le t \right\}, \qquad i \in \mathrm{PIT\_SP500}(t)$$

## 2. Rolling Zero-Intercept CAPM Residuals (Skip-21d)

Over rolling window $[t - W - 21,\; t - 21)$ ($W \in \{189, 252\}$, skipping the most recent 21 trading days to avoid short-term 1-month reversal), estimate the slope $\hat{\beta}_{i,t}$ from centered excess returns on published `first_release` $\mathrm{MKT\_RF}_\tau$, and evaluate the **zero-intercept** CAPM residual so idiosyncratic drift $\alpha_i$ is preserved (an OLS-with-intercept residual sums identically to zero over the estimation window):

$$\hat{\beta}_{i,t} = \frac{\sum_{\tau \in \mathcal{T}_t} (X_\tau - \bar{X}_t)(Y_{i,\tau} - \bar{Y}_{i,t})}{\sum_{\tau \in \mathcal{T}_t} (X_\tau - \bar{X}_t)^2}, \qquad \tilde{r}_{i,\tau} = Y_{i,\tau} - \hat{\beta}_{i,t}\,X_\tau$$

$$s_{i,t} = \frac{\overline{\tilde{r}}_{i,t}}{\mathrm{sd}_{\mathrm{ddof}=1}(\tilde{r}_{i,t})}\sqrt{n_{i,t}} - \lambda_\beta \max\!\left(0,\;\hat{\beta}_{i,t} - 1\right), \qquad \lambda_\beta \in \{0.25, 0.50\}$$

## 3. Inverse Downside-Vol Sizing, Causal Regime Gate & Vol Target

Select the top $K = 20$ eligible names by $s_{i,t}$ and weight proportionally to inverse 63-day downside semi-volatility, capped at $0 \le w_i \le w_{\max} = 0.10 \le 0.25$, scaled to a `12%` annualized ex-ante volatility target (capped at gross `1.0`), and gated by the pre-cutoff `M28-M30` causal FRED short-rate shock and realized volatility-ratio gate $g_t \in [0.25, 1.0]$:

$$w^{\mathrm{raw}}_{i,t} = \min\!\left(\frac{1/\hat{\sigma}^{-}_{i,63,t}}{\sum_{j \in \mathcal{K}_t} 1/\hat{\sigma}^{-}_{j,63,t}},\; 0.10\right), \qquad \mathrm{scale}_t = g_t \cdot \min\!\left(1,\; \frac{0.12}{\hat{\sigma}_{p,63,t}\sqrt{252}}\right)$$

$$g_t = \mathrm{clip}\!\left(\frac{1}{1 + (\Delta^+ r_{f,63,t}/125\,\mathrm{bps})^2} \cdot \mathrm{clip}\!\left(1.15 - 0.35\max(0, \hat{\sigma}_{m,20}/\hat{\sigma}_{m,60} - 1),\,0.35,\,1.0\right),\,0.25,\,1.0\right)$$

## 4. Execution Costs & Asymmetric Tax-Aware L1 Buffer

Rebalances every `21` trading days with an asymmetric tax-aware L1 deadband ($\delta_{\mathrm{buy}} = 0.012$ for entries/adds, $\delta_{\mathrm{sell}} = 0.022$ for partial trims; full exits execute immediately):

$$w_{i,t} = \begin{cases} w^{\star}_{i,t} & |w^{\star}_{i,t} - w_{i,t-1}| \ge \delta_{i,t} \;\lor\; w^{\star}_{i,t} = 0 \;\lor\; \neg\mathrm{valid}_{i,t} \\ w_{i,t-1} & \text{otherwise} \end{cases}$$

$$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\tau_t\right) - s^{3/2}\sqrt{A}\cdot\mathrm{impact\_unit}_t$$

## 5. Pre-Cutoff Empirical Evidence & Honest Caveats (v2 Post-Fix)

Fixing Round-3 Critic Blockers `B1` (zero-intercept CAPM residual preserving $\alpha_i$), `B2` (per-bar `knowledge_time <= t` gating), and `B3` (removing global `nanmax` unit scaling & full-sample PIT fallback) substantially improved economic coherence, turnover, and live signal significance:

- `[LIVE]` **Pre-cutoff (`2015-01-02 .. 2021-12-31`, `docs/evidence/overnight_strategy_research.json`, `N = 8` incl. v1+v2):** `window_days = 252, beta_penalty = 0.50` delivered net Sharpe **`+0.8233`** (all 4/4 grid configs `+0.7776 .. +0.8233`; after-tax est. **`+0.5868`**), CAGR **`+10.19%`** (`+7.50%` after DE tax), Max DD **`-20.14%`**, Turnover **`6.97x/yr`** (down 58% from v1's `16.58x`), Breakeven **`160.92 bps`**, DSR **`0.9259`** (`dsr_family_21 = 0.8910`), PSR **`0.9830`**, `P(OOS loss) = 0.0000`, WF mean OOS SR **`+0.8341`** (`6/8` positive folds), `max |corr| = 0.5595`, `perturbation_max_diff = 0.0`.
- `[LIVE]` **Marginal S4 Allocator Blend:** `ΔSR = +0.4304` (`+0.0969 -> +0.5273`, **`LW-HAC p = 0.0160`**, **`JKM p = 0.0243`**), Max DD `-25.86% -> -18.63%`.
- **Honest Caveats:** `CSCV PBO = 0.9571` reflects the very tight Sharpe clustering across all 4 profitable configs (`+0.7776` to `+0.8233`), which causes frequent in-sample rank swaps even though **`P(OOS loss) = 0.0000`**. Standalone FF5+Mom attribution yields `R² = 0.6551`, `Mkt-RF beta = 0.5299`, `alpha_ann = +1.54%` (`t = +0.56`) — useful as a lower-beta equity momentum sleeve, not pure market-neutral alpha.

### Post-Integration Live Pipeline Verification (`strat-residual-momentum-8ed13091`)

- `[LIVE]` **Common-window `/api/data/v1/compare/summary` (`10 bps`):** **#2 of 11 modules** — `SR = +0.917`, `CAGR = +17.36%`, `MDD = -8.82%`, `DSR = 0.721`, `N = 8` (`intact = true`, `20` ledger lines).
- `[LIVE]` **Full-window `/api/data/v1/evaluation/strat-residual-momentum` (`2015-01-02..2026-12-18`, excess over US T-Bill, `n = 3,009`):** `SR = +0.650` (`sharpe_t = +2.247`, bootstrap 95% CI `[+0.173, +1.202]`), `CAGR = +10.67%`, `MDD = -26.19%`, `PSR = 0.986` (`green`), `DSR = 0.983` (`green`), `OOS/IS = 0.603` (`green`), `breakeven_ratio = 14.41×` (`green`), `PBO = 0.846` (`red`, `P(OOS loss) = 0.00047`), `FF5+Mom alpha = +1.55%/yr (t = +0.67, R² = 0.668, MKT_RF=0.589, MOM=0.281)`, `headline = green`, `decision = reject` (honestly reported due to CSCV PBO across tightly clustered configs).
- `[LIVE]` **Archetype KPIs:** `active_names_avg = 19.39`, `mean_selected_beta = 0.8163`, **`residual_t_top20 = +2.0068`** (up from `0.0003` under buggy zero-sum OLS!), `downside_vol_ann = 10.05%`, `ex_post_market_beta = 0.5646`, `no_trade_turnover_saved = 5.00%`.
