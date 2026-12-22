# strat-dsp-supersmoother — Causal Ehlers 2-Pole SuperSmoother + Funding Carry (M09 Offspring)

**Lineage:** Promoted from parent `strat-trend-carry` via deterministic operator `OP_DSP_FILTER_SWAP` (`M09-TC-SUPERSMOOTHER`, `0` app-LLM calls).  
**Asset Class / Calendar:** Perpetual crypto futures (`crypto.spot.ohlcv` + `crypto.perp.funding`), `365` days/year UTC (`24h` right-closed bins).  
**Container Zone:** `qsp_compute` only (`512 MiB` limit, `0.50` CPU, read-only rootfs, non-root `10001:10001`).

## 1. Information Filtration & Causality

$$\mathcal{F}_t = \left\{ (C^{\mathrm{first}}_{i,\tau}, V^{\mathrm{first}}_{i,\tau}, f^{\mathrm{first}}_{i,\tau}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}$$

- Signals read strictly `first_release` daily prices and summed 8-hour funding settlements.
- P&L reads `latest` revised prices plus funding cash flow $\mathrm{carry}_{i,t} = -f_{i,t}$ (longs pay funding, shorts receive).
- Execution strictly enforces $\mathrm{lag} = 1$. Zero-phase filtering (`filtfilt` / `sosfiltfilt`) is forbidden.

## 2. Causal 2-Pole Ehlers SuperSmoother Estimator

Using `scipy.signal.sosfilt` initialized strictly at $x_{t_0}$ (`qsp_core.dsp.causal_iir_lowpass(..., kind="supersmoother")`):

$$a_1(P) = \exp\!\left(-\frac{\sqrt{2}\,\pi}{P}\right), \quad c_2 = 2a_1\cos\!\left(\frac{\sqrt{2}\,\pi}{P}\right), \quad c_3 = -a_1^2, \quad c_1 = 1 - c_2 - c_3$$

$$y_t = \frac{c_1}{2}(x_t + x_{t-1}) + c_2 y_{t-1} + c_3 y_{t-2}, \qquad x_{i,t} = \ln C^{\mathrm{first}}_{i,t}$$

With `fast_period = 16`, `slow_period = 64`:

$$s^{\mathrm{SS}}_{i,t} = \tanh\!\left(\frac{\mathrm{SS}_{\mathrm{fast}}(x_{i,t}) - \mathrm{SS}_{\mathrm{slow}}(x_{i,t})}{\hat{\sigma}^{\mathrm{daily}}_{i,t}\sqrt{L_{\mathrm{slow}}}}\right)$$

## 3. Carry Tilt, Volatility Targeting & Guardrails

$$\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{SS}}_{i,t} - \lambda_c\,z^{\mathrm{carry}}_{i,t}, \quad \lambda_c = 0.25, \quad z^{\mathrm{carry}}_{i,t} = \frac{1}{2}\mathrm{clip}\!\left(\frac{f_{i,t} - \bar{f}_{i,90}}{\mathrm{sd}_{90}(f_i)\;(\mathrm{ddof}=1)},\,-2,\,2\right)$$

$$\tilde{w}_{i,t} = \mathrm{clip}\!\left(\frac{\mathrm{raw}_{i,t}}{N_{\mathrm{sym}}}\cdot\frac{\sigma^*}{\hat{\sigma}^{\mathrm{ann}}_{i,t}},\,-0.25,\,0.25\right), \qquad \sigma^* = 0.25$$

Per-asset L1 no-trade deadband (`band = 0.04`):

$$w_{i,t} = \begin{cases} \tilde{w}_{i,t} & |\tilde{w}_{i,t} - w_{i,t-1}| > b \;\lor\; |\tilde{w}_{i,t}| \le 10^{-12} \\ w_{i,t-1} & \text{otherwise} \end{cases}, \qquad b = 0.04$$

## 4. Mutation Provenance (`M09-TC-SUPERSMOOTHER`)

- `[LIVE]` Pre-cutoff crypto (`<= 2026-03-31`) benchmark vs parent `strat-trend-carry` (see `docs/evidence/mutation_campaign.json`):
  - Parent `strat-trend-carry`: Net Sharpe `-1.3071`, After-DE-Tax Sharpe `-1.2893`, Ann. Turnover `27.71`
  - Mutant `M09` (`OP_DSP_FILTER_SWAP`): Net Sharpe **`+0.6297`**, After-DE-Tax Sharpe **`+0.3988`**, Ann. Turnover **`14.80`** (`-46.6%`)
  - Orthogonality: `corr_parent = 0.1953`, `max_corr_others = 0.2088`
  - Plateau Check (`±15–20%`): **`0.8745`** (`stable_plateau`), `perturbation_max_diff = 0.0`
  - Trial Ledger: 4-config grid (`fast_period in {12, 16}`, `slow_period in {48, 64}`)

## 5. Honest Failure Modes

- Short crypto sample (`2025-03` onward in active online snapshot); incubate in Forward Paper Shadow Journal alongside `strat-macro-etf-rotator` and `strat-residual-momentum` before allocating real capital.
- Positive directional skew in strong BTC/ETH bull markets; can experience extended drawdowns (`~18.7%` pre-cutoff) during abrupt V-shaped reversals.
