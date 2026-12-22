# `strat-dsp-kalman` — Causal DSP Kalman Trend, Spectral Entropy & Graph-Laplacian

## 1. Objective & Design

`strat-dsp-kalman` (Milestone `M8.6`, `Gate G14`) implements a strictly causal equity trend-following strategy built on state-space signal processing (`qsp_core.dsp`) and Random Matrix Theory (`qsp_core.portfolio.marchenko_pastur_cov`):

1. **Filtration:** Reads only `first_release` daily prices and point-in-time index membership with `event_time <= t` and `knowledge_time <= t`. Executes at `lag = 1` on `latest` adjusted returns.
2. **State-Space Trend:** 2-state local-linear-trend Kalman filter (`[level, velocity]`) in Joseph covariance form.
3. **Graph-Laplacian Smoothing:** Monthly-refreshed Mantegna Minimum Spanning Tree (`MST`) with random-walk Laplacian attenuation `s_eff = (I - gamma_L L_rw) s_kal`.
4. **Regime Gates:** Rolling Welch normalized Shannon spectral entropy (`window=64, nperseg=32`) and lagged tabular CUSUM structural-break brake (`window=60, k=0.5, h=4.0, brake_days=5`).
5. **RMT Risk Sizing:** Marchenko–Pastur eigenvalue denoising on trailing 126-day return covariance (`min_eig > 0`), inverse-volatility weighting, `max_weight=0.12`, volatility target `15%`, and `deadband=0.015`.

Zero-phase two-sided filtering (`sosfiltfilt`) is **strictly forbidden** in all production signal paths and appears solely in Stage 1 of the filter waterfall below as an ex-post look-ahead diagnostic contrast.

## 2. Formal Equations (1:1 Code Parity)

### State-Space Model

$$
x_{i,t} = \begin{bmatrix}\ell_{i,t} \\ v_{i,t}\end{bmatrix} = F x_{i,t-1} + \eta_{i,t}, \quad
F = \begin{bmatrix}1 & 1 \\ 0 & 1\end{bmatrix}, \quad
Q = q\begin{bmatrix}\tfrac{1}{3} & \tfrac{1}{2} \\ \tfrac{1}{2} & 1\end{bmatrix}, \quad
R = [r_{\mathrm{obs}}]
$$

$$
s^{\mathrm{kal}}_{i,t} = \tanh\!\left(\frac{\hat{v}_{i,t\mid t}}{2\sqrt{P^{(1,1)}_{i,t\mid t}}}\right)
$$

### Mantegna MST & Random-Walk Laplacian

$$
D_{ij} = \sqrt{2(1 - C_{ij})}, \quad A_{ij} = e^{-D_{ij}}\mathbf{1}_{(i,j)\in \mathrm{MST}}, \quad
L_{\mathrm{rw}} = I - \Delta^{-1}A, \quad \tilde{s}_t = (I - \gamma_L L_{\mathrm{rw},t})s^{\mathrm{kal}}_t
$$

### Marchenko–Pastur RMT Covariance Denoising

$$
\lambda_+ = \left(1 + \sqrt{\frac{N}{T}}\right)^2, \quad
\tilde{\lambda}_k = \begin{cases}\bar{\lambda}_{\mathcal{B}} & \lambda_k \le \lambda_+ \\ \lambda_k & \lambda_k > \lambda_+\end{cases}
$$

### Welch Spectral Entropy & Tabular CUSUM Gate

$$
H_{\mathrm{spec},t} = -\frac{1}{\ln K}\sum_{k=1}^{K} p_{k,t}\ln p_{k,t}, \quad
g^{\mathrm{ent}}_t = \mathrm{clip}\!\left(1 - 0.5\frac{\max(0, H_{\mathrm{spec},t}-0.70)}{0.30}, 0.50, 1.0\right)
$$

$$
S^+_t = \max(0, S^+_{t-1} + z_t - k), \quad S^-_t = \max(0, S^-_{t-1} - z_t - k), \quad
z_t = \mathrm{clip}\!\left(\frac{r_{m,t} - \hat{\mu}_{t-1}}{\max(\hat{\sigma}_{t-1}, 10^{-8})},\; -8,\; 8\right)\; (\mathrm{ddof}=1)
$$

Accumulators $S^+_t, S^-_t$ reset to `0` whenever $\max(S^+_t, S^-_t) > h = 4.0$.

### Elementwise Asymmetric Deadband Filter (`_apply_deadband`)

Default `laplacian_weight = 0.0` (Pre-Cutoff `M10` ablation champion; Stage 5 of the waterfall explicitly retains `use_laplacian=True`). Partial trims toward zero apply `sell_deadband_mult = 1.4` (`0.021`) to suppress premature turnover and taxable gain realization:

$$
w_{i,t} = \begin{cases}
w^{\mathrm{target}}_{i,t} & |w^{\mathrm{target}}_{i,t} - w_{i,t-1}| > \delta_{i,t} \;\lor\; (w^{\mathrm{target}}_{i,t} = 0 \land w_{i,t-1} > 0) \\
w_{i,t-1} & \text{otherwise}
\end{cases}, \quad \delta_{i,t} = \begin{cases} 1.4\,\delta_{\mathrm{db}} & |w^{\mathrm{target}}_{i,t}| < |w_{i,t-1}| \land w^{\mathrm{target}}_{i,t} w_{i,t-1} > 0 \\ \delta_{\mathrm{db}} & \text{otherwise} \end{cases}, \quad \delta_{\mathrm{db}} = 0.015
$$

## 3. 5-Stage Filter Waterfall `[SIM]`

> **Look-Ahead Warning:** Stage 1 (`sosfiltfilt`) uses future prices and is shown *exclusively* to quantify zero-phase leakage. It is never published as a strategy return series.

Measured on frozen snapshot `90d4d2662b34` (selected config: `kalman_q = 0.0003`, `laplacian_weight = 0.25`; full-sample net @ `10 bps`: **Sharpe `0.601`**, **CAGR `6.54%`**, **DSR(`N=6`) `0.970`**, committee **`fund`** — all 6 criteria green; source: [`docs/evidence/m8_6-verification.json`](../../../docs/evidence/m8_6-verification.json)):

| Stage | Gross Sharpe | Gross CAGR | Look-Ahead |
|---|---:|---:|---|
| 1. EX-POST LOOK-AHEAD: `sosfiltfilt` | `6.307` | `+228.60%` | **YES (diagnostic only)** |
| 2. Causal `EMA(40)` baseline | `1.161` | `+18.01%` | No |
| 3. Causal 1D Kalman trend | `1.082` | `+16.57%` | No |
| 4. + Welch entropy & CUSUM brake | `1.187` | `+10.61%` | No |
| 5. + MST Graph-Laplacian & RMT (hardened) | `1.144` | `+10.11%` | No |

## 4. Archetype Quality KPIs `[SIM]`

All values trace to [`docs/evidence/m8_6-verification.json`](../../../docs/evidence/m8_6-verification.json) (6-constituent `M7` `allocator`: Sharpe `0.822`, DSR `0.994`):

| KPI Key | Formula | Target Range | Measured `[SIM]` |
|---|---|---|---|
| `effective_group_delay_bars` | $\mathrm{median}_{\omega \le \omega_c}(-d\phi/d\omega)$ | `[1.0, 12.0]` bars | **`1.521`** bars |
| `ema_lag_reduction_bars` | $\tau_{g,\mathrm{EMA}(40)} - \tau_{g,\mathrm{DSP}}$ | `>= 2.0` bars | **`17.979`** bars |
| `mean_spectral_entropy` | $\overline{H}_{\mathrm{spec}}$ | `[0.55, 0.90]` | `0.9414` (near white-noise broadband) |
| `spectral_snr_db` | $10\log_{10}(P_{\mathrm{low}}/P_{\mathrm{high}})$ | `>= -6.0` dB | `-6.38` dB |
| `turnover_ratio_vs_ema` | $\bar{\tau}_{\mathrm{DSP}}/\bar{\tau}_{\mathrm{EMA}(40)}$ | `[0.20, 1.50]` | `2.430×` (faster velocity reacts sooner) |
| `delay_test_sharpe_ratio` | $\mathrm{SR}_{\mathrm{lag}=2}/\mathrm{SR}_{\mathrm{lag}=1}$ | `>= 0.65` | **`0.9634`** |
| `rmt_denoised_eig_pct` | $|\{\lambda_k \le \lambda_+\}|/N$ | `[0.40, 0.95]` | `95.83%` (23/24 eigs in MP bulk) |
| `mst_fiedler_lambda2` | $\lambda_2(L_{\mathrm{sym}})$ | `[0.02, 0.50]` | `0.9640` |
| `cusum_alarm_rate_ann` | $(252/T)\sum \mathbf{1}[a_t \ne 0]$ | `[0.5, 10.0]` /yr | **`3.65`** /yr |
