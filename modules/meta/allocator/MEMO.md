# S4: Multi-Strategy Risk-Parity & HRP Allocator (`allocator`)

Meta-portfolio module (`kind: "allocator"`, Contract `1.2`) combining all registered strategy modules into a single causally rebalanced risk-budgeted portfolio.

## 1. Epistemic Basis & Architecture
- **Network Zone:** `qsp_compute` only (no internet, no ingest listener, no Docker socket).
- **Pipeline DAG:** Stage 1 executes all `kind == "strategy"` modules; Stage 2 executes `allocator`, consuming `strategy.returns` via `GET /v1/datasets/strategy.returns?as_of=...` and `macro.us.rates`.
- **Capability Separation:** Requires `["strategy.returns", "macro.us.rates"]`, provides `["portfolio.target_weights"]` (eliminates cycles in the Logical DAG).
- **Calendar:** 365-day UTC index via `union_ffill` (non-trading equity days contribute `0.0` return/turnover/impact).

## 2. Information Filtration & Alignment
$$\mathcal{F}_t = \left\{ (r^{\mathrm{gross}}_{k,\tau}, \tau_{k,\tau}, u_{k,\tau}, r_{f,\tau}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}$$
$$r^{\mathrm{net,base}}_{k,t} = r^{\mathrm{gross}}_{k,t} - \frac{c_0}{10^4}\,\tau_{k,t} - r_{f,t}, \quad c_0 = 10\,\mathrm{bps}$$

## 3. Shrunk Covariance & Trailing Viability Gate
$$\widehat{\Sigma}_t = (1 - \delta_t)\,S_t + \delta_t\,\mu_t I_K, \quad S_t = \frac{1}{L} \tilde{X}_t^\top \tilde{X}_t, \quad \tilde{X}_t = X_t - \mathbf{1}\bar{x}_t^\top$$
$$\widehat{\mathrm{SR}}_{k,t} = \frac{\overline{r^{\mathrm{net,base}}_{k,t-L+1:t}}}{\mathrm{sd}(r^{\mathrm{net,base}}_{k,t-L+1:t},\,\mathrm{ddof}=1)}\sqrt{365}, \quad \widehat{\mathrm{TO}}_{k,t} = 365\,\overline{\tau_{k,t-L+1:t}}, \quad \mathcal{A}_t = \left\{ k : \widehat{\mathrm{SR}}_{k,t} > \theta_{\mathrm{SR}} \;\land\; \widehat{\mathrm{TO}}_{k,t} \le \tau_{\max} \right\}$$

When $|\mathcal{A}_t| < 2$ and `viability_gate=True`, the allocator stays flat in cash (`W_t = 0`). Hardened mode applies `max_constituent_turnover_ann = 120.0x/yr` causally to prevent pathological high-churn sleeves from eroding net allocator returns (`mode == "tutorial"` remains un-gated).

## 4. Risk-Budgeting Formulations
- **Inverse-Volatility (`inv_vol`):** $w_k \propto 1/\hat{\sigma}_k$ projected onto $\{w \ge 0, \sum w = 1, w_k \le w_{\max}\}$ via water-filling `clip_simplex`.
- **Equal Risk Contribution (`erc`, Spinu 2013):**
  $$\min_{x > 0}\;\frac{1}{2} x^\top \widehat{\Sigma}_t x - \sum_{k \in \mathcal{A}_t} \frac{1}{|\mathcal{A}_t|} \ln x_k, \quad w = \frac{x}{\mathbf{1}^\top x}$$
  If the upper cap binds ($w_{\max} = 0.65$), bounded SLSQP minimizes $\sum_k (\mathrm{RC}_k - b_k)^2$.
- **Hierarchical Risk Parity (`hrp`, López de Prado 2016):**
  $$d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}, \quad \alpha = 1 - \frac{v_L}{v_L + v_R}$$
  Single-linkage clustering, quasi-diagonalization, and recursive inverse-variance bisection.

## 5. Look-Through Execution & Cost Accounting
$$W^{\mathrm{held}}_{k,t} = W_{k,t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1, \qquad r^{\mathrm{gross}}_t = \sum_k W^{\mathrm{held}}_{k,t}\,r^{\mathrm{gross}}_{k,t}$$
$$\tau_t = \sum_k W^{\mathrm{held}}_{k,t}\,\tau_{k,t} + \sum_k \left|W^{\mathrm{held}}_{k,t} - W^{\mathrm{held}}_{k,t-1}\right|, \qquad \mathrm{impact\_unit}_t = \sum_k \left|W^{\mathrm{held}}_{k,t}\right|^{3/2} u_{k,t}$$

## 6. Empirical Evidence (`docs/evidence/m7-verification.json`, **31/31 PASS**)

### Parity, Conformance & Performance `[CALC]` / `[MEAS]`
- **Analytical Parity:** ERC vs. Inv-Vol on diagonal cov `max |dw| = 0.0`; correlated-cluster ERC `RC dispersion = 1.42e-10`; Ledoit-Wolf vs. `scikit-learn` `cov_err = 0.0, shrink_err = 0.0` `[CALC]`.
- **Conformance & Isolation:** Registered on `qsp_compute` only, probes `green`, acyclic split `strategy.returns -> portfolio.target_weights`, tearsheet `CSP: default-src 'none'` & zero `<script>`.
- **Bundle Budgets:** `main` gzip `213,063 B < 266,240 B`, `layout.worker` gzip `450,160 B < 614,400 B` `[MEAS]`.
- **Latency:** `/v1/compare/summary` (6 modules incl. `allocator`) **`p50 = 81.3 ms / p95 = 132.0 ms`** (`< 200 ms`) `[MEAS]`.
- **Hot-Plug Adaptation:** Stopping `strat-garch-intraday` (`1.3 s`) adapted `n_constituents: 5 -> 4`; re-adding (`3.8 s`) adapted `4 -> 5` `[MEAS]`.
- **Platform Reliability Fix:** Hardened `control-plane/scheduler.py:_job()` with transient `httpx.HTTPError` retry (up to 6 consecutive poll errors) after catching `RemoteProtocolError` during concurrent 5-strategy Stage 1 runs.

### `[SIM]` vs. `[LIVE/hybrid]` Scorecard & Archetype KPIs
*Both runs report `verdict: reject` honestly (committee criteria outside DSR, e.g. PBO/capacity/drawdown). All metrics trace 1:1 to `docs/evidence/m7-verification.json`.*

| Metric | `[SIM]` (5 synth. strats, `n=3,938`) | `[LIVE/hybrid]` (real Binance + synth. eq., `n=3,949`) |
|---|---|---|
| Full-Sample Eval Sharpe / CAGR / MDD | `1.168` / `8.14%` / `-11.88%` | `0.756` / `5.63%` / `-16.73%` |
| PSR / DSR (`N = 6` intact ledger) | `1.0000` / `0.9999` (`reject`) | `0.9987` / `0.9792` (`reject`) |
| Post-Pub (`2023-11+`) Sharpe / CAGR / MDD | `1.753` / `16.94%` / `-7.34%` (`n=996`) | `0.458` / `6.40%` / `-16.73%` (`n=1,007`) |
| Effective $N$ / Avg. Pairwise Corr | `2.133` / `-0.0223` | `2.058` / `-0.0008` |
| Diversification Ratio / RC Dispersion | `1.518` / `0.0260` | `1.468` / `0.0237` |
| Allocator Turnover (Ann.) / Active Share | `12.47x / yr` / `56.5%` | `15.58x / yr` / `54.0%` |
| Optimizer Fallback Rate | `0.49%` | `0.56%` |
| ΔSharpe vs. `1/N` (post-warmup net base) | **`-0.380`** (`1.490` vs `1.871`) | **`-0.096`** (`0.994` vs `1.091`) |
| ΔSharpe vs. Best Constituent | **`-0.068`** (best: `sentiment` `1.558`) | **`-0.560`** (best: `sentiment` `1.555`) |

*Honest note on negative ΔSharpe vs. `1/N` and `union_ffill`:* Under `union_ffill`, equity weekend/holiday bars contribute `0.0 - 0.0 - rf`, mildly attenuating daily cross-asset correlation. Un-gated `inv_vol` tilts heavily into low-vol `strat-garch-intraday` (`SR -1.644 [SIM]`), collapsing Sharpe to `-0.498`; the Ledoit-Wolf + viability gate lifts it sharply to `+1.490 [SIM]` (`+0.994 [LIVE]`), but active rebalancing turnover (`12.47–15.58x / yr`) still trails low-churn static `1/N`.

### 5-Step Tutorial → Hardened Waterfall (Common Window `n_obs = 3,938 [SIM]` / `3,949 [LIVE]`)

| Step | `[SIM]` Sharpe / CAGR / MDD | `[LIVE/hybrid]` Sharpe / CAGR / MDD |
|---|---|---|
| 1. Static `1/N` Equal Weight | `1.871` / `11.12%` / `-3.93%` | `1.091` / `7.31%` / `-9.08%` |
| 2. Causal Inv-Vol (Unshrunk) | `-0.498` / `1.11%` / `-2.49%` | `-0.603` / `0.74%` / `-3.62%` |
| 3. Causal Inv-Vol + Ledoit-Wolf | `0.649` / `3.07%` / `-2.41%` | `0.141` / `2.18%` / `-3.79%` |
| 4. Causal ERC + LW + Cap 65% | `0.606` / `2.98%` / `-2.74%` | `0.135` / `2.17%` / `-4.11%` |
| 5. Hardened ERC + LW + Cap + Gate | `1.490` / `12.20%` / `-11.88%` | `0.994` / `8.38%` / `-16.73%` |

### Final Allocation Weights (`last_weights`)
- **`[SIM]`:** `strat-sentiment` `0.381`, `strat-trend-carry` `0.271`, `strat-cluster-momentum` `0.247`, `strat-garch-breakout` `0.101`, `strat-garch-intraday` `0.000` (gated out).
- **`[LIVE/hybrid]`:** `strat-garch-intraday` `0.344`, `strat-sentiment` `0.288`, `strat-cluster-momentum` `0.198`, `strat-trend-carry` `0.171`, `strat-garch-breakout` `0.000` (gated out).
- **`diagnostics.last_risk_contributions` (M8.5):** fractional Euler risk contributions $RC_k = w_k (\Sigma w)_k / (w^\top \Sigma w)$ at the last rebalance, summing to `1.0` over the active set (`0.0` for inactive/gated constituents).
