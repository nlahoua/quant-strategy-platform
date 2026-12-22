# QSP Strategy Mathematics & Archetype Quality KPIs

Formal Dual-Layer mathematical specification and archetype-specific quality KPI catalog for the five quantitative strategies, the S4 meta-allocator, and the M8 portfolio optimizer currently implemented in **quant-strategy-platform (QSP)**:

1. [`strat-cluster-momentum` (S1)](#2-strat-cluster-momentum-s1--clustering--factor-equity) — Clustering / Factor Equity
2. [`strat-sentiment` (S2)](#3-strat-sentiment-s2--cross-sectional-alt-data--attention) — Cross-Sectional Alt-Data / Attention
3. [`strat-garch-breakout` (S3)](#4-strat-garch-breakout-s3--volatility--garch-breakout) — Volatility / GARCH Breakout
4. [`strat-trend-carry`](#5-strat-trend-carry--vol-targeted-trend--funding-carry) — Vol-Targeted Trend & Funding Carry
5. [`strat-garch-intraday` (S3)](#6-strat-garch-intraday-s3--volatility-regime--intraday-mean-reversion) — Volatility Regime & Intraday Mean-Reversion
6. [`allocator` (S4)](#7-allocator-s4--multi-strategy-risk-parity--hrp-meta-module) — Multi-Strategy Risk-Parity & HRP Meta-Module
7. [`portfolio-optimizer` (M8)](#8-portfolio-optimizer-m8--security-level-5-method-portfolio-optimization) — Security-Level 5-Method Portfolio Optimization

Every equation mirrors the Python reference implementations (`libs/qsp_core/` and `modules/strategies/*/src/*/logic.py`) **and** the structured KaTeX metadata emitted by [`libs/qsp_core/src/qsp_core/math_spec.py`](../libs/qsp_core/src/qsp_core/math_spec.py) for the Workbench Strategy Deep-Dive Drawer.

> **Epistemic Tags (`nlahoua` Audit Discipline):**
> - `[SIM]` — deterministic synthetic market snapshot run
> - `[LIVE]` — real market data run (`online` or `hybrid` snapshot)
> - `[MEAS]` — measured runtime / latency / verification output
> - `[CALC]` — analytical derivation, algebraic identity, or structural bound
>
> All reported figures trace directly to committed evidence JSON in `docs/evidence/` (`m2-verification.json`, `m3-verification.json`, `m4-verification.json`, `m5-verification.json`) or the corresponding verified strategy `MEMO.md`. Archetype KPIs newly introduced in M5.5 that are not yet present in the committed M3 evidence JSON are explicitly marked as *pending M5.5 runtime evaluation*.

---

## 1. Platform Common Mathematical Framework

### 1.1 Bitemporal Information Filtration ($\mathcal{F}_t$)

Every data capability carries two UTC timestamps: `event_time` ($\tau$) and `knowledge_time` ($\kappa$). At decision bar $t$, the platform enforces the bitemporal filtration:

$$\mathcal{F}_t = \left\{ X_{i,\tau} \;:\; \tau \le t \;\land\; \kappa(X_{i,\tau}) \le t \right\}$$

- The data-hub rejects read requests without an explicit `as_of` parameter (`HTTP 400`).
- Strategies consume observations exclusively through `PointInTimeView` (`libs/qsp_core/src/qsp_core/bitemporal.py`), which forbids access to rows with $\kappa > t$.
- Signals read the **first-release** vintage (`vintage="first_release"`); realized P&L is marked on the **latest** vintage known at the evaluation `as_of` (`vintage="latest"`), isolating restatement/revision leakage from live decision-making.
- Every parameter configuration of every strategy's grid must pass the empirical future-perturbation causality test bit-identically for all bars strictly before a cut-off date.

### 1.2 Execution Semantics & Turnover (`qsp_core.engine`)

Target weights $w_t \in \mathbb{R}^{N_{\mathrm{sym}}}$ decided at the close of bar $t$ using $\mathcal{F}_t$ are executed at $t + \mathrm{lag}$ with hard engine invariant $\mathrm{lag} \ge 1$ (default $\mathrm{lag} = 1$; $\mathrm{lag} = 2$ serves as the execution-delay stress test):

$$w^{\mathrm{held}}_t = w_{t - \mathrm{lag}}, \qquad \mathrm{lag} \ge 1$$

Two-way turnover is charged in the bar where the trade executes, with initial entry counted from zero ($w^{\mathrm{held}}_{-1} = \mathbf{0}$):

$$\tau_t = \sum_{i} \left|\Delta w^{\mathrm{held}}_{i,t}\right|, \qquad \Delta w^{\mathrm{held}}_{i,t} = w^{\mathrm{held}}_{i,t} - w^{\mathrm{held}}_{i,t-1}$$

Gross exposure, net exposure, and average holding period (in bars) are:

$$\mathrm{GE}_t = \sum_i \left|w^{\mathrm{held}}_{i,t}\right|, \qquad \mathrm{NE}_t = \sum_i w^{\mathrm{held}}_{i,t}, \qquad H = \frac{\overline{\mathrm{GE}}}{\overline{\tau}/2} = \frac{2\,\overline{\mathrm{GE}}}{\overline{\tau}}$$

### 1.3 Linear Costs, Square-Root Market Impact & Perpetual Funding Carry (`qsp_core.costs`)

The backtest engine decomposes net portfolio return so cost bps $c$, risk scale (leverage multiplier) $s$, and capital (AUM) $A$ remain query-time parameters without re-running strategies:

$$r^{\mathrm{gross}}_t = \sum_{i} w^{\mathrm{held}}_{i,t}\left(r_{i,t} + \mathrm{carry}_{i,t}\right)$$

$$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\cdot\mathrm{impact\_unit}_t$$

- **Perpetual funding carry (`funding_carry`):** $\mathrm{carry}_{i,t} = -f_{i,t}$ per unit of long position, where $f_{i,t}$ is the funding rate settled during bar $t$. Longs pay positive funding; shorts receive it. Spot equities carry $\mathrm{carry}_{i,t} = 0$.
- **Almgren–Thum–Hauptmann–Li (2005) / Tóth et al. (2011) square-root impact (`SquareRootImpact`):** Trading dollar notional $Q_{i,t} = s\,|\Delta w^{\mathrm{held}}_{i,t}|\,A$ of asset $i$ with daily volatility $\hat{\sigma}_{i,t-1}$ and average daily dollar volume $\mathrm{ADV}_{i,t-1}$ costs $Y\,\hat{\sigma}_{i,t-1}\sqrt{Q_{i,t}/\mathrm{ADV}_{i,t-1}}$ as a fraction of $Q_{i,t}$ ($Y = 1.0$ default). Dividing by $A$ yields the capital-free unit impact:

$$\mathrm{impact\_unit}_t = \sum_{i} Y\,\hat{\sigma}_{i,t-1}\,\frac{\left|\Delta w^{\mathrm{held}}_{i,t}\right|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$

- **Causal cost inputs:** Both `trailing_daily_vol` and `trailing_adv` shift their rolling windows by 1 bar (`.shift(1)`). Missing $\hat{\sigma}$ or $\mathrm{ADV} \le 0$ for any traded asset raises a `ValueError` rather than silently pricing impact at zero.

### 1.4 Overview Regime Pulse (`qsp_core.regime`, M8.5)

The Executive Bento Overview cockpit displays a causal macro and realized-volatility regime pulse computed strictly from records with $\tau \le t \land \kappa \le t$ via `GET /v1/overview/regime?as_of=...`:

- **Realized Volatility Regime (not GARCH):** Using daily UTC close log returns $r_d = \ln(C_d / C_{d-1})$ of `BTCUSDT` (falling back to the symbol with the most rows, e.g., `SIMBTC` in `simulated` mode; requiring at least 60 daily returns, calendar $P = 365$):

$$\sigma^{\mathrm{ann}}_n = \sqrt{365}\,\mathrm{sd}_{\mathrm{ddof}=1}\!\left(r_{T-n+1..T}\right), \qquad \rho_{\sigma} = \frac{\sigma^{\mathrm{ann}}_{20}}{\sigma^{\mathrm{ann}}_{\min(252, N)}}$$

  Regime thresholds: `calm` ($\rho_{\sigma} < 0.80$), `normal` ($0.80 \le \rho_{\sigma} \le 1.25$), `stressed` ($\rho_{\sigma} > 1.25$).
- **Annualized Perpetual Funding Crowding (8-hour settlements, 21-day window):**

$$f^{\mathrm{ann}} = 3 \cdot 365 \cdot \bar{f}_{21\mathrm{d}}$$

  Crowding labels: `crowded_long` ($f^{\mathrm{ann}} > +10\%$), `crowded_short` ($f^{\mathrm{ann}} < -10\%$), `neutral` otherwise.
- **Risk-Free Rates:** Latest causal observation of `DTB3` (fallback `TBILL13W`) for US and `ESTR` for EUR.
- **Break-even linear cost (bps per unit turnover):**

$$c_{\mathrm{BE}} = \frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t} \times 10^4$$

- **Abdi & Ranaldo (2017) bid-ask spread sanity check (`rolling_spread`):**

$$\hat{S}^2_{t} = 4\left(c_t - \eta_t\right)\left(c_t - \eta_{t+1}\right), \quad \eta_t = \frac{\ln H_t + \ln L_t}{2}, \quad c_t = \ln C_t$$

averaged over a rolling window after shifting by 2 bars (`.shift(2)`) so $\eta_{t+1}$ is strictly known, then clipped at zero before taking the square root.

### 1.4 Mixed-Calendar Compounding & Annualisation (`ADR 0025`)

Crypto markets trade 365 days/year; US equities trade ~252 exchange sessions/year. When comparing strategies across mixed calendars, QSP aligns to the common intersection dates $\{t_k\}_{k=0}^{K}$ **by compounding intervening bars into the later common date** rather than dropping crypto weekends:

- Simple returns: $1 + R_k = \prod_{t \in (t_{k-1}, t_k]} \max\left(1 + r_t,\; 10^{-9}\right)$
- Flows (`gross_return`, `turnover`, `impact_unit`): summed over $(t_{k-1}, t_k]$
- Levels (`gross_exposure`, `net_exposure`): averaged over $(t_{k-1}, t_k]$
- Risk-free rate per row: each calendar day earns $r_{f,\mathrm{ann}} / 365$; a Monday row accumulates Saturday, Sunday, and Monday.
- Annualisation factor $P$: inferred from observed row density per year, snapping to `252` (exchange sessions) or `365` (crypto daily); weekly and monthly buckets use $365/7$ and $12$.
- Single-calendar selections are only reindexed and match native values bit-for-bit ($\le 10^{-12}$ `[MEAS]`, `m4-verification.json`).
- Weekend compounding preservation verified to relative deviation $8.88 \times 10^{-16}$ `[MEAS]` (`m4-verification.json`).

### 1.5 Excess Returns, PSR, DSR & Trial Ledger (`qsp_core.stats`, `qsp_core.trials`)

Let $e_t = r^{\mathrm{net}}_t - r_{f,t}$ denote per-period excess return over the snapshot's 3-month US Treasury bill rate (`DTB3` when `FRED_API_KEY` is configured, else `TBILL13W`). Sample per-period Sharpe, skewness, and **non-excess** kurtosis (`bias=False, fisher=False`, so Gaussian $\hat{\gamma}_4 = 3$) are:

$$\widehat{\mathrm{SR}} = \frac{\bar{e}}{s_e}, \qquad s_e = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T}(e_t - \bar{e})^2}, \qquad \widehat{\mathrm{SR}}_{\mathrm{ann}} = \widehat{\mathrm{SR}}\sqrt{P}$$

**Probabilistic Sharpe Ratio (PSR, Bailey & López de Prado 2012):**

$$\mathrm{PSR}(\mathrm{SR}^*) = \Phi\!\left(\frac{\left(\widehat{\mathrm{SR}} - \mathrm{SR}^*\right)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3\,\widehat{\mathrm{SR}} + \frac{\hat{\gamma}_4 - 1}{4}\,\widehat{\mathrm{SR}}^2}}\right)$$

**Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014):** sets $\mathrm{SR}^* = \mathbb{E}[\max_{n \le N} \widehat{\mathrm{SR}}_n]$ via the False Strategy Theorem with Euler–Mascheroni constant $\gamma \approx 0.5772156649$:

$$\mathrm{SR}^* = \sqrt{\operatorname{Var}(\widehat{\mathrm{SR}})}\left[(1 - \gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right]$$

- **$N$** is read from the append-only, SHA-256 hash-chained trial ledger (`/data/ledger/<module>.jsonl`), equal to $\max(\text{declared}, \text{distinct configs})$. Re-running identical parameter hashes adds evaluation entries but does **not** inflate $N$; adding any new configuration permanently increases $N$.
- **$\operatorname{Var}(\widehat{\mathrm{SR}})$** is the cross-sectional sample variance (`ddof=1`) of per-period Sharpe ratios across the module's evaluated grid on the exact scorecard calendar, cost level, and excess-return basis (falling back to the null variance $1/(T-1)$ only when fewer than 2 trials exist).

### 1.6 Validation: Walk-Forward & CSCV / PBO (`qsp_core.validation`)

- **Rolling Walk-Forward (`default_windows`):** $1\text{-year}$ in-sample (`int(P)`), $1\text{-quarter}$ out-of-sample (`max(int(P/4), 1)`), step $= \text{OOS length}$, `purge = 1` bar dropped between IS and OOS. (Shorter histories scale down proportionally with $\mathrm{IS} = 4 \times \mathrm{OOS}$, floor $20/5$ bars.) In each step, select the grid configuration maximizing IS Sharpe and record its OOS returns. The ratio $\mathrm{SR}_{\mathrm{OOS}} / \overline{\mathrm{SR}}_{\mathrm{IS}}$ is reported only when $\overline{\mathrm{SR}}_{\mathrm{IS}} > 0$.
- **Combinatorially Symmetric Cross-Validation / PBO (Bailey et al. 2017):** Partition the $T \times N_{\mathrm{cfg}}$ aligned net-excess trials matrix into $S = 16$ equal contiguous blocks (dropping leading remainder; fewer even blocks if $T < 8 \cdot 16$). Across all $\binom{16}{8} = 12{,}870$ IS/OOS half-splits `[CALC]`:
  - Find $n^* = \arg\max_n \widehat{\mathrm{SR}}^{\mathrm{IS}}_n$.
  - Locate its relative rank $\omega = \mathrm{rank}(\widehat{\mathrm{SR}}^{\mathrm{OOS}}_{n^*}) / (N_{\mathrm{cfg}} + 1) \in (0, 1)$ (ties averaged via `scipy.stats.rankdata`).
  - Compute the logit $\lambda = \ln\!\left(\frac{\omega}{1 - \omega}\right)$.
  - $\mathrm{PBO} = \frac{1}{|\mathcal{C}|}\sum_{c \in \mathcal{C}} \mathbf{1}\{\lambda_c \le 0\}$ is the probability that the IS winner ranks at or below the OOS median.

### 1.7 Multi-Factor Attribution & Newey–West HAC (`qsp_core.metrics`)

Daily excess returns are regressed on Fama–French 5 factors + Momentum (`MKT_RF`, `SMB`, `HML`, `RMW`, `CMA`, `MOM`) using OLS with Bartlett-kernel Newey–West HAC covariance:

$$e_t = \alpha + \sum_{k=1}^{6} \beta_k f_{k,t} + \varepsilon_t, \qquad L = \left\lfloor 4\left(\frac{T}{100}\right)^{2/9} \right\rfloor, \qquad \alpha_{\mathrm{ann}} = P\,\hat{\alpha}$$

Committee traffic lights (`qsp_core.metrics.THRESHOLDS`):

| Criterion | Green | Yellow | Red |
|---|---|---|---|
| PSR ($\mathrm{SR} > 0$) | $\ge 0.95$ | $[0.80, 0.95)$ | $< 0.80$ |
| DSR | $\ge 0.95$ | $[0.50, 0.95)$ | $< 0.50$ |
| OOS / IS Sharpe | $\ge 0.50$ | $[0.20, 0.50)$ | $< 0.20$ |
| Break-even / assumed cost | $\ge 3.0\times$ | $[1.5\times, 3.0\times)$ | $< 1.5\times$ |
| PBO (CSCV) | $\le 0.20$ | $(0.20, 0.50]$ | $> 0.50$ |
| Max DD / benchmark Max DD | $\le 1.0\times$ | $(1.0\times, 1.5\times]$ | $> 1.5\times$ |

Decision rule: `fund` iff all available criteria are green; `reject` if any criterion is red; otherwise `watch`.

---

## 2. `strat-cluster-momentum` (S1) — Clustering / Factor Equity

- **Source reference:** `modules/strategies/strat-cluster-momentum/src/cluster_momentum/logic.py`
- **Core helpers:** `libs/qsp_core/src/qsp_core/{features,cluster,portfolio}.py`
- **Calendar:** US equity sessions, $P = 252$/year.
- **Trial grid:** $k \in \{3, 4, 5\} \times \text{weighting} \in \{\text{max\_sharpe}, \text{equal}\}$ ($N = 6$ declared and verified `[MEAS]`, `m4-verification.json`).
- **Research / Hold-Out / Post-Pub splits:** Research $\le$ `2021-12-31 23:59 UTC`; Hold-out from `2022-01-03`; Post-publication from `2023-11-01`.

### 2.1 Information Filtration & Causal State Space ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ X_{i,\tau} \;:\; \tau \le t \;\land\; \kappa(X_{i,\tau}) \le t \right\}$$

$$M_t = \left\{ i \;:\; \mathrm{member}_{i,\tau^*} = 1,\;\; \tau^* = \max\{\tau \le t : \kappa(\tau) \le t \land \tau \le t\} \right\}$$

$$\mathrm{FF}_m \text{ enters iff } \max_{d \in m} \kappa(d) \le t \quad (\approx 60\text{-day publication lag})$$

- **OHLCV:** `first_release` for features/signals and impact estimators; `latest` `adj_close` for P&L (`pct_change(fill_method=None)`).
- **Universe:** resolved via `resolve_index_id(uni, requested)` (supports `SIM200` in simulated mode and `SP500` in live Wikipedia mode). Membership changes have $\kappa - \tau \in [0, 3]$ days in simulation (`m4-verification.json`).
- **Risk-free rate:** causal `DTB3` / `TBILL13W` where `event_time <= t` and `knowledge_time <= t` (fallback `0.0` if missing).
- **Decision times:** last trading session of each calendar month (`month_end`). Execution occurs at $t + 1$.

### 2.2 Signal & Estimator Equations

First, filter $M_t$ to the top `top_n = 150` members by trailing 60-month average dollar volume (`min_periods = 12`), where daily dollar volume is `adj_close * volume / 1e6`.

All technical features (`qsp_core.features`) are evaluated on `first_release` panels at month-end close $t$:

1. **Garman–Klass (1980) volatility** (note: `logic.py:146` passes `adj_close` as the close argument):
   $$\mathrm{GK}_{i,t} = \frac{1}{2}\left(\ln\frac{H_{i,t}}{L_{i,t}}\right)^2 - (2\ln 2 - 1)\left(\ln\frac{C^{\mathrm{adj}}_{i,t}}{O_{i,t}}\right)^2$$

2. **Wilder RSI(20)** with RMA smoothing $\alpha = 1/20$, `min_periods = 20`:
   $$\mathrm{RSI}_{i,t}(20) = 100 - \frac{100}{1 + \mathrm{RMA}_{20}(\Delta C^{\mathrm{adj},+}_{i,t}) / \mathrm{RMA}_{20}(\Delta C^{\mathrm{adj},-}_{i,t})}$$

3. **Scale-free ATR(14) & MACD(12, 26)** (hardened vs. tutorial full-sample z-score):
   $$\mathrm{TR}_{i,t} = \max\!\left(H_{i,t}-L_{i,t},\; |H_{i,t}-C_{i,t-1}|,\; |L_{i,t}-C_{i,t-1}|\right), \qquad \widetilde{\mathrm{ATR}}_{i,t} = \frac{\mathrm{RMA}_{14}(\mathrm{TR}_{i,t})}{C_{i,t}}$$
   $$\widetilde{\mathrm{MACD}}_{i,t} = \frac{\mathrm{EMA}_{12}(C^{\mathrm{adj}}_{i,t}) - \mathrm{EMA}_{26}(C^{\mathrm{adj}}_{i,t})}{C_{i,t}} \quad (\text{`min\_periods=26`})$$

4. **Bollinger Bands on $\ln(1 + C^{\mathrm{adj}}_{i,t})$** (`n = 20, k = 2.0`, population std **`ddof = 0`**):
   $$\mathrm{lp}_{i,t} = \ln\!\left(1 + C^{\mathrm{adj}}_{i,t}\right), \quad \mathrm{bb\_width}_{i,t} = 4\sigma_{20}(\mathrm{lp}_{i,t}), \quad \mathrm{bb\_pos}_{i,t} = \frac{\mathrm{lp}_{i,t} - (\mu_{20} - 2\sigma_{20})}{4\sigma_{20}}$$

5. **Multi-horizon geometric monthly returns** for $h \in \{1, 2, 3, 6, 9, 12\}$ with cross-sectional quantile clipping at $[q_{0.005}, q_{0.995}]$ each month (hardened; tutorial clips per stock across its full history):
   $$r^{(h)}_{i,m} = \left(1 + \mathrm{clip}_{[q_{0.005,m},\, q_{0.995,m}]}\!\left(\frac{C^{\mathrm{adj}}_{i,m}}{C^{\mathrm{adj}}_{i,m-h}} - 1\right)\right)^{1/h} - 1$$

6. **Rolling FF5 betas (`MKT_RF, SMB, HML, RMW, CMA`):** Daily factor returns are compounded within each month. Hardened mode uses only published months ($\max_{d \in m}\kappa(d) \le t$ and $m \le m(t)$), trailing `beta_months = 24`, requiring all 24 observations (`min_obs = 24`; tutorial uses `min_obs = 6`, ignores publication lag, and imputes gaps with full-sample mean beta). OLS is solved via `np.linalg.lstsq`.

7. **Cross-sectional standardization (`_zscore`, `ddof = 0`) & deterministic Lloyd K-Means (`qsp_core.cluster.kmeans`):** Rows with any non-finite feature are dropped; if fewer than 15 stocks remain (or $< 3k$ for K-Means), the month is skipped.
   $$z_{i,j} = \mathrm{clip}\!\left(\frac{x_{i,j} - \mu_j}{\sigma_j},\, -3,\, 3\right) \quad (\text{NaN} \to 0,\;\sigma_j\text{ with }\mathrm{ddof}=0)$$
   Initial centroids are zero on all features except the RSI column, seeded at:
   $$\mathrm{TARGET\_RSI}_k = \begin{cases} [35, 50, 65] & k = 3 \\ [30, 45, 55, 70] & k = 4 \\ [30, 40, 50, 60, 70] & k = 5 \end{cases}$$
   standardized by $(\mathrm{TARGET\_RSI}_k - \mu_{\mathrm{RSI}}) / \sigma_{\mathrm{RSI}}$ in hardened mode (`max_iter = 300`, `tol = 1e-4 * mean(var(X))`). The selected cluster is permutation-invariant:
   $$c^* = \arg\max_{c \in \{0,\dots,k-1\}} \bar{z}_{c,\mathrm{RSI}} \qquad (\text{tutorial picks fixed index } k - 1)$$

### 2.3 Portfolio Construction / Optimization Problem

For stocks $i \in c^*$ with at least $90\%$ finite daily returns over the trailing `cov_months = 12` window (remaining NaNs filled with `0.0`):

- **Geometric annualised mean return** (matching PyPortfolioOpt default):
  $$\hat{\mu}_i = \left(\prod_{d=1}^{T}(1 + r_{i,d})\right)^{252/T} - 1$$
- **Ledoit–Wolf (2004) shrinkage covariance** (`qsp_core.portfolio.ledoit_wolf`, parity vs. `scikit-learn` $\le 10^{-10}$ `[MEAS]`):
  $$\hat{S} = \frac{1}{T} X_c^\top X_c, \quad \bar{v} = \frac{\mathrm{tr}(\hat{S})}{N}, \quad \delta = \frac{\min(\hat{\beta}, \hat{d})}{\hat{d}}, \quad \hat{\Sigma} = 252 \cdot \left[(1 - \delta)\hat{S} + \delta\,\bar{v}\,I\right]$$
  where $X_c = X - \bar{X}$, $\hat{\beta} = \frac{1}{NT}\!\left(\frac{\sum(X_c^2)^\top(X_c^2)}{T} - \frac{\|X_c^\top X_c\|_F^2}{T^2}\right)$, and $\hat{d} = \frac{1}{N}\!\left(\frac{\|X_c^\top X_c\|_F^2}{T^2} - 2\bar{v}\,\mathrm{tr}(\hat{S}) + N\bar{v}^2\right)$.
- **Bounded max-Sharpe SLSQP (`max_sharpe`, analytic gradient, `maxiter=500, ftol=1e-10`):**
  $$\max_{w} \;\frac{w^\top \hat{\mu} - r_f}{\sqrt{w^\top \hat{\Sigma} w}} \quad \text{s.t.} \quad \mathbf{1}^\top w = 1, \quad \ell \le w_i \le 0.10, \quad \ell = \mathrm{round}\!\left(\frac{1}{2N},\,3\right)$$
- **Equal-weight variant:** $w_i = 1 / |c^*|$.
- **Fallback rule:** If bounds are infeasible ($\ell N > 1$ or $0.10 N < 1$), inputs are non-finite, $\max_i \hat{\mu}_i \le r_f$, or SLSQP fails to converge ($|\sum w_i - 1| > 10^{-6}$), allocate $w_i = 1/N$ and increment `optimizer_fallback_rate`.
- **Research selection:** Pick $(k, \text{weighting})$ maximizing gross Sharpe on $\le \text{2021-12-31}$. Selected on `[SIM]` snapshot `b77965917bd0`: **`k = 3, weighting = equal`** (research Sharpe `1.373` `[SIM]`).

### 2.4 Execution, Carry & Market Impact Model

- Monthly target weights are forward-filled onto daily exchange sessions (`252`/year) and executed at $t + 1$ (`lag = 1`).
- Spot equities carry zero funding ($\mathrm{carry}_{i,t} = 0$):
  $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
- $\hat{\sigma}_{i,t-1}$ and $\mathrm{ADV}_{i,t-1}$ use `trailing_daily_vol(close, bars_per_day=1, window_days=20)` and `trailing_adv(close, volume, bars_per_day=1, window_days=20)` shifted by 1 session.
- Benchmark: equal-weight point-in-time index members from the prior close (`membership.shift(1)`).

### 2.5 Tutorial → Hardened Bias Decomposition

Course window `2017-10-01` → `2023-08-31` (gross, $k = 4$, `max_sharpe`), snapshot `b77965917bd0` `[SIM]` (`m4-verification.json`):

| Step | Flags (`pit, causal, robust, shrink`) | Sharpe `[SIM]` | $\Delta\mathrm{SR}$ `[SIM]` | CAGR `[SIM]` | Shortcut Isolated |
|---|---|---:|---:|---:|---|
| 1. Course setup (tutorial baseline) | `(F, F, F, F)` | 1.112 | — | 19.3% | Survivorship, full-sample stats, cluster `k-1`, sample cov |
| 2. + point-in-time index membership | `(T, F, F, F)` | 1.018 | **−0.094** | 17.2% | Removes survivorship bias (33 delisted names) |
| 3. + causal features & factor publication lag | `(T, T, F, F)` | 1.074 | +0.056 | 18.2% | Scale-free ATR/MACD, XS clip, 60 d factor lag, `DTB3` |
| 4. + standardised features, max-RSI centroid | `(T, T, T, F)` | 1.111 | +0.037 | 19.9% | Removes unscaled RSI dominance & label permutation |
| 5. + Ledoit–Wolf covariance (hardened) | `(T, T, T, T)` | 1.126 | +0.015 | 20.2% | Shrinkage reduces estimation noise in tangency step |

### 2.6 Archetype-Specific Quality KPIs (`strat-cluster-momentum`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Mean Silhouette Score | $\bar{s} = \frac{1}{N}\sum_{i=1}^{N}\frac{b(i) - a(i)}{\max\{a(i), b(i)\}}$ | `[0.10, 0.50]` | `< 0.05` (weak separation) | `0.143` `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| Month-to-Month ARI | $\mathrm{ARI} = \frac{\sum_{ij}\binom{n_{ij}}{2} - \mathbb{E}[\mathrm{RI}]}{\frac{1}{2}(\sum_i\binom{a_i}{2}+\sum_j\binom{b_j}{2}) - \mathbb{E}[\mathrm{RI}]}$ | `[0.30, 0.90]` | `< 0.20` (unstable regime) | `0.087` `[SIM]` (`m4`, red) / Pending M5.5 `[LIVE]` |
| Optimizer Fallback Rate | $\mathrm{fallback} = \frac{\#\{\mathrm{SLSQP\ failed\ or\ infeasible}\}}{M}$ | `<= 10%` | `> 30%` (frequent `1/N` fallback) | `0.0%` eq / `0, 8.5, 20%` mS `[SIM]` (`m4`, MEMO) / Pending `[LIVE]` |
| Effective $N$ ($1/\mathrm{HHI}$) | $N_{\mathrm{eff}} = \frac{(\sum_i |w_i|)^2}{\sum_i w_i^2}$ | `>= 10` | `< 5` (concentrated) | `40.68` eq / `18.6` mS ($k=3$) `[SIM]` (`m4`, MEMO) / Pending `[LIVE]` |
| FF5+MOM Factor $R^2$ | $R^2 = 1 - \frac{\sum_t \hat{\varepsilon}_t^2}{\sum_t (r_t - \bar{r})^2}$ | `[0.50, 0.90]` | `> 0.95` (pure factor beta) | `0.853` `[SIM]` (`m4`, $n=3{,}764$) / Pending M5.5 `[LIVE]` |
| FF5+MOM Alpha $t$ (NW) | $t_{\mathrm{NW}}(\hat{\alpha}) = \frac{\hat{\alpha}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\hat{\alpha})}$ | `>= 2.0` | `< 0.0` (negative alpha) | `5.60` (`8.52%` p.a.) `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| FF5+MOM `MOM` Loading | $\hat{\beta}_{\mathrm{MOM}}$ ($t_{\mathrm{NW}}$) | Monitored | Disguised momentum | `0.220` (`t=13.91`) `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| Hold-Out Sharpe (`2022+`) | $\mathrm{SR}_{\mathrm{HO}} = \frac{\bar{r}_{\mathrm{HO}}}{s_{\mathrm{HO}}}\sqrt{252}$ | `>= 0.50` | `< 0.0` | `1.357` (gross) `[SIM]` (`m4`) / Pending M5.5 `[LIVE]` |
| Post-Pub Sharpe (`2023-11+`) | $\mathrm{SR}_{\mathrm{PP}} = \frac{\overline{r^{\mathrm{net}}_{\mathrm{PP}} - r_f}}{s(r^{\mathrm{net}}_{\mathrm{PP}} - r_f)}\sqrt{252}$ | `>= 0.30` | `< 0.0` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| PBO (CSCV, 12,870 splits) | $\frac{1}{|\mathcal{C}|}\sum_c \mathbf{1}\{\lambda_c \le 0\}$ | `<= 0.20` | `> 0.50` (overfit selection) | `0.76` `[SIM]` (MEMO, red → reject) / Pending `[LIVE]` |
| Hybrid Sharpe (common cal.) | $\mathrm{SR}_{\mathrm{hyb}}$ (`252`/yr) | `>= 0.50` | `< 0.0` | `1.256` (DSR `0.910`, yellow) `[SIM]` (`m2`; simulated equity inputs aligned on the m2 hybrid calendar with live Binance crypto) |

---

## 3. `strat-sentiment` (S2) — Cross-Sectional Alt-Data / Attention

- **Source reference:** `modules/strategies/strat-sentiment/src/sentiment/logic.py`
- **Calendar:** US equity sessions, $P = 252$/year.
- **Trial grid:** `variant` $\in \{\text{top5}, \text{top10}, \text{long\_short}\} \times$ `window_days` $\in \{14, 28\}$ ($N = 6$ declared and verified `[MEAS]`, `m5-verification.json`).
- **Research / Hold-Out / Post-Pub splits:** Research `2016-01-01` → `2021-12-31 23:59 UTC` (66 decision months from `2016-07-29`); Hold-out from `2022-01-03`; Post-publication from `2023-11-01`; Course comparison window `2022-03-01` → `2023-01-31` (11 months).

### 3.1 Information Filtration & Causal State Space ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ (C_{i,\tau}, V_{i,\tau}, M_{i,\tau}) \;:\; \tau \le t \;\land\; \kappa \le t \right\}$$

$$\kappa(V_{i,d}) = d + 36\mathrm{h} \qquad (\text{decision-day pageviews strictly excluded})$$

- `known_ns <= t.value` enforces nanosecond-exact masking of Wikipedia pageviews (`alt.attention.pageviews`, `first_release` vintage). Missing pageviews carry sentinel `9e18` (never known).
- Universe membership is strictly point-in-time (`resolve_index_id`: `SIM200` or `SP500`).
- Eligibility prices use `first_release` `close`; forward returns and P&L use `latest` `adj_close`. Execution lag is `lag = 1`.

### 3.2 Signal & Estimator Equations

1. **Log-transformed daily views & current window mean** ($w \in \{14, 28\}$ days):
   $$v_{i,d} = \ln\!\left(1 + \mathrm{views}_{i,d}\right), \qquad L_{i,t} = \frac{1}{|W_t^{\mathrm{fin}}|} \sum_{d \in W_t^{\mathrm{fin}}} v_{i,d}, \qquad |W_t^{\mathrm{fin}}| \ge \left\lfloor \frac{w}{2} \right\rfloor$$

2. **Non-overlapping trailing baseline blocks** (`baseline_days = 364`, so $n_b = \lfloor 364 / w \rfloor = 13$ blocks for $w=28$, or $26$ blocks for $w=14$):
   $$\bar{v}_{i,b} = \frac{1}{|B_{b}^{\mathrm{fin}}|}\sum_{d \in B_b^{\mathrm{fin}}} v_{i,d}, \quad b = 1, \dots, n_b, \quad \text{block valid iff } |B_b^{\mathrm{fin}}| \ge \left\lfloor \frac{w}{2} \right\rfloor$$

3. **Abnormal attention z-score** (**`ddof = 1`** across valid historical blocks):
   $$\mu_{i,t} = \frac{1}{|\mathcal{B}_i|}\sum_{b \in \mathcal{B}_i} \bar{v}_{i,b}, \qquad \sigma_{i,t} = \sqrt{\frac{1}{|\mathcal{B}_i| - 1}\sum_{b \in \mathcal{B}_i}(\bar{v}_{i,b} - \mu_{i,t})^2}, \qquad z_{i,t} = \frac{L_{i,t} - \mu_{i,t}}{\sigma_{i,t}}$$

4. **Eligibility filter** (skip month if fewer than 10 eligible names):
   $$\mathrm{eligible}_{i,t} \iff M_{i,t} = 1 \;\land\; C_{i,t} \text{ finite} \;\land\; \exp(L_{i,t}) - 1 \ge 50 \;\land\; |\mathcal{B}_i| \ge \lfloor 0.7\,n_b \rfloor \;\land\; \sigma_{i,t} > 0$$

5. **Marginal forward returns for IC decay** ($h \in \{1, 2, 3\}$ months; note: marginal single-month return in month $t+h$, **not** cumulative):
   $$r^{\mathrm{fwd}(h)}_{i,m} = \frac{C^{\mathrm{adj}}_{i,m+h}}{C^{\mathrm{adj}}_{i,m+h-1}} - 1$$

### 3.3 Portfolio Construction & Variants

Ordering ranks eligible names by descending signal with stable tie-breaking (`np.argsort(-signal, kind="stable")`):

- **`top5` / `top10` ($N \in \{5, 10\}$):**
  $$w^{\mathrm{top}N}_{i,t} = \begin{cases} 1/N & i \in \mathrm{top}_N(z_{\cdot,t}) \\ 0 & \text{otherwise} \end{cases}$$
- **`long_short` (market-neutral quintile spread, gross exposure $= 2$):**
  $$w^{\mathrm{LS}}_{i,t} = \begin{cases} +1/q & i \in Q_5 \\ -1/q & i \in Q_1 \\ 0 & \text{otherwise} \end{cases}, \qquad q = \max\!\left(1,\, \left\lfloor \frac{M_t^{\mathrm{elig}}}{5} \right\rfloor\right)$$

**Fallback / Research selection:** Months with fewer than 10 eligible names are skipped. All 6 grid configurations run over the full history and enter the trial ledger; the published configuration maximizes gross Sharpe strictly on `2016-01-01` → `2021-12-31`. Selected on `[SIM]` snapshot `de12ee77d169`: **`long_short`, `window_days = 14`** (research gross Sharpe `1.608` `[SIM]`).

### 3.4 Execution, Carry & Market Impact Model

- Monthly target weights are forward-filled onto daily US equity sessions (`252`/year) and executed at $t + 1$ (`lag = 1`).
- No perpetual funding carry ($\mathrm{carry}_{i,t} = 0$); short borrow fees are **not** modeled (flagged as a risk in `MEMO.md`).
- Square-root impact uses `trailing_daily_vol(close, bars_per_day=1, window_days=20)` and `trailing_adv(close, volume, bars_per_day=1, window_days=20)` (shifted by 1 bar):
  $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$

### 3.5 Tutorial → Hardened Bias Decomposition

Top-5, `window_days = 28`, gross (`m5-verification.json`, snapshot `de12ee77d169` `[SIM]`):

| Step | Flags (`pit, lag, abnormal`) | Sharpe Course (11 mo) `[SIM]` | Sharpe Research (66 mo) `[SIM]` | $\overline{\mathrm{IC}}$ Research `[SIM]` | $\Delta\overline{\mathrm{IC}}$ |
|---|---|---:|---:|---:|---:|
| 1. Course setup (level, today's list, final file) | `(F, F, F)` | 1.387 | 1.137 | 0.0163 | — |
| 2. + point-in-time index membership | `(T, F, F)` | 1.260 | 0.990 | 0.0121 | −0.0042 |
| 3. + abnormal attention z-score | `(T, F, T)` | 0.248 | 0.947 | 0.0380 | **+0.0259** |
| 4. + 36 h publication lag (hardened) | `(T, T, T)` | 0.248 | 0.970 | 0.0374 | −0.0006 |

**Honest finding on the 11-month course window (`2022-03` → `2023-01`):** Using Lo's (2002) non-normal standard error on monthly returns ($n = 11$):

$$\mathrm{SE}_{\mathrm{Lo}}(\widehat{\mathrm{SR}}_m) = \sqrt{\frac{1 - \hat{\gamma}_3\,\widehat{\mathrm{SR}}_m + \frac{\hat{\gamma}_4 - 1}{4}\,\widehat{\mathrm{SR}}_m^2}{n - 1}}, \qquad n_{\mathrm{req}} = \left\lceil \left(\frac{1.96}{\widehat{\mathrm{SR}}_m}\right)^2\left(1 + \frac{\widehat{\mathrm{SR}}_m^2}{2}\right) \right\rceil$$

| Setup (`n = 11` mo) | Ann. Sharpe `[SIM]` | 95% Lo CI `[SIM]` | PSR vs. 0 `[SIM]` | Months for CI $> 0$ `[CALC]` |
|---|---:|---|---:|---:|
| Course (top 5, level) | 2.13 | `[0.06, 4.21]` | 0.978 | 13 |
| Benchmark (EQW index) | 0.85 | `[−1.30, 3.00]` | 0.780 | 66 |
| Hardened (`long_short`, 14 d, gross) | 2.87 | `[0.73, 5.00]` | 0.996 | 8 |

### 3.6 Archetype-Specific Quality KPIs (`strat-sentiment`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Spearman Rank IC (1m) | $\overline{\mathrm{IC}} = \frac{1}{M}\sum_{m=1}^{M}\rho_s(z_m, r_{m+1})$ | `>= 0.02` | `<= 0.00` (no predictive power) | `0.0357` (res.) / `0.0619` (HO) `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC $t$-statistic | $t_{\mathrm{IC}} = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}}\sqrt{M},\;\mathrm{ddof}=1$ | `>= 2.0` | `< 1.0` (noise) | `4.30` (res., 66 mo) / `5.66` (HO) `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC Information Ratio | $\mathrm{IC\text{-}IR} = \frac{\overline{\mathrm{IC}}}{s_{\mathrm{IC}}}$ | `>= 0.25` | `<= 0.0` | `0.529` monthly (`~1.83` ann.) `[SIM]` (`m5`) / Pending `[LIVE]` |
| IC Decay (1 / 2 / 3 mo) | $\overline{\mathrm{IC}}_h = \frac{1}{M}\sum_m \rho_s(z_m, r_{m+h})$ | Monotonic decay | Erratic / flat noise | `0.0357 / 0.0146 / -0.0084` `[SIM]` (`m5`) / Pending `[LIVE]` |
| Q5−Q1 Spread (Annual) | $S_{Q5-Q1} = 12 \cdot \overline{(r_{Q5,m} - r_{Q1,m})}$ | `>= 5%` | `<= 0%` | `12.34%` p.a. `[SIM]` (`m5`) / Pending `[LIVE]` |
| Q5−Q1 Spread $t$-stat | $t_{Q5-Q1} = \frac{\bar{d}}{s_d}\sqrt{M},\;\mathrm{ddof}=1$ | `>= 2.0` | `< 1.0` | `3.72` `[SIM]` (`m5`) / Pending `[LIVE]` |
| Universe Coverage Ratio | $\mathrm{cov} = \frac{1}{M}\sum_m \frac{|\mathrm{eligible}_m|}{|\mathrm{members}_m|}$ | `>= 70%` | `< 50%` (missing alt-data) | `90.5%` `[SIM]` (`m5`) / Pending M5.5 `[LIVE]` |
| Max Sector Share (long) | $\max_s \frac{|\{i \in \mathrm{held}^+ : \mathrm{sec}(i)=s\}|}{|\mathrm{held}^+|}$ | `<= 40%` | `> 70%` (sector bet) | `16.9%` LS (`33.6%` top5) `[SIM]` (`m5`) / Pending `[LIVE]` |
| Top-5 Stock-Months PnL | $\frac{\sum_{j=1}^{5} \mathrm{PnL}_{(j)}^+}{\sum \mathrm{PnL}}$ | `<= 50%` | `> 80%` (lottery driven) | `5.5%` LS (`22.3%` top5) `[SIM]` (`m5`) / Pending `[LIVE]` |
| Effective $N$ ($1/\mathrm{HHI}$) | $N_{\mathrm{eff}} = \frac{(\sum_i |w_i|)^2}{\sum_i w_i^2}$ | `>= 20` (LS) | `< 10` (concentrated) | `72.66` LS `[SIM]` (`m5`) / Pending `[LIVE]` |
| Post-Pub IC Mean (`2023-11+`) | $\overline{\mathrm{IC}}_{\mathrm{PP}} = \mathrm{mean}_{m \ge \text{2023-11}}(\rho_s)$ | `>= 0.01` | `< 0.0` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| FF5+MOM Alpha $t$ / $R^2$ | $e_t = \alpha + \beta^\top f_t + \varepsilon_t$ (NW) | `t >= 2.0`, low $R^2$ | High factor $R^2$ | `12.29%` (`t=4.89`), $R^2=0.003$ `[SIM]` (`m5`) / Pending `[LIVE]` |
| Hybrid Sharpe (common cal.) | $\mathrm{SR}_{\mathrm{hyb}}$ (`252`/yr) | `>= 0.50` | `< 0.0` | `1.935` (DSR `0.965`, green) `[SIM]` (`m2`; simulated equity/attention inputs aligned on the m2 hybrid calendar with live Binance crypto) |

---

## 4. `strat-garch-breakout` (S3) — Volatility / GARCH Breakout

- **Source reference:** `modules/strategies/strat-garch-breakout/src/garch_breakout/logic.py`
- **Calendar:** 24/7 spot crypto, hourly decision bars ($P = 365 \times 24 = 8{,}760$ bars/year; scorecard daily buckets $P = 365$).
- **Trial grid:** $\theta \in \{1.5, 2.0, 2.5, 3.0\} \times H \in \{3, 6, 12\}\text{ h}$ ($N = 12$ declared and verified `[MEAS]`, `m3-verification.json`).

### 4.1 Information Filtration & Causal State Space ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ P^{\mathrm{first}}_{i,\tau} \;:\; \tau \le t \;\land\; \kappa(P^{\mathrm{first}}_{i,\tau}) \le t \right\}$$

$$r_{i,t} = \ln\!\frac{C^{\mathrm{first}}_{i,t}}{C^{\mathrm{first}}_{i,t-1}}, \qquad h_{i,t} = \mathbb{E}\!\left[r_{i,t}^2 \mid \mathcal{F}_{t-1}\right]$$

- 5-minute spot OHLCV bars (`crypto.spot.ohlcv`) are resampled to **closed** hourly bars (`resample("1h", label="right", closed="right")`, truncated at `panel.index.max()`). Volume is summed (`min_count = 1`).
- Every weekly refit (`refit_days = 7`) loads the exact vintage known at `t_fit` via `PointInTimeView.panel_as_of("close", t_fit)` over `[t_fit - 60d, t_fit]`, preventing revision leakage (e.g., injected `SIMBTC` ×1.08 revision corrected 48 h later).
- Signals use `first_release` log returns $r_{i,t}$; P&L uses `latest` simple returns $R_{i,t} = C^{\mathrm{latest}}_{i,t}/C^{\mathrm{latest}}_{i,t-1} - 1$.

### 4.2 Signal & Estimator Equations

1. **Zero-mean Student-$t$ GARCH(1,1) refit** (`_fit_garch`, `arch` library, percentage returns `100 * r`, `rescale=False`):
   $$\mathrm{arch\_model}\!\left(100\,r,\;\text{mean}=\text{Zero},\;\text{vol}=\text{GARCH},\;p=1,\;q=1,\;\text{dist}=t,\;\text{rescale}=\text{False}\right)$$
   $$\omega = \frac{\hat{\omega}_{\%}}{10^4}, \qquad h_{i,t} = \omega + \alpha\,r_{i,t-1}^2 + \beta\,h_{i,t-1}, \qquad \hat{\sigma}_{i,t} = \sqrt{h_{i,t}}$$
   At each refit $k$, recursion initializes with `var = np.nanvar(window)` (**`ddof = 0`**) and `prev = window.iloc[-1]`. Between refits, conditional variance filters forward bar-by-bar strictly causally (`prev = r[i]` if finite else `0.0`).

2. **Standardized breakout shock:**
   $$z_{i,t} = \frac{r_{i,t}}{\hat{\sigma}_{i,t}}$$

3. **Causal RiskMetrics EWMA($\lambda = 0.94$) benchmark variance** (`_ewma_var_causal`, initialized to $r_{t-1}^2$ on the first positive finite squared return):
   $$h^{\mathrm{EWMA}}_{i,t} = 0.94\,h^{\mathrm{EWMA}}_{i,t-1} + 0.06\,r_{i,t-1}^2$$

4. **Variance forecast diagnostics** (`_vol_forecast_diagnostics`):
   $$\mathrm{QLIKE}_{i,t} = \ln h_{i,t} + \frac{r_{i,t}^2}{h_{i,t}}, \qquad \mathrm{MSE} = \frac{1}{|\Omega|}\sum_{(i,t)\in\Omega}\left(r_{i,t}^2 - h_{i,t}\right)^2$$
   Mincer–Zarnowitz regression (`ols_newey_west`): $r_{i,t}^2 = a + b\,h_{i,t} + \varepsilon_{i,t}$.
   Diebold–Mariano statistic against EWMA(0.94) on the cross-sectional mean loss differential $\bar{d}_t = \mathrm{mean}_i(\mathrm{QLIKE}^{\mathrm{GARCH}}_{i,t} - \mathrm{QLIKE}^{\mathrm{EWMA}}_{i,t})$:
   $$\mathrm{DM} = \frac{\bar{d}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d})}, \qquad L = \left\lfloor 4\left(\frac{T}{100}\right)^{2/9} \right\rfloor$$
   Negative $\mathrm{DM}$ favors GARCH over EWMA.

### 4.3 Position Sizing & Entry/Hold Rule

Each asset follows a discrete shock-continuation state machine with hold timer $H$:

$$p_{i,t} = \begin{cases} \mathrm{sign}(z_{i,t}) & |z_{i,t}| > \theta \text{ (sets remaining timer to } H\text{)} \\ p_{i,t-1} & \text{remaining} > 0 \\ 0 & \text{otherwise} \end{cases}$$

$$w_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}, \qquad \theta \in \{1.5, 2.0, 2.5, 3.0\},\quad H \in \{3, 6, 12\}\text{ h}$$

- Equal capital slice $1 / N_{\mathrm{sym}}$ per symbol (`SIMBTC, SIMETH, SIMNOISE` in `[SIM]`; `BTCUSDT, ETHUSDT` in `[LIVE]` Binance).
- All 12 grid configurations reuse the single causal GARCH forecast pass.
- Default published parameters: $\theta = 2.0$, $H = 6\text{ h}$, `refit_days = 7`, `window_days = 60`.
- **Stationarity check / fallback tracking:** A fit is flagged converged iff $\omega > 0$, $\alpha \ge 0$, $\beta \ge 0$, and $\alpha + \beta < 1$.

### 4.4 Execution, Carry & Market Impact Model

- Hourly decisions at bar close $t$ execute at $t + 1$ (`lag = 1`).
- Spot crypto carries zero funding ($\mathrm{carry}_{i,t} = 0$).
- Square-root impact uses `trailing_daily_vol(first, bars_per_day=24)` (`window_days = 20`, shifted by 1) and `trailing_adv(first, volume, bars_per_day=24)` (`window_days = 20`, shifted by 1):
  $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
- Benchmark: equal-weight universe rebalanced every bar (`returns.mean(axis=1)`).

### 4.5 Forecast Quality & Multiple-Testing Controls (Bias Decomposition)

Unlike S1/S2, `strat-garch-breakout` does not mirror a legacy notebook with missing switches; instead it isolates **three** distinct sources of false discovery:

1. **Vintage revision leakage → causal refits:** Weekly `panel_as_of` guarantees restated bars (e.g., `SIMBTC` ×1.08) never enter prior parameter estimates.
2. **Multiple-testing illusion → live-measured DSR dispersion:** Switching from M0's null variance assumption $\operatorname{Var}(\widehat{\mathrm{SR}}) = 1/(T-1)$ to the M3 **measured** cross-sectional grid variance (`0.0087`) dropped DSR at 10 bps from **`0.879` → `0.128`** `[SIM]` (`MEMO.md`, `m3-verification.json`) because 3 h vs. 12 h holds experience sharply different turnover drag.
3. **Gross-to-net cost & capacity mirage:** Gross Sharpe `4.64` (0 bps) collapses to `2.08` (10 bps) and `-1.66` (25 bps) `[SIM]`, and drops to `-10.92` at `$1M` AUM under square-root impact (`SIMNOISE` trades ~`$1M`/day in simulation).

### 4.6 Archetype-Specific Quality KPIs (`strat-garch-breakout`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| QLIKE Variance Loss | $\overline{\mathrm{QLIKE}} = \frac{1}{T}\sum_t\left(\ln h_t + \frac{r_t^2}{h_t}\right)$ | Lower is better | Worse than EWMA | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Variance Forecast MSE | $\mathrm{MSE} = \frac{1}{T}\sum_t (r_t^2 - h_t)^2$ | Lower is better | Spike / divergence | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Mincer–Zarnowitz $R^2$ | $r_t^2 = a + b\,h_t + \varepsilon_t$ | `>= 0.05` | `< 0.01` (uninformative) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Diebold–Mariano $t$ vs. EWMA | $\mathrm{DM} = \frac{\overline{\mathrm{QLIKE}_G - \mathrm{QLIKE}_E}}{\widehat{\mathrm{SE}}_{\mathrm{NW}}}$ | `<= -1.96` | `> +1.96` (worse than EWMA) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| GARCH Convergence Rate | $\frac{\#\{\omega>0,\alpha\ge 0,\beta\ge 0,\alpha+\beta<1\}}{\#\mathrm{fits}}$ | `>= 95%` | `< 80%` (non-stationary) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Mean Persistence ($\alpha + \beta$) | $\overline{\alpha + \beta}$ | `[0.85, 0.99]` | `>= 1.00` (IGARCH/explosive) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Trades per Day | $\frac{\#\{\tau_t > 0\}}{T / 24}$ | `[0.5, 4.0]` | `> 8.0` (over-trading) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Break-Even Gross bps / Trade | $\mathrm{BE} = \frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t}\times 10^4$ | `>= 15 bps` | `< 5 bps` (eaten by fees) | `18.6 bps` `[SIM]` (`m3`, yellow) / Pending `[LIVE]` |
| Long / Short Gross PnL Share | $\frac{\mathrm{PnL}_{L/S}}{|\mathrm{PnL}_L| + |\mathrm{PnL}_S|}$ | `[-0.2, +0.9]` | Single-side extreme / bleed | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Net Sharpe / DSR (10 bps) | $\widehat{\mathrm{SR}}_{\mathrm{ann}}$ / $\mathrm{DSR}_{N=12}$ | `DSR >= 0.95` | `DSR < 0.50` (red → reject) | `2.08` / `0.128` `[SIM]` (`m3`); `-1.49` / `0.0001` (`6.07e-5`, PSR `0.033`) `[LIVE]` (`m2`) |
| PBO (CSCV, 12,870 splits) | $\frac{1}{|\mathcal{C}|}\sum_c \mathbf{1}\{\lambda_c \le 0\}$ | `<= 0.20` | `> 0.50` | `0.004` (`prob_oos_loss 7.8e-5`) `[SIM]` (`m3`) / Pending `[LIVE]` |
| Capacity (Half-Sharpe AUM) | $\min\{A : \mathrm{SR}(A) \le \mathrm{SR}(0)/2\}$ | `>= $10M` | `<= $10k` (below grid) | `<= $10k` (`below_grid: true`) `[SIM]` (`m3`) / Pending `[LIVE]` |

---

## 5. `strat-trend-carry` — Vol-Targeted Trend & Funding Carry

- **Source reference:** `modules/strategies/strat-trend-carry/src/trend_carry/logic.py`
- **Calendar:** 24/7 perpetual futures, daily 24 h UTC bars ($P = 365$ days/year).
- **Trial grid:** `fast_days` $\in \{10, 20\} \times$ `slow_days` $\in \{60, 80, 120\}$ ($N = 6$ declared and verified `[MEAS]`, `m3-verification.json`).
- **Common warm-up:** $\max(\text{slow\_days}, 120) = 120$ days across all 6 grid configurations so every configuration is evaluated on the exact same start date (`2025-03-31` in snapshot `e4b49d222d2c`).

### 5.1 Information Filtration & Causal State Space ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ \left(C^{\mathrm{first}}_{i,\tau},\; F^{\mathrm{first}}_{i,\tau},\; V^{\mathrm{first}}_{i,\tau}\right) \;:\; \tau \le t \;\land\; \kappa \le t \right\}$$

$$f_{i,d} = \sum_{s \in d} \mathrm{funding\_rate}_{i,s} \qquad (\text{3× 8-hour settlements per 24 h bar})$$

- Closes, volumes, and 8-hourly funding settlements are resampled into **fixed 24 h UTC bins** (`resample("24h", label="right", closed="right")`, truncated at `panel.index.max()` so partial live days are excluded).
- Only assets with a perpetual funding market (`fund_daily.columns`) are traded. Missing funding days fill with `0.0`.
- Signals read `first_release` closes and funding rates; P&L marks price returns on `latest` closes (`pct_change()`).

### 5.2 Signal & Estimator Equations

1. **Log-price EMA crossover** (`ewm(span=..., adjust=False).mean()`, decay $\alpha = 2 / (\text{span} + 1)$):
   $$\mathrm{trend}_{i,t} = \mathrm{EMA}_{\mathrm{fast}}(\ln C^{\mathrm{first}}_{i,t}) - \mathrm{EMA}_{\mathrm{slow}}(\ln C^{\mathrm{first}}_{i,t})$$

2. **EWMA volatility & squashed trend signal** (`span = 30`, `min_periods = 20`, pandas bias-corrected std $\equiv \mathrm{ddof}=1$):
   $$\hat{\sigma}_{i,t} = \mathrm{EWMA}_{30}(r_{i,t})\sqrt{365}, \qquad s^{\mathrm{trend}}_{i,t} = \tanh\!\left(\frac{\mathrm{trend}_{i,t}}{(\hat{\sigma}_{i,t}/\sqrt{365})\sqrt{L_{\mathrm{slow}}}}\right)$$

3. **Crowded-funding carry z-score** (`carry_lookback_days = 90`, `min_periods = 30`, **`ddof = 1`**):
   $$z^{\mathrm{carry}}_{i,t} = \frac{1}{2}\,\mathrm{clip}\!\left(\frac{f_{i,t} - \bar{f}_{i,90}}{s_{f,i,90}},\; -2,\; 2\right)$$

4. **Combined trend + contrarian carry signal** ($\lambda_c = 0.35$; negative sign tilts **against** crowded positive funding):
   $$\mathrm{raw}_{i,t} = (1 - \lambda_c)\,s^{\mathrm{trend}}_{i,t} - \lambda_c\,z^{\mathrm{carry}}_{i,t}$$

### 5.3 Vol-Targeting & No-Trade Band

1. **Unbanded volatility-targeted weight** (`target_vol` $\sigma^* = 0.40$ p.a. per asset, `max_leverage` $L_{\max} = 2.0$):
   $$\tilde{w}_{i,t} = \frac{1}{N_{\mathrm{sym}}}\,\mathrm{clip}\!\left(\mathrm{raw}_{i,t}\cdot\frac{\sigma^*}{\hat{\sigma}_{i,t}},\; -L_{\max},\; L_{\max}\right)$$
   Non-finite entries (during warm-up) default to `0.0`.

2. **Stateful no-trade band** (`band` $b = 0.10$):
   $$w_{i,t} = \begin{cases} \tilde{w}_{i,t} & \left|\tilde{w}_{i,t} - w_{i,t-1}\right| > \dfrac{b}{N_{\mathrm{sym}}} \\ w_{i,t-1} & \text{otherwise} \end{cases}$$

- **Fallback rule:** If `vol` is NaN during warm-up (first 20 days) or $\sigma_{i,t} = 0$, target weight stays `0.0`. Default configuration: `fast_days = 20`, `slow_days = 80`, $\lambda_c = 0.35$, $L = 90$, $\sigma^* = 0.40$, $L_{\max} = 2.0$, $b = 0.10$.

### 5.4 Execution, Carry & Market Impact Model

- Daily targets decided at 00:00 UTC close $t$ execute at $t + 1$ (`lag = 1`).
- **Explicit funding carry cash flow (`qsp_core.costs.funding_carry`):**
  $$\mathrm{carry}_{i,t} = -f_{i,t} \qquad (\text{longs pay positive funding; shorts receive it})$$
  $$r^{\mathrm{gross}}_t = \sum_i w^{\mathrm{held}}_{i,t}\left(r_{i,t} + \mathrm{carry}_{i,t}\right)$$
- **Square-root impact:** `trailing_daily_vol(close_sig, bars_per_day=1, window_days=30)` and `trailing_adv(close_sig, volume, bars_per_day=1, window_days=20)`, both shifted by 1 day:
  $$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\,\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\,\frac{|\Delta w^{\mathrm{held}}_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$
- Benchmark: equal-weight perpetual universe price-only return (`returns.mean(axis=1)`).

### 5.5 Grid Controls & Regime Decomposition (Bias Decomposition)

- **Shared 120-day warm-up:** Prevents faster configs (`slow_days = 60`) from gaining extra calendar days relative to `slow_days = 120`.
- **No-trade-band turnover savings:**
  $$\mathrm{saved} = 1 - \frac{\sum_t \sum_i |\Delta w_{i,t}|}{\sum_t \sum_i |\Delta \tilde{w}_{i,t}|}$$
- **PnL decomposition (trend vs. carry):**
  $$\mathrm{PnL}_{\mathrm{trend}} = \sum_{t,i} w_{i,t-1}\,r_{i,t}, \qquad \mathrm{PnL}_{\mathrm{carry}} = \sum_{t,i} w_{i,t-1}(-f_{i,t}), \qquad \mathrm{share}_{\mathrm{carry}} = \frac{\mathrm{PnL}_{\mathrm{carry}}}{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}$$
- **Crowding regime split:** Daily absolute mean funding $|\bar{f}_t| = \mathrm{mean}_i |f_{i,t}|$ is split at its sample median into high-crowding ($\ge \mathrm{med}$) and low-crowding ($< \mathrm{med}$) regimes, reporting annualised gross Sharpe separately.
- **Measured dispersion effect (M0 → M3):** Because all 6 EMA configurations behave similarly, the live-measured $\operatorname{Var}(\widehat{\mathrm{SR}}) = 0.00007$ was far below M0's null $1/(T-1)$, lifting DSR from `0.253` → `0.628` `[SIM]`, while low PSR (`0.724`) and high PBO (`0.556`) still triggered committee `reject`.

### 5.6 Archetype-Specific Quality KPIs (`strat-trend-carry`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` |
|---|---|---|---|---|
| Price Trend PnL | $\mathrm{PnL}_{\mathrm{trend}} = \sum_{t,i} w_{i,t-1}\,r_{i,t}$ | `> 0` | `< 0` (whipsaw loss) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Funding Carry PnL | $\mathrm{PnL}_{\mathrm{carry}} = \sum_{t,i} w_{i,t-1}(-f_{i,t})$ | `> 0` | `< 0` (paying funding) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Carry PnL Share | $\frac{\mathrm{PnL}_{\mathrm{carry}}}{|\mathrm{PnL}_{\mathrm{trend}}| + |\mathrm{PnL}_{\mathrm{carry}}|}$ | `[0.05, 0.70]` | `< -0.20` (funding drag) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Realized Ann. Volatility | $\mathrm{std}(r^{\mathrm{gross}},\,\mathrm{ddof}=1)\sqrt{365}$ | `[20%, 50%]` | `> 60%` (uncontrolled) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Realized / Target Vol Ratio | $\hat{\sigma}_{\mathrm{ann}} / \sigma^*$ | `[0.50, 1.20]` | `> 1.50` (vol overshoot) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Funding Capture (bps/yr) | $\frac{\mathrm{PnL}_{\mathrm{carry}}}{T/365}\times 10^4$ | `>= 50 bps/yr` | `< 0 bps/yr` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| No-Trade Band Savings | $1 - \frac{\sum|\Delta w|}{\sum|\Delta\tilde{w}|}$ | `>= 10%` | `< 0%` (ineffective band) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Average Holding Period | $H = \frac{2\,\overline{\mathrm{GE}}}{\overline{\tau}}$ | `[5, 90] d` | `< 2 d` (excessive churn) | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| High-/Low-Funding Sharpe | $\mathrm{SR}(r^{\mathrm{gross}}_t \mid |\bar{f}_t| \gtrless \mathrm{med})$ | `>= 0.30` | `< -0.50` | Pending M5.5 `[SIM]` / Pending M5.5 `[LIVE]` |
| Break-Even Cost (bps) | $\frac{\sum_t r^{\mathrm{gross}}_t}{\sum_t \tau_t}\times 10^4$ | `>= 30 bps` (`3×`) | `< 15 bps` (`< 1.5×`) | `74.9 bps` (`7.5×`, green) `[SIM]` (`m3`) / Pending `[LIVE]` |
| Net Sharpe / PSR / DSR (10 bps) | $\widehat{\mathrm{SR}}_{\mathrm{ann}}$ / $\mathrm{PSR}$ / $\mathrm{DSR}_{N=6}$ | `PSR, DSR >= 0.95` | `PSR < 0.80` (red) | `0.46 / 0.724 / 0.628` `[SIM]` (`m3`); `-0.38 / 0.312 / 0.185` `[LIVE]` (`m2`) |
| PBO (CSCV, 12,870 splits) | $\frac{1}{|\mathcal{C}|}\sum_c \mathbf{1}\{\lambda_c \le 0\}$ | `<= 0.20` | `> 0.50` (red → reject) | `0.556` (`prob_oos_loss 0.366`) `[SIM]` (`m3`) / Pending `[LIVE]` |
| Capacity (Half-Sharpe AUM) | $\min\{A : \mathrm{SR}(A) \le \mathrm{SR}(0)/2\}$ | `>= $10M` | `< $1M` | `$3.16M` `[SIM]` (`m3`) / Pending `[LIVE]` |

---

## 6. `strat-garch-intraday` (S3) — Volatility Regime & Intraday Mean-Reversion

- **Source reference:** `modules/strategies/strat-garch-intraday/src/garch_intraday/logic.py`
- **Calendar:** 24/7 spot crypto, 5-minute decision bars ($P = 365 \times 288 = 105{,}120$ bars/year; daily compare buckets $P = 365$).
- **Trial grid:** $\theta_{\mathrm{prem}} \in \{0.75, 1.0, 1.5\} \times b_{\mathrm{rsi}} \in \{25, 30, 35\}$ ($N = 9$ declared).
- **Capabilities:** `crypto.spot.ohlcv`, `macro.us.rates` (runs natively in `simulated`, `online` via keyless Binance, `hybrid`, and `replay`).

### 6.1 Information Filtration & Causal State Space ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ P^{\mathrm{first}}_{i,\tau} : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}, \qquad d(t) = \lfloor t - 1\,\mu\mathrm{s}\rfloor_{\mathrm{1D}}$$

$$r^{\mathrm{daily}}_{i,d} = \ln\frac{C^{\mathrm{first}}_{i,d}}{C^{\mathrm{first}}_{i,d-1}}, \qquad RV_{i,d} = \sum_{t \in \mathcal{B}_d} r_{i,t}^2, \qquad |\mathcal{B}_d| = 288$$

- Close-labelled 5-minute bars (`00:05`, ..., `23:55`, `00:00` UTC) map to UTC day `d(t)` with a `1 µs` left shift matching DuckDB's `time_bucket` convention.
- Closed daily closes come from `resample("24h", label="right", closed="right").last()`, truncated at `panel.index.max()`.
- Signals read `first_release`; P&L uses `latest` revised prices.

### 6.2 Signal & Estimator Equations

$$\mathrm{arch\_model}(100\,r^{\mathrm{daily}}, \text{mean}=\text{zero}, \text{vol}=\text{garch}, p=1, q=1, \text{dist}=t, \text{rescale}=\text{False})$$

$$\hat{\omega} = \frac{\hat{\omega}_\%}{10^4}, \qquad \hat{h}_{i,d+1\mid d} = \hat{\omega} + \hat{\alpha}(r^{\mathrm{daily}}_{i,d})^2 + \hat{\beta}\hat{h}_{i,d\mid d-1}$$

$$\pi_{i,d} = \frac{\hat{h}_{i,d+1\mid d} - s^2_{i,d}}{s^2_{i,d}}, \qquad z^{\mathrm{prem}}_{i,d} = \frac{\pi_{i,d} - \bar{\pi}_{i,d}}{\mathrm{sd}_{W_\pi}(\pi_{i,d})} \quad (\mathrm{ddof}=1,\; W_\pi=90)$$

$$S^{\mathrm{day}}_{i,d+1} = \begin{cases} -1 & z^{\mathrm{prem}}_{i,d} > \theta_{\mathrm{prem}} \\ +1 & z^{\mathrm{prem}}_{i,d} < -\theta_{\mathrm{prem}} \\ 0 & \text{otherwise} \end{cases}, \qquad \mathrm{BB}_{i,t} = \mu_{20} \pm 2.0\,\sigma_{20}\; (\mathrm{ddof}=0)$$

- Refits occur every `refit_days=7` over trailing `window_days=180` daily bars via `PointInTimeView.panel_as_of`, burning the GARCH(1,1) recursion causally through `win[:-1]` so the state entering `t_fit` equals $\hat{h}_{i,d\mid d-1}$. Fits with `convergence_flag != 0` or $\alpha+\beta \ge 1$ fall back to stationary variance weights while recording `converged_ok = False`.
- Intraday confirmation triggers $+1$ when `RSI(20) < rsi_band` and `close < BB_low`; $-1$ when `RSI(20) > 100 - rsi_band` and `close > BB_high`.

### 6.3 Intraday State Machine, Vol-Targeting & Session Flattening

$$p_{i,t} = \begin{cases} S^{\mathrm{day}}_{i,d(t)} & S^{\mathrm{day}}_{i,d(t)} = S^{\mathrm{intra}}_{i,t} \neq 0 \\ p_{i,t-1} & \text{same UTC day and not session end} \\ 0 & \text{otherwise (flat overnight)} \end{cases}$$

$$w^{\mathrm{raw}}_{i,t} = \frac{p_{i,t}}{N_{\mathrm{sym}}}\min\!\left(\frac{\sigma_{\mathrm{target}}}{\hat{\sigma}_{i,d(t)}\sqrt{365}}, L_{\max}\right), \qquad w_{i,t} = \mathrm{flatten\_at}\!\left(w^{\mathrm{raw}}_{i,t}, \text{end}_{23{:}55} \lor \text{end}_{00{:}00}\right)$$

- Default parameters: `prem_z=1.0`, `rsi_band=30.0`, `target_vol=0.25`, `max_leverage=1.0`, with $\hat{\sigma}_{i,d(t)} = \sqrt{\hat{h}_{i,d(t)\mid d(t)-1}}$. Flattening both `23:55` and `00:00` UTC guarantees `gross_exposure == 0.0` at `00:00` and `00:05` UTC under `lag=1`.

### 6.4 Execution, Carry & Market Impact Model

$$w^{\mathrm{held}}_t = w_{t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1, \quad \mathrm{bars/year} = 365 \times 288 = 105{,}120$$

$$r^{\mathrm{net}}_t = s\left(r^{\mathrm{gross}}_t - \frac{c}{10^4}\tau_t\right) - s^{3/2}\sqrt{A}\sum_i \hat{\sigma}_{i,t-1}\frac{|\Delta w_{i,t}|^{3/2}}{\sqrt{\mathrm{ADV}_{i,t-1}}}$$

### 6.5 Forecast Evaluation vs. Realized Variance & Waterfall

$$\mathrm{QLIKE}_{i,d} = \ln\hat{h}_{i,d} + \frac{RV_{i,d}}{\hat{h}_{i,d}}, \qquad \mathrm{MSE}_{i,d} = (RV_{i,d} - \hat{h}_{i,d})^2$$

$$\mathrm{DM}_b = \frac{\bar{d}_b}{\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d}_b)}, \qquad d_{b,d} = \mathrm{QLIKE}^{\mathrm{GARCH}}_d - \mathrm{QLIKE}^{b}_d, \qquad b \in \{\mathrm{EWMA}(0.94), \mathrm{Rolling}\}$$

### 6.6 Archetype-Specific Quality KPIs (`strat-garch-intraday`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE]` (`m6-verification.json`) |
|---|---|---|---|---|
| QLIKE Variance Loss | $\overline{\mathrm{QLIKE}} = \frac{1}{D}\sum_d (\ln\hat{h}_d + RV_d/\hat{h}_d)$ | Lower is better | Worse than EWMA/Rolling | `-5.5554` `[SIM]` / `-6.1340` `[LIVE]` |
| Variance Forecast MSE | $\mathrm{MSE} = \frac{1}{D}\sum_d (RV_d - \hat{h}_d)^2$ | Lower is better | Spike / divergence | `3.260e-6` `[SIM]` / `1.362e-6` `[LIVE]` |
| Mincer–Zarnowitz $R^2$ | $RV_d = a + b\,\hat{h}_d + \varepsilon_d$ | `>= 0.10` | `< 0.02` | `0.1050` `[SIM]` / **`0.1484`** `[LIVE]` |
| DM $t$-stat vs. EWMA(0.94) | $\mathrm{DM} = \bar{d}/\widehat{\mathrm{SE}}_{\mathrm{NW}}(\bar{d})$ | `<= -1.96` | `> 1.96` | `+2.29` `[SIM]` / `+2.21` `[LIVE]` (EWMA wins) |
| DM $t$-stat vs. Rolling Var | $\mathrm{DM}_{\mathrm{roll}} = \bar{d}_{\mathrm{roll}}/\widehat{\mathrm{SE}}_{\mathrm{NW}}$ | `<= -1.96` | `> 1.96` | **`-5.42`** `[SIM]` / `-1.25` `[LIVE]` |
| GARCH Convergence Rate | $\frac{1}{M}\sum_m \mathbf{1}[\mathrm{flag}_m=0 \land \hat{\alpha}_m+\hat{\beta}_m<1]$ | `>= 95%` | `< 85%` | `93.2%` `[SIM]` / `92.9%` `[LIVE]` |
| Trades per Day | $N_{\mathrm{trades}} / D$ | `[0.1, 4.0] / d` | `> 10 / d` | `1.06 / d` `[SIM]` / `0.64 / d` `[LIVE]` |
| Mean Gross Return / Round-Trip | $(\sum r^{\mathrm{gross}}_t / (\sum \tau_t / 2))\times 10^4$ | `>= 20 bps` | `< 10 bps` | `-26.98 bps` `[SIM]` / `+15.45 bps` `[LIVE]` |
| Break-even Cost / Turnover | $c^* = (\sum r^{\mathrm{gross}}_t / \sum \tau_t)\times 10^4$ | `>= 20 bps` | `< 10 bps` | `-13.49 bps` `[SIM]` / `+7.73 bps` `[LIVE]` |
| Long Gross PnL Share | $\mathrm{PnL}_+ / (|\mathrm{PnL}_+| + |\mathrm{PnL}_-|)$ | `[0.20, 0.80]` | Single-sided | `-4.6%` `[SIM]` / `-26.9%` `[LIVE]` |
| Short Gross PnL Share | $\mathrm{PnL}_- / (|\mathrm{PnL}_+| + |\mathrm{PnL}_-|)$ | `[0.20, 0.80]` | Single-sided | `-95.4%` `[SIM]` / `+73.1%` `[LIVE]` |
| Post-Pub Sharpe (`2023-11+`) | $\mathrm{SR}(r^{\mathrm{net}}_t - r_{f,t} \mid t \ge \text{2023-11})$ | `>= 0.30` | `< 0.0` | `-2.71` (`n=550`) `[SIM]` / `-0.88` (`n=539`) `[LIVE]` |

---

## 7. `allocator` (S4) — Multi-Strategy Risk-Parity & HRP Meta-Module

- **Source reference:** `modules/meta/allocator/src/allocator_mod/logic.py` and `libs/qsp_core/src/qsp_core/portfolio.py`
- **Calendar:** Harmonized 365-day UTC index via `union_ffill` ($P = 365$ days/year; non-trading equity days contribute `0.0` return/turnover/impact).
- **Trial grid:** `method` $\in \{\text{inv\_vol}, \text{erc}, \text{hrp}\} \times$ `cov_days` $\in \{63, 126\}$ ($N = 6$ declared and verified).
- **Capability DAG:** Requires `["strategy.returns", "macro.us.rates"]`, provides `["portfolio.target_weights"]` (Stage 2 of the Scheduler DAG, acyclic).

### 7.1 Information Filtration & Constituent Alignment ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ (r^{\mathrm{gross}}_{k,\tau}, \tau_{k,\tau}, u_{k,\tau}, r_{f,\tau}) : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}$$

$$r^{\mathrm{net,base}}_{k,t} = r^{\mathrm{gross}}_{k,t} - \frac{c_0}{10^4}\,\tau_{k,t} - r_{f,t}, \quad c_0 = 10\,\mathrm{bps}$$

`GET /v1/datasets/strategy.returns?as_of=...` serves daily-bucketed strategy returns strictly for `kind == "strategy"` (never self-referencing the allocator), summing `gross_return`, `turnover`, and `impact_unit` per UTC day to match `compare.py` 1:1.

### 7.2 Shrunk Covariance & Trailing Viability Gate

$$\widehat{\Sigma}_t = (1 - \delta_t)\,S_t + \delta_t\,\mu_t I_K, \quad S_t = \frac{1}{L} \tilde{X}_t^\top \tilde{X}_t, \quad \tilde{X}_t = X_t - \mathbf{1}\bar{x}_t^\top$$

$$\widehat{\mathrm{SR}}_{k,t} = \frac{\overline{r^{\mathrm{net,base}}_{k,t-L+1:t}}}{\mathrm{sd}(r^{\mathrm{net,base}}_{k,t-L+1:t},\,\mathrm{ddof}=1)}\sqrt{365}, \quad \mathcal{A}_t = \left\{ k : \widehat{\mathrm{SR}}_{k,t} > \theta_{\mathrm{SR}} \right\}$$

When `viability_gate=True` and $|\mathcal{A}_t| < 2$, the allocator holds cash (`W_t = 0`).

### 7.3 Risk-Budgeting Optimization Schemes

- **Inverse-Volatility (`inv_vol`):** $w_k \propto 1 / \hat{\sigma}_k$, projected onto $\{w \ge 0, \sum w = 1, w_k \le w_{\max}\}$ via iterative water-filling `clip_simplex`.
- **Equal Risk Contribution (`erc`, Spinu 2013):**
  $$\min_{x > 0}\;\frac{1}{2} x^\top \widehat{\Sigma}_t x - \sum_{k \in \mathcal{A}_t} \frac{1}{|\mathcal{A}_t|} \ln x_k, \qquad w = \frac{x}{\mathbf{1}^\top x}$$
  If the upper cap ($w_{\max} = 0.65$) binds, constrained SLSQP minimizes $\sum_k (\mathrm{RC}_k - b_k)^2$.
- **Hierarchical Risk Parity (`hrp`, López de Prado 2016):**
  $$\mathrm{RC}_k = \frac{w_k (\widehat{\Sigma}_t w)_k}{w^\top \widehat{\Sigma}_t w}, \qquad d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})}, \qquad \alpha = 1 - \frac{v_L}{v_L + v_R}$$

### 7.4 Look-Through Execution & Cost Accounting

$$W^{\mathrm{held}}_{k,t} = W_{k,t-\mathrm{lag}}, \quad \mathrm{lag} \ge 1, \qquad r^{\mathrm{gross}}_t = \sum_k W^{\mathrm{held}}_{k,t}\,r^{\mathrm{gross}}_{k,t}$$

$$\tau_t = \sum_k W^{\mathrm{held}}_{k,t}\,\tau_{k,t} + \sum_k \left|W^{\mathrm{held}}_{k,t} - W^{\mathrm{held}}_{k,t-1}\right|, \qquad \mathrm{impact\_unit}_t = \sum_k \left|W^{\mathrm{held}}_{k,t}\right|^{3/2} u_{k,t}$$

### 7.5 Apples-to-Apples Benchmarks & Waterfall

$$\Delta\mathrm{SR}_{1/N} = \mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \mathrm{SR}^{\mathrm{net}}_{1/N}, \qquad \Delta\mathrm{SR}_{\mathrm{best}} = \mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \max_k \mathrm{SR}^{\mathrm{net}}_k$$

The 5-step Tutorial → Hardened waterfall steps from static `1/N` equal weight through causal unshrunk `inv_vol`, Ledoit-Wolf shrinkage, capped `erc`, and full viability-gated `erc`.

### 7.6 Archetype-Specific Quality KPIs (`allocator`)

| KPI | LaTeX Formula | Healthy / Target Range | Failure Mode / Red Flag | Measured `[SIM]` / `[LIVE/hybrid]` (`m7-verification.json`) |
|---|---|---|---|---|
| Active Constituents | $K = \|\mathcal{S}\|$ | `>= 3` | `< 2` (allocator flat) | `5` `[SIM]` / `5` `[LIVE]` (hot-plug verified `5→4→5`) |
| Effective $N$ | $N_{\mathrm{eff}} = (\sum\|w_k\|)^2 / \sum w_k^2$ | `>= 2.5` | `< 1.5` (concentrated) | `2.133` `[SIM]` / `2.058` `[LIVE]` |
| Avg. Pairwise Corr | $\bar{\rho} = \frac{2}{K(K-1)}\sum_{i<j}\rho_{ij}$ | `<= 0.30` | `> 0.60` (redundant) | `-0.0223` `[SIM]` / `-0.0008` `[LIVE]` (`union_ffill` mild attenuation) |
| Diversification Ratio | $\mathrm{DR} = (w^\top \hat{\sigma})/\sqrt{w^\top \widehat{\Sigma} w}$ | `>= 1.30` | `< 1.05` (no benefit) | **`1.518`** `[SIM]` / **`1.468`** `[LIVE]` |
| RC Dispersion | $\sigma_{\mathrm{RC}} = \mathrm{sd}(\mathrm{RC}_k, \mathrm{ddof}=0)$ | `<= 0.05` | `> 0.15` (unbalanced) | **`0.0260`** `[SIM]` / **`0.0237`** `[LIVE]` |
| Allocator Turnover (Ann.) | $365\,\overline{\sum_k\|\Delta W^{\mathrm{held}}_{k,t}\|}$ | `<= 6.0x / yr` | `> 15.0x / yr` | `12.47x / yr` `[SIM]` / `15.58x / yr` `[LIVE]` |
| Viability Gate Active Share | $\frac{1}{T}\sum_t \mathbf{1}[\|\mathcal{A}_t\| \ge 2]$ | `[0.30, 1.00]` | `< 0.10` (always cash) | `56.5%` `[SIM]` / `54.0%` `[LIVE]` |
| Optimizer Fallback Rate | $N_{\mathrm{fallback}} / N_{\mathrm{rebal}}$ | `<= 2%` | `> 10%` | **`0.49%`** `[SIM]` / **`0.56%`** `[LIVE]` |
| ΔSharpe vs. 1/N | $\mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \mathrm{SR}^{\mathrm{net}}_{1/N}$ | `>= 0.10` | `< -0.10` | `-0.380` `[SIM]` / `-0.096` `[LIVE]` (honest net-base delta) |
| ΔSharpe vs. Best | $\mathrm{SR}^{\mathrm{net}}_{\mathrm{alloc}} - \max_k \mathrm{SR}^{\mathrm{net}}_k$ | `>= -0.25` | `< -0.75` | `-0.068` `[SIM]` / `-0.560` `[LIVE]` |
| Post-Pub Sharpe (`2023-11+`) | $\mathrm{SR}(r^{\mathrm{net}}_t - r_{f,t} \mid t \ge \text{2023-11})$ | `>= 0.30` | `< 0.0` | **`1.753`** (`n=996`) `[SIM]` / **`0.458`** (`n=1,007`) `[LIVE]` |

*Note:* Full-sample eval Sharpe/DSR are `1.168 / 0.9999 [SIM]` and `0.756 / 0.9792 [LIVE/hybrid]` (`verdict: reject` in both, reported honestly from `docs/evidence/m7-verification.json`). `/v1/compare/summary` latency with all 6 modules: `p50 81.3 ms / p95 132.0 ms` `[MEAS]`.

---

## 8. `portfolio-optimizer` (M8) — Security-Level 5-Method Portfolio Optimization

- **Source reference:** `libs/qsp_core/src/qsp_core/portfolio.py`, `modules/meta/portfolio-optimizer/src/portfolio_optimizer/logic.py`
- **Calendar:** daily EUR-normalized sessions ($P = 252$ days/year).
- **Trial grid:** 5 methods × 2 lookback windows (`126d`, `252d`) = $N = 10$ recorded in the hash-chained trial ledger for DSR.
- **Capabilities:** `portfolio.holdings`, `universe.active_basket`, `equities.global.ohlcv`, `crypto.spot.ohlcv`, `fx.eur.reference`, `macro.eu.rates`, `etf.holdings`, `instruments.reference`.
- **Disclaimer:** Model calculation, not investment advice — no broker connection, no order execution.

### 8.1 EUR-Normalized Causal Filtration ($\mathcal{F}_t$)

$$P^{\mathrm{EUR}}_{i,t} = \begin{cases} P_{i,t} & c_i = \mathrm{EUR} \\ P_{i,t} / \mathrm{FX}_{c_i/\mathrm{EUR},t}^{\mathrm{first}} & c_i \ne \mathrm{EUR} \end{cases}, \qquad r_{i,t} = \frac{P^{\mathrm{EUR}}_{i,t}}{P^{\mathrm{EUR}}_{i,t-1}} - 1, \qquad r_{f,t} = \frac{\text{€STR}^{\mathrm{first}}_t}{252}$$

### 8.2 Shrinkage Covariance & Black-Litterman Prior

$$\hat{\Sigma}_{\mathrm{LW}} = (1-\delta)\hat{S} + \delta\bar{v}I_N, \qquad \tilde{\mu} = (1-\alpha)\hat{\mu} + \alpha\bar{\mu}\mathbf{1}$$

$$\Pi = \lambda\hat{\Sigma}w_{\mathrm{mkt}}, \qquad \mu_{\mathrm{BL}} = \left[(\tau\hat{\Sigma})^{-1} + P^\top\Omega^{-1}P\right]^{-1}\left[(\tau\hat{\Sigma})^{-1}\Pi + P^\top\Omega^{-1}Q\right]$$

### 8.3 Five Allocation Objectives

$$w^{\mathrm{MV}} = \arg\max_w \tilde{\mu}^\top w - \frac{\lambda}{2}w^\top\hat{\Sigma}w, \qquad w^{\mathrm{MinV}} = \arg\min_w w^\top\hat{\Sigma}w$$

$$w^{\mathrm{MSR}} = \arg\max_w \frac{\tilde{\mu}^\top w - r_f}{\sqrt{w^\top\hat{\Sigma}w}}, \qquad w^{\mathrm{ERC}}: \min_{x>0}\frac{1}{2}x^\top\hat{\Sigma}x - \frac{1}{N}\sum_{i=1}^N \ln x_i$$

All methods are benchmarked honestly against `hold_current` and `1/N` (`equal_weight`; DeMiguel, Garlappi & Uppal 2009).

### 8.4 Status Constraints & Two-Stage Discrete EUR Trade Filter

$$\Delta_i = 0 \;(\text{non\_tradable}), \quad \Delta_i \ge 0 \;(\text{core\_hold}), \quad |\Delta_i| \in \{0\} \cup [\Delta_{\min}, \infty)$$

$$\sum_{i=1}^N V^{\mathrm{target}}_i + N_{\mathrm{trades}}\cdot f + C_{\mathrm{res}} = \sum_{i=1}^N V^{\mathrm{cur}}_i + C_{\mathrm{in}} \qquad (f = 1.00\,\text{€},\; \Delta_{\min} = 50.00\,\text{€})$$

### 8.5 Overlap, Realized Gains & Hindsight Caveat

$$\mathrm{Overlap}(A,B) = \sum_k \min(w_{A,k}, w_{B,k}), \qquad G^{\mathrm{real}}_i = \max(-\Delta_i, 0)\cdot\frac{r_i}{1+r_i}$$

Backtests on curated modern holdings carry `hindsight_universe = true`: risk structure and fee drag are informative, historical returns are not proof of alpha.

### 8.6 Archetype-Specific Quality KPIs (`portfolio-optimizer`)

| KPI | LaTeX Formula | Healthy / Target | Failure Mode | Measured `[SIM]` (`m8-verification.json`) |
|---|---|---|---|---|
| Net Sharpe (252d) | $\mathrm{SR} = \sqrt{252}\,\overline{r^{\mathrm{net}}-r_f}/s$ | `>= 0.60` | `< 0.0` | **`0.895`** |
| DSR ($N=10$) | $\mathrm{DSR}(\widehat{\mathrm{SR}}, N, \operatorname{Var})$ | `>= 0.95` | `< 0.50` | **`0.9194`** (`PSR 0.9857`, `reject`) |
| Diversification Ratio | $\mathrm{DR} = (w^\top\sigma)/\sqrt{w^\top\Sigma w}$ | `>= 1.30` | `< 1.10` | **`1.9864`** |
| Effective N | $N_{\mathrm{eff}} = 1 / \sum_i w_i^2$ | `>= 6.0` | `< 3.0` | **`8.5542`** |
| RC Dispersion | $\sigma_{\mathrm{RC}} = \mathrm{std}(w_i(\Sigma w)_i / w^\top\Sigma w)$ | `<= 0.06` | `> 0.15` | **`0.0142`** |
| Core ETF Overlap | $\sum_k \min(w_{A,k}, w_{B,k})$ | `<= 30%` | `> 60%` | **`87.0%`** (planted `87.0%`) |
| Max Look-Through Sector | $\max_s w_s^{\mathrm{LT}}$ | `<= 25%` | `> 40%` | **`22.1%`** |
| Trades Suppressed | $\sum \mathbf{1}[0 < |\Delta_i| < 50\,\text{€}]$ | `>= 0` | churn if off | **`256`** |
| ΔSharpe vs. 1/N | $\mathrm{SR}_{\mathrm{opt}} - \mathrm{SR}_{1/N}$ | `>= 0.05` | `< -0.15` | **`-0.1192`** |

*Note:* Walk-forward results carry `hindsight_universe: true` (`CAGR 13.21%`, `MDD -16.14%`, `n_trials 10` intact hash-chained ledger). `/v1/compare/summary` latency across all 7 compute modules: `p50 90.4 ms / p95 101.8 ms` `[MEAS]`.

---

## 9. `strat-dsp-kalman` (M8.6) — Causal State-Space DSP, Spectral Entropy & Graph-Laplacian

- **Source reference:** `libs/qsp_core/src/qsp_core/dsp.py`, `libs/qsp_core/src/qsp_core/portfolio.py#marchenko_pastur_cov`, `modules/strategies/strat-dsp-kalman/src/dsp_kalman/logic.py`
- **Calendar:** daily equity sessions ($P = 252$ days/year).
- **Trial grid:** `kalman_q` $\in \{3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}\} \times$ `laplacian_weight` $\in \{0.0, 0.25\}$ ($N = 6$ recorded in the SHA-256 hash-chained `TrialLedger`).
- **Capabilities:** `equities.us.ohlcv`, `equities.us.universe`, `macro.us.rates` (runs as the 6th constituent of the `M7` `allocator`).

### 9.1 Causal State-Space Filtration ($\mathcal{F}_t$)

$$\mathcal{F}_t = \left\{ P^{\mathrm{first}}_{i,\tau} : \tau \le t \;\land\; \mathrm{knowledge\_time} \le t \right\}, \qquad y_{i,t} = \ln P^{\mathrm{first}}_{i,t}$$

$$x_{i,t} = \begin{bmatrix}\ell_{i,t} \\ v_{i,t}\end{bmatrix} = F x_{i,t-1} + \eta_{i,t}, \qquad F = \begin{bmatrix}1 & 1 \\ 0 & 1\end{bmatrix}, \qquad Q = q\begin{bmatrix}\tfrac{1}{3} & \tfrac{1}{2} \\ \tfrac{1}{2} & 1\end{bmatrix}$$

### 9.2 Joseph-Form Kalman Update, MST Graph-Laplacian & Regime Gates

$$P_{t\mid t} = (I - K_t H) P_{t\mid t-1}(I - K_t H)^\top + K_t R K_t^\top, \qquad s^{\mathrm{kal}}_{i,t} = \tanh\!\left(\frac{\hat{v}_{i,t\mid t}}{2\sqrt{P^{(1,1)}_{i,t\mid t}}}\right)$$

$$D_{ij} = \sqrt{2(1 - C_{ij})}, \qquad A_{ij} = e^{-D_{ij}}\mathbf{1}_{(i,j)\in\mathrm{MST}}, \qquad L_{\mathrm{rw}} = I - \Delta^{-1}A, \qquad \tilde{s}_t = (I - \gamma_L L_{\mathrm{rw},t}) s^{\mathrm{kal}}_t$$

$$H_{\mathrm{spec},t} = -\frac{1}{\ln K}\sum_{k=1}^{K} p_{k,t}\ln p_{k,t}, \qquad g^{\mathrm{ent}}_t = \mathrm{clip}\!\left(1 - 0.5\frac{\max(0, H_{\mathrm{spec},t}-0.70)}{0.30}, 0.50, 1.0\right)$$

$$S^+_t = \max(0, S^+_{t-1} + z_t - k), \qquad S^-_t = \max(0, S^-_{t-1} - z_t - k), \qquad z_t = \mathrm{clip}\!\left(\frac{r_{m,t} - \hat{\mu}_{t-1}}{\max(\hat{\sigma}_{t-1}, 10^{-8})},\; -8,\; 8\right)\; (\mathrm{ddof}=1)$$

Accumulators $S^+_t, S^-_t$ reset to `0` on alarm ($\max(S^+_t, S^-_t) > h = 4.0$).

### 9.3 Marchenko–Pastur RMT Covariance & Risk-Targeted Sizing

$$\lambda_+ = \left(1 + \sqrt{\frac{N}{T}}\right)^2, \qquad \tilde{\lambda}_k = \begin{cases}\bar{\lambda}_{\mathcal{B}} & \lambda_k \le \lambda_+ \\ \lambda_k & \lambda_k > \lambda_+\end{cases}$$

$$u_{i,t} = \frac{\max(0, \tilde{s}_{i,t})}{\sqrt{\max(\widehat{\Sigma}^{\mathrm{RMT}}_{ii,t}, 10^{-10})}}, \qquad w^{\mathrm{target}}_t = g^{\mathrm{ent}}_t g^{\mathrm{cusum}}_t \min\!\left(1.0, \frac{\sigma^*}{\sqrt{252\,\bar{w}_t^\top \widehat{\Sigma}^{\mathrm{RMT}}_t \bar{w}_t}}\right)\bar{w}_t$$

$$w_{i,t} = \begin{cases} w^{\mathrm{target}}_{i,t} & |w^{\mathrm{target}}_{i,t} - w_{i,t-1}| > \delta_{\mathrm{db}} \;\lor\; (w^{\mathrm{target}}_{i,t} = 0 \land w_{i,t-1} > 0) \\ w_{i,t-1} & \text{otherwise} \end{cases}, \qquad \delta_{\mathrm{db}} = 0.015$$

### 9.4 5-Stage Filter Waterfall & Look-Ahead Warning

Two-sided zero-phase filtering (`sosfiltfilt`) is forbidden in strategy, allocator, optimizer, and regime code paths. Stage 1 of the waterfall uses `zero_phase_iir_diagnostic` **exclusively** as an ex-post contrast to quantify zero-phase leakage.

### 9.5 Archetype-Specific Quality KPIs (`strat-dsp-kalman`)

| KPI | LaTeX Formula | Healthy / Target | Failure Mode | Measured `[SIM]` (`m8_6-verification.json`) |
|---|---|---|---|---|
| Effective Group Delay | $\mathrm{median}_{\omega \le \omega_c}(-d\phi/d\omega)$ | `[1.0, 12.0]` bars | `> 20` bars | **`1.521`** bars |
| Lag Reduction vs. EMA(40) | $\tau_{g,\mathrm{EMA}(40)} - \tau_{g,\mathrm{DSP}}$ | `>= 2.0` bars | `< 0` bars | **`17.979`** bars |
| Mean Spectral Entropy | $\overline{H}_{\mathrm{spec}}$ | `[0.55, 0.90]` | `> 0.97` | `0.9414` |
| Spectral SNR (Low/High) | $10\log_{10}(P_{\mathrm{low}}/P_{\mathrm{high}})$ | `>= -6.0` dB | `< -12.0` dB | `-6.38` dB |
| Turnover Ratio vs. EMA(40) | $\bar{\tau}_{\mathrm{DSP}}/\bar{\tau}_{\mathrm{EMA}(40)}$ | `[0.20, 1.50]` | `> 2.50` | `2.430×` |
| Lag-2 Delay Retention | $\mathrm{SR}_{\mathrm{lag}=2}/\mathrm{SR}_{\mathrm{lag}=1}$ | `>= 0.65` | `< 0.30` | **`0.9634`** |
| RMT Denoised Eigenvalues | $\|\{\lambda_k \le \lambda_+\}\|/N$ | `[0.40, 0.95]` | `< 0.10` | `95.83%` |
| MST Fiedler Connectivity | $\lambda_2(L_{\mathrm{sym}})$ | `[0.02, 0.50]` | `<= 0.00` | `0.9640` |
| CUSUM Break Rate | $(252/T)\sum_t \mathbf{1}[a_t \ne 0]$ | `[0.5, 10.0]` /yr | `> 25` /yr | **`3.65`** /yr |

*Note:* Selected on research window `<= 2021-12-31` (`kalman_q = 0.0003`, `laplacian_weight = 0.25`, `n_trials = 6` intact ledger). Full-sample net (`10 bps`): **Sharpe `0.601`**, **CAGR `6.54%`**, **DSR `0.970`**, committee **`fund`**. Stage 1 (`sosfiltfilt` ex-post look-ahead) inflates gross Sharpe to **`6.307` (`+228.60%` CAGR)** vs. causal Stage 5 **`1.144` (`+10.11%` CAGR)**. Integrated as the 6th constituent in `M7` `allocator` (Sharpe `0.822`, DSR `0.994`). `/v1/compare/summary` latency: `p50 122.8 ms / p95 194.1 ms` `[MEAS]`.

---

## 10. M5.5 Online Execution & Zero-Key Fallback Summary

| Strategy | Required Capabilities | M5.5 Online Path | Zero-Key Deterministic Fallback |
|---|---|---|---|
| `strat-cluster-momentum` (S1) | `equities.us.ohlcv`, `equities.us.universe`, `equities.us.factors`, `macro.us.rates` | `QSP_HTTP_CONTACT` (Wikipedia S&P 500 PIT) + `QSP_YAHOO_SYMBOLS=sp100\|sp500` (cached incremental backfill) + `kenneth-french` + `fred` (`TBILL13W` if no key) | `replay(online)` verified bundle or `simulated` (`SIM200` snapshot) |
| `strat-sentiment` (S2) | `equities.us.ohlcv`, `equities.us.universe`, `alt.attention.pageviews` | `QSP_HTTP_CONTACT` (Wikipedia S&P 500 PIT + Wikimedia daily pageviews) + `QSP_YAHOO_SYMBOLS=sp100\|sp500` | `replay(online)` verified bundle or `simulated` (`SIM200` snapshot) |
| `strat-garch-breakout` (S3) | `crypto.spot.ohlcv` | Keyless `binance` (`data-api.binance.vision`) | `replay(online)` verified bundle or `simulated` (`e4b49d222d2c`) |
| `strat-trend-carry` | `crypto.spot.ohlcv`, `crypto.perp.funding` | Keyless `binance` (`data-api.binance.vision` + `fapi.binance.com`) | `replay(online)` verified bundle or `simulated` (`e4b49d222d2c`) |

*Note: `strat-cluster-momentum` and `strat-sentiment` keep `data_modes = ["simulated", "hybrid", "replay"]` in their manifests until full S&P 500 Yahoo backfill and `QSP_HTTP_CONTACT` are provisioned in the environment, preventing unconfigured online scheduler failures.*

---

## 11. References

- Abdi, F. & Ranaldo, A. (2017). *A Simple Estimation of Bid-Ask Spreads from Daily Close, High, and Low Prices.* Review of Financial Studies 30(12).
- Almgren, R., Thum, C., Hauptmann, E. & Li, H. (2005). *Direct Estimation of Equity Market Impact.* Risk.
- Bailey, D. H. & López de Prado, M. (2012). *The Sharpe Ratio Efficient Frontier.* Journal of Risk 15(2).
- Bailey, D. H. & López de Prado, M. (2014). *The Deflated Sharpe Ratio.* Journal of Portfolio Management 40(5).
- Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2017). *The Probability of Backtest Overfitting.* Journal of Computational Finance 20(4).
- Carhart, M. M. (1997). *On Persistence in Mutual Fund Performance.* Journal of Finance 52(1).
- Choueifaty, Y. & Coignard, Y. (2008). *Toward Maximum Diversification.* Journal of Portfolio Management 35(1).
- Da, Z., Engelberg, J. & Gao, P. (2011). *In Search of Attention.* Journal of Finance 66(5).
- Diebold, F. X. & Mariano, R. S. (1995). *Comparing Predictive Accuracy.* JBES 13(3).
- Fama, E. F. & French, K. R. (2015). *A Five-Factor Asset Pricing Model.* Journal of Financial Economics 116(1).
- Garman, M. B. & Klass, M. J. (1980). *On the Estimation of Security Price Volatilities from Historical Data.* Journal of Business 53(1).
- Hubert, L. & Arabie, P. (1985). *Comparing Partitions.* Journal of Classification 2(1).
- Ledoit, O. & Wolf, M. (2004). *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices.* Journal of Multivariate Analysis 88(2).
- Lo, A. W. (2002). *The Statistics of Sharpe Ratios.* Financial Analysts Journal 58(4).
- López de Prado, M. (2016). *Building Diversified Portfolios that Outperform Out-of-Sample.* Journal of Portfolio Management 42(4).
- Newey, W. K. & West, K. D. (1987, 1994). *HAC Covariance Matrix and Automatic Lag Selection.* Econometrica 55(3) / Review of Economic Studies 61(4).
- Rousseeuw, P. J. (1987). *Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.* Journal of Computational and Applied Mathematics 20.
- Spinu, F. (2013). *An Algorithm for Computing Risk Parity Weights.* Working Paper (SSRN 2297383).
- Tóth, B., Lempérière, Y., Deremble, C., de Lataillade, J., Kockelkoren, J. & Bouchaud, J.-P. (2011). *Anomalous Price Impact and the Critical Nature of Liquidity in Financial Markets.* Physical Review X 1(2).


## Market-Neutral Cointegration Stat-Arb (`strat-stat-arb`, M11.9, Gate G19)

- **Filtration ($\mathcal{F}_t$):** `equities.us.ohlcv` via `PointInTimeView` (`knowledge_time <= t`, execution `lag >= 1`).
- **Online 2D Kalman Hedge Ratio:**
  $$y_t = \alpha_t + \beta_t x_t + \nu_t,\qquad Q = \frac{\delta}{1-\delta} I_2$$
- **Ornstein–Uhlenbeck Half-Life:**
  $$s_t = \phi s_{t-1} + \varepsilon_t \implies \tau_{1/2} = -\frac{\ln 2}{\ln \phi}\in [2,\,45]\text{ days}$$
- **Market-Beta Orthogonalization:**
  $$\tilde{\mathbf{w}}_t = \mathbf{w}_t - \frac{\mathbf{w}_t^\top \boldsymbol{\beta}_t}{\|\boldsymbol{\beta}_t\|_2^2}\,\boldsymbol{\beta}_t$$
- **Convex Cost-Aware No-Trade Execution (`qsp_core.execution`):**
  $$\min_{w_i}\ \frac{\gamma}{2}\sigma_i^2(w_i - w_i^\star)^2 + \lambda_{\mathrm{lin}}|\Delta w_i| + \lambda_{\mathrm{imp}}\sigma_i\frac{|\Delta w_i|^{3/2}}{\sqrt{\mathrm{ADV}_i}}$$

| KPI | LaTeX Formula | Healthy Range | Red Flag | Measured `[LIVE]` (`76b1216f49c3`) |
|---|---|---|---|---|
| Engle-Granger ADF $t$-stat | $\hat{\gamma}/\mathrm{SE}(\hat{\gamma})$ | `<= -2.2` | `> -1.5` (non-stationary) | `null` (no pair passed gate) |
| OU Half-Life (`252` d/yr) | $\tau_{1/2} = -\ln(2)/\ln(\phi)$ | `[2, 45] d` | `> 60 d` (slow reversion) | `null` (no pair passed gate) |
| Kalman $\beta_t$ Drift | $\|\beta_t - \beta_{t-L}\|$ | `< 0.25` | `> 0.60` (regime break) | `0.000` |
| Ex-Post Market $\beta$ | $\mathrm{Cov}(r_p,r_m)/\mathrm{Var}(r_m)$ | `\|beta\| <= 0.10` | `\|beta\| > 0.25` | **`-0.0419`** |
| No-Trade Turnover Saved | $1 - \bar{\tau}_{\mathrm{exec}}/\bar{\tau}_{\mathrm{raw}}$ | `>= 15%` | `< 5%` | **`99.59%`** |
| Candidate Cointegrated Pairs | $\|\mathcal{P}_{\mathrm{active}}\|$ | `>= 1` | `0` (no eligible pairs) | **`0`** of `15` scanned (red flag) |

*Note:* Live `[online]` evaluation (`n_obs = 3,009`, `n_trials = 4`, `calendar_policy=union_ffill`): **Sharpe `-0.9514`**, **CAGR `-1.30%`**, **Max DD `-22.55%`**, `PSR = 0.0009`, `DSR = 3.70e-7`, `FF5+MOM alpha_ann = -2.36%` (`t_nw = -2.64`), committee verdict **`reject`**. Verified `7/7` in `docs/evidence/m11_9-verification.json` (`4.07 GiB` stack RAM `[MEAS]`).


---

## `strat-macro-etf-rotator` — Macro-Regime ETF Rotator (`calendar = 252`)

See [`modules/strategies/strat-macro-etf-rotator/MEMO.md`](../modules/strategies/strat-macro-etf-rotator/MEMO.md) for the complete 5-chapter mathematical derivation and honest caveats.

- **Universe & EUR Conversion:** Dynamic `asset_class == "etf"` filter from `instruments.reference` converted causally via ECB `fx.eur.reference` (`max(event_time, knowledge_time) <= bar_ts` via `merge_asof`, fixed decimal units), deducting daily `TER / 252`.
- **Excess Trend & Stress Gate:** `SR_i(L) = (mean(r_i) - mean(ESTR)) / sd(r_i) * sqrt(252)` with `L ∈ {63, 126}`; macro stress triggers on `median(σ₂₀/σ₁₂₆) > 1.25` or `Δ₆₃ €STR > +50 bps`.
- **Sizing & Tax Deadband:** `0 <= w_i <= 0.25`, monthly `21`-bar cadence, uninvested residual routed into lowest-vol defensive ETFs `D_t`, L1 deadband `δ ∈ {0.04, 0.08}` preserving German `30% Teilfreistellung` (`InvStG §20`).
- **Pre-Cutoff `[LIVE]` (`<= 2024-12-31`, `v2`, `N = 8` incl. v1+v2):** Net Sharpe `+1.070`, after-tax est. `+0.875`, CAGR `+7.51%`, Max DD `-8.93%`, TO `2.48x/yr`, BE `311.91 bps`, DSR `0.940` (`dsr_family_21 = 0.915`), CSCV PBO `0.086`, `max |corr| = 0.406`, `ΔSR` vs S4 Allocator `+0.515` (`LW-HAC p = 0.0233`, `JKM p = 0.0442`).
- **Full-Window `[LIVE]` (`strat-macro-etf-rotator-ad0f6006`, `2021–2026`, `n = 1,528`):** Common-window **#1/11** (`SR = +0.922, CAGR = +12.09%, MDD = -5.38%`); full-window excess `SR = +0.354`, `DSR = 0.776`, `PBO = 0.890`, `FF5 alpha = +0.85%/yr (t = +0.31)`, `headline = yellow`, `decision = reject`.


---

## `strat-residual-momentum` — Residual Momentum & Low-Beta (`calendar = 252`)

See [`modules/strategies/strat-residual-momentum/MEMO.md`](../modules/strategies/strat-residual-momentum/MEMO.md) for the complete 5-chapter mathematical derivation and honest caveats.

- **PIT Universe & Model (`v2`):** Rolling zero-intercept CAPM residual (`W ∈ {189, 252}`, skip-`21d`) of PIT S&P 500 excess returns on per-bar publication-gated `first_release` `MKT_RF` (`max(event_time, knowledge_time) <= t`, preserving idiosyncratic drift `α_i`), `ddof = 1` residual t-stat minus `λ_β * max(0, β - 1)` (`λ_β ∈ {0.25, 0.50}`).
- **Sizing & Risk:** Top `K = 20` eligible stocks weighted by inverse 63d downside semi-vol, `0 <= w_i <= 0.10`, `12%` ex-ante vol target, `21`-bar cadence + `0.015` L1 deadband.
- **Pre-Cutoff `[LIVE]` (`<= 2021-12-31`, `v2`, `N = 8` incl. v1+v2):** Net Sharpe `+0.823`, after-tax est. `+0.587`, CAGR `+10.19%`, Max DD `-20.14%`, TO `6.97x/yr`, BE `160.92 bps`, DSR `0.926` (`dsr_family_21 = 0.891`), `P(OOS loss) = 0.000`, WF mean OOS SR `+0.834` (`6/8` folds), `max |corr| = 0.560`, `ΔSR` vs S4 Allocator `+0.430` (`LW-HAC p = 0.0160`, `JKM p = 0.0243`).
- **Full-Window `[LIVE]` (`strat-residual-momentum-8ed13091`, `2015–2026`, `n = 3,009`):** Common-window **#2/11** (`SR = +0.917, CAGR = +17.36%, MDD = -8.82%`); full-window excess `SR = +0.650 (t = +2.247, 95% CI [+0.173, +1.202])`, `PSR = 0.986`, `DSR = 0.983`, `residual_t_top20 = +2.0068`, `FF5 alpha = +1.55%/yr (t = +0.67, R² = 0.668)`, `headline = green`, `decision = reject`.
- **Caveat:** `CSCV PBO = 0.957` pre-cutoff / `0.846` full-window reflects tight Sharpe clustering across the 4 profitable configs (`+0.778 .. +0.823`), while `P(OOS loss) <= 0.0005`.


---

## `strat-dsp-supersmoother` — SuperSmoother Carry (`M09` Offspring, `calendar = 365`)

See [`modules/strategies/strat-dsp-supersmoother/MEMO.md`](../modules/strategies/strat-dsp-supersmoother/MEMO.md) for the complete 5-chapter derivation and mutation lineage.

- **Mutation Provenance:** Promoted from `strat-trend-carry` via deterministic zero-LLM operator `OP_DSP_FILTER_SWAP` (`M09-TC-SUPERSMOOTHER`, `0` app-LLM calls, `perturbation_max_diff = 0.0`).
- **Causal Signal (`sosfilt`):** 2-pole Ehlers SuperSmoother crossover (`fast_period = 16`, `slow_period = 64`) on `ln(close)` normalized by 30-day EWMA daily volatility, combined `(1 - λ_c) s_ss - λ_c z_carry` (`λ_c = 0.25`, 90d funding z-score `ddof = 1`).
- **Sizing & Guardrails:** `target_vol = 0.25`, strict single-asset cap `|w_i| <= 0.25`, per-asset L1 deadband `b = 0.04`, `carry = -funding_rate`, `lag = 1`.
- **Pre-Cutoff `[LIVE]` (`<= 2026-03-31`, `docs/evidence/mutation_campaign.json`):** Net Sharpe **`+0.6297`** (vs parent `-1.3071`), After-DE-Tax Sharpe **`+0.3988`** (vs `-1.2893`), Ann. Turnover `14.80` (`-46.61%`), `corr_parent = 0.1953`, `max_corr_others = 0.2088`, Plateau Score **`0.8745`** (`stable_plateau`), `DSR = 0.6267`, `PBO_proxy = 0.0`, `S4 alloc ΔSR = +0.6320`.
