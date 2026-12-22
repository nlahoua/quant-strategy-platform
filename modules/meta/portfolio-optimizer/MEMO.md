# portfolio-optimizer — 6-Method Security Portfolio Optimizer (M8)

Model calculation, not investment advice — no broker connection, no order execution.

## Architecture & Scope
Attached strictly to `qsp_compute` (`kind: "allocator"`, Contract `1.3`, `trials: 10`).
Implements six EUR-normalized allocation methods (`markowitz`, `min_variance`, `max_sharpe`, `erc`, `hrp`, `black_litterman`) with optional 25% single-position cap (`max_weight=0.25`) and constituent GICS look-through sector attribution (`Multi-Sector = 0%`) vs. `hold_current` and `1/N` (`equal_weight`) baselines using rolling Ledoit-Wolf covariance shrinkage (`qsp_core.portfolio`).

## Discrete Trade Filter & Status Rules
- `non_tradable`: locked at `Δ = 0`, excluded from the investable universe (`0.00 EUR` remains `0.00 EUR`).
- `core_hold`: never sold (`Δ >= 0`); only held or topped up.
- Two-stage discrete EUR trade filter: `min_rebalance_delta_eur = 50.00 EUR` and `fixed_fee_eur = 1.00 EUR` per active trade, iteratively suppressing dust trades so positions under `20 EUR` are never churned.

## Measured `[SIM]` Results (`docs/evidence/m8-verification.json`, `demo_main`)
- Monthly walk-forward (ERC 252d default, `N = 10` trials, `hindsight_universe: true`):
  - Net Sharpe (`252d`): **`0.895`** (`PSR 0.9857`, `DSR 0.9194`, `verdict: reject`)
  - CAGR: **`13.21%`**, Max Drawdown: **`-16.14%`**
  - Diversification Ratio: **`1.9864`**, Effective `N`: **`8.55`**, RC Dispersion: **`0.0142`**
  - Core ETF Overlap (`VWCE.DE` ↔ `IWDA.AS`): **`87.0%`** (planted `87.0%`), Max Look-Through Sector: **`22.1%`**
  - Dust trades suppressed (`< 50 €`): **`256`**, `ΔSharpe vs. 1/N`: **`-0.1192`**
- Live `/v1/compare/summary` latency (7 compute modules): `p50 90.4 ms / p95 101.8 ms` `[MEAS]`.

## Honest Limits
- Backtest universes reflect curated modern holdings and are explicitly flagged `hindsight_universe: true`.
- Realized capital gains shown on proposed sells (`S_i * r_i / (1 + r_i)`) are display-only estimates (non-tax).
- Prometheus exports only `qsp_optimizer_solve_seconds{method}` and `qsp_optimizer_trades_suppressed_total{method}` (Privacy Invariant 13).
