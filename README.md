# Quant Strategy Platform — Zero-Trust Bitemporal Research & Portfolio Architecture

[![CI](https://github.com/nlahoua/quant-strategy-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/nlahoua/quant-strategy-platform/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg)](#)
[![TypeScript 5.8](https://img.shields.io/badge/TypeScript-5.8%20%7C%20Preact-3178C6.svg)](#)
[![Docker 34 Containers](https://img.shields.io/badge/Docker-34%20Containers%20%7C%204.23%20GiB-2496ED.svg)](#)
[![Zero Socket](https://img.shields.io/badge/docker.sock-never%20mounted-2ea44f.svg)](#)
[![Main Bundle](https://img.shields.io/badge/main%20bundle-215.3%20KiB%20gzip--9-8b5cf6.svg)](#)

**A microkernel quantitative research platform where every strategy, data source, optimizer, and R&D sandbox runs as a hot-pluggable, zero-trust container.** Every read is strictly bitemporal (`as_of`), every strategy passes bit-identical future-perturbation causality testing across its full parameter grid, every evaluated configuration enters a SHA-256 hash-chained trial ledger feeding the Deflated Sharpe Ratio (`DSR`), and every module faces an automated six-criterion investment-committee verdict.

![QSP Walkthrough: Overview, DSP Lab, KaTeX Deep-Dive, Portfolio Optimizer, Market Intelligence Terminal, R&D Lab, and Benchmarks](docs/media/qsp-walkthrough.gif)

---

## Executive Audit Table

Every claim below links directly to committed machine-readable JSON evidence in [`docs/evidence/`](docs/evidence/). Tags denote epistemic basis: **`[MEAS]`** live stack/kernel measurement · **`[CALC]`** analytical/reference parity · **`[SIM]`** synthetic ground-truth · **`[LIVE]`** real public market data.

| Subsystem / Invariant | Design Target | Measured / Verified | Basis | Evidence |
|---|---|---|---|---|
| **Zero-Trust Networks & Zero-Socket** | 0 `docker.sock`, `read_only`, `cap_drop: ALL`, 4 isolated nets + `network_mode: none` | 26/26 online doctor probes (17/17 M0 baseline); 0 `docker.sock` across all 34 running containers; `qsp-rnd-sandbox` blocked from hub, control & internet | `[MEAS]` | [`m0-verification.json`](docs/evidence/m0-verification.json) · [`m9-verification.json`](docs/evidence/m9-verification.json) |
| **Hot-Plug Lifecycle & Lease Listener** | Register ≤ 5 s, SIGTERM drain, SIGKILL expiry ≤ 20 s, lease-only ingest API | `news-flow` add **`2.45 s`**, remove **`2.91 s`**; SIGKILL expiry **`15.6 s`** (TTL 15 s); 10/10 non-lease paths `404` on `qsp_ingest` | `[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) · [`m2_5-verification.json`](docs/evidence/m2_5-verification.json) |
| **Bitemporal Causality & Strict Lag** | Missing `as_of` → `400`; `knowledge_time > event_time` on intraday bars/flow | `400` enforced on all read APIs; backdated MSFT filing hidden at `12:00Z` (5 items), shown at `17:00Z` (17 items); 0 future rows leaked | `[MEAS]` | [`m10-verification.json`](docs/evidence/m10-verification.json) |
| **Reference Numerical Parity** | Engine `<= 1e-12`, `quantstats` `<= 1e-9`, `scikit-learn` `<= 1e-10` | Engine `<= 1e-12`; `quantstats` max diff **`2e-15`**; Ledoit-Wolf **`0.0`**; `bvc_flow` perturbation **`0.0`** | `[CALC]` | [`m3-verification.json`](docs/evidence/m3-verification.json) · [`m7-verification.json`](docs/evidence/m7-verification.json) |
| **DSR Null-Model Calibration (`n = 2,000`)** | Green rate ∈ `[4.03%, 5.97%]`, best-of-20 DSR `<= 5%`, power `>= 95%` | Green **`5.30%`** (GARCH **`4.65%`**), best-of-20 **`66.85% → 0.05%`**, power **`99.55%`** | `[SIM]`/`[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) |
| **Ingest & Snapshot Bundle Pipeline** | High-throughput Arrow validation + Merkle-verified replay | **`487,710 rows/s`** (`31.7 MiB/s`), 1% quarantine overhead **`+1.33%`**, import **`57.6 ms`** (`99.1 MiB/s`), replay hash **`2ccb999a69d81315`** | `[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) · [`m0-verification.json`](docs/evidence/m0-verification.json) |
| **Compare-Engine & Terminal Latency** | Summary `< 200 ms`, 4-view terminal `< 300 ms` p95 | 8-mod summary warm **`p50 16.80 ms / p95 22.62 ms`**; validation **`p50 19.58 ms / p95 22.18 ms`**; 4-view terminal **`p50 56.47 ms / p95 83.73 ms`** | `[MEAS]` | [`m11_5-verification.json`](docs/evidence/m11_5-verification.json) · [`m10-verification.json`](docs/evidence/m10-verification.json) |
| **Quant & Causal DSP Kernels** | Single-thread BLAS, deterministic `lag >= 1` | Backtest (200×2520) **`49.6 ms`**, CSCV 12,870 splits **`36.7 ms`**, GARCH-t MLE **`51.7 ms`**, Spinu ERC(100) **`3.95 ms`**, MP-RMT **`26.2 ms`** | `[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) |
| **ELK.js Network Map v2 Layout** | 0 overlaps, 0 edge crossings through nodes, deterministic | 500 random topologies (1–40 modules) **0 violations**; 40-mod layout **`297.2 ms`** physical / **`130.3 ms`** logical | `[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) · [`m2_5-verification.json`](docs/evidence/m2_5-verification.json) |
| **Autonomous R&D Lab & Hold-Out Guard** | Red-Team catalog blocked, post-cutoff → `403`, full trial ledger | 6/6 Red-Team outcomes exact, 5/5 post-cutoff reads **`403 holdout_protected`**, `strat-rnd-72920b` staged & promoted | `[MEAS]` | [`m9-verification.json`](docs/evidence/m9-verification.json) |
| **Portfolio Optimizer & Privacy Inv. 13** | 6 optimizers (incl. HRP + 25% cap) + EUR discrete rules; zero `user_*.toml` leaks | `87.0%` planted ETF overlap recovered (`89.0%` live UCITS), `0%` unresolved `Multi-Sector` look-through, 34/34 checks passing; viewer reads `demo_main` only (`403` on private IDs) | `[SIM]`/`[MEAS]` | [`m8-verification.json`](docs/evidence/m8-verification.json) |
| **Stack RAM & Frontend Budgets** | Full stack `< 5.0 GiB`, `main < 260 KiB`, `worker < 600 KiB`, `stage3d < 15 KiB` | 19-mod baseline **`4.42 / 4.56 GiB`**; 34-container live online stack **`4.23 GiB`** after 5 h soak (below `5.0 GiB`); live `dist/` gzip-9: `main 220,473 B`, `worker 450,160 B`, `stage3d 6,018 B` | `[MEAS]` | [`system_benchmarks.json`](docs/evidence/system_benchmarks.json) · [`m11_5-verification.json`](docs/evidence/m11_5-verification.json) |
| **Online `.env`, S&P-500 & TLS Overlay** | Masked `.env`, cached backfill, `qsp_edge`-only Caddy TLS + SSE | Snapshot `601bae8e2da0` (**`1,448,984`** Yahoo / **`214,553`** Wikipedia rows); `https://127.0.0.1:8443` REST + SSE `200`, `0` shadow containers | `[LIVE]`/`[MEAS]` | [`m11_5-verification.json`](docs/evidence/m11_5-verification.json) |
| **UI Hardening, Concept Animations & Diagnostics (`G16`)** | Zero-API synthetic animations, fold/regime/JKM+LW-HAC diff | 19/19 live checks; lazy `concept-anim` (8 archetypes, `0` API calls, `7.6 KiB` gzip); `LW-HAC`/`JKM` parity `0.00e+00` | `[MEAS]`/`[CALC]` | [`m11_6-verification.json`](docs/evidence/m11_6-verification.json) |
| **Settings Vault & Token-Cost Cockpit (`G21`)** | Lazy `#/settings`, masked `sha256:6hex` vault, `:11434` Ollama pin | 15/15 live checks; `0` plaintext bytes in REST/DOM/storage; USD/ECB-EUR cockpit + Charts #5/#6; live `dist/` `settings 7,665 B` gzip-9 (`6,723 B` at M11.65) | `[MEAS]` | [`m11_65-verification.json`](docs/evidence/m11_65-verification.json) |
| **Evolutionary R&D Lab & Growing Catalog (`G22`)** | Pre-cutoff seeds, novelty gate, Tier-1 catalog at `0 MiB` RAM | 9/9 live checks; `40` sanitized seeds; `403` hold-out; `N = 220 → 222 → 223`; `39` catalog rows; `4.12 GiB` total stack RAM | `[MEAS]` | [`m11_66-verification.json`](docs/evidence/m11_66-verification.json) |
| **`Buy-Only` Router, Stress Test & Shadow Journal (`G17`)** | `0 €` sells, 5 causal scenarios, offline CSV, SHA-256 journal | 6/6 live checks; `2` buys / `0` sells (`998 € + 2 € fee`); worst stress `−3,232 €`; CUSUM alarm `5.2` | `[LIVE]`/`[MEAS]` | [`m11_7-verification.json`](docs/evidence/m11_7-verification.json) |
| **`risk-gatekeeper` & Zero-Script Dossier (`G18`)** | Hardened `qsp_compute`-only module, `CSP: default-src 'none'` HTML | 9/9 live checks; ADV/CVaR/DD/overlap vetoes; `3.8 KiB` `0 <script>` dossier (`403` private IDs); `4.11 GiB` stack RAM | `[MEAS]` | [`m11_8-verification.json`](docs/evidence/m11_8-verification.json) |
| **FF5+Mom HAC, Execution Layer & `strat-stat-arb` (`G19`)** | HAC parity `<= 1e-10`, causal no-trade buffer, neutral stat-arb | 7/7 live checks; FF5+Mom `max_err = 0.00e+00`; `strat-stat-arb` perturbation clean; `4.07 GiB` stack RAM | `[CALC]`/`[MEAS]` | [`m11_9-verification.json`](docs/evidence/m11_9-verification.json) |
| **German Tax (`tax_de`), Parity & Stage-2 Egress (`G20`)** | InvStG `30%` TF/Vorabpauschale, `<= 1e-12` parity, `network_stage_2` | 8/8 live checks; `29.60 €` analytical parity; FIFO tax-lot & dual loss-pool engine (`simulate_fifo_tax_lots_de`); `parity <= 1e-12`; `19/19`-host overlay | `[CALC]`/`[MEAS]` | [`m11_10-verification.json`](docs/evidence/m11_10-verification.json) |
| **Live Web Cross-Reconciliation & `G0–G4` Mutations** | 9/9 live sources, `0` app-LLM calls, strict Frozen OOS EUR | `12/12` authoritative web checks PASS (`af32b64a0d7f`); `36` mutations (`11` upgrades, `2` offspring, `23` rejected, `3` fragile peaks, `0` causality diffs) | `[LIVE]`/`[CALC]` | [`live_data_reconciliation.json`](docs/evidence/live_data_reconciliation.json) · [`mutation_campaign.json`](docs/evidence/mutation_campaign.json) |

---

## Visual Tour (Public `demo_main` Only)

| Executive Bento Overview & 3D Stage (`#/`) | Causal DSP Signal Lab (`#/dsp`) | Dual-Layer KaTeX Strategy Deep-Dive |
|---|---|---|
| ![Executive Bento Overview](docs/evidence/m8_5-desktop-dark-overview.png) | ![DSP Signal Lab](docs/evidence/m8_6-dsp-lab-dark.png) | ![KaTeX Deep-Dive Drawer](docs/evidence/m8_6-drawer-katex-dark.png) |
| **Portfolio Optimizer & ETF Overlap (`#/portfolio`)** | **Market Intelligence Terminal (`#/terminal`)** | **Autonomous R&D Alpha Lab (`#/data`)** |
| ![Portfolio Optimizer](docs/evidence/m8-desktop-dark-portfolio.png) | ![Market Intelligence Terminal](docs/evidence/m10-terminal-dark-desktop.png) | ![R&D Alpha Lab](docs/evidence/m9-data-dark.png) |
| **Settings Vault & Token-Cost Cockpit (`#/settings`)** | **`G0–G4` Evolutionary Lineage & Catalog** | **6-Method `HRP`, Stress & InvStG Tax Cockpit** |
| ![Settings Vault and Token-Cost Cockpit](docs/evidence/m11_65-settings-dark-desktop.png) | ![Evolutionary Lineage and Catalog](docs/evidence/m11_66-evolution-catalog-dark.png) | ![HRP Portfolio Stress and Tax Cockpit](docs/evidence/m11_7_10-portfolio-dark-desktop.png) |

---

## 5-Tier System Performance Benchmarks

Full methodology, raw tables, read-path optimization breakdown, and WSL2 caveats: [**`docs/evaluation.md`**](docs/evaluation.md).

![QSP Whole-System Performance Overview](docs/assets/eval_systems_overview.png)

| ![Compare-Engine Scaling](docs/assets/eval_compare_scaling.png) | ![Quant Kernels & ELK Scaling](docs/assets/eval_quant_kernels.png) |
|---|---|

---

## Quantitative Strategy Scorecard

All strategies ship **dual-layer math** (formal LaTeX in `MEMO.md` & [`docs/strategies-math-and-kpis.md`](docs/strategies-math-and-kpis.md) + interactive KaTeX in the UI Drawer) and undergo automated six-criterion committee gating (`DSR`, `PSR`, `PBO`, `OOS/IS`, `break-even`, `capacity`).

### Synthetic Ground-Truth Market (`[SIM]`, 10 bps, standalone calendars)

| Module | Archetype / Idea | Sharpe | DSR (N) | Decision | Memo |
|---|---|---:|---:|---|---|
| `strat-dsp-kalman` | Causal 2-state Kalman + Welch entropy/CUSUM + MST Laplacian & RMT | `0.60` *(gross `1.14` vs. ex-post `sosfiltfilt` **`6.31`**)* | `0.970` (6) | fund | [`MEMO.md`](modules/strategies/strat-dsp-kalman/MEMO.md) |
| `allocator` (S4) | Meta-allocator: Inv-Vol / Spinu ERC / López de Prado HRP (`6` constituents) | `1.17` *(6-mod: `0.82`)* | `0.9999` (6) | reject *(honest vs 1/N)* | [`MEMO.md`](modules/meta/allocator/MEMO.md) |
| `strat-sentiment` (S2) | Long/short quintiles of abnormal Wikipedia page views (36 h lag) | `1.51` *(IC `0.036`, t `4.3`)* | `1.000` (6) | watch | [`MEMO.md`](modules/strategies/strat-sentiment/MEMO.md) |
| `strat-cluster-momentum` (S1) | Monthly K-Means on technical/factor features (`SIM200`, PIT) | `1.17` *(PBO `0.76`)* | `1.000` (6) | reject | [`MEMO.md`](modules/strategies/strat-cluster-momentum/MEMO.md) |
| `strat-garch-breakout` | Hourly shocks vs. weekly Student-$t$ GARCH(1,1) forecast | `2.08` *(BE `18.6 bps`)* | `0.128` (12) | reject | [`MEMO.md`](modules/strategies/strat-garch-breakout/MEMO.md) |
| `strat-trend-carry` | Vol-targeted EMA trend + perpetual funding carry + no-trade band | `0.46` *(BE `74.9 bps`)* | `0.628` (6) | reject | [`MEMO.md`](modules/strategies/strat-trend-carry/MEMO.md) |
| `strat-garch-intraday` (S3) | Intraday 5-min RSI/BB gated by causal GARCH(1,1) forecast | `−2.71` | `3.17e-6` (9) | reject | [`MEMO.md`](modules/strategies/strat-garch-intraday/MEMO.md) |
| `portfolio-optimizer` | 6 optimizers (MV/Min-Var/Max-SR/ERC/HRP/BL) + discrete EUR rules (`demo_main`, `ERC 252d`) | `0.90` | `0.919` (10) | reject | [`MEMO.md`](modules/meta/portfolio-optimizer/MEMO.md) |

### Honest Real-Data Results (`[LIVE]` / `hybrid` Binance 5-min, 10 bps)

| Module | Net Sharpe | DSR (N) | Committee Verdict | Notes |
|---|---:|---:|---|---|
| `strat-garch-breakout` | **`−1.49`** | `0.0001` (12) | reject | Designed against simulator spikes absent in live BTC/ETH |
| `strat-trend-carry` | **`−0.38`** | `0.185` (6) | reject | Real crypto trend/funding whipsaw after costs |
| `strat-garch-intraday` (S3) | **`−0.88`** | `0.034` (9) | reject | Gross SR `+0.88` (`+7.73 bps`/turnover BE) flips negative at `10 bps` |
| `allocator` (S4, hybrid) | **`0.56`** | `0.924` (6) | reject | Auto-gates negative constituents; `post-pub` `−0.004` |
| `strat-stat-arb` (online `76b1216f49c3`) | **`−0.95`** | `3.7e-7` (4) | reject | `pairs_active = 0 / 15` scanned (red flag); `β_Mkt = −0.0419`; `99.59%` turnover saved |
| `strat-macro-etf-rotator` (online `76b1216f49c3`, **no app-LLM**) | **`+0.92`** *(full excess: `+0.35`)* | `0.777` (8) | reject *(full PBO `0.89`)* | Pre-cutoff `2021–2024`: `SR +1.070`, `DSR 0.940` (`N=8`), `PBO 0.086`, `BE 312 bps`, `ΔSR` vs S4 `+0.515` (`LW-HAC p=0.023`); live common-window `#1 / 11` (`CAGR +12.09%`, `MDD −5.38%`) |
| `strat-residual-momentum` (online `76b1216f49c3`, **no app-LLM**) | **`+0.92`** *(full excess: `+0.65`)* | `0.983` (8) | reject *(headline **green**, PBO `0.85`)* | Live common-window `#2 / 11` (`CAGR +17.36%`, `MDD −8.82%`); full `2015–2026` (`n=3,009`): `SR +0.650` (`t=2.25`), `PSR 0.986`, `residual_t +2.01`, `P(OOS loss) 0.05%`; pre-cutoff `SR +0.823`, `DSR 0.926`, `BE 161 bps`, `ΔSR` vs S4 `+0.430` (`LW-HAC p=0.016`) |

Negative real-data results and rejected overnight hypotheses (`H1 strat-flow-event-drift`, `H4 strat-crypto-funding-basis`) are reported verbatim in [`docs/evidence/overnight_strategy_research.json`](docs/evidence/overnight_strategy_research.json) and [`docs/evaluation.md`](docs/evaluation.md) instead of tuning parameters on the hold-out window (`2022+` / post-publication `2023-11+`).

### Live Web Cross-Reconciliation & Frozen Post-Cutoff EUR Scorecard (`af32b64a0d7f`, `[LIVE]`)

Full machine-readable audit: [`docs/evidence/live_data_reconciliation.json`](docs/evidence/live_data_reconciliation.json) (`9/9` live sources, **`12/12` web cross-checks PASS** across `ecb.europa.eu`, `bundesbank.de`, `mba.tuck.dartmouth.edu`, `justetf.com`, and `finance.yahoo.com`, `0` causality violations). Parameters are frozen at `train_cutoff_as_of = 2026-03-31` and evaluated in **EUR after fees and German tax (`tax_de.py`)**:

| Benchmark / Module | Pre-Cutoff AT SR | Frozen OOS AT SR | OOS AT CAGR | OOS Max-DD | Pre-Cutoff TO/yr | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `VWCE.DE` *(passive anchor)* | `0.830` | `1.550` | `+24.08%` | `−8.55%` | `0.0x` | `CORE_PASSIVE_ANCHOR` |
| `60_40_EUR` *(passive anchor)* | `0.900` | `1.628` | `+14.84%` | `−5.03%` | `0.0x` | `CORE_PASSIVE_ANCHOR` |
| `XEON.DE` *(€STR anchor)* | `3.486` | `3.208` | `+1.61%` | `−0.40%` | `0.0x` | `CORE_PASSIVE_ANCHOR` |
| `portfolio-optimizer` | `0.247` | **`1.797`** | **`+24.11%`** | **`−6.52%`** | `1.0x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `strat-residual-momentum` | `0.583` | `1.115` | `+16.75%` | `−7.55%` | `8.3x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `strat-macro-etf-rotator` | `0.585` | `0.716` | `+6.69%` | `−5.85%` | `3.8x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `allocator` (`S4`) | `−0.122` | `0.995` | `+8.15%` | `−8.89%` | `60.4x` | `DOWNGRADE_WATCH` |
| `strat-garch-breakout` | `−0.871` | **`−2.459`** | **`−53.59%`** | `−45.49%` | **`727.7x`** | `TRAILS_PASSIVE_BENCHMARK` |

### 36-Run `G0–G4` Zero-LLM Structural Mutation Campaign (`[CALC]`/`[LIVE]`)

Full machine-readable lineage: [`docs/evidence/mutation_campaign.json`](docs/evidence/mutation_campaign.json) (`0` app-LLM calls, `0` tokens, `G1=16 / G2=10 / G3=7 / G4=3`, universes: `us_equities=19`, `eur_etf_global=9`, `crypto_24_7=8`). Outcomes: **`11` `CHAMPION_UPGRADE`**, **`2` `ORTHOGONAL_OFFSPRING`**, **`23` `REJECTED_MUTANT`** (incl. **`3` `fragile_peak`** caught by the ±15–20% plateau test and analytical Bailey–López de Prado `N*` trial budgets: `eur_etf_global` `N*=7`, `us_equities` `N*=64`, `crypto_24_7` `N*=2`). Selected Frozen OOS EUR winners after German tax (vs. `mutation_campaign.json` `VWCE.DE` baseline **`1.651`**, `n=189`; `live_data_reconciliation.json` uses `n=184` → `1.550`):
- **`M18-G3-XOVER-G2-RESID`** (`G3` crossover, `us_equities`): `OOS AT SR = 2.588`, `CAGR = +29.39%`, `Max-DD = −4.52%`.
- **`M33-G4-M16-ABLATION`** (`G4` ablation, `us_equities`): `OOS AT SR = 2.548`, `CAGR = +37.48%`, `Max-DD = −7.36%`.
- **`M30-G3-M29-ABLATION`** (`G3` ablation, `us_equities`): `OOS AT SR = 2.036`, `CAGR = +23.64%`, `Max-DD = −4.42%`.

### Sim-to-Real Divergence & Turnover/Tax Hardening

Simulated ground-truth winners like `strat-garch-breakout` (`SR +2.08 [SIM]`) collapsed on real markets (`OOS AT SR −2.459`, `727.7x/yr` turnover, `−53.59%` CAGR) due to fee drag, overnight gaps, and German tax friction on frequent short-term sales. Three structural fixes address this strictly causally without post-cutoff tuning:
1. **Causal German FIFO Tax-Lot Engine (`qsp_core.tax_de.simulate_fifo_tax_lots_de`):** Models `EStG §20 Abs. 4` FIFO lot matching, asymmetric `Aktienverlusttopf` vs. `Sonstiger Verlusttopf` pools (`EStG §20 Abs. 6`), `InvStG §20` `Teilfreistellung`, annual `1,000 €` `Sparer-Pauschbetrag` resets, and `InvStG §18/§19` `Vorabpauschale` basis step-ups (preventing double taxation).
2. **Pre-Cutoff Champion Upgrades & `S4` Turnover Viability Gate:** `strat-residual-momentum` incorporates the causal `M28–M30` FRED short-rate shock & realized vol-ratio regime gate plus asymmetric deadband (`0.012` buy / `0.022` partial trim); `strat-dsp-kalman` adopts `laplacian_weight=0.0` (`M10` ablation) and `1.4×` partial-trim hysteresis; hardened `allocator` (`S4`) causally gates out sleeves exceeding `120x/yr` trailing turnover.
3. **Daily Operator Workflow & Data-Quality Guardian:** `uv run qsp daily-run` chains compaction, daily-check, shadow journaling, and `<= 1e-12` parity verification; `qsp_core.data_quality.audit_market_data_quality` (`/api/data/v1/ops/data-quality`) flags exchange-calendar staleness, unadjusted split cliffs (`>35%`), and `GBp`/`GBP` minor-unit jumps causally.

---

## Zero-Trust Architecture

```mermaid
flowchart LR
    user(["Browser / qsp CLI / qsp_sdk"]) -->|"127.0.0.1:8088"| gw

    subgraph edge [qsp_edge]
        gw["gateway<br/>nginx · auth_request · viewer.token"]
    end

    subgraph compute ["qsp_compute (internal: true)"]
        cp["control-plane<br/>TTL leases · 2-stage DAG · SSE /v1/context"]
        hubC["data-hub :8000<br/>causal as_of API · DuckDB compare-engine"]
        ui["ui-workbench<br/>Preact · uPlot · ECharts · Lightweight Charts · ELK"]
        strats["10 strategies + allocator + risk-gatekeeper +<br/>portfolio-optimizer + universe-selector"]
        rnd["rnd-alpha-lab<br/>AST gate · LLM client"]
        obs["grafana-observability<br/>Prometheus HTTP-SD · Grafana"]
    end

    subgraph ingest ["qsp_ingest (internal: true)"]
        hubI["data-hub :8001<br/>ingest · quarantine · Merkle store"]
        sim["simulator (offline)<br/>streams: crypto · eq · attn · m8 · m10"]
        src["binance · yahoo · kenneth-french · fred<br/>wikipedia · ecb · etf-holdings · ref · news-flow"]
    end

    subgraph egress ["qsp_egress (enable_icc=false)"]
        net(["Public APIs / Optional LLM"])
    end

    subgraph nosock ["network_mode: none"]
        sbx["rnd-sandbox<br/>subprocess + RLIMIT_*"]
    end

    gw --> ui & cp & hubC
    strats -->|"as_of reads · lease token"| hubC
    strats & rnd & obs -->|"register · heartbeat"| cp
    sim & src -->|"Arrow ingest"| hubI
    sim & src -->|"lease-only listener"| cp
    src & rnd -->|"HTTPS · egress.allow"| net
    rnd <-->|"qsp_rnd_spool"| sbx
```

Full architectural rationale: [**27 ADRs (`0001`–`0027`)**](docs/architecture/adr/README.md).

---

## What Was Hard (Non-Trivial Engineering Failures & Verified Fixes)

1. **Multi-thread BLAS contention inside fractional-CPU containers (`strat-cluster-momentum`):**
   Containers saw 16 host vCPUs despite `cpus: 0.5–1.0` limits, spawning 16 OpenBLAS threads and stalling S1 past **13 minutes**. Pinning `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` cut S1 runtime to **`24 s` (`> 32×` speedup)** `[MEAS]`.
2. **Weekly GARCH refit sawtooth reset bias (`strat-garch-intraday`):**
   `quant-math-critic` caught that weekly Student-$t$ GARCH refits reset conditional variance to the unconditional sample variance every 7 days. Causally filtering `win[:-1]` raised `REGIME_MARKOV` tracking correlation from **`0.623 → 0.852`** and **`MZ-R²` from `0.389 → 0.726`** `[CALC]`/`[SIM]`.
3. **Parquet nested-list Merkle hash mismatch (`market.news.events`):**
   PyArrow writes `pa.list_(pa.string())` with child field `item` in memory but `element` after Parquet round-trip, breaking content hashes. Declaring `pa.list_(pa.field("element", pa.string()))` in `contract.py` guarantees identical in-memory and on-disk Merkle roots `[MEAS]`.
4. **Compare-Engine read-path & cache-eviction cliffs (M8.6 → M11):**
   After growing to 8 active compute modules, `/v1/compare/summary` spiked to **`p95 = 213.4 ms`** (M10 run; latest `verify_m7.py` immediate post-pipeline burst **`218.7 ms`**, `30/31 PASS`) because `TrialLedger` re-parsed `.jsonl`, `Store.runs()` globbed every `envelope.json`, and `CompareEngine` wiped entire caches with `.clear()`. Adding `mtime`/`size` caching + FIFO single-entry eviction cut 8-module warm summary back to **`p95 = 168.9 ms` (`−20.9%` vs. `213.4 ms`; `91.6–106.7 ms` at idle)**, and caching M10 snapshots dropped 4-view terminal scrubbing from **`p95 = 929.7 ms → 93.7–122.1 ms` (`>7.6×` faster)** `[MEAS]`.
5. **Bitemporal portfolio baseline visibility & container path depth (`#/` & `#/terminal`):**
   A live browser audit caught an empty `My Portfolio EUR` treemap because `verify_m8.py`'s re-import stamped `demo_main` with wall-clock `knowledge_time > 2026-11-30`, and fixing `_ensure_default_portfolio()` surfaced a `parents[3]` `IndexError` inside `/app/data_hub/main.py`. Stamping baseline imports at `valuation_date` and guarding `len(resolved.parents) > 3` restored all 7 sectors (`10,000.00 EUR`) with 0 console errors `[MEAS]`.
6. **Zero-Trust `confused deputy` & private portfolio isolation (Privacy Invariant 13):**
   `platform-ui-critic` flagged missing `is_private` filtering on default dataset reads. Separating `_default_public`, enforcing `HTTP 403` for non-admin private queries, and checking `kind == "admin"` via `/v1/auth/whoami` closed the gap completely (covered by `test_private_portfolio_read_isolation`) `[MEAS]`.

---

## Quickstart (3 Commands)

Requirements: Docker (Desktop or Engine) with Compose v2, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # workspace libraries, CLI, and test tooling
uv run qsp doctor       # Docker, subnets, isolation probes, capability graph
uv run qsp up           # build, start, calibrate, backtest → http://localhost:8088
```

| Route | View |
|---|---|
| `http://localhost:8088/#/` | Executive Bento Cockpit & 3D Spatial Stage |
| `http://localhost:8088/#/research` | Scorecard, Equity/DD, DSP Signal Lab (`#/dsp`), `Tutorial vs. Hardened` |
| `http://localhost:8088/#/portfolio` | Portfolio Optimizer, ETF Overlap & Asset Screener (`demo_main`) |
| `http://localhost:8088/#/terminal` | Causal 4-View Market Intelligence Terminal |
| `http://localhost:8088/#/data` | Data Health, Quarantine, Trial Ledgers & R&D Alpha Lab |
| `http://localhost:8088/#/map` | Network Map v2 (ELK.js `2D | Iso 3D`) & **System Benchmarks (`#/benchmarks`)** |
| `http://localhost:8088/#/settings` | Zero-Trust Masked Key Vault, LLM Control & EUR/USD Token-Cost Cockpit |

### Common Workflows

```bash
uv run qsp env init --contact you@example.com --sp500     # masked local .env (email required for SEC EDGAR)
uv run qsp backfill --symbols sp500 --include-wikipedia     # cached into qsp_datastore, zero raw data in Git
uv run qsp up --https                                       # optional Caddy TLS overlay on https://127.0.0.1:8443
uv run qsp module remove strat-trend-carry && uv run qsp module add strat-trend-carry
uv run qsp compare --cost-bps 25 --validate --aum 1e7
uv run qsp tearsheet strat-dsp-kalman --json
uv run qsp daily-run                                       # compact -> daily-check -> shadow -> parity <= 1e-12
uv run qsp portfolio approve --method erc                  # manual checklist, zero broker
uv run qsp rnd run && uv run qsp rnd status                # offline mock:// by default
uv run python scripts/run_benchmarks.py && uv run python scripts/generate_eval_charts.py
```

Read-only Python SDK (`libs/qsp_sdk`, also pre-installed in the optional hardened `research` Compose profile):

```python
from qsp_sdk import QspClient

with QspClient("http://127.0.0.1:8088") as qsp:
    bars = qsp.dataset("market.intraday.ohlcv", as_of="2026-11-30T17:00:00Z", symbols=["AAPL"])
    news = qsp.market_news(as_of="2026-11-30T17:00:00Z")
```

---

## Repository Layout

- `deploy/core/` — Core Compose stack (`qsp_edge`, `qsp_compute`, `qsp_ingest`, `qsp_egress`, optional hardened `research` profile)
- `services/` — `gateway`, `control-plane`, `data-hub` (incl. `compare-engine`), `ui-workbench`
- `modules/` — `sources/` (10 incl. `simulator`), `strategies/` (10 hardened strategies), `meta/` (`allocator`, `portfolio-optimizer`, `risk-gatekeeper`), `universe/` (`selector`), `rnd/` (`alpha-lab` + `sandbox`), `observability/` (`grafana-observability`)
- `libs/` — `qsp_core` (engine, costs, stats, validation, DSP, portfolio, contracts, market_intel, rnd, mutations, tax_de FIFO, data_quality, trials) & `qsp_sdk`
- `tools/qsp_cli/` — `qsp` Typer CLI (`doctor`, `up`, `module`, `mode`, `snapshot`, `run`, `daily-run`, `parity`, `shadow`, `dossier`, `mutate`, `compare`, `tearsheet`, `trials`, `universe`, `portfolio`, `rnd`)
- `scripts/` — `verify_m0_demo.py`..`verify_m11.py`, `run_benchmarks.py`, `generate_eval_charts.py`, `generate_walkthrough_gif.py`, `ci_modules.py`
- `docs/` — [`evaluation.md`](docs/evaluation.md), [`strategies-math-and-kpis.md`](docs/strategies-math-and-kpis.md), [`data-sources.md`](docs/data-sources.md), [`methodology.md`](docs/methodology.md), [`ACCEPTANCE.md`](docs/ACCEPTANCE.md), [`extending.md`](docs/extending.md), [`architecture/adr/`](docs/architecture/adr/README.md), `evidence/`, `assets/`, `media/`

---

## Honest Limits & Disclaimer

- **Synthetic ground truth vs. live markets:** Strong simulated Sharpe ratios reflect planted signals used to verify detection, causality, and statistical penalization; live Binance tests honestly fail committee thresholds.
- **Zero-key defaults:** Missing `FRED_API_KEY`, `QSP_HTTP_CONTACT`, or `QSP_LLM_API_KEY` fall back cleanly to `TBILL13W`, skipped remote fetches/fixtures, or `mock://`. Full online S&P 500 equity history requires setting `QSP_HTTP_CONTACT` in `.env` (Wikimedia accepts a repository URL or email; **SEC EDGAR** in `news-flow` strictly requires an email address containing `@` and returns `HTTP 403` otherwise). Optional local Ollama (`http://host.docker.internal:11434/v1`) requires no API key and falls back deterministically to `mock://` when unreachable.
- **Single-host Docker Desktop / WSL2:** Tail latencies (`p99`) include WSL2 loopback and bind-mount overhead; see [`docs/evaluation.md`](docs/evaluation.md).
- **In-vocabulary sentiment sanity check:** `qsp-finlex-vader` (`1.0.0`) achieves `1.0` on its 48-headline rule fixture (`SENTIMENT_EVAL_FIXTURE`); this is explicitly a regression sanity check, not an out-of-sample NLP benchmark.
- **Model calculation, not investment advice.** Zero broker connections and zero automated order execution exist anywhere in this codebase.

## License & Credits

- Released under the [MIT License](LICENSE).
- Strategy inspiration: freeCodeCamp *Algorithmic Trading – Machine Learning & Quant Strategies* (`9Y3yaoi9rUQ`, independent implementation).
- Statistics & impact: Bailey & López de Prado (PSR/DSR 2012/2014), Bailey et al. (CSCV/PBO 2017), Almgren et al. (2005), Abdi & Ranaldo (2017), Easley, López de Prado & O'Hara (BVC 2012), Spinu (ERC 2013), López de Prado (HRP 2016), Da, Engelberg & Gao (2011).
- Key libraries: [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/) (Apache-2.0), [ELK.js](https://eclipse.dev/elk/) (EPL-2.0), `quantstats` (Apache-2.0, test-only parity), `scikit-learn` (BSD-3-Clause, test-only parity).
- Zero-trust Docker topology inspired by [`strangler-risk-platform`](https://github.com/nlahoua/strangler-risk-platform).
