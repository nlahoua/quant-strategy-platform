# Whole-System Performance Evaluation (M11)

Machine-readable source: [`docs/evidence/system_benchmarks.json`](evidence/system_benchmarks.json)
Reproducible plot generator: [`scripts/generate_eval_charts.py`](../scripts/generate_eval_charts.py) (zero live network access)
Benchmark suite: [`scripts/run_benchmarks.py`](../scripts/run_benchmarks.py)

Every quantitative claim carries an epistemic basis tag:
- `[MEAS]` — measured directly on the running stack or host kernel (with warm-ups and `n`, `p50`, `p95`, `p99`).
- `[CALC]` — analytical derivation or parity check.
- `[SIM]` — synthetic ground-truth benchmark with planted mechanisms.
- `[LIVE]` — real public market data (Binance / Yahoo / ECB / FRED).

---

## 1. Testbed Environment `[MEAS]`

| Parameter | Value |
|---|---|
| Host OS | `Windows 11 (AMD64)` (Docker Desktop / WSL2 Linux containers) |
| CPU / Host RAM | `16` logical CPUs · `11.7 GiB` Docker-visible RAM |
| Container Engine | Docker `29.9.3` · Compose `5.7.0` |
| Python / BLAS | Python `3.13.5` (host) / `3.12` (containers) · `OMP/OPENBLAS/MKL_NUM_THREADS=1` |
| Data Stack | DuckDB `2.0.1` · PyArrow `26.0.1` · NumPy `2.5.5` · SciPy `1.18.1` |
| Active Snapshot | `simulated` · `12bf1b3495f1` (`qsp.lock`, Data Contract v1.1) |

![QSP Whole-System Performance Overview](assets/eval_systems_overview.png)

---

## 2. Full-Size Null-Model DSR Calibration (`n = 2,000`) `[SIM]`/`[MEAS]`

Measured via `POST /api/data/v1/stats/calibrate` (`seed = 2026`, `n = 2,000` independent paths, `T = 730` daily bars, `α = 0.05`, wall time `10.1 s`):

| Metric | Target / Band | Measured | Result |
|---|---:|---:|---|
| Single-trial false-positive rate (Student-$t$ null) | `[4.03%, 5.97%]` | **`5.30%`** | PASS |
| Single-trial false-positive rate (GARCH null) | reported honestly | **`4.65%`** | Informational |
| Best-of-20 uncorrected green rate | theoretical `64.15%` | **`66.85%`** | Expected bias |
| Best-of-20 DSR-corrected green rate | `<= 5.00%` | **`0.05%`** | PASS |
| Strong injected signal power (`SR = 3.0`) | `>= 95.00%` | **`99.55%`** | PASS |

---

## 3. Tier 1 — Ingest, Quarantine & Snapshot Bundles `[MEAS]`

100,000-row `crypto.spot.ohlcv` Arrow batches (`6.50 MiB` raw in memory, 2 warm-ups, `n = 7` timed runs; bundle ops `n = 5`):

| Operation | Throughput / Size | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|
| Validate + ingest (clean 100k) | `487,710 rows/s` (`31.69 MiB/s`) | `205.0` | `245.8` | `246.6` |
| Validate + ingest (1% faulted, `1,000` quar.) | `481,325 rows/s` (`31.27 MiB/s`) | `207.8` | `244.3` | `247.7` |
| Quarantine overhead | **`+1.33%`** | — | — | — |
| Snapshot commit (Merkle root) | content-addressed ZSTD Parquet | `98.4` | `114.3` | `116.1` |
| Snapshot freeze (SHA-256 verification) | — | `37.7` | `60.2` | `61.9` |
| Bundle export | `5.71 MiB` | `37.8` | `48.7` | `50.8` |
| Fresh-store bundle import (Merkle verified) | `99.11 MiB/s` (`verified: true`) | `57.6` | `63.2` | `63.7` |

---

## 4. Tier 2 — Data-Hub & Compare-Engine Scaling `[MEAS]`

![QSP Data-Hub & Compare-Engine Scaling](assets/eval_compare_scaling.png)

### Read-Path Optimization (Before vs. After M11)

Before M11, `/v1/compare/summary` reached **`p95 = 213.4 ms`** in the M10 run (and **`p95 = 218.7 ms`** in the latest immediate post-8-module-pipeline burst in [`m7-verification.json`](evidence/m7-verification.json), `30/31 PASS`), because `TrialLedger.entries()` re-parsed `.jsonl` files on every call, `Store.runs()` re-read every `envelope.json` via glob, and `CompareEngine` cleared entire caches on threshold hits. Adding `(mtime_ns, size)` caching in `TrialLedger`, `mtime` caching in `Store.runs()`, and FIFO single-entry eviction in `CompareEngine` brought **8-module warm `/v1/compare/summary` down to `p50 = 103.8 ms / p95 = 168.9 ms` (`−20.9%` vs. `213.4 ms`; `−22.8%` vs. `218.7 ms`)**, and steady-state idle runs hit **`p95 = 91.6–106.7 ms`** ([`m8_6-verification.json`](evidence/m8_6-verification.json) `24/24 PASS`, [`m9-verification.json`](evidence/m9-verification.json) `20/20 PASS`).

### Live Gateway Scaling Across `1 → 8` Active Modules

| Modules | Summary Cold p95 | Summary Warm p95 | 3-Call Slider Cold p95 | 3-Call Slider Warm p50 | 3-Call Slider Warm p95 | 3-Call Warm p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | `74.2 ms` | `42.7 ms` | `108.5 ms` | `63.6 ms` | `84.7 ms` | `113.1 ms` |
| 2 | `74.8 ms` | `62.8 ms` | `112.3 ms` | `64.7 ms` | `110.8 ms` | `117.1 ms` |
| 4 | `134.9 ms` | `107.9 ms` | `181.6 ms` | `103.1 ms` | `148.2 ms` | `154.1 ms` |
| 6 | `229.5 ms` | `122.3 ms` | `280.7 ms` | `128.6 ms` | `181.8 ms` | `197.4 ms` |
| 8 | `272.0 ms` | **`168.9 ms`** | `316.2 ms` | `139.7 ms` | `232.3 ms` | `319.8 ms` |

- **4-View Market Intelligence Terminal Scrubber** (`flow` + `candles` + `news` + `treemap`, `n = 25` warm): **`p50 = 73.9 ms / p95 = 132.3 ms / p99 = 144.0 ms`** (budget `< 300 ms`).

### M11.5 Follow-Up Read-Path Acceleration & Single-Flight Caching (`docs/evidence/m11_5-verification.json`) `[MEAS]`

Adding result memoization in `CompareEngine` (`_summary_cache` / `_validation_cache` keyed by `(run_id, len(ledger.entries(mid)))` + query params), single-flight `threading.Event` coalescing in `_m10_snap_cache`, vectorized candle timestamps, exact-`as_of` memoization in `/v1/overview/regime` & `/v1/dsp/indices`, and an in-memory abortable GET cache in `services/ui-workbench/src/api.ts` (wiped immediately on `setAdminToken`) cut warm read-path latencies dramatically:

| Endpoint (via Gateway `:8088`) | M11 Warm p50 / p95 | M11.5 Warm p50 / p95 / p99 | SLA Budget |
|---|---:|---:|---:|
| `GET /v1/compare/summary` (8 modules) | `103.8 / 168.9 ms` | **`16.80 / 22.62 / 61.65 ms`** | `< 200 ms` |
| `GET /v1/compare/validation` (12,870-split PBO) | — | **`19.58 / 22.18 / 22.24 ms`** | `< 200 ms` |
| `GET /v1/overview/regime` | — | **`6.04 / 7.43 / 8.91 ms`** | `< 200 ms` |
| `GET /v1/dsp/indices` | — | **`7.01 / 9.26 / 9.46 ms`** | `< 200 ms` |
| 4-view `/v1/market/*` terminal scrubber | `73.9 / 132.3 ms` | **`56.47 / 83.73 / 104.57 ms`** | `< 300 ms` (`G10`) |

### DuckDB Bitemporal Point-in-Time Query (ZSTD Parquet, `n = 20`)

| Partition Rows | p50 (ms) | p95 (ms) | p99 (ms) |
|---:|---:|---:|---:|
| `10,000` | `14.9` | `23.0` | `61.1` |
| `50,000` | `28.3` | `43.0` | `43.6` |
| `150,000` | `96.2` | `130.3` | `132.5` |
| `500,000` | `314.3` | `465.5` | `466.4` |

---

## 5. Tier 3 — Quant & Causal DSP Compute Kernels `[MEAS]`

Single-thread BLAS (`OMP/OPENBLAS/MKL_NUM_THREADS=1`):

![QSP Quant Kernels & ELK.js Scaling](assets/eval_quant_kernels.png)

| Kernel | Problem Size | p50 (ms) | p95 (ms) | p99 (ms) |
|---|---|---:|---:|---:|
| `engine.run_backtest` + `SquareRootImpact` | `10 × 2,520` | `4.2` | `5.6` | `6.0` |
| `engine.run_backtest` + `SquareRootImpact` | `50 × 2,520` | `12.0` | `14.8` | `14.8` |
| `engine.run_backtest` + `SquareRootImpact` | `200 × 2,520` | `49.6` | `57.6` | `57.8` |
| `engine.run_backtest` + `SquareRootImpact` | `500 × 2,520` | `153.6` | `180.2` | `184.2` |
| Student-$t$ GARCH(1,1) MLE (L-BFGS-B) | `500` bars | `51.7` | `76.2` | `77.8` |
| Vectorized CSCV / PBO | `C(16,8) = 12,870` splits (`1500 × 12`) | **`36.7`** | `50.1` | `73.7` |
| Causal 2-state Kalman (`dsp.kalman_trend`) | `200 × 2,520` | `188.9` | `224.0` | `233.0` |
| Causal IIR Butterworth (`sosfilt`) | `200 × 2,520` | `197.3` | `220.0` | `220.6` |
| Causal MODWT (`db2`, 4 levels) | `200 × 2,520` | `288.2` | `384.0` | `401.9` |
| Marchenko–Pastur RMT Covariance | `200 × 2,520` | `26.2` | `29.5` | `29.7` |

### Five Portfolio Optimizers Scaling (`p50 ms`, `n = 12`)

| Method | `N = 10` | `N = 25` | `N = 50` | `N = 100` |
|---|---:|---:|---:|---:|
| `min_variance` | `2.26 ms` | `2.70 ms` | `6.84 ms` | `14.69 ms` |
| `markowitz` | `2.29 ms` | `1.92 ms` | `8.04 ms` | `23.16 ms` |
| `max_sharpe` | `2.78 ms` | `7.60 ms` | `24.91 ms` | `196.81 ms` |
| `equal_risk_contribution_bounded` (Spinu) | **`0.64 ms`** | **`0.84 ms`** | **`1.37 ms`** | **`3.95 ms`** |
| `black_litterman` | `2.23 ms` | `3.94 ms` | `9.30 ms` | `38.89 ms` |

---

## 6. Tier 4 — Control-Plane, Zero-Trust Hot-Plug & ELK.js Layout `[MEAS]`

- **Gateway `auth_request` overhead (`n = 30`):** viewer token injected **`p50 = 6.65 ms / p95 = 7.87 ms / p99 = 8.16 ms`**; admin Bearer **`p50 = 6.94 ms / p95 = 8.24 ms / p99 = 8.65 ms`**.
- **Hot-plug lifecycle (`news-flow`):** `qsp module add` registered in **`2.45 s`**, graceful `SIGTERM` removal in **`2.91 s`** (`SIGKILL` lease expiry reference `15.6 s` vs. TTL `15 s`, budget `20 s`, from `m2_5-verification.json`).
- **ELK.js Network Map v2 scaling (`0` rule violations, 100% deterministic coordinates):**
  - `4` modules: Physical `46.4 ms` · Logical `48.2 ms`
  - `9` modules: Physical `81.3 ms` · Logical `53.7 ms`
  - `16` modules: Physical `100.5 ms` · Logical `78.8 ms`
  - `25` modules: Physical `205.4 ms` · Logical `47.4 ms`
  - `40` modules: Physical **`297.2 ms`** · Logical **`130.3 ms`**

---

## 7. Tier 5 — Container Resource Footprint & Bundle Budgets `[MEAS]`

- **Running stack (`19` hardened containers):** Total idle **`4.42 GiB`** (`4,529.4 MiB`), peak during `strat-cluster-momentum` run **`4.56 GiB`** (`4,664.9 MiB`) — within the **`5.0 GiB`** budget for full platform + observability + R&D lab + sandbox.
- **By Zero-Trust zone (peak MiB):** `qsp_edge` (`gateway`) `17.1`, `qsp_compute` (core + 6 strategies + 2 meta + universe + observability + UI) `3,718.0`, `qsp_ingest` (`simulator`) `539.4`, `qsp_egress` (`rnd-alpha-lab`) `328.1`, `none` (`rnd-sandbox`) `62.3`.
- **Top memory consumers (idle / peak):** `qsp-strat-cluster-momentum` `642.8 MiB`, `qsp-simulator` `404.6 / 539.4 MiB`, `qsp-strat-garch-breakout` `468.5 MiB`, `qsp-strat-sentiment` `387.7 MiB`, `qsp-portfolio-optimizer` `371.3 MiB`, `qsp-data-hub` `359.8 MiB`, `qsp-rnd-alpha-lab` `328.1 MiB`, `qsp-strat-dsp-kalman` `323.5 MiB`.
- **Frontend production bundles (gzip-9):** Measured directly in `docs/evidence/system_benchmarks.json` (`index-*.js < 266,240 B`, `layout.worker-*.js < 614,400 B`, `stage3d-*.js < 15,360 B`).

---

## 8. Caveats & Honest Notes (WSL2 vs. Native Linux)

- Benchmarks ran on Docker Desktop over WSL2 (`Windows 11 AMD64`). Container loopback HTTP, bind mounts, and ZSTD Parquet I/O carry higher tail jitter (`p99`) than native Linux hosts.
- Under **8 concurrent active modules**, the 3-call serial slider round-trip (`summary + timeseries + correlations`) hit `p95 = 232.3 ms` warm (`316.2 ms` cold), while `/compare/summary` alone stayed **`p95 = 168.9 ms < 200 ms`** (and **`91.6–106.7 ms`** at idle; immediate post-pipeline burst in `verify_m7.py` hit `218.7 ms`, `30/31 PASS`). In the browser, the 3 calls execute concurrently via `Promise.all(...)`, so perceived interactive latency is closer to `max(summary, timeseries, correlations)` (`~169 ms` p95).
- `qsp-simulator` and `qsp-obs-lease-agent` idle/peak samples are point-in-time `docker stats --no-stream` snapshots captured at `0.8 s` cadence during one full-history strategy run.
- Tier 3 `kalman_200x2520`, `iir_sosfilt_200x2520`, `modwt_db2_200x2520`, `backtest_ms`, `garch_mle_500d`, `cscv_12870_splits`, `rmt_cov_200x2520`, and `optimizers_ms` were refreshed via `scripts/run_benchmarks.py --refresh-tier3 --offline-only` after correcting the unit-variance Student-$t$ GARCH(1,1) NLL denominator to `h * (nu - 2.0)` (exact `0.0` parity vs. `scipy.stats.t.logpdf`).

---

## 9. Live Web Reconciliation, `G0–G4` Mutation Campaign & Production Hardening `[LIVE]`/`[CALC]`/`[MEAS]`

### 9.1 Authoritative Live Web Cross-Reconciliation (`docs/evidence/live_data_reconciliation.json`)

Evaluated on frozen online snapshot `af32b64a0d7fbd27be60486a0bbb5216ef8bdde0814b44c9f0617830987d9624` (`9/9` live sources healthy, `train_cutoff_as_of = 2026-03-31`, `0` causality violations, `12/12` authoritative web checks passing across `ecb.europa.eu`, `bundesbank.de`, `mba.tuck.dartmouth.edu`, `justetf.com`, and `finance.yahoo.com`):

| Asset / Benchmark (EUR, Net of Fees & DE Tax) | Pre-Cutoff AT SR | Frozen OOS AT SR | OOS AT CAGR | OOS Max-DD | Pre-Cutoff TO/yr | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `VWCE.DE` *(passive anchor)* | `0.8297` | `1.5497` | `+24.08%` | `−8.55%` | `0.00x` | `CORE_PASSIVE_ANCHOR` |
| `SPY_EUR` *(passive anchor)* | `0.7344` | `1.7049` | `+30.73%` | `−9.81%` | `0.00x` | `CORE_PASSIVE_ANCHOR` |
| `60_40_EUR` *(passive anchor)* | `0.9003` | `1.6282` | `+14.84%` | `−5.03%` | `0.00x` | `CORE_PASSIVE_ANCHOR` |
| `XEON.DE` *(€STR anchor)* | `3.4859` | `3.2079` | `+1.61%` | `−0.40%` | `0.00x` | `CORE_PASSIVE_ANCHOR` |
| `portfolio-optimizer` | `0.2470` | `1.7965` | `+24.11%` | `−6.52%` | `1.04x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `strat-residual-momentum` | `0.5832` | `1.1153` | `+16.75%` | `−7.55%` | `8.31x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `strat-macro-etf-rotator` | `0.5845` | `0.7156` | `+6.69%` | `−5.85%` | `3.81x` | `RECOMMENDED_SHADOW_SLEEVE` |
| `allocator` (`S4`) | `−0.1222` | `0.9953` | `+8.15%` | `−8.89%` | `60.42x` | `DOWNGRADE_WATCH` |
| `strat-cluster-momentum` | `0.8147` | `0.0575` | `−5.04%` | `−32.69%` | `13.10x` | `TRAILS_PASSIVE_BENCHMARK` |
| `strat-garch-breakout` | `−0.8714` | `−2.4586` | `−53.59%` | `−45.49%` | `727.69x` | `TRAILS_PASSIVE_BENCHMARK` |

### 9.2 36-Run `G0–G4` Zero-LLM Structural Mutation Campaign (`docs/evidence/mutation_campaign.json`)

- **Coverage & Hygiene:** `36` deterministic runs (`G1=16, G2=10, G3=7, G4=3`; `us_equities=19, eur_etf_global=9, crypto_24_7=8`), `app_llm_calls = 0`, `app_llm_tokens = 0`.
- **Selection Outcomes:** `11` `CHAMPION_UPGRADE`, `2` `ORTHOGONAL_OFFSPRING`, `23` `REJECTED_MUTANT` (including `3` `fragile_peak` rejects caught by the ±15–20% plateau check).
- **Bailey–López de Prado `N*` Trial Budgets:** `eur_etf_global` `N*=7` (`SE=0.492`), `us_equities` `N*=64` (`SE=0.378`), `crypto_24_7` `N*=2` (`SE=0.896`).
- **Top Frozen OOS EUR Winners (after DE tax):** `M18-G3-XOVER-G2-RESID` (`OOS AT SR = 2.5884`, `CAGR = +29.39%`, `MDD = −4.52%`), `M33-G4-M16-ABLATION` (`OOS AT SR = 2.5483`, `CAGR = +37.48%`, `MDD = −7.36%`), `M30-G3-M29-ABLATION` (`OOS AT SR = 2.0356`, `CAGR = +23.64%`, `MDD = −4.42%`).

### 9.3 Production Hardening Packages A–C (`overnight/carbon-prod`)

- **Causal German FIFO Tax-Lot Engine (`qsp_core.tax_de.simulate_fifo_tax_lots_de`):** Exact `EStG §20 Abs. 4` FIFO lot matching, asymmetric `Aktienverlusttopf` vs. `Sonstiger Verlusttopf` pools (`EStG §20 Abs. 6`), `InvStG §20` `Teilfreistellung`, annual `1,000 €` `Sparer-Pauschbetrag` reset, and `InvStG §18/§19` `Vorabpauschale` basis step-up.
- **Strategy & `S4` Champion Upgrades:** Pre-cutoff `M28–M30` FRED short-rate/vol-ratio regime gate + asymmetric deadband (`0.012 / 0.022`) in `strat-residual-momentum`; `M10` `laplacian_weight=0.0` + `1.4×` partial-trim hysteresis in `strat-dsp-kalman`; causal `max_constituent_turnover_ann = 120.0x/yr` viability gate in hardened `allocator` (`S4`).
- **Data-Quality Guardian & Expanded UCITS Catalog:** `qsp_core.data_quality.audit_market_data_quality` (`/api/data/v1/ops/data-quality`) detects calendar-aware staleness, unadjusted split cliffs (`>35%`), and `GBp`/`GBP` minor-unit jumps causally; Yahoo global default start widened to `2015-01-01` with 5 ISO-6166-verified Xetra UCITS ETFs (`EUNH.DE`, `IBCI.DE`, `EXSA.DE`, `IS3Q.DE`, `XDEB.DE`).
- **CI Hardening:** `.github/workflows/ci.yml` now enforces `stage3d < 15,360 B` gzip-9 alongside `main < 266,240 B` and `layout.worker < 614,400 B`, triggers on `overnight/**`, and verifies zero UTF-8 BOM, zero home paths, and zero `user_real_portfolio` references across `docs/evidence/*.json`.
- **5-Hour Live Production Soak & UI Polish (`[MEAS]`):** `34` running containers (incl. `rnd-alpha-lab` & `rnd-sandbox`), **`4.233 GiB / 5.000 GiB` RAM** after 5 h soak (`0` restarts, `0` OOMs, `26/26` green isolation probes), `6`-method optimizer (`HRP` + `25%` cap + `0%` `Multi-Sector` look-through + dual loss pools), `24h` immutable DQ cache (`197–678 ms` warm), `309/309` unit tests passing, and live `dist/` gzip-9 bundles (`main 220,473 B`, `layout.worker 450,160 B`, `stage3d 6,018 B`, `settings 7,665 B`, `portfolio 14,221 B`).
