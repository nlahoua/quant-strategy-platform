# Changelog

All notable milestone releases of `quant-strategy-platform` (QSP). Empirical benchmarks and live market reconciliation live in [`docs/evaluation.md`](docs/evaluation.md); machine-readable evidence lives in [`docs/evidence/`](docs/evidence/).

## [1.0.0] — Public Flagship Release (2026-12-22)
- **Live Web Cross-Reconciliation & Strategy Research:** Verified `9/9` live data sources (`12/12` web checks PASS across `ecb.europa.eu`, `bundesbank.de`, `mba.tuck.dartmouth.edu`, `justetf.com`, and `finance.yahoo.com`), added `strat-macro-etf-rotator`, `strat-residual-momentum`, and `strat-dsp-supersmoother` (`10` hardened strategies total), and recorded honest Frozen OOS EUR results vs. passive anchors.
- **Zero-LLM `G0–G4` Structural Mutation Engine:** Added `qsp_core.mutations` (6 deterministic structural operators + causal crossover, ±15–20% plateau stress check, 2-path classifier) and executed 36 asset-matched pre-cutoff mutations (`11` upgrades, `2` offspring, `23` rejected).
- **German InvStG FIFO Tax & Risk Hardening (`M11.65`–`M11.10`):** Added `#/settings` masked key vault & EUR/USD token-cost cockpit, `qsp_core.tax_de.simulate_fifo_tax_lots_de` (FIFO matching, dual loss pools, `Vorabpauschale` basis step-up), `risk-gatekeeper` + zero-script HTML dossier, FF5+Mom HAC attribution, `strat-stat-arb`, `qsp_core.data_quality` calendar/split guardian, `qsp daily-run`, and Stage-2 egress proxy.
- **Production Soak & Full-Element Browser Verification:** Added 6th optimizer **`HRP (Hierarchical)`**, `25%` single-position cap, `0%` unresolved `Multi-Sector` look-through, `24h` immutable DQ cache (`197–907 ms` warm), responsive `375×812` mobile/tablet parity (`28/28` viewport×route checks, `0` console/HTTP/KaTeX errors), and `34` hardened containers at `4.23–4.66 GiB < 5.0 GiB` RAM.

## [0.11.0] — M11 (2026-12-21)
- Added 5-tier whole-system performance benchmark suite (`scripts/run_benchmarks.py` → `docs/evidence/system_benchmarks.json`) and full-size DSR null-model calibration (`n=2,000`).
- Added offline-reproducible 300-DPI Matplotlib evaluation plots (`scripts/generate_eval_charts.py` → `docs/assets/eval_*.png`) and showcase walkthrough GIF (`docs/media/qsp-walkthrough.gif`).
- Added lazy-loaded **System Performance Benchmarks** view (`#/benchmarks`, sub-view of `#/map`) and `GET`/`POST /v1/benchmarks/system`.
- Optimized `TrialLedger` (`mtime`/`size` cache), `Store.runs()` (`envelope.json` cache), and `CompareEngine` FIFO cache eviction.
- Completed ADR catalog (`0001`–`0027`), `docs/evaluation.md`, `docs/data-sources.md`, `docs/ACCEPTANCE.md`, `LICENSE`, `CONTRIBUTING.md`, and `nlahoua`-standard `README.md`.

## [0.10.0] — M10 / Gate G10 (2026-12-20)
- Data Contract v1.1 with partitioned `market.intraday.ohlcv`, `market.flow.aggregates`, `market.news.events`, `portfolio.approved_orders`, and strict `knowledge_time > event_time` lag quarantine.
- Added `modules/sources/news-flow` (FinLex-VADER CPU sentiment), extended `binance` (measured taker flow) and `yahoo` (causal BVC flow, nullable `trade_count`), `libs/qsp_sdk`, and hardened `research` profile.
- Added authoritative `GET /v1/context` + SSE `context_changed`, 4 causal `/v1/market/*` endpoints (`p95 < 130 ms` warm), lazy `#/terminal` 4-view Market Intelligence UI, and `#/research` `Tutorial vs. Hardened` view.

## [0.9.0] — M9 / Gate G6 (2026-12-20)
- Added autonomous R&D module `rnd-alpha-lab` and networkless `qsp-rnd-sandbox` (`network_mode: none`), AST whitelist, 9-candidate mock/Red-Team catalog, server-enforced hold-out barrier (`403 holdout_protected`), `rnd.trials` ledger accounting, `qsp module promote`, and Grafana `qsp-rnd` dashboard.

## [0.8.6] — M8.6 / Gate G14 (2026-12-20)
- Added causal DSP & Graph-SP library (`qsp_core.dsp`: Kalman, `sosfilt`, MODWT, Welch-PSD/entropy, CUSUM, MST Laplacian), SPD Marchenko–Pastur RMT covariance, `strat-dsp-kalman` (6th `allocator` constituent), `GET /v1/dsp/indices`, benchmark overlays, and lazy `dsp-lab.tsx`.

## [0.8.5] — M8.5 / Gate G13 (2026-12-20)
- Upgraded workbench to 6-tab spatial glass UI with `#/` Executive Bento Overview Cockpit, lazy `stage3d.ts` Canvas-2D 3D stage (`2.7 KiB` gzip), `GET /v1/overview/regime`, `last_risk_contributions`, Guided Proof presets, and isometric `#/map` toggle.

## [0.8.0] — M8 / Gate G9 (2026-12-20)
- Contract `1.3` (`kind: universe`), `universe-selector`, `portfolio-optimizer` (5 optimizers + discrete EUR fee/delta rules), `ecb`/`etf-holdings`/`reference-data` sources, `demo_portfolio.toml`, and Privacy Invariant 13 read isolation.

## [0.7.0] — M7 (2026-12-20)
- Meta-module `allocator` (Inv-Vol, Spinu ERC, López de Prado HRP), causal `GET /v1/datasets/strategy.returns`, and 2-stage acyclic DAG scheduling.

## [0.6.0] — M6 (2026-12-20)
- Course strategy S3 `strat-garch-intraday` with `garch-regimes` validation dataset, 5-stage waterfall, QLIKE/MZ-$R^2$/DM diagnostics, and `CompareEngine` O(N) sparse acceleration.

## [0.5.5] — M5.5 / Gate G12 (2026-12-20)
- Dual-layer LaTeX/KaTeX math specs & archetype KPIs, lazy Strategy Deep-Dive Drawer, `Data Health` tab, RAM-only Operator Unlock, and S&P 500 online path.

## [0.5.0] — M5 (2026-12-20)
- Course strategy S2 `strat-sentiment` on synthetic pageviews (36 h lag), IC/decay/quintile diagnostics, and honest 11-month course-window analysis.

## [0.4.0] — M4 (2026-12-20)
- Course strategy S1 `strat-cluster-momentum` on synthetic SIM200 equity index with point-in-time membership, delistings, mixed-calendar compounding, and FF5 + MOM factor attribution.

## [0.3.0] — M3 (2026-12-20)
- Vectorized backtest engine (`<= 1e-12` parity), `SquareRootImpact`, 40-KPI scorecard (`<= 2e-15` vs `quantstats`), CSCV/PBO (12,870 splits), hash-chained `TrialLedger`, and CSP `default-src 'none'` HTML tearsheets.

## [0.2.5] — M2.5 / Gate G11 (2026-12-20)
- Network Map v2 (ELK.js Web Worker, 500 random topologies property-tested), lease-only ingest control-plane listener, and SDK egress allowlist (Contract `1.2`).

## [0.2.0] — M2 (2026-12-20)
- Data Contract v1, 5 online sources (`binance`, `yahoo`, `kenneth-french`, `fred`, `wikipedia`), quarantine path, hybrid routing, and verified replay bundles.

## [0.1.0] — M1 / Gates H, G7, G8 (2026-12-19)
- Contract `1.1` topology metadata, conformance suite, token-required reads, egress ICC isolation, live socketless network map, `grafana-observability` module, and GitHub Actions CI workflow.

## [0.0.1] — M0 / Gates G1–G5 (2026-12-19)
- Microkernel core, zero-trust Docker networks, zero-socket TTL-lease registry, bitemporal `data-hub`, `compare-engine`, simulator, 2 demo strategies, `qsp` CLI, and initial workbench.
