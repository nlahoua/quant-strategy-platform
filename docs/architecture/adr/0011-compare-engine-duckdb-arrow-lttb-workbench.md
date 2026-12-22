# ADR 0011 — Compare Engine (DuckDB + Arrow + LTTB) and Workbench Chart Stack

- **Status:** Accepted
- **Date:** 2026-12-19
- **Context:** `PLAN.md` §3.8, §3.16, §3.17

## Decision

The `data-hub` embeds an in-process DuckDB `CompareEngine` operating over write-once Parquet results and Apache Arrow IPC frames. Immutable NumPy frame caches (`_returns_raw_cache`, `_trials_raw_cache`, `_trials_sparse_cache`, `_trials_base_cache`, FIFO-bounded) keep cost, risk-scale, AUM, and `as_of` slider updates strictly in memory without re-scanning Parquet. Curves are downsampled with LTTB before shipping to Preact + uPlot (curves), ECharts (heatmaps/treemaps/DSP), TradingView Lightweight Charts (intraday candles, Apache-2.0), and ELK.js in a Web Worker (network map, EPL-2.0).

## Consequences

- Interactive workbench latency stays below `200 ms` (slider) and `300 ms` (4-view terminal) on local Docker stacks.
- Heavy tabs and libraries (`katex`, `terminal`, `dsp-lab`, `portfolio`, `overview`, `drawer`, `benchmarks`) are code-split to keep the initial `index` bundle `< 260 KiB` gzip.
