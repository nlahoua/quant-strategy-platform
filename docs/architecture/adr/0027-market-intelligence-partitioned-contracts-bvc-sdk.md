# ADR 0027 — Market Intelligence: Partitioned Contracts, Causal BVC Flow, News & `qsp_sdk`

- **Status:** Accepted (Milestone M10, Gate G10)
- **Date:** 2026-12-20
- **Context:** `PLAN.md` §3.16, E17, E21, M10

## Decision

Data Contract `1.1` adds partitioned intraday capabilities (`market.intraday.ohlcv`, `market.flow.aggregates` partitioned by `asset_class`), `market.news.events` (Parquet-compliant `element` list field for identical in-memory/on-disk Merkle hashes), and `portfolio.approved_orders`. Intraday bars and flow enforce strict lag (`knowledge_time > event_time`, else quarantined as `knowledge_not_after_bar_close`). Flow rows explicitly label estimation method (`measured`, `estimated` causal Student-$t$ BVC per Easley et al. 2012, `options_premium`, `simulated`) and leave unknown `trade_count`/`taker_buy_notional` strictly `null` (never `0`). `GET /v1/context` + SSE `context_changed` acts as the single source of truth for workbench mode badges and provenance footers. `libs/qsp_sdk` exposes a read-only `QspClient` enforcing mandatory `as_of`.

## Consequences

- `binance` (`crypto`, measured taker flow) and `yahoo` (`equity`/`etf`, estimated BVC flow) coexist cleanly without writer conflict.
- The 4-view lazy-loaded `#/terminal` stays causally synchronized below the `300 ms` p95 scrubber budget.
