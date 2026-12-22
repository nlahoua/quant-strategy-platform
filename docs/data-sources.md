# Data Sources & Bitemporal Data Contract v1.1

Every dataset entering QSP passes edge validation (`libs/qsp_core/src/qsp_core/quality.py`) into content-addressed Parquet partitions managed exclusively by `data-hub`. Rows violating schema, range, monotonicity, duplicate, or causality rules are diverted to the quarantine store with explicit reasons and counted in snapshot manifests.

## Capability Catalog (Data Contract v1.1)

| Capability | Primary Key / Partition | `event_time` | `knowledge_time` Rule | Online Source | Simulator |
|---|---|---|---|---|---|
| `crypto.spot.ohlcv` | `symbol` | Bar close | `>= event_time` (closed bars only) | `binance` | Yes (M0) |
| `crypto.perp.funding` | `symbol` | Settlement time | `>= event_time` | `binance` | Yes (M0) |
| `macro.us.rates` | `symbol` | Observation date | Next-day release (`>= event_time`) | `fred` (`DTB3` / `TBILL13W`) | Yes (M0) |
| `equities.us.ohlcv` | `symbol` | Session date | `>= event_time` (splits/dividends = revisions) | `yahoo` | Yes (M4) |
| `equities.us.universe` | `symbol` | Effective date | Revision timestamp (`>= event_time`) | `wikipedia` | Yes (M4) |
| `equities.us.factors` | `factor` | Period end | Publication lag (`+60d` sim / vintage online) | `kenneth-french` | Yes (M4) |
| `alt.attention.pageviews` | `symbol` | Day | `+36h` publication lag | `wikipedia` | Yes (M5) |
| `equities.global.ohlcv` | `symbol` | Session close (21:00Z) | `>= event_time` | `yahoo` | Yes (M8) |
| `fx.eur.reference` | `symbol` | Date | ECB publication (~15:00–16:00 CET) | `ecb` | Yes (M8) |
| `macro.eu.rates` | `symbol` | Date | Next-day release (€STR `+1d`) | `ecb` | Yes (M8) |
| `etf.holdings` | `(symbol, holding_symbol)` | As-of date | `>= event_time` | `etf-holdings` | Yes (M8, 87% overlap) |
| `instruments.reference` | `symbol` | Reference date | `>= event_time` | `reference-data` | Yes (M8) |
| `market.intraday.ohlcv` | `symbol` · partition `asset_class` | Bar close | **Strict:** `knowledge_time > event_time` | `binance` (`crypto`), `yahoo` (`equity`/`etf`) | Yes (M10) |
| `market.flow.aggregates` | `(symbol, method)` · partition `asset_class` | Bucket close | **Strict:** `knowledge_time > event_time` | `binance` (`measured`), `yahoo` (`estimated` BVC) | Yes (M10) |
| `market.news.events` | `news_id` | Publisher timestamp | First-seen UTC (`>= event_time`) | `news-flow` | Yes (M10) |
| `portfolio.holdings` | `(portfolio_id, symbol)` | Valuation date | Baseline = `event_time`; re-imports = wall clock | `qsp portfolio import` | `demo_portfolio.toml` |
| `universe.active_basket` | `symbol` | Change timestamp | Change timestamp | `universe-selector` | — |
| `portfolio.approved_orders` | `(approval_id, symbol)` | Approval date | `max(now, event_time)` | `qsp portfolio approve` | — |
| `strategy.returns` / `signals` | `(module_id, ts)` | Bar close | Commit time | Strategy modules | — |
| `portfolio.target_weights` | `(module_id, ts)` | Rebalance close | Commit time | `allocator` / `portfolio-optimizer` | — |
| `rnd.trials` | `(experiment_id, attempt)` | Evaluation time | Commit time | `rnd-alpha-lab` | `mock://` |

## Online Sources, Egress Allowlists & Zero-Key Fallbacks

All modules attached to `qsp_egress` declare `egress.allow` (Contract `1.2`). `HttpFetcher` enforces the allowlist per hop including redirects.

| Source | Zones | Declared `egress.allow` | Zero-Key Behavior |
|---|---|---|---|
| `binance` | `qsp_ingest`, `qsp_egress` | `api.binance.com`, `fapi.binance.com` | Works keyless (public market data) |
| `yahoo` | `qsp_ingest`, `qsp_egress` | `query1.finance.yahoo.com`, `query2.finance.yahoo.com` | Works keyless (fallback fixtures in CI) |
| `kenneth-french` | `qsp_ingest`, `qsp_egress` | `mba.tuck.dartmouth.edu` | Works keyless |
| `fred` | `qsp_ingest`, `qsp_egress` | `api.stlouisfed.org`, `fred.stlouisfed.org`, `home.treasury.gov` | Falls back from `DTB3` to US Treasury `TBILL13W` when `FRED_API_KEY` is unset |
| `wikipedia` | `qsp_ingest`, `qsp_egress` | `en.wikipedia.org`, `wikimedia.org` | Skips live refresh cleanly when `QSP_HTTP_CONTACT` is unset |
| `ecb` | `qsp_ingest`, `qsp_egress` | `data-api.ecb.europa.eu`, `www.ecb.europa.eu` | Works keyless |
| `etf-holdings` | `qsp_ingest`, `qsp_egress` | `www.ishares.com`, `www.vanguard.com` | Deterministic fallback fixture when remote fetch is unavailable |
| `reference-data` | `qsp_ingest` only | none | Curated offline metadata |
| `news-flow` | `qsp_ingest`, `qsp_egress` | `feeds.finance.yahoo.com`, `www.coindesk.com`, `www.sec.gov` | Skips SEC EDGAR cleanly without `QSP_HTTP_CONTACT`; deterministic CPU scorer (`qsp-finlex-vader` `1.0.0`) |

## Nullable Columns & Flow Method Honesty

- `trade_count` and `taker_buy_notional` are declared in `NULLABLE_COLUMNS`. Sources that do not publish them (`yahoo`) store explicit `null` — the workbench renders `—`, never `0`.
- Every row in `market.flow.aggregates` labels its estimation method: `measured` (Binance taker-buy flag), `estimated` (causal Student-$t$ BVC, Easley et al. 2012), `options_premium`, or `simulated`.

## Third-Party Terms & Repository Hygiene

No third-party raw market data are committed to this repository. Downloaded snapshots reside solely inside the local `qsp_datastore` Docker volume and git-ignored `.qsp/snapshots/` replay bundles. `news-flow` stores headlines, feed summaries, links, timestamps, tickers, topics, and lexicon sentiment scores only — never full article bodies. Private user portfolios (`config/portfolios/user_*.toml`) are excluded from Git, Docker contexts, images, logs, and telemetry (ADR 0021).
