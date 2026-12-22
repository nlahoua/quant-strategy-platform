# Memo: `binance`, crypto bars and funding (v0.1.0)

**Purpose:** real crypto prices and perpetual funding for the strategies that the simulator calibrates
(`strat-garch-breakout`, `strat-trend-carry`). Routed in `hybrid` mode by `[data.routing]` in `qsp.toml`.

| Capability | Endpoint | event_time | knowledge_time |
|---|---|---|---|
| `crypto.spot.ohlcv` | spot klines (`data-api.binance.vision`, failover to `api.binance.com` on `5xx`/transport errors) | bar close | bar close (exchange data is known when the bar closes) |
| `crypto.perp.funding` | USDⓈ-M futures funding rate history | settlement time (floored to the second) | settlement time |

## Behaviour

- **Closed bars only:** the running bar is dropped.
- **Incremental:** asks the data-hub for its coverage per symbol and pages forward from the last close.
  The first backfill (2 symbols, 5-minute bars since 2025-01-01) takes about three minutes; a refresh takes
  seconds.
- **Settings (`.env`):** `QSP_BINANCE_SYMBOLS` (default `BTCUSDT,ETHUSDT`), `QSP_BINANCE_START` (`2025-01-01`),
  `QSP_BINANCE_INTERVAL` (`5m`).
- **Politeness:** generic User-Agent `quant-strategy-platform/<version> (research software)`, followed by
  `QSP_HTTP_CONTACT` only if you set it in `.env`; retries with backoff on transport errors, `429` and `5xx`;
  `Retry-After` honoured. One request per 0.25 s per host.

## Isolation

`qsp_ingest` + `qsp_egress` only (gate E of `scripts/verify_m2.py`). It reaches the internet and the data-hub's
ingest listener; it cannot reach a strategy, the compute listener, the gateway or (with `enable_icc=false` on
`qsp_egress`) another online source.

## Fixtures

`tests/fixtures/` holds synthetic responses in the provider's format, not recorded third-party data. Live data
stays in the data-hub volume and in git-ignored snapshot bundles (`.qsp/snapshots/`).
