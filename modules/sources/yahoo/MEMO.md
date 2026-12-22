# Memo: `yahoo`, US equity and ETF daily bars (v0.1.0)

**Purpose:** daily bars with adjusted closes for the course strategies from M4 on (equal-weight universe,
momentum, factor regressions) and for the ETF universe of M8.

| Capability | Endpoint | event_time | knowledge_time |
|---|---|---|---|
| `equities.us.ohlcv` | chart API v8, daily, `adj_close` from the adjustment series | session date 21:00 UTC (upper bound of the NYSE close) | same; later changes to `adj_close` (dividends, splits) arrive as revisions |

## Behaviour

- **Closed sessions only:** the running session and rows without a close are dropped.
- **Full history per refresh:** every dividend or split changes adjusted closes retroactively, so every refresh
  fetches the whole history per symbol (one request each). The data-hub drops unchanged rows (relative tolerance `1e-6`:
  adjusted closes jitter in the 7th digit between requests) and stores real changes as revisions.
- **Per-symbol failures** are tolerated and counted; one delisted ticker does not stop the refresh.
- **Settings (`.env`):** `QSP_YAHOO_SYMBOLS` (15 ETFs and large caps by default), `QSP_YAHOO_START`
  (`2015-01-01`).
- **Politeness:** generic User-Agent `quant-strategy-platform/<version> (research software)`, followed by
  `QSP_HTTP_CONTACT` only if you set it in `.env`; retries with backoff on transport errors, `429` and `5xx`;
  `Retry-After` honoured. One request per second.

## Terms

Yahoo's data is for personal research. The repository contains no Yahoo data; snapshot bundles stay local.

## Isolation

`qsp_ingest` + `qsp_egress` only (gate E of `scripts/verify_m2.py`). It reaches the internet and the data-hub's
ingest listener; it cannot reach a strategy, the compute listener, the gateway or (with `enable_icc=false` on
`qsp_egress`) another online source.

## Fixtures

`tests/fixtures/` holds synthetic responses in the provider's format, not recorded third-party data. Live data
stays in the data-hub volume and in git-ignored snapshot bundles (`.qsp/snapshots/`).
