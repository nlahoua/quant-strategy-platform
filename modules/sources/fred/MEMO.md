# Memo: `fred`, US risk-free rate (v0.1.0)

**Purpose:** the risk-free rate for Sharpe ratios, carry and the compare engine (which prefers `DTB3` and falls
back to `TBILL13W`).

| Series | Provider | event_time | knowledge_time |
|---|---|---|---|
| `DTB3` (3-month T-bill, secondary market) | FRED API; needs `FRED_API_KEY` | observation date | date + 1 day |
| `TBILL13W` (13-week bill, bank discount) | US Treasury daily bill rates CSV; no key | observation date | date + 1 day |

Values are decimals. Without a key the module uses the Treasury series: FRED's keyless CSV endpoint
(`fredgraph.csv`) refuses automated clients.

## Key handling

`FRED_API_KEY` goes into `.env` (never `qsp.toml`). The CLI hands it to the container as a Docker secret
(`/run/secrets/fred_api_key`); it never appears in an image, a log, a metric or `qsp doctor` (which only says
which series is in use).

## Behaviour

- **Incremental:** fetches from the last covered day minus 10 days, so late corrections arrive as revisions.
- **Settings (`.env`):** `QSP_RATES_START` (`2015-01-01`).
- **Politeness:** generic User-Agent `quant-strategy-platform/<version> (research software)`, followed by
  `QSP_HTTP_CONTACT` only if you set it in `.env`; retries with backoff on transport errors, `429` and `5xx`;
  `Retry-After` honoured.

## Isolation

`qsp_ingest` + `qsp_egress` only (gate E of `scripts/verify_m2.py`). It reaches the internet and the data-hub's
ingest listener; it cannot reach a strategy, the compute listener, the gateway or (with `enable_icc=false` on
`qsp_egress`) another online source.

## Fixtures

`tests/fixtures/` holds synthetic responses in the provider's format, not recorded third-party data. Live data
stays in the data-hub volume and in git-ignored snapshot bundles (`.qsp/snapshots/`).
