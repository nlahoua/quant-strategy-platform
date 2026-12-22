# Memo: `__MODULE_ID__` (v0.1.0)

**Purpose:** what this source delivers and why the platform needs it.

| Capability | Provider | event_time | knowledge_time (publication lag) |
|---|---|---|---|
| `macro.us.rates` (series `TBILL4W`) | US Treasury daily bill rates | observation date | date + 1 day |

## Behaviour

- **Incremental:** asks the data-hub for its coverage, fetches from the last covered day minus 10 days.
- **Politeness:** one request per 0.5 s per host, retries with backoff, `Retry-After` honoured, generic User-Agent
  (plus `QSP_HTTP_CONTACT` if set).
- **Isolation:** `qsp_ingest` + `qsp_egress` only. It reaches the internet and the data-hub's ingest listener,
  never a strategy, the compute listener or another online source.

## Fixtures

`tests/fixtures/` holds synthetic responses in the provider's format, not recorded third-party data.
