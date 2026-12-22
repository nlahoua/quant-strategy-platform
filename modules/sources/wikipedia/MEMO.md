# Memo: `wikipedia`, point-in-time S&P 500 universe and attention (v0.1.0)

**Purpose:** a survivorship-aware universe for the course's equal-weight and momentum strategies, and
pageviews as an attention signal (the alternative-data strategy of the plan).

| Capability | Endpoint | event_time | knowledge_time |
|---|---|---|---|
| `equities.us.universe` | MediaWiki revisions API, page "List of S&P 500 companies" | addition: the listed "Date added" when newer than the symbol's last event, else the revision time; removal: the first revision without the symbol | the revision in which the change appeared (never before the event) |
| `alt.attention.pageviews` | Wikimedia REST pageviews, daily per article | day 00:00 UTC | day + 36 hours |

## Behaviour

- **Universe from revisions:** one revision per month since `QSP_WIKIPEDIA_UNIVERSE_START` plus the current one.
  The constituents table is parsed by its header (symbol templates, links and footnotes stripped). A revision
  with an implausible member count (outside 450–520, e.g. a vandalised or half-edited table) is skipped.
- **Pageviews** for `QSP_WIKIPEDIA_SYMBOLS` (10 large caps by default) since `QSP_WIKIPEDIA_PAGEVIEWS_START`;
  a `404` (no data yet) is an empty result, not an error.
- **Contact required:** Wikimedia's User-Agent policy asks automated clients for contact information and answers
  `403` without it. The module therefore **refuses to start a refresh without `QSP_HTTP_CONTACT`** in `.env`
  (a URL or address of your choice). The rest of the platform runs without it; the scheduler reports the
  refresh as failed and continues.
- **Politeness:** one request per second to `en.wikipedia.org`, one per 0.5 s to `wikimedia.org`; `429` with
  `Retry-After` is honoured.

## Attribution

Membership is derived from Wikipedia (CC BY-SA 4.0); pageviews from the Wikimedia Analytics API (CC0).

## Isolation

`qsp_ingest` + `qsp_egress` only (gate E of `scripts/verify_m2.py`). It reaches the internet and the data-hub's
ingest listener; it cannot reach a strategy, the compute listener, the gateway or (with `enable_icc=false` on
`qsp_egress`) another online source.

## Fixtures

`tests/fixtures/` holds synthetic responses in the provider's format, not recorded third-party data. Live data
stays in the data-hub volume and in git-ignored snapshot bundles (`.qsp/snapshots/`).
