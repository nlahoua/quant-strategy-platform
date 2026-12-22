# ADR 0006: Bitemporal data contracts; `as_of` is mandatory

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

Look-ahead bias rarely comes from an obvious `shift(-1)`. It comes from **revised data**: a macro print,
a corrected bar or a restated fundamental. A backtest that reads today's table sees values that nobody
knew at the time.

## Decision

- Every row carries `event_time` (what it describes) and `knowledge_time` (when it became known).
  Revisions are new rows; nothing is overwritten.
- **Every read needs `as_of`.** The data-hub answers `400` without it and filters
  `knowledge_time ≤ as_of AND event_time ≤ as_of` in SQL (barrier 1).
- Strategies receive a `PointInTimeView`. It raises `LookAheadError` for any access beyond `as_of`
  (barrier 2). Its vintages:
  - `first_release`, for signals;
  - `latest`, for P&L;
  - `panel_as_of(t)`, the exact vintage at time *t*, for periodic refits.
- Snapshots are content-addressed: SHA-256 per partition, Merkle root over the capabilities and the mode.

## Consequences

- Gate G3 shows the injected SIMBTC revision: the first print at `as_of = T1`, the correction at
  `as_of = T2`, invisible before the event.
- A perturbation test per strategy (`tests/unit/test_bitemporal.py`) proves causality mechanically.
- Storage grows with every revision. That is acceptable at research scale, and partitions are
  deduplicated by content hash.

## Amendment (M2): live data

Live sources follow fixed stamping rules, implemented once in `qsp_core.ingest` and declared per capability
in Data Contract v1:

- **`knowledge_time = min(event_time + publication lag, fetched_at)`**, never before `event_time`. The lag is
  the provider's documented or observed delay: none for exchange bars (known at bar close), one day for US
  Treasury and FRED rates, 36 hours for Wikimedia pageviews, 60 days capped at the vintage date (`Last-Modified`)
  for the Kenneth French library. Daily equity bars are stamped at the session close (21:00 UTC); later changes
  to adjusted closes (dividends, splits) arrive as revisions. Point-in-time universe membership takes the Wikipedia revision timestamp in which it appeared.
- **A bar exists only once its period has closed.** Sources drop the running bar; strategies drop resampled
  bins whose right edge lies beyond the last observation. Without this, a refresh during the day produced a
  daily return dated after `as_of`, which the result store rightly rejected.
- **Append sessions with change detection.** A re-fetch of rows already stored is compared per key and
  `event_time` against the latest known version. Equal values (`np.isclose`, relative tolerance per capability:
  `1e-9`, `1e-6` for `equities.us.ohlcv` whose adjusted closes jitter in the 7th digit between requests) are
  dropped. Changed values become revisions with `knowledge_time` = first seen, strictly after the superseded
  version. Replace sessions remain for the deterministic simulator.
- **Quarantine.** Rows that break a contract rule never reach a snapshot. The rules: nulls, knowledge before
  the event, duplicate keys, non-monotonic knowledge per key; plus value rules per capability (bars outside
  their body or with non-positive prices, funding beyond ±1 % per period, rates outside −5 %…25 %, an empty
  index id, factor returns beyond ±50 % a day, negative pageviews). They are stored with
  their reason and exposed through `GET /v1/quarantine` and `qsp quarantine`; the snapshot manifest counts them.

