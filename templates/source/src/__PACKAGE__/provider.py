"""Provider adapter of __MODULE_ID__: fetch + parse, nothing else (pure apart from the injected fetcher).

The example reads the US Treasury's daily 4-week bill rate into ``macro.us.rates`` as series ``TBILL4W``.
Replace it with your provider: return a frame with exactly the columns of your capability's contract schema
(``qsp_core.contract.CAPABILITY_SPECS``), ``event_time`` and ``knowledge_time`` in UTC.

Checklist (Data Contract v1):
* ``event_time``: what the row describes (bar close, observation date, ...) – see the capability spec.
* ``knowledge_time``: when the value became public. Backfill: ``stamp_knowledge(event_time, lag, fetched_at)``
  with the provider's documented publication lag. Never before ``event_time``.
* units as the contract says (decimals, not percent); unfinished periods (the running bar/day) are dropped.
* corrections need no special handling: push what the provider says, the data-hub stamps changes as revisions.
"""

from __future__ import annotations

import io

import pandas as pd
from qsp_core.ingest import HttpFetcher, stamp_knowledge

URL = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
SERIES, COLUMN = "TBILL4W", "4 WEEKS BANK DISCOUNT"
CAPABILITY = "macro.us.rates"
PUBLICATION_LAG = pd.Timedelta(days=1)


def fetch(f: HttpFetcher, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for year in range(start.year, now.year + 1):
        text = f.get(URL.format(year=year), {"type": "daily_treasury_bill_rates", "_format": "csv"}).text
        if text.strip():
            raw = pd.read_csv(io.StringIO(text))
            frames.append(
                pd.DataFrame(
                    {
                        "event_time": pd.to_datetime(raw["Date"], format="%m/%d/%Y", utc=True),
                        "value": pd.to_numeric(raw[COLUMN], errors="coerce") / 100.0,
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=["symbol", "event_time", "knowledge_time", "value"])
    df = pd.concat(frames, ignore_index=True).dropna().drop_duplicates("event_time")
    df = df[df["event_time"] >= start]
    df["symbol"] = SERIES
    df["knowledge_time"] = stamp_knowledge(df["event_time"], PUBLICATION_LAG, now)
    return df[["symbol", "event_time", "knowledge_time", "value"]].sort_values("event_time").reset_index(drop=True)
