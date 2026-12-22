"""US risk-free rate: FRED (series DTB3, needs a free API key) or the US Treasury's daily bill rates (no key).

Both are the 3-month (13-week) Treasury bill on a discount basis; FRED's DTB3 is the H.15 secondary-market
series, the Treasury publishes closing bid quotes. They are stored as distinct series (``DTB3`` and
``TBILL13W``); the compare-engine prefers DTB3 and falls back to TBILL13W. Values are annualised decimals.
A rate for day D is known from D + 1 day (publication lag of H.15 and of the Treasury's evening update).
"""

from __future__ import annotations

import io

import pandas as pd
from qsp_core.ingest import HttpFetcher, stamp_knowledge

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"
TREASURY_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{year}/all"
)
TREASURY_COLUMN = "13 WEEKS BANK DISCOUNT"
PUBLICATION_LAG = pd.Timedelta(days=1)
COLUMNS = ["symbol", "event_time", "knowledge_time", "value"]


def _finish(df: pd.DataFrame, symbol: str, now: pd.Timestamp) -> pd.DataFrame:
    df = df.dropna(subset=["value"]).drop_duplicates("event_time", keep="last")
    df["symbol"] = symbol
    df["knowledge_time"] = stamp_knowledge(df["event_time"], PUBLICATION_LAG, now)
    return df[COLUMNS].sort_values("event_time").reset_index(drop=True)


def fred_series(f: HttpFetcher, api_key: str, series: str, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    body = f.json(
        FRED_URL,
        {
            "series_id": series,
            "api_key": api_key,  # sent as a query parameter (FRED's API); never logged: errors name host + path only
            "file_type": "json",
            "observation_start": start.strftime("%Y-%m-%d"),
        },
    )
    obs = pd.DataFrame(body.get("observations") or [], columns=["date", "value"])
    df = pd.DataFrame(
        {
            "event_time": pd.to_datetime(obs["date"], utc=True),
            "value": pd.to_numeric(obs["value"], errors="coerce") / 100.0,  # "." marks a missing day
        }
    )
    return _finish(df, series, now)


def parse_treasury_csv(text: str) -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(text))
    if TREASURY_COLUMN not in raw.columns:
        raise ValueError(f"treasury csv without column {TREASURY_COLUMN!r}: {list(raw.columns)[:6]}")
    return pd.DataFrame(
        {
            "event_time": pd.to_datetime(raw["Date"], format="%m/%d/%Y", utc=True),
            "value": pd.to_numeric(raw[TREASURY_COLUMN], errors="coerce") / 100.0,
        }
    )


def treasury_bills(f: HttpFetcher, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for year in range(start.year, now.year + 1):
        resp = f.get(
            TREASURY_URL.format(year=year),
            {"type": "daily_treasury_bill_rates", "field_tdr_date_value": year, "page": "", "_format": "csv"},
        )
        if resp.text.strip():
            frames.append(parse_treasury_csv(resp.text))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    return _finish(df[df["event_time"] >= start], "TBILL13W", now)
