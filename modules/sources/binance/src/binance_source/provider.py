"""Binance public market data: spot klines and perpetual funding rates (no API key).

Spot data comes from ``data-api.binance.vision`` (Binance's market-data-only endpoint), with ``api.binance.com`` as
fallback; funding rates from ``fapi.binance.com``. All functions are pure apart from the injected fetcher, so the
fixture tests exercise exactly the production code.
"""

from __future__ import annotations

import pandas as pd
from qsp_core.ingest import FetchError, HttpFetcher

SPOT_HOSTS = ("https://data-api.binance.vision", "https://api.binance.com")
FUTURES_HOST = "https://fapi.binance.com"
INTERVALS = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
KLINE_LIMIT = 1000
FUNDING_LIMIT = 1000


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _spot(f: HttpFetcher, path: str, params: dict) -> list:
    last: FetchError | None = None
    for host in SPOT_HOSTS:
        try:
            return f.json(host + path, params)
        except FetchError as exc:
            if exc.status is not None and exc.status < 500 and exc.status != 429:
                raise  # a client error (bad symbol, 451 region block) is the same on every host
            last = exc
    assert last is not None
    raise last


def klines(f: HttpFetcher, symbol: str, start: pd.Timestamp, end: pd.Timestamp, interval: str = "5m") -> pd.DataFrame:
    """Closed bars with close time in (start, end]. ``event_time`` = ``knowledge_time`` = bar close (Data Contract v1:
    exchange data is final when the bar closes). The still-open bar is never returned."""
    bar = pd.Timedelta(INTERVALS[interval])
    rows: list[list] = []
    cursor = start - bar  # open time of the first bar that closes after `start`
    while cursor < end:
        page = _spot(
            f,
            "/api/v3/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": _ms(cursor),
                "endTime": _ms(end),
                "limit": KLINE_LIMIT,
            },
        )
        if not page:
            break
        rows += page
        cursor = pd.Timestamp(page[-1][0], unit="ms", tz="UTC") + bar
        if len(page) < KLINE_LIMIT:
            break
    if not rows:
        return pd.DataFrame(
            columns=["symbol", "event_time", "knowledge_time", "open", "high", "low", "close", "volume"]
        )
    raw = pd.DataFrame(rows).iloc[:, :6]
    raw.columns = ["open_time", "open", "high", "low", "close", "volume"]
    df = raw.astype({c: float for c in ("open", "high", "low", "close", "volume")})
    df["event_time"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True) + bar
    df = df[(df["event_time"] > start) & (df["event_time"] <= end)]
    df = df.drop_duplicates("event_time", keep="last").sort_values("event_time")
    df["knowledge_time"] = df["event_time"]
    df["symbol"] = symbol
    return df[["symbol", "event_time", "knowledge_time", "open", "high", "low", "close", "volume"]].reset_index(
        drop=True
    )


def funding(f: HttpFetcher, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Funding settlements in (start, end]; ``event_time`` = ``knowledge_time`` = settlement (rate as decimal)."""
    rows: list[dict] = []
    cursor = start + pd.Timedelta(milliseconds=1)
    while cursor < end:
        page = f.json(
            FUTURES_HOST + "/fapi/v1/fundingRate",
            {"symbol": symbol, "startTime": _ms(cursor), "endTime": _ms(end), "limit": FUNDING_LIMIT},
        )
        if not page:
            break
        rows += page
        cursor = pd.Timestamp(page[-1]["fundingTime"], unit="ms", tz="UTC") + pd.Timedelta(milliseconds=1)
        if len(page) < FUNDING_LIMIT:
            break
    if not rows:
        return pd.DataFrame(columns=["symbol", "event_time", "knowledge_time", "funding_rate"])
    raw = pd.DataFrame(rows)
    df = pd.DataFrame(
        {
            "symbol": symbol,
            # settlement times carry a few ms of jitter; the contract keys on the settlement second
            "event_time": pd.to_datetime(raw["fundingTime"].astype("int64"), unit="ms", utc=True).dt.floor("s"),
            "funding_rate": raw["fundingRate"].astype(float),
        }
    )
    df = df[(df["event_time"] > start) & (df["event_time"] <= end)].drop_duplicates("event_time", keep="last")
    df["knowledge_time"] = df["event_time"]
    return (
        df[["symbol", "event_time", "knowledge_time", "funding_rate"]].sort_values("event_time").reset_index(drop=True)
    )


def intraday_and_flow(
    f: HttpFetcher,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    fetched_at: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closed 1-minute crypto spot bars and measured taker-buy/sell flow (``method = "measured"``).

    Enforces Data Contract v1.1 strict ingest lag: ``knowledge_time = max(fetched_at, event_time + 1ms)``.
    """
    bar = pd.Timedelta("1min")
    seen = fetched_at or end
    rows: list[list] = []
    cursor = start - bar
    while cursor < end:
        page = _spot(
            f,
            "/api/v3/klines",
            {
                "symbol": symbol,
                "interval": "1m",
                "startTime": _ms(cursor),
                "endTime": _ms(end),
                "limit": KLINE_LIMIT,
            },
        )
        if not page:
            break
        rows += page
        cursor = pd.Timestamp(page[-1][0], unit="ms", tz="UTC") + bar
        if len(page) < KLINE_LIMIT:
            break

    bar_cols = [
        "symbol",
        "event_time",
        "knowledge_time",
        "asset_class",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trade_count",
        "taker_buy_notional",
    ]
    flow_cols = [
        "symbol",
        "event_time",
        "knowledge_time",
        "asset_class",
        "method",
        "bullish_notional",
        "bearish_notional",
        "total_notional",
        "volume",
        "trade_count",
    ]
    if not rows:
        return pd.DataFrame(columns=bar_cols), pd.DataFrame(columns=flow_cols)

    raw = pd.DataFrame(rows).iloc[:, :11]
    raw.columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trade_count",
        "taker_buy_base",
        "taker_buy_quote",
    ]
    ev = pd.to_datetime(raw["open_time"], unit="ms", utc=True) + bar
    keep = (ev > start) & (ev <= end)
    raw = raw.loc[keep].copy()
    if raw.empty:
        return pd.DataFrame(columns=bar_cols), pd.DataFrame(columns=flow_cols)
    raw["event_time"] = ev.loc[keep]
    raw = raw.drop_duplicates("event_time", keep="last").sort_values("event_time").reset_index(drop=True)
    min_kt = raw["event_time"] + pd.Timedelta(milliseconds=1)
    kt = pd.Series(seen, index=raw.index)
    kt = kt.where(kt > raw["event_time"], min_kt)

    quote_vol = raw["quote_volume"].astype(float).clip(lower=0.0)
    taker_buy = raw["taker_buy_quote"].astype(float).clip(lower=0.0)
    taker_buy = taker_buy.where(taker_buy <= quote_vol, quote_vol)
    trades = raw["trade_count"].astype("int64").clip(lower=0)

    bars_df = pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": raw["event_time"],
            "knowledge_time": kt,
            "asset_class": "crypto",
            "open": raw["open"].astype(float),
            "high": raw["high"].astype(float),
            "low": raw["low"].astype(float),
            "close": raw["close"].astype(float),
            "volume": raw["volume"].astype(float).clip(lower=0.0),
            "trade_count": trades,
            "taker_buy_notional": taker_buy,
        }
    )
    flow_df = pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": raw["event_time"],
            "knowledge_time": kt,
            "asset_class": "crypto",
            "method": "measured",
            "bullish_notional": taker_buy,
            "bearish_notional": (quote_vol - taker_buy).clip(lower=0.0),
            "total_notional": quote_vol,
            "volume": raw["volume"].astype(float).clip(lower=0.0),
            "trade_count": trades,
        }
    )
    return bars_df[bar_cols], flow_df[flow_cols]
