"""Yahoo Finance chart API (v8): daily bars with split- and dividend-adjusted close, no API key.

The whole history of a symbol is one request, and it is re-read on every refresh on purpose: ``adj_close`` is
adjusted retroactively at every dividend and split, and the data-hub turns each such change into a revision row
(Data Contract v1: revisions are rows, never overwrites).
"""

from __future__ import annotations

import pandas as pd
from qsp_core.ingest import HttpFetcher

from .universes import yahoo_ticker

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
SESSION_CLOSE_UTC = pd.Timedelta(hours=21)  # upper bound of the NYSE close (16:00 New York, standard time)
COLUMNS = ["symbol", "event_time", "knowledge_time", "open", "high", "low", "close", "adj_close", "volume"]
GLOBAL_COLUMNS = [*COLUMNS, "currency"]


_MINOR_UNIT_CURRENCIES: dict[str, tuple[str, float]] = {
    "GBp": ("GBP", 0.01),
    "GBX": ("GBP", 0.01),
    "ZAc": ("ZAR", 0.01),
    "ILA": ("ILS", 0.01),
}


def normalize_currency(raw: str | None) -> tuple[str, float]:
    """Normalize minor-unit quote currencies (e.g. LSE 'GBp' pence -> ('GBP', 0.01))."""
    token = str(raw or "USD").strip()
    if token in _MINOR_UNIT_CURRENCIES:
        return _MINOR_UNIT_CURRENCIES[token]
    if token.upper() == "GBX":
        return ("GBP", 0.01)
    return (token.upper() or "USD", 1.0)


def global_daily_bars(f: HttpFetcher, symbol: str, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    if start >= now:
        return pd.DataFrame(columns=GLOBAL_COLUMNS)
    body = f.json(
        CHART_URL.format(symbol=yahoo_ticker(symbol)),
        {
            "period1": int(start.timestamp()),
            "period2": int(now.timestamp()),
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        },
    )
    df = parse_chart(body, symbol, now)
    if df.empty:
        return pd.DataFrame(columns=GLOBAL_COLUMNS)
    meta = ((body.get("chart") or {}).get("result") or [{}])[0].get("meta") or {}
    ccy, _ = normalize_currency(meta.get("currency"))
    df["currency"] = ccy
    return df[GLOBAL_COLUMNS]


def daily_bars(f: HttpFetcher, symbol: str, start: pd.Timestamp, now: pd.Timestamp) -> pd.DataFrame:
    if start >= now:
        return pd.DataFrame(columns=COLUMNS)
    body = f.json(
        CHART_URL.format(symbol=yahoo_ticker(symbol)),
        {
            "period1": int(start.timestamp()),
            "period2": int(now.timestamp()),
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        },
    )
    return parse_chart(body, symbol, now)


def parse_chart(body: dict, symbol: str, now: pd.Timestamp) -> pd.DataFrame:
    chart = body.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"yahoo {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results or not results[0].get("timestamp"):
        return pd.DataFrame(columns=COLUMNS)
    res = results[0]
    quote = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or quote["close"]
    _, scale = normalize_currency((res.get("meta") or {}).get("currency"))
    offset = pd.Timedelta(seconds=int(res.get("meta", {}).get("gmtoffset", 0)))
    session = (pd.to_datetime(pd.Series(res["timestamp"]), unit="s", utc=True) + offset).dt.floor("D")
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": session + SESSION_CLOSE_UTC,
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "adj_close": adj,
            "volume": quote["volume"],
        }
    )
    df = df.dropna(subset=["close"])  # placeholder rows without a print (halts, holidays in some feeds)
    df = df[df["event_time"] <= now]  # the running session is not a closed bar yet
    df = df.drop_duplicates("event_time", keep="last")
    if scale != 1.0:
        for col in ("open", "high", "low", "close", "adj_close"):
            df[col] = pd.to_numeric(df[col], errors="coerce") * scale
    df["volume"] = df["volume"].astype(float)
    df["knowledge_time"] = df["event_time"]
    return df[COLUMNS].sort_values("event_time").reset_index(drop=True)


INTRADAY_COLUMNS = [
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


def intraday_and_bvc_flow(
    f: HttpFetcher,
    symbol: str,
    asset_class: str,
    now: pd.Timestamp,
    range_window: str = "5d",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch closed 1-minute Yahoo bars and derive causal BVC order flow (``method = "estimated"``).

    Yahoo does not expose trade counts or aggressor flags, so ``trade_count`` and ``taker_buy_notional``
    remain strictly ``None`` (never coerced to ``0``).
    """
    from qsp_core.market_intel import bvc_flow

    body = f.json(
        CHART_URL.format(symbol=yahoo_ticker(symbol)),
        {"interval": "1m", "range": range_window, "includePrePost": "false"},
    )
    chart = body.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"yahoo {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results or not results[0].get("timestamp"):
        return pd.DataFrame(columns=INTRADAY_COLUMNS), bvc_flow(pd.DataFrame())

    res = results[0]
    quote = res["indicators"]["quote"][0]
    _, scale = normalize_currency((res.get("meta") or {}).get("currency"))
    ev = pd.to_datetime(pd.Series(res["timestamp"]), unit="s", utc=True) + pd.Timedelta(minutes=1)
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": ev,
            "asset_class": asset_class,
            "open": quote["open"],
            "high": quote["high"],
            "low": quote["low"],
            "close": quote["close"],
            "volume": quote["volume"],
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[df["event_time"] < now]  # exclude still-open bar
    df = df.drop_duplicates("event_time", keep="last").sort_values("event_time").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=INTRADAY_COLUMNS), bvc_flow(pd.DataFrame())
    if scale != 1.0:
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce") * scale
    min_kt = df["event_time"] + pd.Timedelta(seconds=1)
    kt = pd.Series(now, index=df.index)
    df["knowledge_time"] = kt.where(kt > df["event_time"], min_kt)
    df["volume"] = df["volume"].astype(float).clip(lower=0.0)
    df["trade_count"] = pd.Series([pd.NA] * len(df), dtype="Int64")
    df["taker_buy_notional"] = pd.Series([float("nan")] * len(df), dtype="float64")
    bars_df = df[INTRADAY_COLUMNS]
    flow_df = bvc_flow(bars_df, window=20, df_t=4.25, lag_seconds=1.0)
    return bars_df, flow_df
