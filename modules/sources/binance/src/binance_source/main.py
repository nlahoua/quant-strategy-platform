"""binance – online source: crypto spot bars and perpetual funding rates from Binance's public API.

Attached to ``qsp_ingest`` (writes to the data-hub) and ``qsp_egress`` (internet, no container-to-container
traffic). Incremental: asks the data-hub what it already has and fetches only the rest (plus one bar of
overlap); the data-hub drops unchanged rows and stamps corrections as revisions.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from qsp_core import runtime
from qsp_core.ingest import HttpFetcher, env_list, env_time, since, utc_now

from . import provider

log = logging.getLogger("qsp.binance")


def refresh(ctx: runtime.SourceContext) -> dict:
    symbols = env_list("QSP_BINANCE_SYMBOLS", "BTCUSDT,ETHUSDT")
    start = env_time("QSP_BINANCE_START", "2025-01-01")
    interval = os.environ.get("QSP_BINANCE_INTERVAL", "5m")
    bar = pd.Timedelta(provider.INTERVALS[interval])
    now = utc_now()
    fetcher = HttpFetcher.from_env(min_interval=0.25)  # ~4 req/s, far below Binance's weight limits
    ctx.open(write="append")
    try:
        if ctx.wants("crypto.spot.ohlcv"):
            cov = ctx.coverage("crypto.spot.ohlcv")
            for sym in symbols:
                df = provider.klines(fetcher, sym, since(cov, sym, start, bar), now, interval)
                log.info("klines %s: %d bars", sym, len(df))
                ctx.push_frame("crypto.spot.ohlcv", df)
        if ctx.wants("crypto.perp.funding"):
            cov = ctx.coverage("crypto.perp.funding")
            for sym in symbols:
                df = provider.funding(fetcher, sym, since(cov, sym, start, pd.Timedelta(hours=8)), now)
                log.info("funding %s: %d settlements", sym, len(df))
                ctx.push_frame("crypto.perp.funding", df)
        if ctx.wants("market.intraday.ohlcv") or ctx.wants("market.flow.aggregates"):
            cov_1m = ctx.coverage("market.intraday.ohlcv") if ctx.wants("market.intraday.ohlcv") else {}
            default_1m_start = now - pd.Timedelta(hours=24)
            for sym in symbols:
                s_1m = max(since(cov_1m, sym, default_1m_start, pd.Timedelta(minutes=2)), default_1m_start)
                bars_df, flow_df = provider.intraday_and_flow(fetcher, sym, s_1m, now, fetched_at=now)
                if ctx.wants("market.intraday.ohlcv") and not bars_df.empty:
                    ctx.push_frame("market.intraday.ohlcv", bars_df)
                if ctx.wants("market.flow.aggregates") and not flow_df.empty:
                    ctx.push_frame("market.flow.aggregates", flow_df)
    finally:
        fetcher.close()
    session = ctx.close()
    return {"session_id": session["session_id"], "requests": fetcher.requests, "pushed": ctx.stats}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
