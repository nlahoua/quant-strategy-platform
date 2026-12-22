"""yahoo – online source: daily bars of US equities and ETFs (``equities.us.ohlcv``).

For small universes (<= 25 symbols, default), re-reads the full history per symbol on every refresh (one request
each): retroactive dividend and split adjustments of ``adj_close`` arrive as revisions, unchanged rows are dropped
by the data-hub. For larger universes (e.g. ``sp100`` / ``sp500``) or when ``QSP_YAHOO_INCREMENTAL=true``,
fetches incrementally using ``ctx.coverage`` with a 35-day overlap window and bounded worker concurrency.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from qsp_core import runtime
from qsp_core.ingest import FetchError, HttpFetcher, env_time, since, utc_now

from . import provider
from .universes import DEFAULT_SYMBOLS, resolve_symbols

log = logging.getLogger("qsp.yahoo")

INCREMENTAL_THRESHOLD = 25
INCREMENTAL_OVERLAP = pd.Timedelta(days=35)
MAX_WORKERS = 4


def is_incremental(raw: str | None, n_symbols: int) -> bool:
    """Resolve QSP_YAHOO_INCREMENTAL ('auto' | 'true' | 'false') for the active universe size."""
    mode = (raw or "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    return n_symbols > INCREMENTAL_THRESHOLD


def resolve_workers(raw: str | None, n_symbols: int) -> int:
    """Resolve QSP_YAHOO_WORKERS ('auto' or int clamped to [1, 4])."""
    text = (raw or "auto").strip().lower()
    if text in ("", "auto"):
        return min(MAX_WORKERS, max(1, n_symbols)) if n_symbols > INCREMENTAL_THRESHOLD else 1
    return max(1, min(MAX_WORKERS, int(text)))


DEFAULT_GLOBAL_SYMBOLS = (
    "VWCE.DE,IWDA.AS,XEON.DE,EWG2.DE,ZPRV.DE,IS3N.DE,EXV6.DE,"
    "EUNH.DE,IBCI.DE,EXSA.DE,IS3Q.DE,XDEB.DE,"
    "AAPL,MSFT,ASML.AS,SAP.DE,NESN.SW,AZN.L,7203.T,NOVO-B.CO,MC.PA,SIE.DE,"
    "LHA.DE,AF.PA,BKNG,ABNB"
)
DEFAULT_INTRADAY_SYMBOLS = "AAPL:equity,MSFT:equity,NVDA:equity,JPM:equity,XOM:equity,SPY:etf,QQQ:etf"


def _fetch_one(
    fetcher: HttpFetcher, sym: str, sym_start: pd.Timestamp, now: pd.Timestamp, global_mode: bool = False
) -> tuple[str, pd.DataFrame | None, str | None]:
    try:
        df = (
            provider.global_daily_bars(fetcher, sym, sym_start, now)
            if global_mode
            else provider.daily_bars(fetcher, sym, sym_start, now)
        )
        return sym, df, None
    except (FetchError, ValueError) as exc:  # one bad symbol must not lose the others
        return sym, None, str(exc)


def refresh(ctx: runtime.SourceContext) -> dict:
    raw_symbols = os.environ.get("QSP_YAHOO_SYMBOLS") or DEFAULT_SYMBOLS
    symbols = resolve_symbols(raw_symbols)
    if not symbols:
        raise ValueError("QSP_YAHOO_SYMBOLS resolved to an empty symbol list")
    start = env_time("QSP_YAHOO_START", "2015-01-01")
    incremental = is_incremental(os.environ.get("QSP_YAHOO_INCREMENTAL"), len(symbols))
    workers = resolve_workers(os.environ.get("QSP_YAHOO_WORKERS"), len(symbols))
    now = utc_now()
    # Unofficial endpoint: stay slow and polite (1 req/s single-threaded; <= 2 req/s shared across bounded pool).
    min_interval = 1.0 if workers == 1 else 0.5
    fetcher = HttpFetcher.from_env(min_interval=min_interval)
    failed: dict[str, str] = {}
    raw_write = os.environ.get("QSP_YAHOO_WRITE_MODE", "").strip().lower()
    req = getattr(ctx, "request", None)
    only_global = list(getattr(req, "capabilities", None) or []) == ["equities.global.ohlcv"]
    g_raw = os.environ.get("QSP_YAHOO_GLOBAL_SYMBOLS") or DEFAULT_GLOBAL_SYMBOLS
    g_syms_preview = [s.strip() for s in g_raw.split(",") if s.strip()]
    g_is_inc = is_incremental(os.environ.get("QSP_YAHOO_INCREMENTAL"), len(g_syms_preview))
    write_mode = "replace" if raw_write == "replace" or (only_global and not g_is_inc) else "append"
    ctx.open(write=write_mode)
    try:
        if ctx.wants("equities.us.ohlcv"):
            cov = ctx.coverage("equities.us.ohlcv") if incremental else {}
            jobs = [(sym, since(cov, sym, start, INCREMENTAL_OVERLAP) if incremental else start) for sym in symbols]
            if workers == 1:
                for sym, sym_start in jobs:
                    _, df, err = _fetch_one(fetcher, sym, sym_start, now)
                    if err is not None:
                        failed[sym] = err
                        log.warning("yahoo %s failed: %s", sym, err)
                        continue
                    assert df is not None
                    log.info("yahoo %s: %d sessions", sym, len(df))
                    ctx.push_frame("equities.us.ohlcv", df)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_fetch_one, fetcher, sym, sym_start, now) for sym, sym_start in jobs]
                    for fut in as_completed(futures):
                        sym, df, err = fut.result()
                        if err is not None:
                            failed[sym] = err
                            log.warning("yahoo %s failed: %s", sym, err)
                            continue
                        assert df is not None
                        log.info("yahoo %s: %d sessions", sym, len(df))
                        # Push sequentially on the calling thread so ctx.push_frame and ctx.stats remain thread-safe.
                        ctx.push_frame("equities.us.ohlcv", df)
        if ctx.wants("equities.global.ohlcv"):
            raw_global = os.environ.get("QSP_YAHOO_GLOBAL_SYMBOLS") or DEFAULT_GLOBAL_SYMBOLS
            g_symbols = [s.strip() for s in raw_global.split(",") if s.strip()]
            g_start = env_time("QSP_YAHOO_GLOBAL_START", "2015-01-01")
            g_inc = is_incremental(os.environ.get("QSP_YAHOO_INCREMENTAL"), len(g_symbols))
            g_cov = ctx.coverage("equities.global.ohlcv") if g_inc else {}
            for sym in g_symbols:
                sym_start = since(g_cov, sym, g_start, INCREMENTAL_OVERLAP) if g_inc else g_start
                _, df, err = _fetch_one(fetcher, sym, sym_start, now, True)
                if err is not None:
                    failed[f"global:{sym}"] = err
                    log.warning("yahoo global %s failed: %s", sym, err)
                    continue
                assert df is not None
                ctx.push_frame("equities.global.ohlcv", df)
        if ctx.wants("market.intraday.ohlcv") or ctx.wants("market.flow.aggregates"):
            raw_intraday = os.environ.get("QSP_YAHOO_INTRADAY_SYMBOLS") or DEFAULT_INTRADAY_SYMBOLS
            for item in [s.strip() for s in raw_intraday.split(",") if s.strip()]:
                sym, _, ac = item.partition(":")
                ac = ac if ac in ("equity", "etf") else "equity"
                try:
                    bars_df, flow_df = provider.intraday_and_bvc_flow(fetcher, sym.strip(), ac, now)
                except (FetchError, ValueError) as exc:
                    failed[f"intraday:{sym}"] = str(exc)
                    log.warning("yahoo intraday %s failed: %s", sym, exc)
                    continue
                if ctx.wants("market.intraday.ohlcv") and not bars_df.empty:
                    ctx.push_frame("market.intraday.ohlcv", bars_df)
                if ctx.wants("market.flow.aggregates") and not flow_df.empty:
                    ctx.push_frame("market.flow.aggregates", flow_df)
    finally:
        fetcher.close()
    if ctx.wants("equities.us.ohlcv") and failed and len(failed) == len(symbols):
        raise RuntimeError(f"all symbols failed: {failed}")
    session = ctx.close()
    return {
        "session_id": session["session_id"],
        "requests": fetcher.requests,
        "pushed": ctx.stats,
        "failed": failed,
        "incremental": incremental,
        "workers": workers,
    }


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
