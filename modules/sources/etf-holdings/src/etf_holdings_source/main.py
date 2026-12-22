"""etf-holdings – online source module with authoritative public UCITS look-through catalog."""

from __future__ import annotations

import logging
import os

from qsp_core import runtime
from qsp_core.ingest import FetchError, HttpFetcher, utc_now

from . import provider

log = logging.getLogger("qsp.etf-holdings")


def refresh(ctx: runtime.SourceContext) -> dict:
    ctx.open(write="replace")
    mode = "real_ucits_catalog"
    if ctx.wants("etf.holdings"):
        now = utc_now()
        raw_urls = os.environ.get("QSP_ETF_HOLDINGS_URLS", "").strip()
        live_frames = []
        if raw_urls:
            fetcher = HttpFetcher.from_env(min_interval=1.0)
            try:
                for item in [s.strip() for s in raw_urls.split(",") if s.strip()]:
                    sym, _, url = item.partition("=")
                    if not sym or not url:
                        continue
                    try:
                        text = fetcher.text(url)
                        df_live = provider.parse_holdings_csv(text, sym.strip().upper(), now)
                        if not df_live.empty:
                            live_frames.append(df_live)
                    except (FetchError, ValueError) as exc:
                        log.warning("etf-holdings live CSV %s failed: %s", sym, exc)
            finally:
                fetcher.close()
        df = provider.real_ucits_holdings_catalog(now, overrides=live_frames)
        if live_frames:
            mode = "live_csv_plus_ucits_catalog"
        ctx.push_frame("etf.holdings", df)
        log.info("etf-holdings pushed %d constituent rows (%s)", len(df), mode)
    session = ctx.close()
    return {"session_id": session["session_id"], "pushed": ctx.stats, "mode": mode}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
