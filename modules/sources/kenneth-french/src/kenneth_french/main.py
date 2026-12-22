"""kenneth-french – online source: daily Fama-French five factors and momentum (``equities.us.factors``)."""

from __future__ import annotations

import logging

from qsp_core import runtime
from qsp_core.ingest import HttpFetcher, env_time, utc_now

from . import provider

log = logging.getLogger("qsp.kenneth-french")


def refresh(ctx: runtime.SourceContext) -> dict:
    start = env_time("QSP_FF_START", "1990-01-01")
    fetcher = HttpFetcher.from_env(min_interval=2.0)  # two files; a university server, so be gentle
    ctx.open(write="append")
    try:
        df, vintages = provider.fetch(fetcher, start, utc_now())
    finally:
        fetcher.close()
    log.info("factors: %d rows, vintages %s", len(df), vintages)
    ctx.push_frame("equities.us.factors", df)
    session = ctx.close()
    return {"session_id": session["session_id"], "vintages": vintages, "pushed": ctx.stats}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
