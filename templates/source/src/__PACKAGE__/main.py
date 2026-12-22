"""__MODULE_ID__ – online source module (scaffolded by `qsp module init --kind source`).

The module runs on ``qsp_ingest`` (to the data-hub) and ``qsp_egress`` (internet, no other containers reachable).
A refresh asks the data-hub what it already has (coverage), fetches the rest, pushes it in an append session and
closes it. The data-hub validates every row (quarantine), drops unchanged rows and stamps corrections as revisions.
"""

from __future__ import annotations

import logging

import pandas as pd
from qsp_core import runtime
from qsp_core.ingest import HttpFetcher, env_time, since, utc_now

from . import provider

log = logging.getLogger("qsp.__MODULE_ID__")


def refresh(ctx: runtime.SourceContext) -> dict:
    start = env_time("QSP_SOURCE_START", "2020-01-01")
    now = utc_now()
    cov = ctx.coverage(provider.CAPABILITY)
    fetcher = HttpFetcher.from_env(min_interval=0.5)  # rate limit per host; retries and Retry-After are built in
    ctx.open(write="append")
    try:
        df = provider.fetch(fetcher, since(cov, provider.SERIES, start, pd.Timedelta(days=10)), now)
    finally:
        fetcher.close()
    log.info("%s: %d rows", provider.SERIES, len(df))
    ctx.push_frame(provider.CAPABILITY, df)
    session = ctx.close()
    return {"session_id": session["session_id"], "requests": fetcher.requests, "pushed": ctx.stats}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
