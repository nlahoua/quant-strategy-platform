"""ecb – keyless online source for ECB FX reference rates and €STR."""

from __future__ import annotations

import logging
import os

from qsp_core import runtime
from qsp_core.ingest import FetchError, HttpFetcher

from . import provider

log = logging.getLogger("qsp.ecb")


def refresh(ctx: runtime.SourceContext) -> dict:
    raw_ccy = os.environ.get("QSP_ECB_CURRENCIES", "USD,GBP,CHF,JPY,DKK")
    currencies = tuple(c.strip().upper() for c in raw_ccy.split(",") if c.strip())
    fetcher = HttpFetcher.from_env(min_interval=0.5)
    failed: dict[str, str] = {}
    ctx.open(write="append")
    try:
        if ctx.wants("fx.eur.reference"):
            try:
                fx_df = provider.fetch_fx(fetcher, currencies=currencies)
                ctx.push_frame("fx.eur.reference", fx_df)
            except (FetchError, ValueError) as exc:
                failed["fx.eur.reference"] = str(exc)
                log.warning("ecb fx fetch failed: %s", exc)
        if ctx.wants("macro.eu.rates"):
            try:
                estr_df = provider.fetch_estr(fetcher)
                ctx.push_frame("macro.eu.rates", estr_df)
            except (FetchError, ValueError) as exc:
                failed["macro.eu.rates"] = str(exc)
                log.warning("ecb estr fetch failed: %s", exc)
    finally:
        fetcher.close()
    if failed and len(failed) == 2:
        raise RuntimeError(f"all ECB feeds failed: {failed}")
    session = ctx.close()
    return {"session_id": session["session_id"], "pushed": ctx.stats, "failed": failed}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
