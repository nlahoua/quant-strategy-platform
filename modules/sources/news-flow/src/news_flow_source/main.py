"""news-flow – online bitemporal news & catalyst source module (qsp_ingest + qsp_egress).

Zero knowledge of any portfolio file (Privacy Invariant 13). Zero symbol labels in Prometheus metrics.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from qsp_core import runtime
from qsp_core.ingest import FetchError, HttpFetcher, utc_now
from qsp_core.settings_spec import mask_secret_fingerprint

from . import provider

log = logging.getLogger("qsp.news-flow")


def refresh(ctx: runtime.SourceContext) -> dict:
    now = utc_now()
    contact = os.environ.get("QSP_HTTP_CONTACT", "").strip()
    fetcher = HttpFetcher.from_env(min_interval=0.5)
    frames: list[pd.DataFrame] = []
    sources_ok: list[str] = []
    sources_skipped: list[str] = []
    errors: dict[str, str] = {}

    try:
        for name, fn in (
            ("yahoo-rss", lambda: provider.fetch_yahoo_rss(fetcher, now)),
            ("coindesk-rss", lambda: provider.fetch_coindesk_rss(fetcher, now)),
        ):
            try:
                df = fn()
                if not df.empty:
                    frames.append(df)
                sources_ok.append(name)
            except (FetchError, ValueError, Exception) as exc:
                errors[name] = str(exc)
                log.warning("news-flow %s failed: %s", name, exc)

        if contact:
            try:
                df = provider.fetch_sec_edgar_atom(fetcher, now, contact)
                if not df.empty:
                    frames.append(df)
                sources_ok.append("sec-edgar")
            except (FetchError, ValueError, Exception) as exc:
                errors["sec-edgar"] = str(exc)
                log.warning("news-flow sec-edgar failed: %s", exc)
        else:
            sources_skipped.append("sec-edgar (QSP_HTTP_CONTACT not set)")
    finally:
        fetcher.close()

    ctx.open(write="append")
    if frames and ctx.wants("market.news.events"):
        combined = pd.concat(frames, ignore_index=True).drop_duplicates("news_id", keep="first")
        ctx.push_frame("market.news.events", combined)
    session = ctx.close()
    return {
        "session_id": session["session_id"],
        "requests": fetcher.requests,
        "sources_ok": sources_ok,
        "sources_skipped": sources_skipped,
        "errors": errors,
        "pushed": ctx.stats,
    }


def _health_extra() -> dict:
    contact = os.environ.get("QSP_HTTP_CONTACT", "").strip()
    return {
        "key_status": {
            "QSP_HTTP_CONTACT": mask_secret_fingerprint(
                contact or None,
                name="QSP_HTTP_CONTACT",
                source="env" if contact else "fallback",
                fallback="RSS-only (SEC EDGAR skipped)",
            )
        }
    }


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh, health_extra=_health_extra)
