"""wikipedia – online source: point-in-time S&P 500 membership (``equities.us.universe``) and daily pageviews of
company articles (``alt.attention.pageviews``).

Wikimedia asks automated clients for an identifying User-Agent with contact information: set ``QSP_HTTP_CONTACT``
(e.g. the URL of your copy of this repository) in ``.env``. Requests are throttled to one per second on the
MediaWiki API and two per second on the REST API; ``Retry-After`` is honoured.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
from qsp_core import runtime
from qsp_core.ingest import HttpFetcher, env_time, since, utc_now
from qsp_core.settings_spec import mask_secret_fingerprint

from . import provider

log = logging.getLogger("qsp.wikipedia")

DEFAULT_SYMBOLS = "AAPL,MSFT,NVDA,AMZN,GOOGL,META,TSLA,JPM,XOM,UNH"
DEFAULT_MAX_ARTICLES = 150

# Duplicated from yahoo_source.universes to keep module images strictly decoupled at runtime.
SP100_SYMBOLS: tuple[str, ...] = (
    # Information Technology (18)
    "AAPL",
    "MSFT",
    "NVDA",
    "AVGO",
    "ORCL",
    "CRM",
    "CSCO",
    "ADBE",
    "ACN",
    "IBM",
    "INTU",
    "TXN",
    "QCOM",
    "AMD",
    "AMAT",
    "NOW",
    "MU",
    "ADI",
    # Financials (15)
    "BRK.B",
    "JPM",
    "V",
    "MA",
    "BAC",
    "WFC",
    "GS",
    "MS",
    "SPGI",
    "AXP",
    "BLK",
    "C",
    "SCHW",
    "CB",
    "MMC",
    # Health Care (14)
    "LLY",
    "UNH",
    "JNJ",
    "ABBV",
    "MRK",
    "TMO",
    "ABT",
    "DHR",
    "PFE",
    "AMGN",
    "ISRG",
    "SYK",
    "GILD",
    "MDT",
    # Consumer Discretionary (11)
    "AMZN",
    "TSLA",
    "HD",
    "MCD",
    "BKNG",
    "LOW",
    "TJX",
    "NKE",
    "SBUX",
    "GM",
    "F",
    # Communication Services (7)
    "GOOGL",
    "META",
    "NFLX",
    "TMUS",
    "DIS",
    "VZ",
    "T",
    # Industrials (11)
    "GE",
    "RTX",
    "CAT",
    "UNP",
    "HON",
    "DE",
    "LMT",
    "BA",
    "ADP",
    "ETN",
    "UPS",
    # Consumer Staples (9)
    "WMT",
    "COST",
    "PG",
    "KO",
    "PEP",
    "PM",
    "MDLZ",
    "CL",
    "MO",
    # Energy (5)
    "XOM",
    "CVX",
    "COP",
    "SLB",
    "EOG",
    # Utilities (4)
    "NEE",
    "SO",
    "DUK",
    "CEG",
    # Real Estate (3)
    "PLD",
    "AMT",
    "EQIX",
    # Materials (3)
    "LIN",
    "SHW",
    "FCX",
)


def resolve_wikipedia_symbols(raw: str, latest_index: pd.Index, max_articles: int = DEFAULT_MAX_ARTICLES) -> list[str]:
    """Expand 'sp100' (intersected with latest_index), 'all' (capped by max_articles), or comma-separated symbols."""
    key = raw.strip().lower()
    if key == "all":
        return sorted(latest_index)[:max_articles]
    if key == "sp100":
        return [sym for sym in SP100_SYMBOLS if sym in latest_index]
    return [part.strip().upper() for part in raw.split(",") if part.strip()]


CONTACT_REQUIRED = (
    "Wikimedia's User-Agent policy requires contact information from automated clients: set QSP_HTTP_CONTACT "
    "(e.g. the URL of your repository) in .env and restart the module (qsp module add wikipedia)"
)


def refresh(ctx: runtime.SourceContext) -> dict:
    if not os.environ.get("QSP_HTTP_CONTACT") and not os.environ.get("QSP_SOURCE_FIXTURES"):
        raise RuntimeError(CONTACT_REQUIRED)  # fail fast instead of sending requests the provider refuses
    now = utc_now()
    universe_start = env_time("QSP_WIKIPEDIA_UNIVERSE_START", "2024-01-01")
    pv_start = env_time("QSP_WIKIPEDIA_PAGEVIEWS_START", "2023-01-01")
    fetcher = HttpFetcher.from_env(per_host={"en.wikipedia.org": 1.0, "wikimedia.org": 0.5}, max_retry_after=60)
    result: dict = {}
    ctx.open(write="append")
    try:
        want_universe = ctx.wants("equities.us.universe")
        snaps, skipped = provider.snapshots(fetcher, universe_start if want_universe else now, now)
        if not snaps:
            raise RuntimeError(f"no plausible revision of the constituents list: {skipped}")
        result["revisions"] = len(snaps)
        result["skipped_revisions"] = skipped
        if want_universe:
            ctx.push_frame("equities.us.universe", provider.membership_events(snaps))
        if ctx.wants("alt.attention.pageviews"):
            latest = snaps[-1][1].set_index("symbol")
            raw_symbols = os.environ.get("QSP_WIKIPEDIA_SYMBOLS") or DEFAULT_SYMBOLS
            max_articles = int(os.environ.get("QSP_WIKIPEDIA_MAX_ARTICLES", str(DEFAULT_MAX_ARTICLES)))
            symbols = resolve_wikipedia_symbols(raw_symbols, latest.index, max_articles)
            cov = ctx.coverage("alt.attention.pageviews")
            end = (now - pd.Timedelta(days=1)).floor("D")
            missing = []
            for sym in symbols:
                if sym not in latest.index:
                    missing.append(sym)
                    continue
                begin = since(cov, sym, pv_start, pd.Timedelta(days=3)).floor("D")
                df = provider.pageviews(fetcher, sym, latest.loc[sym, "article"], begin, end, now)
                ctx.push_frame("alt.attention.pageviews", df)
            result["not_in_index"] = missing
    finally:
        fetcher.close()
    session = ctx.close()
    return {"session_id": session["session_id"], "requests": fetcher.requests, "pushed": ctx.stats, **result}


def _health_extra() -> dict:
    contact = os.environ.get("QSP_HTTP_CONTACT", "").strip()
    return {
        "key_status": {
            "QSP_HTTP_CONTACT": mask_secret_fingerprint(
                contact or None,
                name="QSP_HTTP_CONTACT",
                source="env" if contact else "fallback",
                fallback="Offline fixtures",
            )
        },
        "universe_preset": os.environ.get("QSP_WIKIPEDIA_SYMBOLS", "default"),
    }


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh, health_extra=_health_extra)
