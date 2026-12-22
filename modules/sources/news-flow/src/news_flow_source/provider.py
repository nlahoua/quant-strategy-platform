"""Public RSS/Atom/SEC-EDGAR news parser with deterministic CPU sentiment scoring.

Privacy Invariant 13: uses ONLY public benchmark ticker aliases; never reads any portfolio file.
"""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from typing import Any

import pandas as pd
from qsp_core.ingest import HttpFetcher
from qsp_core.market_intel import score_headline, tag_topics

YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"
COINDESK_RSS_URL = "https://www.coindesk.com/arc/outboundfeeds/rss/"
SEC_ATOM_URL = "https://www.sec.gov/cgi-bin/browse-edgar"

PUBLIC_TICKERS: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "JPM", "XOM", "SPY", "QQQ", "BTCUSDT", "ETHUSDT")
_NAME_ALIASES: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "nvidia": "NVDA",
    "jpmorgan": "JPM",
    "exxon": "XOM",
    "bitcoin": "BTCUSDT",
    "btc": "BTCUSDT",
    "ethereum": "ETHUSDT",
    "eth": "ETHUSDT",
}
_HTML_TAG_RE = re.compile(r"<[^>]+>")

NEWS_COLUMNS = [
    "news_id",
    "event_time",
    "knowledge_time",
    "headline",
    "summary",
    "url",
    "source",
    "tickers",
    "topics",
    "sentiment",
    "scorer",
    "scorer_version",
]


def _strip_html(text: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", text or "").split())


def _parse_ts(raw: str | None, fallback: pd.Timestamp) -> pd.Timestamp:
    if not raw or not raw.strip():
        return fallback
    txt = raw.strip()
    try:
        dt = parsedate_to_datetime(txt)
        return pd.Timestamp(dt).tz_convert("UTC") if dt.tzinfo else pd.Timestamp(dt, tz="UTC")
    except Exception:
        pass
    try:
        return pd.Timestamp(txt).tz_convert("UTC") if pd.Timestamp(txt).tzinfo else pd.Timestamp(txt, tz="UTC")
    except Exception:
        return fallback


def _extract_tickers(text: str, seed_tickers: tuple[str, ...] = ()) -> list[str]:
    found: set[str] = set()
    low = text.lower()
    for alias, ticker in _NAME_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low):
            found.add(ticker)
    for tok in re.findall(r"\b[A-Z]{2,5}\b", text):
        if tok in PUBLIC_TICKERS:
            found.add(tok)
    if not found and seed_tickers:
        # Never blindly stamp an equity ticker onto an unrelated Yahoo RSS article.
        return sorted(t for t in seed_tickers if t in ("BTCUSDT", "ETHUSDT"))
    return sorted(found)


def _news_id(source: str, ident: str) -> str:
    return hashlib.sha256(f"{source}|{ident}".encode()).hexdigest()[:24]


def parse_rss_or_atom(
    xml_text: str,
    *,
    source: str,
    fetched_at: pd.Timestamp,
    seed_tickers: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Parse RSS 2.0 or Atom XML into ``market.news.events`` rows with strict ``knowledge_time >= event_time``."""
    if not xml_text or not xml_text.strip():
        return pd.DataFrame(columns=NEWS_COLUMNS)
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []

    # RSS 2.0 <item>
    for item in root.findall(".//item"):
        headline = _strip_html(item.findtext("title") or "")
        if not headline:
            continue
        summary = _strip_html(item.findtext("description") or "")[:600]
        url = (item.findtext("link") or "").strip()
        guid = (item.findtext("guid") or url or headline).strip()
        ev = _parse_ts(item.findtext("pubDate"), fetched_at)
        kt = fetched_at if fetched_at >= ev else ev
        tickers = _extract_tickers(f"{headline} {summary}", seed_tickers)
        sc = score_headline(headline, summary)
        topics = tag_topics(headline, summary, tickers)
        rows.append(
            {
                "news_id": _news_id(source, guid),
                "event_time": ev,
                "knowledge_time": kt,
                "headline": headline,
                "summary": summary,
                "url": url,
                "source": source,
                "tickers": tickers,
                "topics": topics,
                "sentiment": float(sc["score"]),
                "scorer": str(sc["scorer"]),
                "scorer_version": str(sc["scorer_version"]),
            }
        )

    # Atom <entry> (SEC EDGAR)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for entry in root.findall(".//atom:entry", ns) + root.findall(".//entry"):
        t_el = entry.find("atom:title", ns)
        if t_el is None:
            t_el = entry.find("title")
        headline = _strip_html((t_el.text if t_el is not None else "") or "")
        if not headline:
            continue
        s_el = entry.find("atom:summary", ns)
        if s_el is None:
            s_el = entry.find("summary")
        summary = _strip_html((s_el.text if s_el is not None else "") or "")[:600]
        l_el = entry.find("atom:link", ns)
        if l_el is None:
            l_el = entry.find("link")
        url = (l_el.attrib.get("href", "") if l_el is not None else "").strip()
        i_el = entry.find("atom:id", ns)
        if i_el is None:
            i_el = entry.find("id")
        guid = ((i_el.text if i_el is not None else "") or url or headline).strip()
        u_el = entry.find("atom:updated", ns)
        if u_el is None:
            u_el = entry.find("updated")
        ev = _parse_ts(u_el.text if u_el is not None else None, fetched_at)
        kt = fetched_at if fetched_at >= ev else ev
        tickers = _extract_tickers(f"{headline} {summary}", seed_tickers)
        sc = score_headline(headline, summary)
        topics = tag_topics(headline, summary, tickers)
        rows.append(
            {
                "news_id": _news_id(source, guid),
                "event_time": ev,
                "knowledge_time": kt,
                "headline": headline,
                "summary": summary,
                "url": url,
                "source": source,
                "tickers": tickers,
                "topics": topics,
                "sentiment": float(sc["score"]),
                "scorer": str(sc["scorer"]),
                "scorer_version": str(sc["scorer_version"]),
            }
        )

    if not rows:
        return pd.DataFrame(columns=NEWS_COLUMNS)
    df = pd.DataFrame(rows).drop_duplicates("news_id", keep="first")
    return df[NEWS_COLUMNS].sort_values(["knowledge_time", "news_id"], ascending=[False, True]).reset_index(drop=True)


def fetch_yahoo_rss(
    fetcher: HttpFetcher, fetched_at: pd.Timestamp, symbols: tuple[str, ...] = ("AAPL", "MSFT", "NVDA")
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for sym in symbols:
        text = fetcher.text(YAHOO_RSS_URL, {"s": sym, "region": "US", "lang": "en-US"})
        df = parse_rss_or_atom(text, source="yahoo-rss", fetched_at=fetched_at)
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=NEWS_COLUMNS)


def fetch_coindesk_rss(fetcher: HttpFetcher, fetched_at: pd.Timestamp) -> pd.DataFrame:
    text = fetcher.text(COINDESK_RSS_URL)
    return parse_rss_or_atom(text, source="coindesk-rss", fetched_at=fetched_at, seed_tickers=("BTCUSDT",))


def fetch_sec_edgar_atom(fetcher: HttpFetcher, fetched_at: pd.Timestamp, contact: str) -> pd.DataFrame:
    """Fetch recent SEC EDGAR 8-K Atom feed. Requires ``QSP_HTTP_CONTACT`` per SEC fair-access policy."""
    if not contact.strip():
        return pd.DataFrame(columns=NEWS_COLUMNS)
    text = fetcher.text(
        SEC_ATOM_URL,
        {"action": "getcurrent", "type": "8-K", "owner": "include", "count": "20", "output": "atom"},
        headers={"User-Agent": f"quant-strategy-platform/0.1 ({contact.strip()})"},
    )
    return parse_rss_or_atom(text, source="sec-edgar", fetched_at=fetched_at)
