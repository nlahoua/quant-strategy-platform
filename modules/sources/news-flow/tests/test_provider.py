"""Offline unit tests for modules/sources/news-flow (RSS/Atom, SEC contact gate, bitemporal lag)."""

from __future__ import annotations

import pandas as pd
from news_flow_source import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.quality import validate

RSS_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item>
    <title>Apple beats estimates and raises guidance on strong demand</title>
    <description>Services margin expansion drove record quarterly revenue.</description>
    <link>https://feeds.finance.yahoo.com/item-1</link>
    <guid>item-1</guid>
    <pubDate>Mon, 30 Nov 2026 10:00:00 +0000</pubDate>
  </item>
</channel></rss>"""

ATOM_SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>8-K - Microsoft Corporation filing</title>
    <summary>Current report disclosed late.</summary>
    <id>sec-8k-1</id>
    <updated>2026-11-30T09:00:00Z</updated>
    <link href="https://www.sec.gov/Archives/edgar/1"/>
  </entry>
</feed>"""


def test_parse_rss_and_atom_bitemporal() -> None:
    fetched = pd.Timestamp("2026-11-30 15:00:00", tz="UTC")
    df_rss = provider.parse_rss_or_atom(RSS_SAMPLE, source="yahoo-rss", fetched_at=fetched, seed_tickers=("AAPL",))
    assert len(df_rss) == 1
    assert df_rss.iloc[0]["event_time"] == pd.Timestamp("2026-11-30 10:00:00", tz="UTC")
    assert df_rss.iloc[0]["knowledge_time"] == fetched
    assert df_rss.iloc[0]["sentiment"] > 0.6
    assert "Earnings" in df_rss.iloc[0]["topics"] and "Guidance" in df_rss.iloc[0]["topics"]

    valid, quar = validate("market.news.events", frame_to_table(df_rss, CAPABILITY_SCHEMAS["market.news.events"]))
    assert valid.num_rows == 1 and quar.num_rows == 0

    df_atom = provider.parse_rss_or_atom(ATOM_SAMPLE, source="sec-edgar", fetched_at=fetched)
    assert len(df_atom) == 1
    assert "MSFT" in df_atom.iloc[0]["tickers"]
    assert df_atom.iloc[0]["knowledge_time"] >= df_atom.iloc[0]["event_time"]


def test_sec_edgar_skips_without_contact() -> None:
    class _NoCall:
        def text(self, *a, **k):  # pragma: no cover
            raise AssertionError("must not call SEC without QSP_HTTP_CONTACT")

    df = provider.fetch_sec_edgar_atom(_NoCall(), pd.Timestamp("2026-11-30 15:00:00", tz="UTC"), "")  # type: ignore[arg-type]
    assert df.empty
