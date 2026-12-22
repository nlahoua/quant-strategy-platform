"""wikipedia provider against synthetic fixtures: table parsing, point-in-time membership, plausibility, pageviews."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FixtureTransport, HttpFetcher
from qsp_core.quality import validate
from wikipedia_source import provider

FIX = Path(__file__).parent / "fixtures"
NOW = pd.Timestamp("2026-02-10", tz="UTC")
REV1, REV2 = pd.Timestamp("2025-12-20 10:00", tz="UTC"), pd.Timestamp("2026-01-25 08:30", tz="UTC")


@pytest.fixture
def fetcher(monkeypatch):
    monkeypatch.setattr(provider, "MIN_MEMBERS", 2)
    monkeypatch.setattr(provider, "MAX_MEMBERS", 10)
    return HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=0, min_interval=0)


def test_table_parsing_handles_templates_links_and_refs():
    content = (FIX / "rev1.json").read_text(encoding="utf-8")
    import json

    wikitext = json.loads(content)["query"]["pages"][0]["revisions"][0]["slots"]["main"]["content"]
    df = provider.parse_constituents(wikitext).set_index("symbol")
    assert list(df.index) == ["TSTA", "TSTB", "TSTC"]
    assert df.loc["TSTB", "security"] == "Test Beta" and df.loc["TSTB", "article"] == "Test_Beta_(company)"
    assert df.loc["TSTB", "date_added"] == pd.Timestamp("1999-05-03", tz="UTC")  # the <ref> is ignored
    assert df.loc["TSTA", "sector"] == "Industrials"


def test_membership_is_point_in_time_and_skips_vandalism(fetcher):
    snaps, skipped = provider.snapshots(fetcher, pd.Timestamp("2026-01-01", tz="UTC"), NOW)
    assert [ts for ts, _ in snaps] == [REV1, REV2]
    assert skipped == ["1003: 1 members (implausible)"]
    ev = provider.membership_events(snaps)
    rows = {(r.symbol, r.member): (r.event_time, r.knowledge_time) for r in ev.itertuples()}
    assert rows[("TSTA", True)] == (pd.Timestamp("2010-01-04", tz="UTC"), REV1)
    assert rows[("TSTB", False)] == (REV2, REV2)  # removal: first revision without it
    assert (
        rows[("TSTC", True)] == (pd.Timestamp("2025-12-22", tz="UTC"),) * 2
    )  # listed in advance: known when it happens
    assert rows[("TSTD", True)] == (pd.Timestamp("2026-01-20", tz="UTC"), REV2)  # added before the list showed it
    valid, quarantine = validate("equities.us.universe", frame_to_table(ev, CAPABILITY_SCHEMAS["equities.us.universe"]))
    assert valid.num_rows == len(ev) == 5 and quarantine.num_rows == 0


def test_pageviews_and_missing_articles(fetcher):
    start, end = pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-03", tz="UTC")
    df = provider.pageviews(fetcher, "TSTA", "Test_Alpha_Inc.", start, end, NOW)
    assert df["views"].tolist() == [1200, 1350, 990]
    assert (df["knowledge_time"] == df["event_time"] + pd.Timedelta(hours=36)).all()
    valid, q = validate("alt.attention.pageviews", frame_to_table(df, CAPABILITY_SCHEMAS["alt.attention.pageviews"]))
    assert valid.num_rows == 3 and q.num_rows == 0
    assert provider.pageviews(fetcher, "TSTX", "Renamed_Article", start, end, NOW).empty
