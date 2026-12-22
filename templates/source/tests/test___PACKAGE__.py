"""Template tests: the provider parses its fixtures into rows that pass Data Contract v1 unchanged."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from __PACKAGE__ import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FixtureTransport, HttpFetcher
from qsp_core.quality import validate

FIX = Path(__file__).parent / "fixtures"


def test_provider_output_passes_the_contract():
    f = HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=0, min_interval=0)
    now = pd.Timestamp("2026-01-06", tz="UTC")
    df = provider.fetch(f, pd.Timestamp("2025-12-01", tz="UTC"), now)
    assert len(df) == 4
    assert (df["knowledge_time"] >= df["event_time"]).all() and (df["knowledge_time"] <= now).all()
    valid, quarantine = validate(provider.CAPABILITY, frame_to_table(df, CAPABILITY_SCHEMAS[provider.CAPABILITY]))
    assert valid.num_rows == len(df) and quarantine.num_rows == 0
