"""kenneth-french provider against synthetic library files: parsing, units, missing values, vintage stamping."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kenneth_french import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FixtureTransport, HttpFetcher
from qsp_core.quality import validate

FIX = Path(__file__).parent / "fixtures"
VINTAGE = pd.Timestamp("2026-01-20 21:24:11", tz="UTC")


@pytest.fixture
def frame():
    f = HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=0, min_interval=0)
    df, vintages = provider.fetch(f, pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2026-02-01", tz="UTC"))
    return df, vintages


def test_factors_are_decimals_with_contract_names(frame):
    df, _ = frame
    assert sorted(df["symbol"].unique()) == ["CMA", "HML", "MKT_RF", "MOM", "RF", "RMW", "SMB"]
    mkt = df[df["symbol"] == "MKT_RF"].set_index("event_time")["value"]
    assert mkt[pd.Timestamp("2025-12-30", tz="UTC")] == pytest.approx(-0.012)
    assert len(df) == 27  # 6 x 4 + 4 momentum days, minus one missing (-99.99) value


def test_knowledge_time_is_the_vintage_for_recent_days(frame):
    df, vintages = frame
    assert set(df["knowledge_time"]) == {VINTAGE, VINTAGE + pd.Timedelta(seconds=1)}
    assert (df["knowledge_time"] >= df["event_time"]).all()
    assert vintages["F-F_Momentum_Factor_daily_CSV.zip"].startswith("2026-01-20T21:24:12")


def test_old_days_get_the_publication_lag():
    days = pd.Series(pd.to_datetime(["2020-01-02", "2026-01-15"], utc=True))
    kt = provider.stamp_knowledge(days, provider.PUBLICATION_LAG, VINTAGE)
    assert kt.tolist() == [pd.Timestamp("2020-03-02", tz="UTC"), VINTAGE]


def test_rows_pass_the_contract(frame):
    df, _ = frame
    valid, quarantine = validate("equities.us.factors", frame_to_table(df, CAPABILITY_SCHEMAS["equities.us.factors"]))
    assert valid.num_rows == 27 and quarantine.num_rows == 0
