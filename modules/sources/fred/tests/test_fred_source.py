"""fred provider against synthetic fixtures: FRED with a key, Treasury without, units, lag, key never leaks."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fred_source import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FetchError, FixtureTransport, HttpFetcher
from qsp_core.quality import validate

FIX = Path(__file__).parent / "fixtures"
NOW = pd.Timestamp("2026-01-05 12:00", tz="UTC")


@pytest.fixture
def fetcher():
    return HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda s: None, retries=0, min_interval=0)


def test_treasury_fallback_is_decimal_and_lagged(fetcher):
    df = provider.treasury_bills(fetcher, pd.Timestamp("2025-12-30", tz="UTC"), NOW)
    assert df["symbol"].unique().tolist() == ["TBILL13W"]
    assert df["value"].tolist() == pytest.approx([0.0409, 0.0410, 0.0407])  # 2 Jan has no 13-week print
    first = df.iloc[0]
    assert first["knowledge_time"] == first["event_time"] + pd.Timedelta(days=1)
    assert df.iloc[-1]["knowledge_time"] == NOW  # 5 Jan + 1 day lies in the future: known "now"
    valid, quarantine = validate("macro.us.rates", frame_to_table(df, CAPABILITY_SCHEMAS["macro.us.rates"]))
    assert valid.num_rows == 3 and quarantine.num_rows == 0


def test_fred_with_key_skips_missing_days(fetcher):
    df = provider.fred_series(fetcher, "test-key", "DTB3", pd.Timestamp("2026-01-01", tz="UTC"), NOW)
    assert df["symbol"].unique().tolist() == ["DTB3"]
    assert df["value"].tolist() == pytest.approx([0.0407, 0.0406])


def test_a_rejected_key_does_not_leak_into_the_error(fetcher):
    with pytest.raises(FetchError) as exc:
        provider.fred_series(fetcher, "wrong-secret-key", "DTB3", pd.Timestamp("2026-01-01", tz="UTC"), NOW)
    assert "wrong-secret-key" not in str(exc.value)


def test_volatile_fred_key_override_and_wipe(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from fred_source import main as fred_main

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    fred_main._VOLATILE_FRED_KEY = None
    app = FastAPI()
    fred_main.configure_app(app, None)  # type: ignore[arg-type]
    client = TestClient(app)

    probe_secret = "-".join(("unit", "test", "fred", "override", "fixture"))
    r_set = client.post("/v1/settings", json={"fred_api_key": probe_secret, "wipe": False})
    assert r_set.status_code == 200
    assert probe_secret not in r_set.text
    ks = r_set.json()["key_status"]["FRED_API_KEY"]
    assert ks["configured"] is True
    assert ks["source"] == "volatile_ram"
    assert str(ks["fingerprint"]).startswith("sha256:")
    assert fred_main.api_key() == probe_secret

    r_wipe = client.post("/v1/settings", json={"wipe": True})
    assert r_wipe.status_code == 200
    assert r_wipe.json()["key_status"]["FRED_API_KEY"]["configured"] is False
    assert r_wipe.json()["key_status"]["FRED_API_KEY"]["source"] == "fallback"
    assert fred_main.api_key() is None
