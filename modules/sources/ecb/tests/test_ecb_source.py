"""ECB source unit tests against synthetic offline fixtures."""

from pathlib import Path

from ecb_source import provider
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import CAPABILITY_SCHEMAS
from qsp_core.ingest import FixtureTransport, HttpFetcher
from qsp_core.quality import validate

FIX = Path(__file__).parent / "fixtures"


def test_ecb_fx_and_estr_fixtures():
    fetcher = HttpFetcher(transport=FixtureTransport(FIX), sleep=lambda _s: None, retries=0, min_interval=0)
    fx = provider.fetch_fx(fetcher)
    assert len(fx) == 10
    assert (fx["event_time"].dt.hour == 15).all()
    assert (fx["knowledge_time"] == fx["event_time"]).all()
    valid, q = validate("fx.eur.reference", frame_to_table(fx, CAPABILITY_SCHEMAS["fx.eur.reference"]))
    assert valid.num_rows == 10 and q.num_rows == 0

    estr = provider.fetch_estr(fetcher)
    assert len(estr) == 2
    assert (estr["knowledge_time"] > estr["event_time"]).all()
    assert abs(float(estr["value"].iloc[0]) - 0.0241) < 1e-12
    valid2, q2 = validate("macro.eu.rates", frame_to_table(estr, CAPABILITY_SCHEMAS["macro.eu.rates"]))
    assert valid2.num_rows == 2 and q2.num_rows == 0
