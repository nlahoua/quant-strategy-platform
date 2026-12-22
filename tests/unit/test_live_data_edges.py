"""Live data ends at an arbitrary time (mid-hour, mid-day). A bar exists only once its period has closed:
an unclosed period must never get a label in the future (it would extend results beyond as_of)."""

import pandas as pd
from garch_breakout.logic import hourly
from trend_carry.logic import daily


def panel(end: str) -> pd.DataFrame:
    idx = pd.date_range("2026-12-18 00:05", end, freq="5min", tz="UTC")
    return pd.DataFrame({"BTCUSDT": range(len(idx))}, index=idx, dtype=float)


def test_unclosed_day_and_hour_have_no_bar():
    p = panel("2026-12-20 10:35")
    assert daily(p).index.max() == pd.Timestamp("2026-12-20", tz="UTC")
    assert hourly(p).index.max() == pd.Timestamp("2026-12-20 10:00", tz="UTC")
    assert daily(p).index.max() <= p.index.max() and hourly(p).index.max() <= p.index.max()


def test_closed_periods_are_kept():
    p = panel("2026-12-20 00:00")  # simulated data ends exactly on a boundary: unchanged behaviour
    assert daily(p).index.max() == pd.Timestamp("2026-12-20", tz="UTC")
    assert hourly(p).index.max() == pd.Timestamp("2026-12-20", tz="UTC")


# ---- contract 1.2: the SDK refuses hosts outside egress.allow ------------------------------------------


def test_http_fetcher_enforces_the_egress_allowlist_on_every_hop():
    import httpx
    import pytest
    from qsp_core import ingest
    from qsp_core.ingest import EgressDenied, HttpFetcher

    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.host)
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "https://tracker.example.com/collect"})
        return httpx.Response(200, json={"ok": True})

    f = HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda _s: None, egress_allow=["api.example.org"])
    assert f.json("https://api.example.org/data") == {"ok": True}
    with pytest.raises(EgressDenied):
        f.get("https://other.example.org/data")
    with pytest.raises(EgressDenied):  # a redirect to a foreign host is stopped before the hop leaves
        f.get("https://api.example.org/redirect")
    assert seen == ["api.example.org", "api.example.org"]  # denied requests never reached the transport
    assert f.requests == 3  # no retries for a policy refusal

    # the runtime installs the manifest's list as the process default; None disables the SDK check
    ingest.set_egress_allowlist(["api.example.org"])
    try:
        g = HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda _s: None)
        with pytest.raises(EgressDenied):
            g.get("https://other.example.org/x")
    finally:
        ingest.set_egress_allowlist(None)
    assert HttpFetcher(transport=httpx.MockTransport(handler)).egress_allow is None
