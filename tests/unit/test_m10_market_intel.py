"""Comprehensive unit & causality tests for Milestone M10 (Gate G10)."""

from __future__ import annotations

import json
import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from control_plane.main import app as cp_app
from control_plane.scheduler import resolve_capabilities
from data_hub import main as dh_main
from data_hub.store import Store
from fastapi.testclient import TestClient
from qsp_core import market_intel, sim
from qsp_core.arrowio import frame_to_table
from qsp_core.contract import (
    CAPABILITY_SCHEMAS,
    DATA_CONTRACT_VERSION,
    NULLABLE_COLUMNS,
    PARTITIONED_CAPABILITIES,
    ModuleManifest,
)
from qsp_core.quality import validate
from qsp_sdk import QspClient


def test_data_contract_v1_1_capabilities_and_nullable_rules() -> None:
    assert DATA_CONTRACT_VERSION == "1.1"
    for cap in ("market.intraday.ohlcv", "market.flow.aggregates", "market.news.events"):
        assert cap in CAPABILITY_SCHEMAS
    assert "asset_class" in PARTITIONED_CAPABILITIES["market.intraday.ohlcv"]
    assert "trade_count" in NULLABLE_COLUMNS["market.flow.aggregates"]

    # Strict lag: knowledge_time == event_time MUST be quarantined on intraday bars & flow!
    ts = pd.Timestamp("2026-11-30 15:00:00", tz="UTC")
    bars = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "event_time": ts,
                "knowledge_time": ts,  # equal -> MUST quarantine
                "asset_class": "equity",
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 500.0,
                "trade_count": pd.NA,
                "taker_buy_notional": float("nan"),
            },
            {
                "symbol": "AAPL",
                "event_time": ts + pd.Timedelta(minutes=1),
                "knowledge_time": ts
                + pd.Timedelta(minutes=1, seconds=1),  # strictly > -> VALID even with NULL trade_count
                "asset_class": "equity",
                "open": 100.5,
                "high": 101.5,
                "low": 100.0,
                "close": 101.0,
                "volume": 600.0,
                "trade_count": pd.NA,
                "taker_buy_notional": float("nan"),
            },
        ]
    )
    bars["trade_count"] = bars["trade_count"].astype("Int64")
    valid, quar = validate("market.intraday.ohlcv", frame_to_table(bars, CAPABILITY_SCHEMAS["market.intraday.ohlcv"]))
    assert valid.num_rows == 1
    assert valid.column("trade_count")[0].as_py() is None
    assert quar.num_rows == 1
    assert "knowledge_not_after_bar_close" in str(quar.column("reason")[0].as_py())

    # Flow with NULL trade_count is accepted when knowledge_time > event_time; invalid sum/lag quarantined.
    flow = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "event_time": ts,
                "knowledge_time": ts,  # equal -> quarantine
                "asset_class": "equity",
                "method": "estimated",
                "bullish_notional": 100.0,
                "bearish_notional": 50.0,
                "total_notional": 150.0,
                "volume": 10.0,
                "trade_count": pd.NA,
            },
            {
                "symbol": "AAPL",
                "event_time": ts + pd.Timedelta(minutes=1),
                "knowledge_time": ts + pd.Timedelta(minutes=1, seconds=1),
                "asset_class": "equity",
                "method": "estimated",
                "bullish_notional": 120.0,
                "bearish_notional": 80.0,
                "total_notional": 200.0,
                "volume": 12.0,
                "trade_count": pd.NA,
            },
        ]
    )
    flow["trade_count"] = flow["trade_count"].astype("Int64")
    v_f, q_f = validate("market.flow.aggregates", frame_to_table(flow, CAPABILITY_SCHEMAS["market.flow.aggregates"]))
    assert v_f.num_rows == 1
    assert v_f.column("trade_count")[0].as_py() is None
    assert q_f.num_rows == 1
    assert "knowledge_not_after_bar_close" in str(q_f.column("reason")[0].as_py())


def test_bvc_flow_strict_causality_perturbation() -> None:
    n = 80
    rng = np.random.default_rng(7)
    ts = pd.date_range("2026-11-30 14:31:00", periods=n, freq="1min", tz="UTC")
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    vol = rng.uniform(100.0, 500.0, n)
    base = pd.DataFrame({"symbol": "AAPL", "event_time": ts, "asset_class": "equity", "close": px, "volume": vol})
    pert = base.copy()
    cut = 40
    pert.loc[cut:, "close"] = pert.loc[cut:, "close"] * 1.5
    pert.loc[cut:, "volume"] = pert.loc[cut:, "volume"] * 4.0

    f_base = market_intel.bvc_flow(base)
    f_pert = market_intel.bvc_flow(pert)
    pd.testing.assert_frame_equal(f_base.iloc[:cut].reset_index(drop=True), f_pert.iloc[:cut].reset_index(drop=True))
    assert (f_base["method"] == "estimated").all()
    assert f_base["trade_count"].isna().all()


def test_sentiment_scorer_fixture_and_topics() -> None:
    bench = market_intel.evaluate_sentiment_fixture()
    assert bench["n_samples"] >= 45
    assert bench["accuracy"] >= 0.85
    assert bench["macro_f1"] >= 0.85
    assert bench["lift_over_base_rate"] > 0.4

    neg = market_intel.score_headline("Lufthansa cuts guidance and issues profit warning")
    pos = market_intel.score_headline("ASML beats estimates and raises guidance on strong demand")
    assert neg["score"] <= -0.6
    assert pos["score"] >= 0.6
    assert market_intel.tag_topics("Bitcoin ETF inflows surge", "", ["BTCUSDT"]) == ["Crypto"]
    assert set(market_intel.tag_topics("Q3 earnings beats estimates and raises guidance")) == {"Earnings", "Guidance"}


def test_partitioned_capability_resolution_binance_and_yahoo() -> None:
    from control_plane.registry import Lease

    binance = Lease(
        manifest=ModuleManifest.model_validate(
            {
                "module_id": "binance",
                "kind": "source",
                "version": "0.1.0",
                "contract": "1.3",
                "data_modes": ["online"],
                "capabilities_provided": [
                    "crypto.spot.ohlcv",
                    "crypto.perp.funding",
                    "market.intraday.ohlcv",
                    "market.flow.aggregates",
                ],
                "partitions_provided": {
                    "market.intraday.ohlcv": ["crypto"],
                    "market.flow.aggregates": ["crypto"],
                },
                "ui": {"label": "Binance"},
            }
        ),
        instance_id="b1",
        lease_token="tok-b",
        lease_id="l-b",
    )
    yahoo = Lease(
        manifest=ModuleManifest.model_validate(
            {
                "module_id": "yahoo",
                "kind": "source",
                "version": "0.1.0",
                "contract": "1.3",
                "data_modes": ["online"],
                "capabilities_provided": ["equities.us.ohlcv", "market.intraday.ohlcv", "market.flow.aggregates"],
                "partitions_provided": {
                    "market.intraday.ohlcv": ["equity", "etf"],
                    "market.flow.aggregates": ["equity", "etf"],
                },
                "ui": {"label": "Yahoo"},
            }
        ),
        instance_id="y1",
        lease_token="tok-y",
        lease_id="l-y",
    )
    graph = resolve_capabilities([binance, yahoo], "online")
    assert graph["conflicts"] == {}
    assert set(graph["provided"]["market.intraday.ohlcv"]) == {"binance", "yahoo"}
    assert graph["partitions_provided"]["market.flow.aggregates"]["crypto"] == ["binance"]
    assert graph["partitions_provided"]["market.flow.aggregates"]["equity"] == ["yahoo"]


def test_store_partitioned_merkle_and_market_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    st = Store(tmp_path)
    monkeypatch.setattr(dh_main, "store", st)
    monkeypatch.setattr(dh_main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dh_main, "ADMIN_TOKEN", "adm-tok")
    monkeypatch.setattr(dh_main, "VIEWER_TOKEN", "view-tok")

    data = sim.generate_market_intelligence(2026)
    sid = st.open_session("simulator", "simulated", 2026, "m10-test", write="replace")["session_id"]
    for cap, df in data.items():
        valid, quar = validate(cap, frame_to_table(df, CAPABILITY_SCHEMAS[cap]))
        assert quar.num_rows == 0, f"unexpected quarantine on {cap}: {quar.to_pylist()[:2]}"
        st.add_batch(sid, cap, valid, quar)
    st.close_session(sid)
    snap = st.commit("simulated")
    assert st.verify(snap["snapshot_hash"])["verified"] is True
    assert set(snap["capabilities"]["market.intraday.ohlcv"]["units"]) == {
        "market.intraday.ohlcv/crypto",
        "market.intraday.ohlcv/equity",
        "market.intraday.ohlcv/etf",
    }

    client = TestClient(dh_main.app)
    hdr = {"Authorization": "Bearer view-tok"}

    # Missing as_of -> 400 on every market endpoint
    for ep in ("/v1/market/flow", "/v1/market/candles?symbol=AAPL", "/v1/market/news", "/v1/market/treemap"):
        assert client.get(ep, headers=hdr).status_code == 400

    # Backdated news invisible at 12:00Z, visible at 16:45Z
    pre = client.get("/v1/market/news?as_of=2026-11-30T12:00:00Z", headers=hdr).json()
    post = client.get("/v1/market/news?as_of=2026-11-30T16:45:00Z", headers=hdr).json()
    assert sim.M10_BACKDATED_ID not in [x["news_id"] for x in pre["items"]]
    assert sim.M10_BACKDATED_ID in [x["news_id"] for x in post["items"]]

    # Sorted by knowledge_time DESC
    kts = [x["knowledge_time"] for x in post["items"]]
    assert kts == sorted(kts, reverse=True)

    # Treemap intraday_ts > as_of -> 400
    assert (
        client.get(
            "/v1/market/treemap?as_of=2026-11-30T12:00:00Z&intraday_ts=2026-11-30T13:00:00Z",
            headers=hdr,
        ).status_code
        == 400
    )

    # Flow returns explicit method on every row
    flow = client.get("/v1/market/flow?as_of=2026-11-30T21:00:00Z", headers=hdr).json()
    assert len(flow["rows"]) >= 15
    assert all(r["method"] == "simulated" for r in flow["rows"])

    # Portfolio EUR treemap: visible from valuation_date onward, invisible before
    adm_hdr = {"Authorization": "Bearer adm-tok"}
    demo_payload = tomllib.loads(
        (Path(__file__).resolve().parents[2] / "config" / "portfolios" / "demo_portfolio.toml").read_text(
            encoding="utf-8"
        )
    )
    imp = client.post("/v1/portfolio/import", json=demo_payload, headers=adm_hdr)
    assert imp.status_code == 200
    tmap_pre = client.get(
        "/v1/market/treemap?as_of=2026-11-29T12:00:00Z&size_mode=portfolio_eur",
        headers=hdr,
    ).json()
    assert tmap_pre["sectors"] == []
    tmap_eur = client.get(
        "/v1/market/treemap?as_of=2026-11-30T17:00:00Z&size_mode=portfolio_eur",
        headers=hdr,
    ).json()
    assert tmap_eur["is_private"] is False
    assert len(tmap_eur["sectors"]) > 0
    total_eur = sum(c["size_value"] for s in tmap_eur["sectors"] for c in s["children"])
    assert math.isclose(total_eur, 10000.0, abs_tol=0.01)

    # Candles return closed bars + markers
    cand = client.get("/v1/market/candles?symbol=ASML.AS&interval=5m&as_of=2026-11-30T21:00:00Z", headers=hdr).json()
    assert len(cand["bars"]) > 10
    assert all(b["knowledge_time"] <= "2026-11-30T21:00:00Z" for b in cand["bars"])

    # Approve manual checklist (admin only)
    assert (
        client.post("/v1/portfolio/orders/approve", json={"method": "erc", "positions": []}, headers=hdr).status_code
        == 401
    )
    apr = client.post(
        "/v1/portfolio/orders/approve",
        json={"method": "erc", "positions": [{"symbol": "AAPL", "action": "buy", "delta_eur": 100.0}]},
        headers=adm_hdr,
    )
    assert apr.status_code == 200
    listed = client.get(f"/v1/portfolio/orders?as_of={apr.json()['as_of']}", headers=adm_hdr).json()
    assert listed["count"] == 1

    # Arrow IPC format parity on all 4 market endpoints
    for ep in (
        "/v1/market/flow?as_of=2026-11-30T21:00:00Z&format=arrow",
        "/v1/market/candles?symbol=AAPL&as_of=2026-11-30T21:00:00Z&format=arrow",
        "/v1/market/news?as_of=2026-11-30T21:00:00Z&format=arrow",
        "/v1/market/treemap?as_of=2026-11-30T21:00:00Z&format=arrow",
    ):
        ar = client.get(ep, headers=hdr)
        assert ar.status_code == 200
        assert "arrow" in ar.headers.get("content-type", "")
        assert len(ar.content) > 0

    # R&D hold-out ceiling returns 403 holdout_protected across all 4 market endpoints
    async def resolve_rnd(token: str):
        if token == "rnd-tok":
            return {"module_id": "rnd-alpha-lab", "kind": "rnd", "read_ceiling": "2026-03-31T00:00:00+00:00"}
        return None

    monkeypatch.setattr(dh_main, "_resolve_lease", resolve_rnd)
    dh_main._reader_cache.clear()
    rnd_hdr = {"Authorization": "Bearer rnd-tok"}
    for ep in (
        "/v1/market/flow?as_of=2026-11-30T21:00:00Z",
        "/v1/market/candles?symbol=AAPL&as_of=2026-11-30T21:00:00Z",
        "/v1/market/news?as_of=2026-11-30T21:00:00Z",
        "/v1/market/treemap?as_of=2026-11-30T21:00:00Z",
    ):
        rr = client.get(ep, headers=rnd_hdr)
        assert rr.status_code == 403
        assert "holdout_protected" in rr.text


def test_qsp_sdk_mock_transport_round_trips() -> None:
    import httpx
    from qsp_core.arrowio import table_to_ipc

    def handler(req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/api/control/v1/context":
            return httpx.Response(200, json={"mode": "simulated", "snapshot_hash": "abc"})
        if p.startswith("/api/data/v1/datasets/"):
            tbl = pa.table({"symbol": ["AAPL"], "close": [100.0]})
            return httpx.Response(200, content=table_to_ipc(tbl))
        if p == "/api/data/v1/market/flow":
            return httpx.Response(200, json={"rows": [{"symbol": "AAPL", "method": "simulated"}]})
        if p == "/api/data/v1/market/candles":
            return httpx.Response(200, json={"symbol": "AAPL", "bars": []})
        if p == "/api/data/v1/market/news":
            return httpx.Response(200, json={"items": []})
        if p == "/api/data/v1/market/treemap":
            return httpx.Response(200, json={"sectors": []})
        if p == "/api/data/v1/compare/summary":
            return httpx.Response(200, json={"strategies": []})
        if p.startswith("/api/data/v1/evaluation/"):
            return httpx.Response(200, json={"module_id": "strat-trend-carry"})
        return httpx.Response(404, text="not found")

    sdk = QspClient("http://test")
    sdk._client = httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler))
    assert sdk.context()["mode"] == "simulated"
    df = sdk.dataset("market.intraday.ohlcv", as_of="2026-11-30T21:00:00Z", symbols=["AAPL"])
    assert len(df) == 1
    assert sdk.market_flow(as_of="2026-11-30T21:00:00Z")["rows"][0]["method"] == "simulated"
    assert sdk.market_candles("AAPL", as_of="2026-11-30T21:00:00Z")["symbol"] == "AAPL"
    assert sdk.market_news(as_of="2026-11-30T21:00:00Z", topics=["Macro"], query="ecb")["items"] == []
    assert sdk.market_treemap(as_of="2026-11-30T21:00:00Z", intraday_ts="2026-11-30T15:00:00Z")["sectors"] == []
    assert sdk.compare_summary(as_of="2026-11-30T21:00:00Z")["strategies"] == []
    assert sdk.evaluation("strat-trend-carry")["module_id"] == "strat-trend-carry"
    sdk.close()


def test_control_plane_context_and_qsp_sdk_mandatory_as_of() -> None:
    cp = TestClient(cp_app)
    r = cp.get("/v1/context")
    assert r.status_code == 200
    body = r.json()
    assert "mode" in body and "flow_methods" in body and "registered_modules" in body

    sdk = QspClient("http://127.0.0.1:8088")
    with pytest.raises(ValueError, match="as_of"):
        sdk.dataset("market.intraday.ohlcv", as_of="")
    with pytest.raises(ValueError, match="as_of"):
        sdk.market_flow(as_of="  ")
    with pytest.raises(ValueError, match="as_of"):
        sdk.market_news(as_of="")
    with pytest.raises(ValueError, match="as_of"):
        sdk.market_treemap(as_of="")
    sdk.close()


def test_news_flow_manifest_and_conformance_basics() -> None:
    repo = Path(__file__).resolve().parents[2]
    m = json.loads((repo / "modules" / "sources" / "news-flow" / "module.manifest.json").read_text(encoding="utf-8"))
    parsed = ModuleManifest.model_validate(m)
    assert parsed.capabilities_provided == ["market.news.events"]
    assert parsed.egress is not None and "feeds.finance.yahoo.com" in parsed.egress.allow
    assert pa.types.is_list(CAPABILITY_SCHEMAS["market.news.events"].field("tickers").type)
