"""Unit tests for M5.5 online equities backfill, Wikipedia presets, and S1/S2 online gating."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT / "modules" / "sources" / "yahoo" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "sources" / "wikipedia" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "strategies" / "strat-cluster-momentum" / "src"))
sys.path.insert(0, str(ROOT / "modules" / "strategies" / "strat-sentiment" / "src"))

from cluster_momentum import logic as s1_logic  # noqa: E402
from cluster_momentum import main as s1_main  # noqa: E402
from qsp_cli.conformance import module_issues  # noqa: E402
from qsp_core.bitemporal import PointInTimeView  # noqa: E402
from qsp_core.ingest import HttpFetcher  # noqa: E402
from sentiment import logic as s2_logic  # noqa: E402
from sentiment import main as s2_main  # noqa: E402
from wikipedia_source import main as wiki_main  # noqa: E402
from yahoo_source import main as yahoo_main  # noqa: E402
from yahoo_source import provider as yahoo_provider  # noqa: E402
from yahoo_source.universes import DEFAULT_SYMBOLS, SP100_SYMBOLS, SP500_SYMBOLS, resolve_symbols, yahoo_ticker  # noqa: E402


def _chart_payload(dates: list[str], base: float = 100.0) -> dict[str, Any]:
    ts = [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in dates]
    closes = [base + i for i in range(len(dates))]
    return {
        "chart": {
            "result": [
                {
                    "meta": {"gmtoffset": -18000},
                    "timestamp": ts,
                    "indicators": {
                        "quote": [
                            {
                                "open": [c - 0.5 for c in closes],
                                "high": [c + 1.0 for c in closes],
                                "low": [c - 1.0 for c in closes],
                                "close": closes,
                                "volume": [1_000_000.0] * len(dates),
                            }
                        ],
                        "adjclose": [{"adjclose": closes}],
                    },
                }
            ],
            "error": None,
        }
    }


def _sp500_dataset(
    n_symbols: int = 24,
    start: str = "2018-01-01",
    end: str = "2024-03-31",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, end, tz="UTC") + pd.Timedelta(hours=21)
    symbols = ["BRK.B", *[f"EQ{i:03d}" for i in range(1, n_symbols)]]
    as_of = sessions[-1] + pd.Timedelta(days=3)

    ohlcv_rows = []
    uni_rows = []
    pv_rows = []
    for i, sym in enumerate(symbols):
        rets = rng.normal(0.0004, 0.015, size=len(sessions))
        px = (50.0 + i * 2.0) * np.cumprod(1.0 + rets)
        vol = rng.uniform(5e5, 5e6, size=len(sessions))
        ohlcv_rows.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": sessions,
                    "knowledge_time": sessions,
                    "open": px * 0.998,
                    "high": px * 1.01,
                    "low": px * 0.99,
                    "close": px,
                    "adj_close": px,
                    "volume": vol,
                }
            )
        )
        uni_rows.append(
            {
                "symbol": sym,
                "event_time": sessions[0] - pd.Timedelta(days=30),
                "knowledge_time": sessions[0] - pd.Timedelta(days=30),
                "index_id": "SP500",
                "member": True,
                "security": f"Company {sym}",
                "sector": ["Technology", "Financials", "Health Care", "Industrials"][i % 4],
                "article": sym.replace(".", "_"),
            }
        )
        days = pd.date_range(start, end, freq="1D", tz="UTC")
        views = np.maximum(100, rng.poisson(1000 + i * 50, size=len(days)))
        pv_rows.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": days,
                    "knowledge_time": days + pd.Timedelta(hours=36),
                    "article": sym.replace(".", "_"),
                    "views": views.astype("int64"),
                }
            )
        )

    factors_rows = []
    for fac in ("MKT_RF", "SMB", "HML", "RMW", "CMA", "RF"):
        vals = rng.normal(0.0002, 0.008, size=len(sessions)) if fac != "RF" else np.full(len(sessions), 0.0001)
        factors_rows.append(
            pd.DataFrame(
                {
                    "symbol": fac,
                    "event_time": sessions,
                    "knowledge_time": sessions + pd.Timedelta(days=1),
                    "value": vals,
                }
            )
        )

    rates = pd.DataFrame(
        {
            "symbol": "DTB3",
            "event_time": sessions,
            "knowledge_time": sessions + pd.Timedelta(days=1),
            "value": np.full(len(sessions), 0.03),
        }
    )

    return (
        pd.concat(ohlcv_rows, ignore_index=True),
        pd.DataFrame(uni_rows),
        pd.concat(factors_rows, ignore_index=True),
        rates,
        pd.concat(pv_rows, ignore_index=True),
        as_of,
    )


class _FakeSourceContext:
    def __init__(self, coverage: dict[str, pd.Timestamp] | None = None) -> None:
        self._coverage = coverage or {}
        self.opened: list[str] = []
        self.closed = False
        self.pushed: list[tuple[str, pd.DataFrame]] = []
        self.push_threads: set[int] = set()
        self.stats: dict[str, dict[str, int]] = {}
        self.coverage_calls = 0

    def open(self, write: str = "append") -> str:
        self.opened.append(write)
        return "sess-test-1"

    def wants(self, capability: str) -> bool:
        return capability == "equities.us.ohlcv"

    def coverage(self, capability: str) -> dict[str, pd.Timestamp]:
        self.coverage_calls += 1
        return dict(self._coverage)

    def push_frame(self, capability: str, df: pd.DataFrame) -> dict[str, int]:
        self.push_threads.add(threading.get_ident())
        self.pushed.append((capability, df.copy()))
        agg = self.stats.setdefault(capability, {"accepted": 0})
        agg["accepted"] += len(df)
        return {"accepted": len(df)}

    def close(self) -> dict[str, str]:
        self.closed = True
        return {"session_id": "sess-test-1"}


def test_yahoo_ticker_mapping_and_universes() -> None:
    assert yahoo_ticker("BRK.B") == "BRK-B"
    assert yahoo_ticker("BF.B") == "BF-B"
    assert yahoo_ticker("brk.b") == "BRK-B"
    assert yahoo_ticker("AAPL") == "AAPL"

    assert len(SP100_SYMBOLS) == 100
    assert len(set(SP100_SYMBOLS)) == 100
    assert all(s == s.upper() for s in SP100_SYMBOLS)
    assert "BRK.B" in SP100_SYMBOLS

    assert len(SP500_SYMBOLS) >= 500
    assert len(set(SP500_SYMBOLS)) == len(SP500_SYMBOLS)
    assert all(s == s.upper() for s in SP500_SYMBOLS)
    assert set(SP100_SYMBOLS) <= set(SP500_SYMBOLS)
    assert "BRK.B" in SP500_SYMBOLS
    assert "BF.B" in SP500_SYMBOLS

    # Wikipedia's decoupled SP100 constant must stay in lockstep with Yahoo's.
    assert wiki_main.SP100_SYMBOLS == SP100_SYMBOLS

    assert resolve_symbols("sp100") == list(SP100_SYMBOLS)
    assert resolve_symbols("SP100") == list(SP100_SYMBOLS)
    assert resolve_symbols("sp500") == list(SP500_SYMBOLS)
    assert resolve_symbols("  SP500 ") == list(SP500_SYMBOLS)
    assert resolve_symbols("aapl, brk.b , SPY ") == ["AAPL", "BRK.B", "SPY"]
    assert resolve_symbols(DEFAULT_SYMBOLS) == [
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "EEM",
        "TLT",
        "IEF",
        "GLD",
        "DBC",
        "VNQ",
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "GOOGL",
    ]


def test_yahoo_daily_bars_maps_dot_ticker_in_url_and_keeps_canonical_symbol() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        return httpx.Response(200, json=_chart_payload(["2026-01-05 14:30", "2026-01-06 14:30"]))

    fetcher = HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda _s: None, retries=0, min_interval=0)
    try:
        df = yahoo_provider.daily_bars(
            fetcher, "BRK.B", pd.Timestamp("2026-01-01", tz="UTC"), pd.Timestamp("2026-01-10", tz="UTC")
        )
    finally:
        fetcher.close()

    assert seen_paths == ["/v8/finance/chart/BRK-B"]
    assert len(df) == 2
    assert set(df["symbol"]) == {"BRK.B"}


def test_yahoo_incremental_and_worker_resolution() -> None:
    assert yahoo_main.is_incremental("auto", 15) is False
    assert yahoo_main.is_incremental("auto", 25) is False
    assert yahoo_main.is_incremental("auto", 26) is True
    assert yahoo_main.is_incremental("true", 5) is True
    assert yahoo_main.is_incremental("false", 500) is False

    assert yahoo_main.resolve_workers("auto", 15) == 1
    assert yahoo_main.resolve_workers("auto", 25) == 1
    assert yahoo_main.resolve_workers("auto", 100) == 4
    assert yahoo_main.resolve_workers("2", 100) == 2
    assert yahoo_main.resolve_workers("16", 100) == 4
    assert yahoo_main.resolve_workers("0", 100) == 1


def test_yahoo_refresh_incremental_coverage_window_and_thread_safe_push(monkeypatch: pytest.MonkeyPatch) -> None:
    start = pd.Timestamp("2015-01-01", tz="UTC")
    last_aapl = pd.Timestamp("2026-01-10 21:00", tz="UTC")
    expected_period1_aapl = int((last_aapl - pd.Timedelta(days=35)).timestamp())
    expected_period1_brk = int(start.timestamp())

    seen_params: dict[str, int] = {}
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        sym = request.url.path.rsplit("/", 1)[-1]
        p1 = int(request.url.params["period1"])
        with lock:
            seen_params[sym] = p1
        return httpx.Response(200, json=_chart_payload(["2026-01-08 14:30"]))

    def fake_from_env(**_kw: Any) -> HttpFetcher:
        return HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda _s: None, retries=0, min_interval=0)

    monkeypatch.setenv("QSP_YAHOO_SYMBOLS", "AAPL,BRK.B")
    monkeypatch.setenv("QSP_YAHOO_START", "2015-01-01")
    monkeypatch.setenv("QSP_YAHOO_INCREMENTAL", "true")
    monkeypatch.setenv("QSP_YAHOO_WORKERS", "2")
    monkeypatch.setattr(yahoo_main.HttpFetcher, "from_env", staticmethod(fake_from_env))

    ctx = _FakeSourceContext(coverage={"AAPL": last_aapl})
    caller_thread = threading.get_ident()
    result = yahoo_main.refresh(ctx)  # type: ignore[arg-type]

    assert result["incremental"] is True
    assert result["workers"] == 2
    assert ctx.coverage_calls == 1
    assert ctx.opened == ["append"]
    assert ctx.closed is True
    assert seen_params["AAPL"] == expected_period1_aapl
    assert seen_params["BRK-B"] == expected_period1_brk
    assert ctx.push_threads == {caller_thread}
    pushed_syms = {str(df["symbol"].iloc[0]) for _, df in ctx.pushed}
    assert pushed_syms == {"AAPL", "BRK.B"}


def test_yahoo_refresh_auto_small_universe_is_full_reread(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_p1: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sym = request.url.path.rsplit("/", 1)[-1]
        seen_p1[sym] = int(request.url.params["period1"])
        return httpx.Response(200, json=_chart_payload(["2026-01-08 14:30"]))

    def fake_from_env(**_kw: Any) -> HttpFetcher:
        return HttpFetcher(transport=httpx.MockTransport(handler), sleep=lambda _s: None, retries=0, min_interval=0)

    monkeypatch.setenv("QSP_YAHOO_SYMBOLS", "SPY,AAPL")
    monkeypatch.setenv("QSP_YAHOO_START", "2015-01-01")
    monkeypatch.setenv("QSP_YAHOO_INCREMENTAL", "auto")
    monkeypatch.setenv("QSP_YAHOO_WORKERS", "auto")
    monkeypatch.setattr(yahoo_main.HttpFetcher, "from_env", staticmethod(fake_from_env))

    ctx = _FakeSourceContext(coverage={"AAPL": pd.Timestamp("2026-01-10 21:00", tz="UTC")})
    result = yahoo_main.refresh(ctx)  # type: ignore[arg-type]

    assert result["incremental"] is False
    assert result["workers"] == 1
    assert ctx.coverage_calls == 0
    assert seen_p1["AAPL"] == int(pd.Timestamp("2015-01-01", tz="UTC").timestamp())


def test_wikipedia_symbol_presets() -> None:
    idx = pd.Index(["AAPL", "MSFT", "BRK.B", "ZZZ", *[f"S{i:03d}" for i in range(200)]])
    sp100_hit = wiki_main.resolve_wikipedia_symbols("sp100", idx)
    assert sp100_hit == ["AAPL", "MSFT", "BRK.B"]

    all_capped = wiki_main.resolve_wikipedia_symbols("all", idx)
    assert len(all_capped) == 150
    assert all_capped == sorted(idx)[:150]

    assert wiki_main.resolve_wikipedia_symbols("aapl, brk.b, ZZZ", idx) == ["AAPL", "BRK.B", "ZZZ"]


def test_s1_s2_conditional_online_manifest_and_compose(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = [
        ("modules/strategies/strat-cluster-momentum", s1_main),
        ("modules/strategies/strat-sentiment", s2_main),
    ]
    for rel, mod in pairs:
        mpath = ROOT / rel / "module.manifest.json"
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        assert raw["data_modes"] == ["simulated", "hybrid", "replay"]

        compose = yaml.safe_load((ROOT / rel / "docker-compose.yml").read_text(encoding="utf-8"))
        svc = next(iter(compose["services"].values()))
        env = svc["environment"]
        assert env["QSP_ONLINE_EQUITIES"] == "${QSP_ONLINE_EQUITIES:-${QSP_HTTP_CONTACT:+1}}"
        assert "QSP_HTTP_CONTACT" not in env

        monkeypatch.delenv("QSP_ONLINE_EQUITIES", raising=False)
        assert mod.build_manifest(str(mpath)).data_modes == ["simulated", "hybrid", "replay"]

        for truthy in ("1", "true", "YES"):
            monkeypatch.setenv("QSP_ONLINE_EQUITIES", truthy)
            modes = mod.build_manifest(str(mpath)).data_modes
            assert modes == ["simulated", "hybrid", "replay", "online"]

        for falsy in ("", "0", "false"):
            monkeypatch.setenv("QSP_ONLINE_EQUITIES", falsy)
            assert mod.build_manifest(str(mpath)).data_modes == ["simulated", "hybrid", "replay"]


def test_s1_and_s2_end_to_end_on_sp500_bitemporal_dataset() -> None:
    ohlcv, uni, factors, rates, pageviews, as_of = _sp500_dataset()
    v_ohlcv = PointInTimeView(ohlcv, as_of, ("symbol",))
    v_uni = PointInTimeView(uni, as_of, ("index_id", "symbol"))
    v_factors = PointInTimeView(factors, as_of, ("symbol",))
    v_rates = PointInTimeView(rates, as_of, ("symbol",))
    v_pv = PointInTimeView(pageviews, as_of, ("symbol",))

    res_s1 = s1_logic.run(
        v_ohlcv,
        v_uni,
        v_factors,
        v_rates,
        {**s1_logic.DEFAULTS, "index_id": "SP500"},
        with_grid=False,
        with_waterfall=False,
    )
    assert res_s1["diagnostics"]["index_id_resolved"] == "SP500"
    assert not res_s1["book"].empty
    assert res_s1["book"]["gross_return"].notna().all()

    res_s2 = s2_logic.run(
        v_ohlcv,
        v_uni,
        v_pv,
        {**s2_logic.DEFAULTS, "index_id": "SP500"},
        with_grid=False,
        with_waterfall=False,
    )
    assert res_s2["diagnostics"]["index_id_resolved"] == "SP500"
    assert not res_s2["book"].empty
    assert res_s2["book"]["gross_return"].notna().all()


def test_owned_modules_conform() -> None:
    for rel in (
        "modules/sources/yahoo",
        "modules/sources/wikipedia",
        "modules/strategies/strat-cluster-momentum",
        "modules/strategies/strat-sentiment",
    ):
        assert module_issues(ROOT / rel, ROOT) == [], rel

    wiki_compose = yaml.safe_load((ROOT / "modules/sources/wikipedia/docker-compose.yml").read_text(encoding="utf-8"))
    assert wiki_compose["services"]["wikipedia"]["environment"]["QSP_WIKIPEDIA_MAX_ARTICLES"] == (
        "${QSP_WIKIPEDIA_MAX_ARTICLES:-150}"
    )
    yahoo_compose = yaml.safe_load((ROOT / "modules/sources/yahoo/docker-compose.yml").read_text(encoding="utf-8"))
    yahoo_env = yahoo_compose["services"]["yahoo"]["environment"]
    assert yahoo_env["QSP_YAHOO_INCREMENTAL"] == "${QSP_YAHOO_INCREMENTAL:-auto}"
    assert yahoo_env["QSP_YAHOO_WORKERS"] == "${QSP_YAHOO_WORKERS:-auto}"
