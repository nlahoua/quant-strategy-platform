"""M4: features, clustering and portfolio blocks (parity with scikit-learn), the synthetic equity market, the
cluster-momentum strategy (causality), data-mode scheduling and the mixed-calendar alignment of the compare-engine."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from qsp_core import cluster, features, portfolio, sim
from qsp_core.bitemporal import PointInTimeView

# ---- features -------------------------------------------------------------------------------------------------


def _ohlc(seed: int = 3, n: int = 300) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, 2)), axis=0)), columns=["A", "B"])
    open_ = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.002, (n, 2)))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, (n, 2))))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, (n, 2))))
    return {"open": open_, "high": high, "low": low, "close": close}


def _wilder_loop(x: np.ndarray, n: int) -> np.ndarray:
    """Textbook recursion: the EMA with alpha = 1/n, started at the first value, reported after n values."""
    out = np.full(len(x), np.nan)
    m = None
    for i, v in enumerate(x):
        m = v if m is None else m + (v - m) / n
        if i >= n - 1:
            out[i] = m
    return out


def test_rsi_and_atr_follow_wilder():
    b = _ohlc()
    c = b["close"]["A"].to_numpy()
    d = np.diff(c, prepend=np.nan)[1:]
    up, down = _wilder_loop(np.maximum(d, 0), 14), _wilder_loop(np.maximum(-d, 0), 14)
    expect = 100 - 100 / (1 + up / down)
    got = features.rsi(b["close"], 14)["A"].to_numpy()[1:]
    np.testing.assert_allclose(got, expect, rtol=1e-12, equal_nan=True)
    assert np.nanmin(got) >= 0 and np.nanmax(got) <= 100

    h, lo, cl = (b[k]["B"].to_numpy() for k in ("high", "low", "close"))
    tr = np.maximum(h[1:] - lo[1:], np.maximum(np.abs(h[1:] - cl[:-1]), np.abs(lo[1:] - cl[:-1])))
    got = features.atr(b["high"], b["low"], b["close"], 14)["B"].to_numpy()
    # the first bar has no previous close and no true range: the average starts one bar later
    np.testing.assert_allclose(got[1:], _wilder_loop(tr, 14), rtol=1e-12, equal_nan=True)
    assert np.isnan(got[:14]).all()


def test_garman_klass_bollinger_macd():
    b = _ohlc()
    gk = features.garman_klass(b["open"], b["high"], b["low"], b["close"])
    o, h, lo, c = (b[k].iloc[50, 0] for k in ("open", "high", "low", "close"))
    assert gk.iloc[50, 0] == pytest.approx(0.5 * math.log(h / lo) ** 2 - (2 * math.log(2) - 1) * math.log(c / o) ** 2)
    low, mid, high = features.bollinger(b["close"], 20, 2.0)
    window = b["close"].iloc[30:50, 1].to_numpy()
    assert mid.iloc[49, 1] == pytest.approx(window.mean())
    assert high.iloc[49, 1] - mid.iloc[49, 1] == pytest.approx(2 * window.std(ddof=0))
    assert mid.iloc[18].isna().all() and low.iloc[19].notna().all()
    m = features.macd(b["close"])
    ref = b["close"].ewm(span=12, adjust=False).mean() - b["close"].ewm(span=26, adjust=False).mean()
    np.testing.assert_allclose(m.iloc[25:].to_numpy(), ref.iloc[25:].to_numpy(), rtol=1e-12)
    assert m.iloc[:25].isna().all().all()


def test_features_are_causal_and_keep_gaps():
    b = _ohlc()
    c = b["close"].copy()
    c.iloc[:40, 1] = np.nan  # listed later
    full = features.rsi(c, 14)
    cut = features.rsi(c.iloc[:200], 14)
    pd.testing.assert_frame_equal(full.iloc[:200], cut)
    assert full.iloc[:54, 1].isna().all() and full.iloc[55, 1] == full.iloc[55, 1]


# ---- clustering and portfolio: parity with scikit-learn ----------------------------------------------------------

sk = pytest.importorskip("sklearn")


def _blobs(seed: int = 5, k: int = 4, n: int = 240, d: int = 6) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 3, (k, d))
    truth = rng.integers(0, k, n)
    return centres[truth] + rng.normal(0, 1.0, (n, d)), truth


def test_kmeans_matches_sklearn_lloyd():
    from sklearn.cluster import KMeans

    x, _ = _blobs()
    init = x[[0, 1, 2, 3]]
    ours = cluster.kmeans(x, init, max_iter=300, tol=0.0)
    ref = KMeans(n_clusters=4, init=init, n_init=1, algorithm="lloyd", tol=0.0, max_iter=300).fit(x)
    np.testing.assert_array_equal(ours.labels, ref.labels_)
    np.testing.assert_allclose(ours.centers, ref.cluster_centers_, atol=1e-10)
    assert ours.inertia == pytest.approx(ref.inertia_, rel=1e-10)


def test_silhouette_and_adjusted_rand_match_sklearn():
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    x, truth = _blobs(k=3)
    labels = cluster.kmeans(x, x[:3], tol=0.0).labels
    assert cluster.silhouette(x, labels) == pytest.approx(silhouette_score(x, labels), abs=1e-12)
    rng = np.random.default_rng(1)
    noisy = np.where(rng.random(len(truth)) < 0.3, rng.integers(0, 3, len(truth)), truth)
    assert cluster.adjusted_rand(truth, noisy) == pytest.approx(adjusted_rand_score(truth, noisy), abs=1e-12)
    assert cluster.adjusted_rand(truth, (truth + 1) % 3) == pytest.approx(1.0)  # label names do not matter


def test_ledoit_wolf_matches_sklearn():
    from sklearn.covariance import ledoit_wolf

    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (60, 25)) + rng.normal(0, 0.01, (60, 1))  # T barely above N: shrinkage matters
    cov, delta = portfolio.ledoit_wolf(x)
    ref_cov, ref_delta = ledoit_wolf(x)
    assert delta == pytest.approx(ref_delta, abs=1e-12)
    np.testing.assert_allclose(cov, ref_cov, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(portfolio.sample_cov(x), np.cov(x.T, ddof=0), rtol=1e-12)


def test_max_sharpe_respects_bounds_and_beats_a_grid():
    rng = np.random.default_rng(4)
    a = rng.normal(0, 0.01, (250, 3))
    mu, cov = np.array([0.10, 0.06, 0.02]), np.cov(a.T) * 252
    res = portfolio.max_sharpe(mu, cov, lower=0.05, upper=0.7, rf=0.01)
    w = res.weights
    assert res.ok and w.sum() == pytest.approx(1.0) and w.min() >= 0.05 - 1e-9 and w.max() <= 0.7 + 1e-9

    def sr(v):
        return (v @ mu - 0.01) / math.sqrt(v @ cov @ v)

    best = max(
        sr(np.array([x, y, 1 - x - y]))
        for x in np.linspace(0.05, 0.7, 66)
        for y in np.linspace(0.05, 0.7, 66)
        if 0.05 - 1e-12 <= 1 - x - y <= 0.7 + 1e-12
    )
    assert sr(w) >= best - 1e-6


def test_max_sharpe_falls_back_to_equal_weights():
    cov = np.eye(4) * 0.04
    infeasible = portfolio.max_sharpe(np.full(4, 0.1), cov, lower=0.3, upper=1.0)
    assert not infeasible.ok and np.allclose(infeasible.weights, 0.25) and "bound" in infeasible.reason
    no_tangency = portfolio.max_sharpe(np.full(4, 0.01), cov, rf=0.05)
    assert not no_tangency.ok and np.allclose(no_tangency.weights, 0.25)
    assert portfolio.effective_n(np.full(8, 1 / 8)) == pytest.approx(8.0)
    assert portfolio.effective_n(np.array([1.0, 0, 0])) == pytest.approx(1.0)


# ---- synthetic equity market ------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def market():
    return sim.generate_all(2026)


def test_equities_leave_the_crypto_market_bit_identical(market):
    crypto = sim.generate_market(2026)
    for cap in ("crypto.spot.ohlcv", "crypto.perp.funding"):
        pd.testing.assert_frame_equal(market[cap].reset_index(drop=True), crypto[cap].reset_index(drop=True))
    rates = market["macro.us.rates"]
    recent = crypto["macro.us.rates"]
    tail = rates[rates["event_time"] >= recent["event_time"].min()].reset_index(drop=True)
    pd.testing.assert_frame_equal(tail, recent.reset_index(drop=True))
    assert rates["event_time"].min() < pd.Timestamp("2010-02-01", tz="UTC")


def test_equity_universe_is_point_in_time_with_survivorship(market):
    uni = market["equities.us.universe"]
    bars = market["equities.us.ohlcv"]
    assert (uni["knowledge_time"] >= uni["event_time"]).all()
    assert (uni["knowledge_time"] - uni["event_time"]).max() <= pd.Timedelta(days=3)
    # replaying the events keeps exactly 200 members after every review
    members: set[str] = set()
    for _, day in uni.sort_values(["event_time", "member"]).groupby("event_time"):
        for row in day.itertuples():
            (members.add if row.member else members.discard)(row.symbol)
        assert len(members) == sim.EQ_MEMBERS
    removed = set(uni.loc[~uni["member"], "symbol"])
    last_bar = bars.groupby("symbol")["event_time"].max()
    delisted = set(last_bar[last_bar < bars["event_time"].max() - pd.Timedelta(days=10)].index)
    assert delisted and delisted <= removed  # only names that left the index stop trading
    assert not delisted & members  # today's list hides them: survivorship bias of the course setup


def test_factor_library_has_momentum_and_a_publication_lag(market):
    f = market["equities.us.factors"]
    assert set(f["symbol"]) == {"MKT_RF", "SMB", "HML", "RMW", "CMA", "MOM", "RF"}
    lag = f["knowledge_time"] - f["event_time"]
    assert (lag == pd.Timedelta(sim.EQ_FACTOR_LAG)).all()
    mom = f[f["symbol"] == "MOM"]["value"]
    assert mom.mean() * 252 > 0.01  # the planted momentum premium is visible in the factor
    assert abs(f[f["symbol"] == "MKT_RF"]["value"].mean() * 252) < 0.3


# ---- strategy S1 --------------------------------------------------------------------------------------------------


def test_cluster_momentum_is_causal_under_perturbation():
    """Scramble prices, volumes, factors and later index events after a cut-off: the book and every grid
    configuration up to the cut-off must not change."""
    from cluster_momentum import logic

    m = sim.generate_equities(
        7,
        start=pd.Timestamp("2010-01-04", tz="UTC"),
        end=pd.Timestamp("2015-06-30", tz="UTC"),
        n_names=60,
        n_members=40,
    )
    cut = pd.Timestamp("2014-03-31", tz="UTC")
    as_of = max(df["knowledge_time"].max() for df in m.values())
    params = {"top_n": 30}

    def scramble(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        df = df.copy()
        late = df["event_time"] > cut
        rng = np.random.default_rng(0)
        for col in cols:
            df.loc[late, col] = df.loc[late, col].to_numpy() * rng.uniform(0.5, 1.5, late.sum())
        return df

    def run(o, u, f, r):
        def v(df, keys=("symbol",)):
            return PointInTimeView(df, as_of, keys)

        return logic.run(v(o), v(u, ("index_id", "symbol")), v(f), v(r), params, with_waterfall=False)

    o, u, f, r = (m[c] for c in ("equities.us.ohlcv", "equities.us.universe", "equities.us.factors", "macro.us.rates"))
    base = run(o, u, f, r)
    pert = run(
        scramble(o, ["open", "high", "low", "close", "adj_close", "volume"]),
        u[u["event_time"] <= cut],
        scramble(f, ["value"]),
        scramble(r, ["value"]),
    )
    book = base["book"]
    assert len(book.loc[:cut]) > 300 and book["gross_exposure"].loc[:cut].max() > 0.99
    pd.testing.assert_frame_equal(book.loc[:cut], pert["book"].loc[:cut])
    a, b = base["signals"], pert["signals"]
    pd.testing.assert_frame_equal(a[a["ts"] <= cut].reset_index(drop=True), b[b["ts"] <= cut].reset_index(drop=True))
    assert len(base["trials"]) == 6
    for t_base, t_pert in zip(base["trials"], pert["trials"], strict=True):
        assert t_base["params"] == t_pert["params"]
        pd.testing.assert_frame_equal(t_base["book"].loc[:cut], t_pert["book"].loc[:cut])
    d = base["diagnostics"]
    assert 0 <= d["optimizer_fallback_rate"] <= 1 and d["effective_n"] >= 1 and -1 <= d["silhouette"] <= 1


# ---- scheduling by data mode ----------------------------------------------------------------------------------


def test_strategies_are_scheduled_only_in_their_data_modes():
    from control_plane.registry import Lease
    from control_plane.scheduler import resolve_capabilities, runs_in
    from qsp_core.contract import ModuleManifest

    def lease(mid, kind, provided=(), required=(), modes=("simulated", "online", "hybrid", "replay")):
        m = ModuleManifest(
            module_id=mid,
            kind=kind,
            version="0.1.0",
            capabilities_provided=list(provided),
            capabilities_required=list(required),
            data_modes=list(modes),
            ui={"label": mid},
        )
        return Lease(manifest=m, instance_id=mid)

    eq = ["equities.us.ohlcv", "equities.us.universe", "equities.us.factors"]
    leases = [
        lease("simulator", "source", ["crypto.spot.ohlcv", "macro.us.rates", *eq], modes=("simulated",)),
        lease("binance", "source", ["crypto.spot.ohlcv"], modes=("online",)),
        lease("fred", "source", ["macro.us.rates"], modes=("online",)),
        lease("strat-crypto", "strategy", required=["crypto.spot.ohlcv"]),
        lease("strat-eq", "strategy", required=eq, modes=("simulated", "hybrid", "replay")),
    ]
    online = resolve_capabilities(leases, "online")
    assert not online["missing"] and "strat-eq" not in online["consumers"]  # no equity source online: not a blocker
    simulated = resolve_capabilities(leases, "simulated")
    assert {"strat-crypto", "strat-eq"} <= set(simulated["consumers"]) and not simulated["missing"]
    assert runs_in(leases[4], "hybrid") and not runs_in(leases[4], "online")


# ---- compare-engine: mixed calendars ------------------------------------------------------------------------------


def test_align_compounds_between_common_rows_and_keeps_single_calendars_exact():
    from data_hub.compare import align, periods_per_year

    days = pd.date_range("2025-01-01", periods=28, freq="D")  # crypto: every day
    sessions = days[days.day_of_week < 5]  # equities: weekdays
    rng = np.random.default_rng(0)
    crypto = pd.DataFrame({"c": rng.normal(0, 0.02, len(days))}, index=days)
    out = align(crypto, sessions)
    first_monday = sessions[sessions.day_of_week == 0][1]
    weekend = crypto.loc[first_monday - pd.Timedelta(days=2) : first_monday, "c"]
    assert out.loc[first_monday, "c"] == pytest.approx(np.prod(1 + weekend) - 1, rel=1e-12)
    # the growth over the common period is preserved exactly (nothing dropped, nothing double counted)
    inside = crypto.loc[(days > sessions[0]) & (days <= sessions[-1]), "c"]
    assert np.prod(1 + out["c"].iloc[1:]) == pytest.approx(np.prod(1 + inside), rel=1e-12)
    same = align(crypto, days)
    pd.testing.assert_frame_equal(same, crypto)  # one calendar: bit for bit
    flows = align(pd.DataFrame({"t": np.ones(len(days))}, index=days), sessions, "sum")
    assert flows.loc[first_monday, "t"] == 3.0

    years = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    assert periods_per_year(years, "1d") == 365.0
    assert periods_per_year(years[years.day_of_week < 5], "1d") == 252.0
    assert periods_per_year(years, "1w") == pytest.approx(365 / 7)


def test_union_ffill_validation_aligns_optional_benchmark_and_impact(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from data_hub.compare import CompareEngine, Params
    from data_hub.store import Store
    from qsp_core.trials import TrialLedger

    store = Store(tmp_path)
    ledger = TrialLedger(tmp_path / "ledgers")
    eng = CompareEngine(store, ledger)

    def write_run(run_id: str, module_id: str, dates: pd.DatetimeIndex, with_bench: bool):
        d = store.result_dir(run_id)
        d.mkdir(parents=True, exist_ok=True)
        n = len(dates)
        data: dict[str, list] = {
            "ts": [pd.Timestamp(t).to_pydatetime() for t in dates],
            "gross_return": [0.001 if i % 2 == 0 else -0.0005 for i in range(n)],
            "turnover": [0.1] * n,
            "gross_exposure": [1.0] * n,
            "net_exposure": [1.0] * n,
        }
        if with_bench:
            data["benchmark_return"] = [0.0002] * n
            data["impact_unit"] = [1e-6] * n
        pq.write_table(pa.table(data), d / "returns.parquet")
        env = {
            "run_id": run_id,
            "module_id": module_id,
            "module_version": "0.1.0",
            "data_mode": "online",
            "snapshot_hash": "snap1",
            "rng_seed": 1,
            "committed": True,
            "committed_at": "2026-12-01T00:00:00+00:00",
            "as_of": dates[-1].isoformat(),
            "label": module_id,
            "params": {},
        }
        (d / "envelope.json").write_text(json.dumps(env), encoding="utf-8")

    # Run A spans 120 business days without benchmark_return; Run B spans 60 calendar days with benchmark_return.
    write_run("r1", "strat-long", pd.bdate_range("2025-01-01", periods=120), with_bench=False)
    write_run("r2", "strat-short", pd.date_range("2025-03-01", periods=60, freq="D"), with_bench=True)

    p = Params(calendar_policy="union_ffill", data_mode="online", scope="all")
    val = eng.validation(p)
    assert len(val["strategies"]) == 2
    by_id = {r["module_id"]: r for r in val["strategies"]}
    assert set(by_id) == {"strat-long", "strat-short"}
