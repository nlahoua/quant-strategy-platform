"""M5: synthetic page views (own random stream, planted attention effect, coverage) and the attention strategy S2
(signal arithmetic, information coefficient, causality under perturbation, the honest finding of ten months)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from qsp_core import sim
from qsp_core.bitemporal import PointInTimeView
from scipy import stats as sps

SMALL = {
    "start": pd.Timestamp("2014-01-02", tz="UTC"),
    "end": pd.Timestamp("2021-12-31", tz="UTC"),
    "n_names": 120,
    "n_members": 80,
}


@pytest.fixture(scope="module")
def small():
    eq = sim.generate_equities(11, latent=True, **SMALL)
    lat = eq.pop("_latent")
    return eq, sim.generate_attention(11, lat)


def _views(eq: dict, att: pd.DataFrame, as_of: pd.Timestamp | None = None):
    as_of = as_of or max(att["knowledge_time"].max(), eq["equities.us.ohlcv"]["knowledge_time"].max())

    def v(df, keys=("symbol",)):
        df = df[(df["event_time"] <= as_of) & (df["knowledge_time"] <= as_of)]
        return PointInTimeView(df, as_of, keys)

    return v(eq["equities.us.ohlcv"]), v(eq["equities.us.universe"], ("index_id", "symbol")), v(att)


# ---- simulator ----------------------------------------------------------------------------------------------------


def test_latent_state_draws_no_random_numbers():
    small = {**SMALL, "n_names": 40, "n_members": 25, "end": pd.Timestamp("2016-06-30", tz="UTC")}
    plain = sim.generate_equities(5, **small)
    with_latent = sim.generate_equities(5, latent=True, **small)
    assert set(with_latent) == set(plain) | {"_latent"}
    for cap, frame in plain.items():
        pd.testing.assert_frame_equal(frame, with_latent[cap])


def test_page_views_follow_the_data_contract(small):
    eq, att = small
    assert list(att.columns) == ["symbol", "event_time", "knowledge_time", "article", "views"]
    assert att["event_time"].min() == sim.ATTENTION_START
    assert (att["event_time"] == att["event_time"].dt.normalize()).all()
    assert (att["knowledge_time"] - att["event_time"] == sim.ATTENTION_LAG).all()
    assert (att["views"] >= 0).all() and att["views"].dtype == np.int64
    assert not att.duplicated(["symbol", "event_time"]).any()
    assert (att["article"] == "Sim_Corp_" + att["symbol"].str[2:]).all()
    # coverage: names without an article, late articles, missing single days
    names = eq["equities.us.ohlcv"]["symbol"].unique()
    assert 0 < len(set(names) - set(att["symbol"])) < 0.15 * len(names)
    first = att.groupby("symbol")["event_time"].min()
    assert (first > sim.ATTENTION_START + pd.Timedelta(days=29)).sum() >= 3
    per_name = att.groupby("symbol").size()
    span = (att.groupby("symbol")["event_time"].max() - first).dt.days + 1
    assert ((span - per_name) > 0).mean() > 0.5
    # size drives the level: bigger names are read more
    lat_views = att.groupby("symbol")["views"].median()
    dollar = eq["equities.us.ohlcv"].assign(d=lambda f: f["close"] * f["volume"]).groupby("symbol")["d"].median()
    assert sps.spearmanr(lat_views, dollar.reindex(lat_views.index)).statistic > 0.5
    # deterministic
    again = sim.generate_attention(11, sim.generate_equities(11, latent=True, **SMALL)["_latent"])
    pd.testing.assert_frame_equal(att, again)


def test_delisted_names_stop_being_read(small):
    eq, att = small
    bars = eq["equities.us.ohlcv"]
    last_bar = bars.groupby("symbol")["event_time"].max()
    gone = last_bar[last_bar < bars["event_time"].max() - pd.Timedelta(days=60)]
    last_view = att.groupby("symbol")["event_time"].max()
    for sym, t in gone.items():
        if sym in last_view and t > sim.ATTENTION_START:
            assert last_view[sym] <= t.normalize() + pd.Timedelta(days=30)


# ---- strategy S2 --------------------------------------------------------------------------------------------------


def test_abnormal_attention_is_the_z_score_against_the_own_past(small):
    from sentiment import logic

    eq, att = small
    mk = logic.load(*_views(eq, att))
    t = mk.month_end[mk.month_end.searchsorted(pd.Timestamp("2018-05-31", tz="UTC"))]
    snap = logic.attention_at(mk, t, logic.HARDENED, 28, 364)
    j = int(np.flatnonzero(np.isfinite(snap.signal))[0])
    sym = mk.symbols[j]
    s = att[(att["symbol"] == sym) & (att["knowledge_time"] <= t)].set_index("event_time")["views"]
    s = np.log1p(s.astype(float)).reindex(pd.date_range(t.normalize() - pd.Timedelta(days=391), t.normalize()))
    now = s.iloc[-28:]
    blocks = s.iloc[: 13 * 28].to_numpy().reshape(13, 28)
    means = np.nanmean(blocks, axis=1)
    assert snap.signal[j] == pytest.approx((np.nanmean(now) - means.mean()) / means.std(ddof=1), rel=1e-9)
    assert snap.views[j] == pytest.approx(np.expm1(np.nanmean(now)), rel=1e-9)
    # the publication lag: the decision day's views are not known yet, the course setup uses them
    assert np.isnan(now.iloc[-1])
    course = logic.attention_at(mk, t, logic.Flags(True, False, False), 28, 364)
    assert course.signal[j] != pytest.approx(np.nanmean(now))


def test_portfolio_variants():
    from sentiment import logic

    sig = np.arange(20, dtype=float)
    top5 = logic.portfolio(sig, "top5")
    assert top5.sum() == pytest.approx(1) and set(np.flatnonzero(top5)) == {15, 16, 17, 18, 19}
    ls = logic.portfolio(sig, "long_short")
    assert ls.sum() == pytest.approx(0) and np.abs(ls).sum() == pytest.approx(2)
    assert (ls[16:] > 0).all() and (ls[:4] < 0).all()
    with pytest.raises(ValueError):
        logic.portfolio(sig, "top3")


def test_information_coefficient_and_the_honest_finding():
    from sentiment import logic

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=200), rng.normal(size=200)
    assert logic.spearman(x, y) == pytest.approx(sps.spearmanr(x, y).statistic)
    ics = np.array([0.05, 0.02, -0.01, 0.04, 0.03, np.nan])
    out = logic.ic_summary(ics)
    clean = ics[:-1]
    assert out["ic_months"] == 5
    assert out["ic_t"] == pytest.approx(clean.mean() / clean.std(ddof=1) * np.sqrt(5))
    assert out["ic_ir"] == pytest.approx(clean.mean() / clean.std(ddof=1))
    days = pd.bdate_range("2022-03-01", "2023-01-31", tz="UTC")
    g = pd.Series(rng.normal(0.001, 0.01, len(days)), index=days)
    hf = logic.honest_finding(g, logic.TUTORIAL_WINDOW)
    assert hf["months"] == 11
    assert hf["sharpe_lower_95"] < hf["sharpe_annual"] < hf["sharpe_upper_95"]
    assert hf["sharpe_upper_95"] - hf["sharpe_lower_95"] > 2.0  # eleven months cannot pin a Sharpe ratio down


def test_attention_strategy_finds_the_planted_effect_and_is_causal(small):
    """The planted effect is found (positive IC that decays), and scrambling page views, prices and later index
    events after a cut-off leaves every grid configuration unchanged up to the cut-off."""
    from sentiment import logic

    eq, att = small
    as_of = max(att["knowledge_time"].max(), eq["equities.us.ohlcv"]["knowledge_time"].max())
    cut = pd.Timestamp("2019-06-28 21:00", tz="UTC")
    base = logic.run(*_views(eq, att, as_of), with_waterfall=False)
    d = base["diagnostics"]
    assert d["ic_mean"] > 0.015 and d["ic_t"] > 2.0
    decay = [x["ic_mean"] for x in d["ic_decay"]]
    assert decay[0] > decay[2]
    assert 0.7 < d["coverage_ratio"] < 1.0
    assert len(base["trials"]) == 6

    rng = np.random.default_rng(0)
    o = eq["equities.us.ohlcv"].copy()
    late = o["event_time"] > cut
    for col in ("open", "high", "low", "close", "adj_close", "volume"):
        o.loc[late, col] = o.loc[late, col].to_numpy() * rng.uniform(0.5, 1.5, late.sum())
    a = att.copy()
    unknown = a["knowledge_time"] > cut  # includes the cut-off day itself: published 36 h later
    a.loc[unknown, "views"] = (a.loc[unknown, "views"] * rng.uniform(0.1, 10.0, unknown.sum())).astype(np.int64)
    u = eq["equities.us.universe"]
    pert_eq = {**eq, "equities.us.ohlcv": o, "equities.us.universe": u[u["event_time"] <= cut]}
    pert = logic.run(*_views(pert_eq, a, as_of), with_waterfall=False)
    for t_base, t_pert in zip(base["trials"], pert["trials"], strict=True):
        assert t_base["params"] == t_pert["params"]
        b0, b1 = t_base["book"].loc[:cut], t_pert["book"].loc[:cut]
        assert len(b0) > 500 and b0["gross_exposure"].max() > 0.99
        pd.testing.assert_frame_equal(b0, b1)


def test_waterfall_and_course_window_are_reported(small):
    from sentiment import logic

    eq, att = small
    res = logic.run(*_views(eq, att), with_grid=False)
    d = res["diagnostics"]
    steps = [w["step"] for w in d["waterfall"]]
    assert len(steps) == 4 and steps[0].startswith("course setup") and "hardened" in steps[-1]
    assert res["params"]["variant"] == "top5" and res["params"]["window_days"] == 28
    assert d["waterfall"][-1]["ic_research"] == pytest.approx(d["ic_mean"])
    setups = [h["setup"] for h in d["honest_finding_course_window"]]
    assert setups[0].startswith("course") and setups[1].startswith("benchmark")
    assert {c["variant"] for c in d["concentration_by_variant"]} == {"top5"}
