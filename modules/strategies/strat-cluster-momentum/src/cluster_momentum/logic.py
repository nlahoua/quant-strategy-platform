"""S1 `strat-cluster-momentum` – unsupervised learning on an equity index (course strategy 1), pure logic.

Course design ("tutorial"): monthly features of the most liquid index members (Garman-Klass volatility, RSI,
Bollinger bands, ATR, MACD, returns over 1–12 months, rolling Fama-French betas), K-Means with k = 4 seeded at RSI
levels 30/45/55/70, the stocks of the high-RSI cluster held for one month with max-Sharpe weights.

The course takes several shortcuts that inflate its result. Each one is a switch here, and the run reports how
much each switch is worth (the hardening waterfall in the diagnostics):

* ``pit_universe``: the course applies today's index list to the past (survivorship); hardened: point-in-time
  membership as known at each decision;
* ``causal_features``: the course standardises ATR and MACD and clips returns with full-sample statistics, fills
  missing factor betas with the full-sample mean and uses factor returns before their publication; hardened: every
  statistic is cross-sectional or trailing, and factors enter only once published;
* ``robust_cluster``: the course picks cluster number k−1 and clusters unscaled features (RSI dominates); hardened:
  standardised features and the cluster whose centroid has the highest RSI, which survives label permutation;
* ``shrink_cov``: hardened uses the Ledoit-Wolf covariance in the max-Sharpe step.

Hardened runs also choose k and the weighting on the research window only (up to ``RESEARCH_END``) and report the
hold-out separately. Execution is t+1 (engine), costs are charged by the platform at query time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from qsp_core import cluster, features, stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes
from qsp_core.portfolio import effective_n, ledoit_wolf, max_sharpe, sample_cov

DEFAULTS: dict[str, Any] = {
    "k": 4,
    "weighting": "max_sharpe",  # max_sharpe | equal
    "top_n": 150,  # most liquid members by 5-year average dollar volume
    "beta_months": 24,
    "cov_months": 12,
    "max_weight": 0.10,
    "index_id": "SIM200",
}
GRID = {"k": [3, 4, 5], "weighting": ["max_sharpe", "equal"]}
TARGET_RSI = {3: [35.0, 50.0, 65.0], 4: [30.0, 45.0, 55.0, 70.0], 5: [30.0, 40.0, 50.0, 60.0, 70.0]}
FACTORS = ["MKT_RF", "SMB", "HML", "RMW", "CMA"]
RETURN_LAGS = (1, 2, 3, 6, 9, 12)
RESEARCH_END = pd.Timestamp("2021-12-31 23:59", tz="UTC")
POST_PUB_START = pd.Timestamp("2023-11-01", tz="UTC")
TUTORIAL_WINDOW = (pd.Timestamp("2017-10-01", tz="UTC"), pd.Timestamp("2023-08-31 23:59", tz="UTC"))
COURSE_RF = 0.02  # PyPortfolioOpt's default risk-free rate in the course's max-Sharpe step
OUTLIER = 0.005


@dataclass(frozen=True)
class Flags:
    pit_universe: bool = True
    causal_features: bool = True
    robust_cluster: bool = True
    shrink_cov: bool = True


TUTORIAL = Flags(False, False, False, False)
HARDENED = Flags()


def grid(params: dict) -> list[dict]:
    return [{**params, "k": k, "weighting": w} for k in GRID["k"] for w in GRID["weighting"]]


# --------------------------------------------------------------------------------------------------
# Data preparation (computed once per run)
# --------------------------------------------------------------------------------------------------


@dataclass
class Market:
    sessions: pd.DatetimeIndex
    panels: dict[str, pd.DataFrame]  # signal vintage: open, high, low, close, adj_close, volume
    pnl_close: pd.DataFrame  # latest vintage, for P&L
    month_end: pd.DatetimeIndex  # decision times: last session of each month
    universe: pd.DataFrame  # membership events (first release)
    factors: pd.DataFrame  # daily factor values, first release, with knowledge_time
    rates: pd.DataFrame | None
    as_of: pd.Timestamp


def load(
    ohlcv: PointInTimeView, universe: PointInTimeView, factors: PointInTimeView, rates: PointInTimeView | None
) -> Market:
    cols = ("open", "high", "low", "close", "adj_close", "volume")
    panels = {c: ohlcv.panel(c, vintage="first_release") for c in cols}
    sessions = pd.DatetimeIndex(panels["adj_close"].index)
    month_key = sessions.year * 12 + sessions.month
    last = np.r_[month_key[1:] != month_key[:-1], True]
    month_end = sessions[last]
    return Market(
        sessions=sessions,
        panels=panels,
        pnl_close=ohlcv.panel("adj_close", vintage="latest").reindex(sessions),
        month_end=month_end,
        universe=universe.first_release(),
        factors=factors.first_release(),
        rates=rates.first_release() if rates is not None else None,
        as_of=ohlcv.as_of,
    )


def resolve_index_id(uni: pd.DataFrame, requested: str) -> str:
    """Resolve index_id against available universe identifiers (supports SIM200 and live SP500)."""
    if uni.empty or "index_id" not in uni.columns:
        return requested
    unique = pd.Index(uni["index_id"].dropna().unique())
    if requested in unique:
        return requested
    if "SP500" in unique:
        return "SP500"
    if len(unique) == 1:
        return str(unique[0])
    return requested


def members_at(uni: pd.DataFrame, t: pd.Timestamp, index_id: str) -> set[str]:
    """Index members at ``t`` as known at ``t`` (events with event_time and knowledge_time up to t)."""
    known = uni[(uni["index_id"] == index_id) & (uni["event_time"] <= t) & (uni["knowledge_time"] <= t)]
    if known.empty:
        return set()
    last = known.sort_values(["symbol", "event_time", "knowledge_time"]).drop_duplicates("symbol", keep="last")
    return set(last.loc[last["member"], "symbol"])


@dataclass
class Monthly:
    """Month-end feature panels (index = decision time, columns = symbols)."""

    feats: dict[str, pd.DataFrame]
    dollar_volume_5y: pd.DataFrame
    month_ret: pd.DataFrame


def monthly(mk: Market, causal: bool) -> Monthly:
    p = mk.panels
    adj, close = p["adj_close"], p["close"]
    lp = np.log1p(adj)
    gk = features.garman_klass(p["open"], p["high"], p["low"], adj)
    rsi = features.rsi(adj, 20)
    bb_lo, bb_mid, bb_hi = features.bollinger(lp, 20)
    atr = features.atr(p["high"], p["low"], close, 14)
    macd = features.macd(adj)
    if causal:  # scale-free versions instead of full-sample z-scores
        atr = atr / close
        macd = macd / close
        bb = {"bb_pos": (lp - bb_lo) / (bb_hi - bb_lo), "bb_width": bb_hi - bb_lo}
    else:  # the course: z-score of each stock's ATR and MACD over its whole history (look-ahead)
        atr = (atr - atr.mean()) / atr.std()
        macd = (macd - macd.mean()) / macd.std()
        bb = {"bb_low": bb_lo, "bb_mid": bb_mid, "bb_high": bb_hi}
    dollar = adj * p["volume"] / 1e6
    me = mk.month_end
    daily = {"garman_klass_vol": gk, "rsi": rsi, "atr": atr, "macd": macd, **bb}
    feats = {k: v.reindex(me) for k, v in daily.items()}
    month_id = pd.Series(mk.sessions.year * 12 + mk.sessions.month, index=mk.sessions)
    dv_month = dollar.groupby(month_id.to_numpy()).mean()
    dv_month.index = me[: len(dv_month)]
    dv5 = dv_month.rolling(60, min_periods=12).mean()
    px = adj.reindex(me)
    month_ret = px.pct_change(fill_method=None)
    for lag in RETURN_LAGS:
        r = px.pct_change(lag, fill_method=None)
        if causal:  # cross-sectional clip at each month
            lo = r.quantile(OUTLIER, axis=1)
            hi = r.quantile(1 - OUTLIER, axis=1)
            r = r.clip(lower=lo, upper=hi, axis=0)
        else:  # the course: each stock clipped at quantiles of its full history
            r = r.clip(lower=r.quantile(OUTLIER), upper=r.quantile(1 - OUTLIER), axis=1)
        feats[f"return_{lag}m"] = (1 + r) ** (1 / lag) - 1
    return Monthly(feats, dv5, month_ret)


def monthly_factors(mk: Market) -> tuple[pd.DataFrame, pd.Series]:
    """Monthly compounded factor returns and, per month, the time at which the whole month was published."""
    f = mk.factors[mk.factors["symbol"].isin(FACTORS)]
    if f.empty:
        return pd.DataFrame(columns=FACTORS), pd.Series(dtype="datetime64[ns, UTC]")
    month = f["event_time"].dt.year * 12 + f["event_time"].dt.month
    vals = f.assign(month=month).pivot_table(index=["month", "event_time"], columns="symbol", values="value")
    comp = (1 + vals).groupby(level="month").prod() - 1
    known = f.assign(month=month).groupby("month")["knowledge_time"].max()
    return comp.reindex(columns=FACTORS), known


def betas(mk: Market, mo: Monthly, causal: bool, window: int) -> dict[str, pd.DataFrame]:
    """Rolling factor betas per decision month.

    Course: OLS of monthly stock returns on monthly factors over 24 months, shifted by one month, gaps filled with
    each stock's full-sample mean beta (look-ahead) and factors used as if known immediately. Hardened: only factor
    months published by the decision time enter, and a stock without a full window has no beta (it is skipped).
    """
    fac, known = monthly_factors(mk)
    me = mk.month_end
    month_of = np.asarray(me.year * 12 + me.month)
    ret = mo.month_ret.copy()
    ret.index = month_of
    out = {f: np.full((len(me), ret.shape[1]), np.nan) for f in FACTORS}
    if not fac.empty:
        fac_months = np.asarray(fac.index)
        fac_vals = fac[FACTORS].to_numpy()
        pub = np.asarray([known[x] for x in fac.index], dtype=object)
        y_all = ret.reindex(fac_months).to_numpy()
        min_obs = window if causal else len(FACTORS) + 1
        for i, t in enumerate(me):
            if causal:
                ok_m = np.asarray([pub[j] <= t for j in range(len(fac_months))]) & (fac_months <= month_of[i])
            else:
                ok_m = fac_months <= month_of[i] - 1  # shifted by one month, publication ignored
            idx = np.flatnonzero(ok_m)[-window:]
            if len(idx) < len(FACTORS) + 1:
                continue
            x = np.column_stack([np.ones(len(idx)), fac_vals[idx]])
            y = y_all[idx]
            full = np.isfinite(y).all(axis=0)
            if full.any():
                coef, *_ = np.linalg.lstsq(x, y[:, full], rcond=None)
                for j, f in enumerate(FACTORS):
                    out[f][i, full] = coef[j + 1]
            for col in np.flatnonzero(~full):
                ok = np.isfinite(y[:, col])
                if ok.sum() >= max(min_obs, len(FACTORS) + 1):
                    c, *_ = np.linalg.lstsq(x[ok], y[ok, col], rcond=None)
                    for j, f in enumerate(FACTORS):
                        out[f][i, col] = c[j + 1]
    frames = {f: pd.DataFrame(v, index=me, columns=ret.columns) for f, v in out.items()}
    if not causal:
        frames = {f: b.fillna(b.mean()) for f, b in frames.items()}
    return frames


# --------------------------------------------------------------------------------------------------
# Monthly decisions, in stages that the grid and the waterfall share
# --------------------------------------------------------------------------------------------------


@dataclass
class Month:
    t: pd.Timestamp
    names: list[str]
    x: np.ndarray  # feature matrix as clustered (standardised when robust)
    rsi_col: int
    rsi_mu: float
    rsi_sd: float


@dataclass
class Clustered:
    t: pd.Timestamp
    chosen: list[str]
    labels: pd.Series
    silhouette: float


def _zscore(a: np.ndarray) -> np.ndarray:
    mu = np.nanmean(a, axis=0)
    sd = np.nanstd(a, axis=0)
    sd[sd == 0] = np.nan
    return np.nan_to_num(np.clip((a - mu) / sd, -3, 3))


class Pipeline:
    def __init__(self, mk: Market, p: dict, cancelled=lambda: False) -> None:
        self.mk, self.p, self.cancelled = mk, p, cancelled
        self.mo = {c: monthly(mk, c) for c in (True, False)}
        self.bt = {c: betas(mk, self.mo[c], c, int(p["beta_months"])) for c in (True, False)}
        self.index_id = resolve_index_id(mk.universe, p["index_id"])
        self.pit = membership(mk.universe, mk.month_end, self.index_id)
        self.today = members_at(mk.universe, mk.as_of, self.index_id)
        adj = mk.panels["adj_close"]
        self.daily_ret = adj.pct_change(fill_method=None)
        self._ret_np = self.daily_ret.to_numpy()
        self._sess = mk.sessions
        self._months: dict = {}
        self._clusters: dict = {}

    def months(self, flags: Flags, window) -> list[Month]:
        key = (flags.pit_universe, flags.causal_features, flags.robust_cluster, window)
        if key in self._months:
            return self._months[key]
        mo, bt = self.mo[flags.causal_features], self.bt[flags.causal_features]
        names = list(mo.feats)
        out = []
        for t in self.mk.month_end:
            if window is not None and not (window[0] <= t <= window[1]):
                continue
            if self.cancelled():
                raise InterruptedError("run cancelled")
            if flags.pit_universe:
                row = self.pit.loc[t]
                members = set(row.index[row.to_numpy()])
            else:
                members = self.today
            dv = mo.dollar_volume_5y.loc[t].reindex(sorted(members)).dropna()
            liquid = dv.sort_values(ascending=False).index[: int(self.p["top_n"])]
            cols = [mo.feats[n].loc[t].reindex(liquid).to_numpy() for n in names]
            cols += [bt[f].loc[t].reindex(liquid).to_numpy() for f in FACTORS]
            x = np.column_stack(cols) if cols else np.empty((0, 0))
            keep = np.isfinite(x).all(axis=1)
            x, kept = x[keep], list(np.asarray(liquid)[keep])
            if len(kept) < 15:
                continue
            col = names.index("rsi")
            rsi = x[:, col]
            out.append(
                Month(
                    t, kept, _zscore(x) if flags.robust_cluster else x, col, float(rsi.mean()), float(rsi.std() or 1.0)
                )
            )
        self._months[key] = out
        return out

    def clusters(self, flags: Flags, window, k: int) -> list[Clustered]:
        key = (flags.pit_universe, flags.causal_features, flags.robust_cluster, window, k)
        if key in self._clusters:
            return self._clusters[key]
        out = []
        for m in self.months(flags, window):
            if len(m.names) < 3 * k:
                continue
            init = np.zeros((k, m.x.shape[1]))
            if flags.robust_cluster:
                init[:, m.rsi_col] = (np.array(TARGET_RSI[k]) - m.rsi_mu) / m.rsi_sd
            else:
                init[:, m.rsi_col] = TARGET_RSI[k]
            res = cluster.kmeans(m.x, init)
            pick = int(np.argmax(res.centers[:, m.rsi_col])) if flags.robust_cluster else k - 1  # course: "cluster 3"
            labels = pd.Series(res.labels, index=m.names)
            out.append(Clustered(m.t, list(labels.index[labels == pick]), labels, cluster.silhouette(m.x, res.labels)))
        self._clusters[key] = out
        return out

    def weights_for(self, t: pd.Timestamp, chosen: list[str], weighting: str, flags: Flags) -> tuple[pd.Series, bool]:
        if weighting == "equal":
            return pd.Series(1.0 / len(chosen), index=chosen), True
        lo = self._sess.searchsorted(t - pd.DateOffset(months=int(self.p["cov_months"])), side="right")
        hi = self._sess.searchsorted(t, side="right")
        cols = self.daily_ret.columns.get_indexer(chosen)
        hist = self._ret_np[lo:hi][:, cols]
        ok = np.isfinite(hist).mean(axis=0) >= 0.9
        hist = np.nan_to_num(hist[:, ok])
        names = list(np.asarray(chosen)[ok])
        if not names:
            return pd.Series(1.0 / len(chosen), index=chosen), False
        mu = np.prod(1 + hist, axis=0) ** (252.0 / len(hist)) - 1  # geometric mean, as PyPortfolioOpt's default
        cov = (ledoit_wolf(hist)[0] if flags.shrink_cov else sample_cov(hist)) * 252.0
        lower = round(1.0 / (2 * len(names)), 3)
        rf = _rate(self.mk, t) if flags.causal_features else COURSE_RF
        alloc = max_sharpe(mu, cov, lower=lower, upper=float(self.p["max_weight"]), rf=rf)
        return pd.Series(alloc.weights, index=names), alloc.ok

    def decide(self, cfg: dict, flags: Flags, window=None) -> Decisions:
        rows: dict[pd.Timestamp, pd.Series] = {}
        fallbacks, eff, sizes, sil, ari = 0, [], [], [], []
        prev: pd.Series | None = None
        cl = self.clusters(flags, window, int(cfg["k"]))
        for c in cl:
            sil.append(c.silhouette)
            if prev is not None:
                common = c.labels.index.intersection(prev.index)
                if len(common) > 10:
                    ari.append(cluster.adjusted_rand(c.labels[common].to_numpy(), prev[common].to_numpy()))
            prev = c.labels
            if not c.chosen:
                rows[c.t] = pd.Series(dtype=float)
                fallbacks += 1
                continue
            w, ok = self.weights_for(c.t, c.chosen, cfg["weighting"], flags)
            fallbacks += int(not ok)
            sizes.append(len(c.chosen))
            eff.append(effective_n(w.to_numpy()))
            rows[c.t] = w
        weights = pd.DataFrame(rows).T.reindex(columns=self.daily_ret.columns).fillna(0.0)
        n = len(cl)
        return Decisions(
            weights,
            {
                "months": n,
                "silhouette": float(np.nanmean(sil)) if sil else None,
                "cluster_stability_ari": float(np.nanmean(ari)) if ari else None,
                "optimizer_fallback_rate": fallbacks / n if n else None,
                "effective_n": float(np.mean(eff)) if eff else None,
                "avg_cluster_size": float(np.mean(sizes)) if sizes else None,
            },
        )

    def path(self, cfg: dict, flags: Flags, window=None) -> tuple[pd.DataFrame, Decisions]:
        d = self.decide(cfg, flags, window)
        return daily_weights(self.mk, d.weights, window[1] if window else None), d


@dataclass
class Decisions:
    weights: pd.DataFrame  # target weights at each decision time
    stats: dict[str, Any]


def _rate(mk: Market, t: pd.Timestamp) -> float:
    if mk.rates is None or mk.rates.empty:
        return 0.0
    r = mk.rates[(mk.rates["knowledge_time"] <= t) & (mk.rates["event_time"] <= t)]
    return float(r.sort_values("event_time")["value"].iloc[-1]) if len(r) else 0.0


def daily_weights(mk: Market, targets: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Hold each month's targets from the decision on (the engine executes at t+1) until the next decision."""
    w = targets.reindex(mk.sessions).ffill()
    if len(targets):
        w = w[w.index >= targets.index[0]]
    if until is not None:
        w = w[w.index <= until]
    return w.fillna(0.0)


def membership(uni: pd.DataFrame, times: pd.DatetimeIndex, index_id: str) -> pd.DataFrame:
    """Boolean panel: was the symbol an index member at each time, as known at that time."""
    ev = uni[uni["index_id"] == index_id].copy()
    if ev.empty:
        return pd.DataFrame(False, index=times, columns=[])
    ev["known"] = ev[["event_time", "knowledge_time"]].max(axis=1)
    ev = ev.sort_values(["symbol", "event_time", "knowledge_time"])
    out = {}
    for sym, g in ev.groupby("symbol"):
        s = g.drop_duplicates("known", keep="last").set_index("known")["member"].astype(float).sort_index()
        out[sym] = s.reindex(times, method="ffill").fillna(0.0) > 0.5
    return pd.DataFrame(out, index=times)


# --------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------


def _sharpe(r: pd.Series) -> float | None:
    r = r.dropna()
    return float(stats.sharpe(r.to_numpy(), 252.0)) if len(r) > 20 else None


def _cagr(r: pd.Series) -> float | None:
    r = r.dropna()
    return float(stats.cagr(r.to_numpy(), 252.0)) if len(r) > 20 else None


def run(
    ohlcv: PointInTimeView,
    universe: PointInTimeView,
    factors: PointInTimeView,
    rates: PointInTimeView | None,
    params: dict | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
    with_waterfall: bool = True,
) -> dict:
    p = {**DEFAULTS, **(params or {})}
    mk = load(ohlcv, universe, factors, rates)
    pipe = Pipeline(mk, p, cancelled)
    returns = mk.pnl_close.pct_change(fill_method=None)

    # the grid on the full history; the published configuration is chosen on the research window only
    configs = grid(p) if with_grid else [p]
    runs = {}
    for cfg in configs:
        w, d = pipe.path(cfg, HARDENED)
        runs[(cfg["k"], cfg["weighting"])] = (cfg, w, d, run_backtest(w, returns.reindex(w.index)))
    research = {
        key: _sharpe(book["gross_return"][book.index <= RESEARCH_END]) or float("-inf")
        for key, (_, _, _, book) in runs.items()
    }
    best = max(research, key=lambda key: research[key])
    cfg, w, d, _ = runs[best]
    close, volume = mk.panels["close"], mk.panels["volume"]
    impact = SquareRootImpact(  # trailing estimates over the whole history, then cut to the book
        sigma=trailing_daily_vol(close, bars_per_day=1).reindex(w.index),
        adv=trailing_adv(close, volume, bars_per_day=1).reindex(w.index),
    )
    bench = _benchmark(mk, returns, pipe.index_id).reindex(w.index)
    book = run_backtest(w, returns.reindex(w.index), impact=impact, benchmark=bench)
    gross = book["gross_return"]
    holdout = gross[gross.index > RESEARCH_END]
    post_pub = gross[gross.index >= POST_PUB_START]
    diagnostics: dict[str, Any] = {
        **d.stats,
        "index_id_resolved": pipe.index_id,
        "selected_k": cfg["k"],
        "selected_weighting": cfg["weighting"],
        "selection": "best gross Sharpe on the research window (up to 2021-12-31) among the grid",
        "research_sharpe": research[best],
        "holdout_sharpe": _sharpe(holdout),
        "holdout_cagr": _cagr(holdout),
        "holdout_start": str(holdout.index[0]) if len(holdout) else None,
        "post_publication_sharpe": _sharpe(post_pub),
        "post_publication_cagr": _cagr(post_pub),
        "post_publication_n": len(post_pub),
        "universe_today": len(pipe.today),
        "delisted_names": _delisted(mk),
    }
    if with_waterfall:
        diagnostics["waterfall"] = waterfall(pipe, returns, p)
    trials = [{"params": c, "book": b} for (c, _, _, b) in runs.values()] if with_grid else []
    return {
        "book": book,
        "signals": weight_changes(d.weights),
        "params": cfg,
        "trials": trials,
        "diagnostics": diagnostics,
    }


def _benchmark(mk: Market, returns: pd.DataFrame, index_id: str) -> pd.Series:
    """Equal-weight return of the point-in-time index members (membership as known at the previous close)."""
    m = membership(mk.universe, returns.index, index_id).shift(1, fill_value=False)
    m = m.reindex(columns=returns.columns, fill_value=False)
    return returns.where(m).mean(axis=1).fillna(0.0)


def _delisted(mk: Market) -> int:
    last = mk.panels["adj_close"].apply(lambda s: s.last_valid_index())
    return int((last < mk.sessions[-1] - pd.Timedelta(days=10)).sum())


WATERFALL = (
    ("course setup: today's index list, full-sample statistics, cluster k-1, sample covariance", TUTORIAL),
    ("+ point-in-time index membership", replace(TUTORIAL, pit_universe=True)),
    ("+ causal features and factor publication lag", replace(TUTORIAL, pit_universe=True, causal_features=True)),
    ("+ standardised features, cluster chosen by its RSI centroid", replace(HARDENED, shrink_cov=False)),
    ("+ Ledoit-Wolf covariance (the hardened method)", HARDENED),
)


def waterfall(pipe: Pipeline, returns: pd.DataFrame, p: dict) -> list[dict[str, Any]]:
    """From the course's setup to the hardened strategy, one switch at a time, on the course window (gross)."""
    course = {**p, "k": 4, "weighting": "max_sharpe"}
    out = []
    for label, flags in WATERFALL:
        w, _ = pipe.path(course, flags, TUTORIAL_WINDOW)
        g = run_backtest(w, returns.reindex(w.index))["gross_return"]
        g = g[g.index >= TUTORIAL_WINDOW[0]]
        out.append({"step": label, "sharpe": _sharpe(g), "cagr": _cagr(g)})
    return out
