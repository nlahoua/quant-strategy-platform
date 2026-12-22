"""S2 `strat-sentiment` – attention as a return signal (course strategy 2), pure logic.

Course design ("tutorial"): a monthly ranking of NASDAQ stocks by an engagement ratio from social media
(comments / likes, with a minimum activity), the top 5 held equal-weighted for a month, compared with QQQ over
about ten months. The course data set is a static file; it is not public, so this module rebuilds the design on an
attention measure that is: daily Wikipedia page views per company (Da, Engelberg & Gao 2011 use Google search
volume the same way).

The course takes four shortcuts. Each is a switch, and the run reports what each is worth (the hardening waterfall
in the diagnostics):

* ``pit_universe``: the course ranks the names in today's list (survivorship); hardened: index members as known at
  each decision;
* ``publication_lag``: the course uses each month's data in full at the month's end; hardened: a day of page views
  enters only once published (``knowledge_time``, 36 h after the day);
* ``abnormal``: the course ranks the level of engagement, which mostly measures company size; hardened: abnormal
  attention, the last window's mean log views as a z-score against the name's own past year;
* the window: the course judges ten monthly returns; hardened: research 2016–2021, hold-out from 2022.

Hardened runs evaluate a grid (top 5, top 10, long-short quintiles; 14- or 28-day windows), choose on the research
window only and report the hold-out separately. Execution is t+1 (engine), costs are charged by the platform.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from qsp_core import stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes
from qsp_core.portfolio import effective_n
from scipy import stats as sps

DEFAULTS: dict[str, Any] = {
    "variant": "top5",  # top5 | top10 | long_short
    "window_days": 28,  # attention window ending at the decision
    "baseline_days": 364,  # the name's own history the window is compared with
    "min_views": 50.0,  # minimum activity: mean daily views in the window
    "index_id": "SIM200",
}
GRID = {"variant": ["top5", "top10", "long_short"], "window_days": [14, 28]}
TOP = {"top5": 5, "top10": 10}
RESEARCH_START = pd.Timestamp("2016-01-01", tz="UTC")
RESEARCH_END = pd.Timestamp("2021-12-31 23:59", tz="UTC")
POST_PUB_START = pd.Timestamp("2023-11-01", tz="UTC")
TUTORIAL_WINDOW = (pd.Timestamp("2022-03-01", tz="UTC"), pd.Timestamp("2023-01-31 23:59", tz="UTC"))
DECAY_HORIZONS = (1, 2, 3)


@dataclass(frozen=True)
class Flags:
    pit_universe: bool = True
    publication_lag: bool = True
    abnormal: bool = True


TUTORIAL = Flags(False, False, False)
HARDENED = Flags()


def grid(params: dict) -> list[dict]:
    return [{**params, "variant": v, "window_days": w} for v in GRID["variant"] for w in GRID["window_days"]]


# --------------------------------------------------------------------------------------------------
# Data preparation (once per run)
# --------------------------------------------------------------------------------------------------


@dataclass
class Market:
    sessions: pd.DatetimeIndex
    close: pd.DataFrame  # first release (signal eligibility, impact)
    volume: pd.DataFrame
    pnl_close: pd.DataFrame  # latest vintage, for P&L and forward returns
    month_end: pd.DatetimeIndex
    universe: pd.DataFrame
    sector: pd.Series
    days: pd.DatetimeIndex  # attention calendar (one row per day)
    log_views: np.ndarray  # days x symbols, log(1 + views), first release
    known_ns: np.ndarray  # days x symbols, knowledge_time in ns (int64 max where missing)
    log_views_latest: np.ndarray  # final vintage, what a static file holds
    symbols: pd.Index
    as_of: pd.Timestamp


def load(ohlcv: PointInTimeView, universe: PointInTimeView, pageviews: PointInTimeView) -> Market:
    close = ohlcv.panel("close", vintage="first_release")
    sessions = pd.DatetimeIndex(close.index)
    month_key = sessions.year * 12 + sessions.month
    month_end = sessions[np.r_[month_key[1:] != month_key[:-1], True]]
    uni = universe.first_release()
    symbols = close.columns
    first = pageviews.first_release()
    if first.empty:
        days = pd.DatetimeIndex([], tz="UTC")
    else:
        days = pd.date_range(first["event_time"].min().normalize(), first["event_time"].max().normalize(), freq="1D")

    def wide(frame: pd.DataFrame, col: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(index=days, columns=symbols, dtype=float)
        w = frame.pivot_table(index=frame["event_time"].dt.normalize(), columns="symbol", values=col, aggfunc="last")
        return w.reindex(index=days, columns=symbols)

    views = wide(first, "views").astype(float)
    # knowledge time in ns, whatever unit the frame carries (Timestamp.value, compared against it, is always ns)
    known_ns = first["knowledge_time"].dt.as_unit("ns").astype("int64") if len(first) else None
    known = wide(first.assign(k=known_ns), "k") if len(first) else views * np.nan
    latest = wide(pageviews.latest(), "views").astype(float)
    sector = uni.drop_duplicates("symbol", keep="last").set_index("symbol")["sector"] if "sector" in uni else None
    return Market(
        sessions=sessions,
        close=close,
        volume=ohlcv.panel("volume", vintage="first_release"),
        pnl_close=ohlcv.panel("adj_close", vintage="latest").reindex(sessions),
        month_end=month_end,
        universe=uni,
        sector=sector if sector is not None else pd.Series(dtype=str),
        days=days,
        log_views=np.log1p(views.to_numpy()),
        known_ns=np.nan_to_num(known.to_numpy(dtype=float), nan=9e18).astype(np.int64),  # missing: never known
        log_views_latest=np.log1p(latest.to_numpy()),
        symbols=symbols,
        as_of=ohlcv.as_of,
    )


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
    known = uni[(uni["index_id"] == index_id) & (uni["event_time"] <= t) & (uni["knowledge_time"] <= t)]
    if known.empty:
        return set()
    last = known.sort_values(["symbol", "event_time", "knowledge_time"]).drop_duplicates("symbol", keep="last")
    return set(last.loc[last["member"], "symbol"])


# --------------------------------------------------------------------------------------------------
# Signal
# --------------------------------------------------------------------------------------------------


@dataclass
class Snapshot:
    """Cross-section at one decision: activity (mean daily views in the window) and the ranking signal."""

    views: np.ndarray
    signal: np.ndarray


def attention_at(mk: Market, t: pd.Timestamp, flags: Flags, window: int, baseline: int) -> Snapshot:
    """Attention as it could be known at ``t``.

    Hardened (``publication_lag``): only days whose page views were published by ``t``. Course: every day up to
    the decision's date from the final file. The signal is the window's mean log views (course, ``abnormal`` off)
    or its z-score against the name's own past: the means of the ``baseline // window`` preceding windows."""
    n = len(mk.symbols)
    end = mk.days.searchsorted(t.normalize(), side="right")
    lo = max(0, end - window - baseline)
    if end - lo < window:
        return Snapshot(np.full(n, np.nan), np.full(n, np.nan))
    if flags.publication_lag:
        v = np.where(mk.known_ns[lo:end] <= t.value, mk.log_views[lo:end], np.nan)
    else:
        v = mk.log_views_latest[lo:end]
    now = v[-window:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns: names without views
        ok = np.isfinite(now).sum(axis=0) >= window // 2
        level = np.where(ok, np.nanmean(now, axis=0), np.nan)
        views = np.expm1(level)
        if not flags.abnormal:
            return Snapshot(views, level)
        nb = baseline // window
        past = v[:-window]
        if len(past) < nb * window:
            return Snapshot(views, np.full(n, np.nan))
        blocks = past[len(past) - nb * window :].reshape(nb, window, n)
        valid = np.isfinite(blocks).sum(axis=1) >= window // 2
        means = np.where(valid, np.nanmean(blocks, axis=1), np.nan)
        enough = valid.sum(axis=0) >= int(0.7 * nb)
        mu = np.nanmean(means, axis=0)
        sd = np.nanstd(means, axis=0, ddof=1)
        z = np.where(enough & (sd > 0), (level - mu) / sd, np.nan)
    return Snapshot(views, z)


# --------------------------------------------------------------------------------------------------
# Monthly decisions
# --------------------------------------------------------------------------------------------------


@dataclass
class Month:
    t: pd.Timestamp
    names: np.ndarray  # eligible names (columns into mk.symbols)
    signal: np.ndarray
    members: int  # index members with a price at t


class Pipeline:
    def __init__(self, mk: Market, p: dict, cancelled=lambda: False) -> None:
        self.mk, self.p, self.cancelled = mk, p, cancelled
        self.index_id = resolve_index_id(mk.universe, p["index_id"])
        self.pit = membership(mk.universe, mk.month_end, self.index_id).reindex(columns=mk.symbols, fill_value=False)
        self.today = members_at(mk.universe, mk.as_of, self.index_id)
        self.priced = mk.close.reindex(mk.month_end).notna()
        px = mk.pnl_close.reindex(mk.month_end)
        self.fwd = {h: (px.shift(-h) / px.shift(-h + 1) - 1).to_numpy() for h in DECAY_HORIZONS}
        self._months: dict = {}

    def months(self, flags: Flags, window: int) -> list[Month]:
        key = (flags, window)
        if key in self._months:
            return self._months[key]
        mk, p = self.mk, self.p
        today = mk.symbols.isin(sorted(self.today))
        out = []
        for t in mk.month_end:
            if t < mk.days[0]:
                continue
            if self.cancelled():
                raise InterruptedError("run cancelled")
            member = self.pit.loc[t].to_numpy() if flags.pit_universe else today
            member = member & self.priced.loc[t].to_numpy()
            snap = attention_at(mk, t, flags, window, int(p["baseline_days"]))
            ok = member & np.isfinite(snap.signal) & (snap.views >= float(p["min_views"]))
            if ok.sum() < 10:
                continue
            idx = np.flatnonzero(ok)
            out.append(Month(t, idx, snap.signal[idx], int(member.sum())))
        self._months[key] = out
        return out

    def targets(self, cfg: dict, flags: Flags) -> pd.DataFrame:
        rows = {}
        for m in self.months(flags, int(cfg["window_days"])):
            rows[m.t] = pd.Series(portfolio(m.signal, cfg["variant"]), index=self.mk.symbols[m.names])
        return pd.DataFrame(rows).T.reindex(columns=self.mk.symbols).fillna(0.0)

    def path(self, cfg: dict, flags: Flags, until: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        tg = self.targets(cfg, flags)
        return daily_weights(self.mk, tg, until), tg


def portfolio(signal: np.ndarray, variant: str) -> np.ndarray:
    """Weights for one month: the top N equal-weighted, or long the top and short the bottom quintile."""
    order = np.argsort(-signal, kind="stable")
    w = np.zeros(len(signal))
    if variant in TOP:
        top = order[: TOP[variant]]
        w[top] = 1.0 / len(top)
        return w
    if variant == "long_short":
        q = max(1, len(signal) // 5)
        w[order[:q]] = 1.0 / q
        w[order[-q:]] = -1.0 / q
        return w
    raise ValueError(f"unknown variant {variant!r}")


def daily_weights(mk: Market, targets: pd.DataFrame, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Hold each month's targets from the decision on (the engine executes at t+1) until the next decision."""
    w = targets.reindex(mk.sessions).ffill()
    if len(targets):
        w = w[w.index >= targets.index[0]]
    if until is not None:
        w = w[w.index <= until]
    return w.fillna(0.0)


# --------------------------------------------------------------------------------------------------
# Signal diagnostics: information coefficient, quintiles, decay, coverage, concentration
# --------------------------------------------------------------------------------------------------


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10:
        return np.nan
    return float(sps.spearmanr(x[ok], y[ok]).statistic)


def ic_summary(ics: np.ndarray) -> dict[str, Any]:
    """Mean IC, its t-value (mean / standard error) and the IC information ratio (mean / sd, per month)."""
    ics = ics[np.isfinite(ics)]
    n = len(ics)
    if n < 3:
        return {"ic_mean": None, "ic_t": None, "ic_ir": None, "ic_months": n, "ic_hit_rate": None}
    sd = float(ics.std(ddof=1))
    return {
        "ic_mean": float(ics.mean()),
        "ic_t": float(ics.mean() / sd * np.sqrt(n)) if sd > 0 else None,
        "ic_ir": float(ics.mean() / sd) if sd > 0 else None,
        "ic_months": n,
        "ic_hit_rate": float((ics > 0).mean()),
    }


def signal_report(pipe: Pipeline, months: list[Month], lo: pd.Timestamp, hi: pd.Timestamp) -> dict[str, Any]:
    pos = {t: i for i, t in enumerate(pipe.mk.month_end)}
    ics = {h: [] for h in DECAY_HORIZONS}
    quint = []
    coverage = []
    for m in months:
        if not (lo <= m.t <= hi):
            continue
        i = pos[m.t]
        coverage.append(len(m.names) / m.members if m.members else np.nan)
        for h in DECAY_HORIZONS:
            ics[h].append(spearman(m.signal, pipe.fwd[h][i, m.names]))
        r = pipe.fwd[1][i, m.names]
        ok = np.isfinite(r)
        if ok.sum() >= 25:
            q = pd.qcut(pd.Series(m.signal[ok]).rank(method="first"), 5, labels=False).to_numpy()
            quint.append([float(r[ok][q == k].mean()) for k in range(5)])
    main = ic_summary(np.asarray(ics[1], dtype=float))
    qm = np.nanmean(np.asarray(quint), axis=0) if quint else np.full(5, np.nan)
    spread = np.asarray(quint)[:, 4] - np.asarray(quint)[:, 0] if quint else np.array([])
    return {
        **main,
        "ic_decay": [
            {"horizon": f"{h} month{'s' if h > 1 else ''}", **ic_summary(np.asarray(ics[h], dtype=float))}
            for h in DECAY_HORIZONS
        ],
        "quintile_monthly_return": [
            {"quintile": f"Q{k + 1}{' (low)' if k == 0 else ' (high)' if k == 4 else ''}", "mean_return": qm[k]}
            for k in range(5)
        ],
        "quintile_spread_annual": float(spread.mean() * 12) if len(spread) else None,
        "quintile_spread_t": float(spread.mean() / spread.std(ddof=1) * np.sqrt(len(spread)))
        if len(spread) > 2 and spread.std() > 0
        else None,
        "coverage_ratio": float(np.nanmean(coverage)) if coverage else None,
    }


def concentration(mk: Market, targets: pd.DataFrame) -> dict[str, Any]:
    """How much of the book rests on a few names: effective N, sector crowding, P&L of the five best stock-months."""
    if targets.empty:
        return {}
    eff = [effective_n(np.abs(r[r != 0]).to_numpy()) for _, r in targets.iterrows() if (r != 0).any()]
    crowd = []
    for _, r in targets.iterrows():
        held = r.index[r > 0]
        if len(held) and len(mk.sector):
            crowd.append(mk.sector.reindex(held).value_counts(normalize=True).max())
    px = mk.pnl_close.reindex(targets.index.append(pd.DatetimeIndex([mk.sessions[-1]])).unique())
    fwd = (px.shift(-1) / px - 1).reindex(targets.index)
    contrib = (targets * fwd).stack()
    contrib = contrib[contrib != 0].dropna()
    pos = contrib[contrib > 0].sort_values(ascending=False)
    total = float(contrib.sum())
    return {
        "effective_n": float(np.mean(eff)) if eff else None,
        "max_sector_share": float(np.mean(crowd)) if crowd else None,
        "top5_stock_months_pnl_share": float(pos.iloc[:5].sum() / total) if total > 0 and len(pos) else None,
        "monthly_turnover": float(targets.diff().abs().sum(axis=1).iloc[1:].mean()) if len(targets) > 1 else None,
    }


def honest_finding(gross: pd.Series, window: tuple[pd.Timestamp, pd.Timestamp]) -> dict[str, Any]:
    """The course's evidence: about ten monthly returns. Sharpe, its 95 % interval (Lo's standard error) and PSR."""
    g = gross[(gross.index >= window[0]) & (gross.index <= window[1])]
    if len(g) < 40:
        return {}
    monthly = (1 + g).groupby([g.index.year, g.index.month]).prod() - 1
    r = monthly.to_numpy()
    n = len(r)
    sr_m = float(r.mean() / r.std(ddof=1)) if r.std() > 0 else 0.0
    skew, kurt = stats.moments(r)
    se_m = float(np.sqrt((1 - skew * sr_m + (kurt - 1) / 4 * sr_m**2) / (n - 1)))
    return {
        "months": n,
        "sharpe_annual": sr_m * np.sqrt(12),
        "sharpe_lower_95": (sr_m - 1.96 * se_m) * np.sqrt(12),
        "sharpe_upper_95": (sr_m + 1.96 * se_m) * np.sqrt(12),
        "psr_vs_zero": float(stats.probabilistic_sharpe(r, 0.0)),
        "months_for_ci_above_zero": int(np.ceil((1.96 / sr_m) ** 2 * (1 + sr_m**2 / 2))) if sr_m > 0 else None,
    }


# --------------------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------------------


def _sharpe(r: pd.Series) -> float | None:
    r = r.dropna()
    return float(stats.sharpe(r.to_numpy(), 252.0)) if len(r) > 20 else None


def _cagr(r: pd.Series) -> float | None:
    r = r.dropna()
    return float(stats.cagr(r.to_numpy(), 252.0)) if len(r) > 20 else None


def _between(s: pd.Series, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    return s[(s.index >= lo) & (s.index <= hi)]


def _benchmark(mk: Market, returns: pd.DataFrame, index_id: str) -> pd.Series:
    """Equal-weight return of the point-in-time index members (membership as known at the previous close)."""
    m = membership(mk.universe, returns.index, index_id).shift(1, fill_value=False)
    m = m.reindex(columns=returns.columns, fill_value=False)
    return returns.where(m).mean(axis=1).fillna(0.0)


def run(
    ohlcv: PointInTimeView,
    universe: PointInTimeView,
    pageviews: PointInTimeView,
    params: dict | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
    with_waterfall: bool = True,
) -> dict:
    p = {**DEFAULTS, **(params or {})}
    mk = load(ohlcv, universe, pageviews)
    if not len(mk.days):
        raise ValueError("no page views in the snapshot")
    pipe = Pipeline(mk, p, cancelled)
    returns = mk.pnl_close.pct_change(fill_method=None)

    configs = grid(p) if with_grid else [p]
    runs = {}
    for cfg in configs:
        w, tg = pipe.path(cfg, HARDENED)
        runs[(cfg["variant"], int(cfg["window_days"]))] = (cfg, w, tg, run_backtest(w, returns.reindex(w.index)))
    research = {
        key: _sharpe(_between(book["gross_return"], RESEARCH_START, RESEARCH_END)) or float("-inf")
        for key, (_, _, _, book) in runs.items()
    }
    best = max(research, key=lambda key: research[key])
    cfg, w, tg, _ = runs[best]
    impact = SquareRootImpact(
        sigma=trailing_daily_vol(mk.close, bars_per_day=1).reindex(w.index),
        adv=trailing_adv(mk.close, mk.volume, bars_per_day=1).reindex(w.index),
    )
    bench = _benchmark(mk, returns, pipe.index_id).reindex(w.index)
    book = run_backtest(w, returns.reindex(w.index), impact=impact, benchmark=bench)
    gross = book["gross_return"]
    holdout = gross[gross.index > RESEARCH_END]
    post_pub = gross[gross.index >= POST_PUB_START]
    months = pipe.months(HARDENED, int(cfg["window_days"]))
    sig = signal_report(pipe, months, RESEARCH_START, RESEARCH_END)
    sig_hold = signal_report(pipe, months, RESEARCH_END, mk.as_of)
    sig_post_pub = signal_report(pipe, months, POST_PUB_START, mk.as_of)
    diagnostics: dict[str, Any] = {
        "index_id_resolved": pipe.index_id,
        "selected_variant": cfg["variant"],
        "selected_window_days": int(cfg["window_days"]),
        "selection": "best gross Sharpe on the research window (2016–2021) among the grid",
        "research_sharpe": research[best],
        "holdout_sharpe": _sharpe(holdout),
        "holdout_cagr": _cagr(holdout),
        "holdout_start": str(holdout.index[0]) if len(holdout) else None,
        "post_publication_sharpe": _sharpe(post_pub),
        "post_publication_cagr": _cagr(post_pub),
        "post_publication_ic_mean": sig_post_pub["ic_mean"],
        **{k: v for k, v in sig.items() if not isinstance(v, list)},
        "holdout_ic_mean": sig_hold["ic_mean"],
        "holdout_ic_t": sig_hold["ic_t"],
        **concentration(mk, tg),
        "concentration_by_variant": [
            {"variant": v, **concentration(mk, runs[(v, wd)][2])} for (v, wd) in runs if wd == int(cfg["window_days"])
        ],
        "ic_decay": sig["ic_decay"],
        "quintile_monthly_return": sig["quintile_monthly_return"],
        "grid_research_sharpe": [
            {"variant": v, "window_days": wd, "research_sharpe": s if np.isfinite(s) else None}
            for (v, wd), s in research.items()
        ],
    }
    if with_waterfall:
        diagnostics["waterfall"] = waterfall(pipe, returns, p)
        tut_w, _ = pipe.path({**p, "variant": "top5", "window_days": 28}, TUTORIAL, TUTORIAL_WINDOW[1])
        tut = run_backtest(tut_w, returns.reindex(tut_w.index))["gross_return"]
        diagnostics["honest_finding_course_window"] = [
            {"setup": "course (top 5 by engagement level)", **honest_finding(tut, TUTORIAL_WINDOW)},
            {"setup": "benchmark (equal-weight index)", **honest_finding(bench, TUTORIAL_WINDOW)},
            {"setup": "hardened (published book, gross)", **honest_finding(gross, TUTORIAL_WINDOW)},
        ]
    trials = [{"params": c, "book": b} for (c, _, _, b) in runs.values()] if with_grid else []
    return {
        "book": book,
        "signals": weight_changes(tg),
        "params": cfg,
        "trials": trials,
        "diagnostics": diagnostics,
    }


WATERFALL = (
    ("course setup: today's list, engagement level, data of the whole month, top 5", TUTORIAL),
    ("+ point-in-time index membership", replace(TUTORIAL, pit_universe=True)),
    ("+ abnormal attention instead of its level", replace(TUTORIAL, pit_universe=True, abnormal=True)),
    ("+ publication lag of the page views, 36 h (the hardened signal)", HARDENED),
)


def waterfall(pipe: Pipeline, returns: pd.DataFrame, p: dict) -> list[dict[str, Any]]:
    """From the course's setup to the hardened signal, one switch at a time (top 5, 28-day window, gross): on the
    course's ten months and on the research window, with the research IC."""
    cfg = {**p, "variant": "top5", "window_days": 28}
    out = []
    for label, flags in WATERFALL:
        w, _ = pipe.path(cfg, flags)
        g = run_backtest(w, returns.reindex(w.index))["gross_return"]
        rep = signal_report(pipe, pipe.months(flags, 28), RESEARCH_START, RESEARCH_END)
        out.append(
            {
                "step": label,
                "sharpe_course_window": _sharpe(_between(g, *TUTORIAL_WINDOW)),
                "sharpe_research": _sharpe(_between(g, RESEARCH_START, RESEARCH_END)),
                "cagr_research": _cagr(_between(g, RESEARCH_START, RESEARCH_END)),
                "ic_research": rep["ic_mean"],
            }
        )
    return out
