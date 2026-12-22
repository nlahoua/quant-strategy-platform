"""Stylised market simulator and null models.

Design goals: realistic enough to stress the platform (fat tails, volatility clustering, regime switches,
bitemporal revisions, broken rows) and fully deterministic given a seed. Planted signals have known
mechanics, so the platform can be checked for finding what is there and not finding what is not.

Assets
------
* ``SIMBTC``   GARCH(1,1), Student-t, regimes; *planted* short-horizon continuation after hourly shocks
               and weak slow trend regimes.
* ``SIMETH``   GARCH(1,1), Student-t, regimes; *planted* slow trend regimes.

Funding of both perps rises with the trailing 3-day return (longs crowd into rallies).
* ``SIMNOISE`` GARCH(1,1), Student-t, regimes; no signal at all (negative control).

Equities (M4, :func:`generate_equities`): 260 stocks with factor loadings and a planted momentum drift, a
200-member index with quarterly reviews and delistings, FF5 + momentum factors and the 2010–2024 rate history.

Attention (M5, :func:`generate_attention`): daily page views of the equity names from 2015-07 with a planted
abnormal-attention effect on the next month's return, on its own random stream.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats as qstats

BAR = pd.Timedelta(minutes=5)
BARS_PER_DAY = 288
DEFAULT_START = pd.Timestamp("2024-12-01", tz="UTC")
DEFAULT_DAYS = 730

REVISION_SYMBOL = "SIMBTC"
REVISION_EVENT_TIME = pd.Timestamp("2026-03-12 14:05", tz="UTC")
REVISION_DELAY = pd.Timedelta(hours=48)
REVISION_FACTOR = 1.08  # fat-finger print, corrected two days later


@dataclass(frozen=True)
class AssetSpec:
    symbol: str
    price0: float
    daily_vol: float
    breakout: bool = False  # planted continuation after hourly shocks
    trend_drift: float = 0.0  # planted absolute daily drift in trend regimes
    alpha: float = 0.06
    beta: float = 0.92
    nu: float = 4.5


ASSETS = (
    AssetSpec("SIMBTC", 60_000.0, 0.030, breakout=True, trend_drift=0.0030),
    AssetSpec("SIMETH", 3_000.0, 0.036, trend_drift=0.0050),
    AssetSpec("SIMNOISE", 100.0, 0.040),
)

# planted-signal parameters (documented in modules/sources/simulator/MEMO.md)
BREAKOUT_THRESHOLD = 2.0  # hourly shock size in hourly sigmas
BREAKOUT_KAPPA = 0.20  # initial drift after a shock, in 5-min sigmas
BREAKOUT_DECAY = 0.98  # per-bar decay of that drift
TREND_MEAN_DAYS = 50.0


def _student_t(rng: np.random.Generator, nu: float, size: int | tuple[int, ...]) -> np.ndarray:
    """Unit-variance Student-t innovations."""
    return rng.standard_t(nu, size) / math.sqrt(nu / (nu - 2.0))


def _markov(rng: np.random.Generator, n: int, p_stay: np.ndarray) -> np.ndarray:
    """Discrete Markov chain with uniform switching to the other states."""
    k = p_stay.size
    states = np.empty(n, dtype=np.int64)
    s = 0
    u = rng.random(n)
    j = rng.integers(0, max(k - 1, 1), n)
    for i in range(n):
        if u[i] > p_stay[s]:
            others = [x for x in range(k) if x != s]
            s = others[j[i] % len(others)]
        states[i] = s
    return states


def _simulate_returns(rng: np.random.Generator, spec: AssetSpec, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    """5-minute log returns and conditional sigmas of one asset."""
    n = n_days * BARS_PER_DAY
    sig_bar = spec.daily_vol / math.sqrt(BARS_PER_DAY)
    omega = sig_bar**2 * (1.0 - spec.alpha - spec.beta)
    vol_regime = _markov(rng, n_days, np.array([0.985, 0.94]))  # calm / stress
    omega_mult = np.repeat(np.where(vol_regime == 1, 2.5, 0.6), BARS_PER_DAY)
    drift = np.zeros(n)
    if spec.trend_drift > 0:
        trend = _markov(rng, n_days, np.full(3, 1.0 - 1.0 / TREND_MEAN_DAYS))  # flat / up / down
        drift = np.repeat(np.select([trend == 1, trend == 2], [1.0, -1.0], 0.0), BARS_PER_DAY)
        drift *= spec.trend_drift / BARS_PER_DAY
    z = _student_t(rng, spec.nu, n)

    a, b = spec.alpha, spec.beta
    breakout = spec.breakout
    r = np.empty(n)
    sig = np.empty(n)
    var = sig_bar**2
    eps_prev = 0.0
    m = 0.0
    hour_acc = 0.0
    hour_var = 0.0
    for i in range(n):
        var = omega * omega_mult[i] + a * eps_prev * eps_prev + b * var
        s = math.sqrt(var)
        eps = s * z[i]
        ri = drift[i] + m + eps
        r[i] = ri
        sig[i] = s
        eps_prev = eps
        if breakout:
            m *= BREAKOUT_DECAY
            hour_acc += ri
            hour_var += var
            if (i + 1) % 12 == 0:
                if abs(hour_acc) > BREAKOUT_THRESHOLD * math.sqrt(hour_var):
                    m = math.copysign(BREAKOUT_KAPPA * s, hour_acc)
                hour_acc = 0.0
                hour_var = 0.0
    return r, sig


def generate_market(
    seed: int, start: pd.Timestamp = DEFAULT_START, n_days: int = DEFAULT_DAYS, inject_faults: bool = True
) -> dict[str, pd.DataFrame]:
    """All capabilities of the simulated crypto market, bitemporally stamped.

    Returns a dict ``capability -> DataFrame`` following ``qsp_core.contract.CAPABILITY_SCHEMAS``.
    """
    root = np.random.SeedSequence(seed)
    child = root.spawn(len(ASSETS) + 3)
    n = n_days * BARS_PER_DAY
    event_time = pd.date_range(start + BAR, periods=n, freq=BAR)  # bar close times

    ohlcv_parts: list[pd.DataFrame] = []
    daily_close: dict[str, pd.Series] = {}
    trend_proxy: dict[str, np.ndarray] = {}
    for spec, ss in zip(ASSETS, child[: len(ASSETS)], strict=True):
        rng = np.random.default_rng(ss)
        r, sig = _simulate_returns(rng, spec, n_days)
        close = spec.price0 * np.exp(np.cumsum(r))
        open_ = np.concatenate([[spec.price0], close[:-1]])
        wick = np.abs(rng.standard_normal((2, n))) * sig * 0.6
        high = np.maximum(open_, close) * np.exp(wick[0])
        low = np.minimum(open_, close) * np.exp(-wick[1])
        volume = rng.lognormal(mean=3.0, sigma=0.4, size=n) * (1.0 + np.abs(r) / sig)
        df = pd.DataFrame(
            {
                "symbol": spec.symbol,
                "event_time": event_time,
                "knowledge_time": event_time,  # a bar is known at its close
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )
        ohlcv_parts.append(df)
        daily_close[spec.symbol] = pd.Series(close, index=event_time).resample("1D").last()
        trend_proxy[spec.symbol] = r

    ohlcv = pd.concat(ohlcv_parts, ignore_index=True)

    # --- bitemporal revision: fat-finger print on SIMBTC, corrected 48 h later -----------------
    mask = (ohlcv["symbol"] == REVISION_SYMBOL) & (ohlcv["event_time"] == REVISION_EVENT_TIME)
    true_row = ohlcv[mask].copy()
    ohlcv.loc[mask, "close"] = true_row["close"].to_numpy() * REVISION_FACTOR
    ohlcv.loc[mask, "high"] = np.maximum(true_row["high"].to_numpy(), ohlcv.loc[mask, "close"].to_numpy())
    true_row["knowledge_time"] = true_row["event_time"] + REVISION_DELAY
    parts = [ohlcv, true_row]

    # --- deliberately broken rows: must end up in quarantine, never in a snapshot ---------------
    if inject_faults:
        base = ohlcv[ohlcv["symbol"] == "SIMNOISE"].iloc[[1000, 2000, 3000]].copy()
        base["knowledge_time"] = base["event_time"] + pd.Timedelta(hours=1)
        b = base.copy()
        b.iloc[0, b.columns.get_loc("high")] = b.iloc[0]["low"] * 0.5  # high < low
        b.iloc[1, b.columns.get_loc("close")] = np.nan  # missing value
        b.iloc[2, b.columns.get_loc("knowledge_time")] = b.iloc[2]["event_time"] - pd.Timedelta(hours=1)
        parts.append(b)
    ohlcv = pd.concat(parts, ignore_index=True)

    # --- perpetual funding, settled every 8 hours ------------------------------------------------
    frng = np.random.default_rng(child[len(ASSETS)])
    f_times = pd.date_range(start + pd.Timedelta(hours=8), periods=n_days * 3, freq="8h")
    funding_parts = []
    for sym in ("SIMBTC", "SIMETH"):
        r = trend_proxy[sym]
        # trailing 3-day return per settlement: longs crowd into rallies and pay more funding
        cum = np.concatenate([[0.0], np.cumsum(r)])
        idx = np.arange(1, n_days * 3 + 1) * 96  # bars per 8h
        trail = cum[idx] - cum[np.maximum(idx - 3 * BARS_PER_DAY, 0)]
        noise = np.zeros(idx.size)
        e = frng.standard_normal(idx.size) * 0.00003
        for i in range(1, idx.size):
            noise[i] = 0.8 * noise[i - 1] + e[i]
        rate = 0.0001 + 0.0015 * trail + noise
        funding_parts.append(
            pd.DataFrame({"symbol": sym, "event_time": f_times, "knowledge_time": f_times, "funding_rate": rate})
        )
    funding = pd.concat(funding_parts, ignore_index=True)

    # --- 3-month T-bill (risk-free), published the next day --------------------------------------
    rrng = np.random.default_rng(child[len(ASSETS) + 1])
    days = pd.date_range(start, periods=n_days, freq="1D")
    level = np.empty(n_days)
    x = 0.0435
    for i in range(n_days):
        x = x + 0.01 * (0.0360 - x) + rrng.standard_normal() * 0.0004
        level[i] = x
    rates = pd.DataFrame(
        {
            "symbol": "DTB3",
            "event_time": days,
            "knowledge_time": days + pd.Timedelta(days=1),
            "value": level,
        }
    )
    return {"crypto.spot.ohlcv": ohlcv, "crypto.perp.funding": funding, "macro.us.rates": rates}


# --------------------------------------------------------------------------------------------------
# Synthetic US equity market (M4): prices, point-in-time index membership, factors, rate history
# --------------------------------------------------------------------------------------------------
#
# Generated from its own seed stream (``SeedSequence([seed, EQUITY_STREAM])``), so the crypto market above stays
# bit-identical. Planted mechanics, all documented in modules/sources/simulator/MEMO.md:
#
# * factor structure: every stock loads on MKT, SMB, HML, RMW and CMA with known betas;
# * momentum: each stock carries a slowly mean-reverting latent drift (monthly AR(1)), so past winners keep
#   winning on average. The published MOM factor is winners-minus-losers of the index members, built from the
#   simulated stocks themselves, so a strategy that rides this drift must load on MOM;
# * survivorship: at each quarterly review the index drops its worst trailing-year performer and adds the best
#   non-member; half of the dropped names are delisted after a crash and stop trading. Today's membership list
#   applied to the past therefore looks better than the point-in-time index (the course's bias, measurable).

EQUITY_STREAM = 4242
EQ_START = pd.Timestamp("2010-01-04", tz="UTC")
EQ_END = pd.Timestamp("2026-11-30", tz="UTC")
EQ_INDEX = "SIM200"
EQ_NAMES = 260
EQ_MEMBERS = 200
EQ_CLOSE_HOUR = 21  # session close, UTC upper bound of the NYSE close (Data Contract)
EQ_FACTOR_LAG = pd.Timedelta(days=60)  # factor library published with a lag (Data Contract)
MOMENTUM_PHI = 0.92  # monthly persistence of the latent drift
MOMENTUM_SD = 0.10  # stationary cross-sectional sd of the annual latent drift
DELIST_CRASH = 0.03  # daily log drift over the 15 sessions before a delisting
SECTORS = (
    "Communication Services",
    "Consumer Discretionary",
    "Consumer Staples",
    "Energy",
    "Financials",
    "Health Care",
    "Industrials",
    "Information Technology",
    "Materials",
    "Real Estate",
    "Utilities",
)
# piecewise-linear anchor path of the 3-month T-bill before the crypto window (shape of 2010–2024), ending at the
# first value of the simulated crypto-era series
RATE_ANCHORS = (
    ("2010-01-01", 0.0005),
    ("2015-11-30", 0.0010),
    ("2016-12-31", 0.0050),
    ("2018-12-31", 0.0237),
    ("2019-12-31", 0.0155),
    ("2020-04-30", 0.0010),
    ("2021-12-31", 0.0005),
    ("2022-12-31", 0.0425),
    ("2023-08-31", 0.0530),
    ("2024-07-31", 0.0520),
    ("2024-11-30", 0.0435),
)


def _rate_history(rng: np.random.Generator, end: pd.Timestamp = DEFAULT_START) -> pd.DataFrame:
    """DTB3 from 2010 up to the day before the crypto-era series starts (no overlap, continuous level)."""
    days = pd.date_range(pd.Timestamp("2010-01-01", tz="UTC"), end - pd.Timedelta(days=1), freq="1D")
    xs = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d, _ in RATE_ANCHORS])
    base = np.interp(days.asi8, xs.asi8, [v for _, v in RATE_ANCHORS])
    noise = np.zeros(len(days))
    e = rng.standard_normal(len(days)) * 0.0002
    for i in range(1, len(days)):
        noise[i] = 0.97 * noise[i - 1] + e[i]
    noise[-30:] *= np.linspace(1.0, 0.0, 30)  # land on the anchor the crypto-era series starts from
    level = np.maximum(base + noise, 0.0)
    return pd.DataFrame(
        {"symbol": "DTB3", "event_time": days, "knowledge_time": days + pd.Timedelta(days=1), "value": level}
    )


def generate_equities(
    seed: int,
    start: pd.Timestamp = EQ_START,
    end: pd.Timestamp = EQ_END,
    n_names: int = EQ_NAMES,
    n_members: int = EQ_MEMBERS,
    recent_rates: pd.DataFrame | None = None,
    latent: bool = False,
) -> dict[str, Any]:
    """Daily equity bars, index membership events, daily factors and the rate history (Data Contract v1).

    ``recent_rates``: the crypto-era DTB3 series of :func:`generate_market`, so stock returns and the published RF
    factor use the same risk-free rate as the rest of the platform. ``latent``: also return the generator's hidden
    state under ``"_latent"`` (for :func:`generate_attention`); it draws no extra random numbers, so the published
    frames are bit-identical either way."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, EQUITY_STREAM]))
    sessions = pd.bdate_range(start, end, tz="UTC")
    t, n = len(sessions), n_names
    symbols = [f"EQ{i:03d}" for i in range(1, n + 1)]
    rates = _rate_history(np.random.default_rng(np.random.SeedSequence([seed, EQUITY_STREAM, 1])))
    known = pd.concat([rates, recent_rates]) if recent_rates is not None else rates
    rate_day = known.set_index(known["event_time"].dt.normalize())["value"]
    rf_annual = rate_day.reindex(sessions.normalize()).ffill().bfill().to_numpy()
    rf_d = rf_annual / 252.0

    # --- factors: GARCH market, Student-t style factors --------------------------------------------
    z = _student_t(rng, 5.0, t)
    mkt = np.empty(t)
    var = 0.0001
    prev = 0.0
    for i in range(t):
        var = 0.0001 * (1 - 0.09 - 0.89) + 0.09 * prev * prev + 0.89 * var
        prev = np.sqrt(var) * z[i]
        mkt[i] = 0.00035 + prev
    style_mean = np.array([0.00008, 0.00004, 0.00010, 0.00005])  # SMB, HML, RMW, CMA
    style = style_mean + _student_t(rng, 6.0, (t, 4)) * np.array([0.005, 0.005, 0.004, 0.003])

    # --- stocks: loadings, latent momentum drift, idiosyncratic GARCH ----------------------------
    beta = np.clip(rng.normal(1.0, 0.3, n), 0.3, 2.0)
    loads = rng.normal(0.0, 0.5, (n, 4))
    month = sessions.year * 12 + sessions.month
    m_codes, m_index = np.unique(month, return_inverse=True)
    drift = np.empty((len(m_codes), n))
    drift[0] = rng.normal(0.0, MOMENTUM_SD, n)
    shock = rng.normal(0.0, MOMENTUM_SD * np.sqrt(1 - MOMENTUM_PHI**2), (len(m_codes), n))
    for m in range(1, len(m_codes)):
        drift[m] = MOMENTUM_PHI * drift[m - 1] + shock[m]
    idio_vol = rng.uniform(0.18, 0.45, n) / np.sqrt(252.0)
    zi = _student_t(rng, 5.0, (t, n))
    eps = np.empty((t, n))
    v = idio_vol**2
    e_prev = np.zeros(n)
    for i in range(t):
        v = idio_vol**2 * (1 - 0.05 - 0.92) + 0.05 * e_prev * e_prev + 0.92 * v
        e_prev = np.sqrt(v) * zi[i]
        eps[i] = e_prev
    r = rf_d[:, None] + mkt[:, None] * beta + style @ loads.T + drift[m_index] / 252.0 + eps

    # --- index membership with quarterly reviews; delistings end a price series --------------------
    alive_until = np.full(n, t)  # first session without a bar
    members = np.zeros(n, dtype=bool)
    members[rng.choice(n, n_members, replace=False)] = True
    events = [(sessions[0].normalize(), j, True, 0) for j in np.flatnonzero(members)]
    reviews = [d for d in sessions if d.month in (3, 6, 9, 12) and 15 <= d.day <= 21 and d.weekday() == 4]
    for d in reviews:
        i = sessions.get_loc(d)
        if i < 260:
            continue
        cum = r[i - 252 : i + 1].sum(axis=0)
        cand_out = np.flatnonzero(members & (alive_until > i + 20))
        cand_in = np.flatnonzero(~members & (alive_until > i + 20))
        if len(cand_out) == 0 or len(cand_in) == 0:
            continue
        out = cand_out[np.argmin(cum[cand_out])]
        inn = cand_in[np.argmax(cum[cand_in])]
        members[out], members[inn] = False, True
        lag = int(rng.integers(0, 4))
        events += [(d.normalize(), out, False, lag), (d.normalize(), inn, True, lag)]
        if rng.random() < 0.5:  # delisted: a crash, then no more bars
            r[i + 1 : i + 16, out] -= DELIST_CRASH
            alive_until[out] = i + 16
    alive = np.arange(t)[:, None] < alive_until[None, :]

    # --- bars ----------------------------------------------------------------------------------------
    p0 = np.exp(rng.normal(np.log(50.0), 0.6, n))
    close = p0 * np.exp(np.cumsum(r, axis=0))
    sig = np.sqrt(idio_vol**2 + (beta * 0.01) ** 2)
    open_ = np.vstack([p0, close[:-1]]) * np.exp(rng.normal(0.0, 0.25, (t, n)) * sig)
    wick = np.abs(rng.standard_normal((2, t, n))) * 0.5 * sig
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    mcap0 = np.exp(rng.normal(np.log(20e9), 1.0, n))
    dollar = 0.005 * mcap0 * (close / p0) * rng.lognormal(0.0, 0.3, (t, n)) * (1.0 + np.abs(r - rf_d[:, None]) / sig)
    volume = dollar / close
    stamp = sessions + pd.Timedelta(hours=EQ_CLOSE_HOUR)
    ii, jj = np.nonzero(alive)
    ohlcv = pd.DataFrame(
        {
            "symbol": np.array(symbols)[jj],
            "event_time": stamp[ii],
            "knowledge_time": stamp[ii],
            "open": open_[ii, jj],
            "high": high[ii, jj],
            "low": low[ii, jj],
            "close": close[ii, jj],
            "adj_close": close[ii, jj],
            "volume": volume[ii, jj],
        }
    ).sort_values(["symbol", "event_time"], kind="stable", ignore_index=True)

    sector = rng.choice(len(SECTORS), n)
    universe = pd.DataFrame(
        [
            {
                "symbol": symbols[j],
                "event_time": d,
                "knowledge_time": d + pd.Timedelta(days=lag),
                "index_id": EQ_INDEX,
                "member": member,
                "security": f"Sim Corp {symbols[j][2:]}",
                "sector": SECTORS[sector[j]],
                "article": f"Sim_Corp_{symbols[j][2:]}",
            }
            for d, j, member, lag in events
        ]
    ).sort_values(["symbol", "event_time"], kind="stable", ignore_index=True)

    # --- MOM: winners minus losers of the members, formed monthly on the 12-2 month return ----------
    log_px = np.where(alive, np.log(close), np.nan)
    month_end = np.flatnonzero(np.r_[m_index[1:] != m_index[:-1], True])
    member_at = np.zeros((t, n), dtype=bool)
    state = np.zeros(n, dtype=bool)
    ev = sorted(events, key=lambda e: e[0])
    k = 0
    for i, d in enumerate(sessions.normalize()):
        while k < len(ev) and ev[k][0] <= d:
            state[ev[k][1]] = ev[k][2]
            k += 1
        member_at[i] = state
    mom = np.zeros(t)
    for a, b in itertools.pairwise(month_end):
        if a < 252:
            continue
        past = log_px[a - 21] - log_px[a - 252]
        ok = member_at[a] & alive[a] & np.isfinite(past)
        if ok.sum() < 20:
            continue
        lo, hi = np.quantile(past[ok], [0.3, 0.7])
        win, lose = ok & (past >= hi), ok & (past <= lo)
        seg = np.where(alive[a + 1 : b + 1], r[a + 1 : b + 1], np.nan)
        mom[a + 1 : b + 1] = np.nanmean(seg[:, win], axis=1) - np.nanmean(seg[:, lose], axis=1)
    fvals = {
        "MKT_RF": mkt,
        "SMB": style[:, 0],
        "HML": style[:, 1],
        "RMW": style[:, 2],
        "CMA": style[:, 3],
        "MOM": mom,
        "RF": rf_d,
    }
    day = sessions.normalize()
    factors = pd.concat(
        [
            pd.DataFrame({"symbol": f, "event_time": day, "knowledge_time": day + EQ_FACTOR_LAG, "value": vals})
            for f, vals in fvals.items()
        ],
        ignore_index=True,
    )
    result: dict[str, Any] = {
        "equities.us.ohlcv": ohlcv,
        "equities.us.universe": universe,
        "equities.us.factors": factors,
        "macro.us.rates": rates,
    }
    if latent:
        result["_latent"] = {
            "sessions": sessions,
            "symbols": symbols,
            "alive": alive,
            "resid": r - rf_d[:, None] - mkt[:, None] * beta - style @ loads.T,  # drift + idiosyncratic (+ crash)
            "shock": np.abs(r - rf_d[:, None]) / sig,  # daily move in units of the name's typical sigma
            "mcap0": mcap0,
        }
    return result


# --------------------------------------------------------------------------------------------------
# Attention (M5): daily Wikipedia-style page views of the equity names
# --------------------------------------------------------------------------------------------------
# Own random stream: adding attention changes no equity or crypto number. Planted mechanics (MEMO.md):
#
# * level: views scale with company size (log market cap) plus a slowly wandering name-specific level, so the raw
#   view count ranks big companies first and says nothing about returns (the course's engagement level);
# * abnormal attention: each calendar month a name's views shift by a monthly component that loads on the name's
#   residual return (drift + idiosyncratic) of the NEXT month (ATTENTION_IC1) and, weaker, of the month after
#   (ATTENTION_IC2). This is the Da-Engelberg-Gao effect with a known strength and a known decay;
# * news: views jump on days with large absolute moves and fade over a few days, a contemporaneous reaction with
#   no forecasting power (a confounder the signal has to survive);
# * weekly seasonality, autocorrelated daily noise, a slow platform-wide decline (desktop to mobile);
# * coverage: some names have no article, some articles start late, single days are missing.
# Rows carry event_time = day 00:00 UTC and knowledge_time = day + 36 h (Data Contract), from 2015-07-01.

ATTENTION_STREAM = 4343
ATTENTION_START = pd.Timestamp("2015-07-01", tz="UTC")
ATTENTION_LAG = pd.Timedelta(hours=36)
ATTENTION_IC1 = 0.09  # loading of the monthly abnormal component on next month's residual return (z units)
ATTENTION_IC2 = 0.045  # ... on the residual return two months ahead (decay)
ATTENTION_ABNORMAL_SD = 0.20  # sd of the monthly abnormal component, log views
ATTENTION_NO_ARTICLE = 0.06  # share of names without an article
ATTENTION_LATE_START = 0.10  # share of articles created after the first day
ATTENTION_MISSING_DAY = 0.004  # share of single missing days


def _monthly_residual_z(lat: dict, months: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score of each name's summed residual return per calendar month (0 where not trading)."""
    sess = lat["sessions"]
    code = np.asarray(sess.year * 12 + sess.month)
    resid = np.where(lat["alive"], lat["resid"], 0.0)
    out = np.zeros((len(months), resid.shape[1]))
    for k, m in enumerate(months):
        rows = code == m
        if not rows.any():
            continue
        ok = lat["alive"][rows].all(axis=0)
        if ok.sum() < 10:
            continue
        s = resid[rows].sum(axis=0)
        out[k, ok] = (s[ok] - s[ok].mean()) / s[ok].std()
    return out


def generate_attention(seed: int, lat: dict, start: pd.Timestamp = ATTENTION_START) -> pd.DataFrame:
    """Daily page views (``alt.attention.pageviews``) of the equity names, see the planted mechanics above."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, ATTENTION_STREAM]))
    sessions, symbols, alive = lat["sessions"], lat["symbols"], lat["alive"]
    n = len(symbols)
    days = pd.date_range(start, sessions[-1].normalize(), freq="1D")
    t = len(days)
    month = np.asarray(days.year * 12 + days.month)
    m_codes, m_idx = np.unique(month, return_inverse=True)

    # abnormal monthly component, loaded on the residual return of the next two months
    z1 = _monthly_residual_z(lat, m_codes + 1)
    z2 = _monthly_residual_z(lat, m_codes + 2)
    noise = rng.standard_normal((len(m_codes), n))
    abnormal = ATTENTION_IC1 * z1 + ATTENTION_IC2 * z2 + np.sqrt(1 - ATTENTION_IC1**2 - ATTENTION_IC2**2) * noise

    # slow level: size plus a monthly random walk with mean reversion
    base = np.log(800.0) + 0.7 * np.log(lat["mcap0"] / 20e9) + rng.normal(0.0, 0.5, n)
    level = np.zeros((len(m_codes), n))
    steps = rng.normal(0.0, 0.08, (len(m_codes), n))
    for k in range(1, len(m_codes)):
        level[k] = 0.97 * level[k - 1] + steps[k]

    # daily noise, weekly pattern, platform trend
    e = rng.normal(0.0, 0.12, (t, n))
    ar = np.empty((t, n))
    ar[0] = e[0]
    for i in range(1, t):
        ar[i] = 0.6 * ar[i - 1] + e[i]
    weekly = np.where(days.day_of_week >= 5, -0.18, 0.02)
    trend = -0.03 * (days - days[0]).days.to_numpy() / 365.25

    # news reaction: map each day to the session of that date (weekends: none)
    day_pos = sessions.normalize().get_indexer(days)
    news = np.zeros((t, n))
    traded = day_pos >= 0
    news[traded] = 0.6 * np.maximum(lat["shock"][day_pos[traded]] - 2.0, 0.0)
    news = pd.DataFrame(news).ewm(halflife=1.5, adjust=False).mean().to_numpy()

    log_v = (
        base[None, :]
        + level[m_idx]
        + ATTENTION_ABNORMAL_SD * abnormal[m_idx]
        + weekly[:, None]
        + trend[:, None]
        + ar
        + news
    )
    views = np.maximum(np.rint(np.exp(log_v)), 0).astype(np.int64)

    # coverage: articles, creation dates, delistings (articles stay, but the series stops one month later), gaps
    has_article = rng.random(n) >= ATTENTION_NO_ARTICLE
    first = np.zeros(n, dtype=int)
    late = rng.random(n) < ATTENTION_LATE_START
    first[late] = rng.integers(30, 4 * 365, late.sum())
    last_session = np.where(alive.any(axis=0), alive.shape[0] - 1 - np.argmax(alive[::-1], axis=0), -1)
    stop = days.searchsorted(sessions[last_session].normalize() + pd.Timedelta(days=30), side="right")
    gap = rng.random((t, n)) < ATTENTION_MISSING_DAY
    row_idx = np.arange(t)[:, None]
    keep = has_article[None, :] & (row_idx >= first[None, :]) & (row_idx < stop[None, :]) & ~gap
    # a name listed after the start has no article before its first bar
    first_bar = days.searchsorted(sessions[np.argmax(alive, axis=0)].normalize())
    keep &= row_idx >= first_bar[None, :]
    ii, jj = np.nonzero(keep)
    out = pd.DataFrame(
        {
            "symbol": np.array(symbols)[jj],
            "event_time": days[ii],
            "knowledge_time": days[ii] + ATTENTION_LAG,
            "article": np.array([f"Sim_Corp_{s[2:]}" for s in symbols])[jj],
            "views": views[ii, jj],
        }
    )
    return out.sort_values(["symbol", "event_time"], kind="stable", ignore_index=True)


def generate_all(seed: int) -> dict[str, pd.DataFrame]:
    """Everything the simulator serves: crypto (M0), US equities (M4), page views (M5),
    global portfolio (M8), and intraday order-flow & news intelligence (M10)."""
    out = generate_market(seed)
    eq = generate_equities(seed, recent_rates=out["macro.us.rates"], latent=True)
    lat = eq.pop("_latent")
    for cap, frame in eq.items():
        out[cap] = pd.concat([frame, out[cap]], ignore_index=True) if cap in out else frame
    out["alt.attention.pageviews"] = generate_attention(seed, lat)
    for cap, frame in generate_global_portfolio(seed).items():
        out[cap] = frame
    for cap, frame in generate_market_intelligence(seed).items():
        out[cap] = frame
    return out


# --------------------------------------------------------------------------------------------------
# Synthetic intraday 1m bars, order flow & news ground truth (M10: independent RNG stream)
# --------------------------------------------------------------------------------------------------

MARKET_INTEL_STREAM = 10101
M10_END = pd.Timestamp("2026-11-30 21:00:00", tz="UTC")
M10_FLOW_SIGNAL_SYMBOL = "AAPL"
M10_FLOW_SIGNAL_TIME = pd.Timestamp("2026-11-30 16:00:00", tz="UTC")
M10_FLOW_SIGNAL_DRIFT = 0.012  # +1.2% cumulative drift over 15m strictly after burst
M10_FLOW_CRYPTO_SYMBOL = "SIMBTC"
M10_FLOW_CRYPTO_TIME = pd.Timestamp("2026-11-30 15:00:00", tz="UTC")
M10_FLOW_CRYPTO_DRIFT = -0.012  # -1.2% cumulative drift over 15m strictly after bearish burst
M10_POS_CATALYST_ID = "news-sim-cat-pos-01"
M10_POS_CATALYST_SYMBOL = "ASML.AS"
M10_POS_CATALYST_TIME = pd.Timestamp("2026-11-30 14:15:00", tz="UTC")
M10_POS_CATALYST_DRIFT = 0.024  # +2.4% over 30m strictly after knowledge_time
M10_NEG_CATALYST_ID = "news-sim-cat-neg-01"
M10_NEG_CATALYST_SYMBOL = "LHA.DE"
M10_NEG_CATALYST_TIME = pd.Timestamp("2026-11-30 13:30:00", tz="UTC")
M10_NEG_CATALYST_DRIFT = -0.022  # -2.2% over 30m strictly after knowledge_time
M10_BACKDATED_ID = "news-sim-backdated-01"
M10_BACKDATED_SYMBOL = "MSFT"
M10_BACKDATED_EVENT_TIME = pd.Timestamp("2026-11-30 09:15:00", tz="UTC")
M10_BACKDATED_KNOWLEDGE_TIME = pd.Timestamp("2026-11-30 16:45:00", tz="UTC")

M10_TRUTH: dict[str, Any] = {
    "flow_bullish": {
        "symbol": M10_FLOW_SIGNAL_SYMBOL,
        "event_time": M10_FLOW_SIGNAL_TIME.isoformat(),
        "horizon_minutes": 15,
        "expected_drift": M10_FLOW_SIGNAL_DRIFT,
    },
    "flow_bearish": {
        "symbol": M10_FLOW_CRYPTO_SYMBOL,
        "event_time": M10_FLOW_CRYPTO_TIME.isoformat(),
        "horizon_minutes": 15,
        "expected_drift": M10_FLOW_CRYPTO_DRIFT,
    },
    "catalyst_pos": {
        "news_id": M10_POS_CATALYST_ID,
        "symbol": M10_POS_CATALYST_SYMBOL,
        "knowledge_time": M10_POS_CATALYST_TIME.isoformat(),
        "horizon_minutes": 30,
        "expected_drift": M10_POS_CATALYST_DRIFT,
    },
    "catalyst_neg": {
        "news_id": M10_NEG_CATALYST_ID,
        "symbol": M10_NEG_CATALYST_SYMBOL,
        "knowledge_time": M10_NEG_CATALYST_TIME.isoformat(),
        "horizon_minutes": 30,
        "expected_drift": M10_NEG_CATALYST_DRIFT,
    },
    "backdated_news": {
        "news_id": M10_BACKDATED_ID,
        "symbol": M10_BACKDATED_SYMBOL,
        "event_time": M10_BACKDATED_EVENT_TIME.isoformat(),
        "knowledge_time": M10_BACKDATED_KNOWLEDGE_TIME.isoformat(),
    },
    "noise_prefix": "news-sim-noise-",
    "noise_count": 12,
}


def _session_timestamps_1m(region: str, asset_class: str, days: list[pd.Timestamp]) -> pd.DatetimeIndex:
    """Realistic 1-minute bar-close timestamps per exchange region (UTC)."""
    stamps: list[pd.DatetimeIndex] = []
    if asset_class == "crypto":
        # Last 2 UTC days at 1m (2,880 bars per crypto symbol) keeps snapshot snappy while supporting 1D/1h/15m/5m/1m.
        for d in days[-2:]:
            stamps.append(pd.date_range(d + pd.Timedelta(minutes=1), periods=1440, freq="1min", tz="UTC"))
    elif region == "North America":
        for d in days:
            stamps.append(
                pd.date_range(
                    d + pd.Timedelta(hours=14, minutes=31),
                    d + pd.Timedelta(hours=21, minutes=0),
                    freq="1min",
                    tz="UTC",
                )
            )
    elif region == "Asia-Pacific":
        for d in days:
            stamps.append(
                pd.date_range(
                    d + pd.Timedelta(hours=0, minutes=1),
                    d + pd.Timedelta(hours=6, minutes=0),
                    freq="1min",
                    tz="UTC",
                )
            )
    else:
        for d in days:
            stamps.append(
                pd.date_range(
                    d + pd.Timedelta(hours=8, minutes=1),
                    d + pd.Timedelta(hours=16, minutes=30),
                    freq="1min",
                    tz="UTC",
                )
            )
    out = stamps[0]
    for s in stamps[1:]:
        out = out.append(s)
    return out


def _build_m10_news_events(seed: int) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build causal simulated news events (catalysts, zero-effect noise controls, and one backdated item)."""
    from .market_intel import score_headline, tag_topics

    specs: list[dict[str, Any]] = [
        # Planted positive catalyst
        {
            "news_id": M10_POS_CATALYST_ID,
            "event_time": M10_POS_CATALYST_TIME - pd.Timedelta(minutes=2),
            "knowledge_time": M10_POS_CATALYST_TIME,
            "headline": "ASML beats estimates and raises guidance on strong EUV demand",
            "summary": "Quarterly revenue and gross margin expansion exceeded expectations with record orders.",
            "source": "qsp-sim-wire",
            "tickers": [M10_POS_CATALYST_SYMBOL],
        },
        # Planted negative catalyst
        {
            "news_id": M10_NEG_CATALYST_ID,
            "event_time": M10_NEG_CATALYST_TIME - pd.Timedelta(minutes=2),
            "knowledge_time": M10_NEG_CATALYST_TIME,
            "headline": "Lufthansa cuts guidance and issues profit warning on strike disruption",
            "summary": "Management lowered full-year outlook citing sharp cost overrun and weak winter bookings.",
            "source": "qsp-sim-wire",
            "tickers": [M10_NEG_CATALYST_SYMBOL],
        },
        # Planted backdated news item (event_time hours before knowledge_time -> Gate G10 causality proof)
        {
            "news_id": M10_BACKDATED_ID,
            "event_time": M10_BACKDATED_EVENT_TIME,
            "knowledge_time": M10_BACKDATED_KNOWLEDGE_TIME,
            "headline": "Microsoft Cloud Enterprise Contract Amendment Filing Disclosed Late",
            "summary": (
                "Routine filing originally timestamped in the morning became visible to the platform late afternoon."
            ),
            "source": "qsp-sim-edgar",
            "tickers": [M10_BACKDATED_SYMBOL],
        },
        # Additional macro & crypto events
        {
            "news_id": "news-sim-macro-01",
            "event_time": pd.Timestamp("2026-11-30 12:30:00", tz="UTC"),
            "knowledge_time": pd.Timestamp("2026-11-30 12:31:00", tz="UTC"),
            "headline": "ECB minutes point to steady inflation trajectory ahead of December meeting",
            "summary": "Macro policy officials reaffirmed data-dependent interest rate decisions.",
            "source": "qsp-sim-macro",
            "tickers": ["VWCE.DE", "IWDA.AS", "XEON.DE", "EXV6.DE"],
        },
        {
            "news_id": "news-sim-crypto-01",
            "event_time": pd.Timestamp("2026-11-30 14:40:00", tz="UTC"),
            "knowledge_time": pd.Timestamp("2026-11-30 14:41:00", tz="UTC"),
            "headline": "Bitcoin spot liquidity thins ahead of quarterly derivatives expiry",
            "summary": "Crypto order-book depth cooled across major spot pairs while funding normalized.",
            "source": "qsp-sim-crypto",
            "tickers": ["SIMBTC", "SIMETH"],
        },
    ]
    # 12 zero-effect neutral noise news items (negative control for G10)
    noise_templates = [
        ("VWCE.DE", "Global ETF provider updates fund prospectus formatting"),
        ("IWDA.AS", "Developed world index committee publishes quarterly calendar"),
        ("AAPL", "Apple schedules investor conference call registration link"),
        ("MSFT", "Microsoft publishes annual sustainability governance appendix"),
        ("SAP.DE", "SAP names regional operations coordinator for Central Europe"),
        ("NESN.SW", "Nestle completes routine treasury bond maturity rollover"),
        ("AZN.L", "AstraZeneca submits supplemental administrative filing update"),
        ("7203.T", "Toyota opens logistics staging yard near Nagoya terminal"),
        ("NOVO-B.CO", "Novo Nordisk updates campus visitor parking timetable"),
        ("SIE.DE", "Siemens releases annual employee training summary document"),
        ("BKNG", "Booking Holdings publishes seasonal travel survey calendar"),
        ("ABNB", "Airbnb updates standard host documentation FAQ layout"),
    ]
    for i, (sym, headline) in enumerate(noise_templates, start=1):
        kt = pd.Timestamp("2026-11-30 09:00:00", tz="UTC") + pd.Timedelta(minutes=i * 35)
        specs.append(
            {
                "news_id": f"news-sim-noise-{i:02d}",
                "event_time": kt - pd.Timedelta(minutes=1),
                "knowledge_time": kt,
                "headline": headline,
                "summary": "Routine administrative notice with no earnings or guidance impact.",
                "source": "qsp-sim-noise",
                "tickers": [sym],
            }
        )

    rows: list[dict[str, Any]] = []
    for item in specs:
        sc = score_headline(item["headline"], item["summary"])
        topics = tag_topics(item["headline"], item["summary"], item["tickers"])
        rows.append(
            {
                "news_id": item["news_id"],
                "event_time": item["event_time"],
                "knowledge_time": item["knowledge_time"],
                "headline": item["headline"],
                "summary": item["summary"],
                "url": f"https://example.invalid/qsp-sim/{seed}/{item['news_id']}",
                "source": item["source"],
                "tickers": list(item["tickers"]),
                "topics": topics,
                "sentiment": float(sc["score"]),
                "scorer": str(sc["scorer"]),
                "scorer_version": str(sc["scorer_version"]),
            }
        )
    return pd.DataFrame(rows), specs


def generate_market_intelligence(
    seed: int,
    extra_symbols: list[tuple[str, str, str]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Generate M10 1-minute OHLCV, order-flow aggregates and causal news on an independent RNG stream.

    ``extra_symbols`` optionally accepts ``(symbol, asset_class, region)`` tuples for local-only
    symbol simulation (values/EUR are never passed or stored here).
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, MARKET_INTEL_STREAM]))
    days = [d.normalize() for d in pd.bdate_range("2026-11-26", "2026-11-30", tz="UTC")]

    universe: list[tuple[str, str, str, float, float]] = [
        (str(r[0]), str(r[3]), str(r[8]), float(r[10]) * 1.45, float(r[11]))
        for r in M8_INSTRUMENTS
        if not str(r[0]).startswith("LOCKED_")
    ]
    universe += [
        ("SIMBTC", "crypto", "Global", 68_500.0, 0.52),
        ("SIMETH", "crypto", "Global", 3_420.0, 0.64),
    ]
    seen = {u[0] for u in universe}
    for sym, ac, reg in extra_symbols or []:
        if sym and sym not in seen:
            universe.append((sym, ac if ac in ("equity", "etf", "crypto") else "equity", reg or "Europe", 100.0, 0.25))
            seen.add(sym)

    bars_parts: list[pd.DataFrame] = []
    flow_parts: list[pd.DataFrame] = []
    lag_1s = pd.Timedelta(seconds=1)

    for sym, ac, reg, price0, vol_ann in universe:
        ts = _session_timestamps_1m(reg, ac, days)
        n = len(ts)
        # Minute-level volatility calibrated from annual vol.
        bars_per_year = 365.0 * 1440.0 if ac == "crypto" else 252.0 * 450.0
        sig_base = vol_ann / math.sqrt(bars_per_year)
        # U-shaped intraday volume factor (higher at open & close).
        minute_of_day = ts.hour * 60 + ts.minute
        rel_pos = np.linspace(0.0, 1.0, n)
        u_shape = 1.0 + 1.4 * (2.0 * (rel_pos - 0.5)) ** 2
        if ac != "crypto":
            day_frac = (minute_of_day - minute_of_day.min()) / max(minute_of_day.max() - minute_of_day.min(), 1)
            u_shape = 1.0 + 1.5 * (2.0 * (day_frac - 0.5)) ** 2

        # Mild GARCH(1,1) volatility clustering.
        z = rng.standard_normal(n)
        sig = np.empty(n)
        var = sig_base**2
        omega = var * 0.08
        prev = 0.0
        for i in range(n):
            var = omega + 0.07 * prev * prev + 0.85 * var
            s = math.sqrt(var)
            sig[i] = s
            prev = s * z[i]
        rets = sig * z

        # Deterministic planted drift effects (zero noise contamination in the exact event windows).
        buy_bias = np.zeros(n)
        flow_mult = np.ones(n)
        if sym == M10_FLOW_SIGNAL_SYMBOL:
            hit = np.flatnonzero(ts == M10_FLOW_SIGNAL_TIME)
            if hit.size:
                k = int(hit[0])
                buy_bias[k] = 0.38  # flow_ratio ~ 0.88 bullish burst
                flow_mult[k] = 4.5
                rets[k + 1 : min(k + 16, n)] = (
                    M10_FLOW_SIGNAL_DRIFT / 15.0 + sig[k + 1 : min(k + 16, n)] * 0.15 * z[k + 1 : min(k + 16, n)]
                )
        elif sym == M10_FLOW_CRYPTO_SYMBOL:
            hit = np.flatnonzero(ts == M10_FLOW_CRYPTO_TIME)
            if hit.size:
                k = int(hit[0])
                buy_bias[k] = -0.38  # flow_ratio ~ 0.12 bearish burst
                flow_mult[k] = 4.5
                rets[k + 1 : min(k + 16, n)] = (
                    M10_FLOW_CRYPTO_DRIFT / 15.0 + sig[k + 1 : min(k + 16, n)] * 0.15 * z[k + 1 : min(k + 16, n)]
                )
        elif sym == M10_POS_CATALYST_SYMBOL:
            hit = np.flatnonzero(ts == M10_POS_CATALYST_TIME)
            if hit.size:
                k = int(hit[0])
                rets[k + 1 : min(k + 31, n)] = (
                    M10_POS_CATALYST_DRIFT / 30.0 + sig[k + 1 : min(k + 31, n)] * 0.15 * z[k + 1 : min(k + 31, n)]
                )
                buy_bias[k + 1 : min(k + 11, n)] = 0.25
                flow_mult[k + 1 : min(k + 11, n)] = 2.8
        elif sym == M10_NEG_CATALYST_SYMBOL:
            hit = np.flatnonzero(ts == M10_NEG_CATALYST_TIME)
            if hit.size:
                k = int(hit[0])
                rets[k + 1 : min(k + 31, n)] = (
                    M10_NEG_CATALYST_DRIFT / 30.0 + sig[k + 1 : min(k + 31, n)] * 0.15 * z[k + 1 : min(k + 31, n)]
                )
                buy_bias[k + 1 : min(k + 11, n)] = -0.25
                flow_mult[k + 1 : min(k + 11, n)] = 2.8

        close = price0 * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[price0], close[:-1]])
        wick = np.abs(rng.standard_normal((2, n))) * sig * 0.45
        high = np.maximum(open_, close) * np.exp(wick[0])
        low = np.minimum(open_, close) * np.exp(-wick[1])
        base_notional = 180_000.0 if ac == "crypto" else (120_000.0 if ac == "etf" else 220_000.0)
        total_notional = base_notional * u_shape * flow_mult * rng.lognormal(0.0, 0.28, n)
        volume = total_notional / np.maximum(close, 1e-6)

        # Flow ratio centered at 0.50 with mild contemporaneous correlation + planted burst bias.
        ratio_noise = rng.normal(0.0, 0.06, n)
        raw_ratio = 0.5 + 0.08 * np.tanh(rets / np.maximum(sig, 1e-9)) + ratio_noise + buy_bias
        flow_ratio = np.clip(raw_ratio, 0.05, 0.95)
        bullish = total_notional * flow_ratio
        bearish = total_notional - bullish
        trade_count = np.maximum(np.rint(flow_mult * u_shape * rng.uniform(18.0, 95.0, n)), 1).astype(np.int64)
        kt = ts + lag_1s

        bars_parts.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": kt,
                    "asset_class": ac,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": volume,
                    "trade_count": trade_count,
                    "taker_buy_notional": bullish,
                }
            )
        )
        flow_parts.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": ts,
                    "knowledge_time": kt,
                    "asset_class": ac,
                    "method": "simulated",
                    "bullish_notional": bullish,
                    "bearish_notional": bearish,
                    "total_notional": total_notional,
                    "volume": volume,
                    "trade_count": trade_count,
                }
            )
        )

    news_df, _ = _build_m10_news_events(seed)
    return {
        "market.intraday.ohlcv": pd.concat(bars_parts, ignore_index=True),
        "market.flow.aggregates": pd.concat(flow_parts, ignore_index=True),
        "market.news.events": news_df,
    }


# --------------------------------------------------------------------------------------------------
# Synthetic global portfolio & universe ground truth (M8: independent RNG stream)
# --------------------------------------------------------------------------------------------------

M8_PORTFOLIO_STREAM = 8080
M8_START = pd.Timestamp("2021-01-04", tz="UTC")
M8_END = pd.Timestamp("2026-11-30", tz="UTC")
M8_PLANTED_OVERLAP = 0.87

# (symbol, isin, name, asset_class, exchange, currency, sector, industry, region, ter, p0, vol_ann, beta, travel_load)
M8_INSTRUMENTS: tuple[tuple[Any, ...], ...] = (
    # Core & Candidate ETFs
    (
        "VWCE.DE",
        "IE00BK5BQT80",
        "All-World Equity IMI ETF",
        "etf",
        "XETRA",
        "EUR",
        "Multi-Sector",
        "Broad Index",
        "Global",
        0.0022,
        95.0,
        0.145,
        0.96,
        0.0,
    ),
    (
        "IWDA.AS",
        "IE00B4L5Y983",
        "Developed World Equity ETF",
        "etf",
        "AMS",
        "EUR",
        "Multi-Sector",
        "Broad Index",
        "Developed",
        0.0020,
        72.0,
        0.148,
        0.98,
        0.0,
    ),
    (
        "XEON.DE",
        "LU0290358497",
        "EUR Overnight Rate Swap ETF",
        "etf",
        "XETRA",
        "EUR",
        "Cash & Rates",
        "Money Market",
        "Europe",
        0.0010,
        134.0,
        0.005,
        0.01,
        0.0,
    ),
    (
        "EWG2.DE",
        "DE000A2T0VU5",
        "Physical Gold ETC",
        "etf",
        "XETRA",
        "EUR",
        "Commodities",
        "Precious Metals",
        "Global",
        0.0015,
        58.0,
        0.135,
        0.05,
        0.0,
    ),
    (
        "ZPRV.DE",
        "IE00BSPLC413",
        "US Small Cap Value ETF",
        "etf",
        "XETRA",
        "USD",
        "Multi-Sector",
        "Factor Index",
        "North America",
        0.0030,
        44.0,
        0.195,
        1.05,
        0.0,
    ),
    (
        "IS3N.DE",
        "IE00BKM4GZ66",
        "Emerging Markets IMI ETF",
        "etf",
        "XETRA",
        "USD",
        "Multi-Sector",
        "Broad Index",
        "Emerging Markets",
        0.0018,
        30.0,
        0.175,
        0.72,
        0.0,
    ),
    (
        "EXV6.DE",
        "DE000A0F5UJ7",
        "Europe Banks Sector ETF",
        "etf",
        "XETRA",
        "EUR",
        "Financials",
        "Banks",
        "Europe",
        0.0046,
        16.0,
        0.240,
        1.15,
        0.0,
    ),
    # Global equities (diversified)
    (
        "AAPL",
        "US0378331005",
        "Apple Inc.",
        "equity",
        "NASDAQ",
        "USD",
        "Information Technology",
        "Consumer Hardware",
        "North America",
        0.0,
        130.0,
        0.25,
        1.12,
        0.0,
    ),
    (
        "MSFT",
        "US5949181045",
        "Microsoft Corp.",
        "equity",
        "NASDAQ",
        "USD",
        "Information Technology",
        "Software",
        "North America",
        0.0,
        220.0,
        0.24,
        1.08,
        0.0,
    ),
    (
        "ASML.AS",
        "NL0010273215",
        "ASML Holding NV",
        "equity",
        "AMS",
        "EUR",
        "Information Technology",
        "Semiconductors",
        "Europe",
        0.0,
        410.0,
        0.30,
        1.18,
        0.0,
    ),
    (
        "SAP.DE",
        "DE0007164600",
        "SAP SE",
        "equity",
        "XETRA",
        "EUR",
        "Information Technology",
        "Enterprise Software",
        "Europe",
        0.0,
        105.0,
        0.24,
        0.90,
        0.0,
    ),
    (
        "NESN.SW",
        "CH0038863350",
        "Nestle SA",
        "equity",
        "SIX",
        "CHF",
        "Consumer Staples",
        "Food Products",
        "Europe",
        0.0,
        104.0,
        0.15,
        0.45,
        0.0,
    ),
    (
        "AZN.L",
        "GB0009895292",
        "AstraZeneca PLC",
        "equity",
        "LSE",
        "GBP",
        "Health Care",
        "Pharmaceuticals",
        "Europe",
        0.0,
        75.0,
        0.20,
        0.50,
        0.0,
    ),
    (
        "7203.T",
        "JP3633400001",
        "Toyota Motor Corp.",
        "equity",
        "TSE",
        "JPY",
        "Consumer Discretionary",
        "Automobiles",
        "Asia-Pacific",
        0.0,
        1600.0,
        0.23,
        0.68,
        0.0,
    ),
    (
        "NOVO-B.CO",
        "DK0062498333",
        "Novo Nordisk A/S",
        "equity",
        "CPH",
        "DKK",
        "Health Care",
        "Biotechnology",
        "Europe",
        0.0,
        240.0,
        0.26,
        0.55,
        0.0,
    ),
    (
        "MC.PA",
        "FR0000121014",
        "LVMH Moet Hennessy",
        "equity",
        "EPA",
        "EUR",
        "Consumer Discretionary",
        "Luxury Goods",
        "Europe",
        0.0,
        510.0,
        0.27,
        0.95,
        0.0,
    ),
    (
        "SIE.DE",
        "DE0007236101",
        "Siemens AG",
        "equity",
        "XETRA",
        "EUR",
        "Industrials",
        "Industrial Conglomerates",
        "Europe",
        0.0,
        118.0,
        0.25,
        1.02,
        0.0,
    ),
    # Planted Aviation & Travel cluster across Industrials + Consumer Discretionary (pair corr > 0.78)
    (
        "LHA.DE",
        "DE0008232125",
        "Deutsche Lufthansa AG",
        "equity",
        "XETRA",
        "EUR",
        "Industrials",
        "Airlines",
        "Europe",
        0.0,
        7.5,
        0.34,
        0.85,
        2.2,
    ),
    (
        "AF.PA",
        "FR001400J770",
        "Air France-KLM",
        "equity",
        "EPA",
        "EUR",
        "Industrials",
        "Airlines",
        "Europe",
        0.0,
        12.0,
        0.36,
        0.88,
        2.25,
    ),
    (
        "BKNG",
        "US09857L1089",
        "Booking Holdings Inc.",
        "equity",
        "NASDAQ",
        "USD",
        "Consumer Discretionary",
        "Online Travel",
        "North America",
        0.0,
        2200.0,
        0.30,
        0.92,
        2.1,
    ),
    (
        "ABNB",
        "US0090661010",
        "Airbnb Inc.",
        "equity",
        "NASDAQ",
        "USD",
        "Consumer Discretionary",
        "Online Travel",
        "North America",
        0.0,
        145.0,
        0.33,
        0.94,
        2.15,
    ),
    # Non-tradable quarantined placeholder entries in demo reference catalog
    (
        "LOCKED_ALPHA",
        "XX0000000101",
        "Suspended Equity Alpha",
        "equity",
        "OTC",
        "EUR",
        "Other",
        "Suspended",
        "Europe",
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        "LOCKED_BETA",
        "XX0000000102",
        "Suspended Equity Beta",
        "equity",
        "OTC",
        "EUR",
        "Other",
        "Suspended",
        "North America",
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        "LOCKED_GAMMA",
        "XX0000000103",
        "Suspended Equity Gamma",
        "equity",
        "OTC",
        "EUR",
        "Other",
        "Suspended",
        "Europe",
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
    ),
)

M8_FX_SPECS: tuple[tuple[str, float, float], ...] = (
    ("USD", 1.12, 0.075),
    ("GBP", 0.86, 0.055),
    ("CHF", 0.99, 0.050),
    ("JPY", 145.0, 0.090),
    ("DKK", 7.45, 0.005),
)


def _m8_etf_holdings(as_of: pd.Timestamp) -> pd.DataFrame:
    """Build deterministic ETF holdings with exact planted 87.0% weight overlap between VWCE.DE and IWDA.AS."""
    rows: list[dict[str, Any]] = []
    sectors = [
        "Information Technology",
        "Financials",
        "Health Care",
        "Consumer Discretionary",
        "Industrials",
        "Communication Services",
        "Consumer Staples",
        "Energy",
        "Materials",
        "Utilities",
    ]
    ccys = ["USD", "USD", "USD", "EUR", "USD", "JPY", "GBP", "CHF", "USD", "EUR"]
    # 20 shared constituents summing to exactly M8_PLANTED_OVERLAP (0.8700) in both VWCE.DE and IWDA.AS.
    shared_raw = np.array([12, 10, 9, 8, 7, 6, 5, 5, 4, 4, 3, 3, 2.5, 2.5, 2, 2, 1.5, 1.5, 1, 1], dtype=float)
    shared_w = (shared_raw / shared_raw.sum()) * M8_PLANTED_OVERLAP
    for etf in ("VWCE.DE", "IWDA.AS"):
        for k, w in enumerate(shared_w, start=1):
            rows.append(
                {
                    "symbol": etf,
                    "event_time": as_of,
                    "knowledge_time": as_of,
                    "holding_symbol": f"DM{k:02d}",
                    "holding_isin": f"US000DM{k:05d}",
                    "holding_name": f"Global Developed Leader {k:02d}",
                    "weight": float(w),
                    "sector": sectors[(k - 1) % len(sectors)],
                    "currency": ccys[(k - 1) % len(ccys)],
                }
            )
    # 10 EM/small-cap constituents exclusive to VWCE.DE summing to 0.1300.
    rem = 1.0 - M8_PLANTED_OVERLAP
    excl_raw = np.linspace(2.0, 1.0, 10)
    excl_w = (excl_raw / excl_raw.sum()) * rem
    for k, w in enumerate(excl_w, start=1):
        rows.append(
            {
                "symbol": "VWCE.DE",
                "event_time": as_of,
                "knowledge_time": as_of,
                "holding_symbol": f"EM{k:02d}",
                "holding_isin": f"XX000EM{k:05d}",
                "holding_name": f"Emerging Markets Holding {k:02d}",
                "weight": float(w),
                "sector": sectors[k % len(sectors)],
                "currency": "USD" if k % 2 else "JPY",
            }
        )
        rows.append(
            {
                "symbol": "IWDA.AS",
                "event_time": as_of,
                "knowledge_time": as_of,
                "holding_symbol": f"DX{k:02d}",
                "holding_isin": f"XX000DX{k:05d}",
                "holding_name": f"Developed Mid-Cap Holding {k:02d}",
                "weight": float(w),
                "sector": sectors[(k + 2) % len(sectors)],
                "currency": "EUR" if k % 2 else "GBP",
            }
        )
    # Add holdings for candidate ETFs so look-through & overlap comparisons work across all ETFs.
    cand_defs = [
        ("XEON.DE", [("ESTR_SWAP", "LU000ESTR001", "EUR Overnight Rate Swap", 1.0, "Cash & Rates", "EUR")]),
        ("EWG2.DE", [("XAU_BAR", "DE000GOLD001", "Allocated Gold Bullion", 1.0, "Commodities", "USD")]),
        (
            "ZPRV.DE",
            [
                (f"USV{k:02d}", f"US00USV{k:05d}", f"US Small Value {k:02d}", 0.2, sectors[k % len(sectors)], "USD")
                for k in range(5)
            ],
        ),
        (
            "IS3N.DE",
            [
                (
                    f"EM{k:02d}",
                    f"XX000EM{k:05d}",
                    f"Emerging Markets Holding {k:02d}",
                    float(excl_w[k - 1] / rem),
                    sectors[k % len(sectors)],
                    "USD" if k % 2 else "JPY",
                )
                for k in range(1, 11)
            ],
        ),
        (
            "EXV6.DE",
            [(f"EUB{k:02d}", f"EU00EUB{k:05d}", f"European Bank {k:02d}", 0.2, "Financials", "EUR") for k in range(5)],
        ),
    ]
    for etf, items in cand_defs:
        for hs, hisin, hname, hw, hsec, hccy in items:
            rows.append(
                {
                    "symbol": etf,
                    "event_time": as_of,
                    "knowledge_time": as_of,
                    "holding_symbol": hs,
                    "holding_isin": hisin,
                    "holding_name": hname,
                    "weight": hw,
                    "sector": hsec,
                    "currency": hccy,
                }
            )
    return pd.DataFrame(rows)


def generate_global_portfolio(
    seed: int,
    start: pd.Timestamp = M8_START,
    end: pd.Timestamp = M8_END,
) -> dict[str, pd.DataFrame]:
    """Generate M8 global equities/ETFs, ECB FX, €STR, ETF holdings (87% overlap) and instrument metadata."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, M8_PORTFOLIO_STREAM]))
    sessions = pd.bdate_range(start, end, tz="UTC")
    t = len(sessions)
    bar_ts = sessions + pd.Timedelta(hours=21)
    fx_ts = sessions + pd.Timedelta(hours=15)

    # FX rates (units per 1 EUR, ECB eurofxref convention)
    fx_parts: list[pd.DataFrame] = []
    fx_ret_by_ccy: dict[str, np.ndarray] = {"EUR": np.zeros(t)}
    for ccy, level0, vol_ann in M8_FX_SPECS:
        sig_d = vol_ann / math.sqrt(252.0)
        rets = rng.normal(0.0, sig_d, t)
        level = level0 * np.exp(np.cumsum(rets))
        fx_ret_by_ccy[ccy] = rets
        fx_parts.append(
            pd.DataFrame(
                {
                    "symbol": ccy,
                    "event_time": fx_ts,
                    "knowledge_time": fx_ts,
                    "rate": level,
                }
            )
        )
    fx_df = pd.concat(fx_parts, ignore_index=True)

    # €STR risk-free rate (knowledge_time = event_time + 1 day)
    estr_days = pd.date_range(start, end, freq="1D")
    estr_anchors = [
        ("2021-01-01", -0.0055),
        ("2022-07-01", -0.0050),
        ("2023-09-01", 0.0390),
        ("2024-06-01", 0.0365),
        ("2025-06-01", 0.0215),
        ("2026-11-30", 0.0240),
    ]
    xs = pd.DatetimeIndex([pd.Timestamp(d, tz="UTC") for d, _ in estr_anchors])
    estr_base = np.interp(estr_days.asi8, xs.asi8, [v for _, v in estr_anchors])
    estr_noise = rng.normal(0.0, 0.0002, len(estr_days))
    estr_vals = np.clip(estr_base + estr_noise, -0.01, 0.15)
    estr_df = pd.DataFrame(
        {
            "symbol": "ESTR",
            "event_time": estr_days,
            "knowledge_time": estr_days + pd.Timedelta(days=1),
            "value": estr_vals,
        }
    )

    # Common market factor + planted Aviation & Travel thematic factor
    f_mkt = rng.normal(0.00032, 0.0095, t)
    f_travel = rng.normal(0.0, 0.0115, t)
    f_gold = rng.normal(0.00018, 0.0085, t)

    ohlcv_parts: list[pd.DataFrame] = []
    inst_rows: list[dict[str, Any]] = []
    ref_ts = start
    estr_s = pd.Series(estr_vals, index=estr_days).reindex(sessions.normalize()).ffill().bfill().to_numpy()

    for row in M8_INSTRUMENTS:
        sym, isin, name, ac, exch, ccy, sec, ind, reg, ter, p0, vol_ann, beta, t_load = row
        inst_rows.append(
            {
                "symbol": sym,
                "event_time": ref_ts,
                "knowledge_time": ref_ts,
                "isin": isin,
                "name": name,
                "asset_class": ac,
                "exchange": exch,
                "currency": ccy,
                "sector": sec,
                "industry": ind,
                "region": reg,
                "ter": float(ter),
            }
        )
        if sym.startswith("LOCKED_"):
            continue
        sig_d = vol_ann / math.sqrt(252.0)
        if sym == "XEON.DE":
            r_eur = estr_s / 252.0 + rng.normal(0.0, 0.00015, t)
        elif sym == "EWG2.DE":
            r_eur = 0.05 * f_mkt + f_gold + rng.normal(0.0, 0.0025, t)
        elif t_load > 0.0:
            # Strong shared travel factor gives ~0.82 pairwise corr across Airlines + Online Travel.
            idio = rng.normal(0.0, sig_d * 0.35, t)
            r_eur = 0.0001 + beta * 0.55 * f_mkt + t_load * f_travel + idio
        else:
            idio_sd = math.sqrt(max(sig_d**2 - (beta * 0.0095) ** 2, (0.3 * sig_d) ** 2))
            r_eur = 0.00015 + beta * f_mkt + rng.normal(0.0, idio_sd, t)

        # Convert EUR return to native listing currency return: P_fx = P_eur * FX(ccy/EUR).
        r_native = r_eur + fx_ret_by_ccy.get(ccy, np.zeros(t))
        close = p0 * np.exp(np.cumsum(r_native))
        open_ = np.concatenate([[p0], close[:-1]])
        wick = np.abs(rng.normal(0.0, max(sig_d * 0.35, 0.0005), (2, t)))
        high = np.maximum(open_, close) * np.exp(wick[0])
        low = np.minimum(open_, close) * np.exp(-wick[1])
        base_vol = 2_000_000.0 if ac == "etf" else 650_000.0
        volume = rng.lognormal(mean=math.log(base_vol), sigma=0.35, size=t)
        ohlcv_parts.append(
            pd.DataFrame(
                {
                    "symbol": sym,
                    "event_time": bar_ts,
                    "knowledge_time": bar_ts,
                    "open": open_,
                    "high": high,
                    "low": low,
                    "close": close,
                    "adj_close": close,
                    "volume": volume,
                    "currency": ccy,
                }
            )
        )

    return {
        "equities.global.ohlcv": pd.concat(ohlcv_parts, ignore_index=True),
        "fx.eur.reference": fx_df,
        "macro.eu.rates": estr_df,
        "etf.holdings": _m8_etf_holdings(start),
        "instruments.reference": pd.DataFrame(inst_rows),
    }


# --------------------------------------------------------------------------------------------------
# Standalone GARCH(1,1) regime validation dataset (M6: S3 estimator recovery)
# --------------------------------------------------------------------------------------------------

GARCH_REGIME_STREAM = 6060


@dataclass(frozen=True)
class GarchRegimeTruth:
    """Exact ground-truth parameters for ``generate_garch_regimes``."""

    symbol: str
    alpha: float
    beta: float
    nu: float
    omega_calm: float
    omega_stress: float | None = None
    p_stay: tuple[float, float] | None = None


def generate_garch_regimes(
    seed: int = 2026,
    n_days: int = 1200,
    start: pd.Timestamp = pd.Timestamp("2023-01-01", tz="UTC"),
) -> dict[str, Any]:
    """Synthetic 5-minute OHLCV dataset with known daily GARCH(1,1) & Markov-switching parameters.

    Uses its own independent random stream (``SeedSequence([seed, GARCH_REGIME_STREAM])``) so
    :func:`generate_market`, :func:`generate_equities`, and :func:`generate_attention` stay
    100% bit-identical.

    Assets:
    * ``REGIME_STAT``   Stationary zero-mean Student-t GARCH(1,1): daily vol 0.025,
      ``alpha=0.10, beta=0.85, nu=6.0``. Each UTC day is subdivided into 288 close-labelled
      5-minute bars whose log returns sum to the daily GARCH return and whose intraday
      realized variance tracks ``h_d`` in expectation.
    * ``REGIME_MARKOV`` Two-state Markov-switching GARCH(1,1): calm vol 0.018, stress vol
      0.045, ``p_stay=(0.985, 0.960), alpha=0.08, beta=0.88, nu=5.0`` with planted
      intraday mean-reversion shocks conditional on the active regime.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, GARCH_REGIME_STREAM]))
    m = BARS_PER_DAY
    n_bars = n_days * m
    # Close-labelled 5-minute timestamps: (start 00:05, ..., start + n_days 00:00]
    event_time = pd.date_range(start + BAR, periods=n_bars, freq=BAR, tz="UTC")
    day_index = pd.date_range(start, periods=n_days, freq="1D", tz="UTC")

    def _build_asset(
        symbol: str,
        price0: float,
        daily_r: np.ndarray,
        daily_h: np.ndarray,
        mean_rev_strength: float = 0.0,
        vol_base: float = 1_500.0,
    ) -> pd.DataFrame:
        # Subdivide each day into 288 5-min bars matching daily return exactly and E[RV_d] ~ h_d.
        # Use unit-variance intraday shocks centered per day (Brownian bridge), then scale residual
        # variance to match h_d - (daily_r^2)/m when positive.
        z_raw = rng.standard_normal((n_days, m))
        z_centered = z_raw - z_raw.mean(axis=1, keepdims=True)
        # Optional planted intraday mean-reversion pattern (still sums to zero per day)
        if mean_rev_strength > 0.0:
            mr = np.zeros_like(z_centered)
            prev_z = np.zeros(n_days)
            for k in range(m):
                mr[:, k] = -mean_rev_strength * prev_z
                prev_z = z_centered[:, k]
            z_centered = z_centered + mr
            z_centered -= z_centered.mean(axis=1, keepdims=True)
        row_ss = np.sum(z_centered * z_centered, axis=1)
        row_ss = np.maximum(row_ss, 1e-12)
        target_ss = np.maximum(daily_h * 0.96, 1e-10)
        # Bridge: r_{d,k} = daily_r_d / m + sqrt(target_ss_d / row_ss_d) * z_centered_{d,k}
        scale = np.sqrt(target_ss / row_ss)[:, None]
        r_5m = (daily_r / m)[:, None] + scale * z_centered
        log_c = np.log(price0) + np.cumsum(r_5m.ravel())
        close = np.exp(log_c)
        open_ = np.empty_like(close)
        open_[0] = price0
        open_[1:] = close[:-1]
        sigma_5m = np.repeat(np.sqrt(daily_h / m), m)
        wick_hi = np.abs(rng.standard_normal(n_bars)) * 0.45 * sigma_5m
        wick_lo = np.abs(rng.standard_normal(n_bars)) * 0.45 * sigma_5m
        high = np.maximum(open_, close) * np.exp(wick_hi)
        low = np.minimum(open_, close) * np.exp(-wick_lo)
        # Higher volume during stress volatility
        vol_rel = np.repeat(np.sqrt(daily_h) / np.median(np.sqrt(daily_h)), m)
        volume = vol_base * vol_rel * rng.lognormal(0.0, 0.35, size=n_bars)
        return pd.DataFrame(
            {
                "symbol": symbol,
                "event_time": event_time,
                "knowledge_time": event_time,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        )

    # Asset 1: Stationary Student-t GARCH(1,1)
    a1, b1, nu1, s1 = 0.10, 0.85, 6.0, 0.025
    w1 = (s1**2) * (1.0 - a1 - b1)
    z1 = _student_t(rng, nu1, n_days)
    h1 = np.empty(n_days)
    r1 = np.empty(n_days)
    var = s1**2
    prev = 0.0
    for d in range(n_days):
        var = w1 + a1 * prev * prev + b1 * var
        h1[d] = var
        prev = math.sqrt(var) * z1[d]
        r1[d] = prev

    # Asset 2: Two-state Markov-switching Student-t GARCH(1,1)
    a2, b2, nu2 = 0.08, 0.88, 5.0
    s2_calm, s2_stress = 0.018, 0.045
    w2_calm = (s2_calm**2) * (1.0 - a2 - b2)
    w2_stress = (s2_stress**2) * (1.0 - a2 - b2)
    p_stay = np.array([0.985, 0.960])
    states = _markov(rng, n_days, p_stay)
    z2 = _student_t(rng, nu2, n_days)
    h2 = np.empty(n_days)
    r2 = np.empty(n_days)
    var = s2_calm**2
    prev = 0.0
    for d in range(n_days):
        w_d = w2_stress if states[d] == 1 else w2_calm
        var = w_d + a2 * prev * prev + b2 * var
        h2[d] = var
        prev = math.sqrt(var) * z2[d]
        r2[d] = prev

    df_stat = _build_asset("REGIME_STAT", 50_000.0, r1, h1, mean_rev_strength=0.0, vol_base=1_200.0)
    df_markov = _build_asset("REGIME_MARKOV", 2_500.0, r2, h2, mean_rev_strength=0.14, vol_base=8_000.0)
    ohlcv = pd.concat([df_stat, df_markov], ignore_index=True)

    # Risk-free rate history (DTB3, knowledge_time = event_time + 1D)
    rf_level = np.full(n_days, 0.045)
    rates = pd.DataFrame(
        {
            "symbol": "DTB3",
            "event_time": day_index,
            "knowledge_time": day_index + pd.Timedelta(days=1),
            "value": rf_level,
        }
    )

    truth = {
        "REGIME_STAT": GarchRegimeTruth(
            symbol="REGIME_STAT", alpha=a1, beta=b1, nu=nu1, omega_calm=w1, omega_stress=None, p_stay=None
        ),
        "REGIME_MARKOV": GarchRegimeTruth(
            symbol="REGIME_MARKOV",
            alpha=a2,
            beta=b2,
            nu=nu2,
            omega_calm=w2_calm,
            omega_stress=w2_stress,
            p_stay=(float(p_stay[0]), float(p_stay[1])),
        ),
        "daily_index": day_index,
        "daily_h": {"REGIME_STAT": pd.Series(h1, index=day_index), "REGIME_MARKOV": pd.Series(h2, index=day_index)},
        "daily_r": {"REGIME_STAT": pd.Series(r1, index=day_index), "REGIME_MARKOV": pd.Series(r2, index=day_index)},
        "markov_states": pd.Series(states, index=day_index),
    }
    return {"crypto.spot.ohlcv": ohlcv, "macro.us.rates": rates, "_truth": truth}


# --------------------------------------------------------------------------------------------------
# Calibration of the statistics layer on null models
# --------------------------------------------------------------------------------------------------


def _vec_psr(r: np.ndarray, sr_bench: np.ndarray | float = 0.0) -> np.ndarray:
    """Row-wise PSR for a (paths x T) matrix."""
    t = r.shape[1]
    sd = r.std(axis=1, ddof=1)
    sr = r.mean(axis=1) / sd
    skew = sps.skew(r, axis=1, bias=False)
    kurt = sps.kurtosis(r, axis=1, fisher=False, bias=False)
    denom = np.maximum(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2, 1e-12)
    return sps.norm.cdf((sr - sr_bench) * math.sqrt(t - 1) / np.sqrt(denom))


def _null_strategy(rng: np.random.Generator, n_paths: int, t: int, nu: float = 5.0, garch: bool = False):
    """Returns of a momentum rule applied to a driftless asset: true Sharpe is exactly zero."""
    z = rng.standard_t(nu, (n_paths, t + 20)) / math.sqrt(nu / (nu - 2.0))
    if garch:
        a, b = 0.08, 0.90
        var = np.full(n_paths, 1.0)
        x = np.empty_like(z)
        prev = np.zeros(n_paths)
        for i in range(z.shape[1]):
            var = (1 - a - b) + a * prev**2 + b * var
            x[:, i] = np.sqrt(var) * z[:, i]
            prev = x[:, i]
    else:
        x = z
    x *= 0.01
    lookback = rng.integers(2, 20, n_paths)[:, None]
    csum = np.cumsum(x, axis=1)
    cols = np.arange(x.shape[1])[None, :]
    past = csum - np.take_along_axis(csum, np.maximum(cols - lookback, 0), axis=1)
    signal = np.sign(past[:, :-1])
    return (signal * x[:, 1:])[:, -t:]


def calibrate(seed: int, n: int = 400, t: int = 730, best_of: int = 20, strong_sr: float = 3.0) -> dict:
    """False-positive rate, selection-bias showcase and power of the PSR/DSR verdicts."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    alpha = 0.05
    half_band = 2.0 * math.sqrt(alpha * (1 - alpha) / n)

    single = _null_strategy(rng, n, t)
    green_single = float((_vec_psr(single) >= 0.95).mean())

    garch_null = _null_strategy(rng, n, t, garch=True)
    green_garch = float((_vec_psr(garch_null) >= 0.95).mean())

    uncorrected = corrected = 0
    for _ in range(n):
        trials = _null_strategy(rng, best_of, t)
        srs = trials.mean(axis=1) / trials.std(axis=1, ddof=1)
        best = trials[int(np.argmax(srs))][None, :]
        uncorrected += int(_vec_psr(best)[0] >= 0.95)
        sr_star = qstats.expected_max_sharpe(best_of, float(np.var(srs, ddof=1)))
        corrected += int(_vec_psr(best, sr_star)[0] >= 0.95)

    mu = strong_sr / math.sqrt(365.0) * 0.01
    strong = _null_strategy(rng, n, t) + mu
    power = float((_vec_psr(strong) >= 0.95).mean())

    return {
        "seed": seed,
        "n": n,
        "t": t,
        "alpha": alpha,
        "band": [alpha - half_band, alpha + half_band],
        "null_green_rate": green_single,
        "null_green_rate_garch": green_garch,
        "best_of": best_of,
        "best_of_green_uncorrected": uncorrected / n,
        "best_of_green_dsr": corrected / n,
        "best_of_expected_uncorrected": 1.0 - (1.0 - alpha) ** best_of,
        "strong_signal_sr": strong_sr,
        "power": power,
        "passed": bool(abs(green_single - alpha) <= half_band and power >= 0.95 and corrected / n <= alpha),
    }
