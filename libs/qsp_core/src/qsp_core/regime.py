"""Pure, causal market & macro regime pulse for the Overview cockpit (M8.5).

Labels volatility explicitly as a realized ``sigma_20d / sigma_252d`` regime (not GARCH).
All inputs are defensively filtered to ``event_time <= as_of`` and ``knowledge_time <= as_of``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import dsp

CALENDAR_DAYS = 365.0
FUNDING_INTERVALS_PER_DAY = 3.0  # 8-hour perpetual funding settlements
FUNDING_WINDOW_DAYS = 21
VOL_MIN_RETURNS = 60
VOL_SHORT_DAYS = 20
VOL_LONG_DAYS = 252


def _to_utc(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    return ts


def _causal(df: pd.DataFrame | None, as_of: pd.Timestamp) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cutoff = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    out = df.copy()
    if "event_time" in out.columns:
        ev = _to_utc(out["event_time"])
        out["_ev"] = ev
        out = out[ev <= cutoff]
    if "knowledge_time" in out.columns:
        kt = _to_utc(out["knowledge_time"])
        out = out[kt <= cutoff]
    return out


def _pick_rate(df: pd.DataFrame | None, as_of: pd.Timestamp, preferred: tuple[str, ...]) -> dict[str, Any] | None:
    sub = _causal(df, as_of)
    if sub.empty or "value" not in sub.columns:
        return None
    sub = sub[pd.to_numeric(sub["value"], errors="coerce").notna()].copy()
    if sub.empty:
        return None
    chosen = pd.DataFrame()
    if "symbol" in sub.columns:
        for sym in preferred:
            cand = sub[sub["symbol"].astype(str) == sym]
            if not cand.empty:
                chosen = cand
                break
    if chosen.empty:
        if preferred == ("ESTR",):
            return None
        chosen = sub
    sort_cols = ["_ev"] if "_ev" in chosen.columns else []
    if "knowledge_time" in chosen.columns:
        chosen["_kt"] = _to_utc(chosen["knowledge_time"])
        sort_cols.append("_kt")
    if sort_cols:
        chosen = chosen.sort_values(sort_cols)
    row = chosen.iloc[-1]
    val = float(row["value"])
    if not math.isfinite(val):
        return None
    ev_str = pd.Timestamp(row["_ev"]).isoformat() if "_ev" in chosen.columns else None
    series = str(row["symbol"]) if "symbol" in chosen.columns else preferred[0]
    return {"series": series, "value": val, "event_time": ev_str}


def _funding_pulse(df: pd.DataFrame | None, as_of: pd.Timestamp) -> dict[str, Any] | None:
    sub = _causal(df, as_of)
    if sub.empty or "funding_rate" not in sub.columns:
        return None
    cutoff = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
    if "_ev" in sub.columns:
        sub = sub[sub["_ev"] >= cutoff - pd.Timedelta(days=FUNDING_WINDOW_DAYS)]
    rates = pd.to_numeric(sub["funding_rate"], errors="coerce").dropna()
    if rates.empty:
        return None
    mean_rate = float(rates.mean())
    annualized = float(mean_rate * FUNDING_INTERVALS_PER_DAY * CALENDAR_DAYS)
    if not math.isfinite(annualized):
        return None
    if annualized > 0.10:
        crowding = "crowded_long"
    elif annualized < -0.10:
        crowding = "crowded_short"
    else:
        crowding = "neutral"
    return {
        "window_days": FUNDING_WINDOW_DAYS,
        "mean_rate": mean_rate,
        "annualized": annualized,
        "crowding": crowding,
        "n": len(rates),
    }


def _vol_pulse(df: pd.DataFrame | None, as_of: pd.Timestamp) -> dict[str, Any] | None:
    sub = _causal(df, as_of)
    if sub.empty or "close" not in sub.columns or "_ev" not in sub.columns:
        return None
    sub = sub[pd.to_numeric(sub["close"], errors="coerce").gt(0)].copy()
    if sub.empty:
        return None
    if "symbol" in sub.columns:
        counts = sub["symbol"].astype(str).value_counts()
        symbol = "BTCUSDT" if "BTCUSDT" in counts.index else str(counts.index[0])
        sub = sub[sub["symbol"].astype(str) == symbol]
    else:
        symbol = "BTCUSDT"
    sub["_day"] = sub["_ev"].dt.floor("D")
    daily_close = sub.sort_values("_ev").groupby("_day")["close"].last().astype(float)
    if len(daily_close) < VOL_MIN_RETURNS + 1:
        return None
    log_ret = np.log(daily_close / daily_close.shift(1)).dropna().to_numpy(dtype=float)
    if log_ret.size < VOL_MIN_RETURNS:
        return None
    scale = math.sqrt(CALENDAR_DAYS)
    vol_20d = float(np.std(log_ret[-VOL_SHORT_DAYS:], ddof=1) * scale)
    long_win = min(VOL_LONG_DAYS, int(log_ret.size))
    vol_252d = float(np.std(log_ret[-long_win:], ddof=1) * scale)
    if not (math.isfinite(vol_20d) and math.isfinite(vol_252d) and vol_252d > 1e-12):
        return None
    ratio = float(vol_20d / vol_252d)
    if ratio < 0.8:
        label = "calm"
    elif ratio <= 1.25:
        label = "normal"
    else:
        label = "stressed"
    return {
        "symbol": symbol,
        "vol_20d_ann": vol_20d,
        "vol_252d_ann": vol_252d,
        "ratio": ratio,
        "regime": label,
        "calendar": 365,
    }


def _dsp_pulse(df: pd.DataFrame | None, as_of: pd.Timestamp) -> dict[str, Any] | None:
    """Strictly causal DSP regime indicators (Welch spectral entropy, SNR, CUSUM, Kalman velocity z)."""
    sub = _causal(df, as_of)
    if sub.empty or "close" not in sub.columns or "_ev" not in sub.columns:
        return None
    sub = sub[pd.to_numeric(sub["close"], errors="coerce").gt(0)].copy()
    if sub.empty:
        return None
    if "symbol" in sub.columns:
        counts = sub["symbol"].astype(str).value_counts()
        symbol = "BTCUSDT" if "BTCUSDT" in counts.index else str(counts.index[0])
        sub = sub[sub["symbol"].astype(str) == symbol]
    else:
        symbol = "BTCUSDT"
    sub["_day"] = sub["_ev"].dt.floor("D")
    daily_close = sub.sort_values("_ev").groupby("_day")["close"].last().astype(float)
    if len(daily_close) < 66:
        return None
    log_px = np.log(daily_close.to_numpy(dtype=float))
    log_ret = np.diff(log_px)
    if log_ret.size < 64:
        return None
    ent = dsp.rolling_welch_entropy(log_ret, window=64, nperseg=32)
    h_val = float(ent["spectral_entropy"][-1])
    snap = dsp.welch_psd_snapshot(log_ret[-64:], nperseg=32)
    snr_db = float(snap["snr_db"])
    cus = dsp.causal_cusum(log_ret, window=60, k=0.5, h=4.0, reset_on_alarm=True)
    kal = dsp.kalman_trend_1d(log_px, q=1e-3, r_obs=1e-2)
    vel_z = float(kal["velocity_z"][-1])
    if not (math.isfinite(h_val) and math.isfinite(snr_db) and math.isfinite(vel_z)):
        return None
    if h_val < 0.72:
        spec_regime = "structured"
    elif h_val <= 0.88:
        spec_regime = "mixed"
    else:
        spec_regime = "noisy"
    recent_alarms = int(np.sum(np.abs(cus["alarms"][-20:])))
    return {
        "symbol": symbol,
        "spectral_entropy": h_val,
        "spectral_snr_db": snr_db,
        "spectrum_regime": spec_regime,
        "cusum_pos": float(cus["s_pos"][-1]),
        "cusum_neg": float(cus["s_neg"][-1]),
        "cusum_recent_alarms_20d": recent_alarms,
        "kalman_velocity_z": vel_z,
    }


def regime_pulse(
    us_rates: pd.DataFrame | None,
    eu_rates: pd.DataFrame | None,
    funding: pd.DataFrame | None,
    crypto: pd.DataFrame | None,
    as_of: pd.Timestamp,
) -> dict[str, Any]:
    """Compute causal macro rates, perpetual funding crowding, realized vol, and DSP regime."""
    return {
        "us_rf": _pick_rate(us_rates, as_of, ("DTB3", "TBILL13W")),
        "eu_rf": _pick_rate(eu_rates, as_of, ("ESTR",)),
        "funding": _funding_pulse(funding, as_of),
        "vol": _vol_pulse(crypto, as_of),
        "dsp": _dsp_pulse(crypto, as_of),
    }
