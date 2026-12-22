"""strat-macro-etf-rotator pure causal logic: EUR-converted ETF macro-regime rotation.

Strictly causal (``PointInTimeView``, ``first_release`` signals, ``latest`` P&L, ``lag >= 1``).
Auxiliary feeds (``fx.eur.reference``, ``macro.eu.rates``) are aligned strictly by
``max(event_time, knowledge_time) <= bar_ts`` via causal backward ``merge_asof`` and use fixed
decimal unit contracts (zero full-sample auto-scaling). Every grid configuration is evaluated
and published into the hash-chained ``TrialLedger``.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from qsp_core import engine
from qsp_core.bitemporal import PointInTimeView
from qsp_core.trials import config_id

DEFAULTS: dict[str, Any] = {
    "lookback_days": 126,
    "deadband": 0.08,
    "rebalance_days": 21,
    "max_weight": 0.25,
    "vol_ratio_threshold": 1.25,
    "rate_jump_threshold": 0.005,
    "fee_bps": 10.0,
    "lag": 1,
}

GRID: dict[str, list[Any]] = {
    "lookback_days": [63, 126],
    "deadband": [0.04, 0.08],
}


def grid_configs(grid: dict[str, list[Any]] | None = None) -> dict[str, dict[str, Any]]:
    g = GRID if grid is None else grid
    keys = list(g)
    out: dict[str, dict[str, Any]] = {}
    for vals in itertools.product(*(g[k] for k in keys)):
        cfg = dict(zip(keys, vals, strict=True))
        out[config_id(cfg)] = cfg
    return out


def _empty_result(grid: dict[str, dict[str, Any]], reason: str) -> dict[str, Any]:
    empty_book = pd.DataFrame(
        columns=["ts", "gross_return", "turnover", "gross_exposure", "net_exposure", "impact_unit"]
    )
    empty_sig = pd.DataFrame(
        {
            "ts": pd.Series(dtype="datetime64[us, UTC]"),
            "symbol": pd.Series(dtype="string"),
            "weight": pd.Series(dtype="float64"),
        }
    )
    empty_trials = pd.DataFrame(columns=["ts", "config_id", "gross_return", "turnover"])
    return {
        "book": empty_book,
        "signals": empty_sig,
        "trials": empty_trials,
        "diagnostics": {
            "etf_count": 0,
            "stressed_regime_share": None,
            "vol_ratio_latest": None,
            "estr_rate_latest": None,
            "weighted_ter_bps": None,
            "deadband_turnover_saved": None,
            "grid": grid,
            "reason": reason,
            "hindsight_universe": True,
        },
    }


def _utc_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return df
    out = df.copy()
    out[col] = pd.to_datetime(out[col], utc=True)
    return out


def _causal_asof_series(
    df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    value_col: str,
    as_of: pd.Timestamp,
) -> np.ndarray:
    """Align a first-release auxiliary feed strictly by ``max(event_time, knowledge_time) <= bar_ts``."""
    out = np.full(len(dates), np.nan, dtype=float)
    if df.empty or value_col not in df.columns:
        return out
    sub = _utc_col(_utc_col(df, "event_time"), "knowledge_time")
    sub = sub[(sub["event_time"] <= as_of) & (sub["knowledge_time"] <= as_of)].copy()
    if sub.empty:
        return out
    # Keep first release per event_time, then order by effective publication time (unified ns unit)
    sub = sub.sort_values(["event_time", "knowledge_time"], kind="stable").drop_duplicates("event_time", keep="first")
    ev_ns = sub["event_time"].dt.as_unit("ns").astype("int64")
    kn_ns = sub["knowledge_time"].dt.as_unit("ns").astype("int64")
    sub["eff_time"] = pd.to_datetime(np.maximum(ev_ns, kn_ns), unit="ns", utc=True)
    # If multiple rows share eff_time, keep the most recent event_time available then
    sub = sub.sort_values(["eff_time", "event_time"], kind="stable").drop_duplicates("eff_time", keep="last")
    bar_ts = pd.Series(pd.to_datetime(dates, utc=True)).dt.as_unit("ns")
    bar_df = pd.DataFrame({"bar_ts": bar_ts}).sort_values("bar_ts")
    merged = pd.merge_asof(
        bar_df,
        sub[["eff_time", value_col]].sort_values("eff_time"),
        left_on="bar_ts",
        right_on="eff_time",
        direction="backward",
    )
    return pd.to_numeric(merged[value_col], errors="coerce").to_numpy(dtype=float)


def _build_etf_metadata(
    ref_df: pd.DataFrame | None, available_syms: list[str]
) -> tuple[list[str], dict[str, str], dict[str, float]]:
    if ref_df is not None and not ref_df.empty and "asset_class" in ref_df.columns:
        etf_ref = ref_df[ref_df["asset_class"].astype(str).str.lower() == "etf"].drop_duplicates("symbol")
        syms = sorted(set(etf_ref["symbol"].astype(str).tolist()) & set(available_syms))
        if syms:
            ccy_map = (
                dict(zip(etf_ref["symbol"].astype(str), etf_ref["currency"].astype(str), strict=False))
                if "currency" in etf_ref.columns
                else {}
            )
            ter_map = (
                dict(
                    zip(
                        etf_ref["symbol"].astype(str),
                        pd.to_numeric(etf_ref["ter"], errors="coerce").fillna(0.002),
                        strict=False,
                    )
                )
                if "ter" in etf_ref.columns
                else {}
            )
            return syms, ccy_map, ter_map
    return sorted(available_syms), {}, {}


def _to_eur_panel(
    px_df: pd.DataFrame,
    ccy_map: dict[str, str],
    fx_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    out = px_df.copy()
    if fx_df is None or fx_df.empty or "rate" not in fx_df.columns:
        return out
    cache: dict[str, np.ndarray] = {}
    for sym in out.columns:
        ccy = ccy_map.get(str(sym), "EUR").upper()
        if ccy == "EUR":
            continue
        if ccy not in cache:
            sub = fx_df[fx_df["symbol"].astype(str).str.upper() == ccy]
            cache[ccy] = _causal_asof_series(sub, dates, "rate", as_of)
        rate = cache[ccy]
        out[sym] = out[sym].to_numpy(dtype=float) / np.where(np.isfinite(rate) & (rate > 0), rate, np.nan)
    return out


def _build_weights(
    px_sig_eur: pd.DataFrame,
    estr_daily: np.ndarray,
    estr_ann: np.ndarray,
    params: dict[str, Any],
    *,
    apply_deadband: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    lb = int(params["lookback_days"])
    db = float(params["deadband"]) if apply_deadband else 0.0
    rebal_every = max(1, int(params.get("rebalance_days", 21)))
    max_w = min(0.25, float(params.get("max_weight", 0.25)))
    vol_thr = float(params.get("vol_ratio_threshold", 1.25))
    rate_thr = float(params.get("rate_jump_threshold", 0.005))

    ret_sig = px_sig_eur.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    px_arr = px_sig_eur.to_numpy(dtype=float)
    t_len, n_len = ret_sig.shape
    W = np.zeros((t_len, n_len), dtype=float)
    prev_w = np.zeros(n_len, dtype=float)
    has_bar = np.isfinite(px_arr) & np.isfinite(ret_sig)

    start = max(lb, 126) + 5
    if t_len <= start:
        start = max(22, min(lb, max(10, t_len // 3)))

    stressed_count = 0
    rebal_count = 0
    last_vol_ratio: float | None = None

    for t in range(start, t_len):
        if (t - start) % rebal_every != 0:
            w_cur = np.where(has_bar[t], prev_w, 0.0)
            W[t] = w_cur
            prev_w = w_cur
            continue
        rebal_count += 1
        r_lb = ret_sig[max(0, t - lb) : t]
        r_126 = ret_sig[max(0, t - 126) : t]
        r_20 = ret_sig[max(0, t - 20) : t]
        min_obs = max(10, int(0.8 * min(lb, len(r_lb))))
        valid = has_bar[t] & (np.isfinite(r_lb).sum(axis=0) >= min_obs)
        if not valid.any():
            W[t] = 0.0
            prev_w = np.zeros(n_len, dtype=float)
            continue

        e_slice = estr_daily[max(0, t - lb) : t]
        e_mean = float(np.mean(e_slice)) if e_slice.size else 0.0
        mean_ex = np.nanmean(r_lb, axis=0) - e_mean
        vol_lb = np.nanstd(r_lb, axis=0, ddof=1)
        vol_126 = np.nanstd(r_126, axis=0, ddof=1) if len(r_126) >= 2 else vol_lb
        vol_20 = np.nanstd(r_20, axis=0, ddof=1) if len(r_20) >= 2 else vol_lb
        sharpe_lb = np.where(valid & (vol_lb > 1e-8), mean_ex / vol_lb * math.sqrt(252.0), -99.0)

        vr_arr = vol_20[valid] / np.maximum(vol_126[valid], 1e-8)
        vol_ratio = float(np.nanmedian(vr_arr)) if vr_arr.size else 1.0
        last_vol_ratio = vol_ratio
        rate_jump = float(estr_ann[t] - estr_ann[max(0, t - 63)]) if estr_ann.size else 0.0
        stressed = (vol_ratio > vol_thr) or (rate_jump > rate_thr)
        if stressed:
            stressed_count += 1

        vol_rank_key = np.where(valid & np.isfinite(vol_126), vol_126, 99.0)
        def_idx = np.argsort(vol_rank_key)[: min(2, int(valid.sum()))]
        pos_trend = valid & (sharpe_lb > 0.0)
        target = np.zeros(n_len, dtype=float)
        if pos_trend.any() and not stressed:
            cand_idx = np.where(pos_trend)[0]
            inv_v = 1.0 / np.maximum(vol_126[cand_idx], 0.001)
            raw = inv_v / inv_v.sum()
            target[cand_idx] = np.minimum(raw, max_w)
            rem = max(0.0, 1.0 - float(target.sum()))
            for di in def_idx:
                if rem <= 1e-9:
                    break
                add = min(rem, max(0.0, max_w - target[di]))
                target[di] += add
                rem -= add
        else:
            for di in def_idx:
                target[di] = max_w
            if pos_trend.any():
                top_p = np.argsort(np.where(pos_trend, sharpe_lb, -99.0))[::-1]
                for pi in top_p:
                    if target[pi] == 0.0 and sharpe_lb[pi] > 0.2:
                        target[pi] = max_w
                        if target.sum() >= 1.0 - 1e-9:
                            break
        target = np.clip(target, 0.0, max_w)
        if db > 0.0:
            diff = np.abs(target - prev_w)
            new_w = np.where((diff < db) & has_bar[t], prev_w, target)
        else:
            new_w = target
        s_tot = float(new_w.sum())
        if s_tot > 1.0:
            new_w /= s_tot
        W[t] = new_w
        prev_w = new_w

    meta = {
        "stressed_regime_share": round(stressed_count / rebal_count, 4) if rebal_count > 0 else 0.0,
        "vol_ratio_latest": round(last_vol_ratio, 4)
        if last_vol_ratio is not None and math.isfinite(last_vol_ratio)
        else None,
        "rebalances": rebal_count,
    }
    return pd.DataFrame(W, index=px_sig_eur.index, columns=px_sig_eur.columns), meta


def run(
    view: PointInTimeView,
    params: dict[str, Any] | None = None,
    *,
    ref_df: pd.DataFrame | None = None,
    fx_df: pd.DataFrame | None = None,
    estr_df: pd.DataFrame | None = None,
    cancelled=None,
) -> dict[str, Any]:
    """Run causal macro-regime ETF rotation across the full parameter grid."""
    cfg_base = {**DEFAULTS, **(params or {})}
    grid = grid_configs()
    first = view.first_release()
    latest = view.latest()
    if first.empty or latest.empty:
        return _empty_result(grid, "empty_global_ohlcv")

    all_syms = sorted(first["symbol"].dropna().astype(str).unique().tolist())
    etf_syms, ccy_map, ter_map = _build_etf_metadata(ref_df, all_syms)
    if not etf_syms:
        return _empty_result(grid, "no_etf_symbols")

    # Prefer actual OHLCV quote currency (e.g. Xetra EUR for IS3N.DE / ZPRV.DE) over stale reference currency.
    for frame in (first, latest):
        if "currency" in frame.columns:
            sub_ccy = frame.dropna(subset=["currency"]).sort_values("event_time").drop_duplicates("symbol", keep="last")
            for sym_k, ccy_v in zip(sub_ccy["symbol"].astype(str), sub_ccy["currency"].astype(str), strict=False):
                if ccy_v.strip():
                    ccy_map[sym_k] = ccy_v.strip().upper()

    first = first[first["symbol"].astype(str).isin(etf_syms)]
    latest = latest[latest["symbol"].astype(str).isin(etf_syms)]
    px_first = first.pivot(index="event_time", columns="symbol", values="close").sort_index()
    pnl_col = "adj_close" if "adj_close" in latest.columns else "close"
    px_latest = latest.pivot(index="event_time", columns="symbol", values=pnl_col).sort_index()
    px_first = px_first.reindex(px_latest.index)
    if len(px_latest) < 30:
        return _empty_result(grid, "insufficient_history")

    dates = pd.DatetimeIndex(px_latest.index)
    if dates.tz is None:
        dates = dates.tz_localize("UTC")

    # Causal FX conversion strictly enforcing max(event_time, knowledge_time) <= bar_ts
    px_sig_eur = _to_eur_panel(px_first, ccy_map, fx_df, dates, view.as_of)
    px_pnl_eur = _to_eur_panel(px_latest, ccy_map, fx_df, dates, view.as_of)

    # Causal ECB ESTR rate (decimal by capability contract — NO full-sample nanmax scaling!)
    estr_ann = np.zeros(len(dates), dtype=float)
    if estr_df is not None and not estr_df.empty and "value" in estr_df.columns:
        raw_estr = _causal_asof_series(estr_df, dates, "value", view.as_of)
        estr_ann = np.where(np.isfinite(raw_estr), raw_estr, 0.0)
    estr_daily = estr_ann / 252.0

    ret_pnl = px_pnl_eur.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    for sym in ret_pnl.columns:
        ret_pnl[sym] = ret_pnl[sym] - float(ter_map.get(str(sym), 0.002)) / 252.0
    ret_pnl_clean = ret_pnl.fillna(0.0)

    lag = max(1, int(cfg_base.get("lag", 1)))
    w_main, meta_main = _build_weights(px_sig_eur, estr_daily, estr_ann, cfg_base, apply_deadband=True)
    w_raw, _ = _build_weights(px_sig_eur, estr_daily, estr_ann, cfg_base, apply_deadband=False)

    bt = engine.run_backtest(w_main, ret_pnl_clean, lag=lag)
    bt_raw = engine.run_backtest(w_raw, ret_pnl_clean, lag=lag)
    to_main = float(bt["turnover"].mean())
    to_raw = float(bt_raw["turnover"].mean())
    to_saved = (1.0 - to_main / to_raw) if to_raw > 1e-12 else 0.0

    book = bt.reset_index().rename(columns={bt.index.name or "index": "ts"})
    if "ts" not in book.columns:
        book["ts"] = dates
    book["ts"] = pd.to_datetime(book["ts"], utc=True)

    w_last = w_main.iloc[-1]
    sig_rows = []
    for ts_i, row in w_main.iterrows():
        nz = row[row.abs() > 1e-9]
        if nz.empty:
            continue
        t_utc = pd.Timestamp(ts_i)
        if t_utc.tz is None:
            t_utc = t_utc.tz_localize("UTC")
        for sym, val in nz.items():
            sig_rows.append({"ts": t_utc, "symbol": str(sym), "weight": float(val)})
    signals = (
        pd.DataFrame(sig_rows)
        if sig_rows
        else pd.DataFrame(
            {
                "ts": pd.Series(dtype="datetime64[us, UTC]"),
                "symbol": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="float64"),
            }
        )
    )

    gross_w = float(w_last.abs().sum())
    w_ter_bps = None
    if gross_w > 1e-9:
        w_ter_bps = round(
            sum(abs(float(w_last[s])) * float(ter_map.get(str(s), 0.002)) for s in w_last.index) / gross_w * 1e4,
            2,
        )

    trial_frames = []
    for cid, gcfg in grid.items():
        if cancelled is not None and cancelled():
            break
        p_cfg = {**cfg_base, **gcfg}
        w_g, _ = _build_weights(px_sig_eur, estr_daily, estr_ann, p_cfg, apply_deadband=True)
        bt_g = engine.run_backtest(w_g, ret_pnl_clean, lag=lag)
        trial_frames.append(
            pd.DataFrame(
                {
                    "ts": pd.to_datetime(bt_g.index, utc=True),
                    "config_id": cid,
                    "gross_return": bt_g["gross_return"].to_numpy(dtype=float),
                    "turnover": bt_g["turnover"].to_numpy(dtype=float),
                }
            )
        )
    trials = pd.concat(trial_frames, ignore_index=True) if trial_frames else pd.DataFrame()

    gross_arr = bt["gross_return"].to_numpy(dtype=float)
    to_arr = bt["turnover"].to_numpy(dtype=float)
    fee_bps = float(cfg_base.get("fee_bps", 10.0))
    net_arr = engine.net_returns(gross_arr, to_arr, cost_bps=fee_bps)
    gross_raw_arr = bt_raw["gross_return"].to_numpy(dtype=float)
    to_raw_arr = bt_raw["turnover"].to_numpy(dtype=float)
    net_raw_arr = engine.net_returns(gross_raw_arr, to_raw_arr, cost_bps=fee_bps)

    def _sr(a: np.ndarray) -> float | None:
        sd = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
        return round(float(np.mean(a) / sd * math.sqrt(252.0)), 4) if sd > 1e-12 else None

    waterfall = [
        {"stage": "Gross (no deadband)", "sharpe": _sr(gross_raw_arr), "ann_turnover": round(to_raw * 252.0, 2)},
        {
            "stage": f"Net {fee_bps:.0f} bps (no deadband)",
            "sharpe": _sr(net_raw_arr),
            "ann_turnover": round(to_raw * 252.0, 2),
        },
        {
            "stage": f"Net {fee_bps:.0f} bps (+L1 deadband)",
            "sharpe": _sr(net_arr),
            "ann_turnover": round(to_main * 252.0, 2),
        },
    ]

    return {
        "book": book,
        "signals": signals,
        "trials": trials,
        "diagnostics": {
            "etf_count": len(etf_syms),
            "etf_universe": etf_syms,
            "stressed_regime_share": meta_main["stressed_regime_share"],
            "vol_ratio_latest": meta_main["vol_ratio_latest"],
            "estr_rate_latest": round(float(estr_ann[-1]), 5) if estr_ann.size else None,
            "weighted_ter_bps": w_ter_bps,
            "deadband_turnover_saved": round(float(to_saved), 4),
            "rebalances": meta_main["rebalances"],
            "grid": grid,
            "waterfall": waterfall,
            "hindsight_universe": True,
        },
    }
