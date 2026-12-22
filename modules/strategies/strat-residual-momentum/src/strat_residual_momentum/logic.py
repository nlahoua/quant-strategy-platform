"""strat-residual-momentum pure causal logic: zero-intercept CAPM residual momentum + low-beta tilt.

Strictly causal (``PointInTimeView``, ``first_release`` signals, ``latest`` P&L, ``lag >= 1``).
Every auxiliary observation (``MKT_RF``, ``RF``, ``TBILL13W``, PIT S&P 500 membership) is gated
per decision bar by ``max(event_time, knowledge_time) <= dates[t]`` using fixed decimal unit
contracts (zero full-sample auto-scaling). Residual excess returns preserve idiosyncratic drift
``alpha_i`` via zero-intercept CAPM residuals ``y - beta_hat * x``.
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
    "window_days": 189,
    "beta_penalty": 0.25,
    "skip_days": 21,
    "rebalance_days": 21,
    "top_k": 20,
    "max_weight": 0.10,
    "target_vol": 0.12,
    "deadband": 0.012,
    "sell_deadband": 0.022,
    "regime_gate": True,
    "fee_bps": 10.0,
    "lag": 1,
}

GRID: dict[str, list[Any]] = {
    "window_days": [189, 252],
    "beta_penalty": [0.25, 0.50],
}

_INT64_MAX = np.iinfo(np.int64).max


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
            "active_names_avg": 0.0,
            "mean_selected_beta": None,
            "residual_t_top20": None,
            "downside_vol_ann": None,
            "ex_post_market_beta": None,
            "no_trade_turnover_saved": None,
            "grid": grid,
            "reason": reason,
        },
    }


def _utc_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return df
    out = df.copy()
    out[col] = pd.to_datetime(out[col], utc=True)
    return out


def _build_pit_mask(
    univ_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    symbols: list[str],
    cutoff: pd.Timestamp,
) -> np.ndarray:
    """Boolean (T, N) mask strictly enforcing ``max(event_time, knowledge_time) <= dates[t]``."""
    t_len, n_len = len(dates), len(symbols)
    mask = np.zeros((t_len, n_len), dtype=bool)
    if univ_df is None or univ_df.empty or "member" not in univ_df.columns:
        return mask
    u = _utc_col(_utc_col(univ_df, "event_time"), "knowledge_time")
    u = u[(u["event_time"] <= cutoff) & (u["knowledge_time"] <= cutoff)]
    if u.empty:
        return mask
    sym_to_i = {s: i for i, s in enumerate(symbols)}
    u = u.sort_values(["event_time", "knowledge_time"], kind="stable")
    events_by_sym: dict[int, list[tuple[int, bool]]] = {}
    date_ns = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns").asi8
    for row in u.itertuples(index=False):
        idx = sym_to_i.get(str(row.symbol))
        if idx is None:
            continue
        eff = max(
            pd.Timestamp(row.event_time).as_unit("ns").value,
            pd.Timestamp(row.knowledge_time).as_unit("ns").value,
        )
        pos = int(np.searchsorted(date_ns, eff, side="left"))
        events_by_sym.setdefault(idx, []).append((pos, bool(row.member)))
    for i, evs in events_by_sym.items():
        state = False
        cur = 0
        for pos, val in evs:
            if pos > cur:
                mask[cur : min(pos, t_len), i] = state
            state = val
            cur = min(pos, t_len)
        if cur < t_len:
            mask[cur:, i] = state
    return mask


def _align_bitemporal_factor(
    factors_df: pd.DataFrame,
    symbol: str,
    day_idx: pd.DatetimeIndex,
    as_of: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, known_ns)`` for first-release ``symbol`` aligned to ``day_idx``."""
    t_len = len(day_idx)
    vals = np.full(t_len, np.nan, dtype=float)
    known = np.full(t_len, _INT64_MAX, dtype=np.int64)
    if factors_df.empty or not {"symbol", "value"}.issubset(factors_df.columns):
        return vals, known
    sub = factors_df[
        (factors_df["symbol"].astype(str) == symbol)
        & (factors_df["event_time"] <= as_of)
        & (factors_df["knowledge_time"] <= as_of)
    ].copy()
    if sub.empty:
        return vals, known
    sub["day"] = sub["event_time"].dt.floor("1D")
    sub = sub.sort_values(["day", "knowledge_time"], kind="stable").drop_duplicates("day", keep="first")
    sub_v = sub.set_index("day")["value"].reindex(day_idx)
    sub_k = sub.set_index("day")["knowledge_time"].reindex(day_idx)
    vals = pd.to_numeric(sub_v, errors="coerce").to_numpy(dtype=float)
    k_ok = sub_k.notna().to_numpy()
    if k_ok.any():
        k_ns = pd.Series(pd.to_datetime(sub_k[k_ok], utc=True)).dt.as_unit("ns").astype("int64").to_numpy()
        known[k_ok] = k_ns
    return vals, known


def _align_causal_rate_fallback(
    rates_df: pd.DataFrame | None,
    dates: pd.DatetimeIndex,
    as_of: pd.Timestamp,
) -> np.ndarray:
    """Decimal daily risk-free rate aligned strictly by ``max(event_time, knowledge_time) <= bar_ts``."""
    out = np.zeros(len(dates), dtype=float)
    if rates_df is None or rates_df.empty or "value" not in rates_df.columns:
        return out
    sub = _utc_col(_utc_col(rates_df, "event_time"), "knowledge_time")
    sub = sub[(sub["event_time"] <= as_of) & (sub["knowledge_time"] <= as_of)].copy()
    if sub.empty:
        return out
    sub = sub.sort_values(["event_time", "knowledge_time"], kind="stable").drop_duplicates("event_time", keep="first")
    ev_ns = sub["event_time"].dt.as_unit("ns").astype("int64")
    kn_ns = sub["knowledge_time"].dt.as_unit("ns").astype("int64")
    sub["eff_time"] = pd.to_datetime(np.maximum(ev_ns, kn_ns), unit="ns", utc=True)
    sub = sub.sort_values(["eff_time", "event_time"], kind="stable").drop_duplicates("eff_time", keep="last")
    bar_ts = pd.Series(pd.to_datetime(dates, utc=True)).dt.as_unit("ns")
    bar_df = pd.DataFrame({"bar_ts": bar_ts}).sort_values("bar_ts")
    merged = pd.merge_asof(
        bar_df,
        sub[["eff_time", "value"]].sort_values("eff_time"),
        left_on="bar_ts",
        right_on="eff_time",
        direction="backward",
    )
    vals = pd.to_numeric(merged["value"], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(vals), vals / 252.0, 0.0)


def _build_weights(
    px_sig: pd.DataFrame,
    mkt_rf: np.ndarray,
    mkt_known_ns: np.ndarray,
    rf: np.ndarray,
    rf_known_ns: np.ndarray,
    rf_fallback: np.ndarray,
    pit_mask: np.ndarray,
    params: dict[str, Any],
    *,
    apply_deadband: bool = True,
    use_median_fallback: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    win = int(params["window_days"])
    beta_pen = float(params["beta_penalty"])
    skip = max(1, int(params.get("skip_days", 21)))
    rebal_every = max(1, int(params.get("rebalance_days", 21)))
    k_top = max(2, int(params.get("top_k", 20)))
    max_w = min(0.25, float(params.get("max_weight", 0.10)))
    target_vol = float(params.get("target_vol", 0.12))
    buy_db = float(params.get("deadband", 0.012)) if apply_deadband else 0.0
    sell_db = float(params.get("sell_deadband", 0.022)) if apply_deadband else 0.0
    use_regime = bool(params.get("regime_gate", True))

    px_arr = px_sig.to_numpy(dtype=float)
    ret_sig = px_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    t_len, n_len = ret_sig.shape
    W = np.zeros((t_len, n_len), dtype=float)
    prev_w = np.zeros(n_len, dtype=float)
    has_bar = np.isfinite(px_arr) & np.isfinite(ret_sig)
    date_ns = pd.DatetimeIndex(pd.to_datetime(px_sig.index, utc=True)).as_unit("ns").asi8

    start = win + skip + 5
    if t_len <= start:
        return pd.DataFrame(W, index=px_sig.index, columns=px_sig.columns), {
            "active_names_avg": 0.0,
            "mean_selected_beta": None,
            "residual_t_top20": None,
            "rebalances": 0,
        }

    sel_betas: list[float] = []
    sel_ts: list[float] = []
    regime_gates: list[float] = []
    rebal_count = 0

    for t in range(start, t_len):
        if (t - start) % rebal_every != 0:
            w_cur = np.where(has_bar[t], prev_w, 0.0)
            W[t] = w_cur
            prev_w = w_cur
            continue
        rebal_count += 1
        t_ns = int(date_ns[t])
        lo = t - win - skip
        hi = t - skip

        if use_median_fallback:
            x = np.nan_to_num(np.nanmedian(ret_sig[lo:hi], axis=1), nan=0.0)
            valid_x = np.isfinite(x)
            rf_slice = rf_fallback[lo:hi]
        else:
            x = mkt_rf[lo:hi]
            # Strict bitemporal gate: only factor observations ALREADY published by decision bar t
            valid_x = np.isfinite(x) & (mkt_known_ns[lo:hi] <= t_ns)
            rf_slice = np.where(rf_known_ns[lo:hi] <= t_ns, rf[lo:hi], rf_fallback[t])

        n_pub = int(valid_x.sum())
        if n_pub < min(60, max(30, win // 3)):
            W[t] = 0.0
            prev_w = np.zeros(n_len, dtype=float)
            continue

        x_mean = float(x[valid_x].mean())
        xc = x[valid_x] - x_mean
        var_x = float(np.dot(xc, xc))
        if var_x <= 1e-12:
            continue

        sub = ret_sig[lo:hi] - rf_slice[:, None]
        sub_valid = np.isfinite(sub) & valid_x[:, None]
        counts = sub_valid.sum(axis=0)
        # Strictly causal per-bar PIT membership (no full-sample fallback!)
        pit_t = pit_mask[t] if pit_mask[t].any() else has_bar[t]
        min_cnt = max(45, int(0.75 * n_pub))
        elig = has_bar[t] & pit_t & (counts >= min_cnt)
        k_eff = min(k_top, int(elig.sum()))
        if k_eff < 2:
            W[t] = 0.0
            prev_w = np.zeros(n_len, dtype=float)
            continue

        idxs = np.where(elig)[0]
        Y = np.where(sub_valid[:, idxs], sub[:, idxs], 0.0)
        cnt_i = np.maximum(counts[idxs], 1)
        y_mean = Y.sum(axis=0) / cnt_i
        x_full = np.where(valid_x, x - x_mean, 0.0)[:, None]
        yc = np.where(sub_valid[:, idxs], Y - y_mean[None, :], 0.0)
        betas = (x_full * yc).sum(axis=0) / var_x

        # Zero-intercept CAPM residual excess return (preserves idiosyncratic drift alpha_i!)
        x_raw = np.where(valid_x, x, 0.0)[:, None]
        resid = np.where(sub_valid[:, idxs], Y - betas[None, :] * x_raw, 0.0)
        res_mean = resid.sum(axis=0) / cnt_i
        res_centered = np.where(sub_valid[:, idxs], resid - res_mean[None, :], 0.0)
        res_var = (res_centered**2).sum(axis=0) / np.maximum(cnt_i - 1, 1)
        res_sd = np.sqrt(np.maximum(res_var, 1e-12))
        res_mom = (res_mean / res_sd) * np.sqrt(cnt_i)

        dn_slice = ret_sig[max(0, t - 63) : t, idxs]
        dn_neg = np.minimum(np.where(np.isfinite(dn_slice), dn_slice, 0.0), 0.0)
        dn_vol = np.sqrt(np.maximum(np.mean(dn_neg**2, axis=0), 1e-8))

        scores = res_mom - beta_pen * np.maximum(0.0, betas - 1.0)
        order = np.argsort(np.where(np.isfinite(scores), scores, -1e9))[::-1][:k_eff]
        sel_idxs = idxs[order]
        sel_betas.append(float(np.nanmean(betas[order])))
        sel_ts.append(float(np.nanmean(res_mom[order])))

        inv_dn = 1.0 / np.maximum(dn_vol[order], 1e-4)
        raw_w = inv_dn / inv_dn.sum()
        raw_w = np.minimum(raw_w, max_w)
        raw_w /= raw_w.sum()

        if t >= 63:
            port_win = np.nan_to_num(ret_sig[t - 63 : t, sel_idxs], nan=0.0) @ raw_w
            pv = float(np.std(port_win, ddof=1) * math.sqrt(252.0))
            scale = min(1.0, target_vol / max(pv, 1e-4))
        else:
            scale = 1.0

        # Pre-Cutoff M28-M30 causal FRED rate-shock + realized vol-ratio regime gate
        if use_regime and t >= 63:
            rate_shock_bps = max(0.0, float(rf_fallback[t] - rf_fallback[t - 63]) * 252.0 * 1e4)
            g_rate = 1.0 / (1.0 + (rate_shock_bps / 125.0) ** 2)
            sl_ok = has_bar[t - 60 : t]
            sl_ret = np.where(sl_ok, ret_sig[t - 60 : t], 0.0)
            sl_cnt = sl_ok.sum(axis=1)
            mkt_60 = np.where(sl_cnt > 0, sl_ret.sum(axis=1) / np.maximum(sl_cnt, 1), 0.0)
            v20 = float(np.std(mkt_60[-20:], ddof=1))
            v60 = float(np.std(mkt_60, ddof=1))
            vol_ratio = (v20 / v60) if v60 > 1e-12 else 1.0
            g_vol = float(np.clip(1.15 - 0.35 * max(0.0, vol_ratio - 1.0), 0.35, 1.0))
            g_regime = float(np.clip(g_rate * g_vol, 0.25, 1.0))
        else:
            g_regime = 1.0
        regime_gates.append(g_regime)
        scale *= g_regime

        new_w = np.zeros(n_len, dtype=float)
        new_w[sel_idxs] = np.minimum(raw_w * scale, max_w)
        if buy_db > 0.0 or sell_db > 0.0:
            diff_signed = new_w - prev_w
            abs_diff = np.abs(diff_signed)
            is_trim = (diff_signed < 0.0) & (new_w > 0.0)
            thresh = np.where(is_trim, sell_db, buy_db)
            keep = (abs_diff < thresh) & (new_w > 0.0) & has_bar[t]
            new_w = np.where(keep, prev_w, new_w)
        s_tot = float(new_w.sum())
        if s_tot > 1.0:
            new_w /= s_tot
        W[t] = new_w
        prev_w = new_w

    active_counts = (np.abs(W) > 1e-8).sum(axis=1)
    active_days = active_counts[active_counts > 0]
    meta = {
        "active_names_avg": round(float(active_days.mean()), 2) if active_days.size else 0.0,
        "mean_selected_beta": round(float(np.mean(sel_betas)), 4) if sel_betas else None,
        "residual_t_top20": round(float(np.mean(sel_ts)), 4) if sel_ts else None,
        "mean_regime_gate": round(float(np.mean(regime_gates)), 4) if regime_gates else 1.0,
        "rebalances": rebal_count,
    }
    return pd.DataFrame(W, index=px_sig.index, columns=px_sig.columns), meta


def run(
    view: PointInTimeView,
    params: dict[str, Any] | None = None,
    *,
    univ_df: pd.DataFrame | None = None,
    factors_df: pd.DataFrame | None = None,
    rates_df: pd.DataFrame | None = None,
    cancelled=None,
) -> dict[str, Any]:
    """Run causal zero-intercept residual momentum across the full parameter grid."""
    cfg_base = {**DEFAULTS, **(params or {})}
    grid = grid_configs()
    first = view.first_release()
    latest = view.latest()
    if first.empty or latest.empty:
        return _empty_result(grid, "empty_us_ohlcv")

    px_sig = first.pivot(index="event_time", columns="symbol", values="close").sort_index()
    pnl_col = "adj_close" if "adj_close" in latest.columns else "close"
    px_pnl = latest.pivot(index="event_time", columns="symbol", values=pnl_col).sort_index()
    px_sig = px_sig.reindex(px_pnl.index)
    if len(px_pnl) < 220:
        return _empty_result(grid, "insufficient_history")

    dates = pd.DatetimeIndex(px_pnl.index)
    if dates.tz is None:
        dates = dates.tz_localize("UTC")
    day_idx = dates.floor("1D")
    symbols = list(px_pnl.columns)

    use_median_fallback = factors_df is None or factors_df.empty
    if use_median_fallback:
        mkt_rf = np.full(len(dates), np.nan, dtype=float)
        mkt_known_ns = np.full(len(dates), _INT64_MAX, dtype=np.int64)
        rf = np.full(len(dates), np.nan, dtype=float)
        rf_known_ns = np.full(len(dates), _INT64_MAX, dtype=np.int64)
    else:
        fac = _utc_col(_utc_col(factors_df, "event_time"), "knowledge_time")
        mkt_rf, mkt_known_ns = _align_bitemporal_factor(fac, "MKT_RF", day_idx, view.as_of)
        rf, rf_known_ns = _align_bitemporal_factor(fac, "RF", day_idx, view.as_of)
    rf_fallback = _align_causal_rate_fallback(rates_df, dates, view.as_of)

    pit_mask = _build_pit_mask(univ_df, dates, symbols, view.as_of)
    ret_pnl = px_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    lag = max(1, int(cfg_base.get("lag", 1)))

    w_main, meta_main = _build_weights(
        px_sig,
        mkt_rf,
        mkt_known_ns,
        rf,
        rf_known_ns,
        rf_fallback,
        pit_mask,
        cfg_base,
        apply_deadband=True,
        use_median_fallback=use_median_fallback,
    )
    w_raw, _ = _build_weights(
        px_sig,
        mkt_rf,
        mkt_known_ns,
        rf,
        rf_known_ns,
        rf_fallback,
        pit_mask,
        cfg_base,
        apply_deadband=False,
        use_median_fallback=use_median_fallback,
    )

    bt = engine.run_backtest(w_main, ret_pnl, lag=lag)
    bt_raw = engine.run_backtest(w_raw, ret_pnl, lag=lag)
    to_main = float(bt["turnover"].mean())
    to_raw = float(bt_raw["turnover"].mean())
    to_saved = (1.0 - to_main / to_raw) if to_raw > 1e-12 else 0.0

    book = bt.reset_index().rename(columns={bt.index.name or "index": "ts"})
    if "ts" not in book.columns:
        book["ts"] = dates
    book["ts"] = pd.to_datetime(book["ts"], utc=True)

    w_arr = w_main.to_numpy(dtype=float)
    r_idx, c_idx = np.nonzero(np.abs(w_arr) > 1e-9)
    signals = (
        pd.DataFrame(
            {
                "ts": pd.to_datetime(dates[r_idx], utc=True),
                "symbol": [str(symbols[c]) for c in c_idx],
                "weight": w_arr[r_idx, c_idx],
            }
        )
        if r_idx.size > 0
        else pd.DataFrame(
            {
                "ts": pd.Series(dtype="datetime64[us, UTC]"),
                "symbol": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="float64"),
            }
        )
    )

    gross_arr = bt["gross_return"].to_numpy(dtype=float)
    to_arr = bt["turnover"].to_numpy(dtype=float)
    fee_bps = float(cfg_base.get("fee_bps", 10.0))
    net_arr = engine.net_returns(gross_arr, to_arr, cost_bps=fee_bps)
    dn_neg = np.minimum(net_arr, 0.0)
    dn_vol_ann = float(np.sqrt(np.mean(dn_neg**2)) * math.sqrt(252.0)) if net_arr.size else None

    ex_post_beta: float | None = None
    mkt_clean = np.nan_to_num(mkt_rf, nan=0.0)
    m_var = float(np.var(mkt_clean, ddof=1)) if mkt_clean.size > 2 else 0.0
    if not use_median_fallback and m_var > 1e-12 and net_arr.size == mkt_clean.size:
        ex_post_beta = round(float(np.cov(net_arr, mkt_clean, ddof=1)[0, 1] / m_var), 4)

    trial_frames = []
    for cid, gcfg in grid.items():
        if cancelled is not None and cancelled():
            break
        p_cfg = {**cfg_base, **gcfg}
        w_g, _ = _build_weights(
            px_sig,
            mkt_rf,
            mkt_known_ns,
            rf,
            rf_known_ns,
            rf_fallback,
            pit_mask,
            p_cfg,
            apply_deadband=True,
            use_median_fallback=use_median_fallback,
        )
        bt_g = engine.run_backtest(w_g, ret_pnl, lag=lag)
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

    net_raw_arr = engine.net_returns(
        bt_raw["gross_return"].to_numpy(dtype=float),
        bt_raw["turnover"].to_numpy(dtype=float),
        cost_bps=fee_bps,
    )

    def _sr(a: np.ndarray) -> float | None:
        sd = float(np.std(a, ddof=1)) if a.size > 1 else 0.0
        return round(float(np.mean(a) / sd * math.sqrt(252.0)), 4) if sd > 1e-12 else None

    waterfall = [
        {
            "stage": "Gross (no deadband)",
            "sharpe": _sr(bt_raw["gross_return"].to_numpy(dtype=float)),
            "ann_turnover": round(to_raw * 252.0, 2),
        },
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
            "active_names_avg": meta_main["active_names_avg"],
            "mean_selected_beta": meta_main["mean_selected_beta"],
            "residual_t_top20": meta_main["residual_t_top20"],
            "downside_vol_ann": round(dn_vol_ann, 5) if dn_vol_ann is not None else None,
            "ex_post_market_beta": ex_post_beta,
            "mean_regime_gate": meta_main["mean_regime_gate"],
            "no_trade_turnover_saved": round(float(to_saved), 4),
            "rebalances": meta_main["rebalances"],
            "grid": grid,
            "waterfall": waterfall,
        },
    }
