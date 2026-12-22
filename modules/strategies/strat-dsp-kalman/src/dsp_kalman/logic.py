"""`strat-dsp-kalman` – Causal 1D Kalman Trend, Spectral Entropy, CUSUM & Graph-Laplacian (M8.6).

Strictly causal architecture (``lag = 1`` execution, ``first_release`` signals, ``latest`` P&L):
1. Point-in-time top-``top_n`` liquid index members selected monthly from trailing 252-day dollar
   volume known at the prior month-end (``event_time <= t`` and ``knowledge_time <= t``).
2. Vectorized 2-state local-linear-trend Kalman filter on daily log-prices producing velocity z-scores
   ``s_kal = tanh(velocity_z / 2)``.
3. Monthly-refreshed (every 21 sessions) Mantegna MST random-walk Laplacian smoothing
   ``s_tilde = (I - gamma_L * L_rw) @ s_kal`` and Marchenko-Pastur RMT denoised covariance.
4. Market-level rolling Welch spectral-entropy confidence gate and lagged tabular CUSUM brake.
5. Long-only RMT inverse-vol sizing capped at ``max_weight``, vol-targeted, deadband-filtered.

Zero-phase two-sided filtering (``sosfiltfilt``) is **strictly forbidden** in signal generation and
appears exclusively as Stage 1 of :func:`filter_waterfall` for ex-post look-ahead contrast in
``MEMO.md`` and the UI Strategy Deep-Dive Drawer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from qsp_core import dsp, stats
from qsp_core.bitemporal import PointInTimeView
from qsp_core.costs import SquareRootImpact, trailing_adv, trailing_daily_vol
from qsp_core.engine import run_backtest, weight_changes
from qsp_core.portfolio import clip_simplex, marchenko_pastur_cov

DEFAULTS: dict[str, Any] = {
    "kalman_q": 1e-3,
    "kalman_r": 1e-2,
    "laplacian_weight": 0.0,
    "top_n": 24,
    "cov_days": 126,
    "vol_target": 0.15,
    "max_weight": 0.12,
    "deadband": 0.015,
    "sell_deadband_mult": 1.4,
    "entropy_window": 64,
    "cusum_window": 60,
    "cusum_h": 4.0,
    "brake_days": 5,
    "ema_bench_period": 40,
    "index_id": "SIM200",
}

GRID: dict[str, list[Any]] = {
    "kalman_q": [3e-4, 1e-3, 3e-3],
    "laplacian_weight": [0.0, 0.25],
}

RESEARCH_END = pd.Timestamp("2021-12-31 23:59", tz="UTC")
POST_PUB_START = pd.Timestamp("2023-11-01", tz="UTC")
ANN_FACTOR = 252.0
REFRESH_EVERY = 21


def grid(params: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {**params, "kalman_q": q, "laplacian_weight": lw} for q in GRID["kalman_q"] for lw in GRID["laplacian_weight"]
    ]


def resolve_index_id(uni: pd.DataFrame, requested: str) -> str:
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


def _pit_members_matrix(
    uni: pd.DataFrame, sessions: pd.DatetimeIndex, symbols: pd.Index, index_id: str
) -> pd.DataFrame:
    """Strictly causal index membership matrix as known at each session close."""
    if uni.empty:
        return pd.DataFrame(True, index=sessions, columns=symbols)
    sub = uni[uni["index_id"] == index_id].copy()
    if sub.empty:
        return pd.DataFrame(True, index=sessions, columns=symbols)
    sub = sub[sub["symbol"].isin(symbols)].sort_values(["knowledge_time", "event_time"], kind="stable")
    sym_idx = {s: i for i, s in enumerate(symbols)}
    mat = np.zeros((len(sessions), len(symbols)), dtype=bool)
    ev_kt = np.maximum(sub["event_time"].to_numpy(), sub["knowledge_time"].to_numpy())
    ev_sym = sub["symbol"].to_numpy()
    ev_mem = sub["member"].to_numpy(dtype=bool)
    state = np.zeros(len(symbols), dtype=bool)
    ptr = 0
    m = len(sub)
    sess_vals = sessions.to_numpy()
    for t_i, ts in enumerate(sess_vals):
        while ptr < m and ev_kt[ptr] <= ts:
            state[sym_idx[ev_sym[ptr]]] = ev_mem[ptr]
            ptr += 1
        mat[t_i] = state
    return pd.DataFrame(mat, index=sessions, columns=symbols)


@dataclass
class MarketData:
    sessions: pd.DatetimeIndex
    close: pd.DataFrame
    volume: pd.DataFrame
    pnl_close: pd.DataFrame
    pnl_ret: pd.DataFrame
    sig_ret: pd.DataFrame
    log_close: pd.DataFrame
    members: pd.DataFrame
    dollar_vol_252: pd.DataFrame
    mkt_ret: pd.Series
    mkt_log_px: pd.Series
    index_id: str


def load_market(
    ohlcv: PointInTimeView,
    universe: PointInTimeView,
    rates: PointInTimeView | None = None,
    index_id_req: str = "SIM200",
) -> MarketData:
    del rates  # rates are reserved for future excess-return scaling / contract parity
    close = ohlcv.panel("close", vintage="first_release").sort_index()
    volume = ohlcv.panel("volume", vintage="first_release").reindex(index=close.index, columns=close.columns)
    pnl_close = ohlcv.panel("adj_close", vintage="latest").reindex(index=close.index, columns=close.columns)
    sessions = pd.DatetimeIndex(close.index)
    uni_df = universe.first_release()
    idx_id = resolve_index_id(uni_df, index_id_req)
    members = _pit_members_matrix(uni_df, sessions, close.columns, idx_id)
    sig_ret = close.pct_change(fill_method=None)
    pnl_ret = pnl_close.pct_change(fill_method=None)
    safe_close = close.where(close > 0.0)
    log_close = np.log(safe_close)
    dollar_vol = (close.fillna(0.0) * volume.fillna(0.0)).rolling(252, min_periods=20).mean()
    # Strictly causal equal-weight market return among active members at t-1 close
    mem_prev = members.shift(1, fill_value=False)
    mkt_ret = sig_ret.where(mem_prev).mean(axis=1).fillna(0.0)
    mkt_log_px = pd.Series(np.cumsum(np.log1p(np.clip(mkt_ret.to_numpy(dtype=float), -0.95, 5.0))), index=sessions)
    return MarketData(
        sessions=sessions,
        close=close,
        volume=volume,
        pnl_close=pnl_close,
        pnl_ret=pnl_ret,
        sig_ret=sig_ret,
        log_close=log_close,
        members=members,
        dollar_vol_252=dollar_vol,
        mkt_ret=mkt_ret,
        mkt_log_px=mkt_log_px,
        index_id=idx_id,
    )


def _select_liquid_universe(mk: MarketData, top_n: int) -> list[list[int]]:
    """Precompute monthly top-``top_n`` liquid index member indices strictly causally."""
    t_len = len(mk.sessions)
    cols = mk.close.columns
    n_cols = len(cols)
    if t_len == 0 or n_cols == 0:
        return [[] for _ in range(t_len)]
    dv_vals = mk.dollar_vol_252.to_numpy(dtype=float)
    mem_vals = mk.members.to_numpy(dtype=bool)
    alive_vals = np.isfinite(mk.close.to_numpy(dtype=float))
    month_key = mk.sessions.year * 12 + mk.sessions.month
    current_sel: list[int] = []
    per_day: list[list[int]] = []
    for t in range(t_len):
        is_new_month = t == 0 or month_key[t] != month_key[t - 1]
        if is_new_month:
            # Rank strictly on t-1 data if t > 0 so month-start choice has zero intra-bar leak
            ref = max(0, t - 1)
            elig = mem_vals[ref] & alive_vals[ref] & np.isfinite(dv_vals[ref]) & (dv_vals[ref] > 0.0)
            cand = np.flatnonzero(elig)
            if cand.size == 0:
                cand = np.flatnonzero(alive_vals[ref])
            if cand.size > top_n:
                order = np.argsort(dv_vals[ref, cand])[::-1][:top_n]
                cand = cand[order]
            current_sel = sorted(int(i) for i in cand.tolist())
        per_day.append(current_sel)
    return per_day


def _apply_deadband(target: np.ndarray, deadband: float, sell_deadband_mult: float = 1.0) -> np.ndarray:
    if target.size == 0 or deadband <= 0.0:
        return target.copy()
    out = np.zeros_like(target)
    prev = np.zeros(target.shape[1], dtype=float)
    mult = max(1.0, float(sell_deadband_mult))
    for t in range(target.shape[0]):
        nxt = target[t]
        delta = np.abs(nxt - prev)
        # Asymmetric tax-aware hysteresis: partial trims toward zero use deadband * mult.
        is_trim = (np.abs(nxt) < np.abs(prev)) & ((nxt * prev) > 0.0)
        thresh = np.where(is_trim, deadband * mult, deadband)
        move = (delta > thresh) | ((nxt == 0.0) & (prev > 0.0))
        prev = np.where(move, nxt, prev)
        out[t] = prev
    return out


def _effective_group_delay_kalman(q: float, r_obs: float, n_freqs: int = 256) -> float:
    """Numerical effective low-pass group delay (bars) of the steady-state 1D Kalman velocity/level filter."""
    # Steady-state DARE approximation by iterating the scalar-obs 2x2 Riccati recursion
    f_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    h_row = np.array([[1.0, 0.0]], dtype=float)
    q_mat = float(q) * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]], dtype=float)
    p = np.array([[float(r_obs), 0.0], [0.0, float(q)]], dtype=float)
    for _ in range(400):
        pp = f_mat @ p @ f_mat.T + q_mat
        s = float(pp[0, 0] + r_obs)
        k = pp[:, 0:1] / s
        ikh = np.eye(2) - k @ h_row
        p = ikh @ pp @ ikh.T + (k @ k.T) * r_obs
    k0 = float(k[0, 0])
    k1 = float(k[1, 0])
    # Transfer function from y_t to level_t: L(z) = (k0 + (k1 - k0) z^-1) / (1 - (2 - k0 - k1) z^-1 + (1 - k0) z^-2)
    w = np.linspace(math.pi / n_freqs, math.pi * 0.15, 64)
    z1 = np.exp(-1j * w)
    num = k0 + (k1 - k0) * z1
    den = 1.0 - (2.0 - k0 - k1) * z1 + (1.0 - k0) * (z1**2)
    h_resp = num / den
    phase = np.unwrap(np.angle(h_resp))
    dw = float(w[1] - w[0])
    gd = -np.gradient(phase, dw)
    return float(max(0.0, np.median(gd)))


def _ema_group_delay(period: float) -> float:
    alpha = 2.0 / (float(period) + 1.0)
    return float((1.0 - alpha) / alpha)


def _compute_path(
    mk: MarketData,
    cfg: dict[str, Any],
    *,
    sel_per_day: list[list[int]],
    use_kalman: bool = True,
    use_entropy: bool = True,
    use_cusum: bool = True,
    use_rmt: bool = True,
    use_laplacian: bool = True,
    deadband_override: float | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    t_len = len(mk.sessions)
    n_cols = len(mk.close.columns)
    w_raw = np.zeros((t_len, n_cols), dtype=float)

    q_val = float(cfg["kalman_q"])
    r_val = float(cfg["kalman_r"])
    lap_w = float(cfg["laplacian_weight"]) if use_laplacian else 0.0
    cov_days = int(cfg["cov_days"])
    vol_target = float(cfg["vol_target"])
    max_w = float(cfg["max_weight"])
    db = float(cfg["deadband"] if deadband_override is None else deadband_override)
    ent_win = int(cfg["entropy_window"])
    cus_win = int(cfg["cusum_window"])
    cus_h = float(cfg["cusum_h"])
    brake_days = int(cfg["brake_days"])
    ema_p = int(cfg["ema_bench_period"])

    if use_kalman:
        kal = dsp.kalman_trend(mk.log_close, q=q_val, r_obs=r_val)
        sig_mat = np.tanh(kal["velocity_z"].to_numpy(dtype=float) / 2.0)
    else:
        ema_fast = mk.log_close.ewm(span=max(4, ema_p // 4), adjust=False).mean()
        ema_slow = mk.log_close.ewm(span=ema_p, adjust=False).mean()
        vol_log = mk.sig_ret.rolling(cov_days, min_periods=20).std(ddof=1) * math.sqrt(max(ema_p, 1))
        raw_z = (ema_fast - ema_slow) / vol_log.replace(0.0, np.nan)
        sig_mat = np.tanh(raw_z.to_numpy(dtype=float) / 2.0)

    sig_mat = np.where(np.isfinite(sig_mat), sig_mat, 0.0)
    ret_vals = mk.sig_ret.to_numpy(dtype=float)
    mkt_ret_arr = mk.mkt_ret.to_numpy(dtype=float)

    # Market-level Welch spectral entropy gate (causal)
    ent_res = dsp.rolling_welch_entropy(mkt_ret_arr, window=ent_win, nperseg=min(32, ent_win))
    ent_arr = ent_res["spectral_entropy"]
    snr_arr = ent_res["snr_db"]
    if use_entropy:
        h_clean = np.where(np.isfinite(ent_arr), ent_arr, 0.80)
        g_ent = np.clip(1.0 - 0.5 * np.maximum(0.0, h_clean - 0.70) / 0.30, 0.50, 1.0)
    else:
        g_ent = np.ones(t_len, dtype=float)

    # Market-level causal CUSUM structural-break brake
    cus_res = dsp.causal_cusum(mkt_ret_arr, window=cus_win, k=0.5, h=cus_h, reset_on_alarm=True)
    alarms = cus_res["alarms"]
    g_cus = np.ones(t_len, dtype=float)
    if use_cusum:
        cool = 0
        for t in range(t_len):
            if alarms[t] == -1:
                cool = brake_days
            if cool > 0:
                g_cus[t] = 0.50
                cool -= 1

    # Rolling RMT covariance & Mantegna MST Laplacian refreshed every REFRESH_EVERY sessions
    last_refresh = -REFRESH_EVERY
    cached_sel: list[int] = []
    cached_cov: np.ndarray | None = None
    cached_lrw: np.ndarray | None = None
    denoised_pcts: list[float] = []
    fiedlers: list[float] = []

    for t in range(cov_days, t_len):
        sel = sel_per_day[t]
        if len(sel) < 2:
            continue
        if t - last_refresh >= REFRESH_EVERY or sel != cached_sel or cached_cov is None:
            r_win = ret_vals[t - cov_days + 1 : t + 1, :][:, sel]
            r_win = np.where(np.isfinite(r_win), r_win, 0.0)
            if use_rmt:
                cov, rmt_meta = marchenko_pastur_cov(r_win, min_eig=1e-8)
                denoised_pcts.append(float(rmt_meta["denoised_pct"]))
            else:
                xc = r_win - np.mean(r_win, axis=0, keepdims=True)
                cov = (xc.T @ xc) / max(float(r_win.shape[0]), 1.0)
                cov = 0.5 * (cov + cov.T) + np.eye(len(sel)) * 1e-8
            # Build correlation matrix for Mantegna MST & Graph-Laplacian
            sds = np.sqrt(np.maximum(np.diag(cov), 1e-12))
            corr = np.clip(cov / np.outer(sds, sds), -1.0, 1.0)
            np.fill_diagonal(corr, 1.0)
            gl = dsp.graph_laplacian_residuals(np.zeros(len(sel)), corr, use_mst=True)
            cached_lrw = gl["l_rw"]
            fiedlers.append(float(gl["fiedler_lambda2"]))
            cached_cov = cov
            cached_sel = sel
            last_refresh = t

        s_vec = sig_mat[t, sel]
        s_eff = s_vec - lap_w * (cached_lrw @ s_vec) if lap_w > 0.0 and cached_lrw is not None else s_vec

        vols = np.sqrt(np.maximum(np.diag(cached_cov), 1e-10))
        u = np.maximum(0.0, s_eff) / vols
        u_sum = float(np.sum(u))
        if u_sum <= 1e-12:
            continue
        w_base = clip_simplex(u / u_sum, upper=max_w)
        p_var = float(w_base @ cached_cov @ w_base)
        p_vol_ann = math.sqrt(max(p_var, 1e-12) * ANN_FACTOR)
        v_scale = min(1.0, vol_target / p_vol_ann) if p_vol_ann > 1e-8 else 0.0
        w_raw[t, sel] = w_base * v_scale * g_ent[t] * g_cus[t]

    w_final = _apply_deadband(w_raw, db, sell_deadband_mult=float(cfg.get("sell_deadband_mult", 1.4)))
    weights = pd.DataFrame(w_final, index=mk.sessions, columns=mk.close.columns)

    fin_ent = ent_arr[np.isfinite(ent_arr)]
    fin_snr = snr_arr[np.isfinite(snr_arr)]
    n_alarms = int(np.sum(alarms != 0))
    n_obs = max(1, t_len - cov_days)
    meta: dict[str, Any] = {
        "mean_spectral_entropy": float(np.mean(fin_ent)) if fin_ent.size else None,
        "spectral_snr_db": float(np.mean(fin_snr)) if fin_snr.size else None,
        "rmt_denoised_eig_pct": float(np.mean(denoised_pcts)) if denoised_pcts else None,
        "mst_fiedler_lambda2": float(np.mean(fiedlers)) if fiedlers else None,
        "cusum_alarm_rate_ann": float(n_alarms * ANN_FACTOR / n_obs),
    }
    return weights, meta


def _sharpe(r: pd.Series) -> float | None:
    arr = r.dropna().to_numpy(dtype=float)
    return float(stats.sharpe(arr, ANN_FACTOR)) if arr.size > 20 else None


def _cagr(r: pd.Series) -> float | None:
    arr = r.dropna().to_numpy(dtype=float)
    return float(stats.cagr(arr, ANN_FACTOR)) if arr.size > 20 else None


def filter_waterfall(mk: MarketData, sel_per_day: list[list[int]], p: dict[str, Any]) -> list[dict[str, Any]]:
    """5-stage filter waterfall: Stage 1 uses ``sosfiltfilt`` EXPLICITLY as look-ahead contrast ONLY."""
    rets = mk.pnl_ret
    out: list[dict[str, Any]] = []

    # Stage 1 (EX-POST LOOK-AHEAD DIAGNOSTIC ONLY): zero-phase sosfiltfilt trend sign on PIT basket
    la_sig = np.zeros_like(mk.log_close.to_numpy(dtype=float))
    log_vals = mk.log_close.to_numpy(dtype=float)
    for j in range(log_vals.shape[1]):
        col = log_vals[:, j]
        if np.sum(np.isfinite(col)) < 60:
            continue
        zp = dsp.zero_phase_iir_diagnostic(
            col, cutoff_period=float(p["ema_bench_period"]), kind="butterworth", order=2
        )["values"]
        # Slope of zero-phase smoothed curve (future-leaking ex-post contrast!)
        d_zp = np.diff(zp, prepend=np.nan)
        la_sig[:, j] = np.where(np.isfinite(d_zp) & (d_zp > 0.0), 1.0, 0.0)
    w_la = np.zeros_like(la_sig)
    for t in range(int(p["cov_days"]), len(mk.sessions)):
        sel = sel_per_day[t]
        if not sel:
            continue
        act = la_sig[t, sel]
        s = float(np.sum(act))
        if s > 0:
            w_la[t, sel] = act / s
    b_la = run_backtest(pd.DataFrame(w_la, index=mk.sessions, columns=mk.close.columns), rets, lag=1)
    out.append(
        {
            "step": "1. EX-POST LOOK-AHEAD: two-sided sosfiltfilt (diagnostic only — forbidden in production)",
            "sharpe": _sharpe(b_la["gross_return"]),
            "cagr": _cagr(b_la["gross_return"]),
            "lookahead": True,
        }
    )

    stages = (
        (
            "2. Causal EMA(40) baseline (no entropy, no CUSUM, no MST, sample cov)",
            {
                "use_kalman": False,
                "use_entropy": False,
                "use_cusum": False,
                "use_rmt": False,
                "use_laplacian": False,
            },
        ),
        (
            "3. Causal 1D Kalman trend (velocity z-score, sample cov)",
            {
                "use_kalman": True,
                "use_entropy": False,
                "use_cusum": False,
                "use_rmt": False,
                "use_laplacian": False,
            },
        ),
        (
            "4. + Welch spectral-entropy gate & CUSUM structural-break brake",
            {
                "use_kalman": True,
                "use_entropy": True,
                "use_cusum": True,
                "use_rmt": False,
                "use_laplacian": False,
            },
        ),
        (
            "5. + Mantegna MST Graph-Laplacian & Marchenko-Pastur RMT (hardened)",
            {
                "use_kalman": True,
                "use_entropy": True,
                "use_cusum": True,
                "use_rmt": True,
                "use_laplacian": True,
            },
        ),
    )
    for label, flags in stages:
        w, _ = _compute_path(mk, p, sel_per_day=sel_per_day, **flags)
        b = run_backtest(w, rets, lag=1)
        out.append(
            {
                "step": label,
                "sharpe": _sharpe(b["gross_return"]),
                "cagr": _cagr(b["gross_return"]),
                "lookahead": False,
            }
        )
    return out


def run(
    ohlcv: PointInTimeView,
    universe: PointInTimeView,
    rates: PointInTimeView | None = None,
    params: dict[str, Any] | None = None,
    cancelled=lambda: False,
    with_grid: bool = True,
    with_waterfall: bool = True,
) -> dict[str, Any]:
    del cancelled
    p = {**DEFAULTS, **(params or {})}
    mk = load_market(ohlcv, universe, rates, index_id_req=str(p["index_id"]))
    sel_per_day = _select_liquid_universe(mk, top_n=int(p["top_n"]))

    configs = grid(p) if with_grid else [p]
    runs: dict[tuple[float, float], tuple[dict[str, Any], pd.DataFrame, dict[str, Any], pd.DataFrame]] = {}
    for cfg in configs:
        w, meta = _compute_path(mk, cfg, sel_per_day=sel_per_day)
        b = run_backtest(w, mk.pnl_ret, lag=1)
        runs[(float(cfg["kalman_q"]), float(cfg["laplacian_weight"]))] = (cfg, w, meta, b)

    research_scores = {
        key: _sharpe(b["gross_return"][b.index <= RESEARCH_END]) or float("-inf") for key, (_, _, _, b) in runs.items()
    }
    best_key = max(research_scores, key=lambda k: research_scores[k])
    cfg, w, meta, _ = runs[best_key]

    # Benchmark: causal equal-weight index members
    mem_prev = mk.members.shift(1, fill_value=False)
    bench = mk.pnl_ret.where(mem_prev).mean(axis=1).fillna(0.0)
    impact = SquareRootImpact(
        sigma=trailing_daily_vol(mk.close, bars_per_day=1).reindex(w.index),
        adv=trailing_adv(mk.close, mk.volume, bars_per_day=1).reindex(w.index),
    )
    book = run_backtest(w, mk.pnl_ret, lag=1, impact=impact, benchmark=bench)
    book_lag2 = run_backtest(w, mk.pnl_ret, lag=2)

    sr_lag1 = _sharpe(book["gross_return"])
    sr_lag2 = _sharpe(book_lag2["gross_return"])
    delay_ratio = float(sr_lag2 / sr_lag1) if sr_lag1 and abs(sr_lag1) > 1e-6 and sr_lag2 is not None else None

    # EMA(40) causal baseline turnover & group delay comparison
    w_ema, _ = _compute_path(
        mk,
        cfg,
        sel_per_day=sel_per_day,
        use_kalman=False,
        use_entropy=False,
        use_cusum=False,
        use_rmt=False,
        use_laplacian=False,
    )
    b_ema = run_backtest(w_ema, mk.pnl_ret, lag=1)
    to_dsp = float(book["turnover"].mean())
    to_ema = float(b_ema["turnover"].mean())
    to_ratio = float(to_dsp / to_ema) if to_ema > 1e-12 else None

    gd_kal = _effective_group_delay_kalman(float(cfg["kalman_q"]), float(cfg["kalman_r"]))
    gd_ema = _ema_group_delay(float(cfg["ema_bench_period"]))

    gross = book["gross_return"]
    holdout = gross[gross.index > RESEARCH_END]
    post_pub = gross[gross.index >= POST_PUB_START]

    diagnostics: dict[str, Any] = {
        "index_id_resolved": mk.index_id,
        "selected_kalman_q": float(cfg["kalman_q"]),
        "selected_laplacian_weight": float(cfg["laplacian_weight"]),
        "selection": "best gross Sharpe on research window (<= 2021-12-31) among 6-config grid",
        "research_sharpe": research_scores[best_key],
        "holdout_sharpe": _sharpe(holdout),
        "holdout_cagr": _cagr(holdout),
        "holdout_start": str(holdout.index[0]) if len(holdout) else None,
        "post_publication_sharpe": _sharpe(post_pub),
        "post_publication_cagr": _cagr(post_pub),
        "post_publication_n": len(post_pub),
        # Archetype KPIs (9)
        "effective_group_delay_bars": gd_kal,
        "ema_lag_reduction_bars": float(gd_ema - gd_kal),
        "mean_spectral_entropy": meta["mean_spectral_entropy"],
        "spectral_snr_db": meta["spectral_snr_db"],
        "turnover_ratio_vs_ema": to_ratio,
        "delay_test_sharpe_ratio": delay_ratio,
        "rmt_denoised_eig_pct": meta["rmt_denoised_eig_pct"],
        "mst_fiedler_lambda2": meta["mst_fiedler_lambda2"],
        "cusum_alarm_rate_ann": meta["cusum_alarm_rate_ann"],
        "ema_group_delay_bars": gd_ema,
        "lag2_sharpe": sr_lag2,
    }
    if with_waterfall:
        diagnostics["waterfall"] = filter_waterfall(mk, sel_per_day, cfg)
    trials = [{"params": c, "book": b} for (c, _, _, b) in runs.values()] if with_grid else []
    return {
        "book": book,
        "signals": weight_changes(w),
        "params": cfg,
        "trials": trials,
        "diagnostics": diagnostics,
    }
