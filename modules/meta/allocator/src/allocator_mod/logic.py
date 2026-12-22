"""allocator (S4) - causal multi-strategy risk-parity & HRP meta-allocator.

Pure, container-free logic operating strictly on :class:`qsp_core.bitemporal.PointInTimeView` inputs:
* Daily strategy return panel from ``GET /v1/datasets/strategy.returns?as_of=...``
* Risk-free rate series from ``macro.us.rates`` (``DTB3`` / ``TBILL13W``, divided by 365)

Implements three risk-based allocation schemes from :mod:`qsp_core.portfolio`:
* ``inv_vol``: inverse volatility with water-filling simplex cap
* ``erc``: Equal Risk Contribution (Spinu 2013 convex log-barrier L-BFGS-B + bounded SLSQP fallback)
* ``hrp``: Hierarchical Risk Parity (Lopez de Prado 2016 single-linkage + recursive bisection)

Look-through accounting:
* ``W_held[t] = W[t - lag]`` (``lag >= 1``)
* ``gross_return[t] = sum_k W_held[t, k] * r_gross[t, k]``
* ``turnover[t] = sum_k W_held[t, k] * tau[t, k] + sum_k |dW_held[t, k]|``
* ``impact_unit[t] = sum_k |W_held[t, k]|**1.5 * u[t, k]``
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from qsp_core.bitemporal import PointInTimeView
from qsp_core.portfolio import (
    Allocation,
    diversification_ratio,
    effective_n,
    equal_risk_contribution,
    hierarchical_risk_parity,
    inverse_vol,
    ledoit_wolf,
    rc_dispersion,
    risk_contributions,
    sample_cov,
)
from qsp_core.trials import config_id

CALENDAR_DAYS = 365.0

DEFAULTS: dict[str, Any] = {
    "method": "erc",
    "cov_days": 126,
    "min_obs": 60,
    "base_cost_bps": 10.0,
    "viability_gate": True,
    "min_trailing_sharpe": 0.0,
    "max_constituent_turnover_ann": 120.0,
    "max_weight": 0.65,
    "shrink_cov": True,
    "calendar_policy": "union_ffill",
    "mode": "hardened",
    "lag": 1,
}

GRID: dict[str, list[Any]] = {
    "method": ["inv_vol", "erc", "hrp"],
    "cov_days": [63, 126],
}


def grid_configs(grid: dict[str, list[Any]] | None = None) -> dict[str, dict[str, Any]]:
    g = GRID if grid is None else grid
    keys = list(g)
    out: dict[str, dict[str, Any]] = {}
    for vals in itertools.product(*(g[k] for k in keys)):
        cfg = dict(zip(keys, vals, strict=True))
        out[config_id(cfg)] = cfg
    return out


def _day_bucket(ts: pd.Series) -> pd.Series:
    return (pd.to_datetime(ts, utc=True) - pd.Timedelta(microseconds=1)).dt.floor("1D")


def _extract_frame(
    df: pd.DataFrame,
    symbols: list[str] | None,
    buckets: pd.DatetimeIndex | None,
    calendar_policy: str,
) -> tuple[pd.DatetimeIndex, list[str], dict[str, np.ndarray], pd.Series | None]:
    if df.empty:
        return pd.DatetimeIndex([], tz="UTC"), [], {}, None

    work = df.copy()
    work["event_time"] = pd.to_datetime(work["event_time"], utc=True)
    work["knowledge_time"] = pd.to_datetime(work["knowledge_time"], utc=True)
    work["bucket"] = _day_bucket(work["event_time"])
    if "impact_unit" not in work.columns:
        work["impact_unit"] = 0.0
    work["impact_unit"] = pd.to_numeric(work["impact_unit"], errors="coerce").fillna(0.0)
    work["gross_return"] = pd.to_numeric(work["gross_return"], errors="coerce").fillna(0.0)
    work["turnover"] = pd.to_numeric(work["turnover"], errors="coerce").fillna(0.0)

    grouped = (
        work.groupby(["bucket", "symbol"], sort=True)
        .agg(
            gross_return=("gross_return", "sum"),
            turnover=("turnover", "sum"),
            impact_unit=("impact_unit", "sum"),
            ts=("event_time", "max"),
            kt=("knowledge_time", "max"),
        )
        .reset_index()
    )
    syms = symbols if symbols is not None else sorted(str(s) for s in grouped["symbol"].unique())
    if not syms:
        return pd.DatetimeIndex([], tz="UTC"), [], {}, None

    gross = grouped.pivot(index="bucket", columns="symbol", values="gross_return").reindex(columns=syms)
    turn = grouped.pivot(index="bucket", columns="symbol", values="turnover").reindex(columns=syms)
    imp = grouped.pivot(index="bucket", columns="symbol", values="impact_unit").reindex(columns=syms)
    kt = grouped.pivot(index="bucket", columns="symbol", values="kt").reindex(columns=syms)
    ts_max = grouped.groupby("bucket", sort=True)["ts"].max()

    if buckets is not None:
        gross = gross.reindex(index=buckets)
        turn = turn.reindex(index=buckets)
        imp = imp.reindex(index=buckets)
        kt = kt.reindex(index=buckets)
        ts_max = ts_max.reindex(index=buckets)
    elif calendar_policy == "intersection":
        keep = gross.notna().all(axis=1)
        gross = gross.loc[keep]
        turn = turn.loc[keep]
        imp = imp.loc[keep]
        kt = kt.loc[keep]
        ts_max = ts_max.loc[keep]

    if gross.empty:
        return pd.DatetimeIndex([], tz="UTC"), syms, {}, None

    gross = gross.fillna(0.0)
    turn = turn.fillna(0.0)
    imp = imp.fillna(0.0)
    kt_ns = np.full(kt.shape, np.iinfo(np.int64).min, dtype=np.int64)
    for j, col in enumerate(syms):
        s_kt = pd.to_datetime(kt[col], utc=True).dt.as_unit("ns")
        valid = s_kt.notna().to_numpy()
        if np.any(valid):
            kt_ns[valid, j] = s_kt.loc[valid].astype("int64").to_numpy()

    return (
        pd.DatetimeIndex(gross.index, tz="UTC"),
        syms,
        {
            "gross": gross.to_numpy(dtype=float),
            "turnover": turn.to_numpy(dtype=float),
            "impact": imp.to_numpy(dtype=float),
            "kt_ns": kt_ns,
        },
        ts_max,
    )


def _extract_panel(view: PointInTimeView, calendar_policy: str = "union_ffill") -> tuple[pd.DatetimeIndex, dict]:
    """Build causal ``first_release`` signal matrices and ``latest`` P&L marking matrices."""
    first_df = view.first_release()
    if first_df.empty:
        return pd.DatetimeIndex([], tz="UTC"), {}

    buckets, symbols, sig, ts_max = _extract_frame(first_df, None, None, calendar_policy)
    if not symbols or ts_max is None or len(buckets) == 0:
        return pd.DatetimeIndex([], tz="UTC"), {}

    _, _, mark, _ = _extract_frame(view.latest(), symbols, buckets, calendar_policy)
    if not mark:
        mark = sig

    idx = pd.DatetimeIndex(pd.to_datetime(ts_max.reindex(buckets), utc=True)).rename("ts")
    return idx, {
        "symbols": symbols,
        "buckets": buckets,
        "gross_sig": sig["gross"],
        "turnover_sig": sig["turnover"],
        "kt_sig_ns": sig["kt_ns"],
        "gross_mark": mark["gross"],
        "turnover_mark": mark["turnover"],
        "impact_mark": mark["impact"],
    }


def _align_rf(rates_view: PointInTimeView | None, decision_idx: pd.DatetimeIndex) -> np.ndarray:
    """Align daily risk-free rate (annualised decimal / 365) strictly by ``knowledge_time <= decision_ts``.

    Reads ``rates_view.first_release()`` so restated rates never leak backwards and observations whose
    publication lag (``knowledge_time``) exceeds the decision timestamp are invisible at that bar.
    """
    n = len(decision_idx)
    if n == 0 or rates_view is None:
        return np.zeros(n, dtype=float)
    raw = rates_view.first_release()
    if raw.empty:
        return np.zeros(n, dtype=float)
    df = raw[raw["symbol"].isin(["DTB3", "TBILL13W"])].copy()
    if df.empty:
        return np.zeros(n, dtype=float)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["knowledge_time"] = pd.to_datetime(df["knowledge_time"], utc=True)
    df["_pref"] = (df["symbol"] == "DTB3").astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    if df.empty:
        return np.zeros(n, dtype=float)

    ev_ns = df["event_time"].dt.as_unit("ns").astype("int64").to_numpy()
    kt_ns = df["knowledge_time"].dt.as_unit("ns").astype("int64").to_numpy()
    pref = df["_pref"].to_numpy(dtype=np.int64)
    vals = df["value"].to_numpy(dtype=float) / CALENDAR_DAYS

    # Process decisions in chronological order while adding newly known rows incrementally
    dec_ns_all = decision_idx.as_unit("ns").astype("int64").to_numpy()
    order_dec = np.argsort(dec_ns_all)
    order_kt = np.argsort(kt_ns, kind="stable")

    out = np.zeros(n, dtype=float)
    ptr = 0
    best_ev = np.iinfo(np.int64).min
    best_pref = -1
    best_kt = np.iinfo(np.int64).min
    best_val = 0.0
    m = len(order_kt)

    for di in order_dec:
        t_ns = dec_ns_all[di]
        while ptr < m and kt_ns[order_kt[ptr]] <= t_ns:
            ri = order_kt[ptr]
            if ev_ns[ri] <= t_ns:
                key_new = (ev_ns[ri], pref[ri], kt_ns[ri])
                key_cur = (best_ev, best_pref, best_kt)
                if key_new >= key_cur:
                    best_ev, best_pref, best_kt = key_new
                    best_val = float(vals[ri])
            ptr += 1
        out[di] = best_val
    return out


def _solve_weights(method: str, cov: np.ndarray, upper: float) -> Allocation:
    if method == "inv_vol":
        return inverse_vol(cov, upper=upper)
    if method == "hrp":
        return hierarchical_risk_parity(cov, upper=upper)
    return equal_risk_contribution(cov, upper=upper)


def _ann_sharpe(x: np.ndarray) -> float:
    if x.size < 2 or not np.any(np.isfinite(x)):
        return float("nan")
    s = float(np.std(x, ddof=1))
    if not math.isfinite(s) or s <= 1e-12:
        return 0.0
    return float(np.mean(x) / s * math.sqrt(CALENDAR_DAYS))


def _metrics(net_r: np.ndarray, rf: np.ndarray, turnover: np.ndarray, cost_bps: float) -> dict[str, float]:
    n = net_r.size
    if n < 2:
        return {"sharpe": 0.0, "cagr": 0.0, "max_drawdown": 0.0, "turnover_ann": 0.0, "cost_drag_bps": 0.0}
    excess = net_r - rf
    sr = _ann_sharpe(excess)
    eq = np.cumprod(np.maximum(1.0 + net_r, 1e-9))
    years = n / CALENDAR_DAYS
    cagr = float(eq[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0))
    turn_ann = float(np.mean(turnover) * CALENDAR_DAYS)
    cost_drag = float(np.mean(turnover) * cost_bps)
    return {
        "sharpe": sr if math.isfinite(sr) else 0.0,
        "cagr": cagr if math.isfinite(cagr) else 0.0,
        "max_drawdown": mdd if math.isfinite(mdd) else 0.0,
        "turnover_ann": turn_ann if math.isfinite(turn_ann) else 0.0,
        "cost_drag_bps": cost_drag if math.isfinite(cost_drag) else 0.0,
    }


def _avg_pairwise_corr(x: np.ndarray) -> float | None:
    if x.shape[0] < 3 or x.shape[1] < 2:
        return None
    stds = np.std(x, axis=0, ddof=1)
    valid = stds > 1e-12
    if int(valid.sum()) < 2:
        return None
    corr = np.corrcoef(x[:, valid], rowvar=False)
    m = corr.shape[0]
    tri = corr[np.triu_indices(m, k=1)]
    tri = tri[np.isfinite(tri)]
    return float(np.mean(tri)) if tri.size else None


def _simulate_allocation(
    gross_sig: np.ndarray,
    turn_sig: np.ndarray,
    rf: np.ndarray,
    *,
    gross_mark: np.ndarray | None = None,
    turn_mark: np.ndarray | None = None,
    imp_mark: np.ndarray | None = None,
    kt_sig_ns: np.ndarray | None = None,
    decision_ns: np.ndarray | None = None,
    method: str,
    cov_days: int,
    min_obs: int,
    base_cost_bps: float,
    viability_gate: bool,
    min_trailing_sharpe: float,
    max_weight: float,
    shrink_cov: bool,
    lag: int,
    max_constituent_turnover_ann: float = 120.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    g_mark = gross_sig if gross_mark is None else gross_mark
    t_mark = turn_sig if turn_mark is None else turn_mark
    i_mark = np.zeros_like(gross_sig) if imp_mark is None else imp_mark
    t_len, k_len = gross_sig.shape
    w_target = np.zeros((t_len, k_len), dtype=float)
    r_net_base = gross_sig - (base_cost_bps / 1e4) * turn_sig - rf[:, None]

    eff_ns: list[float] = []
    drs: list[float] = []
    rc_disps: list[float] = []
    shrinks: list[float] = []
    last_rc = np.zeros(k_len, dtype=float)
    active_days = 0
    rebal_days = 0
    fallbacks = 0
    gate_candidates = 0
    turnover_gated_ever: set[int] = set()

    for t in range(t_len):
        if t + 1 < min_obs:
            continue
        start = max(0, t + 1 - cov_days)
        win = r_net_base[start : t + 1]
        win_to = turn_sig[start : t + 1]
        if kt_sig_ns is not None and decision_ns is not None:
            # Mask any delayed first-release entry not yet known at decision timestamp t
            unknown = kt_sig_ns[start : t + 1] > decision_ns[t]
            if np.any(unknown):
                win = np.where(unknown, 0.0, win)
                win_to = np.where(unknown, 0.0, win_to)
        if win.shape[0] < min_obs:
            continue

        gate_candidates += 1
        if viability_gate:
            means = np.mean(win, axis=0)
            stds = np.std(win, axis=0, ddof=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                srs = np.where(stds > 1e-12, means / stds * math.sqrt(CALENDAR_DAYS), -np.inf)
            ann_tos = np.mean(win_to, axis=0) * CALENDAR_DAYS
            active_idx = []
            for i in range(k_len):
                to_ok = float(ann_tos[i]) <= max_constituent_turnover_ann
                if not to_ok:
                    turnover_gated_ever.add(i)
                if math.isfinite(float(srs[i])) and float(srs[i]) > min_trailing_sharpe and to_ok:
                    active_idx.append(i)
        else:
            active_idx = list(range(k_len))

        if len(active_idx) < 2:
            # Stay flat in cash when fewer than 2 strategies pass the viability gate
            continue

        active_days += 1
        rebal_days += 1
        x_sub = win[:, active_idx]
        if shrink_cov:
            cov, alpha = ledoit_wolf(x_sub)
            shrinks.append(alpha)
        else:
            cov = sample_cov(x_sub)

        cap = min(float(max_weight), 1.0)
        alloc = _solve_weights(method, cov, upper=cap)
        if not alloc.ok:
            fallbacks += 1
        w_sub = alloc.weights
        w_target[t, active_idx] = w_sub

        eff_ns.append(effective_n(w_sub))
        dr = diversification_ratio(w_sub, cov)
        if math.isfinite(dr):
            drs.append(dr)
        rcd = rc_dispersion(w_sub, cov)
        if math.isfinite(rcd):
            rc_disps.append(rcd)
        last_rc[:] = 0.0
        last_rc[active_idx] = risk_contributions(w_sub, cov)

    # Strict causal lag >= 1: target weights computed at close of t take effect at t + lag
    w_held = np.zeros_like(w_target)
    if lag < t_len:
        w_held[lag:] = w_target[:-lag]

    dw = np.abs(np.diff(w_held, axis=0, prepend=np.zeros((1, k_len), dtype=float)))
    rebal_turn = dw.sum(axis=1)
    internal_turn = np.sum(np.abs(w_held) * t_mark, axis=1)
    total_turn = internal_turn + rebal_turn
    port_gross = np.sum(w_held * g_mark, axis=1)
    port_imp = np.sum(np.power(np.abs(w_held), 1.5) * i_mark, axis=1)

    stats = {
        "effective_n": float(np.mean(eff_ns)) if eff_ns else None,
        "diversification_ratio": float(np.mean(drs)) if drs else None,
        "rc_dispersion": float(np.mean(rc_disps)) if rc_disps else None,
        "mean_lw_shrinkage": float(np.mean(shrinks)) if shrinks else None,
        "allocator_turnover_ann": float(np.mean(rebal_turn) * CALENDAR_DAYS) if t_len else 0.0,
        "viability_gate_active_share": (float(active_days) / gate_candidates) if gate_candidates else 0.0,
        "optimizer_fallback_rate": (float(fallbacks) / rebal_days) if rebal_days else 0.0,
        "rebal_days": rebal_days,
        "fallbacks": fallbacks,
        "turnover_gated_indices": sorted(turnover_gated_ever),
        "last_rc": last_rc,
    }
    return w_target, w_held, port_gross, np.stack([total_turn, port_imp, rebal_turn], axis=1), stats


def _empty_result(n_constituents: int) -> dict[str, Any]:
    book = pd.DataFrame(
        columns=["ts", "gross_return", "turnover", "gross_exposure", "net_exposure", "impact_unit", "benchmark_return"]
    )
    signals = pd.DataFrame(columns=["ts", "symbol", "weight"])
    trials = pd.DataFrame(columns=["ts", "config_id", "gross_return", "turnover"])
    return {
        "book": book,
        "signals": signals,
        "trials": trials,
        "diagnostics": {
            "n_constituents": n_constituents,
            "constituents": [],
            "last_weights": {},
            "last_risk_contributions": {},
            "effective_n": None,
            "avg_pairwise_corr": None,
            "diversification_ratio": None,
            "rc_dispersion": None,
            "allocator_turnover_ann": 0.0,
            "viability_gate_active_share": 0.0,
            "optimizer_fallback_rate": 0.0,
            "sharpe_delta_vs_1n": None,
            "sharpe_delta_vs_best": None,
            "grid": {},
            "waterfall": [],
            "status": "insufficient_constituents",
        },
    }


def _build_waterfall(
    gross_sig: np.ndarray,
    turn_sig: np.ndarray,
    rf: np.ndarray,
    *,
    gross_mark: np.ndarray,
    turn_mark: np.ndarray,
    imp_mark: np.ndarray,
    kt_sig_ns: np.ndarray,
    decision_ns: np.ndarray,
    cov_days: int,
    min_obs: int,
    base_cost_bps: float,
    max_weight: float,
    lag: int,
    max_constituent_turnover_ann: float = 120.0,
) -> list[dict[str, Any]]:
    t_len, k_len = gross_mark.shape
    rows: list[dict[str, Any]] = []
    eval_slice = slice(min_obs, t_len)
    n_eval = max(0, int(t_len - min_obs))
    # Step 1: static equal-weight 1/N over the exact same post-warmup window [min_obs:]
    w_1n = np.full((t_len, k_len), 1.0 / k_len, dtype=float)
    dw_1n = np.abs(np.diff(w_1n, axis=0, prepend=np.zeros((1, k_len), dtype=float))).sum(axis=1)
    g_1n = np.sum(w_1n * gross_mark, axis=1)
    tau_1n = np.sum(np.abs(w_1n) * turn_mark, axis=1) + dw_1n
    net_1n = g_1n - (base_cost_bps / 1e4) * tau_1n
    m1 = _metrics(net_1n[eval_slice], rf[eval_slice], tau_1n[eval_slice], base_cost_bps)
    rows.append({"step": "tutorial_static_1n", "label": "Static 1/N Equal Weight", "n_obs": n_eval, **m1})

    steps = [
        ("causal_inv_vol_unshrunk", "Causal Inv-Vol (Unshrunk)", "inv_vol", False, False, 1.0),
        ("causal_inv_vol_lw", "Causal Inv-Vol + Ledoit-Wolf", "inv_vol", True, False, 1.0),
        ("causal_erc_capped", "Causal ERC + LW + Cap 65%", "erc", True, False, max_weight),
        ("hardened_erc_gated", "Hardened ERC + LW + Cap + Gate", "erc", True, True, max_weight),
    ]
    for step_id, label, meth, shrink, gate, cap in steps:
        _, _, pg, flows, _ = _simulate_allocation(
            gross_sig,
            turn_sig,
            rf,
            gross_mark=gross_mark,
            turn_mark=turn_mark,
            imp_mark=imp_mark,
            kt_sig_ns=kt_sig_ns,
            decision_ns=decision_ns,
            method=meth,
            cov_days=cov_days,
            min_obs=min_obs,
            base_cost_bps=base_cost_bps,
            viability_gate=gate,
            min_trailing_sharpe=0.0,
            max_weight=cap,
            shrink_cov=shrink,
            lag=lag,
            max_constituent_turnover_ann=max_constituent_turnover_ann,
        )
        tot_tau = flows[:, 0]
        net = pg - (base_cost_bps / 1e4) * tot_tau
        ms = _metrics(net[eval_slice], rf[eval_slice], tot_tau[eval_slice], base_cost_bps)
        rows.append({"step": step_id, "label": label, "n_obs": n_eval, **ms})
    return rows


def run(
    strategy_view: PointInTimeView,
    params: dict[str, Any] | None = None,
    *,
    rates_view: PointInTimeView | None = None,
    with_grid: bool = True,
    with_waterfall: bool = True,
    cancelled: Any = None,
) -> dict[str, Any]:
    """Run the multi-strategy risk-parity / HRP allocator strictly causally."""
    p = {**DEFAULTS, **(params or {})}
    mode = str(p["mode"])
    method = str(p["method"])
    cov_days = max(2, int(p["cov_days"]))
    min_obs = max(2, int(p["min_obs"]))
    base_cost_bps = float(p["base_cost_bps"])
    viability_gate = bool(p["viability_gate"])
    min_trailing_sharpe = float(p["min_trailing_sharpe"])
    max_constituent_turnover_ann = float(p.get("max_constituent_turnover_ann", 120.0))
    max_weight = float(p["max_weight"])
    shrink_cov = bool(p["shrink_cov"])
    lag = max(1, int(p["lag"]))
    calendar_policy = str(p["calendar_policy"])

    if mode == "tutorial":
        method = "inv_vol"
        viability_gate = False
        shrink_cov = False
        max_weight = 1.0

    idx, panel = _extract_panel(strategy_view, calendar_policy=calendar_policy)
    if not panel:
        return _empty_result(0)

    symbols: list[str] = panel["symbols"]
    k_len = len(symbols)
    if k_len < 2:
        return _empty_result(k_len)

    gross_sig: np.ndarray = panel["gross_sig"]
    turn_sig: np.ndarray = panel["turnover_sig"]
    kt_sig_ns: np.ndarray = panel["kt_sig_ns"]
    gross_mark: np.ndarray = panel["gross_mark"]
    turn_mark: np.ndarray = panel["turnover_mark"]
    imp_mark: np.ndarray = panel["impact_mark"]
    decision_ns = idx.as_unit("ns").astype("int64").to_numpy()
    rf = _align_rf(rates_view, idx)

    w_target, w_held, port_gross, flows, sim_stats = _simulate_allocation(
        gross_sig,
        turn_sig,
        rf,
        gross_mark=gross_mark,
        turn_mark=turn_mark,
        imp_mark=imp_mark,
        kt_sig_ns=kt_sig_ns,
        decision_ns=decision_ns,
        method=method,
        cov_days=cov_days,
        min_obs=min_obs,
        base_cost_bps=base_cost_bps,
        viability_gate=viability_gate,
        min_trailing_sharpe=min_trailing_sharpe,
        max_weight=max_weight,
        shrink_cov=shrink_cov,
        lag=lag,
        max_constituent_turnover_ann=max_constituent_turnover_ann,
    )
    total_turn = flows[:, 0]
    port_imp = flows[:, 1]
    bench_1n_gross = gross_mark.mean(axis=1)

    book = pd.DataFrame(
        {
            "ts": idx,
            "gross_return": port_gross,
            "turnover": total_turn,
            "gross_exposure": np.abs(w_held).sum(axis=1),
            "net_exposure": w_held.sum(axis=1),
            "impact_unit": port_imp,
            "benchmark_return": bench_1n_gross,
        }
    )

    sig_df = pd.DataFrame(w_target, index=idx, columns=symbols)
    sig_long = sig_df.reset_index().melt(id_vars="ts", var_name="symbol", value_name="weight")
    sig_long = sig_long.sort_values(["ts", "symbol"]).reset_index(drop=True)

    # Apples-to-apples benchmark comparison on common post-warmup window [eval_start:]
    eval_start = min(min_obs, max(0, len(idx) - 2))
    r_net_alloc = port_gross[eval_start:] - (base_cost_bps / 1e4) * total_turn[eval_start:] - rf[eval_start:]
    sr_alloc = _ann_sharpe(r_net_alloc)

    w_1n = np.full((len(idx), k_len), 1.0 / k_len, dtype=float)
    dw_1n = np.abs(np.diff(w_1n, axis=0, prepend=np.zeros((1, k_len), dtype=float))).sum(axis=1)
    tau_1n = np.sum(np.abs(w_1n) * turn_mark, axis=1) + dw_1n
    r_net_1n = bench_1n_gross[eval_start:] - (base_cost_bps / 1e4) * tau_1n[eval_start:] - rf[eval_start:]
    sr_1n = _ann_sharpe(r_net_1n)

    indiv_srs = []
    for k in range(k_len):
        rk = gross_mark[eval_start:, k] - (base_cost_bps / 1e4) * turn_mark[eval_start:, k] - rf[eval_start:]
        indiv_srs.append(_ann_sharpe(rk))
    finite_indiv = [s for s in indiv_srs if math.isfinite(s)]
    best_sr = max(finite_indiv) if finite_indiv else float("nan")

    avg_corr = _avg_pairwise_corr(
        gross_mark[eval_start:] - (base_cost_bps / 1e4) * turn_mark[eval_start:] - rf[eval_start:, None]
    )

    last_weights = {sym: float(w_target[-1, i]) for i, sym in enumerate(symbols)} if len(idx) else {}
    grid = grid_configs()
    trial_frames: list[pd.DataFrame] = []
    if with_grid:
        for cid, cfg in grid.items():
            if cancelled is not None and cancelled():
                break
            _, _, tg, tflows, _ = _simulate_allocation(
                gross_sig,
                turn_sig,
                rf,
                gross_mark=gross_mark,
                turn_mark=turn_mark,
                imp_mark=imp_mark,
                kt_sig_ns=kt_sig_ns,
                decision_ns=decision_ns,
                method=str(cfg["method"]),
                cov_days=int(cfg["cov_days"]),
                min_obs=min_obs,
                base_cost_bps=base_cost_bps,
                viability_gate=viability_gate,
                min_trailing_sharpe=min_trailing_sharpe,
                max_weight=max_weight,
                shrink_cov=shrink_cov,
                lag=lag,
                max_constituent_turnover_ann=max_constituent_turnover_ann,
            )
            trial_frames.append(
                pd.DataFrame({"ts": idx, "config_id": cid, "gross_return": tg, "turnover": tflows[:, 0]})
            )
    trials = (
        pd.concat(trial_frames, ignore_index=True)
        if trial_frames
        else pd.DataFrame(columns=["ts", "config_id", "gross_return", "turnover"])
    )

    waterfall = (
        _build_waterfall(
            gross_sig,
            turn_sig,
            rf,
            gross_mark=gross_mark,
            turn_mark=turn_mark,
            imp_mark=imp_mark,
            kt_sig_ns=kt_sig_ns,
            decision_ns=decision_ns,
            cov_days=cov_days,
            min_obs=min_obs,
            base_cost_bps=base_cost_bps,
            max_weight=max_weight,
            lag=lag,
            max_constituent_turnover_ann=max_constituent_turnover_ann,
        )
        if with_waterfall
        else []
    )

    last_rc_arr = sim_stats.pop("last_rc", None)
    to_gated_idx = sim_stats.pop("turnover_gated_indices", [])
    turnover_gated_sleeves = [symbols[i] for i in to_gated_idx if 0 <= i < len(symbols)]
    last_risk_contributions = (
        {sym: float(last_rc_arr[i]) for i, sym in enumerate(symbols)} if last_rc_arr is not None else {}
    )
    diagnostics: dict[str, Any] = {
        "n_constituents": k_len,
        "constituents": symbols,
        "last_weights": last_weights,
        "last_risk_contributions": last_risk_contributions,
        "avg_pairwise_corr": avg_corr,
        "sharpe_net_base": sr_alloc if math.isfinite(sr_alloc) else None,
        "sharpe_1n_net_base": sr_1n if math.isfinite(sr_1n) else None,
        "sharpe_best_net_base": best_sr if math.isfinite(best_sr) else None,
        "sharpe_delta_vs_1n": (sr_alloc - sr_1n) if (math.isfinite(sr_alloc) and math.isfinite(sr_1n)) else None,
        "sharpe_delta_vs_best": (sr_alloc - best_sr) if (math.isfinite(sr_alloc) and math.isfinite(best_sr)) else None,
        "constituent_sharpes_net_base": {
            sym: (float(s) if math.isfinite(s) else None) for sym, s in zip(symbols, indiv_srs, strict=True)
        },
        "eval_window_days": int(len(idx) - eval_start),
        "method": method,
        "cov_days": cov_days,
        "min_obs": min_obs,
        "base_cost_bps": base_cost_bps,
        "viability_gate": viability_gate,
        "max_constituent_turnover_ann": max_constituent_turnover_ann,
        "turnover_gated_sleeves": turnover_gated_sleeves,
        "max_weight": max_weight,
        "shrink_cov": shrink_cov,
        "calendar_policy": calendar_policy,
        "mode": mode,
        "grid": grid,
        "waterfall": waterfall,
        **sim_stats,
    }
    return {"book": book, "signals": sig_long, "trials": trials, "diagnostics": diagnostics}
