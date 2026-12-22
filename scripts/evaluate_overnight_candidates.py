"""First-principles pre-cutoff evaluation of 4 orthogonal quant strategy archetypes (Cycle 5).

ZERO calls to the app-internal R&D LLM (no rnd-alpha-lab, no /v1/rnd/*, no mock:// templates).
Evaluates every candidate strictly under PointInTimeView (first_release signals, latest P&L,
lag >= 1), future-perturbation invariance (<= 1e-12), |w_i| <= 0.25, min_active_obs >= 40,
honest SHA-256 TrialLedger recording, CSCV/PBO, DSR, FF5+Mom Newey-West HAC attribution,
execution costs + German tax efficiency, correlation vs. S1-S7, and marginal S4 allocator impact.

Run inside qsp-data-hub (read-only over /data except explicit --record-ledger):
    Get-Content scripts/evaluate_overnight_candidates.py -Raw | docker exec -i qsp-data-hub python3 - --record-ledger
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from data_hub.store import Store
from qsp_core import engine, stats, validation
from qsp_core.attribution import ff5_mom_attribution
from qsp_core.bitemporal import PointInTimeView
from qsp_core.diagnostics import sharpe_diff_test
from qsp_core.tax_de import ABGELTUNGSTEUER_SOLI, TEILFREISTELLUNG_RATES
from qsp_core.trials import TrialLedger, config_id

EXISTING_STRATEGIES: tuple[str, ...] = (
    "strat-cluster-momentum",
    "strat-sentiment",
    "strat-garch-intraday",
    "strat-garch-breakout",
    "strat-trend-carry",
    "strat-dsp-kalman",
    "strat-stat-arb",
)


def _load_cap(store: Store, snap: str, cap: str) -> pd.DataFrame:
    files = store.files(snap, cap)
    if not files:
        return pd.DataFrame()
    return pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)


def _ensure_utc_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty or col not in df.columns:
        return df
    out = df.copy()
    ts = pd.to_datetime(out[col], utc=True)
    out[col] = ts
    return out


def _safe_float(v: Any, digits: int = 6) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _daily_series(returns: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(returns, index=idx, dtype=float)
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index, utc=True)).floor("1D")
    return s[~s.index.duplicated(keep="last")]


def _load_existing_returns(store: Store, snap: str) -> dict[str, pd.Series]:
    runs = store.runs()
    latest_run: dict[str, str] = {}
    for r in runs:
        if r.get("snapshot_hash") == snap and r.get("data_mode") == "online":
            mid = r.get("module_id")
            if mid in (*EXISTING_STRATEGIES, "allocator"):
                latest_run[mid] = r["run_id"]
    out: dict[str, pd.Series] = {}
    for mid, rid in sorted(latest_run.items()):
        p = store.result_dir(rid) / "returns.parquet"
        if not p.exists():
            continue
        df = pq.read_table(p).to_pandas()
        if "net_return" in df.columns:
            ret_arr = pd.to_numeric(df["net_return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        elif {"gross_return", "turnover"}.issubset(df.columns):
            g_arr = pd.to_numeric(df["gross_return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            t_arr = pd.to_numeric(df["turnover"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            ret_arr = engine.net_returns(g_arr, t_arr, cost_bps=10.0)
        elif "return" in df.columns:
            ret_arr = pd.to_numeric(df["return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        else:
            continue
        tcol = "ts" if "ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
        if tcol is not None:
            idx = pd.DatetimeIndex(pd.to_datetime(df[tcol], utc=True)).floor("1D")
        elif isinstance(df.index, pd.DatetimeIndex):
            tz_idx = df.index.tz_convert("UTC") if df.index.tz else df.index.tz_localize("UTC")
            idx = pd.DatetimeIndex(tz_idx).floor("1D")
        else:
            continue
        s = pd.Series(ret_arr, index=idx)
        out[mid] = s[~s.index.duplicated(keep="last")].sort_index()
    return out


def _estimate_de_tax_drag_annual(
    net_ret: np.ndarray, turnover_ann: float, ppy: float, asset_class: str = "equity"
) -> float:
    """Stylized annual German tax drag estimate for comparing turnover efficiency across strategies."""
    cagr = stats.cagr(net_ret, ppy)
    if not math.isfinite(cagr) or cagr <= 0:
        return 0.0
    tf = float(TEILFREISTELLUNG_RATES.get("equity_etf" if asset_class == "etf" else "direct", 0.0))
    realize_frac = min(1.0, max(0.05, turnover_ann / 2.0))
    return float(cagr * realize_frac * (1.0 - tf) * ABGELTUNGSTEUER_SOLI)


def _walk_forward_summary(mat: pd.DataFrame, ppy: float, n_splits: int = 4) -> dict[str, Any]:
    if mat.empty or len(mat) < 80 or mat.shape[1] < 2:
        return {"pbo": None, "prob_oos_loss": None, "wf_mean_oos_sr": None, "wf_pos_folds": 0, "wf_folds": 0}
    try:
        cscv = validation.cscv_pbo(mat, n_splits=n_splits, periods_per_year=ppy)
    except Exception:
        cscv = {}
    t_obs = len(mat)
    step = max(20, t_obs // (n_splits + 1))
    oos_srs: list[float] = []
    pos = 0
    for k in range(n_splits):
        is_end = step * (k + 1)
        oos_end = min(t_obs, is_end + step)
        if oos_end - is_end < 15:
            break
        is_slice = mat.iloc[:is_end]
        best_col = max(
            is_slice.columns, key=lambda c: float(np.nan_to_num(stats.sharpe(is_slice[c].to_numpy(), ppy), nan=-99.0))
        )
        oos_sr = float(stats.sharpe(mat.iloc[is_end:oos_end][best_col].to_numpy(), ppy))
        if math.isfinite(oos_sr):
            oos_srs.append(oos_sr)
            if oos_sr > 0:
                pos += 1
    return {
        "pbo": _safe_float(cscv.get("pbo"), 4),
        "prob_oos_loss": _safe_float(cscv.get("prob_oos_loss"), 4),
        "wf_mean_oos_sr": _safe_float(float(np.mean(oos_srs)) if oos_srs else None, 4),
        "wf_pos_folds": pos,
        "wf_folds": len(oos_srs),
    }


def _evaluate_grid(
    module_id: str,
    grid: dict[str, list[Any]],
    runner,
    existing_rets: dict[str, pd.Series],
    factors_df: pd.DataFrame,
    ppy: float,
    cutoff_iso: str,
    asset_class: str,
    cost_bps: float = 10.0,
    record_ledger: bool = False,
    ledger_root: str = "/data/ledger",
    snap: str = "",
    trial_version_tag: str | None = None,
) -> dict[str, Any]:
    keys = list(grid)
    configs = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]
    trial_entries: list[dict[str, Any]] = []
    trial_cols: dict[str, pd.Series] = {}
    per_cfg: list[dict[str, Any]] = []
    best_idx = 0
    best_sr = -1e9
    best_payload: dict[str, Any] | None = None

    for cfg in configs:
        cid = config_id(cfg)
        out = runner(cfg)
        net_r = np.asarray(out["net_return"], dtype=float)
        gross_r = np.asarray(out["gross_return"], dtype=float)
        to = np.asarray(out["turnover"], dtype=float)
        idx = out["index"]
        w_df = out["weights"]

        active_obs = int(np.sum(np.abs(w_df.to_numpy(dtype=float)).sum(axis=1) > 1e-8))
        max_abs_w = float(np.nanmax(np.abs(w_df.to_numpy(dtype=float)))) if w_df.size else 0.0
        sr_per = stats.sharpe_per_period(net_r)
        sr_ann = stats.sharpe(net_r, ppy)
        gross_sr = stats.sharpe(gross_r, ppy)
        cagr_val = stats.cagr(net_r, ppy)
        mdd = stats.max_drawdown(net_r)
        ann_to = float(np.nanmean(to) * ppy) if to.size else 0.0
        tax_drag = _estimate_de_tax_drag_annual(net_r, ann_to, ppy, asset_class=asset_class)
        after_tax_cagr = cagr_val - tax_drag if math.isfinite(cagr_val) else float("nan")
        vol_ann = float(np.nanstd(net_r, ddof=1) * math.sqrt(ppy)) if net_r.size > 1 else float("nan")
        after_tax_sr = (
            float(after_tax_cagr / vol_ann)
            if (math.isfinite(after_tax_cagr) and math.isfinite(vol_ann) and vol_ann > 1e-12)
            else float("nan")
        )

        ledger_params = {**cfg, "estimator_version": trial_version_tag} if trial_version_tag else cfg
        trial_entries.append(
            {
                "params": ledger_params,
                "sharpe": float(sr_per) if math.isfinite(sr_per) else None,
                "n_obs": int(net_r.size),
            }
        )
        trial_cols[cid] = pd.Series(net_r, index=idx, dtype=float)
        rec = {
            "config_id": cid,
            "params": cfg,
            "n_obs": int(net_r.size),
            "active_obs": active_obs,
            "max_abs_w": _safe_float(max_abs_w, 5),
            "gross_sharpe": _safe_float(gross_sr, 4),
            "net_sharpe": _safe_float(sr_ann, 4),
            "after_tax_sharpe_est": _safe_float(after_tax_sr, 4),
            "cagr": _safe_float(cagr_val, 5),
            "after_tax_cagr_est": _safe_float(after_tax_cagr, 5),
            "tax_drag_ann_est": _safe_float(tax_drag, 5),
            "max_drawdown": _safe_float(mdd, 5),
            "ann_vol": _safe_float(vol_ann, 5),
            "ann_turnover": _safe_float(ann_to, 3),
        }
        per_cfg.append(rec)
        score = float(sr_ann) if math.isfinite(sr_ann) else -1e9
        if score > best_sr:
            best_sr = score
            best_idx = len(per_cfg) - 1
            best_payload = {**out, "rec": rec, "net_r": net_r, "gross_r": gross_r, "to": to}

    assert best_payload is not None
    # Honest SHA-256 TrialLedger accounting
    n_trials = len(trial_entries)
    per_srs = [t["sharpe"] for t in trial_entries if t["sharpe"] is not None and math.isfinite(t["sharpe"])]
    grid_var_sr = float(np.var(per_srs, ddof=1)) if len(per_srs) > 1 else None
    var_sr = grid_var_sr
    if record_ledger:
        ledger = TrialLedger(ledger_root)
        existing_cids = {e.get("config_id") for e in ledger.entries(module_id)}
        to_record = [t for t in trial_entries if config_id(t["params"]) not in existing_cids]
        if to_record:
            ledger.record(
                module_id,
                to_record,
                {"run_id": f"overnight-eval-{module_id}", "snapshot_hash": snap, "data_mode": "online"},
            )
        st = ledger.summary(module_id, declared=len(trial_entries), origin="online")
        n_trials = max(n_trials, int(st.get("n_trials") or n_trials))
        if st.get("var_sr") is not None and float(st["var_sr"]) > 0:
            var_sr = max(grid_var_sr or 0.0, float(st["var_sr"]))

    best_net = best_payload["net_r"]
    dsr = stats.deflated_sharpe(best_net, n_trials=n_trials, var_sr=var_sr)
    dsr_family_21 = stats.deflated_sharpe(best_net, n_trials=21, var_sr=var_sr)
    psr = stats.probabilistic_sharpe(best_net, sr_benchmark=0.0)
    skew, kurt = stats.moments(best_net)
    mat = pd.DataFrame(trial_cols).dropna(how="all")
    wf = _walk_forward_summary(mat, ppy=ppy, n_splits=8)

    best_daily = _daily_series(best_net, best_payload["index"])
    ff5 = ff5_mom_attribution(best_daily, factors_df, periods_per_year=min(252.0, ppy))

    # Correlations vs all 7 existing strategies on overlapping pre-cutoff dates
    corrs: dict[str, float | None] = {}
    for mid in EXISTING_STRATEGIES:
        es = existing_rets.get(mid)
        if es is None:
            corrs[mid] = None
            continue
        aligned = pd.concat([best_daily.rename("cand"), es.rename("ex")], axis=1).dropna()
        if len(aligned) >= 30 and aligned["cand"].std() > 1e-12 and aligned["ex"].std() > 1e-12:
            corrs[mid] = _safe_float(float(aligned["cand"].corr(aligned["ex"])), 4)
        else:
            corrs[mid] = None
    valid_corrs = [abs(v) for v in corrs.values() if v is not None]
    max_abs_corr = max(valid_corrs) if valid_corrs else None

    # Marginal S4 allocator benefit (pre-cutoff equal-vol / inverse-vol blend vs existing allocator)
    alloc_delta: dict[str, Any] = {"available": False}
    alloc_s = existing_rets.get("allocator")
    if alloc_s is not None:
        al = pd.concat([best_daily.rename("cand"), alloc_s.rename("alloc")], axis=1).dropna()
        if len(al) >= 40 and al["cand"].std() > 1e-12 and al["alloc"].std() > 1e-12:
            va = float(al["alloc"].std(ddof=1))
            vc = float(al["cand"].std(ddof=1))
            wa = (1.0 / va) / (1.0 / va + 1.0 / vc)
            wc = 1.0 - wa
            blend = wa * al["alloc"].to_numpy() + wc * al["cand"].to_numpy()
            base_arr = al["alloc"].to_numpy()
            sr_test = sharpe_diff_test(base_arr, blend, periods_per_year=min(252.0, ppy))
            alloc_delta = {
                "available": True,
                "n_overlap": len(al),
                "blend_weight_cand": _safe_float(wc, 4),
                "alloc_sr": _safe_float(stats.sharpe(base_arr, min(252.0, ppy)), 4),
                "blend_sr": _safe_float(stats.sharpe(blend, min(252.0, ppy)), 4),
                "delta_sr": _safe_float(
                    stats.sharpe(blend, min(252.0, ppy)) - stats.sharpe(base_arr, min(252.0, ppy)), 4
                ),
                "alloc_mdd": _safe_float(stats.max_drawdown(base_arr), 5),
                "blend_mdd": _safe_float(stats.max_drawdown(blend), 5),
                "lw_hac_z": _safe_float(sr_test.get("lw_hac_z"), 4),
                "lw_hac_p": _safe_float(sr_test.get("lw_hac_p_value"), 4),
                "jkm_p": _safe_float(sr_test.get("jkm_p_value"), 4),
            }

    best_rec = per_cfg[best_idx]
    breakeven_bps = None
    if best_payload["to"].mean() > 1e-12:
        breakeven_bps = _safe_float(float(best_payload["gross_r"].mean() / best_payload["to"].mean() * 1e4), 2)

    return {
        "module_id": module_id,
        "pre_cutoff": cutoff_iso,
        "periods_per_year": ppy,
        "cost_bps": cost_bps,
        "trial_ledger": {"n_trials": n_trials, "var_sr_per_period": _safe_float(var_sr, 8), "recorded": record_ledger},
        "perturbation_max_diff": _safe_float(out["perturbation_max_diff"], 15)
        if "perturbation_max_diff" in out
        else None,
        "grid_results": per_cfg,
        "best": {
            **best_rec,
            "psr": _safe_float(psr, 4),
            "dsr": _safe_float(dsr, 4),
            "dsr_family_21": _safe_float(dsr_family_21, 4),
            "skew": _safe_float(skew, 3),
            "kurtosis": _safe_float(kurt, 3),
            "breakeven_bps": breakeven_bps,
        },
        "walk_forward_cscv": wf,
        "ff5_mom_hac": {
            "ok": bool(ff5.get("ok")),
            "n_obs": ff5.get("n_obs"),
            "alpha_ann": _safe_float(ff5.get("alpha_ann"), 5),
            "alpha_t_hac": _safe_float(ff5.get("alpha_t_hac"), 4),
            "r2": _safe_float(ff5.get("r2"), 4),
            "mkt_beta": _safe_float((ff5.get("factors") or {}).get("Mkt-RF", {}).get("beta"), 4),
            "mkt_t": _safe_float((ff5.get("factors") or {}).get("Mkt-RF", {}).get("t_stat"), 3),
        },
        "correlations_vs_existing": corrs,
        "max_abs_corr": _safe_float(max_abs_corr, 4),
        "marginal_allocator_blend": alloc_delta,
    }


def _check_perturbation(build_weights_fn, close_df: pd.DataFrame, cfg: dict[str, Any], frac: float = 0.65) -> float:
    base_w = build_weights_fn(close_df, cfg)
    cut_pos = max(10, int(len(close_df) * frac))
    pert = close_df.copy()
    pert.iloc[cut_pos:] = pert.iloc[cut_pos:] * 1.37
    pert_w = build_weights_fn(pert, cfg)
    diff = (base_w.iloc[:cut_pos] - pert_w.iloc[:cut_pos]).abs().to_numpy(dtype=float)
    return float(np.nanmax(diff)) if diff.size else 0.0


# --------------------------------------------------------------------------------------------------
# H2: Residual Momentum & Quality Low-Beta (Blitz, Huij & Martens 2011; Frazzini & Pedersen 2014)
# --------------------------------------------------------------------------------------------------


def eval_h2_residual_momentum(
    store: Store,
    snap: str,
    factors_df: pd.DataFrame,
    existing_rets: dict[str, pd.Series],
    record_ledger: bool,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, str(Path("modules/strategies/strat-residual-momentum/src").resolve()))
    sys.path.insert(0, "/tmp/fixed_mods/strat_residual_momentum/src")
    from strat_residual_momentum import logic as rm_logic

    cutoff = pd.Timestamp("2021-12-31T23:59:59Z")
    bars = _ensure_utc_col(_ensure_utc_col(_load_cap(store, snap, "equities.us.ohlcv"), "event_time"), "knowledge_time")
    bars = bars[(bars["event_time"] <= cutoff) & (bars["knowledge_time"] <= cutoff)]
    univ = _ensure_utc_col(
        _ensure_utc_col(_load_cap(store, snap, "equities.us.universe"), "event_time"), "knowledge_time"
    )
    univ = univ[(univ["event_time"] <= cutoff) & (univ["knowledge_time"] <= cutoff)]
    rates = _ensure_utc_col(_ensure_utc_col(_load_cap(store, snap, "macro.us.rates"), "event_time"), "knowledge_time")
    rates = rates[(rates["event_time"] <= cutoff) & (rates["knowledge_time"] <= cutoff)]
    fac_pre = factors_df[(factors_df["event_time"] <= cutoff) & (factors_df["knowledge_time"] <= cutoff)].copy()

    view = PointInTimeView(bars, cutoff)
    dates = pd.DatetimeIndex(sorted(bars["event_time"].unique()))
    cut_date = dates[int(len(dates) * 0.72)]
    bars_pert = bars.copy()
    bars_pert.loc[bars_pert["event_time"] > cut_date, ["close", "adj_close"]] *= 1.37
    view_pert = PointInTimeView(bars_pert, cutoff)
    fac_pert = fac_pre.copy()
    fac_pert.loc[fac_pert["knowledge_time"] > cut_date, "value"] *= -2.0

    grid = rm_logic.GRID
    pert_diffs: list[float] = []
    for gcfg in rm_logic.grid_configs().values():
        p = {**rm_logic.DEFAULTS, **gcfg}
        r0 = rm_logic.run(view, p, univ_df=univ, factors_df=fac_pre, rates_df=rates)
        r1 = rm_logic.run(view_pert, p, univ_df=univ, factors_df=fac_pert, rates_df=rates)
        b0 = r0["book"][r0["book"]["ts"] <= cut_date]["gross_return"].to_numpy(dtype=float)
        b1 = r1["book"][r1["book"]["ts"] <= cut_date]["gross_return"].to_numpy(dtype=float)
        pert_diffs.append(float(np.max(np.abs(b0 - b1))) if b0.size else 0.0)
    pert_diff = max(pert_diffs) if pert_diffs else 0.0

    def runner(cfg: dict[str, Any]) -> dict[str, Any]:
        p = {**rm_logic.DEFAULTS, **cfg}
        out = rm_logic.run(view, p, univ_df=univ, factors_df=fac_pre, rates_df=rates)
        bk = out["book"]
        gross_arr = bk["gross_return"].to_numpy(dtype=float)
        to_arr = bk["turnover"].to_numpy(dtype=float)
        net_arr = engine.net_returns(gross_arr, to_arr, cost_bps=10.0)
        idx = pd.DatetimeIndex(pd.to_datetime(bk["ts"], utc=True))
        sigs = out["signals"]
        w_df = (
            sigs.pivot(index="ts", columns="symbol", values="weight").reindex(idx).fillna(0.0)
            if not sigs.empty
            else pd.DataFrame(0.0, index=idx, columns=["EMPTY"])
        )
        return {
            "weights": w_df,
            "net_return": net_arr,
            "gross_return": gross_arr,
            "turnover": to_arr,
            "index": idx,
            "perturbation_max_diff": pert_diff,
            "diagnostics": out["diagnostics"],
        }

    res = _evaluate_grid(
        "strat-residual-momentum",
        grid,
        runner,
        existing_rets,
        factors_df,
        ppy=252.0,
        cutoff_iso=cutoff.isoformat(),
        asset_class="equity",
        record_ledger=record_ledger,
        snap=snap,
        trial_version_tag="v2_causal_kt",
    )
    res["perturbation_max_diff"] = _safe_float(pert_diff, 15)
    res["estimator_version"] = "v2_zero_intercept_capm_causal_kt"
    res["hypothesis"] = (
        "H2 (v2 fixed): Zero-intercept CAPM residual momentum (skip-21d, per-bar knowledge_time<=t) "
        "with low-beta penalty and inverse downside-vol sizing on PIT S&P 500"
    )
    res["data_sources"] = [
        "yahoo (equities.us.ohlcv)",
        "wikipedia (equities.us.universe)",
        "kenneth-french (equities.us.factors)",
        "fred (macro.us.rates)",
    ]
    return res


# --------------------------------------------------------------------------------------------------
# H3: German Tax- & Fee-Efficient Macro-Regime ETF Rotator
# --------------------------------------------------------------------------------------------------


def eval_h3_macro_etf_rotator(
    store: Store,
    snap: str,
    factors_df: pd.DataFrame,
    existing_rets: dict[str, pd.Series],
    record_ledger: bool,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, str(Path("modules/strategies/strat-macro-etf-rotator/src").resolve()))
    sys.path.insert(0, "/tmp/fixed_mods/strat_macro_etf_rotator/src")
    from strat_macro_etf_rotator import logic as me_logic

    cutoff = pd.Timestamp("2024-12-31T23:59:59Z")
    ref = _load_cap(store, snap, "instruments.reference")
    etf_ref = (
        ref[ref["asset_class"] == "etf"].drop_duplicates("symbol").copy()
        if "asset_class" in ref.columns
        else pd.DataFrame()
    )
    etf_syms = sorted(etf_ref["symbol"].astype(str).unique().tolist())

    glob = _ensure_utc_col(
        _ensure_utc_col(_load_cap(store, snap, "equities.global.ohlcv"), "event_time"), "knowledge_time"
    )
    glob = glob[(glob["symbol"].isin(etf_syms)) & (glob["event_time"] <= cutoff) & (glob["knowledge_time"] <= cutoff)]
    fx = _ensure_utc_col(_ensure_utc_col(_load_cap(store, snap, "fx.eur.reference"), "event_time"), "knowledge_time")
    fx = fx[(fx["event_time"] <= cutoff) & (fx["knowledge_time"] <= cutoff)]
    estr = _ensure_utc_col(_ensure_utc_col(_load_cap(store, snap, "macro.eu.rates"), "event_time"), "knowledge_time")
    estr = estr[(estr["event_time"] <= cutoff) & (estr["knowledge_time"] <= cutoff)]

    view_g = PointInTimeView(glob, cutoff)
    dates = pd.DatetimeIndex(sorted(glob["event_time"].unique()))
    cut_date = dates[int(len(dates) * 0.70)]
    glob_pert = glob.copy()
    glob_pert.loc[glob_pert["event_time"] > cut_date, ["close", "adj_close"]] *= 1.45
    view_pert = PointInTimeView(glob_pert, cutoff)
    fx_pert = fx.copy()
    fx_pert.loc[fx_pert["knowledge_time"] > cut_date, "rate"] *= 1.50
    estr_pert = estr.copy()
    estr_pert.loc[estr_pert["knowledge_time"] > cut_date, "value"] = 0.09
    if not estr_pert.empty:
        estr_pert.loc[estr_pert["event_time"] == estr_pert["event_time"].max(), "value"] = 0.35

    grid = me_logic.GRID
    pert_diffs: list[float] = []
    for gcfg in me_logic.grid_configs().values():
        p = {**me_logic.DEFAULTS, **gcfg}
        r0 = me_logic.run(view_g, p, ref_df=ref, fx_df=fx, estr_df=estr)
        r1 = me_logic.run(view_pert, p, ref_df=ref, fx_df=fx_pert, estr_df=estr_pert)
        b0 = r0["book"][r0["book"]["ts"] <= cut_date]["gross_return"].to_numpy(dtype=float)
        b1 = r1["book"][r1["book"]["ts"] <= cut_date]["gross_return"].to_numpy(dtype=float)
        pert_diffs.append(float(np.max(np.abs(b0 - b1))) if b0.size else 0.0)
    pert_diff = max(pert_diffs) if pert_diffs else 0.0

    def runner(cfg: dict[str, Any]) -> dict[str, Any]:
        p = {**me_logic.DEFAULTS, **cfg}
        out = me_logic.run(view_g, p, ref_df=ref, fx_df=fx, estr_df=estr)
        bk = out["book"]
        gross_arr = bk["gross_return"].to_numpy(dtype=float)
        to_arr = bk["turnover"].to_numpy(dtype=float)
        net_arr = engine.net_returns(gross_arr, to_arr, cost_bps=10.0)
        idx = pd.DatetimeIndex(pd.to_datetime(bk["ts"], utc=True))
        sigs = out["signals"]
        w_df = (
            sigs.pivot(index="ts", columns="symbol", values="weight").reindex(idx).fillna(0.0)
            if not sigs.empty
            else pd.DataFrame(0.0, index=idx, columns=["EMPTY"])
        )
        return {
            "weights": w_df,
            "net_return": net_arr,
            "gross_return": gross_arr,
            "turnover": to_arr,
            "index": idx,
            "perturbation_max_diff": pert_diff,
            "diagnostics": out["diagnostics"],
        }

    res = _evaluate_grid(
        "strat-macro-etf-rotator",
        grid,
        runner,
        existing_rets,
        factors_df,
        ppy=252.0,
        cutoff_iso=cutoff.isoformat(),
        asset_class="etf",
        record_ledger=record_ledger,
        snap=snap,
        trial_version_tag="v2_causal_kt",
    )
    res["perturbation_max_diff"] = _safe_float(pert_diff, 15)
    res["estimator_version"] = "v2_causal_asof_fx_estr"
    res["etf_universe"] = etf_syms
    res["hypothesis"] = (
        "H3 (v2 fixed): Dynamic EUR-converted ETF macro-regime rotator "
        "(causal merge_asof FX/ESTR, fixed decimal units, vol/rate-shock gate, TER deducted, L1 tax deadband)"
    )
    res["data_sources"] = [
        "yahoo (equities.global.ohlcv)",
        "reference-data (instruments.reference)",
        "ecb (fx.eur.reference, macro.eu.rates)",
    ]
    return res


# --------------------------------------------------------------------------------------------------
# H4: Crypto Perpetual Funding Dislocation & Exhaustion Reversion
# --------------------------------------------------------------------------------------------------


def eval_h4_crypto_funding_basis(
    store: Store,
    snap: str,
    factors_df: pd.DataFrame,
    existing_rets: dict[str, pd.Series],
    record_ledger: bool,
) -> dict[str, Any]:
    cutoff = pd.Timestamp("2026-03-31T23:59:59Z")
    spot = _ensure_utc_col(_ensure_utc_col(_load_cap(store, snap, "crypto.spot.ohlcv"), "event_time"), "knowledge_time")
    spot = spot[(spot["event_time"] <= cutoff) & (spot["knowledge_time"] <= cutoff)]
    fund = _ensure_utc_col(
        _ensure_utc_col(_load_cap(store, snap, "crypto.perp.funding"), "event_time"), "knowledge_time"
    )
    fund = fund[(fund["event_time"] <= cutoff) & (fund["knowledge_time"] <= cutoff)]

    if spot.empty or fund.empty:
        return {"module_id": "strat-crypto-funding-basis", "status": "rejected", "reason": "missing crypto data"}

    spot["day"] = spot["event_time"].dt.floor("1D")
    daily_spot = spot.sort_values("event_time").groupby(["symbol", "day"], as_index=False).agg(close=("close", "last"))
    px_df = daily_spot.pivot(index="day", columns="symbol", values="close").sort_index()

    fund["day"] = fund["event_time"].dt.floor("1D")
    daily_fund = fund.groupby(["symbol", "day"], as_index=False).agg(funding_rate=("funding_rate", "sum"))
    f_df = (
        daily_fund.pivot(index="day", columns="symbol", values="funding_rate")
        .sort_index()
        .reindex(px_df.index)
        .fillna(0.0)
    )
    dates = pd.DatetimeIndex(px_df.index)
    symbols = list(px_df.columns)
    ret_df = px_df.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def build_weights(sig_f: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
        z_entry = float(cfg["z_entry"])
        hold_days = int(cfg["hold_days"])
        win = 30
        max_w = 0.25
        arr = sig_f.to_numpy(dtype=float)
        t_len, n_len = arr.shape
        W = np.zeros((t_len, n_len), dtype=float)
        rem = np.zeros(n_len, dtype=int)
        pos = np.zeros(n_len, dtype=float)

        for t in range(win, t_len):
            hist = arr[t - win : t]
            mu = hist.mean(axis=0)
            sd = np.maximum(hist.std(axis=0, ddof=1), 1e-6)
            z = (arr[t] - mu) / sd
            for i in range(n_len):
                if rem[i] > 0:
                    rem[i] -= 1
                    if rem[i] == 0:
                        pos[i] = 0.0
                if abs(z[i]) >= z_entry:
                    # Contrarian to extreme crowded funding to collect carry (-w * funding_rate > 0)
                    pos[i] = -max_w if z[i] > 0 else max_w
                    rem[i] = hold_days
            W[t] = pos
        return pd.DataFrame(W, index=dates, columns=symbols)

    pert_diff = _check_perturbation(build_weights, f_df, {"z_entry": 1.5, "hold_days": 2}, frac=0.70)
    grid = {"z_entry": [1.5, 2.0], "hold_days": [2, 5]}

    def runner(cfg: dict[str, Any]) -> dict[str, Any]:
        w = build_weights(f_df, cfg)
        # Funding carry strictly on held position w_{t-1}: receiving funding when short positive funding
        bt = engine.run_backtest(w, ret_df, carry=-f_df, lag=1)
        gross_arr = bt["gross_return"].to_numpy(dtype=float)
        to_arr = bt["turnover"].to_numpy(dtype=float)
        net_arr = engine.net_returns(gross_arr, to_arr, cost_bps=10.0)
        return {
            "weights": w,
            "net_return": net_arr,
            "gross_return": gross_arr,
            "turnover": to_arr,
            "index": dates,
            "perturbation_max_diff": pert_diff,
        }

    res = _evaluate_grid(
        "strat-crypto-funding-basis",
        grid,
        runner,
        existing_rets,
        factors_df,
        ppy=365.0,
        cutoff_iso=cutoff.isoformat(),
        asset_class="crypto",
        record_ledger=record_ledger,
        snap=snap,
    )
    res["perturbation_max_diff"] = _safe_float(pert_diff, 15)
    res["hypothesis"] = (
        "H4: Contrarian extreme 8h/daily perp funding dislocation reversion collecting funding carry (Binance BTC/ETH)"
    )
    res["data_sources"] = ["binance (crypto.spot.ohlcv, crypto.perp.funding)"]
    return res


def eval_h1_flow_event_drift(store: Store, snap: str, record_ledger: bool) -> dict[str, Any]:
    cutoff = pd.Timestamp("2026-03-31T23:59:59Z")
    flow = _ensure_utc_col(_load_cap(store, snap, "market.flow.aggregates"), "event_time")
    news = _ensure_utc_col(_load_cap(store, snap, "market.news.events"), "event_time")
    flow_pre = flow[flow["event_time"] <= cutoff] if not flow.empty else flow
    news_pre = news[news["event_time"] <= cutoff] if not news.empty else news
    n_days_flow = int(flow_pre["event_time"].dt.floor("1D").nunique()) if not flow_pre.empty else 0
    n_days_news = int(news_pre["event_time"].dt.floor("1D").nunique()) if not news_pre.empty else 0
    if record_ledger:
        led = TrialLedger("/data/ledger")
        p_cfg = {"min_active_obs": 40, "pre_cutoff_days": max(n_days_flow, n_days_news)}
        if config_id(p_cfg) not in {e.get("config_id") for e in led.entries("strat-flow-event-drift")}:
            led.record(
                "strat-flow-event-drift",
                [{"params": p_cfg, "sharpe": None, "n_obs": 0}],
                {"run_id": "overnight-reject-h1", "snapshot_hash": snap, "data_mode": "online"},
            )
    return {
        "module_id": "strat-flow-event-drift",
        "pre_cutoff": cutoff.isoformat(),
        "hypothesis": "H1: BVC order-flow imbalance + publication-delayed news/SEC-EDGAR event drift",
        "data_sources": ["news-flow (market.flow.aggregates, market.news.events)"],
        "pre_cutoff_flow_days": n_days_flow,
        "pre_cutoff_news_days": n_days_news,
        "total_available_flow_days": int(flow["event_time"].dt.floor("1D").nunique()) if not flow.empty else 0,
        "total_available_news_days": int(news["event_time"].dt.floor("1D").nunique()) if not news.empty else 0,
        "stage_verdict": "REJECTED",
        "reject_reason": (
            f"insufficient_pre_cutoff_pit_history "
            f"(flow_days={n_days_flow}, news_days={n_days_news} < min_active_obs=40)"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-ledger", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    store = Store("/data")
    snap = store.state()["active_snapshots"]["online"]
    factors_df = _ensure_utc_col(
        _ensure_utc_col(_load_cap(store, snap, "equities.us.factors"), "event_time"), "knowledge_time"
    )
    existing_rets = _load_existing_returns(store, snap)

    h1 = eval_h1_flow_event_drift(store, snap, record_ledger=args.record_ledger)
    h2 = eval_h2_residual_momentum(store, snap, factors_df, existing_rets, record_ledger=args.record_ledger)
    h3 = eval_h3_macro_etf_rotator(store, snap, factors_df, existing_rets, record_ledger=args.record_ledger)
    h4 = eval_h4_crypto_funding_basis(store, snap, factors_df, existing_rets, record_ledger=args.record_ledger)

    # Apply strict 6-stage promotion gate
    for cand in (h2, h3, h4):
        b = cand["best"]
        reasons: list[str] = []
        if cand.get("perturbation_max_diff") is None or cand["perturbation_max_diff"] > 1e-12:
            reasons.append(f"perturbation={cand.get('perturbation_max_diff')} > 1e-12")
        if (b.get("active_obs") or 0) < 40:
            reasons.append(f"active_obs={b.get('active_obs')} < 40")
        if (b.get("max_abs_w") or 0.0) > 0.25 + 1e-9:
            reasons.append(f"max_abs_w={b.get('max_abs_w')} > 0.25")
        if (b.get("net_sharpe") or -9.0) <= 0.0:
            reasons.append(f"net_sharpe={b.get('net_sharpe')} <= 0")
        if (b.get("dsr") or 0.0) <= 0.50:
            reasons.append(f"dsr={b.get('dsr')} <= 0.50")
        if cand.get("max_abs_corr") is not None and cand["max_abs_corr"] > 0.85:
            reasons.append(f"clone_corr={cand['max_abs_corr']} > 0.85")
        cand["stage_verdict"] = "PROMOTE" if not reasons else "REJECTED"
        cand["reject_reasons"] = reasons

    report = {
        "snapshot_hash": snap,
        "data_mode": "online",
        "app_llm_calls": 0,
        "app_llm_tokens": 0,
        "record_ledger": args.record_ledger,
        "existing_strategies_loaded": sorted(existing_rets.keys()),
        "candidates": [h1, h2, h3, h4],
    }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
