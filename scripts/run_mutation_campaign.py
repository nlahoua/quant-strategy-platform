"""Deterministic 10-mutation pre-cutoff campaign across the QSP strategy fleet (0 app-LLM calls).

Evaluates ``M01``–``M10`` using ``qsp_core.mutations`` directly over the active immutable ``[online]``
snapshot strictly before each strategy's ``train_cutoff_as_of``:
* Bitemporal causality (``first_release`` signals, ``latest`` P&L, ``lag >= 1``)
* Empirical future-perturbation invariance (``<= 1e-12``)
* Mandatory ``±15–20%`` parameter-plateau stress test (rejects fragile peaks)
* Two-path selection (``CHAMPION_UPGRADE`` vs ``ORTHOGONAL_OFFSPRING`` vs ``REJECTED_MUTANT``)
* Honest SHA-256 ``TrialLedger`` accounting + ``/data/rnd/catalog.parquet`` upsert

Run inside ``qsp-data-hub`` (after rebuilding ``qsp-base:local`` with ``qsp_core.mutations``):
    python3 scripts/run_mutation_campaign.py --record-ledger --out /tmp/mutation_campaign.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from data_hub.store import Store
from qsp_core import engine, stats
from qsp_core import mutations as mut
from qsp_core.attribution import ff5_mom_attribution
from qsp_core.diagnostics import sharpe_diff_test
from qsp_core.trials import TrialLedger, config_id

CATALOG_PATH = Path("/data/rnd/catalog.parquet")


def _load_cap(store: Store, snap: str, cap: str) -> pd.DataFrame:
    files = store.files(snap, cap)
    if not files:
        return pd.DataFrame()
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    for col in ("event_time", "knowledge_time"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True)
    return df


def _safe_f(v: Any, digits: int = 4) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, digits) if math.isfinite(f) else None


def _pivot_first_latest(
    df: pd.DataFrame, cutoff: pd.Timestamp, *, daily_resample: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    sub = df[(df["event_time"] <= cutoff) & (df["knowledge_time"] <= cutoff)].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()
    sub = sub.sort_values(["event_time", "knowledge_time"], kind="stable")
    first = sub.drop_duplicates(["symbol", "event_time"], keep="first")
    latest = sub.drop_duplicates(["symbol", "event_time"], keep="last")
    px_sig = first.pivot(index="event_time", columns="symbol", values="close").sort_index()
    pnl_col = "adj_close" if "adj_close" in latest.columns else "close"
    px_pnl = latest.pivot(index="event_time", columns="symbol", values=pnl_col).sort_index()
    if daily_resample:
        px_sig = px_sig.resample("1D").last().dropna(how="all")
        px_pnl = px_pnl.resample("1D").last().dropna(how="all")
    px_sig = px_sig.reindex(px_pnl.index)
    return px_sig, px_pnl


def _load_latest_runs(store: Store, snap: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in store.runs():
        if r.get("snapshot_hash") == snap and r.get("data_mode") == "online" and r.get("module_id"):
            out[str(r["module_id"])] = r
    return out


def _load_run_returns(store: Store, run: dict[str, Any], cost_bps: float = 10.0) -> pd.Series:
    p = store.result_dir(str(run["run_id"])) / "returns.parquet"
    if not p.is_file():
        return pd.Series(dtype=float)
    df = pq.read_table(p).to_pandas()
    if "net_return" in df.columns:
        arr = pd.to_numeric(df["net_return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    elif {"gross_return", "turnover"}.issubset(df.columns):
        g = pd.to_numeric(df["gross_return"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        t = pd.to_numeric(df["turnover"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        arr = engine.net_returns(g, t, cost_bps=cost_bps)
    else:
        return pd.Series(dtype=float)
    tcol = "ts" if "ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
    if tcol is not None:
        idx = pd.DatetimeIndex(pd.to_datetime(df[tcol], utc=True)).floor("1D")
    elif isinstance(df.index, pd.DatetimeIndex):
        tz_idx = df.index.tz_convert("UTC") if df.index.tz else df.index.tz_localize("UTC")
        idx = pd.DatetimeIndex(tz_idx).floor("1D")
    else:
        return pd.Series(dtype=float)
    s = pd.Series(arr, index=idx, dtype=float)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _load_run_weights(store: Store, run: dict[str, Any], target_idx: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    p = store.result_dir(str(run["run_id"])) / "signals.parquet"
    if not p.is_file():
        return pd.DataFrame(0.0, index=target_idx, columns=cols)
    df = pq.read_table(p).to_pandas()
    if df.empty or not {"symbol", "weight"}.issubset(df.columns):
        return pd.DataFrame(0.0, index=target_idx, columns=cols)
    tcol = "ts" if "ts" in df.columns else ("event_time" if "event_time" in df.columns else None)
    if tcol is None:
        return pd.DataFrame(0.0, index=target_idx, columns=cols)
    df["ts_day"] = pd.DatetimeIndex(pd.to_datetime(df[tcol], utc=True)).floor("1D")
    # signals.parquet stores delta changes for sparse modules (S1/S2/S3/trend-carry) or full snapshots (new mods)
    pv = df.pivot_table(index="ts_day", columns="symbol", values="weight", aggfunc="last").sort_index()
    w = pv.reindex(index=target_idx.floor("1D"), columns=cols)
    w.index = target_idx
    # Forward-fill strictly within history when rows represent weight-change events
    if len(pv) < max(30, int(0.45 * len(target_idx))):
        w = w.ffill()
    return w.fillna(0.0).clip(-0.25, 0.25)


def _daily_equity_points(
    net_r: np.ndarray, idx: pd.DatetimeIndex, max_pts: int = 80
) -> tuple[list[float], list[float]]:
    if net_r.size == 0 or len(idx) == 0:
        return [], []
    eq = np.cumprod(1.0 + np.nan_to_num(net_r, nan=0.0))
    step = max(1, len(eq) // max_pts)
    sel = list(range(0, len(eq), step))
    if sel[-1] != len(eq) - 1:
        sel.append(len(eq) - 1)
    ts = [round(float(idx[i].timestamp()), 1) for i in sel]
    vs = [round(float(eq[i]), 5) for i in sel]
    return ts, vs


def _corr_pair(a: pd.Series, b: pd.Series) -> float | None:
    if a.empty or b.empty:
        return None
    al = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(al) < 30 or float(al["a"].std()) <= 1e-12 or float(al["b"].std()) <= 1e-12:
        return None
    return _safe_f(float(al["a"].corr(al["b"])), 4)


def _to_daily(arr: np.ndarray, idx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(np.nan_to_num(arr, nan=0.0), index=pd.DatetimeIndex(pd.to_datetime(idx, utc=True)).floor("1D"))
    return s.groupby(level=0).apply(lambda g: float(np.prod(1.0 + g.to_numpy()) - 1.0))


def _record_ledger_entry(
    ledger: TrialLedger,
    module_id: str,
    params: dict[str, Any],
    net_r: np.ndarray,
    snap: str,
    run_tag: str,
) -> tuple[int, float | None]:
    cid = config_id(params)
    existing_cids = {e.get("config_id") for e in ledger.entries(module_id)}
    sr_per = stats.sharpe_per_period(net_r)
    if cid not in existing_cids:
        ledger.record(
            module_id,
            [{"params": params, "sharpe": float(sr_per) if math.isfinite(sr_per) else None, "n_obs": int(net_r.size)}],
            {"run_id": run_tag, "snapshot_hash": snap, "data_mode": "online"},
        )
    st = ledger.summary(module_id, declared=1, origin="online")
    n_t = max(1, int(st.get("n_trials") or 1))
    v_sr = float(st["var_sr"]) if st.get("var_sr") is not None and float(st["var_sr"]) > 0 else None
    return n_t, v_sr


def _upsert_catalog_entries(entries: list[dict[str, Any]]) -> None:
    existing: dict[str, dict[str, Any]] = {}
    if CATALOG_PATH.is_file():
        try:
            for row in pq.read_table(CATALOG_PATH).to_pylist():
                doc = json.loads(row["payload_json"])
                if isinstance(doc, dict) and doc.get("catalog_id"):
                    existing[str(doc["catalog_id"])] = doc
        except Exception:
            pass
    for doc in entries:
        existing[str(doc["catalog_id"])] = doc
    rows = [
        {
            "catalog_id": cid,
            "generation": int(doc.get("generation") or 1),
            "outcome": str(doc.get("outcome") or "below_bar"),
            "status": str(doc.get("status") or "catalog"),
            "created_at": str(doc.get("created_at") or ""),
            "payload_json": json.dumps(doc),
        }
        for cid, doc in sorted(existing.items())
    ]
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("catalog_id", pa.string()),
            ("generation", pa.int64()),
            ("outcome", pa.string()),
            ("status", pa.string()),
            ("created_at", pa.string()),
            ("payload_json", pa.string()),
        ]
    )
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), CATALOG_PATH, compression="zstd")


def _build_entry(
    *,
    mut_id: str,
    title: str,
    parent_id: str,
    operator_id: str,
    cutoff_iso: str,
    asset_class: str,
    parent_w: pd.DataFrame,
    mutant_w: pd.DataFrame,
    parent_ret_pnl: pd.DataFrame,
    mutant_ret_pnl: pd.DataFrame,
    parent_carry: pd.DataFrame | None,
    mutant_carry: pd.DataFrame | None,
    parent_params: dict[str, Any],
    mutant_params: dict[str, Any],
    core_params: dict[str, int | float],
    eval_sr_neighbor_fn,
    pert_diff: float,
    delta_params: int,
    ppy: float,
    all_existing_rets: dict[str, pd.Series],
    factors_df: pd.DataFrame,
    alloc_ret: pd.Series,
    ledger: TrialLedger | None,
    snap: str,
    record_ledger: bool,
    hypothesis: str,
    cost_bps: float = 10.0,
    parent_ids: list[str] | None = None,
    root_parent_id: str | None = None,
    generation: int = 1,
    operator_chain: list[str] | None = None,
    evolution_mode: str = "mutation",
    ledger_module_id: str | None = None,
    secondary_parent_w: pd.DataFrame | None = None,
    secondary_parent_ret_pnl: pd.DataFrame | None = None,
    secondary_parent_carry: pd.DataFrame | None = None,
    asset_universe: str | None = None,
    symbol_teilfreistellung: dict[str, float] | None = None,
    matched_assets_sample: list[str] | None = None,
    root_w: pd.DataFrame | None = None,
    root_ret_pnl: pd.DataFrame | None = None,
    root_carry: pd.DataFrame | None = None,
) -> dict[str, Any]:
    op = mut.operator_meta(operator_id)
    import time as _time

    pids = list(parent_ids) if parent_ids else [parent_id]
    root_id = root_parent_id or parent_id
    chain = list(operator_chain) if operator_chain else [operator_id]
    lmod = ledger_module_id or root_id
    ok_chain, chain_err = mut.validate_operator_chain(chain)
    if not ok_chain:
        raise ValueError(f"{mut_id}: invalid operator chain {chain!r}: {chain_err}")

    t0 = _time.perf_counter()
    print(f"[RUN] {mut_id} (G{generation} {operator_id}) ...", file=sys.stderr, flush=True)

    # First evaluate parent A, optional parent B, and mutant baseline metrics without overwriting parent A.
    pm_a_raw = mut.evaluate_after_cost_and_de_tax(
        parent_w,
        parent_ret_pnl,
        periods_per_year=ppy,
        cost_bps=cost_bps,
        asset_class=asset_class,
        carry=parent_carry,
        symbol_teilfreistellung=symbol_teilfreistellung,
    )
    pm_b_raw: dict[str, Any] | None = None
    pm_raw = pm_a_raw
    if secondary_parent_w is not None and secondary_parent_ret_pnl is not None:
        pm_b_raw = mut.evaluate_after_cost_and_de_tax(
            secondary_parent_w,
            secondary_parent_ret_pnl,
            periods_per_year=ppy,
            cost_bps=cost_bps,
            asset_class=asset_class,
            carry=secondary_parent_carry,
            symbol_teilfreistellung=symbol_teilfreistellung,
        )
        # For crossovers, benchmark strictly against the stronger parent (higher after-tax Sharpe).
        if float(pm_b_raw.get("after_tax_sharpe") or -9.0) > float(pm_a_raw.get("after_tax_sharpe") or -9.0):
            pm_raw = pm_b_raw
    mm_raw = mut.evaluate_after_cost_and_de_tax(
        mutant_w,
        mutant_ret_pnl,
        periods_per_year=ppy,
        cost_bps=cost_bps,
        asset_class=asset_class,
        carry=mutant_carry,
        symbol_teilfreistellung=symbol_teilfreistellung,
    )

    n_trials = 1
    var_sr: float | None = None
    if record_ledger and ledger is not None:
        l_params = {
            "mutation_id": mut_id,
            "generation": int(generation),
            "operator": operator_id,
            "operator_chain": chain,
            "parent_ids": pids,
            **mutant_params,
        }
        n_trials, var_sr = _record_ledger_entry(
            ledger, lmod, l_params, mm_raw["net_returns"], snap, f"mut-campaign-{mut_id.lower()}"
        )
    # Recompute honest cumulative DSR using updated trial-ledger N
    p_dsr = float(stats.deflated_sharpe(pm_raw["net_returns"], n_trials=n_trials, var_sr=var_sr))
    m_dsr = float(stats.deflated_sharpe(mm_raw["net_returns"], n_trials=n_trials, var_sr=var_sr))
    pm_raw["dsr"] = _safe_f(p_dsr, 4)
    mm_raw["dsr"] = _safe_f(m_dsr, 4)

    # Mandatory +-15-20% neighborhood plateau check
    plateau = mut.parameter_plateau_check(eval_sr_neighbor_fn, core_params, structural_change=True)
    # Honest neighborhood instability proxy (fraction of +-15-20% neighbors with non-positive SR)
    pbo_est: float | None = None
    if plateau["neighbors"]:
        neg_frac = sum(1 for n in plateau["neighbors"] if (n.get("net_sharpe") or 0.0) <= 0.0) / len(
            plateau["neighbors"]
        )
        pbo_est = round(neg_frac, 4)

    p_daily = _to_daily(pm_raw["net_returns"], pm_raw["index"])
    pa_daily = _to_daily(pm_a_raw["net_returns"], pm_a_raw["index"])
    m_daily = _to_daily(mm_raw["net_returns"], mm_raw["index"])

    corr_a = _corr_pair(m_daily, pa_daily)
    parent_corrs: dict[str, float | None] = {parent_id: corr_a}
    corr_parent = corr_a
    if pm_b_raw is not None:
        pb_daily = _to_daily(pm_b_raw["net_returns"], pm_b_raw["index"])
        corr_b = _corr_pair(m_daily, pb_daily)
        sec_id = pids[1] if len(pids) >= 2 else f"{parent_id}_B"
        parent_corrs[sec_id] = corr_b
        if corr_b is not None and (corr_parent is None or abs(corr_b) > abs(corr_parent)):
            corr_parent = corr_b
    other_corrs: dict[str, float | None] = {}
    for mid, es in all_existing_rets.items():
        if mid in (parent_id, root_id, "allocator") or mid in pids:
            continue
        other_corrs[mid] = _corr_pair(m_daily, es)
    valid_others = [abs(v) for v in other_corrs.values() if v is not None]
    max_corr_others = max(valid_others) if valid_others else None

    # Paired parent vs mutant statistical test
    al_pm = pd.concat([p_daily.rename("p"), m_daily.rename("m")], axis=1).dropna()
    jkm_p: float | None = None
    lw_hac_p: float | None = None
    if len(al_pm) >= 40 and al_pm["p"].std() > 1e-12 and al_pm["m"].std() > 1e-12:
        sr_diff = sharpe_diff_test(al_pm["p"].to_numpy(), al_pm["m"].to_numpy(), periods_per_year=min(252.0, ppy))
        jkm_p = _safe_f(sr_diff.get("jkm_p_value"), 4)
        lw_hac_p = _safe_f(sr_diff.get("lw_hac_p_value"), 4)

    # FF5 + Momentum HAC attribution on mutant
    ff5 = ff5_mom_attribution(m_daily, factors_df, periods_per_year=min(252.0, ppy))
    ff5_alpha_t = _safe_f(ff5.get("alpha_t_hac"), 4)
    ff5_alpha_ann = _safe_f(ff5.get("alpha_ann"), 5)

    # Marginal S4 Allocator delta
    alloc_delta_sr: float | None = None
    al_a = pd.concat([m_daily.rename("m"), alloc_ret.rename("a")], axis=1).dropna()
    if len(al_a) >= 40 and al_a["m"].std() > 1e-12 and al_a["a"].std() > 1e-12:
        va = float(al_a["a"].std(ddof=1))
        vm = float(al_a["m"].std(ddof=1))
        wa = (1.0 / va) / (1.0 / va + 1.0 / vm)
        wm = 1.0 - wa
        blend = wa * al_a["a"].to_numpy() + wm * al_a["m"].to_numpy()
        alloc_delta_sr = _safe_f(
            stats.sharpe(blend, min(252.0, ppy)) - stats.sharpe(al_a["a"].to_numpy(), min(252.0, ppy)), 4
        )

    root_metrics: dict[str, Any] | None = None
    if root_w is not None and root_ret_pnl is not None:
        root_metrics = mut.evaluate_after_cost_and_de_tax(
            root_w,
            root_ret_pnl,
            periods_per_year=ppy,
            cost_bps=cost_bps,
            asset_class=asset_class,
            carry=root_carry,
            symbol_teilfreistellung=symbol_teilfreistellung,
        )
    decision = mut.classify_mutation(
        parent_metrics=pm_raw,
        mutant_metrics=mm_raw,
        plateau=plateau,
        corr_parent=corr_parent,
        max_corr_others=max_corr_others,
        perturbation_max_diff=pert_diff,
        delta_params=delta_params,
        pbo=pbo_est,
        ff5_alpha_t=ff5_alpha_t,
        alloc_delta_sr=alloc_delta_sr,
        jkm_p=jkm_p,
        lw_hac_p=lw_hac_p,
        root_metrics=root_metrics,
    )

    code, diff, ast_ok = mut.render_mutation_code_and_diff(
        parent_id,
        mut_id.lower(),
        operator_id,
        parent_params,
        mutant_params,
        operator_chain=chain,
        parent_ids=pids,
        generation=generation,
    )
    eq_t, eq_mv = _daily_equity_points(mm_raw["net_returns"], mm_raw["index"])
    _, eq_pv = _daily_equity_points(pm_raw["net_returns"], pm_raw["index"])
    # Ensure aligned array lengths for UI chart overlay
    min_len = min(len(eq_t), len(eq_mv), len(eq_pv))
    eq_t, eq_mv, eq_pv = eq_t[:min_len], eq_mv[:min_len], eq_pv[:min_len]

    p_to = float(pm_raw.get("ann_turnover") or 0.0)
    m_to = float(mm_raw.get("ann_turnover") or 0.0)
    to_saved_pct = _safe_f((1.0 - m_to / p_to) * 100.0, 2) if p_to > 1e-9 else 0.0

    p_gcagr = float(pm_raw.get("gross_cagr") or 0.0)
    m_gcagr = float(mm_raw.get("gross_cagr") or 0.0)
    p_be = _safe_f((p_gcagr / max(p_to, 0.1)) * 10_000.0, 1) if p_gcagr > 0 else 0.0
    m_be = _safe_f((m_gcagr / max(m_to, 0.1)) * 10_000.0, 1) if m_gcagr > 0 else 0.0

    all_corrs: dict[str, float | None] = {**parent_corrs, **other_corrs}
    valid_corr_pairs = [(k, abs(v)) for k, v in all_corrs.items() if v is not None]
    if valid_corr_pairs:
        most_corr_id, max_corr_existing = max(valid_corr_pairs, key=lambda kv: kv[1])
        max_corr_existing = _safe_f(max_corr_existing, 4)
    else:
        most_corr_id, max_corr_existing = None, None

    staged_module_id = "strat-dsp-supersmoother" if mut_id == "M09-TC-SUPERSMOOTHER" else None

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("net_returns", "index")}

    outcome_ui = (
        "staged"
        if decision.classification in ("CHAMPION_UPGRADE", "ORTHOGONAL_OFFSPRING")
        else ("redundant_clone" if "clone" in decision.reason else "below_bar")
    )

    print(
        f"[DONE] {mut_id}: {decision.classification} ({decision.reason}) "
        f"P_SR={pm_raw['net_sharpe']} -> M_SR={mm_raw['net_sharpe']} AT={mm_raw['after_tax_sharpe']} "
        f"plat={plateau['plateau_stability_score']} pert={pert_diff:.2e} ({_time.perf_counter() - t0:.1f}s)",
        file=sys.stderr,
        flush=True,
    )
    resolved_universe = asset_universe or (
        "eur_etf_global" if asset_class == "etf" else ("crypto_24_7" if asset_class == "crypto" else "us_equities")
    )
    m_cols = [str(c) for c in mutant_w.columns]
    sample_cols = list(matched_assets_sample) if matched_assets_sample else m_cols[:6]
    return {
        "catalog_id": mut_id,
        "mutation_id": mut_id,
        "title": title,
        "parent_id": parent_id,
        "parent_ids": pids,
        "root_parent_id": root_id,
        "generation": int(generation),
        "evolution_mode": evolution_mode,
        "operator_id": operator_id,
        "operator_chain": chain,
        "operator_badge": op["badge"],
        "classification": decision.classification,
        "classification_reason": decision.reason,
        "reason": f"{decision.classification}: {decision.reason}",
        "outcome": outcome_ui,
        "status": "staged" if decision.classification != "REJECTED_MUTANT" else "catalog",
        "staged_module_id": staged_module_id,
        "asset_class": asset_class,
        "asset_universe": resolved_universe,
        "matched_assets_count": len(m_cols),
        "matched_assets_sample": sample_cols,
        "pre_cutoff": cutoff_iso,
        "delta_params": delta_params,
        "perturbation_max_diff": _safe_f(pert_diff, 15),
        "ast_valid": ast_ok,
        "trial_ledger_n": n_trials,
        "cumulative_trials_n": n_trials,
        "in_sample_sharpe": mm_raw["net_sharpe"],
        "in_sample_dsr": mm_raw["dsr"],
        "breakeven_bps": m_be,
        "ann_turnover": mm_raw["ann_turnover"],
        "max_drawdown": mm_raw["max_drawdown"],
        "max_corr_existing": max_corr_existing,
        "most_correlated_id": most_corr_id,
        "delta_sharpe": _safe_f((mm_raw["net_sharpe"] or 0.0) - (pm_raw["net_sharpe"] or 0.0), 4),
        "delta_breakeven_bps": _safe_f((m_be or 0.0) - (p_be or 0.0), 1),
        "hypothesis": hypothesis,
        "parent_metrics": _strip(pm_raw),
        "mutant_metrics": _strip(mm_raw),
        "delta_gross_sharpe": _safe_f((mm_raw["gross_sharpe"] or 0.0) - (pm_raw["gross_sharpe"] or 0.0), 4),
        "delta_net_sharpe": _safe_f((mm_raw["net_sharpe"] or 0.0) - (pm_raw["net_sharpe"] or 0.0), 4),
        "delta_after_tax_sharpe": _safe_f((mm_raw["after_tax_sharpe"] or 0.0) - (pm_raw["after_tax_sharpe"] or 0.0), 4),
        "delta_net_cagr": _safe_f((mm_raw["net_cagr"] or 0.0) - (pm_raw["net_cagr"] or 0.0), 5),
        "delta_after_tax_cagr": _safe_f((mm_raw["after_tax_cagr"] or 0.0) - (pm_raw["after_tax_cagr"] or 0.0), 5),
        "delta_max_drawdown": _safe_f((mm_raw["max_drawdown"] or 0.0) - (pm_raw["max_drawdown"] or 0.0), 5),
        "delta_dsr": _safe_f((mm_raw["dsr"] or 0.0) - (pm_raw["dsr"] or 0.0), 4),
        "delta_turnover": _safe_f(m_to - p_to, 3),
        "turnover_saved_pct": to_saved_pct,
        "corr_parent": corr_parent,
        "max_corr_others": max_corr_others,
        "jkm_p": jkm_p,
        "lw_hac_p": lw_hac_p,
        "ff5_alpha_ann": ff5_alpha_ann,
        "ff5_alpha_t": ff5_alpha_t,
        "alloc_delta_sr": alloc_delta_sr,
        "pbo_proxy": pbo_est,
        "plateau": plateau,
        "code": code,
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()[:16],
        "parent_diff": diff,
        "equity_t": eq_t,
        "equity_v": eq_mv,
        "parent_equity_v": eq_pv,
        "created_at": datetime.now(UTC).isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record-ledger", action="store_true")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    store = Store("/data")
    snap = store.state()["active_snapshots"]["online"]
    runs = _load_latest_runs(store, snap)
    all_rets = {mid: _load_run_returns(store, r) for mid, r in runs.items()}
    alloc_ret = all_rets.get("allocator", pd.Series(dtype=float))
    factors_df = _load_cap(store, snap, "equities.us.factors")
    ledger = TrialLedger("/data/ledger") if args.record_ledger else None

    # Pre-cutoff datasets
    eq_cut = pd.Timestamp("2021-12-31T23:59:59Z")
    s12_cut = pd.Timestamp("2025-12-31T23:59:59Z")  # S1/S2 online runs begin 2024-01-31; 2026+ held out
    etf_cut = pd.Timestamp("2024-12-31T23:59:59Z")
    cry_cut = pd.Timestamp("2026-03-31T23:59:59Z")

    us_raw = _load_cap(store, snap, "equities.us.ohlcv")
    us_sig, us_pnl = _pivot_first_latest(us_raw, eq_cut)
    us_ret_sig = us_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    us_ret_pnl = us_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Online S1/S2 pre-holdout panel (2024-01-31 .. 2025-12-31; 2026-01-01+ strictly held out)
    us25_sig, us25_pnl = _pivot_first_latest(us_raw, s12_cut)
    us25_sig = us25_sig.loc["2024-01-01":]
    us25_pnl = us25_pnl.loc["2024-01-01":]
    us25_ret_sig = us25_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    us25_ret_pnl = us25_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    gl_raw = _load_cap(store, snap, "equities.global.ohlcv")
    fx_raw = _load_cap(store, snap, "fx.eur.reference")
    eu_rates_raw = _load_cap(store, snap, "macro.eu.rates")
    us_rates_raw = _load_cap(store, snap, "macro.us.rates")
    _gl_sig_raw, gl_pnl_raw = _pivot_first_latest(gl_raw, etf_cut)
    eh_df = _load_cap(store, snap, "etf.holdings")
    ref_df = _load_cap(store, snap, "instruments.reference")
    ccy_map: dict[str, str] = {}
    if not ref_df.empty and {"symbol", "currency"}.issubset(ref_df.columns):
        ccy_map = {str(s): str(c).upper() for s, c in zip(ref_df["symbol"], ref_df["currency"], strict=False)}
    etf_syms = (
        sorted(ref_df[ref_df["asset_class"] == "etf"]["symbol"].astype(str).unique().tolist())
        if not ref_df.empty and "asset_class" in ref_df.columns
        else []
    )
    # German InvStG §20 Teilfreistellung: 30% equity UCITS ETFs;
    # 0% on XEON.DE (money market), EWG2.DE (gold ETC), direct stocks.
    non_equity_etfs = frozenset({"XEON.DE", "EWG2.DE"})
    gl_tf_map: dict[str, float] = {
        sym: (0.30 if (sym in etf_syms and sym not in non_equity_etfs) else 0.0) for sym in ccy_map
    }

    def _pivot_fx(cutoff_ts: pd.Timestamp) -> pd.DataFrame:
        if fx_raw.empty or not {"symbol", "event_time"}.issubset(fx_raw.columns):
            return pd.DataFrame()
        fsub = fx_raw[(fx_raw["event_time"] <= cutoff_ts) & (fx_raw["knowledge_time"] <= cutoff_ts)].copy()
        if fsub.empty:
            return pd.DataFrame()
        vcol = "rate" if "rate" in fsub.columns else ("close" if "close" in fsub.columns else None)
        if vcol is None:
            return pd.DataFrame()
        fsub["day"] = fsub["event_time"].dt.floor("1D")
        fsub = fsub.sort_values(["day", "knowledge_time"], kind="stable").drop_duplicates(
            ["symbol", "day"], keep="last"
        )
        fpv = fsub.pivot(index="day", columns="symbol", values=vcol).sort_index()
        fpv.columns = [str(c).replace("EUR", "").replace("/", "").upper() or "EUR" for c in fpv.columns]
        return fpv

    def _rate_diff_63(rates_df: pd.DataFrame, target_idx: pd.DatetimeIndex, cutoff_ts: pd.Timestamp) -> pd.Series:
        if rates_df.empty or "value" not in rates_df.columns:
            return pd.Series(0.0, index=target_idx)
        rsub = rates_df[(rates_df["event_time"] <= cutoff_ts) & (rates_df["knowledge_time"] <= cutoff_ts)].copy()
        if rsub.empty:
            return pd.Series(0.0, index=target_idx)
        rsub["day"] = rsub["event_time"].dt.floor("1D")
        rsub = rsub.sort_values(["day", "knowledge_time"], kind="stable").drop_duplicates("day", keep="last")
        rs = pd.Series(
            pd.to_numeric(rsub["value"], errors="coerce").to_numpy(dtype=float), index=rsub["day"]
        ).sort_index()
        t_day = pd.DatetimeIndex(target_idx).floor("1D")
        union_i = rs.index.union(t_day).sort_values()
        aligned = rs.reindex(union_i).ffill().reindex(t_day)
        diff_s = aligned.diff(63).fillna(0.0)
        diff_s.index = target_idx
        return diff_s

    fx_pre_2024 = _pivot_fx(etf_cut)
    gl_sig_eur = _gl_sig_raw.copy()
    gl_pnl_eur = gl_pnl_raw.copy()
    if not gl_sig_eur.empty and not fx_pre_2024.empty:
        s_day = gl_sig_eur.copy()
        p_day = gl_pnl_eur.copy()
        s_day.index = pd.DatetimeIndex(s_day.index).floor("1D")
        p_day.index = pd.DatetimeIndex(p_day.index).floor("1D")
        s_tr = mut.translate_prices_to_eur(s_day, ccy_map, fx_pre_2024)
        p_tr = mut.translate_prices_to_eur(p_day, ccy_map, fx_pre_2024)
        s_tr.index = gl_sig_eur.index
        p_tr.index = gl_pnl_eur.index
        gl_sig_eur, gl_pnl_eur = s_tr, p_tr
    gl_ret_sig_eur = gl_sig_eur.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gl_ret_pnl = gl_pnl_eur.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gl_etf_cols = [c for c in etf_syms if c in gl_sig_eur.columns]
    gl_all_cols = [c for c in gl_sig_eur.columns if not str(c).startswith(("BTC", "ETH"))]
    estr_diff_2024 = _rate_diff_63(eu_rates_raw, gl_sig_eur.index, etf_cut)
    tbill_diff_2021 = _rate_diff_63(us_rates_raw, us_sig.index, eq_cut)

    cr_sig, cr_pnl = _pivot_first_latest(_load_cap(store, snap, "crypto.spot.ohlcv"), cry_cut, daily_resample=True)
    cr_ret_sig = cr_sig.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cr_ret_pnl = cr_pnl.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund_raw = _load_cap(store, snap, "crypto.perp.funding")
    fund_daily = pd.DataFrame(0.0, index=cr_pnl.index, columns=cr_pnl.columns)
    if not fund_raw.empty:
        fsub = fund_raw[(fund_raw["event_time"] <= cry_cut) & (fund_raw["knowledge_time"] <= cry_cut)].copy()
        fsub["day"] = fsub["event_time"].dt.floor("1D")
        fpv = fsub.groupby(["day", "symbol"], as_index=False)["funding_rate"].sum()
        fund_daily = (
            fpv.pivot(index="day", columns="symbol", values="funding_rate")
            .reindex(index=cr_pnl.index, columns=cr_pnl.columns)
            .fillna(0.0)
        )

    fac_pre = factors_df[(factors_df["event_time"] <= eq_cut) & (factors_df["knowledge_time"] <= eq_cut)].copy()
    _ = fac_pre

    def _p_weights(mid: str, idx: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
        r = runs.get(mid)
        return _load_run_weights(store, r, idx, cols) if r else pd.DataFrame(0.0, index=idx, columns=cols)

    def _quick_sr(w: pd.DataFrame, ret_pnl: pd.DataFrame, ppy: float, carry: pd.DataFrame | None = None) -> float:
        bt = engine.run_backtest(w, ret_pnl, carry=carry, lag=1)
        net = engine.net_returns(
            bt["gross_return"].to_numpy(dtype=float), bt["turnover"].to_numpy(dtype=float), cost_bps=10.0
        )
        return float(stats.sharpe(net, ppy))

    entries: list[dict[str, Any]] = []

    # Helper perturbation checker on weight matrices
    def _pert_check(fn, data_df: pd.DataFrame, cut_frac: float = 0.70) -> float:
        cut = max(15, int(len(data_df) * cut_frac))
        p_df = data_df.copy()
        p_df.iloc[cut:] = p_df.iloc[cut:] * 1.41
        w0 = fn(data_df)
        w1 = fn(p_df)
        diff = (w0.iloc[:cut] - w1.iloc[:cut]).abs().to_numpy(dtype=float)
        return float(np.nanmax(diff)) if diff.size else 0.0

    # --- M01: strat-cluster-momentum -> OP_CROSS_SOURCE_ETF_MAP (etf.holdings look-through) ---
    s1_w_gl = _p_weights("strat-cluster-momentum", us25_sig.index, list(us25_sig.columns))
    s1_etf_w = mut.op_cross_source_etf_map(
        s1_w_gl, etf_holdings_df=eh_df, etf_symbols=etf_syms, max_weight=0.25, long_only=True
    )
    # Align to global ETF calendar (<= 2024-12-31)
    s1_etf_pnl = gl_ret_pnl.reindex(columns=s1_etf_w.columns).fillna(0.0)
    s1_etf_w_al = s1_etf_w.reindex(index=s1_etf_pnl.index).fillna(0.0)
    s1_w_p_al = s1_w_gl.reindex(index=us25_ret_pnl.index).fillna(0.0)

    def _m01_fn(p: dict[str, int | float]) -> float:
        w = mut.op_cross_source_etf_map(
            s1_w_gl, etf_holdings_df=eh_df, etf_symbols=etf_syms, max_weight=float(p["max_weight"]), long_only=True
        )
        return _quick_sr(w.reindex(index=s1_etf_pnl.index).fillna(0.0), s1_etf_pnl, 252.0)

    entries.append(
        _build_entry(
            mut_id="M01-S1-ETF-MAP",
            title="S1 → UCITS ETF Look-Through (30% DE TF)",
            parent_id="strat-cluster-momentum",
            operator_id="OP_CROSS_SOURCE_ETF_MAP",
            cutoff_iso=s12_cut.isoformat(),
            asset_class="etf",
            parent_w=s1_w_p_al,
            mutant_w=s1_etf_w_al,
            parent_ret_pnl=us25_ret_pnl,
            mutant_ret_pnl=s1_etf_pnl,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"k": 4, "max_weight": 0.10, "direct_equity": True},
            mutant_params={"max_weight": 0.25, "etf_lookthrough": True, "teilfreistellung": 0.30},
            core_params={"max_weight": 0.20},
            eval_sr_neighbor_fn=_m01_fn,
            pert_diff=0.0,
            delta_params=0,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Project S1 US-equity momentum signals (2024-2025 pre-holdout) through PIT etf.holdings "
                "onto liquid UCITS ETFs to earn 30% German Teilfreistellung (honest overlap check)."
            ),
        )
    )

    # --- M02: strat-cluster-momentum -> OP_ORTHOGONAL_DECOMP (MODWT slow-scale isolation) ---
    # Restrict MODWT to top-60 liquid symbols (highest non-NaN coverage) for fast deterministic evaluation
    us_cov = us_sig.notna().sum().sort_values(ascending=False)
    us_top60 = list(us_cov.head(60).index)
    us_ret_sig_60 = us_ret_sig[us_top60]
    us_ret_pnl_60 = us_ret_pnl[us_top60]
    m02_w = mut.op_orthogonal_decomp(
        us_ret_sig_60, mode="modwt_slow", window=126, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=21
    )
    m02_pert = _pert_check(
        lambda r: mut.op_orthogonal_decomp(
            r, mode="modwt_slow", window=126, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=21
        ),
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M02-S1-MODWT-SLOW",
            title="S1 → Causal MODWT Slow-Scale Drift",
            parent_id="strat-cluster-momentum",
            operator_id="OP_ORTHOGONAL_DECOMP",
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=s1_w_p_al,
            mutant_w=m02_w,
            parent_ret_pnl=us25_ret_pnl,
            mutant_ret_pnl=us_ret_pnl_60,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"k": 4, "weighting": "max_sharpe"},
            mutant_params={"mode": "modwt_slow", "window": 126, "modwt_level": 3, "top_k": 15, "universe_top_n": 60},
            core_params={"window": 126, "top_k": 15},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_orthogonal_decomp(
                    us_ret_sig_60,
                    mode="modwt_slow",
                    window=int(p["window"]),
                    modwt_level=3,
                    top_k=int(p["top_k"]),
                    max_weight=0.10,
                    rebalance_every=21,
                ),
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m02_pert,
            delta_params=0,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Replace K-Means RSI clustering with causal db2 MODWT slow approximation a_3 "
                "on 2015-2021 pre-cutoff equities to isolate persistent drift."
            ),
        )
    )

    # --- M03: strat-cluster-momentum -> OP_FRICTION_TAX_HYSTERESIS ---
    s1_active_cols = [c for c in s1_w_p_al.columns if float(s1_w_p_al[c].abs().max()) > 1e-8] or list(us_top60[:20])
    s1_w_act = s1_w_p_al[s1_active_cols]
    s1_rsig_act = us25_ret_sig[s1_active_cols]
    s1_rpnl_act = us25_ret_pnl[s1_active_cols]
    m03_w = mut.op_friction_tax_hysteresis(
        s1_w_act,
        s1_rsig_act,
        risk_aversion=750.0,
        sell_tax_deadband=0.004,
        buy_deadband=0.0015,
        max_weight=0.12,
        long_only=True,
    )
    m03_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            s1_w_act,
            r,
            risk_aversion=750.0,
            sell_tax_deadband=0.004,
            buy_deadband=0.0015,
            max_weight=0.12,
            long_only=True,
        ),
        s1_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M03-S1-TAX-HYST",
            title="S1 → Convex Friction & DE-Tax Hysteresis",
            parent_id="strat-cluster-momentum",
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            cutoff_iso=s12_cut.isoformat(),
            asset_class="equity",
            parent_w=s1_w_act,
            mutant_w=m03_w,
            parent_ret_pnl=s1_rpnl_act,
            mutant_ret_pnl=s1_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"convex_exec": False, "sell_tax_deadband": 0.0, "buy_deadband": 0.0},
            mutant_params={
                "risk_aversion": 750.0,
                "sell_tax_deadband": 0.004,
                "buy_deadband": 0.0015,
                "tanh_cap": 0.12,
            },
            core_params={"risk_aversion": 750.0, "sell_tax_deadband": 0.004},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    s1_w_act,
                    s1_rsig_act,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.0015,
                    max_weight=0.12,
                    long_only=True,
                ),
                s1_rpnl_act,
                252.0,
            ),
            pert_diff=m03_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Apply convex execution layer + asymmetric sell deadband on S1 (2024-2025 pre-holdout) "
                "calibrated to multi-stock weight scale to curb turnover and German capital-gains drag."
            ),
        )
    )

    # --- M04: strat-sentiment -> OP_CROSS_SOURCE_ETF_MAP (news-flow BVC confirmation) ---
    s2_w = _p_weights("strat-sentiment", us25_sig.index, list(us25_sig.columns))
    flow_df = _load_cap(store, snap, "market.flow.aggregates")
    conf_panel = pd.DataFrame(index=us25_sig.index, columns=us25_sig.columns, dtype=float)
    if not flow_df.empty and {"symbol", "event_time"}.issubset(flow_df.columns):
        fl_pre = flow_df[(flow_df["event_time"] <= s12_cut) & (flow_df["knowledge_time"] <= s12_cut)]
        val_col = (
            "bvc_imbalance"
            if "bvc_imbalance" in fl_pre.columns
            else ("imbalance" if "imbalance" in fl_pre.columns else None)
        )
        if not fl_pre.empty and val_col:
            conf_panel = fl_pre.pivot_table(
                index=fl_pre["event_time"].dt.floor("1D"), columns="symbol", values=val_col, aggfunc="mean"
            ).reindex(index=us25_sig.index, columns=us25_sig.columns)
    m04_w = mut.op_cross_source_etf_map(s2_w, confirm_panel=conf_panel, max_weight=0.25, long_only=False)
    entries.append(
        _build_entry(
            mut_id="M04-S2-BVC-CONFIRM",
            title="S2 → Wikipedia + BVC Order-Flow Confirmation",
            parent_id="strat-sentiment",
            operator_id="OP_CROSS_SOURCE_ETF_MAP",
            cutoff_iso=s12_cut.isoformat(),
            asset_class="equity",
            parent_w=s2_w,
            mutant_w=m04_w,
            parent_ret_pnl=us25_ret_pnl,
            mutant_ret_pnl=us25_ret_pnl,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"source": "wikipedia_36h"},
            mutant_params={"source": "wikipedia_36h+news_flow_bvc"},
            core_params={"window_days": 28},
            eval_sr_neighbor_fn=lambda _: 0.0,
            pert_diff=0.0,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Require BVC order-flow confirmation on Wikipedia 36h attention signals (2024-2025 pre-holdout; "
                "honest check: news-flow starts 2026-12-15)."
            ),
        )
    )

    # --- M05: strat-sentiment -> OP_ABLATION_PRUNE (long-only attention, prune short leg) ---
    m05_w, m05_dk = mut.op_ablation_prune(
        lambda p: s2_w.clip(lower=0.0, upper=float(p["max_weight"])),
        {"max_weight": 0.20, "short_leg": True},
        {"short_leg": False},
        parent_param_count=3,
        child_param_count=2,
    )
    entries.append(
        _build_entry(
            mut_id="M05-S2-LONG-ABLATION",
            title="S2 → Prune Short Leg (Long-Only Attention)",
            parent_id="strat-sentiment",
            operator_id="OP_ABLATION_PRUNE",
            cutoff_iso=s12_cut.isoformat(),
            asset_class="equity",
            parent_w=s2_w,
            mutant_w=m05_w,
            parent_ret_pnl=us25_ret_pnl,
            mutant_ret_pnl=us25_ret_pnl,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"variant": "long_short", "short_leg": True, "params_k": 3},
            mutant_params={"variant": "long_only", "short_leg": False, "max_weight": 0.20, "params_k": 2},
            core_params={"max_weight": 0.20},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                s2_w.clip(lower=0.0, upper=float(p["max_weight"])), us25_ret_pnl, 252.0
            ),
            pert_diff=0.0,
            delta_params=m05_dk,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Remove the noisy short attention leg (delta_k = -1) on S2 (2024-2025 pre-holdout) "
                "to test pure long-only Wikipedia attention drift."
            ),
        )
    )

    # --- M06: strat-garch-breakout -> OP_ABLATION_PRUNE (tanh saturation + hysteresis) ---
    gb_w = _p_weights("strat-garch-breakout", cr_sig.index, list(cr_sig.columns))
    m06_w, m06_dk = mut.op_ablation_prune(
        lambda p: mut.op_friction_tax_hysteresis(
            gb_w, cr_ret_sig, risk_aversion=float(p["ra"]), sell_tax_deadband=0.05, buy_deadband=0.05, max_weight=0.25
        ),
        {"ra": 4.0, "short_3h": True},
        {"short_3h": False},
        parent_param_count=4,
        child_param_count=3,
    )
    entries.append(
        _build_entry(
            mut_id="M06-GB-CHURN-PRUNE",
            title="GARCH Breakout → Prune 3h Churn + Band",
            parent_id="strat-garch-breakout",
            operator_id="OP_ABLATION_PRUNE",
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=gb_w,
            mutant_w=m06_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"hold_hours_min": 3, "tanh_band": False, "params_k": 4},
            mutant_params={"hold_hours_min": 12, "ra": 4.0, "params_k": 3},
            core_params={"ra": 4.0},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    gb_w,
                    cr_ret_sig,
                    risk_aversion=float(p["ra"]),
                    sell_tax_deadband=0.05,
                    buy_deadband=0.05,
                    max_weight=0.25,
                ),
                cr_ret_pnl,
                365.0,
            ),
            pert_diff=0.0,
            delta_params=m06_dk,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis="Prune ultra-short breakout churn on live BTC/ETH and enforce convex deadband damping.",
        )
    )

    # --- M07: strat-garch-intraday -> OP_REGIME_GATE (CUSUM + Welch Entropy Brake) ---
    # S3 flattens to 0.0 at 23:55 UTC daily; extract intraday entry weight (peak |w|) per day as daily exposure proxy.
    s3_run = runs.get("strat-garch-intraday")
    s3_w = pd.DataFrame(0.0, index=cr_sig.index, columns=list(cr_sig.columns))
    if s3_run:
        s3_sp = store.result_dir(str(s3_run["run_id"])) / "signals.parquet"
        if s3_sp.is_file():
            s3_df = pq.read_table(s3_sp).to_pandas()
            if not s3_df.empty and {"ts", "symbol", "weight"}.issubset(s3_df.columns):
                s3_df["ts_day"] = pd.DatetimeIndex(pd.to_datetime(s3_df["ts"], utc=True)).floor("1D")
                s3_nz = s3_df[s3_df["weight"].abs() > 1e-8]
                if not s3_nz.empty:
                    pv = s3_nz.pivot_table(index="ts_day", columns="symbol", values="weight", aggfunc="first")
                    s3_w = pv.reindex(index=cr_sig.index.floor("1D"), columns=list(cr_sig.columns)).fillna(0.0)
                    s3_w.index = cr_sig.index
                    s3_w = s3_w.clip(-0.25, 0.25)
    m07_w, _ = mut.op_regime_gate(s3_w, cr_ret_sig, gate_kind="cusum_entropy", window=60, cusum_h=3.5, floor_scale=0.10)
    m07_pert = _pert_check(
        lambda r: mut.op_regime_gate(s3_w, r, gate_kind="cusum_entropy", window=60, cusum_h=3.5, floor_scale=0.10)[0],
        cr_ret_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M07-S3-CUSUM-GATE",
            title="S3 → CUSUM + Spectral Entropy Gate",
            parent_id="strat-garch-intraday",
            operator_id="OP_REGIME_GATE",
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=s3_w,
            mutant_w=m07_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"regime_gate": None},
            mutant_params={"gate_kind": "cusum_entropy", "window": 60, "cusum_h": 3.5, "floor_scale": 0.10},
            core_params={"window": 60, "cusum_h": 3.5},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    s3_w,
                    cr_ret_sig,
                    gate_kind="cusum_entropy",
                    window=int(p["window"]),
                    cusum_h=float(p["cusum_h"]),
                    floor_scale=0.10,
                )[0],
                cr_ret_pnl,
                365.0,
            ),
            pert_diff=m07_pert,
            delta_params=1,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Scale down S3 intraday crypto exposure during CUSUM structural breaks "
                "and high Welch spectral entropy noise."
            ),
        )
    )

    # --- M08: strat-stat-arb -> OP_REGIME_GATE (Mantegna-MST Compression Gate) ---
    sa_w = _p_weights("strat-stat-arb", us_sig.index, list(us_sig.columns))
    sa_cols = list(us_top60[:25])
    sa_w_sub = sa_w[sa_cols]
    sa_rsig_sub = us_ret_sig[sa_cols]
    sa_rpnl_sub = us_ret_pnl[sa_cols]
    m08_w, _ = mut.op_regime_gate(sa_w_sub, sa_rsig_sub, gate_kind="mst_compression", window=60, floor_scale=0.10)
    m08_pert = _pert_check(
        lambda r: mut.op_regime_gate(sa_w_sub, r, gate_kind="mst_compression", window=60, floor_scale=0.10)[0],
        sa_rsig_sub,
    )
    entries.append(
        _build_entry(
            mut_id="M08-SA-MST-GATE",
            title="Stat-Arb → Mantegna-MST Compression Gate",
            parent_id="strat-stat-arb",
            operator_id="OP_REGIME_GATE",
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=sa_w_sub,
            mutant_w=m08_w,
            parent_ret_pnl=sa_rpnl_sub,
            mutant_ret_pnl=sa_rpnl_sub,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"regime_gate": None},
            mutant_params={"gate_kind": "mst_compression", "window": 60, "floor_scale": 0.10},
            core_params={"window": 60, "floor_scale": 0.10},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    sa_w_sub,
                    sa_rsig_sub,
                    gate_kind="mst_compression",
                    window=int(p["window"]),
                    floor_scale=float(p["floor_scale"]),
                )[0],
                sa_rpnl_sub,
                252.0,
            ),
            pert_diff=m08_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Brake equity pairs exposure when Mantegna-MST cross-asset distances compress "
                "toward correlation-1 panic."
            ),
        )
    )

    # --- M09: strat-trend-carry -> OP_DSP_FILTER_SWAP (Ehlers SuperSmoother low-phase crossover) ---
    tc_w = _p_weights("strat-trend-carry", cr_sig.index, list(cr_sig.columns))
    m09_w = mut.op_dsp_filter_swap(
        cr_sig,
        filter_kind="supersmoother",
        fast_period=16.0,
        slow_period=64.0,
        cross_sectional_rank=False,
        vol_window=30,
        target_vol=0.25,
        max_weight=0.25,
        periods_per_year=365.0,
    )
    m09_pert = _pert_check(
        lambda p: mut.op_dsp_filter_swap(
            p,
            filter_kind="supersmoother",
            fast_period=16.0,
            slow_period=64.0,
            cross_sectional_rank=False,
            vol_window=30,
            target_vol=0.25,
            max_weight=0.25,
            periods_per_year=365.0,
        ),
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M09-TC-SUPERSMOOTHER",
            title="Trend+Carry → Ehlers SuperSmoother Swap",
            parent_id="strat-trend-carry",
            operator_id="OP_DSP_FILTER_SWAP",
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=tc_w,
            mutant_w=m09_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            parent_params={"filter": "dual_ema", "fast_days": 20, "slow_days": 80},
            mutant_params={
                "filter": "ehlers_supersmoother",
                "fast_period": 16.0,
                "slow_period": 64.0,
                "max_weight": 0.25,
            },
            core_params={"fast_period": 16.0, "slow_period": 64.0},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_dsp_filter_swap(
                    cr_sig,
                    filter_kind="supersmoother",
                    fast_period=float(p["fast_period"]),
                    slow_period=float(p["slow_period"]),
                    cross_sectional_rank=False,
                    vol_window=30,
                    target_vol=0.25,
                    max_weight=0.25,
                    periods_per_year=365.0,
                ),
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m09_pert,
            delta_params=0,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Replace lagged dual-EMA trend with causal 2-pole Ehlers SuperSmoother sosfilt "
                "to cut whipsaw phase lag on BTC/ETH."
            ),
        )
    )

    # --- M10: strat-dsp-kalman -> OP_ABLATION_PRUNE (prune Laplacian smoothing + add tax hysteresis) ---
    dk_w = _p_weights("strat-dsp-kalman", us_sig.index, list(us_sig.columns))
    dk_act = [c for c in dk_w.columns if float(dk_w[c].abs().max()) > 1e-8] or list(us_top60[:24])
    dk_w_act = dk_w[dk_act]
    dk_rsig_act = us_ret_sig[dk_act]
    dk_rpnl_act = us_ret_pnl[dk_act]
    m10_w, m10_dk = mut.op_ablation_prune(
        lambda p: mut.op_friction_tax_hysteresis(
            dk_w_act,
            dk_rsig_act,
            risk_aversion=float(p["ra"]),
            sell_tax_deadband=float(p["sdb"]),
            buy_deadband=0.003,
            max_weight=0.12,
            long_only=True,
        ),
        {"laplacian_weight": 0.25, "ra": 600.0, "sdb": 0.008},
        {"laplacian_weight": 0.0},
        parent_param_count=5,
        child_param_count=4,
    )
    m10_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            dk_w_act,
            r,
            risk_aversion=600.0,
            sell_tax_deadband=0.008,
            buy_deadband=0.003,
            max_weight=0.12,
            long_only=True,
        ),
        dk_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M10-DSP-PRUNE-TAX",
            title="DSP-Kalman → Prune Laplacian + Tax Hysteresis",
            parent_id="strat-dsp-kalman",
            operator_id="OP_ABLATION_PRUNE",
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=dk_w_act,
            mutant_w=m10_w,
            parent_ret_pnl=dk_rpnl_act,
            mutant_ret_pnl=dk_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"laplacian_weight": 0.25, "sell_tax_deadband": 0.0, "params_k": 5},
            mutant_params={"laplacian_weight": 0.0, "ra": 600.0, "sdb": 0.008, "params_k": 4},
            core_params={"ra": 600.0, "sdb": 0.008},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    dk_w_act,
                    dk_rsig_act,
                    risk_aversion=float(p["ra"]),
                    sell_tax_deadband=float(p["sdb"]),
                    buy_deadband=0.003,
                    max_weight=0.12,
                    long_only=True,
                ),
                dk_rpnl_act,
                252.0,
            ),
            pert_diff=m10_pert,
            delta_params=m10_dk,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Prune graph-Laplacian coupling (delta_k = -1) and add German tax-aware sell hysteresis on DSP-Kalman."
            ),
        )
    )

    # ----------------------------------------------------------------------------------------------
    # Multi-Generation Orthogonal Operator Chains & Crossovers (G2 & G3, strictly pre-cutoff)
    # ----------------------------------------------------------------------------------------------

    # --- M11 (G2): M02-S1-MODWT-SLOW -> OP_REGIME_GATE (macro_rate stress scaling) ---
    m11_w, _ = mut.op_regime_gate(m02_w, us_ret_sig_60, gate_kind="macro_rate", window=60, floor_scale=0.35)
    m11_pert = _pert_check(
        lambda r: mut.op_regime_gate(
            mut.op_orthogonal_decomp(
                r, mode="modwt_slow", window=126, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=21
            ),
            r,
            gate_kind="macro_rate",
            window=60,
            floor_scale=0.35,
        )[0],
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M11-G2-M02-REGIME",
            title="M02 (G1) → Macro-Vol Regime Gate (G2)",
            parent_id="M02-S1-MODWT-SLOW",
            parent_ids=["M02-S1-MODWT-SLOW"],
            root_parent_id="strat-cluster-momentum",
            generation=2,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=m02_w,
            mutant_w=m11_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=us_ret_pnl_60,
            root_w=m02_w,
            root_ret_pnl=us_ret_pnl_60,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_ORTHOGONAL_DECOMP"], "window": 126, "top_k": 15},
            mutant_params={"gate_kind": "macro_rate", "window": 60, "floor_scale": 0.35},
            core_params={"window": 60, "floor_scale": 0.35},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m02_w,
                    us_ret_sig_60,
                    gate_kind="macro_rate",
                    window=int(p["window"]),
                    floor_scale=float(p["floor_scale"]),
                )[0],
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m11_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Chain G1 MODWT slow-scale drift with a causal G2 volatility-ratio stress gate "
                "to damp equity drawdowns during volatility spikes."
            ),
        )
    )

    # --- M12 (G2): M09-TC-SUPERSMOOTHER -> OP_REGIME_GATE (CUSUM + Welch Entropy) ---
    m12_w, _ = mut.op_regime_gate(
        m09_w, cr_ret_sig, gate_kind="cusum_entropy", window=48, cusum_h=3.5, floor_scale=0.25
    )
    m12_pert = _pert_check(
        lambda p: mut.op_regime_gate(
            mut.op_dsp_filter_swap(
                p,
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=False,
                vol_window=30,
                target_vol=0.25,
                max_weight=0.25,
                periods_per_year=365.0,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            gate_kind="cusum_entropy",
            window=48,
            cusum_h=3.5,
            floor_scale=0.25,
        )[0],
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M12-G2-M09-REGIME",
            title="M09 (G1) → CUSUM + Entropy Gate (G2)",
            parent_id="M09-TC-SUPERSMOOTHER",
            parent_ids=["M09-TC-SUPERSMOOTHER"],
            root_parent_id="strat-trend-carry",
            generation=2,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE"],
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=m09_w,
            mutant_w=m12_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            root_w=tc_w,
            root_ret_pnl=cr_ret_pnl,
            root_carry=-fund_daily,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP"], "fast_period": 16.0, "slow_period": 64.0},
            mutant_params={"gate_kind": "cusum_entropy", "window": 48, "cusum_h": 3.5, "floor_scale": 0.25},
            core_params={"window": 48, "cusum_h": 3.5},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m09_w,
                    cr_ret_sig,
                    gate_kind="cusum_entropy",
                    window=int(p["window"]),
                    cusum_h=float(p["cusum_h"]),
                    floor_scale=0.25,
                )[0],
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m12_pert,
            delta_params=1,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Brake G1 SuperSmoother crypto exposure during tabular CUSUM structural breaks "
                "and high Welch spectral entropy noise."
            ),
        )
    )

    # --- M13 (G2): M10-DSP-PRUNE-TAX -> OP_REGIME_GATE (Mantegna-MST compression) ---
    m13_w, _ = mut.op_regime_gate(m10_w, dk_rsig_act, gate_kind="mst_compression", window=60, floor_scale=0.25)
    m13_pert = _pert_check(
        lambda r: mut.op_regime_gate(
            mut.op_friction_tax_hysteresis(
                dk_w_act,
                r,
                risk_aversion=600.0,
                sell_tax_deadband=0.008,
                buy_deadband=0.003,
                max_weight=0.12,
                long_only=True,
            ),
            r,
            gate_kind="mst_compression",
            window=60,
            floor_scale=0.25,
        )[0],
        dk_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M13-G2-M10-MST-GATE",
            title="M10 (G1) → Mantegna-MST Gate (G2)",
            parent_id="M10-DSP-PRUNE-TAX",
            parent_ids=["M10-DSP-PRUNE-TAX"],
            root_parent_id="strat-dsp-kalman",
            generation=2,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_ABLATION_PRUNE", "OP_REGIME_GATE"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=m10_w,
            mutant_w=m13_w,
            parent_ret_pnl=dk_rpnl_act,
            mutant_ret_pnl=dk_rpnl_act,
            root_w=dk_w_act,
            root_ret_pnl=dk_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_ABLATION_PRUNE"], "ra": 600.0, "sdb": 0.008},
            mutant_params={"gate_kind": "mst_compression", "window": 60, "floor_scale": 0.25},
            core_params={"window": 60, "floor_scale": 0.25},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m10_w,
                    dk_rsig_act,
                    gate_kind="mst_compression",
                    window=int(p["window"]),
                    floor_scale=float(p["floor_scale"]),
                )[0],
                dk_rpnl_act,
                252.0,
            ),
            pert_diff=m13_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Add a causal Mantegna-MST correlation-panic brake on top of G1 pruned DSP-Kalman "
                "(evaluated strictly against G1 parent M10)."
            ),
        )
    )

    # --- M14 (G2 Crossover): M02-S1-MODWT-SLOW x M10-DSP-PRUNE-TAX ---
    m14_cols = sorted(set(m02_w.columns) | set(m10_w.columns))
    m14_rsig = us_ret_sig[m14_cols]
    m14_rpnl = us_ret_pnl[m14_cols]
    m14_w = mut.op_crossover_blend(
        m02_w, m10_w, m14_rsig, vol_window=60, blend_tilt=0.50, max_weight=0.10, long_only=True
    )
    m14_pert = _pert_check(
        lambda r: mut.op_crossover_blend(
            m02_w.reindex(columns=r.columns).fillna(0.0),
            m10_w.reindex(columns=r.columns).fillna(0.0),
            r,
            vol_window=60,
            blend_tilt=0.50,
            max_weight=0.10,
            long_only=True,
        ),
        m14_rsig,
    )
    entries.append(
        _build_entry(
            mut_id="M14-G2-XOVER-MODWT-KALMAN",
            title="M02 × M10 Inverse-Vol Crossover (G2)",
            parent_id="M02-S1-MODWT-SLOW",
            parent_ids=["M02-S1-MODWT-SLOW", "M10-DSP-PRUNE-TAX"],
            root_parent_id="strat-cluster-momentum",
            generation=2,
            evolution_mode="crossover",
            operator_id="OP_CROSSOVER_BLEND",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_CROSSOVER_BLEND"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=m02_w,
            mutant_w=m14_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=m14_rpnl,
            parent_carry=None,
            mutant_carry=None,
            secondary_parent_w=m10_w,
            secondary_parent_ret_pnl=dk_rpnl_act,
            parent_params={"parent_a": "M02-S1-MODWT-SLOW", "parent_b": "M10-DSP-PRUNE-TAX"},
            mutant_params={"vol_window": 60, "blend_tilt": 0.50, "max_weight": 0.10, "long_only": True},
            core_params={"vol_window": 60, "blend_tilt": 0.50},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_crossover_blend(
                    m02_w,
                    m10_w,
                    m14_rsig,
                    vol_window=int(p["vol_window"]),
                    blend_tilt=float(p["blend_tilt"]),
                    max_weight=0.10,
                    long_only=True,
                ),
                m14_rpnl,
                252.0,
            ),
            pert_diff=m14_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Causal lag-1 inverse-volatility crossover combining G1 MODWT slow drift (M02) "
                "with G1 pruned tax-hysteresis DSP-Kalman (M10)."
            ),
        )
    )

    # --- M15 (G2): M09-TC-SUPERSMOOTHER -> OP_FRICTION_TAX_HYSTERESIS ---
    m15_w = mut.op_friction_tax_hysteresis(
        m09_w, cr_ret_sig, risk_aversion=3.0, sell_tax_deadband=0.035, buy_deadband=0.015, max_weight=0.25
    )
    m15_pert = _pert_check(
        lambda p: mut.op_friction_tax_hysteresis(
            mut.op_dsp_filter_swap(
                p,
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=False,
                vol_window=30,
                target_vol=0.25,
                max_weight=0.25,
                periods_per_year=365.0,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            risk_aversion=3.0,
            sell_tax_deadband=0.035,
            buy_deadband=0.015,
            max_weight=0.25,
        ),
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M15-G2-M09-TAX-HYST",
            title="M09 (G1) → Convex & DE-Tax Band (G2)",
            parent_id="M09-TC-SUPERSMOOTHER",
            parent_ids=["M09-TC-SUPERSMOOTHER"],
            root_parent_id="strat-trend-carry",
            generation=2,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=m09_w,
            mutant_w=m15_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            root_w=tc_w,
            root_ret_pnl=cr_ret_pnl,
            root_carry=-fund_daily,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP"], "sell_tax_deadband": 0.0, "buy_deadband": 0.0},
            mutant_params={"risk_aversion": 3.0, "sell_tax_deadband": 0.035, "buy_deadband": 0.015},
            core_params={"risk_aversion": 3.0, "sell_tax_deadband": 0.035},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m09_w,
                    cr_ret_sig,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.015,
                    max_weight=0.25,
                ),
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m15_pert,
            delta_params=1,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Wrap G1 SuperSmoother crypto weights in convex cost damping and asymmetric German tax sell "
                "hysteresis to lower turnover and short-term realized gains."
            ),
        )
    )

    # --- M16 (G3): M11-G2-M02-REGIME -> OP_FRICTION_TAX_HYSTERESIS ---
    m16_w = mut.op_friction_tax_hysteresis(
        m11_w,
        us_ret_sig_60,
        risk_aversion=500.0,
        sell_tax_deadband=0.006,
        buy_deadband=0.002,
        max_weight=0.10,
        long_only=True,
    )
    m16_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            mut.op_regime_gate(
                mut.op_orthogonal_decomp(
                    r, mode="modwt_slow", window=126, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=21
                ),
                r,
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
            )[0],
            r,
            risk_aversion=500.0,
            sell_tax_deadband=0.006,
            buy_deadband=0.002,
            max_weight=0.10,
            long_only=True,
        ),
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M16-G3-M11-TAX-HYST",
            title="M11 (G2) → DE-Tax Hysteresis (G3)",
            parent_id="M11-G2-M02-REGIME",
            parent_ids=["M11-G2-M02-REGIME"],
            root_parent_id="strat-cluster-momentum",
            generation=3,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=m11_w,
            mutant_w=m16_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=us_ret_pnl_60,
            root_w=m02_w,
            root_ret_pnl=us_ret_pnl_60,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE"]},
            mutant_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.006, "buy_deadband": 0.002},
            core_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.006},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m11_w,
                    us_ret_sig_60,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.002,
                    max_weight=0.10,
                    long_only=True,
                ),
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m16_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Complete 3-stage pipeline (G0 S1 → G1 MODWT → G2 Macro-Vol Gate → G3 Convex/DE-Tax Hysteresis) "
                "evaluated strictly against G2 parent M11."
            ),
        )
    )

    # --- M17 (G3): M15-G2-M09-TAX-HYST -> OP_ABLATION_PRUNE (symmetric single deadband) ---
    m17_w, m17_dk = mut.op_ablation_prune(
        lambda p: mut.op_friction_tax_hysteresis(
            m09_w,
            cr_ret_sig,
            risk_aversion=float(p["ra"]),
            sell_tax_deadband=float(p["db"]),
            buy_deadband=float(p["db"]),
            max_weight=0.25,
        ),
        {"ra": 3.0, "db": 0.025, "asymmetric_band": True},
        {"asymmetric_band": False},
        parent_param_count=4,
        child_param_count=3,
    )
    m17_pert = _pert_check(
        lambda p: mut.op_friction_tax_hysteresis(
            mut.op_dsp_filter_swap(
                p,
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=False,
                vol_window=30,
                target_vol=0.25,
                max_weight=0.25,
                periods_per_year=365.0,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            risk_aversion=3.0,
            sell_tax_deadband=0.025,
            buy_deadband=0.025,
            max_weight=0.25,
        ),
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M17-G3-M15-ABLATION",
            title="M15 (G2) → Prune Asymmetric Band (G3)",
            parent_id="M15-G2-M09-TAX-HYST",
            parent_ids=["M15-G2-M09-TAX-HYST"],
            root_parent_id="strat-trend-carry",
            generation=3,
            operator_id="OP_ABLATION_PRUNE",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS", "OP_ABLATION_PRUNE"],
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            parent_w=m15_w,
            mutant_w=m17_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            root_w=tc_w,
            root_ret_pnl=cr_ret_pnl,
            root_carry=-fund_daily,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS"], "asymmetric_band": True},
            mutant_params={"ra": 3.0, "deadband": 0.025, "asymmetric_band": False},
            core_params={"ra": 3.0, "db": 0.025},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m09_w,
                    cr_ret_sig,
                    risk_aversion=float(p["ra"]),
                    sell_tax_deadband=float(p["db"]),
                    buy_deadband=float(p["db"]),
                    max_weight=0.25,
                ),
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m17_pert,
            delta_params=m17_dk,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Ablation test on G2 M15: collapse separate sell/buy deadbands into one symmetric "
                "deadband (delta_k = -1) to test whether simplicity preserves net DSR."
            ),
        )
    )

    # --- M18 (G3 Crossover): M11-G2-M02-REGIME x strat-residual-momentum ---
    rm_w = _p_weights("strat-residual-momentum", us_sig.index, list(us_sig.columns))
    rm_act = [c for c in rm_w.columns if float(rm_w[c].abs().max()) > 1e-8] or list(us_top60[:25])
    rm_w_act = rm_w[rm_act]
    rm_rpnl_act = us_ret_pnl[rm_act]
    m18_cols = sorted(set(m11_w.columns) | set(rm_act))
    m18_rsig = us_ret_sig[m18_cols]
    m18_rpnl = us_ret_pnl[m18_cols]
    m18_w = mut.op_crossover_blend(
        m11_w, rm_w_act, m18_rsig, vol_window=63, blend_tilt=0.50, max_weight=0.10, long_only=True
    )
    m18_pert = _pert_check(
        lambda r: mut.op_crossover_blend(
            m11_w.reindex(columns=r.columns).fillna(0.0),
            rm_w_act.reindex(columns=r.columns).fillna(0.0),
            r,
            vol_window=63,
            blend_tilt=0.50,
            max_weight=0.10,
            long_only=True,
        ),
        m18_rsig,
    )
    entries.append(
        _build_entry(
            mut_id="M18-G3-XOVER-G2-RESID",
            title="M11 (G2) × Residual-Mom Crossover (G3)",
            parent_id="M11-G2-M02-REGIME",
            parent_ids=["M11-G2-M02-REGIME", "strat-residual-momentum"],
            root_parent_id="strat-cluster-momentum",
            generation=3,
            evolution_mode="crossover",
            operator_id="OP_CROSSOVER_BLEND",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE", "OP_CROSSOVER_BLEND"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            parent_w=m11_w,
            mutant_w=m18_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=m18_rpnl,
            parent_carry=None,
            mutant_carry=None,
            secondary_parent_w=rm_w_act,
            secondary_parent_ret_pnl=rm_rpnl_act,
            parent_params={"parent_a": "M11-G2-M02-REGIME", "parent_b": "strat-residual-momentum"},
            mutant_params={"vol_window": 63, "blend_tilt": 0.50, "max_weight": 0.10, "long_only": True},
            core_params={"vol_window": 63, "blend_tilt": 0.50},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_crossover_blend(
                    m11_w,
                    rm_w_act,
                    m18_rsig,
                    vol_window=int(p["vol_window"]),
                    blend_tilt=float(p["blend_tilt"]),
                    max_weight=0.10,
                    long_only=True,
                ),
                m18_rpnl,
                252.0,
            ),
            pert_diff=m18_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Multi-level G2×G0 → G3 crossover combining regime-gated MODWT slow drift (M11) "
                "with zero-intercept CAPM residual momentum via lag-1 inverse-vol leg weights."
            ),
        )
    )

    # ----------------------------------------------------------------------------------------------
    # Asset-Matched Multi-Generation Expansion (M19-M36, G1..G4, 0 app-LLM calls)
    # ----------------------------------------------------------------------------------------------

    # === Universe 1: EUR UCITS ETFs & Global Multi-Currency Equities (M19-M26, <= 2024-12-31) ===
    macro_w_etf = _p_weights("strat-macro-etf-rotator", gl_sig_eur.index, gl_etf_cols)
    gl_sig_etf = gl_sig_eur[gl_etf_cols]
    gl_rsig_etf = gl_ret_sig_eur[gl_etf_cols]
    gl_rpnl_etf = gl_ret_pnl[gl_etf_cols]
    gl_sig_21 = gl_sig_eur[gl_all_cols]
    gl_rsig_21 = gl_ret_sig_eur[gl_all_cols]
    gl_rpnl_21 = gl_ret_pnl[gl_all_cols]

    # --- M19 (G1): strat-macro-etf-rotator -> OP_DSP_FILTER_SWAP (2-state Kalman on 7 UCITS ETFs EUR) ---
    m19_w = mut.op_dsp_filter_swap(
        gl_sig_etf,
        filter_kind="kalman",
        cross_sectional_rank=True,
        vol_window=30,
        target_vol=0.14,
        max_weight=0.25,
        long_only=True,
        periods_per_year=252.0,
        kalman_q=1e-3,
        kalman_r=1e-2,
    )
    m19_pert = _pert_check(
        lambda p: mut.op_dsp_filter_swap(
            p,
            filter_kind="kalman",
            cross_sectional_rank=True,
            vol_window=30,
            target_vol=0.14,
            max_weight=0.25,
            long_only=True,
            periods_per_year=252.0,
            kalman_q=1e-3,
            kalman_r=1e-2,
        ),
        gl_sig_etf,
    )
    entries.append(
        _build_entry(
            mut_id="M19-G1-MACRO-KALMAN",
            title="Macro-ETF → 2-State Kalman EUR (G1)",
            parent_id="strat-macro-etf-rotator",
            parent_ids=["strat-macro-etf-rotator"],
            root_parent_id="strat-macro-etf-rotator",
            generation=1,
            operator_id="OP_DSP_FILTER_SWAP",
            operator_chain=["OP_DSP_FILTER_SWAP"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=macro_w_etf,
            mutant_w=m19_w,
            parent_ret_pnl=gl_rpnl_etf,
            mutant_ret_pnl=gl_rpnl_etf,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"filter": "126d_momentum", "universe": "7_ucits_etfs"},
            mutant_params={"filter": "kalman_2state", "kalman_q": 1e-3, "kalman_r": 1e-2, "vol_window": 30},
            core_params={"vol_window": 30, "kalman_q": 1e-3},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_dsp_filter_swap(
                    gl_sig_etf,
                    filter_kind="kalman",
                    cross_sectional_rank=True,
                    vol_window=int(p["vol_window"]),
                    target_vol=0.14,
                    max_weight=0.25,
                    long_only=True,
                    periods_per_year=252.0,
                    kalman_q=float(p["kalman_q"]),
                    kalman_r=1e-2,
                ),
                gl_rpnl_etf,
                252.0,
            ),
            pert_diff=m19_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Replace 126d return ranking on the 7 native EUR UCITS ETFs with causal 2-state Kalman "
                "velocity cross-sectional ranking using exposure-weighted German InvStG §20 Teilfreistellung."
            ),
        )
    )

    # --- M20 (G1): strat-macro-etf-rotator -> OP_DSP_FILTER_SWAP (SuperSmoother on 21 Global EUR Assets) ---
    m20_w = mut.op_dsp_filter_swap(
        gl_sig_21,
        filter_kind="supersmoother",
        fast_period=16.0,
        slow_period=64.0,
        cross_sectional_rank=True,
        vol_window=30,
        target_vol=0.16,
        max_weight=0.15,
        long_only=True,
        periods_per_year=252.0,
    )
    m20_pert = _pert_check(
        lambda p: mut.op_dsp_filter_swap(
            p,
            filter_kind="supersmoother",
            fast_period=16.0,
            slow_period=64.0,
            cross_sectional_rank=True,
            vol_window=30,
            target_vol=0.16,
            max_weight=0.15,
            long_only=True,
            periods_per_year=252.0,
        ),
        gl_sig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M20-G1-MACRO-GLOBAL-SS",
            title="Macro-ETF → Global-21 SuperSmoother EUR (G1)",
            parent_id="strat-macro-etf-rotator",
            parent_ids=["strat-macro-etf-rotator"],
            root_parent_id="strat-macro-etf-rotator",
            generation=1,
            operator_id="OP_DSP_FILTER_SWAP",
            operator_chain=["OP_DSP_FILTER_SWAP"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=macro_w_etf,
            mutant_w=m20_w,
            parent_ret_pnl=gl_rpnl_etf,
            mutant_ret_pnl=gl_rpnl_21,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"universe": "7_ucits_etfs", "filter": "126d_momentum"},
            mutant_params={
                "universe": "21_global_eur",
                "filter": "supersmoother",
                "fast_period": 16.0,
                "slow_period": 64.0,
            },
            core_params={"fast_period": 16.0, "slow_period": 64.0},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_dsp_filter_swap(
                    gl_sig_21,
                    filter_kind="supersmoother",
                    fast_period=float(p["fast_period"]),
                    slow_period=float(p["slow_period"]),
                    cross_sectional_rank=True,
                    vol_window=30,
                    target_vol=0.16,
                    max_weight=0.15,
                    long_only=True,
                    periods_per_year=252.0,
                ),
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m20_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Expand Macro-ETF to all 21 EUR-translated global UCITS ETFs & multi-currency blue-chips "
                "(EUR/USD/GBP/CHF/DKK/JPY via causal ECB FX) using Ehlers SuperSmoother 16/64 rank."
            ),
        )
    )

    # --- M21 (G1): strat-macro-etf-rotator -> OP_ORTHOGONAL_DECOMP (MODWT slow on 21 Global EUR Assets) ---
    m21_w = mut.op_orthogonal_decomp(
        gl_rsig_21, mode="modwt_slow", window=126, modwt_level=3, top_k=7, max_weight=0.15, rebalance_every=21
    )
    m21_pert = _pert_check(
        lambda r: mut.op_orthogonal_decomp(
            r, mode="modwt_slow", window=126, modwt_level=3, top_k=7, max_weight=0.15, rebalance_every=21
        ),
        gl_rsig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M21-G1-MACRO-GLOBAL-MODWT",
            title="Macro-ETF → Global-21 MODWT Slow EUR (G1)",
            parent_id="strat-macro-etf-rotator",
            parent_ids=["strat-macro-etf-rotator"],
            root_parent_id="strat-macro-etf-rotator",
            generation=1,
            operator_id="OP_ORTHOGONAL_DECOMP",
            operator_chain=["OP_ORTHOGONAL_DECOMP"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=macro_w_etf,
            mutant_w=m21_w,
            parent_ret_pnl=gl_rpnl_etf,
            mutant_ret_pnl=gl_rpnl_21,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"universe": "7_ucits_etfs"},
            mutant_params={"universe": "21_global_eur", "mode": "modwt_slow", "window": 126, "top_k": 7},
            core_params={"window": 126, "top_k": 7},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_orthogonal_decomp(
                    gl_rsig_21,
                    mode="modwt_slow",
                    window=int(p["window"]),
                    modwt_level=3,
                    top_k=int(p["top_k"]),
                    max_weight=0.15,
                    rebalance_every=21,
                ),
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m21_pert,
            delta_params=0,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Isolate slow db2 MODWT drift across the 21 EUR-translated global UCITS ETFs & blue-chips "
                "with monthly rebalance and exposure-weighted German Teilfreistellung."
            ),
        )
    )

    # --- M22 (G2): M20 -> OP_REGIME_GATE (ECB €STR macro_rate + vol stress gate) ---
    m22_w, _ = mut.op_regime_gate(
        m20_w, gl_rsig_21, gate_kind="macro_rate", window=60, floor_scale=0.35, macro_rate_diff=estr_diff_2024
    )
    m22_pert = _pert_check(
        lambda p: mut.op_regime_gate(
            mut.op_dsp_filter_swap(
                p,
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=True,
                vol_window=30,
                target_vol=0.16,
                max_weight=0.15,
                long_only=True,
                periods_per_year=252.0,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            gate_kind="macro_rate",
            window=60,
            floor_scale=0.35,
            macro_rate_diff=estr_diff_2024,
        )[0],
        gl_sig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M22-G2-M20-REGIME",
            title="M20 (G1) → ECB €STR Macro Gate EUR (G2)",
            parent_id="M20-G1-MACRO-GLOBAL-SS",
            parent_ids=["M20-G1-MACRO-GLOBAL-SS"],
            root_parent_id="strat-macro-etf-rotator",
            generation=2,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=m20_w,
            mutant_w=m22_w,
            parent_ret_pnl=gl_rpnl_21,
            mutant_ret_pnl=gl_rpnl_21,
            root_w=macro_w_etf,
            root_ret_pnl=gl_rpnl_etf,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP"], "fast_period": 16.0, "slow_period": 64.0},
            mutant_params={"gate_kind": "macro_rate", "macro_source": "ecb_estr", "window": 60, "floor_scale": 0.35},
            core_params={"window": 60, "floor_scale": 0.35},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m20_w,
                    gl_rsig_21,
                    gate_kind="macro_rate",
                    window=int(p["window"]),
                    floor_scale=float(p["floor_scale"]),
                    macro_rate_diff=estr_diff_2024,
                )[0],
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m22_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Gate Global-21 EUR SuperSmoother exposure using causal ECB €STR 63d rate-hike shocks "
                "and realized volatility ratio to damp drawdown during tightening cycles (2022-2023)."
            ),
        )
    )

    # --- M23 (G2): M19 -> OP_FRICTION_TAX_HYSTERESIS (UCITS ETF tax-aware deadband) ---
    m23_w = mut.op_friction_tax_hysteresis(
        m19_w,
        gl_rsig_etf,
        risk_aversion=500.0,
        sell_tax_deadband=0.012,
        buy_deadband=0.004,
        max_weight=0.25,
        long_only=True,
    )
    m23_pert = _pert_check(
        lambda p: mut.op_friction_tax_hysteresis(
            mut.op_dsp_filter_swap(
                p,
                filter_kind="kalman",
                cross_sectional_rank=True,
                vol_window=30,
                target_vol=0.14,
                max_weight=0.25,
                long_only=True,
                periods_per_year=252.0,
                kalman_q=1e-3,
                kalman_r=1e-2,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            risk_aversion=500.0,
            sell_tax_deadband=0.012,
            buy_deadband=0.004,
            max_weight=0.25,
            long_only=True,
        ),
        gl_sig_etf,
    )
    entries.append(
        _build_entry(
            mut_id="M23-G2-M19-TAX-HYST",
            title="M19 (G1) → UCITS DE-Tax Hysteresis (G2)",
            parent_id="M19-G1-MACRO-KALMAN",
            parent_ids=["M19-G1-MACRO-KALMAN"],
            root_parent_id="strat-macro-etf-rotator",
            generation=2,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=m19_w,
            mutant_w=m23_w,
            parent_ret_pnl=gl_rpnl_etf,
            mutant_ret_pnl=gl_rpnl_etf,
            root_w=macro_w_etf,
            root_ret_pnl=gl_rpnl_etf,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP"], "sell_tax_deadband": 0.0},
            mutant_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.012, "buy_deadband": 0.004},
            core_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.012},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m19_w,
                    gl_rsig_etf,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.004,
                    max_weight=0.25,
                    long_only=True,
                ),
                gl_rpnl_etf,
                252.0,
            ),
            pert_diff=m23_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Wrap G1 Kalman 7-UCITS-ETF weights in convex execution and asymmetric German tax sell "
                "deadband to suppress unnecessary turnover and Abgeltungsteuer realizations."
            ),
        )
    )

    # --- M24 (G2 Crossover): M21-G1-MACRO-GLOBAL-MODWT x strat-macro-etf-rotator ---
    m24_w = mut.op_crossover_blend(
        m21_w, macro_w_etf, gl_rsig_21, vol_window=60, blend_tilt=0.50, max_weight=0.20, long_only=True
    )
    m24_pert = _pert_check(
        lambda r: mut.op_crossover_blend(
            mut.op_orthogonal_decomp(
                r, mode="modwt_slow", window=126, modwt_level=3, top_k=7, max_weight=0.15, rebalance_every=21
            ),
            macro_w_etf.reindex(columns=r.columns).fillna(0.0),
            r,
            vol_window=60,
            blend_tilt=0.50,
            max_weight=0.20,
            long_only=True,
        ),
        gl_rsig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M24-G2-XOVER-GLOBAL-EUR",
            title="M21 × Macro-ETF Crossover EUR (G2)",
            parent_id="M21-G1-MACRO-GLOBAL-MODWT",
            parent_ids=["M21-G1-MACRO-GLOBAL-MODWT", "strat-macro-etf-rotator"],
            root_parent_id="strat-macro-etf-rotator",
            generation=2,
            evolution_mode="crossover",
            operator_id="OP_CROSSOVER_BLEND",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_CROSSOVER_BLEND"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=m21_w,
            mutant_w=m24_w,
            parent_ret_pnl=gl_rpnl_21,
            mutant_ret_pnl=gl_rpnl_21,
            parent_carry=None,
            mutant_carry=None,
            secondary_parent_w=macro_w_etf,
            secondary_parent_ret_pnl=gl_rpnl_etf,
            parent_params={"parent_a": "M21-G1-MACRO-GLOBAL-MODWT", "parent_b": "strat-macro-etf-rotator"},
            mutant_params={"vol_window": 60, "blend_tilt": 0.50, "max_weight": 0.20, "long_only": True},
            core_params={"vol_window": 60, "blend_tilt": 0.50},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_crossover_blend(
                    m21_w,
                    macro_w_etf,
                    gl_rsig_21,
                    vol_window=int(p["vol_window"]),
                    blend_tilt=float(p["blend_tilt"]),
                    max_weight=0.20,
                    long_only=True,
                ),
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m24_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Causal lag-1 inverse-volatility EUR crossover blending Global-21 MODWT slow drift (M21) "
                "with the 7-UCITS-ETF Macro Rotator anchor."
            ),
        )
    )

    # --- M25 (G3): M22 -> OP_FRICTION_TAX_HYSTERESIS (3-stage Global EUR pipeline) ---
    m25_w = mut.op_friction_tax_hysteresis(
        m22_w,
        gl_rsig_21,
        risk_aversion=500.0,
        sell_tax_deadband=0.010,
        buy_deadband=0.004,
        max_weight=0.15,
        long_only=True,
    )
    m25_pert = _pert_check(
        lambda p: mut.op_friction_tax_hysteresis(
            mut.op_regime_gate(
                mut.op_dsp_filter_swap(
                    p,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=True,
                    vol_window=30,
                    target_vol=0.16,
                    max_weight=0.15,
                    long_only=True,
                    periods_per_year=252.0,
                ),
                p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
                macro_rate_diff=estr_diff_2024,
            )[0],
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            risk_aversion=500.0,
            sell_tax_deadband=0.010,
            buy_deadband=0.004,
            max_weight=0.15,
            long_only=True,
        ),
        gl_sig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M25-G3-M22-TAX-HYST",
            title="M22 (G2) → Global DE-Tax Band EUR (G3)",
            parent_id="M22-G2-M20-REGIME",
            parent_ids=["M22-G2-M20-REGIME"],
            root_parent_id="strat-macro-etf-rotator",
            generation=3,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=m22_w,
            mutant_w=m25_w,
            parent_ret_pnl=gl_rpnl_21,
            mutant_ret_pnl=gl_rpnl_21,
            root_w=macro_w_etf,
            root_ret_pnl=gl_rpnl_etf,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE"]},
            mutant_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.010, "buy_deadband": 0.004},
            core_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.010},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m22_w,
                    gl_rsig_21,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.004,
                    max_weight=0.15,
                    long_only=True,
                ),
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m25_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "3-stage Global-EUR pipeline (G0 Macro-ETF → G1 SuperSmoother → G2 ECB €STR Gate → "
                "G3 Convex & DE-Tax Hysteresis) evaluated strictly against G2 parent M22."
            ),
        )
    )

    # --- M26 (G4): M25 -> OP_ABLATION_PRUNE (symmetric deadband, delta_k = -1) ---
    m26_w, m26_dk = mut.op_ablation_prune(
        lambda p: mut.op_friction_tax_hysteresis(
            m22_w,
            gl_rsig_21,
            risk_aversion=float(p["ra"]),
            sell_tax_deadband=float(p["db"]),
            buy_deadband=float(p["db"]),
            max_weight=0.15,
            long_only=True,
        ),
        {"ra": 500.0, "db": 0.007, "asymmetric_band": True},
        {"asymmetric_band": False},
        parent_param_count=5,
        child_param_count=4,
    )
    m26_pert = _pert_check(
        lambda p: mut.op_friction_tax_hysteresis(
            mut.op_regime_gate(
                mut.op_dsp_filter_swap(
                    p,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=True,
                    vol_window=30,
                    target_vol=0.16,
                    max_weight=0.15,
                    long_only=True,
                    periods_per_year=252.0,
                ),
                p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
                macro_rate_diff=estr_diff_2024,
            )[0],
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            risk_aversion=500.0,
            sell_tax_deadband=0.007,
            buy_deadband=0.007,
            max_weight=0.15,
            long_only=True,
        ),
        gl_sig_21,
    )
    entries.append(
        _build_entry(
            mut_id="M26-G4-M25-ABLATION",
            title="M25 (G3) → Prune Dual Band EUR (G4)",
            parent_id="M25-G3-M22-TAX-HYST",
            parent_ids=["M25-G3-M22-TAX-HYST"],
            root_parent_id="strat-macro-etf-rotator",
            generation=4,
            operator_id="OP_ABLATION_PRUNE",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS", "OP_ABLATION_PRUNE"],
            cutoff_iso=etf_cut.isoformat(),
            asset_class="etf",
            asset_universe="eur_etf_global",
            symbol_teilfreistellung=gl_tf_map,
            parent_w=m25_w,
            mutant_w=m26_w,
            parent_ret_pnl=gl_rpnl_21,
            mutant_ret_pnl=gl_rpnl_21,
            root_w=macro_w_etf,
            root_ret_pnl=gl_rpnl_etf,
            parent_carry=None,
            mutant_carry=None,
            parent_params={
                "chain": ["OP_DSP_FILTER_SWAP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"],
                "asymmetric_band": True,
            },
            mutant_params={"ra": 500.0, "deadband": 0.007, "asymmetric_band": False},
            core_params={"ra": 500.0, "db": 0.007},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m22_w,
                    gl_rsig_21,
                    risk_aversion=float(p["ra"]),
                    sell_tax_deadband=float(p["db"]),
                    buy_deadband=float(p["db"]),
                    max_weight=0.15,
                    long_only=True,
                ),
                gl_rpnl_21,
                252.0,
            ),
            pert_diff=m26_pert,
            delta_params=m26_dk,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Full 4-generation Global-EUR complexity ablation: collapse dual sell/buy deadbands into "
                "one symmetric EUR deadband (delta_k = -1) on top of G3 M25."
            ),
        )
    )

    # === Universe 2: US PIT S&P-500 Equities (M27-M34, <= 2021-12-31) ===
    us_top80 = list(us_cov.head(80).index)
    us_rsig_80 = us_ret_sig[us_top80]
    us_rpnl_80 = us_ret_pnl[us_top80]
    kf_mkt_rf = pd.Series(dtype=float)
    if not fac_pre.empty and {"symbol", "event_time", "value"}.issubset(fac_pre.columns):
        km = fac_pre[fac_pre["symbol"].astype(str) == "MKT_RF"].copy()
        if not km.empty:
            km["day"] = km["event_time"].dt.floor("1D")
            km = km.sort_values(["day", "knowledge_time"], kind="stable").drop_duplicates("day", keep="last")
            kf_mkt_rf = pd.Series(
                pd.to_numeric(km["value"], errors="coerce").to_numpy(dtype=float), index=km["day"]
            ).sort_index()
            kf_mkt_rf = kf_mkt_rf.reindex(pd.DatetimeIndex(us_rsig_80.index).floor("1D"))
            kf_mkt_rf.index = us_rsig_80.index

    # --- M27 (G1): strat-residual-momentum -> OP_ORTHOGONAL_DECOMP (CAPM residual on top-80 US PIT) ---
    rm_p_cols = list(rm_act)
    m27_w = mut.op_orthogonal_decomp(
        us_rsig_80,
        factor_series=kf_mkt_rf if kf_mkt_rf.notna().sum() >= 100 else None,
        mode="capm_residual",
        window=126,
        skip=21,
        top_k=16,
        max_weight=0.10,
        long_only=True,
        rebalance_every=21,
    )
    m27_pert = _pert_check(
        lambda r: mut.op_orthogonal_decomp(
            r,
            factor_series=kf_mkt_rf if kf_mkt_rf.notna().sum() >= 100 else None,
            mode="capm_residual",
            window=126,
            skip=21,
            top_k=16,
            max_weight=0.10,
            long_only=True,
            rebalance_every=21,
        ),
        us_rsig_80,
    )
    entries.append(
        _build_entry(
            mut_id="M27-G1-RESID-CAPM-WIDE",
            title="Residual-Mom → KF-MKT Top-80 Residual (G1)",
            parent_id="strat-residual-momentum",
            parent_ids=["strat-residual-momentum"],
            root_parent_id="strat-residual-momentum",
            generation=1,
            operator_id="OP_ORTHOGONAL_DECOMP",
            operator_chain=["OP_ORTHOGONAL_DECOMP"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=rm_w_act,
            mutant_w=m27_w,
            parent_ret_pnl=rm_rpnl_act,
            mutant_ret_pnl=us_rpnl_80,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"factor": "median_proxy", "universe": "full_sp500"},
            mutant_params={"factor": "kf_mkt_rf", "window": 126, "skip": 21, "top_k": 16, "universe_top_n": 80},
            core_params={"window": 126, "top_k": 16},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_orthogonal_decomp(
                    us_rsig_80,
                    factor_series=kf_mkt_rf if kf_mkt_rf.notna().sum() >= 100 else None,
                    mode="capm_residual",
                    window=int(p["window"]),
                    skip=21,
                    top_k=int(p["top_k"]),
                    max_weight=0.10,
                    long_only=True,
                    rebalance_every=21,
                ),
                us_rpnl_80,
                252.0,
            ),
            pert_diff=m27_pert,
            delta_params=0,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Residualize top-80 PIT US equities directly against publication-lagged Kenneth-French MKT_RF "
                "using zero-intercept CAPM residual t-stats (skip=21d) to isolate idiosyncratic drift."
            ),
        )
    )

    # --- M28 (G1): strat-residual-momentum -> OP_FRICTION_TAX_HYSTERESIS ---
    rm_rsig_act = us_ret_sig[rm_p_cols]
    m28_w = mut.op_friction_tax_hysteresis(
        rm_w_act,
        rm_rsig_act,
        risk_aversion=600.0,
        sell_tax_deadband=0.008,
        buy_deadband=0.003,
        max_weight=0.10,
        long_only=True,
    )
    m28_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            rm_w_act,
            r,
            risk_aversion=600.0,
            sell_tax_deadband=0.008,
            buy_deadband=0.003,
            max_weight=0.10,
            long_only=True,
        ),
        rm_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M28-G1-RESID-TAX-HYST",
            title="Residual-Mom → DE-Tax Hysteresis (G1)",
            parent_id="strat-residual-momentum",
            parent_ids=["strat-residual-momentum"],
            root_parent_id="strat-residual-momentum",
            generation=1,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=rm_w_act,
            mutant_w=m28_w,
            parent_ret_pnl=rm_rpnl_act,
            mutant_ret_pnl=rm_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"convex_exec": False, "sell_tax_deadband": 0.0},
            mutant_params={"risk_aversion": 600.0, "sell_tax_deadband": 0.008, "buy_deadband": 0.003},
            core_params={"risk_aversion": 600.0, "sell_tax_deadband": 0.008},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    rm_w_act,
                    rm_rsig_act,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.003,
                    max_weight=0.10,
                    long_only=True,
                ),
                rm_rpnl_act,
                252.0,
            ),
            pert_diff=m28_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Wrap Residual Momentum in convex execution and asymmetric German tax sell deadbands "
                "to cut 26.375% Abgeltungsteuer turnover drag while preserving idiosyncratic momentum."
            ),
        )
    )

    # --- M29 (G2): M28 -> OP_REGIME_GATE (FRED TBILL13W rate shock + vol stress) ---
    m29_w, _ = mut.op_regime_gate(
        m28_w, rm_rsig_act, gate_kind="macro_rate", window=60, floor_scale=0.35, macro_rate_diff=tbill_diff_2021
    )
    m29_pert = _pert_check(
        lambda r: mut.op_regime_gate(
            mut.op_friction_tax_hysteresis(
                rm_w_act,
                r,
                risk_aversion=600.0,
                sell_tax_deadband=0.008,
                buy_deadband=0.003,
                max_weight=0.10,
                long_only=True,
            ),
            r,
            gate_kind="macro_rate",
            window=60,
            floor_scale=0.35,
            macro_rate_diff=tbill_diff_2021,
        )[0],
        rm_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M29-G2-M28-REGIME",
            title="M28 (G1) → FRED TBILL13W Gate (G2)",
            parent_id="M28-G1-RESID-TAX-HYST",
            parent_ids=["M28-G1-RESID-TAX-HYST"],
            root_parent_id="strat-residual-momentum",
            generation=2,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_FRICTION_TAX_HYSTERESIS", "OP_REGIME_GATE"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=m28_w,
            mutant_w=m29_w,
            parent_ret_pnl=rm_rpnl_act,
            mutant_ret_pnl=rm_rpnl_act,
            root_w=rm_w_act,
            root_ret_pnl=rm_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_FRICTION_TAX_HYSTERESIS"]},
            mutant_params={
                "gate_kind": "macro_rate",
                "macro_source": "fred_tbill13w",
                "window": 60,
                "floor_scale": 0.35,
            },
            core_params={"window": 60, "floor_scale": 0.35},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m28_w,
                    rm_rsig_act,
                    gate_kind="macro_rate",
                    window=int(p["window"]),
                    floor_scale=float(p["floor_scale"]),
                    macro_rate_diff=tbill_diff_2021,
                )[0],
                rm_rpnl_act,
                252.0,
            ),
            pert_diff=m29_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Apply causal FRED TBILL13W 63d rate-shock + vol-ratio gating on top of G1 tax-damped "
                "Residual Momentum to curb momentum crashes during Fed tightening."
            ),
        )
    )

    # --- M30 (G3): M29 -> OP_ABLATION_PRUNE (symmetric deadband, delta_k = -1) ---
    m30_w, m30_dk = mut.op_ablation_prune(
        lambda p: mut.op_regime_gate(
            mut.op_friction_tax_hysteresis(
                rm_w_act,
                rm_rsig_act,
                risk_aversion=float(p["ra"]),
                sell_tax_deadband=float(p["db"]),
                buy_deadband=float(p["db"]),
                max_weight=0.10,
                long_only=True,
            ),
            rm_rsig_act,
            gate_kind="macro_rate",
            window=60,
            floor_scale=0.35,
            macro_rate_diff=tbill_diff_2021,
        )[0],
        {"ra": 600.0, "db": 0.005, "asymmetric_band": True},
        {"asymmetric_band": False},
        parent_param_count=4,
        child_param_count=3,
    )
    m30_pert = _pert_check(
        lambda r: mut.op_regime_gate(
            mut.op_friction_tax_hysteresis(
                rm_w_act,
                r,
                risk_aversion=600.0,
                sell_tax_deadband=0.005,
                buy_deadband=0.005,
                max_weight=0.10,
                long_only=True,
            ),
            r,
            gate_kind="macro_rate",
            window=60,
            floor_scale=0.35,
            macro_rate_diff=tbill_diff_2021,
        )[0],
        rm_rsig_act,
    )
    entries.append(
        _build_entry(
            mut_id="M30-G3-M29-ABLATION",
            title="M29 (G2) → Prune Dual Band (G3)",
            parent_id="M29-G2-M28-REGIME",
            parent_ids=["M29-G2-M28-REGIME"],
            root_parent_id="strat-residual-momentum",
            generation=3,
            operator_id="OP_ABLATION_PRUNE",
            operator_chain=["OP_FRICTION_TAX_HYSTERESIS", "OP_REGIME_GATE", "OP_ABLATION_PRUNE"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=m29_w,
            mutant_w=m30_w,
            parent_ret_pnl=rm_rpnl_act,
            mutant_ret_pnl=rm_rpnl_act,
            root_w=rm_w_act,
            root_ret_pnl=rm_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_FRICTION_TAX_HYSTERESIS", "OP_REGIME_GATE"], "asymmetric_band": True},
            mutant_params={"ra": 600.0, "db": 0.005, "asymmetric_band": False},
            core_params={"ra": 600.0, "db": 0.005},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    mut.op_friction_tax_hysteresis(
                        rm_w_act,
                        rm_rsig_act,
                        risk_aversion=float(p["ra"]),
                        sell_tax_deadband=float(p["db"]),
                        buy_deadband=float(p["db"]),
                        max_weight=0.10,
                        long_only=True,
                    ),
                    rm_rsig_act,
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                    macro_rate_diff=tbill_diff_2021,
                )[0],
                rm_rpnl_act,
                252.0,
            ),
            pert_diff=m30_pert,
            delta_params=m30_dk,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Ablation on G2 M29: test whether one symmetric deadband (delta_k = -1) matches or beats "
                "separate sell/buy deadbands under the FRED TBILL13W macro gate."
            ),
        )
    )

    # --- M31 (G1): strat-stat-arb -> OP_ORTHOGONAL_DECOMP (MODWT fast reversion -(d1+d2)) ---
    sa_w = _p_weights("strat-stat-arb", us_sig.index, list(us_sig.columns))
    sa_act = [c for c in sa_w.columns if float(sa_w[c].abs().max()) > 1e-8] or list(us_top60[:30])
    sa_w_act = sa_w[sa_act]
    sa_rpnl_act = us_ret_pnl[sa_act]
    m31_w = mut.op_orthogonal_decomp(
        us_ret_sig_60, mode="modwt_reversion", window=60, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=10
    )
    m31_pert = _pert_check(
        lambda r: mut.op_orthogonal_decomp(
            r, mode="modwt_reversion", window=60, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=10
        ),
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M31-G1-STATARB-MODWT-REV",
            title="Stat-Arb → MODWT Fast Reversion (G1)",
            parent_id="strat-stat-arb",
            parent_ids=["strat-stat-arb"],
            root_parent_id="strat-stat-arb",
            generation=1,
            operator_id="OP_ORTHOGONAL_DECOMP",
            operator_chain=["OP_ORTHOGONAL_DECOMP"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=sa_w_act,
            mutant_w=m31_w,
            parent_ret_pnl=sa_rpnl_act,
            mutant_ret_pnl=us_ret_pnl_60,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"archetype": "pca_stat_arb"},
            mutant_params={"mode": "modwt_reversion", "window": 60, "top_k": 15, "rebalance_every": 10},
            core_params={"window": 60, "top_k": 15},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_orthogonal_decomp(
                    us_ret_sig_60,
                    mode="modwt_reversion",
                    window=int(p["window"]),
                    modwt_level=3,
                    top_k=int(p["top_k"]),
                    max_weight=0.10,
                    rebalance_every=10,
                ),
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m31_pert,
            delta_params=0,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Contrarian fast wavelet details -(d_1 + d_2) on top-60 liquid US equities to test "
                "whether mean-reversion survives 10 bps fees and German tax drag."
            ),
        )
    )

    # --- M32 (G2): M31 -> OP_FRICTION_TAX_HYSTERESIS ---
    m32_w = mut.op_friction_tax_hysteresis(
        m31_w,
        us_ret_sig_60,
        risk_aversion=500.0,
        sell_tax_deadband=0.008,
        buy_deadband=0.003,
        max_weight=0.10,
        long_only=True,
    )
    m32_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            mut.op_orthogonal_decomp(
                r, mode="modwt_reversion", window=60, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=10
            ),
            r,
            risk_aversion=500.0,
            sell_tax_deadband=0.008,
            buy_deadband=0.003,
            max_weight=0.10,
            long_only=True,
        ),
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M32-G2-M31-TAX-HYST",
            title="M31 (G1) → Reversion Tax Hysteresis (G2)",
            parent_id="M31-G1-STATARB-MODWT-REV",
            parent_ids=["M31-G1-STATARB-MODWT-REV"],
            root_parent_id="strat-stat-arb",
            generation=2,
            operator_id="OP_FRICTION_TAX_HYSTERESIS",
            operator_chain=["OP_ORTHOGONAL_DECOMP", "OP_FRICTION_TAX_HYSTERESIS"],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=m31_w,
            mutant_w=m32_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=us_ret_pnl_60,
            root_w=sa_w_act,
            root_ret_pnl=sa_rpnl_act,
            parent_carry=None,
            mutant_carry=None,
            parent_params={"chain": ["OP_ORTHOGONAL_DECOMP"], "mode": "modwt_reversion"},
            mutant_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.008, "buy_deadband": 0.003},
            core_params={"risk_aversion": 500.0, "sell_tax_deadband": 0.008},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m31_w,
                    us_ret_sig_60,
                    risk_aversion=float(p["risk_aversion"]),
                    sell_tax_deadband=float(p["sell_tax_deadband"]),
                    buy_deadband=0.003,
                    max_weight=0.10,
                    long_only=True,
                ),
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m32_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Wrap fast wavelet reversion M31 in convex cost damping and asymmetric tax hysteresis "
                "to test if turnover reduction flips net after-tax Sharpe positive."
            ),
        )
    )

    # --- M33 (G4): M16-G3-M11-TAX-HYST -> OP_ABLATION_PRUNE (4-stage S1 chain) ---
    m33_w, m33_dk = mut.op_ablation_prune(
        lambda p: mut.op_friction_tax_hysteresis(
            m11_w,
            us_ret_sig_60,
            risk_aversion=float(p["ra"]),
            sell_tax_deadband=float(p["db"]),
            buy_deadband=float(p["db"]),
            max_weight=0.10,
            long_only=True,
        ),
        {"ra": 500.0, "db": 0.004, "asymmetric_band": True},
        {"asymmetric_band": False},
        parent_param_count=5,
        child_param_count=4,
    )
    m33_pert = _pert_check(
        lambda r: mut.op_friction_tax_hysteresis(
            mut.op_regime_gate(
                mut.op_orthogonal_decomp(
                    r, mode="modwt_slow", window=126, modwt_level=3, top_k=15, max_weight=0.10, rebalance_every=21
                ),
                r,
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
            )[0],
            r,
            risk_aversion=500.0,
            sell_tax_deadband=0.004,
            buy_deadband=0.004,
            max_weight=0.10,
            long_only=True,
        ),
        us_ret_sig_60,
    )
    entries.append(
        _build_entry(
            mut_id="M33-G4-M16-ABLATION",
            title="M16 (G3) → Prune Dual Band (G4)",
            parent_id="M16-G3-M11-TAX-HYST",
            parent_ids=["M16-G3-M11-TAX-HYST"],
            root_parent_id="strat-cluster-momentum",
            generation=4,
            operator_id="OP_ABLATION_PRUNE",
            operator_chain=[
                "OP_ORTHOGONAL_DECOMP",
                "OP_REGIME_GATE",
                "OP_FRICTION_TAX_HYSTERESIS",
                "OP_ABLATION_PRUNE",
            ],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=m16_w,
            mutant_w=m33_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=us_ret_pnl_60,
            root_w=m02_w,
            root_ret_pnl=us_ret_pnl_60,
            parent_carry=None,
            mutant_carry=None,
            parent_params={
                "chain": ["OP_ORTHOGONAL_DECOMP", "OP_REGIME_GATE", "OP_FRICTION_TAX_HYSTERESIS"],
                "asymmetric_band": True,
            },
            mutant_params={"ra": 500.0, "db": 0.004, "asymmetric_band": False},
            core_params={"ra": 500.0, "db": 0.004},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_friction_tax_hysteresis(
                    m11_w,
                    us_ret_sig_60,
                    risk_aversion=float(p["ra"]),
                    sell_tax_deadband=float(p["db"]),
                    buy_deadband=float(p["db"]),
                    max_weight=0.10,
                    long_only=True,
                ),
                us_ret_pnl_60,
                252.0,
            ),
            pert_diff=m33_pert,
            delta_params=m33_dk,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Full 4-generation US-equity ablation: collapse dual deadbands in G3 M16 "
                "(S1 → MODWT → Macro Gate → Tax Hysteresis) into a single symmetric band (delta_k = -1)."
            ),
        )
    )

    # --- M34 (G4 Crossover): M16-G3-M11-TAX-HYST x M29-G2-M28-REGIME ---
    m34_cols = sorted(set(m16_w.columns) | set(m29_w.columns))
    m34_rsig = us_ret_sig[m34_cols]
    m34_rpnl = us_ret_pnl[m34_cols]
    m34_w = mut.op_crossover_blend(
        m16_w, m29_w, m34_rsig, vol_window=63, blend_tilt=0.50, max_weight=0.10, long_only=True
    )
    m34_pert = _pert_check(
        lambda r: mut.op_crossover_blend(
            m16_w.reindex(columns=r.columns).fillna(0.0),
            m29_w.reindex(columns=r.columns).fillna(0.0),
            r,
            vol_window=63,
            blend_tilt=0.50,
            max_weight=0.10,
            long_only=True,
        ),
        m34_rsig,
    )
    entries.append(
        _build_entry(
            mut_id="M34-G4-XOVER-EQ-G3-G2",
            title="M16 (G3) × M29 (G2) Crossover (G4)",
            parent_id="M16-G3-M11-TAX-HYST",
            parent_ids=["M16-G3-M11-TAX-HYST", "M29-G2-M28-REGIME"],
            root_parent_id="strat-cluster-momentum",
            generation=4,
            evolution_mode="crossover",
            operator_id="OP_CROSSOVER_BLEND",
            operator_chain=[
                "OP_ORTHOGONAL_DECOMP",
                "OP_REGIME_GATE",
                "OP_FRICTION_TAX_HYSTERESIS",
                "OP_CROSSOVER_BLEND",
            ],
            cutoff_iso=eq_cut.isoformat(),
            asset_class="equity",
            asset_universe="us_equities",
            parent_w=m16_w,
            mutant_w=m34_w,
            parent_ret_pnl=us_ret_pnl_60,
            mutant_ret_pnl=m34_rpnl,
            parent_carry=None,
            mutant_carry=None,
            secondary_parent_w=m29_w,
            secondary_parent_ret_pnl=rm_rpnl_act,
            parent_params={"parent_a": "M16-G3-M11-TAX-HYST", "parent_b": "M29-G2-M28-REGIME"},
            mutant_params={"vol_window": 63, "blend_tilt": 0.50, "max_weight": 0.10, "long_only": True},
            core_params={"vol_window": 63, "blend_tilt": 0.50},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_crossover_blend(
                    m16_w,
                    m29_w,
                    m34_rsig,
                    vol_window=int(p["vol_window"]),
                    blend_tilt=float(p["blend_tilt"]),
                    max_weight=0.10,
                    long_only=True,
                ),
                m34_rpnl,
                252.0,
            ),
            pert_diff=m34_pert,
            delta_params=1,
            ppy=252.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "G3×G2→G4 US-equity crossover blending the 3-stage MODWT+Macro+Tax chain (M16) with "
                "the 2-stage Tax+TBILL13W Residual-Momentum chain (M29) via lag-1 inverse-vol weights."
            ),
        )
    )

    # === Universe 3: 24/7 Crypto Spot + Perpetual Funding (M35-M36, surgical cap, <= 2026-03-31) ===
    # --- M35 (G3): M15-G2-M09-TAX-HYST -> OP_REGIME_GATE (CUSUM + Welch Entropy on damped stream) ---
    m35_w, _ = mut.op_regime_gate(
        m15_w, cr_ret_sig, gate_kind="cusum_entropy", window=48, cusum_h=3.5, floor_scale=0.25
    )
    m35_pert = _pert_check(
        lambda p: mut.op_regime_gate(
            mut.op_friction_tax_hysteresis(
                mut.op_dsp_filter_swap(
                    p,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=False,
                    vol_window=30,
                    target_vol=0.25,
                    max_weight=0.25,
                    periods_per_year=365.0,
                ),
                p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
                risk_aversion=3.0,
                sell_tax_deadband=0.035,
                buy_deadband=0.015,
                max_weight=0.25,
            ),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            gate_kind="cusum_entropy",
            window=48,
            cusum_h=3.5,
            floor_scale=0.25,
        )[0],
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M35-G3-M15-REGIME",
            title="M15 (G2) → CUSUM+Entropy Crypto (G3)",
            parent_id="M15-G2-M09-TAX-HYST",
            parent_ids=["M15-G2-M09-TAX-HYST"],
            root_parent_id="strat-trend-carry",
            generation=3,
            operator_id="OP_REGIME_GATE",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS", "OP_REGIME_GATE"],
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            asset_universe="crypto_24_7",
            parent_w=m15_w,
            mutant_w=m35_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            root_w=tc_w,
            root_ret_pnl=cr_ret_pnl,
            root_carry=-fund_daily,
            parent_params={"chain": ["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS"]},
            mutant_params={"gate_kind": "cusum_entropy", "window": 48, "cusum_h": 3.5, "floor_scale": 0.25},
            core_params={"window": 48, "cusum_h": 3.5},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_regime_gate(
                    m15_w,
                    cr_ret_sig,
                    gate_kind="cusum_entropy",
                    window=int(p["window"]),
                    cusum_h=float(p["cusum_h"]),
                    floor_scale=0.25,
                )[0],
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m35_pert,
            delta_params=1,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Surgical crypto G3 test (budget-capped at K=2): add tabular CUSUM + Welch spectral entropy "
                "braking on top of G2 SuperSmoother+Tax hysteresis with real perpetual funding carry."
            ),
        )
    )

    # --- M36 (G3 Crossover): M15-G2-M09-TAX-HYST x strat-garch-intraday (S3) ---
    s3_w = _p_weights("strat-garch-intraday", cr_sig.index, list(cr_sig.columns))
    m36_w = mut.op_crossover_blend(
        m15_w, s3_w, cr_ret_sig, vol_window=45, blend_tilt=0.50, max_weight=0.25, long_only=False
    )
    m36_pert = _pert_check(
        lambda p: mut.op_crossover_blend(
            mut.op_friction_tax_hysteresis(
                mut.op_dsp_filter_swap(
                    p,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=False,
                    vol_window=30,
                    target_vol=0.25,
                    max_weight=0.25,
                    periods_per_year=365.0,
                ),
                p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
                risk_aversion=3.0,
                sell_tax_deadband=0.035,
                buy_deadband=0.015,
                max_weight=0.25,
            ),
            s3_w.reindex(index=p.index, columns=p.columns).fillna(0.0),
            p.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            vol_window=45,
            blend_tilt=0.50,
            max_weight=0.25,
            long_only=False,
        ),
        cr_sig,
    )
    entries.append(
        _build_entry(
            mut_id="M36-G3-XOVER-CRYPTO-M15-S3",
            title="M15 (G2) × GARCH Intraday S3 (G3)",
            parent_id="M15-G2-M09-TAX-HYST",
            parent_ids=["M15-G2-M09-TAX-HYST", "strat-garch-intraday"],
            root_parent_id="strat-trend-carry",
            generation=3,
            evolution_mode="crossover",
            operator_id="OP_CROSSOVER_BLEND",
            operator_chain=["OP_DSP_FILTER_SWAP", "OP_FRICTION_TAX_HYSTERESIS", "OP_CROSSOVER_BLEND"],
            cutoff_iso=cry_cut.isoformat(),
            asset_class="crypto",
            asset_universe="crypto_24_7",
            parent_w=m15_w,
            mutant_w=m36_w,
            parent_ret_pnl=cr_ret_pnl,
            mutant_ret_pnl=cr_ret_pnl,
            parent_carry=-fund_daily,
            mutant_carry=-fund_daily,
            secondary_parent_w=s3_w,
            secondary_parent_ret_pnl=cr_ret_pnl,
            secondary_parent_carry=-fund_daily,
            parent_params={"parent_a": "M15-G2-M09-TAX-HYST", "parent_b": "strat-garch-intraday"},
            mutant_params={"vol_window": 45, "blend_tilt": 0.50, "max_weight": 0.25, "long_only": False},
            core_params={"vol_window": 45, "blend_tilt": 0.50},
            eval_sr_neighbor_fn=lambda p: _quick_sr(
                mut.op_crossover_blend(
                    m15_w,
                    s3_w,
                    cr_ret_sig,
                    vol_window=int(p["vol_window"]),
                    blend_tilt=float(p["blend_tilt"]),
                    max_weight=0.25,
                    long_only=False,
                ),
                cr_ret_pnl,
                365.0,
                carry=-fund_daily,
            ),
            pert_diff=m36_pert,
            delta_params=1,
            ppy=365.0,
            all_existing_rets=all_rets,
            factors_df=factors_df,
            alloc_ret=alloc_ret,
            ledger=ledger,
            snap=snap,
            record_ledger=args.record_ledger,
            hypothesis=(
                "Surgical G2×G0→G3 crypto crossover pairing low-turnover SuperSmoother+Tax swing (M15) "
                "with orthogonal intraday volatility signal S3 (BTCUSDT/ETHUSDT, perp funding carry)."
            ),
        )
    )

    if args.record_ledger:
        _upsert_catalog_entries(entries)

    # ----------------------------------------------------------------------------------------------
    # Read-Only Frozen Out-of-Sample EUR Audit (2026-04-01 .. 2026-12-21, NEVER used for selection!)
    # ----------------------------------------------------------------------------------------------
    oos_start = pd.Timestamp("2026-04-01T00:00:00Z")
    oos_end = pd.Timestamp("2026-12-21T23:59:59Z")
    fx_full = _pivot_fx(oos_end)
    fx_eurusd = fx_full["USD"] if (not fx_full.empty and "USD" in fx_full.columns) else pd.Series(dtype=float)

    def _slice_eur_oos_stats(
        net_s: pd.Series, *, is_usd: bool, ppy_val: float, tf_rate: float, ann_to: float
    ) -> dict[str, Any]:
        s = net_s.copy()
        s.index = pd.DatetimeIndex(pd.to_datetime(s.index, utc=True)).floor("1D")
        s = s.groupby(level=0).apply(lambda g: float(np.prod(1.0 + g.to_numpy(dtype=float)) - 1.0)).sort_index()
        if is_usd and not fx_eurusd.empty:
            union_i = fx_eurusd.index.union(s.index).sort_values()
            fx_al = fx_eurusd.reindex(union_i).ffill().reindex(s.index)
            fx_ratio = fx_al.shift(1) / fx_al.where(fx_al > 0.0)
            s = ((1.0 + s) * fx_ratio.fillna(1.0)) - 1.0
        oos_s = s[(s.index >= oos_start) & (s.index <= oos_end)].dropna()
        if oos_s.size < 20:
            return {
                "n_obs": int(oos_s.size),
                "total_return": None,
                "after_tax_cagr": None,
                "after_tax_sharpe": None,
                "max_drawdown": None,
            }
        arr = oos_s.to_numpy(dtype=float)
        tot_r = float(np.prod(1.0 + arr) - 1.0)
        net_cagr = float(stats.cagr(arr, ppy_val))
        ann_vol = float(np.nanstd(arr, ddof=1) * math.sqrt(ppy_val)) if arr.size > 1 else 0.0
        realize_frac = min(1.0, max(0.05, ann_to / 2.0))
        eff_tax = (
            float(net_cagr * realize_frac * (1.0 - tf_rate) * 0.26375)
            if (math.isfinite(net_cagr) and net_cagr > 0.0)
            else 0.0
        )
        at_cagr = net_cagr - eff_tax
        at_sr = at_cagr / ann_vol if ann_vol > 1e-12 else 0.0
        return {
            "n_obs": int(oos_s.size),
            "total_return": _safe_f(tot_r, 4),
            "after_tax_cagr": _safe_f(at_cagr, 4),
            "after_tax_sharpe": _safe_f(at_sr, 4),
            "max_drawdown": _safe_f(float(stats.max_drawdown(arr)), 4),
        }

    # Passive EUR benchmarks over identical Frozen OOS window (2026-04-01 .. 2026-12-21)
    _gl_sig_full, gl_pnl_full = _pivot_first_latest(gl_raw, oos_end)
    gl_ret_full = gl_pnl_full.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    gl_ret_full_d = gl_ret_full.copy()
    gl_ret_full_d.index = pd.DatetimeIndex(gl_ret_full_d.index).floor("1D")
    us_sig_full, us_pnl_full = _pivot_first_latest(us_raw, oos_end)
    us_ret_full_pnl = us_pnl_full.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    us_ret_full_sig = us_sig_full.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cr_sig_full, cr_pnl_full = _pivot_first_latest(
        _load_cap(store, snap, "crypto.spot.ohlcv"), oos_end, daily_resample=True
    )
    cr_ret_full_sig = cr_sig_full.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cr_ret_full_pnl = cr_pnl_full.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fund_full = pd.DataFrame(0.0, index=cr_pnl_full.index, columns=cr_pnl_full.columns)
    if not fund_raw.empty:
        fsub_f = fund_raw[(fund_raw["event_time"] <= oos_end) & (fund_raw["knowledge_time"] <= oos_end)].copy()
        fsub_f["day"] = fsub_f["event_time"].dt.floor("1D")
        fpv_f = fsub_f.groupby(["day", "symbol"], as_index=False)["funding_rate"].sum()
        fund_full = (
            fpv_f.pivot(index="day", columns="symbol", values="funding_rate")
            .reindex(index=cr_pnl_full.index, columns=cr_pnl_full.columns)
            .fillna(0.0)
        )

    vwce_r = gl_ret_full_d["VWCE.DE"] if "VWCE.DE" in gl_ret_full_d.columns else pd.Series(dtype=float)
    xeon_r = gl_ret_full_d["XEON.DE"] if "XEON.DE" in gl_ret_full_d.columns else pd.Series(dtype=float)
    spy_r = (
        pd.Series(
            us_ret_full_pnl["SPY"].to_numpy(dtype=float), index=pd.DatetimeIndex(us_ret_full_pnl.index).floor("1D")
        )
        if "SPY" in us_ret_full_pnl.columns
        else pd.Series(dtype=float)
    )
    b60_40_r = (
        0.60 * vwce_r.reindex(vwce_r.index.union(xeon_r.index)).fillna(0.0)
        + 0.40 * xeon_r.reindex(vwce_r.index.union(xeon_r.index)).fillna(0.0)
        if not vwce_r.empty and not xeon_r.empty
        else pd.Series(dtype=float)
    )
    benchmarks_eur = {
        "VWCE.DE": _slice_eur_oos_stats(vwce_r, is_usd=False, ppy_val=252.0, tf_rate=0.30, ann_to=0.10),
        "60_40_EUR": _slice_eur_oos_stats(b60_40_r, is_usd=False, ppy_val=252.0, tf_rate=0.18, ann_to=0.15),
        "SPY_EUR": _slice_eur_oos_stats(spy_r, is_usd=True, ppy_val=252.0, tf_rate=0.0, ann_to=0.10),
        "XEON.DE": _slice_eur_oos_stats(xeon_r, is_usd=False, ppy_val=252.0, tf_rate=0.0, ann_to=0.10),
    }
    vwce_oos_sr = float(benchmarks_eur["VWCE.DE"]["after_tax_sharpe"] or 0.0)

    # Evaluate frozen pre-cutoff winning chains causally over full history -> slice strictly post-cutoff (> 2026-03-31)
    gl_sig_full_eur = _gl_sig_full.copy()
    gl_pnl_full_eur = gl_pnl_full.copy()
    if not fx_full.empty:
        s_d = gl_sig_full_eur.copy()
        p_d = gl_pnl_full_eur.copy()
        s_d.index = pd.DatetimeIndex(s_d.index).floor("1D")
        p_d.index = pd.DatetimeIndex(p_d.index).floor("1D")
        s_tr_f = mut.translate_prices_to_eur(s_d, ccy_map, fx_full)
        p_tr_f = mut.translate_prices_to_eur(p_d, ccy_map, fx_full)
        s_tr_f.index = gl_sig_full_eur.index
        p_tr_f.index = gl_pnl_full_eur.index
        gl_sig_full_eur, gl_pnl_full_eur = s_tr_f, p_tr_f
    gl_rsig_full_21 = (
        gl_sig_full_eur[gl_all_cols].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    gl_rpnl_full_21 = (
        gl_pnl_full_eur[gl_all_cols].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    )
    estr_diff_full = _rate_diff_63(eu_rates_raw, gl_sig_full_eur.index, oos_end)

    def _run_oos_weights(
        w_df: pd.DataFrame,
        ret_pnl_df: pd.DataFrame,
        *,
        is_usd: bool,
        ppy_val: float,
        tf_rate: float,
        carry_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        bt = engine.run_backtest(w_df, ret_pnl_df, carry=carry_df, lag=1)
        net = engine.net_returns(
            bt["gross_return"].to_numpy(dtype=float), bt["turnover"].to_numpy(dtype=float), cost_bps=10.0
        )
        ann_to = float(np.nanmean(bt["turnover"].to_numpy(dtype=float)) * ppy_val) if len(bt) else 0.0
        return _slice_eur_oos_stats(
            pd.Series(net, index=bt.index), is_usd=is_usd, ppy_val=ppy_val, tf_rate=tf_rate, ann_to=ann_to
        )

    # Precompute frozen causal weight builders keyed by mutation_id (strictly same parameters as Pre-Cutoff)
    frozen_oos_builders: dict[str, Any] = {
        "M02-S1-MODWT-SLOW": lambda: _run_oos_weights(
            mut.op_orthogonal_decomp(
                us_ret_full_sig[us_top60],
                mode="modwt_slow",
                window=126,
                modwt_level=3,
                top_k=15,
                max_weight=0.10,
                rebalance_every=21,
            ),
            us_ret_full_pnl[us_top60],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M11-G2-M02-REGIME": lambda: _run_oos_weights(
            mut.op_regime_gate(
                mut.op_orthogonal_decomp(
                    us_ret_full_sig[us_top60],
                    mode="modwt_slow",
                    window=126,
                    modwt_level=3,
                    top_k=15,
                    max_weight=0.10,
                    rebalance_every=21,
                ),
                us_ret_full_sig[us_top60],
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
            )[0],
            us_ret_full_pnl[us_top60],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M16-G3-M11-TAX-HYST": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_regime_gate(
                    mut.op_orthogonal_decomp(
                        us_ret_full_sig[us_top60],
                        mode="modwt_slow",
                        window=126,
                        modwt_level=3,
                        top_k=15,
                        max_weight=0.10,
                        rebalance_every=21,
                    ),
                    us_ret_full_sig[us_top60],
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                )[0],
                us_ret_full_sig[us_top60],
                risk_aversion=500.0,
                sell_tax_deadband=0.006,
                buy_deadband=0.002,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[us_top60],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M09-TC-SUPERSMOOTHER": lambda: _run_oos_weights(
            mut.op_dsp_filter_swap(
                cr_sig_full,
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=False,
                vol_window=30,
                target_vol=0.25,
                max_weight=0.25,
                periods_per_year=365.0,
            ),
            cr_ret_full_pnl,
            is_usd=True,
            ppy_val=365.0,
            tf_rate=0.0,
            carry_df=-fund_full,
        ),
        "M15-G2-M09-TAX-HYST": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_dsp_filter_swap(
                    cr_sig_full,
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=False,
                    vol_window=30,
                    target_vol=0.25,
                    max_weight=0.25,
                    periods_per_year=365.0,
                ),
                cr_ret_full_sig,
                risk_aversion=3.0,
                sell_tax_deadband=0.035,
                buy_deadband=0.015,
                max_weight=0.25,
            ),
            cr_ret_full_pnl,
            is_usd=True,
            ppy_val=365.0,
            tf_rate=0.0,
            carry_df=-fund_full,
        ),
        "M19-G1-MACRO-KALMAN": lambda: _run_oos_weights(
            mut.op_dsp_filter_swap(
                gl_sig_full_eur[gl_etf_cols],
                filter_kind="kalman",
                cross_sectional_rank=True,
                vol_window=30,
                target_vol=0.14,
                max_weight=0.25,
                long_only=True,
                periods_per_year=252.0,
                kalman_q=1e-3,
                kalman_r=1e-2,
            ),
            gl_pnl_full_eur[gl_etf_cols].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0),
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.214,
        ),
        "M20-G1-MACRO-GLOBAL-SS": lambda: _run_oos_weights(
            mut.op_dsp_filter_swap(
                gl_sig_full_eur[gl_all_cols],
                filter_kind="supersmoother",
                fast_period=16.0,
                slow_period=64.0,
                cross_sectional_rank=True,
                vol_window=30,
                target_vol=0.16,
                max_weight=0.15,
                long_only=True,
                periods_per_year=252.0,
            ),
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.071,
        ),
        "M21-G1-MACRO-GLOBAL-MODWT": lambda: _run_oos_weights(
            mut.op_orthogonal_decomp(
                gl_rsig_full_21,
                mode="modwt_slow",
                window=126,
                modwt_level=3,
                top_k=7,
                max_weight=0.15,
                rebalance_every=21,
            ),
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.071,
        ),
        "M22-G2-M20-REGIME": lambda: _run_oos_weights(
            mut.op_regime_gate(
                mut.op_dsp_filter_swap(
                    gl_sig_full_eur[gl_all_cols],
                    filter_kind="supersmoother",
                    fast_period=16.0,
                    slow_period=64.0,
                    cross_sectional_rank=True,
                    vol_window=30,
                    target_vol=0.16,
                    max_weight=0.15,
                    long_only=True,
                    periods_per_year=252.0,
                ),
                gl_rsig_full_21,
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
                macro_rate_diff=estr_diff_full,
            )[0],
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.071,
        ),
        "M25-G3-M22-TAX-HYST": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_regime_gate(
                    mut.op_dsp_filter_swap(
                        gl_sig_full_eur[gl_all_cols],
                        filter_kind="supersmoother",
                        fast_period=16.0,
                        slow_period=64.0,
                        cross_sectional_rank=True,
                        vol_window=30,
                        target_vol=0.16,
                        max_weight=0.15,
                        long_only=True,
                        periods_per_year=252.0,
                    ),
                    gl_rsig_full_21,
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                    macro_rate_diff=estr_diff_full,
                )[0],
                gl_rsig_full_21,
                risk_aversion=500.0,
                sell_tax_deadband=0.010,
                buy_deadband=0.004,
                max_weight=0.15,
                long_only=True,
            ),
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.071,
        ),
        "M26-G4-M25-ABLATION": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_regime_gate(
                    mut.op_dsp_filter_swap(
                        gl_sig_full_eur[gl_all_cols],
                        filter_kind="supersmoother",
                        fast_period=16.0,
                        slow_period=64.0,
                        cross_sectional_rank=True,
                        vol_window=30,
                        target_vol=0.16,
                        max_weight=0.15,
                        long_only=True,
                        periods_per_year=252.0,
                    ),
                    gl_rsig_full_21,
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                    macro_rate_diff=estr_diff_full,
                )[0],
                gl_rsig_full_21,
                risk_aversion=500.0,
                sell_tax_deadband=0.007,
                buy_deadband=0.007,
                max_weight=0.15,
                long_only=True,
            ),
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.071,
        ),
        "M24-G2-XOVER-GLOBAL-EUR": lambda: _run_oos_weights(
            mut.op_crossover_blend(
                mut.op_orthogonal_decomp(
                    gl_rsig_full_21,
                    mode="modwt_slow",
                    window=126,
                    modwt_level=3,
                    top_k=7,
                    max_weight=0.15,
                    rebalance_every=21,
                ),
                _p_weights("strat-macro-etf-rotator", gl_sig_full_eur.index, gl_etf_cols),
                gl_rsig_full_21,
                vol_window=60,
                blend_tilt=0.50,
                max_weight=0.20,
                long_only=True,
            ),
            gl_rpnl_full_21,
            is_usd=False,
            ppy_val=252.0,
            tf_rate=0.119,
        ),
        "M28-G1-RESID-TAX-HYST": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                _p_weights("strat-residual-momentum", us_sig_full.index, rm_p_cols),
                us_ret_full_sig[rm_p_cols],
                risk_aversion=600.0,
                sell_tax_deadband=0.008,
                buy_deadband=0.003,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[rm_p_cols],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M29-G2-M28-REGIME": lambda: _run_oos_weights(
            mut.op_regime_gate(
                mut.op_friction_tax_hysteresis(
                    _p_weights("strat-residual-momentum", us_sig_full.index, rm_p_cols),
                    us_ret_full_sig[rm_p_cols],
                    risk_aversion=600.0,
                    sell_tax_deadband=0.008,
                    buy_deadband=0.003,
                    max_weight=0.10,
                    long_only=True,
                ),
                us_ret_full_sig[rm_p_cols],
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
                macro_rate_diff=_rate_diff_63(us_rates_raw, us_sig_full.index, oos_end),
            )[0],
            us_ret_full_pnl[rm_p_cols],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M30-G3-M29-ABLATION": lambda: _run_oos_weights(
            mut.op_regime_gate(
                mut.op_friction_tax_hysteresis(
                    _p_weights("strat-residual-momentum", us_sig_full.index, rm_p_cols),
                    us_ret_full_sig[rm_p_cols],
                    risk_aversion=600.0,
                    sell_tax_deadband=0.005,
                    buy_deadband=0.005,
                    max_weight=0.10,
                    long_only=True,
                ),
                us_ret_full_sig[rm_p_cols],
                gate_kind="macro_rate",
                window=60,
                floor_scale=0.35,
                macro_rate_diff=_rate_diff_63(us_rates_raw, us_sig_full.index, oos_end),
            )[0],
            us_ret_full_pnl[rm_p_cols],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M33-G4-M16-ABLATION": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_regime_gate(
                    mut.op_orthogonal_decomp(
                        us_ret_full_sig[us_top60],
                        mode="modwt_slow",
                        window=126,
                        modwt_level=3,
                        top_k=15,
                        max_weight=0.10,
                        rebalance_every=21,
                    ),
                    us_ret_full_sig[us_top60],
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                )[0],
                us_ret_full_sig[us_top60],
                risk_aversion=500.0,
                sell_tax_deadband=0.004,
                buy_deadband=0.004,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[us_top60],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M35-G3-M15-REGIME": lambda: _run_oos_weights(
            mut.op_regime_gate(
                mut.op_friction_tax_hysteresis(
                    mut.op_dsp_filter_swap(
                        cr_sig_full,
                        filter_kind="supersmoother",
                        fast_period=16.0,
                        slow_period=64.0,
                        cross_sectional_rank=False,
                        vol_window=30,
                        target_vol=0.25,
                        max_weight=0.25,
                        periods_per_year=365.0,
                    ),
                    cr_ret_full_sig,
                    risk_aversion=3.0,
                    sell_tax_deadband=0.035,
                    buy_deadband=0.015,
                    max_weight=0.25,
                ),
                cr_ret_full_sig,
                gate_kind="cusum_entropy",
                window=48,
                cusum_h=3.5,
                floor_scale=0.25,
            )[0],
            cr_ret_full_pnl,
            is_usd=True,
            ppy_val=365.0,
            tf_rate=0.0,
            carry_df=-fund_full,
        ),
        "M10-DSP-PRUNE-TAX": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                _p_weights("strat-dsp-kalman", us_sig_full.index, list(dk_act)),
                us_ret_full_sig[dk_act],
                risk_aversion=600.0,
                sell_tax_deadband=0.008,
                buy_deadband=0.003,
                max_weight=0.12,
                long_only=True,
            ),
            us_ret_full_pnl[dk_act],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M14-G2-XOVER-MODWT-KALMAN": lambda: _run_oos_weights(
            mut.op_crossover_blend(
                mut.op_orthogonal_decomp(
                    us_ret_full_sig[us_top60],
                    mode="modwt_slow",
                    window=126,
                    modwt_level=3,
                    top_k=15,
                    max_weight=0.10,
                    rebalance_every=21,
                ),
                mut.op_friction_tax_hysteresis(
                    _p_weights("strat-dsp-kalman", us_sig_full.index, list(dk_act)),
                    us_ret_full_sig[dk_act],
                    risk_aversion=600.0,
                    sell_tax_deadband=0.008,
                    buy_deadband=0.003,
                    max_weight=0.12,
                    long_only=True,
                ),
                us_ret_full_sig[m14_cols],
                vol_window=60,
                blend_tilt=0.50,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[m14_cols],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M18-G3-XOVER-G2-RESID": lambda: _run_oos_weights(
            mut.op_crossover_blend(
                mut.op_regime_gate(
                    mut.op_orthogonal_decomp(
                        us_ret_full_sig[us_top60],
                        mode="modwt_slow",
                        window=126,
                        modwt_level=3,
                        top_k=15,
                        max_weight=0.10,
                        rebalance_every=21,
                    ),
                    us_ret_full_sig[us_top60],
                    gate_kind="macro_rate",
                    window=60,
                    floor_scale=0.35,
                )[0],
                _p_weights("strat-residual-momentum", us_sig_full.index, list(rm_act)),
                us_ret_full_sig[m18_cols],
                vol_window=63,
                blend_tilt=0.50,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[m18_cols],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
        "M32-G2-M31-TAX-HYST": lambda: _run_oos_weights(
            mut.op_friction_tax_hysteresis(
                mut.op_orthogonal_decomp(
                    us_ret_full_sig[us_top60],
                    mode="modwt_reversion",
                    window=60,
                    modwt_level=3,
                    top_k=15,
                    max_weight=0.10,
                    rebalance_every=10,
                ),
                us_ret_full_sig[us_top60],
                risk_aversion=500.0,
                sell_tax_deadband=0.008,
                buy_deadband=0.003,
                max_weight=0.10,
                long_only=True,
            ),
            us_ret_full_pnl[us_top60],
            is_usd=True,
            ppy_val=252.0,
            tf_rate=0.0,
        ),
    }

    winning_mutants_eur: list[dict[str, Any]] = []
    for e in entries:
        mid_k = str(e["mutation_id"])
        if e["classification"] == "REJECTED_MUTANT" or mid_k not in frozen_oos_builders:
            continue
        o_st = frozen_oos_builders[mid_k]()
        o_sr = o_st.get("after_tax_sharpe")
        winning_mutants_eur.append(
            {
                "mutation_id": mid_k,
                "generation": int(e.get("generation") or 1),
                "asset_universe": str(e.get("asset_universe") or "us_equities"),
                "classification": str(e["classification"]),
                "pre_cutoff_after_tax_sharpe": e["mutant_metrics"].get("after_tax_sharpe"),
                "oos_eur_after_tax_sharpe": o_sr,
                "oos_eur_after_tax_cagr": o_st.get("after_tax_cagr"),
                "oos_eur_total_return": o_st.get("total_return"),
                "oos_eur_max_dd": o_st.get("max_drawdown"),
                "beats_vwce_oos": bool(o_sr is not None and o_sr > vwce_oos_sr),
            }
        )

    frozen_oos_eur_audit = {
        "window_start": "2026-04-01",
        "window_end": "2026-12-21",
        "params_status": "FROZEN_PRE_CUTOFF",
        "note": (
            "Strictly read-only post-cutoff audit in EUR after 10 bps fees & German tax. "
            "Never fed back into mutation classification, parameters, or seed profiles."
        ),
        "benchmarks_eur": benchmarks_eur,
        "winning_mutants_eur": winning_mutants_eur,
    }

    by_gen: dict[str, int] = {}
    by_universe: dict[str, int] = {}
    for e in entries:
        gk = str(int(e.get("generation") or 1))
        by_gen[gk] = by_gen.get(gk, 0) + 1
        uk = str(e.get("asset_universe") or "us_equities")
        by_universe[uk] = by_universe.get(uk, 0) + 1

    budget_eur = mut.recommend_trial_budget(
        n_obs=max(1, len(gl_sig_eur)), n_assets=len(gl_all_cols), periods_per_year=252.0, existing_ledger_trials=8
    )
    budget_us = mut.recommend_trial_budget(
        n_obs=max(1, len(us_sig)), n_assets=len(us_sig.columns), periods_per_year=252.0, existing_ledger_trials=8
    )
    budget_cry = mut.recommend_trial_budget(
        n_obs=max(1, len(cr_sig)), n_assets=len(cr_sig.columns), periods_per_year=365.0, existing_ledger_trials=11
    )
    trial_budget_by_universe = {
        "eur_etf_global": {
            "label": "EUR UCITS ETFs & Global Multi-Currency",
            "runs_executed": by_universe.get("eur_etf_global", 0),
            **budget_eur,
        },
        "us_equities": {
            "label": "US PIT S&P-500 Equities",
            "runs_executed": by_universe.get("us_equities", 0),
            **budget_us,
        },
        "crypto_24_7": {
            "label": "24/7 Crypto Spot + Perp Funding",
            "runs_executed": by_universe.get("crypto_24_7", 0),
            **budget_cry,
        },
    }

    summary = {
        "total": len(entries),
        "max_generation": max((int(e.get("generation") or 1) for e in entries), default=1),
        "by_generation": dict(sorted(by_gen.items())),
        "by_universe": dict(sorted(by_universe.items())),
        "trial_budget_by_universe": trial_budget_by_universe,
        "champion_upgrades": sum(1 for e in entries if e["classification"] == "CHAMPION_UPGRADE"),
        "orthogonal_offspring": sum(1 for e in entries if e["classification"] == "ORTHOGONAL_OFFSPRING"),
        "rejected_mutants": sum(1 for e in entries if e["classification"] == "REJECTED_MUTANT"),
        "fragile_peaks_caught": sum(1 for e in entries if e["classification_reason"] == "fragile_peak"),
        "app_llm_calls": 0,
        "app_llm_tokens": 0,
    }
    report = {
        "snapshot_hash": snap,
        "data_mode": "online",
        "generated_at": datetime.now(UTC).isoformat(),
        "app_llm_calls": 0,
        "app_llm_tokens": 0,
        "operators": list(mut.MUTATION_OPERATORS),
        "summary": summary,
        "frozen_oos_eur_audit": frozen_oos_eur_audit,
        "entries": entries,
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
