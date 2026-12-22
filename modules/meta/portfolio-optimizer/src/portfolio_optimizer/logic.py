"""Pure causal logic for M8 5-method portfolio proposals and monthly walk-forward backtest."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from qsp_core.portfolio import (
    OPTIMIZER_METHODS,
    diversification_ratio,
    effective_n,
    etf_overlap,
    ledoit_wolf,
    lookthrough_breakdown,
    rc_dispersion,
    solve_rebalance,
)
from qsp_core.tax_de import TEILFREISTELLUNG_RATES, _fund_category, estimate_order_tax_impact
from qsp_core.trials import config_id

DEFAULTS: dict[str, Any] = {
    "lookback_days": 252,
    "risk_aversion": 4.0,
    "mean_shrinkage": 0.5,
    "fixed_fee_eur": 1.0,
    "min_rebalance_delta_eur": 50.0,
    "max_weight": 0.35,
    "default_method": "erc",
    "grid_lookbacks": [126, 252],
}

ALL_PROPOSAL_METHODS: tuple[str, ...] = ("hold_current", "equal_weight", *OPTIMIZER_METHODS)


def _to_utc(ts: Any) -> pd.Timestamp:
    p = pd.Timestamp(ts)
    return p.tz_localize("UTC") if p.tzinfo is None else p.tz_convert("UTC")


def build_eur_returns(
    eq_df: pd.DataFrame,
    crypto_df: pd.DataFrame | None,
    fx_df: pd.DataFrame,
    as_of: pd.Timestamp,
    vintage: str = "latest",
) -> pd.DataFrame:
    """Build causal EUR daily simple returns wide DataFrame strictly bounded by ``<= as_of``.

    ``vintage="first_release"`` selects the earliest known row per key for signal/covariance estimation
    (eliminating retroactive dividend/revision leakage), while ``vintage="latest"`` marks realized P&L.
    """
    cutoff = _to_utc(as_of)
    keep_mode = "first" if vintage == "first_release" else "last"

    def _select(df: pd.DataFrame | None, keys: list[str]) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
        out["knowledge_time"] = pd.to_datetime(out["knowledge_time"], utc=True)
        out = out[(out["event_time"] <= cutoff) & (out["knowledge_time"] <= cutoff)]
        if out.empty:
            return out
        return out.sort_values([*keys, "knowledge_time"]).drop_duplicates(keys, keep=keep_mode)

    fx = _select(fx_df, ["symbol", "event_time"])
    fx_wide = pd.DataFrame()
    if not fx.empty:
        fx["day"] = fx["event_time"].dt.normalize()
        fx_wide = fx.pivot_table(index="day", columns="symbol", values="rate", aggfunc="last").sort_index()

    parts: list[pd.DataFrame] = []
    eq = _select(eq_df, ["symbol", "event_time"])
    if not eq.empty:
        eq["day"] = eq["event_time"].dt.normalize()
        eq["px"] = eq["adj_close"].astype(float) if "adj_close" in eq.columns else eq["close"].astype(float)
        eq["ccy"] = eq["currency"].fillna("EUR").astype(str).str.upper() if "currency" in eq.columns else "EUR"
        parts.append(eq[["symbol", "day", "px", "ccy"]])

    cr = _select(crypto_df, ["symbol", "event_time"])
    if not cr.empty:
        cr["day"] = cr["event_time"].dt.normalize()
        cr_d = cr.sort_values("event_time").groupby(["symbol", "day"], as_index=False).agg(px=("close", "last"))
        cr_d["ccy"] = "USD"
        parts.append(cr_d[["symbol", "day", "px", "ccy"]])

    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    all_days = sorted(set(combined["day"]) | (set(fx_wide.index) if not fx_wide.empty else set()))
    fx_aligned = fx_wide.reindex(all_days).ffill() if not fx_wide.empty else pd.DataFrame(index=all_days)
    rates = np.ones(len(combined), dtype=float)
    for ccy in combined["ccy"].unique():
        if ccy == "EUR":
            continue
        mask = (combined["ccy"] == ccy).to_numpy()
        if ccy in fx_aligned.columns:
            mapped = combined.loc[mask, "day"].map(fx_aligned[ccy]).astype(float).to_numpy()
            rates[mask] = np.where(np.isfinite(mapped) & (mapped > 0.0), mapped, np.nan)
        else:
            rates[mask] = np.nan

    combined["px_eur"] = combined["px"].astype(float).to_numpy() / rates
    combined = combined.dropna(subset=["px_eur"])
    combined = combined[combined["px_eur"] > 0.0]
    px_wide = combined.pivot_table(index="day", columns="symbol", values="px_eur", aggfunc="last").sort_index()
    return px_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)


def _latest_estr(rates_df: pd.DataFrame | None, as_of: pd.Timestamp) -> float:
    if rates_df is None or rates_df.empty:
        return 0.0
    cutoff = _to_utc(as_of)
    df = rates_df.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["knowledge_time"] = pd.to_datetime(df["knowledge_time"], utc=True)
    df = df[(df["event_time"] <= cutoff) & (df["knowledge_time"] <= cutoff)]
    if df.empty:
        return 0.0
    df = df.sort_values(["event_time", "knowledge_time"])
    return float(df["value"].iloc[-1])


def _market_prior_weights(
    symbols: list[str],
    asset_classes: list[str],
    current_eur: np.ndarray,
    etf_holdings_df: pd.DataFrame | None,
) -> np.ndarray:
    """Derive Black-Litterman market prior anchored on the broadest world ETF (e.g. VWCE.DE)."""
    n = len(symbols)
    if n == 0:
        return np.zeros(0, dtype=float)
    base = np.full(n, 1.0 / n, dtype=float)
    if etf_holdings_df is not None and not etf_holdings_df.empty:
        counts = etf_holdings_df.groupby("symbol")["holding_symbol"].nunique()
        broadest = str(counts.idxmax()) if not counts.empty else ""
        if broadest in symbols:
            w = np.full(n, 0.2 / max(n, 1), dtype=float)
            b_idx = symbols.index(broadest)
            w[b_idx] = 0.50
            for i, ac in enumerate(asset_classes):
                if ac == "etf" and i != b_idx:
                    w[i] = max(w[i], 0.15)
            return w / w.sum()
    if current_eur.sum() > 0.0:
        w = np.maximum(current_eur, 0.0)
        return (w + 0.05 * w.mean()) / (w.sum() + 0.05 * n * w.mean())
    return base


def _estimate_moments(
    rets: pd.DataFrame, symbols: list[str], lookback_days: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return annualized ``(mu, cov_lw, shrinkage)`` over the trailing window."""
    n = len(symbols)
    if n == 0:
        return np.zeros(0), np.zeros((0, 0)), 0.0
    sub = rets.reindex(columns=symbols).tail(max(int(lookback_days), 30)).fillna(0.0)
    if len(sub) < 10:
        return np.zeros(n), np.eye(n) * 0.04, 1.0
    x = sub.to_numpy(dtype=float)
    cov_d, shrink = ledoit_wolf(x)
    # Identify symbols with zero return variance (e.g. non_tradable placeholders) cleanly.
    cov_ann = cov_d * 252.0
    mu_ann = x.mean(axis=0) * 252.0
    return mu_ann, cov_ann, float(shrink)


def build_eur_last_prices(
    equities_df: pd.DataFrame,
    crypto_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    as_of: pd.Timestamp,
) -> dict[str, float]:
    """Latest causal EUR close price per symbol strictly on or before ``as_of``."""
    cutoff = _to_utc(as_of)
    fx_wide = pd.DataFrame()
    if fx_df is not None and not fx_df.empty:
        fx = fx_df.copy()
        fx["event_time"] = pd.to_datetime(fx["event_time"], utc=True)
        fx["knowledge_time"] = pd.to_datetime(fx["knowledge_time"], utc=True)
        fx = fx[(fx["event_time"] <= cutoff) & (fx["knowledge_time"] <= cutoff)]
        if not fx.empty:
            fx = fx.sort_values(["symbol", "event_time", "knowledge_time"]).drop_duplicates(
                ["symbol", "event_time"], keep="last"
            )
            fx["day"] = fx["event_time"].dt.normalize()
            fx_wide = fx.pivot_table(index="day", columns="symbol", values="rate", aggfunc="last").sort_index()
    parts: list[pd.DataFrame] = []
    for df_in, ccy_default in ((equities_df, "EUR"), (crypto_df, "USD")):
        if df_in is None or df_in.empty:
            continue
        sub = df_in.copy()
        sub["event_time"] = pd.to_datetime(sub["event_time"], utc=True)
        sub["knowledge_time"] = pd.to_datetime(sub["knowledge_time"], utc=True)
        sub = sub[(sub["event_time"] <= cutoff) & (sub["knowledge_time"] <= cutoff)]
        if sub.empty:
            continue
        sub = sub.sort_values(["symbol", "event_time", "knowledge_time"]).drop_duplicates(["symbol"], keep="last")
        sub["day"] = sub["event_time"].dt.normalize()
        sub["px"] = pd.to_numeric(sub["close"], errors="coerce")
        sub["ccy"] = sub["currency"].astype(str) if "currency" in sub.columns else ccy_default
        parts.append(sub[["symbol", "day", "px", "ccy"]])
    if not parts:
        return {}
    comb = pd.concat(parts, ignore_index=True).dropna(subset=["px"])
    comb = comb[comb["px"] > 0.0]
    if comb.empty:
        return {}
    out: dict[str, float] = {}
    for row in comb.to_dict(orient="records"):
        sym = str(row["symbol"]).upper()
        px = float(row["px"])
        ccy = str(row["ccy"] or "EUR").upper()
        if ccy == "EUR":
            out[sym] = round(px, 4)
        elif not fx_wide.empty and ccy in fx_wide.columns:
            ser = fx_wide[ccy].dropna()
            ser = ser[ser.index <= row["day"]]
            rate = float(ser.iloc[-1]) if not ser.empty else float("nan")
            if np.isfinite(rate) and rate > 0.0:
                out[sym] = round(px / rate, 4)
    return out


def propose(
    holdings_df: pd.DataFrame,
    rets_eur: pd.DataFrame,
    rates_df: pd.DataFrame | None,
    etf_holdings_df: pd.DataFrame,
    instruments_df: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    extra_symbols: list[str] | None = None,
    methods: list[str] | None = None,
    cash_inflow_eur: float = 0.0,
    fixed_fee_eur: float = 1.0,
    min_rebalance_delta_eur: float = 50.0,
    max_weight: float = 0.35,
    lookback_days: int = 252,
    risk_aversion: float = 4.0,
    mean_shrinkage: float = 0.5,
    class_caps: dict[str, float] | None = None,
    views: list[dict[str, Any]] | None = None,
    buy_only: bool = False,
    tax_aware: bool = False,
    pauschbetrag_remaining_eur: float = 1000.0,
    last_prices_eur: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute stateless side-by-side rebalance proposals for all 5 optimizers + Hold Current + 1/N."""
    cutoff = _to_utc(as_of)
    inst_map: dict[str, dict[str, Any]] = {}
    if not instruments_df.empty:
        for r in instruments_df.to_dict(orient="records"):
            inst_map[str(r["symbol"])] = r

    # Combine current holdings with active basket & what-if symbols.
    by_sym: dict[str, dict[str, Any]] = {}
    if holdings_df is not None and not holdings_df.empty:
        for row in holdings_df.to_dict(orient="records"):
            sym = str(row["symbol"])
            by_sym[sym] = {
                "symbol": sym,
                "isin": str(row.get("isin") or inst_map.get(sym, {}).get("isin") or ""),
                "name": str(row.get("name") or inst_map.get(sym, {}).get("name") or sym),
                "status": str(row.get("status") or "tradable"),
                "asset_class": str(row.get("asset_class") or inst_map.get(sym, {}).get("asset_class") or "equity"),
                "current_eur": max(float(row.get("value_eur") or 0.0), 0.0),
                "unrealized_return_pct": float(row.get("unrealized_return_pct") or 0.0),
                "sector": str(row.get("sector") or inst_map.get(sym, {}).get("sector") or "Other"),
                "currency": str(row.get("currency") or inst_map.get(sym, {}).get("currency") or "EUR"),
                "region": str(row.get("region") or inst_map.get(sym, {}).get("region") or "Global"),
            }
    for raw_sym in extra_symbols or []:
        sym = raw_sym.strip().upper()
        if not sym or sym in by_sym:
            continue
        meta = inst_map.get(sym, {})
        by_sym[sym] = {
            "symbol": sym,
            "isin": str(meta.get("isin") or ""),
            "name": str(meta.get("name") or sym),
            "status": "tradable",
            "asset_class": str(meta.get("asset_class") or "equity"),
            "current_eur": 0.0,
            "unrealized_return_pct": 0.0,
            "sector": str(meta.get("sector") or "Other"),
            "currency": str(meta.get("currency") or "EUR"),
            "region": str(meta.get("region") or "Global"),
        }

    symbols = sorted(by_sym)
    statuses = [by_sym[s]["status"] for s in symbols]
    asset_classes = [by_sym[s]["asset_class"] for s in symbols]
    current_eur = np.array([by_sym[s]["current_eur"] for s in symbols], dtype=float)
    ret_pct = np.array([by_sym[s]["unrealized_return_pct"] for s in symbols], dtype=float)

    # Filter return matrix strictly to <= cutoff.
    r_hist = rets_eur[rets_eur.index <= cutoff.normalize()] if not rets_eur.empty else rets_eur

    # Split investable symbols that have return history vs. non_tradable quarantined titles.
    mu_ann, cov_ann, lw_shrink = _estimate_moments(r_hist, symbols, lookback_days)
    rf_ann = _latest_estr(rates_df, cutoff)
    w_mkt = _market_prior_weights(symbols, asset_classes, current_eur, etf_holdings_df)

    # Optional Black-Litterman views: [{"symbol": "AAPL", "expected_return": 0.12}, ...]
    views_dict: dict[str, Any] | None = None
    if views:
        p_rows, q_vals = [], []
        for v in views:
            vsym = str(v.get("symbol", "")).upper()
            if vsym in symbols and "expected_return" in v:
                row_p = np.zeros(len(symbols), dtype=float)
                row_p[symbols.index(vsym)] = 1.0
                p_rows.append(row_p)
                q_vals.append(float(v["expected_return"]))
        if p_rows:
            views_dict = {"P": np.vstack(p_rows), "Q": np.array(q_vals, dtype=float)}

    want_methods = methods if methods else list(ALL_PROPOSAL_METHODS)
    # Always include baselines first.
    ordered: list[str] = []
    for m in ("hold_current", "equal_weight", *want_methods):
        if m not in ordered and m in ALL_PROPOSAL_METHODS:
            ordered.append(m)

    # Pre-filter ETF holdings causally for overlap & look-through diagnostics.
    eh_pit = pd.DataFrame()
    if etf_holdings_df is not None and not etf_holdings_df.empty:
        eh_pit = etf_holdings_df.copy()
        eh_pit["event_time"] = pd.to_datetime(eh_pit["event_time"], utc=True)
        eh_pit["knowledge_time"] = pd.to_datetime(eh_pit["knowledge_time"], utc=True)
        eh_pit = eh_pit[(eh_pit["event_time"] <= cutoff) & (eh_pit["knowledge_time"] <= cutoff)]
        eh_pit = eh_pit.sort_values(["symbol", "holding_symbol", "knowledge_time"]).drop_duplicates(
            ["symbol", "holding_symbol"], keep="last"
        )

    def _pair_etf_overlap(pos_rows: list[dict[str, Any]]) -> float:
        etf_vals = {
            r["symbol"]: float(r["target_eur"])
            for r in pos_rows
            if r["asset_class"] == "etf" and float(r["target_eur"]) > 0.0
        }
        etfs = sorted(etf_vals)
        if len(etfs) < 2 or eh_pit.empty:
            return 0.0
        best = 0.0
        for i in range(len(etfs)):
            for j in range(i + 1, len(etfs)):
                da = eh_pit[eh_pit["symbol"] == etfs[i]]
                db = eh_pit[eh_pit["symbol"] == etfs[j]]
                if not da.empty and not db.empty:
                    ov = etf_overlap(da, db)["weight_overlap"]
                    best = max(best, float(ov))
        return round(best, 4)

    proposals: list[dict[str, Any]] = []
    for m in ordered:
        res = solve_rebalance(
            symbols,
            current_eur,
            statuses,
            asset_classes,
            ret_pct,
            m,
            mu_ann,
            cov_ann,
            rf=rf_ann,
            w_mkt=w_mkt,
            views=views_dict if m == "black_litterman" else None,
            cash_inflow_eur=cash_inflow_eur,
            fixed_fee_eur=fixed_fee_eur,
            min_rebalance_delta_eur=min_rebalance_delta_eur,
            max_weight=max_weight,
            class_caps=class_caps,
            risk_aversion=risk_aversion,
            mean_shrinkage=mean_shrinkage,
            buy_only=buy_only,
            tax_aware=tax_aware,
            pauschbetrag_remaining_eur=pauschbetrag_remaining_eur,
            periods_per_year=252,
            cov_annualized=True,
        )
        px_map = last_prices_eur or {}
        tax_res = estimate_order_tax_impact(
            [
                {
                    **p,
                    "name": by_sym[p["symbol"]]["name"],
                }
                for p in res["positions"]
            ],
            pauschbetrag_remaining_eur=pauschbetrag_remaining_eur,
        )
        per_tax = tax_res["per_symbol_tax_eur"]
        for p in res["positions"]:
            meta_s = by_sym[p["symbol"]]
            px_val = px_map.get(str(p["symbol"]).upper())
            p["isin"] = meta_s["isin"]
            p["name"] = meta_s["name"]
            p["last_price_eur"] = px_val
            p["est_shares"] = round(abs(float(p["delta_eur"])) / px_val, 4) if px_val and px_val > 0.0 else None
            p["teilfreistellung_rate"] = TEILFREISTELLUNG_RATES.get(
                _fund_category(meta_s["asset_class"], meta_s["name"]), 0.0
            )
            p["estimated_tax_eur"] = float(per_tax.get(p["symbol"], 0.0))
        res["estimated_tax_eur"] = float(tax_res["estimated_tax_total_eur"])
        res["net_friction_eur"] = round(float(res["total_fees_eur"]) + res["estimated_tax_eur"], 2)
        res["etf_overlap_pct"] = _pair_etf_overlap(res["positions"])
        pos_df = pd.DataFrame(
            [
                {
                    "symbol": p["symbol"],
                    "value_eur": p["target_eur"],
                    "asset_class": p["asset_class"],
                    "sector": by_sym[p["symbol"]]["sector"],
                    "currency": by_sym[p["symbol"]]["currency"],
                    "region": by_sym[p["symbol"]]["region"],
                }
                for p in res["positions"]
            ]
        )
        bd = lookthrough_breakdown(pos_df, eh_pit, instruments_df)
        res["max_sector_weight"] = bd["max_sector_weight"]
        res["sector_hhi"] = bd["sector_hhi"]
        res["realized_gain_total_eur"] = round(sum(float(p["realized_gain_eur"]) for p in res["positions"]), 2)
        proposals.append(res)

    return {
        "as_of": cutoff.isoformat(),
        "disclaimer": "Model calculation, not investment advice.",
        "hindsight_universe": True,
        "rf_estr_ann": round(rf_ann, 6),
        "ledoit_wolf_shrinkage": round(lw_shrink, 4),
        "lookback_days": lookback_days,
        "fixed_fee_eur": fixed_fee_eur,
        "min_rebalance_delta_eur": min_rebalance_delta_eur,
        "cash_inflow_eur": cash_inflow_eur,
        "universe_count": len(symbols),
        "proposals": proposals,
    }


def run_walk_forward(
    holdings_df: pd.DataFrame,
    rets_eur: pd.DataFrame,
    rates_df: pd.DataFrame | None,
    etf_holdings_df: pd.DataFrame,
    instruments_df: pd.DataFrame,
    params: dict[str, Any],
    cancelled: Any = None,
    *,
    rets_eur_signal: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Monthly walk-forward backtest of the 5 optimizers x 2 lookback windows (10 trials, DSR-tracked).

    Uses ``rets_eur_signal`` (first-release vintage) for covariance/mean estimation at decision close ``t``
    (21:00 UTC) and ``rets_eur`` (latest vintage) for marking next-session P&L (``lag = 1``). Charges the
    exact ``fixed_fee_eur`` per active discrete trade directly against NAV/return on rebalance days.
    Marked explicitly with ``hindsight_universe=True`` (PLAN.md §3.13).
    """
    p = {**DEFAULTS, **(params or {})}
    if rets_eur.empty or len(rets_eur) < 150:
        return {
            "book": pd.DataFrame(columns=["ts", "gross_return", "turnover", "gross_exposure", "net_exposure"]),
            "signals": pd.DataFrame(columns=["ts", "symbol", "weight"]),
            "trials": pd.DataFrame(columns=["ts", "config_id", "gross_return", "turnover"]),
            "diagnostics": {"hindsight_universe": True, "empty": True},
        }

    # Eligible tradable assets present in the return matrix.
    held_syms = (
        sorted(set(holdings_df.loc[holdings_df["status"] != "non_tradable", "symbol"].astype(str)))
        if holdings_df is not None and not holdings_df.empty
        else []
    )
    symbols = [s for s in held_syms if s in rets_eur.columns]
    if len(symbols) < 2:
        symbols = sorted(rets_eur.columns.tolist())[:12]

    r_mat = rets_eur[symbols].fillna(0.0).sort_index()
    r_sig = (
        rets_eur_signal.reindex(index=r_mat.index, columns=symbols).fillna(0.0)
        if rets_eur_signal is not None and not rets_eur_signal.empty
        else r_mat
    )
    days = r_mat.index
    lookbacks = [int(lb) for lb in p.get("grid_lookbacks", [126, 252])]
    min_start = max(max(lookbacks), 126)
    if len(days) <= min_start + 20:
        min_start = min(max(len(days) // 3, 60), max(len(days) - 20, 1))

    # Rebalance at month-end boundaries strictly using past returns (execution lag >= 1 day).
    months = pd.Series(days.year * 12 + days.month, index=days)
    rebal_indices = [
        i for i in range(min_start, len(days) - 1) if i == min_start or int(months.iloc[i]) != int(months.iloc[i - 1])
    ]

    statuses = ["tradable"] * len(symbols)
    ac_map = {}
    if not instruments_df.empty:
        ac_map = dict(
            zip(instruments_df["symbol"].astype(str), instruments_df["asset_class"].astype(str), strict=False)
        )
    asset_classes = [ac_map.get(s, "equity") for s in symbols]
    zero_ret = np.zeros(len(symbols), dtype=float)
    w_mkt = _market_prior_weights(symbols, asset_classes, np.ones(len(symbols)), etf_holdings_df)
    default_method = str(p.get("default_method", "erc"))
    default_lb = int(p.get("lookback_days", 252))
    fee = float(p.get("fixed_fee_eur", 1.0))
    min_delta = float(p.get("min_rebalance_delta_eur", 50.0))
    max_w = float(p.get("max_weight", 0.35))
    nav0 = 10_000.0

    grid: dict[str, dict[str, Any]] = {}
    trial_frames: list[pd.DataFrame] = []
    chosen_book = pd.DataFrame()
    chosen_signals: list[dict[str, Any]] = []
    chosen_diag: dict[str, Any] = {}
    ew_sr = None

    def _sim_method(method: str, lb: int, record_signals: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
        w_cur = np.full(len(symbols), 1.0 / len(symbols), dtype=float)
        nav = nav0
        last_dr = 1.0
        last_rc = 0.0
        last_eff = float(len(symbols))
        sup_total = 0
        rebal_set = set(rebal_indices)
        rows = []
        for idx in range(min_start, len(days) - 1):
            if cancelled is not None and callable(cancelled) and cancelled():
                break
            turnover = 0.0
            fee_drag = 0.0
            if idx in rebal_set:
                hist = r_sig.iloc[max(0, idx + 1 - lb) : idx + 1]
                x = hist.to_numpy(dtype=float)
                cov_d, _ = ledoit_wolf(x)
                cov_ann = cov_d * 252.0
                mu_ann = x.mean(axis=0) * 252.0
                decision_ts = days[idx] + pd.Timedelta(hours=21)
                rf_ann = _latest_estr(rates_df, decision_ts)
                sol = solve_rebalance(
                    symbols,
                    w_cur * nav,
                    statuses,
                    asset_classes,
                    zero_ret,
                    method,
                    mu_ann,
                    cov_ann,
                    rf=rf_ann,
                    w_mkt=w_mkt,
                    fixed_fee_eur=fee,
                    min_rebalance_delta_eur=min_delta,
                    max_weight=max_w,
                    risk_aversion=float(p.get("risk_aversion", 4.0)),
                    mean_shrinkage=float(p.get("mean_shrinkage", 0.5)),
                    periods_per_year=252,
                    cov_annualized=True,
                )
                w_new = np.array([r["target_weight"] for r in sol["positions"]], dtype=float)
                if w_new.sum() > 0:
                    turnover = float(np.sum(np.abs(w_new - w_cur)))
                    w_cur = w_new
                fee_drag = float(sol["total_fees_eur"]) / max(nav, 1e-9)
                sup_total += int(sol["trades_suppressed"])
                last_dr = diversification_ratio(w_cur, cov_ann)
                last_rc = rc_dispersion(w_cur, cov_ann)
                last_eff = effective_n(w_cur)
                if record_signals:
                    for j, s in enumerate(symbols):
                        chosen_signals.append({"ts": days[idx], "symbol": s, "weight": float(w_cur[j])})

            # Execute next session (lag >= 1) and deduct exact discrete fixed fees on rebalance days.
            r_next = float(w_cur @ r_mat.iloc[idx + 1].to_numpy(dtype=float)) - fee_drag
            nav *= max(1.0 + r_next, 1e-6)
            rows.append(
                {
                    "ts": days[idx + 1],
                    "gross_return": r_next,
                    "turnover": turnover,
                    "gross_exposure": float(np.sum(np.abs(w_cur))),
                    "net_exposure": float(np.sum(w_cur)),
                }
            )
            # Drift weights after return realization.
            vec = w_cur * (1.0 + r_mat.iloc[idx + 1].to_numpy(dtype=float))
            if vec.sum() > 0:
                w_cur = vec / vec.sum()
        last_w = w_cur.copy()
        bdf = pd.DataFrame(rows)
        if not bdf.empty:
            ex = bdf["gross_return"].to_numpy(dtype=float) - np.array(
                [_latest_estr(rates_df, ts) / 252.0 for ts in bdf["ts"]], dtype=float
            )
            sd_ex = float(np.std(ex, ddof=1)) if len(ex) > 1 else 0.0
            sr_val = float(np.mean(ex) / sd_ex * math.sqrt(252.0)) if sd_ex > 1e-12 else 0.0
        else:
            sr_val = 0.0
        return bdf, {
            "sharpe": sr_val,
            "diversification_ratio": round(last_dr, 4),
            "rc_dispersion": round(last_rc, 4),
            "effective_n": round(last_eff, 4),
            "trades_suppressed": sup_total,
            "_final_w": last_w,
        }

    # Baseline 1/N Sharpe for honest comparison.
    _, ew_d = _sim_method("equal_weight", default_lb, record_signals=False)
    ew_sr = ew_d["sharpe"]

    for method in OPTIMIZER_METHODS:
        for lb in lookbacks:
            cfg = {"method": method, "lookback_days": lb}
            cid = config_id(cfg)
            grid[cid] = cfg
            is_default = method == default_method and lb == default_lb
            bdf, d_info = _sim_method(method, lb, record_signals=is_default)
            if not bdf.empty:
                tf = bdf[["ts", "gross_return", "turnover"]].copy()
                tf["config_id"] = cid
                trial_frames.append(tf)
            if is_default:
                chosen_book = bdf
                chosen_diag = d_info

    if chosen_book.empty and trial_frames:
        chosen_book = trial_frames[0][["ts", "gross_return", "turnover"]].copy()
        chosen_book["gross_exposure"] = 1.0
        chosen_book["net_exposure"] = 1.0

    # Overlap & max sector diagnostics on the demo/active portfolio for Math/KPI Drawer parity.
    etf_ov = 0.0
    if etf_holdings_df is not None and not etf_holdings_df.empty:
        etfs = sorted(set(etf_holdings_df["symbol"].astype(str)))
        if "VWCE.DE" in etfs and "IWDA.AS" in etfs:
            etf_ov = float(
                etf_overlap(
                    etf_holdings_df[etf_holdings_df["symbol"] == "VWCE.DE"],
                    etf_holdings_df[etf_holdings_df["symbol"] == "IWDA.AS"],
                )["weight_overlap"]
            )
    w_final = chosen_diag.pop("_final_w", np.full(len(symbols), 1.0 / max(len(symbols), 1), dtype=float))
    opt_pos_df = pd.DataFrame(
        [
            {"symbol": s, "value_eur": float(w_final[i]) * nav0, "asset_class": asset_classes[i]}
            for i, s in enumerate(symbols)
        ]
    )
    bd = lookthrough_breakdown(opt_pos_df, etf_holdings_df, instruments_df)

    chosen_diag.update(
        {
            "hindsight_universe": True,
            "default_method": default_method,
            "default_lookback_days": default_lb,
            "universe_size": len(symbols),
            "etf_overlap_pct": round(etf_ov, 4),
            "max_sector_weight": round(float(bd["max_sector_weight"]), 4),
            "delta_sharpe_vs_ew": round(float(chosen_diag.get("sharpe", 0.0) - (ew_sr or 0.0)), 4),
            "grid": grid,
        }
    )

    sig_df = pd.DataFrame(chosen_signals) if chosen_signals else pd.DataFrame(columns=["ts", "symbol", "weight"])
    trials_df = (
        pd.concat(trial_frames, ignore_index=True)
        if trial_frames
        else pd.DataFrame(columns=["ts", "config_id", "gross_return", "turnover"])
    )
    return {"book": chosen_book, "signals": sig_df, "trials": trials_df, "diagnostics": chosen_diag}
