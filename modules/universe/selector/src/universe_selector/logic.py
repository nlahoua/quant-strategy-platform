"""Pure causal logic for EUR-normalized screening, ETF overlap, look-through breakdown, and clustering."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from qsp_core.portfolio import detect_correlation_clusters, etf_overlap, lookthrough_breakdown


def build_eur_prices(
    eq_df: pd.DataFrame,
    crypto_df: pd.DataFrame | None,
    fx_df: pd.DataFrame,
    as_of: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(close_eur_wide, dollar_vol_eur_wide)`` indexed by normalized UTC day, strictly ``<= as_of``."""
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")

    def _filter_latest(df: pd.DataFrame | None, keys: list[str]) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        out = df.copy()
        out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
        out["knowledge_time"] = pd.to_datetime(out["knowledge_time"], utc=True)
        out = out[(out["event_time"] <= cutoff) & (out["knowledge_time"] <= cutoff)]
        if out.empty:
            return out
        return out.sort_values([*keys, "knowledge_time"]).drop_duplicates(keys, keep="last")

    fx = _filter_latest(fx_df, ["symbol", "event_time"])
    fx_wide = pd.DataFrame()
    if not fx.empty:
        fx["day"] = fx["event_time"].dt.normalize()
        fx_wide = fx.pivot_table(index="day", columns="symbol", values="rate", aggfunc="last").sort_index()

    price_frames: list[pd.DataFrame] = []
    eq = _filter_latest(eq_df, ["symbol", "event_time"])
    if not eq.empty:
        eq["day"] = eq["event_time"].dt.normalize()
        eq["px"] = eq["adj_close"].astype(float) if "adj_close" in eq.columns else eq["close"].astype(float)
        eq["vol"] = eq["volume"].astype(float)
        eq["ccy"] = eq["currency"].fillna("EUR").astype(str).str.upper() if "currency" in eq.columns else "EUR"
        price_frames.append(eq[["symbol", "day", "px", "vol", "ccy"]])

    cr = _filter_latest(crypto_df, ["symbol", "event_time"])
    if not cr.empty:
        cr["day"] = cr["event_time"].dt.normalize()
        cr_d = (
            cr.sort_values("event_time")
            .groupby(["symbol", "day"], as_index=False)
            .agg(px=("close", "last"), vol=("volume", "sum"))
        )
        cr_d["ccy"] = "USD"
        price_frames.append(cr_d[["symbol", "day", "px", "vol", "ccy"]])

    if not price_frames:
        return pd.DataFrame(), pd.DataFrame()

    combined = pd.concat(price_frames, ignore_index=True)
    all_days = sorted(set(combined["day"]) | (set(fx_wide.index) if not fx_wide.empty else set()))
    fx_aligned = fx_wide.reindex(all_days).ffill() if not fx_wide.empty else pd.DataFrame(index=all_days)

    fx_rate_col = np.ones(len(combined), dtype=float)
    for ccy in combined["ccy"].unique():
        if ccy == "EUR":
            continue
        mask = (combined["ccy"] == ccy).to_numpy()
        if ccy in fx_aligned.columns:
            mapped = combined.loc[mask, "day"].map(fx_aligned[ccy]).astype(float).to_numpy()
            mapped = np.where(np.isfinite(mapped) & (mapped > 0.0), mapped, np.nan)
            fx_rate_col[mask] = mapped
        else:
            fx_rate_col[mask] = np.nan

    combined["px_eur"] = combined["px"].astype(float).to_numpy() / fx_rate_col
    combined["adv_eur"] = combined["px_eur"] * combined["vol"].astype(float).to_numpy()
    combined = combined.dropna(subset=["px_eur"])
    combined = combined[combined["px_eur"] > 0.0]

    px_wide = combined.pivot_table(index="day", columns="symbol", values="px_eur", aggfunc="last").sort_index()
    dv_wide = combined.pivot_table(index="day", columns="symbol", values="adv_eur", aggfunc="last").sort_index()
    return px_wide, dv_wide


def screen_universe(
    eq_df: pd.DataFrame,
    crypto_df: pd.DataFrame | None,
    fx_df: pd.DataFrame,
    instruments_df: pd.DataFrame,
    holdings_df: pd.DataFrame | None,
    as_of: pd.Timestamp,
    *,
    query: str | None = None,
    asset_class: str | None = None,
    sector: str | None = None,
    region: str | None = None,
    currency: str | None = None,
    max_ter: float | None = None,
    min_adv_eur: float | None = None,
    max_vol: float | None = None,
    min_momentum: float | None = None,
    max_corr: float | None = None,
    window_days: int = 252,
) -> dict[str, Any]:
    """Screen global instruments causally at ``as_of`` with EUR-normalized liquidity, vol, momentum, and correlation."""
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    px_wide, dv_wide = build_eur_prices(eq_df, crypto_df, fx_df, cutoff)
    rets = px_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    tail_rets = rets.tail(max(int(window_days), 20))

    # Build current portfolio EUR return proxy causally for correlation filtering.
    port_ret: pd.Series | None = None
    held_symbols: set[str] = set()
    if holdings_df is not None and not holdings_df.empty:
        h = holdings_df.copy()
        h["value_eur"] = h["value_eur"].astype(float).clip(lower=0.0)
        h_pos = h[h["value_eur"] > 0.0]
        held_symbols = set(h["symbol"].astype(str))
        valid_cols = [str(s) for s in h_pos["symbol"] if str(s) in tail_rets.columns]
        if valid_cols:
            w_raw = h_pos.set_index("symbol")["value_eur"].reindex(valid_cols).fillna(0.0)
            w_sum = float(w_raw.sum())
            if w_sum > 0:
                w = w_raw / w_sum
                port_ret = tail_rets[valid_cols].fillna(0.0).mul(w, axis=1).sum(axis=1)

    inst = instruments_df.copy() if not instruments_df.empty else pd.DataFrame()
    if not inst.empty:
        inst["event_time"] = pd.to_datetime(inst["event_time"], utc=True)
        inst["knowledge_time"] = pd.to_datetime(inst["knowledge_time"], utc=True)
        inst = inst[(inst["event_time"] <= cutoff) & (inst["knowledge_time"] <= cutoff)]
        inst = inst.sort_values(["symbol", "knowledge_time"]).drop_duplicates(["symbol"], keep="last")

    q_norm = (query or "").strip().lower()
    ac_norm = (asset_class or "").strip().lower()
    sec_norm = (sector or "").strip().lower()
    reg_norm = (region or "").strip().lower()
    ccy_norm = (currency or "").strip().upper()

    results: list[dict[str, Any]] = []
    for meta in inst.to_dict(orient="records"):
        sym = str(meta["symbol"])
        if sym.startswith("LOCKED_"):
            continue
        name = str(meta.get("name") or sym)
        isin = str(meta.get("isin") or "")
        ac = str(meta.get("asset_class") or "equity").lower()
        sec = str(meta.get("sector") or "Other")
        reg = str(meta.get("region") or "Global")
        ccy = str(meta.get("currency") or "EUR").upper()
        ter = float(meta.get("ter") or 0.0)

        if q_norm and q_norm not in sym.lower() and q_norm not in name.lower() and q_norm not in isin.lower():
            continue
        if ac_norm and ac_norm != "all" and ac != ac_norm:
            continue
        if sec_norm and sec.lower() != sec_norm:
            continue
        if reg_norm and reg.lower() != reg_norm:
            continue
        if ccy_norm and ccy != ccy_norm:
            continue
        if max_ter is not None and ter > float(max_ter) + 1e-12:
            continue

        last_price = None
        adv_eur = None
        ann_vol = None
        mom_12m = None
        corr_port = None
        if sym in px_wide.columns:
            s_px = px_wide[sym].dropna()
            if not s_px.empty:
                last_price = float(s_px.iloc[-1])
                if len(s_px) >= 60:
                    look = min(len(s_px) - 1, 252)
                    mom_12m = float(s_px.iloc[-1] / s_px.iloc[-1 - look] - 1.0)
            s_dv = dv_wide[sym].dropna().tail(20) if sym in dv_wide.columns else pd.Series(dtype=float)
            if not s_dv.empty:
                adv_eur = float(s_dv.mean())
            s_r = tail_rets[sym].dropna()
            if len(s_r) >= 20:
                ann_vol = float(s_r.std(ddof=1) * math.sqrt(252.0))
            if port_ret is not None and len(s_r) >= 20:
                aligned = pd.concat([s_r, port_ret], axis=1, join="inner").dropna()
                if (
                    len(aligned) >= 20
                    and float(aligned.iloc[:, 0].std()) > 1e-12
                    and float(aligned.iloc[:, 1].std()) > 1e-12
                ):
                    corr_port = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))

        if min_adv_eur is not None and (adv_eur is None or adv_eur < float(min_adv_eur)):
            continue
        if max_vol is not None and (ann_vol is None or ann_vol > float(max_vol)):
            continue
        if min_momentum is not None and (mom_12m is None or mom_12m < float(min_momentum)):
            continue
        if max_corr is not None and (corr_port is None or corr_port > float(max_corr) + 1e-12):
            continue

        results.append(
            {
                "symbol": sym,
                "isin": isin,
                "name": name,
                "asset_class": ac,
                "exchange": str(meta.get("exchange") or ""),
                "currency": ccy,
                "sector": sec,
                "industry": str(meta.get("industry") or ""),
                "region": reg,
                "ter": round(ter, 5),
                "last_price_eur": round(last_price, 4) if last_price is not None else None,
                "adv_eur": round(adv_eur, 2) if adv_eur is not None else None,
                "ann_vol": round(ann_vol, 4) if ann_vol is not None else None,
                "momentum_12m": round(mom_12m, 4) if mom_12m is not None else None,
                "corr_to_portfolio": round(corr_port, 4) if corr_port is not None else None,
                "in_portfolio": sym in held_symbols,
            }
        )

    results.sort(key=lambda r: (r["corr_to_portfolio"] if r["corr_to_portfolio"] is not None else 9.0, r["symbol"]))
    return {
        "as_of": cutoff.isoformat(),
        "window_days": window_days,
        "count": len(results),
        "items": results,
    }


def analyze_portfolio(
    holdings_df: pd.DataFrame,
    eq_df: pd.DataFrame,
    crypto_df: pd.DataFrame | None,
    fx_df: pd.DataFrame,
    etf_holdings_df: pd.DataFrame,
    instruments_df: pd.DataFrame,
    as_of: pd.Timestamp,
    *,
    corr_threshold: float = 0.70,
    sector_warn_threshold: float = 0.25,
    overlap_warn_threshold: float = 0.50,
    window_days: int = 252,
) -> dict[str, Any]:
    """Compute holdings diagnostics, direct vs look-through breakdown, ETF overlap, and correlation clusters."""
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")

    if not etf_holdings_df.empty:
        eh = etf_holdings_df.copy()
        eh["event_time"] = pd.to_datetime(eh["event_time"], utc=True)
        eh["knowledge_time"] = pd.to_datetime(eh["knowledge_time"], utc=True)
        eh = eh[(eh["event_time"] <= cutoff) & (eh["knowledge_time"] <= cutoff)]
        eh = eh.sort_values(["symbol", "holding_symbol", "knowledge_time"]).drop_duplicates(
            ["symbol", "holding_symbol"], keep="last"
        )
    else:
        eh = etf_holdings_df

    breakdown = lookthrough_breakdown(holdings_df, eh, instruments_df, sector_warn_threshold=sector_warn_threshold)

    # Pairwise ETF overlap across held ETFs (or VWCE.DE vs IWDA.AS if present).
    held_etfs = (
        sorted(set(holdings_df.loc[holdings_df["asset_class"] == "etf", "symbol"].astype(str)))
        if not holdings_df.empty
        else []
    )
    overlaps: list[dict[str, Any]] = []
    etf_dates: dict[str, str] = {}
    if not eh.empty:
        for sym, grp in eh.groupby("symbol"):
            etf_dates[str(sym)] = pd.Timestamp(grp["event_time"].max()).date().isoformat()
        for i in range(len(held_etfs)):
            for j in range(i + 1, len(held_etfs)):
                a, b = held_etfs[i], held_etfs[j]
                da = eh[eh["symbol"] == a]
                db = eh[eh["symbol"] == b]
                if not da.empty and not db.empty:
                    ov = etf_overlap(da, db)
                    overlaps.append(
                        {
                            "etf_a": a,
                            "etf_b": b,
                            "date_a": etf_dates.get(a),
                            "date_b": etf_dates.get(b),
                            "warning": ov["weight_overlap"] >= overlap_warn_threshold,
                            **ov,
                        }
                    )

    # Correlation clusters on EUR daily returns of non-zero holdings.
    px_wide, _ = build_eur_prices(eq_df, crypto_df, fx_df, cutoff)
    rets = px_wide.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).tail(max(int(window_days), 20))
    total_eur = float(holdings_df["value_eur"].astype(float).clip(lower=0.0).sum()) if not holdings_df.empty else 0.0
    weights_map: dict[str, float] = {}
    if total_eur > 0.0:
        for row in holdings_df.to_dict(orient="records"):
            sym = str(row["symbol"])
            w = max(float(row["value_eur"]), 0.0) / total_eur
            if w > 0.0:
                weights_map[sym] = weights_map.get(sym, 0.0) + w
    clusters = detect_correlation_clusters(rets, weights_map, corr_threshold=corr_threshold, min_cluster_weight=0.10)

    # Format holdings rows cleanly for UI table.
    h_rows: list[dict[str, Any]] = []
    if not holdings_df.empty:
        for row in holdings_df.to_dict(orient="records"):
            val = max(float(row["value_eur"]), 0.0)
            r_pct = float(row.get("unrealized_return_pct") or 0.0)
            denom = 1.0 + r_pct / 100.0
            gain_eur = val * (r_pct / 100.0) / denom if denom > 1e-9 else 0.0
            h_rows.append(
                {
                    "symbol": str(row["symbol"]),
                    "isin": str(row.get("isin") or ""),
                    "name": str(row.get("name") or row["symbol"]),
                    "asset_class": str(row.get("asset_class") or "equity"),
                    "status": str(row.get("status") or "tradable"),
                    "value_eur": round(val, 2),
                    "weight": round(val / total_eur, 6) if total_eur > 0 else 0.0,
                    "unrealized_return_pct": round(r_pct, 2),
                    "unrealized_gain_eur": round(gain_eur, 2),
                    "savings_plan": bool(row.get("savings_plan", False)),
                    "currency": str(row.get("currency") or "EUR"),
                    "sector": str(row.get("sector") or "Other"),
                    "region": str(row.get("region") or "Global"),
                    "is_private": bool(row.get("is_private", False)),
                }
            )
    h_rows.sort(key=lambda x: (-x["value_eur"], x["symbol"]))

    return {
        "as_of": cutoff.isoformat(),
        "holdings": h_rows,
        "breakdown": breakdown,
        "etf_overlaps": overlaps,
        "correlation_clusters": clusters,
    }
