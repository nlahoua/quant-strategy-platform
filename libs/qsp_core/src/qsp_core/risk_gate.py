"""Independent causal Pre-Trade & Portfolio Risk Gatekeeper (M11.8, Gate G18, E35).

Evaluates five hard risk boundaries strictly on information available at ``as_of``:
1. Historical 99% daily CVaR cap (``cvar_99_cap``)
2. Max-Drawdown circuit breaker (``max_drawdown_cap``)
3. Liquidity participation cap in % ADV (``max_adv_pct``)
4. Stressed / lower-tail pairwise correlation limit (``max_tail_corr``)
5. Post-trade sector concentration & ETF constituent overlap limits (``max_sector_weight``, ``max_etf_overlap``)

Returns structured decisions (``approved`` | ``throttled`` | ``vetoed``), order rows matching
``PORTFOLIO_APPROVED_ORDERS_SCHEMA``, and causal veto audit entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskLimits:
    cvar_99_cap: float = 0.045  # max daily 99% CVaR (positive loss magnitude, e.g. 4.5%)
    max_drawdown_cap: float = 0.20  # max trailing drawdown magnitude (20%)
    max_adv_pct: float = 0.05  # max single order delta as fraction of 20d ADV
    max_tail_corr: float = 0.85  # max stressed-regime pairwise correlation
    max_sector_weight: float = 0.35  # max single sector weight post-trade
    max_etf_overlap: float = 0.60  # max pair ETF constituent overlap
    min_trade_eur: float = 50.0  # minimum surviving trade after throttling


def historical_cvar(returns: np.ndarray, alpha: float = 0.99) -> float:
    """Historical expected shortfall magnitude (positive number = loss) at confidence ``alpha``."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    q = float(np.quantile(arr, 1.0 - alpha))
    tail = arr[arr <= q]
    return float(max(0.0, -float(tail.mean()))) if tail.size > 0 else float(max(0.0, -q))


def max_drawdown_mag(returns: np.ndarray) -> float:
    """Trailing peak-to-trough drawdown magnitude (positive number in ``[0, 1]``)."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    eq = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(eq)
    dd = np.where(peak > 0.0, (peak - eq) / peak, 0.0)
    return float(max(0.0, np.max(dd)))


def stressed_tail_correlation(returns_df: pd.DataFrame) -> float:
    """Maximum off-diagonal pairwise correlation computed on lower-quartile market return days."""
    if returns_df is None or returns_df.empty or returns_df.shape[1] < 2:
        return 0.0
    clean = returns_df.dropna(how="all").fillna(0.0)
    if len(clean) < 12:
        return 0.0
    mkt = clean.mean(axis=1)
    thresh = float(mkt.quantile(0.25))
    tail = clean.loc[mkt <= thresh]
    if len(tail) < 5:
        return 0.0
    std = tail.std(ddof=0)
    keep = std[std > 1e-12].index
    if len(keep) < 2:
        return 0.0
    corr = tail[keep].corr().to_numpy(dtype=float)
    n = corr.shape[0]
    mask = ~np.eye(n, dtype=bool)
    vals = corr[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.max(vals)) if vals.size > 0 else 0.0


def evaluate_risk_gate(
    orders: list[dict[str, Any]],
    *,
    portfolio_returns: np.ndarray | None = None,
    asset_returns: pd.DataFrame | None = None,
    adv_eur_map: dict[str, float] | None = None,
    sector_weights: dict[str, float] | None = None,
    max_etf_overlap: float = 0.0,
    limits: RiskLimits | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Evaluate proposed orders against all five hard risk-gatekeeper limits."""
    lim = limits or RiskLimits()
    adv_map = {str(k).upper(): float(v) for k, v in (adv_eur_map or {}).items()}
    checks: list[dict[str, Any]] = []
    veto_reasons: list[str] = []
    global_throttle = 1.0
    hard_veto = False

    # 1. Historical 99% CVaR cap
    cvar_val = historical_cvar(portfolio_returns, alpha=0.99) if portfolio_returns is not None else 0.0
    cvar_ok = cvar_val <= lim.cvar_99_cap + 1e-12
    if not cvar_ok:
        ratio = lim.cvar_99_cap / max(cvar_val, 1e-9)
        if cvar_val > lim.cvar_99_cap * 1.5:
            hard_veto = True
            veto_reasons.append(f"cvar_99 breached severely ({cvar_val:.3%} > 1.5x cap {lim.cvar_99_cap:.3%})")
        else:
            global_throttle = min(global_throttle, ratio)
            veto_reasons.append(f"cvar_99 throttled ({cvar_val:.3%} > cap {lim.cvar_99_cap:.3%}, factor={ratio:.3f})")
    checks.append({"rule": "cvar_99", "value": round(cvar_val, 6), "limit": lim.cvar_99_cap, "ok": cvar_ok})

    # 2. Max-Drawdown circuit breaker
    mdd_val = max_drawdown_mag(portfolio_returns) if portfolio_returns is not None else 0.0
    mdd_ok = mdd_val <= lim.max_drawdown_cap + 1e-12
    if not mdd_ok:
        hard_veto = True
        veto_reasons.append(f"max_drawdown circuit breaker tripped ({mdd_val:.2%} > {lim.max_drawdown_cap:.2%})")
    checks.append({"rule": "max_drawdown", "value": round(mdd_val, 6), "limit": lim.max_drawdown_cap, "ok": mdd_ok})

    # 3. Stressed tail correlation limit
    tail_corr = stressed_tail_correlation(asset_returns) if asset_returns is not None else 0.0
    corr_ok = tail_corr <= lim.max_tail_corr + 1e-12
    if not corr_ok:
        global_throttle = min(global_throttle, 0.5)
        veto_reasons.append(f"tail_correlation throttled ({tail_corr:.3f} > {lim.max_tail_corr:.3f}, factor=0.500)")
    checks.append({"rule": "tail_correlation", "value": round(tail_corr, 6), "limit": lim.max_tail_corr, "ok": corr_ok})

    # 4. Sector concentration & ETF overlap limits
    max_sec = max((float(v) for v in (sector_weights or {}).values()), default=0.0)
    sec_ok = max_sec <= lim.max_sector_weight + 1e-12
    if not sec_ok:
        global_throttle = min(global_throttle, max(0.0, lim.max_sector_weight / max(max_sec, 1e-9)))
        veto_reasons.append(f"max_sector_weight exceeded ({max_sec:.2%} > {lim.max_sector_weight:.2%})")
    checks.append({"rule": "sector_weight", "value": round(max_sec, 6), "limit": lim.max_sector_weight, "ok": sec_ok})

    ov_val = float(max_etf_overlap)
    ov_ok = ov_val <= lim.max_etf_overlap + 1e-12
    if not ov_ok:
        veto_reasons.append(f"etf_overlap warning/cap exceeded ({ov_val:.2%} > {lim.max_etf_overlap:.2%})")
    checks.append({"rule": "etf_overlap", "value": round(ov_val, 6), "limit": lim.max_etf_overlap, "ok": ov_ok})

    # 5. Per-order ADV liquidity check & final order approval/throttling
    approved_orders: list[dict[str, Any]] = []
    any_throttled = global_throttle < 0.999999
    adv_breaches = 0
    for ord_row in orders:
        sym = str(ord_row.get("symbol") or "").upper()
        cur = float(ord_row.get("current_eur") or 0.0)
        delta = float(ord_row.get("delta_eur") or 0.0)
        fee = float(ord_row.get("estimated_fee_eur") or (1.0 if abs(delta) > 1e-6 else 0.0))
        if hard_veto:
            out_delta = 0.0
            status = "vetoed_gatekeeper"
            action = "hold"
        else:
            out_delta = delta * global_throttle
            adv = adv_map.get(sym)
            if adv is not None and adv > 0.0 and abs(out_delta) > lim.max_adv_pct * adv + 1e-9:
                cap_eur = lim.max_adv_pct * adv
                out_delta = float(np.sign(out_delta) * cap_eur)
                any_throttled = True
                adv_breaches += 1
                veto_reasons.append(f"{sym}: delta throttled to {lim.max_adv_pct:.1%} ADV cap ({cap_eur:.2f} EUR)")
            if abs(out_delta) > 1e-6 and abs(out_delta) < lim.min_trade_eur:
                out_delta = 0.0
                any_throttled = True
            if abs(out_delta) <= 1e-6:
                action = "hold"
                fee = 0.0
                status = "throttled_gatekeeper" if abs(delta) > 1e-6 else "approved_gatekeeper"
            elif abs(out_delta - delta) > 1e-6:
                action = "buy" if out_delta > 0 else "sell"
                status = "throttled_gatekeeper"
            else:
                action = "buy" if out_delta > 0 else "sell"
                status = "approved_gatekeeper"
        approved_orders.append(
            {
                "symbol": sym,
                "asset_class": str(ord_row.get("asset_class") or "equity"),
                "action": action,
                "current_eur": round(cur, 2),
                "target_eur": round(cur + out_delta, 2),
                "delta_eur": round(out_delta, 2),
                "estimated_fee_eur": round(fee, 2),
                "status": status,
            }
        )

    checks.append({"rule": "liquidity_adv", "value": adv_breaches, "limit": lim.max_adv_pct, "ok": adv_breaches == 0})
    decision = "vetoed" if hard_veto else ("throttled" if any_throttled else "approved")
    return {
        "as_of": as_of,
        "decision": decision,
        "throttle_factor": 0.0 if hard_veto else round(global_throttle, 6),
        "checks": checks,
        "veto_reasons": veto_reasons,
        "approved_orders": approved_orders,
        "limits": {
            "cvar_99_cap": lim.cvar_99_cap,
            "max_drawdown_cap": lim.max_drawdown_cap,
            "max_adv_pct": lim.max_adv_pct,
            "max_tail_corr": lim.max_tail_corr,
            "max_sector_weight": lim.max_sector_weight,
            "max_etf_overlap": lim.max_etf_overlap,
        },
    }
