"""German private-investor tax, Teilfreistellung, Vorabpauschale, TER & distribution model (M11.10, Gate G20, E37).

Strictly local, Privacy Invariant 13 compliant, tested ONLY on synthetic ``demo_portfolio.toml`` lots.
Permanent disclaimer: "Model calculation, not tax or investment advice."
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

ABGELTUNGSTEUER_RATE = 0.25
SOLI_SURCHARGE = 0.055
ABGELTUNGSTEUER_SOLI = ABGELTUNGSTEUER_RATE * (1.0 + SOLI_SURCHARGE)  # 0.26375 (26.375%)
SPARERPAUSCHBETRAG_SINGLE = 1000.0
VORABPAUSCHALE_FACTOR = 0.70
DEFAULT_BASISZINS = 0.0229  # 2024 statutory default (kept for backward compatibility when tax_year is None)

# Official BMF / Deutsche Bundesbank statutory Basiszins (§ 18 Abs. 4 InvStG) by calendar year.
BASISZINS_BY_YEAR: dict[int, float] = {
    2018: 0.0087,
    2019: 0.0052,
    2020: 0.0007,
    2021: -0.0045,
    2022: -0.0005,
    2023: 0.0255,
    2024: 0.0229,
    2025: 0.0253,
    2026: 0.0320,
}

TEILFREISTELLUNG_RATES: dict[str, float] = {
    "equity_etf": 0.30,  # InvStG §20 Abs. 1 Aktienfonds
    "mixed_etf": 0.15,  # InvStG §20 Abs. 2 Mischfonds
    "real_estate_etf": 0.60,  # InvStG §20 Abs. 3 Immobilienfonds
    "money_market_etf": 0.0,  # Bond / overnight-swap ETF (< 25% equity -> 0% TF, Vorabpauschale applies)
    "commodity_etc": 0.0,  # Physical gold / commodity ETC (debt note, outside InvStG -> 0% TF, 0 EUR Vorabpauschale)
    "direct": 0.0,
}

_COMMODITY_ETC_SYMBOLS = frozenset({"EWG2.DE", "EWG2.SG", "4GLD.DE"})
_MONEY_MARKET_ETF_SYMBOLS = frozenset({"XEON.DE", "CSH2.DE", "DBXT.DE"})

DISCLAIMER = "Model calculation, not tax or investment advice."


def basiszins_for_year(tax_year: int) -> float:
    """Return statutory BMF/Bundesbank Basiszins (§ 18 Abs. 4 InvStG) for ``tax_year``."""
    yr = int(tax_year)
    if yr in BASISZINS_BY_YEAR:
        return BASISZINS_BY_YEAR[yr]
    if yr < min(BASISZINS_BY_YEAR):
        return 0.0
    return DEFAULT_BASISZINS


def _fund_category(asset_class: str, name: str = "", symbol: str = "") -> str:
    ac = (asset_class or "").lower()
    nm = (name or "").lower()
    sym = (symbol or "").strip().upper()
    if ac in ("etc", "commodity") or sym in _COMMODITY_ETC_SYMBOLS:
        return "commodity_etc"
    if ac == "etf":
        nm_tokens = set(re.findall(r"[a-z0-9]+", nm))
        if "etc" in nm_tokens or any(
            k in nm for k in ("physical gold", "euwax gold", "xetra-gold", "gold etc", "commodity etc")
        ):
            return "commodity_etc"
        if sym in _MONEY_MARKET_ETF_SYMBOLS or any(
            k in nm for k in ("overnight", "money market", "geldmarkt", "estr", "euribor", "treasury bill")
        ):
            return "money_market_etf"
        if any(k in nm for k in ("immobili", "reit", "real estate")):
            return "real_estate_etf"
        if any(k in nm for k in ("mixed", "misch", "bond", "balanced")):
            return "mixed_etf"
        return "equity_etf"
    return "direct"


def effective_abgeltungsteuer_rate(kirchensteuer_rate: float = 0.0) -> float:
    """Statutory German Abgeltungsteuer + Soli (+ optional church tax ``kirchensteuer_rate``, e.g. 0.08 or 0.09)."""
    k = max(0.0, float(kirchensteuer_rate))
    if k <= 0.0:
        return ABGELTUNGSTEUER_SOLI
    # EStG §32d Abs. 1: reduced tax base 0.25 / (1 + 0.25 * k), multiplied by (1 + Soli + k).
    return (ABGELTUNGSTEUER_RATE / (1.0 + ABGELTUNGSTEUER_RATE * k)) * (1.0 + SOLI_SURCHARGE + k)


def compute_vorabpauschale(
    value_jan1_eur: float,
    value_dec31_eur: float,
    distributions_eur: float = 0.0,
    *,
    basiszins: float | None = None,
    tax_year: int | None = None,
    fund_category: str = "equity_etf",
    purchase_month: int = 1,
    kirchensteuer_rate: float = 0.0,
) -> dict[str, float]:
    """Compute annual German Vorabpauschale (InvStG §18) incl. pro-rata mid-year purchases & zero/negative Basiszins."""
    if fund_category == "commodity_etc":
        # Physically backed ETCs are debt notes outside InvStG §18 -> zero Vorabpauschale.
        return {
            "basisertrag_eur": 0.0,
            "gross_vorabpauschale_eur": 0.0,
            "teilfreistellung_rate": 0.0,
            "taxable_vorabpauschale_eur": 0.0,
            "tax_due_eur": 0.0,
            "months_held": float(13 - min(12, max(1, int(purchase_month)))),
        }
    eff_basiszins = (
        float(basiszins)
        if basiszins is not None
        else (basiszins_for_year(tax_year) if tax_year is not None else DEFAULT_BASISZINS)
    )
    v0 = max(0.0, float(value_jan1_eur))
    v1 = max(0.0, float(value_dec31_eur))
    dist = max(0.0, float(distributions_eur))
    pm = min(12, max(1, int(purchase_month)))
    months_held = 13 - pm  # InvStG §18 Abs. 2: reduced by 1/12 for each full preceding month
    pro_rata = months_held / 12.0
    basisertrag = max(0.0, v0 * max(0.0, eff_basiszins) * VORABPAUSCHALE_FACTOR * pro_rata)
    gain_plus_dist = max(0.0, (v1 - v0) + dist)
    capped = min(basisertrag, gain_plus_dist)
    gross_vorab = max(0.0, capped - dist)
    tf = TEILFREISTELLUNG_RATES.get(fund_category, 0.0)
    taxable_vorab = gross_vorab * (1.0 - tf)
    eff_rate = effective_abgeltungsteuer_rate(kirchensteuer_rate)
    tax_due_eur = taxable_vorab * eff_rate
    return {
        "basisertrag_eur": round(basisertrag, 4),
        "gross_vorabpauschale_eur": round(gross_vorab, 4),
        "teilfreistellung_rate": tf,
        "taxable_vorabpauschale_eur": round(taxable_vorab, 4),
        "tax_due_eur": round(tax_due_eur, 4),
        "months_held": float(months_held),
    }


def analyze_portfolio_tax_de(
    holdings: list[dict[str, Any]],
    *,
    basiszins: float | None = None,
    tax_year: int | None = None,
    pauschbetrag_eur: float = SPARERPAUSCHBETRAG_SINGLE,
    pauschbetrag_used_eur: float = 0.0,
    default_etf_ter: float = 0.0020,
    default_etf_yield: float = 0.015,
    default_equity_yield: float = 0.020,
    kirchensteuer_rate: float = 0.0,
    equity_loss_pool_eur: float = 0.0,
    general_loss_pool_eur: float = 0.0,
) -> dict[str, Any]:
    """Compute local German tax, Vorabpauschale, Sparerpauschbetrag, loss pools, TER drag & cashflow preview."""
    eff_basiszins = (
        float(basiszins)
        if basiszins is not None
        else (basiszins_for_year(tax_year) if tax_year is not None else DEFAULT_BASISZINS)
    )
    eff_rate = effective_abgeltungsteuer_rate(kirchensteuer_rate)
    total_eur = 0.0
    total_unrealized_gain_eur = 0.0
    total_taxable_gain_eur = 0.0
    direct_equity_taxable_gain_eur = 0.0
    other_taxable_gain_eur = 0.0
    total_vorab_gross_eur = 0.0
    total_vorab_tax_eur = 0.0
    total_ter_drag_eur = 0.0
    total_dist_gross_eur = 0.0
    total_dist_taxable_eur = 0.0
    rows: list[dict[str, Any]] = []

    for h in holdings:
        val = max(0.0, float(h.get("value_eur") or 0.0))
        if val <= 0.0:
            continue
        sym = str(h.get("symbol") or "")
        ac = str(h.get("asset_class") or "equity").lower()
        name = str(h.get("name") or "")
        cat = _fund_category(ac, name, sym)
        tf = TEILFREISTELLUNG_RATES.get(cat, 0.0)
        ret_pct = float(h.get("unrealized_return_pct") or 0.0)
        denom = 1.0 + ret_pct / 100.0
        gain_eur = val * (ret_pct / 100.0) / denom if denom > 1e-9 else 0.0
        cost_basis = max(0.0, val - gain_eur)
        taxable_gain = max(0.0, gain_eur) * (1.0 - tf)

        raw_ter = h.get("ter")
        ter = (
            float(raw_ter)
            if raw_ter is not None
            else (default_etf_ter if ac == "etf" and cat != "commodity_etc" else 0.0)
        )
        ter_eur = val * max(0.0, ter)
        raw_yield = h.get("distribution_yield")
        div_yield = (
            float(raw_yield)
            if raw_yield is not None
            else (
                0.0
                if cat in ("commodity_etc", "money_market_etf")
                else (default_etf_yield if ac == "etf" else default_equity_yield if ac == "equity" else 0.0)
            )
        )
        dist_gross = val * max(0.0, div_yield)
        dist_taxable = dist_gross * (1.0 - tf)

        pm = int(h.get("purchase_month") or 1)
        vp = (
            compute_vorabpauschale(
                cost_basis,
                val,
                distributions_eur=dist_gross if bool(h.get("distributing", False)) else 0.0,
                basiszins=eff_basiszins,
                tax_year=tax_year,
                fund_category=cat,
                purchase_month=pm,
                kirchensteuer_rate=kirchensteuer_rate,
            )
            if ac == "etf" and cat != "commodity_etc"
            else {"gross_vorabpauschale_eur": 0.0, "taxable_vorabpauschale_eur": 0.0, "tax_due_eur": 0.0}
        )

        total_eur += val
        total_unrealized_gain_eur += gain_eur
        total_taxable_gain_eur += taxable_gain
        if ac == "equity":
            direct_equity_taxable_gain_eur += taxable_gain
        else:
            other_taxable_gain_eur += taxable_gain
        total_vorab_gross_eur += vp["gross_vorabpauschale_eur"]
        total_vorab_tax_eur += vp["tax_due_eur"]
        total_ter_drag_eur += ter_eur
        total_dist_gross_eur += dist_gross
        total_dist_taxable_eur += dist_taxable
        rows.append(
            {
                "symbol": sym,
                "asset_class": ac,
                "fund_category": cat,
                "value_eur": round(val, 2),
                "teilfreistellung_rate": tf,
                "unrealized_gain_eur": round(gain_eur, 2),
                "taxable_gain_eur": round(taxable_gain, 2),
                "vorabpauschale_gross_eur": round(vp["gross_vorabpauschale_eur"], 2),
                "vorabpauschale_tax_eur": round(vp["tax_due_eur"], 2),
                "ter_drag_eur": round(ter_eur, 2),
                "dist_gross_eur": round(dist_gross, 2),
            }
        )

    # EStG §20 Abs. 6: equity loss pool offsets ONLY direct equity gains; general loss pool offsets everything else.
    eq_pool = max(0.0, float(equity_loss_pool_eur))
    gen_pool = max(0.0, float(general_loss_pool_eur))
    eq_offset = min(direct_equity_taxable_gain_eur, eq_pool)
    eq_after_pool = direct_equity_taxable_gain_eur - eq_offset
    eq_pool_rem = eq_pool - eq_offset
    taxable_before_gen = eq_after_pool + other_taxable_gain_eur
    gen_offset = min(taxable_before_gen, gen_pool)
    taxable_after_pools = taxable_before_gen - gen_offset
    gen_pool_rem = gen_pool - gen_offset

    remaining_allowance = max(0.0, float(pauschbetrag_eur) - max(0.0, float(pauschbetrag_used_eur)))
    harvestable_taxable_gain = min(taxable_after_pools, remaining_allowance)
    dist_after_gen_pool = max(0.0, total_dist_taxable_eur - gen_pool_rem)
    dist_tax_after_allowance = max(0.0, dist_after_gen_pool - remaining_allowance) * eff_rate
    net_dist_cashflow_eur = max(0.0, total_dist_gross_eur - dist_tax_after_allowance)
    ter_drag_bps = (total_ter_drag_eur / total_eur * 10_000.0) if total_eur > 0 else 0.0
    tax_if_liquidated = max(0.0, taxable_after_pools - remaining_allowance) * eff_rate

    return {
        "disclaimer": DISCLAIMER,
        "abgeltungsteuer_soli_rate": round(eff_rate, 6),
        "kirchensteuer_rate": max(0.0, float(kirchensteuer_rate)),
        "basiszins": float(eff_basiszins),
        "tax_year": int(tax_year) if tax_year is not None else None,
        "basiszins_table": {str(k): v for k, v in BASISZINS_BY_YEAR.items()},
        "pauschbetrag_eur": float(pauschbetrag_eur),
        "pauschbetrag_remaining_eur": round(remaining_allowance, 2),
        "equity_loss_pool_remaining_eur": round(eq_pool_rem, 2),
        "general_loss_pool_remaining_eur": round(gen_pool_rem, 2),
        "total_eur": round(total_eur, 2),
        "unrealized_gain_eur": round(total_unrealized_gain_eur, 2),
        "taxable_gain_after_tf_eur": round(total_taxable_gain_eur, 2),
        "taxable_gain_after_pools_eur": round(taxable_after_pools, 2),
        "harvestable_gain_eur": round(harvestable_taxable_gain, 2),
        "tax_if_fully_liquidated_eur": round(tax_if_liquidated, 2),
        "vorabpauschale_gross_eur": round(total_vorab_gross_eur, 2),
        "vorabpauschale_liquidity_eur": round(total_vorab_tax_eur, 2),
        "annual_ter_drag_eur": round(total_ter_drag_eur, 2),
        "annual_ter_drag_bps": round(ter_drag_bps, 2),
        "annual_dist_gross_eur": round(total_dist_gross_eur, 2),
        "annual_dist_net_eur": round(net_dist_cashflow_eur, 2),
        "positions": rows,
    }


def estimate_order_tax_impact(
    orders: list[dict[str, Any]],
    *,
    pauschbetrag_remaining_eur: float = SPARERPAUSCHBETRAG_SINGLE,
    equity_loss_pool_eur: float = 0.0,
    general_loss_pool_eur: float = 0.0,
    kirchensteuer_rate: float = 0.0,
) -> dict[str, Any]:
    """Estimate German realized capital gains tax per sell order respecting Teilfreistellung, loss pools & allowance."""
    eff_rate = effective_abgeltungsteuer_rate(kirchensteuer_rate)
    eq_pool = max(0.0, float(equity_loss_pool_eur))
    gen_pool = max(0.0, float(general_loss_pool_eur))
    allow = max(0.0, float(pauschbetrag_remaining_eur))
    per_symbol: dict[str, float] = {}
    total_tax = 0.0
    total_taxable = 0.0
    for row in orders:
        sym = str(row.get("symbol") or "")
        delta = float(row.get("delta_eur") or 0.0)
        gain = float(row.get("realized_gain_eur") or 0.0)
        if delta >= -1e-9 or gain <= 0.0:
            per_symbol[sym] = 0.0
            continue
        ac = str(row.get("asset_class") or "equity").lower()
        name = str(row.get("name") or "")
        tf = TEILFREISTELLUNG_RATES.get(_fund_category(ac, name, sym), 0.0)
        taxable = gain * (1.0 - tf)
        total_taxable += taxable
        if ac == "equity":
            used_eq = min(taxable, eq_pool)
            taxable -= used_eq
            eq_pool -= used_eq
        used_gen = min(taxable, gen_pool)
        taxable -= used_gen
        gen_pool -= used_gen
        used_allow = min(taxable, allow)
        taxable -= used_allow
        allow -= used_allow
        tax = round(max(0.0, taxable) * eff_rate, 2)
        per_symbol[sym] = tax
        total_tax += tax
    return {
        "effective_rate": round(eff_rate, 6),
        "taxable_gain_total_eur": round(total_taxable, 2),
        "estimated_tax_total_eur": round(total_tax, 2),
        "per_symbol_tax_eur": per_symbol,
        "pauschbetrag_left_eur": round(allow, 2),
        "equity_loss_pool_left_eur": round(eq_pool, 2),
        "general_loss_pool_left_eur": round(gen_pool, 2),
    }


@dataclass
class FifoLotDE:
    """Single acquisition lot tracked in strict German EStG §20 Abs. 4 FIFO order."""

    qty: float
    cost_basis_eur: float
    accumulated_vorab_eur: float = 0.0
    acquired_year: int = 0
    acquired_month: int = 1
    acquired_price_eur: float = 0.0


def _resolve_asset_type_and_category(
    symbol: str,
    symbol_asset_type: Mapping[str, str] | None,
    symbol_teilfreistellung: Mapping[str, float] | None,
) -> tuple[str, str, float]:
    sym_u = symbol.strip().upper()
    raw_type = (symbol_asset_type or {}).get(symbol) or (symbol_asset_type or {}).get(sym_u)
    if raw_type:
        at = raw_type.strip().lower()
    elif sym_u in _COMMODITY_ETC_SYMBOLS:
        at = "gold_etc"
    elif (
        sym_u in _MONEY_MARKET_ETF_SYMBOLS
        or sym_u.endswith(".DE")
        or sym_u.endswith(".PA")
        or sym_u.endswith(".AS")
        or sym_u.endswith(".L")
    ):
        at = "fund"
    elif sym_u.endswith("USDT") or sym_u in {"BTC", "ETH", "SOL", "SIMBTC", "SIMETH"}:
        at = "crypto"
    else:
        at = "stock"

    if at in {"gold_etc", "commodity_etc", "etc"}:
        return "gold_etc", "commodity_etc", 0.0
    if at == "crypto":
        return "crypto", "direct", 0.0
    if at in {"stock", "equity", "direct"}:
        return "stock", "direct", 0.0

    # Fund / ETF
    if symbol_teilfreistellung and (symbol in symbol_teilfreistellung or sym_u in symbol_teilfreistellung):
        tf = float(
            symbol_teilfreistellung[symbol] if symbol in symbol_teilfreistellung else symbol_teilfreistellung[sym_u]
        )
        tf = max(0.0, min(0.60, tf))
        cat = "equity_etf" if tf >= 0.25 else ("mixed_etf" if tf >= 0.10 else "money_market_etf")
        return "fund", cat, tf
    cat = _fund_category("etf", "", sym_u)
    return "fund", cat, TEILFREISTELLUNG_RATES.get(cat, 0.0)


def simulate_fifo_tax_lots_de(
    prices_eur: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    initial_capital_eur: float = 10_000.0,
    fee_bps: float = 10.0,
    min_trade_eur: float = 50.0,
    fixed_order_fee_eur: float = 1.0,
    symbol_asset_type: Mapping[str, str] | None = None,
    symbol_teilfreistellung: Mapping[str, float] | None = None,
    pauschbetrag_eur: float = SPARERPAUSCHBETRAG_SINGLE,
    kirchensteuer_rate: float = 0.0,
) -> dict[str, Any]:
    """Strictly causal German FIFO tax-lot & dual loss-pool backtest engine.

    Enforces:
    - ``EStG §20 Abs. 4`` FIFO lot matching on partial and full sales.
    - ``EStG §20 Abs. 6`` asymmetric loss pools: ``Aktienverlusttopf`` offsets direct
      stock gains only; ``Sonstiger Verlusttopf`` offsets ETF/fund, crypto, other gains,
      and ``Vorabpauschale`` (as well as residual direct stock gains).
    - ``InvStG §20`` symmetric ``Teilfreistellung`` on fund gains/losses.
    - ``InvStG §18`` annual ``Vorabpauschale`` with pro-rata mid-year acquisition months
      and ``InvStG §19 Abs. 1 Satz 3`` cost-basis step-up (gross pre-TF amount stored on
      each lot to prevent double taxation on subsequent FIFO lot sales).
    - Annual ``Sparer-Pauschbetrag`` reset each calendar year.
    - Strict ``lag = 1`` execution: weights decided at bar ``t`` execute at ``P_t`` and
      accrue returns from ``P_t`` to ``P_{t+1}``.
    """
    if prices_eur.empty or target_weights.empty:
        empty_s = pd.Series(dtype=float)
        return {
            "equity_eur": empty_s,
            "gross_equity_eur": empty_s,
            "after_tax_returns": empty_s,
            "total_tax_paid_eur": 0.0,
            "vorabpauschale_tax_paid_eur": 0.0,
            "capital_gains_tax_paid_eur": 0.0,
            "total_fees_paid_eur": 0.0,
            "ending_equity_loss_pool_eur": 0.0,
            "ending_general_loss_pool_eur": 0.0,
            "lots_closed": 0,
            "annual_ledger": [],
            "disclaimer": DISCLAIMER,
        }

    common_cols = [c for c in prices_eur.columns if c in target_weights.columns]
    idx = pd.DatetimeIndex(pd.to_datetime(prices_eur.index, utc=True)).sort_values()
    px = prices_eur.reindex(index=idx, columns=common_cols).astype(float)
    tw = target_weights.reindex(index=idx, columns=common_cols).fillna(0.0).astype(float)

    eff_rate = effective_abgeltungsteuer_rate(kirchensteuer_rate)
    fee_frac = max(0.0, float(fee_bps)) / 1e4
    fixed_fee = max(0.0, float(fixed_order_fee_eur))
    min_trade = max(0.0, float(min_trade_eur))

    sym_meta = {
        sym: _resolve_asset_type_and_category(str(sym), symbol_asset_type, symbol_teilfreistellung)
        for sym in common_cols
    }

    # Causal forward-filled price cache for mark-to-market only (never fills pre-listing NaNs).
    last_px: dict[str, float] = {}
    lots: dict[str, list[FifoLotDE]] = {str(s): [] for s in common_cols}
    cash_eur = float(initial_capital_eur)

    # Parallel gross (tax-free, fee-free) shadow portfolio for apples-to-apples drag comparison.
    gross_qty: dict[str, float] = {str(s): 0.0 for s in common_cols}
    gross_cash = float(initial_capital_eur)

    eq_loss_pool = 0.0
    gen_loss_pool = 0.0
    rem_pauschbetrag = max(0.0, float(pauschbetrag_eur))

    total_vorab_tax = 0.0
    total_cg_tax = 0.0
    total_fees = 0.0
    lots_closed = 0

    current_year = int(idx[0].year)
    year_start_px: dict[str, float] = {}
    for s in common_cols:
        v0 = px.iloc[0][s]
        if np.isfinite(v0) and v0 > 0.0:
            year_start_px[str(s)] = float(v0)
            last_px[str(s)] = float(v0)

    yr_vorab_tax = 0.0
    yr_cg_tax = 0.0
    yr_fees = 0.0
    annual_ledger: list[dict[str, Any]] = []

    equity_vals = np.zeros(len(idx), dtype=float)
    gross_vals = np.zeros(len(idx), dtype=float)

    def _apply_positive_tax(taxable_amt: float, is_stock: bool) -> float:
        nonlocal eq_loss_pool, gen_loss_pool, rem_pauschbetrag
        rem = max(0.0, taxable_amt)
        if is_stock and eq_loss_pool > 0.0:
            used = min(rem, eq_loss_pool)
            rem -= used
            eq_loss_pool -= used
        if gen_loss_pool > 0.0:
            used = min(rem, gen_loss_pool)
            rem -= used
            gen_loss_pool -= used
        if rem_pauschbetrag > 0.0:
            used = min(rem, rem_pauschbetrag)
            rem -= used
            rem_pauschbetrag -= used
        return rem * eff_rate

    for t in range(len(idx)):
        ts = idx[t]
        ts_year = int(ts.year)
        ts_month = int(ts.month)

        # Year rollover: assess InvStG §18 Vorabpauschale for current_year using prior bar's close prices.
        if ts_year > current_year:
            vp_taxable_total = 0.0
            for sym in (str(c) for c in common_cols):
                at, cat, tf = sym_meta[sym]
                if at != "fund" or cat == "commodity_etc":
                    continue
                end_p = last_px.get(sym, 0.0)
                if end_p <= 0.0:
                    continue
                for lot in lots[sym]:
                    if lot.qty <= 1e-12:
                        continue
                    if lot.acquired_year == current_year:
                        start_p = lot.acquired_price_eur if lot.acquired_price_eur > 0.0 else end_p
                        pm = lot.acquired_month
                    else:
                        start_p = year_start_px.get(sym, end_p)
                        pm = 1
                    vp = compute_vorabpauschale(
                        lot.qty * start_p,
                        lot.qty * end_p,
                        distributions_eur=0.0,
                        tax_year=current_year,
                        fund_category=cat,
                        purchase_month=pm,
                        kirchensteuer_rate=kirchensteuer_rate,
                    )
                    gross_vp = float(vp["gross_vorabpauschale_eur"])
                    if gross_vp > 0.0:
                        # InvStG §19 Abs. 1 Satz 3: step up lot basis by gross pre-TF Vorabpauschale.
                        lot.accumulated_vorab_eur += gross_vp
                        vp_taxable_total += gross_vp * (1.0 - tf)

            if vp_taxable_total > 0.0:
                vp_tax = _apply_positive_tax(vp_taxable_total, is_stock=False)
                cash_eur -= vp_tax
                total_vorab_tax += vp_tax
                yr_vorab_tax += vp_tax

            annual_ledger.append(
                {
                    "year": current_year,
                    "vorabpauschale_tax_eur": round(yr_vorab_tax, 4),
                    "capital_gains_tax_eur": round(yr_cg_tax, 4),
                    "fees_eur": round(yr_fees, 4),
                    "ending_equity_loss_pool_eur": round(eq_loss_pool, 4),
                    "ending_general_loss_pool_eur": round(gen_loss_pool, 4),
                    "pauschbetrag_remaining_eur": round(rem_pauschbetrag, 4),
                }
            )
            current_year = ts_year
            yr_vorab_tax = 0.0
            yr_cg_tax = 0.0
            yr_fees = 0.0
            rem_pauschbetrag = max(0.0, float(pauschbetrag_eur))
            year_start_px = dict(last_px)

        # Update causal prices at bar t.
        px_row = px.iloc[t]
        for c in common_cols:
            v = px_row[c]
            if np.isfinite(v) and v > 0.0:
                sym = str(c)
                last_px[sym] = float(v)
                if sym not in year_start_px:
                    year_start_px[sym] = float(v)

        # Mark-to-market BEFORE executing bar t rebalance trades (lag = 1 return accrual).
        mv_net = sum(sum(lt.qty for lt in lots[str(c)]) * last_px.get(str(c), 0.0) for c in common_cols)
        mv_gross = sum(gross_qty[str(c)] * last_px.get(str(c), 0.0) for c in common_cols)
        port_val = cash_eur + mv_net
        gross_val = gross_cash + mv_gross
        equity_vals[t] = port_val
        gross_vals[t] = gross_val

        # Long-only clamped target weights at bar t.
        w_row = np.clip(tw.iloc[t].to_numpy(dtype=float), 0.0, 1.0)
        w_row = np.where(np.isfinite(w_row), w_row, 0.0)
        w_sum = float(w_row.sum())
        if w_sum > 1.0:
            w_row /= w_sum

        # Shadow gross rebalance (exact, fee-free, tax-free).
        for j, c in enumerate(common_cols):
            sym = str(c)
            p_cur = last_px.get(sym, 0.0)
            if p_cur <= 0.0 or not np.isfinite(px_row[c]):
                continue
            target_gross_eur = max(0.0, gross_val) * float(w_row[j])
            cur_gross_eur = gross_qty[sym] * p_cur
            dg = target_gross_eur - cur_gross_eur
            if abs(dg) > 1e-9:
                gross_qty[sym] = max(0.0, gross_qty[sym] + dg / p_cur)
                gross_cash -= dg

        # Compute net orders honoring min_trade_eur.
        sell_orders: list[tuple[str, float, float]] = []
        buy_orders: list[tuple[str, float, float]] = []
        for j, c in enumerate(common_cols):
            sym = str(c)
            p_cur = last_px.get(sym, 0.0)
            if p_cur <= 0.0 or not np.isfinite(px_row[c]):
                continue
            cur_qty = sum(lt.qty for lt in lots[sym])
            cur_eur = cur_qty * p_cur
            target_eur = max(0.0, port_val) * float(w_row[j])
            delta_eur = target_eur - cur_eur
            if delta_eur < -1e-9 and (abs(delta_eur) >= min_trade or target_eur == 0.0):
                sell_orders.append((sym, min(cur_qty, abs(delta_eur) / p_cur), p_cur))
            elif delta_eur > 1e-9 and delta_eur >= min_trade:
                buy_orders.append((sym, delta_eur, p_cur))

        # Execute SELLS first in strict FIFO order.
        for sym, sell_qty_req, p_cur in sell_orders:
            if sell_qty_req <= 1e-12:
                continue
            gross_proceeds_tot = sell_qty_req * p_cur
            order_fee = fixed_fee + gross_proceeds_tot * fee_frac
            total_fees += order_fee
            yr_fees += order_fee
            fee_per_unit = order_fee / sell_qty_req

            at, _cat, tf = sym_meta[sym]
            is_stock = at == "stock"
            rem_qty = sell_qty_req
            sym_lots = lots[sym]
            while rem_qty > 1e-12 and sym_lots:
                head = sym_lots[0]
                take = min(rem_qty, head.qty)
                frac = take / head.qty if head.qty > 0.0 else 1.0
                cost_slice = head.cost_basis_eur * frac
                vorab_slice = head.accumulated_vorab_eur * frac
                net_proc = take * p_cur - fee_per_unit * take
                raw_gain = net_proc - cost_slice - vorab_slice
                taxable_delta = raw_gain * (1.0 - tf) if at == "fund" else raw_gain

                cash_eur += net_proc
                if taxable_delta < -1e-12:
                    if is_stock:
                        eq_loss_pool += abs(taxable_delta)
                    else:
                        gen_loss_pool += abs(taxable_delta)
                elif taxable_delta > 1e-12:
                    tax = _apply_positive_tax(taxable_delta, is_stock=is_stock)
                    cash_eur -= tax
                    total_cg_tax += tax
                    yr_cg_tax += tax

                if frac >= 1.0 - 1e-12:
                    sym_lots.pop(0)
                    lots_closed += 1
                else:
                    head.qty -= take
                    head.cost_basis_eur -= cost_slice
                    head.accumulated_vorab_eur -= vorab_slice
                rem_qty -= take

        # Execute BUYS capped by available cash (zero margin borrowing).
        for sym, buy_eur_req, p_cur in buy_orders:
            if cash_eur <= fixed_fee + 1.0:
                break
            max_gross = (cash_eur - fixed_fee) / (1.0 + fee_frac)
            gross_buy = min(buy_eur_req, max(0.0, max_gross))
            if gross_buy < min_trade - 1e-9:
                continue
            order_fee = fixed_fee + gross_buy * fee_frac
            total_cost = gross_buy + order_fee
            if total_cost > cash_eur + 1e-9:
                continue
            buy_qty = gross_buy / p_cur
            lots[sym].append(
                FifoLotDE(
                    qty=buy_qty,
                    cost_basis_eur=total_cost,
                    accumulated_vorab_eur=0.0,
                    acquired_year=ts_year,
                    acquired_month=ts_month,
                    acquired_price_eur=p_cur,
                )
            )
            cash_eur -= total_cost
            total_fees += order_fee
            yr_fees += order_fee

    # Record final partial/open year summary without assessing unfinished year-end Vorabpauschale.
    annual_ledger.append(
        {
            "year": current_year,
            "vorabpauschale_tax_eur": round(yr_vorab_tax, 4),
            "capital_gains_tax_eur": round(yr_cg_tax, 4),
            "fees_eur": round(yr_fees, 4),
            "ending_equity_loss_pool_eur": round(eq_loss_pool, 4),
            "ending_general_loss_pool_eur": round(gen_loss_pool, 4),
            "pauschbetrag_remaining_eur": round(rem_pauschbetrag, 4),
        }
    )

    eq_series = pd.Series(equity_vals, index=idx, name="equity_eur")
    gross_series = pd.Series(gross_vals, index=idx, name="gross_equity_eur")
    at_rets = eq_series.pct_change().fillna(0.0)
    at_rets.name = "after_tax_returns"

    return {
        "equity_eur": eq_series,
        "gross_equity_eur": gross_series,
        "after_tax_returns": at_rets,
        "total_tax_paid_eur": round(total_vorab_tax + total_cg_tax, 4),
        "vorabpauschale_tax_paid_eur": round(total_vorab_tax, 4),
        "capital_gains_tax_paid_eur": round(total_cg_tax, 4),
        "total_fees_paid_eur": round(total_fees, 4),
        "ending_equity_loss_pool_eur": round(eq_loss_pool, 4),
        "ending_general_loss_pool_eur": round(gen_loss_pool, 4),
        "lots_closed": lots_closed,
        "annual_ledger": annual_ledger,
        "disclaimer": DISCLAIMER,
    }
