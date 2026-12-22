"""reference-data – offline curated public benchmark catalog (zero private holdings)."""

from __future__ import annotations

import logging

import pandas as pd
from qsp_core import runtime, sim

log = logging.getLogger("qsp.reference-data")


# Online/hybrid real-market overrides (keeps simulated sim.M8_INSTRUMENTS untouched for M8 unit tests).
_ONLINE_REFERENCE_OVERRIDES: dict[str, dict[str, object]] = {
    # Xetra .DE listings quote and settle in EUR (underlying economic exposure lives in etf.holdings).
    "ZPRV.DE": {"currency": "EUR", "exchange": "XETRA", "ter": 0.0030},
    "IS3N.DE": {"currency": "EUR", "exchange": "XETRA", "ter": 0.0018},
    # Match Yahoo Finance's active EUWAX Gold II Stuttgart feed (EWG2.DE -> EWG2.SG alias).
    "EWG2.DE": {
        "isin": "DE000EWG2LD7",
        "name": "EUWAX Gold II Physical Gold ETC",
        "exchange": "STUTTGART",
        "currency": "EUR",
        "ter": 0.0,
    },
    # Confirm authoritative UCITS ETF TERs.
    "VWCE.DE": {"currency": "EUR", "exchange": "XETRA", "ter": 0.0014},
    "IWDA.AS": {"currency": "EUR", "exchange": "AMS", "ter": 0.0020},
    "XEON.DE": {"currency": "EUR", "exchange": "XETRA", "ter": 0.0010},
    "EXV6.DE": {"currency": "EUR", "exchange": "XETRA", "ter": 0.0046},
}


# Long-history (2015+) diversified Xetra UCITS ETF additions (online catalog only; sim.M8_INSTRUMENTS stays fixed).
_ONLINE_EXTRA_UCITS_ETFS: tuple[dict[str, object], ...] = (
    {
        "symbol": "EUNH.DE",
        "isin": "IE00B4WXJJ64",
        "name": "iShares Core EUR Govt Bond UCITS ETF",
        "asset_class": "etf",
        "exchange": "XETRA",
        "currency": "EUR",
        "sector": "Fixed Income",
        "industry": "EUR Government Bonds",
        "region": "Europe",
        "ter": 0.0007,
    },
    {
        "symbol": "IBCI.DE",
        "isin": "IE00B0M62X26",
        "name": "iShares EUR Inflation Linked Govt Bond UCITS ETF",
        "asset_class": "etf",
        "exchange": "XETRA",
        "currency": "EUR",
        "sector": "Fixed Income",
        "industry": "EUR Inflation-Linked Bonds",
        "region": "Europe",
        "ter": 0.0009,
    },
    {
        "symbol": "EXSA.DE",
        "isin": "DE0002635307",
        "name": "iShares STOXX Europe 600 UCITS ETF",
        "asset_class": "etf",
        "exchange": "XETRA",
        "currency": "EUR",
        "sector": "Broad Market",
        "industry": "Europe Large/Mid Cap",
        "region": "Europe",
        "ter": 0.0020,
    },
    {
        "symbol": "IS3Q.DE",
        "isin": "IE00BP3QZ601",
        "name": "iShares Edge MSCI World Quality Factor UCITS ETF",
        "asset_class": "etf",
        "exchange": "XETRA",
        "currency": "EUR",
        "sector": "Broad Market",
        "industry": "Global Quality Factor",
        "region": "Global",
        "ter": 0.0025,
    },
    {
        "symbol": "XDEB.DE",
        "isin": "IE00BL25JL35",
        "name": "Xtrackers MSCI World Minimum Volatility UCITS ETF",
        "asset_class": "etf",
        "exchange": "XETRA",
        "currency": "EUR",
        "sector": "Broad Market",
        "industry": "Global Minimum Volatility",
        "region": "Global",
        "ter": 0.0025,
    },
)


def build_catalog() -> pd.DataFrame:
    ts = pd.Timestamp("2021-01-04", tz="UTC")
    rows = []
    seen_syms: set[str] = set()
    for row in sim.M8_INSTRUMENTS:
        sym, isin, name, ac, exch, ccy, sec, ind, reg, ter, *_ = row
        if sym.startswith("LOCKED_"):
            continue
        rec: dict[str, object] = {
            "symbol": sym,
            "event_time": ts,
            "knowledge_time": ts,
            "isin": isin,
            "name": name,
            "asset_class": ac,
            "exchange": exch,
            "currency": ccy,
            "sector": sec,
            "industry": ind,
            "region": reg,
            "ter": float(ter),
        }
        override = _ONLINE_REFERENCE_OVERRIDES.get(str(sym))
        if override:
            rec.update(override)
        rows.append(rec)
        seen_syms.add(str(sym))
    extra_ts = pd.Timestamp("2015-01-02", tz="UTC")
    for extra in _ONLINE_EXTRA_UCITS_ETFS:
        if str(extra["symbol"]) in seen_syms:
            continue
        rows.append({**extra, "event_time": extra_ts, "knowledge_time": extra_ts})
        seen_syms.add(str(extra["symbol"]))
    # Public crypto benchmark reference
    rows.append(
        {
            "symbol": "BTCUSDT",
            "event_time": ts,
            "knowledge_time": ts,
            "isin": "",
            "name": "Bitcoin Spot (BTC/USDT)",
            "asset_class": "crypto",
            "exchange": "BINANCE",
            "currency": "USD",
            "sector": "Digital Assets",
            "industry": "Crypto",
            "region": "Global",
            "ter": 0.0,
        }
    )
    return pd.DataFrame(rows)


def refresh(ctx: runtime.SourceContext) -> dict:
    ctx.open(write="replace")
    if ctx.wants("instruments.reference"):
        df = build_catalog()
        ctx.push_frame("instruments.reference", df)
        log.info("reference-data pushed %d public benchmark records", len(df))
    session = ctx.close()
    return {"session_id": session["session_id"], "pushed": ctx.stats}


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh)
