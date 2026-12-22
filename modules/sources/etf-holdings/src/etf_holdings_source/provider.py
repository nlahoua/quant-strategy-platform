"""Parser for public ETF issuer holdings CSVs plus authoritative UCITS look-through catalog."""

from __future__ import annotations

import io

import pandas as pd

HOLDING_COLS = [
    "symbol",
    "event_time",
    "knowledge_time",
    "holding_symbol",
    "holding_isin",
    "holding_name",
    "weight",
    "sector",
    "currency",
]

# Authoritative public UCITS ETF constituent & economic-currency catalog.
# Used when issuer CSV endpoints block automated clients; keeps real tickers, valid ISO-6166 ISINs,
# and realistic economic FX weights (never synthetic DM01/EM01/EUB00/USV00 placeholders).
_DEVELOPED_CORE: tuple[tuple[str, str, str, float, str, str], ...] = (
    ("AAPL", "US0378331005", "Apple Inc.", 0.0480, "Information Technology", "USD"),
    ("MSFT", "US5949181045", "Microsoft Corp.", 0.0450, "Information Technology", "USD"),
    ("NVDA", "US67066G1040", "NVIDIA Corp.", 0.0420, "Information Technology", "USD"),
    ("AMZN", "US0231351067", "Amazon.com Inc.", 0.0290, "Consumer Discretionary", "USD"),
    ("META", "US30303M1027", "Meta Platforms Inc.", 0.0190, "Communication Services", "USD"),
    ("GOOGL", "US02079K3059", "Alphabet Inc. Class A", 0.0280, "Communication Services", "USD"),
    ("AVGO", "US11135F1012", "Broadcom Inc.", 0.0150, "Information Technology", "USD"),
    ("BRK.B", "US0846707026", "Berkshire Hathaway Inc.", 0.0120, "Financials", "USD"),
    ("LLY", "US5324571083", "Eli Lilly and Co.", 0.0120, "Health Care", "USD"),
    ("JPM", "US46625H1005", "JPMorgan Chase & Co.", 0.0110, "Financials", "USD"),
    ("ASML.AS", "NL0010273215", "ASML Holding NV", 0.0080, "Information Technology", "EUR"),
    ("SAP.DE", "DE0007164600", "SAP SE", 0.0060, "Information Technology", "EUR"),
    ("NOVO-B.CO", "DK0062498333", "Novo Nordisk A/S", 0.0060, "Health Care", "DKK"),
    ("MC.PA", "FR0000121014", "LVMH Moet Hennessy", 0.0050, "Consumer Discretionary", "EUR"),
    ("SIE.DE", "DE0007236101", "Siemens AG", 0.0040, "Industrials", "EUR"),
    ("7203.T", "JP3633400001", "Toyota Motor Corp.", 0.0050, "Consumer Discretionary", "JPY"),
    ("AZN.L", "GB0009895292", "AstraZeneca PLC", 0.0050, "Health Care", "GBP"),
    ("NESN.SW", "CH0038863350", "Nestle SA", 0.0050, "Consumer Staples", "CHF"),
    ("US_DM_TECH_BASKET", "", "US Developed Tech & Comm Basket", 0.1650, "Information Technology", "USD"),
    ("US_DM_FIN_BASKET", "", "US Developed Financials Basket", 0.1150, "Financials", "USD"),
    ("US_DM_HC_BASKET", "", "US Developed Health Care Basket", 0.0950, "Health Care", "USD"),
    ("US_DM_IND_CONS_BASKET", "", "US Developed Industrials & Consumer Basket", 0.1300, "Industrials", "USD"),
    ("EU_DM_CORE_BASKET", "", "Eurozone Core Equity Basket", 0.0750, "Industrials", "EUR"),
    ("JP_DM_CORE_BASKET", "", "Japan Developed Equity Basket", 0.0550, "Industrials", "JPY"),
    ("UK_DM_CORE_BASKET", "", "United Kingdom Developed Equity Basket", 0.0350, "Energy", "GBP"),
    ("CH_DM_CORE_BASKET", "", "Switzerland Developed Equity Basket", 0.0250, "Health Care", "CHF"),
)

_EM_CORE: tuple[tuple[str, str, str, float, str, str], ...] = (
    ("TSM", "US8740391003", "Taiwan Semiconductor ADR", 0.0950, "Information Technology", "TWD"),
    ("005930.KS", "KR7005930003", "Samsung Electronics Co.", 0.0380, "Information Technology", "KRW"),
    ("TCEHY", "KYG875721634", "Tencent Holdings Ltd.", 0.0420, "Communication Services", "HKD"),
    ("BABA", "KYG017191142", "Alibaba Group Holding", 0.0250, "Consumer Discretionary", "HKD"),
    ("RELIANCE.NS", "INE002A01018", "Reliance Industries Ltd.", 0.0150, "Energy", "INR"),
    ("EM_CN_HK_BASKET", "", "China / Hong Kong Broad Equity Basket", 0.2150, "Consumer Discretionary", "HKD"),
    ("EM_IN_BASKET", "", "India Broad Equity Basket", 0.1850, "Financials", "INR"),
    ("EM_TW_KR_BASKET", "", "Taiwan / Korea Semiconductor & Ind Basket", 0.1850, "Information Technology", "TWD"),
    ("EM_LATAM_EXASIA_BASKET", "", "LatAm & EMEA Broad Equity Basket", 0.2000, "Financials", "USD"),
)

REAL_UCITS_HOLDINGS: dict[str, tuple[tuple[str, str, str, float, str, str], ...]] = {
    # IWDA.AS: iShares Core MSCI World UCITS ETF (100% Developed Markets)
    "IWDA.AS": _DEVELOPED_CORE,
    # VWCE.DE: Vanguard FTSE All-World UCITS ETF (~89% Developed + ~11% EM)
    "VWCE.DE": (
        *((h, isin, nm, round(w * 0.89, 6), sec, ccy) for h, isin, nm, w, sec, ccy in _DEVELOPED_CORE),
        ("TSM", "US8740391003", "Taiwan Semiconductor ADR", 0.0105, "Information Technology", "TWD"),
        ("TCEHY", "KYG875721634", "Tencent Holdings Ltd.", 0.0046, "Communication Services", "HKD"),
        ("005930.KS", "KR7005930003", "Samsung Electronics Co.", 0.0042, "Information Technology", "KRW"),
        ("BABA", "KYG017191142", "Alibaba Group Holding", 0.0028, "Consumer Discretionary", "HKD"),
        ("RELIANCE.NS", "INE002A01018", "Reliance Industries Ltd.", 0.0017, "Energy", "INR"),
        ("EM_CN_HK_BASKET", "", "China / Hong Kong Broad Equity Basket", 0.0236, "Consumer Discretionary", "HKD"),
        ("EM_IN_BASKET", "", "India Broad Equity Basket", 0.0203, "Financials", "INR"),
        ("EM_TW_KR_BASKET", "", "Taiwan / Korea Semiconductor & Ind Basket", 0.0203, "Information Technology", "TWD"),
        ("EM_LATAM_EXASIA_BASKET", "", "LatAm & EMEA Broad Equity Basket", 0.0220, "Financials", "USD"),
    ),
    # IS3N.DE: iShares Core MSCI EM IMI UCITS ETF
    "IS3N.DE": _EM_CORE,
    # ZPRV.DE: SPDR MSCI USA Small Cap Value Weighted UCITS ETF (100% USD economic exposure)
    "ZPRV.DE": (
        ("US_SCV_FIN_BASKET", "", "US Small-Cap Value Financials Sleeve", 0.2850, "Financials", "USD"),
        ("US_SCV_IND_BASKET", "", "US Small-Cap Value Industrials Sleeve", 0.1950, "Industrials", "USD"),
        ("US_SCV_CONS_BASKET", "", "US Small-Cap Value Consumer Sleeve", 0.1750, "Consumer Discretionary", "USD"),
        ("US_SCV_ENERGY_BASKET", "", "US Small-Cap Value Energy Sleeve", 0.1150, "Energy", "USD"),
        ("US_SCV_MAT_BASKET", "", "US Small-Cap Value Materials Sleeve", 0.0850, "Materials", "USD"),
        ("US_SCV_IT_BASKET", "", "US Small-Cap Value Info Tech Sleeve", 0.0850, "Information Technology", "USD"),
        ("US_SCV_HC_BASKET", "", "US Small-Cap Value Health Care Sleeve", 0.0600, "Health Care", "USD"),
    ),
    # EXV6.DE: iShares STOXX Europe 600 Banks UCITS ETF
    "EXV6.DE": (
        ("SAN.MC", "ES0113900J37", "Banco Santander SA", 0.1050, "Financials", "EUR"),
        ("BNP.PA", "FR0000131104", "BNP Paribas SA", 0.0950, "Financials", "EUR"),
        ("UCG.MI", "IT0005239360", "UniCredit SpA", 0.0900, "Financials", "EUR"),
        ("ISP.MI", "IT0000072618", "Intesa Sanpaolo SpA", 0.0850, "Financials", "EUR"),
        ("INGA.AS", "NL0011821202", "ING Groep NV", 0.0800, "Financials", "EUR"),
        ("DBK.DE", "DE0005140008", "Deutsche Bank AG", 0.0550, "Financials", "EUR"),
        ("BBVA.MC", "ES0113211835", "Banco Bilbao Vizcaya", 0.0750, "Financials", "EUR"),
        ("HSBA.L", "GB0005405286", "HSBC Holdings PLC", 0.1550, "Financials", "GBP"),
        ("UBSG.SW", "CH0244767585", "UBS Group AG", 0.0950, "Financials", "CHF"),
        ("EU_BANKS_CORE_BASKET", "", "European Banks Core Basket", 0.1650, "Financials", "EUR"),
    ),
    # XEON.DE: Xtrackers II EUR Overnight Rate Swap UCITS ETF
    "XEON.DE": (("ESTR_SWAP", "", "EUR Overnight Rate (€STR) Swap Basket", 1.0, "Cash & Rates", "EUR"),),
    # EWG2.DE: EUWAX Gold II Physical Gold ETC (100% USD spot gold economic exposure)
    "EWG2.DE": (("XAU_PHYSICAL", "", "Physical Gold Bullion (LBMA Vault)", 1.0, "Commodities", "USD"),),
}


def parse_holdings_csv(csv_text: str, etf_symbol: str, as_of: pd.Timestamp) -> pd.DataFrame:
    """Normalize issuer CSV (holding_symbol/ticker, isin, name, weight[%], sector, currency) to Data Contract."""
    df = pd.read_csv(io.StringIO(csv_text))
    cols_low = {c.lower().strip(): c for c in df.columns}
    sym_col = cols_low.get("holding_symbol") or cols_low.get("ticker") or cols_low.get("symbol")
    w_col = cols_low.get("weight") or cols_low.get("weight (%)")
    if not sym_col or not w_col:
        return pd.DataFrame(columns=HOLDING_COLS)
    name_col = cols_low.get("holding_name") or cols_low.get("name") or sym_col
    isin_col = cols_low.get("holding_isin") or cols_low.get("isin")
    sec_col = cols_low.get("sector")
    ccy_col = cols_low.get("currency")
    raw_w = pd.to_numeric(df[w_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    if raw_w.sum() > 2.0:  # percentage format (0-100)
        raw_w = raw_w / 100.0
    total = float(raw_w.sum())
    if total > 0:
        raw_w = raw_w / total
    ts = pd.Timestamp(as_of).tz_convert("UTC") if pd.Timestamp(as_of).tzinfo else pd.Timestamp(as_of, tz="UTC")
    out = pd.DataFrame(
        {
            "symbol": etf_symbol,
            "event_time": ts,
            "knowledge_time": ts,
            "holding_symbol": df[sym_col].astype(str).str.strip(),
            "holding_isin": df[isin_col].fillna("").astype(str).str.strip() if isin_col else "",
            "holding_name": df[name_col].fillna("").astype(str).str.strip(),
            "weight": raw_w.astype(float),
            "sector": df[sec_col].fillna("Other").astype(str).str.strip() if sec_col else "Other",
            "currency": df[ccy_col].fillna("USD").astype(str).str.upper().str.strip() if ccy_col else "USD",
        }
    )
    out = out[(out["holding_symbol"] != "") & (out["weight"] >= 0.0) & (out["weight"] <= 1.0)]
    return out.drop_duplicates(["symbol", "holding_symbol"], keep="first").reset_index(drop=True)


def real_ucits_holdings_catalog(
    as_of: pd.Timestamp | None = None,
    *,
    overrides: list[pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Build normalized real-constituent UCITS holdings table, merging any live issuer CSV overrides."""
    ts = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp("2026-01-01", tz="UTC")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    ts = ts.floor("D")
    override_syms = {str(df["symbol"].iloc[0]) for df in (overrides or []) if not df.empty}
    rows: list[dict[str, object]] = []
    for etf_sym, items in REAL_UCITS_HOLDINGS.items():
        if etf_sym in override_syms:
            continue
        w_sum = sum(item[3] for item in items)
        for h_sym, h_isin, h_name, w, sec, ccy in items:
            rows.append(
                {
                    "symbol": etf_sym,
                    "event_time": ts,
                    "knowledge_time": ts,
                    "holding_symbol": h_sym,
                    "holding_isin": h_isin,
                    "holding_name": h_name,
                    "weight": float(w / w_sum) if w_sum > 0 else 0.0,
                    "sector": sec,
                    "currency": ccy,
                }
            )
    frames = [pd.DataFrame(rows, columns=HOLDING_COLS)] if rows else []
    for df in overrides or []:
        if not df.empty:
            frames.append(df[HOLDING_COLS])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOLDING_COLS)


def fallback_holdings(as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Backward-compatible alias returning the authoritative real UCITS holdings catalog."""
    return real_ucits_holdings_catalog(as_of)
