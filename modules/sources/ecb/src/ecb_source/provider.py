"""Parsers for ECB daily FX reference XML (eurofxref) and €STR SDMX CSV."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import pandas as pd
from qsp_core.ingest import HttpFetcher

FX_HIST_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
FX_90D_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist-90d.xml"
ESTR_CSV_URL = "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?format=csvdata"
FX_COLS = ["symbol", "event_time", "knowledge_time", "rate"]
ESTR_COLS = ["symbol", "event_time", "knowledge_time", "value"]
DEFAULT_CURRENCIES = ("USD", "GBP", "CHF", "JPY", "DKK")


def parse_eurofxref_xml(xml_text: str, currencies: tuple[str, ...] = DEFAULT_CURRENCIES) -> pd.DataFrame:
    """Parse ECB eurofxref XML into ``fx.eur.reference`` rows stamped at 15:00 UTC."""
    root = ET.fromstring(xml_text)
    ns = {"ex": "http://www.ecb.int/vocabulary/2002-08-01/eurofxref"}
    rows: list[dict] = []
    wanted = {c.upper() for c in currencies}
    for day in root.findall(".//ex:Cube[@time]", ns):
        dt_str = day.attrib.get("time")
        if not dt_str:
            continue
        ts = pd.Timestamp(dt_str, tz="UTC") + pd.Timedelta(hours=15)
        for item in day.findall("ex:Cube", ns):
            ccy = item.attrib.get("currency", "").upper()
            rate_raw = item.attrib.get("rate")
            if ccy in wanted and rate_raw:
                rate = float(rate_raw)
                if rate > 0.0:
                    rows.append({"symbol": ccy, "event_time": ts, "knowledge_time": ts, "rate": rate})
    if not rows:
        return pd.DataFrame(columns=FX_COLS)
    return (
        pd.DataFrame(rows)
        .sort_values(["symbol", "event_time"])
        .drop_duplicates(["symbol", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def parse_estr_csv(csv_text: str) -> pd.DataFrame:
    """Parse ECB SDMX CSV for €STR into ``macro.eu.rates`` (annualized decimal, 1-day publication lag)."""
    df = pd.read_csv(io.StringIO(csv_text))
    if "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
        return pd.DataFrame(columns=ESTR_COLS)
    out = pd.DataFrame(
        {
            "symbol": "ESTR",
            "event_time": pd.to_datetime(df["TIME_PERIOD"], utc=True),
            "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce") / 100.0,
        }
    ).dropna(subset=["event_time", "value"])
    out["knowledge_time"] = out["event_time"] + pd.Timedelta(days=1)
    return (
        out[ESTR_COLS]
        .sort_values("event_time")
        .drop_duplicates(["symbol", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def fetch_fx(fetcher: HttpFetcher, currencies: tuple[str, ...] = DEFAULT_CURRENCIES) -> pd.DataFrame:
    resp = fetcher.get(FX_HIST_URL)
    return parse_eurofxref_xml(resp.text, currencies=currencies)


def fetch_estr(fetcher: HttpFetcher) -> pd.DataFrame:
    resp = fetcher.get(ESTR_CSV_URL)
    return parse_estr_csv(resp.text)
