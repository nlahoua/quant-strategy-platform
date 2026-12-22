"""Kenneth R. French Data Library: daily Fama-French five factors (2x3) and momentum.

The files are zipped CSVs with free-text headers, values in percent. Each file is a vintage built from one CRSP
release; its ``Last-Modified`` header dates that vintage. Backfilled values are stamped
``min(day + 60 days, vintage date)`` (the library is updated monthly with a lag of one to two months), and values
that a later vintage changes become revisions in the data-hub.
"""

from __future__ import annotations

import io
import zipfile
from email.utils import parsedate_to_datetime

import pandas as pd
from qsp_core.ingest import HttpFetcher, stamp_knowledge

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip": {
        "Mkt-RF": "MKT_RF",
        "SMB": "SMB",
        "HML": "HML",
        "RMW": "RMW",
        "CMA": "CMA",
        "RF": "RF",
    },
    "F-F_Momentum_Factor_daily_CSV.zip": {"Mom": "MOM"},
}
PUBLICATION_LAG = pd.Timedelta(days=60)
MISSING = -99.0
COLUMNS = ["symbol", "event_time", "knowledge_time", "value"]


def parse_csv(text: str, names: dict[str, str]) -> pd.DataFrame:
    """Daily section of a library CSV -> long frame (symbol = factor, value as decimal)."""
    lines = text.splitlines()
    header_at = next(
        (i for i, line in enumerate(lines) if line.startswith(",") and any(k in line for k in names)), None
    )
    if header_at is None:
        raise ValueError("no factor header found")
    header = [h.strip() for h in lines[header_at].split(",")]
    rows = []
    for line in lines[header_at + 1 :]:
        cells = [c.strip() for c in line.split(",")]
        if not cells[0].isdigit() or len(cells[0]) != 8:
            break  # end of the daily section (blank line, copyright, annual block)
        rows.append(cells)
    df = pd.DataFrame(rows, columns=header[: len(rows[0])] if rows else header)
    df["event_time"] = pd.to_datetime(df.iloc[:, 0], format="%Y%m%d", utc=True)
    keep = {col: names[col] for col in df.columns if col in names}
    long = df.melt(id_vars="event_time", value_vars=list(keep), var_name="symbol", value_name="value")
    long["symbol"] = long["symbol"].map(keep)
    pct = pd.to_numeric(long["value"], errors="coerce")
    long["value"] = pct.where(pct > MISSING) / 100.0  # the library marks missing values with -99.99 or -999
    return long.dropna(subset=["value"])


def vintage_time(last_modified: str | None, now: pd.Timestamp) -> pd.Timestamp:
    if not last_modified:
        return now
    try:
        ts = pd.Timestamp(parsedate_to_datetime(last_modified)).tz_convert("UTC")
    except (TypeError, ValueError):
        return now
    return min(ts, now)


def fetch(f: HttpFetcher, start: pd.Timestamp, now: pd.Timestamp) -> tuple[pd.DataFrame, dict[str, str]]:
    frames, vintages = [], {}
    for name, names in FILES.items():
        resp = f.get(BASE + name)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            text = z.read(z.namelist()[0]).decode("latin-1")
        vintage = vintage_time(resp.headers.get("Last-Modified"), now)
        vintages[name] = vintage.isoformat()
        df = parse_csv(text, names)
        df = df[df["event_time"] >= start]
        df["knowledge_time"] = stamp_knowledge(df["event_time"], PUBLICATION_LAG, vintage)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)[COLUMNS]
    return out.sort_values(["symbol", "event_time"]).reset_index(drop=True), vintages
