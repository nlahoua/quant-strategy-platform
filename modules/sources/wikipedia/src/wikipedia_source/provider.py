"""Wikipedia: a point-in-time S&P 500 universe and daily pageviews of company articles.

**Universe.** The constituents table of "List of S&P 500 companies" is read at one revision per month (MediaWiki
revisions API). Comparing consecutive revisions yields membership events; ``knowledge_time`` is the timestamp of
the first revision that shows the change, so the universe at any ``as_of`` is exactly what the list showed then
(no survivorship bias from today's list). ``event_time`` is the listed "date added" for additions and the first
revision without the symbol for removals (monthly resolution, conservative). Revisions with an implausible
member count (a vandalised or broken table) are skipped.

**Pageviews.** Wikimedia REST API, daily views by users (no bots) per article; a day is known 36 hours after
it starts (the daily data appears within hours of the day's end).
"""

from __future__ import annotations

import re
from urllib.parse import quote

import pandas as pd
from qsp_core.ingest import FetchError, HttpFetcher, stamp_knowledge

API = "https://en.wikipedia.org/w/api.php"
PAGE = "List of S&P 500 companies"
PAGEVIEWS = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
    "{article}/daily/{start}/{end}"
)
INDEX_ID = "SP500"
MIN_MEMBERS, MAX_MEMBERS = 450, 520  # the index has ~503 lines (some companies list two share classes)
PAGEVIEW_LAG = pd.Timedelta(hours=36)
UNIVERSE_COLUMNS = ["symbol", "event_time", "knowledge_time", "index_id", "member", "security", "sector", "article"]
PAGEVIEW_COLUMNS = ["symbol", "event_time", "knowledge_time", "article", "views"]

_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_LINK = re.compile(r"\[\[([^|\]]+)(?:\|([^\]]+))?\]\]")
_SYMBOL_TEMPLATE = re.compile(r"\{\{\s*[A-Za-z]*\s*symbol\s*\|\s*([^}|]+)", re.I)
_ATTRS = re.compile(r'^\s*(?:[a-z-]+\s*=\s*"[^"]*"\s*)+\|(?!\|)', re.I)
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _text(cell: str) -> str:
    cell = _LINK.sub(lambda m: m.group(2) or m.group(1), cell)
    cell = re.sub(r"\{\{[^}]*\}\}", "", cell)
    return re.sub(r"'{2,}", "", cell).strip()


def _cells(row: str, marker: str) -> list[str]:
    sep = r"\n\|\|?|\|\|" if marker == "|" else r"\n!|!!"
    cells = re.split(sep, row)[1:]
    return [_ATTRS.sub("", c).strip() for c in cells]


def parse_constituents(wikitext: str) -> pd.DataFrame:
    """The constituents table -> one row per listed symbol (symbol, security, sector, date_added, article)."""
    text = _COMMENT.sub("", _REF.sub("", wikitext))
    start = text.find('id="constituents"')
    start = text.rfind("{|", 0, start) if start >= 0 else text.find("{|")
    if start < 0:
        raise ValueError("no table in the page")
    end = text.find("\n|}", start)
    table = text[start : end if end > 0 else len(text)]
    rows = re.split(r"\n\|-[^\n]*", table)
    header_row = next((r for r in rows if "\n!" in r), None)
    if header_row is None:
        raise ValueError("constituents table has no header")
    header = [_text(h).lower() for h in _cells(header_row, "!")]

    def col(pred) -> int:
        for i, h in enumerate(header):
            if pred(h):
                return i
        raise ValueError(f"column not found in header {header}")

    i_sym = col(lambda h: "symbol" in h)
    i_sec = col(lambda h: "security" in h or "company" in h)
    i_sector = col(lambda h: "sector" in h and "sub" not in h)
    i_added = col(lambda h: "added" in h)
    out = []
    for r in rows:
        if r is header_row or "\n|" not in r:
            continue
        cells = _cells(r, "|")
        if len(cells) <= max(i_sym, i_sec, i_sector, i_added):
            continue
        m = _SYMBOL_TEMPLATE.search(cells[i_sym])
        symbol = (m.group(1) if m else _text(cells[i_sym])).strip().upper()
        if not symbol or not re.fullmatch(r"[A-Z0-9.\-]{1,10}", symbol):
            continue
        link = _LINK.search(cells[i_sec])
        article = link.group(1).strip() if link else _text(cells[i_sec])
        security = (link.group(2) or link.group(1)).strip() if link else _text(cells[i_sec])
        date = _DATE.search(cells[i_added])
        out.append(
            {
                "symbol": symbol,
                "security": security,
                "sector": _text(cells[i_sector]),
                "date_added": pd.Timestamp(date.group(1), tz="UTC") if date else pd.NaT,
                "article": article.replace(" ", "_"),
            }
        )
    return pd.DataFrame(out).drop_duplicates("symbol", keep="first").reset_index(drop=True)


def revision_at(f: HttpFetcher, at: pd.Timestamp) -> tuple[int, pd.Timestamp, str] | None:
    """The revision of the page that was current at ``at``: (revid, timestamp, wikitext)."""
    body = f.json(
        API,
        {
            "action": "query",
            "prop": "revisions",
            "titles": PAGE,
            "rvlimit": 1,
            "rvdir": "older",
            "rvstart": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
            "format": "json",
            "formatversion": 2,
        },
    )
    pages = body.get("query", {}).get("pages") or [{}]
    revs = pages[0].get("revisions") or []
    if not revs:
        return None
    r = revs[0]
    return int(r["revid"]), pd.Timestamp(r["timestamp"]).tz_convert("UTC"), r["slots"]["main"]["content"]


def snapshots(
    f: HttpFetcher, start: pd.Timestamp, now: pd.Timestamp
) -> tuple[list[tuple[pd.Timestamp, pd.DataFrame]], list[str]]:
    """One parsed revision per month start since ``start`` plus the current one; implausible ones are skipped."""
    grid = [*list(pd.date_range(start.floor("D"), now, freq="MS", tz="UTC")), now]
    seen: set[int] = set()
    out: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    skipped: list[str] = []
    for at in grid:
        rev = revision_at(f, at)
        if rev is None or rev[0] in seen:
            continue
        seen.add(rev[0])
        revid, ts, content = rev
        try:
            df = parse_constituents(content)
        except ValueError as exc:
            skipped.append(f"{revid}: {exc}")
            continue
        if not MIN_MEMBERS <= len(df) <= MAX_MEMBERS:
            skipped.append(f"{revid}: {len(df)} members (implausible)")
            continue
        out.append((ts, df))
    return sorted(out, key=lambda x: x[0]), skipped


def membership_events(snaps: list[tuple[pd.Timestamp, pd.DataFrame]], index_id: str = INDEX_ID) -> pd.DataFrame:
    """Consecutive revisions -> membership events (Data Contract v1, ``equities.us.universe``)."""
    rows: list[dict] = []
    last_event: dict[str, pd.Timestamp] = {}
    prev: pd.DataFrame | None = None

    def emit(sym: str, info: pd.Series, member: bool, event: pd.Timestamp, known: pd.Timestamp) -> None:
        rows.append(
            {
                "symbol": sym,
                "event_time": event,
                "knowledge_time": max(known, event),  # a listed future addition is recorded when it happens
                "index_id": index_id,
                "member": member,
                "security": info["security"],
                "sector": info["sector"],
                "article": info["article"],
            }
        )
        last_event[sym] = event

    for ts, snap in snaps:
        cur = snap.set_index("symbol")
        added = cur.index if prev is None else cur.index.difference(prev.index)
        for sym in added:
            info = cur.loc[sym]
            listed = info["date_added"]
            after_last = sym not in last_event or (pd.notna(listed) and listed > last_event[sym])
            event = listed if pd.notna(listed) and after_last else ts
            emit(sym, info, True, event, ts)
        if prev is not None:
            for sym in prev.index.difference(cur.index):
                emit(sym, prev.loc[sym], False, ts, ts)
        prev = cur
    if not rows:
        return pd.DataFrame(columns=UNIVERSE_COLUMNS)
    df = pd.DataFrame(rows)[UNIVERSE_COLUMNS]
    return df.sort_values(["symbol", "event_time"]).reset_index(drop=True)


def pageviews(
    f: HttpFetcher, symbol: str, article: str, start: pd.Timestamp, end: pd.Timestamp, now: pd.Timestamp
) -> pd.DataFrame:
    if end < start:
        return pd.DataFrame(columns=PAGEVIEW_COLUMNS)
    url = PAGEVIEWS.format(
        article=quote(article, safe=""), start=start.strftime("%Y%m%d00"), end=end.strftime("%Y%m%d00")
    )
    try:
        body = f.json(url)
    except FetchError as exc:
        if exc.status == 404:  # no views recorded in the range (or a renamed article)
            return pd.DataFrame(columns=PAGEVIEW_COLUMNS)
        raise
    items = pd.DataFrame(body.get("items") or [])
    if items.empty:
        return pd.DataFrame(columns=PAGEVIEW_COLUMNS)
    df = pd.DataFrame(
        {
            "symbol": symbol,
            "event_time": pd.to_datetime(items["timestamp"].str[:8], format="%Y%m%d", utc=True),
            "article": article,
            "views": items["views"].astype("int64"),
        }
    )
    df["knowledge_time"] = stamp_knowledge(df["event_time"], PAGEVIEW_LAG, now)
    return df[PAGEVIEW_COLUMNS].sort_values("event_time").reset_index(drop=True)
