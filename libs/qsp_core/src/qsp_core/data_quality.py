"""Causal calendar-aware freshness, corporate-action split/cliff & minor-unit data-quality guardian.

Strictly read-only and bitemporal (filters ``event_time <= as_of`` and ``knowledge_time <= as_of``).
Zero external network access and zero private portfolio data (Privacy Invariant 13).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")
_SPLIT_FACTORS = (2.0, 3.0, 4.0, 5.0, 10.0, 20.0)


def validate_isin_iso6166(isin: str) -> bool:
    """Validate ISO-6166 ISIN format and Luhn check digit."""
    s = (isin or "").strip().upper()
    if not _ISIN_RE.match(s):
        return False
    digits = "".join(str(ord(ch) - 55) if "A" <= ch <= "Z" else ch for ch in s)
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = ord(ch) - 48
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def infer_exchange_calendar(symbol: str, capability: str = "") -> str:
    """Infer the home exchange trading calendar for a market symbol."""
    cap = (capability or "").strip().lower()
    s = (symbol or "").strip().upper()
    if cap.startswith("crypto.") or s.endswith("USDT") or s in {"BTC", "ETH", "SOL", "SIMBTC", "SIMETH"}:
        return "CRYPTO_24_7"
    if s.endswith(".DE"):
        return "XETRA"
    if s.endswith(".PA") or s.endswith(".AS"):
        return "EURONEXT"
    if s.endswith(".L"):
        return "LSE"
    if s.endswith(".SW"):
        return "SIX"
    if s.endswith(".CO"):
        return "OMX_CPH"
    if s.endswith(".T"):
        return "TSE"
    if s.endswith(".HK"):
        return "HKEX"
    return "NYSE_NASDAQ"


def _session_lag(older: pd.Timestamp, newer: pd.Timestamp, calendar: str) -> int:
    d0 = older.tz_convert("UTC").date()
    d1 = newer.tz_convert("UTC").date()
    if d1 <= d0:
        return 0
    if calendar == "CRYPTO_24_7":
        return int((d1 - d0).days)
    return int(np.busday_count(d0, d1))


def _classify_cliff(ratio: float) -> str:
    if (75.0 <= ratio <= 130.0) or (0.0075 <= ratio <= 0.0135):
        return "minor_unit_gbp_gbx_jump"
    inv = (1.0 / ratio) if ratio > 1e-12 else 0.0
    for k in _SPLIT_FACTORS:
        if abs(ratio - k) / k <= 0.08 or abs(inv - k) / k <= 0.08:
            return "unadjusted_split_suspect"
    return "extreme_gap_review"


def _filter_bitemporal(df: pd.DataFrame, as_of_ts: pd.Timestamp) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    work = df.copy()
    if "event_time" in work.columns:
        work["event_time"] = pd.to_datetime(work["event_time"], utc=True, errors="coerce")
        work = work[work["event_time"].notna() & (work["event_time"] <= as_of_ts)]
    if "knowledge_time" in work.columns:
        work["knowledge_time"] = pd.to_datetime(work["knowledge_time"], utc=True, errors="coerce")
        work = work[work["knowledge_time"].notna() & (work["knowledge_time"] <= as_of_ts)]
    return work


def audit_market_data_quality(
    bars_df: pd.DataFrame,
    *,
    as_of: pd.Timestamp | str,
    reference_df: pd.DataFrame | None = None,
    stale_session_limit: int = 3,
    split_cliff_threshold: float = 0.35,
    max_items: int = 50,
) -> dict[str, Any]:
    """Run causal calendar-aware staleness, split/minor-unit cliff & reference metadata audit."""
    as_of_ts = pd.Timestamp(as_of)
    as_of_ts = as_of_ts.tz_localize("UTC") if as_of_ts.tzinfo is None else as_of_ts.tz_convert("UTC")

    stale_symbols: list[dict[str, Any]] = []
    suspect_cliffs: list[dict[str, Any]] = []
    reference_warnings: list[dict[str, Any]] = []
    calendars: dict[str, dict[str, Any]] = {}
    symbols_checked = 0

    work = _filter_bitemporal(bars_df, as_of_ts)
    if not work.empty and {"symbol", "event_time", "close"}.issubset(work.columns):
        work["symbol"] = work["symbol"].astype(str)
        work["close"] = pd.to_numeric(work["close"], errors="coerce")
        work = work[work["close"].notna() & (work["close"] > 0.0)]
        sort_cols = ["symbol", "event_time"] + (["knowledge_time"] if "knowledge_time" in work.columns else [])
        work = work.sort_values(sort_cols, kind="stable").drop_duplicates(subset=["symbol", "event_time"], keep="last")
        if "capability" in work.columns:
            sym_cal = {
                str(s): infer_exchange_calendar(str(s), str(c))
                for s, c in work.groupby("symbol", sort=False)["capability"].last().items()
            }
        else:
            sym_cal = {str(s): infer_exchange_calendar(str(s)) for s in work["symbol"].unique()}

        symbols_checked = len(sym_cal)
        sym_last = work.groupby("symbol", sort=False)["event_time"].max()

        cal_heads: dict[str, pd.Timestamp] = {}
        cal_counts: dict[str, int] = {}
        for sym, last_ts in sym_last.items():
            cal = sym_cal[str(sym)]
            cal_counts[cal] = cal_counts.get(cal, 0) + 1
            if cal not in cal_heads or last_ts > cal_heads[cal]:
                cal_heads[cal] = last_ts

        for cal in sorted(cal_heads):
            calendars[cal] = {
                "symbols": cal_counts[cal],
                "head_event_time": cal_heads[cal].isoformat(),
                "stale_count": 0,
            }

        for sym, last_ts in sorted(sym_last.items(), key=lambda kv: str(kv[0])):
            cal = sym_cal[str(sym)]
            head = cal_heads[cal]
            lag = _session_lag(last_ts, head, cal)
            if lag > stale_session_limit:
                calendars[cal]["stale_count"] += 1
                stale_symbols.append(
                    {
                        "symbol": str(sym),
                        "calendar": cal,
                        "last_event_time": last_ts.isoformat(),
                        "calendar_head": head.isoformat(),
                        "sessions_behind": lag,
                    }
                )

        # Scan non-crypto close series for unadjusted split / GBp-GBP minor-unit cliffs.
        for sym, grp in work.groupby("symbol", sort=True):
            cal = sym_cal[str(sym)]
            if cal == "CRYPTO_24_7" or len(grp) < 2:
                continue
            closes = grp["close"].to_numpy(dtype=float)
            ev_ts = grp["event_time"].tolist()
            n = len(closes)
            skip_indices: set[int] = set()
            for t in range(1, n):
                if t in skip_indices:
                    continue
                prev_c = closes[t - 1]
                cur_c = closes[t]
                if prev_c <= 0.0 or cur_c <= 0.0:
                    continue
                ret = cur_c / prev_c - 1.0
                if abs(ret) <= split_cliff_threshold:
                    continue
                # Skip transient single-bar data glitches that revert >=50% within 3 bars (and the reversion bar).
                reverted = False
                jump = cur_c - prev_c
                for fwd in range(t + 1, min(n, t + 4)):
                    if abs(jump) > 1e-12 and (closes[fwd] - cur_c) / (-jump) >= 0.50:
                        reverted = True
                        skip_indices.add(fwd)
                        break
                if reverted:
                    continue
                ratio = cur_c / prev_c
                suspect_cliffs.append(
                    {
                        "symbol": str(sym),
                        "calendar": cal,
                        "event_time": pd.Timestamp(ev_ts[t]).isoformat(),
                        "prev_close": round(float(prev_c), 6),
                        "close": round(float(cur_c), 6),
                        "ratio": round(float(ratio), 6),
                        "return_pct": round(float(ret * 100.0), 2),
                        "classification": _classify_cliff(ratio),
                    }
                )

    if reference_df is not None and not reference_df.empty:
        ref_w = _filter_bitemporal(reference_df, as_of_ts)
        if not ref_w.empty and "symbol" in ref_w.columns:
            ref_sort = ["symbol"] + (["knowledge_time"] if "knowledge_time" in ref_w.columns else [])
            ref_w = ref_w.sort_values(ref_sort, kind="stable").drop_duplicates(subset=["symbol"], keep="last")
            for row in ref_w.to_dict(orient="records"):
                sym = str(row.get("symbol") or "").strip()
                isin = str(row.get("isin") or "").strip()
                if isin and not validate_isin_iso6166(isin):
                    reference_warnings.append({"symbol": sym, "field": "isin", "issue": f"invalid_iso6166:{isin}"})
                cur = str(row.get("currency") or "").strip().upper()
                if not cur or len(cur) != 3 or not cur.isalpha():
                    reference_warnings.append(
                        {"symbol": sym, "field": "currency", "issue": f"missing_or_invalid:{cur or 'empty'}"}
                    )
                raw_ter = row.get("ter")
                if raw_ter is not None and pd.notna(raw_ter):
                    try:
                        ter = float(raw_ter)
                        if ter < 0.0 or ter > 0.025:
                            reference_warnings.append(
                                {"symbol": sym, "field": "ter", "issue": f"out_of_bounds:{ter:.6f}"}
                            )
                    except (TypeError, ValueError):
                        reference_warnings.append({"symbol": sym, "field": "ter", "issue": f"non_numeric:{raw_ter}"})

    stale_symbols.sort(key=lambda r: (-int(r["sessions_behind"]), r["symbol"]))
    suspect_cliffs.sort(key=lambda r: (r["event_time"], r["symbol"]), reverse=True)
    has_warn = bool(stale_symbols or suspect_cliffs or reference_warnings)
    return {
        "status": "warning" if has_warn else "healthy",
        "as_of": as_of_ts.isoformat(),
        "symbols_checked": symbols_checked,
        "stale_session_limit": stale_session_limit,
        "split_cliff_threshold": split_cliff_threshold,
        "calendars": calendars,
        "stale_symbols_count": len(stale_symbols),
        "suspect_cliffs_count": len(suspect_cliffs),
        "reference_warnings_count": len(reference_warnings),
        "stale_symbols": stale_symbols[:max_items],
        "suspect_cliffs": suspect_cliffs[:max_items],
        "reference_warnings": reference_warnings[:max_items],
    }
