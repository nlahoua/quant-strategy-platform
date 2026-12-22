"""Pure offline broker CSV importer (M11.7, Gate G17, E34).

Strictly networkless (zero HTTP/socket imports) and Privacy Invariant 13 compliant: converts local
Trade Republic / Scalable Capital / ING CSV exports into QSP portfolio TOML format. Never uploads or logs
private positions.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def validate_isin_checksum(isin: str) -> bool:
    """Validate ISO 6166 ISIN format and mod-10 (Luhn) check digit."""
    s = (isin or "").strip().upper()
    if not _ISIN_RE.match(s):
        return False
    digits = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in s)
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _parse_number(raw: str | None) -> float:
    """Parse German (``1.234,56 €``) or English (``1,234.56``) numbers cleanly."""
    if raw is None:
        return 0.0
    s = str(raw).strip().replace("\u00a0", "").replace(" ", "").replace("€", "").replace("$", "").replace("%", "")
    if not s or s in ("-", "–"):
        return 0.0
    # Determine decimal separator heuristically from last comma/dot.
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return 0.0


def _detect_delimiter(text: str) -> str:
    first = text.splitlines()[0] if text.splitlines() else ""
    return ";" if first.count(";") >= first.count(",") else ","


def _detect_broker(headers: list[str], broker: str) -> str:
    b = (broker or "auto").strip().lower()
    if b in ("trade_republic", "scalable", "ing"):
        return b
    low = " | ".join(h.strip().lower() for h in headers)
    # Match localized EU broker CSV column headers using ASCII Unicode escapes.
    if "kurswert" in low and "st\u00fcck" in low:
        return "ing"
    if "position value" in low or "depotwert" in low or "asset type" in low:
        return "scalable"
    return "trade_republic"


def _pick(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    lowered = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for cand in candidates:
        if lowered.get(cand):
            return lowered[cand]
    return ""


def _infer_asset_class(name: str, raw_type: str = "") -> str:
    blob = f"{name} {raw_type}".lower()
    if any(k in blob for k in ("etf", "ucits", "msci", "ftse", "spdr", "ishares", "vanguard", "amundi", "xtrackers")):
        return "etf"
    if any(k in blob for k in ("bitcoin", "btc", "ethereum", "eth", "crypto", "krypto")):
        return "crypto"
    if any(k in blob for k in ("bond", "anleihe", "treasury")):
        return "bond"
    return "equity"


def parse_broker_csv(
    csv_text: str,
    *,
    broker: str = "auto",
    portfolio_id: str = "local_imported",
    valuation_date: str | None = None,
) -> dict[str, Any]:
    """Parse broker CSV text into normalized QSP portfolio dict + plausibility warnings."""
    cleaned = csv_text.lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("CSV input is empty")
    delim = _detect_delimiter(cleaned)
    reader = csv.DictReader(io.StringIO(cleaned), delimiter=delim)
    headers = list(reader.fieldnames or [])
    if not headers:
        raise ValueError("CSV header row missing")
    detected = _detect_broker(headers, broker)

    positions: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen_keys: set[str] = set()
    duplicate_keys: list[str] = []
    valid_isin_count = 0
    zero_locked_count = 0
    for idx, row in enumerate(reader, start=1):
        name = _pick(row, ("name", "instrument", "wertpapier", "bezeichnung", "security", "titel"))
        isin = _pick(row, ("isin",)).upper()
        sym = _pick(row, ("symbol", "ticker", "wkn")).upper() or isin or f"POS_{idx}"
        raw_val = _pick(
            row,
            ("value_eur", "value", "wert", "kurswert", "depotwert", "position value", "marktwert", "market value"),
        )
        raw_qty = _pick(row, ("shares", "quantity", "qty", "anzahl", "st\u00fcck", "stuck"))
        raw_px = _pick(row, ("price", "price_eur", "kurs", "marktkurs"))
        raw_ret = _pick(
            row,
            ("unrealized_return_pct", "return_pct", "rendite", "performance", "gewinn/verlust %", "p&l %", "gv_pct"),
        )
        raw_type = _pick(row, ("asset_class", "asset type", "typ", "kategorie", "gattung"))
        # Include ASCII Unicode escape alias for localized EU broker CSV currency column.
        ccy = _pick(row, ("currency", "w\u00e4hrung", "ccy")).upper() or "EUR"
        sector = _pick(row, ("sector", "sektor", "branche")) or "Other"
        region = _pick(row, ("region",)) or "Global"

        signed_val = _parse_number(raw_val)
        if signed_val < 0.0:
            warnings.append(f"Row {idx} ({sym}): negative value {signed_val:.2f} clamped to 0.00")
        val_eur = max(0.0, signed_val)
        ret_pct = _parse_number(raw_ret)
        if not name and not isin and not sym:
            continue
        if not isin:
            warnings.append(f"Row {idx} ({sym}): missing ISIN — online resolution required")
        elif not _ISIN_RE.match(isin):
            warnings.append(f"Row {idx} ({sym}): non-standard ISIN {isin!r}")
        elif not validate_isin_checksum(isin):
            warnings.append(f"Row {idx} ({sym}): invalid ISO-6166 check digit for ISIN {isin!r}")
        else:
            valid_isin_count += 1

        dedup_key = isin or sym
        if dedup_key in seen_keys:
            duplicate_keys.append(dedup_key)
            warnings.append(f"Row {idx} ({sym}): duplicate holding key {dedup_key!r}")
        else:
            seen_keys.add(dedup_key)

        if raw_qty and raw_px and val_eur > 0.0:
            calc_val = _parse_number(raw_qty) * _parse_number(raw_px)
            if calc_val > 0.0 and abs(calc_val - val_eur) / max(val_eur, 1e-9) > 0.02:
                warnings.append(
                    f"Row {idx} ({sym}): shares*price ({calc_val:.2f}) differs from value ({val_eur:.2f}) by >2%"
                )

        if val_eur == 0.0:
            zero_locked_count += 1
        status = "non_tradable" if val_eur == 0.0 else "tradable"
        positions.append(
            {
                "symbol": sym,
                "isin": isin,
                "name": name or sym,
                "asset_class": _infer_asset_class(name, raw_type),
                "status": status,
                "value_eur": round(val_eur, 2),
                "unrealized_return_pct": round(ret_pct, 2),
                "savings_plan": False,
                "currency": ccy,
                "sector": sector,
                "region": region,
            }
        )

    if not positions:
        raise ValueError("no valid holdings rows found in CSV")
    total_eur = round(sum(float(p["value_eur"]) for p in positions), 2)
    val_date = valuation_date or datetime.now(UTC).strftime("%Y-%m-%d")
    return {
        "broker": detected,
        "portfolio": {
            "id": portfolio_id,
            "base_currency": "EUR",
            "valuation_date": val_date,
            "stated_total_eur": total_eur,
        },
        "costs": {"fixed_fee_eur": 1.00, "min_rebalance_delta_eur": 50.00},
        "positions": positions,
        "warnings": warnings,
        "diagnostics": {
            "detected_broker": detected,
            "delimiter": delim,
            "row_count": len(positions),
            "valid_isin_count": valid_isin_count,
            "duplicate_keys": duplicate_keys,
            "zero_value_locked_count": zero_locked_count,
        },
    }


def _toml_str(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def render_portfolio_toml(doc: dict[str, Any]) -> str:
    """Serialize normalized portfolio dict to clean QSP TOML format."""
    p = doc["portfolio"]
    c = doc.get("costs") or {"fixed_fee_eur": 1.0, "min_rebalance_delta_eur": 50.0}
    lines = [
        "# Generated offline by `qsp portfolio import-csv` (Privacy Invariant 13: keep local & gitignored).",
        "",
        "[portfolio]",
        f"id               = {_toml_str(p['id'])}",
        f"base_currency    = {_toml_str(p.get('base_currency', 'EUR'))}",
        f"valuation_date   = {_toml_str(p['valuation_date'])}",
        f"stated_total_eur = {float(p['stated_total_eur']):.2f}",
        "",
        "[costs]",
        f"fixed_fee_eur           = {float(c.get('fixed_fee_eur', 1.0)):.2f}",
        f"min_rebalance_delta_eur = {float(c.get('min_rebalance_delta_eur', 50.0)):.2f}",
        "",
    ]
    for pos in doc["positions"]:
        lines += [
            "[[positions]]",
            f"symbol                = {_toml_str(pos['symbol'])}",
            f"isin                  = {_toml_str(pos['isin'])}",
            f"name                  = {_toml_str(pos['name'])}",
            f"asset_class           = {_toml_str(pos['asset_class'])}",
            f"status                = {_toml_str(pos['status'])}",
            f"value_eur             = {float(pos['value_eur']):.2f}",
            f"unrealized_return_pct = {float(pos['unrealized_return_pct']):.2f}",
            f"savings_plan          = {'true' if pos.get('savings_plan') else 'false'}",
            f"currency              = {_toml_str(pos.get('currency', 'EUR'))}",
            f"sector                = {_toml_str(pos.get('sector', 'Other'))}",
            f"region                = {_toml_str(pos.get('region', 'Global'))}",
            "",
        ]
    return "\n".join(lines)


def import_csv_file(
    csv_path: Path,
    out_path: Path,
    *,
    broker: str = "auto",
    portfolio_id: str = "local_imported",
) -> dict[str, Any]:
    """Offline end-to-end CSV → TOML import writing only to ``out_path``."""
    raw = csv_path.read_text(encoding="utf-8-sig")
    doc = parse_broker_csv(raw, broker=broker, portfolio_id=portfolio_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_portfolio_toml(doc), encoding="utf-8")
    return {
        "broker": doc["broker"],
        "out_path": str(out_path),
        "positions": len(doc["positions"]),
        "total_eur": doc["portfolio"]["stated_total_eur"],
        "warnings": doc["warnings"],
    }
