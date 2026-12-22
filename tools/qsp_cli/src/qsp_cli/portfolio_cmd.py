"""CLI commands for M8: ``qsp portfolio {resolve,import,show,propose}`` and ``qsp universe {screen,add,remove}``.

Privacy Invariant 13:
* Local resolution cache lives strictly in ``.qsp/portfolio_resolver_cache.json`` (gitignored & dockerignored).
* Never hardcode private/obscure holding names from ``user_real_portfolio.toml`` in this file.
* Never print raw sensitive holdings when not explicitly requested by the operator.
"""

from __future__ import annotations

import json
import tomllib
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import tomlkit
import typer
from qsp_core import sim
from rich.console import Console
from rich.table import Table

from .config import Config, find_root

portfolio_app = typer.Typer(no_args_is_help=True, help="Portfolio resolve, import, breakdown & 5-method optimizer.")
universe_app = typer.Typer(no_args_is_help=True, help="Causal screener & bitemporal active universe basket.")
console = Console(highlight=False)

YAHOO_SEARCH_URL = "https://query1.finance.yahoo.com/v1/finance/search"
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
ECB_DAILY_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
DISCLAIMER = "Model calculation, not investment advice."


def _cfg() -> Config:
    return Config(find_root())


def _api(c: Config) -> httpx.Client:
    return httpx.Client(
        base_url=f"http://127.0.0.1:{c.web_port}",
        timeout=60.0,
        headers={"Authorization": f"Bearer {c.admin_token()}"},
    )


def _default_portfolio_file(c: Config) -> Path:
    priv, demo = c.portfolio_paths()
    return priv if priv.is_file() else demo


def _public_benchmark_index() -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for row in sim.M8_INSTRUMENTS:
        sym, isin, name, ac, exch, ccy, sec, _ind, reg, *_ = row
        entry = {
            "symbol": sym,
            "isin": isin,
            "name": name,
            "asset_class": ac,
            "exchange": exch,
            "currency": ccy,
            "sector": sec,
            "region": reg,
        }
        idx[sym.upper()] = entry
        idx[name.lower()] = entry
        if isin:
            idx[isin.upper()] = entry
    return idx


def _load_resolver_cache(c: Config) -> dict[str, Any]:
    path = c.state_dir / "portfolio_resolver_cache.json"
    if not path.is_file():
        return {"instruments": {}, "fx": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"instruments": {}, "fx": {}}
    except (OSError, json.JSONDecodeError):
        return {"instruments": {}, "fx": {}}


def _save_resolver_cache(c: Config, cache: dict[str, Any]) -> None:
    c.state_dir.mkdir(parents=True, exist_ok=True)
    path = c.state_dir / "portfolio_resolver_cache.json"
    path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")


def _fetch_ecb_fx_latest() -> dict[str, float]:
    out: dict[str, float] = {"EUR": 1.0}
    try:
        r = httpx.get(ECB_DAILY_URL, timeout=6.0, headers={"User-Agent": "qsp-cli/0.1"})
        if r.status_code != 200:
            return out
        root = ET.fromstring(r.text)
        ns = {"ex": "http://www.ecb.int/vocabulary/2002-08-01/eurofxref"}
        for item in root.findall(".//ex:Cube[@currency]", ns):
            ccy = item.attrib.get("currency", "").upper()
            rate = item.attrib.get("rate")
            if ccy and rate:
                out[ccy] = float(rate)
    except Exception:
        pass
    return out


def _wikidata_isin(query: str) -> str:
    """Keyless Wikidata lookup for ISIN (property P946) when missing locally."""
    try:
        headers = {"User-Agent": "quant-strategy-platform/0.1 (local portfolio resolver)"}
        r = httpx.get(
            WIKIDATA_API_URL,
            params={"action": "wbsearchentities", "search": query, "language": "en", "format": "json", "limit": 3},
            timeout=6.0,
            headers=headers,
        )
        if r.status_code != 200:
            return ""
        hits = (r.json() or {}).get("search") or []
        for h in hits:
            qid = h.get("id")
            if not qid:
                continue
            r2 = httpx.get(
                WIKIDATA_API_URL,
                params={"action": "wbgetentities", "ids": qid, "props": "claims", "format": "json"},
                timeout=6.0,
                headers=headers,
            )
            if r2.status_code != 200:
                continue
            claims = (((r2.json() or {}).get("entities") or {}).get(qid) or {}).get("claims") or {}
            p946 = claims.get("P946") or []
            for stmt in p946:
                val = ((stmt.get("mainsnak") or {}).get("datavalue") or {}).get("value")
                if isinstance(val, str) and len(val) == 12:
                    return val.upper()
    except Exception:
        pass
    return ""


def _yahoo_search(query: str) -> dict[str, Any] | None:
    try:
        r = httpx.get(
            YAHOO_SEARCH_URL,
            params={"q": query, "quotesCount": 3, "newsCount": 0},
            timeout=6.0,
            headers={"User-Agent": "Mozilla/5.0 qsp-cli/0.1"},
        )
        if r.status_code != 200:
            return None
        quotes = (r.json() or {}).get("quotes") or []
        if not quotes:
            return None
        q = quotes[0]
        return {
            "symbol": str(q.get("symbol") or ""),
            "exchange": str(q.get("exchange") or ""),
            "sector": str(q.get("sector") or ""),
            "industry": str(q.get("industry") or ""),
            "quote_type": str(q.get("quoteType") or "").lower(),
        }
    except Exception:
        return None


def resolve_portfolio_doc(
    path: Path,
    c: Config,
    offline: bool = False,
) -> tuple[tomlkit.TOMLDocument, dict[str, Any]]:
    """Resolve missing symbol/ISIN/currency/FX fields locally using `.qsp/` cache + optional host HTTP."""
    doc = tomlkit.parse(path.read_text(encoding="utf-8"))
    pub_idx = _public_benchmark_index()
    cache = _load_resolver_cache(c)
    inst_cache: dict[str, Any] = cache.setdefault("instruments", {})
    fx_cache: dict[str, float] = cache.setdefault("fx", {})
    if not offline:
        live_fx = _fetch_ecb_fx_latest()
        if len(live_fx) > 1:
            fx_cache.update(live_fx)
    fx_map = {"EUR": 1.0, "USD": 1.10, "GBP": 0.85, "CHF": 0.96, "JPY": 162.0, "DKK": 7.46, **fx_cache}

    pinfo = doc.get("portfolio", {})
    stated = (
        float(pinfo["stated_total_eur"])
        if "stated_total_eur" in pinfo and pinfo["stated_total_eur"] is not None
        else None
    )
    positions = doc.get("positions", [])
    resolved_count = 0
    quarantined_zero = 0
    missing_isin = 0
    auth_total = 0.0

    for pos in positions:
        name = str(pos.get("name") or "").strip()
        sym = str(pos.get("symbol") or "").strip()
        isin = str(pos.get("isin") or "").strip()
        status = str(pos.get("status") or "tradable")
        key = (isin or sym or name).lower()

        cached = inst_cache.get(key) or inst_cache.get(name.lower())
        pub = pub_idx.get(sym.upper()) or pub_idx.get(isin.upper()) or pub_idx.get(name.lower())
        hit = cached or pub

        if not hit and not offline and (isin or name):
            q_hit = _yahoo_search(isin or name)
            if q_hit and q_hit.get("symbol"):
                hit = q_hit
                inst_cache[key] = q_hit
        if not isin and not offline and name:
            found_isin = (hit or {}).get("isin") or _wikidata_isin(name)
            if found_isin:
                isin = str(found_isin).upper()
                pos["isin"] = isin
                if isinstance(hit, dict):
                    hit["isin"] = isin
                    inst_cache[key] = hit
                else:
                    inst_cache[key] = {"symbol": sym, "isin": isin}

        if hit:
            if not sym and hit.get("symbol"):
                pos["symbol"] = str(hit["symbol"])
                sym = str(hit["symbol"])
            if not isin and hit.get("isin"):
                pos["isin"] = str(hit["isin"])
                isin = str(hit["isin"])
            if not pos.get("currency") and hit.get("currency"):
                pos["currency"] = str(hit["currency"]).upper()
            if not pos.get("sector") and hit.get("sector"):
                pos["sector"] = str(hit["sector"])
            if not pos.get("region") and hit.get("region"):
                pos["region"] = str(hit["region"])
            resolved_count += 1
        elif sym or isin:
            resolved_count += 1

        if not isin:
            missing_isin += 1

        ccy = str(pos.get("currency") or "EUR").upper()
        if "fx_eur" not in pos and ccy in fx_map:
            pos["fx_eur"] = round(float(fx_map[ccy]), 6)

        val_raw = pos.get("value_eur")
        if val_raw is None:
            if status == "non_tradable":
                pos["value_eur"] = 0.0
                quarantined_zero += 1
                val_eur = 0.0
            else:
                val_eur = 0.0
        else:
            val_eur = float(val_raw)
            if status == "non_tradable" and val_eur == 0.0:
                quarantined_zero += 1
        auth_total += val_eur

    if not offline:
        _save_resolver_cache(c, cache)

    discrepancy = round(auth_total - stated, 2) if stated is not None else None
    summary = {
        "file": path.name,
        "portfolio_id": str(pinfo.get("id") or "unknown"),
        "positions": len(positions),
        "resolved": resolved_count,
        "missing_isin": missing_isin,
        "quarantined_zero": quarantined_zero,
        "authoritative_total_eur": round(auth_total, 2),
        "stated_total_eur": round(stated, 2) if stated is not None else None,
        "discrepancy_eur": discrepancy,
        "fx_eur_count": len(fx_map),
    }
    return doc, summary


@portfolio_app.command("resolve")
def resolve_cmd(
    file: Path | None = typer.Option(None, "--file", help="Path to portfolio TOML (defaults to local user or demo)."),
    write: bool = typer.Option(False, "--write", help="Write resolved fields back to the local TOML file."),
    offline: bool = typer.Option(False, "--offline", help="Use only .qsp/ cache and built-in public catalog."),
) -> None:
    """Resolve ISIN, ticker, currency, and ECB FX locally (writes cache only under .qsp/)."""
    c = _cfg()
    target = file.resolve() if file else _default_portfolio_file(c)
    if not target.is_file():
        console.print(f"[red]✕[/red] portfolio file not found: {target}")
        raise typer.Exit(1)
    doc, summary = resolve_portfolio_doc(target, c, offline=offline)
    if write:
        target.write_text(tomlkit.dumps(doc), encoding="utf-8")
    console.print(
        f"[green]✓[/green] resolved {summary['resolved']}/{summary['positions']} positions "
        f"(file={summary['file']}, quarantined_zero={summary['quarantined_zero']}, "
        f"missing_isin={summary['missing_isin']})"
    )
    console.print(
        f"  authoritative total: [bold]{summary['authoritative_total_eur']:.2f} EUR[/bold]"
        + (
            f" · stated: {summary['stated_total_eur']:.2f} EUR · diff: {summary['discrepancy_eur']:+.2f} EUR"
            if summary["stated_total_eur"] is not None
            else ""
        )
    )
    if summary["discrepancy_eur"] is not None and abs(summary["discrepancy_eur"]) > 0.01:
        console.print(
            f"[yellow]![/yellow] Warning: authoritative sum differs from stated_total_eur by "
            f"{summary['discrepancy_eur']:+.2f} EUR"
        )
    if write:
        console.print(f"  wrote updated local file: {target}")


@portfolio_app.command("import-csv")
def import_csv_cmd(
    csv_file: Path = typer.Argument(..., help="Local broker CSV file (Trade Republic / Scalable / ING)."),
    broker: str = typer.Option("auto", "--broker", help="auto | trade_republic | scalable | ing"),
    out: Path = typer.Option(
        Path("config/portfolios/user_real_portfolio.toml"),
        "--out",
        help="Destination local TOML file (gitignored by default per Privacy Invariant 13).",
    ),
    portfolio_id: str = typer.Option("local_imported", "--portfolio-id", help="Portfolio identifier."),
    resolve: bool = typer.Option(False, "--resolve", help="Run offline resolver after importing."),
) -> None:
    """Offline networkless broker CSV -> TOML importer (Privacy Invariant 13)."""
    from qsp_core.csv_import import import_csv_file

    if not csv_file.is_file():
        console.print(f"[red]✕[/red] CSV file not found: {csv_file}")
        raise typer.Exit(1)
    c = _cfg()
    out_path = out if out.is_absolute() else (c.root / out)
    res = import_csv_file(csv_file, out_path, broker=broker, portfolio_id=portfolio_id)
    console.print(
        f"[green]✓[/green] imported {res['positions']} positions from {res['broker']} CSV "
        f"-> {out_path.name} (warnings={len(res['warnings'])})"
    )
    for w in res["warnings"][:10]:
        console.print(f"[yellow]![/yellow] {w}")
    if resolve:
        doc, rsum = resolve_portfolio_doc(out_path, c, offline=True)
        out_path.write_text(tomlkit.dumps(doc), encoding="utf-8")
        console.print(
            f"[green]✓[/green] offline resolve: {rsum['resolved']}/{rsum['positions']} "
            f"(quarantined_zero={rsum['quarantined_zero']}, missing_isin={rsum['missing_isin']})"
        )
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@portfolio_app.command("import")
def import_cmd(
    file: Path | None = typer.Argument(None, help="Portfolio TOML file (defaults to user_real or demo)."),
) -> None:
    """Import a portfolio TOML bitemporally into the data-hub (admin-only)."""
    c = _cfg()
    target = file.resolve() if file else _default_portfolio_file(c)
    if not target.is_file():
        console.print(f"[red]✕[/red] portfolio file not found: {target}")
        raise typer.Exit(1)
    payload = tomllib.loads(target.read_text(encoding="utf-8"))
    with _api(c) as client:
        r = client.post("/api/data/v1/portfolio/import", json=payload)
        if r.status_code >= 400:
            console.print(f"[red]✕[/red] import failed ({r.status_code}): {r.text}")
            raise typer.Exit(1)
        meta = r.json()
    tag = "[yellow]private · local only[/yellow]" if meta.get("is_private") else "[cyan]demo · synthetic[/cyan]"
    console.print(
        f"[green]✓[/green] imported {meta['portfolio_id']} ({tag}) · {meta['position_count']} positions · "
        f"authoritative total {meta['authoritative_total_eur']:.2f} EUR"
    )
    for w in meta.get("warnings") or []:
        console.print(f"  [yellow]![/yellow] {w}")


@portfolio_app.command("show")
def show_cmd(
    as_of: str = typer.Option("", "--as-of"),
    portfolio_id: str | None = typer.Option(None, "--portfolio-id"),
) -> None:
    """Display breakdown, ETF overlap, and correlation cluster warnings from universe-selector."""
    c = _cfg()
    params = {"as_of": as_of or datetime.now(UTC).isoformat()}
    if portfolio_id:
        params["portfolio_id"] = portfolio_id
    with _api(c) as client:
        r = client.get("/api/modules/universe-selector/v1/analyze", params=params)
        r.raise_for_status()
        data = r.json()
    meta = data.get("meta") or {}
    pid_label = meta.get("portfolio_id", "portfolio")
    tot = meta.get("authoritative_total_eur", 0)
    console.print(f"[bold]{pid_label}[/bold] · {tot:.2f} EUR · {DISCLAIMER}")
    for ov in data.get("etf_overlaps") or []:
        flag = "[yellow]![/yellow]" if ov.get("warning") else "[green]✓[/green]"
        console.print(
            f"  {flag} ETF overlap {ov['etf_a']} ↔ {ov['etf_b']}: "
            f"{ov['weight_overlap']:.1%} ({ov['shared_count']} shared, date {ov.get('date_a')})"
        )
    for cl in data.get("correlation_clusters") or []:
        console.print(
            f"  [yellow]![/yellow] Cluster {', '.join(cl['symbols'])}: "
            f"weight {cl['weight']:.1%}, mean corr {cl['mean_corr']:.2f}"
        )


@portfolio_app.command("propose")
def propose_cmd(
    method: str = typer.Option(
        "all", "--method", help="all | markowitz | min_variance | max_sharpe | erc | black_litterman"
    ),
    cash_inflow: float = typer.Option(0.0, "--cash-inflow"),
    what_if: str = typer.Option("", "--what-if", help="Comma-separated candidate tickers."),
    as_of: str = typer.Option("", "--as-of"),
    portfolio_id: str | None = typer.Option(None, "--portfolio-id"),
) -> None:
    """Request stateless What-If rebalance proposals from portfolio-optimizer."""
    c = _cfg()
    body: dict[str, Any] = {
        "as_of": as_of or datetime.now(UTC).isoformat(),
        "cash_inflow_eur": cash_inflow,
        "what_if_symbols": [s.strip() for s in what_if.split(",") if s.strip()],
    }
    if method != "all":
        body["methods"] = [method]
    if portfolio_id:
        body["portfolio_id"] = portfolio_id
    with _api(c) as client:
        r = client.post("/api/modules/portfolio-optimizer/v1/propose", json=body)
        r.raise_for_status()
        out = r.json()
    tbl = Table(title=f"Portfolio Proposals ({out['as_of'][:10]}) — {DISCLAIMER}")
    for col in ("Method", "Trades", "Suppr.", "Fees €", "Ex-Ante Vol", "DR", "Eff. N", "Overlap"):
        tbl.add_column(col)
    for p in out["proposals"]:
        tbl.add_row(
            p["method"],
            str(p["trade_count"]),
            str(p["trades_suppressed"]),
            f"{p['total_fees_eur']:.2f}",
            f"{p['ex_ante_vol']:.2%}",
            f"{p['diversification_ratio']:.2f}",
            f"{p['effective_n']:.2f}",
            f"{p['etf_overlap_pct']:.1%}",
        )
    console.print(tbl)


@portfolio_app.command("approve")
def approve_cmd(
    method: str = typer.Option("erc", "--method", help="Proposal method to approve as manual checklist."),
    portfolio_id: str | None = typer.Option(None, "--portfolio-id"),
    as_of: str = typer.Option("", "--as-of"),
    cash_inflow: float = typer.Option(0.0, "--cash-inflow"),
) -> None:
    """Confirm a portfolio-optimizer proposal into ``portfolio.approved_orders`` (manual execution only)."""
    c = _cfg()
    eff_as_of = as_of or datetime.now(UTC).isoformat()
    body: dict[str, Any] = {
        "as_of": eff_as_of,
        "cash_inflow_eur": cash_inflow,
        "methods": [method],
    }
    if portfolio_id:
        body["portfolio_id"] = portfolio_id
    with _api(c) as client:
        pr = client.post("/api/modules/portfolio-optimizer/v1/propose", json=body)
        if pr.status_code >= 400:
            console.print(f"[red]✕[/red] proposal failed ({pr.status_code}): {pr.text}")
            raise typer.Exit(1)
        out = pr.json()
        proposals = out.get("proposals") or []
        if not proposals:
            console.print(f"[red]✕[/red] no proposal returned for method {method!r}")
            raise typer.Exit(1)
        chosen = next((p for p in proposals if p.get("method") == method), proposals[0])
        actionable = [p for p in (chosen.get("positions") or []) if abs(float(p.get("delta_eur") or 0.0)) > 0.01]
        if not actionable:
            actionable = chosen.get("positions") or []
        ar = client.post(
            "/api/data/v1/portfolio/orders/approve",
            json={
                "portfolio_id": portfolio_id,
                "method": chosen["method"],
                "as_of": out.get("as_of") or eff_as_of,
                "positions": actionable,
            },
        )
        if ar.status_code >= 400:
            console.print(f"[red]✕[/red] approve failed ({ar.status_code}): {ar.text}")
            raise typer.Exit(1)
        saved = ar.json()
    console.print(
        f"[green]✓[/green] approved {saved['order_count']} manual checklist row(s) "
        f"(id={saved['approval_id']}, method={saved['method']}) → portfolio.approved_orders"
    )
    console.print(f"  [dim]{saved['note']}[/dim]")


@universe_app.command("screen")
def screen_cmd(
    asset_class: str | None = typer.Option(None, "--class", help="equity | etf | crypto"),
    low_corr: str | None = typer.Option(
        None, "--low-corr", help="Portfolio ID to compute low-correlation filter against."
    ),
    max_corr: float = typer.Option(0.45, "--max-corr", help="Maximum correlation when --low-corr is set."),
    max_ter: float | None = typer.Option(None, "--max-ter", help="Maximum ETF TER (decimal, e.g. 0.003)."),
    query: str | None = typer.Option(None, "--query"),
    as_of: str = typer.Option("", "--as-of"),
) -> None:
    """Screen global instruments causally with EUR-normalized liquidity and correlation."""
    c = _cfg()
    params: dict[str, Any] = {"as_of": as_of or datetime.now(UTC).isoformat()}
    if asset_class:
        params["asset_class"] = asset_class
    if query:
        params["query"] = query
    if max_ter is not None:
        params["max_ter"] = max_ter
    if low_corr:
        params["portfolio_id"] = low_corr
        params["max_corr"] = max_corr
    with _api(c) as client:
        r = client.get("/api/modules/universe-selector/v1/screen", params=params)
        r.raise_for_status()
        out = r.json()
    tbl = Table(title=f"Universe Screen ({out['count']} matches, as_of={out['as_of'][:10]})")
    for col in ("Symbol", "Class", "Sector", "CCY", "TER", "Vol", "Corr"):
        tbl.add_column(col)
    for item in out["items"]:
        tbl.add_row(
            item["symbol"],
            item["asset_class"],
            item["sector"],
            item["currency"],
            f"{item['ter']:.2%}" if item["ter"] else "–",
            f"{item['ann_vol']:.1%}" if item["ann_vol"] is not None else "–",
            f"{item['corr_to_portfolio']:.2f}" if item["corr_to_portfolio"] is not None else "–",
        )
    console.print(tbl)


@universe_app.command("add")
def universe_add(symbol: str = typer.Argument(...), note: str = typer.Option("", "--note")) -> None:
    """Add a symbol to the bitemporal active basket (admin-only)."""
    c = _cfg()
    with _api(c) as client:
        r = client.post(
            "/api/modules/universe-selector/v1/basket",
            json={"action": "add", "symbols": [symbol], "note": note},
        )
        r.raise_for_status()
        console.print(f"[green]✓[/green] added {symbol.upper()} to universe.active_basket")


@universe_app.command("remove")
def universe_remove(symbol: str = typer.Argument(...), note: str = typer.Option("", "--note")) -> None:
    """Remove a symbol from the bitemporal active basket (admin-only)."""
    c = _cfg()
    with _api(c) as client:
        r = client.post(
            "/api/modules/universe-selector/v1/basket",
            json={"action": "remove", "symbols": [symbol], "note": note},
        )
        r.raise_for_status()
        console.print(f"[green]✓[/green] removed {symbol.upper()} from universe.active_basket")
