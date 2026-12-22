"""universe-selector container entrypoint: /v1/screen, /v1/analyze, /v1/basket."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
import pyarrow as pa
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from qsp_core import runtime
from qsp_core.contract import ACTIVE_BASKET_DATASET_SCHEMA

from . import logic

log = logging.getLogger("qsp.universe-selector")


class BasketUpdateBody(BaseModel):
    action: str = Field(pattern="^(add|remove|set)$")
    symbols: list[str] = Field(min_length=1)
    note: str = ""
    as_of: str | None = None


def _parse_as_of(raw: str | None) -> pd.Timestamp:
    if not raw:
        raise HTTPException(status_code=400, detail="as_of is mandatory")
    ts = pd.Timestamp(raw)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _portfolio_token(rt: runtime.ModuleRuntime, authorization: str | None) -> str:
    """Use verified caller admin token for private portfolio reads; otherwise stay on the module lease token."""
    if authorization and authorization.startswith("Bearer "):
        try:
            resp = httpx.get(
                f"{rt.datahub.base_url}/v1/auth/whoami",
                headers={"Authorization": authorization},
                timeout=3.0,
            )
            if resp.status_code == 200 and resp.json().get("kind") == "admin":
                return authorization[7:]
        except httpx.HTTPError:
            pass
    return rt.require_token()


_MARKET_CACHE_LOCK = threading.Lock()
_MARKET_CACHE: dict[str, Any] = {"key": None, "expires": 0.0, "data": None}
_MARKET_CACHE_TTL_S = 120.0


def _preaggregate_crypto_daily(crypto: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Collapse intraday 5m crypto bars to causal UTC-daily bars matching logic.build_eur_prices."""
    if crypto.empty:
        return crypto
    cutoff = pd.Timestamp(as_of)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    df = crypto.copy()
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    df["knowledge_time"] = pd.to_datetime(df["knowledge_time"], utc=True)
    df = df[(df["event_time"] <= cutoff) & (df["knowledge_time"] <= cutoff)]
    if df.empty:
        return df.iloc[0:0].copy()
    df = df.sort_values(["symbol", "event_time", "knowledge_time"]).drop_duplicates(
        ["symbol", "event_time"], keep="last"
    )
    df["day"] = df["event_time"].dt.normalize()
    daily = (
        df.sort_values(["symbol", "event_time"])
        .groupby(["symbol", "day"], as_index=False)
        .agg(
            close=("close", "last"),
            volume=("volume", "sum"),
            event_time=("event_time", "last"),
            knowledge_time=("knowledge_time", "max"),
        )
    )
    return daily.drop(columns=["day"])


def _load_inputs(
    rt: runtime.ModuleRuntime,
    as_of: pd.Timestamp,
    portfolio_id: str | None = None,
    portfolio_tok: str | None = None,
    *,
    need_prices: bool = True,
    window_days: int = 252,
) -> dict[str, Any]:
    tok = rt.require_token()
    ptok = portfolio_tok or tok
    dh = rt.datahub

    # Always fetch holdings outside the public market cache to preserve viewer/admin isolation.
    try:
        holdings = dh.dataset(
            "portfolio.holdings",
            as_of,
            ptok,
            revisions="latest",
            extra_params={"portfolio_id": portfolio_id} if portfolio_id else None,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 403:
            raise HTTPException(status_code=403, detail="admin token required for private portfolio") from exc
        holdings = pd.DataFrame()
    except httpx.HTTPError:
        holdings = pd.DataFrame()

    if not need_prices:
        fx = dh.dataset("fx.eur.reference", as_of, tok, revisions="latest")
        eh = dh.dataset("etf.holdings", as_of, tok, revisions="latest")
        return {
            "eq": pd.DataFrame(),
            "crypto": pd.DataFrame(),
            "fx": fx,
            "inst": pd.DataFrame(),
            "eh": eh,
            "holdings": holdings,
        }

    lookback_days = max(int(window_days) * 2, 550)
    start_iso = (as_of - pd.Timedelta(days=lookback_days)).isoformat()
    snap_key = ""
    try:
        st_resp = dh._http.get("/v1/state", headers={"Authorization": f"Bearer {tok}"})
        if st_resp.status_code == 200:
            st_j = st_resp.json()
            snap_key = f"{st_j.get('mode')}:{st_j.get('active_snapshot')}"
    except httpx.HTTPError:
        pass

    cache_key = (snap_key, as_of.strftime("%Y-%m-%dT%H"), lookback_days)
    now_m = time.monotonic()
    with _MARKET_CACHE_LOCK:
        cached = _MARKET_CACHE.get("data")
        if _MARKET_CACHE.get("key") == cache_key and float(_MARKET_CACHE.get("expires") or 0.0) > now_m and cached:
            return {**cached, "holdings": holdings}

    with _MARKET_CACHE_LOCK:
        now_m = time.monotonic()
        cached = _MARKET_CACHE.get("data")
        if _MARKET_CACHE.get("key") == cache_key and float(_MARKET_CACHE.get("expires") or 0.0) > now_m and cached:
            return {**cached, "holdings": holdings}

        eq = dh.dataset("equities.global.ohlcv", as_of, tok, revisions="latest", extra_params={"start": start_iso})
        fx = dh.dataset("fx.eur.reference", as_of, tok, revisions="latest")
        inst = dh.dataset("instruments.reference", as_of, tok, revisions="latest")
        eh = dh.dataset("etf.holdings", as_of, tok, revisions="latest")
        try:
            raw_crypto = dh.dataset(
                "crypto.spot.ohlcv", as_of, tok, revisions="latest", extra_params={"start": start_iso}
            )
            crypto = _preaggregate_crypto_daily(raw_crypto, as_of)
            del raw_crypto
        except httpx.HTTPError:
            crypto = pd.DataFrame()
        runtime.trim_process_memory()
        market_data = {"eq": eq, "crypto": crypto, "fx": fx, "inst": inst, "eh": eh}
        _MARKET_CACHE["key"] = cache_key
        _MARKET_CACHE["expires"] = time.monotonic() + _MARKET_CACHE_TTL_S
        _MARKET_CACHE["data"] = market_data
        return {**market_data, "holdings": holdings}


def _require_admin_via_hub(rt: runtime.ModuleRuntime, authorization: str | None) -> None:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="admin token required")
    try:
        resp = httpx.get(
            f"{rt.datahub.base_url}/v1/auth/whoami",
            headers={"Authorization": authorization},
            timeout=3.0,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=503, detail="data-hub unreachable for auth check") from exc
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail="invalid token")
    if resp.json().get("kind") != "admin":
        raise HTTPException(status_code=403, detail="admin token required to modify active basket")


def configure_app(app: FastAPI, rt: runtime.ModuleRuntime) -> None:
    @app.get("/v1/screen")
    def screen(
        as_of: str | None = None,
        query: str | None = None,
        asset_class: str | None = None,
        sector: str | None = None,
        region: str | None = None,
        currency: str | None = None,
        max_ter: float | None = None,
        min_adv_eur: float | None = None,
        max_vol: float | None = None,
        min_momentum: float | None = None,
        max_corr: float | None = None,
        portfolio_id: str | None = None,
        window_days: int = Query(252, ge=20, le=1260),
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        ts = _parse_as_of(as_of)
        ptok = _portfolio_token(rt, authorization)
        data = _load_inputs(rt, ts, portfolio_id=portfolio_id, portfolio_tok=ptok, window_days=window_days)
        return logic.screen_universe(
            data["eq"],
            data["crypto"],
            data["fx"],
            data["inst"],
            data["holdings"],
            ts,
            query=query,
            asset_class=asset_class,
            sector=sector,
            region=region,
            currency=currency,
            max_ter=max_ter,
            min_adv_eur=min_adv_eur,
            max_vol=max_vol,
            min_momentum=min_momentum,
            max_corr=max_corr,
            window_days=window_days,
        )

    @app.get("/v1/analyze")
    def analyze(
        as_of: str | None = None,
        portfolio_id: str | None = None,
        corr_threshold: float = Query(0.70, ge=0.2, le=0.99),
        sector_warn_threshold: float = Query(0.25, ge=0.05, le=1.0),
        overlap_warn_threshold: float = Query(0.50, ge=0.05, le=1.0),
        window_days: int = Query(252, ge=20, le=1260),
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        ts = _parse_as_of(as_of)
        ptok = _portfolio_token(rt, authorization)
        data = _load_inputs(rt, ts, portfolio_id=portfolio_id, portfolio_tok=ptok, window_days=window_days)
        try:
            meta = rt.datahub.portfolio_meta(ts, ptok, portfolio_id=portfolio_id)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 403:
                raise HTTPException(status_code=403, detail="admin token required for private portfolio") from exc
            meta = None
        except httpx.HTTPError:
            meta = None
        out = logic.analyze_portfolio(
            data["holdings"],
            data["eq"],
            data["crypto"],
            data["fx"],
            data["eh"],
            data["inst"],
            ts,
            corr_threshold=corr_threshold,
            sector_warn_threshold=sector_warn_threshold,
            overlap_warn_threshold=overlap_warn_threshold,
            window_days=window_days,
        )
        out["meta"] = meta
        return out

    @app.get("/v1/stress")
    def stress(
        as_of: str | None = None,
        portfolio_id: str | None = None,
        authorization: str | None = Header(None),
    ) -> dict[str, Any]:
        """Causal look-through macro & FX stress test (M11.7, Gate G17, E34)."""
        from qsp_core.portfolio import lookthrough_stress_test

        ts = _parse_as_of(as_of)
        ptok = _portfolio_token(rt, authorization)
        data = _load_inputs(rt, ts, portfolio_id=portfolio_id, portfolio_tok=ptok, need_prices=False)
        return lookthrough_stress_test(data["holdings"], data["eh"], data["fx"], as_of=ts)

    @app.get("/v1/basket")
    def get_basket(as_of: str | None = None) -> dict[str, Any]:
        ts = _parse_as_of(as_of)
        tok = rt.require_token()
        df = rt.datahub.dataset("universe.active_basket", ts, tok, revisions="latest")
        if df.empty:
            return {"as_of": ts.isoformat(), "symbols": [], "entries": []}
        active = df[df["active"].astype(bool)].sort_values("symbol")
        entries = []
        for row in active.to_dict(orient="records"):
            entries.append(
                {
                    "symbol": str(row["symbol"]),
                    "active": bool(row["active"]),
                    "added_by": str(row.get("added_by") or "admin"),
                    "note": str(row.get("note") or ""),
                    "event_time": pd.Timestamp(row["event_time"]).isoformat(),
                    "knowledge_time": pd.Timestamp(row["knowledge_time"]).isoformat(),
                }
            )
        return {"as_of": ts.isoformat(), "symbols": [e["symbol"] for e in entries], "entries": entries}

    @app.post("/v1/basket")
    def update_basket(body: BasketUpdateBody, authorization: str | None = Header(None)) -> dict[str, Any]:
        _require_admin_via_hub(rt, authorization)
        now = datetime.now(UTC)
        ev_ts = _parse_as_of(body.as_of) if body.as_of else pd.Timestamp(now)
        kt_ts = max(pd.Timestamp(now), ev_ts)
        syms = sorted({s.strip().upper() for s in body.symbols if s.strip()})
        if not syms:
            raise HTTPException(status_code=422, detail="no valid symbols supplied")
        tok = rt.require_token()
        rows: list[dict[str, Any]] = []
        if body.action == "set":
            cur = rt.datahub.dataset("universe.active_basket", kt_ts, tok, revisions="latest")
            if not cur.empty:
                for s in cur.loc[cur["active"].astype(bool), "symbol"].astype(str):
                    if s not in syms:
                        rows.append(
                            {
                                "symbol": s,
                                "event_time": ev_ts,
                                "knowledge_time": kt_ts,
                                "active": False,
                                "added_by": "admin",
                                "note": body.note or "removed via set",
                            }
                        )
        flag = body.action in ("add", "set")
        for s in syms:
            rows.append(
                {
                    "symbol": s,
                    "event_time": ev_ts,
                    "knowledge_time": kt_ts,
                    "active": flag,
                    "added_by": "admin",
                    "note": body.note,
                }
            )
        table = pa.Table.from_pandas(pd.DataFrame(rows), schema=ACTIVE_BASKET_DATASET_SCHEMA, preserve_index=False)
        env = {
            "module_id": rt.manifest.module_id,
            "module_version": rt.manifest.version,
            "module_kind": rt.manifest.kind,
            "data_mode": "replay",
            "snapshot_hash": "internal",
            "rng_seed": None,
            "as_of": kt_ts.isoformat(),
            "run_id": f"basket-{uuid.uuid4().hex[:8]}",
            "created_at": now.isoformat(),
            "trials": 1,
            "params": {"action": body.action, "count": len(rows)},
        }
        res = rt.datahub.publish_basket(table, env, tok)
        return {"status": "updated", "action": body.action, "symbols": syms, "hub": res}


if __name__ == "__main__":
    runtime.serve(configure_app=configure_app)
