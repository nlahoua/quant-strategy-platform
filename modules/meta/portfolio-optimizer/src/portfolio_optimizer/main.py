"""portfolio-optimizer container entrypoint: stateless POST /v1/propose + walk-forward POST /v1/run."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import httpx
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field
from qsp_core import runtime

from . import logic

log = logging.getLogger("qsp.portfolio-optimizer")

# Privacy Invariant 13: aggregate solver timings and counts only — never positions, symbols, or EUR values.
SOLVE_SECONDS = Histogram(
    "qsp_optimizer_solve_seconds",
    "Portfolio optimizer solve latency",
    ["method"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
TRADES_SUPPRESSED = Counter(
    "qsp_optimizer_trades_suppressed_total",
    "Proposed trades suppressed below minimum EUR delta",
    ["method"],
)


class ProposeBody(BaseModel):
    as_of: str | None = None
    portfolio_id: str | None = None
    what_if_symbols: list[str] = Field(default_factory=list)
    methods: list[str] | None = None
    cash_inflow_eur: float = Field(default=0.0, ge=0.0)
    fixed_fee_eur: float = Field(default=1.0, ge=0.0)
    min_rebalance_delta_eur: float = Field(default=50.0, ge=0.0)
    max_weight: float = Field(default=0.35, gt=0.0, le=1.0)
    lookback_days: int = Field(default=252, ge=30, le=1260)
    risk_aversion: float = Field(default=4.0, gt=0.1, le=50.0)
    mean_shrinkage: float = Field(default=0.5, ge=0.0, le=1.0)
    class_caps: dict[str, float] | None = None
    views: list[dict[str, Any]] | None = None
    buy_only: bool = False
    tax_aware: bool = False
    pauschbetrag_remaining_eur: float = Field(default=1000.0, ge=0.0)


def on_run(ctx: runtime.StrategyContext) -> dict:
    tok = ctx._m.require_token()
    dh = ctx._m.datahub
    as_of = ctx.as_of
    eq = dh.dataset("equities.global.ohlcv", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="all")
    fx = dh.dataset("fx.eur.reference", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="all")
    rates = dh.dataset("macro.eu.rates", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="all")
    eh = dh.dataset("etf.holdings", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="latest")
    inst = dh.dataset("instruments.reference", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="latest")
    try:
        crypto = dh.dataset("crypto.spot.ohlcv", as_of, tok, snapshot=ctx.request.snapshot_hash, revisions="all")
    except httpx.HTTPError:
        crypto = pd.DataFrame()
    try:
        holdings = dh.dataset("portfolio.holdings", as_of, tok, revisions="latest")
    except httpx.HTTPError:
        holdings = pd.DataFrame()

    rets_eur_sig = logic.build_eur_returns(eq, crypto, fx, as_of, vintage="first_release")
    rets_eur_pnl = logic.build_eur_returns(eq, crypto, fx, as_of, vintage="latest")
    params = {**logic.DEFAULTS, **ctx.params}
    result = logic.run_walk_forward(
        holdings,
        rets_eur_pnl,
        rates,
        eh,
        inst,
        params,
        cancelled=ctx.cancelled,
        rets_eur_signal=rets_eur_sig,
    )
    raw_book = result["book"]
    if raw_book.empty:
        book = raw_book.drop(columns=["ts"]).set_index(pd.DatetimeIndex([], tz="UTC", name="ts"))
    else:
        book = raw_book.set_index("ts")
    signals = result["signals"]
    if signals.empty:
        signals = pd.DataFrame(
            {
                "ts": pd.Series(dtype="datetime64[us, UTC]"),
                "symbol": pd.Series(dtype="string"),
                "weight": pd.Series(dtype="float64"),
            }
        )
    raw_trials = result["trials"]
    grid = result["diagnostics"].get("grid") or {}
    trials_list = []
    if not raw_trials.empty and grid:
        for cid, grp in raw_trials.groupby("config_id", sort=False):
            if cid in grid:
                trials_list.append(
                    {
                        "params": grid[cid],
                        "book": grp.set_index("ts")[["gross_return", "turnover"]],
                    }
                )
    return ctx.publish(book, signals, params, result["diagnostics"], trials=trials_list or None)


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


_PROPOSE_CACHE_LOCK = threading.Lock()
_PROPOSE_CACHE: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
_PROPOSE_CACHE_TTL_S = 120.0


def _load_propose_market_inputs(
    rt: runtime.ModuleRuntime,
    as_of: pd.Timestamp,
    tok: str,
    lookback_days: int,
) -> dict[str, Any]:
    dh = rt.datahub
    eff_lookback = max(int(lookback_days) * 2, 550)
    start_iso = (as_of - pd.Timedelta(days=eff_lookback)).isoformat()
    snap_key = ""
    try:
        st_resp = dh._http.get("/v1/state", headers={"Authorization": f"Bearer {tok}"})
        if st_resp.status_code == 200:
            st_j = st_resp.json()
            snap_key = f"{st_j.get('mode')}:{st_j.get('active_snapshot')}"
    except httpx.HTTPError:
        pass
    as_of_bucket = as_of.strftime("%Y-%m-%dT%H")
    ckey = (snap_key, as_of_bucket, eff_lookback)
    now_m = time.monotonic()
    with _PROPOSE_CACHE_LOCK:
        hit = _PROPOSE_CACHE.get(ckey)
        if hit is not None and hit[0] > now_m:
            return hit[1]
        eq = dh.dataset("equities.global.ohlcv", as_of, tok, revisions="latest", extra_params={"start": start_iso})
        fx = dh.dataset("fx.eur.reference", as_of, tok, revisions="latest")
        rates = dh.dataset("macro.eu.rates", as_of, tok, revisions="latest")
        eh = dh.dataset("etf.holdings", as_of, tok, revisions="latest")
        inst = dh.dataset("instruments.reference", as_of, tok, revisions="latest")
        try:
            crypto = dh.dataset("crypto.spot.ohlcv", as_of, tok, revisions="latest", extra_params={"start": start_iso})
        except httpx.HTTPError:
            crypto = pd.DataFrame()
        rets_eur = logic.build_eur_returns(eq, crypto, fx, as_of)
        last_px = logic.build_eur_last_prices(eq, crypto, fx, as_of)
        del eq, crypto, fx
        runtime.trim_process_memory()
        payload = {"rates": rates, "eh": eh, "inst": inst, "rets_eur": rets_eur, "last_px": last_px}
        while len(_PROPOSE_CACHE) >= 4:
            _PROPOSE_CACHE.pop(next(iter(_PROPOSE_CACHE)))
        _PROPOSE_CACHE[ckey] = (time.monotonic() + _PROPOSE_CACHE_TTL_S, payload)
        return payload


def configure_app(app: FastAPI, rt: runtime.ModuleRuntime) -> None:
    @app.post("/v1/propose")
    def propose_endpoint(body: ProposeBody, authorization: str | None = Header(None)) -> dict[str, Any]:
        if not body.as_of:
            raise HTTPException(status_code=400, detail="as_of is mandatory")
        as_of = pd.Timestamp(body.as_of)
        as_of = as_of.tz_localize("UTC") if as_of.tzinfo is None else as_of.tz_convert("UTC")
        tok = rt.require_token()
        ptok = _portfolio_token(rt, authorization)
        dh = rt.datahub

        mkt = _load_propose_market_inputs(rt, as_of, tok, body.lookback_days)
        rates = mkt["rates"]
        eh = mkt["eh"]
        inst = mkt["inst"]
        rets_eur = mkt["rets_eur"]
        last_px = mkt["last_px"]
        try:
            holdings = dh.dataset(
                "portfolio.holdings",
                as_of,
                ptok,
                revisions="latest",
                extra_params={"portfolio_id": body.portfolio_id} if body.portfolio_id else None,
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 403:
                raise HTTPException(status_code=403, detail="admin token required for private portfolio") from exc
            holdings = pd.DataFrame()
        except httpx.HTTPError:
            holdings = pd.DataFrame()
        try:
            basket = dh.dataset("universe.active_basket", as_of, tok, revisions="latest")
            basket_syms = (
                basket.loc[basket["active"].astype(bool), "symbol"].astype(str).tolist() if not basket.empty else []
            )
        except httpx.HTTPError:
            basket_syms = []

        extra = sorted({*basket_syms, *(s.strip().upper() for s in body.what_if_symbols if s.strip())})

        t0 = time.perf_counter()
        out = logic.propose(
            holdings,
            rets_eur,
            rates,
            eh,
            inst,
            as_of,
            extra_symbols=extra,
            methods=body.methods,
            cash_inflow_eur=body.cash_inflow_eur,
            fixed_fee_eur=body.fixed_fee_eur,
            min_rebalance_delta_eur=body.min_rebalance_delta_eur,
            max_weight=body.max_weight,
            lookback_days=body.lookback_days,
            risk_aversion=body.risk_aversion,
            mean_shrinkage=body.mean_shrinkage,
            class_caps=body.class_caps,
            views=body.views,
            buy_only=body.buy_only,
            tax_aware=body.tax_aware,
            pauschbetrag_remaining_eur=body.pauschbetrag_remaining_eur,
            last_prices_eur=last_px,
        )
        elapsed = time.perf_counter() - t0
        n_m = max(len(out["proposals"]), 1)
        for prop in out["proposals"]:
            SOLVE_SECONDS.labels(prop["method"]).observe(elapsed / n_m)
            TRADES_SUPPRESSED.labels(prop["method"]).inc(int(prop["trades_suppressed"]))
        return out


if __name__ == "__main__":
    runtime.serve(on_run=on_run, configure_app=configure_app)
