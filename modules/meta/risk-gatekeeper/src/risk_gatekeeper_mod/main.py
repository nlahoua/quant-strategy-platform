"""risk-gatekeeper HTTP service: POST /v1/check and causal GET /v1/vetoes."""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter
from pydantic import BaseModel, Field
from qsp_core import runtime
from qsp_core.contract import PORTFOLIO_APPROVED_ORDERS_SCHEMA
from qsp_core.risk_gate import RiskLimits, evaluate_risk_gate

log = logging.getLogger("qsp.risk-gatekeeper")

CHECKS_TOTAL = Counter(
    "qsp_risk_gatekeeper_checks_total",
    "Total risk gatekeeper evaluations grouped by decision",
    ["decision"],
)


class CheckRequest(BaseModel):
    as_of: str | None = None
    portfolio_id: str | None = None
    orders: list[dict[str, Any]] = Field(default_factory=list)
    portfolio_returns: list[float] | None = None
    adv_eur_map: dict[str, float] | None = None
    sector_weights: dict[str, float] | None = None
    max_etf_overlap: float = 0.0
    cvar_99_cap: float = 0.045
    max_drawdown_cap: float = 0.20
    max_adv_pct: float = 0.05
    max_tail_corr: float = 0.85
    max_sector_weight: float = 0.35
    max_etf_overlap_cap: float = 0.60
    persist: bool = True


def configure_app(app: FastAPI, _rt: runtime.ModuleRuntime) -> None:
    lock = threading.Lock()
    veto_log: list[dict[str, Any]] = []

    @app.post("/v1/check")
    def check_orders(req: CheckRequest) -> dict[str, Any]:
        if not req.as_of:
            raise HTTPException(status_code=400, detail="as_of is mandatory")
        as_of_ts = pd.Timestamp(req.as_of)
        as_of_ts = as_of_ts.tz_localize("UTC") if as_of_ts.tzinfo is None else as_of_ts.tz_convert("UTC")
        limits = RiskLimits(
            cvar_99_cap=req.cvar_99_cap,
            max_drawdown_cap=req.max_drawdown_cap,
            max_adv_pct=req.max_adv_pct,
            max_tail_corr=req.max_tail_corr,
            max_sector_weight=req.max_sector_weight,
            max_etf_overlap=req.max_etf_overlap_cap,
        )
        ret_arr = np.asarray(req.portfolio_returns, dtype=float) if req.portfolio_returns else None
        res = evaluate_risk_gate(
            req.orders,
            portfolio_returns=ret_arr,
            adv_eur_map=req.adv_eur_map,
            sector_weights=req.sector_weights,
            max_etf_overlap=req.max_etf_overlap,
            limits=limits,
            as_of=as_of_ts.isoformat(),
        )
        check_id = f"rg-{uuid.uuid4().hex[:8]}"
        now_ts = pd.Timestamp(datetime.now(UTC))
        kt_ts = max(now_ts, as_of_ts)
        res["check_id"] = check_id
        res["knowledge_time"] = kt_ts.isoformat()
        CHECKS_TOTAL.labels(res["decision"]).inc()
        if req.persist and _rt.lease_token and res["approved_orders"]:
            pid = str(req.portfolio_id or "demo_main")
            rows = [
                {
                    "approval_id": check_id,
                    "portfolio_id": pid,
                    "method": "risk_gatekeeper",
                    "symbol": str(o["symbol"]).upper(),
                    "event_time": as_of_ts,
                    "knowledge_time": kt_ts,
                    "asset_class": str(o.get("asset_class") or "equity"),
                    "action": str(o.get("action") or "hold"),
                    "current_eur": float(o.get("current_eur") or 0.0),
                    "target_eur": float(o.get("target_eur") or 0.0),
                    "delta_eur": float(o.get("delta_eur") or 0.0),
                    "estimated_fee_eur": float(o.get("estimated_fee_eur") or 0.0),
                    "status": str(o.get("status") or "approved_gatekeeper"),
                    "is_private": pid.startswith("user_"),
                }
                for o in res["approved_orders"]
            ]
            try:
                tbl = pa.Table.from_pylist(rows, schema=PORTFOLIO_APPROVED_ORDERS_SCHEMA)
                env = {
                    "module_id": _rt.manifest.module_id,
                    "module_version": _rt.manifest.version,
                    "module_kind": _rt.manifest.kind,
                    "data_mode": "replay",
                    "snapshot_hash": "internal",
                    "rng_seed": None,
                    "as_of": kt_ts.isoformat(),
                    "run_id": check_id,
                    "created_at": kt_ts.isoformat(),
                    "trials": 1,
                    "params": {"decision": res["decision"], "throttle_factor": res["throttle_factor"]},
                }
                _rt.datahub.publish("approved_orders", tbl, env, _rt.lease_token)
                res["persisted"] = True
            except Exception as exc:
                log.warning("failed to persist approved_orders for %s: %s", check_id, exc)
                res["persisted"] = False
        if res["decision"] != "approved" or res["veto_reasons"]:
            with lock:
                veto_log.append(
                    {
                        "check_id": check_id,
                        "as_of": as_of_ts.isoformat(),
                        "knowledge_time": res["knowledge_time"],
                        "decision": res["decision"],
                        "throttle_factor": res["throttle_factor"],
                        "veto_reasons": res["veto_reasons"],
                    }
                )
        return res

    @app.get("/v1/vetoes")
    def list_vetoes(as_of: str | None = None) -> dict[str, Any]:
        if not as_of:
            raise HTTPException(status_code=400, detail="as_of is mandatory")
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        with lock:
            visible = [
                v
                for v in veto_log
                if pd.Timestamp(v["knowledge_time"]) <= cutoff and pd.Timestamp(v["as_of"]) <= cutoff
            ]
        return {"as_of": cutoff.isoformat(), "count": len(visible), "vetoes": visible}


if __name__ == "__main__":
    runtime.serve(configure_app=configure_app)
