"""__LABEL__ HTTP entrypoint."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from qsp_core import runtime
from qsp_core.risk_gate import evaluate_risk_gate


class CheckRequest(BaseModel):
    as_of: str | None = None
    orders: list[dict] = Field(default_factory=list)


def configure_app(app: FastAPI, _rt: runtime.ModuleRuntime) -> None:
    @app.post("/v1/check")
    def check_orders(req: CheckRequest) -> dict:
        if not req.as_of:
            raise HTTPException(status_code=400, detail="as_of is mandatory")
        return evaluate_risk_gate(req.orders, as_of=req.as_of)


if __name__ == "__main__":
    runtime.serve(configure_app=configure_app)
