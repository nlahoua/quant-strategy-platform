"""fred – online source: the US risk-free rate (``macro.us.rates``).

With a FRED API key (Docker secret ``fred_api_key``, filled from ``FRED_API_KEY`` in the git-ignored ``.env``) it
loads series DTB3; without one it loads the US Treasury's daily 13-week bill rate. The key is read from the
secret file, never from the image, the manifest or a log line.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from qsp_core import runtime
from qsp_core.ingest import HttpFetcher, env_time, since, utc_now
from qsp_core.settings_spec import mask_secret_fingerprint

from . import provider

log = logging.getLogger("qsp.fred")
SECRET = Path("/run/secrets/fred_api_key")
_VOLATILE_FRED_KEY: str | None = None


class _FredKeyPayload(BaseModel):
    fred_api_key: str | None = None
    wipe: bool = False


def api_key() -> str | None:
    if _VOLATILE_FRED_KEY:
        return _VOLATILE_FRED_KEY
    if SECRET.is_file():
        key = SECRET.read_text(encoding="utf-8").strip()
        if key:
            return key
    return os.environ.get("FRED_API_KEY") or None


def refresh(ctx: runtime.SourceContext) -> dict:
    start = env_time("QSP_RATES_START", "2015-01-01")
    now = utc_now()
    key = api_key()
    cov = ctx.coverage("macro.us.rates")
    fetcher = HttpFetcher.from_env(min_interval=0.5)
    ctx.open(write="append")
    try:
        if key:
            df = provider.fred_series(fetcher, key, "DTB3", since(cov, "DTB3", start, pd.Timedelta(days=10)), now)
            used = "FRED DTB3"
        else:
            begin = since(cov, "TBILL13W", start, pd.Timedelta(days=10))
            df = provider.treasury_bills(fetcher, begin, now)
            used = "US Treasury TBILL13W (no FRED_API_KEY)"
    finally:
        fetcher.close()
    log.info("%s: %d observations", used, len(df))
    ctx.push_frame("macro.us.rates", df)
    session = ctx.close()
    return {"session_id": session["session_id"], "series": used, "requests": fetcher.requests, "pushed": ctx.stats}


def _health_extra() -> dict:
    if _VOLATILE_FRED_KEY:
        raw, src = _VOLATILE_FRED_KEY, "volatile_ram"
    elif SECRET.is_file() and SECRET.read_text(encoding="utf-8").strip():
        raw = SECRET.read_text(encoding="utf-8").strip()
        src = "docker_secret"
    elif os.environ.get("FRED_API_KEY", "").strip():
        raw = os.environ["FRED_API_KEY"].strip()
        src = "env"
    else:
        raw, src = None, "fallback"
    return {
        "key_status": {
            "FRED_API_KEY": mask_secret_fingerprint(
                raw, name="FRED_API_KEY", source=src, fallback="US Treasury TBILL13W"
            )
        }
    }


def configure_app(app: FastAPI, _rt: runtime.ModuleRuntime) -> None:
    @app.post("/v1/settings")
    def update_settings(body: _FredKeyPayload) -> dict:
        """Write-only volatile RAM override for FRED_API_KEY (never logged or persisted to disk)."""
        global _VOLATILE_FRED_KEY
        if body.wipe:
            _VOLATILE_FRED_KEY = None
        else:
            cleaned = (body.fred_api_key or "").strip()
            _VOLATILE_FRED_KEY = cleaned or None
        return _health_extra()


if __name__ == "__main__":
    runtime.serve(on_refresh=refresh, configure_app=configure_app, health_extra=_health_extra)
