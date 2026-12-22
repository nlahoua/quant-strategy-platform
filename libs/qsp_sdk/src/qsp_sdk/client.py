"""Gateway-only, read-only causal client for QSP datasets, compare engine, and Market Intelligence.

Every time-indexed read strictly requires ``as_of`` (enforced client-side and server-side).
"""

from __future__ import annotations

import io
from typing import Any

import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc


class QspSdkError(RuntimeError):
    """Raised when a gateway query fails or returns an error status."""


def _require_as_of(as_of: str | None) -> str:
    if not as_of or not str(as_of).strip():
        raise ValueError("as_of is mandatory on every causal QSP SDK read")
    return str(as_of).strip()


class QspClient:
    """Read-only HTTP client talking exclusively to the QSP gateway (default ``http://127.0.0.1:8088``)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8088",
        *,
        token: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, headers=headers)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> QspClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._client.get(path, params=params)
        if resp.status_code >= 400:
            raise QspSdkError(f"GET {path} failed ({resp.status_code}): {resp.text[:300]}")
        return resp.json()

    def _get_arrow(self, path: str, params: dict[str, Any]) -> pa.Table:
        resp = self._client.get(path, params=params)
        if resp.status_code >= 400:
            raise QspSdkError(f"GET {path} failed ({resp.status_code}): {resp.text[:300]}")
        with ipc.open_stream(io.BytesIO(resp.content)) as reader:
            return reader.read_all()

    def context(self) -> dict[str, Any]:
        """Authoritative active mode, snapshot hash, routing, sources, and flow methods."""
        return self._get_json("/api/control/v1/context")

    def dataset(
        self,
        capability: str,
        *,
        as_of: str,
        symbols: list[str] | None = None,
        start: str | None = None,
        end: str | None = None,
        revisions: str = "latest",
        as_dataframe: bool = True,
    ) -> pd.DataFrame | pa.Table:
        """Read a bitemporal dataset strictly bounded by ``as_of``."""
        params: dict[str, Any] = {
            "as_of": _require_as_of(as_of),
            "revisions": revisions,
            "format": "arrow",
        }
        if symbols:
            params["symbols"] = ",".join(symbols)
        if start:
            params["start"] = start
        if end:
            params["end"] = end
        tbl = self._get_arrow(f"/api/data/v1/datasets/{capability}", params=params)
        return tbl.to_pandas() if as_dataframe else tbl

    def market_flow(
        self,
        *,
        as_of: str,
        window: str = "1d",
        sort: str = "flow_notional",
        portfolio_only: bool = False,
        portfolio_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "as_of": _require_as_of(as_of),
            "window": window,
            "sort": sort,
            "portfolio_only": str(portfolio_only).lower(),
            "format": "json",
        }
        if portfolio_id:
            params["portfolio_id"] = portfolio_id
        return self._get_json("/api/data/v1/market/flow", params=params)

    def market_candles(
        self,
        symbol: str,
        *,
        as_of: str,
        interval: str = "5m",
        limit: int = 500,
        include_markers: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "symbol": symbol,
            "as_of": _require_as_of(as_of),
            "interval": interval,
            "limit": limit,
            "include_markers": str(include_markers).lower(),
            "format": "json",
        }
        return self._get_json("/api/data/v1/market/candles", params=params)

    def market_news(
        self,
        *,
        as_of: str,
        symbol: str | None = None,
        topics: list[str] | None = None,
        query: str | None = None,
        portfolio_only: bool = False,
        slight_threshold: float = 0.2,
        strong_threshold: float = 0.6,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "as_of": _require_as_of(as_of),
            "portfolio_only": str(portfolio_only).lower(),
            "slight_threshold": slight_threshold,
            "strong_threshold": strong_threshold,
            "limit": limit,
            "format": "json",
        }
        if symbol:
            params["symbol"] = symbol
        if topics:
            params["topics"] = ",".join(topics)
        if query:
            params["q"] = query
        return self._get_json("/api/data/v1/market/news", params=params)

    def market_treemap(
        self,
        *,
        as_of: str,
        intraday_ts: str | None = None,
        size_mode: str = "market_cap",
        portfolio_id: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "as_of": _require_as_of(as_of),
            "size_mode": size_mode,
            "format": "json",
        }
        if intraday_ts:
            params["intraday_ts"] = intraday_ts
        if portfolio_id:
            params["portfolio_id"] = portfolio_id
        return self._get_json("/api/data/v1/market/treemap", params=params)

    def compare_summary(
        self,
        *,
        as_of: str | None = None,
        cost_bps: float = 10.0,
        aum: float = 0.0,
        data_mode: str = "current",
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"cost_bps": cost_bps, "aum": aum, "data_mode": data_mode}
        if as_of:
            params["as_of"] = as_of
        return self._get_json("/api/data/v1/compare/summary", params=params)

    def evaluation(self, module_id: str, *, as_of: str | None = None, cost_bps: float = 10.0) -> dict[str, Any]:
        params: dict[str, Any] = {"cost_bps": cost_bps}
        if as_of:
            params["as_of"] = as_of
        return self._get_json(f"/api/data/v1/evaluation/{module_id}", params=params)
