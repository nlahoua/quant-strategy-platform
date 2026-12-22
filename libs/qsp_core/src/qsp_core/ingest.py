"""Online-ingest toolkit for source modules: polite HTTP, offline fixtures, bitemporal stamping.

* ``HttpFetcher`` – one client per refresh: a minimum interval per host (rate limit), retries with exponential
  backoff and jitter on transport errors, 429 and 5xx, and ``Retry-After`` honoured. A generic User-Agent
  identifies the software, never the person running it; ``QSP_HTTP_CONTACT`` (set by the operator, e.g. a
  project URL) is appended where a provider's policy asks for contact information.
* Egress allowlist (contract 1.2, E19 stage 1) – the runtime installs the manifest's ``egress.allow`` at start;
  every request and every redirect hop to another host is refused before it leaves the process. An SDK control,
  not a network control: it stops honest mistakes and supply-chain drift in our own code paths, not a module
  that bypasses the SDK.
* ``FixtureTransport`` – serves recorded-format responses from a directory (``index.json`` + files) instead of
  the network. Source tests run against it offline; a container started with ``QSP_SOURCE_FIXTURES`` does too.
  Fixtures in this repository are synthetic values in the provider's format, never third-party raw data.
* ``stamp_knowledge`` – the backfill rule of Data Contract v1: a historical value is known
  ``min(event_time + publication lag, fetch time)``, never before its event. Values that change later are
  re-stamped by the data-hub with the time it first saw them (revisions are rows, never overwrites).
"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import httpx
import pandas as pd
from prometheus_client import Counter

from . import __version__
from .contract import egress_allows

log = logging.getLogger("qsp.ingest")

HTTP_REQUESTS = Counter("qsp_source_http_requests_total", "Outbound requests of a source module", ["host", "status"])
RETRYABLE = {429, 500, 502, 503, 504}


def user_agent() -> str:
    contact = os.environ.get("QSP_HTTP_CONTACT", "").strip()
    who = f"+{contact}; " if contact else ""
    return f"quant-strategy-platform/{__version__} ({who}research software; httpx/{httpx.__version__})"


class FetchError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class EgressDenied(FetchError):
    """A request to a host outside the module's ``egress.allow`` (never retried)."""


_EGRESS_ALLOW: tuple[str, ...] | None = None


def set_egress_allowlist(allow: list[str] | tuple[str, ...] | None) -> None:
    """Process-wide default for new ``HttpFetcher`` instances (the runtime calls this from the manifest)."""
    global _EGRESS_ALLOW
    _EGRESS_ALLOW = tuple(allow) if allow is not None else None


def egress_allowlist() -> tuple[str, ...] | None:
    return _EGRESS_ALLOW


class HttpFetcher:
    """Rate-limited, retrying GET client. Not shared between threads of different refreshes."""

    def __init__(
        self,
        min_interval: float = 0.2,
        per_host: dict[str, float] | None = None,
        retries: int = 5,
        backoff: float = 1.0,
        max_retry_after: float = 120.0,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        headers: dict[str, str] | None = None,
        egress_allow: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.egress_allow = tuple(egress_allow) if egress_allow is not None else _EGRESS_ALLOW
        self.min_interval = min_interval
        self.per_host = per_host or {}
        self.retries = retries
        self.backoff = backoff
        self.max_retry_after = max_retry_after
        self._sleep = sleep
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self.requests = 0
        self.http = httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
            headers={"User-Agent": user_agent(), "Accept-Encoding": "gzip", **(headers or {})},
            event_hooks={"request": [self._check_egress]},  # runs for every redirect hop as well
        )

    def _check_egress(self, request: httpx.Request) -> None:
        if self.egress_allow is None:
            return
        host = request.url.host
        if not egress_allows(self.egress_allow, host):
            HTTP_REQUESTS.labels(host, "egress_denied").inc()
            log.error("egress denied: %s is not in egress.allow %s", host, list(self.egress_allow))
            raise EgressDenied(f"{host}: not in egress.allow (contract 1.2)")

    @classmethod
    def from_env(cls, **kw: Any) -> HttpFetcher:
        """Fixture mode when ``QSP_SOURCE_FIXTURES`` points to a fixture directory (offline runs, demos, CI)."""
        fixtures = os.environ.get("QSP_SOURCE_FIXTURES")
        if fixtures:
            log.warning("fixture mode: serving responses from %s, no network access", fixtures)
            kw.setdefault("transport", FixtureTransport(Path(fixtures)))
            kw.setdefault("sleep", lambda _s: None)
        return cls(**kw)

    def _throttle(self, host: str) -> None:
        interval = self.per_host.get(host, self.min_interval)
        with self._lock:
            wait = self._last.get(host, 0.0) + interval - time.monotonic()
            if wait > 0:
                self._sleep(wait)
            self._last[host] = time.monotonic()

    def get(
        self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None
    ) -> httpx.Response:
        host = urlsplit(url).hostname or "?"
        attempt = 0
        while True:
            self._throttle(host)
            with self._lock:
                self.requests += 1
            try:
                resp = self.http.get(url, params=params, headers=headers)
            except httpx.TransportError as exc:
                HTTP_REQUESTS.labels(host, "transport_error").inc()
                if attempt >= self.retries:
                    raise FetchError(f"{host}: {exc.__class__.__name__} after {attempt + 1} attempts") from exc
                self._sleep(self._delay(attempt, None))
                attempt += 1
                continue
            HTTP_REQUESTS.labels(host, str(resp.status_code)).inc()
            if resp.status_code < 400:
                return resp
            if resp.status_code not in RETRYABLE or attempt >= self.retries:
                raise FetchError(f"{host}{urlsplit(url).path}: HTTP {resp.status_code}", resp.status_code)
            delay = self._delay(attempt, resp.headers.get("Retry-After"))
            log.warning("%s answered %s – retry %d in %.1fs", host, resp.status_code, attempt + 1, delay)
            self._sleep(delay)
            attempt += 1

    def _delay(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.max_retry_after) + random.uniform(0, 0.5)
            except ValueError:
                pass
        return min(self.backoff * 2**attempt, 60.0) * (0.5 + random.random())

    def json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        return self.get(url, params).json()

    def text(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> str:
        return self.get(url, params, headers=headers).text

    def close(self) -> None:
        self.http.close()


class FixtureTransport(httpx.MockTransport):
    """Answers requests from ``<dir>/index.json``: a list of routes

    ``{"host": "...", "path": "...", "params": {...subset...}, "file": "...", "status": 200, "headers": {...}}``.

    The first route whose host and path match and whose params are a subset of the request's params wins.
    Unmatched requests get a 404 that names the request, so a missing fixture is obvious in a test failure.
    """

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.routes: list[dict[str, Any]] = json.loads((self.directory / "index.json").read_text(encoding="utf-8"))
        self.seen: list[str] = []
        super().__init__(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        url = request.url
        params = dict(parse_qsl(url.query.decode()))
        self.seen.append(str(url))
        for r in self.routes:
            if r["host"] != url.host or r["path"] != url.path:
                continue
            if any(str(params.get(k)) != str(v) for k, v in (r.get("params") or {}).items()):
                continue
            body = (self.directory / r["file"]).read_bytes() if r.get("file") else b""
            return httpx.Response(r.get("status", 200), content=body, headers=r.get("headers") or {})
        return httpx.Response(404, text=f"no fixture for {url}")


# --------------------------------------------------------------------------------------------------
# bitemporal stamping
# --------------------------------------------------------------------------------------------------


def utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").floor("s")


def stamp_knowledge(event_time: pd.Series, lag: pd.Timedelta, fetched_at: pd.Timestamp) -> pd.Series:
    """knowledge_time = min(event_time + lag, fetched_at), never before event_time.

    For a backfill this approximates the original publication; for recent values it is simply "now". A value
    can never be known before the event it describes, so the result is clipped to ``event_time``."""
    kt = (event_time + lag).where(event_time + lag <= fetched_at, fetched_at)
    return kt.where(kt >= event_time, event_time)


def since(coverage: dict[str, pd.Timestamp], symbol: str, default: pd.Timestamp, overlap: pd.Timedelta) -> pd.Timestamp:
    """Start of an incremental fetch: the last covered event minus an overlap (catches late corrections)."""
    last = coverage.get(symbol)
    return default if last is None else max(default, last - overlap)


def env_list(name: str, default: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, default).split(",") if x.strip()]


def env_time(name: str, default: str) -> pd.Timestamp:
    return pd.Timestamp(os.environ.get(name, default), tz="UTC")
