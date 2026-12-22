"""Lightweight stdlib HTTP/CONNECT Stage-2 Egress Allowlist Proxy (M11.10, E19).

Listens on :3128 for allowlisted HTTPS CONNECT / HTTP requests and :8081 for /healthz.
Blocks any destination host outside ``ALLOWED_HOSTS`` with HTTP 403 Forbidden.
"""

from __future__ import annotations

import asyncio
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

ALLOWED_HOSTS = tuple(
    h.strip().lower()
    for h in os.environ.get(
        "QSP_EGRESS_ALLOW_HOSTS",
        "openrouter.ai,api.openai.com,generativelanguage.googleapis.com,"
        "query1.finance.yahoo.com,query2.finance.yahoo.com,"
        "en.wikipedia.org,wikimedia.org,api.binance.com,data-api.binance.vision,"
        "fapi.binance.com,api.stlouisfed.org,home.treasury.gov,mba.tuck.dartmouth.edu,"
        "data-api.ecb.europa.eu,www.ecb.europa.eu,www.sec.gov,data.sec.gov,"
        "feeds.finance.yahoo.com,www.coindesk.com,www.ishares.com,www.vanguard.co.uk",
    ).split(",")
    if h.strip()
)
ALLOWED_CONNECT_PORTS = frozenset({443, 80})


def host_allowed(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    return any(h == pat or (pat.startswith("*.") and h.endswith(pat[1:])) for pat in ALLOWED_HOSTS)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok\n")

    def log_message(self, format: str, *args) -> None:
        return


async def _relay(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(16384):
            writer.write(data)
            await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()


async def _handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        line = await asyncio.wait_for(reader.readline(), timeout=10.0)
        if not line:
            writer.close()
            return
        parts = line.decode("ascii", errors="ignore").strip().split()
        if len(parts) < 2:
            writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        method, target = parts[0].upper(), parts[1]
        while True:
            hdr = await reader.readline()
            if hdr in (b"\r\n", b"\n", b""):
                break
        if method == "CONNECT":
            host, _, port_s = target.partition(":")
            try:
                port = int(port_s or "443")
            except ValueError:
                writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 13\r\n\r\nInvalid port.\n")
                await writer.drain()
                writer.close()
                return
            if port not in ALLOWED_CONNECT_PORTS or not host_allowed(host):
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 26\r\n\r\nBlocked by egress policy.\n")
                await writer.drain()
                writer.close()
                return
            rem_r, rem_w = await asyncio.open_connection(host, port)
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            await asyncio.gather(_relay(reader, rem_w), _relay(rem_r, writer))
            return
        writer.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
        await writer.drain()
        writer.close()
    except Exception:
        writer.close()


async def main() -> None:
    srv_h = HTTPServer(("0.0.0.0", 8081), _HealthHandler)
    Thread(target=srv_h.serve_forever, daemon=True).start()
    proxy = await asyncio.start_server(_handle_client, "0.0.0.0", 3128)
    async with proxy:
        await proxy.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
