"""Generic lease-agent sidecar: registers a foreign image (Prometheus, Grafana, …) on its behalf.

The image itself knows nothing about the platform. The agent holds the module's lease only while every
health target answers, sends the heartbeats, runs the zone's isolation probes and unregisters on SIGTERM.
Hot-plug, gateway admission and the topology map therefore work for foreign images exactly as for modules
built on the SDK – still without a Docker socket.

    QSP_MANIFEST       path of the module manifest (default /app/module.manifest.json)
    QSP_AGENT_TARGETS  comma-separated health URLs, e.g. http://grafana-observability:8080/api/health
    QSP_AGENT_PORT     port of the agent's own /health and /metrics (default 8081)
"""

from __future__ import annotations

import logging
import os

import httpx
import uvicorn
from prometheus_client import Gauge

from .contract import ModuleManifest
from .runtime import ModuleRuntime, configure_logging, create_app, load_manifest

log = logging.getLogger("qsp.lease-agent")

TARGET_UP = Gauge("qsp_agent_target_up", "Health of a container behind the lease-agent", ["module_id", "target"])


class LeaseAgent(ModuleRuntime):
    def __init__(
        self, manifest: ModuleManifest, targets: list[str], transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        super().__init__(manifest, transport=transport)
        self.targets = targets
        self.target_status: dict[str, bool] = {}

    async def ready(self, client: httpx.AsyncClient) -> bool:
        healthy = True
        for url in self.targets:
            try:
                up = (await client.get(url, timeout=2.0)).status_code < 400
            except httpx.HTTPError:
                up = False
            if self.target_status.get(url) != up:
                log.info("target %s %s", url, "up" if up else "DOWN")
            self.target_status[url] = up
            TARGET_UP.labels(self.manifest.module_id, url).set(1 if up else 0)
            healthy = healthy and up
        return healthy


def main() -> None:
    configure_logging()
    targets = [t.strip() for t in os.environ.get("QSP_AGENT_TARGETS", "").split(",") if t.strip()]
    if not targets:
        raise SystemExit("QSP_AGENT_TARGETS must name at least one health URL")
    agent = LeaseAgent(load_manifest(), targets)
    app = create_app(agent)

    @app.get("/v1/targets")
    def target_status() -> dict[str, bool]:
        return agent.target_status

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("QSP_AGENT_PORT", "8081")),
        log_level="warning",
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
