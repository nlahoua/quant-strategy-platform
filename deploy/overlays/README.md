# QSP Optional Edge Overlays (M11.5, Gate G15)

Both overlays attach **exclusively** to `qsp_edge` (zero access to `qsp_compute`, `qsp_ingest`, or `qsp_egress`), mount **no** `/var/run/docker.sock`, run read-only non-root (`10001:10001`) with `cap_drop: [ALL]` and `no-new-privileges: true`, and carry the `io.qsp.role=overlay` label recognized by `qsp doctor` (never misclassified as shadow containers).

- **`docker-compose.https.yml` + `Caddyfile`**: Terminates local internal TLS on `https://127.0.0.1:${HTTPS_PORT:-8443}` → `http://gateway:8080` with `flush_interval -1` for zero-buffer SSE streaming (`/api/control/v1/events`). Auth stays header-/RAM-token-based (no `Secure`-only cookies), so `http://127.0.0.1:8088` continues working in parallel. Start with `qsp up --https`.
- **`docker-compose.direct.yml`**: Optional loopback HTTP diagnostic reverse proxy on `http://127.0.0.1:${DIRECT_PORT:-8090}` → `http://gateway:8080` for side-by-side latency benchmarking without touching the core stack.
