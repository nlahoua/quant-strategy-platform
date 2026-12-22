# Architecture Decision Records (ADRs)

Complete index of all 27 QSP architecture decisions (`0001`–`0027`).

| ADR | Title | Status |
|---|---|---|
| [0001](0001-microkernel-modules-as-compose-projects.md) | Microkernel with modules as separate Compose projects & `include` fallback | Accepted |
| [0002](0002-module-manifest-and-contract-semver.md) | Module manifest schema and contract SemVer | Accepted |
| [0003](0003-zero-socket-discovery.md) | Zero-socket discovery: TTL leases, HTTP-SD, SSE | Accepted |
| [0004](0004-zero-trust-networks.md) | Zero-trust networks (`edge`, `compute`, `ingest`, `egress`) & dual listeners | Accepted |
| [0005](0005-capability-graph-routing-lock.md) | Capability graph, hybrid routing, `qsp.toml` & `qsp.lock` | Accepted |
| [0006](0006-bitemporal-data-contracts.md) | Bitemporal data contracts & `as_of` causality barrier | Accepted |
| [0007](0007-data-modes-provenance-guard.md) | Data modes, provenance envelope & cross-mode guard | Accepted |
| [0008](0008-central-results-store-vs-per-module-db.md) | Central results store vs. per-module databases | Accepted |
| [0009](0009-vectorized-causal-backtest-engine.md) | Own vectorized causal backtest engine | Accepted |
| [0010](0010-backtest-protocol-dsr-calibration.md) | Backtest protocol, DSR & null-model calibration | Accepted |
| [0011](0011-compare-engine-duckdb-arrow-lttb-workbench.md) | Compare engine (DuckDB + Arrow + LTTB) & workbench chart stack | Accepted |
| [0012](0012-gateway-routing-via-dns-and-auth-request.md) | Gateway routing via DNS and `auth_request` | Accepted |
| [0013](0013-offline-first-deterministic-ci.md) | Offline-first deterministic CI | Accepted |
| [0014](0014-tutorial-vs-hardened-dual-mode-waterfalls.md) | Tutorial vs. hardened dual-mode waterfalls | Accepted |
| [0015](0015-meta-allocator-causal-strategy-returns-dag.md) | Meta-allocator & acyclic `strategy.returns` DAG | Accepted |
| [0016](0016-topology-without-the-socket.md) | Live topology without the Docker socket | Accepted |
| [0017](0017-observability-as-a-module.md) | Observability as a hot-pluggable module | Accepted |
| [0018](0018-token-required-reads.md) | Token-required reads, read ceilings & audit log | Accepted |
| [0019](0019-rnd-module-networkless-sandbox-holdout-trials.md) | R&D Alpha Lab: networkless sandbox, hold-out barrier & full trials | Accepted |
| [0020](0020-universe-selector-and-portfolio-optimizer.md) | Universe selector & two-stage discrete portfolio optimizer | Accepted |
| [0021](0021-private-portfolio-isolation-invariant-13.md) | Private portfolio isolation (Privacy Invariant 13) | Accepted |
| [0022](0022-network-map-v2-elk.md) | Network map v2 with ELK.js & property-tested layout | Accepted |
| [0023](0023-own-engine-and-cost-model.md) | Own engine & square-root market-impact cost model | Accepted |
| [0024](0024-validation-trial-registry-committee.md) | Validation (WF/CSCV), hash-chained trial registry & committee | Accepted |
| [0025](0025-mixed-calendars-and-factor-attribution.md) | Mixed calendars & FF5 + MOM factor attribution | Accepted |
| [0026](0026-spatial-3d-cockpit-and-causal-dsp-graph-sp.md) | Spatial 3D cockpit & causal DSP / Graph-SP architecture | Accepted |
| [0027](0027-market-intelligence-partitioned-contracts-bvc-sdk.md) | Market Intelligence: partitioned contracts, BVC flow, news & `qsp_sdk` | Accepted |
