# ADR 0005: Capability graph instead of source names; `qsp.toml`, `qsp.lock` and snapshot bundles

- **Status:** accepted (M2)
- **Date:** 2026-12-20

## Context

A strategy should not know whether its prices come from Binance, Yahoo or the simulator. If modules name
their sources, every new source means editing every consumer, and switching between synthetic and live data
becomes a code change. Live data also brings a reproducibility problem: the provider will not serve the same
bytes tomorrow.

## Decision

- **Modules declare capabilities, not sources.** A source module `provides` capabilities
  (`crypto.spot.ohlcv`, `equities.us.factors`, ...), a strategy `requires` them. Data Contract v1
  (`qsp_core.contract.CAPABILITY_SPECS`) fixes, per capability, the Arrow schema, the key columns, the
  `event_time` semantics, the `knowledge_time` rule and the value tolerance used for change detection.
  `qsp doctor` and the conformance suite print a schema fingerprint per capability; `qsp freeze` writes the
  fingerprints into `qsp.lock`.
- **The scheduler resolves the graph** for the current data mode:
  - `simulated` / `online`: the providers native to that mode. Two providers of one capability are a
    conflict, and the pipeline refuses to run, unless `[data.routing]` in `qsp.toml` names one.
  - `hybrid`: capabilities listed in `[data.routing]` come from their source in its native mode (online);
    everything else comes from the simulator.
  - A missing capability that no strategy requires is not an error; a source that fails while refreshing
    such a capability is logged as `refresh_failed` and the pipeline continues.
- **One writer per capability and mode.** Heads in the data-hub are per mode and capability. An append session
  extends a head only when it belongs to the same module.
- **`qsp.toml` is intent, `qsp.lock` is fact.** `qsp.toml` lists the modules, the mode and the routing.
  `qsp snapshot freeze` writes `qsp.lock`: Merkle root, mode, seed (simulated only), routing (hybrid),
  partitions with their source module, the module and data contract versions and the capability fingerprints.
- **Snapshot bundles make live data replayable.** Freezing a non-simulated snapshot also exports a bundle
  (`.qsp/snapshots/<hash>.tar`: `snapshot.json` plus every partition as `objects/<sha256>.parquet`, with
  deterministic tar bytes) and records its path and SHA-256 in `qsp.lock`. `replay` on a fresh volume imports
  the bundle. The import verifies every object hash and the Merkle root and rejects anything else in the
  archive. A simulated snapshot needs no bundle: it is rebuilt from the seed.

## Consequences

- Adding a provider is `qsp module add <id>`; consumers do not change. Switching a strategy from synthetic to
  live data is a line in `[data.routing]` or a mode change, not a code change.
- A hybrid snapshot's Merkle leaves include the native mode of each partition
  (`<capability>@<mode>:<digest>`), so "the same data, different origin" never hashes equal. Leaves of
  non-hybrid snapshots are unchanged, which keeps every simulated hash from M0 valid.
- Bundles contain third-party data. They live under the git-ignored `.qsp/snapshots/` and are never committed;
  test fixtures are synthetic.
- Two online sources for one capability need an explicit routing decision. That is deliberate: silently mixing
  two vendors' prices is worse than refusing to run.
