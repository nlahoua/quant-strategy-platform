# ADR 0007: Data modes, provenance envelope and cross-mode guard

- **Status:** accepted (M0)
- **Date:** 2026-12-19

## Context

The platform supports `simulated`, `online`, `hybrid` and `replay` data. Comparing a strategy on
synthetic data with one on live data, unnoticed, is a silent and severe error.

## Decision

- Every result carries a **provenance envelope** in its Arrow schema metadata: module id and version,
  `data_mode`, `snapshot_hash`, `rng_seed`, `as_of`, `run_id`, `trials` and `params`.
- The data-hub **rejects** a result unless all of these hold:
  - the snapshot exists, and its mode matches (or the run is a replay of a frozen snapshot);
  - the seed matches;
  - `as_of` ≤ the snapshot's maximum event time;
  - no return lies after `as_of`.
- Comparisons across modes answer `409 mixed_data_modes`, unless `allow_mixed_modes` is set. In that case
  the response is flagged. The CLI exits with code 3.
- `qsp snapshot freeze` pins a snapshot in `qsp.lock`. `replay` mode re-runs against it.

## Consequences

Gate G4 checks this: a replay reproduces the simulated run **bit for bit** (identical returns hash), and
mixing modes is refused by the API and the CLI. Every number in the workbench shows a mode badge and a
snapshot hash.

## Amendment (M2): hybrid and replay of live data

- A **hybrid** snapshot is the simulated heads overlaid with the routed online heads. Its manifest records, per
  capability, the source module and its native mode, and the routing table. The seed comes from the simulated
  part only; a pure online snapshot carries no seed.
- The Merkle leaf of a hybrid partition is `<capability>@<mode>:<digest>`, so the root commits to where each
  partition came from. Leaves of non-hybrid snapshots are unchanged.
- **Replay of live data** needs the bytes, not a seed: `qsp snapshot freeze` exports a verified bundle and pins
  its SHA-256 in `qsp.lock`; replay on a fresh volume imports it (ADR 0005). Gate R of `scripts/verify_m2.py`
  shows a bit-identical returns hash after import into an empty store.

