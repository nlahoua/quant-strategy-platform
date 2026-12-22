# ADR 0022: Network map v2: ELK layout, checked by code

- **Status:** accepted (M2.5, decision E18)
- **Date:** 2026-12-20

## Context

The M1 map placed cards in fixed slots: six per row in the ingest band, four in the compute band. That held for
the M1 topology. With the five online sources of M2 it reached its limits: wider rows overlapped, edges cut
through cards, and the dual-homed nodes could only be drawn correctly by hand-tuned coordinates. A map that a
CTO reads as evidence must be right for *every* topology the platform allows, not only for the one in the
screenshot.

PLAN 3.17 fixes the requirements:

- bands Internet, `qsp_egress`, `qsp_ingest`, `qsp_compute` (three sub-rows) and `qsp_edge`, with a
  no-network enclave on the right;
- a 180 px label gutter;
- spacing ≥ 28 px between nodes and ≥ 20 px between edges and nodes;
- orthogonal edges with buses;
- one anchor per network;
- the straddle rule (invariant 14);
- determinism;
- export without clipping.

## Decision

- **ELK.js (`elkjs` 0.12.2, EPL-2.0) computes the layout in a Web Worker.** The map uses ELK's layered
  algorithm with direction DOWN, orthogonal routing and network-simplex placement. A fixed seed and model order
  make it deterministic. The version is pinned exactly, because a different ELK version may produce different
  coordinates.
- **Rows are pinned, ELK does the rest.** Each node gets a row from its *declared networks*, not from its
  name:
  - exactly two adjacent networks → the boundary row between them;
  - otherwise → the home band, with a sub-row by kind.

  Rows go to ELK with INTERACTIVE layering, so every row is exactly one layer and no node can leave its zone.
  ELK orders the nodes inside a row, places them horizontally and routes every edge. Ports sit at fixed
  positions, one per edge style and side. Edges that share a port merge into a bus: ingest into the data-hub,
  as_of reads out of it, heartbeats into the control-plane.
- **Bands are laid over ELK's result by a monotone y map.** Rows are translated and the routing channels
  between them are stretched, never compressed. x is unchanged. Order and distances are therefore preserved,
  so ELK's guarantees survive (no edge through a node, minimum spacing). Boundary rows land exactly on their
  line.
- **Non-adjacent networks are drawn honestly.** An `rnd` module on compute and egress sits in compute. Its
  egress line is the anchor line: hatched where it crosses `qsp_ingest` and labelled "no attachment", with
  the egress tab where it enters the egress band.
- **Own SVG renderer in Preact, no React Flow.** The renderer is a few hundred lines that read a finished
  layout:
  - node cards with an accent stripe per kind, version tag, TTL ring, the seal "healthy · isolated" and network
    tabs;
  - five edge styles with layer toggles; heartbeats at 30 %;
  - focus dimming to 15 % that follows capability lineage, plus an inspector drawer;
  - zoom, pan and fit;
  - SVG export with inlined styles, and PNG export at 2× and 3×.

  The worker chunk (450 kB gzip) loads only on the map tab, so the main bundle is unchanged (207 kB gzip).
- **The layout contract is code.** `checkLayout` returns every violated rule:
  - overlap;
  - spacing;
  - gutter;
  - orthogonality;
  - edge through or too close to a node;
  - anchors = networks;
  - straddle;
  - band order.

  It runs in development builds and in three test suites:
  - a property test over 500 seeded random topologies (1–40 modules, both views);
  - coordinate snapshots of three reference topologies (core only, M2 state, full build-out);
  - a mutation test that breaks a layout eight ways and expects the checker to catch each one.

## Consequences

- Offline:
  - 500/500 random topologies in both views have zero violations (about 50 s in CI);
  - the full build-out with 19 modules is laid out in 0.2–0.25 s in the worker;
  - an exported 3× PNG of the full build-out is 7407 × 3348 px, and the content stays inside the export box.
- Live (`scripts/verify_m2_5.py`, gate M) checks two things against the running platform:
  - the live `/v1/topology` passes the same checker;
  - in headless Chrome, a hot-plugged module appears on the map within 5 s of its registration.

  The live run on 20.12.2026 passed both checks:
  - 9 modules were laid out in 182 ms (physical) and 56 ms (logical), deterministically and without a rule
    violation;
  - exactly the expected eight nodes straddled a band line;
  - the hot-plugged Yahoo source was on the map 0.18 s after it registered.

  The evidence is in `docs/evidence/m2_5-verification.json`.
- A different ELK version or a change to a layout option changes the snapshots. That diff is reviewed; it is
  never accepted silently.
- Very wide rows (40 modules in one band) remain correct, but the fit view gets small. Rows that wrap are a
  possible later step, and the checker would guard them as well.
- A Playwright visual-regression test per theme (PLAN 3.17) is **not** built yet. Layout correctness is
  covered by the checker. Pixel regressions of styling are not.
