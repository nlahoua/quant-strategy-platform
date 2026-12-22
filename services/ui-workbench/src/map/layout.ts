// Network map v2 (PLAN 3.17) – step 2: deterministic layout with ELK.
//
// ELK ("layered", direction DOWN, orthogonal routing) orders the nodes inside each row, places them
// horizontally and routes every edge. Rows are pinned with INTERACTIVE layering: each row gets its own y in the
// input, so ELK makes exactly one layer per row and never moves a node into another security zone.
//
// The security bands are then laid over ELK's result by a monotone, piecewise-linear map of the y axis:
// node rows are translated, the routing channels between them are stretched (never compressed). x stays as
// ELK computed it. Order and spacing are preserved by construction, so ELK's guarantees (no edge through a
// node, edge-node and edge-edge spacing) survive, while boundary rows land exactly on the line between their
// two networks (invariant 14). `check.ts` verifies all of it; the property test runs it on random topologies.

import type { ELK, ElkExtendedEdge, ElkNode, ElkPort, LayoutOptions } from "elkjs/lib/elk-api";
import {
  BANDS,
  ROWS,
  ROW_INDEX,
  type BandId,
  type MapEdge,
  type MapGraph,
  type MapNode,
  type NetId,
  type RowId,
  type Sandbox,
  CARD_H,
  CARD_W,
  between,
} from "./model";

export const GUTTER = 180; // right label gutter for zone titles: no node or edge ever enters it
export const PAD = 24; // node box ↔ band line
export const BAND_MIN = 48; // a band without own row
export const ROW_GAP = 44; // minimum gap between two rows
export const NODE_SPACING = 32; // ELK spacing.nodeNode (PLAN: ≥ 28)
export const EDGE_NODE = 20; // ELK spacing.edgeNode (PLAN: ≥ 20)
export const EDGE_EDGE = 10;
export const MARGIN = 24;
export const ENCLAVE_GAP = 24;
export const ENCLAVE_PAD = 16;
const TITLE_H = 40;

export interface Point { x: number; y: number }
export interface Box { x: number; y: number; w: number; h: number }
export interface Anchor { network: NetId; x: number; y: number; side: "top" | "bottom" | "passthrough" }
export interface LaidNode extends MapNode, Box { anchors: Anchor[] }
export interface LaidEdge extends MapEdge { points: Point[] }
export interface Band { id: BandId; y0: number; y1: number }
export interface Hatch { edge: string; network: NetId; x: number; y0: number; y1: number }
export interface LaidSandbox extends Sandbox, Box {}

export interface MapLayout {
  view: "physical" | "logical";
  width: number;
  height: number;
  /** nodes and edges live in x ∈ [0, areaRight]; the gutter follows, then the sandbox enclave */
  areaRight: number;
  gutter: number;
  bands: Band[];
  nodes: LaidNode[];
  edges: LaidEdge[];
  hatches: Hatch[];
  enclave: Box | null;
  sandboxes: LaidSandbox[];
}

const STYLE_ORDER = ["egress", "ingest", "causal", "lease", "gateway"] as const;

const BASE_OPTIONS: LayoutOptions = {
  "elk.algorithm": "layered",
  "elk.edgeRouting": "ORTHOGONAL",
  "elk.randomSeed": "1",
  "elk.spacing.nodeNode": String(NODE_SPACING),
  "elk.spacing.edgeNode": String(EDGE_NODE),
  "elk.spacing.edgeEdge": String(EDGE_EDGE),
  "elk.layered.spacing.nodeNodeBetweenLayers": "48",
  "elk.layered.spacing.edgeNodeBetweenLayers": String(EDGE_NODE),
  "elk.layered.spacing.edgeEdgeBetweenLayers": String(EDGE_EDGE),
  "elk.layered.considerModelOrder.strategy": "NODES_AND_EDGES",
  "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX", // ~22 % narrower than BK on the full build-out, straighter edges
  "elk.layered.mergeEdges": "true",
  "elk.padding": `[top=${MARGIN},left=${MARGIN},bottom=${MARGIN},right=${MARGIN}]`,
};

export async function computeLayout(elk: ELK, g: MapGraph): Promise<MapLayout> {
  return g.view === "physical" ? physical(elk, g) : logical(elk, g);
}

// ---- physical view ---------------------------------------------------------------------------------------

type Side = "N" | "S";
const portId = (node: string, side: Side, style: string) => `${node}|${side}|${style}`;

/** Which side of each endpoint an edge uses: downward edges leave south and enter north, upward the reverse. */
function sides(g: MapGraph, e: MapEdge): [Side, Side] | null {
  const a = g.nodes.find((n) => n.id === e.from)!, b = g.nodes.find((n) => n.id === e.to)!;
  const ra = ROW_INDEX[a.row], rb = ROW_INDEX[b.row];
  if (ra === rb) return null; // never produced by the model; an intra-row edge would break row pinning
  return ra < rb ? ["S", "N"] : ["N", "S"];
}

function elkPhysical(g: MapGraph): ElkNode {
  const portsOf = new Map<string, Map<Side, Set<string>>>();
  const want = (node: string, side: Side, style: string) => {
    const m = portsOf.get(node) ?? new Map<Side, Set<string>>();
    const s = m.get(side) ?? new Set<string>();
    s.add(style);
    m.set(side, s);
    portsOf.set(node, m);
  };
  const edges: ElkExtendedEdge[] = [];
  for (const e of g.edges) {
    const s = sides(g, e);
    if (!s) continue;
    want(e.from, s[0], e.style);
    want(e.to, s[1], e.style);
    edges.push({ id: e.id, sources: [portId(e.from, s[0], e.style)], targets: [portId(e.to, s[1], e.style)] });
  }
  const order = sortedNodes(g.nodes);
  const perRow = new Map<RowId, number>();
  const children: ElkNode[] = order.map((n) => {
    const k = perRow.get(n.row) ?? 0;
    perRow.set(n.row, k + 1);
    const ports: ElkPort[] = [];
    for (const side of ["N", "S"] as Side[]) {
      const styles = STYLE_ORDER.filter((s) => portsOf.get(n.id)?.get(side)?.has(s));
      // ports sit right of centre; the network tabs take the left part of the border
      styles.forEach((style, i) => {
        ports.push({ id: portId(n.id, side, style), x: Math.round(n.w * 0.58 + i * 18), y: side === "N" ? 0 : n.h,
          width: 0, height: 0, layoutOptions: { "elk.port.side": side === "N" ? "NORTH" : "SOUTH" } });
      });
    }
    return { id: n.id, width: n.w, height: n.h, x: k * (n.w + 100), y: ROW_INDEX[n.row] * 400, ports,
      layoutOptions: { "elk.portConstraints": "FIXED_POS" } };
  });
  return {
    id: "root",
    layoutOptions: {
      ...BASE_OPTIONS,
      "elk.direction": "DOWN",
      "elk.layered.layering.strategy": "INTERACTIVE",
      "elk.layered.cycleBreaking.strategy": "INTERACTIVE",
      "elk.separateConnectedComponents": "false",
    },
    children,
    edges,
  };
}

function sortedNodes(nodes: MapNode[]): MapNode[] {
  return [...nodes].sort((a, b) => ROW_INDEX[a.row] - ROW_INDEX[b.row] || nodes.indexOf(a) - nodes.indexOf(b));
}

function sectionPoints(e: ElkExtendedEdge): Point[] {
  const pts: Point[] = [];
  for (const s of e.sections ?? []) {
    const seq = [s.startPoint, ...(s.bendPoints ?? []), s.endPoint];
    for (const p of seq) {
      const last = pts[pts.length - 1];
      if (!last || last.x !== p.x || last.y !== p.y) pts.push({ x: p.x, y: p.y });
    }
  }
  return pts;
}

/** Line index between band i-1 and band i (0 = top, 5 = bottom); boundary rows own lines 2, 3 and 4. */
const BOUNDARY_LINE: Partial<Record<RowId, number>> = { egress_ingest: 2, ingest_compute: 3, compute_edge: 4 };

async function physical(elk: ELK, g: MapGraph): Promise<MapLayout> {
  const out = await elk.layout(elkPhysical(g));
  const byId = new Map((out.children ?? []).map((c) => [c.id, c]));

  // ELK layer per row (all nodes of a row share one layer top because cards have equal heights)
  const used = ROWS.filter((r) => g.nodes.some((n) => n.row === r.id));
  const elkRows = used.map((r) => {
    const ys = g.nodes.filter((n) => n.row === r.id).map((n) => byId.get(n.id)!.y ?? 0);
    const top = Math.min(...ys);
    if (Math.max(...ys) - top > 0.5) throw new Error(`row ${r.id} was split across ELK layers`);
    const h = Math.max(...g.nodes.filter((n) => n.row === r.id).map((n) => n.h));
    return { id: r.id as RowId, top, bottom: top + h, h };
  });
  for (let i = 1; i < elkRows.length; i++) {
    if (elkRows[i].top < elkRows[i - 1].bottom) throw new Error(`ELK reordered rows ${elkRows[i - 1].id}/${elkRows[i].id}`);
  }

  // vertical geometry: rows and band lines, top to bottom
  const lineY: number[] = new Array(BANDS.length + 1).fill(NaN);
  const myRows: { id: RowId; top: number; bottom: number }[] = [];
  let pending: number[] = [];
  let prev: { top: number; bottom: number; elkBottom: number } | null = null;
  const seq: ({ line: number } | { row: RowId })[] = [];
  seq.push({ line: 0 }, { row: "internet" }, { line: 1 }, { row: "egress" });
  seq.push({ row: "egress_ingest" }, { row: "ingest" }, { row: "ingest_compute" });
  seq.push({ row: "compute_core" }, { row: "compute_research" }, { row: "compute_portfolio" });
  seq.push({ row: "compute_edge" }, { row: "edge" }, { line: 5 });
  for (const item of seq) {
    if ("line" in item) {
      pending.push(item.line);
      continue;
    }
    const er = elkRows.find((r) => r.id === item.row);
    const bound = BOUNDARY_LINE[item.row];
    if (!er) {
      if (bound !== undefined) pending.push(bound);
      continue;
    }
    let top: number;
    const n = pending.length;
    if (!prev) {
      let y = 0;
      pending.forEach((li, k) => { y = k === 0 ? 0 : y + BAND_MIN; lineY[li] = y; });
      top = (n ? y : 0) + PAD;
    } else {
      const minGap = n === 0 ? ROW_GAP : 2 * PAD + (n - 1) * BAND_MIN;
      const gap = Math.max(minGap, er.top - prev.elkBottom);
      top = prev.bottom + gap;
      const p0 = prev.bottom;
      pending.forEach((li, k) => {
        lineY[li] = n === 1 ? p0 + gap / 2 : p0 + PAD + (k * (gap - 2 * PAD)) / (n - 1);
      });
    }
    pending = [];
    if (bound !== undefined) lineY[bound] = top + er.h / 2;
    myRows.push({ id: item.row, top, bottom: top + er.h });
    prev = { top, bottom: top + er.h, elkBottom: er.bottom };
  }
  {
    let y = prev ? prev.bottom : 0;
    pending.forEach((li, k) => { y = k === 0 ? y + PAD : y + BAND_MIN; lineY[li] = y; });
  }
  const bands: Band[] = BANDS.map((id, i) => ({ id, y0: lineY[i], y1: lineY[i + 1] }));

  // the monotone y map: rows translate, channels stretch
  const pairs = elkRows.map((r) => ({ e0: r.top, e1: r.bottom, m0: myRows.find((x) => x.id === r.id)!.top }));
  const mapY = (y: number): number => {
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (y < p.e0) {
        if (i === 0) return p.m0 + (y - p.e0);
        const q = pairs[i - 1], qm1 = q.m0 + (q.e1 - q.e0);
        return qm1 + ((y - q.e1) * (p.m0 - qm1)) / (p.e0 - q.e1);
      }
      if (y <= p.e1) return p.m0 + (y - p.e0);
    }
    const last = pairs[pairs.length - 1];
    return last.m0 + (last.e1 - last.e0) + (y - last.e1);
  };

  const nodes: LaidNode[] = g.nodes.map((n) => {
    const c = byId.get(n.id)!;
    return { ...n, x: c.x ?? 0, y: mapY(c.y ?? 0), w: n.w, h: n.h, anchors: [] };
  });
  const elkEdges = new Map((out.edges ?? []).map((e) => [e.id, e as ElkExtendedEdge]));
  const edges: LaidEdge[] = g.edges
    .filter((e) => elkEdges.has(e.id))
    .map((e) => ({ ...e, points: sectionPoints(elkEdges.get(e.id)!).map((p) => ({ x: p.x, y: mapY(p.y) })) }));

  // anchors: one per network (invariant 14)
  const band = (id: BandId) => bands.find((b) => b.id === id)!;
  const hatches: Hatch[] = [];
  for (const n of nodes) {
    if (!n.networks.length) continue;
    const p = { home: n.home, extra: n.extra };
    if (p.home === null) {
      const [upper, lower] = [...n.networks].sort((a, b) => BANDS.indexOf(a) - BANDS.indexOf(b));
      n.anchors.push({ network: upper, x: n.x + 12, y: n.y, side: "top" });
      n.anchors.push({ network: lower, x: n.x + 12, y: n.y + n.h, side: "bottom" });
      continue;
    }
    n.anchors.push({ network: p.home, x: n.x + 12, y: n.y, side: "top" });
    for (const extra of p.extra) {
      const e = edges.find((x) => x.from === n.id && x.passthrough?.network === extra);
      const target = band(extra);
      const pt = e ? enterBand(e.points, target) : null;
      if (pt) n.anchors.push({ network: extra, x: pt.x, y: pt.y, side: "passthrough" });
      if (e) {
        for (const crossed of between(extra, p.home)) hatches.push(...crossing(e, band(crossed), crossed));
      }
    }
  }

  // width: ELK's drawing, then the gutter, then the no-network enclave
  const contentRight = Math.max(
    out.width ?? 0,
    ...nodes.map((n) => n.x + n.w + MARGIN),
    ...edges.flatMap((e) => e.points.map((p) => p.x + MARGIN)),
  );
  const areaRight = Math.ceil(contentRight);
  const compute = band("qsp_compute");
  const ex = areaRight + GUTTER + ENCLAVE_GAP;
  const sandboxes: LaidSandbox[] = g.sandboxes.map((s, i) => ({
    ...s, x: ex + ENCLAVE_PAD, y: compute.y0 + TITLE_H + i * (CARD_H + NODE_SPACING), w: CARD_W, h: CARD_H,
  }));
  const enclaveBottom = Math.max(compute.y1, ...sandboxes.map((s) => s.y + s.h + ENCLAVE_PAD));
  const enclave: Box = { x: ex, y: compute.y0, w: CARD_W + 2 * ENCLAVE_PAD, h: enclaveBottom - compute.y0 };
  const height = Math.max(bands[bands.length - 1].y1, enclave.y + enclave.h + MARGIN);
  return { view: "physical", width: enclave.x + enclave.w + MARGIN, height, areaRight, gutter: GUTTER, bands, nodes,
    edges, hatches, enclave, sandboxes };
}

/** First point (walking from the node) at which a path is inside a band, a few px past its boundary line. */
function enterBand(points: Point[], b: Band): Point | null {
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], c = points[i];
    if (a.x !== c.x) continue;
    const lo = Math.min(a.y, c.y), hi = Math.max(a.y, c.y);
    for (const line of [b.y1, b.y0]) {
      if (line > lo && line < hi) {
        const dir = c.y < a.y ? -1 : 1;
        return { x: a.x, y: line + dir * Math.min(14, (b.y1 - b.y0) / 2) };
      }
    }
  }
  return null;
}

function crossing(e: LaidEdge, b: Band, network: NetId): Hatch[] {
  const out: Hatch[] = [];
  for (let i = 1; i < e.points.length; i++) {
    const a = e.points[i - 1], c = e.points[i];
    if (a.x !== c.x) continue;
    const y0 = Math.max(Math.min(a.y, c.y), b.y0), y1 = Math.min(Math.max(a.y, c.y), b.y1);
    if (y1 - y0 > 1) out.push({ edge: e.id, network, x: a.x, y0, y1 });
  }
  return out;
}

// ---- logical view ----------------------------------------------------------------------------------------

async function logical(elk: ELK, g: MapGraph): Promise<MapLayout> {
  const root: ElkNode = {
    id: "root",
    layoutOptions: {
      ...BASE_OPTIONS,
      "elk.direction": "RIGHT",
      "elk.layered.spacing.nodeNodeBetweenLayers": "72",
      "elk.spacing.componentComponent": String(NODE_SPACING),
    },
    children: g.nodes.map((n) => ({ id: n.id, width: n.w, height: n.h })),
    edges: g.edges.map((e) => ({ id: e.id, sources: [e.from], targets: [e.to] })),
  };
  const out = await elk.layout(root);
  const byId = new Map((out.children ?? []).map((c) => [c.id, c]));
  const elkEdges = new Map((out.edges ?? []).map((e) => [e.id, e as ElkExtendedEdge]));
  const nodes: LaidNode[] = g.nodes.map((n) => {
    const c = byId.get(n.id)!;
    return { ...n, x: c.x ?? 0, y: c.y ?? 0, w: n.w, h: n.h, anchors: [] };
  });
  const edges = g.edges.map((e) => ({ ...e, points: sectionPoints(elkEdges.get(e.id)!) }));
  const width = Math.ceil(Math.max(out.width ?? 0, 400));
  const height = Math.ceil(Math.max(out.height ?? 0, 200));
  return { view: "logical", width, height, areaRight: width, gutter: 0, bands: [], nodes, edges, hatches: [],
    enclave: null, sandboxes: [] };
}
