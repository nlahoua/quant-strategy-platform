// Network map v2 (PLAN 3.17) – step 1: the pure graph model.
//
// Turns the control-plane's /v1/topology answer into nodes, edges and rows. No DOM, no ELK: this file runs in
// the browser, in the layout worker and in Node (vitest). Everything here is derived from declared networks,
// never from module names, so a hot-plugged module of a new kind still lands in an honest place.

export const BANDS = ["internet", "qsp_egress", "qsp_ingest", "qsp_compute", "qsp_edge"] as const;
export type BandId = (typeof BANDS)[number];
export type NetId = Exclude<BandId, "internet">;
export const NETWORKS: readonly NetId[] = ["qsp_egress", "qsp_ingest", "qsp_compute", "qsp_edge"];

/** Rows top to bottom. A boundary row straddles the line between its two adjacent networks (invariant 14). */
export const ROWS = [
  { id: "internet", band: "internet" },
  { id: "egress", band: "qsp_egress" },
  { id: "egress_ingest", boundary: ["qsp_egress", "qsp_ingest"] },
  { id: "ingest", band: "qsp_ingest" },
  { id: "ingest_compute", boundary: ["qsp_ingest", "qsp_compute"] },
  { id: "compute_core", band: "qsp_compute" },
  { id: "compute_research", band: "qsp_compute" },
  { id: "compute_portfolio", band: "qsp_compute" },
  { id: "compute_edge", boundary: ["qsp_compute", "qsp_edge"] },
  { id: "edge", band: "qsp_edge" },
] as const satisfies readonly { id: string; band?: BandId; boundary?: readonly [NetId, NetId] }[];
export type RowId = (typeof ROWS)[number]["id"];
export const ROW_INDEX = Object.fromEntries(ROWS.map((r, i) => [r.id, i])) as Record<RowId, number>;

export type Accent =
  | "source" | "core" | "universe" | "strategy" | "research" | "portfolio" | "observability" | "external" | "capability";

export type EdgeStyle = "egress" | "ingest" | "causal" | "lease" | "gateway";

export interface MapNode {
  id: string;
  label: string;
  sub: string;
  accent: Accent;
  /** Docker networks the node is attached to (empty for external nodes and sandboxes). */
  networks: NetId[];
  row: RowId;
  /** home network (null for a boundary node) and networks reached by a pass-through line (non-adjacent pairs) */
  home: NetId | null;
  extra: NetId[];
  w: number;
  h: number;
  /** registry module id (modules only) or core component name */
  ref?: { module?: string; core?: string; capability?: string };
}

export interface MapEdge {
  id: string;
  from: string;
  to: string;
  style: EdgeStyle;
  label: string;
  /** egress line of a node whose networks are not adjacent: it crosses the band in between without attaching */
  passthrough?: { network: NetId; crosses: NetId[] };
}

export interface Sandbox {
  id: string;
  label: string;
  owner: string;
}

export interface MapGraph {
  view: "physical" | "logical";
  nodes: MapNode[];
  edges: MapEdge[];
  sandboxes: Sandbox[];
}

/** The structural part of /v1/topology the map needs (the random generator in the tests produces exactly this). */
export interface TopoInput {
  core: { name: string; component: string; networks: string[] }[];
  modules: {
    module_id: string;
    kind: string;
    version: string;
    ui: { label: string };
    capabilities_required: string[];
    capabilities_provided: string[];
    topology: { networks: string[]; containers: { name: string; role: string; networks: string[] }[] };
  }[];
}

export const CARD_W = 188;
export const CORE_W = 212;
export const CARD_H = 72;
export const CAP_W = 176;
export const CAP_H = 40;

const ADJACENT: Record<string, RowId> = {
  "qsp_egress|qsp_ingest": "egress_ingest",
  "qsp_compute|qsp_ingest": "ingest_compute",
  "qsp_compute|qsp_edge": "compute_edge",
};

const HOME: Record<string, NetId> = { source: "qsp_ingest" };

export function accentOf(kind: string): Accent {
  switch (kind) {
    case "source":
      return "source";
    case "universe":
      return "universe";
    case "strategy":
      return "strategy";
    case "rnd":
    case "ml":
      return "research";
    case "allocator":
    case "risk_gatekeeper":
    case "portfolio":
    case "optimizer":
      return "portfolio";
    case "observability":
      return "observability";
    default:
      return "strategy";
  }
}

function homeRow(kind: string, home: NetId): RowId {
  if (home === "qsp_ingest") return "ingest";
  if (home === "qsp_egress") return "egress";
  if (home === "qsp_edge") return "edge";
  const a = accentOf(kind);
  return a === "portfolio" || a === "observability" ? "compute_portfolio" : "compute_research";
}

export function netsOf(list: string[]): NetId[] {
  return NETWORKS.filter((n) => list.includes(n));
}

/** Straddle rule: a node sits on a boundary iff it is attached to exactly that boundary's two networks. */
export function placement(kind: string, networks: NetId[]): { row: RowId; home: NetId | null; extra: NetId[] } {
  const key = [...networks].sort().join("|");
  if (networks.length === 2 && ADJACENT[key]) return { row: ADJACENT[key], home: null, extra: [] };
  const home: NetId = HOME[kind] ?? "qsp_compute";
  const own = networks.includes(home) ? home : (networks[0] ?? home);
  return { row: homeRow(kind, own), home: own, extra: networks.filter((n) => n !== own) };
}

const CORE_ROW: Record<string, RowId> = {
  "data-hub": "ingest_compute",
  "control-plane": "ingest_compute",
  "ui-workbench": "compute_core",
  gateway: "compute_edge",
};

const short = (n: string) => n.replace("qsp_", "");

export function buildPhysical(t: TopoInput): MapGraph {
  const nodes: MapNode[] = [];
  const edges: MapEdge[] = [];
  const sandboxes: Sandbox[] = [];
  const core = new Map(t.core.map((c) => [c.component, c]));

  nodes.push({ id: "internet", label: "Internet", sub: "public APIs · allowlisted hosts", accent: "external",
    networks: [], row: "internet", home: null, extra: [], w: CARD_W, h: CARD_H });
  for (const comp of ["data-hub", "control-plane", "ui-workbench", "gateway"]) {
    const c = core.get(comp);
    if (!c) continue;
    const networks = netsOf(c.networks);
    const p = placement("core", networks);
    nodes.push({ id: c.name, label: comp, sub: comp === "control-plane" ? "lease registry · topology" : comp === "data-hub"
      ? "bitemporal store · as_of" : comp === "gateway" ? "single entry · auth_request" : "static SPA",
      accent: "core", networks, row: CORE_ROW[comp] ?? p.row, home: p.home, extra: p.extra, w: CORE_W, h: CARD_H,
      ref: { core: comp } });
  }
  nodes.push({ id: "browser", label: "Browser", sub: "127.0.0.1 only", accent: "external", networks: [], row: "edge",
    home: null, extra: [], w: CARD_W, h: CARD_H });

  const has = (id: string) => nodes.some((n) => n.id === id);
  const hub = core.get("data-hub")?.name;
  const cp = core.get("control-plane")?.name;
  const gw = core.get("gateway")?.name;
  const ui = core.get("ui-workbench")?.name;
  if (gw) {
    edges.push({ id: "browser>gw", from: "browser", to: gw, style: "gateway", label: "HTTP 127.0.0.1 → :8080" });
    if (ui) edges.push({ id: "gw>ui", from: gw, to: ui, style: "gateway", label: "/" });
    if (hub) edges.push({ id: "gw>hub", from: gw, to: hub, style: "gateway", label: "/api/data (viewer token)" });
    if (cp) edges.push({ id: "gw>cp", from: gw, to: cp, style: "gateway", label: "/api/control" });
  }

  const mods = [...t.modules].sort((a, b) => a.module_id.localeCompare(b.module_id));
  for (const m of mods) {
    const networks = netsOf(m.topology.networks);
    const p = placement(m.kind, networks);
    nodes.push({ id: m.module_id, label: m.ui.label || m.module_id, sub: `${m.kind} · v${m.version}`,
      accent: accentOf(m.kind), networks, row: p.row, home: p.home, extra: p.extra, w: CARD_W, h: CARD_H,
      ref: { module: m.module_id } });
    const ingest = networks.includes("qsp_ingest");
    if (hub && ingest && m.kind === "source") {
      edges.push({ id: `${m.module_id}>hub`, from: m.module_id, to: hub, style: "ingest",
        label: `raw bitemporal ingest :8001 · ${m.capabilities_provided.join(", ") || "–"}` });
    } else if (hub && networks.includes("qsp_compute") && m.kind !== "observability") {
      edges.push({ id: `hub>${m.module_id}`, from: hub, to: m.module_id, style: "causal",
        label: `causal as_of reads :8000 · ${m.capabilities_required.join(", ") || "results"}` });
    }
    if (cp) {
      edges.push({ id: `${m.module_id}>cp`, from: m.module_id, to: cp, style: "lease",
        label: m.kind === "observability" ? "lease heartbeat · http_sd targets" : "lease heartbeat every 5 s" });
    }
    if (networks.includes("qsp_egress")) {
      const crosses = p.extra.includes("qsp_egress") ? between("qsp_egress", p.home ?? "qsp_compute") : [];
      edges.push({ id: `${m.module_id}>internet`, from: m.module_id, to: "internet", style: "egress",
        label: "HTTPS · egress.allow (SDK)", passthrough: crosses.length ? { network: "qsp_egress", crosses } : undefined });
    }
    for (const c of m.topology.containers.filter((x) => x.role === "sandbox")) {
      sandboxes.push({ id: c.name, label: c.name.replace(/^qsp-/, ""), owner: m.module_id });
    }
  }
  return { view: "physical", nodes: nodes.filter((n, i) => nodes.findIndex((x) => x.id === n.id) === i), edges:
    edges.filter((e) => has(e.from) && has(e.to)), sandboxes };
}

/** Networks strictly between two networks in band order. */
export function between(a: NetId, b: NetId): NetId[] {
  const i = NETWORKS.indexOf(a), j = NETWORKS.indexOf(b);
  return NETWORKS.slice(Math.min(i, j) + 1, Math.max(i, j));
}

/** Capability DAG: provider → capability → consumer. No bands, no core (the data-hub carries every edge). */
export function buildLogical(t: TopoInput): MapGraph {
  const nodes: MapNode[] = [];
  const edges: MapEdge[] = [];
  const mods = [...t.modules].sort((a, b) => a.module_id.localeCompare(b.module_id));
  const caps = new Set<string>();
  for (const m of mods) for (const c of [...m.capabilities_provided, ...m.capabilities_required]) caps.add(c);
  const provided = new Set(mods.flatMap((m) => m.capabilities_provided));
  for (const m of mods) {
    const networks = netsOf(m.topology.networks);
    const p = placement(m.kind, networks);
    nodes.push({ id: m.module_id, label: m.ui.label || m.module_id, sub: `${m.kind} · v${m.version}`,
      accent: accentOf(m.kind), networks, row: p.row, home: p.home, extra: p.extra, w: CARD_W, h: CARD_H,
      ref: { module: m.module_id } });
  }
  for (const c of [...caps].sort()) {
    nodes.push({ id: `cap:${c}`, label: c, sub: provided.has(c) ? "capability" : "capability · no provider",
      // monospace label ≈ 7.1 px per character at 11.5 px: the pill grows with the capability name
      accent: "capability", networks: [], row: "compute_core", home: null, extra: [],
      w: Math.max(CAP_W, Math.ceil(c.length * 7.1 + 34)), h: CAP_H,
      ref: { capability: c } });
  }
  for (const m of mods) {
    for (const c of m.capabilities_provided) {
      edges.push({ id: `${m.module_id}>cap:${c}`, from: m.module_id, to: `cap:${c}`,
        style: m.kind === "source" ? "ingest" : "causal", label: `${m.module_id} provides ${c}` });
    }
    for (const c of m.capabilities_required) {
      edges.push({ id: `cap:${c}>${m.module_id}`, from: `cap:${c}`, to: m.module_id, style: "causal",
        label: `${m.module_id} reads ${c} (as_of)` });
    }
  }
  return { view: "logical", nodes, edges, sandboxes: [] };
}

/** A stable key of everything that changes the geometry (TTL, status and counters do not). */
export function structureKey(g: MapGraph): string {
  return JSON.stringify([g.view, g.nodes.map((n) => [n.id, n.row, n.networks, n.w, n.h, n.label]),
    g.edges.map((e) => [e.id, e.style]), g.sandboxes.map((s) => s.id)]);
}

export { short };
