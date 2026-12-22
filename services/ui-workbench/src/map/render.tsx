// Network map v2 (PLAN 3.17) – step 4: the SVG renderer (Preact, no graph library).
//
// Draws a finished MapLayout: bands with titles in the right gutter, hatched pass-through crossings, edges in
// five styles (orthogonal, 8 px rounded corners, buses where ELK merged them), node cards with accent stripe,
// version tag, TTL ring and isolation seal, network tabs (one anchor per network), the no-network enclave.
// Live values (TTL, status) come from the latest topology; geometry only from the layout.

import type { CoreNode, TopoModule, Topology } from "../api";
import type { Hatch, LaidEdge, LaidNode, MapLayout, Point } from "./layout";
import { type BandId, type EdgeStyle, short } from "./model";

export type Layers = Record<EdgeStyle, boolean>;
export type Status = { level: "good" | "warning" | "critical" | "pending"; icon: string; text: string };

export function moduleStatus(m: TopoModule): Status {
  if (m.topology.zone_ok === false) return { level: "critical", icon: "✕", text: "zone mismatch" };
  if (m.isolation.status === "red") return { level: "critical", icon: "✕", text: "probe violation" };
  if (m.conformance.status === "failed") return { level: "warning", icon: "!", text: "contract failed" };
  if (m.ttl_remaining < m.ttl_seconds / 3) return { level: "warning", icon: "!", text: "heartbeat late" };
  if (m.isolation.status !== "green" || m.conformance.status === "pending")
    return { level: "pending", icon: "…", text: "checking" };
  return { level: "good", icon: "✓", text: "healthy · isolated" };
}

export function coreStatus(c: CoreNode): Status {
  if (c.status === "healthy") return { level: "good", icon: "✓", text: "healthy" };
  if (c.status === "unknown") return { level: "pending", icon: "…", text: "checking" };
  return { level: "critical", icon: "✕", text: c.status };
}

const BAND_TEXT: Record<BandId, [string, string, string]> = {
  internet: ["Internet", "public APIs", "hosts per egress.allow"],
  qsp_egress: ["qsp_egress", "internet · no ICC", "enable_icc=false"],
  qsp_ingest: ["qsp_ingest", "internal · raw ingest", "sources → data-hub :8001"],
  qsp_compute: ["qsp_compute", "internal · causal reads", "as_of + token"],
  qsp_edge: ["qsp_edge", "the only published port", "127.0.0.1 → gateway"],
};

/** Orthogonal polyline with rounded corners (radius clamped to half the shorter adjacent segment). */
export function roundedPath(pts: Point[], r = 8): string {
  if (pts.length < 2) return "";
  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length - 1; i++) {
    const p = pts[i - 1], c = pts[i], n = pts[i + 1];
    const l1 = Math.hypot(c.x - p.x, c.y - p.y), l2 = Math.hypot(n.x - c.x, n.y - c.y);
    const rr = Math.min(r, l1 / 2, l2 / 2);
    if (rr < 0.5) {
      d += ` L${c.x},${c.y}`;
      continue;
    }
    const a = { x: c.x + ((p.x - c.x) * rr) / l1, y: c.y + ((p.y - c.y) * rr) / l1 };
    const b = { x: c.x + ((n.x - c.x) * rr) / l2, y: c.y + ((n.y - c.y) * rr) / l2 };
    d += ` L${a.x},${a.y} Q${c.x},${c.y} ${b.x},${b.y}`;
  }
  const last = pts[pts.length - 1];
  return `${d} L${last.x},${last.y}`;
}

const STYLE_ORDER: EdgeStyle[] = ["gateway", "ingest", "egress", "causal", "lease"];

/** Tab text of a network anchor; the two dual-homed core services name their listener (E19). */
function tabText(n: LaidNode, network: string): string {
  const core = n.ref?.core;
  if (core === "data-hub") return network === "qsp_ingest" ? "ingest :8001" : "compute :8000";
  if (core === "control-plane") return network === "qsp_ingest" ? "ingest · lease API" : "compute · full API";
  if (core === "gateway" && network === "qsp_edge") return "edge :8080";
  return short(network);
}

const tabW = (text: string) => Math.round(text.length * 5.3 + 12);

export interface RenderProps {
  layout: MapLayout;
  topo: Topology;
  layers: Layers;
  focus: { id: string; nodes: Set<string>; edges: Set<string> } | null;
  elapsed: number;
  colorOf: (m: TopoModule) => string | undefined;
  onSelect: (id: string | null) => void;
  onHover: (id: string | null, ev?: MouseEvent) => void;
}

export function MapSvgContent(props: RenderProps) {
  const L = props.layout;
  const mods = new Map(props.topo.modules.map((m) => [m.module_id, m]));
  const cores = new Map(props.topo.core.map((c) => [c.name, c]));
  const f = props.focus;
  const dimNode = (id: string) => !!f && !f.nodes.has(id);
  const dimEdge = (e: LaidEdge) => !!f && !f.edges.has(e.id);
  const physical = L.view === "physical";
  const fullW = L.areaRight + L.gutter;

  return (
    <g>
      <defs>
        <marker id="qsp-arrow-causal" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" class="arrow-causal" />
        </marker>
        <marker id="qsp-arrow-gateway" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" class="arrow-gateway" />
        </marker>
        <pattern id="qsp-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="6" class="hatch-line" />
        </pattern>
      </defs>

      {physical && L.bands.map((b, i) => {
        const [title, note, sub] = BAND_TEXT[b.id];
        const h = b.y1 - b.y0;
        return (
          <g class="band" key={b.id}>
            <rect x={0} y={b.y0} width={fullW} height={h} class={`band-fill band-${b.id}`} />
            {i > 0 && <line x1={0} x2={fullW} y1={b.y0} y2={b.y0} class="band-line" />}
            <text x={L.areaRight + 16} y={b.y0 + 19} class="band-title">{title}</text>
            <text x={L.areaRight + 16} y={b.y0 + 33} class="band-note">{note}</text>
            {h >= 58 && <text x={L.areaRight + 16} y={b.y0 + 46} class="band-note">{sub}</text>}
          </g>
        );
      })}
      {physical && <line x1={L.areaRight} x2={L.areaRight} y1={0} y2={L.height} class="gutter-line" />}

      {physical && L.enclave && (
        <g class="enclave">
          <rect x={L.enclave.x} y={L.enclave.y} width={L.enclave.w} height={L.enclave.h} rx="10" class="enclave-box" />
          <text x={L.enclave.x + 16} y={L.enclave.y + 19} class="band-title">no network</text>
          <text x={L.enclave.x + 16} y={L.enclave.y + 33} class="band-note">network_mode: none · sandbox</text>
          {L.sandboxes.length === 0 && (
            <text x={L.enclave.x + 16} y={L.enclave.y + 60} class="band-note">no sandbox registered (rnd, M9)</text>
          )}
          {L.sandboxes.map((s) => (
            <g key={s.id} class="node node-sandbox">
              <rect x={s.x} y={s.y} width={s.w} height={s.h} rx="10" class="node-box" />
              <text x={s.x + 14} y={s.y + 22} class="node-label">{s.label}</text>
              <text x={s.x + 14} y={s.y + 38} class="node-sub">sandbox of {s.owner}</text>
              <text x={s.x + 14} y={s.y + 58} class="node-status">✓ no network interface</text>
            </g>
          ))}
        </g>
      )}

      {L.hatches.map((h) => <HatchMark key={`${h.edge}-${h.y0}`} h={h} dim={!!f && !f.edges.has(h.edge)} />)}

      {STYLE_ORDER.map((style) => {
        const list = L.edges.filter((e) => e.style === style && (props.layers[style] || e.passthrough));
        if (!list.length) return null;
        const marker = style === "causal" || style === "gateway" ? `url(#qsp-arrow-${style})` : undefined;
        const draw = (e: LaidEdge) => (
          <path key={e.id} d={roundedPath(e.points)} class={`edge-path ${f?.edges.has(e.id) ? "hot" : ""}`}
            marker-end={marker}>
            <title>{e.label}</title>
          </path>
        );
        return (
          <g key={style} class={`edges edge-${style}`}>
            <g class="dimmed">{list.filter(dimEdge).map(draw)}</g>
            <g>{list.filter((e) => !dimEdge(e)).map(draw)}</g>
          </g>
        );
      })}

      {L.nodes.map((n) => {
        const m = n.ref?.module ? mods.get(n.ref.module) : undefined;
        const c = n.ref?.core ? cores.get(n.id) : undefined;
        return (
          <NodeCard key={n.id} n={n} m={m} c={c} dim={dimNode(n.id)} selected={f?.id === n.id} elapsed={props.elapsed}
            color={m ? props.colorOf(m) : undefined} onSelect={props.onSelect} onHover={props.onHover} />
        );
      })}

      {physical && L.nodes.flatMap((n) => n.anchors.map((a) => {
        const text = a.side === "passthrough" ? short(a.network) : tabText(n, a.network);
        const w = tabW(text);
        const x = a.side === "passthrough" ? a.x - w / 2 : a.x;
        return (
          <g key={`${n.id}-${a.network}`} class={`tab tab-${short(a.network)} ${dimNode(n.id) ? "dim" : ""}`}>
            <rect x={x} y={a.y - 7} width={w} height={14} rx="7" />
            <text x={x + w / 2} y={a.y + 3.4} text-anchor="middle">{text}</text>
            <title>{`${n.id}: anchor on ${a.network}${a.side === "passthrough" ? " (reached by a line that crosses the band in between without attaching)" : ""}`}</title>
          </g>
        );
      }))}
    </g>
  );
}

function HatchMark(props: { h: Hatch; dim: boolean }) {
  const { h } = props;
  const mid = (h.y0 + h.y1) / 2;
  return (
    <g class={`hatch ${props.dim ? "dim" : ""}`}>
      <rect x={h.x - 6} y={h.y0} width={12} height={h.y1 - h.y0} fill="url(#qsp-hatch)" class="hatch-box" />
      <text x={h.x + 10} y={mid + 3} class="hatch-label">{`crosses ${short(h.network)} · no attachment`}</text>
    </g>
  );
}

const STATUS_COLOR = { good: "var(--good)", warning: "var(--warning)", critical: "var(--critical)", pending: "var(--ink2)" };

function Ring(props: { x: number; y: number; remaining: number; ttl: number }) {
  const r = 8, c = 2 * Math.PI * r;
  const frac = Math.max(0, Math.min(1, props.remaining / props.ttl));
  return (
    <g class="ring">
      <circle cx={props.x} cy={props.y} r={r} class="ring-track" />
      <circle cx={props.x} cy={props.y} r={r} class={`ring-fill ${frac < 1 / 3 ? "late" : ""}`}
        stroke-dasharray={`${(frac * c).toFixed(2)} ${c.toFixed(2)}`} transform={`rotate(-90 ${props.x} ${props.y})`} />
      <title>{`lease TTL ${props.remaining.toFixed(1)} s of ${props.ttl} s`}</title>
    </g>
  );
}

function NodeCard(props: {
  n: LaidNode; m?: TopoModule; c?: CoreNode; dim: boolean; selected: boolean; elapsed: number; color?: string;
  onSelect: (id: string | null) => void; onHover: (id: string | null, ev?: MouseEvent) => void;
}) {
  const { n, m, c } = props;
  const external = n.accent === "external";
  const cap = n.accent === "capability";
  const status: Status | null = m ? moduleStatus(m) : c ? coreStatus(c) : null;
  const max = m ? (props.color ? 18 : 20) : 26; // module cards carry the TTL ring top right
  const label = n.label.length > max ? `${n.label.slice(0, max - 1)}…` : n.label;
  const kind = m ? m.kind : n.ref?.core ? "core" : "";
  const select = () => props.onSelect(external ? null : n.id);
  return (
    <g class={`node node-${n.accent} ${props.dim ? "dim" : ""} ${props.selected ? "selected" : ""}`}
      style={{ transform: `translate(${n.x}px, ${n.y}px)` }} tabIndex={external ? -1 : 0} role="button"
      aria-label={`${n.label}${status ? `, ${status.text}` : ""}`}
      onClick={(e) => { e.stopPropagation(); select(); }}
      onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); } }}
      onMouseMove={(e) => props.onHover(n.id, e)} onMouseLeave={() => props.onHover(null)}>
      <rect width={n.w} height={n.h} rx={cap ? n.h / 2 : 10} class="node-box" />
      {!external && !cap && <rect x={0} y={10} width={4} height={n.h - 20} rx="2" class={`accent accent-${n.accent}`} />}
      {cap ? (
        <>
          <text x={16} y={17} class="node-label cap-label">{n.label}</text>
          <text x={16} y={31} class="node-sub">{n.sub}</text>
        </>
      ) : (
        <>
          {props.color && <circle cx={18} cy={18} r={4} style={{ fill: props.color }} />}
          <text x={props.color ? 28 : 14} y={22} class="node-label">{external ? `◌ ${label}` : label}</text>
          <text x={14} y={38} class="node-sub">{m ? kind : n.sub}</text>
          {m && (
            <g class="version">
              <rect x={n.w - 62} y={28} width={50} height={14} rx="7" />
              <text x={n.w - 37} y={38.4} text-anchor="middle">v{m.version}</text>
            </g>
          )}
          {status && (
            <g>
              <circle cx={18} cy={55} r={4} style={{ fill: STATUS_COLOR[status.level] }} />
              <text x={27} y={58.5} class="node-status">{status.icon} {status.text}</text>
            </g>
          )}
          {m && <Ring x={n.w - 18} y={18} remaining={Math.max(0, m.ttl_remaining - props.elapsed)} ttl={m.ttl_seconds} />}
        </>
      )}
    </g>
  );
}
