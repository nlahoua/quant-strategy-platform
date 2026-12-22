// Network map v2 (PLAN 3.17) – step 3: the layout contract as code.
//
// `checkLayout` returns every violated rule. The property test runs it over hundreds of random topologies;
// the map runs it in development builds and logs what it finds. Rules:
//   overlap        node boxes never overlap (also sandboxes)
//   spacing        nodes keep ≥ 28 px from each other
//   gutter         no node and no edge point enters the 180 px label gutter
//   orthogonal     every edge segment is horizontal or vertical
//   edge-node      no edge passes through a node that is not one of its endpoints, and keeps ≥ 20 px from it
//   anchors        a node has exactly one anchor per attached network, each inside that network's band
//   straddle       a node straddles a boundary iff it is attached to exactly the two adjacent networks
//   bands          bands are ordered, contiguous and at least BAND_MIN − 1 px tall

import { BANDS, type BandId } from "./model";
import { BAND_MIN, PAD, type Box, type MapLayout, type Point } from "./layout";

export const MIN_NODE_SPACING = 28;
export const MIN_EDGE_NODE = 20;

export type Rule = "overlap" | "spacing" | "gutter" | "orthogonal" | "edge-node" | "anchors" | "straddle" | "bands";
export interface Violation { rule: Rule; detail: string }

const EPS = 0.5;

function gap(a: Box, b: Box): { dx: number; dy: number } {
  const dx = Math.max(b.x - (a.x + a.w), a.x - (b.x + b.w));
  const dy = Math.max(b.y - (a.y + a.h), a.y - (b.y + b.h));
  return { dx, dy };
}

/** Distance between an axis-parallel segment and a box (0 if they touch or intersect). */
function segBoxDistance(p: Point, q: Point, b: Box): number {
  const x0 = Math.min(p.x, q.x), x1 = Math.max(p.x, q.x), y0 = Math.min(p.y, q.y), y1 = Math.max(p.y, q.y);
  const dx = Math.max(b.x - x1, x0 - (b.x + b.w), 0);
  const dy = Math.max(b.y - y1, y0 - (b.y + b.h), 0);
  return Math.hypot(dx, dy);
}

export function checkLayout(L: MapLayout): Violation[] {
  const v: Violation[] = [];
  const boxes: (Box & { id: string })[] = [...L.nodes, ...L.sandboxes];

  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      const { dx, dy } = gap(a, b);
      if (dx < -EPS && dy < -EPS) v.push({ rule: "overlap", detail: `${a.id} × ${b.id}` });
      else if (Math.max(dx, dy) < MIN_NODE_SPACING - EPS)
        v.push({ rule: "spacing", detail: `${a.id} – ${b.id}: ${Math.max(dx, dy).toFixed(1)} px` });
    }
  }

  for (const n of L.nodes) {
    if (n.x < -EPS || n.x + n.w > L.areaRight + EPS) v.push({ rule: "gutter", detail: `node ${n.id}` });
  }
  for (const e of L.edges) {
    if (e.points.length < 2) {
      v.push({ rule: "edge-node", detail: `edge ${e.id} has no route` });
      continue;
    }
    for (const p of e.points) {
      if (p.x > L.areaRight + EPS) {
        v.push({ rule: "gutter", detail: `edge ${e.id} at x=${p.x.toFixed(1)}` });
        break;
      }
    }
    for (let i = 1; i < e.points.length; i++) {
      const p = e.points[i - 1], q = e.points[i];
      if (Math.abs(p.x - q.x) > EPS && Math.abs(p.y - q.y) > EPS) {
        v.push({ rule: "orthogonal", detail: `edge ${e.id} segment ${i}` });
      }
      for (const n of L.nodes) {
        if (n.id === e.from || n.id === e.to) continue;
        const d = segBoxDistance(p, q, n);
        if (d < MIN_EDGE_NODE - EPS) {
          v.push({ rule: "edge-node", detail: `edge ${e.id} ${d <= EPS ? "through" : `${d.toFixed(1)} px from`} ${n.id}` });
        }
      }
    }
  }
  if (L.view !== "physical") return v;

  // bands
  const band = new Map<BandId, { y0: number; y1: number }>(L.bands.map((b) => [b.id, b]));
  BANDS.forEach((id, i) => {
    const b = band.get(id);
    if (!b || !(b.y1 - b.y0 >= BAND_MIN - 1)) v.push({ rule: "bands", detail: `${id} too small or missing` });
    const next = band.get(BANDS[i + 1]);
    if (b && next && Math.abs(b.y1 - next.y0) > EPS) v.push({ rule: "bands", detail: `${id}/${BANDS[i + 1]} not contiguous` });
  });
  const inside = (y: number, id: BandId) => {
    const b = band.get(id);
    return !!b && y > b.y0 + EPS && y < b.y1 - EPS;
  };

  for (const n of L.nodes) {
    // anchors = networks
    const nets = [...n.networks].sort().join(",");
    const anchored = n.anchors.map((a) => a.network).sort().join(",");
    if (nets !== anchored) v.push({ rule: "anchors", detail: `${n.id}: networks [${nets}] anchors [${anchored}]` });
    for (const a of n.anchors) {
      if (!inside(a.y, a.network)) v.push({ rule: "anchors", detail: `${n.id}: ${a.network} anchor outside its band` });
    }
    // straddle rule
    const cy = n.y + n.h / 2;
    const lines = L.bands.slice(1).map((b) => b.y0);
    const onLine = lines.findIndex((y) => Math.abs(y - cy) <= EPS);
    if (n.home === null && n.networks.length === 2) {
      const [up, low] = [...n.networks].sort((a, b) => BANDS.indexOf(a) - BANDS.indexOf(b));
      const expected = BANDS.indexOf(low) - 1; // line index between `up` and `low`
      if (BANDS.indexOf(low) - BANDS.indexOf(up) !== 1 || onLine !== expected) {
        v.push({ rule: "straddle", detail: `${n.id} should sit on the ${up}/${low} line` });
      }
    } else {
      const homeBand: BandId = n.home ?? (n.row === "internet" ? "internet" : "qsp_edge");
      const b = band.get(homeBand);
      if (!b || n.y < b.y0 + PAD - 1 || n.y + n.h > b.y1 - PAD + 1) {
        v.push({ rule: "straddle", detail: `${n.id} must lie inside ${homeBand} with ${PAD} px padding` });
      }
    }
  }
  for (const s of L.sandboxes) {
    const e = L.enclave;
    if (!e || s.x < e.x || s.x + s.w > e.x + e.w || s.y < e.y || s.y + s.h > e.y + e.h) {
      v.push({ rule: "straddle", detail: `sandbox ${s.id} outside the no-network enclave` });
    }
    if (s.x < L.areaRight + L.gutter) v.push({ rule: "gutter", detail: `sandbox ${s.id} in the gutter` });
  }
  return v;
}
