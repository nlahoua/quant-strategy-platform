// Layout contract of the network map v2 (PLAN 3.17, G11), run with ELK in Node.
//   QSP_LAYOUT_RUNS=500 (default) random topologies with 1–40 modules → zero violations of every rule
//   three reference topologies → coordinate snapshots (a layout change is a reviewed diff, never an accident)
//   determinism: the same input gives the same coordinates

import ELK from "elkjs/lib/elk.bundled.js";
import { describe, expect, it } from "vitest";
import { checkLayout } from "./check";
import { CORE_ONLY, FULL_BUILD, M2_STATE, randomTopology } from "./fixtures";
import { computeLayout, type MapLayout } from "./layout";
import { buildLogical, buildPhysical, type TopoInput } from "./model";

const elk = new ELK();
const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const RUNS = Number(env.QSP_LAYOUT_RUNS ?? 500);
const SEED = Number(env.QSP_LAYOUT_SEED ?? 20261220);

const r1 = (x: number) => Math.round(x * 10) / 10;

function snapshot(L: MapLayout) {
  return {
    size: [r1(L.width), r1(L.height), r1(L.areaRight)],
    bands: L.bands.map((b) => `${b.id} ${r1(b.y0)}–${r1(b.y1)}`),
    nodes: L.nodes.map((n) => `${n.id} ${r1(n.x)},${r1(n.y)} ${n.w}×${n.h} [${n.anchors.map((a) => `${a.network}@${a.side}`).join(" ")}]`),
    edges: L.edges.map((e) => `${e.id} ${e.points.map((p) => `${r1(p.x)},${r1(p.y)}`).join(" ")}`),
    hatches: L.hatches.map((h) => `${h.edge} ${h.network} x=${r1(h.x)} ${r1(h.y0)}–${r1(h.y1)}`),
    sandboxes: L.sandboxes.map((s) => `${s.id} ${r1(s.x)},${r1(s.y)}`),
  };
}

describe("reference topologies", () => {
  const refs: [string, TopoInput][] = [["core only", CORE_ONLY], ["M2 state", M2_STATE], ["full build-out", FULL_BUILD]];
  for (const [name, topo] of refs) {
    it(`${name}: physical view satisfies every rule and matches its snapshot`, async () => {
      const L = await computeLayout(elk, buildPhysical(topo));
      expect(checkLayout(L)).toEqual([]);
      expect(snapshot(L)).toMatchSnapshot();
    });
    it(`${name}: logical view has no overlaps and no edge through a node`, async () => {
      const L = await computeLayout(elk, buildLogical(topo));
      expect(checkLayout(L)).toEqual([]);
    });
  }

  it("dual-homing: boundary nodes straddle their line, rnd crosses ingest without attaching", async () => {
    const L = await computeLayout(elk, buildPhysical(FULL_BUILD));
    const line = (id: string) => L.bands.find((b) => b.id === id)!.y0;
    const center = (id: string) => { const n = L.nodes.find((x) => x.id === id)!; return n.y + n.h / 2; };
    expect(center("binance")).toBeCloseTo(line("qsp_ingest"));
    expect(center("qsp-data-hub")).toBeCloseTo(line("qsp_compute"));
    expect(center("qsp-control-plane")).toBeCloseTo(line("qsp_compute"));
    expect(center("qsp-gateway")).toBeCloseTo(line("qsp_edge"));
    const rnd = L.nodes.find((n) => n.id === "rnd-alpha-lab")!;
    expect(rnd.anchors.map((a) => `${a.network}:${a.side}`).sort()).toEqual(["qsp_compute:top", "qsp_egress:passthrough"]);
    expect(L.hatches.some((h) => h.edge === "rnd-alpha-lab>internet" && h.network === "qsp_ingest")).toBe(true);
    expect(L.sandboxes.map((s) => s.id)).toEqual(["qsp-rnd-alpha-lab-sandbox"]);
  });

  it("is deterministic", async () => {
    const a = await computeLayout(elk, buildPhysical(FULL_BUILD));
    const b = await computeLayout(elk, buildPhysical(structuredClone(FULL_BUILD)));
    expect(snapshot(b)).toEqual(snapshot(a));
  });
});

describe(`property: ${RUNS} random topologies (seed ${SEED})`, () => {
  it("never violates a layout rule", { timeout: 600_000 }, async () => {
    const failures: string[] = [];
    let maxModules = 0;
    for (let i = 0; i < RUNS; i++) {
      const seed = SEED + i;
      const topo = randomTopology(seed);
      maxModules = Math.max(maxModules, topo.modules.length);
      for (const g of [buildPhysical(topo), buildLogical(topo)]) {
        let violations;
        try {
          violations = checkLayout(await computeLayout(elk, g));
        } catch (err) {
          violations = [{ rule: "exception", detail: String(err) }];
        }
        if (violations.length) {
          failures.push(`seed ${seed} (${topo.modules.length} modules, ${g.view}): ${violations.slice(0, 3).map((v) => `${v.rule}: ${v.detail}`).join("; ")}`);
        }
      }
    }
    expect(failures.slice(0, 10)).toEqual([]);
    expect(maxModules).toBeGreaterThan(RUNS >= 100 ? 35 : 0);
  });
});

describe("the checker catches broken layouts (a green property test must mean something)", () => {
  const mutations: [string, (L: MapLayout) => void, string][] = [
    ["node in the gutter", (L) => { L.nodes.find((n) => n.id === "binance")!.x = L.areaRight - 50; }, "gutter"],
    ["overlapping nodes", (L) => {
      const [a, b] = [L.nodes.find((n) => n.id === "fred")!, L.nodes.find((n) => n.id === "yahoo")!];
      b.x = a.x + 10;
    }, "overlap"],
    ["spacing below 28 px", (L) => {
      const [a, b] = [L.nodes.find((n) => n.id === "fred")!, L.nodes.find((n) => n.id === "yahoo")!];
      b.x = a.x + a.w + 12;
    }, "spacing"],
    ["boundary node off its line", (L) => { L.nodes.find((n) => n.id === "qsp-data-hub")!.y += 30; }, "straddle"],
    ["single-homed node on a line", (L) => {
      const s = L.nodes.find((n) => n.id === "simulator")!;
      s.y = L.bands.find((b) => b.id === "qsp_compute")!.y0 - s.h / 2;
    }, "straddle"],
    ["missing anchor", (L) => { L.nodes.find((n) => n.id === "binance")!.anchors.pop(); }, "anchors"],
    ["diagonal segment", (L) => { L.edges[0].points[1].x += 13; }, "orthogonal"],
    ["edge through a node", (L) => {
      const n = L.nodes.find((x) => x.id === "simulator")!;
      L.edges.find((e) => e.id === "browser>gw")!.points = [{ x: n.x - 40, y: n.y + 30 }, { x: n.x + n.w + 40, y: n.y + 30 }];
    }, "edge-node"],
  ];
  for (const [name, mutate, rule] of mutations) {
    it(name, async () => {
      const L = await computeLayout(elk, buildPhysical(M2_STATE));
      mutate(L);
      expect(checkLayout(L).map((v) => v.rule)).toContain(rule);
    });
  }
});
