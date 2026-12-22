// On-demand ELK.js layout worker scaling benchmark (M11 Tier 4).
// Skipped during regular `npm test`; invoked by `scripts/run_benchmarks.py` with QSP_ELK_BENCH=1.

import ELK from "elkjs/lib/elk.bundled.js";
import { describe, expect, it } from "vitest";
import { checkLayout } from "./check";
import { randomTopology } from "./fixtures";
import { computeLayout } from "./layout";
import { buildLogical, buildPhysical, type TopoInput } from "./model";

const env = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env ?? {};
const ENABLED = env.QSP_ELK_BENCH === "1";

function sizedTopology(targetModules: number, seed: number): TopoInput {
  const base = randomTopology(seed);
  if (base.modules.length === targetModules) return base;
  const mods = [...base.modules];
  let idx = 0;
  while (mods.length < targetModules) {
    const src = base.modules[idx % base.modules.length];
    const id = `bench-mod-${mods.length}`;
    mods.push({
      ...structuredClone(src),
      module_id: id,
      topology: {
        ...structuredClone(src.topology),
        containers: [{ name: `qsp-${id}`, role: "main", networks: [...src.topology.networks] }],
      },
    });
    idx++;
  }
  return { ...base, modules: mods.slice(0, targetModules) };
}

describe("M11 ELK.js layout scaling benchmark", () => {
  it.skipIf(!ENABLED)("measures physical & logical layout timings for 4, 9, 16, 25, 40 modules", { timeout: 120_000 }, async () => {
    const elk = new ELK();
    const sizes = [4, 9, 16, 25, 40];
    const results: Array<{
      modules: number;
      physical_ms: number;
      logical_ms: number;
      physical_violations: number;
      logical_violations: number;
      deterministic: boolean;
    }> = [];
    for (const n of sizes) {
      const topo = sizedTopology(n, 20261220 + n);
      const pGraph = buildPhysical(topo);
      const lGraph = buildLogical(topo);
      // Warm up
      await computeLayout(elk, pGraph);
      const t0 = performance.now();
      const p1 = await computeLayout(elk, pGraph);
      const physicalMs = performance.now() - t0;
      const p2 = await computeLayout(elk, buildPhysical(structuredClone(topo)));
      const t1 = performance.now();
      const l1 = await computeLayout(elk, lGraph);
      const logicalMs = performance.now() - t1;
      const det = JSON.stringify(p1.nodes.map((x) => [x.id, x.x, x.y])) === JSON.stringify(p2.nodes.map((x) => [x.id, x.x, x.y]));
      results.push({
        modules: n,
        physical_ms: Math.round(physicalMs * 100) / 100,
        logical_ms: Math.round(logicalMs * 100) / 100,
        physical_violations: checkLayout(p1).length,
        logical_violations: checkLayout(l1).length,
        deterministic: det,
      });
    }
    expect(results.every((r) => r.deterministic && r.physical_violations === 0 && r.logical_violations === 0)).toBe(true);
    console.log(`ELK_BENCH_JSON:${JSON.stringify(results)}`);
  });
});
