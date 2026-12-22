// Live layout check for scripts/verify_m2_5.py: QSP_TOPOLOGY_JSON=<file with a /v1/topology answer> npm test.
// Skipped without the variable (CI and the normal `npm test` run the synthetic property test instead).

import ELK from "elkjs/lib/elk.bundled.js";
import { describe, expect, it } from "vitest";
import { checkLayout } from "./check";
import { computeLayout } from "./layout";
import { buildLogical, buildPhysical, type TopoInput } from "./model";

const file = (globalThis as { process?: { env: Record<string, string | undefined> } }).process?.env.QSP_TOPOLOGY_JSON;

describe.skipIf(!file)("live topology from the running platform", () => {
  it("lays out every registered module without a rule violation, deterministically", async () => {
    const fsName = "node:fs"; // a variable specifier keeps @types/node out of the browser typecheck
    const fs = (await import(/* @vite-ignore */ fsName)) as {
      readFileSync: (p: string, e: string) => string;
      writeFileSync: (p: string, d: string) => void;
    };
    const topo = JSON.parse(fs.readFileSync(file!, "utf-8")) as TopoInput;
    const elk = new ELK();
    const report: Record<string, unknown> = { modules: topo.modules.length };
    for (const g of [buildPhysical(topo), buildLogical(topo)]) {
      const t0 = performance.now();
      const a = await computeLayout(elk, g);
      report[`${g.view}_ms`] = Math.round(performance.now() - t0);
      const b = await computeLayout(elk, g);
      expect(checkLayout(a)).toEqual([]);
      expect(JSON.stringify(b)).toEqual(JSON.stringify(a));
      for (const m of topo.modules) expect(a.nodes.some((n) => n.id === m.module_id)).toBe(true);
      if (g.view === "physical") {
        report.straddling = a.nodes.filter((n) => n.home === null && n.networks.length === 2).map((n) => n.id).sort();
        report.size = [a.width, a.height];
      }
    }
    fs.writeFileSync(`${file}.report.json`, JSON.stringify(report));
  });
});
