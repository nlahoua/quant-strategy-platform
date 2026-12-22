// Focus: clicking a node keeps its upstream and downstream visible and dims everything else to 15 %.
// Physical view: lineage follows capabilities (who provides what the module reads, who reads what it
// provides), plus the core hops that carry it – not every source behind the data-hub.
// Logical view: the transitive closure in the capability DAG.

import type { MapGraph } from "./model";

export interface Focus { id: string; nodes: Set<string>; edges: Set<string> }

function closure(g: MapGraph, start: string, forward: boolean): Set<string> {
  const seen = new Set<string>([start]);
  const queue = [start];
  while (queue.length) {
    const cur = queue.shift()!;
    for (const e of g.edges) {
      const [a, b] = forward ? [e.from, e.to] : [e.to, e.from];
      if (a === cur && !seen.has(b)) {
        seen.add(b);
        queue.push(b);
      }
    }
  }
  return seen;
}

export function focusOf(g: MapGraph, logical: MapGraph, id: string): Focus {
  if (g.view === "logical") {
    const nodes = new Set([...closure(g, id, true), ...closure(g, id, false)]);
    return { id, nodes, edges: new Set(g.edges.filter((e) => nodes.has(e.from) && nodes.has(e.to)).map((e) => e.id)) };
  }
  const isModule = logical.nodes.some((n) => n.id === id);
  if (!isModule) {
    // core or external node: its direct connections
    const edges = g.edges.filter((e) => e.from === id || e.to === id);
    return { id, nodes: new Set([id, ...edges.flatMap((e) => [e.from, e.to])]), edges: new Set(edges.map((e) => e.id)) };
  }
  const lineage = new Set([...closure(logical, id, true), ...closure(logical, id, false)].filter((x) => !x.startsWith("cap:")));
  const edges = g.edges.filter((e) => {
    const mod = lineage.has(e.from) ? e.from : lineage.has(e.to) ? e.to : null;
    return mod !== null;
  });
  const nodes = new Set([...lineage, ...edges.flatMap((e) => [e.from, e.to])]);
  return { id, nodes, edges: new Set(edges.map((e) => e.id)) };
}
