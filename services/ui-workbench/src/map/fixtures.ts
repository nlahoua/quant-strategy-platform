// Reference and random topologies for the layout tests (and the dev preview). Contract-valid by construction:
// sources join ingest (+ egress when online), rnd joins compute (+ egress, optional network-less sandbox),
// every other kind joins compute only. Core = the four platform containers of deploy/core.

import type { TopoInput } from "./model";

type Mod = TopoInput["modules"][number];

export const CORE: TopoInput["core"] = [
  { name: "qsp-gateway", component: "gateway", networks: ["qsp_edge", "qsp_compute"] },
  { name: "qsp-control-plane", component: "control-plane", networks: ["qsp_compute", "qsp_ingest"] },
  { name: "qsp-data-hub", component: "data-hub", networks: ["qsp_compute", "qsp_ingest"] },
  { name: "qsp-ui-workbench", component: "ui-workbench", networks: ["qsp_compute"] },
];

export function mod(
  id: string, kind: string, networks: string[], req: string[] = [], prov: string[] = [], sandbox = false,
): Mod {
  const containers = [{ name: `qsp-${id}`, role: "main", networks }];
  if (sandbox) containers.push({ name: `qsp-${id}-sandbox`, role: "sandbox", networks: [] });
  return { module_id: id, kind, version: "0.1.0", ui: { label: id }, capabilities_required: req,
    capabilities_provided: prov, topology: { networks, containers } };
}

const ONLINE = ["qsp_ingest", "qsp_egress"];
const C = ["qsp_compute"];

export const CORE_ONLY: TopoInput = { core: CORE, modules: [] };

/** M2 as verified: simulator, five online sources, two demo strategies, observability. */
export const M2_STATE: TopoInput = {
  core: CORE,
  modules: [
    mod("simulator", "source", ["qsp_ingest"], [], ["crypto.spot.ohlcv", "crypto.perp.funding", "macro.us.rates"]),
    mod("binance", "source", ONLINE, [], ["crypto.spot.ohlcv", "crypto.perp.funding"]),
    mod("yahoo", "source", ONLINE, [], ["equities.us.ohlcv"]),
    mod("kenneth-french", "source", ONLINE, [], ["factors.ff5.daily"]),
    mod("fred", "source", ONLINE, [], ["macro.us.rates"]),
    mod("wikipedia", "source", ONLINE, [], ["universe.sp500.members", "attention.wikipedia.pageviews"]),
    mod("strat-garch-breakout", "strategy", C, ["crypto.spot.ohlcv"], ["strategy.returns"]),
    mod("strat-trend-carry", "strategy", C, ["crypto.spot.ohlcv", "crypto.perp.funding", "macro.us.rates"],
      ["strategy.returns"]),
    mod("grafana-observability", "observability", C),
  ],
};

/** The planned full build-out (M12): every kind, a non-adjacent rnd module with its sandbox. */
export const FULL_BUILD: TopoInput = {
  core: CORE,
  modules: [
    ...M2_STATE.modules,
    mod("ecb", "source", ONLINE, [], ["fx.eur.reference"]),
    mod("etf-holdings", "source", ONLINE, [], ["etf.holdings"]),
    mod("news-flow", "source", ONLINE, [], ["market.news.events"]),
    mod("universe-selector", "universe", C, ["etf.holdings", "equities.us.ohlcv"], ["universe.members"]),
    mod("strat-kmeans-sp500", "strategy", C, ["equities.us.ohlcv", "universe.members"], ["strategy.returns"]),
    mod("strat-wiki-attention", "strategy", C, ["attention.wikipedia.pageviews"], ["strategy.returns"]),
    mod("strategy-allocator", "allocator", C, ["strategy.returns"], ["portfolio.target_weights"]),
    mod("portfolio-optimizer", "allocator", C, ["portfolio.target_weights", "fx.eur.reference"],
      ["portfolio.approved_orders"]),
    mod("risk-gatekeeper", "risk_gatekeeper", C, ["portfolio.approved_orders"]),
    mod("rnd-alpha-lab", "rnd", ["qsp_compute", "qsp_egress"], ["crypto.spot.ohlcv"], ["strategy.returns"], true),
  ],
};

// ---- random topologies (seeded, reproducible) -------------------------------------------------------------

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const CAPS = ["cap.a", "cap.b", "cap.c", "cap.d", "cap.e", "cap.f", "cap.g", "cap.h"];
const KINDS = ["source", "source", "source", "strategy", "strategy", "strategy", "allocator", "risk_gatekeeper", "rnd",
  "universe", "observability"];

export function randomTopology(seed: number, maxModules = 40): TopoInput {
  const r = mulberry32(seed);
  const pick = <T>(xs: T[]) => xs[Math.floor(r() * xs.length)];
  const n = 1 + Math.floor(r() * maxModules);
  const modules: Mod[] = [];
  for (let i = 0; i < n; i++) {
    const kind = pick(KINDS);
    const id = `${kind.replace("_", "-").slice(0, 6)}-${i}`;
    const some = (k: number) => [...new Set(Array.from({ length: k }, () => pick(CAPS)))];
    if (kind === "source") modules.push(mod(id, kind, r() < 0.7 ? ONLINE : ["qsp_ingest"], [], some(1 + Math.floor(r() * 3))));
    else if (kind === "rnd") {
      modules.push(mod(id, kind, r() < 0.6 ? ["qsp_compute", "qsp_egress"] : C, some(1), ["strategy.returns"], r() < 0.6));
    } else if (kind === "observability") modules.push(mod(id, kind, C));
    else if (kind === "allocator" || kind === "risk_gatekeeper") modules.push(mod(id, kind, C, ["strategy.returns"]));
    else modules.push(mod(id, kind, C, some(1 + Math.floor(r() * 3)), kind === "strategy" ? ["strategy.returns"] : some(1)));
  }
  return { core: CORE, modules };
}
