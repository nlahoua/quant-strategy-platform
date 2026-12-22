// Development-only preview of the map without a running platform: `npm run dev`, then /#map?demo=m2 or
// ?demo=full. Turns a reference topology (fixtures.ts) into a /v1/topology answer with plausible live values.
// Never part of a production build (imported dynamically behind import.meta.env.DEV) and never used by tests
// of live behaviour: G11 is verified against the real platform by scripts/verify_m2_5.py.

import type { Topology } from "../api";
import { CORE_ONLY, FULL_BUILD, M2_STATE } from "./fixtures";
import type { TopoInput } from "./model";

const EGRESS_HOSTS: Record<string, string[]> = {
  binance: ["data-api.binance.vision", "api.binance.com", "fapi.binance.com"],
  yahoo: ["query1.finance.yahoo.com"],
  "kenneth-french": ["mba.tuck.dartmouth.edu"],
  fred: ["api.stlouisfed.org", "home.treasury.gov"],
  wikipedia: ["en.wikipedia.org", "wikimedia.org"],
};

export function demoTopology(name: string): Topology {
  const t: TopoInput = name === "full" ? FULL_BUILD : name === "core" ? CORE_ONLY : M2_STATE;
  const started = Date.now() - 20 * 60_000;
  return {
    generated_at: new Date().toISOString(),
    lease_ttl_seconds: 15,
    zones: [],
    core: t.core.map((c) => ({ ...c, detail: `${c.component} (demo)`, status: "healthy", checked_at: new Date().toISOString(),
      listeners: c.component === "control-plane" ? [
        { network: "qsp_compute", address: "10.230.10.11:8000", scope: "full" },
        { network: "qsp_ingest", address: "10.230.20.11:8000", scope: "lease", paths: ["/v1/register", "/v1/heartbeat", "/v1/unregister", "/health"] },
      ] : undefined })),
    modules: t.modules.map((m, i) => {
      const egress = m.topology.networks.includes("qsp_egress");
      const zone = m.kind === "source" ? "qsp_ingest" : "qsp_compute";
      return {
        ...m,
        ui: { label: m.ui.label, color: "" },
        contract: "1.2",
        description: `${m.kind} module (demo topology)`,
        ttl_seconds: 15,
        ttl_remaining: 15 - ((i * 1.7) % 9),
        heartbeats: 240 + i * 3,
        address: `http://qsp-${m.module_id}:8080`,
        registered_at: new Date(started).toISOString(),
        topology: {
          declared: true,
          compose_project: `qsp-mod-${m.module_id}`,
          networks: m.topology.networks,
          containers: m.topology.containers,
          upstream: [],
          downstream: [],
          expected_zone: zone,
          observed_zone: zone,
          source_ip: zone === "qsp_ingest" ? `10.230.20.${30 + i}` : `10.230.10.${30 + i}`,
          zone_ok: true,
          egress: egress ? { allow: EGRESS_HOSTS[m.module_id] ?? ["api.example.org"], enforced_by: "sdk" } : null,
        },
        isolation: { status: "green", checked_at: new Date().toISOString(), results: [] },
        conformance: { status: "passed" },
      };
    }),
    flows: [],
    shadow: { checked_at: null, containers: [] },
    summary: { modules: t.modules.length, zone_mismatches: 0, probe_violations: 0, conformance_failures: 0, shadow_containers: 0 },
  };
}
