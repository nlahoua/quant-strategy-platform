// Data Health & R&D Alpha Lab tab (lazy-loaded on #/data).

import { useCallback, useEffect, useRef, useState } from "preact/hooks";
import {
  api,
  getAdminToken,
  type DataHealthResponse,
  type DataQualityDoc,
  type LiveReconciliationDoc,
  type Module,
  type MutationCampaignDoc,
  type MutationEntryDoc,
  type PlatformState,
  type QuarantineResponse,
  type RndStagedCandidate,
  type RndSummaryResponse,
} from "./api";
import { ProvenanceBadge } from "./panels";
import type { StageScene } from "./stage3d";
import type { Theme } from "./theme";

function adminHeaders(): Record<string, string> {
  const tok = getAdminToken();
  return tok ? { Authorization: `Bearer ${tok}` } : {};
}

interface CatalogSeed {
  seed_id: string;
  title: string;
  kind?: string;
  generation?: number;
  archetype?: string;
  formula_summary?: string;
  in_sample_sharpe?: number | null;
  in_sample_dsr?: number | null;
  breakeven_bps?: number | null;
  ann_turnover?: number | null;
}

interface CatalogEntry {
  catalog_id: string;
  seed_id?: string;
  experiment_id?: string;
  attempt?: number;
  candidate_id?: string;
  title?: string;
  outcome: string;
  reason?: string;
  status: string;
  staged_module_id?: string;
  generation: number;
  root_parent_id?: string;
  evolution_mode: string;
  parent_ids: string[];
  operator_chain?: string[];
  hypothesis?: string;
  code?: string;
  code_sha256?: string;
  parent_diff?: string;
  llm_model?: string;
  in_sample_sharpe?: number | null;
  in_sample_dsr?: number | null;
  breakeven_bps?: number | null;
  ann_turnover?: number | null;
  max_drawdown?: number | null;
  max_corr_existing?: number | null;
  most_correlated_id?: string;
  delta_sharpe?: number | null;
  delta_dsr?: number | null;
  delta_breakeven_bps?: number | null;
  delta_turnover?: number | null;
  cumulative_trials_n?: number;
  equity_t?: number[];
  equity_v?: number[];
  parent_equity_v?: number[];
  operator_id?: string;
  operator_badge?: string;
  classification?: string;
  classification_reason?: string;
  delta_params?: number;
  turnover_saved_pct?: number | null;
  corr_parent?: number | null;
  max_corr_others?: number | null;
  ff5_alpha_t?: number | null;
  alloc_delta_sr?: number | null;
  perturbation_max_diff?: number | null;
  asset_class?: string;
  asset_universe?: string;
  matched_assets_count?: number;
  matched_assets_sample?: string[];
  parent_metrics?: {
    gross_sharpe?: number | null;
    net_sharpe?: number | null;
    after_tax_sharpe?: number | null;
    net_cagr?: number | null;
    after_tax_cagr?: number | null;
    max_drawdown?: number | null;
    ann_turnover?: number | null;
  };
  mutant_metrics?: {
    gross_sharpe?: number | null;
    net_sharpe?: number | null;
    after_tax_sharpe?: number | null;
    net_cagr?: number | null;
    after_tax_cagr?: number | null;
    max_drawdown?: number | null;
    ann_turnover?: number | null;
  };
  plateau?: { passed?: boolean; plateau_stability_score?: number; reason?: string };
}

interface CatalogResponse {
  train_cutoff_as_of: string | null;
  cumulative_trials_n: number;
  catalog_ram_overhead_mib: number;
  active_promoted_count: number;
  entries: CatalogEntry[];
  seeds: CatalogSeed[];
}

const FUNNEL_ORDER: { key: string; label: string; tone: string }[] = [
  { key: "rejected_ast", label: "AST Rejected", tone: "red" },
  { key: "rejected_sandbox", label: "Sandbox Rejected", tone: "red" },
  { key: "timeout", label: "Timeout", tone: "yellow" },
  { key: "lookahead", label: "Look-Ahead Caught", tone: "red" },
  { key: "redundant_clone", label: "Clone Filtered (>0.85)", tone: "yellow" },
  { key: "below_bar", label: "Below DSR / Cost Bar", tone: "grey" },
  { key: "staged", label: "Staged Winner", tone: "green" },
];

export function formatOutcomeTone(outcome: string): string {
  switch (outcome) {
    case "staged": return "green";
    case "timeout":
    case "redundant_clone": return "yellow";
    case "below_bar": return "grey";
    default: return "red";
  }
}

export function fmtDelta(val: number | null | undefined, digits = 2, suffix = ""): string {
  if (val == null || !Number.isFinite(val)) return "–";
  const sign = val > 0 ? "+" : "";
  return `${sign}${val.toFixed(digits)}${suffix}`;
}

export function formatOperatorBadge(opId?: string | null): string {
  switch (opId) {
    case "OP_DSP_FILTER_SWAP": return "DSP Swap";
    case "OP_ORTHOGONAL_DECOMP": return "Residual/MODWT";
    case "OP_REGIME_GATE": return "Regime Gate";
    case "OP_CROSS_SOURCE_ETF_MAP": return "Cross-Source/ETF";
    case "OP_FRICTION_TAX_HYSTERESIS": return "Friction & Tax";
    case "OP_ABLATION_PRUNE": return "Ablation";
    case "OP_CROSSOVER_BLEND": return "Crossover A×B";
    default: return opId ? opId.replace(/^OP_/, "") : "Standard";
  }
}

export function formatClassificationBadge(
  cls?: string | null,
  reason?: string | null,
): { label: string; tone: "green" | "yellow" | "red" | "grey" } {
  if (cls === "CHAMPION_UPGRADE") return { label: "Champion Upgrade", tone: "green" };
  if (cls === "ORTHOGONAL_OFFSPRING") return { label: "Orthogonal Offspring", tone: "green" };
  if (reason === "fragile_peak") return { label: "Rejected: Fragile Peak", tone: "red" };
  if (reason === "below_root_champion") return { label: "Rejected: Below Root", tone: "yellow" };
  if (reason?.includes("clone")) return { label: "Rejected: Clone", tone: "yellow" };
  if (reason === "insufficient_active_obs") return { label: "Rejected: No PIT Data", tone: "grey" };
  return { label: "Rejected: Below Bar", tone: "grey" };
}

export function formatPlateauTone(score?: number | null, passed?: boolean): "green" | "yellow" | "red" | "grey" {
  if (score == null || !Number.isFinite(score)) return "grey";
  if (passed || score >= 0.70) return "green";
  if (score >= 0.55) return "yellow";
  return "red";
}

export function formatReconciliationVerdict(verdict?: string | null): {
  label: string;
  tone: "green" | "yellow" | "red" | "grey";
} {
  switch (verdict) {
    case "CORE_PASSIVE_ANCHOR": return { label: "Passive Anchor", tone: "grey" };
    case "RECOMMENDED_SHADOW_SLEEVE": return { label: "Recommended Shadow", tone: "green" };
    case "TRAILS_PASSIVE_BENCHMARK": return { label: "Trails Benchmark", tone: "red" };
    default: return { label: "Watch", tone: "yellow" };
  }
}

function normInv(p: number): number {
  const x = Math.min(1 - 1e-12, Math.max(1e-12, p));
  const a = [-39.69683028665376, 220.9460984245205, -275.9285104469687, 138.357751867269, -30.66479806614716, 2.506628277459239];
  const b = [-54.47609879822406, 161.5858368580409, -155.6989798598866, 66.80131188771972, -13.28068155288572];
  const c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
  const d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416];
  const plow = 0.02425;
  if (x < plow) {
    const q = Math.sqrt(-2 * Math.log(x));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (x > 1 - plow) {
    const q = Math.sqrt(-2 * Math.log(1 - x));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
      ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  const q = x - 0.5;
  const r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
    (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

export function dsrHurdleSharpe(trialIndex: number, sigmaSr = 0.25, z95 = 1.6448536): number {
  const n = Math.max(2, trialIndex);
  const em = 0.5772156649;
  // Bailey & Lopez de Prado (2014) expected maximum SR under N independent trials.
  const sr0 = sigmaSr * ((1 - em) * normInv(1 - 1 / n) + em * normInv(1 - 1 / (n * Math.E)));
  return Math.max(0, sr0 + z95 * (1 / Math.sqrt(252)));
}

export function formatUniverseBadge(u?: string | null): string {
  switch (u) {
    case "eur_etf_global": return "EUR ETF/Global";
    case "us_equities": return "US Equities";
    case "crypto_24_7": return "Crypto 24/7";
    default: return u ? u.replace(/_/g, " ") : "All Assets";
  }
}

export type LineageFilterMode = "all" | "structural" | "chains";

export interface LineageNodePos {
  id: string;
  label: string;
  gen: number;
  x: number;
  y: number;
  r: number;
  outcome: string;
  dsr: number;
  isSeed: boolean;
  showLabel: boolean;
  chainLabel?: string;
}

export function buildLineageLayout(
  seeds: CatalogSeed[],
  entries: CatalogEntry[],
  width = 700,
  height = 272,
  filterMode: LineageFilterMode = "all",
): { nodes: LineageNodePos[]; edges: { from: string; to: string; crossover: boolean; winner: boolean }[] } {
  const padX = 76;
  const padTop = 48;
  const padBot = 20;

  const entryById = new Map<string, CatalogEntry>();
  for (const e of entries) entryById.set(e.catalog_id, e);

  const isStructuralEntry = (e: CatalogEntry) =>
    Boolean(e.operator_id || e.classification || e.catalog_id.startsWith("M") || e.catalog_id.startsWith("RT-"));

  // Filter entries according to requested view mode, preserving ancestor closure for multi-gen chains.
  let keptEntries: CatalogEntry[];
  if (filterMode === "all") {
    keptEntries = [...entries];
  } else {
    const keepIds = new Set<string>();
    const addAncestors = (eid: string) => {
      const e = entryById.get(eid);
      if (!e) return;
      for (const pid of e.parent_ids ?? []) {
        if (!keepIds.has(pid) && entryById.has(pid)) {
          keepIds.add(pid);
          addAncestors(pid);
        }
      }
    };
    for (const e of entries) {
      const keep =
        filterMode === "structural"
          ? isStructuralEntry(e)
          : (Boolean(e.classification && e.classification !== "REJECTED_MUTANT") ||
              e.status === "promoted" ||
              e.status === "staged" ||
              (e.generation ?? 0) >= 2);
      if (keep) {
        keepIds.add(e.catalog_id);
        addAncestors(e.catalog_id);
      }
    }
    keptEntries = entries.filter((e) => keepIds.has(e.catalog_id));
  }

  const referencedSeedIds = new Set<string>();
  for (const e of keptEntries) {
    for (const pid of e.parent_ids ?? []) referencedSeedIds.add(pid);
    if (e.root_parent_id) referencedSeedIds.add(e.root_parent_id);
  }

  const byGen = new Map<
    number,
    { id: string; label: string; gen: number; outcome: string; dsr: number; isSeed: boolean; parents: string[]; chainLabel?: string }[]
  >();
  const seen = new Set<string>();
  const addNode = (n: {
    id: string;
    label: string;
    gen: number;
    outcome: string;
    dsr: number;
    isSeed: boolean;
    parents: string[];
    chainLabel?: string;
  }) => {
    if (seen.has(n.id)) return;
    seen.add(n.id);
    const list = byGen.get(n.gen) ?? [];
    list.push(n);
    byGen.set(n.gen, list);
  };

  const seedPool = filterMode === "all"
    ? seeds.slice(0, 9)
    : seeds.filter((s) => (s.generation ?? 0) === 0 && (referencedSeedIds.has(s.seed_id) || s.seed_id.startsWith("strat-")));
  for (const s of seedPool) {
    addNode({
      id: s.seed_id,
      label: s.title.replace(/\s*\([^)]*\)\s*/g, "").slice(0, 14),
      gen: s.generation ?? 0,
      outcome: "seed",
      dsr: s.in_sample_dsr ?? 0.5,
      isSeed: true,
      parents: [],
    });
  }
  for (const e of keptEntries) {
    const chainLabel = e.operator_chain?.length
      ? e.operator_chain.map((op) => formatOperatorBadge(op)).join(" → ")
      : e.operator_id
        ? formatOperatorBadge(e.operator_id)
        : e.evolution_mode;
    addNode({
      id: e.catalog_id,
      label: (e.catalog_id.startsWith("M") ? e.catalog_id.replace(/^M(\d+)-.*/, "M$1") + " " + (e.operator_badge ?? "") : (e.title ?? e.candidate_id ?? e.catalog_id)).slice(0, 15),
      gen: Math.max(0, e.generation ?? 0),
      outcome: e.status === "promoted" ? "promoted" : e.outcome,
      dsr: e.in_sample_dsr ?? 0.0,
      isSeed: false,
      parents: e.parent_ids ?? [],
      chainLabel,
    });
  }

  const gens = [...byGen.keys()].sort((a, b) => a - b);
  const nodes: LineageNodePos[] = [];
  const yById = new Map<string, number>();
  const xSpan = Math.max(1, width - padX * 2);
  const ySpan = Math.max(1, height - padTop - padBot);

  gens.forEach((g, gi) => {
    const col = [...(byGen.get(g) ?? [])];
    // 1-pass barycenter sort by average parent y (tie-break by DSR descending) to minimize edge crossings.
    if (gi > 0) {
      col.sort((a, b) => {
        const pa = a.parents.map((p) => yById.get(p)).filter((v): v is number => v != null);
        const pb = b.parents.map((p) => yById.get(p)).filter((v): v is number => v != null);
        const ya = pa.length ? pa.reduce((s, v) => s + v, 0) / pa.length : height / 2;
        const yb = pb.length ? pb.reduce((s, v) => s + v, 0) / pb.length : height / 2;
        if (Math.abs(ya - yb) > 1e-3) return ya - yb;
        return b.dsr - a.dsr;
      });
    }
    const x = gens.length === 1 ? width / 2 : padX + (gi / (gens.length - 1)) * xSpan;
    const placed: LineageNodePos[] = [];
    col.forEach((n, ni) => {
      const y = col.length === 1 ? padTop + ySpan / 2 : padTop + (ni / (col.length - 1)) * ySpan;
      yById.set(n.id, y);
      const dsrClamped = Math.max(0, Math.min(1, Number.isFinite(n.dsr) ? n.dsr : 0));
      placed.push({
        id: n.id,
        label: n.label,
        gen: g,
        x,
        y,
        r: 4.5 + dsrClamped * 5.0,
        outcome: n.outcome,
        dsr: dsrClamped,
        isSeed: n.isSeed,
        showLabel: false,
        chainLabel: n.chainLabel,
      });
    });
    // Anti-overlap label priority pass: suppress overlapping SVG text when vertical spacing < 17 px.
    const priority = [...placed].sort((a, b) => {
      const score = (xNode: LineageNodePos) =>
        xNode.outcome === "promoted" ? 4 : xNode.outcome === "staged" ? 3 : xNode.isSeed ? 2 : 1;
      const diff = score(b) - score(a);
      return diff !== 0 ? diff : b.dsr - a.dsr;
    });
    const takenYs: number[] = [];
    for (const pNode of priority) {
      if (takenYs.every((ty) => Math.abs(pNode.y - ty) >= 24)) {
        pNode.showLabel = true;
        takenYs.push(pNode.y);
      }
    }
    nodes.push(...placed);
  });

  const nodeMapLocal = new Map(nodes.map((n) => [n.id, n]));
  const edges: { from: string; to: string; crossover: boolean; winner: boolean }[] = [];
  for (const e of keptEntries) {
    const target = nodeMapLocal.get(e.catalog_id);
    if (!target) continue;
    const parents = (e.parent_ids ?? []).filter((pid) => nodeMapLocal.has(pid));
    const crossover = parents.length >= 2 || e.evolution_mode === "crossover";
    const winner = target.outcome === "promoted" || target.outcome === "staged";
    for (const pid of parents) {
      edges.push({ from: pid, to: e.catalog_id, crossover, winner });
    }
  }
  return { nodes, edges };
}

export function buildNoveltyPoints(entries: CatalogEntry[]) {
  return entries
    .filter((e) => e.in_sample_dsr != null || e.max_corr_existing != null)
    .map((e) => {
      const corr = Math.max(0, Math.min(1, e.max_corr_existing ?? 0));
      const dsr = Math.max(0, Math.min(1, e.in_sample_dsr ?? 0));
      const bps = Math.max(0, e.breakeven_bps ?? 0);
      return {
        id: e.catalog_id,
        label: (e.title ?? e.candidate_id ?? e.catalog_id).slice(0, 16),
        corr,
        orthogonality: 1 - corr,
        dsr,
        breakevenBps: bps,
        outcome: e.status === "promoted" ? "promoted" : e.outcome,
        promotable: corr <= 0.85 && dsr >= 0.95,
      };
    });
}

function outcomeHex(outcome: string): string {
  switch (outcome) {
    case "promoted":
    case "staged": return "#22c55e";
    case "seed": return "#60a5fa";
    case "redundant_clone":
    case "timeout": return "#f59e0b";
    case "below_bar": return "#94a3b8";
    default: return "#ef4444";
  }
}

function LazyStage3D(props: {
  scene: StageScene;
  theme: Theme;
  reducedMotion: boolean;
  height?: number;
  ariaLabel: string;
  onPick?: (id: string) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const handleRef = useRef<{ update: (s: StageScene) => void; setTheme: (t: Theme) => void; destroy: () => void } | null>(null);

  useEffect(() => {
    let alive = true;
    import("./stage3d").then((mod) => {
      if (!alive || !canvasRef.current) return;
      handleRef.current = mod.mountStage(canvasRef.current, props.scene, {
        theme: props.theme,
        reducedMotion: props.reducedMotion,
        onPick: props.onPick,
      });
    }).catch(() => { /* fallback empty */ });
    return () => {
      alive = false;
      handleRef.current?.destroy();
      handleRef.current = null;
    };
  }, []);

  useEffect(() => { handleRef.current?.update(props.scene); }, [props.scene]);
  useEffect(() => { handleRef.current?.setTheme(props.theme); }, [props.theme]);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={props.ariaLabel}
      style={{ width: "100%", height: `${props.height ?? 230}px`, display: "block", borderRadius: "6px" }}
    />
  );
}

export default function DataHealthTab(props: {
  modules: Module[];
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
  liveTick?: number;
}) {
  const [health, setHealth] = useState<DataHealthResponse | null>(null);
  const [quarantine, setQuarantine] = useState<QuarantineResponse | null>(null);
  const [rnd, setRnd] = useState<RndSummaryResponse | null>(null);
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [mutCamp, setMutCamp] = useState<MutationCampaignDoc | null>(null);
  const [liveRecon, setLiveRecon] = useState<LiveReconciliationDoc | null>(null);
  const [dataQual, setDataQual] = useState<DataQualityDoc | null>(null);
  const [mutOp, setMutOp] = useState<string>("OP_DSP_FILTER_SWAP");
  const [mutParent, setMutParent] = useState<string>("strat-trend-carry");
  const [mutParentB, setMutParentB] = useState<string>("M10-DSP-PRUNE-TAX");
  const [mutCost, setMutCost] = useState<number>(10);
  const [mutRunning, setMutRunning] = useState(false);
  const [mutMsg, setMutMsg] = useState<string | null>(null);
  const mutLabRef = useRef<HTMLElement | null>(null);
  const [stagedDisk, setStagedDisk] = useState<RndStagedCandidate[]>([]);
  const [rndRunning, setRndRunning] = useState(false);
  const [rndMsg, setRndMsg] = useState<string | null>(null);
  const [capFilter, setCapFilter] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  // M11.66 Evolutionary Strategy Lab launcher & inspector state
  const [evoMode, setEvoMode] = useState<"from_scratch" | "mutation" | "crossover">("from_scratch");
  const [parentA, setParentA] = useState<string>("");
  const [parentB, setParentB] = useState<string>("");
  const [hypothesis, setHypothesis] = useState<string>("");
  const [maxAttempts, setMaxAttempts] = useState<number>(2);
  const [costBps, setCostBps] = useState<number>(10.0);
  const [minDsr, setMinDsr] = useState<number>(0.95);
  const [expandedCatId, setExpandedCatId] = useState<string | null>(null);
  const [lineage3d, setLineage3d] = useState(false);
  const [lineageFilter, setLineageFilter] = useState<LineageFilterMode>("chains");
  const [universeFilter, setUniverseFilter] = useState<"all" | "eur_etf_global" | "us_equities" | "crypto_24_7">("all");
  const [catSearch, setCatSearch] = useState("");
  const [catOutcome, setCatOutcome] = useState<"all" | "promoted" | "upgrade" | "offspring" | "rejected">("all");
  const [catGen, setCatGen] = useState<string>("all");
  const [catSort, setCatSort] = useState<"default" | "sharpe" | "dsr" | "plateau" | "corr">("default");
  const [catLimit, setCatLimit] = useState<number>(25);
  const [dqShowAll, setDqShowAll] = useState(false);
  const [dqSearch, setDqSearch] = useState("");
  const [novelty3d, setNovelty3d] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const launcherRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    try {
      setReducedMotion(Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches));
    } catch { /* ignore */ }
  }, []);

  const rndModules = props.modules.filter((m) => m.kind === "rnd");
  const hasRnd = rndModules.length > 0;

  const loadHealth = useCallback(async () => {
    setLoading(true);
    try {
      const h = await api.dataHealth();
      setHealth(h);
      setErr(null);
      if (!capFilter) setQuarantine(h.quarantine);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
    try {
      const rs = await api.rndSummary();
      setRnd(rs);
    } catch {
      setRnd(null);
    }
    try {
      const cr = await fetch("/api/data/v1/rnd/catalog");
      if (cr.ok) {
        const cdoc = (await cr.json()) as CatalogResponse;
        setCatalog(cdoc);
      } else {
        setCatalog(null);
      }
    } catch {
      setCatalog(null);
    }
    try {
      const mc = await api.mutationCampaign();
      setMutCamp(mc);
    } catch {
      setMutCamp(null);
    }
    try {
      const lr = await api.liveReconciliation();
      setLiveRecon(lr);
    } catch {
      setLiveRecon(null);
    }
    try {
      const dq = await api.dataQuality();
      setDataQual(dq);
    } catch {
      setDataQual(null);
    }
    if (hasRnd) {
      try {
        const st = await api.rndStaged();
        setStagedDisk(st.staged ?? []);
      } catch {
        setStagedDisk([]);
      }
    } else {
      setStagedDisk([]);
    }
  }, [capFilter, hasRnd]);

  useEffect(() => { loadHealth(); }, [props.liveTick, props.state?.mode, hasRnd]);

  useEffect(() => {
    if (!capFilter) {
      if (health) setQuarantine(health.quarantine);
      return;
    }
    api.quarantine(capFilter, 50)
      .then(setQuarantine)
      .catch((e) => setErr((e as Error).message));
  }, [capFilter, health]);

  const useAsParentSeed = useCallback((seedId: string, asSecond = false) => {
    if (asSecond && parentA && parentA !== seedId) {
      setEvoMode("crossover");
      setParentB(seedId);
    } else {
      setEvoMode("mutation");
      setParentA(seedId);
      setParentB("");
    }
    launcherRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [parentA]);

  const toggleArchive = useCallback(async (catalogId: string, archive: boolean) => {
    if (!props.unlocked) return;
    try {
      const r = await fetch(
        `/api/data/v1/rnd/catalog/${encodeURIComponent(catalogId)}/archive?archived=${archive ? "true" : "false"}`,
        { method: "POST", headers: adminHeaders() },
      );
      if (!r.ok) {
        setRndMsg(`Archive action failed (HTTP ${r.status}).`);
        return;
      }
      await loadHealth();
    } catch (e) {
      setRndMsg(`Archive error: ${(e as Error).message}`);
    }
  }, [props.unlocked, loadHealth]);

  const runDeterministicMutation = useCallback(async () => {
    if (!props.unlocked || mutRunning) return;
    setMutRunning(true);
    setMutMsg(null);
    try {
      const payload: { parent_id: string; operator_id: string; cost_bps?: number; parent_b_id?: string | null } = {
        parent_id: mutParent,
        operator_id: mutOp,
        cost_bps: mutCost,
      };
      if (mutOp === "OP_CROSSOVER_BLEND") payload.parent_b_id = mutParentB;
      const res = await api.runMutation(payload);
      const e: MutationEntryDoc = res.entry;
      setMutMsg(
        `Completed [G${e.generation ?? 1}] ${e.mutation_id}: ${e.classification} (${e.classification_reason}) · ` +
        `Net SR ${e.mutant_metrics?.net_sharpe != null ? e.mutant_metrics.net_sharpe.toFixed(2) : "n/a"} · ` +
        `Plateau ${e.plateau?.plateau_stability_score?.toFixed(3) ?? "–"} · App-LLM calls: ${res.app_llm_calls}`,
      );
      await loadHealth();
    } catch (ex) {
      setMutMsg(`Mutation run failed: ${(ex as Error).message}`);
    } finally {
      setMutRunning(false);
    }
  }, [props.unlocked, mutRunning, mutParent, mutParentB, mutOp, mutCost, loadHealth]);

  const launchExperiment = useCallback(async () => {
    if (!props.unlocked || !hasRnd || rndRunning) return;
    const parentIds: string[] = [];
    if (evoMode === "mutation" && parentA) parentIds.push(parentA);
    else if (evoMode === "crossover") {
      if (parentA) parentIds.push(parentA);
      if (parentB && parentB !== parentA) parentIds.push(parentB);
    }
    setRndRunning(true);
    setRndMsg(`Dispatching ${evoMode} run (${maxAttempts} attempts) to AST gate & networkless sandbox…`);
    try {
      const resp = await fetch("/api/modules/rnd-alpha-lab/v1/experiments", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...adminHeaders() },
        body: JSON.stringify({
          max_attempts: maxAttempts,
          cost_bps: costBps,
          min_in_sample_dsr: minDsr,
          parent_ids: parentIds,
          hypothesis: hypothesis.trim(),
        }),
      });
      if (!resp.ok) {
        setRndMsg(`Launch failed (HTTP ${resp.status}).`);
        return;
      }
      const started = await resp.json();
      const expId = started.experiment_id;
      for (let i = 0; i < 80; i++) {
        await new Promise((res) => setTimeout(res, 600));
        const st = await api.rndExperiment(expId);
        if (st.status === "running") {
          const cur = (st as { current_attempt?: number }).current_attempt ?? st.attempts?.length ?? 0;
          setRndMsg(`Experiment ${expId} (${evoMode}): attempt ${cur}/${maxAttempts}…`);
          continue;
        }
        if (st.status === "succeeded") {
          setRndMsg(
            `Experiment ${expId} finished: ${st.n_attempts ?? 0} attempts, ${st.staged?.length ?? 0} staged, cumulative Trial Ledger updated.`,
          );
        } else {
          setRndMsg(`Experiment ${expId} failed: ${st.error ?? st.status}`);
        }
        break;
      }
      await loadHealth();
    } catch (e) {
      setRndMsg(`Launch failed: ${(e as Error).message}`);
    } finally {
      setRndRunning(false);
    }
  }, [props.unlocked, hasRnd, rndRunning, evoMode, parentA, parentB, hypothesis, maxAttempts, costBps, minDsr, loadHealth]);

  const activeManifest = health?.active_snapshot
    ? health.snapshots.find((s) => s.snapshot_hash === health.active_snapshot) ?? health.snapshots[0] ?? null
    : health?.snapshots[0] ?? null;

  const caps = activeManifest ? Object.entries(activeManifest.capabilities).sort(([a], [b]) => a.localeCompare(b)) : [];
  const allQuarantineCaps = health ? Object.keys(health.quarantine.capabilities).sort() : [];
  const qCapsToShow = quarantine ? Object.entries(quarantine.capabilities) : [];
  const ledgerEntries = health ? Object.entries(health.ledgers).sort(([a], [b]) => a.localeCompare(b)) : [];
  const latestExp = rnd?.experiments?.[0] ?? null;
  const outcomeCounts = latestExp?.counts ?? rnd?.totals?.outcomes ?? {};
  const stagedToShow = stagedDisk.length > 0 ? stagedDisk : rnd?.staged ?? [];
  const budgetRatio = latestExp
    ? Math.min(
      1,
      Math.max(
        (latestExp.n_attempts ?? 0) / Math.max(1, latestExp.max_attempts ?? 50),
        ((latestExp.tokens_in ?? 0) + (latestExp.tokens_out ?? 0)) / Math.max(1, latestExp.max_tokens_total ?? 400000),
      ),
    )
    : 0;

  return (
    <main class="data-health-grid">
      {err && <div class="banner card wide">{err}</div>}

      <section class="card wide">
        <div class="card-head">
          <h2>Active Snapshot &amp; Provenance</h2>
          <button type="button" class="ghost" onClick={loadHealth} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>
        {activeManifest ? (
          <div class="dh-meta-grid">
            <div class="stat-tile">
              <div class="sub">Mode</div>
              <div style={{ marginTop: "4px" }}>
                <ProvenanceBadge
                  mode={activeManifest.data_mode}
                  hash={activeManifest.snapshot_hash}
                  seed={activeManifest.rng_seed}
                />
              </div>
            </div>
            <div class="stat-tile">
              <div class="sub">Merkle Root</div>
              <div class="mono-sm" title={activeManifest.snapshot_hash}>
                {activeManifest.snapshot_hash.slice(0, 16)}…
              </div>
            </div>
            <div class="stat-tile">
              <div class="sub">Max Event Time</div>
              <div class="stat-val-sm">{activeManifest.max_event_time.replace("T", " ").slice(0, 19)} UTC</div>
            </div>
            <div class="stat-tile">
              <div class="sub">Created</div>
              <div class="stat-val-sm">{activeManifest.created_at.replace("T", " ").slice(0, 19)} UTC</div>
            </div>
            <div class="stat-tile">
              <div class="sub">Frozen / Replay</div>
              <div class="stat-val-sm">
                {activeManifest.frozen ? (
                  <span class="ok-text">✓ Frozen</span>
                ) : (
                  <span class="sub">Mutable head</span>
                )}
              </div>
            </div>
            <div class="stat-tile">
              <div class="sub">Quarantined (latest)</div>
              <div class={`stat-val-sm ${activeManifest.quarantined > 0 ? "warn-text" : "ok-text"}`}>
                {activeManifest.quarantined}
              </div>
            </div>
          </div>
        ) : (
          <div class="empty">No active snapshot committed yet.</div>
        )}
      </section>

      {dataQual && (
        <section
          class="card wide"
          aria-label="Market data quality, calendar freshness and split guardian"
          data-testid="data-quality-guardian"
        >
          <div class="card-head">
            <div>
              <h2>Market Data Quality, Calendar &amp; Split Guardian</h2>
              <span class="sub">
                {dataQual.symbols_checked} symbols audited causally at <code>{dataQual.as_of.slice(0, 10)}</code> ·{" "}
                {Object.keys(dataQual.calendars ?? {}).length} exchange calendars ·{" "}
                stale limit &gt; {dataQual.stale_session_limit ?? 3} sessions · cliff threshold &gt; {Math.round((dataQual.split_cliff_threshold ?? 0.35) * 100)}%
              </span>
            </div>
            <span class={`verdict ${dataQual.status === "healthy" ? "verdict-green" : "verdict-yellow"}`}>
              <span class="verdict-icon" aria-hidden="true">{dataQual.status === "healthy" ? "✓" : "!"}</span>
              {dataQual.status === "healthy" ? "Healthy" : `${dataQual.stale_symbols_count + dataQual.suspect_cliffs_count + dataQual.reference_warnings_count} Flag(s)`}
            </span>
          </div>
          <div class="dh-meta-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 175px), 1fr))", marginBottom: 12 }}>
            {Object.entries(dataQual.calendars ?? {}).map(([cal, info]) => (
              <div key={cal} class="stat-tile">
                <div class="sub">{cal} ({info.symbols})</div>
                <div class={`stat-val-sm ${info.stale_count > 0 ? "warn-text" : "ok-text"}`}>
                  {info.head_event_time.slice(0, 10)}
                </div>
                <div class="sub">{info.stale_count} stale</div>
              </div>
            ))}
          </div>
          {(dataQual.stale_symbols.length > 0 || dataQual.suspect_cliffs.length > 0 || dataQual.reference_warnings.length > 0) && (() => {
            const dqQ = dqSearch.trim().toLowerCase();
            const staleFilt = dataQual.stale_symbols.filter((s) => !dqQ || `${s.symbol} ${s.calendar}`.toLowerCase().includes(dqQ));
            const cliffFilt = dataQual.suspect_cliffs.filter((c) => !dqQ || `${c.symbol} ${c.calendar} ${c.classification}`.toLowerCase().includes(dqQ));
            const refFilt = dataQual.reference_warnings.filter((w) => !dqQ || `${w.symbol} ${w.field} ${w.issue}`.toLowerCase().includes(dqQ));
            const maxRows = dqShowAll ? 200 : 15;
            const totalStale = dataQual.stale_symbols.length;
            return (
              <div>
                <div class="pf-filter-row" style={{ marginBottom: 6 }}>
                  <input
                    type="search"
                    placeholder="Filter flagged symbols or calendar…"
                    aria-label="Filter data quality flags"
                    value={dqSearch}
                    onInput={(e) => setDqSearch((e.target as HTMLInputElement).value)}
                  />
                  <span class="sub">
                    Showing {Math.min(maxRows, staleFilt.length)} of {staleFilt.length} stale ({totalStale} total) · {cliffFilt.length} cliff · {refFilt.length} ref
                  </span>
                  {staleFilt.length > 15 && (
                    <button type="button" class="ghost pf-mini-btn" onClick={() => setDqShowAll((v) => !v)}>
                      {dqShowAll ? "Show first 15" : `Show All (${staleFilt.length})`}
                    </button>
                  )}
                </div>
                <div class="table-wrap">
                  <table class="mini full">
                    <thead>
                      <tr>
                        <th>Check</th><th>Symbol</th><th>Calendar / Field</th><th>Date</th><th>Detail</th>
                      </tr>
                    </thead>
                    <tbody>
                      {staleFilt.slice(0, maxRows).map((s) => (
                        <tr key={`st-${s.symbol}`}>
                          <td><span class="verdict verdict-yellow">STALE</span></td>
                          <td><code>{s.symbol}</code></td>
                          <td>{s.calendar}</td>
                          <td>{s.last_event_time.slice(0, 10)}</td>
                          <td>{s.sessions_behind} sessions behind ({s.calendar_head.slice(0, 10)})</td>
                        </tr>
                      ))}
                      {cliffFilt.slice(0, maxRows).map((c) => (
                        <tr key={`cl-${c.symbol}-${c.event_time}`}>
                          <td><span class="verdict verdict-red">CLIFF</span></td>
                          <td><code>{c.symbol}</code></td>
                          <td>{c.calendar}</td>
                          <td>{c.event_time.slice(0, 10)}</td>
                          <td>{c.classification} ({c.return_pct > 0 ? "+" : ""}{c.return_pct}%, ratio {c.ratio}×)</td>
                        </tr>
                      ))}
                      {refFilt.slice(0, maxRows).map((w, idx) => (
                        <tr key={`rw-${w.symbol}-${idx}`}>
                          <td><span class="verdict verdict-yellow">REF</span></td>
                          <td><code>{w.symbol}</code></td>
                          <td>{w.field}</td>
                          <td>–</td>
                          <td>{w.issue}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            );
          })()}
        </section>
      )}

      {liveRecon && (
        <section
          class="card wide"
          aria-label="Live web cross-reconciliation and frozen OOS EUR benchmark audit"
          data-testid="live-recon-section"
        >
          <div class="card-head">
            <div>
              <h2>Live Web Cross-Reconciliation &amp; Frozen Out-of-Sample EUR Audit</h2>
              <span class="sub">
                {liveRecon.summary.sources_ok}/{liveRecon.summary.sources_total} live sources ·{" "}
                0 app-LLM calls · cutoff <code>{liveRecon.train_cutoff_as_of.slice(0, 10)}</code> (<code>{liveRecon.oos_params_status}</code>) ·{" "}
                <code>{liveRecon.fx_translation_formula}</code>
              </span>
            </div>
            <span class={`verdict ${liveRecon.summary.all_web_checks_passed ? "verdict-green" : "verdict-yellow"}`}>
              <span class="verdict-icon" aria-hidden="true">{liveRecon.summary.all_web_checks_passed ? "✓" : "!"}</span>
              {liveRecon.summary.all_web_checks_passed ? "All Web Checks PASS" : "Check Required"}
            </span>
          </div>

          <div class="kpi-grid-compact" style={{ marginBottom: 10 }}>
            <div class="kpi-mini">
              <span class="sub">AZN.L GBp→GBP</span>
              <b class={liveRecon.web_reconciliation_checks.azn_lse_gbp_repair.passed ? "ok-text" : "warn-text"}>
                {liveRecon.web_reconciliation_checks.azn_lse_gbp_repair.passed ? "✓ PASS" : "CHECK"}{" "}
                ({liveRecon.web_reconciliation_checks.azn_lse_gbp_repair.latest_max_close_gbp?.toFixed(1)} £)
              </b>
            </div>
            <div class="kpi-mini">
              <span class="sub">Xetra Quote CCY</span>
              <b class={liveRecon.web_reconciliation_checks.xetra_quote_currency.passed ? "ok-text" : "warn-text"}>
                {liveRecon.web_reconciliation_checks.xetra_quote_currency.passed ? "✓ EUR" : "CHECK"} (ZPRV/IS3N)
              </b>
            </div>
            <div class="kpi-mini">
              <span class="sub">UCITS Holdings</span>
              <b class={liveRecon.web_reconciliation_checks.ucits_etf_holdings.passed ? "ok-text" : "warn-text"}>
                {liveRecon.web_reconciliation_checks.ucits_etf_holdings.rows} rows ·{" "}
                {((liveRecon.web_reconciliation_checks.ucits_etf_holdings.vwce_iwda_overlap ?? 0) * 100).toFixed(1)}% ovlp
              </b>
            </div>
            <div class="kpi-mini">
              <span class="sub">ECB EUR/USD Spot</span>
              <b class={liveRecon.web_reconciliation_checks.ecb_web_cross_check_2026_12_21.matched ? "ok-text" : "warn-text"}>
                {liveRecon.web_reconciliation_checks.ecb_fx_reference_per_1_eur.USD?.toFixed(4) ?? "–"}{" "}
                {liveRecon.web_reconciliation_checks.ecb_web_cross_check_2026_12_21.matched ? "✓" : "!"}
              </b>
            </div>
            <div class="kpi-mini">
              <span class="sub">KF / FRED / €STR</span>
              <b class={liveRecon.web_reconciliation_checks.factor_and_rate_units.passed ? "ok-text" : "warn-text"}>
                {liveRecon.web_reconciliation_checks.factor_and_rate_units.passed ? "✓ Decimal" : "CHECK"}{" "}
                ({((liveRecon.web_reconciliation_checks.factor_and_rate_units.ecb_estr_latest_annual_decimal ?? 0) * 100).toFixed(2)}%)
              </b>
            </div>
            <div class="kpi-mini">
              <span class="sub">BMF §18 InvStG 2026</span>
              <b class={liveRecon.web_reconciliation_checks.de_tax_invstg_statutory.passed ? "ok-text" : "warn-text"}>
                {((liveRecon.web_reconciliation_checks.de_tax_invstg_statutory.basiszins_by_year["2026"] ?? 0) * 100).toFixed(2)}%{" "}
                {liveRecon.web_reconciliation_checks.de_tax_invstg_statutory.passed ? "✓" : "!"}
              </b>
            </div>
          </div>

          <div class="table-wrap" style={{ marginBottom: 12 }}>
            <table class="mini full">
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Capabilities</th>
                  <th class="n">Rows</th>
                  <th class="n">Syms</th>
                  <th>Latest event_time</th>
                  <th class="n">Min Lag (h)</th>
                  <th class="n">Neg Lag</th>
                  <th class="n">Q</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {liveRecon.sources_audit.map((s) => (
                  <tr key={s.source_id}>
                    <td><b>{s.source_id}</b></td>
                    <td class="sub"><code>{s.capabilities.join(", ")}</code></td>
                    <td class="n">{s.rows.toLocaleString("en-US")}</td>
                    <td class="n">{s.symbols}</td>
                    <td class="sub">{s.max_event_time ? s.max_event_time.slice(0, 10) : "–"}</td>
                    <td class="n">{s.min_lag_hours != null ? s.min_lag_hours.toFixed(2) : "–"}</td>
                    <td class="n">{s.causality_violations}</td>
                    <td class="n">{s.quarantined}</td>
                    <td><span class={`verdict verdict-${s.status === "ok" ? "green" : "yellow"}`}>{s.status}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div class="table-wrap" style={{ marginBottom: 12 }}>
            <table class="mini full">
              <thead>
                <tr>
                  <th>Benchmark / Module (EUR, Net of Fees &amp; DE Tax)</th>
                  <th>CCY</th>
                  <th class="n">PPY</th>
                  <th class="n">Trials N</th>
                  <th class="n">Tax Drag</th>
                  <th class="n" title="After-tax EUR Sharpe on Pre-Cutoff window (excess over risk-free rate)">Pre-Cutoff SR (rf)</th>
                  <th class="n">Pre CAGR</th>
                  <th class="n" title="Frozen Out-of-Sample after-tax EUR Sharpe (excess over €STR/T-Bill; note raw return SR differs when rf > 0 and n_OOS is short)">Frozen OOS SR (rf)</th>
                  <th class="n">OOS CAGR</th>
                  <th class="n">OOS Max-DD</th>
                  <th class="n">n_OOS</th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {liveRecon.eur_benchmarks_and_oos.map((r) => {
                  const pre = r.pre_cutoff.after_tax_de;
                  const oos = r.frozen_oos.after_tax_de;
                  const badge = formatReconciliationVerdict(r.production_verdict);
                  return (
                    <tr key={r.id}>
                      <td><b>{r.id}</b></td>
                      <td class="sub">{r.native_currency}</td>
                      <td class="n">{r.periods_per_year}</td>
                      <td class="n">{r.trial_ledger_n ?? 1}</td>
                      <td class="n">{r.tax_drag_pct_ann.toFixed(2)}%</td>
                      <td class="n">{pre.sharpe != null ? pre.sharpe.toFixed(2) : "–"}</td>
                      <td class="n">{pre.cagr != null ? `${(pre.cagr * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n"><b>{oos.sharpe != null ? oos.sharpe.toFixed(2) : "–"}</b></td>
                      <td class={`n ${oos.cagr != null ? (oos.cagr < 0 ? "down-txt" : "up-txt") : ""}`}>
                        {oos.cagr != null ? `${(oos.cagr * 100).toFixed(1)}%` : "–"}
                      </td>
                      <td class="n">{oos.max_drawdown != null ? `${(oos.max_drawdown * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n">{oos.n_obs}</td>
                      <td><span class={`verdict verdict-${badge.tone}`}>{badge.label}</span></td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <details>
            <summary class="sub" style={{ cursor: "pointer" }}>
              Simulated vs. Online Divergence Matrix ({liveRecon.sim_vs_online.length} modules · FF5+Mom HAC Alpha)
            </summary>
            <div class="table-wrap" style={{ marginTop: 8 }}>
              <table class="mini full">
                <thead>
                  <tr>
                    <th>Module</th>
                    <th class="n">Sim Net SR</th>
                    <th class="n">Online Net SR</th>
                    <th class="n">Δ SR (On−Sim)</th>
                    <th class="n">Online EUR AT SR</th>
                    <th class="n">Ann. TO</th>
                    <th class="n">FF5 α (ann.)</th>
                    <th class="n">HAC t</th>
                    <th>Divergence Note</th>
                  </tr>
                </thead>
                <tbody>
                  {liveRecon.sim_vs_online.map((s) => (
                    <tr key={s.module_id}>
                      <td><b>{s.module_id}</b></td>
                      <td class="n">{s.sim_net_sharpe != null ? s.sim_net_sharpe.toFixed(2) : "–"}</td>
                      <td class="n">{s.online_net_sharpe != null ? s.online_net_sharpe.toFixed(2) : "–"}</td>
                      <td class="n">{fmtDelta(s.delta_net_sharpe_online_minus_sim, 2)}</td>
                      <td class="n">{s.online_after_tax_eur_sharpe != null ? s.online_after_tax_eur_sharpe.toFixed(2) : "–"}</td>
                      <td class="n">{s.online_ann_turnover != null ? `${s.online_ann_turnover.toFixed(1)}×` : "–"}</td>
                      <td class="n">{s.ff5_alpha_ann != null ? `${(s.ff5_alpha_ann * 100).toFixed(2)}%` : "–"}</td>
                      <td class="n">{s.ff5_alpha_t_hac != null ? s.ff5_alpha_t_hac.toFixed(2) : "–"}</td>
                      <td class="sub">{s.divergence_note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>

          {(liveRecon.web_reconciliation_checks.asset_universe_web_audit?.length ?? 0) > 0 && (
            <details style={{ marginTop: 8 }}>
              <summary class="sub" style={{ cursor: "pointer" }}>
                Multi-Universe Live Web Quote &amp; Reference Audit ({liveRecon.web_reconciliation_checks.asset_universe_web_audit?.length ?? 0} checks · ECB / Bundesbank / KF / ETFs / Equities / Crypto)
              </summary>
              <div class="table-wrap" style={{ marginTop: 8 }}>
                <table class="mini full">
                  <thead>
                    <tr>
                      <th>Symbol / Series</th>
                      <th>Universe</th>
                      <th>QSP Date</th>
                      <th>QSP Snapshot</th>
                      <th>Web Reference</th>
                      <th>Unit / Currency Check</th>
                      <th>Source</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(liveRecon.web_reconciliation_checks.asset_universe_web_audit ?? []).map((w) => (
                      <tr key={`${w.universe}-${w.symbol_or_series}`}>
                        <td><b>{w.symbol_or_series}</b></td>
                        <td class="sub">{w.universe}</td>
                        <td class="sub">{w.qsp_date}</td>
                        <td class="mono-sm">{w.qsp_value}</td>
                        <td class="mono-sm">{w.web_reference}</td>
                        <td class="sub">{w.unit_currency_check}</td>
                        <td class="sub">{w.web_source}</td>
                        <td><span class={`verdict verdict-${w.passed ? "green" : "yellow"}`}>{w.passed ? "pass" : "note"}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </section>
      )}

      <section ref={mutLabRef} class="card wide">
        <div class="card-head">
          <div>
            <h2>Deterministic Structural Mutation Lab (Zero-LLM · Multi-Gen G0–G4)</h2>
            <span class="sub">
              6 unary operators + causal A×B crossover · Max depth G4 · Mandatory ±15–20% plateau check per generation
            </span>
          </div>
          <span class="verdict verdict-green" title="Zero integrated app-LLM API calls or tokens consumed">
            App-LLM Calls: {mutCamp?.app_llm_calls ?? 0} · Max Gen: G{mutCamp?.summary.max_generation ?? 1}
          </span>
        </div>

        <div class="dh-meta-grid" style={{ marginBottom: "10px" }}>
          <div class="stat-tile">
            <div class="sub">Campaign Entries</div>
            <div class="stat-val-sm">{mutCamp?.summary.total ?? 0}</div>
            <div class="sub" style={{ fontSize: "11px" }}>SHA-256 Trial Ledger tracked</div>
          </div>
          <div class="stat-tile">
            <div class="sub">Champion Upgrades</div>
            <div class="stat-val-sm ok-text">{mutCamp?.summary.champion_upgrades ?? 0}</div>
            <div class="sub" style={{ fontSize: "11px" }}>ρ_parent &gt; 0.85, better net/tax</div>
          </div>
          <div class="stat-tile">
            <div class="sub">Orthogonal Offspring</div>
            <div class="stat-val-sm ok-text">{mutCamp?.summary.orthogonal_offspring ?? 0}</div>
            <div class="sub" style={{ fontSize: "11px" }}>ρ_all ≤ 0.75, promotes module</div>
          </div>
          <div class="stat-tile">
            <div class="sub">Fragile Peaks Caught</div>
            <div class="stat-val-sm warn-text">{mutCamp?.summary.fragile_peaks_caught ?? 0}</div>
            <div class="sub" style={{ fontSize: "11px" }}>±15–20% neighbor stability &lt; 0.55</div>
          </div>
        </div>

        {mutCamp?.summary.trial_budget_by_universe && (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "8px", marginBottom: "10px" }}>
            {Object.entries(mutCamp.summary.trial_budget_by_universe).map(([uid, b]) => (
              <div key={uid} class="slot-box" style={{ padding: "8px 10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: "6px", alignItems: "center" }}>
                  <span style={{ fontSize: "11.5px", fontWeight: 600 }}>{formatUniverseBadge(uid)}</span>
                  <span class="chip" style={{ fontSize: "10px" }}>{b.runs_executed} runs · N*≤{b.n_family_max}</span>
                </div>
                <div class="sub" style={{ fontSize: "10.5px", marginTop: "3px" }}>
                  T={b.years_pre_cutoff.toFixed(2)} yr · K={b.n_assets} assets · SR₀ hurdle {b.sr0_hurdle_at_max.toFixed(2)}
                </div>
              </div>
            ))}
          </div>
        )}

        {mutCamp?.frozen_oos_eur_audit && (
          <details style={{ marginBottom: "10px" }}>
            <summary class="sub" style={{ cursor: "pointer" }}>
              Frozen Post-Cutoff EUR Reality Check ({mutCamp.frozen_oos_eur_audit.window_start} .. {mutCamp.frozen_oos_eur_audit.window_end} · {mutCamp.frozen_oos_eur_audit.params_status} · {mutCamp.frozen_oos_eur_audit.winning_mutants_eur.length} winning chains vs. VWCE.DE)
            </summary>
            <div class="table-wrap" style={{ marginTop: "6px" }}>
              <table class="mini full" style={{ fontSize: "11px" }}>
                <thead>
                  <tr>
                    <th>Benchmark / Winning Chain</th>
                    <th>Universe</th>
                    <th class="n">Pre AT SR</th>
                    <th class="n">OOS EUR AT SR</th>
                    <th class="n">OOS EUR CAGR</th>
                    <th class="n">OOS Total Ret</th>
                    <th class="n">OOS Max-DD</th>
                    <th>vs. VWCE</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(mutCamp.frozen_oos_eur_audit.benchmarks_eur).map(([bk, bv]) => (
                    <tr key={`bm-${bk}`}>
                      <td><b>{bk}</b> <span class="chip" style={{ fontSize: "9.5px" }}>Benchmark</span></td>
                      <td class="sub">EUR Ref</td>
                      <td class="n">–</td>
                      <td class="n">{bv.after_tax_sharpe != null ? bv.after_tax_sharpe.toFixed(2) : "–"}</td>
                      <td class="n">{bv.after_tax_cagr != null ? `${(bv.after_tax_cagr * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n">{bv.total_return != null ? `${(bv.total_return * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n">{bv.max_drawdown != null ? `${(bv.max_drawdown * 100).toFixed(1)}%` : "–"}</td>
                      <td><span class="verdict verdict-grey">ref</span></td>
                    </tr>
                  ))}
                  {mutCamp.frozen_oos_eur_audit.winning_mutants_eur.map((wm) => (
                    <tr key={wm.mutation_id}>
                      <td><b>{wm.mutation_id}</b> <span class="chip" style={{ fontSize: "9.5px" }}>G{wm.generation}</span></td>
                      <td class="sub">{formatUniverseBadge(wm.asset_universe)}</td>
                      <td class="n">{wm.pre_cutoff_after_tax_sharpe != null ? wm.pre_cutoff_after_tax_sharpe.toFixed(2) : "–"}</td>
                      <td class="n"><b>{wm.oos_eur_after_tax_sharpe != null ? wm.oos_eur_after_tax_sharpe.toFixed(2) : "–"}</b></td>
                      <td class="n">{wm.oos_eur_after_tax_cagr != null ? `${(wm.oos_eur_after_tax_cagr * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n">{wm.oos_eur_total_return != null ? `${(wm.oos_eur_total_return * 100).toFixed(1)}%` : "–"}</td>
                      <td class="n">{wm.oos_eur_max_dd != null ? `${(wm.oos_eur_max_dd * 100).toFixed(1)}%` : "–"}</td>
                      <td>
                        <span class={`verdict verdict-${wm.beats_vwce_oos ? "green" : "grey"}`}>
                          {wm.beats_vwce_oos ? "beats" : "trails"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        )}

        <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", marginBottom: "10px" }} role="group" aria-label="Mutation operator presets">
          {(mutCamp?.operators ?? []).map((op) => {
            const active = mutOp === op.operator_id;
            return (
              <button
                key={op.operator_id}
                type="button"
                class={active ? "primary pf-mini-btn" : "ghost pf-mini-btn"}
                title={`${op.label} — ${op.summary} (Typical path: ${op.typical_path})`}
                onClick={() => setMutOp(op.operator_id)}
              >
                {op.badge}
              </button>
            );
          })}
          <button
            key="OP_CROSSOVER_BLEND"
            type="button"
            class={mutOp === "OP_CROSSOVER_BLEND" ? "primary pf-mini-btn" : "ghost pf-mini-btn"}
            title="Causal Inverse-Vol Leg Crossover — combines two same-asset-class parents (Gk × Gm → G_{max+1}) using lag-1 rolling vol weights"
            onClick={() => setMutOp("OP_CROSSOVER_BLEND")}
          >
            Crossover A×B
          </button>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", alignItems: "flex-end", marginBottom: "6px" }}>
          <label style={{ display: "flex", flexDirection: "column", gap: "3px", fontSize: "11px" }}>
            <span class="sub">{mutOp === "OP_CROSSOVER_BLEND" ? "Parent A (G0–G3)" : "Parent Strategy / Mutant (G0–G3)"}</span>
            <select value={mutParent} onChange={(e) => setMutParent((e.target as HTMLSelectElement).value)}>
              <optgroup label="G0 · Root Strategies">
                {[
                  "strat-trend-carry",
                  "strat-cluster-momentum",
                  "strat-sentiment",
                  "strat-garch-breakout",
                  "strat-garch-intraday",
                  "strat-stat-arb",
                  "strat-dsp-kalman",
                  "strat-macro-etf-rotator",
                  "strat-residual-momentum",
                ].map((id) => <option key={id} value={id}>{id}</option>)}
              </optgroup>
              <optgroup label="G1–G3 · Promoted & Winning Mutants">
                <option value="strat-dsp-supersmoother">[G1] strat-dsp-supersmoother (DSP Swap)</option>
                {(mutCamp?.entries ?? [])
                  .filter((e) => e.classification !== "REJECTED_MUTANT" && (e.generation ?? 1) < 4)
                  .map((e) => (
                    <option key={e.mutation_id} value={e.mutation_id}>
                      [G{e.generation ?? 1}] {e.mutation_id} ({e.operator_badge})
                    </option>
                  ))}
              </optgroup>
            </select>
          </label>
          {mutOp === "OP_CROSSOVER_BLEND" && (
            <label style={{ display: "flex", flexDirection: "column", gap: "3px", fontSize: "11px" }}>
              <span class="sub">Parent B (Same Asset Class)</span>
              <select value={mutParentB} onChange={(e) => setMutParentB((e.target as HTMLSelectElement).value)}>
                <optgroup label="G1–G3 · Winning Mutants">
                  {(mutCamp?.entries ?? [])
                    .filter((e) => e.classification !== "REJECTED_MUTANT" && (e.generation ?? 1) < 4)
                    .map((e) => (
                      <option key={e.mutation_id} value={e.mutation_id}>
                        [G{e.generation ?? 1}] {e.mutation_id} ({e.operator_badge})
                      </option>
                    ))}
                  <option value="strat-dsp-supersmoother">[G1] strat-dsp-supersmoother (DSP Swap)</option>
                </optgroup>
                <optgroup label="G0 · Root Strategies">
                  {[
                    "strat-residual-momentum",
                    "strat-dsp-kalman",
                    "strat-cluster-momentum",
                    "strat-stat-arb",
                    "strat-sentiment",
                    "strat-trend-carry",
                    "strat-garch-intraday",
                    "strat-garch-breakout",
                    "strat-macro-etf-rotator",
                  ].map((id) => <option key={id} value={id}>{id}</option>)}
                </optgroup>
              </select>
            </label>
          )}
          <label style={{ display: "flex", flexDirection: "column", gap: "3px", fontSize: "11px" }}>
            <span class="sub">Linear Cost (bps)</span>
            <input
              type="number"
              min={0}
              max={200}
              step={1}
              value={mutCost}
              style={{ width: "86px" }}
              onInput={(e) => setMutCost(Number((e.target as HTMLInputElement).value) || 0)}
            />
          </label>
          {props.unlocked ? (
            <button type="button" class="primary" onClick={runDeterministicMutation} disabled={mutRunning}>
              {mutRunning ? "Running Operator…" : "Run Deterministic Mutation (0 LLM)"}
            </button>
          ) : (
            <span class="chip" title="Click Operator Unlock in the top bar (volatile RAM token) to execute new mutations">
              Unlock Operator token to run new mutations
            </span>
          )}
        </div>
        {mutMsg && <div class="banner" style={{ marginTop: "6px" }}>{mutMsg}</div>}
      </section>

      <section class="card wide">
        <div class="card-head">
          <h2>R&amp;D Alpha Lab</h2>
          <div class="dh-filter">
            <span class="sub">kind: rnd · networkless sandbox · hold-out enforced</span>
            {hasRnd && (
              props.unlocked ? (
                <button type="button" class="primary" onClick={launchExperiment} disabled={rndRunning}>
                  {rndRunning ? "Running Experiment…" : "Launch R&D Experiment"}
                </button>
              ) : (
                <span class="chip" title="Click Operator Unlock in header to launch experiments">
                  Viewer (read-only)
                </span>
              )
            )}
          </div>
        </div>
        {rndMsg && <div class="banner" style={{ marginBottom: "10px" }}>{rndMsg}</div>}

        {hasRnd ? (
          <div class="drawer-stack">
            <div class="dh-meta-grid">
              <div class="stat-tile">
                <div class="sub">Lease &amp; Sandbox</div>
                <div class="stat-val-sm">
                  <span class="ok-text">✓ {rndModules[0].module_id}</span>
                  <div class="sub" style={{ fontSize: "11px" }}>sandbox: network=none</div>
                </div>
              </div>
              <div class="stat-tile">
                <div class="sub">Hold-out Ceiling</div>
                <div class="stat-val-sm">
                  {(rndModules[0].read_ceiling ?? rnd?.train_cutoff_as_of ?? "").slice(0, 10) || "not set"}
                </div>
                <div class="sub" style={{ fontSize: "11px" }}>403 holdout_protected</div>
              </div>
              <div class="stat-tile">
                <div class="sub">Hold-out Budget</div>
                <div class="stat-val-sm">{rnd?.holdout_budget?.promoted_runs ?? 0} promoted runs</div>
                <div class="sub" style={{ fontSize: "11px" }}>post-cutoff evaluations</div>
              </div>
              <div class="stat-tile">
                <div class="sub">Trial Ledger (N)</div>
                <div class="stat-val-sm">
                  {rnd?.ledger?.n_trials ?? 0}
                  {" "}
                  <span class={rnd?.ledger?.intact !== false ? "ok-text" : "bad-text"}>
                    {rnd?.ledger?.intact !== false ? "✓ intact" : "✕ broken"}
                  </span>
                </div>
                <div class="sub" style={{ fontSize: "11px" }}>{rnd?.totals?.experiments ?? 0} experiment(s)</div>
              </div>
              <div class="stat-tile">
                <div class="sub">Budget Used</div>
                <div class="stat-val-sm">{(budgetRatio * 100).toFixed(1)}%</div>
                <div class="sub" style={{ fontSize: "11px" }}>{rnd?.totals?.tokens_total ?? 0} tokens total</div>
              </div>
              <div class="stat-tile">
                <div class="sub">Model / Mode</div>
                <div class="stat-val-sm">{latestExp?.llm_model ?? "mock-catalog-v1"}</div>
                <div class="sub" style={{ fontSize: "11px" }}>
                  {latestExp?.fallback_used ? "zero-key fallback" : "configured"}
                </div>
              </div>
            </div>

            <div ref={launcherRef} class="slot-box" style={{ padding: "12px", border: "1px solid var(--border)", borderRadius: "8px" }}>
              <div class="card-head" style={{ marginBottom: "8px" }}>
                <h3 style={{ margin: 0, fontSize: "13px" }}>Evolutionary Strategy Lab (Pre-Cutoff Only)</h3>
                <span class="sub">
                  0 parents: from scratch · 1 parent: mutation · 2 parents: crossover · Novelty gate &gt; 0.85
                </span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(170px, 1fr))", gap: "8px", marginBottom: "8px" }}>
                <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                  Evolution Mode
                  <select value={evoMode} onChange={(e) => setEvoMode((e.target as HTMLSelectElement).value as "from_scratch" | "mutation" | "crossover")}>
                    <option value="from_scratch">0 Parents · From Scratch</option>
                    <option value="mutation">1 Parent · Mutation</option>
                    <option value="crossover">2 Parents · Crossover (A × B)</option>
                  </select>
                </label>
                {evoMode !== "from_scratch" && (
                  <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                    Parent A Seed
                    <select value={parentA} onChange={(e) => setParentA((e.target as HTMLSelectElement).value)}>
                      <option value="">Select Parent A…</option>
                      {(catalog?.seeds ?? []).map((s) => (
                        <option key={s.seed_id} value={s.seed_id}>
                          [G{s.generation ?? 0}] {s.title}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                {evoMode === "crossover" && (
                  <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                    Parent B Seed
                    <select value={parentB} onChange={(e) => setParentB((e.target as HTMLSelectElement).value)}>
                      <option value="">Select Parent B…</option>
                      {(catalog?.seeds ?? []).map((s) => (
                        <option key={s.seed_id} value={s.seed_id}>
                          [G{s.generation ?? 0}] {s.title}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                  Attempts
                  <input type="number" min={1} max={50} value={maxAttempts} onInput={(e) => setMaxAttempts(Math.max(1, Number((e.target as HTMLInputElement).value) || 1))} />
                </label>
                <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                  Cost (bps)
                  <input type="number" min={0} max={200} step={1} value={costBps} onInput={(e) => setCostBps(Math.max(0, Number((e.target as HTMLInputElement).value) || 0))} />
                </label>
                <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px" }}>
                  Min IS DSR
                  <input type="number" min={0} max={1} step={0.05} value={minDsr} onInput={(e) => setMinDsr(Math.min(1, Math.max(0, Number((e.target as HTMLInputElement).value) || 0)))} />
                </label>
              </div>
              <label class="sub" style={{ display: "flex", flexDirection: "column", gap: "4px", marginBottom: "8px" }}>
                Custom Research Hypothesis Prompt (optional, strictly evaluated ≤ train_cutoff_as_of)
                <input
                  type="text"
                  placeholder="e.g., Reduce turnover drag with 42-session rebalance and inverse 126d volatility weighting"
                  value={hypothesis}
                  onInput={(e) => setHypothesis((e.target as HTMLInputElement).value)}
                />
              </label>
              {!props.unlocked && (
                <div class="sub" style={{ fontSize: "11px" }}>
                  Read-only viewer mode — unlock Operator in header to launch evolutionary experiments.
                </div>
              )}
            </div>

            <div>
              <div class="sub" style={{ marginBottom: "6px" }}>
                Candidate Validation Funnel {latestExp ? `(experiment ${latestExp.experiment_id})` : "(no experiments yet)"}
              </div>
              <div class="pills">
                {FUNNEL_ORDER.map((f) => (
                  <span key={f.key} class={`verdict verdict-${(outcomeCounts[f.key] ?? 0) > 0 ? f.tone : "grey"}`}>
                    {f.label}: {outcomeCounts[f.key] ?? 0}
                  </span>
                ))}
              </div>
            </div>

            {stagedToShow.length > 0 && (
              <div>
                <div class="sub" style={{ marginBottom: "6px" }}>
                  Staged Candidates (<code>modules/strategies/_staged/</code> — promotion is explicit &amp; consumes hold-out budget)
                </div>
                <div class="slot-grid">
                  {stagedToShow.map((st) => (
                    <div key={`${st.module_id}-${st.experiment_id}`} class="slot-box slot-ready">
                      <div class="slot-head">
                        <code>{st.module_id}</code>
                        <span class="verdict verdict-green">trials N={st.trials}</span>
                      </div>
                      <div class="sub" style={{ margin: "4px 0" }}>
                        {st.title ?? st.candidate_id} · IS Sharpe{" "}
                        <b>{st.in_sample_sharpe != null ? st.in_sample_sharpe.toFixed(2) : "–"}</b> · IS DSR{" "}
                        <b>{st.in_sample_dsr != null ? st.in_sample_dsr.toFixed(3) : "–"}</b> · breakeven{" "}
                        <b>{st.breakeven_bps != null ? `${st.breakeven_bps.toFixed(1)} bps` : "–"}</b>
                      </div>
                      <div class="mono-sm" style={{ fontSize: "11px" }}>
                        qsp module promote {st.module_id}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {latestExp?.attempts && latestExp.attempts.length > 0 && (
              <div class="table-wrap">
                <table class="mini full">
                  <thead>
                    <tr>
                      <th class="n">#</th>
                      <th>Candidate</th>
                      <th>Outcome</th>
                      <th>Code SHA</th>
                      <th class="n">IS Sharpe</th>
                      <th class="n">IS DSR</th>
                      <th class="n">Breakeven</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {latestExp.attempts.map((a) => (
                      <tr key={`${latestExp.experiment_id}-${a.attempt}`}>
                        <td class="n">{a.attempt}</td>
                        <td><code>{a.candidate_id}</code></td>
                        <td>
                          <span class={`verdict verdict-${formatOutcomeTone(a.outcome)}`}>{a.outcome}</span>
                        </td>
                        <td class="sub mono-sm">{a.code_sha256.slice(0, 10)}</td>
                        <td class="n">{a.in_sample_sharpe != null ? a.in_sample_sharpe.toFixed(2) : "–"}</td>
                        <td class="n">{a.in_sample_dsr != null ? a.in_sample_dsr.toFixed(3) : "–"}</td>
                        <td class="n">{a.breakeven_bps != null ? `${a.breakeven_bps.toFixed(1)} bps` : "–"}</td>
                        <td class="sub">{a.reason}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        ) : (
          <div class="slot-box slot-unplugged">
            <div class="slot-head">
              <span class="verdict verdict-grey">
                <span class="verdict-icon" aria-hidden="true">○</span>
                Unplugged
              </span>
            </div>
            <p class="sub" style={{ margin: "6px 0" }}>
              Run <code>qsp module add rnd-alpha-lab</code> to start the autonomous R&amp;D Alpha Lab and its networkless
              sandbox. Hold-out ceiling enforcement (<code>403 holdout_protected</code>) is active on data-hub.
            </p>
            <div class="pills">
              <span class="chip">zero-key mock:// fallback</span>
              <span class="chip">qsp_egress allowlist</span>
              <span class="chip">append-only trial ledger</span>
            </div>
          </div>
        )}
      </section>

      <section class="card wide">
        <div class="card-head">
          <div>
            <h2>Evolutionary Visual Analytics</h2>
            <span class="sub">
              Charts #1–#3 · Toggle 2D/3D where a 3rd quantitative axis adds clarity · Chart #2 stays strictly orthogonal 2D
            </span>
          </div>
          <span class="chip">stage3d lazy · 0 B in main</span>
        </div>
        {(() => {
          const inferUniverse = (e: CatalogEntry): string =>
            e.asset_universe ?? (e.asset_class === "etf" ? "eur_etf_global" : e.asset_class === "crypto" ? "crypto_24_7" : "us_equities");
          const allCatEntries = catalog?.entries ?? [];
          const catEntries = universeFilter === "all"
            ? allCatEntries
            : allCatEntries.filter((e) => inferUniverse(e) === universeFilter);
          const catSeeds = catalog?.seeds ?? [];
          const dagW = 700;
          const dagH = 328;
          const layout = buildLineageLayout(catSeeds, catEntries, dagW, dagH, lineageFilter);
          const nodeMap = new Map(layout.nodes.map((n) => [n.id, n]));
          const dagGens = [...new Set(layout.nodes.map((n) => n.gen))].sort((a, b) => a - b);
          const maxGen = Math.max(1, ...layout.nodes.map((n) => n.gen));
          const minGen = dagGens[0] ?? 0;
          const colXMap = new Map<number, number>();
          layout.nodes.forEach((n) => { if (!colXMap.has(n.gen)) colXMap.set(n.gen, n.x); });
          const lineageScene3d: StageScene = {
            kind: "graph3d",
            planeLabel: "DSR = 0.50 mid-plane",
            nodes: layout.nodes.map((n, idx) => ({
              id: n.id,
              label: n.label,
              x: ((n.gen / maxGen) * 2 - 1) * 0.85,
              y: (n.dsr * 2 - 1) * 0.78,
              z: layout.nodes.length > 1 ? ((idx / (layout.nodes.length - 1)) * 2 - 1) * 0.72 : 0,
              size: n.r * 0.9,
              color: outcomeHex(n.outcome),
              meta: `G${n.gen} · DSR ${n.dsr.toFixed(3)} · ${n.outcome}`,
            })),
            edges: layout.edges.map((e) => ({ a: e.from, b: e.to, weight: e.crossover ? 0.9 : 0.45 })),
          };

          const frontierPts = [...catEntries]
            .filter((e) => e.in_sample_sharpe != null && Number.isFinite(e.in_sample_sharpe))
            .sort((a, b) => (a.cumulative_trials_n ?? a.generation ?? 0) - (b.cumulative_trials_n ?? b.generation ?? 0))
            .map((e, i) => ({
              trial: Math.max(i + 1, e.cumulative_trials_n ?? i + 1),
              sharpe: Number(e.in_sample_sharpe),
              outcome: e.status === "promoted" ? "promoted" : e.outcome,
              label: e.title ?? e.candidate_id ?? e.catalog_id,
            }));
          const maxTrial = Math.max(10, ...frontierPts.map((p) => p.trial), catalog?.cumulative_trials_n ?? 0);
          const allSrVals = frontierPts.map((p) => p.sharpe);
          const hurdleCurve = Array.from({ length: 16 }, (_, i) => {
            const t = Math.max(2, Math.round(2 + (i / 15) * (maxTrial - 2)));
            return { trial: t, sr: dsrHurdleSharpe(t, 0.25) };
          });
          const srMin = Math.min(-0.5, ...allSrVals, 0);
          const srMax = Math.max(1.6, ...allSrVals, ...hurdleCurve.map((h) => h.sr)) + 0.35;
          const fPadL = 44; const fPadR = 16; const fPadT = 30; const fPadB = 30;
          const fw = 520; const fh = 220;
          const fx = (t: number) => fPadL + ((t - 1) / Math.max(1, maxTrial - 1)) * (fw - fPadL - fPadR);
          const fy = (s: number) => fPadT + (1 - (s - srMin) / Math.max(1e-6, srMax - srMin)) * (fh - fPadT - fPadB);
          let bestSoFar = -Infinity;
          const bestPath = frontierPts
            .map((p, idx) => {
              bestSoFar = Math.max(bestSoFar, p.sharpe);
              return `${idx === 0 ? "M" : "L"}${fx(p.trial).toFixed(1)},${fy(bestSoFar).toFixed(1)}`;
            })
            .join(" ");
          const hurdlePath = hurdleCurve
            .map((h, idx) => `${idx === 0 ? "M" : "L"}${fx(h.trial).toFixed(1)},${fy(h.sr).toFixed(1)}`)
            .join(" ");

          const novPts = buildNoveltyPoints(catEntries);
          const maxBps = Math.max(20, ...novPts.map((p) => p.breakevenBps));
          const novScene3d: StageScene = {
            kind: "risk",
            axes: ["Orthogonality (1-ρ)", "IS DSR", "Breakeven bps"],
            points: novPts.map((p) => ({
              id: p.id,
              label: p.label,
              x: p.orthogonality * 2 - 1,
              y: p.dsr * 2 - 1,
              z: (p.breakevenBps / maxBps) * 2 - 1,
              size: 6 + (p.breakevenBps / maxBps) * 8,
              color: p.promotable ? "#22c55e" : outcomeHex(p.outcome),
              meta: `ρ=${p.corr.toFixed(2)} · DSR=${p.dsr.toFixed(3)} · BE=${p.breakevenBps.toFixed(1)} bps`,
            })),
            tickLabels: {
              x: ["0.0", "0.5", "1.0"],
              y: ["0.0", "0.5", "1.0"],
              z: ["0", `${Math.round(maxBps / 2)}`, `${Math.round(maxBps)}`],
            },
          };

          return (
            <div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: "6px", alignItems: "center", marginBottom: "8px" }}>
                <div class="seg" role="group" aria-label="Asset universe filter">
                  {([
                    ["all", "All Universes"],
                    ["eur_etf_global", "EUR ETF/Global"],
                    ["us_equities", "US Equities"],
                    ["crypto_24_7", "Crypto"],
                  ] as const).map(([uid, lbl]) => (
                    <button key={uid} type="button" class={universeFilter === uid ? "on" : ""} onClick={() => setUniverseFilter(uid)}>
                      {lbl}
                    </button>
                  ))}
                </div>
                <span class="sub" style={{ fontSize: "11px" }}>
                  Showing {catEntries.length} / {allCatEntries.length} catalog entries across {dagGens.map((g) => `G${g}`).join("→") || "G0"}
                </span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "12px" }}>
              {/* Chart 1: Lineage DAG / 3D Lineage Fitness Landscape */}
              <div class="slot-box" style={{ padding: "10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "6px", marginBottom: "6px" }}>
                  <span style={{ fontSize: "12px", fontWeight: 600 }}>
                    {lineage3d ? "#1 3D Lineage Fitness Landscape" : `#1 Evolutionary Lineage DAG (${dagGens.map((g) => `G${g}`).join("→") || "G0"})`}
                  </span>
                  <div style={{ display: "flex", gap: "4px", alignItems: "center" }}>
                    <div class="seg" role="group" aria-label="Lineage filter mode">
                      <button type="button" class={lineageFilter === "chains" ? "on" : ""} onClick={() => setLineageFilter("chains")}>Chains</button>
                      <button type="button" class={lineageFilter === "structural" ? "on" : ""} onClick={() => setLineageFilter("structural")}>Structural</button>
                      <button type="button" class={lineageFilter === "all" ? "on" : ""} onClick={() => setLineageFilter("all")}>All</button>
                    </div>
                    <div class="seg" role="group" aria-label="Lineage chart dimension">
                      <button type="button" class={!lineage3d ? "on" : ""} onClick={() => setLineage3d(false)}>2D</button>
                      <button type="button" class={lineage3d ? "on" : ""} onClick={() => setLineage3d(true)}>3D</button>
                    </div>
                  </div>
                </div>
                {lineage3d ? (
                  <LazyStage3D
                    scene={lineageScene3d}
                    theme={props.theme}
                    reducedMotion={reducedMotion}
                    height={240}
                    ariaLabel="3D Lineage Fitness Landscape"
                    onPick={(id) => {
                      if (catEntries.some((e) => e.catalog_id === id)) setExpandedCatId(id);
                      else useAsParentSeed(id, false);
                    }}
                  />
                ) : (
                  <svg viewBox={`0 0 ${dagW} ${dagH}`} width="100%" height={dagH} role="img" aria-label="Evolutionary Lineage DAG">
                    {dagGens.map((g) => {
                      const cx = colXMap.get(g) ?? dagW / 2;
                      return (
                        <g key={`col-${g}`}>
                          <line x1={cx} y1={24} x2={cx} y2={dagH - 10} stroke="var(--ring)" stroke-dasharray="2 4" opacity={0.45} />
                          <text x={cx} y={14} text-anchor="middle" font-size="9.5" font-weight="600" fill="var(--ink2)">
                            {g === 0 ? "G0 Seeds" : `G${g}`}
                          </text>
                        </g>
                      );
                    })}
                    {layout.edges.map((ed, i) => {
                      const a = nodeMap.get(ed.from);
                      const b = nodeMap.get(ed.to);
                      if (!a || !b) return null;
                      const mx = (a.x + b.x) / 2;
                      return (
                        <path
                          key={`${ed.from}-${ed.to}-${i}`}
                          d={`M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`}
                          fill="none"
                          stroke={ed.crossover ? "#a855f7" : ed.winner ? "#22c55e" : "var(--ink2)"}
                          stroke-width={ed.crossover ? 1.8 : ed.winner ? 1.6 : 1.0}
                          stroke-dasharray={ed.crossover ? "4 2" : undefined}
                          opacity={ed.crossover ? 0.88 : ed.winner ? 0.78 : 0.38}
                        />
                      );
                    })}
                    {layout.nodes.map((n) => {
                      const isRight = n.gen === maxGen && dagGens.length > 1;
                      const isLeft = n.gen === minGen && dagGens.length > 1;
                      const anchor = isLeft ? "end" : isRight ? "start" : "middle";
                      const tx = isLeft ? n.x - n.r - 5 : isRight ? n.x + n.r + 5 : n.x;
                      const ty = isLeft || isRight ? n.y + 3 : n.y - n.r - 4;
                      return (
                        <g
                          key={n.id}
                          style={{ cursor: "pointer" }}
                          onClick={() => {
                            if (n.isSeed) {
                              setMutParent(n.id);
                              useAsParentSeed(n.id, false);
                            } else {
                              setExpandedCatId(n.id);
                            }
                          }}
                        >
                          <title>{`G${n.gen} · ${n.id}${n.chainLabel ? ` · ${n.chainLabel}` : ""} · DSR ${n.dsr.toFixed(3)} · ${n.outcome}`}</title>
                          <circle
                            cx={n.x}
                            cy={n.y}
                            r={n.r}
                            fill={outcomeHex(n.outcome)}
                            stroke="var(--surface)"
                            stroke-width={expandedCatId === n.id ? 2.5 : 1.2}
                          />
                          {n.showLabel && (
                            <text x={tx} y={ty} text-anchor={anchor} font-size="8.5" fill="var(--ink)">
                              {n.label}
                            </text>
                          )}
                        </g>
                      );
                    })}
                    {layout.nodes.length === 0 && (
                      <text x={dagW / 2} y={dagH / 2} text-anchor="middle" font-size="11" fill="var(--ink2)">
                        No lineage nodes yet
                      </text>
                    )}
                  </svg>
                )}
              </div>

              {/* Chart 2: Strictly Orthogonal 2D Fitness Frontier vs Rising DSR Hurdle */}
              <div class="slot-box" style={{ padding: "10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "6px" }}>
                  <span style={{ fontSize: "12px", fontWeight: 600 }}>#2 Fitness Frontier vs. Rising DSR Hurdle</span>
                  <span class="chip">2D · sqrt(2 ln N)</span>
                </div>
                <svg viewBox={`0 0 ${fw} ${fh}`} width="100%" height="220" role="img" aria-label="Evolutionary Fitness Frontier vs Rising DSR Hurdle">
                  <line x1={fPadL} y1={fPadT} x2={fPadL} y2={fh - fPadB} stroke="var(--ring)" />
                  <line x1={fPadL} y1={fh - fPadB} x2={fw - fPadR} y2={fh - fPadB} stroke="var(--ring)" />
                  <line x1={fPadL} y1={fy(0)} x2={fw - fPadR} y2={fy(0)} stroke="var(--ink2)" stroke-dasharray="2 3" opacity={0.5} />
                  <path d={hurdlePath} fill="none" stroke="#f59e0b" stroke-width={1.6} stroke-dasharray="5 3" />
                  <text x={fPadL + 6} y={14} text-anchor="start" font-size="8.5" fill="#f59e0b">
                    Rising DSR = 0.95 Hurdle (sqrt(2 ln N))
                  </text>
                  {bestPath && <path d={bestPath} fill="none" stroke="#22c55e" stroke-width={1.8} />}
                  {frontierPts.map((p, idx) => (
                    <circle key={`${p.label}-${idx}`} cx={fx(p.trial)} cy={fy(p.sharpe)} r={4} fill={outcomeHex(p.outcome)} opacity={0.9}>
                      <title>{`${p.label} · N=${p.trial} · IS Sharpe=${p.sharpe.toFixed(2)}`}</title>
                    </circle>
                  ))}
                  <text x={fPadL - 6} y={fPadT + 4} text-anchor="end" font-size="8.5" fill="var(--ink2)">{srMax.toFixed(1)}</text>
                  <text x={fPadL - 6} y={fh - fPadB} text-anchor="end" font-size="8.5" fill="var(--ink2)">{srMin.toFixed(1)}</text>
                  <text x={(fPadL + fw - fPadR) / 2} y={fh - 8} text-anchor="middle" font-size="9" fill="var(--ink2)">
                    Cumulative Trial Ledger Index (1..{maxTrial})
                  </text>
                </svg>
              </div>

              {/* Chart 3: Novelty Quadrant / 3D Novelty · DSR · Breakeven Cube */}
              <div class="slot-box" style={{ padding: "10px", border: "1px solid var(--border)", borderRadius: "8px" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "6px", marginBottom: "6px" }}>
                  <span style={{ fontSize: "12px", fontWeight: 600 }}>
                    {novelty3d ? "#3 3D Novelty · DSR · Breakeven Cube" : "#3 Alpha Novelty & DSR Quadrant (2D)"}
                  </span>
                  <div class="seg" role="group" aria-label="Novelty chart dimension">
                    <button type="button" class={!novelty3d ? "on" : ""} onClick={() => setNovelty3d(false)}>2D</button>
                    <button type="button" class={novelty3d ? "on" : ""} onClick={() => setNovelty3d(true)}>3D</button>
                  </div>
                </div>
                {novelty3d ? (
                  <LazyStage3D
                    scene={novScene3d}
                    theme={props.theme}
                    reducedMotion={reducedMotion}
                    height={220}
                    ariaLabel="3D Novelty DSR Breakeven Cube"
                    onPick={(id) => setExpandedCatId(id)}
                  />
                ) : (
                  <svg viewBox="0 0 520 220" width="100%" height="220" role="img" aria-label="Alpha Novelty and DSR Quadrant">
                    <rect x={44} y={26} width={(486 - 44) * 0.85} height={Math.max(8, (186 - 26) * 0.05)} fill="#22c55e" opacity={0.18} />
                    <line x1={44} y1={26} x2={44} y2={186} stroke="var(--ring)" />
                    <line x1={44} y1={186} x2={486} y2={186} stroke="var(--ring)" />
                    <line x1={44 + (486 - 44) * 0.85} y1={26} x2={44 + (486 - 44) * 0.85} y2={186} stroke="#f59e0b" stroke-dasharray="4 3" />
                    <line x1={44} y1={186 - 0.95 * (186 - 26)} x2={486} y2={186 - 0.95 * (186 - 26)} stroke="#22c55e" stroke-dasharray="4 3" />
                    {novPts.map((p) => {
                      const cx = 44 + p.corr * (486 - 44);
                      const cy = 186 - p.dsr * (186 - 26);
                      const rad = 4 + Math.min(10, (p.breakevenBps / maxBps) * 9);
                      return (
                        <circle key={p.id} cx={cx} cy={cy} r={rad} fill={outcomeHex(p.outcome)} opacity={0.82} stroke="var(--surface)" stroke-width={1}>
                          <title>{`${p.label} · ρ=${p.corr.toFixed(2)} · DSR=${p.dsr.toFixed(3)} · BE=${p.breakevenBps.toFixed(1)} bps`}</title>
                        </circle>
                      );
                    })}
                    <text x={44} y={14} font-size="8.5" fill="#22c55e">Promotable Orthogonal Alpha (ρ≤0.85, DSR≥0.95)</text>
                    <text x={44 + (486 - 44) * 0.85 - 6} y={197} text-anchor="end" font-size="8" fill="#f59e0b">Clone gate 0.85</text>
                    <text x={265} y={211} text-anchor="middle" font-size="9" fill="var(--ink2)">max_corr_existing (bubble size = breakeven bps)</text>
                  </svg>
                )}
              </div>
              </div>
            </div>
          );
        })()}
      </section>

      <section class="card wide">
        <div class="card-head">
          <h2>Growing Strategy Catalog (Two-Tier)</h2>
          <span class="sub">
            Tier 1 Catalog: {catalog?.entries?.length ?? 0} entries · <b>{(catalog?.catalog_ram_overhead_mib ?? 0).toFixed(0)} MiB</b> extra container RAM
            {" "}· Tier 2 Promoted Fleet: {catalog?.active_promoted_count ?? 0}
            {" "}· Cumulative Trial Ledger N = {catalog?.cumulative_trials_n ?? rnd?.ledger?.n_trials ?? 0}
          </span>
        </div>
        {(catalog?.entries?.length ?? 0) > 0 ? (() => {
          const allEntries = catalog?.entries ?? [];
          const q = catSearch.trim().toLowerCase();
          const gens = Array.from(new Set(allEntries.map((e) => String(e.generation)))).sort();
          const filtered = allEntries
            .filter((e) => {
              if (universeFilter !== "all") {
                const u = e.asset_universe ?? (e.asset_class === "etf" ? "eur_etf_global" : e.asset_class === "crypto" ? "crypto_24_7" : "us_equities");
                if (u !== universeFilter) return false;
              }
              if (catGen !== "all" && String(e.generation) !== catGen) return false;
              if (catOutcome === "promoted" && e.status !== "promoted" && e.status !== "staged") return false;
              if (catOutcome === "upgrade" && e.classification !== "CHAMPION_UPGRADE") return false;
              if (catOutcome === "offspring" && e.classification !== "ORTHOGONAL_OFFSPRING") return false;
              if (catOutcome === "rejected" && (e.status === "promoted" || e.status === "staged" || e.classification === "CHAMPION_UPGRADE" || e.classification === "ORTHOGONAL_OFFSPRING")) return false;
              if (q) {
                const hay = `${e.catalog_id} ${e.candidate_id ?? ""} ${e.title ?? ""} ${(e.parent_ids ?? []).join(" ")} ${e.operator_id ?? ""} ${e.operator_badge ?? ""}`.toLowerCase();
                if (!hay.includes(q)) return false;
              }
              return true;
            });
          const sorted = [...filtered].sort((a, b) => {
            if (catSort === "sharpe") return (b.in_sample_sharpe ?? -999) - (a.in_sample_sharpe ?? -999);
            if (catSort === "dsr") return (b.in_sample_dsr ?? -999) - (a.in_sample_dsr ?? -999);
            if (catSort === "plateau") return (b.plateau?.plateau_stability_score ?? -999) - (a.plateau?.plateau_stability_score ?? -999);
            if (catSort === "corr") return (a.max_corr_existing ?? 999) - (b.max_corr_existing ?? 999);
            return 0;
          });
          const shown = catLimit > 0 ? sorted.slice(0, catLimit) : sorted;
          return (
          <div>
            <div class="pf-filter-row" style={{ marginBottom: 8 }}>
              <input
                type="search"
                aria-label="Search strategy catalog"
                placeholder="Search ID (e.g. llm_01_0f36d6, ccbbe02672:1), title, parent, operator…"
                value={catSearch}
                onInput={(e) => setCatSearch((e.target as HTMLInputElement).value)}
              />
              <select aria-label="Filter catalog outcome" value={catOutcome} onChange={(e) => setCatOutcome((e.target as HTMLSelectElement).value as typeof catOutcome)}>
                <option value="all">All outcomes</option>
                <option value="promoted">Tier 2 Active/Staged</option>
                <option value="upgrade">Champion Upgrade</option>
                <option value="offspring">Orthogonal Offspring</option>
                <option value="rejected">Rejected / Below bar</option>
              </select>
              <select aria-label="Filter catalog generation" value={catGen} onChange={(e) => setCatGen((e.target as HTMLSelectElement).value)}>
                <option value="all">All Gen</option>
                {gens.map((g) => <option key={g} value={g}>G{g}</option>)}
              </select>
              <select aria-label="Sort catalog" value={catSort} onChange={(e) => setCatSort((e.target as HTMLSelectElement).value as typeof catSort)}>
                <option value="default">Sort: Catalog order</option>
                <option value="sharpe">Sort: Sharpe ↓</option>
                <option value="dsr">Sort: DSR ↓</option>
                <option value="plateau">Sort: Plateau ↓</option>
                <option value="corr">Sort: Lowest ρ ↑</option>
              </select>
              <select aria-label="Catalog page size" value={String(catLimit)} onChange={(e) => setCatLimit(Number((e.target as HTMLSelectElement).value))}>
                <option value="25">25 rows</option>
                <option value="50">50 rows</option>
                <option value="0">All ({sorted.length})</option>
              </select>
              <span class="sub">Showing {shown.length} of {sorted.length}</span>
            </div>
            <div class="table-wrap">
              <table class="mini full" style={{ fontSize: "11.5px" }}>
                <thead>
                  <tr>
                    <th style={{ padding: "5px 6px" }}>Gen / Operator</th>
                    <th style={{ padding: "5px 6px" }}>Candidate</th>
                    <th style={{ padding: "5px 6px" }}>Path / Outcome</th>
                    <th class="n" style={{ padding: "5px 6px" }}>Sharpe</th>
                    <th class="n" style={{ padding: "5px 6px" }}>DSR</th>
                    <th class="n" style={{ padding: "5px 6px" }} title="Parameter count delta (negative = simpler pruned model)">Δ Params</th>
                    <th class="n" style={{ padding: "5px 6px" }} title="±15–20% neighborhood plateau stability score (rejects fragile peaks < 0.55)">Plateau</th>
                    <th class="n" style={{ padding: "5px 6px" }}>Turn.</th>
                    <th class="n" style={{ padding: "5px 6px" }}>ρ max</th>
                    <th style={{ padding: "5px 6px", whiteSpace: "nowrap" }}>Tier</th>
                  </tr>
                </thead>
                <tbody>
                  {shown.map((entry) => {
                  const open = expandedCatId === entry.catalog_id;
                  const clsBadge = entry.classification
                    ? formatClassificationBadge(entry.classification, entry.classification_reason)
                    : null;
                  const platScore = entry.plateau?.plateau_stability_score;
                  const platTone = formatPlateauTone(platScore, entry.plateau?.passed);
                  return (
                    <>
                      <tr
                        key={entry.catalog_id}
                        style={{ cursor: "pointer" }}
                        onClick={() => setExpandedCatId(open ? null : entry.catalog_id)}
                      >
                        <td>
                          <span class="chip">G{entry.generation}</span>{" "}
                          <span class="chip" title={entry.operator_id ?? entry.evolution_mode}>
                            {entry.operator_id ? formatOperatorBadge(entry.operator_id) : entry.evolution_mode}
                          </span>
                        </td>
                        <td>
                          <b>{entry.title ?? entry.candidate_id}</b>
                          <div class="sub mono-sm" style={{ fontSize: "10px" }}>
                            {entry.catalog_id}
                            {entry.candidate_id && entry.candidate_id !== entry.title ? ` · ${entry.candidate_id}` : ""}
                            {entry.parent_ids?.length ? ` ← ${entry.parent_ids.join(" × ")}` : ""}
                            {entry.operator_chain && entry.operator_chain.length > 1
                              ? ` · [${entry.operator_chain.map((op) => formatOperatorBadge(op)).join(" → ")}]`
                              : ""}
                          </div>
                        </td>
                        <td>
                          {clsBadge ? (
                            <span
                              class={`verdict verdict-${clsBadge.tone}`}
                              title={`${entry.classification}: ${entry.classification_reason ?? ""}`}
                            >
                              {clsBadge.label}
                            </span>
                          ) : (
                            <span class={`verdict verdict-${formatOutcomeTone(entry.outcome)}`}>{entry.outcome}</span>
                          )}
                        </td>
                        <td class="n">
                          {entry.in_sample_sharpe != null ? entry.in_sample_sharpe.toFixed(2) : "–"}
                          {entry.delta_sharpe != null && <div class="sub" style={{ fontSize: "10px" }}>{fmtDelta(entry.delta_sharpe, 2)}</div>}
                        </td>
                        <td class="n">
                          {entry.in_sample_dsr != null ? entry.in_sample_dsr.toFixed(3) : "–"}
                          {entry.delta_dsr != null && <div class="sub" style={{ fontSize: "10px" }}>{fmtDelta(entry.delta_dsr, 3)}</div>}
                        </td>
                        <td class="n">
                          {entry.delta_params != null ? (entry.delta_params > 0 ? `+${entry.delta_params}` : String(entry.delta_params)) : "–"}
                        </td>
                        <td class="n">
                          {platScore != null ? (
                            <span
                              class={`verdict verdict-${platTone}`}
                              style={{ fontSize: "10px", padding: "1px 5px" }}
                              title={`PARAMETER_PLATEAU_CHECK (±15–20%): ${entry.plateau?.reason ?? ""}`}
                            >
                              {platScore.toFixed(2)}
                            </span>
                          ) : "–"}
                        </td>
                        <td class="n">
                          {entry.ann_turnover != null ? entry.ann_turnover.toFixed(2) : "–"}
                          {entry.turnover_saved_pct != null && Math.abs(entry.turnover_saved_pct) <= 300 && (
                            <div class="sub" style={{ fontSize: "10px" }}>
                              {entry.turnover_saved_pct >= 0 ? `−${entry.turnover_saved_pct.toFixed(0)}% TO` : `+${Math.abs(entry.turnover_saved_pct).toFixed(0)}% TO`}
                            </div>
                          )}
                          {entry.turnover_saved_pct != null && Math.abs(entry.turnover_saved_pct) > 300 && (
                            <div class="sub" style={{ fontSize: "10px" }} title={`Raw ratio ${entry.turnover_saved_pct.toFixed(1)}% (low parent turnover)`}>— TO</div>
                          )}
                        </td>
                        <td class={`n ${(entry.max_corr_existing ?? 0) > 0.85 ? "warn-text" : ""}`}>
                          {entry.max_corr_existing != null ? entry.max_corr_existing.toFixed(3) : "–"}
                        </td>
                        <td style={{ padding: "5px 6px", whiteSpace: "nowrap" }}>
                          <span class="chip" style={{ whiteSpace: "nowrap", fontSize: "10.5px", padding: "2px 6px" }}>
                            {entry.status === "promoted" ? "Tier 2 · Active" : entry.status === "staged" ? "Tier 2 · Staged" : entry.status === "archived" ? "Archived" : "Tier 1 · 0 MiB"}
                          </span>
                        </td>
                      </tr>
                      {open && (
                        <tr key={`${entry.catalog_id}-detail`}>
                          <td colSpan={10} style={{ background: "var(--surface-2, rgba(255,255,255,0.03))", padding: "12px" }}>
                            {entry.parent_metrics && entry.mutant_metrics && (
                              <div class="kpi-strip" style={{ marginBottom: "8px" }}>
                                <div class="stat-tile">
                                  <div class="sub">Gross SR</div>
                                  <div class="stat-val-sm">
                                    {entry.parent_metrics.gross_sharpe != null ? entry.parent_metrics.gross_sharpe.toFixed(2) : "–"}
                                    {" → "}
                                    {entry.mutant_metrics.gross_sharpe != null ? entry.mutant_metrics.gross_sharpe.toFixed(2) : "–"}
                                  </div>
                                </div>
                                <div class="stat-tile">
                                  <div class="sub">Net Fees SR</div>
                                  <div class="stat-val-sm">
                                    {entry.parent_metrics.net_sharpe != null ? entry.parent_metrics.net_sharpe.toFixed(2) : "–"}
                                    {" → "}
                                    {entry.mutant_metrics.net_sharpe != null ? entry.mutant_metrics.net_sharpe.toFixed(2) : "–"}
                                  </div>
                                </div>
                                <div class="stat-tile">
                                  <div class="sub">After DE-Tax SR</div>
                                  <div class="stat-val-sm">
                                    {entry.parent_metrics.after_tax_sharpe != null ? entry.parent_metrics.after_tax_sharpe.toFixed(2) : "–"}
                                    {" → "}
                                    {entry.mutant_metrics.after_tax_sharpe != null ? entry.mutant_metrics.after_tax_sharpe.toFixed(2) : "–"}
                                  </div>
                                </div>
                                <div class="stat-tile">
                                  <div class="sub">Turnover Saved</div>
                                  <div class="stat-val-sm">{entry.turnover_saved_pct != null ? `${entry.turnover_saved_pct.toFixed(1)}%` : "–"}</div>
                                </div>
                                <div class="stat-tile">
                                  <div class="sub">ρ_parent / ρ_others</div>
                                  <div class="stat-val-sm">
                                    {entry.corr_parent != null ? entry.corr_parent.toFixed(2) : "–"}
                                    {" / "}
                                    {entry.max_corr_others != null ? entry.max_corr_others.toFixed(2) : "–"}
                                  </div>
                                </div>
                                <div class="stat-tile">
                                  <div class="sub">FF5 α t / S4 ΔSR</div>
                                  <div class="stat-val-sm">
                                    {entry.ff5_alpha_t != null ? entry.ff5_alpha_t.toFixed(2) : "–"}
                                    {" / "}
                                    {entry.alloc_delta_sr != null ? fmtDelta(entry.alloc_delta_sr, 2) : "–"}
                                  </div>
                                </div>
                              </div>
                            )}
                            <div style={{ display: "flex", flexWrap: "wrap", gap: "8px", alignItems: "center", marginBottom: "8px" }}>
                              <span class="chip">Lineage: G{entry.generation} · {entry.evolution_mode}</span>{" "}
                              <span class="chip">Trial Ledger N={entry.cumulative_trials_n ?? "–"}</span>{" "}
                              {entry.most_correlated_id && (
                                <span class="chip">Nearest: {entry.most_correlated_id} (ρ={entry.max_corr_existing?.toFixed(3) ?? "–"})</span>
                              )}
                              <button type="button" class="primary pf-mini-btn" onClick={() => useAsParentSeed(entry.catalog_id, false)}>
                                Use as Parent Seed (A)
                              </button>
                              {entry.classification && entry.classification !== "REJECTED_MUTANT" && (entry.generation ?? 1) < 4 && (
                                <button
                                  type="button"
                                  class="primary pf-mini-btn"
                                  onClick={() => {
                                    setMutParent(entry.catalog_id);
                                    mutLabRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
                                  }}
                                >
                                  Chain →
                                </button>
                              )}
                              <button type="button" class="ghost pf-mini-btn" onClick={() => useAsParentSeed(entry.catalog_id, true)}>
                                Set as Parent B
                              </button>
                              {props.unlocked && (
                                <button type="button" class="ghost pf-mini-btn" onClick={() => toggleArchive(entry.catalog_id, entry.status !== "archived")}>
                                  {entry.status === "archived" ? "Restore" : "Archive"}
                                </button>
                              )}
                            </div>
                            {entry.hypothesis && <div class="sub" style={{ marginBottom: "6px" }}>Hypothesis: {entry.hypothesis}</div>}
                            {entry.reason && <div class="sub" style={{ marginBottom: "8px" }}>Gate reason: {entry.reason}</div>}
                            {entry.equity_v && entry.equity_v.length >= 2 && (() => {
                              const parentCurves = (entry.parent_ids ?? [])
                                .map((pid) => (catalog?.entries ?? []).find((x) => x.catalog_id === pid && (x.equity_v?.length ?? 0) >= 2))
                                .filter((x): x is CatalogEntry => Boolean(x));
                              const normEq = (arr: number[]) => {
                                const b = arr[0] || 1;
                                return arr.map((v) => v / b);
                              };
                              const toDd = (arr: number[]) => {
                                let pk = -Infinity;
                                return arr.map((v) => {
                                  pk = Math.max(pk, v);
                                  return pk > 0 ? ((v / pk) - 1) * 100 : 0;
                                });
                              };
                              const childEq = normEq(entry.equity_v);
                              const childDd = toDd(childEq);
                              const pEqs = parentCurves.length > 0
                                ? parentCurves.map((pc) => normEq(pc.equity_v ?? []))
                                : (entry.parent_equity_v && entry.parent_equity_v.length >= 2 ? [normEq(entry.parent_equity_v)] : []);
                              const pDds = pEqs.map(toDd);
                              const allEq = [...childEq, ...pEqs.flat()];
                              const eMin = Math.min(...allEq);
                              const eMax = Math.max(...allEq, eMin + 1e-4);
                              const allDd = [...childDd, ...pDds.flat(), 0];
                              const dMin = Math.min(-1, ...allDd);
                              const lineFor = (vals: number[], w: number, h: number, lo: number, hi: number) =>
                                vals.map((v, i) => {
                                  const x = 36 + (i / Math.max(1, vals.length - 1)) * (w - 46);
                                  const y = 10 + (1 - (v - lo) / Math.max(1e-6, hi - lo)) * (h - 22);
                                  return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                                }).join(" ");
                              return (
                                <div style={{ marginBottom: "10px", padding: "8px", border: "1px solid var(--border)", borderRadius: "6px" }}>
                                  <div class="sub" style={{ marginBottom: "4px", display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "6px" }}>
                                    <span><b>#4 Parent-vs.-Child Pre-Cutoff Equity &amp; Underwater Drawdown</b></span>
                                    <span class="chip" style={{ fontSize: "10px", whiteSpace: "nowrap" }}>Pre-cutoff IS window (0 hold-out bars)</span>
                                  </div>
                                  <div class="dsp-legend" style={{ marginBottom: "4px", fontSize: "10px" }}>
                                    <span class="dsp-leg-item"><span class="swatch" style={{ background: "#22c55e" }} />Child Equity</span>
                                    <span class="dsp-leg-item"><span class="swatch" style={{ background: "#60a5fa" }} />Parent A</span>
                                    <span class="dsp-leg-item"><span class="swatch" style={{ background: "#a855f7" }} />Parent B</span>
                                    <span class="dsp-leg-item"><span class="swatch" style={{ background: "#ef4444" }} />Child DD</span>
                                  </div>
                                  <svg viewBox="0 0 600 92" width="100%" height="92" role="img" aria-label="Pre-Cutoff Net Equity Overlay">
                                    <line x1="36" y1="10" x2="36" y2="80" stroke="var(--ring)" />
                                    <line x1="36" y1="80" x2="590" y2="80" stroke="var(--ring)" />
                                    {pEqs.map((pe, idx) => (
                                      <path key={idx} d={lineFor(pe, 600, 92, eMin, eMax)} fill="none" stroke={idx === 0 ? "#60a5fa" : "#a855f7"} stroke-width="1.2" stroke-dasharray="4 2" />
                                    ))}
                                    <path d={lineFor(childEq, 600, 92, eMin, eMax)} fill="none" stroke="#22c55e" stroke-width="1.8" />
                                    <text x="32" y="16" text-anchor="end" font-size="8" fill="var(--ink2)">{eMax.toFixed(2)}x</text>
                                    <text x="32" y="80" text-anchor="end" font-size="8" fill="var(--ink2)">{eMin.toFixed(2)}x</text>
                                  </svg>
                                  <svg viewBox="0 0 600 66" width="100%" height="66" role="img" aria-label="Underwater Drawdown Overlay">
                                    <line x1="36" y1="8" x2="36" y2="54" stroke="var(--ring)" />
                                    <line x1="36" y1="10" x2="590" y2="10" stroke="var(--ink2)" stroke-dasharray="2 2" opacity="0.5" />
                                    {pDds.map((pd, idx) => (
                                      <path key={idx} d={lineFor(pd, 600, 66, dMin, 0)} fill="none" stroke={idx === 0 ? "#60a5fa" : "#a855f7"} stroke-width="1.1" stroke-dasharray="4 2" />
                                    ))}
                                    <path d={lineFor(childDd, 600, 66, dMin, 0)} fill="none" stroke="#ef4444" stroke-width="1.4" />
                                    <text x="32" y="14" text-anchor="end" font-size="8" fill="var(--ink2)">0%</text>
                                    <text x="32" y="54" text-anchor="end" font-size="8" fill="var(--ink2)">{dMin.toFixed(0)}%</text>
                                  </svg>
                                </div>
                              );
                            })()}
                            <div style={{ display: "grid", gridTemplateColumns: entry.parent_diff ? "minmax(0, 1fr) minmax(0, 1fr)" : "minmax(0, 1fr)", gap: "10px", maxWidth: "100%", overflow: "hidden" }}>
                              <div style={{ minWidth: 0 }}>
                                <div class="sub" style={{ marginBottom: "4px" }}>Python <code>weights(view, params=None)</code></div>
                                <pre style={{ margin: 0, padding: "8px", maxHeight: "220px", maxWidth: "100%", overflow: "auto", fontSize: "11px", border: "1px solid var(--border)", borderRadius: "6px" }}>
                                  <code>{entry.code ?? "# code unavailable"}</code>
                                </pre>
                              </div>
                              {entry.parent_diff && (
                                <div style={{ minWidth: 0 }}>
                                  <div class="sub" style={{ marginBottom: "4px" }}>Unified Diff vs. Parent A</div>
                                  <pre style={{ margin: 0, padding: "8px", maxHeight: "220px", maxWidth: "100%", overflow: "auto", fontSize: "11px", border: "1px solid var(--border)", borderRadius: "6px" }}>
                                    <code>{entry.parent_diff}</code>
                                  </pre>
                                </div>
                              )}
                            </div>
                          </td>
                        </tr>
                      )}
                    </>
                  );
                })}
              </tbody>
            </table>
          </div>
          </div>
          );
        })() : (
          <div class="empty">No catalog entries recorded yet. Launch an evolutionary experiment above (0, 1, or 2 parents) to populate Tier 1 at 0 MiB extra container RAM.</div>
        )}
      </section>

      <section class="card wide">
        <div class="card-head">
          <h2>Per-Capability Coverage</h2>
          <span class="sub">{caps.length} capabilities in active snapshot</span>
        </div>
        {caps.length > 0 ? (
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Capability</th>
                  <th>Source</th>
                  <th>Mode</th>
                  <th class="n">Rows</th>
                  <th class="n">Symbols</th>
                  <th>Min Event Time</th>
                  <th>Max Event Time</th>
                  <th class="n">Quarantined</th>
                </tr>
              </thead>
              <tbody>
                {caps.map(([cap, info]) => (
                  <tr key={cap}>
                    <td><code>{cap}</code></td>
                    <td>{info.source ?? "–"}</td>
                    <td class="sub">{info.data_mode ?? activeManifest?.data_mode ?? "–"}</td>
                    <td class="n">{info.rows.toLocaleString()}</td>
                    <td class="n">{info.symbols}</td>
                    <td class="sub">{info.min_event_time.slice(0, 10)}</td>
                    <td class="sub">{info.max_event_time.slice(0, 10)}</td>
                    <td class={`n ${info.quarantined > 0 ? "warn-text" : ""}`}>{info.quarantined}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div class="empty">No capability partitions recorded in the active snapshot.</div>
        )}
      </section>

      <section class="card wide">
        <div class="card-head">
          <h2>Quarantine Inspector</h2>
          <div class="dh-filter">
            <span class="sub">
              {health ? `${health.quarantine.total_distinct} store total (${activeManifest?.quarantined ?? 0} in latest snapshot)` : "–"}
            </span>
            <select
              aria-label="Filter quarantine by capability"
              value={capFilter}
              onChange={(e) => setCapFilter((e.target as HTMLSelectElement).value)}
            >
              <option value="">All capabilities</option>
              {allQuarantineCaps.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
        </div>
        {qCapsToShow.length > 0 ? (
          <div class="drawer-stack">
            {qCapsToShow.map(([cap, q]) => {
              const cols = q.latest.length ? Object.keys(q.latest[0]) : [];
              return (
                <div key={cap} class="quarantine-cap">
                  <div class="quarantine-head">
                    <code>{cap}</code>
                    <span class="sub">
                      {q.distinct_rows} distinct · {q.rows} total · {q.deliveries} deliveries
                    </span>
                    <div class="pills">
                      {Object.entries(q.reasons).map(([reason, count]) => (
                        <span key={reason} class="chip">{reason}: {count}</span>
                      ))}
                    </div>
                  </div>
                  {q.latest.length > 0 && (
                    <div class="table-wrap">
                      <table class="mini full">
                        <thead>
                          <tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr>
                        </thead>
                        <tbody>
                          {q.latest.slice(0, 25).map((row, idx) => (
                            <tr key={idx}>
                              {cols.map((c) => (
                                <td key={c} class={c === "reason" ? "bad-text" : "sub"}>
                                  {row[c] == null ? "–" : String(row[c])}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        ) : (
          <div class="empty">Zero quarantined rows — ingest validation passed cleanly.</div>
        )}
      </section>

      <section class="card wide">
        <div class="card-head">
          <h2>Trial-Ledger Integrity</h2>
          <span class="sub">append-only SHA-256 hash chains</span>
        </div>
        {ledgerEntries.length > 0 ? (
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Module</th>
                  <th>Chain Status</th>
                  <th class="n">Lines</th>
                  <th class="n">Distinct Trials (N)</th>
                  <th class="n">Evaluations</th>
                </tr>
              </thead>
              <tbody>
                {ledgerEntries.map(([mid, l]) => (
                  <tr key={mid}>
                    <td><code>{mid}</code></td>
                    <td>
                      <span class={`verdict verdict-${l.intact ? "green" : "red"}`}>
                        <span class="verdict-icon" aria-hidden="true">{l.intact ? "✓" : "✕"}</span>
                        {l.intact ? "Intact" : "Corrupted"}
                      </span>
                    </td>
                    <td class="n">{l.lines}</td>
                    <td class="n">{l.n_trials}</td>
                    <td class="n">{l.evaluations}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div class="empty">No trial ledger files recorded yet.</div>
        )}
      </section>
    </main>
  );
}
