// Lazy-loaded Executive Bento-Cockpit Overview tab (M8.5, Gate G13, PLAN.md §3.8).
// Displays strictly live platform data — zero placeholder figures or synthetic stand-ins.

import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  api,
  type Controls,
  type DailyCheckDoc,
  type DataHealthResponse,
  type DspIndexSeries,
  type EvaluationDoc,
  getAdminToken,
  type LiveReconciliationDoc,
  type Module,
  type PipelineStatus,
  type PlatformContext,
  type PlatformState,
  type PortfolioMetaResponse,
  type RegimePulse,
  type ShadowStatusDoc,
  type Summary,
  type Timeseries,
  type Topology,
  topologyApi,
  type Validation,
} from "./api";
import { EquityAndDrawdown, rebaseBenchmarkSeries } from "./charts";
import type { DrawerTab } from "./drawer";
import type { StageHandle, StageHover, StagePlane, StageScene } from "./stage3d";
import { seriesColor, type Theme } from "./theme";

type Activity = { ts: string; event: string; text: string };
type GuidedPreset = "oos" | "stress" | "timetravel" | "katex" | "map";
type StageMode = "risk" | "radar" | "vault" | "2d";

type AnalyzeSnapshot = {
  meta: {
    portfolio_id: string;
    authoritative_total_eur: number;
    position_count?: number;
    is_private: boolean;
    warnings: string[];
    available_portfolios?: string[];
  } | null;
  holdings?: { symbol: string }[];
  etf_overlaps?: { etf_a: string; etf_b: string; weight_overlap: number; warning: boolean }[];
  correlation_clusters?: { symbols: string[]; weight: number; mean_corr: number }[];
};

const PROOF_BUTTONS: { id: GuidedPreset; label: string; sub: string }[] = [
  { id: "oos", label: "Post-2023 OOS", sub: "Allocator hold-out & verdict" },
  { id: "stress", label: "Cost & Capacity Stress", sub: "50 bps · $10M AUM impact" },
  { id: "timetravel", label: "Bitemporal Time-Travel", sub: "Jump as_of to revision" },
  { id: "katex", label: "Allocator KaTeX", sub: "Formal dual-layer equations" },
  { id: "map", label: "Zero-Trust Network Map", sub: "ELK topology & Iso 3D" },
];

function fmtPct(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtNum(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return v.toFixed(digits);
}

function fmtSigned(v: number | null | undefined, digits = 3): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return `${v >= 0 ? "+" : ""}${v.toFixed(digits)}`;
}

function fmtEur(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return `${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} €`;
}

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
}

function handleTileMove(e: PointerEvent) {
  if (prefersReducedMotion()) return;
  const el = e.currentTarget as HTMLElement;
  const r = el.getBoundingClientRect();
  if (r.width <= 0 || r.height <= 0) return;
  const px = (e.clientX - r.left) / r.width - 0.5;
  const py = (e.clientY - r.top) / r.height - 0.5;
  const ry = Math.max(-3.5, Math.min(3.5, px * 7));
  const rx = Math.max(-3.5, Math.min(3.5, -py * 7));
  el.style.setProperty("--rx", `${rx.toFixed(2)}deg`);
  el.style.setProperty("--ry", `${ry.toFixed(2)}deg`);
}

function handleTileLeave(e: PointerEvent) {
  const el = e.currentTarget as HTMLElement;
  el.style.setProperty("--rx", "0deg");
  el.style.setProperty("--ry", "0deg");
}

function verdictClass(decision: string | null | undefined): string {
  if (decision === "fund") return "verdict-green";
  if (decision === "watch") return "verdict-yellow";
  if (decision === "reject") return "verdict-red";
  return "verdict-grey";
}

function shortStageLabel(moduleId: string, label: string): string {
  const known: Record<string, string> = {
    "strat-cluster-momentum": "Cluster Mom",
    "strat-garch-breakout": "GARCH Bkout",
    "strat-garch-intraday": "GARCH Intra",
    "strat-sentiment": "Sentiment",
    "strat-trend-carry": "Trend+Carry",
    "strat-dsp-kalman": "DSP Kalman",
    "strat-macro-etf-rotator": "Macro ETF",
    "strat-residual-momentum": "Resid. Mom",
    allocator: "Allocator S4",
    "portfolio-optimizer": "Port. Opt",
  };
  return known[moduleId] ?? (label.length > 14 ? `${label.slice(0, 13)}…` : label);
}

function normArray(values: number[]): number[] {
  if (!values.length) return [];
  const fin = values.filter((v) => Number.isFinite(v));
  if (!fin.length) return values.map(() => 0);
  const lo = Math.min(...fin);
  const hi = Math.max(...fin);
  const span = hi - lo;
  if (span <= 1e-12) return values.map(() => 0);
  return values.map((v) => (Number.isFinite(v) ? ((v - lo) / span) * 2 - 1 : 0));
}

export default function OverviewTab(props: {
  modules: Module[];
  state: PlatformState | null;
  context: PlatformContext | null;
  theme: Theme;
  unlocked: boolean;
  controls: Controls;
  summary: Summary | null;
  series: Timeseries | null;
  validation: Validation | null;
  latency: number | null;
  activity: Activity[];
  live: boolean;
  snapshotHash: string | null;
  tick: number;
  onInspect: (moduleId: string, label?: string, color?: string | null, tab?: DrawerTab) => void;
  onGuided: (preset: GuidedPreset) => void;
  onChanged: () => void;
}) {
  const [health, setHealth] = useState<DataHealthResponse | null>(null);
  const [dailyCheck, setDailyCheck] = useState<DailyCheckDoc | null>(null);
  const [liveRecon, setLiveRecon] = useState<LiveReconciliationDoc | null>(null);
  const [shadowDoc, setShadowDoc] = useState<ShadowStatusDoc | null>(null);
  const [shadowBusy, setShadowBusy] = useState(false);
  const [shadowMsg, setShadowMsg] = useState<string | null>(null);
  const [allocEval, setAllocEval] = useState<EvaluationDoc | null>(null);
  const [topo, setTopo] = useState<Topology | null>(null);
  const [regime, setRegime] = useState<RegimePulse | null>(null);
  const [analyze, setAnalyze] = useState<AnalyzeSnapshot | null>(null);
  const [analyzeErr, setAnalyzeErr] = useState<string | null>(null);
  const [portfolioMeta, setPortfolioMeta] = useState<PortfolioMetaResponse | null>(null);
  const [selectedPid, setSelectedPid] = useState<string>("");
  const [stageMode, setStageMode] = useState<StageMode>("2d");
  const [stageHover, setStageHover] = useState<StageHover | null>(null);
  const [canvasFailed, setCanvasFailed] = useState(false);
  const [dagBusy, setDagBusy] = useState(false);
  const [dagStatus, setDagStatus] = useState<PipelineStatus | null>(null);
  const [dagErr, setDagErr] = useState<string | null>(null);
  const [ovBench, setOvBench] = useState<string[]>([]);
  const [ovIndices, setOvIndices] = useState<DspIndexSeries[]>([]);

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<StageHandle | null>(null);
  const pollRef = useRef<number | null>(null);

  const stopPoll = () => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };
  useEffect(() => stopPoll, []);

  // Wipe private selection and cached private analyze payload immediately when operator locks.
  useEffect(() => {
    if (!props.unlocked) {
      setPortfolioMeta(null);
      if (selectedPid || analyze?.meta?.is_private) {
        setSelectedPid("");
        setAnalyze(null);
      }
    }
  }, [props.unlocked, selectedPid, analyze?.meta?.is_private]);

  const hasSelector = props.modules.some((m) => m.module_id === "universe-selector");

  const loadAnalyze = useCallback(async (pid: string) => {
    if (!hasSelector) {
      setAnalyze(null);
      setAnalyzeErr(props.modules.length === 0 ? null : "universe-selector module not registered");
      return;
    }
    try {
      const q = new URLSearchParams({ as_of: new Date().toISOString() });
      if (pid) q.set("portfolio_id", pid);
      const tok = getAdminToken();
      const r = await fetch(`/api/modules/universe-selector/v1/analyze?${q.toString()}`, {
        headers: tok ? { Authorization: `Bearer ${tok}` } : {},
      });
      if (!r.ok) {
        setAnalyze(null);
        setAnalyzeErr(`HTTP ${r.status}`);
        return;
      }
      const doc = (await r.json()) as AnalyzeSnapshot;
      setAnalyze(doc);
      setAnalyzeErr(null);
    } catch (ex) {
      setAnalyze(null);
      setAnalyzeErr((ex as Error).message);
    }
  }, [hasSelector]);

  const stableAsOf = useMemo(() => {
    if (props.context?.as_of) return props.context.as_of;
    const end = props.summary?.period.end;
    if (end) return `${end.slice(0, 10)}T21:00:00Z`;
    const d = new Date();
    d.setSeconds(0, 0);
    return d.toISOString();
  }, [props.context?.as_of, props.summary?.period.end]);

  // Platform / snapshot-scoped overview fetches (never re-fired on cost/aum slider drags).
  useEffect(() => {
    let alive = true;
    api.dataHealth().then((d) => { if (alive) setHealth(d); }).catch(() => { if (alive) setHealth(null); });
    api.dailyCheck().then((d) => { if (alive) setDailyCheck(d); }).catch(() => { if (alive) setDailyCheck(null); });
    api.liveReconciliation().then((d) => { if (alive) setLiveRecon(d); }).catch(() => { if (alive) setLiveRecon(null); });
    api.shadowStatus().then((d) => { if (alive) setShadowDoc(d); }).catch(() => { if (alive) setShadowDoc(null); });
    topologyApi.get().then((d) => { if (alive) setTopo(d); }).catch(() => { if (alive) setTopo(null); });
    api.regime(stableAsOf).then((d) => { if (alive) setRegime(d); }).catch(() => { if (alive) setRegime(null); });
    loadAnalyze(props.unlocked ? selectedPid : "");
    if (props.unlocked) {
      api.portfolioMeta(stableAsOf)
        .then((m) => { if (alive) setPortfolioMeta(m); })
        .catch(() => { if (alive) setPortfolioMeta(null); });
    }
    return () => { alive = false; };
  }, [props.tick, props.unlocked, selectedPid, props.snapshotHash, stableAsOf, loadAnalyze]);

  // Controls-scoped allocator evaluation fetch.
  useEffect(() => {
    let alive = true;
    api.evaluation("allocator", props.controls)
      .then((d) => { if (alive) setAllocEval(d); })
      .catch(() => { if (alive) setAllocEval(null); });
    return () => { alive = false; };
  }, [props.tick, props.controls]);

  // Derived metrics (strictly live endpoints).
  const ledgerStats = useMemo(() => {
    const ledgers = health?.ledgers ?? {};
    const vals = Object.values(ledgers);
    const intact = vals.filter((l) => l.intact).length;
    return { intact, total: vals.length };
  }, [health]);

  const decisionCounts = useMemo(() => {
    const counts = { fund: 0, watch: 0, reject: 0, insufficient_data: 0 };
    for (const row of props.validation?.strategies ?? []) {
      counts[row.decision] = (counts[row.decision] ?? 0) + 1;
    }
    return counts;
  }, [props.validation]);

  const allocDiag = allocEval?.diagnostics as Record<string, unknown> | undefined;
  const deltaVs1n = typeof allocDiag?.sharpe_delta_vs_1n === "number" ? allocDiag.sharpe_delta_vs_1n : null;
  const deltaVsBest = typeof allocDiag?.sharpe_delta_vs_best === "number" ? allocDiag.sharpe_delta_vs_best : null;
  const nConstituents = typeof allocDiag?.n_constituents === "number" ? allocDiag.n_constituents : null;
  const constituents = Array.isArray(allocDiag?.constituents) ? (allocDiag.constituents as string[]) : [];
  const lastWeights = (allocDiag?.last_weights ?? {}) as Record<string, number>;
  const lastRc = (allocDiag?.last_risk_contributions ?? {}) as Record<string, number>;

  const allocSeries = useMemo(() => {
    const all = props.series?.series ?? [];
    const hit = all.filter((s) => s.module_id === "allocator");
    return hit.length > 0 ? hit : all;
  }, [props.series]);

  const ovAsOf = props.controls.asOf ? `${props.controls.asOf}T23:59:59Z` : (props.context?.as_of ?? props.summary?.period.end ?? new Date().toISOString());
  useEffect(() => {
    if (!ovBench.length) return;
    let alive = true;
    api.dspIndices(ovAsOf, "sp500", 20, 1e-3, 360)
      .then((res) => { if (alive) setOvIndices(res.indices); })
      .catch(() => { if (alive) setOvIndices([]); });
    return () => { alive = false; };
  }, [ovBench.length > 0, ovAsOf, props.tick]);
  const ovOverlays = useMemo(() => {
    if (!ovBench.length || !ovIndices.length) return [];
    const main = allocSeries[0]?.equity?.t ?? [];
    const t0 = main.length ? main[0] : null;
    const t1 = main.length ? main[main.length - 1] : null;
    return rebaseBenchmarkSeries(ovIndices, ovBench, t0, t1);
  }, [ovBench, ovIndices, allocSeries]);

  // 3D Stage scenes built strictly from live summary + validation + topology.
  const riskScene = useMemo<StageScene>(() => {
    const rows = props.summary?.strategies ?? [];
    const vols = rows.map((r) => (r.ann_vol ?? 0) * 100);
    const cagrs = rows.map((r) => (r.cagr ?? 0) * 100);
    const bes = rows.map((r) => r.breakeven_cost_bps ?? 0);
    const nx = normArray(vols);
    const ny = normArray(cagrs);
    const nz = normArray(bes);
    const span3 = (arr: number[], suffix: string) => {
      const fin = arr.filter((v) => Number.isFinite(v));
      if (!fin.length) return ["–", "–", "–"];
      const lo = Math.min(...fin);
      const hi = Math.max(...fin);
      const mid = (lo + hi) * 0.5;
      const fmtT = (v: number) => `${v.toFixed(Math.abs(v) >= 20 ? 0 : 1)}${suffix}`;
      return [fmtT(lo), fmtT(mid), fmtT(hi)];
    };
    return {
      kind: "risk",
      axes: ["Ann Vol (%)", "CAGR (%)", "BE Cost (bps)"],
      tickLabels: {
        x: span3(vols, "%"),
        y: span3(cagrs, "%"),
        z: span3(bes, ""),
      },
      points: rows.map((r, i) => ({
        id: r.module_id,
        label: shortStageLabel(r.module_id, r.label),
        meta: `SR ${fmtNum(r.sharpe, 2)} · DSR ${fmtNum(r.dsr, 3)} · CAGR ${fmtPct(r.cagr, 1)} · Vol ${fmtPct(r.ann_vol, 1)} · BE ${fmtNum(r.breakeven_cost_bps, 1)} bps`,
        x: nx[i] * 0.85,
        y: ny[i] * 0.85,
        z: nz[i] * 0.85,
        size: 6 + Math.min(7, Math.abs(r.sharpe ?? 0) * 3.2),
        color: seriesColor(r.module_id, r.color, props.theme),
      })),
    };
  }, [props.summary, props.theme]);

  const radarScene = useMemo<StageScene>(() => {
    const rows = props.summary?.strategies ?? [];
    const valByMod = new Map((props.validation?.strategies ?? []).map((v) => [v.module_id, v]));
    const clamp01 = (v: number) => Math.max(0, Math.min(1, v));
    const scoreOf = (r: (typeof rows)[number]): number[] => {
      const pbo = valByMod.get(r.module_id)?.pbo;
      return [
        clamp01(r.dsr ?? 0),
        clamp01(((r.sharpe ?? 0) + 1) / 3.5),
        clamp01(1 - Math.abs(r.max_drawdown ?? 0)),
        clamp01((r.breakeven_cost_bps ?? 0) / 100),
        clamp01(pbo == null ? 0.5 : 1 - pbo),
        clamp01(((r.sortino ?? r.sharpe ?? 0) + 1) / 4.5),
      ];
    };
    const meanScore = (items: (typeof rows)[number][]): number[] => {
      if (!items.length) return [0.1, 0.1, 0.1, 0.1, 0.1, 0.1];
      const sums = [0, 0, 0, 0, 0, 0];
      for (const it of items) {
        const sc = scoreOf(it);
        sc.forEach((v, idx) => { sums[idx] += v; });
      }
      return sums.map((s) => s / items.length);
    };
    const alloc = rows.find((r) => r.module_id === "allocator");
    const singles = rows.filter((r) => r.module_id !== "allocator" && r.module_id !== "portfolio-optimizer");
    const best = [...singles].sort((a, b) => (b.sharpe ?? -99) - (a.sharpe ?? -99))[0];
    const layers = [
      {
        id: "mean_1n",
        label: "1/N Mean",
        zLevel: 0.14,
        values: meanScore(singles.length ? singles : rows),
        color: props.theme === "dark" ? "#94a3b8" : "#64748b",
        meta: `${singles.length || rows.length} strategies avg`,
      },
    ];
    if (best) {
      layers.push({
        id: best.module_id,
        label: `Best: ${shortStageLabel(best.module_id, best.label)}`,
        zLevel: 0.5,
        values: scoreOf(best),
        color: "#06b6d4",
        meta: `SR ${fmtNum(best.sharpe, 2)} · DSR ${fmtNum(best.dsr, 3)}`,
      });
    }
    if (alloc) {
      layers.push({
        id: "allocator",
        label: "Allocator S4",
        zLevel: 0.88,
        values: scoreOf(alloc),
        color: "#3b82f6",
        meta: `SR ${fmtNum(alloc.sharpe, 2)} · DSR ${fmtNum(alloc.dsr, 3)}`,
      });
    }
    return {
      kind: "radar",
      axes: ["DSR", "Sharpe", "1−|MDD|", "Cost BE", "1−PBO", "Sortino"],
      layers,
    };
  }, [props.summary, props.validation, props.theme]);

  const vaultScene = useMemo<StageScene>(() => {
    const levels: { id: string; label: string; level: number }[] = [
      { id: "qsp_egress", label: "qsp_egress", level: 0 },
      { id: "qsp_ingest", label: "qsp_ingest", level: 1 },
      { id: "qsp_compute", label: "qsp_compute", level: 2 },
      { id: "qsp_edge", label: "qsp_edge", level: 3 },
    ];
    const planes: StagePlane[] = levels.map((lv) => {
      const coreNodes = (topo?.core ?? [])
        .filter((c) => c.networks.includes(lv.id))
        .map((c) => ({
          id: c.name,
          label: c.name,
          ok: c.status === "ok" || c.status === "healthy" || c.status === "green",
        }));
      const modNodes = (topo?.modules ?? [])
        .filter((m) => (m.topology?.networks ?? []).includes(lv.id))
        .map((m) => ({
          id: m.module_id,
          label: m.module_id,
          ok: m.isolation?.status === "green",
        }));
      return { ...lv, nodes: [...coreNodes, ...modNodes] };
    });
    return { kind: "vault", planes };
  }, [topo]);

  const activeScene = stageMode === "vault" ? vaultScene : stageMode === "radar" ? radarScene : riskScene;

  // Mount/update lazy-loaded stage3d module only when a 3D mode is active.
  useEffect(() => {
    if (stageMode === "2d" || canvasFailed) {
      stageRef.current?.destroy();
      stageRef.current = null;
      setStageHover(null);
      return;
    }
    const canvas = canvasRef.current;
    if (!canvas) return;
    let alive = true;
    import("./stage3d")
      .then((mod) => {
        if (!alive || !canvasRef.current) return;
        if (!stageRef.current) {
          stageRef.current = mod.mountStage(canvasRef.current, activeScene, {
            theme: props.theme,
            reducedMotion: prefersReducedMotion(),
            onHover: (info) => setStageHover(info),
            onPick: (id) => {
              const baseId = id.split(":")[0];
              if (baseId && baseId !== "mean_1n" && (stageMode === "risk" || stageMode === "radar")) {
                props.onInspect(baseId);
              }
            },
          });
        } else {
          stageRef.current.setTheme(props.theme);
          stageRef.current.update(activeScene);
        }
      })
      .catch(() => {
        if (alive) setCanvasFailed(true);
      });
    return () => {
      alive = false;
    };
  }, [stageMode, canvasFailed, activeScene, props.theme, props.onInspect]);

  useEffect(() => () => {
    stageRef.current?.destroy();
    stageRef.current = null;
  }, []);

  // Research findings (strictly templated from live state).
  const findings = useMemo(() => {
    const out: string[] = [];
    const strats = props.summary?.strategies ?? [];
    const bestDsr = [...strats]
      .filter((s) => s.dsr != null && Number.isFinite(s.dsr))
      .sort((a, b) => (b.dsr ?? -1) - (a.dsr ?? -1))[0];
    if (bestDsr) {
      out.push(`Highest DSR: ${bestDsr.label} (${fmtNum(bestDsr.dsr, 3)}, Sharpe ${fmtNum(bestDsr.sharpe, 2)}).`);
    }
    if (allocEval) {
      out.push(
        `Allocator S4 decision: ${allocEval.verdict.decision.toUpperCase()} (DSR ${fmtNum(allocEval.kpis.robustness.dsr, 3)}, ΔSR vs 1/N ${fmtSigned(deltaVs1n, 3)}).`,
      );
    }
    if (props.validation?.strategies?.length) {
      out.push(
        `Committee ledger: ${decisionCounts.reject} of ${props.validation.strategies.length} evaluated modules rejected (${decisionCounts.fund} fund, ${decisionCounts.watch} watch).`,
      );
    }
    return out;
  }, [props.summary, allocEval, deltaVs1n, props.validation, decisionCounts]);

  const topOverlap = useMemo(() => {
    const ovs = analyze?.etf_overlaps ?? [];
    if (!ovs.length) return null;
    return [...ovs].sort((a, b) => b.weight_overlap - a.weight_overlap)[0];
  }, [analyze]);

  const runDag = async () => {
    if (dagBusy) return;
    setDagBusy(true);
    setDagErr(null);
    try {
      const { pipeline_id } = await api.runPipeline({ refresh: false });
      setDagStatus({
        pipeline_id,
        modules: null,
        refresh: false,
        status: "running",
        started_at: new Date().toISOString(),
        finished_at: null,
        data_mode: props.state?.mode ?? null,
        snapshot_hash: null,
        as_of: null,
        steps: [{ step: "starting DAG", ts: new Date().toISOString() }],
        runs: {},
        error: null,
      });
      stopPoll();
      pollRef.current = window.setInterval(async () => {
        try {
          const st = await api.pipelineStatus(pipeline_id);
          setDagStatus(st);
          if (st.status !== "running") {
            stopPoll();
            setDagBusy(false);
            props.onChanged();
          }
        } catch (ex) {
          stopPoll();
          setDagBusy(false);
          setDagErr((ex as Error).message);
        }
      }, 1000);
    } catch (ex) {
      setDagBusy(false);
      setDagErr((ex as Error).message);
    }
  };

  const effectiveStage: StageMode = canvasFailed ? "2d" : stageMode;
  const availablePids = portfolioMeta?.available_portfolios ?? [];
  const lastDagStep = dagStatus?.steps?.length ? dagStatus.steps[dagStatus.steps.length - 1] : null;
  const posCount = analyze?.meta?.position_count ?? analyze?.holdings?.length ?? null;
  const effVol = regime?.vol;

  return (
    <main class="bento" data-page="overview">
      {dailyCheck && (() => {
        const hasAttention = dailyCheck.status !== "ready" || dailyCheck.shadow_cusum_alarm || dailyCheck.veto_count > 0;
        const dcBadge = !hasAttention ? "Daily Check: Ready" : dailyCheck.shadow_cusum_alarm ? "Daily Check: Attention (CUSUM)" : "Daily Check: Attention";
        return (
        <section
          class={`daily-check-bar ${!hasAttention ? "daily-check-ok" : "daily-check-warn"}`}
          aria-label="Production readiness daily check"
          data-testid="daily-check-bar"
        >
          <div class="daily-check-items">
            <span class={`verdict ${!hasAttention ? "verdict-green" : "verdict-yellow"}`}>
              <span class="verdict-icon" aria-hidden="true">{!hasAttention ? "✓" : "!"}</span>
              {dcBadge}
            </span>
            <span>Mode: <b>{dailyCheck.mode}</b></span>
            <span title="SHA-256 Merkle integrity of active immutable snapshot">
              Merkle: <b>{dailyCheck.merkle_ok ? "OK" : "CHECK"}</b>
            </span>
            <span>Strats: <b>{dailyCheck.active_strategies_count}</b></span>
            <span title="Cumulative evaluated strategy trials recorded in SHA-256 hash-chained ledger for Deflated Sharpe Ratio (DSR)">
              Trials N: <b>{dailyCheck.total_trials_n}</b>
            </span>
            <a href="#/data" style={{ color: "inherit", textDecoration: "none" }} title="Distinct rejected rows stored in Quarantine Inspector (click to inspect)">
              Q: <b>{health ? health.quarantine.total_distinct : dailyCheck.quarantine_rows}</b>
            </a>
            <span title="Active Risk-Gatekeeper vetoes across strategies">
              Vetoes: <b>{dailyCheck.veto_count}</b>
            </span>
            <span title="4–8 week (20–40 trading days) Forward Paper Shadow Incubation progress (0 € live orders)">
              Shadow:{" "}
              <b>
                {dailyCheck.shadow_days ?? 0}/{dailyCheck.shadow_target_days ?? 40}d
              </b>{" "}
              ({dailyCheck.shadow_cusum_alarm ? "CUSUM!" : "OK"})
            </span>
            {dailyCheck.max_event_time && (
              <span class="sub">as_of {dailyCheck.max_event_time.slice(0, 10)}</span>
            )}
            {dailyCheck.operator_digest?.headline && (
              <span class="sub" title={`Run: ${dailyCheck.operator_digest.recommended_cli}`}>
                · {dailyCheck.operator_digest.headline}
              </span>
            )}
          </div>
          <div class="pf-actions">
            <a class="ghost pf-mini-btn" href="#/portfolio">
              Open Actionable Order Sheet →
            </a>
          </div>
        </section>
        );
      })()}
      {liveRecon && (
        <section
          class="card wide"
          aria-label="Live web reconciliation and frozen OOS EUR benchmarks"
          data-testid="live-recon-overview"
        >
          <div class="card-head">
            <div>
              <h2>
                {props.state?.mode === "online"
                  ? "ONLINE · Real Market Data"
                  : props.state?.mode === "hybrid"
                    ? "HYBRID · Mixed Feeds"
                    : props.state?.mode === "replay"
                      ? "REPLAY · Frozen Snapshot"
                      : "SIMULATED · Synthetic"}
                {" — "}Web Reconciliation &amp; Frozen OOS EUR Benchmarks
              </h2>
              <div class="sub">
                {liveRecon.summary.sources_ok}/{liveRecon.summary.sources_total} Live Sources ·{" "}
                Web Checks: <b>{liveRecon.summary.all_web_checks_passed ? "PASS" : "CHECK"}</b>{" "}
                (FX EUR/USD {liveRecon.web_reconciliation_checks.ecb_fx_reference_per_1_eur.USD?.toFixed(4) ?? "–"} ·{" "}
                AZN.L GBp→GBP · Xetra EUR · DE §18 InvStG 2026 3.20% ·{" "}
                {liveRecon.summary.causality_violations_total} Causality Violations) ·{" "}
                Frozen OOS &gt; {liveRecon.train_cutoff_as_of.slice(0, 10)} (<code>{liveRecon.oos_params_status}</code>)
              </div>
            </div>
            <div class="pf-actions">
              <span class={`verdict ${liveRecon.summary.all_web_checks_passed ? "verdict-green" : "verdict-yellow"}`}>
                <span class="verdict-icon" aria-hidden="true">{liveRecon.summary.all_web_checks_passed ? "✓" : "!"}</span>
                {liveRecon.summary.all_web_checks_passed ? "Web Reconciled" : "Check Required"}
              </span>
              <a class="ghost pf-mini-btn" href="#/data">Full 9-Source Audit →</a>
            </div>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Benchmark / Module (EUR, Net of Fees &amp; DE Tax)</th>
                  <th>Currency</th>
                  <th class="n">Pre-Cutoff SR</th>
                  <th class="n">Frozen OOS SR</th>
                  <th class="n">OOS CAGR</th>
                  <th class="n">OOS Max-DD</th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {liveRecon.eur_benchmarks_and_oos
                  .filter((r) =>
                    [
                      "VWCE.DE",
                      "60_40_EUR",
                      "XEON.DE",
                      "portfolio-optimizer",
                      "allocator",
                      "strat-residual-momentum",
                      "strat-macro-etf-rotator",
                      "strat-dsp-supersmoother",
                      "strat-stat-arb",
                    ].includes(r.id),
                  )
                  .map((r) => {
                    const pre = r.pre_cutoff.after_tax_de;
                    const oos = r.frozen_oos.after_tax_de;
                    const tone =
                      r.production_verdict === "CORE_PASSIVE_ANCHOR"
                        ? "verdict-grey"
                        : r.production_verdict === "RECOMMENDED_SHADOW_SLEEVE"
                          ? "verdict-green"
                          : r.production_verdict === "TRAILS_PASSIVE_BENCHMARK"
                            ? "verdict-red"
                            : "verdict-yellow";
                    const label =
                      r.production_verdict === "CORE_PASSIVE_ANCHOR"
                        ? "Passive Anchor"
                        : r.production_verdict === "RECOMMENDED_SHADOW_SLEEVE"
                          ? "Recommended Shadow"
                          : r.production_verdict === "TRAILS_PASSIVE_BENCHMARK"
                            ? "Trails Benchmark"
                            : "Watch";
                    return (
                      <tr key={r.id}>
                        <td><b>{r.id}</b></td>
                        <td class="sub">{r.native_currency}</td>
                        <td class="n">{pre.sharpe != null ? pre.sharpe.toFixed(2) : "–"}</td>
                        <td class="n"><b>{oos.sharpe != null ? oos.sharpe.toFixed(2) : "–"}</b></td>
                        <td class={`n ${oos.cagr != null ? (oos.cagr < 0 ? "down-txt" : "up-txt") : ""}`}>
                          {oos.cagr != null ? `${(oos.cagr * 100).toFixed(1)}%` : "–"}
                        </td>
                        <td class="n">{oos.max_drawdown != null ? `${(oos.max_drawdown * 100).toFixed(1)}%` : "–"}</td>
                        <td><span class={`verdict ${tone}`}>{label}</span></td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {/* Zone A: Top KPI Ribbon (4 tilt-enabled tiles) */}
      <section class="zone-a tilt-host" data-zone="A" aria-label="Platform KPI ribbon">
        <div class="kpi-tile tilt" onPointerMove={handleTileMove} onPointerLeave={handleTileLeave}>
          <div class="kpi-tile-head">
            <span class="sub">Meta-Allocator S4</span>
            {allocEval && (
              <span class={`verdict ${verdictClass(allocEval.verdict.decision)}`}>
                <span class="verdict-icon" aria-hidden="true">
                  {allocEval.verdict.decision === "fund" ? "✓" : allocEval.verdict.decision === "watch" ? "!" : "✕"}
                </span>
                {allocEval.verdict.decision}
              </span>
            )}
          </div>
          <div class="kpi-tile-val">
            {allocEval ? fmtNum(allocEval.kpis.performance.sharpe, 2) : "–"}
            <span class="kpi-tile-unit">SR</span>
          </div>
          <div class="sub">
            {allocEval
              ? (
                <>
                  <span class="term-tip" title="Deflated Sharpe Ratio: probability that the observed Sharpe ratio exceeds the expected maximum under N multiple-testing trials">DSR</span>{" "}
                  {fmtNum(allocEval.kpis.robustness.dsr, 3)} · Δ1/N {fmtSigned(deltaVs1n, 3)} · {nConstituents ?? "–"} strats
                </>
              )
              : "Loading allocator evaluation…"}
          </div>
        </div>

        <div class="kpi-tile tilt" onPointerMove={handleTileMove} onPointerLeave={handleTileLeave}>
          <div class="kpi-tile-head">
            <span class="sub">Committee &amp; Trial-Ledger</span>
            <span class={`chip ${ledgerStats.total > 0 && ledgerStats.intact === ledgerStats.total ? "chip-ok" : ""}`}>
              {ledgerStats.total > 0 ? `${ledgerStats.intact}/${ledgerStats.total} intact` : "no ledger"}
            </span>
          </div>
          <div class="kpi-tile-val">
            {decisionCounts.fund} / {decisionCounts.watch} / {decisionCounts.reject}
          </div>
          <div class="sub">
            Fund / Watch / Reject ·{" "}
            <span class="term-tip" title="Append-only SHA-256 hash-chained ledger preventing P-hacking by tracking every trial for DSR and Probability of Backtest Overfitting (PBO)">
              hash-chained DSR/PBO trials
            </span>
          </div>
        </div>

        <div class="kpi-tile tilt" onPointerMove={handleTileMove} onPointerLeave={handleTileLeave}>
          <div class="kpi-tile-head">
            <span class="sub">Market &amp; Macro Regime</span>
            <span class={`chip ${effVol?.regime === "stressed" ? "chip-bad" : effVol?.regime === "calm" ? "chip-ok" : ""}`}>
              {effVol ? effVol.regime : "no vol"}
            </span>
          </div>
          <div class="kpi-tile-val">
            {effVol ? `${fmtNum(effVol.ratio, 2)}×` : "–"}
            <span class="kpi-tile-unit">σ₂₀/σ₂₅₂</span>
          </div>
          <div class="sub">
            US {regime?.us_rf ? `${fmtPct(regime.us_rf.value, 2)} (${regime.us_rf.series})` : "–"} · €STR{" "}
            {regime?.eu_rf ? fmtPct(regime.eu_rf.value, 2) : "–"}
          </div>
          <div class="sub">
            Funding {regime?.funding ? `${fmtPct(regime.funding.annualized, 1)} (${regime.funding.crowding})` : "–"}
            {regime?.dsp ? ` · H_spec ${regime.dsp.spectral_entropy.toFixed(2)} (${regime.dsp.spectrum_regime})` : ""}
          </div>
        </div>

        <div class="kpi-tile tilt" onPointerMove={handleTileMove} onPointerLeave={handleTileLeave}>
          <div class="kpi-tile-head">
            <span class="sub">Zero-Trust &amp; Data Health</span>
            <span class={`badge badge-${props.state?.mode === "replay" ? "replay" : props.state?.mode ?? "simulated"}`}>
              {props.state?.mode ?? "–"}
            </span>
          </div>
          <div class="kpi-tile-val" title="Zero-Trust isolation violations: Probe / Zone / Shadow (0 violations = healthy)">
            {topo
              ? `${topo.summary.probe_violations + topo.summary.zone_mismatches + topo.summary.shadow_containers} viol.`
              : "Loading…"}
          </div>
          <div class="sub">
            {topo
              ? `${topo.summary.probe_violations} probe · ${topo.summary.zone_mismatches} zone · ${topo.summary.shadow_containers} shadow`
              : "Checking isolation probes…"}
          </div>
          <div class="sub">
            {topo ? `${topo.summary.modules} modules verified · ` : ""}snap {props.snapshotHash ? props.snapshotHash.slice(0, 12) : "–"}
          </div>
          <div class="sub">
            <a href="#/data" style={{ color: "inherit" }} title="Distinct invalid/rejected rows stored in Quarantine Inspector">
              Quarantine {health ? health.quarantine.total_distinct : "…"}
            </a>{" "}
            · compare {props.latency != null ? `${props.latency.toFixed(0)} ms` : "…"}
          </div>
        </div>
      </section>

      {/* Decision 3A: Forward Paper Shadow Incubation Tracker (4–8 weeks, zero live orders) */}
      {shadowDoc && (
        <section
          class="card shadow-panel"
          aria-label="Shadow incubation and 4 to 8 week go-live tracker"
          data-testid="shadow-incubation-panel"
        >
          <div class="card-head">
            <div>
              <h2>Shadow Incubation &amp; 4–8 Week Go-Live Tracker (Paper Only)</h2>
              <div class="sub">
                Hash-chained forward paper journal · target gate 20–40 trading days ·{" "}
                <code>broker_connected=false</code> · zero live orders executed
              </div>
            </div>
            <div class="pf-actions">
              <span class={`verdict ${shadowDoc.master_journal.chain_intact ? "verdict-green" : "verdict-red"}`}>
                <span class="verdict-icon" aria-hidden="true">{shadowDoc.master_journal.chain_intact ? "✓" : "✕"}</span>
                {shadowDoc.master_journal.chain_intact ? "SHA-256 Chain Intact" : "Chain Broken"}
              </span>
              <span class={`verdict ${shadowDoc.master_journal.cusum_alarm ? "verdict-red" : "verdict-green"}`}>
                {shadowDoc.master_journal.cusum_alarm ? "CUSUM Drift Alarm" : "CUSUM Drift OK"}
              </span>
              <span class="chip">
                Day <b>{shadowDoc.master_journal.observed_days}</b> / {shadowDoc.master_journal.min_shadow_days}–{shadowDoc.master_journal.target_shadow_days}d
              </span>
              <button
                type="button"
                class="ghost pf-mini-btn"
                disabled={!props.unlocked || shadowBusy}
                title={props.unlocked ? "Append today's target weights to the SHA-256 shadow journal" : "Unlock Operator to append a shadow snapshot"}
                onClick={async () => {
                  setShadowBusy(true);
                  setShadowMsg(null);
                  try {
                    const updated = await api.shadowRecord(false);
                    setShadowDoc(updated);
                    api.dailyCheck().then((d) => setDailyCheck(d)).catch(() => {});
                    setShadowMsg(`Shadow snapshot verified (Day ${updated.master_journal.observed_days}/${updated.master_journal.target_shadow_days}d).`);
                  } catch (ex) {
                    setShadowMsg(`Shadow record failed: ${(ex as Error).message}`);
                  } finally {
                    setShadowBusy(false);
                  }
                }}
              >
                {shadowBusy ? "Recording…" : "Record Daily Shadow Snapshot"}
              </button>
            </div>
          </div>
          {shadowMsg && <div class="sub" style={{ marginBottom: "8px" }}>{shadowMsg}</div>}
          <div class="shadow-grid">
            {shadowDoc.sleeves.map((s) => (
              <article key={s.module_id} class="shadow-sleeve">
                <div class="shadow-sleeve-head">
                  <div>
                    <strong>{s.label}</strong>{" "}
                    <span class="chip">Priority {s.priority}</span>{" "}
                    <span class="chip">
                      Target {(s.recommended_min_pct * 100).toFixed(0)}–{(s.recommended_max_pct * 100).toFixed(0)}%
                    </span>
                  </div>
                  <span class={`verdict ${s.gate_status === "graduated" ? "verdict-green" : s.gate_status === "alarm" ? "verdict-red" : "verdict-yellow"}`}>
                    {s.gate_status === "graduated" ? "✓ Ready for Review" : s.gate_status === "alarm" ? "✕ CUSUM Alarm" : "◷ Incubating"}
                  </span>
                </div>
                <div class="sub">{s.tax_note}</div>
                <div class="shadow-progress-row">
                  <div class="stress-track" aria-label={`${s.label} shadow progress`}>
                    <div
                      class="stress-fill-pos"
                      style={{ width: `${Math.max(s.observed_days > 0 ? 4 : 0, Math.min(100, s.progress_pct))}%` }}
                    />
                  </div>
                  <span class="sub">
                    <b>{s.observed_days}</b>/{s.target_shadow_days}d (min {s.min_shadow_days}d)
                  </span>
                </div>
                <div class="shadow-meta-row sub">
                  <span>L1 Drift: <b>{s.l1_drift != null ? s.l1_drift.toFixed(4) : "0.0000"}</b></span>
                  <span>CUSUM: <b>{s.cusum_stat != null ? s.cusum_stat.toFixed(4) : "0.0000"}</b></span>
                  <span>Active: <b>{s.active_positions}</b></span>
                  <span>Gross: <b>{(s.gross_exposure * 100).toFixed(1)}%</b></span>
                </div>
                <div class="shadow-holdings">
                  {s.top_holdings.length > 0 ? (
                    s.top_holdings.map((h) => (
                      <span key={h.symbol} class="chip shadow-chip">
                        {h.symbol} <b>{(h.weight * 100).toFixed(1)}%</b>
                      </span>
                    ))
                  ) : (
                    <span class="sub">No active paper positions in current snapshot.</span>
                  )}
                </div>
                <div class="shadow-actions">
                  <button
                    type="button"
                    class="ghost pf-mini-btn"
                    onClick={() => props.onInspect(s.module_id, s.label, undefined, "math")}
                  >
                    Inspect Math &amp; KPIs →
                  </button>
                  <span class="sub">0 € Live Orders · Paper Shadow</span>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      {/* Zone B: Meta-Portfolio Curve, 3D Spatial Stage, and ERC Risk Contributions */}
      <section class="card zone-b" data-zone="B">
        <div class="card-head">
          <h2>Meta-Portfolio &amp; 3D Spatial Stage</h2>
          <div class="pf-actions">
            {deltaVs1n != null && (
              <span class="chip" title="Allocator net Sharpe minus static 1/N over same post-warmup window">
                ΔSR vs 1/N: <b>{fmtSigned(deltaVs1n, 3)}</b>
              </span>
            )}
            {deltaVsBest != null && (
              <span class="chip" title="Allocator net Sharpe minus best individual strategy">
                ΔSR vs Best: <b>{fmtSigned(deltaVsBest, 3)}</b>
              </span>
            )}
          </div>
        </div>

        <div class="bench-bar" role="group" aria-label="Overview benchmark overlays">
          <span class="sub">Overlays:</span>
          {[
            { id: "sp500", label: "S&P 500", color: "#60a5fa" },
            { id: "nasdaq100", label: "Nasdaq-100", color: "#a78bfa" },
            { id: "msci_world", label: "MSCI World", color: "#34d399" },
            { id: "dax", label: "DAX", color: "#fbbf24" },
            { id: "btc", label: "BTC", color: "#f97316" },
          ].map((bp) => {
            const on = ovBench.includes(bp.id);
            const idxMeta = ovIndices.find((i) => i.id === bp.id);
            const noData = ovIndices.length > 0 && idxMeta != null && idxMeta.n === 0;
            return (
              <button
                key={bp.id}
                type="button"
                class={`bench-pill ${on ? "on" : ""}`}
                aria-pressed={on}
                disabled={noData}
                title={noData ? "No series in active snapshot" : idxMeta?.proxy}
                onClick={() => setOvBench((prev) => (prev.includes(bp.id) ? prev.filter((x) => x !== bp.id) : [...prev, bp.id]))}
              >
                <span class="swatch" style={{ background: bp.color }} />
                {bp.label}
              </button>
            );
          })}
          <button
            type="button"
            class="ghost pf-mini-btn"
            style={{ marginLeft: "auto" }}
            onClick={() => { location.hash = "#/dsp"; }}
          >
            Open DSP Signal Lab
          </button>
        </div>

        {allocSeries.length > 0 ? (
          <EquityAndDrawdown series={allocSeries} overlays={ovOverlays} log={false} theme={props.theme} />
        ) : (
          <div class="empty">No allocator curve available yet – run the pipeline to generate results.</div>
        )}

        <div class="stage-box">
          <div class="card-head" style={{ marginBottom: "6px" }}>
            <span class="sub">
              {effectiveStage === "risk"
                ? "Interactive 3D Risk · Return · Breakeven Cost (drag to rotate, hover/click sphere)"
                : effectiveStage === "radar"
                  ? "Extruded 3D Committee KPI Prism (1/N Mean vs. Best Single vs. Allocator S4)"
                  : effectiveStage === "vault"
                    ? "Interactive 3D Zero-Trust Vault Stack (egress → ingest → compute → edge)"
                    : "2D Risk / Return Scatter (orthogonal fallback)"}
            </span>
            <div class="seg" role="tablist" aria-label="Stage visualization mode" data-stage-mode={effectiveStage}>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveStage === "risk"}
                class={effectiveStage === "risk" ? "on" : ""}
                disabled={canvasFailed}
                onClick={() => setStageMode("risk")}
              >
                3D Risk·Return·Cost
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveStage === "radar"}
                class={effectiveStage === "radar" ? "on" : ""}
                disabled={canvasFailed}
                onClick={() => setStageMode("radar")}
              >
                3D KPI Radar
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveStage === "vault"}
                class={effectiveStage === "vault" ? "on" : ""}
                disabled={canvasFailed}
                onClick={() => setStageMode("vault")}
              >
                3D Zero-Trust Vault
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={effectiveStage === "2d"}
                class={effectiveStage === "2d" ? "on" : ""}
                onClick={() => setStageMode("2d")}
              >
                2D
              </button>
            </div>
          </div>

          {effectiveStage !== "2d" ? (
            <div class="stage-wrap">
              {stageHover && (
                <div class="stage-hud" role="status">
                  <b>{stageHover.title}</b>
                  <span>{stageHover.subtitle}</span>
                </div>
              )}
              <canvas
                ref={canvasRef}
                class="stage-canvas"
                data-stage="3d"
                data-stage-kind={effectiveStage}
                aria-label={
                  effectiveStage === "risk"
                    ? "3D strategy risk return cost cube"
                    : effectiveStage === "radar"
                      ? "3D committee KPI prism"
                      : "3D zero-trust network vault stack"
                }
              />
            </div>
          ) : (
            <Scatter2D rows={props.summary?.strategies ?? []} theme={props.theme} onPick={props.onInspect} />
          )}
        </div>

        <div class="erc-box">
          <div class="card-head" style={{ marginTop: "10px", marginBottom: "6px" }}>
            <h3>Allocator Target Weight vs. Euler Risk Contribution</h3>
            <button
              type="button"
              class="ghost pf-mini-btn"
              onClick={() => props.onInspect("allocator", undefined, undefined, "math")}
            >
              Allocator math (KaTeX)
            </button>
          </div>
          {constituents.length > 0 ? (
            <div class="erc-list">
              {constituents.map((sym) => {
                const w = lastWeights[sym] ?? 0;
                const rc = lastRc[sym] ?? 0;
                const col = seriesColor(sym, null, props.theme);
                return (
                  <button
                    key={sym}
                    type="button"
                    class="erc-row"
                    onClick={() => props.onInspect(sym)}
                  >
                    <span class="erc-label">
                      <span class="swatch" style={{ background: col }} />
                      <code>{sym}</code>
                    </span>
                    <span class="erc-bars">
                      <span class="erc-track" title={`Target weight: ${fmtPct(w, 1)}`}>
                        <span class="erc-fill" style={{ width: `${Math.max(0, Math.min(100, w * 100))}%`, background: col }} />
                      </span>
                      <span class="erc-track erc-track-rc" title={`Risk contribution: ${fmtPct(rc, 1)}`}>
                        <span class="erc-fill" style={{ width: `${Math.max(0, Math.min(100, rc * 100))}%`, opacity: 0.72, background: col }} />
                      </span>
                    </span>
                    <span class="erc-vals">
                      <span>w {fmtPct(w, 1)}</span>
                      <span class="sub">rc {fmtPct(rc, 1)}</span>
                    </span>
                  </button>
                );
              })}
            </div>
          ) : (
            <div class="sub">Allocator constituent breakdown unavailable.</div>
          )}
        </div>
      </section>

      {/* Zone C: Adaptive Role Panel (Viewer vs RAM Operator) */}
      <section class="card zone-c" data-zone="C">
        <div class="card-head">
          <h2>Portfolio &amp; Live Feed</h2>
          <span class={`pf-badge ${props.unlocked ? "pf-private" : "pf-demo"}`}>
            {props.unlocked ? "Operator (RAM)" : "Read-only viewer"}
          </span>
        </div>

        {props.unlocked && availablePids.length > 0 && (
          <div class="ov-pid-row" role="group" aria-label="Select portfolio">
            {availablePids.map((pid) => {
              const isPriv = pid.startsWith("user_");
              const active = (selectedPid || analyze?.meta?.portfolio_id || "demo_main") === pid;
              return (
                <button
                  key={pid}
                  type="button"
                  class={`ghost pf-mini-btn ${active ? "on" : ""}`}
                  onClick={() => setSelectedPid(pid)}
                >
                  {pid}
                  {isPriv && <span class="pf-badge pf-private" style={{ marginLeft: "4px" }}>private · local only</span>}
                </button>
              );
            })}
          </div>
        )}

        <div class="ov-block">
          <div class="sub" style={{ marginBottom: "4px" }}>
            {analyze?.meta
              ? (
                <>
                  Snapshot <code>{analyze.meta.portfolio_id}</code>{" "}
                  <span class={`pf-badge ${analyze.meta.is_private ? "pf-private" : "pf-demo"}`}>
                    {analyze.meta.is_private ? "private · local only" : "demo · synthetic"}
                  </span>
                </>
              )
              : "Portfolio snapshot"}
          </div>
          {analyze?.meta ? (
            <div class="ov-kv-grid">
              <div><span class="sub">Total (EUR)</span><b>{fmtEur(analyze.meta.authoritative_total_eur)}</b></div>
              <div><span class="sub">Positions</span><b>{posCount ?? "–"}</b></div>
              <div><span class="sub">Top ETF overlap</span><b>{topOverlap ? fmtPct(topOverlap.weight_overlap, 1) : "–"}</b></div>
              <div><span class="sub">Clusters / Warnings</span><b>{analyze.correlation_clusters?.length ?? 0} / {analyze.meta.warnings?.length ?? 0}</b></div>
            </div>
          ) : (
            <div class="sub">{analyzeErr ? `Portfolio analyze unavailable (${analyzeErr}).` : "Loading portfolio snapshot…"}</div>
          )}
        </div>

        {props.unlocked && (
          <div class="ov-block">
            <button
              type="button"
              class="op-primary ov-dag-btn"
              disabled={dagBusy}
              onClick={runDag}
            >
              {dagBusy ? "Running DAG…" : "Run DAG (Ingest → Strategies → Allocator/Optimizer)"}
            </button>
            {dagStatus && (
              <div class="sub" style={{ marginTop: "6px" }}>
                pipeline <code>{dagStatus.pipeline_id.slice(0, 8)}</code>: <b>{dagStatus.status}</b>
                {lastDagStep ? ` · ${lastDagStep.step}` : ""}
              </div>
            )}
            {dagErr && <div class="bad-text" style={{ marginTop: "4px", fontSize: "12px" }}>{dagErr}</div>}
          </div>
        )}

        <div class="ov-block">
          <h3 style={{ margin: "0 0 6px", fontSize: "12.5px" }}>Research findings</h3>
          {findings.length > 0 ? (
            <ul class="ov-findings">
              {findings.map((line, i) => <li key={i}>{line}</li>)}
            </ul>
          ) : (
            <div class="sub">Awaiting live evaluation summary.</div>
          )}
        </div>

        <div class="ov-block">
          <div class="card-head" style={{ marginBottom: "4px" }}>
            <h3 style={{ margin: 0, fontSize: "12.5px" }}>Live event ticker</h3>
            <span class={`live ${props.live ? "on" : ""}`}>{props.live ? "● live" : "○ offline"}</span>
          </div>
          <ul class="activity ov-activity">
            {props.activity.slice(0, 6).map((a, i) => (
              <li key={i}><span class="sub">{a.ts.slice(11, 19)}</span> {a.text}</li>
            ))}
            {!props.activity.length && <li class="sub">Listening to control-plane SSE stream…</li>}
          </ul>
        </div>
      </section>

      {/* Zone D: 1-Click Guided Proof & Stress Launcher */}
      <section class="zone-d" data-zone="D" aria-label="Guided proof launcher">
        {PROOF_BUTTONS.map((btn) => (
          <button
            key={btn.id}
            type="button"
            class="proof-btn"
            data-proof={btn.id}
            onClick={() => props.onGuided(btn.id)}
          >
            <b>{btn.label}</b>
            <span class="sub">{btn.sub}</span>
          </button>
        ))}
      </section>
    </main>
  );
}

export type PlacedScatterLabel = {
  id: string;
  label: string;
  dotX: number;
  dotY: number;
  r: number;
  lx: number;
  ly: number;
  width: number;
  height: number;
  side: "left" | "right";
  boxX: number;
  boxY: number;
};

/** Pure deterministic collision-free 2D label placement for the orthogonal Risk/Return scatter. */
export function placeScatterLabels(
  items: { id: string; label: string; x: number; y: number; r: number }[],
  bounds: { left: number; right: number; top: number; bottom: number },
  minGapY = 20,
): PlacedScatterLabel[] {
  const estWidth = (text: string) => Math.max(46, Math.round(text.length * 6.45 + 14));
  const H_BOX = 17;
  const placed: PlacedScatterLabel[] = items.map((it) => {
    const width = estWidth(it.label);
    const fitsRight = it.x + it.r + 10 + width <= bounds.right;
    const side: "left" | "right" = fitsRight ? "right" : "left";
    const boxX = side === "right" ? it.x + it.r + 10 : Math.max(bounds.left, it.x - it.r - 10 - width);
    const boxY = Math.max(bounds.top, Math.min(bounds.bottom - H_BOX, it.y - H_BOX / 2));
    return {
      id: it.id,
      label: it.label,
      dotX: it.x,
      dotY: it.y,
      r: it.r,
      lx: side === "right" ? boxX + 7 : boxX + width - 7,
      ly: boxY + H_BOX / 2 + 3.5,
      width,
      height: H_BOX,
      side,
      boxX,
      boxY,
    };
  });

  // Sort top-to-bottom and relax vertical overlaps iteratively inside chart bounds.
  const order = [...placed].sort((a, b) => a.boxY - b.boxY || a.boxX - b.boxX);
  for (let pass = 0; pass < 14; pass++) {
    let moved = false;
    for (let i = 0; i < order.length; i++) {
      for (let j = i + 1; j < order.length; j++) {
        const a = order[i];
        const b = order[j];
        const overlapX = a.boxX < b.boxX + b.width + 6 && b.boxX < a.boxX + a.width + 6;
        if (!overlapX) continue;
        const dy = b.boxY - a.boxY;
        if (dy < minGapY) {
          const push = (minGapY - dy) / 2 + 0.5;
          a.boxY -= push;
          b.boxY += push;
          moved = true;
        }
      }
    }
    for (const p of order) {
      p.boxY = Math.max(bounds.top, Math.min(bounds.bottom - p.height, p.boxY));
    }
    if (!moved) break;
  }
  // Final bottom-up/top-down clamp pass to guarantee zero pairwise overlap even in tight vertical stacks.
  for (let i = 1; i < order.length; i++) {
    const cur = order[i];
    for (let j = 0; j < i; j++) {
      const prev = order[j];
      const overlapX = prev.boxX < cur.boxX + cur.width + 6 && cur.boxX < prev.boxX + prev.width + 6;
      if (overlapX && cur.boxY - prev.boxY < minGapY) {
        cur.boxY = Math.min(bounds.bottom - cur.height, prev.boxY + minGapY);
      }
    }
  }
  for (let i = order.length - 2; i >= 0; i--) {
    const cur = order[i];
    for (let j = order.length - 1; j > i; j--) {
      const nxt = order[j];
      const overlapX = nxt.boxX < cur.boxX + cur.width + 6 && cur.boxX < nxt.boxX + nxt.width + 6;
      if (overlapX && nxt.boxY - cur.boxY < minGapY) {
        cur.boxY = Math.max(bounds.top, nxt.boxY - minGapY);
      }
    }
  }
  for (const p of order) {
    p.ly = p.boxY + p.height / 2 + 3.5;
  }
  return order;
}

function niceTicks(lo: number, hi: number, count = 5): number[] {
  const span = Math.max(1e-6, hi - lo);
  const raw = span / Math.max(1, count - 1);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = norm <= 1 ? mag : norm <= 2 ? 2 * mag : norm <= 2.5 ? 2.5 * mag : norm <= 5 ? 5 * mag : 10 * mag;
  const start = Math.floor(lo / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= hi + step * 0.5; v += step) {
    ticks.push(Number(v.toFixed(6)));
  }
  return ticks;
}

function Scatter2D(props: {
  rows: Summary["strategies"];
  theme: Theme;
  onPick: (moduleId: string) => void;
}) {
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  if (!props.rows.length) return <div class="empty">No strategy summary available yet.</div>;

  const W = 780;
  const H = 310;
  const pad = { l: 62, r: 28, t: 30, b: 46 };
  const vols = props.rows.map((r) => Math.max(0, r.ann_vol ?? 0));
  const cagrs = props.rows.map((r) => r.cagr ?? 0);
  const vx0 = 0;
  const vx1 = Math.max(0.10, ...vols) * 1.12;
  const cyLo = Math.min(0, ...cagrs);
  const cyHi = Math.max(0.08, ...cagrs);
  const cPad = Math.max(0.03, (cyHi - cyLo) * 0.14);
  const cy0 = cyLo - cPad * 0.6;
  const cy1 = cyHi + cPad;

  const sx = (v: number) => pad.l + ((v - vx0) / Math.max(1e-6, vx1 - vx0)) * (W - pad.l - pad.r);
  const sy = (v: number) => H - pad.b - ((v - cy0) / Math.max(1e-6, cy1 - cy0)) * (H - pad.t - pad.b);

  const xTicks = niceTicks(vx0, vx1, 5).filter((t) => t >= vx0 && t <= vx1);
  const yTicks = niceTicks(cy0, cy1, 5).filter((t) => t >= cy0 && t <= cy1);

  const dark = props.theme === "dark";
  const axisCol = dark ? "rgba(148,163,184,0.45)" : "rgba(71,85,105,0.45)";
  const gridCol = dark ? "rgba(148,163,184,0.14)" : "rgba(71,85,105,0.14)";
  const rayCol = dark ? "rgba(96,165,250,0.34)" : "rgba(37,99,235,0.28)";
  const ink = dark ? "#f1f5f9" : "#0f172a";
  const ink2 = dark ? "#94a3b8" : "#475569";
  const pillFill = dark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)";
  const pillStroke = dark ? "rgba(148,163,184,0.28)" : "rgba(100,116,139,0.28)";

  const byId = new Map(props.rows.map((r) => [r.module_id, r]));
  const rawPts = props.rows.map((r) => {
    const sr = r.sharpe;
    const srTxt = sr != null && Number.isFinite(sr) ? ` · ${sr.toFixed(2)}` : "";
    return {
      id: r.module_id,
      label: `${shortStageLabel(r.module_id, r.label)}${srTxt}`,
      x: sx(Math.max(0, r.ann_vol ?? 0)),
      y: sy(r.cagr ?? 0),
      r: 5.5 + Math.min(6.5, Math.abs(sr ?? 0) * 2.5),
    };
  });
  const labels = placeScatterLabels(rawPts, {
    left: pad.l + 4,
    right: W - pad.r - 2,
    top: pad.t,
    bottom: H - pad.b - 2,
  });
  const hovered = hoveredId ? byId.get(hoveredId) ?? null : null;

  // Iso-Sharpe rays (approx. zero-rf excess slope CAGR = SR * Ann. Vol, clipped to plot frame).
  const rays = [0.5, 1.0].map((srVal) => {
    const vEnd = Math.min(vx1, cy1 / srVal);
    return { srVal, x1: sx(0), y1: sy(0), x2: sx(vEnd), y2: sy(srVal * vEnd) };
  });

  return (
    <div class="scatter-wrap">
      {hovered && (
        <div class="scatter-hud" role="status">
          <b>{hovered.label}</b>
          <span>SR <b>{fmtNum(hovered.sharpe, 2)}</b></span>
          <span>DSR <b>{fmtNum(hovered.dsr, 3)}</b> ({hovered.n_trials})</span>
          <span>CAGR <b>{fmtPct(hovered.cagr, 1)}</b></span>
          <span>Vol <b>{fmtPct(hovered.ann_vol, 1)}</b></span>
          <span>DD <b>{fmtPct(hovered.max_drawdown, 1)}</b></span>
          {hovered.breakeven_cost_bps != null && (
            <span>BE <b>{hovered.breakeven_cost_bps.toFixed(1)} bps</b></span>
          )}
          <span class="sub">click to inspect →</span>
        </div>
      )}
      <svg viewBox={`0 0 ${W} ${H}`} class="scatter-2d" role="img" aria-label="2D annualized volatility vs CAGR scatter">
        <defs>
          <clipPath id="sc2d-clip">
            <rect x={pad.l} y={pad.t} width={W - pad.l - pad.r} height={H - pad.t - pad.b} />
          </clipPath>
        </defs>

        {/* Gridlines & ticks */}
        {xTicks.map((t) => (
          <g key={`x${t}`}>
            <line x1={sx(t)} y1={pad.t} x2={sx(t)} y2={H - pad.b} stroke={gridCol} stroke-dasharray="2 4" />
            <text x={sx(t)} y={H - pad.b + 16} fill={ink2} font-size="10.5" text-anchor="middle" style={{ fontVariantNumeric: "tabular-nums" }}>
              {`${(t * 100).toFixed(0)}%`}
            </text>
          </g>
        ))}
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={pad.l} y1={sy(t)} x2={W - pad.r} y2={sy(t)} stroke={Math.abs(t) < 1e-6 ? axisCol : gridCol} stroke-dasharray={Math.abs(t) < 1e-6 ? "4 3" : "2 4"} />
            <text x={pad.l - 8} y={sy(t) + 3.5} fill={ink2} font-size="10.5" text-anchor="end" style={{ fontVariantNumeric: "tabular-nums" }}>
              {`${t > 0 ? "+" : ""}${(t * 100).toFixed(0)}%`}
            </text>
          </g>
        ))}

        {/* Iso-Sharpe reference rays */}
        <g clip-path="url(#sc2d-clip)">
          {rays.map((ray) => (
            <g key={ray.srVal}>
              <line x1={ray.x1} y1={ray.y1} x2={ray.x2} y2={ray.y2} stroke={rayCol} stroke-width="1.2" stroke-dasharray="5 4" />
              <text
                x={Math.min(W - pad.r - 36, Math.max(pad.l + 8, ray.x2 - 4))}
                y={Math.max(pad.t + 12, ray.y2 + 12)}
                fill={dark ? "#60a5fa" : "#2563eb"}
                font-size="9.5"
                font-weight="600"
                text-anchor="end"
              >
                {`SR ${ray.srVal.toFixed(1)}`}
              </text>
            </g>
          ))}
        </g>

        {/* Axes */}
        <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke={axisCol} stroke-width="1.1" />
        <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke={axisCol} stroke-width="1.1" />
        <text x={(pad.l + W - pad.r) / 2} y={H - 10} fill={ink2} font-size="11" font-weight="600" text-anchor="middle">
          Annualized Volatility (%)
        </text>
        <text x={15} y={(pad.t + H - pad.b) / 2} fill={ink2} font-size="11" font-weight="600" text-anchor="middle" transform={`rotate(-90 15 ${(pad.t + H - pad.b) / 2})`}>
          CAGR (%)
        </text>

        {/* Leader lines behind dots and pills */}
        {labels.map((lbl) => {
          const anchorX = lbl.side === "right" ? lbl.boxX : lbl.boxX + lbl.width;
          const anchorY = lbl.boxY + lbl.height / 2;
          const dx = anchorX - lbl.dotX;
          const dy = anchorY - lbl.dotY;
          const col = seriesColor(lbl.id, byId.get(lbl.id)?.color ?? null, props.theme);
          const active = hoveredId === lbl.id;
          if (Math.hypot(dx, dy) < lbl.r + 4) return null;
          const elbowX = lbl.side === "right" ? lbl.dotX + Math.min(10, Math.max(4, dx * 0.45)) : lbl.dotX + Math.max(-10, Math.min(-4, dx * 0.45));
          return (
            <polyline
              key={`ld-${lbl.id}`}
              points={`${lbl.dotX},${lbl.dotY} ${elbowX},${anchorY} ${anchorX},${anchorY}`}
              fill="none"
              stroke={active ? col : axisCol}
              stroke-width={active ? 1.4 : 0.9}
              opacity={hoveredId && !active ? 0.35 : 0.78}
            />
          );
        })}

        {/* Dots */}
        {rawPts.map((pt) => {
          const row = byId.get(pt.id);
          const col = seriesColor(pt.id, row?.color ?? null, props.theme);
          const active = hoveredId === pt.id;
          return (
            <g
              key={`dot-${pt.id}`}
              style={{ cursor: "pointer" }}
              onPointerEnter={() => setHoveredId(pt.id)}
              onPointerLeave={() => setHoveredId(null)}
              onClick={() => props.onPick(pt.id)}
            >
              {active && <circle cx={pt.x} cy={pt.y} r={pt.r + 4.5} fill={col} opacity={0.22} />}
              <circle
                cx={pt.x}
                cy={pt.y}
                r={pt.r}
                fill={col}
                stroke={dark ? "#0b1120" : "#ffffff"}
                stroke-width={active ? 2.2 : 1.5}
                opacity={hoveredId && !active ? 0.55 : 0.96}
              />
            </g>
          );
        })}

        {/* Collision-free pill labels */}
        {labels.map((lbl) => {
          const row = byId.get(lbl.id);
          const col = seriesColor(lbl.id, row?.color ?? null, props.theme);
          const active = hoveredId === lbl.id;
          return (
            <g
              key={`lbl-${lbl.id}`}
              style={{ cursor: "pointer" }}
              opacity={hoveredId && !active ? 0.62 : 1}
              onPointerEnter={() => setHoveredId(lbl.id)}
              onPointerLeave={() => setHoveredId(null)}
              onClick={() => props.onPick(lbl.id)}
            >
              <rect
                x={lbl.boxX}
                y={lbl.boxY}
                width={lbl.width}
                height={lbl.height}
                rx={5}
                fill={pillFill}
                stroke={active ? col : pillStroke}
                stroke-width={active ? 1.3 : 0.85}
              />
              <text
                x={lbl.lx}
                y={lbl.ly}
                fill={ink}
                font-size="10.2"
                font-weight={active ? "700" : "600"}
                text-anchor={lbl.side === "right" ? "start" : "end"}
                style={{ fontVariantNumeric: "tabular-nums" }}
              >
                {lbl.label}
              </text>
            </g>
          );
        })}
      </svg>
      <div class="scatter-legend-note">
        Bubble size ∝ |Sharpe| · Dashed rays: iso-Sharpe (SR 0.5, SR 1.0) · Click any dot or label for KaTeX Deep-Dive
      </div>
    </div>
  );
}
