import { render } from "preact";
import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  api,
  ApiError,
  type Calibration,
  type Controls,
  type Correlations,
  type DspIndexSeries,
  type EvaluationDoc,
  invalidateApiCache,
  isOperatorUnlocked,
  type Module,
  type PlatformContext,
  type PlatformState,
  type Revision,
  type Summary,
  type Timeseries,
  type Validation,
} from "./api";
import { CorrelationHeatmap, EquityAndDrawdown, rebaseBenchmarkSeries } from "./charts";
import { OperatorBar, OperatorHeaderControl } from "./operator";
import { CalibrationPanel, ControlBar, ModulesPanel, ProvenanceBadge, Scorecard, Verdict } from "./panels";
import { currentTheme, type Theme, writeWindowTheme } from "./theme";
import { NetworkMap } from "./topology";
import "./styles.css";

// Recover cleanly from stale hashed lazy-chunk 404s after a rolling frontend deploy (once per reload).
if (typeof window !== "undefined") {
  window.addEventListener("vite:preloadError", (ev) => {
    const flag = "qsp_chunk_reloaded";
    if (!window.name.includes(flag)) {
      ev.preventDefault();
      window.name = `${window.name ? `${window.name};` : ""}${flag}=1`;
      window.location.reload();
    }
  });
}

type Activity = { ts: string; event: string; text: string };
type DrawerTab = "overview" | "math" | "kpis" | "attribution";
type GuidedPreset = "oos" | "stress" | "timetravel" | "katex" | "map";
type DrawerTarget = { moduleId: string; label?: string; color?: string | null; tab?: DrawerTab };
type DrawerComp = (props: {
  moduleId: string;
  label?: string;
  color?: string | null;
  controls: Controls;
  theme: Theme;
  initialTab?: DrawerTab;
  onClose: () => void;
}) => any;
type OverviewComp = (props: {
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
}) => any;
type DataHealthComp = (props: {
  modules: Module[];
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
  liveTick?: number;
}) => any;
type PortfolioComp = (props: {
  modules: Module[];
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
  asOf?: string | null;
  onInspect: (moduleId: string, label?: string, color?: string | null) => void;
}) => any;
type DspLabComp = (props: {
  asOf: string;
  theme: Theme;
  onInspect: (moduleId: string, label?: string, color?: string | null, tab?: DrawerTab) => void;
}) => any;
type TerminalComp = (props: {
  state: PlatformState | null;
  context: PlatformContext | null;
  theme: Theme;
  unlocked: boolean;
}) => any;
type BenchmarksComp = () => any;
type SettingsComp = (props: {
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
}) => any;
type ResearchDiagComp = (props: {
  strategies: Summary["strategies"];
  controls: Controls;
  theme: Theme;
  onInspect: (moduleId: string, label?: string, color?: string | null, tab?: DrawerTab) => void;
}) => any;

const BENCHMARK_PILLS: { id: string; label: string; color: string }[] = [
  { id: "sp500", label: "S&P 500", color: "#60a5fa" },
  { id: "nasdaq100", label: "Nasdaq-100", color: "#a78bfa" },
  { id: "msci_world", label: "MSCI World", color: "#34d399" },
  { id: "dax", label: "DAX", color: "#fbbf24" },
  { id: "btc", label: "BTC", color: "#f97316" },
];

function describe(ev: string, d: any): string {
  switch (ev) {
    case "module_added": return `${d.module_id} registered (${d.kind})`;
    case "module_removed": return `${d.module_id} unregistered (graceful)`;
    case "module_expired": return `${d.module_id} lease expired`;
    case "module_changed": return `${d.module_id} re-registered`;
    case "pipeline_started": return `pipeline started${d.modules ? ` for ${d.modules.join(", ")}` : ""}`;
    case "pipeline_finished": return `pipeline ${d.status}${d.error ? `: ${d.error}` : ""}`;
    case "snapshot_committed": return `snapshot ${String(d.snapshot_hash).slice(0, 8)} committed (${d.data_mode})`;
    case "run_started": return `${d.module_id} backtest started`;
    case "run_finished": return `${d.module_id} backtest ${d.status}`;
    case "source_refreshed": return `${d.module_id} delivered data`;
    case "isolation_violation": return `✕ isolation: ${d.reason}${d.module_id ? ` (${d.module_id})` : ""}`;
    case "module_conformance": return `${d.module_id} contract check ${d.status}`;
    default: return ev;
  }
}

function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(currentTheme());
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => setTheme(currentTheme());
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  const set = (t: Theme) => {
    document.documentElement.dataset.theme = t;
    writeWindowTheme(t);
    setTheme(t);
  };
  return [theme, set];
}

type Page = "overview" | "research" | "portfolio" | "terminal" | "data" | "map" | "settings";
function pageFromHash(): Page {
  switch (location.hash) {
    case "#/research":
    case "#/dsp": return "research";
    case "#/portfolio": return "portfolio";
    case "#/terminal": return "terminal";
    case "#/data": return "data";
    case "#/map":
    case "#/benchmarks": return "map";
    case "#/settings": return "settings";
    default: return "overview";
  }
}

const NAV_TABS: { id: Page; href: string; label: string }[] = [
  { id: "overview", href: "#/", label: "Overview" },
  { id: "research", href: "#/research", label: "Research" },
  { id: "portfolio", href: "#/portfolio", label: "Portfolio & Selector" },
  { id: "terminal", href: "#/terminal", label: "Market Intelligence" },
  { id: "data", href: "#/data", label: "Data Health & R&D" },
  { id: "map", href: "#/map", label: "Network Map & Perf" },
  { id: "settings", href: "#/settings", label: "Settings" },
];

function App() {
  const [theme, setTheme] = useTheme();
  const [page, setPage] = useState<Page>(pageFromHash());
  const [mapTick, setMapTick] = useState(0);
  const [unlocked, setUnlocked] = useState<boolean>(isOperatorUnlocked());
  const [drawerTarget, setDrawerTarget] = useState<DrawerTarget | null>(null);
  const [OverviewImpl, setOverviewImpl] = useState<OverviewComp | null>(null);
  const [DrawerImpl, setDrawerImpl] = useState<DrawerComp | null>(null);
  const [DataHealthImpl, setDataHealthImpl] = useState<DataHealthComp | null>(null);
  const [PortfolioImpl, setPortfolioImpl] = useState<PortfolioComp | null>(null);
  const [DspLabImpl, setDspLabImpl] = useState<DspLabComp | null>(null);
  const [TerminalImpl, setTerminalImpl] = useState<TerminalComp | null>(null);
  const [BenchmarksImpl, setBenchmarksImpl] = useState<BenchmarksComp | null>(null);
  const [SettingsImpl, setSettingsImpl] = useState<SettingsComp | null>(null);
  const [ResearchDiagImpl, setResearchDiagImpl] = useState<ResearchDiagComp | null>(null);
  const [researchView, setResearchView] = useState<"curves" | "dsp" | "waterfall" | "diagnostics">(
    location.hash === "#/dsp" ? "dsp" : "curves",
  );
  const [mapView, setMapView] = useState<"topology" | "benchmarks">(
    location.hash === "#/benchmarks" ? "benchmarks" : "topology",
  );
  const [selectedBench, setSelectedBench] = useState<string[]>([]);
  const [benchIndices, setBenchIndices] = useState<DspIndexSeries[]>([]);
  const [rndCatalogCurves, setRndCatalogCurves] = useState<DspIndexSeries[]>([]);
  const [selectedRndOverlays, setSelectedRndOverlays] = useState<string[]>([]);
  const [waterfallDocs, setWaterfallDocs] = useState<Record<string, EvaluationDoc>>({});

  useEffect(() => {
    const on = () => {
      setPage(pageFromHash());
      if (location.hash === "#/dsp") setResearchView("dsp");
      if (location.hash === "#/benchmarks") setMapView("benchmarks");
      else if (location.hash === "#/map") setMapView("topology");
    };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);

  // Lazy-load the DSP Signal Lab (M8.6) only when switched on.
  useEffect(() => {
    if (page !== "research" || researchView !== "dsp" || DspLabImpl) return;
    import("./dsp-lab").then((m) => setDspLabImpl(() => m.default)).catch(() => undefined);
  }, [page, researchView, DspLabImpl]);

  // Lazy-load Quant-Research Diagnostics (M11.6) only when switched on.
  useEffect(() => {
    if (page !== "research" || researchView !== "diagnostics" || ResearchDiagImpl) return;
    import("./research-diag").then((m) => setResearchDiagImpl(() => m.default)).catch(() => undefined);
  }, [page, researchView, ResearchDiagImpl]);

  // Lazy-load the Executive Bento Overview cockpit (M8.5) only when visited.
  useEffect(() => {
    if (page !== "overview" || OverviewImpl) return;
    import("./overview").then((m) => setOverviewImpl(() => m.default)).catch(() => undefined);
  }, [page, OverviewImpl]);

  // Lazy-load the Strategy Deep-Dive Drawer (and KaTeX + CSS) only on first inspect.
  useEffect(() => {
    if (!drawerTarget || DrawerImpl) return;
    import("./drawer").then((m) => setDrawerImpl(() => m.default)).catch(() => undefined);
  }, [drawerTarget, DrawerImpl]);

  // Lazy-load Data Health & R&D tab only when visited.
  useEffect(() => {
    if (page !== "data" || DataHealthImpl) return;
    import("./data-health").then((m) => setDataHealthImpl(() => m.default)).catch(() => undefined);
  }, [page, DataHealthImpl]);

  // Lazy-load Portfolio & Asset/ETF Selector tab (M8) only when visited (keeps main < 260 KiB gzip).
  useEffect(() => {
    if (page !== "portfolio" || PortfolioImpl) return;
    import("./portfolio").then((m) => setPortfolioImpl(() => m.default)).catch(() => undefined);
  }, [page, PortfolioImpl]);

  // Lazy-load Market Intelligence Terminal (M10) only when visited (keeps main < 260 KiB gzip).
  useEffect(() => {
    if (page !== "terminal" || TerminalImpl) return;
    import("./terminal").then((m) => setTerminalImpl(() => m.default)).catch(() => undefined);
  }, [page, TerminalImpl]);

  // Lazy-load 5-Tier System Performance Benchmarks (M11) only when switched on.
  useEffect(() => {
    if (page !== "map" || mapView !== "benchmarks" || BenchmarksImpl) return;
    import("./benchmarks").then((m) => setBenchmarksImpl(() => m.default)).catch(() => undefined);
  }, [page, mapView, BenchmarksImpl]);

  // Lazy-load Settings tab (M11.65) only when visited (keeps main < 260 KiB gzip).
  useEffect(() => {
    if (page !== "settings" || SettingsImpl) return;
    import("./settings").then((m) => setSettingsImpl(() => m.default)).catch(() => undefined);
  }, [page, SettingsImpl]);

  const [c, setC] = useState<Controls>({
    costBps: 10, riskScale: 1, asOf: null, calendarPolicy: "intersection", dataMode: "current",
    allowMixed: false, resolution: "1d", aum: 0,
  });
  const [log, setLog] = useState(true);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [series, setSeries] = useState<Timeseries | null>(null);
  const [corr, setCorr] = useState<Correlations | null>(null);
  const [validation, setValidation] = useState<Validation | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(false);
  const [latency, setLatency] = useState<number | null>(null);
  const [state, setState] = useState<PlatformState | null>(null);
  const [context, setContext] = useState<PlatformContext | null>(null);
  const [modules, setModules] = useState<Module[]>([]);
  const [cal, setCal] = useState<Calibration | null>(null);
  const [range, setRange] = useState<{ start: number; end: number } | null>(null);
  const [revision, setRevision] = useState<Revision | null>(null);
  const [revisionCap, setRevisionCap] = useState<string>("crypto.spot.ohlcv");
  const [revisionValue, setRevisionValue] = useState<{ close: number; knowledge_time: string } | null | "none">(null);
  const [activity, setActivity] = useState<Activity[]>([]);
  const [live, setLive] = useState(false);
  const [tick, setTick] = useState(0); // bumped by platform events to refetch analytics
  const seq = useRef(0);
  const firstAnalyticsRef = useRef(true);
  const firstValidationRef = useRef(true);

  const set = useCallback((p: Partial<Controls>) => setC((prev) => ({ ...prev, ...p })), []);

  // Preload lazy route chunks on hover/focus and after idle paint (0 extra bytes in main bundle).
  const preloadTab = useCallback((id: Page) => {
    if (id === "overview" && !OverviewImpl) import("./overview").then((m) => setOverviewImpl(() => m.default)).catch(() => undefined);
    else if (id === "portfolio" && !PortfolioImpl) import("./portfolio").then((m) => setPortfolioImpl(() => m.default)).catch(() => undefined);
    else if (id === "terminal" && !TerminalImpl) import("./terminal").then((m) => setTerminalImpl(() => m.default)).catch(() => undefined);
    else if (id === "data" && !DataHealthImpl) import("./data-health").then((m) => setDataHealthImpl(() => m.default)).catch(() => undefined);
    else if (id === "map" && !BenchmarksImpl) import("./benchmarks").then((m) => setBenchmarksImpl(() => m.default)).catch(() => undefined);
  }, [OverviewImpl, PortfolioImpl, TerminalImpl, DataHealthImpl, BenchmarksImpl]);

  useEffect(() => {
    const id = window.setTimeout(() => {
      import("./overview").catch(() => undefined);
      import("./terminal").catch(() => undefined);
      import("./portfolio").catch(() => undefined);
      import("./data-health").catch(() => undefined);
      import("./benchmarks").catch(() => undefined);
    }, 900);
    return () => window.clearTimeout(id);
  }, []);

  // ---- analytics (instant on mount, 65 ms debounced + abortable on slider drags) ----------------
  useEffect(() => {
    const my = ++seq.current;
    const delay = firstAnalyticsRef.current ? 0 : 65;
    firstAnalyticsRef.current = false;
    const ctrl = new AbortController();
    const h = setTimeout(async () => {
      setLoading(true);
      const t0 = performance.now();
      try {
        const width = Math.min(2000, Math.max(400, Math.floor(window.innerWidth * 0.62)));
        const [s, ts, cr] = await Promise.all([
          api.summary(c, ctrl.signal),
          api.timeseries(c, width, ctrl.signal),
          api.correlations(c, ctrl.signal),
        ]);
        if (my !== seq.current) return;
        setSummary(s); setSeries(ts); setCorr(cr); setError(null);
        setLatency(performance.now() - t0);
        if (!c.asOf) {
          const ctxMax = context?.max_event_time ? Date.parse(context.max_event_time) : 0;
          setRange({ start: Date.parse(s.period.start), end: Math.max(Date.parse(s.period.end), ctxMax) });
        }
      } catch (e: any) {
        if (my !== seq.current || e?.name === "AbortError") return;
        setError(e as ApiError);
      } finally {
        if (my === seq.current) setLoading(false);
      }
    }, delay);
    return () => { clearTimeout(h); ctrl.abort(); };
  }, [c, tick]);

  // ---- validation (PBO, walk-forward): instant on mount, 200 ms debounced on updates ----------------
  const vseq = useRef(0);
  useEffect(() => {
    const my = ++vseq.current;
    const delay = firstValidationRef.current ? 0 : 200;
    firstValidationRef.current = false;
    const ctrl = new AbortController();
    const h = setTimeout(async () => {
      try {
        const v = await api.validation(c, ctrl.signal);
        if (my === vseq.current) setValidation(v);
      } catch (e: any) {
        if (my === vseq.current && e?.name !== "AbortError") setValidation(null);
      }
    }, delay);
    return () => { clearTimeout(h); ctrl.abort(); };
  }, [c, tick]);

  // ---- platform state, context, modules, calibration (parallelized) ---------------------------------
  const refreshPlatform = useCallback(async () => {
    const [stR, ctxR, modR, calR] = await Promise.allSettled([
      api.state(), api.context(), api.modules(), api.calibration(),
    ]);
    if (stR.status === "fulfilled") setState(stR.value);
    if (ctxR.status === "fulfilled") setContext(ctxR.value);
    if (modR.status === "fulfilled") setModules(modR.value);
    if (calR.status === "fulfilled") setCal(calR.value);
    else setCal(null);
  }, []);
  useEffect(() => {
    refreshPlatform();
  }, [refreshPlatform]);
  useEffect(() => {
    const ms = live ? 10_000 : 2_500;
    const h = setInterval(async () => {
      try { setModules(await api.modules()); } catch { /* gateway restarting */ }
    }, ms);
    return () => clearInterval(h);
  }, [live]);

  // ---- live event stream (SSE) -----------------------------------------------------------------------
  useEffect(() => {
    const es = new EventSource("/api/control/v1/events");
    es.onopen = () => setLive(true);
    es.onerror = () => setLive(false);
    const names = ["module_added", "module_removed", "module_expired", "module_changed", "pipeline_started",
      "pipeline_finished", "snapshot_committed", "run_started", "run_finished", "source_refreshed",
      "isolation_violation", "module_conformance", "module_probed", "context_changed"];
    for (const n of names) {
      es.addEventListener(n, (msg) => {
        const item = JSON.parse((msg as MessageEvent).data);
        if (n === "context_changed") {
          invalidateApiCache();
          setContext(item.data as PlatformContext);
          refreshPlatform();
          return;
        }
        if (n.startsWith("module_") || n === "isolation_violation") setMapTick((t) => t + 1);
        if (n === "module_probed") return; // map refresh only, too chatty for the activity feed
        setActivity((a) => [{ ts: item.ts, event: n, text: describe(n, item.data) }, ...a].slice(0, 12));
        if (n === "module_conformance") return;
        if (n.startsWith("module_")) {
          invalidateApiCache("/api/control/");
          api.modules().then(setModules).catch(() => undefined);
          if (n !== "module_changed") setTimeout(() => { invalidateApiCache(); setTick((t) => t + 1); }, 2100);
        }
        if (n === "run_finished" || n === "pipeline_finished" || n === "snapshot_committed" || n === "source_refreshed") {
          invalidateApiCache();
          setTick((t) => t + 1);
          refreshPlatform();
        }
      });
    }
    return () => es.close();
  }, [refreshPlatform]);

  // ---- bitemporal showcase: the revised print, as known at as_of ----------------------------------
  const activeMode = context?.mode ?? state?.mode ?? null;
  const activeSeed = context?.rng_seed ?? state?.rng_seed ?? null;
  const snapshotHash = context?.snapshot_hash
    ?? (state ? (state.mode === "replay" ? state.replay_snapshot : state.active_snapshots[state.mode]) : null);
  useEffect(() => {
    if (!range) return;
    let alive = true;
    const revAsOf = context?.as_of ?? new Date(range.end).toISOString();
    api.revisions(revAsOf, "crypto.spot.ohlcv")
      .then(async (r) => {
        if (!alive) return;
        if (r.revised.length > 0) {
          setRevisionCap("crypto.spot.ohlcv");
          setRevision(r.revised[r.revised.length - 1]);
          return;
        }
        const eqRev = await api.revisions(revAsOf, "equities.us.ohlcv").catch(() => ({ revised: [] }));
        if (!alive) return;
        if (eqRev.revised.length > 0) {
          setRevisionCap("equities.us.ohlcv");
          setRevision(eqRev.revised[eqRev.revised.length - 1]);
        } else {
          setRevision(null);
        }
      })
      .catch(() => { if (alive) setRevision(null); });
    return () => { alive = false; };
  }, [range?.end, snapshotHash, context?.as_of]);
  useEffect(() => {
    if (!revision || !range) return;
    const asOf = c.asOf ? `${c.asOf}T23:59:59Z` : (context?.as_of ?? new Date(range.end).toISOString());
    api.pointAsOf(revision.symbol, revision.event_time, asOf, revisionCap)
      .then((r) => setRevisionValue(r.data[0] ?? "none")).catch(() => setRevisionValue(null));
  }, [revision, revisionCap, c.asOf, range?.end, context?.as_of]);

  const labels = useMemo(
    () => Object.fromEntries((summary?.strategies ?? []).map((s) => [s.module_id, s.label])), [summary]);
  const effectiveAsOf = c.asOf ? `${c.asOf}T23:59:59Z` : (context?.as_of ?? summary?.period.end ?? new Date().toISOString());
  const toggleBench = useCallback((id: string) => {
    setSelectedBench((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, []);
  const toggleRndOverlay = useCallback((id: string) => {
    setSelectedRndOverlays((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, []);
  useEffect(() => {
    if (page !== "research") return;
    let alive = true;
    fetch("/api/data/v1/rnd/catalog")
      .then((r) => (r.ok ? r.json() : null))
      .then((doc) => {
        if (!alive || !doc || !Array.isArray(doc.entries)) return;
        const curves: DspIndexSeries[] = [];
        for (const e of doc.entries) {
          if (Array.isArray(e.equity_t) && Array.isArray(e.equity_v) && e.equity_t.length >= 10) {
            curves.push({
              id: String(e.catalog_id),
              label: `[G${e.generation ?? 0}] ${String(e.title ?? e.candidate_id ?? e.catalog_id)}`,
              color: e.outcome === "staged" ? "#22c55e" : e.outcome === "redundant_clone" ? "#f59e0b" : "#a855f7",
              proxy: "pre-cutoff Tier-1 catalog (0 MiB)",
              n: e.equity_t.length,
              // Catalog Parquet stores epoch ticks scaled by 1e-3 (e.g. 1774904 -> 1774904000s = 2026-03-30).
              t: e.equity_t.map((tv: number) => (Number.isFinite(tv) && tv > 0 && tv < 1e8 ? tv * 1000 : tv)),
              v: e.equity_v,
              d: [],
            });
          }
        }
        setRndCatalogCurves(curves);
      })
      .catch(() => { if (alive) setRndCatalogCurves([]); });
    return () => { alive = false; };
  }, [page, tick]);
  useEffect(() => {
    if (!selectedBench.length) return;
    let alive = true;
    api.dspIndices(effectiveAsOf, "sp500", 20, 1e-3, 360)
      .then((res) => { if (alive) setBenchIndices(res.indices); })
      .catch(() => { if (alive) setBenchIndices([]); });
    return () => { alive = false; };
  }, [selectedBench.length > 0, effectiveAsOf, tick]);
  useEffect(() => {
    if (page !== "research" || researchView !== "waterfall" || !summary?.strategies.length) return;
    let alive = true;
    const queue = [...summary.strategies];
    const next: Record<string, EvaluationDoc> = {};
    const workers = Array.from({ length: Math.min(3, queue.length) }, async () => {
      while (alive && queue.length > 0) {
        const s = queue.shift();
        if (!s) break;
        try {
          const doc = await api.evaluation(s.module_id, c);
          if (alive) next[s.module_id] = doc;
        } catch {
          // keep partial waterfall results
        }
      }
    });
    Promise.all(workers).then(() => {
      if (alive) setWaterfallDocs({ ...next });
    });
    return () => { alive = false; };
  }, [page, researchView, summary?.strategies, c.costBps, c.asOf, c.aum, tick]);
  const overlaySeries = useMemo(() => {
    const main = series?.series?.[0]?.equity?.t ?? [];
    const t0 = main.length ? main[0] : null;
    const t1 = main.length ? main[main.length - 1] : null;
    const benchOut = selectedBench.length && benchIndices.length
      ? rebaseBenchmarkSeries(benchIndices, selectedBench, t0, t1)
      : [];
    const catOut = selectedRndOverlays.length && rndCatalogCurves.length
      ? rebaseBenchmarkSeries(rndCatalogCurves, selectedRndOverlays, t0, t1)
      : [];
    return [...benchOut, ...catOut];
  }, [selectedBench, benchIndices, selectedRndOverlays, rndCatalogCurves, series]);
  const mixedBlocked = error?.status === 409 && error.body?.error === "mixed_data_modes";
  const onOperatorChanged = useCallback(() => {
    refreshPlatform();
    setTick((t) => t + 1);
    setMapTick((t) => t + 1);
  }, [refreshPlatform]);
  const onInspect = useCallback((moduleId: string, label?: string, color?: string | null, tab?: DrawerTab) => {
    setDrawerTarget({ moduleId, label, color, tab });
  }, []);
  const onGuided = useCallback((preset: GuidedPreset) => {
    if (preset === "oos") {
      location.hash = "#/research";
      setDrawerTarget({ moduleId: "allocator", tab: "overview" });
    } else if (preset === "stress") {
      set({ costBps: 50, aum: 10_000_000 });
      location.hash = "#/research";
    } else if (preset === "timetravel") {
      const target = revision
        ? revision.event_time.slice(0, 10)
        : range
          ? new Date(range.end - 365 * 864e5).toISOString().slice(0, 10)
          : null;
      set({ asOf: target });
      location.hash = "#/research";
    } else if (preset === "katex") {
      setDrawerTarget({ moduleId: "allocator", tab: "math" });
    } else if (preset === "map") {
      location.hash = "#/map";
    }
  }, [revision, range, set]);

  return (
    <div class="app">
      <header>
        <div class="brand">
          <svg viewBox="0 0 16 16" width="20" height="20" aria-hidden="true"><path d="M1 13 L5 8 L8 10 L15 2" stroke="currentColor" stroke-width="2" fill="none" /></svg>
          <div>
            <div class="title">Quant Strategy Platform</div>
            <div class="sub">Causal backtests · bitemporal data · deflated Sharpe</div>
          </div>
        </div>
        <nav class="tabs" aria-label="Views">
          {NAV_TABS.map((t) => (
            <a
              key={t.id}
              href={t.href}
              class={page === t.id ? "on" : ""}
              aria-current={page === t.id ? "page" : undefined}
              onPointerEnter={() => preloadTab(t.id)}
              onFocus={() => preloadTab(t.id)}
            >
              {t.label}
            </a>
          ))}
        </nav>
        <div class="header-right">
          {activeMode && <ProvenanceBadge mode={activeMode} hash={snapshotHash ?? undefined} seed={activeSeed} />}
          <span class={`live ${live ? "on" : ""}`}>{live ? "● live" : "○ offline"}</span>
          <OperatorHeaderControl unlocked={unlocked} onUnlockChange={setUnlocked} />
          <button
            type="button"
            class="ghost"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
          >
            {theme === "dark" ? "Light" : "Dark"}
          </button>
        </div>
      </header>

      {unlocked && <OperatorBar state={state} onChanged={onOperatorChanged} />}

      {page === "overview" && (
        OverviewImpl
          ? (
            <OverviewImpl
              modules={modules}
              state={state}
              context={context}
              theme={theme}
              unlocked={unlocked}
              controls={c}
              summary={summary}
              series={series}
              validation={validation}
              latency={latency}
              activity={activity}
              live={live}
              snapshotHash={snapshotHash ?? null}
              tick={tick}
              onInspect={onInspect}
              onGuided={onGuided}
              onChanged={onOperatorChanged}
            />
          )
          : <div class="card"><div class="empty">Loading Overview cockpit…</div></div>
      )}

      {page === "map" && (
        <>
          <div class="research-subnav">
            <div class="seg" role="tablist" aria-label="Network map and performance view">
              <button
                type="button"
                role="tab"
                aria-selected={mapView === "topology"}
                class={mapView === "topology" ? "on" : ""}
                onClick={() => {
                  setMapView("topology");
                  if (location.hash !== "#/map") location.hash = "#/map";
                }}
              >
                Network Map v2
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mapView === "benchmarks"}
                class={mapView === "benchmarks" ? "on" : ""}
                onClick={() => {
                  setMapView("benchmarks");
                  if (location.hash !== "#/benchmarks") location.hash = "#/benchmarks";
                }}
              >
                System Performance Benchmarks
              </button>
            </div>
            <span class="sub">zero-socket topology &amp; 5-tier measured evidence [MEAS]</span>
          </div>
          {mapView === "topology" ? (
            <NetworkMap theme={theme} liveTick={mapTick} compareLatencyMs={latency} />
          ) : BenchmarksImpl ? (
            <BenchmarksImpl />
          ) : (
            <div class="card"><div class="empty">Loading 5-tier system benchmarks…</div></div>
          )}
        </>
      )}

      {page === "portfolio" && (
        PortfolioImpl
          ? <PortfolioImpl modules={modules} state={state} theme={theme} unlocked={unlocked} asOf={c.asOf} onInspect={onInspect} />
          : <div class="card"><div class="empty">Loading Portfolio &amp; Selector view…</div></div>
      )}

      {page === "terminal" && (
        TerminalImpl
          ? <TerminalImpl state={state} context={context} theme={theme} unlocked={unlocked} />
          : <div class="card"><div class="empty">Loading Market Intelligence Terminal…</div></div>
      )}

      {page === "data" && (
        DataHealthImpl
          ? <DataHealthImpl modules={modules} state={state} theme={theme} unlocked={unlocked} liveTick={tick} />
          : <div class="card"><div class="empty">Loading Data Health &amp; R&amp;D view…</div></div>
      )}

      {page === "settings" && (
        SettingsImpl
          ? <SettingsImpl state={state} theme={theme} unlocked={unlocked} />
          : <div class="card"><div class="empty">Loading Settings &amp; Zero-Trust Key Vault…</div></div>
      )}

      {page === "research" && (
        <>
          <ControlBar c={c} set={set} log={log} setLog={setLog} range={range} />
          <div class="research-subnav">
            <div class="seg" role="tablist" aria-label="Research view mode">
              <button
                type="button"
                role="tab"
                aria-selected={researchView === "curves"}
                class={researchView === "curves" ? "on" : ""}
                onClick={() => setResearchView("curves")}
              >
                Scorecard &amp; Curves
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={researchView === "dsp"}
                class={researchView === "dsp" ? "on" : ""}
                onClick={() => setResearchView("dsp")}
              >
                DSP Signal Lab
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={researchView === "waterfall"}
                class={researchView === "waterfall" ? "on" : ""}
                onClick={() => setResearchView("waterfall")}
              >
                Tutorial vs. Hardened
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={researchView === "diagnostics"}
                class={researchView === "diagnostics" ? "on" : ""}
                onClick={() => setResearchView("diagnostics")}
              >
                Regimes &amp; Diff
              </button>
            </div>
            <span class="sub">bitemporal as_of {effectiveAsOf.slice(0, 10)} · lazy-loaded DSP &amp; Graph-SP</span>
          </div>
          <div class="daily-check-bar" data-testid="research-oos-strip" style={{ marginBottom: 10 }}>
            <div class="daily-check-items">
              <span class={`badge badge-${state?.mode ?? "simulated"}`}>
                {state?.mode === "online"
                  ? "ONLINE · Real Market Data"
                  : state?.mode === "hybrid"
                    ? "HYBRID"
                    : state?.mode === "replay"
                      ? "REPLAY"
                      : "SIMULATED"}
              </span>
              <span class="chip">Frozen OOS Window &gt; 2026-03-31 (<b>FROZEN</b> params)</span>
              <span class="sub">EUR / USD · 10 bps + DE InvStG Tax Audit in <a href="#/data">#/data</a></span>
            </div>
          </div>

          {researchView === "waterfall" && (
            <section class="card wide" aria-label="Tutorial versus hardened comparison">
              <div class="card-head">
                <h2>Tutorial vs. Hardened Strategy Comparison</h2>
                <span class="sub">course/unhardened baseline vs. causal, cost-adjusted, DSR-checked platform run</span>
              </div>
              <div class="table-wrap">
                <table class="mini full">
                  <thead>
                    <tr>
                      <th>Strategy</th>
                      <th>Mode</th>
                      <th>Tutorial / Stage-0</th>
                      <th class="n" title="Full-history unhardened baseline Sharpe">Waterfall Stage-0 SR</th>
                      <th class="n" title="Full-history causal, cost-adjusted Sharpe">Waterfall Hardened SR</th>
                      <th class="n" title="Hardened minus Stage-0 on identical full-history window">Realism Δ (full hist.)</th>
                      <th class="n" title="Net Sharpe on the active Scorecard intersection/OOS window (may differ from full-history waterfall)">Scorecard Net SR</th>
                      <th class="n" title="Deflated Sharpe Ratio adjusted for cumulative trial ledger N">DSR (Trials N)</th>
                      <th class="n" title="Walk-forward Out-of-Sample / In-Sample Sharpe ratio">OOS / IS</th>
                      <th title="DSR verdict badge at active cost level">Verdict</th>
                      <th>Waterfall</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(summary?.strategies ?? []).map((row) => {
                      const val = validation?.strategies?.find((v) => v.module_id === row.module_id);
                      const evDoc = waterfallDocs[row.module_id];
                      const wf = (
                        evDoc?.math_spec?.waterfall ??
                        (evDoc?.diagnostics?.waterfall as Record<string, unknown>[] | undefined) ??
                        row.waterfall ??
                        []
                      ) as Record<string, unknown>[];
                      const pickWfSr = (stage: Record<string, unknown> | null): number | null => {
                        if (!stage) return null;
                        for (const k of ["sharpe", "gross_sharpe", "sharpe_research", "sharpe_course_window", "sr"]) {
                          const v = stage[k];
                          if (typeof v === "number" && Number.isFinite(v)) return v;
                        }
                        return null;
                      };
                      const stage0 = wf.length ? wf[0] : null;
                      const stageEnd = wf.length >= 2 ? wf[wf.length - 1] : null;
                      const cs0 = evDoc?.cost_scenarios?.find((s) => s.cost_bps === 0);
                      const csBase = evDoc?.cost_scenarios?.find((s) => s.name === "base") ?? evDoc?.cost_scenarios?.find((s) => s.cost_bps === c.costBps);
                      const rowGrossSr = row.gross_sharpe != null && Number.isFinite(row.gross_sharpe) ? row.gross_sharpe : null;
                      const rowNetSr = row.sharpe != null && Number.isFinite(row.sharpe) ? row.sharpe : null;
                      const hasFrictionlessFallback = cs0 != null || rowGrossSr != null;
                      const rawStage0 = stage0
                        ? String(stage0.stage ?? stage0.step ?? stage0.name ?? "Stage 0")
                        : hasFrictionlessFallback ? `Frictionless (0 bps → ${c.costBps} bps)` : "–";
                      const stage0Label = rawStage0.includes("_")
                        ? rawStage0.replace(/_1n\b/gi, "_1/N").split("_").map((w) => w ? w[0].toUpperCase() + w.slice(1) : "").join(" ")
                        : rawStage0;
                      const tutSr = pickWfSr(stage0) ?? (cs0?.sharpe != null && Number.isFinite(cs0.sharpe) ? cs0.sharpe : rowGrossSr);
                      const wfHardSr = pickWfSr(stageEnd) ?? (csBase?.sharpe != null && Number.isFinite(csBase.sharpe) ? csBase.sharpe : rowNetSr);
                      const wfDelta = tutSr != null && wfHardSr != null ? wfHardSr - tutSr : null;
                      return (
                        <tr key={row.module_id}>
                          <td><b>{row.label}</b><div class="sub"><code>{row.module_id}</code></div></td>
                          <td><span class={`badge badge-${row.provenance.data_mode}`}>[{row.provenance.data_mode}]</span></td>
                          <td class="sub">{stage0Label}</td>
                          <td class="n">{tutSr != null ? tutSr.toFixed(2) : "–"}</td>
                          <td class="n">{wfHardSr != null ? wfHardSr.toFixed(2) : "–"}</td>
                          <td class={`n ${wfDelta != null ? (wfDelta < 0 ? "down-txt" : "up-txt") : ""}`}>
                            {wfDelta != null ? `${wfDelta >= 0 ? "+" : ""}${wfDelta.toFixed(2)}` : "–"}
                          </td>
                          <td class="n"><b>{row.sharpe != null ? row.sharpe.toFixed(2) : "–"}</b></td>
                          <td class="n">{row.dsr != null ? `${row.dsr.toFixed(3)} (N=${row.n_trials})` : "–"}</td>
                          <td class="n">{val?.oos_is_sharpe != null ? val.oos_is_sharpe.toFixed(2) : "–"}</td>
                          <td><Verdict v={row.verdict} /></td>
                          <td>
                            <button
                              type="button"
                              class="ghost pf-mini-btn"
                              style={{ whiteSpace: "nowrap" }}
                              onClick={() => onInspect(row.module_id, row.label, row.color, "attribution")}
                            >
                              Waterfall →
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {researchView === "dsp" && (
            DspLabImpl
              ? <DspLabImpl asOf={effectiveAsOf} theme={theme} onInspect={onInspect} />
              : <div class="card"><div class="empty">Loading DSP Signal Lab…</div></div>
          )}

          {researchView === "diagnostics" && (
            ResearchDiagImpl
              ? <ResearchDiagImpl strategies={summary?.strategies ?? []} controls={c} theme={theme} onInspect={onInspect} />
              : <div class="card"><div class="empty">Loading Regimes &amp; Diff diagnostics…</div></div>
          )}

          {researchView === "curves" && summary?.mixed_data_modes && !error && (
            <div class="banner warn">Mixed data modes on screen – simulated and replayed/real results are not comparable evidence.</div>
          )}
          {researchView === "curves" && mixedBlocked && (
            <div class="banner warn">
              <b>Provenance guard:</b> {error!.body.message}{" "}
              {Object.entries(error!.body.modes as Record<string, string>).map(([m, mode]) => (
                <span key={m} class="sub">{m}=[{mode}] </span>
              ))}
              <button type="button" onClick={() => set({ allowMixed: true })}>Compare anyway</button>
            </div>
          )}
          {researchView === "curves" && error && !mixedBlocked && <div class="banner">{error.message}</div>}

          {researchView === "curves" && <main class={loading ? "loading" : ""}>
            <section class="card wide">
              <div class="card-head">
                <h2>Strategies</h2>
                <span class="sub">
                  {summary ? `${summary.period.start.slice(0, 10)} → ${summary.period.end.slice(0, 10)} · ${summary.period.n} ${calendarLabel(summary.period.periods_per_year)}` : ""}
                  {series ? (() => {
                    const pts = series.series.map((s) =>
                      s.points_raw === s.equity.t.length ? `${s.equity.t.length}` : `${s.points_raw}→${s.equity.t.length}`,
                    );
                    const uniq = Array.from(new Set(pts));
                    return ` · ${uniq.length === 1 ? uniq[0] : pts.join(", ")} pts (LTTB)`;
                  })() : ""}
                  {latency != null ? ` · ${latency.toFixed(0)} ms` : ""}
                  {loading ? " · updating…" : ""}
                </span>
              </div>
              <div class="bench-bar" role="group" aria-label="Benchmark index overlays">
                <span class="sub">Benchmarks (as_of):</span>
                {BENCHMARK_PILLS.map((bp) => {
                  const on = selectedBench.includes(bp.id);
                  const idxMeta = benchIndices.find((i) => i.id === bp.id);
                  const noData = benchIndices.length > 0 && idxMeta != null && idxMeta.n === 0;
                  return (
                    <button
                      key={bp.id}
                      type="button"
                      class={`bench-pill ${on ? "on" : ""}`}
                      aria-pressed={on}
                      disabled={noData}
                      title={noData ? "No series in active snapshot" : idxMeta?.proxy}
                      onClick={() => toggleBench(bp.id)}
                    >
                      <span class="swatch" style={{ background: bp.color }} />
                      {bp.label}
                    </button>
                  );
                })}
              </div>
              {rndCatalogCurves.length > 0 && (
                <div class="bench-bar" role="group" aria-label="R&D Catalog curve overlays (pre-cutoff, 0 MiB)">
                  <span class="sub">R&amp;D Catalog (pre-cutoff, 0 MiB):</span>
                  {rndCatalogCurves.slice(0, 6).map((rc) => {
                    const on = selectedRndOverlays.includes(rc.id);
                    return (
                      <button
                        key={rc.id}
                        type="button"
                        class={`bench-pill ${on ? "on" : ""}`}
                        aria-pressed={on}
                        title={rc.proxy}
                        onClick={() => toggleRndOverlay(rc.id)}
                      >
                        <span class="swatch" style={{ background: rc.color }} />
                        {rc.label.length > 26 ? `${rc.label.slice(0, 26)}…` : rc.label}
                      </button>
                    );
                  })}
                </div>
              )}
              {series && series.series.length > 0 ? <EquityAndDrawdown series={series.series} overlays={overlaySeries} log={log} theme={theme} /> : <div class="empty">No results yet – run <code>qsp run</code>.</div>}
            </section>

            <section class="card wide">
              <div class="card-head">
                <h2>Scorecard {loading && <span class="badge badge-replay" style={{ marginLeft: 8 }}>Recalculating…</span>}</h2>
                <span class="sub">Verdict = Deflated Sharpe (green ≥ 0.95, yellow ≥ 0.50), excess of T-bill · decision = all six committee criteria</span>
              </div>
              {summary && (
                <Scorecard
                  rows={summary.strategies}
                  theme={theme}
                  costBps={c.costBps}
                  validation={validation?.strategies ?? null}
                  controls={c}
                  onInspect={onInspect}
                />
              )}
            </section>

            <section class="card span2">
              <div class="card-head"><h2>Correlation</h2><span class="sub">daily net returns{corr ? ` · n = ${corr.n_obs}` : ""}</span></div>
              {corr && corr.modules.length > 1 ? <CorrelationHeatmap data={corr} labels={labels} theme={theme} /> : <div class="empty">Needs two or more strategies.</div>}
            </section>

            <section class="card">
              <div class="card-head"><h2>Statistics self-test</h2><span class="sub">calibration on null models</span></div>
              <CalibrationPanel cal={cal} />
            </section>

            <section class="card">
              <div class="card-head"><h2>Bitemporal time travel</h2><span class="sub">what was known at as_of</span></div>
              {revision ? (
                <div class="revision">
                  <div class="sub">{revisionCap} · {revision.symbol} bar closing {revision.event_time.replace("T", " ").slice(0, 16)} UTC</div>
                  <table class="mini">
                    <tbody>
                      {revision.versions.map((v, i) => (
                        <tr key={v.knowledge_time}>
                          <td>{i === 0 ? "first print" : "correction"}</td>
                          <td class="n">{v.close.toFixed(2)}</td>
                          <td class="sub">known from {v.knowledge_time.replace("T", " ").slice(0, 16)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <div class="asof-value">
                    as_of {c.asOf ?? "latest"}:{" "}
                    {revisionValue === "none" ? <b>not yet happened – invisible</b>
                      : revisionValue ? <b>{revisionValue.close.toFixed(2)}</b> : "…"}
                  </div>
                  <div class="sub">Drag the as_of slider across the correction: the value flips; the future is never visible.</div>
                </div>
              ) : <div class="empty">No revisions in this snapshot.</div>}
            </section>

            <section class="card">
              <div class="card-head"><h2>Modules</h2><span class="sub">live registry (TTL leases, no Docker socket)</span></div>
              <ModulesPanel modules={modules} theme={theme} />
            </section>

            <section class="card span2">
              <div class="card-head"><h2>Activity</h2><span class="sub">control-plane event stream</span></div>
              <ul class="activity">
                {activity.map((a, i) => (
                  <li key={i}><span class="sub">{a.ts.slice(11, 19)}</span> {a.text}</li>
                ))}
                {!activity.length && <li class="sub">Listening for control-plane lifecycle events…</li>}
              </ul>
            </section>
          </main>}
        </>
      )}

      {drawerTarget && (
        DrawerImpl ? (
          <DrawerImpl
            key={`${drawerTarget.moduleId}-${drawerTarget.tab ?? "overview"}`}
            moduleId={drawerTarget.moduleId}
            label={drawerTarget.label}
            color={drawerTarget.color}
            controls={c}
            theme={theme}
            initialTab={drawerTarget.tab}
            onClose={() => setDrawerTarget(null)}
          />
        ) : (
          <div class="drawer-backdrop" onClick={() => setDrawerTarget(null)}>
            <aside class="drawer" role="dialog" aria-label="Loading drawer" onClick={(e) => e.stopPropagation()}>
              <div class="drawer-head">
                <div class="drawer-title-wrap">
                  <h2 class="drawer-title">{drawerTarget.label ?? drawerTarget.moduleId}</h2>
                </div>
                <button type="button" class="ghost drawer-close" onClick={() => setDrawerTarget(null)} aria-label="Close drawer">
                  ✕
                </button>
              </div>
              <div class="empty" style={{ padding: "24px 18px" }}>
                Loading Strategy Deep-Dive Drawer…{" "}
                <button type="button" class="ghost pf-mini-btn" onClick={() => window.location.reload()}>
                  Reload app
                </button>
              </div>
            </aside>
          </div>
        )
      )}

      <footer class="sub">
        {activeMode === "simulated"
          ? `Synthetic data in mode [simulated] · snapshot ${snapshotHash ? snapshotHash.slice(0, 8) : "–"} – planted signals with known mechanics. Model calculation, not investment advice.`
          : activeMode
            ? `Active mode [${activeMode}] · snapshot ${snapshotHash ? snapshotHash.slice(0, 8) : "–"} · point-in-time verified provenance. Model calculation, not investment advice.`
            : "Quant Strategy Platform · causal backtests & bitemporal data. Model calculation, not investment advice."}
      </footer>
    </div>
  );
}

render(<App />, document.getElementById("app")!);

/** Which calendar the scorecard's rows follow (the compare-engine snaps the annualisation to the row density). */
function calendarLabel(ppy: number): string {
  if (ppy === 252) return "exchange sessions (252 a year)";
  if (ppy === 365) return "days (365 a year)";
  return `periods (${Math.round(ppy * 100) / 100} a year)`;
}
