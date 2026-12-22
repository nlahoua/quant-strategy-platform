// Lazy-loaded Portfolio & Asset/ETF Selector Tab (M8, PLAN.md §3.13, §3.14).
// Viewer-safe by default: What-If basket lives strictly in volatile browser RAM.
// Permanent disclaimer: "Model calculation, not investment advice."

import { useCallback, useEffect, useMemo, useState } from "preact/hooks";
import { api, type DailyCheckDoc, getAdminToken, type Module, type PlatformState, type ShadowStatusDoc } from "./api";
import {
  executionVenueHint,
  formatOrderChecklistCsv,
  formatOrderChecklistMarkdown,
  parseBrokerCsvLocal,
  type ParsedCsvResult,
  SYNTHETIC_DEMO_CSV,
} from "./portfolio-ops";
import type { Theme } from "./theme";

type HoldingRow = {
  symbol: string;
  isin: string;
  name: string;
  asset_class: string;
  status: "core_hold" | "tradable" | "non_tradable";
  value_eur: number;
  weight: number;
  unrealized_return_pct: number;
  unrealized_gain_eur: number;
  savings_plan: boolean;
  currency: string;
  sector: string;
  region: string;
  is_private: boolean;
};

type EtfOverlap = {
  etf_a: string;
  etf_b: string;
  date_a?: string;
  date_b?: string;
  warning: boolean;
  weight_overlap: number;
  shared_count: number;
  count_a: number;
  count_b: number;
  definition: string;
};

type ClusterWarn = {
  symbols: string[];
  weight: number;
  mean_corr: number;
  min_corr: number;
};

type AnalyzeDoc = {
  as_of: string;
  meta: {
    portfolio_id: string;
    base_currency: string;
    valuation_date: string;
    stated_total_eur: number | null;
    authoritative_total_eur: number;
    discrepancy_eur: number | null;
    is_private: boolean;
    warnings: string[];
    available_portfolios: string[];
  } | null;
  holdings: HoldingRow[];
  breakdown: {
    total_eur: number;
    direct: Record<string, Record<string, number>>;
    lookthrough: Record<string, Record<string, number>>;
    sector_hhi: number;
    max_sector_weight: number;
    warnings: { kind: string; sector: string; weight: number; threshold: number }[];
  };
  etf_overlaps: EtfOverlap[];
  correlation_clusters: ClusterWarn[];
};

type ScreenItem = {
  symbol: string;
  isin: string;
  name: string;
  asset_class: string;
  exchange: string;
  currency: string;
  sector: string;
  region: string;
  ter: number;
  last_price_eur: number | null;
  adv_eur: number | null;
  ann_vol: number | null;
  momentum_12m: number | null;
  corr_to_portfolio: number | null;
  in_portfolio: boolean;
};

type ProposalPosition = {
  symbol: string;
  isin?: string;
  name?: string;
  status: string;
  asset_class: string;
  current_eur: number;
  target_eur: number;
  delta_eur: number;
  current_weight: number;
  target_weight: number;
  action: string;
  realized_gain_eur: number;
  last_price_eur?: number | null;
  est_shares?: number | null;
  teilfreistellung_rate?: number;
  estimated_tax_eur?: number;
};

type Proposal = {
  method: string;
  ok: boolean;
  reason: string;
  trade_count: number;
  trades_suppressed: number;
  total_fees_eur: number;
  estimated_tax_eur?: number;
  net_friction_eur?: number;
  cash_residual_eur: number;
  ex_ante_vol: number;
  diversification_ratio: number;
  effective_n: number;
  rc_dispersion: number;
  etf_overlap_pct: number;
  max_sector_weight: number;
  realized_gain_total_eur: number;
  positions: ProposalPosition[];
};

type ProposeDoc = {
  as_of: string;
  disclaimer: string;
  hindsight_universe: boolean;
  rf_estr_ann: number;
  ledoit_wolf_shrinkage: number;
  fixed_fee_eur: number;
  min_rebalance_delta_eur: number;
  proposals: Proposal[];
};

const METHOD_LABELS: Record<string, string> = {
  hold_current: "Hold Current",
  equal_weight: "1/N Baseline",
  markowitz: "Markowitz (MV)",
  min_variance: "Min-Variance",
  max_sharpe: "Max-Sharpe",
  erc: "Risk Parity (ERC)",
  hrp: "HRP (Hierarchical)",
  black_litterman: "Black-Litterman",
};

function statusBadge(status: HoldingRow["status"]) {
  if (status === "non_tradable") {
    return (
      <span class="verdict verdict-red">
        <span class="verdict-icon" aria-hidden="true">⊘</span>
        Quarantine / non-tradable
      </span>
    );
  }
  if (status === "core_hold") {
    return (
      <span class="verdict verdict-green">
        <span class="verdict-icon" aria-hidden="true">⚓</span>
        Core Hold
      </span>
    );
  }
  return (
    <span class="verdict verdict-grey">
      <span class="verdict-icon" aria-hidden="true">⇄</span>
      Tradable
    </span>
  );
}

function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return `${(v * 100).toFixed(digits)}%`;
}

function fmtEur(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return `${v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })} €`;
}

export default function PortfolioTab(props: {
  modules: Module[];
  state: PlatformState | null;
  theme: Theme;
  unlocked: boolean;
  asOf?: string | null;
  onInspect: (moduleId: string, label?: string, color?: string | null) => void;
}) {
  const effectiveAsOf = useMemo(
    () => (props.asOf ? `${props.asOf}T23:59:59Z` : new Date().toISOString()),
    [props.asOf],
  );
  const hasSelector = props.modules.some((m) => m.module_id === "universe-selector");
  const hasOptimizer = props.modules.some((m) => m.module_id === "portfolio-optimizer");

  const [portfolioId, setPortfolioId] = useState<string>("");
  const [analyze, setAnalyze] = useState<AnalyzeDoc | null>(null);
  const [analyzeErr, setAnalyzeErr] = useState<string | null>(null);

  const [bdScope, setBdScope] = useState<"lookthrough" | "direct">("lookthrough");
  const [bdDim, setBdDim] = useState<"sector" | "currency">("sector");
  const [bdView, setBdView] = useState<"chart" | "table">("chart");

  // Screener state (viewer-safe)
  const [query, setQuery] = useState("");
  const [acFilter, setAcFilter] = useState("all");
  const [lowCorr, setLowCorr] = useState(false);
  const [maxTer, setMaxTer] = useState("");
  const [screenSort, setScreenSort] = useState<"default" | "corr" | "ter" | "vol" | "symbol">("default");
  const [screenItems, setScreenItems] = useState<ScreenItem[]>([]);
  const [whatIf, setWhatIf] = useState<string[]>([]); // RAM-only

  // Optimizer state
  const [cashInflow, setCashInflow] = useState("0");
  const [buyOnly, setBuyOnly] = useState(false);
  const [taxAware, setTaxAware] = useState(false);
  const [cap25, setCap25] = useState(true);
  const [onlyActionable, setOnlyActionable] = useState(true);
  const [proposeDoc, setProposeDoc] = useState<ProposeDoc | null>(null);
  const [proposeLoading, setProposeLoading] = useState(false);
  const [proposeErr, setProposeErr] = useState<string | null>(null);
  const [selectedMethod, setSelectedMethod] = useState<string>("erc");
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [copiedSheet, setCopiedSheet] = useState(false);
  const [dailyCheck, setDailyCheck] = useState<DailyCheckDoc | null>(null);
  const [shadowDoc, setShadowDoc] = useState<ShadowStatusDoc | null>(null);

  // Local offline CSV validator state (0 bytes sent over network)
  const [csvText, setCsvText] = useState("");
  const [csvPortfolioId, setCsvPortfolioId] = useState("local_imported");
  const [csvResult, setCsvResult] = useState<ParsedCsvResult | null>(null);
  const [csvErr, setCsvErr] = useState<string | null>(null);

  // German Tax Cockpit state
  const [taxYear, setTaxYear] = useState<number>(2026);
  const [pauschUsed, setPauschUsed] = useState<string>("0");
  const [genLossPool, setGenLossPool] = useState<string>("0");
  const [eqLossPool, setEqLossPool] = useState<string>("0");
  const [stressDoc, setStressDoc] = useState<{
    total_eur: number;
    eur_usd_spot: number;
    disclaimer: string;
    scenarios: { id: string; label: string; description: string; pnl_eur: number; impact_pct: number; post_stress_eur: number; worst_drivers: { symbol: string; pnl_eur: number }[] }[];
  } | null>(null);
  const [taxDoc, setTaxDoc] = useState<{
    disclaimer: string;
    abgeltungsteuer_soli_rate: number;
    basiszins?: number;
    tax_year?: number | null;
    pauschbetrag_remaining_eur: number;
    taxable_gain_after_tf_eur: number;
    harvestable_gain_eur: number;
    vorabpauschale_liquidity_eur: number;
    annual_ter_drag_eur: number;
    annual_ter_drag_bps: number;
    annual_dist_gross_eur: number;
    annual_dist_net_eur: number;
    positions?: { symbol: string; fund_category?: string; teilfreistellung_rate?: number; vorabpauschale_tax_eur?: number }[];
  } | null>(null);
  const [attrDoc, setAttrDoc] = useState<{
    ok: boolean;
    n_obs?: number;
    alpha_ann?: number;
    alpha_t_hac?: number;
    r2?: number;
    factors?: Record<string, { beta: number; t_stat: number; p_value: number }>;
  } | null>(null);

  const loadAnalyze = useCallback(async () => {
    if (!hasSelector) return;
    try {
      const q = new URLSearchParams({ as_of: effectiveAsOf });
      if (portfolioId) q.set("portfolio_id", portfolioId);
      const r = await fetch(`/api/modules/universe-selector/v1/analyze?${q.toString()}`, {
        headers: getAdminToken() ? { Authorization: `Bearer ${getAdminToken()}` } : {},
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const doc = (await r.json()) as AnalyzeDoc;
      setAnalyze(doc);
      setAnalyzeErr(null);
    } catch (ex) {
      setAnalyzeErr((ex as Error).message);
    }
  }, [hasSelector, effectiveAsOf, portfolioId, props.unlocked]);

  const loadScreen = useCallback(async () => {
    if (!hasSelector) return;
    try {
      const q = new URLSearchParams({ as_of: effectiveAsOf });
      if (query.trim()) q.set("query", query.trim());
      if (acFilter !== "all") q.set("asset_class", acFilter);
      if (lowCorr) {
        q.set("max_corr", "0.45");
        if (portfolioId) q.set("portfolio_id", portfolioId);
      }
      if (maxTer.trim()) {
        const parsed = parseFloat(maxTer);
        if (Number.isFinite(parsed)) q.set("max_ter", String(parsed / 100));
      }
      const r = await fetch(`/api/modules/universe-selector/v1/screen?${q.toString()}`, {
        headers: getAdminToken() ? { Authorization: `Bearer ${getAdminToken()}` } : {},
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const doc = await r.json();
      setScreenItems(doc.items ?? []);
    } catch {
      setScreenItems([]);
    }
  }, [hasSelector, effectiveAsOf, query, acFilter, lowCorr, maxTer, portfolioId, props.unlocked]);

  const runPropose = useCallback(async () => {
    if (!hasOptimizer) return;
    setProposeLoading(true);
    setProposeErr(null);
    try {
      const inflow = Math.max(0, Number(cashInflow) || 0);
      const r = await fetch("/api/modules/portfolio-optimizer/v1/propose", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(getAdminToken() ? { Authorization: `Bearer ${getAdminToken()}` } : {}),
        },
        body: JSON.stringify({
          as_of: effectiveAsOf,
          portfolio_id: portfolioId || undefined,
          what_if_symbols: whatIf,
          cash_inflow_eur: inflow,
          max_weight: cap25 ? 0.25 : 0.35,
          buy_only: buyOnly,
          tax_aware: taxAware,
        }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const doc = (await r.json()) as ProposeDoc;
      setProposeDoc(doc);
    } catch (ex) {
      setProposeErr((ex as Error).message);
    } finally {
      setProposeLoading(false);
    }
  }, [hasOptimizer, effectiveAsOf, portfolioId, whatIf, cashInflow, cap25, buyOnly, taxAware, props.unlocked]);

  useEffect(() => {
    if (!props.unlocked && analyze?.meta?.is_private) {
      setPortfolioId("");
      setAnalyze(null);
      setProposeDoc(null);
    }
  }, [props.unlocked, analyze?.meta?.is_private]);

  useEffect(() => {
    loadAnalyze();
  }, [loadAnalyze]);

  useEffect(() => {
    const h = setTimeout(loadScreen, 160);
    return () => clearTimeout(h);
  }, [loadScreen]);

  useEffect(() => {
    const h = setTimeout(runPropose, 200);
    return () => clearTimeout(h);
  }, [runPropose]);

  // Fetch M11.7 stress test, M11.9 FF5+Mom attribution, dailyCheck, and shadowStatus (heavy, independent of tax inputs)
  useEffect(() => {
    const headers: Record<string, string> = getAdminToken() ? { Authorization: `Bearer ${getAdminToken()}` } : {};
    const q = new URLSearchParams({ as_of: effectiveAsOf });
    if (portfolioId) q.set("portfolio_id", portfolioId);
    if (hasSelector) {
      fetch(`/api/modules/universe-selector/v1/stress?${q.toString()}`, { headers })
        .then((r) => (r.ok ? r.json() : null))
        .then((d) => setStressDoc(d))
        .catch(() => setStressDoc(null));
    }
    fetch(`/api/data/v1/portfolio/attribution?as_of=${encodeURIComponent(effectiveAsOf)}&module_id=allocator`, { headers })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setAttrDoc(d))
      .catch(() => setAttrDoc(null));
    api.dailyCheck().then((d) => setDailyCheck(d)).catch(() => setDailyCheck(null));
    api.shadowStatus().then((d) => setShadowDoc(d)).catch(() => setShadowDoc(null));
  }, [hasSelector, effectiveAsOf, portfolioId, props.unlocked]);

  // Isolated fast German Tax Cockpit fetch (abortable so rapid year / loss-pool edits never lag behind stress/optimizer)
  useEffect(() => {
    const ctrl = new AbortController();
    const headers: Record<string, string> = getAdminToken() ? { Authorization: `Bearer ${getAdminToken()}` } : {};
    const q = new URLSearchParams({ as_of: effectiveAsOf });
    if (portfolioId) q.set("portfolio_id", portfolioId);
    const pbUsed = Math.max(0, Math.min(2000, Number(pauschUsed) || 0));
    const gLoss = Math.max(0, Number(genLossPool) || 0);
    const eLoss = Math.max(0, Number(eqLossPool) || 0);
    fetch(
      `/api/data/v1/portfolio/tax-de?${q.toString()}&tax_year=${taxYear}&pauschbetrag_used_eur=${pbUsed}&general_loss_pool_eur=${gLoss}&equity_loss_pool_eur=${eLoss}`,
      { headers, signal: ctrl.signal },
    )
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => setTaxDoc(d))
      .catch((e) => {
        if (e?.name !== "AbortError") setTaxDoc(null);
      });
    return () => ctrl.abort();
  }, [effectiveAsOf, portfolioId, props.unlocked, taxYear, pauschUsed, genLossPool, eqLossPool]);

  const toggleWhatIf = (sym: string) => {
    setWhatIf((prev) => (prev.includes(sym) ? prev.filter((x) => x !== sym) : [...prev, sym]));
  };

  const bdEntries = useMemo(() => {
    const map = analyze?.breakdown?.[bdScope]?.[bdDim] ?? {};
    return Object.entries(map).sort((a, b) => b[1] - a[1]);
  }, [analyze, bdScope, bdDim]);

  const sortedScreenItems = useMemo(() => {
    const arr = [...screenItems];
    if (screenSort === "corr") return arr.sort((a, b) => (a.corr_to_portfolio ?? 99) - (b.corr_to_portfolio ?? 99));
    if (screenSort === "ter") return arr.sort((a, b) => (a.ter > 0 ? a.ter : 99) - (b.ter > 0 ? b.ter : 99));
    if (screenSort === "vol") return arr.sort((a, b) => (a.ann_vol ?? 99) - (b.ann_vol ?? 99));
    if (screenSort === "symbol") return arr.sort((a, b) => a.symbol.localeCompare(b.symbol));
    return arr;
  }, [screenItems, screenSort]);

  const activeProposal = useMemo(
    () => proposeDoc?.proposals.find((p) => p.method === selectedMethod) ?? proposeDoc?.proposals[0] ?? null,
    [proposeDoc, selectedMethod],
  );

  const cliCmd = whatIf.length
    ? whatIf.map((s) => `uv run qsp universe add ${s}`).join(" ; ")
    : "uv run qsp universe add XEON.DE";

  const handleCopy = () => {
    navigator.clipboard?.writeText(cliCmd).then(() => {
      setCopiedCmd(true);
      setTimeout(() => setCopiedCmd(false), 1500);
    }).catch(() => undefined);
  };

  const downloadTextFile = (filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const runLocalCsvParse = (raw: string, pid = csvPortfolioId) => {
    try {
      setCsvErr(null);
      setCsvResult(parseBrokerCsvLocal(raw, pid.trim() || "local_imported"));
    } catch (ex) {
      setCsvResult(null);
      setCsvErr((ex as Error).message);
    }
  };

  if (!hasSelector && !hasOptimizer) {
    return (
      <main class="readiness-grid">
        <section class="card wide">
          <div class="card-head">
            <h2>Portfolio &amp; Asset/ETF Selector (M8)</h2>
            <span class="sub">module slot awaiting live leases</span>
          </div>
          <div class="banner warn">Model calculation, not investment advice — no broker connection, no order execution.</div>
          <p class="sub">
            Start <code>universe-selector</code> and <code>portfolio-optimizer</code> with{" "}
            <code>uv run qsp module add universe-selector</code> and{" "}
            <code>uv run qsp module add portfolio-optimizer</code> (current mode: <b>[{props.state?.mode ?? "unknown"}]</b>).
          </p>
        </section>
      </main>
    );
  }

  const meta = analyze?.meta;
  const available = meta?.available_portfolios ?? [];

  return (
    <main class="portfolio-grid">
      {dailyCheck && (() => {
        const hasAttention = dailyCheck.status !== "ready" || dailyCheck.shadow_cusum_alarm || dailyCheck.veto_count > 0;
        const dcBadge = !hasAttention ? "Ready for Daily Review" : dailyCheck.shadow_cusum_alarm ? "Attention (CUSUM)" : "Check Attention";
        return (
        <section
          class={`daily-check-bar ${!hasAttention ? "daily-check-ok" : "daily-check-warn"}`}
          aria-label="Production readiness daily check"
        >
          <div class="daily-check-items">
            <span class={`verdict ${!hasAttention ? "verdict-green" : "verdict-yellow"}`}>
              <span class="verdict-icon" aria-hidden="true">{!hasAttention ? "✓" : "!"}</span>
              {dcBadge}
            </span>
            <span>Mode: <b>{dailyCheck.mode}</b></span>
            <span>Merkle: <b>{dailyCheck.merkle_ok ? "OK" : "CHECK"}</b></span>
            <span>Strats: <b>{dailyCheck.active_strategies_count}</b></span>
            <span>Trials N: <b>{dailyCheck.total_trials_n}</b></span>
            <span>Q: <b>{dailyCheck.quarantine_rows}</b></span>
            <span>Vetoes: <b>{dailyCheck.veto_count}</b></span>
            <span>
              Shadow: <b>{dailyCheck.shadow_days ?? 0}/{dailyCheck.shadow_target_days ?? 40}d</b>{" "}
              ({dailyCheck.shadow_cusum_alarm ? "CUSUM!" : "OK"})
            </span>
          </div>
          <span class="sub">{dailyCheck.max_event_time ? `Data thru ${dailyCheck.max_event_time.slice(0, 10)}` : ""}</span>
        </section>
        );
      })()}
      <div class="banner warn wide-banner" role="note">
        <b>Model calculation, not investment advice.</b> No broker connection, no credentials, no order execution.
        Backtest universes carry <code>hindsight_universe: true</code> — risk structure and fee drag are informative, historical returns are not proof of alpha.
      </div>

      {/* Portfolio summary header */}
      <section class="card wide">
        <div class="card-head">
          <div class="pf-title-row">
            <h2>My Portfolio &amp; Asset/ETF Selector</h2>
            {meta && (
              <span class={`pf-badge ${meta.is_private ? "pf-private" : "pf-demo"}`}>
                {meta.is_private ? "private · local only" : "demo · synthetic"}
              </span>
            )}
            {meta && <span class="chip">{meta.portfolio_id} · {meta.valuation_date}</span>}
          </div>
          <div class="pf-actions">
            {props.unlocked && available.length > 1 && (
              <select
                aria-label="Select portfolio"
                value={portfolioId || meta?.portfolio_id || ""}
                onChange={(e) => setPortfolioId((e.target as HTMLSelectElement).value)}
              >
                {available.map((pid) => (
                  <option key={pid} value={pid}>{pid}</option>
                ))}
              </select>
            )}
            {hasOptimizer && (
              <button
                type="button"
                class="ghost"
                onClick={() => props.onInspect("portfolio-optimizer", "Portfolio Optimizer", "#059669")}
              >
                Inspect Math &amp; KPIs (KaTeX)
              </button>
            )}
          </div>
        </div>

        {analyzeErr && <div class="banner">Selector error: {analyzeErr}</div>}

        {meta && (
          <div class="pf-summary-strip">
            <div class="tele-item">
              <span class="sub">Authoritative Total</span>
              <b>{fmtEur(meta.authoritative_total_eur)}</b>
            </div>
            <div class="tele-item">
              <span class="sub">Stated Total</span>
              <b>{meta.stated_total_eur != null ? fmtEur(meta.stated_total_eur) : "–"}</b>
            </div>
            <div class="tele-item">
              <span class="sub">Positions</span>
              <b>{analyze?.holdings.length ?? 0}</b>
            </div>
            <div class="tele-item">
              <span class="sub">Core ETF Overlap</span>
              <b>{analyze?.etf_overlaps?.[0] ? fmtPct(analyze.etf_overlaps[0].weight_overlap) : "–"}</b>
            </div>
            <div class="tele-item">
              <span class="sub">Sector HHI (LT)</span>
              <b>{analyze ? analyze.breakdown.sector_hhi.toFixed(3) : "–"}</b>
            </div>
            <div class="tele-item">
              <span class="sub">Min Delta / Fee</span>
              <b>{fmtEur(proposeDoc?.min_rebalance_delta_eur ?? 50)} / {fmtEur(proposeDoc?.fixed_fee_eur ?? 1)}</b>
            </div>
          </div>
        )}

        {meta?.warnings?.map((w, i) => (
          <div key={i} class="banner warn pf-mini-warn">
            <span aria-hidden="true">⚠</span> {w}
          </div>
        ))}
      </section>

      {/* ETF overlap & cluster warnings */}
      {analyze && ((analyze.etf_overlaps?.length ?? 0) > 0 || (analyze.correlation_clusters?.length ?? 0) > 0) && (
        <section class="card wide">
          <div class="card-head">
            <h2>ETF Overlap &amp; Concentration Clusters</h2>
            <span class="sub">computed causally from holdings &amp; EUR daily return correlations</span>
          </div>
          <div class="pf-warn-grid">
            {analyze.etf_overlaps.map((ov) => (
              <div key={`${ov.etf_a}-${ov.etf_b}`} class={`slot-box ${ov.warning ? "pf-box-warn" : "slot-ready"}`}>
                <div class="slot-head">
                  <b>{ov.etf_a} ↔ {ov.etf_b}</b>
                  <span class={`verdict verdict-${ov.warning ? "yellow" : "green"}`}>
                    <span class="verdict-icon" aria-hidden="true">{ov.warning ? "▲" : "✓"}</span>
                    {fmtPct(ov.weight_overlap)} weight overlap
                  </span>
                </div>
                <div class="sub" style={{ marginTop: 4 }}>
                  {ov.shared_count} shared holdings ({ov.count_a} vs. {ov.count_b}) · as of {ov.date_a ?? effectiveAsOf.slice(0, 10)} · {ov.definition}
                </div>
                {ov.weight_overlap >= 0.7 && (
                  <div class="sub" style={{ marginTop: 4 }}>
                    <b>Retail hint:</b> High look-through overlap — consolidating into one core world ETF reduces duplicate order fees and complexity.
                  </div>
                )}
              </div>
            ))}
            {analyze.correlation_clusters.map((cl, idx) => (
              <div key={idx} class="slot-box pf-box-warn">
                <div class="slot-head">
                  <b>Correlation Cluster ({cl.symbols.length} titles)</b>
                  <span class="verdict verdict-yellow">
                    <span class="verdict-icon" aria-hidden="true">▲</span>
                    {fmtPct(cl.weight)} weight · r = {cl.mean_corr.toFixed(2)}
                  </span>
                </div>
                <div class="sub" style={{ marginTop: 4 }}>
                  <code>{cl.symbols.join(", ")}</code> (min pairwise r = {cl.min_corr.toFixed(2)})
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Breakdown (Direct vs Look-Through, Chart/Table toggle) */}
      <section class="card">
        <div class="card-head">
          <h2>Exposure Breakdown</h2>
          <div class="pf-toggles">
            <div class="seg" role="group" aria-label="Breakdown scope">
              <button type="button" class={bdScope === "lookthrough" ? "on" : ""} onClick={() => setBdScope("lookthrough")}>Look-through</button>
              <button type="button" class={bdScope === "direct" ? "on" : ""} onClick={() => setBdScope("direct")}>Direct</button>
            </div>
            <div class="seg" role="group" aria-label="Breakdown dimension">
              <button type="button" class={bdDim === "sector" ? "on" : ""} onClick={() => setBdDim("sector")}>Sector</button>
              <button type="button" class={bdDim === "currency" ? "on" : ""} onClick={() => setBdDim("currency")}>Currency</button>
            </div>
            <div class="seg" role="group" aria-label="Display format">
              <button type="button" class={bdView === "chart" ? "on" : ""} onClick={() => setBdView("chart")}>Chart</button>
              <button type="button" class={bdView === "table" ? "on" : ""} onClick={() => setBdView("table")}>Table</button>
            </div>
          </div>
        </div>
        {bdView === "chart" ? (
          <div class="pf-bars">
            {bdEntries.slice(0, 10).map(([label, w]) => (
              <div key={label} class="pf-bar-row">
                <span class="pf-bar-label">{label}</span>
                <div class="cap-bar pf-bar-track"><div style={{ width: `${Math.min(100, w * 100)}%` }} /></div>
                <span class="n pf-bar-val">{fmtPct(w)}</span>
              </div>
            ))}
            {!bdEntries.length && <div class="empty">{!analyze ? "Computing look-through exposure…" : "No exposure data."}</div>}
          </div>
        ) : (
          <div class="table-wrap">
            <table class="mini full">
              <thead><tr><th>{bdDim === "sector" ? "Sector" : "Economic Currency"}</th><th class="n">Weight</th></tr></thead>
              <tbody>
                {bdEntries.map(([label, w]) => (
                  <tr key={label}><td>{label}</td><td class="n">{fmtPct(w, 2)}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Screener & What-If Basket */}
      <section class="card">
        <div class="card-head">
          <h2>Stock &amp; ETF Screener</h2>
          <span class="sub">What-If selection (browser RAM only)</span>
        </div>
        <div class="pf-filter-row">
          <input
            type="search"
            placeholder="Search ticker, name, ISIN…"
            value={query}
            onInput={(e) => setQuery((e.target as HTMLInputElement).value)}
            aria-label="Search universe"
          />
          <select value={acFilter} onChange={(e) => setAcFilter((e.target as HTMLSelectElement).value)} aria-label="Asset class filter">
            <option value="all">All classes</option>
            <option value="etf">ETF</option>
            <option value="equity">Equity</option>
            <option value="crypto">Crypto</option>
          </select>
          <input
            type="text"
            class="pf-ter-input"
            placeholder="Max TER %"
            value={maxTer}
            onInput={(e) => setMaxTer((e.target as HTMLInputElement).value)}
            aria-label="Max TER percent"
          />
          <label class="pf-check">
            <input type="checkbox" checked={lowCorr} onChange={(e) => setLowCorr((e.target as HTMLInputElement).checked)} />
            Low corr (&le; 0.45)
          </label>
          <select aria-label="Sort screener" value={screenSort} onChange={(e) => setScreenSort((e.target as HTMLSelectElement).value as typeof screenSort)}>
            <option value="default">Sort: Default</option>
            <option value="corr">Corr ↑</option>
            <option value="ter">TER ↑</option>
            <option value="vol">Vol ↑</option>
            <option value="symbol">Symbol A→Z</option>
          </select>
        </div>
        <div class="table-wrap pf-scroll-sm">
          <table class="mini full">
            <thead>
              <tr><th>Symbol / ISIN</th><th>Class</th><th class="n">Price (€)</th><th class="n">TER</th><th class="n">Vol</th><th class="n">Corr</th><th>What-If</th></tr>
            </thead>
            <tbody>
              {sortedScreenItems.slice(0, 50).map((it) => {
                const picked = whatIf.includes(it.symbol);
                return (
                  <tr key={it.symbol}>
                    <td>
                      <b>{it.symbol}</b>
                      <div class="sub">{it.name}{it.isin ? ` · ` : ""}{it.isin ? <code>{it.isin}</code> : null}</div>
                    </td>
                    <td>{it.asset_class}</td>
                    <td class="n">{it.last_price_eur != null ? fmtEur(it.last_price_eur) : "–"}</td>
                    <td class="n">{it.ter > 0 ? `${(it.ter * 100).toFixed(2)}%` : "–"}</td>
                    <td class="n">{fmtPct(it.ann_vol)}</td>
                    <td class="n">{it.corr_to_portfolio != null ? it.corr_to_portfolio.toFixed(2) : "–"}</td>
                    <td>
                      <button type="button" class={`ghost pf-mini-btn ${picked ? "on" : ""}`} onClick={() => toggleWhatIf(it.symbol)}>
                        {picked ? "✓ Added" : "+ Add"}
                      </button>
                    </td>
                  </tr>
                );
              })}
              {!screenItems.length && <tr><td colSpan={7} class="sub">No candidates match the current filters.</td></tr>}
            </tbody>
          </table>
        </div>
        <div class="pf-cli-box">
          <code class="inline-code">{cliCmd}</code>
          <button type="button" class="ghost pf-mini-btn" onClick={handleCopy}>{copiedCmd ? "Copied" : "Copy CLI"}</button>
        </div>
      </section>

      {/* Holdings Table */}
      <section class="card wide">
        <div class="card-head">
          <h2>Holdings</h2>
          <span class="sub">status badges never rely on color alone · EUR values at valuation date</span>
        </div>
        <div class="table-wrap">
          <table class="mini full">
            <thead>
              <tr>
                <th>Symbol</th><th>Name</th><th>Status</th><th>Class</th><th>CCY</th><th>Sector</th>
                <th class="n">Value (EUR)</th><th class="n">Weight</th><th class="n">Return</th>
              </tr>
            </thead>
            <tbody>
              {(analyze?.holdings ?? []).map((h) => (
                <tr key={h.symbol}>
                  <td>
                    <code>{h.symbol}</code>
                    {h.savings_plan && <span class="chip" style={{ marginLeft: 4 }}>SPAR</span>}
                    {h.symbol === "SIMBTC" && <span class="chip" style={{ marginLeft: 4 }} title="Synthetic simulation ticker — replace with real BTC-EUR spot or crypto ETP for live orders">Sim Ticker</span>}
                  </td>
                  <td>{h.name}</td>
                  <td>{statusBadge(h.status)}</td>
                  <td>{h.asset_class}</td>
                  <td>{h.currency}</td>
                  <td>{h.sector}</td>
                  <td class="n">{fmtEur(h.value_eur)}</td>
                  <td class="n">{fmtPct(h.weight)}</td>
                  <td class="n">{h.unrealized_return_pct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Decision 3A: Shadow Incubation Sleeves (Paper Preview Only — excluded from live orders) */}
      {shadowDoc && (
        <section
          class="card wide shadow-panel"
          aria-label="Shadow incubation sleeves paper preview"
          data-testid="portfolio-shadow-panel"
        >
          <div class="card-head">
            <div>
              <h2>Shadow Incubation Sleeves (4–8 Weeks Paper Gate)</h2>
              <span class="sub">
                Tracked strictly in forward paper shadow mode before any real capital deployment.
              </span>
            </div>
            <div class="pf-actions">
              <span class="verdict verdict-yellow">PAPER PREVIEW ONLY · EXCLUDED FROM ORDER SHEET</span>
              <span class="chip">
                Day <b>{shadowDoc.master_journal.observed_days}</b> / {shadowDoc.master_journal.min_shadow_days}–{shadowDoc.master_journal.target_shadow_days}d
              </span>
            </div>
          </div>
          <div class="shadow-grid">
            {shadowDoc.sleeves.map((s) => {
              const totalEur = analyze?.meta?.authoritative_total_eur ?? 0;
              const loEur = totalEur * s.recommended_min_pct;
              const hiEur = totalEur * s.recommended_max_pct;
              return (
                <article key={s.module_id} class="shadow-sleeve">
                  <div class="shadow-sleeve-head">
                    <div>
                      <strong>{s.label}</strong>{" "}
                      <span class="chip">
                        {(s.recommended_min_pct * 100).toFixed(0)}–{(s.recommended_max_pct * 100).toFixed(0)}% Target
                      </span>
                    </div>
                    <span class={`verdict ${s.gate_status === "graduated" ? "verdict-green" : s.gate_status === "alarm" ? "verdict-red" : "verdict-yellow"}`}>
                      {s.gate_status === "graduated" ? "✓ Gate Passed" : s.gate_status === "alarm" ? "✕ CUSUM Alarm" : `${s.observed_days}/${s.target_shadow_days}d`}
                    </span>
                  </div>
                  <div class="sub">
                    {totalEur > 0
                      ? `Paper EUR band on ${fmtEur(totalEur)}: ${fmtEur(loEur)} – ${fmtEur(hiEur)}`
                      : "Paper EUR band unavailable until portfolio loads."}
                  </div>
                  <div class="shadow-meta-row sub">
                    <span>L1 Drift: <b>{s.l1_drift != null ? s.l1_drift.toFixed(4) : "0.0000"}</b></span>
                    <span>CUSUM: <b>{s.cusum_stat != null ? s.cusum_stat.toFixed(4) : "0.0000"}</b></span>
                    <span>Chain: <b>{s.chain_intact ? "Intact" : "Check"}</b></span>
                  </div>
                  <div class="shadow-holdings">
                    {s.top_holdings.map((h) => (
                      <span key={h.symbol} class="chip shadow-chip">
                        {h.symbol} <b>{(h.weight * 100).toFixed(1)}%</b>
                      </span>
                    ))}
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* 6-Optimizer Side-by-Side Comparison */}
      <section class="card wide">
        <div class="card-head">
          <div>
            <h2>6-Optimizer Comparison vs. Hold Current &amp; 1/N</h2>
            <span class="sub">
              two-stage discrete filter: min Δ 50 € · 1 € fee/trade · non_tradable locked · core_hold never sold
              {proposeLoading ? " · solving…" : ""}
            </span>
          </div>
          <div class="pf-actions">
            <label class="pf-check" title="Cap any single security weight at 25% to prevent Min-Variance concentration">
              <input type="checkbox" checked={cap25} onChange={(e) => setCap25((e.target as HTMLInputElement).checked)} />
              25% Max Single-Position Cap
            </label>
            <label class="pf-check">
              <input
                type="checkbox"
                checked={buyOnly}
                onChange={(e) => {
                  const next = (e.target as HTMLInputElement).checked;
                  setBuyOnly(next);
                  if (next && (Number(cashInflow) || 0) <= 0) setCashInflow("500");
                }}
              />
              Buy-Only (0 € sells / 0 € tax)
            </label>
            <label
              class="pf-check"
              title="Suppresses marginal sells whose estimated German Abgeltungsteuer+Soli (after InvStG 30% equity-ETF Teilfreistellung & remaining Sparer-Pauschbetrag) exceeds the benefit threshold"
            >
              <input
                type="checkbox"
                checked={taxAware}
                disabled={buyOnly}
                onChange={(e) => setTaxAware((e.target as HTMLInputElement).checked)}
              />
              Tax-Aware Sell Buffer (InvStG 30% TF)
            </label>
            <label class="pf-check">
              Cash inflow (EUR):
              <input
                type="number"
                min="0"
                step="50"
                class="pf-cash-input"
                value={cashInflow}
                onInput={(e) => setCashInflow((e.target as HTMLInputElement).value)}
              />
            </label>
            {[100, 250, 500, 1000].map((amt) => (
              <button
                key={amt}
                type="button"
                class="ghost pf-mini-btn"
                onClick={() => { setCashInflow(String(amt)); setBuyOnly(true); }}
              >
                +{amt} €
              </button>
            ))}
            <button type="button" class="ghost" onClick={runPropose} disabled={proposeLoading}>Re-solve</button>
            <a class="ghost pf-mini-btn" href="/api/data/v1/dossier" target="_blank" rel="noreferrer">
              Committee Dossier (HTML) ↗
            </a>
          </div>
        </div>
        {proposeErr && <div class="banner">Optimizer error: {proposeErr}</div>}
        {proposeDoc && (
          <>
            <div class="table-wrap">
              <table class="mini full">
                <thead>
                  <tr>
                    <th>Method</th><th class="n">Trades</th><th class="n">Suppressed</th><th class="n">Fees (EUR)</th>
                    <th class="n"><span class="term-tip" title="Estimated German Abgeltungsteuer + Soli (26.375%) after InvStG Teilfreistellung (30% equity ETF) and remaining Sparer-Pauschbetrag">Est. DE Tax (€)</span></th>
                    <th class="n"><span class="term-tip" title="Total immediate implementation drag: broker fees + estimated German capital-gains tax">Net Friction (€)</span></th>
                    <th class="n">Ex-Ante Vol</th><th class="n">DR</th><th class="n">Eff. N</th><th class="n">ETF Overlap</th>
                    <th class="n">Realized Gain*</th><th>Inspect</th>
                  </tr>
                </thead>
                <tbody>
                  {proposeDoc.proposals.map((p) => (
                    <tr key={p.method} class={p.method === selectedMethod ? "pf-row-sel" : ""}>
                      <td><b>{METHOD_LABELS[p.method] ?? p.method}</b></td>
                      <td class="n">{p.trade_count}</td>
                      <td class="n">{p.trades_suppressed}</td>
                      <td class="n">{fmtEur(p.total_fees_eur)}</td>
                      <td class="n">{fmtEur(p.estimated_tax_eur ?? 0)}</td>
                      <td class="n">{fmtEur(p.net_friction_eur ?? p.total_fees_eur)}</td>
                      <td class="n">{fmtPct(p.ex_ante_vol)}</td>
                      <td class="n">{p.diversification_ratio.toFixed(2)}</td>
                      <td class="n">{p.effective_n.toFixed(2)}</td>
                      <td class="n">{fmtPct(p.etf_overlap_pct)}</td>
                      <td class="n">{fmtEur(p.realized_gain_total_eur)}</td>
                      <td>
                        <button type="button" class="ghost pf-mini-btn" onClick={() => setSelectedMethod(p.method)}>
                          {p.method === selectedMethod ? "Selected" : "Trades"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div class="sub" style={{ marginTop: 6 }}>
              *Display-only estimated realized capital gain on proposed sells (S·r/(1+r)) and German tax estimate; not tax advice.
            </div>

            {activeProposal && (
              <div class="table-wrap" style={{ marginTop: 12 }}>
                <div class="order-toolbar">
                  <div class="pf-actions">
                    <b>Actionable Execution &amp; Savings-Plan Order Sheet</b>
                    <span class="chip">{METHOD_LABELS[activeProposal.method] ?? activeProposal.method}</span>
                    <label class="pf-check">
                      <input
                        type="checkbox"
                        checked={onlyActionable}
                        onChange={(e) => setOnlyActionable((e.target as HTMLInputElement).checked)}
                      />
                      Filter: Actionable &ge; {fmtEur(proposeDoc.min_rebalance_delta_eur)}
                    </label>
                  </div>
                  <div class="pf-actions">
                    <button
                      type="button"
                      class="ghost pf-mini-btn"
                      onClick={() => {
                        const md = formatOrderChecklistMarkdown(
                          activeProposal,
                          analyze?.meta?.portfolio_id ?? "demo_main",
                          proposeDoc.as_of,
                          buyOnly,
                          taxAware,
                        );
                        navigator.clipboard?.writeText(md).then(() => {
                          setCopiedSheet(true);
                          setTimeout(() => setCopiedSheet(false), 1600);
                        }).catch(() => undefined);
                      }}
                    >
                      {copiedSheet ? "✓ Copied MD" : "Copy Order Checklist (MD)"}
                    </button>
                    <button
                      type="button"
                      class="ghost pf-mini-btn"
                      onClick={() => {
                        const csv = formatOrderChecklistCsv(activeProposal);
                        downloadTextFile(
                          `qsp-orders-${activeProposal.method}-${proposeDoc.as_of.slice(0, 10)}.csv`,
                          csv,
                          "text/csv;charset=utf-8",
                        );
                      }}
                    >
                      Download Order CSV
                    </button>
                    {props.unlocked && (
                      <button
                        type="button"
                        class="ghost pf-mini-btn"
                        onClick={async () => {
                          const actionable = activeProposal.positions.filter((r) => Math.abs(r.delta_eur) > 0.01);
                          await api.approvePortfolioOrders({
                            portfolio_id: analyze?.meta?.portfolio_id ?? null,
                            method: activeProposal.method,
                            as_of: proposeDoc.as_of,
                            positions: (actionable.length ? actionable : activeProposal.positions) as unknown as Record<string, unknown>[],
                          });
                        }}
                      >
                        ✓ Approve Manual Checklist
                      </button>
                    )}
                  </div>
                </div>
                <div class="pf-cli-box" style={{ marginBottom: 8 }}>
                  <code class="inline-code">
                    uv run qsp portfolio approve --method {activeProposal.method}
                    {analyze?.meta?.portfolio_id ? ` --portfolio-id ${analyze.meta.portfolio_id}` : ""}
                  </code>
                  <span class="sub">
                    Fees: {fmtEur(activeProposal.total_fees_eur)} · Est. DE Tax: {fmtEur(activeProposal.estimated_tax_eur ?? 0)} · Net Friction: {fmtEur(activeProposal.net_friction_eur ?? activeProposal.total_fees_eur)}
                  </span>
                </div>
                <table class="mini full">
                  <thead>
                    <tr>
                      <th>Action</th><th>Symbol</th><th>ISIN</th><th>Status</th>
                      <th class="n">Ref. Price €</th><th class="n">Est. Shares</th>
                      <th class="n">Current (€)</th><th class="n">Target (€)</th><th class="n">Delta (€)</th>
                      <th class="n"><span class="term-tip" title="InvStG §20 partial tax exemption: 30% for equity ETFs (>=51% equities)">TF %</span></th>
                      <th class="n">Est. DE Tax €</th>
                      <th><span class="term-tip" title="Recommended primary execution session and typical limit-order spread window to avoid off-hours retail widening">Venue &amp; Window</span></th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeProposal.positions
                      .filter((r) => !onlyActionable || Math.abs(r.delta_eur) >= (proposeDoc.min_rebalance_delta_eur - 0.01))
                      .map((row) => {
                        const hint = executionVenueHint(row.symbol);
                        return (
                        <tr key={row.symbol}>
                          <td>
                            <span class={`verdict verdict-${row.action === "buy" ? "green" : row.action === "sell" ? "yellow" : "grey"}`}>
                              {row.action.toUpperCase()}
                            </span>
                          </td>
                          <td>
                            <code>{row.symbol}</code>
                            {row.symbol === "SIMBTC" && <div class="sub warn-text" style={{ fontSize: "10px" }}>Sim ticker — use BTC-EUR / ETP</div>}
                          </td>
                          <td><code class="sub">{row.isin || "–"}</code></td>
                          <td>{row.status}</td>
                          <td class="n">{row.last_price_eur != null ? fmtEur(row.last_price_eur) : "–"}</td>
                          <td class="n">{row.est_shares != null ? row.est_shares.toFixed(4) : "–"}</td>
                          <td class="n">{fmtEur(row.current_eur)}</td>
                          <td class="n">{fmtEur(row.target_eur)}</td>
                          <td class="n"><b>{row.delta_eur > 0 ? "+" : ""}{fmtEur(row.delta_eur)}</b></td>
                          <td class="n">{Math.round((row.teilfreistellung_rate ?? 0) * 100)}%</td>
                          <td class="n">{(row.estimated_tax_eur ?? 0) > 0 ? fmtEur(row.estimated_tax_eur) : "–"}</td>
                          <td><span class="sub" title={hint.title}>{hint.label}</span></td>
                        </tr>
                        );
                      })}
                    {onlyActionable && !activeProposal.positions.some((r) => Math.abs(r.delta_eur) >= (proposeDoc.min_rebalance_delta_eur - 0.01)) && (
                      <tr><td colSpan={12} class="sub">No orders exceed the {fmtEur(proposeDoc.min_rebalance_delta_eur)} minimum delta threshold — hold current allocation.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </section>

      {/* M11.7 Look-Through Macro & FX Stress Test */}
      {stressDoc && stressDoc.scenarios.length > 0 && (
        <section class="card wide">
          <div class="card-head">
            <div>
              <h2>Look-Through Macro &amp; FX Stress Test</h2>
              <div class="sub">
                Causal ETF look-through · ECB EUR/USD spot = <b>{stressDoc.eur_usd_spot.toFixed(4)}</b> · Portfolio = {fmtEur(stressDoc.total_eur)}
              </div>
            </div>
            <span class="disclaimer-pill">{stressDoc.disclaimer}</span>
          </div>
          <div class="stress-bar-wrap">
            {stressDoc.scenarios.map((sc) => {
              const pctAbs = Math.min(100, Math.abs(sc.impact_pct) * 250);
              return (
                <div key={sc.id} class="stress-row" title={sc.description}>
                  <b>{sc.label}</b>
                  <div class="stress-track">
                    <div class={sc.pnl_eur >= 0 ? "stress-fill-pos" : "stress-fill-neg"} style={{ width: `${Math.max(2, pctAbs)}%` }} />
                  </div>
                  <span class={`n ${sc.pnl_eur < 0 ? "down-txt" : "up-txt"}`}>{fmtEur(sc.pnl_eur)}</span>
                  <span class="n sub">{(sc.impact_pct * 100).toFixed(1)}%</span>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* M11.9 Fama-French 5 + Momentum Attribution */}
      {attrDoc && attrDoc.ok && attrDoc.factors && (
        <section class="card wide">
          <div class="card-head">
            <div>
              <h2>Fama–French 5 + Momentum Factor Attribution (Newey–West HAC)</h2>
              <div class="sub">
                allocator vs. kenneth-french · n={attrDoc.n_obs} · R²={attrDoc.r2 != null ? attrDoc.r2.toFixed(3) : "–"} ·
                α(ann.)={attrDoc.alpha_ann != null ? `${(attrDoc.alpha_ann * 100).toFixed(2)}%` : "–"} (t={attrDoc.alpha_t_hac != null ? attrDoc.alpha_t_hac.toFixed(2) : "–"})
              </div>
            </div>
          </div>
          <div class="table-wrap">
            <table class="mini full">
              <thead><tr><th>Factor</th><th class="n">Beta</th><th class="n"><span class="term-tip" title="Newey–West Heteroskedasticity and Autocorrelation Consistent t-statistic; |t| > 1.96 indicates ~5% significance">HAC t-stat</span></th><th class="n">p-value</th></tr></thead>
              <tbody>
                {Object.entries(attrDoc.factors).map(([fac, v]) => (
                  <tr key={fac}>
                    <td><code>{fac}</code></td>
                    <td class="n">{v.beta.toFixed(3)}</td>
                    <td class="n">{v.t_stat.toFixed(2)}</td>
                    <td class="n">{v.p_value.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* M11.10 German Tax, Vorabpauschale, TER & Distribution Cashflow */}
      {taxDoc && (
        <section class="card wide">
          <div class="card-head">
            <div>
              <h2>German Tax, Vorabpauschale, TER &amp; Distribution Cashflow</h2>
              <div class="sub">
                Abgeltungsteuer+Soli={(taxDoc.abgeltungsteuer_soli_rate * 100).toFixed(3)}% ·
                Basiszins ({taxDoc.tax_year ?? taxYear}): <b>{((taxDoc.basiszins ?? 0.032) * 100).toFixed(2)}%</b> ·
                30% Equity ETF · 0% Money-Market ETF · 0% / 0 € VP Gold ETC
              </div>
            </div>
            <div class="pf-actions">
              <label class="sub" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                BMF §18 Year
                <select
                  aria-label="BMF statutory Basiszins tax year"
                  data-testid="tax-year-select"
                  value={taxYear}
                  onChange={(e) => setTaxYear(Number((e.target as HTMLSelectElement).value))}
                >
                  <option value={2026}>2026 · 3.20% BMF</option>
                  <option value={2025}>2025 · 2.53% BMF</option>
                  <option value={2024}>2024 · 2.29% BMF</option>
                  <option value={2023}>2023 · 2.55% BMF</option>
                  <option value={2022}>2022 · -0.05% → 0 €</option>
                </select>
              </label>
              <span class="disclaimer-pill">{taxDoc.disclaimer}</span>
              <button
                type="button"
                class="ghost pf-mini-btn"
                onClick={() => {
                  const netDist = Math.max(50, Math.round(taxDoc.annual_dist_net_eur));
                  setCashInflow(String(netDist));
                  setBuyOnly(true);
                }}
              >
                Send Net Distributions → Buy-Only
              </button>
            </div>
          </div>
          <div class="pf-filter-row" style={{ marginBottom: 10 }}>
            <label class="sub" style={{ display: "inline-flex", alignItems: "center", gap: 6 }} title="Already-used Sparer-Pauschbetrag allowance for the selected year (max 1,000 € single / 2,000 € joint)">
              Used Pauschbetrag (€)
              <input type="number" min="0" max="2000" step="50" class="pf-cash-input" value={pauschUsed} onInput={(e) => setPauschUsed((e.target as HTMLInputElement).value)} />
            </label>
            <label class="sub" style={{ display: "inline-flex", alignItems: "center", gap: 6 }} title="Allgemeiner Verlustverrechnungstopf — offsets ETF, dividend, interest, and equity gains">
              General Loss Pool (€)
              <input type="number" min="0" step="100" class="pf-cash-input" value={genLossPool} onInput={(e) => setGenLossPool((e.target as HTMLInputElement).value)} />
            </label>
            <label class="sub" style={{ display: "inline-flex", alignItems: "center", gap: 6 }} title="Aktienverlustverrechnungstopf (§ 20 Abs. 6 EStG) — offsets direct equity gains ONLY, never ETFs or dividends">
              Equity Loss Pool (€)
              <input type="number" min="0" step="100" class="pf-cash-input" value={eqLossPool} onInput={(e) => setEqLossPool((e.target as HTMLInputElement).value)} />
            </label>
          </div>
          <div class="kpi-grid-compact">
            <div class="kpi-mini"><span class="sub term-tip" title="Unrealized gain remaining taxable after InvStG Teilfreistellung (30% equity ETF)">Taxable Gain (after TF)</span><b>{fmtEur(taxDoc.taxable_gain_after_tf_eur)}</b></div>
            <div class="kpi-mini"><span class="sub term-tip" title="Annual tax-free capital-gains allowance in Germany (1,000 € single / 2,000 € joint)">Sparerpauschbetrag Left</span><b>{fmtEur(taxDoc.pauschbetrag_remaining_eur)}</b></div>
            <div class="kpi-mini"><span class="sub">Harvestable Headroom</span><b>{fmtEur(taxDoc.harvestable_gain_eur)}</b></div>
            <div class="kpi-mini"><span class="sub term-tip" title="InvStG §18 annual deemed lump-sum advance tax liquidity needed for accumulating funds">Vorabpauschale Tax</span><b>{fmtEur(taxDoc.vorabpauschale_liquidity_eur)}</b></div>
            <div class="kpi-mini"><span class="sub">Annual ETF TER Drag</span><b>{fmtEur(taxDoc.annual_ter_drag_eur)} ({taxDoc.annual_ter_drag_bps.toFixed(1)} bps)</b></div>
            <div class="kpi-mini"><span class="sub">Est. Net Distributions</span><b>{fmtEur(taxDoc.annual_dist_net_eur)}</b></div>
          </div>
          {activeProposal && activeProposal.positions.some((p) => p.action === "sell") && (
            <div class="sub" style={{ marginTop: 8 }}>
              <b>FIFO Tax-Lot Preview ({METHOD_LABELS[activeProposal.method] ?? activeProposal.method} proposed sells):</b>{" "}
              {activeProposal.positions
                .filter((p) => p.action === "sell")
                .map((p) => `${p.symbol}: ${fmtEur(Math.abs(p.delta_eur))} sell → gain ${fmtEur(p.realized_gain_eur)} · est. tax ${fmtEur(p.estimated_tax_eur ?? 0)}`)
                .join(" | ")}
            </div>
          )}
        </section>
      )}

      {/* Local Offline Broker CSV Import Preview & ISO-6166 ISIN Validator */}
      <section class="card wide">
        <details class="csv-details">
          <summary>
            Local Offline Broker CSV Import Preview &amp; ISIN Validator{" "}
            <span class="chip" style={{ marginLeft: 8 }}>0 Bytes Sent Over Network</span>
          </summary>
          <p class="sub" style={{ margin: "0 0 8px" }}>
            Validates Trade Republic, Scalable Capital, or ING CSV exports <b>100% locally in browser RAM</b> (ISO-6166 Luhn check digit, duplicate keys, shares×price drift). Private exports never leave your device.
          </p>
          <div class="csv-controls">
            <input
              type="file"
              accept=".csv,.txt"
              aria-label="Choose broker CSV file"
              onChange={(e) => {
                const f = (e.target as HTMLInputElement).files?.[0];
                if (!f) return;
                f.text().then((txt) => {
                  setCsvText(txt);
                  runLocalCsvParse(txt);
                }).catch((ex) => setCsvErr((ex as Error).message));
              }}
            />
            <input
              type="text"
              value={csvPortfolioId}
              placeholder="portfolio_id"
              aria-label="Generated TOML portfolio ID"
              onInput={(e) => setCsvPortfolioId((e.target as HTMLInputElement).value)}
              style={{ maxWidth: 180 }}
            />
            <button
              type="button"
              class="ghost pf-mini-btn"
              onClick={() => {
                setCsvText(SYNTHETIC_DEMO_CSV);
                runLocalCsvParse(SYNTHETIC_DEMO_CSV);
              }}
            >
              Load Synthetic Demo CSV
            </button>
            <button
              type="button"
              class="ghost pf-mini-btn"
              onClick={() => runLocalCsvParse(csvText)}
              disabled={!csvText.trim()}
            >
              Validate Preview
            </button>
            {csvResult && (
              <button
                type="button"
                class="ghost pf-mini-btn"
                onClick={() => {
                  const bad = csvResult.positions.filter((p) => !p.isinValid).length;
                  if (bad > 0 && !window.confirm(`${bad} position(s) have missing/invalid ISIN checksums and were locked as non_tradable. Download TOML anyway?`)) return;
                  downloadTextFile(`user_${csvResult.portfolioId}.toml`, csvResult.toml, "text/plain;charset=utf-8");
                }}
              >
                Download TOML
              </button>
            )}
          </div>
          <textarea
            class="csv-textarea"
            aria-label="Paste broker CSV"
            placeholder="Paste semicolon- or comma-separated Trade Republic / Scalable / ING CSV here…"
            value={csvText}
            onInput={(e) => setCsvText((e.target as HTMLTextAreaElement).value)}
          />
          {csvErr && <div class="banner" style={{ marginTop: 8 }}>{csvErr}</div>}
          {csvResult && (
            <div style={{ marginTop: 10 }}>
              <div class="kpi-grid-compact">
                <div class="kpi-mini"><span class="sub">Detected Broker</span><b>{csvResult.broker} ({csvResult.delimiter})</b></div>
                <div class="kpi-mini"><span class="sub">Positions</span><b>{csvResult.positions.length}</b></div>
                <div class="kpi-mini"><span class="sub">Valid ISIN (Luhn)</span><b>{csvResult.validIsinCount}/{csvResult.positions.length}</b></div>
                <div class="kpi-mini"><span class="sub">Duplicates</span><b>{csvResult.duplicateKeys.length}</b></div>
                <div class="kpi-mini"><span class="sub">Total Value</span><b>{fmtEur(csvResult.totalEur)}</b></div>
              </div>
              {csvResult.warnings.map((w, i) => (
                <div key={i} class="banner warn pf-mini-warn"><span aria-hidden="true">⚠</span> {w}</div>
              ))}
              <div class="table-wrap" style={{ marginTop: 8 }}>
                <table class="mini full">
                  <thead>
                    <tr>
                      <th>Symbol</th><th>ISIN</th><th>Check</th><th>Name</th><th>Class</th><th>Status</th><th class="n">Value (€)</th><th class="n">Return %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {csvResult.positions.map((p, idx) => (
                      <tr key={`${p.symbol}-${idx}`}>
                        <td><code>{p.symbol}</code></td>
                        <td><code>{p.isin || "–"}</code></td>
                        <td>
                          <span class={`verdict verdict-${p.isinValid ? "green" : "yellow"}`}>
                            {p.isinValid ? "✓ OK" : "⚠ Check"}
                          </span>
                        </td>
                        <td>{p.name}</td>
                        <td>{p.assetClass}</td>
                        <td>{p.status}</td>
                        <td class="n">{fmtEur(p.valueEur)}</td>
                        <td class="n">{p.unrealizedReturnPct.toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div class="pf-cli-box" style={{ marginTop: 8 }}>
                <code class="inline-code">
                  uv run qsp portfolio import &lt;your_export.csv&gt; --portfolio-id {csvResult.portfolioId}
                </code>
              </div>
            </div>
          )}
        </details>
      </section>
    </main>
  );
}
