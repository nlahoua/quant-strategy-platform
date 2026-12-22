// Strategy Deep-Dive Drawer (lazy-loaded on demand; dynamically imports KaTeX + CSS).

import type { VNode } from "preact";
import { useEffect, useMemo, useState } from "preact/hooks";
import {
  api,
  type Controls,
  type Decision,
  type EvaluationDoc,
  type Light,
  type MathKpi,
  type MathSpec,
  type MutationEntryDoc,
  type TrialsResponse,
  type WaterfallRow,
} from "./api";
import { ProvenanceBadge } from "./panels";
import { seriesColor, type Theme } from "./theme";

type KatexModule = typeof import("katex").default;
type ConceptAnimComp = (props: { moduleId: string; theme: Theme }) => any;
type FoldStabilityComp = (props: { data?: EvaluationDoc["fold_stability"] }) => any;
type RegimeDecompComp = (props: { data?: EvaluationDoc["regime_decomposition"]; title?: string }) => any;
let katexPromise: Promise<KatexModule> | null = null;
function loadKatex(): Promise<KatexModule> {
  if (!katexPromise) {
    katexPromise = Promise.all([
      import("katex"),
      import("katex/dist/katex.min.css"),
    ]).then(([mod]) => mod.default);
  }
  return katexPromise;
}

function Tex(props: { math: string; display?: boolean; katex: KatexModule | null }) {
  const html = useMemo(() => {
    if (!props.katex) return null;
    try {
      return props.katex.renderToString(props.math, {
        displayMode: Boolean(props.display),
        throwOnError: false,
        strict: "ignore",
      });
    } catch {
      return null;
    }
  }, [props.katex, props.math, props.display]);

  if (!html) {
    return props.display
      ? <pre class="tex-fallback">{props.math}</pre>
      : <code class="tex-fallback-inline">{props.math}</code>;
  }
  return props.display
    ? <div class="tex-block" dangerouslySetInnerHTML={{ __html: html }} />
    : <span class="tex-inline" dangerouslySetInnerHTML={{ __html: html }} />;
}

const pct = (v: number | null | undefined, d = 1) =>
  v == null || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`;
const num = (v: number | null | undefined, d = 2) =>
  v == null || !Number.isFinite(v) ? "–" : v.toFixed(d);
const usd = (v: number | null | undefined) => {
  if (v == null || !Number.isFinite(v)) return "–";
  if (v >= 1e9) return `$${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `$${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `$${(v / 1e3).toFixed(0)}k`;
  return `$${v.toFixed(0)}`;
};

function formatKpiValue(val: number | null | undefined, unit: string): string {
  if (val == null || !Number.isFinite(val)) return "–";
  switch (unit) {
    case "pct":
    case "ret":
      return `${(val * 100).toFixed(1)}%`;
    case "bps":
      return `${val.toFixed(1)} bps`;
    case "bps/yr":
      return `${val.toFixed(1)} bps/yr`;
    case "days":
      return `${val.toFixed(1)} d`;
    case "ic":
      return val.toFixed(4);
    case "mse":
      return val.toExponential(2);
    case "loss":
      return val.toFixed(3);
    case "names":
      return val.toFixed(1);
    case "trades":
      return `${val.toFixed(2)}/d`;
    case "count":
      return String(Math.round(val));
    case "t":
    case "ratio":
    case "score":
    case "index":
    default:
      return val.toFixed(3);
  }
}

const LIGHT_META: Record<Light, { icon: string; label: string }> = {
  green: { icon: "✓", label: "Pass" },
  yellow: { icon: "!", label: "Watch" },
  red: { icon: "✕", label: "Fail" },
  grey: { icon: "?", label: "n/a" },
};

const DECISION_META: Record<Decision, { cls: Light; icon: string; label: string }> = {
  fund: { cls: "green", icon: "✓", label: "Fund" },
  watch: { cls: "yellow", icon: "!", label: "Watch" },
  reject: { cls: "red", icon: "✕", label: "Reject" },
  insufficient_data: { cls: "grey", icon: "?", label: "Insufficient data" },
};

const CRITERIA_INFO: { key: string; label: string; rule: string; fmt: (v: number | null | undefined) => string }[] = [
  { key: "psr", label: "PSR", rule: "green ≥ 0.95 · red < 0.80", fmt: (v) => num(v, 3) },
  { key: "dsr", label: "DSR (multiple testing)", rule: "green ≥ 0.95 · red < 0.50", fmt: (v) => num(v, 3) },
  { key: "oos_is_sharpe", label: "Walk-Forward OOS/IS", rule: "green ≥ 0.50 · red < 0.20", fmt: (v) => num(v, 2) },
  { key: "breakeven_ratio", label: "Break-Even / Base Cost", rule: "green ≥ 3.0× · red < 1.5×", fmt: (v) => (v == null || !Number.isFinite(v) ? "–" : `${v.toFixed(2)}×`) },
  { key: "pbo", label: "CSCV PBO", rule: "green ≤ 0.20 · red > 0.50", fmt: (v) => num(v, 3) },
  { key: "mdd_vs_benchmark", label: "MDD / Benchmark MDD", rule: "green ≤ 1.0× · red > 1.5×", fmt: (v) => (v == null || !Number.isFinite(v) ? "–" : `${v.toFixed(2)}×`) },
];

export type DrawerTab = "overview" | "math" | "kpis" | "attribution";

const DRAWER_TABS: { id: DrawerTab; label: string }[] = [
  { id: "overview", label: "Overview & Verdict" },
  { id: "math", label: "Math Derivation" },
  { id: "kpis", label: "Archetype KPIs" },
  { id: "attribution", label: "Attribution & Waterfall" },
];

function diagNum(diag: Record<string, unknown> | undefined, keys: string[]): number | null {
  if (!diag) return null;
  for (const k of keys) {
    const v = diag[k];
    if (typeof v === "number" && Number.isFinite(v)) return v;
  }
  return null;
}

export default function StrategyDrawer(props: {
  moduleId: string;
  label?: string;
  color?: string | null;
  controls: Controls;
  theme: Theme;
  initialTab?: DrawerTab;
  onClose: () => void;
}) {
  const [tab, setTab] = useState<DrawerTab>(props.initialTab ?? "overview");
  const [windowScope, setWindowScope] = useState<"own" | "common">("common");
  const [katex, setKatex] = useState<KatexModule | null>(null);
  const [evalDoc, setEvalDoc] = useState<EvaluationDoc | null>(null);
  const [trials, setTrials] = useState<TrialsResponse | null>(null);
  const [spec, setSpec] = useState<MathSpec | null>(null);
  const [muts, setMuts] = useState<MutationEntryDoc[]>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    loadKatex().then((m) => { if (alive) setKatex(() => m); }).catch(() => undefined);
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") props.onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [props.onClose]);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setErr(null);
    Promise.allSettled([
      api.evaluation(props.moduleId, props.controls, windowScope === "common"),
      api.trials(props.moduleId),
      api.mathSpec(props.moduleId),
      api.mutationCampaign(),
    ]).then(([evRes, trRes, spRes, mcRes]) => {
      if (!alive) return;
      const ev = evRes.status === "fulfilled" ? evRes.value : null;
      const tr = trRes.status === "fulfilled" ? trRes.value : null;
      const sp = spRes.status === "fulfilled" ? spRes.value : null;
      const mc = mcRes.status === "fulfilled" ? mcRes.value : null;
      setEvalDoc(ev);
      setTrials(tr);
      setSpec(ev?.math_spec ?? sp);
      setMuts(
        (mc?.entries ?? []).filter((e) => e.parent_id === props.moduleId || e.staged_module_id === props.moduleId),
      );
      if (!ev && !sp && evRes.status === "rejected") {
        setErr(String((evRes.reason as Error)?.message ?? evRes.reason));
      }
      setLoading(false);
    });
    return () => { alive = false; };
  }, [props.moduleId, props.controls, windowScope]);

  const title = evalDoc?.label ?? props.label ?? spec?.title ?? props.moduleId;
  const swatch = seriesColor(props.moduleId, evalDoc?.color ?? props.color ?? null, props.theme);
  const decisionMeta = DECISION_META[evalDoc?.verdict?.decision ?? "insufficient_data"];

  const waterfallRows: WaterfallRow[] = useMemo(() => {
    if (spec?.waterfall?.length) return spec.waterfall;
    const d = evalDoc?.diagnostics?.waterfall;
    return Array.isArray(d) ? (d as WaterfallRow[]) : [];
  }, [spec, evalDoc]);

  return (
    <div
      class="drawer-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) props.onClose();
      }}
    >
      <aside class="drawer" role="dialog" aria-modal="true" aria-label={`Strategy deep dive: ${title}`}>
        <div class="drawer-head">
          <div class="drawer-title-wrap">
            <span class="swatch" style={{ background: swatch }} />
            <div>
              <h2 class="drawer-title">{title}</h2>
              <div class="sub">
                <code>{props.moduleId}</code>
                {spec ? ` · ${spec.archetype} · ${spec.calendar} cal` : ""}
              </div>
            </div>
          </div>
          <div class="drawer-head-actions">
            <div class="seg" role="group" aria-label="Evaluation window scope">
              <button
                type="button"
                class={windowScope === "own" ? "on" : ""}
                onClick={() => setWindowScope("own")}
                title="Module's full native backtest history"
              >
                Full History
              </button>
              <button
                type="button"
                class={windowScope === "common" ? "on" : ""}
                onClick={() => setWindowScope("common")}
                title="Aligned to the Scorecard's active calendar policy"
              >
                Scorecard Window
              </button>
            </div>
            <a
              class="drawer-link-btn"
              href={api.tearsheetUrl(props.moduleId, props.controls, windowScope === "common")}
              target="_blank"
              rel="noopener noreferrer"
            >
              Open static Tearsheet ↗
            </a>
            <button type="button" class="ghost drawer-close" onClick={props.onClose} aria-label="Close drawer">
              ✕
            </button>
          </div>
        </div>

        <nav class="drawer-tabs" role="tablist" aria-label="Deep-dive sections">
          {DRAWER_TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              type="button"
              aria-selected={tab === t.id}
              class={tab === t.id ? "on" : ""}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div class="drawer-body">
          {loading && <div class="empty">Loading strategy evaluation and math specification…</div>}
          {!loading && err && <div class="banner">{err}</div>}

          {!loading && tab === "overview" && (
            <OverviewTab
              evalDoc={evalDoc}
              trials={trials}
              decisionMeta={decisionMeta}
              windowScope={windowScope}
              muts={muts}
            />
          )}
          {!loading && tab === "math" && <MathTab moduleId={props.moduleId} theme={props.theme} spec={spec} katex={katex} />}
          {!loading && tab === "kpis" && <KpisTab spec={spec} katex={katex} />}
          {!loading && tab === "attribution" && (
            <AttributionTab evalDoc={evalDoc} waterfall={waterfallRows} />
          )}
        </div>
      </aside>
    </div>
  );
}

function LightPill(props: { light: Light; text?: string }) {
  const meta = LIGHT_META[props.light] ?? LIGHT_META.grey;
  return (
    <span class={`verdict verdict-${props.light}`}>
      <span class="verdict-icon" aria-hidden="true">{meta.icon}</span>
      {props.text ?? meta.label}
    </span>
  );
}

function OverviewTab(props: {
  evalDoc: EvaluationDoc | null;
  trials: TrialsResponse | null;
  decisionMeta: { cls: Light; icon: string; label: string };
  windowScope: "own" | "common";
  muts: MutationEntryDoc[];
}) {
  const { evalDoc, trials, decisionMeta, windowScope, muts } = props;
  if (!evalDoc) {
    return (
      <div class="empty">
        No committed evaluation found for this strategy with the current filters.
        {trials && (
          <div class="sub" style={{ marginTop: "8px" }}>
            Trial ledger: {trials.intact ? "✓ intact" : "✕ corrupted"} ({trials.lines} lines, N = {trials.n_trials}).
          </div>
        )}
      </div>
    );
  }
  const perf = evalDoc.kpis.performance ?? {};
  const rob = evalDoc.kpis.robustness;
  const impl = evalDoc.kpis.implementability ?? {};
  const diag = evalDoc.diagnostics ?? {};
  const pp = evalDoc.post_publication;

  const researchSharpe = diagNum(diag, ["research_sharpe", "is_sharpe", "research_sr"]);
  const researchCagr = diagNum(diag, ["research_cagr"]);
  const researchIc = diagNum(diag, ["research_ic_mean"]);
  const holdoutSharpe = diagNum(diag, ["holdout_sharpe", "oos_sharpe", "holdout_sr"]);
  const holdoutCagr = diagNum(diag, ["holdout_cagr"]);
  const holdoutIc = diagNum(diag, ["holdout_ic_mean"]);
  const ppSharpe = pp?.sharpe ?? diagNum(diag, ["post_publication_sharpe"]);
  const ppCagr = pp?.cagr ?? diagNum(diag, ["post_publication_cagr"]);
  const ppMdd = pp?.max_drawdown ?? diagNum(diag, ["post_publication_mdd"]);

  return (
    <div class="drawer-stack">
      <div class="drawer-verdict-row">
        <span class={`verdict verdict-${decisionMeta.cls} drawer-decision`}>
          <span class="verdict-icon" aria-hidden="true">{decisionMeta.icon}</span>
          Committee Decision: {decisionMeta.label}
        </span>
        <ProvenanceBadge
          mode={evalDoc.provenance.data_mode}
          hash={evalDoc.provenance.snapshot_hash}
          seed={evalDoc.provenance.rng_seed}
        />
        <span class="chip">
          {windowScope === "common" ? "Aligned Scorecard Window" : "Full Native History"}
        </span>
        <span class="sub">
          {evalDoc.period.start.slice(0, 10)} → {evalDoc.period.end.slice(0, 10)} · {evalDoc.period.n} obs ·{" "}
          {Math.round(evalDoc.period.periods_per_year)}/yr
        </span>
      </div>

      <div class="kpi-strip">
        <StatTile label="Sharpe (net)" value={num(perf.sharpe)} />
        <StatTile label="CAGR" value={pct(perf.cagr)} />
        <StatTile label="Ann. Vol" value={pct(perf.ann_vol)} />
        <StatTile label="Max DD" value={pct(perf.max_drawdown)} />
        <StatTile label="DSR" value={num(rob?.dsr, 3)} sub={`N = ${rob?.n_trials ?? 1}`} />
        <StatTile label="Break-even" value={impl.breakeven_cost_bps != null ? `${num(impl.breakeven_cost_bps, 1)} bps` : "–"} />
      </div>

      <section class="drawer-section">
        <h3>6 Committee Criteria Lights</h3>
        <div class="table-wrap">
          <table class="mini full">
            <thead>
              <tr>
                <th>Criterion</th>
                <th class="n">Value</th>
                <th>Threshold</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {CRITERIA_INFO.map((c) => {
                const light = evalDoc.verdict.criteria[c.key] ?? "grey";
                const val = evalDoc.criteria_values[c.key];
                return (
                  <tr key={c.key}>
                    <td>{c.label}</td>
                    <td class="n">{c.fmt(val)}</td>
                    <td class="sub">{c.rule}</td>
                    <td><LightPill light={light} /></td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section class="drawer-section">
        <h3>Cost Scenarios</h3>
        <div class="table-wrap">
          <table class="mini full">
            <thead>
              <tr>
                <th>Scenario</th>
                <th class="n">Cost</th>
                <th class="n">Sharpe</th>
                <th class="n">CAGR</th>
              </tr>
            </thead>
            <tbody>
              {evalDoc.cost_scenarios.map((s) => (
                <tr key={s.name}>
                  <td>{s.name}</td>
                  <td class="n">{s.cost_bps.toFixed(0)} bps</td>
                  <td class="n">{num(s.sharpe)}</td>
                  <td class="n">{pct(s.cagr)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section class="drawer-section">
        <h3>Window Splits: Research vs Hold-out vs Post-Publication</h3>
        <div class="table-wrap">
          <table class="mini full">
            <thead>
              <tr>
                <th>Window</th>
                <th>Range</th>
                <th class="n">Sharpe</th>
                <th class="n">CAGR</th>
                <th class="n">Max DD / IC</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><b>Research</b></td>
                <td class="sub">≤ 2021-12-31</td>
                <td class="n">{num(researchSharpe)}</td>
                <td class="n">{pct(researchCagr)}</td>
                <td class="n">{researchIc != null ? `IC ${researchIc.toFixed(4)}` : "–"}</td>
              </tr>
              <tr>
                <td><b>Hold-out</b></td>
                <td class="sub">2022-01-01+</td>
                <td class="n">{num(holdoutSharpe)}</td>
                <td class="n">{pct(holdoutCagr)}</td>
                <td class="n">{holdoutIc != null ? `IC ${holdoutIc.toFixed(4)}` : "–"}</td>
              </tr>
              <tr>
                <td><b>Post-publication</b></td>
                <td class="sub">
                  {pp?.start && pp?.end
                    ? `${pp.start.slice(0, 10)} → ${pp.end.slice(0, 10)} (n=${pp.n ?? 0})`
                    : "2023-11-01+"}
                </td>
                <td class="n">{num(ppSharpe)}</td>
                <td class="n">{pct(ppCagr)}</td>
                <td class="n">{pct(ppMdd)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="drawer-section">
        <h3>Trial-Ledger Hash-Chain Status</h3>
        {trials ? (
          <div class="ledger-strip">
            <LightPill
              light={trials.intact ? "green" : "red"}
              text={trials.intact ? "Hash chain intact" : "Hash chain corrupted"}
            />
            <span class="chip">N = {trials.n_trials} distinct configs</span>
            <span class="chip">{trials.evaluations ?? trials.lines} evaluations</span>
            <span class="chip">{trials.lines} ledger lines</span>
            {rob?.var_sr_trials != null && (
              <span class="chip">Var(SR) = {rob.var_sr_trials.toExponential(2)}</span>
            )}
          </div>
        ) : (
          <div class="sub">Trial ledger status unavailable.</div>
        )}
      </section>

      {muts.length > 0 && (
        <section class="drawer-section">
          <h3>Tested Structural Mutations &amp; Plateau Stability (0 App-LLM)</h3>
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  <th>Mutation</th>
                  <th>Operator</th>
                  <th>Path</th>
                  <th class="n">Net SR</th>
                  <th class="n">DE-Tax SR</th>
                  <th class="n">TO Saved</th>
                  <th class="n">Plateau</th>
                </tr>
              </thead>
              <tbody>
                {muts.map((m) => {
                  const win = m.classification !== "REJECTED_MUTANT";
                  return (
                    <tr key={m.mutation_id}>
                      <td><code>{m.mutation_id}</code></td>
                      <td><span class="chip">{m.operator_badge}</span></td>
                      <td>
                        <span
                          class={`verdict verdict-${win ? "green" : m.classification_reason === "fragile_peak" ? "red" : "grey"}`}
                          title={`${m.classification}: ${m.classification_reason}`}
                        >
                          {m.classification === "CHAMPION_UPGRADE"
                            ? "Upgrade"
                            : m.classification === "ORTHOGONAL_OFFSPRING"
                              ? "Offspring"
                              : m.classification_reason === "fragile_peak"
                                ? "Fragile Peak"
                                : "Rejected"}
                        </span>
                      </td>
                      <td class="n">{num(m.mutant_metrics?.net_sharpe)}</td>
                      <td class="n">{num(m.mutant_metrics?.after_tax_sharpe)}</td>
                      <td class="n">{m.turnover_saved_pct != null ? `${m.turnover_saved_pct.toFixed(1)}%` : "–"}</td>
                      <td class="n">{num(m.plateau?.plateau_stability_score, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

/** Safe inline prose formatter: renders `code` and *emphasis* without dangerouslySetInnerHTML. */
export function renderInlineProse(text: string): (string | VNode)[] {
  const tokens: (string | VNode)[] = [];
  const pattern = /(`[^`]+`|\*[^*\n]+\*)/g;
  let last = 0;
  let idx = 0;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    if (match.index > last) tokens.push(text.slice(last, match.index));
    const raw = match[0];
    if (raw.startsWith("`")) {
      tokens.push(<code key={idx++} class="inline-code">{raw.slice(1, -1)}</code>);
    } else {
      tokens.push(<em key={idx++}>{raw.slice(1, -1)}</em>);
    }
    last = match.index + raw.length;
  }
  if (last < text.length) tokens.push(text.slice(last));
  return tokens;
}

function MathTab(props: { moduleId: string; theme: Theme; spec: MathSpec | null; katex: KatexModule | null }) {
  const [AnimComp, setAnimComp] = useState<ConceptAnimComp | null>(null);
  useEffect(() => {
    let alive = true;
    import("./concept-anim")
      .then((m) => { if (alive) setAnimComp(() => m.default); })
      .catch(() => undefined);
    return () => { alive = false; };
  }, []);

  if (!props.spec) {
    return (
      <div class="drawer-stack">
        {AnimComp && <AnimComp moduleId={props.moduleId} theme={props.theme} />}
        <div class="empty">No formal math specification registered for this module.</div>
      </div>
    );
  }
  return (
    <div class="drawer-stack">
      {AnimComp ? (
        <AnimComp moduleId={props.moduleId} theme={props.theme} />
      ) : (
        <div class="sub">Loading synthetic visual intuition…</div>
      )}
      <div class="sub">
        All equations match the Python implementation 1:1. Calendar annualization: <b>{props.spec.calendar}</b>.
        {props.spec.data_mode ? ` Active eval mode: [${props.spec.data_mode}].` : ""}
      </div>
      {props.spec.sections.map((sec, idx) => (
        <section key={sec.id} class="drawer-section math-section">
          <div class="math-sec-head">
            <h3>{idx + 1}. {sec.title}</h3>
            <code class="source-ref">{sec.source_ref}</code>
          </div>
          <div class="tex-list">
            {sec.latex_blocks.map((latex, i) => (
              <Tex key={i} math={latex} display katex={props.katex} />
            ))}
          </div>
          <p class="math-prose">{renderInlineProse(sec.prose)}</p>
        </section>
      ))}
    </div>
  );
}

function KpisTab(props: { spec: MathSpec | null; katex: KatexModule | null }) {
  if (!props.spec || !props.spec.kpis.length) {
    return <div class="empty">No archetype KPI specification available for this module.</div>;
  }
  const hasSim = props.spec.kpis.some((k) => k.value_sim != null);
  const hasLive = props.spec.kpis.some((k) => k.value_live != null);
  return (
    <div class="drawer-stack">
      <div class="sub">
        Archetype: <b>{props.spec.archetype}</b>. Values populate dynamically from the evaluation document.
        {!hasSim && !hasLive && " No diagnostic KPI values were emitted in the current run."}
      </div>
      <div class="table-wrap">
        <table class="mini full kpi-table">
          <thead>
            <tr>
              <th>KPI</th>
              <th>Formula</th>
              <th>Target</th>
              <th>Red flag</th>
              <th class="n">Measured</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {props.spec.kpis.map((k: MathKpi) => (
              <tr key={k.key}>
                <td><b>{k.label}</b></td>
                <td class="kpi-formula"><Tex math={k.formula_latex} katex={props.katex} /></td>
                <td class="sub">{k.target_range}</td>
                <td class="sub">{k.red_flag}</td>
                <td class="n" title={`[SIM]: ${formatKpiValue(k.value_sim, k.unit)} · [LIVE]: ${formatKpiValue(k.value_live, k.unit)}`}><b>{formatKpiValue(k.measured ?? k.value_live ?? k.value_sim, k.unit)}</b></td>
                <td><LightPill light={k.status} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const WF_HEADERS: Record<string, string> = {
  step: "Stage",
  stage: "Stage",
  name: "Stage",
  sharpe: "Sharpe",
  cagr: "CAGR",
  lookahead: "Look-Ahead",
  cost_drag_bps: "Cost Drag (bps)",
  turnover_ann: "Ann. Turnover",
  max_drawdown: "Max DD",
  n_obs: "Obs",
};

function fmtWfCell(col: string, v: unknown): string {
  if (v == null) return "–";
  if (typeof v === "boolean") return v ? "Yes (leaky)" : "No (causal)";
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v);
  if (col === "n_obs") return String(Math.round(v));
  if (col === "cagr" || col === "max_drawdown") return `${(v * 100).toFixed(1)}%`;
  if (col === "sharpe") return v.toFixed(2);
  if (col === "cost_drag_bps") return v.toFixed(1);
  return Math.abs(v) < 10 ? v.toFixed(2) : v.toFixed(1);
}

function AttributionTab(props: { evalDoc: EvaluationDoc | null; waterfall: WaterfallRow[] }) {
  const { evalDoc, waterfall } = props;
  const [DiagSections, setDiagSections] = useState<{
    Fold: FoldStabilityComp;
    Regime: RegimeDecompComp;
  } | null>(null);
  useEffect(() => {
    let alive = true;
    import("./research-diag")
      .then((m) => {
        if (alive) {
          setDiagSections({
            Fold: m.FoldStabilitySection,
            Regime: m.RegimeDecompositionSection,
          });
        }
      })
      .catch(() => undefined);
    return () => { alive = false; };
  }, []);
  const fa = evalDoc?.factor_attribution;
  const wf = evalDoc?.walk_forward;
  const pbo = evalDoc?.pbo;
  const cap = evalDoc?.capacity;
  const factorNames = fa?.coef ? Object.keys(fa.coef).filter((k) => k !== "alpha" && k !== "const") : [];
  const faN = fa?.n ?? fa?.n_obs;
  const faAdjR2 =
    fa?.adj_r2 != null && Number.isFinite(fa.adj_r2)
      ? fa.adj_r2
      : fa?.r2 != null && Number.isFinite(fa.r2) && fa.r2 <= 1 && faN != null && Number.isFinite(faN) && faN > factorNames.length + 1
        ? 1 - ((1 - fa.r2) * (faN - 1)) / (faN - factorNames.length - 1)
        : null;

  const waterfallCols = useMemo(() => {
    if (!waterfall.length) return [];
    const seen = new Set<string>();
    for (const r of waterfall) for (const k of Object.keys(r)) seen.add(k);
    return Array.from(seen);
  }, [waterfall]);

  return (
    <div class="drawer-stack">
      <section class="drawer-section">
        <h3>Tutorial → Hardened Waterfall</h3>
        {waterfall.length ? (
          <div class="table-wrap">
            <table class="mini full">
              <thead>
                <tr>
                  {waterfallCols.map((c) => <th key={c}>{WF_HEADERS[c] ?? c.replace(/_/g, " ").replace(/\b\w/g, (ch) => ch.toUpperCase())}</th>)}
                </tr>
              </thead>
              <tbody>
                {waterfall.map((row, idx) => (
                  <tr key={idx}>
                    {waterfallCols.map((c) => {
                      const v = row[c];
                      const isNum = typeof v === "number" && Number.isFinite(v);
                      return (
                        <td key={c} class={isNum ? "n" : ""}>
                          {fmtWfCell(c, v)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div class="sub">No tutorial→hardened waterfall rows recorded for this run.</div>
        )}
      </section>

      <section class="drawer-section">
        <h3>FF5 + MOM Factor Attribution</h3>
        {fa && fa.coef && Object.keys(fa.coef).length > 0 ? (
          <>
            <div class="sub" style={{ marginBottom: "6px" }}>
              {fa.model ?? "FF5 + MOM, Newey-West HAC"}
              {fa.start && fa.end ? ` · ${fa.start.slice(0, 10)} → ${fa.end.slice(0, 10)}` : ""}
              {faN ? ` · n = ${faN}` : ""}
            </div>
            <div class="kpi-strip" style={{ marginBottom: "8px" }}>
              <StatTile label="Alpha (ann.)" value={pct(fa.alpha_ann, 2)} />
              <StatTile label="Alpha t (NW)" value={num(fa.alpha_t)} />
              <StatTile label="R²" value={num(fa.r2, 3)} />
              <StatTile label="Adj. R²" value={num(faAdjR2, 3)} />
            </div>
            <div class="table-wrap">
              <table class="mini full">
                <thead>
                  <tr>
                    <th>Factor</th>
                    <th class="n">Loading (β)</th>
                    <th class="n">Newey-West t</th>
                    <th>Significant (|t| &gt; 2)</th>
                  </tr>
                </thead>
                <tbody>
                  {factorNames.map((fn) => {
                    const sig = (fa.significant ?? []).includes(fn);
                    return (
                      <tr key={fn}>
                        <td><code>{fn}</code></td>
                        <td class="n">{num(fa.coef?.[fn], 3)}</td>
                        <td class="n">{num(fa.t_nw?.[fn], 2)}</td>
                        <td>{sig ? <span class="chip">significant</span> : <span class="sub">–</span>}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div class="sub">No factor attribution available (requires ≥ 60 overlapping published factor observations).</div>
        )}
      </section>

      <section class="drawer-section">
        <h3>Walk-Forward, CSCV / PBO &amp; Capacity</h3>
        <div class="kpi-strip">
          <StatTile label="OOS / IS Sharpe" value={num(wf?.oos_is_sharpe)} />
          <StatTile label="WF Windows" value={String(wf?.windows?.length ?? 0)} />
          <StatTile label="CSCV PBO" value={num(pbo?.pbo, 3)} />
          <StatTile label="P(OOS loss)" value={pct(pbo?.prob_oos_loss)} />
          <StatTile label="Capacity (½ SR)" value={usd(cap?.capacity_half_sharpe)} />
        </div>
        {cap?.points && cap.points.length > 0 && (
          <div class="table-wrap" style={{ marginTop: "10px" }}>
            <table class="mini full">
              <thead>
                <tr>
                  <th>AUM</th>
                  <th class="n">Net Sharpe</th>
                  <th>Profile</th>
                </tr>
              </thead>
              <tbody>
                {cap.points
                  .filter((_, i, arr) => arr.length <= 8 || i % Math.ceil(arr.length / 7) === 0 || i === arr.length - 1)
                  .map((pt) => {
                    const base = cap.sharpe_no_impact && cap.sharpe_no_impact > 0 ? cap.sharpe_no_impact : 1;
                    const ratio = pt.sharpe != null ? Math.max(0, Math.min(1, pt.sharpe / base)) : 0;
                    return (
                      <tr key={pt.aum}>
                        <td>{usd(pt.aum)}</td>
                        <td class="n">{num(pt.sharpe)}</td>
                        <td style={{ width: "45%" }}>
                          <div class="cap-bar"><div style={{ width: `${ratio * 100}%` }} /></div>
                        </td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {DiagSections ? (
        <>
          <DiagSections.Fold data={evalDoc?.fold_stability} />
          <DiagSections.Regime data={evalDoc?.regime_decomposition} />
        </>
      ) : (
        <div class="sub">Loading fold stability &amp; causal regime diagnostics…</div>
      )}
    </div>
  );
}

function StatTile(props: { label: string; value: string; sub?: string }) {
  return (
    <div class="stat-tile">
      <div class="sub">{props.label}</div>
      <div class="stat-val">{props.value}</div>
      {props.sub && <div class="sub">{props.sub}</div>}
    </div>
  );
}
