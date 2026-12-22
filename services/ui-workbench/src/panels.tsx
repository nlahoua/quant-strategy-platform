import { useMemo, useState } from "preact/hooks";
import { api, type Calibration, type Controls, type Decision, type Module, type StrategyKpis, type ValidationRow } from "./api";
import { seriesColor, type Theme } from "./theme";

const pct = (v: number | null | undefined, d = 1) => (v == null || !isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`);
const num = (v: number | null | undefined, d = 2) => (v == null || !isFinite(v) ? "–" : v.toFixed(d));

export function ProvenanceBadge(props: { mode: string; hash?: string; seed?: number | null }) {
  const title = props.hash ? `snapshot ${props.hash}${props.seed != null ? ` · seed ${props.seed}` : ""}` : undefined;
  return (
    <span class={`badge badge-${props.mode}`} title={title}>
      [{props.mode}]{props.hash ? <span class="hash"> {props.hash.slice(0, 8)}</span> : null}
    </span>
  );
}

const VERDICT = {
  green: { icon: "✓", label: "Significant" },
  yellow: { icon: "!", label: "Inconclusive" },
  red: { icon: "✕", label: "Not significant" },
  grey: { icon: "?", label: "n/a" },
} as const;

export function Verdict(props: { v: StrategyKpis["verdict"] }) {
  const v = VERDICT[props.v] ?? VERDICT.grey;
  return (
    <span class={`verdict verdict-${props.v}`}>
      <span class="verdict-icon" aria-hidden="true">{v.icon}</span>
      {v.label}
    </span>
  );
}

const DECISION: Record<Decision, { cls: StrategyKpis["verdict"]; icon: string; label: string }> = {
  fund: { cls: "green", icon: "✓", label: "Fund" },
  watch: { cls: "yellow", icon: "!", label: "Watch" },
  reject: { cls: "red", icon: "✕", label: "Reject" },
  insufficient_data: { cls: "grey", icon: "?", label: "n/a" },
};

function DecisionBadge(props: { row?: ValidationRow }) {
  if (!props.row) return <span class="sub">…</span>;
  const d = DECISION[props.row.decision] ?? DECISION.insufficient_data;
  const reds = Object.entries(props.row.criteria).filter(([, v]) => v === "red").map(([k]) => k);
  const title = reds.length ? `red: ${reds.join(", ")}` : "no criterion is red";
  return (
    <span class={`verdict verdict-${d.cls}`} title={title}>
      <span class="verdict-icon" aria-hidden="true">{d.icon}</span>
      {d.label}
    </span>
  );
}

type SortKey = "label" | "sharpe" | "cagr" | "ann_vol" | "max_drawdown" | "ann_turnover" | "breakeven" | "psr" | "dsr" | "pbo" | "oos_is";

export function Scorecard(props: {
  rows: StrategyKpis[];
  theme: Theme;
  costBps: number;
  validation: ValidationRow[] | null;
  controls: Controls;
  onInspect?: (moduleId: string, label?: string, color?: string | null) => void;
}) {
  const [search, setSearch] = useState("");
  const [verdictFilter, setVerdictFilter] = useState<"all" | "sig_watch" | "fund">("all");
  const [sortKey, setSortKey] = useState<SortKey>("sharpe");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const byId = useMemo(() => new Map((props.validation ?? []).map((v) => [v.module_id, v])), [props.validation]);

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    else {
      setSortKey(k);
      setSortDir(k === "label" ? "asc" : "desc");
    }
  };
  const sortArrow = (k: SortKey) => (sortKey === k ? (sortDir === "desc" ? " ↓" : " ↑") : "");

  const visibleRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = props.rows.filter((r) => {
      if (q && !`${r.label} ${r.module_id}`.toLowerCase().includes(q)) return false;
      if (verdictFilter === "sig_watch") return r.verdict === "green" || r.verdict === "yellow";
      if (verdictFilter === "fund") return byId.get(r.module_id)?.decision === "fund";
      return true;
    });
    const valOf = (r: StrategyKpis): number | string | null => {
      switch (sortKey) {
        case "label": return r.label.toLowerCase();
        case "sharpe": return r.sharpe ?? null;
        case "cagr": return r.cagr ?? null;
        case "ann_vol": return r.ann_vol ?? null;
        case "max_drawdown": return r.max_drawdown ?? null;
        case "ann_turnover": return r.ann_turnover ?? null;
        case "breakeven": return (r.ann_turnover ?? 0) < 0.05 ? null : (r.breakeven_cost_bps ?? null);
        case "psr": return r.psr ?? null;
        case "dsr": return r.dsr ?? null;
        case "pbo": return byId.get(r.module_id)?.pbo ?? null;
        case "oos_is": return byId.get(r.module_id)?.oos_is_sharpe ?? null;
      }
    };
    return [...filtered].sort((a, b) => {
      const va = valOf(a);
      const vb = valOf(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      if (typeof va === "string" && typeof vb === "string") {
        return sortDir === "asc" ? va.localeCompare(vb) : vb.localeCompare(va);
      }
      return sortDir === "asc" ? Number(va) - Number(vb) : Number(vb) - Number(va);
    });
  }, [props.rows, search, verdictFilter, sortKey, sortDir, byId]);

  const thSort = (k: SortKey, label: string, cls?: string, title?: string) => (
    <th class={cls} title={title}>
      <button
        type="button"
        class="ghost"
        style={{ padding: 0, border: 0, font: "inherit", fontWeight: sortKey === k ? 700 : 500, color: sortKey === k ? "var(--ink)" : "inherit", cursor: "pointer", whiteSpace: "nowrap" }}
        onClick={() => toggleSort(k)}
      >
        {label}{sortArrow(k)}
      </button>
    </th>
  );

  return (
    <div>
      <div class="pf-filter-row" style={{ marginBottom: "8px" }}>
        <input
          type="search"
          aria-label="Filter strategies"
          placeholder="Search strategy or module ID…"
          value={search}
          onInput={(e) => setSearch((e.target as HTMLInputElement).value)}
        />
        <div class="seg" role="group" aria-label="Scorecard verdict filter">
          <button type="button" class={verdictFilter === "all" ? "on" : ""} onClick={() => setVerdictFilter("all")}>All ({props.rows.length})</button>
          <button type="button" class={verdictFilter === "sig_watch" ? "on" : ""} onClick={() => setVerdictFilter("sig_watch")}>Sig / Watch</button>
          <button type="button" class={verdictFilter === "fund" ? "on" : ""} onClick={() => setVerdictFilter("fund")}>Fund</button>
        </div>
        <span class="sub">Showing {visibleRows.length} of {props.rows.length}</span>
      </div>
      <div class="table-wrap">
        <table class="scorecard sticky-col">
          <thead>
            <tr>
              {thSort("label", "Strategy")}
              <th>Provenance</th>
              {thSort("sharpe", "Sharpe", "n", "Annualised, excess of the 3-month T-bill")}
              {thSort("cagr", "CAGR", "n", "Compound annual growth rate (net of costs)")}
              {thSort("ann_vol", "Vol", "n", "Annualised return volatility")}
              {thSort("max_drawdown", "Max DD", "n", "Worst peak-to-trough drawdown")}
              {thSort("ann_turnover", "Turnover/yr", "n", "Sum |Δw| per year")}
              {thSort("breakeven", "Break-even", "n", "Cost per unit turnover at which the edge is gone (— when turnover ≈ 0)")}
              {thSort("psr", "PSR", "n", "Probabilistic Sharpe Ratio: P(true Sharpe > 0)")}
              {thSort("dsr", "DSR (N)", "n", "Deflated Sharpe Ratio: PSR against the best of N null strategies")}
              <th title="DSR threshold verdict at selected cost level (green ≥ 0.95, yellow ≥ 0.50)">Verdict @ {props.costBps} bps</th>
              {thSort("pbo", "PBO", "n", "Probability of backtest overfitting (CSCV over the strategy's parameter grid)")}
              {thSort("oos_is", "OOS/IS", "n", "Walk-forward: Sharpe of the out-of-sample path / mean in-sample Sharpe of the chosen configuration")}
              <th title="Investment committee: fund = all criteria green, reject = any red">Decision</th>
              <th>Deep-Dive</th>
              <th>Tearsheet</th>
            </tr>
          </thead>
          <tbody>
            {visibleRows.map((r) => {
            const beText = (r.ann_turnover ?? 0) < 0.05 || (r.breakeven_cost_bps != null && Math.abs(r.breakeven_cost_bps) > 5000)
              ? "— (0× TO)"
              : `${num(r.breakeven_cost_bps, 1)} bps`;
            return (
            <tr key={r.module_id}>
              <td>
                <span class="swatch" style={{ background: seriesColor(r.module_id, r.color, props.theme) }} />
                <span class="strat-label">{r.label}</span>
                <div class="sub">{r.module_id} · v{r.provenance.module_version}</div>
              </td>
              <td>
                <ProvenanceBadge mode={r.provenance.data_mode} hash={r.provenance.snapshot_hash} seed={r.provenance.rng_seed} />
              </td>
              <td class="n">{num(r.sharpe)}</td>
              <td class="n">{pct(r.cagr)}</td>
              <td class="n">{pct(r.ann_vol)}</td>
              <td class="n">{pct(r.max_drawdown)}</td>
              <td class="n">{num(r.ann_turnover, 1)}×</td>
              <td class="n" title={beText.startsWith("—") ? "Near-zero turnover makes break-even cost per trade undefined" : undefined}>{beText}</td>
              <td class="n">{num(r.psr, 3)}</td>
              <td class="n">
                {num(r.dsr, 3)} <span class="sub">({r.n_trials})</span>
              </td>
              <td>
                <Verdict v={r.verdict} />
              </td>
              <td class="n">{num(byId.get(r.module_id)?.pbo)}</td>
              <td class="n">{num(byId.get(r.module_id)?.oos_is_sharpe)}</td>
              <td>
                <DecisionBadge row={byId.get(r.module_id)} />
              </td>
              <td>
                {props.onInspect && (
                  <button
                    type="button"
                    class="inspect-btn"
                    onClick={() => props.onInspect!(r.module_id, r.label, r.color)}
                  >
                    Inspect
                  </button>
                )}
              </td>
              <td>
                <a href={api.tearsheetUrl(r.module_id, props.controls)} target="_blank" rel="noopener noreferrer">
                  open ↗
                </a>
              </td>
            </tr>
            );
          })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Slider(props: {
  label: string; value: number; min: number; max: number; step: number;
  format: (v: number) => string; onInput: (v: number) => void;
}) {
  return (
    <label class="control">
      <span class="control-label">
        {props.label} <b>{props.format(props.value)}</b>
      </span>
      <input type="range" min={props.min} max={props.max} step={props.step} value={props.value}
        onInput={(e) => props.onInput(Number((e.target as HTMLInputElement).value))} />
    </label>
  );
}

export function ControlBar(props: {
  c: Controls; set: (p: Partial<Controls>) => void; log: boolean; setLog: (v: boolean) => void;
  range: { start: number; end: number } | null;
}) {
  const { c, set, range } = props;
  const day = 86400000;
  const asOfMs = c.asOf ? Date.parse(c.asOf) : range?.end ?? 0;
  const isModified = c.costBps !== 10 || c.riskScale !== 1 || c.aum !== 0 || c.asOf !== null || c.calendarPolicy !== "intersection" || c.dataMode !== "current" || c.allowMixed;
  return (
    <div class="controls">
      <Slider label="Costs" value={c.costBps} min={0} max={150} step={1} format={(v) => `${v} bps`}
        onInput={(v) => set({ costBps: v })} />
      <Slider label="Risk scale" value={c.riskScale} min={0.25} max={2.5} step={0.05} format={(v) => `${v.toFixed(2)}×`}
        onInput={(v) => set({ riskScale: v })} />
      <label class="control" title="Square-root market impact of the strategy's trades at this capital">
        <span class="control-label">Capital (impact)</span>
        <select value={String(c.aum)} onChange={(e) => set({ aum: Number((e.target as HTMLSelectElement).value) })}>
          <option value="0">no impact</option>
          <option value="1000000">$1 m</option>
          <option value="10000000">$10 m</option>
          <option value="100000000">$100 m</option>
          <option value="1000000000">$1 bn</option>
        </select>
      </label>
      {range && (
        <Slider label="as_of (time travel)" value={asOfMs} min={range.start + 120 * day} max={range.end} step={day}
          format={(v) => new Date(v).toISOString().slice(0, 10)}
          onInput={(v) => set({ asOf: v >= range.end ? null : new Date(v).toISOString().slice(0, 10) })} />
      )}
      <label class="control">
        <span class="control-label">Calendar</span>
        <select value={c.calendarPolicy} onChange={(e) => set({ calendarPolicy: (e.target as HTMLSelectElement).value })}>
          <option value="intersection">intersection</option>
          <option value="union_ffill">union (ffill)</option>
          <option value="weekly">weekly</option>
          <option value="monthly">monthly</option>
        </select>
      </label>
      <div class="control toggles">
        <label><input type="checkbox" checked={props.log} onChange={(e) => props.setLog((e.target as HTMLInputElement).checked)} /> log scale</label>
        <label><input type="checkbox" checked={c.resolution === "1h"}
          onChange={(e) => set({ resolution: (e.target as HTMLInputElement).checked ? "1h" : "1d" })} /> hourly (LTTB)</label>
        <label title="Compare the latest run of every strategy across all data modes">
          <input type="checkbox" checked={c.dataMode === "any"}
            onChange={(e) => set({ dataMode: (e.target as HTMLInputElement).checked ? "any" : "current" })} /> all modes</label>
        <label class={c.allowMixed ? "warn-text" : ""}>
          <input type="checkbox" checked={c.allowMixed} onChange={(e) => set({ allowMixed: (e.target as HTMLInputElement).checked })} /> allow mixed modes</label>
        {isModified && (
          <button
            type="button"
            class="ghost pf-mini-btn"
            title="Restore default research parameters (10 bps, 1.00×, no impact, latest as_of)"
            onClick={() => set({ costBps: 10, riskScale: 1, aum: 0, asOf: null, calendarPolicy: "intersection", dataMode: "current", allowMixed: false })}
          >
            ↺ Reset Defaults
          </button>
        )}
      </div>
    </div>
  );
}

export function ModulesPanel(props: { modules: Module[]; theme: Theme }) {
  const baseKinds = ["source", "strategy", "allocator", "universe", "rnd", "observability", "risk_gatekeeper"];
  const extraKinds = Array.from(new Set(props.modules.map((m) => m.kind).filter((k) => !baseKinds.includes(k)))).sort();
  const kinds = [...baseKinds, ...extraKinds];
  return (
    <div class="modules">
      {kinds.map((k) => {
        const mods = props.modules.filter((m) => m.kind === k);
        if (!mods.length) return null;
        return (
          <div key={k}>
            <div class="kind">{k}</div>
            {mods.map((m) => (
              <div class="module" key={m.module_id}>
                <span class="dot" style={{ background: k === "strategy" ? seriesColor(m.module_id, m.ui.color, props.theme) : undefined }} />
                <div class="module-main">
                  <div><b>{m.module_id}</b> <span class="sub">v{m.version}</span></div>
                  <div class="sub caps">
                    {(k === "source" ? m.capabilities_provided : m.capabilities_required).join(" · ")}
                  </div>
                </div>
                <div class="lease" title="Lease time remaining (renewed by heartbeats)">
                  <div class="lease-bar"><div style={{ width: `${Math.min(100, (m.ttl_remaining / 15) * 100)}%` }} /></div>
                  <span class="sub">{m.ttl_remaining.toFixed(0)}s</span>
                </div>
              </div>
            ))}
          </div>
        );
      })}
      {!props.modules.length && <div class="sub">No modules registered.</div>}
    </div>
  );
}

export function CalibrationPanel(props: { cal: Calibration | null }) {
  const cal = props.cal;
  if (!cal) return <div class="sub">No calibration yet – run <code>qsp calibrate</code>.</div>;
  const inBand = cal.null_green_rate >= cal.band[0] && cal.null_green_rate <= cal.band[1];
  return (
    <div class="calibration">
      <div class="tile">
        <div class="tile-label">False positives on pure noise</div>
        <div class="tile-value">{pct(cal.null_green_rate)}</div>
        <div class={`sub ${inBand ? "ok-text" : "bad-text"}`}>
          {inBand ? "✓" : "✕"} band {pct(cal.band[0])}–{pct(cal.band[1])} (α = 5 %, n = {cal.n})
        </div>
      </div>
      <div class="tile">
        <div class="tile-label">Best of {cal.best_of} null strategies "significant"</div>
        <div class="tile-value">
          {pct(cal.best_of_green_uncorrected, 0)} <span class="arrow">→</span> {pct(cal.best_of_green_dsr, 1)}
        </div>
        <div class="sub">uncorrected PSR → Deflated Sharpe</div>
      </div>
      <div class="tile">
        <div class="tile-label">Power (true Sharpe {cal.strong_signal_sr})</div>
        <div class="tile-value">{pct(cal.power, 0)}</div>
        <div class="sub">planted signals detected</div>
      </div>
    </div>
  );
}
