// Lazy-loaded Deep Quant-Research Diagnostics (M11.6):
// - FoldStabilitySection (for Drawer Attribution tab)
// - RegimeDecompositionSection (for Drawer Attribution tab)
// - Default export: ResearchDiagnosticsPanel (#/research -> "Regimes & Diff")

import { useEffect, useMemo, useState } from "preact/hooks";
import {
  api,
  type CompareDiffResponse,
  type Controls,
  type FoldStability,
  type MutationCampaignDoc,
  type RegimeCorrelationMatrix,
  type RegimeDecomposition,
  type StrategyKpis,
} from "./api";
import type { Theme } from "./theme";

const num = (v: number | null | undefined, d = 2) =>
  v == null || !Number.isFinite(v) ? "–" : v.toFixed(d);
const pct = (v: number | null | undefined, d = 1) =>
  v == null || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`;
const pval = (v: number | null | undefined) => {
  if (v == null || !Number.isFinite(v)) return "–";
  if (v < 0.0001) return "< 0.0001";
  return v.toFixed(4);
};

export function FoldStabilitySection(props: { data?: FoldStability | null }) {
  const fs = props.data;
  if (!fs || !fs.n_folds) {
    return (
      <section class="drawer-section">
        <h3>Walk-Forward Fold Stability &amp; Parameter Drift</h3>
        <div class="sub">No walk-forward folds available (requires multi-config parameter grid).</div>
      </section>
    );
  }
  const folds = fs.folds;
  const maxAbs = Math.max(
    1.0,
    ...folds.flatMap((f) => [Math.abs(f.is_sharpe ?? 0), Math.abs(f.oos_sharpe ?? 0)]),
  );
  const w = 640;
  const h = 156;
  const padL = 40;
  const padR = 14;
  const padT = 16;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const zeroY = padT + ph / 2;
  const slot = pw / Math.max(folds.length, 1);
  const bw = Math.max(4, Math.min(20, slot * 0.34));
  const yOf = (sr: number) => zeroY - (sr / maxAbs) * (ph * 0.46);
  const driftKeys = Object.keys(fs.param_drift ?? {});

  return (
    <section class="drawer-section">
      <h3>Walk-Forward Fold Stability &amp; Parameter Drift</h3>
      <div class="kpi-strip" style={{ marginBottom: "8px" }}>
        <div class="stat-tile">
          <div class="sub">Param Stability</div>
          <div class="stat-val">{pct(fs.parameter_stability, 0)}</div>
          <div class="sub">{fs.n_switches} switches / {Math.max(fs.n_folds - 1, 0)} steps</div>
        </div>
        <div class="stat-tile">
          <div class="sub">Positive OOS Folds</div>
          <div class="stat-val">{pct(fs.positive_oos_fold_share, 0)}</div>
          <div class="sub">{fs.n_folds} folds</div>
        </div>
        <div class="stat-tile">
          <div class="sub">Median OOS Rank</div>
          <div class="stat-val">{pct(fs.median_oos_rank_pct, 0)}</div>
          <div class="sub">rank / (N + 1)</div>
        </div>
        <div class="stat-tile">
          <div class="sub">Dominant Config</div>
          <div class="stat-val">{pct(fs.dominant_config_share, 0)}</div>
          <div class="sub"><code>{(fs.dominant_config_id ?? "–").slice(0, 10)}</code></div>
        </div>
      </div>

      <svg class="fold-svg" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Per-fold IS vs OOS Sharpe">
        <line x1={padL} y1={zeroY} x2={w - padR} y2={zeroY} stroke="var(--axis)" stroke-width="1" />
        <text x={padL - 6} y={zeroY + 4} text-anchor="end" font-size="10" fill="var(--ink2)">0</text>
        <text x={padL - 6} y={padT + 8} text-anchor="end" font-size="10" fill="var(--ink2)">+{maxAbs.toFixed(1)}</text>
        <text x={padL - 6} y={padT + ph - 2} text-anchor="end" font-size="10" fill="var(--ink2)">-{maxAbs.toFixed(1)}</text>
        {folds.map((f, idx) => {
          const cx = padL + idx * slot + slot / 2;
          const isSr = f.is_sharpe ?? 0;
          const oosSr = f.oos_sharpe ?? 0;
          const isY = yOf(isSr);
          const oosY = yOf(oosSr);
          return (
            <g key={f.fold}>
              <rect
                x={cx - bw - 1}
                y={Math.min(isY, zeroY)}
                width={bw}
                height={Math.max(1, Math.abs(zeroY - isY))}
                fill="var(--accent)"
                opacity="0.55"
                rx="2"
              />
              <rect
                x={cx + 1}
                y={Math.min(oosY, zeroY)}
                width={bw}
                height={Math.max(1, Math.abs(zeroY - oosY))}
                fill={oosSr >= 0 ? "var(--good)" : "var(--critical)"}
                opacity="0.88"
                rx="2"
              />
              {f.switched && (
                <circle cx={cx} cy={padT - 5} r="3" fill="var(--warning)">
                  <title>Config switched on fold {f.fold}</title>
                </circle>
              )}
              {(folds.length <= 16 || idx % 2 === 0) && (
                <text x={cx} y={h - 8} text-anchor="middle" font-size="9.5" fill="var(--ink2)">
                  F{f.fold}
                </text>
              )}
            </g>
          );
        })}
      </svg>
      <div class="concept-legend" style={{ marginBottom: "8px" }}>
        <span class="concept-leg-item"><span class="concept-leg-swatch" style={{ background: "var(--accent)", opacity: 0.65 }} />IS Sharpe</span>
        <span class="concept-leg-item"><span class="concept-leg-swatch" style={{ background: "var(--good)" }} />OOS Sharpe (+)</span>
        <span class="concept-leg-item"><span class="concept-leg-swatch" style={{ background: "var(--critical)" }} />OOS Sharpe (−)</span>
        <span class="concept-leg-item"><span class="concept-leg-swatch" style={{ background: "var(--warning)" }} />Config switch</span>
      </div>

      {driftKeys.length > 0 && (
        <div class="table-wrap">
          <table class="mini full">
            <thead>
              <tr>
                <th>Parameter</th>
                <th class="n">Min</th>
                <th class="n">Mean</th>
                <th class="n">Max</th>
                <th class="n">Std</th>
                <th>Drift</th>
              </tr>
            </thead>
            <tbody>
              {driftKeys.map((k) => {
                const d = fs.param_drift[k];
                return (
                  <tr key={k}>
                    <td><code>{k}</code></td>
                    <td class="n">{num(d.min, 2)}</td>
                    <td class="n">{num(d.mean, 2)}</td>
                    <td class="n">{num(d.max, 2)}</td>
                    <td class="n">{num(d.std, 2)}</td>
                    <td>{d.changed ? <span class="chip">shifted</span> : <span class="sub">constant</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

export function RegimeDecompositionSection(props: { data?: RegimeDecomposition | null; title?: string }) {
  const rd = props.data;
  if (!rd) {
    return (
      <section class="drawer-section">
        <h3>{props.title ?? "Causal Regime Decomposition (Fₜ₋₁, lag = 1)"}</h3>
        <div class="sub">No regime decomposition available.</div>
      </section>
    );
  }
  const renderRows = (buckets: Record<string, any>, order: string[]) =>
    order.map((name) => {
      const b = buckets?.[name];
      if (!b) return null;
      const smallN = Number(b.n_obs ?? 0) < 20;
      return (
        <tr key={name}>
          <td><b style={{ textTransform: "capitalize" }}>{name}</b></td>
          <td class="n">{b.n_obs} ({pct(b.share, 0)})</td>
          <td class="n">
            {smallN ? (
              <span class="chip" title="Annualized Sharpe/Return suppressed for small sample (n < 20)">n&lt;20</span>
            ) : (
              num(b.sharpe)
            )}
          </td>
          <td class="n">{smallN ? "–" : pct(b.ann_return)}</td>
          <td class="n">{smallN ? "–" : pct(b.ann_vol)}</td>
          <td class="n">{pct(b.hit_rate, 0)}</td>
          <td class="n">{pct(b.cvar_95, 2)}</td>
        </tr>
      );
    });

  const tc = rd.tail_correlation;
  return (
    <section class="drawer-section">
      <h3>{props.title ?? "Causal Regime Decomposition (Fₜ₋₁, lag = 1)"}</h3>
      <div class="sub" style={{ marginBottom: "8px" }}>
        Reference: <b>{rd.reference_source}</b> · strict lag={rd.lag} ({rd.vol_labeled_obs} vol bars, {rd.spectral_labeled_obs} spectral bars).
      </div>
      <div class="table-wrap" style={{ marginBottom: "10px" }}>
        <table class="mini full">
          <thead>
            <tr>
              <th>Vol Regime (σ₂₀/σ₂₅₂)</th>
              <th class="n">Obs (%)</th>
              <th class="n">Sharpe</th>
              <th class="n">Ann. Ret</th>
              <th class="n">Ann. Vol</th>
              <th class="n">Hit Rate</th>
              <th class="n">CVaR 95%</th>
            </tr>
          </thead>
          <tbody>{renderRows(rd.vol_regimes, ["calm", "normal", "stressed"])}</tbody>
        </table>
      </div>
      <div class="table-wrap">
        <table class="mini full">
          <thead>
            <tr>
              <th title="Normalized Welch spectral entropy at t−1: structured (<0.72), mixed (0.72–0.88), noisy (>0.88, typical for near-white-noise daily equity returns)">Spectral Entropy (Hₜ₋₁)</th>
              <th class="n">Obs (%)</th>
              <th class="n">Sharpe</th>
              <th class="n">Ann. Ret</th>
              <th class="n">Ann. Vol</th>
              <th class="n">Hit Rate</th>
              <th class="n">CVaR 95%</th>
            </tr>
          </thead>
          <tbody>{renderRows(rd.spectral_regimes, ["structured", "mixed", "noisy"])}</tbody>
        </table>
      </div>
      {tc && (
        <div class="ledger-strip" style={{ marginTop: "8px" }}>
          <span class="chip">Ex-post tail corr vs {rd.reference_source}</span>
          <span class="chip">Full ρ = {num(tc.full_corr, 3)}</span>
          <span class="chip">Left 10% ρ = {num(tc.left_tail_10pct_corr, 3)} (n={tc.left_tail_n})</span>
          <span class="chip">Right 10% ρ = {num(tc.right_tail_10pct_corr, 3)}</span>
          <span class="chip">Contagion Δ = {tc.tail_contagion_delta != null ? `${tc.tail_contagion_delta >= 0 ? "+" : ""}${tc.tail_contagion_delta.toFixed(3)}` : "–"}</span>
        </div>
      )}
    </section>
  );
}

function corrBg(val: number | null, theme: Theme): string {
  if (val == null || !Number.isFinite(val)) return "transparent";
  const clamped = Math.max(-1, Math.min(1, val));
  const alpha = Math.abs(clamped) * (theme === "dark" ? 0.55 : 0.42);
  return clamped >= 0
    ? `rgba(37, 125, 224, ${alpha.toFixed(3)})`
    : `rgba(220, 60, 61, ${alpha.toFixed(3)})`;
}

function RelativeWealthSvg(props: {
  t: string[];
  epoch?: number[];
  ratio: (number | null)[];
  labelA: string;
  labelB: string;
}) {
  const pts = props.ratio
    .map((v, i) => ({
      x: props.epoch && props.epoch.length === props.ratio.length ? props.epoch[i] : i,
      y: v ?? 1,
    }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  if (pts.length < 2) return <div class="sub">Insufficient points for relative wealth curve.</div>;
  const w = 720;
  const h = 210;
  const padL = 52;
  const padR = 16;
  const padT = 18;
  const padB = 28;
  const pw = w - padL - padR;
  const ph = h - padT - padB;
  const xMin = pts[0].x;
  const xMax = pts[pts.length - 1].x;
  const xSpan = xMax - xMin;
  let lo = Math.min(1, ...pts.map((p) => p.y));
  let hi = Math.max(1, ...pts.map((p) => p.y));
  const pad = Math.max((hi - lo) * 0.08, 0.02);
  lo -= pad;
  hi += pad;
  const xOf = (x: number, i: number) =>
    xSpan > 0 ? padL + ((x - xMin) / xSpan) * pw : padL + (i / Math.max(pts.length - 1, 1)) * pw;
  const yOf = (v: number) => padT + (1 - (v - lo) / Math.max(hi - lo, 1e-9)) * ph;
  const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.x, i).toFixed(1)},${yOf(p.y).toFixed(1)}`).join(" ");
  const y1 = yOf(1);
  const lastPt = pts[pts.length - 1];
  const lastVal = lastPt.y;
  const showHi = Math.abs(padT + 8 - (y1 + 4)) >= 14;
  const showLo = Math.abs(padT + ph - (y1 + 4)) >= 14;
  return (
    <svg class="fold-svg" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={`Relative wealth ${props.labelA} over ${props.labelB}`}>
      <line x1={padL} y1={padT} x2={padL} y2={padT + ph} stroke="var(--axis)" stroke-width="1" />
      <line x1={padL} y1={padT + ph} x2={padL + pw} y2={padT + ph} stroke="var(--axis)" stroke-width="1" />
      <line x1={padL} y1={y1} x2={padL + pw} y2={y1} stroke="var(--warning)" stroke-width="1.2" stroke-dasharray="5 4" />
      <path d={d} fill="none" stroke="var(--accent)" stroke-width="2.2" />
      <circle cx={xOf(lastPt.x, pts.length - 1)} cy={yOf(lastVal)} r="4" fill={lastVal >= 1 ? "var(--good)" : "var(--critical)"} />
      {showHi && <text x={padL - 6} y={padT + 8} text-anchor="end" font-size="10" fill="var(--ink2)">{hi.toFixed(2)}×</text>}
      <text x={padL - 6} y={y1 + 4} text-anchor="end" font-size="10" fill="var(--warning)">1.00×</text>
      {showLo && <text x={padL - 6} y={padT + ph} text-anchor="end" font-size="10" fill="var(--ink2)">{lo.toFixed(2)}×</text>}
      <text x={padL} y={h - 8} font-size="10" fill="var(--ink2)">{props.t[0] ?? ""}</text>
      <text x={padL + pw} y={h - 8} text-anchor="end" font-size="10" fill="var(--ink2)">{props.t[props.t.length - 1] ?? ""}</text>
    </svg>
  );
}

export default function ResearchDiagnosticsPanel(props: {
  strategies: StrategyKpis[];
  controls: Controls;
  theme: Theme;
  onInspect: (moduleId: string, label?: string, color?: string | null, tab?: "overview" | "math" | "kpis" | "attribution") => void;
}) {
  const options = useMemo(
    () => props.strategies.map((s) => ({ id: s.module_id, label: s.label })),
    [props.strategies],
  );
  const [champion, setChampion] = useState<string>(() => options[0]?.id ?? "");
  const [challenger, setChallenger] = useState<string>(() => options[1]?.id ?? options[0]?.id ?? "");
  const [corrSlice, setCorrSlice] = useState<"full" | "calm_normal" | "stressed" | "left_tail_10pct">("stressed");
  const [data, setData] = useState<CompareDiffResponse | null>(null);
  const [mutCamp, setMutCamp] = useState<MutationCampaignDoc | null>(null);
  const [mutFilter, setMutFilter] = useState<"all" | "winners" | "rejected">("all");
  const [mutGenFilter, setMutGenFilter] = useState<"all" | "1" | "2" | "3" | "4">("all");
  const [mutUniverseFilter, setMutUniverseFilter] = useState<"all" | "eur_etf_global" | "us_equities" | "crypto_24_7">("all");
  const [mutParentFilter, setMutParentFilter] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const ctrl = new AbortController();
    api
      .mutationCampaign(ctrl.signal)
      .then((res) => { if (alive) setMutCamp(res); })
      .catch(() => undefined);
    return () => {
      alive = false;
      ctrl.abort();
    };
  }, []);

  useEffect(() => {
    if (!options.length) return;
    if (!options.some((o) => o.id === champion)) setChampion(options[0].id);
    if (!options.some((o) => o.id === challenger)) setChallenger(options[1]?.id ?? options[0].id);
  }, [options, champion, challenger]);

  useEffect(() => {
    if (!champion || !challenger) return;
    let alive = true;
    const ctrl = new AbortController();
    setLoading(true);
    setErr(null);
    api
      .compareDiff(champion, challenger, props.controls, ctrl.signal)
      .then((res) => {
        if (!alive) return;
        setData(res);
        setLoading(false);
      })
      .catch((e: any) => {
        if (!alive || e?.name === "AbortError") return;
        setErr(String(e?.message ?? e));
        setLoading(false);
      });
    return () => {
      alive = false;
      ctrl.abort();
    };
  }, [champion, challenger, props.controls]);

  const activeMatrix: RegimeCorrelationMatrix | null = data ? data.regime_correlations[corrSlice] : null;
  const labelMap = useMemo(
    () => Object.fromEntries(options.map((o) => [o.id, o.label])),
    [options],
  );

  if (options.length < 2) {
    return (
      <section class="card wide">
        <div class="empty">Need at least two active strategies in the current selection for Champion vs. Challenger diagnostics.</div>
      </section>
    );
  }

  const test = data?.diff.test;
  const verdictText = !test || test.lw_hac_p_value == null
    ? "n/a"
    : test.significant_1pct
      ? "Significant (p < 1%)"
      : test.significant_5pct
        ? "Significant (p < 5%)"
        : "Not significant (p ≥ 5%)";

  return (
    <div class="diag-stack">
      {mutCamp && mutCamp.entries.length > 0 && (() => {
        const parents = Array.from(new Set(mutCamp.entries.map((e) => e.parent_id))).sort();
        const filtered = mutCamp.entries.filter((e) => {
          if (mutParentFilter && e.parent_id !== mutParentFilter) return false;
          if (mutGenFilter !== "all" && String(e.generation ?? 1) !== mutGenFilter) return false;
          if (mutUniverseFilter !== "all") {
            const u = e.asset_universe ?? (e.asset_class === "etf" ? "eur_etf_global" : e.asset_class === "crypto" ? "crypto_24_7" : "us_equities");
            if (u !== mutUniverseFilter) return false;
          }
          if (mutFilter === "winners") return e.classification !== "REJECTED_MUTANT";
          if (mutFilter === "rejected") return e.classification === "REJECTED_MUTANT";
          return true;
        });
        const miniLine = (vals: number[] | undefined, color: string, dash?: string) => {
          if (!vals || vals.length < 2) return null;
          const base = vals[0] || 1;
          const norm = vals.map((v) => v / base);
          const lo = Math.min(...norm);
          const hi = Math.max(...norm, lo + 1e-4);
          const d = norm
            .map((v, i) => `${i === 0 ? "M" : "L"}${((i / (norm.length - 1)) * 78 + 1).toFixed(1)},${(25 - ((v - lo) / (hi - lo)) * 22).toFixed(1)}`)
            .join(" ");
          return <path d={d} fill="none" stroke={color} stroke-width="1.5" stroke-dasharray={dash} />;
        };
        return (
          <section class="card wide">
            <div class="card-head">
              <div>
                <h2>Structural Mutation Before / After Comparison (Gross vs. Net Fees &amp; German Tax)</h2>
                <span class="sub">
                  Pre-cutoff causal operators · {mutCamp.summary.champion_upgrades} upgrade · {mutCamp.summary.orthogonal_offspring} offspring ·{" "}
                  {mutCamp.summary.fragile_peaks_caught} fragile peak caught · App-LLM calls: {mutCamp.app_llm_calls}
                </span>
              </div>
              <div class="diag-selectors">
                <div class="seg" role="group" aria-label="Filter mutations">
                  <button type="button" class={mutFilter === "all" ? "on" : ""} onClick={() => setMutFilter("all")}>All</button>
                  <button type="button" class={mutFilter === "winners" ? "on" : ""} onClick={() => setMutFilter("winners")}>Winners</button>
                  <button type="button" class={mutFilter === "rejected" ? "on" : ""} onClick={() => setMutFilter("rejected")}>Rejected</button>
                </div>
                <div class="seg" role="group" aria-label="Filter mutations by generation">
                  {(["all", "1", "2", "3", "4"] as const).map((gk) => (
                    <button key={gk} type="button" class={mutGenFilter === gk ? "on" : ""} onClick={() => setMutGenFilter(gk)}>
                      {gk === "all" ? "All G" : `G${gk}`}
                    </button>
                  ))}
                </div>
                <div class="seg" role="group" aria-label="Filter mutations by asset universe">
                  {([
                    ["all", "All Assets"],
                    ["eur_etf_global", "EUR ETF"],
                    ["us_equities", "US Eq"],
                    ["crypto_24_7", "Crypto"],
                  ] as const).map(([uk, ul]) => (
                    <button key={uk} type="button" class={mutUniverseFilter === uk ? "on" : ""} onClick={() => setMutUniverseFilter(uk)}>
                      {ul}
                    </button>
                  ))}
                </div>
                <select
                  aria-label="Filter mutations by parent"
                  value={mutParentFilter}
                  onChange={(e) => setMutParentFilter((e.target as HTMLSelectElement).value)}
                >
                  <option value="">All parents</option>
                  {parents.map((p) => <option key={p} value={p}>{p}</option>)}
                </select>
              </div>
            </div>
            <div class="table-wrap">
              <table class="mini full" style={{ fontSize: "11.5px" }}>
                <thead>
                  <tr>
                    <th>Mutation / Parent</th>
                    <th>Operator</th>
                    <th>Path &amp; Plateau</th>
                    <th class="n">Gross SR</th>
                    <th class="n">Net Fees SR</th>
                    <th class="n">DE-Tax SR / CAGR</th>
                    <th class="n">TO Saved</th>
                    <th class="n">MDD</th>
                    <th class="n">ρp / ρo</th>
                    <th class="n">Δk</th>
                    <th>Curve</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((e) => {
                    const pm = e.parent_metrics;
                    const mm = e.mutant_metrics;
                    const isWin = e.classification !== "REJECTED_MUTANT";
                    const tone = isWin ? "green" : e.classification_reason === "fragile_peak" ? "red" : "grey";
                    const canLoad = Boolean(e.staged_module_id && options.some((o) => o.id === e.staged_module_id) && options.some((o) => o.id === e.parent_id));
                    return (
                      <tr key={e.mutation_id}>
                        <td>
                          <b>{e.mutation_id}</b>{" "}
                          <span class="chip" style={{ fontSize: "9.5px", padding: "0 4px" }}>G{e.generation ?? 1}</span>
                          <div class="sub" style={{ fontSize: "10px" }}>
                            {e.parent_ids && e.parent_ids.length >= 2 ? e.parent_ids.join(" × ") : e.parent_id}
                          </div>
                        </td>
                        <td>
                          <span class="chip" title={e.operator_chain?.join(" → ") ?? e.operator_id}>
                            {e.operator_badge}
                          </span>
                          {e.operator_chain && e.operator_chain.length > 1 && (
                            <div class="sub" style={{ fontSize: "9.5px" }}>{e.operator_chain.length}-step chain</div>
                          )}
                        </td>
                        <td>
                          <span class={`verdict verdict-${tone}`} title={`${e.classification}: ${e.classification_reason}`}>
                            {e.classification === "CHAMPION_UPGRADE"
                              ? "Upgrade"
                              : e.classification === "ORTHOGONAL_OFFSPRING"
                                ? "Offspring"
                                : e.classification_reason === "fragile_peak"
                                  ? "Fragile Peak"
                                  : "Rejected"}
                          </span>
                          <div class="sub" style={{ fontSize: "10px" }}>Plat {num(e.plateau?.plateau_stability_score, 2)}</div>
                        </td>
                        <td class="n">{num(pm.gross_sharpe)} → {num(mm.gross_sharpe)}</td>
                        <td class="n">{num(pm.net_sharpe)} → <b>{num(mm.net_sharpe)}</b></td>
                        <td class="n">
                          {num(pm.after_tax_sharpe)} → <b>{num(mm.after_tax_sharpe)}</b>
                          <div class="sub" style={{ fontSize: "10px" }}>{pct(mm.after_tax_cagr, 1)}</div>
                        </td>
                        <td class="n" title={e.turnover_saved_pct != null && Math.abs(e.turnover_saved_pct) > 100 ? `Raw ratio ${e.turnover_saved_pct.toFixed(1)}% (inflated by low parent turnover)` : undefined}>
                          {e.turnover_saved_pct == null
                            ? "–"
                            : (pm.ann_turnover ?? 0) < 0.05 || Math.abs(e.turnover_saved_pct) > 100
                              ? "— (low base)"
                              : `${e.turnover_saved_pct.toFixed(1)}%`}
                        </td>
                        <td class="n">{pct(pm.max_drawdown, 1)} → {pct(mm.max_drawdown, 1)}</td>
                        <td class="n">{num(e.corr_parent, 2)} / {num(e.max_corr_others, 2)}</td>
                        <td class="n">{e.delta_params > 0 ? `+${e.delta_params}` : e.delta_params}</td>
                        <td>
                          <svg viewBox="0 0 80 28" width="72" height="24" role="img" aria-label={`Equity curve ${e.mutation_id}`}>
                            {miniLine(e.parent_equity_v, "#60a5fa", "3 2")}
                            {miniLine(e.equity_v, isWin ? "#22c55e" : "#94a3b8")}
                          </svg>
                        </td>
                        <td>
                          {canLoad && (
                            <button
                              type="button"
                              class="ghost pf-mini-btn"
                              onClick={() => {
                                setChampion(e.parent_id);
                                setChallenger(e.staged_module_id as string);
                              }}
                            >
                              Load Diff ↓
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        );
      })()}

      <section class="card wide">
        <div class="card-head">
          <div>
            <h2>Champion vs. Challenger Sharpe Hypothesis Test</h2>
            <span class="sub">
              Jobson–Korkie–Memmel (2003) &amp; Ledoit–Wolf (2008) Bartlett-HAC delta method · paired common calendar
            </span>
          </div>
          <div class="diag-selectors">
            <label>
              <span class="sub">Champion</span>
              <select value={champion} onChange={(e) => setChampion((e.target as HTMLSelectElement).value)}>
                {options.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
              </select>
            </label>
            <button
              type="button"
              class="ghost"
              title="Swap Champion and Challenger"
              onClick={() => { setChampion(challenger); setChallenger(champion); }}
            >
              ⇄ Swap
            </button>
            <label>
              <span class="sub">Challenger</span>
              <select value={challenger} onChange={(e) => setChallenger((e.target as HTMLSelectElement).value)}>
                {options.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
              </select>
            </label>
          </div>
        </div>

        {err && <div class="banner">{err}</div>}
        {loading && !data && <div class="empty">Running JKM &amp; Ledoit–Wolf HAC diagnostics…</div>}

        {data && test && (
          <div style={{ opacity: loading ? 0.65 : 1, transition: "opacity 120ms" }}>
            <div class="diag-kpi-row">
              <div class="stat-tile">
                <div class="sub">Δ Sharpe (ann.)</div>
                <div class={`stat-val ${test.delta_sr_ann != null ? (test.delta_sr_ann >= 0 ? "up-txt" : "down-txt") : ""}`}>
                  {test.delta_sr_ann != null ? `${test.delta_sr_ann >= 0 ? "+" : ""}${test.delta_sr_ann.toFixed(2)}` : "–"}
                </div>
                <div class="sub">95% CI [{num(test.ci95_ann?.[0])}, {num(test.ci95_ann?.[1])}]</div>
              </div>
              <div class="stat-tile">
                <div class="sub">JKM z / p-value</div>
                <div class="stat-val">{num(test.jkm_z)}</div>
                <div class="sub">p = {pval(test.jkm_p_value)} (iid)</div>
              </div>
              <div class="stat-tile">
                <div class="sub">LW-HAC z / p-value</div>
                <div class="stat-val">{num(test.lw_hac_z)}</div>
                <div class="sub">p = {pval(test.lw_hac_p_value)} (L={test.lw_hac_lags})</div>
              </div>
              <div class="stat-tile">
                <div class="sub">LW-HAC Verdict</div>
                <div class={`stat-val ${test.significant_5pct ? "up-txt" : ""}`} style={{ fontSize: "15px" }}>
                  {verdictText}
                </div>
                <div class="sub">n={test.n_obs} · ρ={num(test.corr, 3)}</div>
              </div>
              <div class="stat-tile">
                <div class="sub">Active IR / TE</div>
                <div class="stat-val">{num(data.diff.active.information_ratio)}</div>
                <div class="sub">TE {pct(data.diff.active.tracking_error)} · Win {pct(data.diff.active.win_rate, 0)}</div>
              </div>
            </div>

            <div class="diag-grid" style={{ marginTop: "12px" }}>
              <div style={{ minWidth: 0 }}>
                <div class="sub" style={{ marginBottom: "6px" }}>
                  Relative Wealth Ratio: <b>{data.diff.champion_label}</b> / <b>{data.diff.challenger_label}</b> (LTTB {data.diff.relative_wealth.ratio.length} pts)
                </div>
                <RelativeWealthSvg
                  t={data.diff.relative_wealth.t}
                  epoch={data.diff.relative_wealth.epoch}
                  ratio={data.diff.relative_wealth.ratio}
                  labelA={data.diff.champion_label}
                  labelB={data.diff.challenger_label}
                />
              </div>
              <div style={{ minWidth: 0 }}>
                <div class="table-wrap">
                  <table class="mini full diag-diff-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th class="n">{data.diff.champion_label}</th>
                        <th class="n">{data.diff.challenger_label}</th>
                        <th class="n">Δ (A − B)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        { k: "sharpe", label: "Sharpe (net)", fmt: (v: number | null) => num(v, 2) },
                        { k: "cagr", label: "CAGR", fmt: (v: number | null) => pct(v, 1) },
                        { k: "ann_vol", label: "Ann. Vol", fmt: (v: number | null) => pct(v, 1) },
                        { k: "max_drawdown", label: "Max Drawdown", fmt: (v: number | null) => pct(v, 1) },
                        { k: "sortino", label: "Sortino", fmt: (v: number | null) => num(v, 2) },
                        { k: "calmar", label: "Calmar", fmt: (v: number | null) => num(v, 2) },
                        { k: "cvar_95", label: "CVaR 95%", fmt: (v: number | null) => pct(v, 2) },
                        { k: "ann_turnover", label: "Ann. Turnover", fmt: (v: number | null) => num(v, 2) },
                      ].map((row) => {
                        const va = data.diff.kpis_champion[row.k as keyof typeof data.diff.kpis_champion];
                        const vb = data.diff.kpis_challenger[row.k as keyof typeof data.diff.kpis_challenger];
                        const dlt = va != null && vb != null ? va - vb : null;
                        return (
                          <tr key={row.k}>
                            <td>{row.label}</td>
                            <td class="n">{row.fmt(va)}</td>
                            <td class="n">{row.fmt(vb)}</td>
                            <td class="n">{dlt != null ? `${dlt >= 0 ? "+" : ""}${row.fmt(dlt)}` : "–"}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div style={{ marginTop: "8px", display: "flex", gap: "8px", flexWrap: "wrap" }}>
                  <button type="button" class="ghost pf-mini-btn" onClick={() => props.onInspect(champion, data.diff.champion_label, null, "attribution")}>
                    Inspect Champion Attribution →
                  </button>
                  <button type="button" class="ghost pf-mini-btn" onClick={() => props.onInspect(challenger, data.diff.challenger_label, null, "attribution")}>
                    Inspect Challenger Attribution →
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}
      </section>

      {data && (
        <section class="card wide">
          <div class="card-head">
            <div>
              <h2>Multi-Strategy Regime &amp; Left-Tail Correlation Matrix</h2>
              <span class="sub">
                Ref: {data.regime_correlations.reference_source} ·{" "}
                {activeMatrix ? `${activeMatrix.n_obs} obs · mean off-diag ρ = ${num(activeMatrix.mean_offdiag_corr, 3)}` : ""}
                {activeMatrix && !activeMatrix.causal ? " · [Ex-post diagnostic slice]" : " · [Causal Fₜ₋₁, lag = 1]"}
              </span>
            </div>
            <div class="seg" role="tablist" aria-label="Correlation regime slice">
              {[
                { id: "full", label: "Full" },
                { id: "calm_normal", label: "Calm / Normal" },
                { id: "stressed", label: "Stressed Vol" },
                { id: "left_tail_10pct", label: "Left-Tail 10%" },
              ].map((sl) => (
                <button
                  key={sl.id}
                  type="button"
                  role="tab"
                  aria-selected={corrSlice === sl.id}
                  class={corrSlice === sl.id ? "on" : ""}
                  onClick={() => setCorrSlice(sl.id as typeof corrSlice)}
                >
                  {sl.label}
                </button>
              ))}
            </div>
          </div>
          {activeMatrix && activeMatrix.modules.length > 0 && (
            <div class="table-wrap">
              <table class="regime-corr-table">
                <thead>
                  <tr>
                    <th />
                    {activeMatrix.modules.map((m) => {
                      const full = labelMap[m] ?? m;
                      const abbr = full
                        .replace("Risk-Parity Allocator (S4)", "S4 ERC")
                        .replace("Portfolio Optimizer", "Opt")
                        .replace("Cluster Momentum", "Clust")
                        .replace("DSP Kalman & Graph", "Kalman")
                        .replace("SuperSmoother Carry", "SuperSm")
                        .replace("GARCH Breakout", "GBkout")
                        .replace("GARCH Intraday (S3)", "GIntra")
                        .replace("Macro ETF Rotator", "Macro")
                        .replace("Residual Momentum", "Resid")
                        .replace("Stat-Arb Cointegration", "StatArb")
                        .replace("Trend + Carry", "Trend")
                        .replace("Attention", "Attn")
                        .replace(/\s*\(.*?\)\s*/g, "")
                        .slice(0, 8);
                      return (
                        <th
                          key={m}
                          title={full}
                          style={{ padding: "4px 4px", fontSize: "10.5px", maxWidth: "74px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                        >
                          {abbr}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody>
                  {activeMatrix.modules.map((rowMod, i) => (
                    <tr key={rowMod}>
                      <th
                        class="row-head"
                        title={labelMap[rowMod] ?? rowMod}
                        style={{ maxWidth: "152px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                      >
                        {labelMap[rowMod] ?? rowMod}
                      </th>
                      {activeMatrix.matrix[i].map((val, j) => (
                        <td
                          key={j}
                          style={{ background: corrBg(val, props.theme), padding: "4px 4px", fontSize: "11px" }}
                          title={`${labelMap[rowMod] ?? rowMod} vs ${labelMap[activeMatrix.modules[j]] ?? activeMatrix.modules[j]}: ${num(val, 3)}`}
                        >
                          {num(val, 2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {data && (
        <div class="diag-grid-2">
          <div class="card">
            <RegimeDecompositionSection
              data={data.regime_champion}
              title={`Champion Regimes: ${data.diff.champion_label}`}
            />
          </div>
          <div class="card">
            <RegimeDecompositionSection
              data={data.regime_challenger}
              title={`Challenger Regimes: ${data.diff.challenger_label}`}
            />
          </div>
        </div>
      )}
    </div>
  );
}
