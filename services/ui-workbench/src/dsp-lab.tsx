// Lazy-loaded DSP Signal Lab (M8.6, Gate G14, PLAN.md §6.7).
// Strictly orthogonal 2D charts and SVG graphs — zero 3D CSS tilt on axes or formulas.

import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import uPlot from "uplot";
import { api, type DspGraphNode, type DspIndicesResponse } from "./api";
import type { DrawerTab } from "./drawer";
import type { StageHandle, StageHover, StageScene } from "./stage3d";
import { chrome, type Theme } from "./theme";

function Stage3DBox(props: {
  scene: StageScene;
  theme: Theme;
  height?: number;
  ariaLabel: string;
  onPick?: (id: string) => void;
}) {
  const hostRef = useRef<HTMLCanvasElement>(null);
  const handleRef = useRef<StageHandle | null>(null);
  const [hover, setHover] = useState<StageHover | null>(null);
  const reduced =
    typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

  useEffect(() => {
    let alive = true;
    const canvas = hostRef.current;
    if (!canvas) return;
    import("./stage3d").then((mod) => {
      if (!alive || !hostRef.current) return;
      if (!handleRef.current) {
        handleRef.current = mod.mountStage(hostRef.current, props.scene, {
          theme: props.theme,
          reducedMotion: reduced,
          onHover: (info) => setHover(info),
          onPick: props.onPick,
        });
      } else {
        handleRef.current.setTheme(props.theme);
        handleRef.current.update(props.scene);
      }
    });
    return () => {
      alive = false;
    };
  }, [props.scene, props.theme, reduced, props.onPick]);

  useEffect(() => () => {
    handleRef.current?.destroy();
    handleRef.current = null;
  }, []);

  return (
    <div class="stage-wrap">
      {hover && (
        <div class="stage-hud" role="status">
          <b>{hover.title}</b>
          {hover.subtitle && <span>{hover.subtitle}</span>}
        </div>
      )}
      <canvas
        ref={hostRef}
        class="stage-canvas"
        style={{ height: `${props.height ?? 260}px` }}
        aria-label={props.ariaLabel}
      />
    </div>
  );
}

const FOCUS_OPTIONS = [
  { id: "sp500", label: "S&P 500" },
  { id: "nasdaq100", label: "Nasdaq-100" },
  { id: "msci_world", label: "MSCI World" },
  { id: "dax", label: "DAX" },
  { id: "btc", label: "BTC" },
];

const CUTOFF_OPTIONS = [10, 20, 40];
const KALMAN_Q_OPTIONS = [
  { value: 3e-4, label: "3e-4 (smooth)" },
  { value: 1e-3, label: "1e-3 (default)" },
  { value: 3e-3, label: "3e-3 (fast)" },
];

export function residualColor(val: number): string {
  const clamped = Math.max(-2, Math.min(2, val));
  if (clamped >= 0) {
    const a = Math.round(45 + 180 * (clamped / 2));
    return `rgb(${Math.max(20, 60 - Math.round(clamped * 15))}, ${a}, 160)`;
  }
  const neg = Math.abs(clamped);
  const r = Math.round(80 + 165 * (neg / 2));
  return `rgb(${r}, ${Math.max(40, 120 - Math.round(neg * 35))}, 90)`;
}

export function layoutMstNodes(
  nodes: DspGraphNode[],
  width: number,
  height: number,
): Record<string, { x: number; y: number }> {
  const out: Record<string, { x: number; y: number }> = {};
  if (!nodes.length) return out;
  const cx = width / 2;
  const cy = height / 2;
  const sorted = [...nodes].sort((a, b) => b.degree - a.degree || a.id.localeCompare(b.id));
  if (sorted.length === 1) {
    out[sorted[0].id] = { x: cx, y: cy };
    return out;
  }
  out[sorted[0].id] = { x: cx, y: cy };
  const rx = Math.max(60, width * 0.37);
  const ry = Math.max(55, height * 0.36);
  const ring = sorted.slice(1);
  ring.forEach((n, idx) => {
    const angle = (2 * Math.PI * idx) / ring.length - Math.PI / 2;
    out[n.id] = { x: cx + rx * Math.cos(angle), y: cy + ry * Math.sin(angle) };
  });
  return out;
}

function TimeDomainPlot(props: {
  data: DspIndicesResponse["signal_lab"]["time_domain"];
  showLookahead: boolean;
  theme: Theme;
}) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const { data, showLookahead, theme } = props;

  useEffect(() => {
    if (!host.current || !data.t.length) return;
    const c = chrome(theme);
    const cols: (number | null)[][] = [
      data.t,
      data.price,
      data.kalman ?? [],
      data.butterworth ?? [],
      data.supersmoother ?? [],
      data.ema ?? [],
    ];
    const seriesCfg: uPlot.Series[] = [
      { label: "Date", value: (_u, v) => (v == null ? "–" : new Date(v * 1000).toISOString().slice(0, 10)) },
      { label: "Price (norm)", stroke: c.ink2, width: 1.2, spanGaps: true, points: { show: false } },
      { label: "Kalman 1D (causal)", stroke: "#06b6d4", width: 2.2, spanGaps: true, points: { show: false } },
      { label: "Butterworth sosfilt", stroke: "#34d399", width: 1.7, spanGaps: true, points: { show: false } },
      { label: "SuperSmoother", stroke: "#a78bfa", width: 1.6, spanGaps: true, points: { show: false } },
      { label: "EMA (causal)", stroke: "#fbbf24", width: 1.5, dash: [4, 3], spanGaps: true, points: { show: false } },
    ];
    if (showLookahead && data.sosfiltfilt_lookahead?.length) {
      cols.push(data.sosfiltfilt_lookahead);
      seriesCfg.push({
        label: "EX-POST sosfiltfilt (LOOK-AHEAD)",
        stroke: "#ef4444",
        width: 1.9,
        dash: [6, 4],
        spanGaps: true,
        points: { show: false },
      });
    }
    const opts: uPlot.Options = {
      width: host.current.clientWidth || 720,
      height: 270,
      padding: [8, 12, 0, 4],
      legend: { show: true, live: true },
      axes: [
        { stroke: c.ink2, grid: { stroke: c.grid, width: 1 }, ticks: { stroke: c.axis, width: 1 } },
        { stroke: c.ink2, size: 54, grid: { stroke: c.grid, width: 1 }, ticks: { stroke: c.axis, width: 1 } },
      ],
      series: seriesCfg,
    };
    plot.current?.destroy();
    plot.current = new uPlot(opts, cols as uPlot.AlignedData, host.current);
    let raf = 0;
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.floor(entry.contentRect.width);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (w > 0) plot.current?.setSize({ width: w, height: 270 });
      });
    });
    ro.observe(host.current);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      plot.current?.destroy();
      plot.current = null;
    };
  }, [data, showLookahead, theme]);

  if (!data.t.length) return <div class="empty">Insufficient index observations for filter comparison.</div>;
  return <div ref={host} class="curve" />;
}

function SvgLinePlot(props: {
  x: (number | null)[];
  lines: { label: string; color: string; vals: (number | null)[]; dash?: string }[];
  yLabel: string;
  xLabel: string;
  theme: Theme;
  height?: number;
  hLine?: number;
  hLineLabel?: string;
}) {
  const c = chrome(props.theme);
  const w = 520;
  const h = props.height ?? 175;
  const pad = { l: 46, r: 16, t: 18, b: 36 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const xs = props.x.filter((v): v is number => v != null && Number.isFinite(v));
  const ysAll: number[] = [];
  for (const ln of props.lines) {
    for (const v of ln.vals) {
      if (v != null && Number.isFinite(v)) ysAll.push(v);
    }
  }
  if (props.hLine != null) ysAll.push(props.hLine);
  if (!xs.length || !ysAll.length) return <div class="empty">No data</div>;

  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  let yMin = Math.min(...ysAll);
  let yMax = Math.max(...ysAll);
  if (Math.abs(yMax - yMin) < 1e-6) {
    yMin -= 1;
    yMax += 1;
  }
  const sx = (v: number) => pad.l + ((v - xMin) / Math.max(xMax - xMin, 1e-12)) * pw;
  const sy = (v: number) => pad.t + ph - ((v - yMin) / Math.max(yMax - yMin, 1e-12)) * ph;

  return (
    <div class="dsp-svg-wrap">
      <svg viewBox={`0 0 ${w} ${h}`} class="dsp-svg" role="img" aria-label={props.yLabel}>
        {[0, 0.5, 1].map((f) => {
          const yy = pad.t + f * ph;
          const yv = yMax - f * (yMax - yMin);
          return (
            <g key={f}>
              <line x1={pad.l} y1={yy} x2={w - pad.r} y2={yy} stroke={c.grid} stroke-width="1" />
              <text x={pad.l - 6} y={yy + 4} text-anchor="end" fill={c.ink2} font-size="9.5">
                {yv.toFixed(Math.abs(yv) >= 10 ? 0 : 2)}
              </text>
            </g>
          );
        })}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const xx = pad.l + f * pw;
          const xv = xMin + f * (xMax - xMin);
          const lbl = Math.abs(xMax - xMin) >= 10 ? xv.toFixed(0) : xv.toFixed(2);
          return (
            <g key={`x-${f}`}>
              <line x1={xx} y1={pad.t + ph} x2={xx} y2={pad.t + ph + 3} stroke={c.axis} stroke-width="1" />
              <text x={xx} y={pad.t + ph + 13} text-anchor="middle" fill={c.ink2} font-size="9">
                {lbl}
              </text>
            </g>
          );
        })}
        {props.hLine != null && (
          <g>
            <line
              x1={pad.l}
              y1={sy(props.hLine)}
              x2={w - pad.r}
              y2={sy(props.hLine)}
              stroke="#ef4444"
              stroke-width="1.2"
              stroke-dasharray="4 3"
            />
            {props.hLineLabel && (
              <text
                x={w - pad.r - 3}
                y={sy(props.hLine) < pad.t + 14 ? sy(props.hLine) + 10 : Math.max(pad.t + 9, sy(props.hLine) - 3)}
                text-anchor="end"
                fill="#ef4444"
                font-size="9"
              >
                {props.hLineLabel}
              </text>
            )}
          </g>
        )}
        {props.lines.map((ln) => {
          const pts: string[] = [];
          for (let i = 0; i < Math.min(props.x.length, ln.vals.length); i++) {
            const xv = props.x[i];
            const yv = ln.vals[i];
            if (xv == null || yv == null || !Number.isFinite(xv) || !Number.isFinite(yv)) continue;
            pts.push(`${sx(xv).toFixed(1)},${sy(yv).toFixed(1)}`);
          }
          return (
            <polyline
              key={ln.label}
              points={pts.join(" ")}
              fill="none"
              stroke={ln.color}
              stroke-width="1.8"
              stroke-dasharray={ln.dash}
            />
          );
        })}
        <text x={pad.l + pw / 2} y={h - 5} text-anchor="middle" fill={c.ink2} font-size="9.5">
          {props.xLabel}
        </text>
        <text x={pad.l} y={pad.t - 5} fill={c.ink2} font-size="9.5">
          {props.yLabel}
        </text>
      </svg>
      <div class="dsp-legend">
        {props.lines.map((ln) => (
          <span key={ln.label} class="dsp-leg-item">
            <span class="swatch" style={{ background: ln.color }} />
            {ln.label}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function DspLab(props: {
  asOf: string;
  theme: Theme;
  onInspect: (moduleId: string, label?: string, color?: string | null, tab?: DrawerTab) => void;
}) {
  const [focus, setFocus] = useState("sp500");
  const [cutoff, setCutoff] = useState(20);
  const [kalmanQ, setKalmanQ] = useState(1e-3);
  const [showLookahead, setShowLookahead] = useState(true);
  const [modwtView, setModwtView] = useState<"2d" | "3d">("2d");
  const [mstView, setMstView] = useState<"2d" | "3d">("2d");
  const [selectedNode, setSelectedNode] = useState<string | null>(null);
  const [data, setData] = useState<DspIndicesResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    api
      .dspIndices(props.asOf, focus, cutoff, kalmanQ, 360)
      .then((res) => {
        if (!alive) return;
        setData(res);
        setErr(null);
      })
      .catch((e: Error) => {
        if (!alive) return;
        setErr(e.message);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [props.asOf, focus, cutoff, kalmanQ]);

  const c = chrome(props.theme);
  const lab = data?.signal_lab;
  const graph = lab?.graph;
  const nodePos = useMemo(() => layoutMstNodes(graph?.nodes ?? [], 520, 290), [graph?.nodes]);
  const activeNode = useMemo(() => {
    const nodes = graph?.nodes ?? [];
    if (!nodes.length) return null;
    return nodes.find((n) => n.id === selectedNode) ?? nodes[0];
  }, [graph?.nodes, selectedNode]);

  const activeIndexMeta = data?.indices.find((i) => i.id === (data?.focus ?? focus));

  const modwtSurfaceScene = useMemo<StageScene | null>(() => {
    if (!lab) return null;
    const rawRows: { label: string; arr: (number | null)[] }[] = [
      { label: "D1 2–4d", arr: lab.modwt.d1 ?? [] },
      { label: "D2 4–8d", arr: lab.modwt.d2 ?? [] },
      { label: "D3 8–16d", arr: lab.modwt.d3 ?? [] },
      { label: "D4 16–32d", arr: lab.modwt.d4 ?? [] },
      { label: "Kalman", arr: (lab.time_domain.kalman ?? []).slice(-(lab.modwt.d1?.length ?? 48)) },
    ];
    const maxLen = Math.min(36, Math.max(0, ...rawRows.map((r) => r.arr.length)));
    if (maxLen < 4) return null;
    const cols = 18;
    const grid: number[][] = rawRows.map((row) => {
      const src = row.arr.slice(-maxLen).map((v) => (v != null && Number.isFinite(v) ? v : 0));
      const mx = Math.max(1e-6, ...src.map((v) => Math.abs(v)));
      const sampled: number[] = [];
      for (let c = 0; c < cols; c++) {
        const idx = Math.min(src.length - 1, Math.round((c / (cols - 1)) * (src.length - 1)));
        sampled.push(Math.max(-1, Math.min(1, src[idx] / mx)));
      }
      return sampled;
    });
    return {
      kind: "surface",
      axes: ["Causal time (older → now)", "Rel. amplitude", "Wavelet scale"],
      rowLabels: rawRows.map((r) => r.label),
      grid,
    };
  }, [lab]);

  const mst3dScene = useMemo<StageScene | null>(() => {
    if (!graph || graph.nodes.length < 2) return null;
    const nodes = graph.nodes.map((n) => {
      const p = nodePos[n.id] ?? { x: 260, y: 145 };
      const nx = ((p.x / 520) * 2 - 1) * 0.82;
      const nz = ((p.y / 290) * 2 - 1) * 0.82;
      const ny = Math.max(-0.85, Math.min(0.85, n.laplacian_residual / 2.2));
      return {
        id: n.id,
        label: n.id,
        x: nx,
        y: ny,
        z: nz,
        size: 6 + Math.min(6, n.degree * 1.4),
        color: residualColor(n.laplacian_residual),
        meta: `Laplacian resid ${n.laplacian_residual.toFixed(2)} · Kalman v_z ${n.signal.toFixed(2)}`,
      };
    });
    return {
      kind: "graph3d",
      nodes,
      edges: graph.edges.map((e) => ({ a: e.source, b: e.target, weight: e.weight })),
    };
  }, [graph, nodePos]);

  return (
    <main class={`dsp-lab ${loading ? "loading" : ""}`} data-dsp-lab="ready">
      <section class="card wide">
        <div class="card-head dsp-head">
          <div>
            <h2>DSP Signal Lab (Causal State-Space &amp; Index Graphs)</h2>
            <span class="sub">
              as_of {props.asOf.slice(0, 10)}
              {activeIndexMeta ? ` · ${activeIndexMeta.label} (${activeIndexMeta.proxy})` : ""}
              {data?.snapshot_hash ? ` · snap ${data.snapshot_hash.slice(0, 12)}` : ""}
            </span>
          </div>
          <div class="dsp-controls">
            <select
              aria-label="Focus index"
              value={focus}
              onChange={(e) => setFocus((e.target as HTMLSelectElement).value)}
            >
              {FOCUS_OPTIONS.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
            </select>
            <div class="seg" role="group" aria-label="Filter cutoff period">
              {CUTOFF_OPTIONS.map((p) => (
                <button key={p} type="button" class={cutoff === p ? "on" : ""} onClick={() => setCutoff(p)}>
                  {p}d
                </button>
              ))}
            </div>
            <select
              aria-label="Kalman process noise q"
              value={String(kalmanQ)}
              onChange={(e) => setKalmanQ(Number((e.target as HTMLSelectElement).value))}
            >
              {KALMAN_Q_OPTIONS.map((opt) => (
                <option key={opt.value} value={String(opt.value)}>
                  q={opt.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              class="ghost pf-mini-btn"
              onClick={() => props.onInspect("strat-dsp-kalman", "DSP Kalman & Graph", "#06b6d4", "math")}
            >
              strat-dsp-kalman Math (KaTeX)
            </button>
          </div>
        </div>

        {err && <div class="banner">{err}</div>}
        {!data && !err && <div class="empty">Loading causal DSP diagnostics…</div>}

        {lab && (
          <>
            <div class="dsp-warn-bar">
              <span class="dsp-warn-badge">EX-POST LOOK-AHEAD (sosfiltfilt) — DIAGNOSTIC ONLY</span>
              <span class="sub">
                Two-sided zero-phase filtering leaks future bars and is forbidden in all strategies, allocators, and
                regime estimators. Toggle to compare lag honestly against causal filters.
              </span>
              <label class="dsp-toggle">
                <input
                  type="checkbox"
                  checked={showLookahead}
                  onChange={(e) => setShowLookahead((e.target as HTMLInputElement).checked)}
                />
                Show contrast curve
              </label>
            </div>
            <TimeDomainPlot data={lab.time_domain} showLookahead={showLookahead} theme={props.theme} />
          </>
        )}
      </section>

      {lab && (
        <>
          <section class="card">
            <div class="card-head">
              <h2>Bode Magnitude Response (dB)</h2>
              <span class="sub">cutoff P = {lab.bode.cutoff_period}d · orthogonal 2D</span>
            </div>
            <SvgLinePlot
              x={lab.bode.freq_cpd}
              xLabel="Normalized frequency (cycles / bar)"
              yLabel="Magnitude (dB)"
              theme={props.theme}
              hLine={-3}
              hLineLabel="−3 dB cutoff"
              lines={[
                { label: "Butterworth", color: "#34d399", vals: lab.bode.butterworth_mag_db ?? [] },
                { label: "Bessel", color: "#60a5fa", vals: lab.bode.bessel_mag_db ?? [] },
                { label: "SuperSmoother", color: "#a78bfa", vals: lab.bode.supersmoother_mag_db ?? [] },
                { label: "EMA", color: "#fbbf24", vals: lab.bode.ema_mag_db ?? [], dash: "4 3" },
                { label: "SMA", color: "#94a3b8", vals: lab.bode.sma_mag_db ?? [], dash: "2 3" },
              ]}
            />
          </section>

          <section class="card">
            <div class="card-head">
              <h2>Group Delay (bars)</h2>
              <span class="sub">phase lag −dφ/dω across frequencies</span>
            </div>
            <SvgLinePlot
              x={lab.bode.freq_cpd}
              xLabel="Normalized frequency (cycles / bar)"
              yLabel="Group delay (bars)"
              theme={props.theme}
              lines={[
                { label: "Butterworth", color: "#34d399", vals: lab.bode.butterworth_gd ?? [] },
                { label: "Bessel", color: "#60a5fa", vals: lab.bode.bessel_gd ?? [] },
                { label: "SuperSmoother", color: "#a78bfa", vals: lab.bode.supersmoother_gd ?? [] },
                { label: "EMA", color: "#fbbf24", vals: lab.bode.ema_gd ?? [], dash: "4 3" },
                { label: "SMA", color: "#94a3b8", vals: lab.bode.sma_gd ?? [], dash: "2 3" },
              ]}
            />
          </section>

          <section class="card">
            <div class="card-head">
              <div>
                <h2>Causal MODWT Wavelet Scales ({lab.modwt.wavelet})</h2>
                <span class="sub">one-sided à-trous pyramid · energy shares sum to 100%</span>
              </div>
              <div class="seg" role="tablist" aria-label="MODWT display mode">
                <button type="button" class={modwtView === "2d" ? "on" : ""} onClick={() => setModwtView("2d")}>
                  2D Scales
                </button>
                <button type="button" class={modwtView === "3d" ? "on" : ""} onClick={() => setModwtView("3d")}>
                  3D Ridge Surface
                </button>
              </div>
            </div>
            <div class="dsp-energy-bars">
              {(lab.modwt.latest_energy_shares ?? []).map((share, idx) => {
                const pct = share != null ? Math.max(0, Math.min(100, share * 100)) : 0;
                const colors = ["#f97316", "#fbbf24", "#34d399", "#06b6d4"];
                return (
                  <div key={idx} class="dsp-energy-row">
                    <span class="sub">
                      D{idx + 1} ({2 ** (idx + 1)}–{2 ** (idx + 2)}d)
                    </span>
                    <span class="erc-track">
                      <span class="erc-fill" style={{ width: `${pct}%`, background: colors[idx % colors.length] }} />
                    </span>
                    <span class="n">{pct.toFixed(1)}%</span>
                  </div>
                );
              })}
            </div>
            {modwtView === "3d" && modwtSurfaceScene ? (
              <Stage3DBox
                key="modwt-3d"
                scene={modwtSurfaceScene}
                theme={props.theme}
                height={230}
                ariaLabel="3D MODWT wavelet time-scale ridge surface"
              />
            ) : (
              <SvgLinePlot
                key="modwt-2d"
                x={lab.modwt.t.map((v, i) => i)}
                xLabel="Sample index (causal window)"
                yLabel="Detail amplitude"
                theme={props.theme}
                height={150}
                lines={[
                  { label: "D1 (high freq)", color: "#f97316", vals: lab.modwt.d1 ?? [] },
                  { label: "D3 (swing)", color: "#34d399", vals: lab.modwt.d3 ?? [] },
                  { label: "D4 (cycle)", color: "#06b6d4", vals: lab.modwt.d4 ?? [] },
                ]}
              />
            )}
          </section>

          <section class="card">
            <div class="card-head">
              <h2>Welch PSD, Spectral Entropy &amp; CUSUM</h2>
              <span class="sub">
                H_spec {lab.spectrum.latest_entropy != null ? lab.spectrum.latest_entropy.toFixed(3) : "–"} · SNR{" "}
                {lab.spectrum.latest_snr_db != null ? `${lab.spectrum.latest_snr_db.toFixed(1)} dB` : "–"} · alarms{" "}
                {lab.spectrum.cusum_alarms.length}
              </span>
            </div>
            {(lab.spectrum.psd_freq?.length ?? 0) > 2 && (lab.spectrum.psd_db?.length ?? 0) > 2 && (
              <SvgLinePlot
                x={lab.spectrum.psd_freq}
                xLabel="Normalized frequency (cycles / bar)"
                yLabel="Welch PSD (dB)"
                theme={props.theme}
                height={130}
                lines={[{ label: "Welch PSD (dB)", color: "#38bdf8", vals: lab.spectrum.psd_db ?? [] }]}
              />
            )}
            <SvgLinePlot
              x={lab.spectrum.t.map((v, i) => i)}
              xLabel="Sample index (causal window)"
              yLabel="CUSUM S+/S− (h=4.0)"
              theme={props.theme}
              height={135}
              hLine={lab.spectrum.cusum_threshold ?? 4.0}
              hLineLabel={`h = ${(lab.spectrum.cusum_threshold ?? 4.0).toFixed(1)}`}
              lines={[
                { label: "S+ (up break)", color: "#34d399", vals: lab.spectrum.cusum_pos ?? [] },
                { label: "S− (down break)", color: "#ef4444", vals: lab.spectrum.cusum_neg ?? [] },
              ]}
            />
            <SvgLinePlot
              x={lab.spectrum.t.map((v, i) => i)}
              xLabel="Sample index (rolling Welch)"
              yLabel="Entropy H_spec [0,1]"
              theme={props.theme}
              height={118}
              hLine={0.88}
              hLineLabel="noisy > 0.88"
              lines={[{ label: "H_spec (noise→1)", color: "#a78bfa", vals: lab.spectrum.rolling_entropy ?? [] }]}
            />
          </section>

          <section class="card">
            <div class="card-head">
              <div>
                <h2>Mantegna MST &amp; Graph-Laplacian Residuals</h2>
                <span class="sub">
                  Fiedler λ₂ = {graph ? graph.fiedler_lambda2.toFixed(4) : "–"} · n = {graph?.n_obs ?? 0}d
                </span>
              </div>
              <div class="seg" role="tablist" aria-label="MST graph mode">
                <button type="button" class={mstView === "2d" ? "on" : ""} onClick={() => setMstView("2d")}>
                  2D MST
                </button>
                <button type="button" class={mstView === "3d" ? "on" : ""} onClick={() => setMstView("3d")}>
                  3D Potential
                </button>
              </div>
            </div>
            {graph && graph.nodes.length >= 2 ? (
              <>
                {mstView === "3d" && mst3dScene ? (
                  <Stage3DBox
                    key="mst-3d"
                    scene={mst3dScene}
                    theme={props.theme}
                    height={275}
                    ariaLabel="3D Mantegna MST Laplacian potential graph"
                    onPick={(id) => setSelectedNode(id)}
                  />
                ) : (
                <div key="mst-2d" class="dsp-svg-wrap">
                  <svg viewBox="0 0 520 290" class="dsp-svg" role="img" aria-label="Mantegna MST correlation graph">
                    {graph.edges.map((e, idx) => {
                      const a = nodePos[e.source];
                      const b = nodePos[e.target];
                      if (!a || !b) return null;
                      return (
                        <line
                          key={idx}
                          x1={a.x}
                          y1={a.y}
                          x2={b.x}
                          y2={b.y}
                          stroke={c.axis}
                          stroke-width={Math.max(1, Math.min(3.2, 1 + e.weight * 2))}
                          stroke-opacity="0.7"
                        />
                      );
                    })}
                    {graph.nodes.map((n) => {
                      const p = nodePos[n.id];
                      if (!p) return null;
                      const isSel = activeNode?.id === n.id;
                      return (
                        <g
                          key={n.id}
                          style={{ cursor: "pointer" }}
                          onClick={() => setSelectedNode(n.id)}
                        >
                          <circle
                            cx={p.x}
                            cy={p.y}
                            r={isSel ? 17 : 13}
                            fill={residualColor(n.laplacian_residual)}
                            stroke={isSel ? c.ink : c.surface}
                            stroke-width={isSel ? 2.5 : 1.5}
                          />
                          <text
                            x={p.x}
                            y={p.y + 26}
                            text-anchor="middle"
                            fill={c.ink}
                            font-size="10"
                            font-weight={isSel ? "700" : "500"}
                          >
                            {n.id}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
                )}
                {activeNode && (
                  <div class="dsp-node-detail">
                    <b>{activeNode.id}</b> · Kalman v_z <code>{activeNode.signal.toFixed(2)}</code> · Laplacian resid{" "}
                    <code>{activeNode.laplacian_residual.toFixed(2)}</code> · Smoothed{" "}
                    <code>{activeNode.smoothed_signal.toFixed(2)}</code>
                  </div>
                )}
              </>
            ) : (
              <div class="empty">Needs at least 3 synchronized asset series for MST graph.</div>
            )}
          </section>

          <section class="card">
            <div class="card-head">
              <h2>Marchenko–Pastur RMT Eigenvalue Denoising</h2>
              <span class="sub">
                {graph?.rmt
                  ? `λ+ = ${graph.rmt.lambda_plus.toFixed(2)} · denoised ${(graph.rmt.denoised_pct * 100).toFixed(0)}% · min_eig ${graph.rmt.min_eig.toExponential(1)}`
                  : "unavailable"}
              </span>
            </div>
            {graph?.rmt ? (
              <div class="dsp-rmt-wrap">
                <svg viewBox="0 0 520 200" class="dsp-svg" role="img" aria-label="Marchenko-Pastur eigenvalue spectrum">
                  {(() => {
                    const raw = graph.rmt.raw_eigs.map((v) => v ?? 0);
                    const den = graph.rmt.denoised_eigs.map((v) => v ?? 0);
                    const maxEig = Math.max(...raw, ...den, graph.rmt.lambda_plus, 1);
                    const pad = { l: 38, r: 12, t: 16, b: 26 };
                    const pw = 520 - pad.l - pad.r;
                    const ph = 200 - pad.t - pad.b;
                    const bw = pw / Math.max(raw.length, 1);
                    const lpY = pad.t + ph - (graph.rmt.lambda_plus / maxEig) * ph;
                    return (
                      <>
                        {[0, 0.5, 1].map((f) => {
                          const yy = pad.t + f * ph;
                          const yv = maxEig * (1 - f);
                          return (
                            <g key={f}>
                              <line x1={pad.l} y1={yy} x2={520 - pad.r} y2={yy} stroke={c.grid} stroke-width="1" />
                              <text x={pad.l - 5} y={yy + 3} text-anchor="end" fill={c.ink2} font-size="9">
                                {yv.toFixed(1)}
                              </text>
                            </g>
                          );
                        })}
                        <line x1={pad.l} y1={lpY} x2={520 - pad.r} y2={lpY} stroke="#ef4444" stroke-dasharray="4 3" />
                        <text x={520 - pad.r - 4} y={lpY - 4} text-anchor="end" fill="#ef4444" font-size="10">
                          λ+ = {graph.rmt.lambda_plus.toFixed(2)} (MP bulk edge)
                        </text>
                        {raw.map((rv, i) => {
                          const dv = den[i] ?? 0;
                          const rh = (rv / maxEig) * ph;
                          const dh = (dv / maxEig) * ph;
                          const x0 = pad.l + i * bw + 2;
                          return (
                            <g key={i}>
                              <rect x={x0} y={pad.t + ph - rh} width={Math.max(2, bw * 0.4)} height={rh} fill="#94a3b8" />
                              <rect
                                x={x0 + Math.max(2, bw * 0.42)}
                                y={pad.t + ph - dh}
                                width={Math.max(2, bw * 0.4)}
                                height={dh}
                                fill="#06b6d4"
                              />
                            </g>
                          );
                        })}
                        <text x={pad.l + pw / 2} y={194} text-anchor="middle" fill={c.ink2} font-size="10">
                          Eigenvalue rank k (signal: {graph.rmt.n_signal_eigs} · noise shrunk: {graph.rmt.n_noise_eigs})
                        </text>
                      </>
                    );
                  })()}
                </svg>
                <div class="dsp-legend">
                  <span class="dsp-leg-item">
                    <span class="swatch" style={{ background: "#94a3b8" }} /> Raw sample λ
                  </span>
                  <span class="dsp-leg-item">
                    <span class="swatch" style={{ background: "#06b6d4" }} /> RMT denoised λ̃
                  </span>
                </div>
              </div>
            ) : (
              <div class="empty">RMT spectrum unavailable.</div>
            )}
          </section>
        </>
      )}
    </main>
  );
}
