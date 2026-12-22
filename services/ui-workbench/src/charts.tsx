import { useEffect, useRef } from "preact/hooks";
import uPlot from "uplot";
import "uplot/dist/uPlot.min.css";
import * as echarts from "echarts/core";
import { HeatmapChart } from "echarts/charts";
import { GridComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import type { Correlations, DspIndexSeries, Series } from "./api";
import { chrome, divergingStops, seriesColor, type Theme } from "./theme";

echarts.use([HeatmapChart, GridComponent, TooltipComponent, VisualMapComponent, CanvasRenderer]);

const SYNC_KEY = "qsp-curves";
const OOS_CUTOFF_SEC = Date.UTC(2026, 2, 31) / 1000;
const pct = (v: number | null | undefined, d = 1) => (v == null || !isFinite(v) ? "–" : `${(v * 100).toFixed(d)}%`);
const mult = (v: number | null | undefined) => (v == null || !isFinite(v) ? "–" : `${v.toFixed(2)}×`);

function useSize(ref: { current: HTMLElement | null }, onResize: (w: number) => void) {
  useEffect(() => {
    if (!ref.current) return;
    let raf = 0;
    const ro = new ResizeObserver(([entry]) => {
      const w = Math.floor(entry.contentRect.width);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (w > 0) onResize(w);
      });
    });
    ro.observe(ref.current);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
    };
  }, [ref.current]);
}

type CurveKind = "equity" | "drawdown";

/** Slice benchmark indices to the visible window and re-base equity to 1.0 at first point. */
export function rebaseBenchmarkSeries(
  indices: DspIndexSeries[],
  selectedIds: string[],
  windowStartSec?: number | null,
  windowEndSec?: number | null,
): Series[] {
  const picked = new Set(selectedIds);
  const out: Series[] = [];
  for (const idx of indices) {
    if (!picked.has(idx.id) || !idx.t.length) continue;
    const tOut: number[] = [];
    const vRaw: number[] = [];
    for (let i = 0; i < idx.t.length; i++) {
      const ts = idx.t[i];
      const val = idx.v[i];
      if (val == null || !Number.isFinite(val) || val <= 0) continue;
      if (windowStartSec != null && ts < windowStartSec) continue;
      if (windowEndSec != null && ts > windowEndSec) continue;
      tOut.push(ts);
      vRaw.push(val);
    }
    if (tOut.length < 2) continue;
    const base = vRaw[0];
    const eq = vRaw.map((v) => v / base);
    let peak = eq[0];
    const dd = eq.map((v) => {
      if (v > peak) peak = v;
      return peak > 0 ? v / peak - 1 : 0;
    });
    out.push({
      module_id: `bench:${idx.id}`,
      label: idx.label,
      color: idx.color,
      data_mode: "benchmark",
      points_raw: idx.n,
      equity: { t: tOut, v: eq },
      drawdown: { t: tOut, v: dd },
    });
  }
  return out;
}

/** One uPlot instance. Equity and drawdown share the cursor (sync key) – two charts, never two y-axes. */
function Curve(props: { series: Series[]; overlays?: Series[]; kind: CurveKind; log: boolean; theme: Theme; height: number }) {
  const host = useRef<HTMLDivElement>(null);
  const plot = useRef<uPlot | null>(null);
  const { series, kind, log, theme, height } = props;
  const overlays = props.overlays ?? [];
  const combined = [...series, ...overlays];
  const nMain = series.length;

  const mainT = series[0]?.[kind]?.t ?? [];
  const xKey = mainT.length ? `${mainT[0]}:${mainT[mainT.length - 1]}` : "";
  const shape = `${combined.map((s) => s.module_id).join("|")}:${nMain}:${log}:${theme}:${kind}:${xKey}`;

  useEffect(() => {
    if (!host.current) return;
    const c = chrome(theme);
    const tables = combined.map((s) => [s[kind].t, s[kind].v] as uPlot.AlignedData);
    const data = tables.length ? uPlot.join(tables) : ([[]] as unknown as uPlot.AlignedData);
    const fmt = kind === "equity" ? mult : (v: number | null) => pct(v, 1);
    const opts: uPlot.Options = {
      width: host.current.clientWidth || 800,
      height,
      padding: [8, 12, 0, 4],
      cursor: { sync: { key: SYNC_KEY, setSeries: true }, points: { size: 8 }, focus: { prox: 24 } },
      focus: { alpha: 0.35 },
      legend: { show: true, live: true },
      hooks: {
        draw: [
          (u) => {
            const xMin = u.scales.x?.min;
            const xMax = u.scales.x?.max;
            if (xMin == null || xMax == null || OOS_CUTOFF_SEC < xMin || OOS_CUTOFF_SEC > xMax) return;
            const px = Math.round(u.valToPos(OOS_CUTOFF_SEC, "x", true));
            const { top, height: bh } = u.bbox;
            const ctx = u.ctx;
            ctx.save();
            ctx.strokeStyle = theme === "dark" ? "rgba(251, 191, 36, 0.72)" : "rgba(180, 83, 9, 0.72)";
            ctx.lineWidth = 1.25;
            ctx.setLineDash([5, 4]);
            ctx.beginPath();
            ctx.moveTo(px, top);
            ctx.lineTo(px, top + bh);
            ctx.stroke();
            ctx.setLineDash([]);
            if (kind === "equity") {
              ctx.font = "600 10px system-ui, -apple-system, sans-serif";
              ctx.fillStyle = theme === "dark" ? "#fbbf24" : "#b45309";
              ctx.textAlign = px > u.bbox.left + u.bbox.width * 0.72 ? "right" : "left";
              ctx.fillText("Frozen OOS 2026-03-31", px + (ctx.textAlign === "right" ? -5 : 5), top + 12);
            }
            ctx.restore();
          },
        ],
      },
      scales: {
        x: { time: true },
        y: kind === "equity" && log ? { distr: 3, log: 10 } : { auto: true },
      },
      axes: [
        { stroke: c.ink2, grid: { stroke: c.grid, width: 1 }, ticks: { stroke: c.axis, width: 1 } },
        {
          stroke: c.ink2,
          size: 60,
          grid: { stroke: c.grid, width: 1 },
          ticks: { stroke: c.axis, width: 1 },
          // uPlot hands `null` for log-scale ticks it filters out – those must render as empty labels
          values: (_u, vals) =>
            vals.map((v) =>
              v == null
                ? ""
                : kind === "equity"
                  ? `${v < 0.01 ? v.toFixed(4) : v < 2 ? v.toFixed(2) : v.toFixed(1)}×`
                  : pct(v, 0),
            ),
        },
      ],
      series: [
        { label: "Date", value: (_u, v) => (v == null ? "–" : new Date(v * 1000).toISOString().slice(0, 10)) },
        ...combined.map((s, idx) => {
          const isOverlay = idx >= nMain;
          const color = isOverlay ? (s.color ?? "#94a3b8") : seriesColor(s.module_id, s.color, theme);
          return {
            label: isOverlay ? `${s.label} (idx)` : s.label,
            stroke: color,
            width: isOverlay ? 1.6 : 2,
            dash: isOverlay ? [6, 4] : undefined,
            spanGaps: true,
            fill: kind === "drawdown" && !isOverlay ? `${color}24` : undefined,
            points: { show: false },
            value: (_u: uPlot, v: number | null) => fmt(v),
          } as uPlot.Series;
        }),
      ],
    };
    plot.current?.destroy();
    plot.current = new uPlot(opts, data, host.current);
    return () => {
      plot.current?.destroy();
      plot.current = null;
    };
  }, [shape]);

  // data-only updates (sliders) keep the instance: no flicker, no layout jump
  useEffect(() => {
    if (!plot.current) return;
    const tables = combined.map((s) => [s[kind].t, s[kind].v] as uPlot.AlignedData);
    if (tables.length) plot.current.setData(uPlot.join(tables), true);
  }, [series, props.overlays]);

  useSize(host, (w) => plot.current?.setSize({ width: w, height }));
  return <div ref={host} class="curve" />;
}

export function EquityAndDrawdown(props: { series: Series[]; overlays?: Series[]; log: boolean; theme: Theme }) {
  return (
    <div class="curves">
      <div class="chart-title">Equity (net of costs, growth of 1)</div>
      <Curve series={props.series} overlays={props.overlays} kind="equity" log={props.log} theme={props.theme} height={300} />
      <div class="chart-title">Underwater drawdown</div>
      <Curve series={props.series} overlays={props.overlays} kind="drawdown" log={false} theme={props.theme} height={150} />
    </div>
  );
}

export function CorrelationHeatmap(props: { data: Correlations; labels: Record<string, string>; theme: Theme }) {
  const host = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const { data, labels, theme } = props;

  useEffect(() => {
    if (!host.current) return;
    chart.current?.dispose();
    chart.current = echarts.init(host.current, undefined, { renderer: "canvas" });
    return () => chart.current?.dispose();
  }, [theme]);

  useEffect(() => {
    const c = chrome(theme);
    const names = data.modules.map((m) => labels[m] ?? m);
    // the diagonal (ρ = 1 by definition) carries no information: muted series, outside the colour scale
    const cells: [number, number, number | null][] = [];
    const diag: [number, number, number][] = [];
    data.matrix.forEach((row, i) =>
      row.forEach((v, j) => (i === j ? diag.push([j, i, 1]) : cells.push([j, i, v == null ? null : +v.toFixed(2)]))),
    );
    const shortNames = names.map((nm) => (nm.length > 14 ? `${nm.slice(0, 13)}…` : nm));
    const dense = names.length > 6;
    chart.current?.setOption(
      {
        backgroundColor: "transparent",
        textStyle: { fontFamily: "system-ui, -apple-system, Segoe UI, sans-serif", color: c.ink2 },
        tooltip: {
          confine: true,
          formatter: (p: any) => `${names[p.value[1]]} × ${names[p.value[0]]}<br/><b>ρ = ${p.value[2] == null ? "–" : Number(p.value[2]).toFixed(2)}</b>`,
        },
        grid: { left: dense ? 128 : 150, right: 16, top: 8, bottom: dense ? 92 : 62 },
        xAxis: {
          type: "category",
          data: shortNames,
          axisLine: { lineStyle: { color: c.axis } },
          axisLabel: {
            color: c.ink2,
            interval: 0,
            rotate: names.length > 4 ? 32 : 0,
            fontSize: dense ? 9.5 : 10.5,
            width: 96,
            overflow: "truncate",
          },
        },
        yAxis: {
          type: "category",
          data: shortNames,
          axisLine: { lineStyle: { color: c.axis } },
          axisLabel: { color: c.ink2, interval: 0, fontSize: dense ? 9.5 : 10.5, width: 120, overflow: "truncate" },
        },
        visualMap: {
          min: -1, max: 1, calculable: false, orient: "horizontal", left: "center", bottom: 0, itemHeight: 120,
          seriesIndex: 0, text: ["+1", "−1"], textGap: 8,
          inRange: { color: divergingStops(theme) }, textStyle: { color: c.ink2 },
        },
        series: [{
          type: "heatmap", data: cells,
          label: {
            show: true,
            fontSize: dense ? 9 : 10.5,
            color: c.ink,
            formatter: (p: any) => {
              const v = p.value[2];
              if (v == null || !Number.isFinite(v)) return "";
              return dense ? Number(v).toFixed(2).replace(/^(-?)0\./, "$1.") : Number(v).toFixed(2);
            },
          },
          itemStyle: { borderColor: c.surface, borderWidth: dense ? 1 : 2 },
        }, {
          type: "heatmap", data: diag, silent: true,
          label: { show: true, fontSize: dense ? 9 : 10.5, color: c.ink2, formatter: "–" },
          itemStyle: { color: c.mid, borderColor: c.surface, borderWidth: dense ? 1 : 2 },
        }],
      },
      true,
    );
  }, [data, labels, theme]);

  useSize(host, () => chart.current?.resize());
  return <div ref={host} class="heatmap" role="img" aria-label="Correlation matrix of daily strategy returns" />;
}
