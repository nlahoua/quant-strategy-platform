// Lazy-loaded Market Intelligence Terminal (M10, Gate G10).
// Four causally synchronized views powered by @preact/signals, TradingView Lightweight Charts (Apache-2.0),
// and ECharts nested Sector/Portfolio Treemap. Keeps main index bundle well below 260 KiB gzip.

import { signal } from "@preact/signals";
import * as echarts from "echarts/core";
import { TreemapChart } from "echarts/charts";
import { TooltipComponent } from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
import {
  CandlestickSeries,
  createChart,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  LineSeries,
  LineStyle,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import { useCallback, useEffect, useMemo, useRef, useState } from "preact/hooks";
import {
  api,
  type MarketCandlesResponse,
  type MarketFlowResponse,
  type MarketFlowRow,
  type MarketNewsItem,
  type MarketNewsResponse,
  type MarketTreemapResponse,
  type PlatformContext,
  type PlatformState,
} from "./api";
import type { StageHandle, StageHover, StageScene } from "./stage3d";
import type { Theme } from "./theme";

echarts.use([TreemapChart, TooltipComponent, CanvasRenderer]);

// ---- Shared reactive store across all 4 views (PLAN.md §3.16) ----------------------------------------

export type TerminalInterval = "1m" | "5m" | "15m" | "1h" | "1D";
export type TerminalChartView = "candles" | "line" | "table";
export type TerminalRankMode = "flow_notional" | "gainers" | "losers";
export type TerminalFlowWindow = "15m" | "1h" | "1d" | "5d";
export type TerminalSizeMode = "market_cap" | "flow_notional" | "portfolio_eur";

export const activeTicker = signal<string>("MSFT");
export const terminalAsOf = signal<string>("");
export const activeInterval = signal<TerminalInterval>("5m");
export const chartViewMode = signal<TerminalChartView>("candles");
export const rankMode = signal<TerminalRankMode>("flow_notional");
export const flowWindow = signal<TerminalFlowWindow>("1d");
export const newsSearch = signal<string>("");
export const newsTopics = signal<string[]>([]);
export const portfolioOnly = signal<boolean>(false);
export const newsTickerOnly = signal<boolean>(false);
export const slightThreshold = signal<number>(0.2);
export const strongThreshold = signal<number>(0.6);
export const treemapSizeMode = signal<TerminalSizeMode>("market_cap");
export const intradayScrubberTs = signal<string | null>(null);
export const selectedNewsId = signal<string | null>(null);
export const isPlayingScrubber = signal<boolean>(false);

const TOPICS = ["Earnings", "Guidance", "Macro", "Crypto"] as const;

// ---- Pure helper functions (unit-tested in terminal.test.ts) ------------------------------------------

export function formatNullableCount(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return Math.round(value).toLocaleString("en-US");
}

export function formatNullableSharePct(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export function clampScrubberTs(candidateIso: string | null, asOfIso: string): string {
  if (!candidateIso) return asOfIso;
  const candMs = Date.parse(candidateIso);
  const asOfMs = Date.parse(asOfIso);
  if (!Number.isFinite(candMs) || !Number.isFinite(asOfMs)) return asOfIso;
  return candMs > asOfMs ? asOfIso : new Date(candMs).toISOString();
}

export function sentimentMeta(
  score: number,
  slight = 0.2,
  strong = 0.6,
): { label: string; icon: string; cls: "bull" | "sbull" | "neut" | "sbear" | "bear" } {
  if (score >= strong) return { label: "Bullish", icon: "▲", cls: "bull" };
  if (score >= slight) return { label: "Slightly Bullish", icon: "↗", cls: "sbull" };
  if (score <= -strong) return { label: "Bearish", icon: "▼", cls: "bear" };
  if (score <= -slight) return { label: "Slightly Bearish", icon: "↘", cls: "sbear" };
  return { label: "Neutral", icon: "●", cls: "neut" };
}

export function methodBadgeMeta(method: string): { label: string; icon: string; cls: string } {
  switch (method) {
    case "measured":
      return { label: "Measured", icon: "✓", cls: "m-measured" };
    case "estimated":
      return { label: "Estimated (BVC)", icon: "≈", cls: "m-estimated" };
    case "options_premium":
      return { label: "Options", icon: "◆", cls: "m-options" };
    case "portfolio_holding":
      return { label: "Holding", icon: "◈", cls: "m-simulated" };
    case "simulated":
    default:
      return { label: "Simulated", icon: "⚙", cls: "m-simulated" };
  }
}

export function returnColor(retPct: number, theme: Theme): string {
  const clamped = Math.max(-0.04, Math.min(0.04, retPct));
  const t = Math.abs(clamped) / 0.04;
  if (t < 0.04) return theme === "dark" ? "#2e3440" : "#e5e7eb";
  if (clamped > 0) {
    const r = Math.round(theme === "dark" ? 26 + (12 - 26) * t : 210 + (16 - 210) * t);
    const g = Math.round(theme === "dark" ? 68 + (152 - 68) * t : 235 + (148 - 235) * t);
    const b = Math.round(theme === "dark" ? 45 + (74 - 45) * t : 215 + (68 - 215) * t);
    return `rgb(${r},${g},${b})`;
  }
  const r = Math.round(theme === "dark" ? 82 + (204 - 82) * t : 244 + (204 - 244) * t);
  const g = Math.round(theme === "dark" ? 38 + (52 - 38) * t : 214 + (54 - 214) * t);
  const b = Math.round(theme === "dark" ? 42 + (58 - 42) * t : 214 + (58 - 214) * t);
  return `rgb(${r},${g},${b})`;
}

export function tileUsesDarkText(color: string): boolean {
  let r = 0;
  let g = 0;
  let b = 0;
  const hex = /^#([0-9a-f]{6})$/i.exec(color.trim());
  const rgb = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/i.exec(color.trim());
  if (hex) {
    const n = parseInt(hex[1], 16);
    r = (n >> 16) & 255;
    g = (n >> 8) & 255;
    b = n & 255;
  } else if (rgb) {
    r = Number(rgb[1]);
    g = Number(rgb[2]);
    b = Number(rgb[3]);
  } else {
    return false;
  }
  const lin = (c: number) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  };
  const luminance = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  return luminance > 0.34;
}

function fmtNotional(v: number): string {
  if (!Number.isFinite(v)) return "–";
  if (Math.abs(v) >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(1)}k`;
  return v.toFixed(0);
}

function fmtUtcShort(iso: string | null | undefined): string {
  if (!iso) return "–";
  return iso.replace("T", " ").slice(0, 16) + "Z";
}

function fmtIsoForInput(iso: string): string {
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "2026-11-30T21:00";
  return d.toISOString().slice(0, 16);
}

// ---- Candlestick / Line Lightweight Charts Panel ------------------------------------------------------

function PriceChartPanel(props: {
  data: MarketCandlesResponse | null;
  theme: Theme;
  ticker: string;
  interval: TerminalInterval;
  view: TerminalChartView;
  highlightNewsId: string | null;
  onIntervalChange: (iv: TerminalInterval) => void;
  onViewChange: (v: TerminalChartView) => void;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | ISeriesApi<"Line"> | null>(null);
  const markersPluginRef = useRef<ReturnType<typeof createSeriesMarkers<Time>> | null>(null);
  const [hoverHud, setHoverHud] = useState<{ o: number; h: number; l: number; c: number; v: number; t: string } | null>(null);
  const barsByTimeRef = useRef<Map<number, { open: number; high: number; low: number; close: number; volume: number; event_time: string }>>(new Map());

  useEffect(() => {
    if (props.view === "table" || !hostRef.current) return;
    const isDark = props.theme === "dark";
    const chart = createChart(hostRef.current, {
      height: 300,
      localization: { locale: "en-US" },
      layout: {
        background: { color: "transparent" },
        textColor: isDark ? "#c8cdd4" : "#374151",
        fontFamily: "system-ui, -apple-system, sans-serif",
        fontSize: 11,
      },
      grid: {
        vertLines: { color: isDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)" },
        horzLines: { color: isDark ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)" },
      },
      rightPriceScale: { borderColor: isDark ? "#303030" : "#e5e7eb" },
      timeScale: { borderColor: isDark ? "#303030" : "#e5e7eb", timeVisible: true, secondsVisible: false, rightOffset: 6 },
      crosshair: { mode: 1 },
    });
    chartRef.current = chart;
    const onCross = (param: any) => {
      if (!param?.time || typeof param.time !== "number") {
        setHoverHud(null);
        return;
      }
      const b = barsByTimeRef.current.get(param.time);
      if (b) setHoverHud({ o: b.open, h: b.high, l: b.low, c: b.close, v: b.volume, t: fmtUtcShort(b.event_time) });
    };
    chart.subscribeCrosshairMove(onCross);
    let lastW = 0;
    let raf = 0;
    const ro = new ResizeObserver((entries) => {
      const w = Math.floor(entries[0]?.contentRect.width ?? 0);
      if (w <= 0 || w === lastW) return;
      lastW = w;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (chartRef.current === chart) chart.applyOptions({ width: w });
      });
    });
    ro.observe(hostRef.current);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      markersPluginRef.current = null;
      seriesRef.current = null;
      chart.remove();
      chartRef.current = null;
    };
  }, [props.theme, props.view]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || props.view === "table") return;
    if (seriesRef.current) {
      try {
        chart.removeSeries(seriesRef.current);
      } catch {
        /* already removed */
      }
      seriesRef.current = null;
      markersPluginRef.current = null;
    }
    const bars = props.data?.bars ?? [];
    const lookup = new Map<number, { open: number; high: number; low: number; close: number; volume: number; event_time: string }>();
    for (const b of bars) lookup.set(b.time, b);
    barsByTimeRef.current = lookup;
    setHoverHud(null);
    if (!bars.length) return;

    const series =
      props.view === "candles"
        ? chart.addSeries(CandlestickSeries, {
            upColor: "#16a34a",
            downColor: "#dc2626",
            borderVisible: false,
            wickUpColor: "#16a34a",
            wickDownColor: "#dc2626",
          })
        : chart.addSeries(LineSeries, {
            color: props.theme === "dark" ? "#38bdf8" : "#2563eb",
            lineWidth: 2,
          });
    seriesRef.current = series;

    if (props.view === "candles") {
      (series as ISeriesApi<"Candlestick">).setData(
        bars.map((b) => ({
          time: b.time as Time,
          open: b.open,
          high: b.high,
          low: b.low,
          close: b.close,
        })),
      );
    } else {
      (series as ISeriesApi<"Line">).setData(bars.map((b) => ({ time: b.time as Time, value: b.close })));
    }

    if (props.data?.reference_close != null && props.data.reference_close > 0) {
      series.createPriceLine({
        price: props.data.reference_close,
        color: props.theme === "dark" ? "#94a3b8" : "#64748b",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: false,
        title: "Ref",
      });
    }

    // Causal news catalyst & strategy signal markers mapped to the nearest bar <= marker time.
    // Aggregate multiple news items snapping to the same bar into one compact badge so markers never stack vertically.
    const markers: SeriesMarker<Time>[] = [];
    const barTimes = bars.map((b) => b.time);
    const snapToBar = (t: number): number | null => {
      let best: number | null = null;
      for (const bt of barTimes) {
        if (bt <= t) best = bt;
        else break;
      }
      return best ?? barTimes[0] ?? null;
    };
    const newsGroups = new Map<number, typeof props.data extends null ? never : NonNullable<typeof props.data>["news_markers"]>();
    for (const nm of props.data?.news_markers ?? []) {
      const snapped = snapToBar(nm.time);
      if (snapped == null) continue;
      const list = newsGroups.get(snapped) ?? [];
      list.push(nm);
      newsGroups.set(snapped, list);
    }
    for (const [snapped, group] of newsGroups.entries()) {
      const avgSent = group.reduce((acc, g) => acc + g.sentiment, 0) / group.length;
      const hasHi = group.some((g) => props.highlightNewsId === g.news_id);
      const lead = group[0];
      const text =
        group.length === 1
          ? hasHi ? `★ ${lead.sentiment_icon}` : lead.sentiment_icon
          : hasHi ? `★ ${group.length}` : `${avgSent >= 0.2 ? "▲" : avgSent <= -0.2 ? "▼" : "●"}×${group.length}`;
      markers.push({
        time: snapped as Time,
        position: avgSent >= 0 ? "belowBar" : "aboveBar",
        color: hasHi ? "#f59e0b" : avgSent >= 0.2 ? "#16a34a" : avgSent <= -0.2 ? "#dc2626" : "#64748b",
        shape: avgSent >= 0 ? "arrowUp" : "arrowDown",
        text,
      });
    }
    for (const sm of props.data?.signal_markers ?? []) {
      const snapped = snapToBar(sm.time);
      if (snapped == null || sm.side === "flat") continue;
      markers.push({
        time: snapped as Time,
        position: sm.side === "long" ? "belowBar" : "aboveBar",
        color: sm.side === "long" ? "#0ea5e9" : "#f97316",
        shape: "circle",
        text: sm.side === "long" ? "L" : "S",
      });
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time));
    if (markers.length) {
      markersPluginRef.current = createSeriesMarkers(series, markers);
    }
    chart.timeScale().fitContent();
  }, [props.data, props.view, props.theme, props.highlightNewsId]);

  const lastBar = props.data?.bars?.[props.data.bars.length - 1];
  const chg = props.data?.change_pct ?? 0;
  const priceCcy = props.ticker.endsWith(".DE") || props.ticker.endsWith(".AS") || props.ticker.endsWith(".PA") ? "EUR" : props.ticker.endsWith(".L") ? "GBP" : props.ticker.endsWith(".SW") ? "CHF" : "USD";
  const hud = hoverHud ?? (lastBar ? { o: lastBar.open, h: lastBar.high, l: lastBar.low, c: lastBar.close, v: lastBar.volume, t: fmtUtcShort(lastBar.event_time) } : null);

  return (
    <section class="card term-panel" aria-label="Intraday price and time chart">
      <div class="card-head">
        <div>
          <h2>
            {props.ticker}{" "}
            {lastBar && <span class="term-px">{lastBar.close.toFixed(2)} <span class="sub">{priceCcy}</span></span>}{" "}
            {props.data && (
              <span class={`term-chg ${chg >= 0 ? "up" : "down"}`} title="Change across visible chart window (may differ from Order-Flow table window)">
                {chg >= 0 ? "▲ +" : "▼ "}
                {(chg * 100).toFixed(2)}%
              </span>
            )}
          </h2>
          <span class="sub">
            {props.data?.source_capability ?? "market.intraday.ohlcv"} · {props.data?.bars.length ?? 0} bars ·{" "}
            {props.data?.news_markers.length ?? 0} news · {props.data?.signal_markers.length ?? 0} signals
          </span>
        </div>
        <div class="term-controls-inline">
          <div class="seg" role="tablist" aria-label="Chart interval">
            {(["1m", "5m", "15m", "1h", "1D"] as TerminalInterval[]).map((iv) => (
              <button
                key={iv}
                type="button"
                class={props.interval === iv ? "on" : ""}
                onClick={() => props.onIntervalChange(iv)}
              >
                {iv}
              </button>
            ))}
          </div>
          <div class="seg" role="tablist" aria-label="Chart display mode">
            {(["candles", "line", "table"] as TerminalChartView[]).map((vm) => (
              <button
                key={vm}
                type="button"
                class={props.view === vm ? "on" : ""}
                onClick={() => props.onViewChange(vm)}
              >
                {vm === "candles" ? "Candles" : vm === "line" ? "Line" : "Table"}
              </button>
            ))}
          </div>
        </div>
      </div>

      {props.view !== "table" && hud && (
        <div class="sub term-ohlc-hud" aria-label="OHLCV crosshair readout">
          <span><b>{hud.t}</b></span>
          <span>O <b>{hud.o.toFixed(2)}</b></span>
          <span>H <b>{hud.h.toFixed(2)}</b></span>
          <span>L <b>{hud.l.toFixed(2)}</b></span>
          <span>C <b>{hud.c.toFixed(2)}</b> {priceCcy}</span>
          <span>Vol <b>{fmtNotional(hud.v)}</b></span>
          <span title="Strategy markers (blue circle L = long, orange circle S = short) and news markers (arrow/dot × count)">
            · Markers: <b>L</b>/<b>S</b> signals · <b>▲/●/▼</b> news
          </span>
        </div>
      )}

      {props.view === "table" ? (
        <div key="px-table" class="table-wrap term-scroll">
          <table class="mini full">
            <thead>
              <tr>
                <th>Bar Close (UTC)</th>
                <th>Known (UTC)</th>
                <th class="n">Open</th>
                <th class="n">High</th>
                <th class="n">Low</th>
                <th class="n">Close</th>
                <th class="n">Volume</th>
              </tr>
            </thead>
            <tbody>
              {(props.data?.bars ?? [])
                .slice(-80)
                .reverse()
                .map((b) => (
                  <tr key={b.event_time}>
                    <td>{fmtUtcShort(b.event_time)}</td>
                    <td class="sub">{fmtUtcShort(b.knowledge_time)}</td>
                    <td class="n">{b.open.toFixed(2)}</td>
                    <td class="n">{b.high.toFixed(2)}</td>
                    <td class="n">{b.low.toFixed(2)}</td>
                    <td class="n"><b>{b.close.toFixed(2)}</b></td>
                    <td class="n">{fmtNotional(b.volume)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div key="px-canvas" ref={hostRef} class="term-chart-host" />
      )}

      <div class="term-attrib sub">
        Charts by{" "}
        <a href="https://www.tradingview.com/lightweight-charts/" target="_blank" rel="noopener noreferrer">
          TradingView Lightweight Charts
        </a>{" "}
        (Apache-2.0) · closed bars strictly <code>knowledge_time &le; as_of</code>
      </div>
    </section>
  );
}

// ---- ECharts Sector & Portfolio Treemap Panel ---------------------------------------------------------

function TreemapPanel(props: {
  data: MarketTreemapResponse | null;
  theme: Theme;
  ticker: string;
  sizeMode: TerminalSizeMode;
  asOf: string;
  intradayTs: string | null;
  playing: boolean;
  unlocked: boolean;
  onSizeMode: (m: TerminalSizeMode) => void;
  onPickTicker: (sym: string) => void;
  onScrub: (tsIso: string) => void;
  onTogglePlay: () => void;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const instRef = useRef<echarts.ECharts | null>(null);
  const canvas3dRef = useRef<HTMLCanvasElement>(null);
  const stage3dRef = useRef<StageHandle | null>(null);
  const [viewMode, setViewMode] = useState<"2d" | "3d" | "table">("2d");
  const [hover3d, setHover3d] = useState<StageHover | null>(null);

  const landscapeScene = useMemo<StageScene | null>(() => {
    const secs = props.data?.sectors ?? [];
    const flat = secs.flatMap((sec, si) =>
      sec.children.map((c) => ({ ...c, sector: sec.sector, sectorIdx: si })),
    );
    if (!flat.length) return null;
    const rows = 14;
    const cols = 14;
    const logVals = flat.map((f) => Math.log10(Math.max(1, f.size_value)));
    const lMin = Math.min(...logVals);
    const lMax = Math.max(...logVals);
    const lSpan = Math.max(1e-6, lMax - lMin);
    const nSec = Math.max(1, secs.length - 1);
    const items = flat.map((f, i) => {
      const colF = (f.sectorIdx / nSec) * (cols - 1);
      const retNorm = Math.max(-1, Math.min(1, f.return_pct / 0.04));
      const rowF = ((retNorm + 1) * 0.5) * (rows - 1);
      const amp = 0.25 + ((logVals[i] - lMin) / lSpan) * 0.95;
      return { f, rowF, colF, amp };
    });
    const grid: number[][] = Array.from({ length: rows }, (_, r) =>
      Array.from({ length: cols }, (_, c) => {
        let sum = -0.65;
        for (const it of items) {
          const d2 = (r - it.rowF) ** 2 + (c - it.colF) ** 2;
          sum += it.amp * Math.exp(-d2 / 5.0);
        }
        return Math.max(-1, Math.min(1, sum));
      }),
    );
    const topPins = [...items]
      .sort((a, b) => b.f.size_value - a.f.size_value)
      .slice(0, 12)
      .map((it) => {
        const ri = Math.round(it.rowF);
        const ci = Math.round(it.colF);
        const pctStr = `${it.f.return_pct >= 0 ? "+" : ""}${(it.f.return_pct * 100).toFixed(2)}%`;
        return {
          id: it.f.symbol,
          label: it.f.symbol,
          row: ri,
          col: ci,
          z: grid[ri][ci],
          color: returnColor(it.f.return_pct, props.theme),
          meta: `${pctStr} · ${it.f.sector} · ${it.f.method}`,
        };
      });
    return {
      kind: "surface",
      axes: ["Sector index", "Log size elevation", "Return tilt (−4% → +4%)"],
      rowLabels: ["-4%", "-2%", "0%", "+2%", "+4%"],
      grid,
      pins: topPins,
    };
  }, [props.data, props.theme]);

  useEffect(() => {
    if (viewMode !== "3d" || !landscapeScene || !canvas3dRef.current) {
      stage3dRef.current?.destroy();
      stage3dRef.current = null;
      setHover3d(null);
      return;
    }
    let alive = true;
    const reduced =
      typeof window !== "undefined" && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
    import("./stage3d").then((mod) => {
      if (!alive || !canvas3dRef.current) return;
      if (!stage3dRef.current) {
        stage3dRef.current = mod.mountStage(canvas3dRef.current, landscapeScene, {
          theme: props.theme,
          reducedMotion: reduced,
          onHover: (info) => setHover3d(info),
          onPick: (id) => props.onPickTicker(id),
        });
      } else {
        stage3dRef.current.setTheme(props.theme);
        stage3dRef.current.update(landscapeScene);
      }
    });
    return () => {
      alive = false;
    };
  }, [viewMode, landscapeScene, props.theme, props.onPickTicker]);

  useEffect(() => () => {
    stage3dRef.current?.destroy();
    stage3dRef.current = null;
  }, []);

  const [isCompact, setIsCompact] = useState<boolean>(() => typeof window !== "undefined" && window.innerWidth < 520);

  useEffect(() => {
    if (viewMode !== "2d" || !hostRef.current) return;
    const chart = echarts.init(hostRef.current);
    instRef.current = chart;
    setIsCompact((hostRef.current.clientWidth || window.innerWidth) < 460);
    chart.on("click", (params: any) => {
      const sym = params?.data?.symbol;
      if (typeof sym === "string" && sym) props.onPickTicker(sym);
    });
    let raf = 0;
    let disposed = false;
    const ro = new ResizeObserver(() => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => {
        if (!disposed) {
          setIsCompact(((hostRef.current?.clientWidth || window.innerWidth) < 460));
          chart.resize();
        }
      });
    });
    ro.observe(hostRef.current);
    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      chart.dispose();
      instRef.current = null;
    };
  }, [viewMode, props.onPickTicker]);

  useEffect(() => {
    const chart = instRef.current;
    if (!chart || viewMode !== "2d" || !props.data) return;
    const visibleSectors = props.data.sectors
      .map((sec) => ({
        ...sec,
        children: sec.children.filter((c) => props.sizeMode !== "portfolio_eur" || c.portfolio_eur > 0),
      }))
      .filter((sec) => sec.children.length > 0);
    const totalSz = Math.max(
      1,
      visibleSectors.reduce((acc, s) => acc + Math.max(0, s.size_value), 0),
    );
    const dark = props.theme === "dark";
    const effCompact = isCompact || (hostRef.current?.clientWidth ?? 600) < 460;
    const treeData = visibleSectors.map((sec) => {
      const secRet = `${sec.return_pct >= 0 ? "+" : ""}${(sec.return_pct * 100).toFixed(2)}%`;
      return {
        name: `${sec.sector}  ${secRet}`,
        sector_raw: sec.sector,
        value: sec.size_value,
        return_pct: sec.return_pct,
        children: sec.children.map((c) => {
          const share = c.size_value / totalSz;
          const pctStr = `${c.return_pct >= 0 ? "+" : ""}${(c.return_pct * 100).toFixed(2)}%`;
          const valStr = props.sizeMode === "portfolio_eur" ? `${c.portfolio_eur.toFixed(0)} €` : fmtNotional(c.size_value);
          const bg = returnColor(c.return_pct, props.theme);
          const darkInk = tileUsesDarkText(bg);
          const sK = darkInk ? "symD" : "sym";
          const rK = darkInk ? "retD" : "ret";
          const mK = darkInk ? "metaD" : "meta";
          const displayLabel = effCompact
            ? share >= 0.12
              ? `{${sK}|${c.symbol}}\n{${rK}|${pctStr}}\n{${mK}|${valStr}}`
              : share >= 0.075
                ? `{${sK}|${c.symbol}}\n{${rK}|${pctStr}}`
                : share >= 0.055
                  ? `{${sK}|${c.symbol}}`
                  : ""
            : share >= 0.065
              ? `{${sK}|${c.symbol}}\n{${rK}|${pctStr}}\n{${mK}|${valStr}}`
              : share >= 0.028
                ? `{${sK}|${c.symbol}}\n{${rK}|${pctStr}}`
                : share >= 0.02
                  ? `{${sK}|${c.symbol}}`
                  : "";
          return {
            name: c.symbol,
            displayLabel,
            symbol: c.symbol,
            sector_raw: sec.sector,
            value: c.size_value,
            return_pct: c.return_pct,
            flow_notional: c.flow_notional,
            portfolio_eur: c.portfolio_eur,
            method: c.method,
            upperLabel: { show: false },
            itemStyle: {
              color: bg,
              borderColor: c.symbol === props.ticker ? "#f59e0b" : dark ? "#0b1120" : "#ffffff",
              borderWidth: c.symbol === props.ticker ? 2.5 : 1,
            },
          };
        }),
      };
    });
    chart.clear();
    chart.setOption(
      {
        animation: false,
        animationDuration: 0,
        animationDurationUpdate: 0,
        tooltip: {
          confine: true,
          backgroundColor: dark ? "rgba(15,23,42,0.95)" : "rgba(255,255,255,0.96)",
          borderColor: dark ? "rgba(148,163,184,0.35)" : "rgba(100,116,139,0.35)",
          textStyle: { color: dark ? "#f1f5f9" : "#0f172a", fontSize: 12 },
          formatter: (p: any) => {
            const d = p.data || {};
            if (!d.symbol) {
              const sRet = Number.isFinite(d.return_pct)
                ? `${d.return_pct >= 0 ? "+" : ""}${(d.return_pct * 100).toFixed(2)}%`
                : "—";
              return `<b>${d.sector_raw ?? p.name}</b><br/>Weighted Return: ${sRet}`;
            }
            const pctStr = `${d.return_pct >= 0 ? "+" : ""}${(d.return_pct * 100).toFixed(2)}%`;
            return [
              `<b>${d.symbol}</b> · ${pctStr}`,
              `Sector: ${d.sector_raw ?? "Other"}`,
              `Method: ${d.method}`,
              `Flow Notional: ${fmtNotional(d.flow_notional)}`,
              `Portfolio: ${d.portfolio_eur > 0 ? `${d.portfolio_eur.toFixed(0)} EUR` : "—"}`,
            ].join("<br/>");
          },
        },
        series: [
          {
            type: "treemap",
            left: 1,
            right: 1,
            top: 1,
            bottom: 1,
            roam: false,
            nodeClick: false,
            breadcrumb: { show: false },
            visibleMin: 12,
            childrenVisibleMin: 8,
            label: {
              show: true,
              position: "inside",
              align: "center",
              verticalAlign: "middle",
              overflow: "truncate",
              ellipsis: "",
              formatter: (p: any) => p.data?.displayLabel ?? "",
              rich: {
                sym: {
                  fontSize: 11.5,
                  fontWeight: 700,
                  color: "#ffffff",
                  lineHeight: 15,
                  align: "center",
                  textShadowColor: "rgba(0,0,0,0.5)",
                  textShadowBlur: 2,
                },
                ret: {
                  fontSize: 10.5,
                  fontWeight: 600,
                  color: "rgba(255,255,255,0.92)",
                  lineHeight: 14,
                  align: "center",
                  textShadowColor: "rgba(0,0,0,0.45)",
                  textShadowBlur: 2,
                },
                meta: {
                  fontSize: 9.5,
                  fontWeight: 500,
                  color: "rgba(255,255,255,0.78)",
                  lineHeight: 12,
                  align: "center",
                },
                symD: {
                  fontSize: 11.5,
                  fontWeight: 700,
                  color: "#0f172a",
                  lineHeight: 15,
                  align: "center",
                },
                retD: {
                  fontSize: 10.5,
                  fontWeight: 600,
                  color: "#1e293b",
                  lineHeight: 14,
                  align: "center",
                },
                metaD: {
                  fontSize: 9.5,
                  fontWeight: 500,
                  color: "#334155",
                  lineHeight: 12,
                  align: "center",
                },
              },
            },
            labelLayout: (params: any) => {
              const rawText = String(params.text ?? "").trim();
              if (!rawText) return {};
              const rw = params.rect?.width ?? 0;
              const rh = params.rect?.height ?? 0;
              const lw = params.labelRect?.width ?? 0;
              const lh = params.labelRect?.height ?? 0;
              const lines = rawText
                .split("\n")
                .map((line) => line.replace(/\{[a-zA-Z]+\|([^}]*)\}/g, "$1").trim())
                .filter(Boolean);
              const symChars = lines[0]?.length ?? 0;
              const tooWide = lw > 0 ? lw > rw - 6 : symChars * 7.8 + 10 > rw;
              const tooTall = lh > 0 ? lh > rh - 6 : lines.length * 14 + 8 > rh;
              if (rw < 48 || rh < 28 || tooWide || tooTall) {
                return { x: -9999, y: -9999 };
              }
              return { hideOverlap: true };
            },
            levels: [
              {
                // Root container: transparent frame, zero blank top bar.
                itemStyle: { borderColor: "transparent", borderWidth: 0, gapWidth: 2 },
                upperLabel: { show: false },
              },
              {
                // Sector container: clean header strip with high-contrast text in both Dark & Light themes.
                itemStyle: {
                  color: dark ? "#162032" : "#e2e8f0",
                  borderColor: dark ? "#1e293b" : "#cbd5e1",
                  borderWidth: 2,
                  gapWidth: 2,
                },
                upperLabel: {
                  show: true,
                  height: 20,
                  padding: [0, 6],
                  color: dark ? "#f1f5f9" : "#0f172a",
                  backgroundColor: "transparent",
                  fontSize: 10.5,
                  fontWeight: 700,
                  overflow: "truncate",
                  ellipsis: "…",
                  formatter: (p: any) => String(p.name ?? p.data?.name ?? ""),
                },
              },
              {
                // Asset leaf tile.
                itemStyle: { borderWidth: 1, gapWidth: 1 },
                upperLabel: { show: false },
              },
            ],
            data: treeData,
          },
        ],
      },
      true,
    );
    chart.resize();
  }, [props.data, props.theme, props.ticker, props.sizeMode, viewMode, isCompact]);

  const minMs = props.data?.scrubber_bounds.min_ts ? Date.parse(props.data.scrubber_bounds.min_ts) : NaN;
  const maxMs = props.data?.scrubber_bounds.max_ts ? Date.parse(props.data.scrubber_bounds.max_ts) : NaN;
  const curMs = props.intradayTs ? Date.parse(props.intradayTs) : maxMs;
  const hasBounds = Number.isFinite(minMs) && Number.isFinite(maxMs) && maxMs > minMs;

  return (
    <section class="card term-panel" aria-label="Sector and portfolio market map">
      <div class="card-head">
        <div>
          <h2>
            Market Map{" "}
            {props.data?.is_private && (
              <span class="chip chip-private">🔒 private · local only</span>
            )}
          </h2>
          <span class="sub">
            size by {props.sizeMode === "market_cap" ? "Market Cap" : props.sizeMode === "flow_notional" ? "Flow Notional" : "Portfolio EUR"} ·
            color = % return (diverging)
          </span>
        </div>
        <div class="term-controls-inline">
          <div class="seg" role="tablist" aria-label="Treemap size mode">
            <button
              type="button"
              class={props.sizeMode === "market_cap" ? "on" : ""}
              onClick={() => props.onSizeMode("market_cap")}
            >
              Market Cap
            </button>
            <button
              type="button"
              class={props.sizeMode === "flow_notional" ? "on" : ""}
              onClick={() => props.onSizeMode("flow_notional")}
            >
              Order Flow
            </button>
            <button
              type="button"
              class={props.sizeMode === "portfolio_eur" ? "on" : ""}
              onClick={() => props.onSizeMode("portfolio_eur")}
            >
              My Portfolio EUR
            </button>
          </div>
          <div class="seg" role="tablist" aria-label="Market Map display mode">
            <button type="button" class={viewMode === "2d" ? "on" : ""} onClick={() => setViewMode("2d")}>
              2D Map
            </button>
            <button type="button" class={viewMode === "3d" ? "on" : ""} onClick={() => setViewMode("3d")}>
              3D Landscape
            </button>
            <button type="button" class={viewMode === "table" ? "on" : ""} onClick={() => setViewMode("table")}>
              Table
            </button>
          </div>
        </div>
      </div>

      {viewMode === "table" ? (
        <div key="tm-table" class="table-wrap term-scroll">
          <table class="mini full">
            <thead>
              <tr>
                <th>Sector</th>
                <th>Symbol</th>
                <th class="n">Return</th>
                <th class="n">Flow</th>
                <th class="n">Portfolio EUR</th>
              </tr>
            </thead>
            <tbody>
              {(props.data?.sectors ?? []).flatMap((sec) =>
                sec.children.map((c) => (
                  <tr key={c.symbol} class={c.symbol === props.ticker ? "pf-row-sel" : ""} onClick={() => props.onPickTicker(c.symbol)}>
                    <td>{sec.sector}</td>
                    <td><b>{c.symbol}</b></td>
                    <td class={`n ${c.return_pct >= 0 ? "up-txt" : "down-txt"}`}>
                      {c.return_pct >= 0 ? "+" : ""}
                      {(c.return_pct * 100).toFixed(2)}%
                    </td>
                    <td class="n">{fmtNotional(c.flow_notional)}</td>
                    <td class="n">{c.portfolio_eur > 0 ? c.portfolio_eur.toFixed(0) : "—"}</td>
                  </tr>
                )),
              )}
              {props.data && props.data.sectors.length === 0 && (
                <tr>
                  <td colSpan={5} class="sub">No holdings visible at as_of {fmtUtcShort(props.asOf)}.</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      ) : viewMode === "3d" ? (
        <div key="tm-3d" class="stage-wrap">
          {hover3d && (
            <div class="stage-hud" role="status">
              <b>{hover3d.title}</b>
              <span>{hover3d.subtitle}</span>
            </div>
          )}
          <canvas
            ref={canvas3dRef}
            class="stage-canvas term-treemap-host"
            aria-label="3D topographic market cap and return landscape"
          />
        </div>
      ) : (
        <div class="term-treemap-wrap" style={{ position: "relative" }}>
          <div key="tm-canvas" ref={hostRef} class="term-treemap-host" />
          {props.data && props.data.sectors.length === 0 && (
            <div class="empty term-treemap-empty" style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center" }}>
              No holdings visible at as_of {fmtUtcShort(props.asOf)}.
            </div>
          )}
        </div>
      )}

      <div class="term-treemap-legend">
        <span class="term-scale-bar">
          <span>−4%</span>
          <span class="term-scale-grad" aria-hidden="true" />
          <span>+4%</span>
        </span>
        <span>{props.data?.sectors.length ?? 0} sectors · hover tile for details · click to focus</span>
      </div>

      <div class="term-scrubber">
        <button type="button" class="ghost pf-mini-btn" onClick={props.onTogglePlay} disabled={!hasBounds}>
          {props.playing ? "⏸ Pause" : "▶ Play"}
        </button>
        <input
          type="range"
          aria-label="Intraday causal time scrubber"
          min={hasBounds ? 0 : 0}
          max={hasBounds ? 100 : 0}
          value={hasBounds && Number.isFinite(curMs) ? Math.round(((Math.min(maxMs, Math.max(minMs, curMs)) - minMs) / (maxMs - minMs)) * 100) : 100}
          disabled={!hasBounds}
          onInput={(e) => {
            if (!hasBounds) return;
            const frac = Number((e.target as HTMLInputElement).value) / 100;
            const targetIso = new Date(minMs + frac * (maxMs - minMs)).toISOString();
            props.onScrub(clampScrubberTs(targetIso, props.asOf));
          }}
        />
        <span class="sub term-ts">
          {fmtUtcShort(props.data?.intraday_ts ?? props.asOf)} &le; {fmtUtcShort(props.asOf)}
        </span>
      </div>
    </section>
  );
}

// ---- Main Terminal Component --------------------------------------------------------------------------

export default function MarketTerminal(props: {
  state: PlatformState | null;
  context: PlatformContext | null;
  theme: Theme;
  unlocked: boolean;
}) {
  const [flow, setFlow] = useState<MarketFlowResponse | null>(null);
  const [candles, setCandles] = useState<MarketCandlesResponse | null>(null);
  const [news, setNews] = useState<MarketNewsResponse | null>(null);
  const [treemap, setTreemap] = useState<MarketTreemapResponse | null>(null);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [portfolioId, setPortfolioId] = useState<string>("demo_main");
  const [availablePortfolios, setAvailablePortfolios] = useState<string[]>(["demo_main"]);

  const ticker = activeTicker.value;
  const rawAsOf = terminalAsOf.value;
  const contextAsOf = props.context?.as_of ?? props.context?.max_event_time ?? null;
  const asOf = rawAsOf || contextAsOf || "2026-11-30T21:00:00Z";
  const lastSnapRef = useRef<string | null>(null);
  const interval = activeInterval.value;
  const chartView = chartViewMode.value;
  const rMode = rankMode.value;
  const fWin = flowWindow.value;
  const qText = newsSearch.value;
  const topicsSel = newsTopics.value;
  const pOnly = portfolioOnly.value;
  const nTkOnly = newsTickerOnly.value;
  const slight = slightThreshold.value;
  const strong = strongThreshold.value;
  const sizeMode = treemapSizeMode.value;
  const intraTs = intradayScrubberTs.value;
  const hiNewsId = selectedNewsId.value;
  const playing = isPlayingScrubber.value;

  // Keep terminal as_of anchored to the active snapshot causal head on mount and across mode/snapshot switches.
  useEffect(() => {
    const snap = props.context?.snapshot_hash ?? null;
    if (!contextAsOf) return;
    if (!terminalAsOf.value || (snap && snap !== lastSnapRef.current)) {
      lastSnapRef.current = snap;
      terminalAsOf.value = contextAsOf;
      intradayScrubberTs.value = null;
    }
  }, [props.context?.snapshot_hash, contextAsOf]);

  // Discover available portfolios (private user_* portfolios only visible when admin operator unlocked).
  const asOfDay = asOf.slice(0, 10);
  useEffect(() => {
    api
      .portfolioMeta(`${asOfDay}T21:00:00Z`)
      .then((m) => {
        const avail = m.available_portfolios ?? ["demo_main"];
        setAvailablePortfolios(avail);
        if (!avail.includes(portfolioId)) setPortfolioId(avail[0] ?? "demo_main");
      })
      .catch(() => {
        setAvailablePortfolios(["demo_main"]);
      });
  }, [props.unlocked, asOfDay]);

  const activePid = props.unlocked ? portfolioId : "demo_main";
  const seqRef = useRef(0);
  const firstTermRef = useRef(true);

  // Synchronized 4-view causal fetch (0 ms initial mount, 35 ms debounced + abortable).
  useEffect(() => {
    const my = ++seqRef.current;
    const delay = firstTermRef.current ? 0 : 35;
    firstTermRef.current = false;
    const ctrl = new AbortController();
    const h = setTimeout(async () => {
      const t0 = performance.now();
      const clampedIntra = intraTs ? clampScrubberTs(intraTs, asOf) : null;
      const effectiveAsOf = clampedIntra ?? asOf;
      try {
        const [fRes, cRes, nRes, tRes] = await Promise.all([
          api.marketFlow(
            {
              asOf: effectiveAsOf,
              window: fWin,
              sort: rMode,
              portfolioOnly: pOnly,
              portfolioId: activePid,
            },
            ctrl.signal,
          ),
          api.marketCandles(
            {
              symbol: ticker,
              asOf: effectiveAsOf,
              interval,
              limit: 400,
              includeMarkers: true,
            },
            ctrl.signal,
          ),
          api.marketNews(
            {
              asOf: effectiveAsOf,
              symbol: nTkOnly ? ticker : undefined,
              q: qText,
              topics: topicsSel,
              portfolioOnly: pOnly,
              portfolioId: activePid,
              slightThreshold: slight,
              strongThreshold: strong,
              limit: 60,
            },
            ctrl.signal,
          ),
          api.marketTreemap(
            {
              asOf,
              intradayTs: clampedIntra,
              sizeMode,
              portfolioId: activePid,
            },
            ctrl.signal,
          ),
        ]);
        if (my !== seqRef.current) return;
        setFlow(fRes);
        setCandles(cRes);
        setNews(nRes);
        setTreemap(tRes);
        setLatencyMs(performance.now() - t0);
        setErr(null);
      } catch (e: any) {
        if (my !== seqRef.current || e?.name === "AbortError") return;
        setErr(e?.message ?? "Failed to load Market Intelligence feeds");
      }
    }, delay);
    return () => {
      clearTimeout(h);
      ctrl.abort();
    };
  }, [ticker, asOf, interval, rMode, fWin, qText, topicsSel.join(","), pOnly, nTkOnly, slight, strong, sizeMode, intraTs, activePid]);

  // Scrubber playback loop bounded strictly by <= as_of
  useEffect(() => {
    if (!playing || !treemap?.scrubber_bounds.min_ts || !treemap.scrubber_bounds.max_ts) return;
    const minMs = Date.parse(treemap.scrubber_bounds.min_ts);
    const maxMs = Date.parse(treemap.scrubber_bounds.max_ts);
    const stepMs = Math.max(60_000, Math.round((maxMs - minMs) / 24));
    const timer = setInterval(() => {
      const cur = intradayScrubberTs.value ? Date.parse(intradayScrubberTs.value) : minMs;
      const next = cur + stepMs;
      if (next >= maxMs) {
        intradayScrubberTs.value = clampScrubberTs(new Date(maxMs).toISOString(), asOf);
        isPlayingScrubber.value = false;
      } else {
        intradayScrubberTs.value = clampScrubberTs(new Date(next).toISOString(), asOf);
      }
    }, 450);
    return () => clearInterval(timer);
  }, [playing, treemap?.scrubber_bounds.min_ts, treemap?.scrubber_bounds.max_ts, asOf]);

  const pickTicker = useCallback((sym: string) => {
    activeTicker.value = sym;
  }, []);

  const toggleTopic = useCallback((topic: string) => {
    const cur = newsTopics.value;
    newsTopics.value = cur.includes(topic) ? cur.filter((x) => x !== topic) : [...cur, topic];
  }, []);

  const maxNotional = useMemo(
    () => Math.max(1, ...(flow?.rows ?? []).map((r) => Math.max(r.bullish_notional, r.bearish_notional))),
    [flow?.rows],
  );

  const flowMethodsBanner = useMemo(() => {
    const fm = props.context?.flow_methods ?? {};
    const entries = Object.entries(fm);
    if (!entries.length) return `mode [${props.context?.mode ?? props.state?.mode ?? "unknown"}]`;
    return entries.map(([k, v]) => `${k}: ${v}`).join(" · ");
  }, [props.context, props.state]);

  return (
    <div class="term-shell">
      {/* Causality & Context Strip */}
      <div class="card term-strip">
        <div class="term-strip-left">
          <label class="term-field">
            <span class="sub">Causal <code>as_of</code> (UTC)</span>
            <input
              type="datetime-local"
              value={fmtIsoForInput(asOf)}
              onChange={(e) => {
                const raw = (e.target as HTMLInputElement).value;
                if (!raw) return;
                const iso = `${raw}:59Z`;
                terminalAsOf.value = iso;
                intradayScrubberTs.value = null;
              }}
            />
          </label>
          <div class="term-presets" role="group" aria-label="Causality time-travel presets">
            {(props.context?.mode === "simulated" || (props.context?.max_event_time ?? "").startsWith("2026-11-30")) ? (
              <>
                <button
                  type="button"
                  class="ghost pf-mini-btn"
                  onClick={() => {
                    terminalAsOf.value = "2026-11-30T12:00:00Z";
                    intradayScrubberTs.value = null;
                    activeTicker.value = "MSFT";
                  }}
                >
                  Pre-Backdated 12:00Z
                </button>
                <button
                  type="button"
                  class="ghost pf-mini-btn"
                  onClick={() => {
                    terminalAsOf.value = "2026-11-30T17:00:00Z";
                    intradayScrubberTs.value = null;
                    activeTicker.value = "MSFT";
                  }}
                >
                  Post-Backdated 17:00Z
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  class="ghost pf-mini-btn"
                  onClick={() => {
                    const baseMs = Date.parse(contextAsOf ?? asOf);
                    if (Number.isFinite(baseMs)) {
                      terminalAsOf.value = new Date(baseMs - 24 * 3600_000).toISOString();
                      intradayScrubberTs.value = null;
                    }
                  }}
                >
                  −24h Causal
                </button>
                <button
                  type="button"
                  class="ghost pf-mini-btn"
                  onClick={() => {
                    const baseMs = Date.parse(contextAsOf ?? asOf);
                    if (Number.isFinite(baseMs)) {
                      isPlayingScrubber.value = false;
                      terminalAsOf.value = new Date(baseMs - 3600_000).toISOString();
                      intradayScrubberTs.value = null;
                    }
                  }}
                >
                  −1h Causal
                </button>
              </>
            )}
            <button
              type="button"
              class="ghost pf-mini-btn"
              onClick={() => {
                isPlayingScrubber.value = false;
                terminalAsOf.value = props.context?.as_of ?? props.context?.max_event_time ?? "2026-11-30T21:00:00Z";
                intradayScrubberTs.value = null;
              }}
            >
              Snapshot Close
            </button>
          </div>
        </div>
        <div class="term-strip-right">
          <span class="chip">Active: <b>{ticker}</b></span>
          <span class="sub" title="Active order-flow estimation method per asset class">
            Flow: {flowMethodsBanner}
          </span>
          {props.unlocked && availablePortfolios.length > 1 && (
            <select
              aria-label="Portfolio selection"
              value={activePid}
              onChange={(e) => setPortfolioId((e.target as HTMLSelectElement).value)}
            >
              {availablePortfolios.map((p) => (
                <option key={p} value={p}>
                  {p.startsWith("user_") ? `${p} (private · local)` : p}
                </option>
              ))}
            </select>
          )}
          <span class={`sub ${latencyMs != null && latencyMs < 300 ? "up-txt" : ""}`}>
            {latencyMs != null ? `${latencyMs.toFixed(0)} ms (4 views)` : "loading…"}
          </span>
        </div>
      </div>

      {err && <div class="banner">{err}</div>}

      {/* 2x2 Synchronized Causal Grid */}
      <div class="term-grid">
        {/* 1. Order-Flow & Gainers/Losers Ranking Table */}
        <section class="card term-panel" aria-label="Order flow and movers ranking table">
          <div class="card-head">
            <div>
              <h2>
                Order-Flow &amp; Movers{" "}
                {flow?.is_private && <span class="chip chip-private">🔒 private · local only</span>}
              </h2>
              <span class="sub">explicit method per row · unknown trade counts render as — (never 0)</span>
            </div>
            <div class="term-controls-inline">
              <div class="seg" role="tablist" aria-label="Ranking mode">
                <button
                  type="button"
                  class={rMode === "flow_notional" ? "on" : ""}
                  onClick={() => (rankMode.value = "flow_notional")}
                >
                  Order Flow
                </button>
                <button
                  type="button"
                  class={rMode === "gainers" ? "on" : ""}
                  onClick={() => (rankMode.value = "gainers")}
                >
                  Gainers
                </button>
                <button
                  type="button"
                  class={rMode === "losers" ? "on" : ""}
                  onClick={() => (rankMode.value = "losers")}
                >
                  Losers
                </button>
              </div>
              <select
                aria-label="Flow window"
                value={fWin}
                onChange={(e) => (flowWindow.value = (e.target as HTMLSelectElement).value as TerminalFlowWindow)}
              >
                <option value="15m">15m</option>
                <option value="1h">1h</option>
                <option value="1d">1d</option>
                <option value="5d">5d</option>
              </select>
            </div>
          </div>

          <div class="table-wrap term-scroll">
            <table class="mini full term-flow-table">
              <thead>
                <tr>
                  <th class="n">#</th>
                  <th>Ticker</th>
                  <th title="Bulk Volume Classification (BVC) for equities/ETFs, exchange-measured taker flow for crypto">Method</th>
                  <th title="Estimated/measured buyer-initiated vs seller-initiated notional volume">Bull / Bear</th>
                  <th class="n" title="Buy-notional share: Bull / (Bull + Bear)">Ratio</th>
                  <th class="n" title="Total volume; % below is share within asset class (equity, etf, or crypto)">Volume</th>
                  <th class="n" title="Trade count (— when unavailable from feed); % is share of known universe trades">Trades</th>
                  <th class="n" title={`Price return over selected ${fWin} window`}>Ret ({fWin})</th>
                </tr>
              </thead>
              <tbody>
                {(flow?.rows ?? []).map((r: MarketFlowRow, idx: number) => {
                  const mm = methodBadgeMeta(r.method);
                  const bullW = (r.bullish_notional / maxNotional) * 100;
                  const bearW = (r.bearish_notional / maxNotional) * 100;
                  return (
                    <tr
                      key={r.symbol}
                      class={r.symbol === ticker ? "pf-row-sel" : ""}
                      onClick={() => pickTicker(r.symbol)}
                    >
                      <td class="n sub">{idx + 1}</td>
                      <td>
                        <b>{r.symbol}</b>
                        <div class="sub">{r.asset_class}</div>
                      </td>
                      <td>
                        <span class={`term-method ${mm.cls}`}>
                          <span aria-hidden="true">{mm.icon}</span> {mm.label}
                        </span>
                      </td>
                      <td class="term-flow-bar-cell">
                        <div class="term-flow-bars" title={`Bull ${fmtNotional(r.bullish_notional)} / Bear ${fmtNotional(r.bearish_notional)}`}>
                          <div class="bar-bear-wrap"><div class="bar-bear" style={{ width: `${bearW}%` }} /></div>
                          <div class="bar-bull-wrap"><div class="bar-bull" style={{ width: `${bullW}%` }} /></div>
                        </div>
                        <div class="sub">{fmtNotional(r.total_notional)}</div>
                      </td>
                      <td class="n">{(r.flow_ratio * 100).toFixed(1)}%</td>
                      <td class="n">
                        <div>{fmtNotional(r.volume)}</div>
                        <div class="sub">{formatNullableSharePct(r.volume_share_pct)}</div>
                      </td>
                      <td class="n">
                        <div>{formatNullableCount(r.trade_count)}</div>
                        <div class="sub">{formatNullableSharePct(r.trade_share_pct)}</div>
                      </td>
                      <td class={`n ${r.return_pct >= 0 ? "up-txt" : "down-txt"}`}>
                        {r.return_pct >= 0 ? "+" : ""}
                        {(r.return_pct * 100).toFixed(2)}%
                      </td>
                    </tr>
                  );
                })}
                {!(flow?.rows ?? []).length && (
                  <tr>
                    <td colSpan={8} class="sub">No flow rows visible at as_of {fmtUtcShort(asOf)}.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        {/* 2. Intraday Candlestick / Line Chart */}
        <PriceChartPanel
          data={candles}
          theme={props.theme}
          ticker={ticker}
          interval={interval}
          view={chartView}
          highlightNewsId={hiNewsId}
          onIntervalChange={(iv) => (activeInterval.value = iv)}
          onViewChange={(vm) => (chartViewMode.value = vm)}
        />

        {/* 3. Causal News & Catalyst Feed */}
        <section class="card term-panel" aria-label="Causal news and catalyst feed">
          <div class="card-head">
            <div>
              <h2>Causal News &amp; Catalyst Feed</h2>
              <span class="sub">sorted by <code>knowledge_time DESC</code> · {news?.items.length ?? 0} visible</span>
            </div>
            <div class="term-controls-inline">
              <button
                type="button"
                class={`bench-pill ${nTkOnly ? "on" : ""}`}
                title="Filter headlines to those mentioning the currently selected ticker"
                onClick={() => (newsTickerOnly.value = !newsTickerOnly.value)}
              >
                {ticker} only
              </button>
              <label class="pf-check" title="Show only news matching holdings in the active portfolio">
                <input
                  type="checkbox"
                  checked={pOnly}
                  onChange={(e) => (portfolioOnly.value = (e.target as HTMLInputElement).checked)}
                />
                My Portfolio only
              </label>
            </div>
          </div>

          <div class="term-news-filters">
            <input
              type="search"
              placeholder="Search headline or summary…"
              value={qText}
              onInput={(e) => (newsSearch.value = (e.currentTarget as HTMLInputElement).value)}
              onChange={(e) => (newsSearch.value = (e.currentTarget as HTMLInputElement).value)}
              onKeyUp={(e) => (newsSearch.value = (e.currentTarget as HTMLInputElement).value)}
            />
            <div class="term-topic-pills" role="group" aria-label="Topic filters">
              {TOPICS.map((t) => {
                const on = topicsSel.includes(t);
                return (
                  <button
                    key={t}
                    type="button"
                    class={`bench-pill ${on ? "on" : ""}`}
                    onClick={() => toggleTopic(t)}
                  >
                    {t}
                  </button>
                );
              })}
            </div>
            <div class="term-thresh sub">
              ±Slight{" "}
              <input
                type="number"
                min="0.05"
                max="0.8"
                step="0.05"
                value={slight}
                onChange={(e) => (slightThreshold.value = Math.max(0.05, Math.min(0.8, Number((e.target as HTMLInputElement).value) || 0.2)))}
              />{" "}
              ±Strong{" "}
              <input
                type="number"
                min="0.2"
                max="0.95"
                step="0.05"
                value={strong}
                onChange={(e) => (strongThreshold.value = Math.max(0.2, Math.min(0.95, Number((e.target as HTMLInputElement).value) || 0.6)))}
              />
            </div>
          </div>

          <div class="term-news-list term-scroll">
            {(news?.items ?? []).map((item: MarketNewsItem) => {
              const sm = sentimentMeta(item.sentiment, slight, strong);
              const isSel = hiNewsId === item.news_id;
              return (
                <article
                  key={item.news_id}
                  class={`term-news-item ${isSel ? "sel" : ""}`}
                  onClick={() => {
                    selectedNewsId.value = item.news_id;
                    if (item.tickers[0]) activeTicker.value = item.tickers[0];
                  }}
                >
                  <div class="term-news-top">
                    <span class={`term-sent sent-${sm.cls}`}>
                      <span aria-hidden="true">{sm.icon}</span> {sm.label} ({item.sentiment >= 0 ? "+" : ""}
                      {item.sentiment.toFixed(2)})
                    </span>
                    <span class="sub">
                      Known {fmtUtcShort(item.knowledge_time)} · Pub {fmtUtcShort(item.event_time)}
                    </span>
                    {item.delayed_disclosure && (
                      <span class="chip chip-delay">⏱ Delayed +{item.lag_minutes.toFixed(0)}m</span>
                    )}
                  </div>
                  <div class="term-news-headline">{item.headline}</div>
                  <div class="term-news-meta">
                    <span class="sub">{item.source}</span>
                    {item.tickers.map((tk) => (
                      <span key={tk} class="chip">{tk}</span>
                    ))}
                    {item.topics.map((tp) => (
                      <span key={tp} class="chip chip-topic">{tp}</span>
                    ))}
                  </div>
                </article>
              );
            })}
            {!(news?.items ?? []).length && (
              <div class="empty">No news events known at or before {fmtUtcShort(asOf)}.</div>
            )}
          </div>
        </section>

        {/* 4. Sector & Portfolio Market Map + Intraday Time Scrubber */}
        <TreemapPanel
          data={treemap}
          theme={props.theme}
          ticker={ticker}
          sizeMode={sizeMode}
          asOf={asOf}
          intradayTs={intraTs}
          playing={playing}
          unlocked={props.unlocked}
          onSizeMode={(m) => (treemapSizeMode.value = m)}
          onPickTicker={pickTicker}
          onScrub={(iso) => (intradayScrubberTs.value = iso)}
          onTogglePlay={() => (isPlayingScrubber.value = !isPlayingScrubber.value)}
        />
      </div>

      <div class="sub term-disclaimer">
        Model calculation, not investment advice. All 4 views share the same causal <code>as_of</code> bound
        (<code>knowledge_time &le; as_of</code>) and never display future bars, unclosed candles, or undisclosed filings.
      </div>
    </div>
  );
}
