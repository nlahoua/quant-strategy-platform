// Lazy-loaded synthetic "Visual Intuition" math concept animations (M11.6).
// Zero API calls, strictly idealized synthetic signals, orthogonal SVG, honors prefers-reduced-motion.

import { useEffect, useMemo, useState } from "preact/hooks";
import type { Theme } from "./theme";

export type ConceptArchetype =
  | "dsp_kalman"
  | "sentiment"
  | "garch_breakout"
  | "cluster_momentum"
  | "trend_carry"
  | "allocator"
  | "portfolio_optimizer"
  | "rnd_dsr"
  | "stat_arb_ou"
  | "macro_rotator"
  | "residual_mom"
  | "supersmoother";

export type ConceptMeta = {
  archetype: ConceptArchetype;
  title: string;
  caption: string;
  sliderA: { label: string; min: number; max: number; step: number; defaultVal: number; fmt: (v: number) => string };
  sliderB: { label: string; min: number; max: number; step: number; defaultVal: number; fmt: (v: number) => string };
};

export const CONCEPT_BADGE_TEXT = "Concept · Idealized Signal";
export const REDUCED_MOTION_PHASE = 0.62;

export function resolveConceptArchetype(moduleId: string): ConceptArchetype {
  const id = (moduleId || "").toLowerCase();
  if (id.includes("supersmoother")) return "supersmoother";
  if (id.includes("dsp") || id.includes("kalman")) return "dsp_kalman";
  if (id.includes("sentiment") || id.includes("attention")) return "sentiment";
  if (id.includes("garch") || id.includes("breakout") || id.includes("intraday")) return "garch_breakout";
  if (id.includes("cluster")) return "cluster_momentum";
  if (id.includes("trend") || id.includes("carry")) return "trend_carry";
  if (id.includes("allocator") || id.includes("parity")) return "allocator";
  if (id.includes("stat-arb") || id.includes("stat_arb") || id.includes("coint")) return "stat_arb_ou";
  if (id.includes("macro") || id.includes("rotator")) return "macro_rotator";
  if (id.includes("residual")) return "residual_mom";
  if (id.includes("rnd")) return "rnd_dsr";
  return "portfolio_optimizer";
}

export const CONCEPT_META: Record<ConceptArchetype, ConceptMeta> = {
  dsp_kalman: {
    archetype: "dsp_kalman",
    title: "Causal Filter vs. Zero-Phase Look-Ahead (Step at t₀)",
    caption: "Synthetic step jump at t₀: non-causal filtfilt leaks upward BEFORE t₀, while causal Kalman/sosfilt stays strictly 0 for t < t₀.",
    sliderA: { label: "Kalman gain Q", min: 0.05, max: 0.85, step: 0.05, defaultVal: 0.25, fmt: (v) => v.toFixed(2) },
    sliderB: { label: "Leakage width", min: 0.04, max: 0.2, step: 0.02, defaultVal: 0.12, fmt: (v) => v.toFixed(2) },
  },
  sentiment: {
    archetype: "sentiment",
    title: "Bitemporal Causality: event_time vs. knowledge_time",
    caption: "PointInTimeView scanner at as_of: signal (lag ≥ 1) reacts ONLY after knowledge_time = event_time + Δ; unseen events stay dimmed.",
    sliderA: { label: "Pub. delay Δ", min: 0.04, max: 0.22, step: 0.02, defaultVal: 0.1, fmt: (v) => `${Math.round(v * 100)} bars` },
    sliderB: { label: "Decay λ", min: 0.05, max: 0.35, step: 0.02, defaultVal: 0.15, fmt: (v) => v.toFixed(2) },
  },
  garch_breakout: {
    archetype: "garch_breakout",
    title: "GARCH Volatility Shock & 1/σₜ Position Scaling",
    caption: "Conditional ±k·σₜ cone widens after shocks while inverse-vol weight wₜ ∝ 1/σₜ contracts sharply to stabilize portfolio risk.",
    sliderA: { label: "Persistence β", min: 0.55, max: 0.94, step: 0.03, defaultVal: 0.82, fmt: (v) => v.toFixed(2) },
    sliderB: { label: "Band k·σₜ", min: 1.0, max: 2.6, step: 0.1, defaultVal: 1.8, fmt: (v) => `${v.toFixed(1)}σ` },
  },
  cluster_momentum: {
    archetype: "cluster_momentum",
    title: "K-Means 2D Feature Clustering (Momentum vs. Vol)",
    caption: "Idealized peer scatter converging onto K=3 centroids; top-momentum cluster is isolated without future labels.",
    sliderA: { label: "Separation", min: 0.4, max: 1.6, step: 0.1, defaultVal: 1.0, fmt: (v) => `${v.toFixed(1)}×` },
    sliderB: { label: "Dispersion", min: 0.15, max: 0.85, step: 0.05, defaultVal: 0.35, fmt: (v) => v.toFixed(2) },
  },
  trend_carry: {
    archetype: "trend_carry",
    title: "Dual Momentum + Funding-Carry Superposition",
    caption: "Synthetic drift regime combining slow EMA trend with steady funding-carry offset to damp choppy reversals.",
    sliderA: { label: "Carry tilt", min: -0.6, max: 0.8, step: 0.05, defaultVal: 0.35, fmt: (v) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}` },
    sliderB: { label: "EMA speed", min: 0.06, max: 0.35, step: 0.02, defaultVal: 0.14, fmt: (v) => v.toFixed(2) },
  },
  allocator: {
    archetype: "allocator",
    title: "Risk-Parity Equal Risk Contribution (S4)",
    caption: "Idealized 4-sleeve balance adjusting inverse-volatility weights wᵢ so marginal risk shares RCᵢ converge at 25%.",
    sliderA: { label: "Stress spike", min: 0.5, max: 2.6, step: 0.1, defaultVal: 1.5, fmt: (v) => `${v.toFixed(1)}×` },
    sliderB: { label: "Vol target", min: 0.06, max: 0.22, step: 0.01, defaultVal: 0.12, fmt: (v) => `${(v * 100).toFixed(0)}%` },
  },
  portfolio_optimizer: {
    archetype: "portfolio_optimizer",
    title: "Discrete €50 Fee Deadzone & Shrinkage Filter",
    caption: "Proposed rebalance deltas inside ±min_delta are suppressed (€0 executed) to eliminate negative-EV fee churning.",
    sliderA: { label: "Min delta €", min: 30, max: 100, step: 5, defaultVal: 50, fmt: (v) => `€${Math.round(v)}` },
    sliderB: { label: "Shrinkage δ", min: 0.0, max: 0.85, step: 0.05, defaultVal: 0.3, fmt: (v) => v.toFixed(2) },
  },
  rnd_dsr: {
    archetype: "rnd_dsr",
    title: "Deflated-Sharpe Hurdle under N Trial Paths",
    caption: "Synthetic null search paths vs. false-discovery hurdle E[max SR_N] (rises with N, decays with sample T; annualized SR scales by √(ppy/T)).",
    sliderA: { label: "Trials N", min: 5, max: 100, step: 5, defaultVal: 35, fmt: (v) => `N=${Math.round(v)}` },
    sliderB: { label: "True SR", min: 0.0, max: 2.5, step: 0.1, defaultVal: 0.9, fmt: (v) => v.toFixed(1) },
  },
  stat_arb_ou: {
    archetype: "stat_arb_ou",
    title: "Ornstein-Uhlenbeck Spread & No-Trade Execution Band",
    caption: "Idealized cointegrated spread sₜ reverting toward 0 with half-life τ₁/₂ = -ln(2)/ln(φ), ±entry z-bands, and convex L1 no-trade buffer.",
    sliderA: { label: "Mean-rev φ", min: 0.60, max: 0.95, step: 0.02, defaultVal: 0.84, fmt: (v) => v.toFixed(2) },
    sliderB: { label: "Entry z", min: 1.0, max: 2.5, step: 0.1, defaultVal: 1.5, fmt: (v) => `${v.toFixed(1)}σ` },
  },
  macro_rotator: {
    archetype: "macro_rotator",
    title: "Macro Vol/Rate Regime Gate & Tax Deadband",
    caption: "Causal σ₂₀/σ₁₂₆ stress gate rotates equity ETF weight into low-vol defensive ETFs while L1 deadband δ suppresses taxable churn.",
    sliderA: { label: "Vol ratio σ₂₀/σ₁₂₆", min: 0.7, max: 1.8, step: 0.05, defaultVal: 1.15, fmt: (v) => `${v.toFixed(2)}×` },
    sliderB: { label: "Tax deadband δ", min: 0.02, max: 0.12, step: 0.01, defaultVal: 0.08, fmt: (v) => `${(v * 100).toFixed(0)}%` },
  },
  residual_mom: {
    archetype: "residual_mom",
    title: "Raw Momentum Beta-Crash vs. Factor-Residualized Momentum",
    caption: "Subtracting rolling β·MKT_RF isolates idiosyncratic drift and dampens drawdown crashes when market beta spikes.",
    sliderA: { label: "Market beta β", min: 0.5, max: 1.8, step: 0.1, defaultVal: 1.3, fmt: (v) => v.toFixed(1) },
    sliderB: { label: "Beta penalty λ_β", min: 0.0, max: 0.8, step: 0.05, defaultVal: 0.25, fmt: (v) => v.toFixed(2) },
  },
  supersmoother: {
    archetype: "supersmoother",
    title: "2-Pole Ehlers SuperSmoother vs. Lagged EMA (M09)",
    caption: "Causal sosfilt SuperSmoother tracks synthetic price turns with sharply lower phase lag than dual-EMA while contrarian carry damps crowding.",
    sliderA: { label: "Cutoff P", min: 6, max: 28, step: 2, defaultVal: 16, fmt: (v) => `${Math.round(v)}d` },
    sliderB: { label: "Carry weight", min: 0.0, max: 0.6, step: 0.05, defaultVal: 0.25, fmt: (v) => v.toFixed(2) },
  },
};

export type ConceptScene = {
  paths: { d: string; color: string; width: number; dash?: string; opacity?: number; label?: string }[];
  fills: { d: string; color: string; opacity: number }[];
  bars: { x: number; y: number; w: number; h: number; color: string; opacity?: number; label?: string; value?: string }[];
  points: { cx: number; cy: number; r: number; color: string; opacity?: number; stroke?: string; label?: string }[];
  rects: { x: number; y: number; w: number; h: number; color: string; opacity: number; dash?: string }[];
  labels: { x: number; y: number; text: string; color: string; anchor?: "start" | "middle" | "end"; size?: number }[];
  axes: { xLabel: string; yLabel: string };
  metricNote: string;
};

const W = 680;
const H = 230;
const PAD_L = 48;
const PAD_R = 20;
const PAD_T = 20;
const PAD_B = 34;
const PW = W - PAD_L - PAD_R;
const PH = H - PAD_T - PAD_B;

function mapX(u: number): number {
  return PAD_L + Math.max(0, Math.min(1, u)) * PW;
}
function mapY(v: number, lo: number, hi: number): number {
  const t = (v - lo) / Math.max(hi - lo, 1e-9);
  return PAD_T + (1 - Math.max(0, Math.min(1, t))) * PH;
}
function linePath(xs: number[], ys: number[], lo: number, hi: number): string {
  if (!xs.length) return "";
  return xs
    .map((u, i) => `${i === 0 ? "M" : "L"}${mapX(u).toFixed(1)},${mapY(ys[i], lo, hi).toFixed(1)}`)
    .join(" ");
}
function areaPath(xs: number[], upper: number[], lower: number[], lo: number, hi: number): string {
  if (!xs.length) return "";
  const top = xs.map((u, i) => `${i === 0 ? "M" : "L"}${mapX(u).toFixed(1)},${mapY(upper[i], lo, hi).toFixed(1)}`);
  const bot = xs
    .slice()
    .reverse()
    .map((u, idx) => {
      const i = xs.length - 1 - idx;
      return `L${mapX(u).toFixed(1)},${mapY(lower[i], lo, hi).toFixed(1)}`;
    });
  return `${top.join(" ")} ${bot.join(" ")} Z`;
}

export function buildConceptScene(
  archetype: ConceptArchetype,
  phase: number,
  paramA: number,
  paramB: number,
  theme: Theme = "dark",
): ConceptScene {
  const ink = theme === "light" ? "#1e293b" : "#e2e8f0";
  const ink2 = theme === "light" ? "#64748b" : "#94a3b8";
  const accent = theme === "light" ? "#2563eb" : "#60a5fa";
  const teal = theme === "light" ? "#0d9488" : "#2dd4bf";
  const amber = theme === "light" ? "#d97706" : "#fbbf24";
  const rose = theme === "light" ? "#dc2626" : "#f87171";
  const violet = theme === "light" ? "#7c3aed" : "#a78bfa";

  const clampedPhase = Math.max(0.05, Math.min(1, phase));

  if (archetype === "stat_arb_ou") {
    const n = 96;
    const stop = Math.max(8, Math.round(n * clampedPhase));
    const phi = Math.max(0.5, Math.min(0.96, paramA));
    const entryZ = Math.max(0.8, paramB);
    const halfLife = -Math.log(2) / Math.log(phi);
    const xs: number[] = [];
    const spr: number[] = [];
    const buffered: number[] = [];
    let s = 2.0;
    let buf = 0.0;
    for (let i = 0; i < stop; i++) {
      const shock = Math.sin(i * 0.42) * 0.38 + Math.cos(i * 0.19) * 0.24;
      s = i === 0 ? 1.8 : phi * s + shock * 0.45;
      // Idealized L1 deadband holds position unless |s - buf| exceeds threshold
      if (Math.abs(s) >= entryZ) buf = s > 0 ? -1.0 : 1.0;
      else if (Math.abs(s) <= 0.25) buf = 0.0;
      xs.push(i / (n - 1));
      spr.push(s);
      buffered.push(buf * 0.9);
    }
    const lo = -3.0;
    const hi = 3.0;
    const yEntryTop = mapY(entryZ, lo, hi);
    const yEntryBot = mapY(-entryZ, lo, hi);
    return {
      paths: [
        { d: linePath(xs, spr, lo, hi), color: teal, width: 2.2, label: "Spread zₜ (OU)" },
        { d: linePath(xs, buffered, lo, hi), color: amber, width: 1.8, dash: "4 3", label: "Buffered pos." },
      ],
      fills: [],
      bars: [],
      points: [],
      rects: [
        { x: PAD_L, y: mapY(0.25, lo, hi), w: PW, h: Math.max(2, mapY(-0.25, lo, hi) - mapY(0.25, lo, hi)), color: accent, opacity: 0.11 },
        { x: PAD_L, y: yEntryTop, w: PW, h: Math.max(2, yEntryBot - yEntryTop), color: rose, opacity: 0.05, dash: "4 4" },
      ],
      labels: [
        { x: PAD_L - 4, y: yEntryTop + 3, text: `+${entryZ.toFixed(1)}σ`, color: rose, anchor: "end", size: 9.5 },
        { x: PAD_L - 4, y: yEntryBot + 3, text: `−${entryZ.toFixed(1)}σ`, color: rose, anchor: "end", size: 9.5 },
      ],
      axes: { xLabel: "Synthetic time t (bars)", yLabel: "Spread z-score" },
      metricNote: `OU half-life τ₁/₂ ≈ ${halfLife.toFixed(1)} d · φ=${phi.toFixed(2)} · entry=±${entryZ.toFixed(1)}σ`,
    };
  }

  if (archetype === "dsp_kalman") {
    // Causal Filter vs. Zero-Phase Look-Ahead on synthetic step jump at t0 = 0.45
    const n = 100;
    const t0 = 0.45;
    const stop = Math.max(8, Math.round(n * clampedPhase));
    const xs: number[] = [];
    const stepArr: number[] = [];
    const causal: number[] = [];
    const filtfilt: number[] = [];
    let est = 0;
    let p = 1.0;
    const q = paramA * 0.22;
    const rObs = 0.35;
    const leakWidth = Math.max(0.03, paramB);
    for (let i = 0; i < stop; i++) {
      const u = i / (n - 1);
      const step = u >= t0 ? 1.0 : 0.0;
      if (u < t0) {
        // Strictly flat before t0: zero future information leaked
        est = 0;
      } else {
        const pPred = p + q;
        const kGain = pPred / (pPred + rObs);
        est = est + kGain * (step - est);
        p = (1 - kGain) * pPred;
      }
      // Symmetric zero-phase sigmoid proxy leaks before t0
      const zeroPhase = 1 / (1 + Math.exp(-(u - t0) / (leakWidth * 0.45)));
      xs.push(u);
      stepArr.push(step);
      causal.push(est);
      filtfilt.push(zeroPhase);
    }
    const lo = -0.15;
    const hi = 1.25;
    const preLeakIdx = Math.max(0, Math.floor((t0 - 0.04) * (n - 1)));
    const leakAtPre = 1 / (1 + Math.exp(-((preLeakIdx / (n - 1)) - t0) / (leakWidth * 0.45)));
    const xT0 = mapX(t0);
    const xLeakStart = mapX(Math.max(0, t0 - leakWidth * 1.4));
    return {
      paths: [
        { d: linePath(xs, stepArr, lo, hi), color: ink, width: 1.5, opacity: 0.45, label: "Step input xₜ" },
        { d: linePath(xs, filtfilt, lo, hi), color: rose, width: 2.0, dash: "5 4", label: "filtfilt (LOOK-AHEAD)" },
        { d: linePath(xs, causal, lo, hi), color: accent, width: 2.6, label: "Causal Kalman / sosfilt" },
        { d: `M${xT0.toFixed(1)},${PAD_T} L${xT0.toFixed(1)},${PAD_T + PH}`, color: amber, width: 1.4, dash: "3 3" },
      ],
      fills: [],
      bars: [],
      points: [
        { cx: mapX(xs[xs.length - 1]), cy: mapY(causal[causal.length - 1], lo, hi), r: 4.5, color: accent },
      ],
      rects: [
        { x: xLeakStart, y: PAD_T, w: Math.max(2, xT0 - xLeakStart), h: PH, color: rose, opacity: 0.09 },
      ],
      labels: [
        { x: xT0 + 4, y: PAD_T + 12, text: "t₀ shock", color: amber, anchor: "start", size: 10 },
        { x: (xLeakStart + xT0) / 2, y: PAD_T + PH - 8, text: "leak zone", color: rose, anchor: "middle", size: 9.5 },
      ],
      axes: { xLabel: "Synthetic time index t (step at t₀ = 0.45)", yLabel: "Filter response" },
      metricNote: `Causal pre-t₀ = 0.000 · filtfilt pre-t₀ leak = +${(leakAtPre * 100).toFixed(1)}% (illegal in live trading)`,
    };
  }

  if (archetype === "sentiment") {
    // Bitemporal Causality: event_time vs knowledge_time = event_time + delta; moving as_of scanner
    const delay = paramA;
    const decay = paramB;
    const events = [
      { ev: 0.16, mag: 1.2, name: "E1" },
      { ev: 0.42, mag: -0.95, name: "E2" },
      { ev: 0.68, mag: 1.05, name: "E3" },
    ].map((e) => ({ ...e, kt: Math.min(0.95, e.ev + delay) }));

    const asOf = Math.max(0.08, Math.min(0.98, clampedPhase));
    const n = 100;
    const xs: number[] = [];
    const sigCausal: number[] = [];
    const fired = events.map(() => false);
    let state = 0;
    for (let i = 0; i < n; i++) {
      const u = i / (n - 1);
      if (u > asOf) break;
      for (let ei = 0; ei < events.length; ei++) {
        if (!fired[ei] && u >= events[ei].kt) {
          fired[ei] = true;
          state += events[ei].mag;
        }
      }
      state *= 1 - decay * 0.25;
      xs.push(u);
      sigCausal.push(Math.tanh(state));
    }
    const lo = -1.3;
    const hi = 1.4;
    const xScan = mapX(asOf);
    const paths: ConceptScene["paths"] = [
      { d: `M${PAD_L},${mapY(0, lo, hi).toFixed(1)} L${PAD_L + PW},${mapY(0, lo, hi).toFixed(1)}`, color: ink2, width: 1, opacity: 0.4 },
      { d: linePath(xs, sigCausal, lo, hi), color: accent, width: 2.5, label: "Causal signal (lag ≥ 1)" },
      { d: `M${xScan.toFixed(1)},${PAD_T} L${xScan.toFixed(1)},${PAD_T + PH}`, color: teal, width: 1.8, dash: "4 2", label: "as_of scanner" },
    ];
    const points: ConceptScene["points"] = [];
    const labels: ConceptScene["labels"] = [
      { x: Math.min(W - PAD_R - 4, xScan + 4), y: PAD_T + 12, text: `as_of=${(asOf * 100).toFixed(0)}%`, color: teal, anchor: asOf > 0.84 ? "end" : "start", size: 10 },
    ];
    let seenCount = 0;
    for (const e of events) {
      const visible = asOf >= e.kt;
      if (visible) seenCount += 1;
      const yEv = mapY(e.mag * 0.85, lo, hi);
      paths.push({
        d: `M${mapX(e.ev).toFixed(1)},${yEv.toFixed(1)} L${mapX(e.kt).toFixed(1)},${yEv.toFixed(1)}`,
        color: amber,
        width: 1.6,
        dash: "2 2",
        opacity: visible ? 0.9 : 0.35,
      });
      points.push({
        cx: mapX(e.ev),
        cy: yEv,
        r: 4,
        color: ink2,
        opacity: visible ? 0.85 : 0.35,
      });
      points.push({
        cx: mapX(e.kt),
        cy: yEv,
        r: 5,
        color: visible ? amber : rose,
        opacity: visible ? 1 : 0.35,
      });
      labels.push({
        x: mapX(e.ev),
        y: yEv - 8,
        text: `${e.name} ev→kt`,
        color: visible ? ink : ink2,
        anchor: "middle",
        size: 9.5,
      });
    }
    return {
      paths,
      fills: [{ d: areaPath(xs, sigCausal, xs.map(() => 0), lo, hi), color: accent, opacity: 0.14 }],
      bars: [],
      points,
      rects: [{ x: xScan, y: PAD_T, w: Math.max(0, PAD_L + PW - xScan), h: PH, color: ink2, opacity: 0.08 }],
      labels,
      axes: { xLabel: "Timeline (gray = event_time, amber = knowledge_time)", yLabel: "Causal z-score" },
      metricNote: `Visible at as_of: ${seenCount}/${events.length} events · Δ delay = ${Math.round(delay * 100)} bars (no look-ahead)`,
    };
  }

  if (archetype === "garch_breakout") {
    // Conditional volatility cone + explicit 1/sigma_t position scaling curve
    const n = 96;
    const stop = Math.max(8, Math.round(n * clampedPhase));
    const xs: number[] = [];
    const hiBand: number[] = [];
    const loBand: number[] = [];
    const invVol: number[] = [];
    let vol = 0.28;
    const alpha = Math.max(0.04, 0.96 - paramA);
    for (let i = 0; i < stop; i++) {
      const u = i / (n - 1);
      const shock = i === 32 ? 1.05 : i === 66 ? -0.9 : 0.2 * Math.sin(i * 1.15) * Math.cos(i * 0.43);
      vol = Math.sqrt(0.02 + paramA * vol * vol + alpha * shock * shock);
      xs.push(u);
      hiBand.push(paramB * vol);
      loBand.push(-paramB * vol);
      // Scaled inverse-vol weight w_t ~ 1 / sigma_t normalized into display range
      invVol.push(Math.min(1.6, 0.42 / Math.max(vol, 0.18)));
    }
    const lo = -2.2;
    const hi = 2.2;
    const lastVol = vol;
    const lastW = invVol[invVol.length - 1];
    return {
      paths: [
        { d: linePath(xs, hiBand, lo, hi), color: rose, width: 1.5, dash: "4 3", label: `+${paramB.toFixed(1)}σₜ` },
        { d: linePath(xs, loBand, lo, hi), color: rose, width: 1.5, dash: "4 3", label: `−${paramB.toFixed(1)}σₜ` },
        { d: linePath(xs, invVol, lo, hi), color: teal, width: 2.5, label: "Weight wₜ ∝ 1/σₜ" },
      ],
      fills: [{ d: areaPath(xs, hiBand, loBand, lo, hi), color: rose, opacity: 0.13 }],
      bars: [],
      points: [{ cx: mapX(xs[xs.length - 1]), cy: mapY(lastW, lo, hi), r: 4.5, color: teal }],
      rects: [],
      labels: [],
      axes: { xLabel: "Synthetic time index t (shocks at t=32, 66)", yLabel: "±k·σₜ band / wₜ" },
      metricNote: `Persistence β=${paramA.toFixed(2)} · σₜ=${lastVol.toFixed(2)} → inverse-vol wₜ=${lastW.toFixed(2)}×`,
    };
  }

  if (archetype === "cluster_momentum") {
    // K-Means 2D Feature Clustering (Momentum vs. Realized Vol) with animated convergence
    const sep = paramA;
    const disp = paramB;
    const conv = Math.min(1, clampedPhase * 1.15);
    const targets = [
      { cx: 0.24, cy: 0.72, color: rose, name: "Laggard" },
      { cx: 0.5, cy: 0.44, color: violet, name: "Neutral" },
      { cx: 0.78, cy: 0.28, color: teal, name: "Momentum Leader" },
    ];
    const seeds = [
      { cx: 0.36, cy: 0.52 },
      { cx: 0.52, cy: 0.62 },
      { cx: 0.62, cy: 0.42 },
    ];
    const centroids = targets.map((t, k) => ({
      cx: seeds[k].cx + (t.cx - seeds[k].cx) * conv,
      cy: seeds[k].cy + (t.cy - seeds[k].cy) * conv,
      color: t.color,
      name: t.name,
    }));
    const points: ConceptScene["points"] = [];
    const paths: ConceptScene["paths"] = [];
    const labels: ConceptScene["labels"] = [];
    for (let k = 0; k < 3; k++) {
      const cTrue = targets[k];
      const cCur = centroids[k];
      const cShiftX = 0.5 + (cTrue.cx - 0.5) * Math.min(1.15, 0.55 + 0.45 * sep);
      for (let j = 0; j < 7; j++) {
        const ang = (j / 7) * Math.PI * 2 + k * 0.9;
        const rad = disp * (0.08 + 0.09 * ((j * 37) % 10) / 10);
        const px = Math.max(0.06, Math.min(0.94, cShiftX + Math.cos(ang) * rad));
        const py = Math.max(0.08, Math.min(0.92, cTrue.cy + Math.sin(ang) * rad * 1.15));
        points.push({ cx: mapX(px), cy: mapY(py, 0, 1), r: 4, color: cTrue.color, opacity: 0.78 });
      }
      paths.push({
        d: `M${mapX(seeds[k].cx).toFixed(1)},${mapY(seeds[k].cy, 0, 1).toFixed(1)} L${mapX(cCur.cx).toFixed(1)},${mapY(cCur.cy, 0, 1).toFixed(1)}`,
        color: cTrue.color,
        width: 1.5,
        dash: "3 3",
      });
      points.push({
        cx: mapX(cCur.cx),
        cy: mapY(cCur.cy, 0, 1),
        r: 7.5,
        color: cTrue.color,
        stroke: ink,
      });
      labels.push({
        x: mapX(cCur.cx),
        y: mapY(cCur.cy, 0, 1) - 11,
        text: cTrue.name,
        color: cTrue.color,
        anchor: "middle",
        size: 10,
      });
    }
    return {
      paths,
      fills: [],
      bars: [],
      points,
      rects: [],
      labels,
      axes: { xLabel: "Standardized Momentum (z-score)", yLabel: "Realized Volatility" },
      metricNote: `K=3 convergence ${(conv * 100).toFixed(0)}% · separation ${sep.toFixed(1)}× · dispersion ${disp.toFixed(2)}`,
    };
  }

  if (archetype === "supersmoother") {
    const n = 96;
    const stop = Math.max(8, Math.round(n * clampedPhase));
    const pCut = Math.max(4, paramA);
    const a1 = Math.exp((-Math.SQRT2 * Math.PI) / pCut);
    const c2 = 2 * a1 * Math.cos((Math.SQRT2 * Math.PI) / pCut);
    const c3 = -(a1 * a1);
    const c1 = 1 - c2 - c3;
    const emaAlpha = 2 / (pCut + 1);
    const xs: number[] = [];
    const px: number[] = [];
    const ss: number[] = [];
    const emaArr: number[] = [];
    let ema = 0;
    for (let i = 0; i < stop; i++) {
      const u = i / (n - 1);
      const raw = 0.85 * Math.sin(u * Math.PI * 3.1) + 0.35 * u + 0.14 * Math.sin(i * 1.7);
      const carryAdj = -paramB * 0.45 * Math.cos(u * Math.PI * 2.0);
      ema = i === 0 ? raw : ema + emaAlpha * (raw - ema);
      let sVal = raw;
      if (i === 1) sVal = 0.5 * c1 * (raw + px[0]) + (c2 + c3) * px[0];
      else if (i >= 2) sVal = 0.5 * c1 * (raw + px[i - 1]) + c2 * ss[i - 1] + c3 * ss[i - 2];
      xs.push(u);
      px.push(raw);
      ss.push(sVal + carryAdj * 0.35);
      emaArr.push(ema);
    }
    const lo = -1.4;
    const hi = 1.6;
    return {
      paths: [
        { d: linePath(xs, px, lo, hi), color: ink, width: 1.1, opacity: 0.38, label: "Synthetic log-price" },
        { d: linePath(xs, emaArr, lo, hi), color: amber, width: 1.8, dash: "4 2", label: "Lagged EMA" },
        { d: linePath(xs, ss, lo, hi), color: teal, width: 2.5, label: "SuperSmoother (sosfilt) + carry" },
      ],
      fills: [{ d: areaPath(xs, ss, emaArr, lo, hi), color: teal, opacity: 0.12 }],
      bars: [],
      points: [{ cx: mapX(xs[xs.length - 1]), cy: mapY(ss[ss.length - 1], lo, hi), r: 4.5, color: teal }],
      rects: [],
      labels: [],
      axes: { xLabel: "Synthetic time index t", yLabel: "Filtered level" },
      metricNote: `Cutoff P=${Math.round(pCut)}d · carry λ=${paramB.toFixed(2)} · causal lag=1 (zero filtfilt)`,
    };
  }

  if (archetype === "trend_carry") {
    const n = 96;
    const stop = Math.max(6, Math.round(n * clampedPhase));
    const xs: number[] = [];
    const px: number[] = [];
    const trend: number[] = [];
    const comb: number[] = [];
    let ema = 0;
    for (let i = 0; i < stop; i++) {
      const u = i / (n - 1);
      const raw = 1.0 * u - 0.15 + 0.55 * Math.sin(u * Math.PI * 3.0) + 0.18 * Math.cos(i * 1.9);
      ema = ema + paramB * (raw - ema);
      const sig = Math.tanh(ema + paramA * 0.9);
      xs.push(u);
      px.push(raw);
      trend.push(ema);
      comb.push(sig);
    }
    const lo = -1.2;
    const hi = 1.6;
    return {
      paths: [
        { d: linePath(xs, px, lo, hi), color: ink, width: 1.2, opacity: 0.4, label: "Price proxy" },
        { d: linePath(xs, trend, lo, hi), color: amber, width: 2.0, label: "EMA trend" },
        { d: linePath(xs, comb, lo, hi), color: teal, width: 2.5, label: "Trend + Carry signal" },
      ],
      fills: [{ d: areaPath(xs, comb, xs.map(() => 0), lo, hi), color: teal, opacity: 0.12 }],
      bars: [],
      points: [{ cx: mapX(xs[xs.length - 1]), cy: mapY(comb[comb.length - 1], lo, hi), r: 4.5, color: teal }],
      rects: [],
      labels: [],
      axes: { xLabel: "Synthetic time index t", yLabel: "Level / bounded signal" },
      metricNote: `Carry tilt ${paramA >= 0 ? "+" : ""}${paramA.toFixed(2)} · latest position weight=${comb[comb.length - 1].toFixed(2)}`,
    };
  }

  if (archetype === "allocator") {
    const names = ["Trend", "Breakout", "Cluster", "DSP"];
    const baseVols = [0.11, 0.18, 0.14, 0.09];
    const pulse = 0.65 + 0.35 * Math.sin(clampedPhase * Math.PI * 2);
    const vols = baseVols.map((v, i) => (i === 1 ? v * (1 + (paramA - 0.5) * 0.7 * pulse) : v));
    const inv = vols.map((v) => 1 / Math.max(v, 0.01));
    const invSum = inv.reduce((a, b) => a + b, 0);
    const weights = inv.map((x) => x / invSum);
    const riskContrib = weights.map((w, i) => w * vols[i]);
    const rcSum = riskContrib.reduce((a, b) => a + b, 0);
    const rcShare = riskContrib.map((rc) => rc / Math.max(rcSum, 1e-9));
    const bars: ConceptScene["bars"] = [];
    const slot = PW / names.length;
    names.forEach((nm, i) => {
      const x0 = PAD_L + i * slot + slot * 0.16;
      const bw = slot * 0.28;
      const hw = Math.min(PH, weights[i] * PH * 1.45);
      const hr = Math.min(PH, rcShare[i] * PH * 1.45);
      bars.push({
        x: x0,
        y: PAD_T + PH - hw,
        w: bw,
        h: hw,
        color: accent,
        label: nm,
        value: `w=${(weights[i] * 100).toFixed(0)}%`,
      });
      bars.push({
        x: x0 + bw + 6,
        y: PAD_T + PH - hr,
        w: bw,
        h: hr,
        color: teal,
        value: `RC=${(rcShare[i] * 100).toFixed(0)}%`,
      });
    });
    const eqLine = PAD_T + PH - Math.min(PH, 0.25 * PH * 1.45);
    return {
      paths: [
        { d: `M${PAD_L},${eqLine.toFixed(1)} L${PAD_L + PW},${eqLine.toFixed(1)}`, color: amber, width: 1.5, dash: "5 4", label: "Target 25% RC" },
      ],
      fills: [],
      bars,
      points: [],
      rects: [],
      labels: [],
      axes: { xLabel: "Sleeve (blue = weight wᵢ, teal = risk share RCᵢ)", yLabel: "Share (%)" },
      metricNote: `Stress multiplier ${paramA.toFixed(1)}× · Vol target ${(paramB * 100).toFixed(0)}% · RC equalizes at 25%/sleeve`,
    };
  }

  if (archetype === "rnd_dsr") {
    // Deflated-Sharpe Hurdle under N synthetic trial paths
    const nTrials = Math.max(5, Math.round(paramA));
    const trueSr = paramB;
    const tSteps = 80;
    const stop = Math.max(8, Math.round(tSteps * clampedPhase));
    const xs: number[] = [];
    const hurdle: number[] = [];
    const signalPath: number[] = [];
    const paths: ConceptScene["paths"] = [];
    const lo = -1.6;
    const hi = 3.2;
    const nShow = Math.min(10, Math.max(4, Math.round(nTrials / 8)));
    for (let k = 0; k < nShow; k++) {
      const ys: number[] = [];
      let sr = 0;
      for (let i = 0; i < stop; i++) {
        const u = i / (tSteps - 1);
        const step = (0.28 * Math.sin(i * 0.9 + k * 2.1) + 0.19 * Math.cos(i * 1.7 + k * 1.3));
        sr = sr * 0.94 + step;
        if (k === 0) xs.push(u);
        ys.push(sr);
      }
      paths.push({ d: linePath(xs, ys, lo, hi), color: ink2, width: 1.0, opacity: 0.35 });
    }
    for (let i = 0; i < stop; i++) {
      const u = i / (tSteps - 1);
      // Rising multiple-testing hurdle proxy E[max SR_N]
      hurdle.push(Math.sqrt(2 * Math.log(nTrials)) * (0.45 + 0.55 * (1 / Math.sqrt(0.35 + u * 0.65))) * 0.65);
      signalPath.push(trueSr * (1 - Math.exp(-3.2 * u)) + 0.14 * Math.sin(i * 0.8));
    }
    paths.push({ d: linePath(xs, hurdle, lo, hi), color: rose, width: 2.2, dash: "5 3", label: `DSR hurdle (N=${nTrials})` });
    paths.push({ d: linePath(xs, signalPath, lo, hi), color: teal, width: 2.6, label: `Candidate (SR=${trueSr.toFixed(1)})` });
    const pass = signalPath[signalPath.length - 1] > hurdle[hurdle.length - 1];
    return {
      paths,
      fills: [],
      bars: [],
      points: [
        { cx: mapX(xs[xs.length - 1]), cy: mapY(signalPath[signalPath.length - 1], lo, hi), r: 4.5, color: pass ? teal : amber },
      ],
      rects: [],
      labels: [],
      axes: { xLabel: "Trial search horizon (cumulative sample)", yLabel: "Estimated Sharpe" },
      metricNote: `Hurdle ≈ ${hurdle[hurdle.length - 1].toFixed(2)} for N=${nTrials} · candidate ${pass ? "clears" : "below"} DSR bar`,
    };
  }

  if (archetype === "macro_rotator") {
    const volRatio = paramA;
    const deadband = paramB;
    const stressed = volRatio > 1.25;
    const names = ["World EQ", "EM EQ", "SmallCap", "Gold ETC", "€STR Cash"];
    const baseTargets = stressed
      ? [0.10, 0.04, 0.05, 0.25, 0.25]
      : [0.25, 0.18, 0.16, 0.20, 0.21];
    const prevW = [0.22, 0.20, 0.14, 0.22, 0.22];
    const slot = PW / names.length;
    const lo = 0;
    const hi = 0.30;
    const yZero = mapY(0, lo, hi);
    const yCap = mapY(0.25, lo, hi);
    let kept = 0;
    let traded = 0;
    const anim = 0.55 + 0.45 * Math.sin(clampedPhase * Math.PI * 0.5);
    const bars: ConceptScene["bars"] = names.map((nm, i) => {
      const target = baseTargets[i] * anim + prevW[i] * (1 - anim);
      const suppress = Math.abs(target - prevW[i]) < deadband;
      if (suppress) kept += 1;
      else traded += 1;
      const w = suppress ? prevW[i] : target;
      const yTop = mapY(w, lo, hi);
      return {
        x: PAD_L + i * slot + slot * 0.22,
        y: yTop,
        w: slot * 0.56,
        h: Math.max(2, yZero - yTop),
        color: suppress ? ink2 : i >= 3 ? teal : accent,
        opacity: suppress ? 0.48 : 0.92,
        label: nm,
        value: `${(w * 100).toFixed(0)}%${suppress ? " ·" : ""}`,
      };
    });
    return {
      paths: [
        { d: `M${PAD_L},${yCap.toFixed(1)} L${PAD_L + PW},${yCap.toFixed(1)}`, color: amber, width: 1.4, dash: "5 3", label: "Cap w_max = 25%" },
      ],
      fills: [],
      bars,
      points: [],
      rects: [],
      labels: [
        { x: PAD_L + 4, y: yCap - 4, text: stressed ? "STRESSED → Defensive Tilt" : "CALM → Trend + Diversify", color: stressed ? rose : teal, size: 10 },
      ],
      axes: { xLabel: "ETF sleeve (· = held by tax deadband)", yLabel: "Target weight" },
      metricNote: `Regime: ${stressed ? "STRESSED" : "CALM"} (σ₂₀/σ₁₂₆=${volRatio.toFixed(2)}×) · ${traded} traded · ${kept} held by δ=${(deadband * 100).toFixed(0)}%`,
    };
  }

  if (archetype === "residual_mom") {
    const beta = paramA;
    const pen = paramB;
    const n = 72;
    const stop = Math.max(10, Math.round(n * clampedPhase));
    const xs: number[] = [];
    const rawCum: number[] = [];
    const resCum: number[] = [];
    let r1 = 0;
    let r2 = 0;
    for (let i = 0; i < stop; i++) {
      const u = i / (n - 1);
      xs.push(u);
      const mkt = u > 0.45 && u < 0.65 ? -0.055 : 0.012 + 0.01 * Math.sin(i * 0.45);
      const alpha = 0.009;
      r1 += alpha + beta * mkt;
      const damp = Math.max(0.15, 1 - pen * Math.max(0, beta - 1));
      r2 += alpha * (1 + pen * 0.15) + 0.22 * mkt * damp;
      rawCum.push(r1);
      resCum.push(r2);
    }
    const lo = Math.min(-0.9, ...rawCum, ...resCum) - 0.08;
    const hi = Math.max(0.5, ...rawCum, ...resCum) + 0.08;
    return {
      paths: [
        { d: linePath(xs, rawCum, lo, hi), color: rose, width: 2.0, dash: "4 3", label: `Raw Momentum (β=${beta.toFixed(1)})` },
        { d: linePath(xs, resCum, lo, hi), color: teal, width: 2.6, label: `Residual Mom (λ_β=${pen.toFixed(2)})` },
      ],
      fills: [],
      bars: [],
      points: [
        { cx: mapX(xs[xs.length - 1]), cy: mapY(rawCum[rawCum.length - 1], lo, hi), r: 4, color: rose },
        { cx: mapX(xs[xs.length - 1]), cy: mapY(resCum[resCum.length - 1], lo, hi), r: 4.5, color: teal },
      ],
      rects: [{ x: mapX(0.45), y: PAD_T, w: mapX(0.65) - mapX(0.45), h: PH, color: rose, opacity: 0.11 }],
      labels: [
        { x: (mapX(0.45) + mapX(0.65)) / 2, y: PAD_T + 14, text: "Market Crash", color: rose, anchor: "middle", size: 9.5 },
      ],
      axes: { xLabel: "Synthetic equity regime (crash window shaded)", yLabel: "Cum. log return" },
      metricNote: `Crash gap: raw ${rawCum[rawCum.length - 1].toFixed(2)} vs residual ${resCum[resCum.length - 1].toFixed(2)} (β=${beta.toFixed(1)}, λ_β=${pen.toFixed(2)})`,
    };
  }

  // portfolio_optimizer: Discrete ±50 EUR fee deadzone & shrinkage filter
  const minDelta = paramA;
  const shrink = paramB;
  const rawDeltas = [185, -34, 42, -125, 28, 118];
  const names = ["EQ-US", "EQ-EU", "BOND", "TECH", "GOLD", "CASH"];
  const lo = -210;
  const hi = 210;
  const yZero = mapY(0, lo, hi);
  const yTop = mapY(minDelta, lo, hi);
  const yBot = mapY(-minDelta, lo, hi);
  const slot = PW / names.length;
  const bars: ConceptScene["bars"] = [];
  let suppressed = 0;
  let executed = 0;
  const animScale = 0.55 + 0.45 * Math.sin(clampedPhase * Math.PI * 0.5 + 0.3);
  names.forEach((nm, i) => {
    const val = rawDeltas[i] * (1 - shrink * 0.55) * animScale;
    const keep = Math.abs(val) >= minDelta;
    if (keep) executed += 1;
    else suppressed += 1;
    const yVal = mapY(val, lo, hi);
    bars.push({
      x: PAD_L + i * slot + slot * 0.24,
      y: Math.min(yZero, yVal),
      w: slot * 0.52,
      h: Math.max(2, Math.abs(yVal - yZero)),
      color: keep ? (val >= 0 ? teal : accent) : ink2,
      opacity: keep ? 0.92 : 0.35,
      label: nm,
      value: keep ? `€${Math.round(val)}` : "€0",
    });
  });
  const dsrHurdleNote = Math.sqrt(2 * Math.log(24)) * 0.42;
  return {
    paths: [
      { d: `M${PAD_L},${yZero.toFixed(1)} L${PAD_L + PW},${yZero.toFixed(1)}`, color: ink, width: 1.1, opacity: 0.6 },
      { d: `M${PAD_L},${yTop.toFixed(1)} L${PAD_L + PW},${yTop.toFixed(1)}`, color: amber, width: 1.3, dash: "4 3", label: `±€${Math.round(minDelta)} deadzone` },
      { d: `M${PAD_L},${yBot.toFixed(1)} L${PAD_L + PW},${yBot.toFixed(1)}`, color: amber, width: 1.3, dash: "4 3" },
    ],
    fills: [],
    bars,
    points: [],
    rects: [{ x: PAD_L, y: yTop, w: PW, h: Math.max(2, yBot - yTop), color: amber, opacity: 0.12 }],
    labels: [
      { x: PAD_L - 4, y: yTop + 3, text: `+${Math.round(minDelta)}`, color: amber, anchor: "end", size: 9.5 },
      { x: PAD_L - 4, y: yBot + 3, text: `−${Math.round(minDelta)}`, color: amber, anchor: "end", size: 9.5 },
    ],
    axes: { xLabel: "Sleeve (suppressed inside deadzone = €0 trade)", yLabel: "Proposed Δ (€)" },
    metricNote: `${executed} executed · ${suppressed} suppressed (< €${Math.round(minDelta)}) · ref. DSR hurdle ≈ ${dsrHurdleNote.toFixed(2)} (N=24)`,
  };
}

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export default function ConceptAnim(props: { moduleId: string; theme: Theme }) {
  const archetype = useMemo(() => resolveConceptArchetype(props.moduleId), [props.moduleId]);
  const meta = CONCEPT_META[archetype];
  const [reduced, setReduced] = useState<boolean>(() => prefersReducedMotion());
  const [playing, setPlaying] = useState<boolean>(() => !prefersReducedMotion());
  const [phase, setPhase] = useState<number>(() => (prefersReducedMotion() ? REDUCED_MOTION_PHASE : 0.62));
  const [paramA, setParamA] = useState<number>(meta.sliderA.defaultVal);
  const [paramB, setParamB] = useState<number>(meta.sliderB.defaultVal);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => {
      setReduced(mq.matches);
      if (mq.matches) {
        setPlaying(false);
        setPhase(REDUCED_MOTION_PHASE);
      }
    };
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, []);

  useEffect(() => {
    setParamA(meta.sliderA.defaultVal);
    setParamB(meta.sliderB.defaultVal);
    setPhase(reduced ? REDUCED_MOTION_PHASE : 0.62);
    setPlaying(!reduced);
  }, [meta, reduced]);

  useEffect(() => {
    if (!playing || reduced) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = Math.min(0.08, (now - last) / 1000);
      last = now;
      setPhase((p) => {
        const next = p + dt * 0.22;
        return next > 1 ? 0.12 : next;
      });
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [playing, reduced]);

  const scene = useMemo(
    () => buildConceptScene(archetype, phase, paramA, paramB, props.theme),
    [archetype, phase, paramA, paramB, props.theme],
  );

  return (
    <section class="concept-box" aria-label="Synthetic visual intuition">
      <div class="concept-head">
        <div>
          <h3>{meta.title}</h3>
          <div class="sub">{meta.caption}</div>
        </div>
        <span class="concept-badge">{CONCEPT_BADGE_TEXT}</span>
      </div>

      <svg class="concept-svg" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${meta.title} (synthetic idealized signal)`}>
        <line x1={PAD_L} y1={PAD_T} x2={PAD_L} y2={PAD_T + PH} stroke="var(--axis)" stroke-width="1" />
        <line x1={PAD_L} y1={PAD_T + PH} x2={PAD_L + PW} y2={PAD_T + PH} stroke="var(--axis)" stroke-width="1" />
        {[0.25, 0.5, 0.75].map((f) => (
          <line
            key={f}
            x1={PAD_L}
            y1={PAD_T + PH * f}
            x2={PAD_L + PW}
            y2={PAD_T + PH * f}
            stroke="var(--grid)"
            stroke-width="1"
          />
        ))}
        {scene.rects.map((rc, i) => (
          <rect
            key={`rc-${i}`}
            x={rc.x}
            y={rc.y}
            width={rc.w}
            height={rc.h}
            fill={rc.color}
            opacity={rc.opacity}
            stroke-dasharray={rc.dash}
          />
        ))}
        {scene.fills.map((fl, i) => (
          <path key={`f-${i}`} d={fl.d} fill={fl.color} opacity={fl.opacity} />
        ))}
        {scene.bars.map((b, i) => (
          <g key={`b-${i}`}>
            <rect x={b.x} y={b.y} width={b.w} height={Math.max(0, b.h)} rx="3" fill={b.color} opacity={b.opacity ?? 0.88} />
            {b.value && (
              <text x={b.x + b.w / 2} y={Math.max(PAD_T + 10, b.y - 4)} text-anchor="middle" font-size="10" fill="var(--ink)">
                {b.value}
              </text>
            )}
            {b.label && (
              <text x={b.x + b.w / 2} y={PAD_T + PH + 14} text-anchor="middle" font-size="10.5" fill="var(--ink2)">
                {b.label}
              </text>
            )}
          </g>
        ))}
        {scene.paths.map((p, i) => (
          <path
            key={`p-${i}`}
            d={p.d}
            fill="none"
            stroke={p.color}
            stroke-width={p.width}
            stroke-dasharray={p.dash}
            opacity={p.opacity ?? 1}
          />
        ))}
        {scene.points.map((pt, i) => (
          <g key={`pt-${i}`}>
            <circle
              cx={pt.cx}
              cy={pt.cy}
              r={pt.r}
              fill={pt.color}
              opacity={pt.opacity ?? 1}
              stroke={pt.stroke ?? "var(--surface)"}
              stroke-width="1.5"
            />
            {pt.label && (
              <text x={pt.cx + 8} y={pt.cy + 4} font-size="11" fill="var(--ink)">
                {pt.label}
              </text>
            )}
          </g>
        ))}
        {scene.labels.map((lb, i) => (
          <text
            key={`lb-${i}`}
            x={lb.x}
            y={lb.y}
            text-anchor={lb.anchor ?? "start"}
            font-size={lb.size ?? 10}
            font-weight="600"
            fill={lb.color}
          >
            {lb.text}
          </text>
        ))}
        <text x={PAD_L + PW / 2} y={H - 6} text-anchor="middle" font-size="11" fill="var(--ink2)">
          {scene.axes.xLabel}
        </text>
        <text
          x={14}
          y={PAD_T + PH / 2}
          text-anchor="middle"
          font-size="11"
          fill="var(--ink2)"
          transform={`rotate(-90 14 ${PAD_T + PH / 2})`}
        >
          {scene.axes.yLabel}
        </text>
      </svg>

      <div class="concept-legend">
        {scene.paths.filter((p) => p.label).map((p, i) => (
          <span key={i} class="concept-leg-item">
            <span class="concept-leg-swatch" style={{ background: p.color }} />
            {p.label}
          </span>
        ))}
        <span class="sub" style={{ marginLeft: "auto" }}>{scene.metricNote}</span>
      </div>

      <div class="concept-controls">
        <button
          type="button"
          class="ghost concept-play-btn"
          disabled={reduced}
          onClick={() => setPlaying((p) => !p)}
          title={reduced ? "Paused (prefers-reduced-motion)" : playing ? "Pause animation" : "Play animation"}
        >
          {reduced ? "Static (reduced motion)" : playing ? "Pause" : "Play"}
        </button>
        <label class="concept-slider">
          <span>Phase <b>{(phase * 100).toFixed(0)}%</b></span>
          <input
            type="range"
            min="0.12"
            max="1"
            step="0.02"
            value={phase}
            onInput={(e) => {
              setPlaying(false);
              setPhase(Number((e.target as HTMLInputElement).value));
            }}
          />
        </label>
        <label class="concept-slider">
          <span>{meta.sliderA.label} <b>{meta.sliderA.fmt(paramA)}</b></span>
          <input
            type="range"
            min={meta.sliderA.min}
            max={meta.sliderA.max}
            step={meta.sliderA.step}
            value={paramA}
            onInput={(e) => setParamA(Number((e.target as HTMLInputElement).value))}
          />
        </label>
        <label class="concept-slider">
          <span>{meta.sliderB.label} <b>{meta.sliderB.fmt(paramB)}</b></span>
          <input
            type="range"
            min={meta.sliderB.min}
            max={meta.sliderB.max}
            step={meta.sliderB.step}
            value={paramB}
            onInput={(e) => setParamB(Number((e.target as HTMLInputElement).value))}
          />
        </label>
      </div>
    </section>
  );
}
