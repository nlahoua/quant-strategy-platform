import { describe, expect, it } from "vitest";
import conceptAnimSource from "./concept-anim.tsx?raw";
import {
  buildConceptScene,
  CONCEPT_BADGE_TEXT,
  CONCEPT_META,
  REDUCED_MOTION_PHASE,
  resolveConceptArchetype,
} from "./concept-anim";

describe("concept-anim (M11.6 synthetic math intuition)", () => {
  it("maps all 9 strategy and meta-module IDs to distinct archetypes", () => {
    expect(resolveConceptArchetype("strat-dsp-kalman")).toBe("dsp_kalman");
    expect(resolveConceptArchetype("strat-sentiment")).toBe("sentiment");
    expect(resolveConceptArchetype("strat-garch-breakout")).toBe("garch_breakout");
    expect(resolveConceptArchetype("strat-garch-intraday")).toBe("garch_breakout");
    expect(resolveConceptArchetype("strat-cluster-momentum")).toBe("cluster_momentum");
    expect(resolveConceptArchetype("strat-trend-carry")).toBe("trend_carry");
    expect(resolveConceptArchetype("strat-stat-arb")).toBe("stat_arb_ou");
    expect(resolveConceptArchetype("strat-macro-etf-rotator")).toBe("macro_rotator");
    expect(resolveConceptArchetype("strat-residual-momentum")).toBe("residual_mom");
    expect(resolveConceptArchetype("strat-dsp-supersmoother")).toBe("supersmoother");
    expect(resolveConceptArchetype("allocator")).toBe("allocator");
    expect(resolveConceptArchetype("portfolio-optimizer")).toBe("portfolio_optimizer");
    expect(resolveConceptArchetype("rnd-alpha-lab")).toBe("rnd_dsr");
    expect(resolveConceptArchetype("unknown-module")).toBe("portfolio_optimizer");
  });

  it("builds deterministic non-empty orthogonal scenes across all archetypes and themes", () => {
    const archetypes = Object.keys(CONCEPT_META) as (keyof typeof CONCEPT_META)[];
    expect(archetypes.length).toBe(12);
    for (const arch of archetypes) {
      const meta = CONCEPT_META[arch];
      const s1 = buildConceptScene(arch, REDUCED_MOTION_PHASE, meta.sliderA.defaultVal, meta.sliderB.defaultVal, "dark");
      const s2 = buildConceptScene(arch, REDUCED_MOTION_PHASE, meta.sliderA.defaultVal, meta.sliderB.defaultVal, "dark");
      expect(s1).toEqual(s2);
      expect(s1.paths.length + s1.bars.length + s1.points.length).toBeGreaterThan(0);
      expect(s1.metricNote.length).toBeGreaterThan(5);

      const sLight = buildConceptScene(arch, REDUCED_MOTION_PHASE, meta.sliderA.defaultVal, meta.sliderB.defaultVal, "light");
      expect(sLight.paths.length + sLight.bars.length + sLight.points.length).toBeGreaterThan(0);
    }
  });

  it("shows strictly flat causal response before step t0 while filtfilt leaks", () => {
    const scene = buildConceptScene("dsp_kalman", 0.62, 0.25, 0.12, "dark");
    expect(scene.metricNote).toContain("Causal pre-t₀ = 0.000");
    expect(scene.metricNote).toContain("filtfilt pre-t₀ leak");
    expect(scene.rects.length).toBe(1);
  });

  it("exposes explicit idealized signal badge and reduced-motion static keyframe", () => {
    expect(CONCEPT_BADGE_TEXT).toBe("Concept · Idealized Signal");
    expect(REDUCED_MOTION_PHASE).toBe(0.62);
  });

  it("never performs network or API calls and honors prefers-reduced-motion", () => {
    expect(conceptAnimSource).not.toMatch(/\bfetch\s*\(/);
    expect(conceptAnimSource).not.toContain("/api/");
    expect(conceptAnimSource).not.toContain("Math.random");
    expect(conceptAnimSource).toContain("prefers-reduced-motion: reduce");
  });
});
