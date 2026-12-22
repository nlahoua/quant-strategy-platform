import { describe, expect, it } from "vitest";
import {
  buildLineageLayout,
  buildNoveltyPoints,
  dsrHurdleSharpe,
  formatClassificationBadge,
  formatOperatorBadge,
  formatOutcomeTone,
  formatPlateauTone,
  formatReconciliationVerdict,
  fmtDelta,
} from "./data-health";

describe("data-health R&D outcome formatting", () => {
  it("maps every R&D validation outcome to the expected status tone", () => {
    expect(formatOutcomeTone("staged")).toBe("green");
    expect(formatOutcomeTone("timeout")).toBe("yellow");
    expect(formatOutcomeTone("redundant_clone")).toBe("yellow");
    expect(formatOutcomeTone("below_bar")).toBe("grey");
    expect(formatOutcomeTone("rejected_ast")).toBe("red");
    expect(formatOutcomeTone("rejected_sandbox")).toBe("red");
    expect(formatOutcomeTone("lookahead")).toBe("red");
  });

  it("formats evolutionary parent-vs-child deltas cleanly", () => {
    expect(fmtDelta(0.1234, 2)).toBe("+0.12");
    expect(fmtDelta(-15.5, 1, " bps")).toBe("-15.5 bps");
    expect(fmtDelta(null, 2)).toBe("–");
  });

  it("computes monotonically rising DSR hurdle Sharpe and lineage/novelty chart layouts", () => {
    expect(dsrHurdleSharpe(50)).toBeGreaterThan(dsrHurdleSharpe(5));
    const layout = buildLineageLayout(
      [{ seed_id: "strat-a", title: "Seed A", generation: 0, in_sample_dsr: 0.8 }],
      [
        {
          catalog_id: "cat-1",
          title: "Mut 1",
          outcome: "staged",
          status: "staged",
          generation: 1,
          evolution_mode: "mutation",
          parent_ids: ["strat-a"],
          in_sample_dsr: 0.97,
          max_corr_existing: 0.42,
          breakeven_bps: 28,
        },
      ],
    );
    expect(layout.nodes).toHaveLength(2);
    expect(layout.edges).toEqual([{ from: "strat-a", to: "cat-1", crossover: false, winner: true }]);
    const nov = buildNoveltyPoints([
      {
        catalog_id: "cat-1",
        outcome: "staged",
        status: "staged",
        generation: 1,
        evolution_mode: "mutation",
        parent_ids: [],
        in_sample_dsr: 0.97,
        max_corr_existing: 0.42,
        breakeven_bps: 28,
      },
    ]);
    expect(nov[0].promotable).toBe(true);
    expect(nov[0].orthogonality).toBeCloseTo(0.58, 6);
  });

  it("maps mutation operator ids, path classifications, and plateau scores cleanly", () => {
    expect(formatOperatorBadge("OP_DSP_FILTER_SWAP")).toBe("DSP Swap");
    expect(formatOperatorBadge("OP_ORTHOGONAL_DECOMP")).toBe("Residual/MODWT");
    expect(formatOperatorBadge("OP_REGIME_GATE")).toBe("Regime Gate");
    expect(formatOperatorBadge("OP_CROSS_SOURCE_ETF_MAP")).toBe("Cross-Source/ETF");
    expect(formatOperatorBadge("OP_FRICTION_TAX_HYSTERESIS")).toBe("Friction & Tax");
    expect(formatOperatorBadge("OP_ABLATION_PRUNE")).toBe("Ablation");
    expect(formatOperatorBadge("OP_CROSSOVER_BLEND")).toBe("Crossover A×B");

    expect(formatClassificationBadge("CHAMPION_UPGRADE", "champion_after_tax_and_dsr_upgrade")).toEqual({
      label: "Champion Upgrade",
      tone: "green",
    });
    expect(formatClassificationBadge("ORTHOGONAL_OFFSPRING", "orthogonal_positive_dsr_and_portfolio_gain")).toEqual({
      label: "Orthogonal Offspring",
      tone: "green",
    });
    expect(formatClassificationBadge("REJECTED_MUTANT", "fragile_peak")).toEqual({
      label: "Rejected: Fragile Peak",
      tone: "red",
    });
    expect(formatClassificationBadge("REJECTED_MUTANT", "clone_without_upgrade_gain").tone).toBe("yellow");

    expect(formatPlateauTone(0.87, true)).toBe("green");
    expect(formatPlateauTone(0.60, false)).toBe("yellow");
    expect(formatPlateauTone(0.48, false)).toBe("red");
    expect(formatPlateauTone(null, false)).toBe("grey");
  });

  it("positions multi-generation G0-G3 chains across 4 columns, filters clutter, and prevents label overlap", () => {
    const seeds = [{ seed_id: "strat-s1", title: "Cluster Mom", generation: 0, in_sample_dsr: 0.7 }];
    const entries = [
      {
        catalog_id: "M02-G1",
        title: "MODWT",
        outcome: "staged",
        status: "staged",
        generation: 1,
        evolution_mode: "mutation",
        operator_id: "OP_ORTHOGONAL_DECOMP",
        classification: "ORTHOGONAL_OFFSPRING",
        parent_ids: ["strat-s1"],
        in_sample_dsr: 0.83,
      },
      {
        catalog_id: "M11-G2",
        title: "Regime",
        outcome: "staged",
        status: "staged",
        generation: 2,
        evolution_mode: "mutation",
        operator_id: "OP_REGIME_GATE",
        classification: "CHAMPION_UPGRADE",
        parent_ids: ["M02-G1"],
        in_sample_dsr: 0.89,
      },
      {
        catalog_id: "M16-G3",
        title: "Tax",
        outcome: "below_bar",
        status: "catalog",
        generation: 3,
        evolution_mode: "crossover",
        operator_id: "OP_CROSSOVER_BLEND",
        classification: "REJECTED_MUTANT",
        parent_ids: ["M11-G2", "strat-s1"],
        in_sample_dsr: 0.84,
      },
      ...Array.from({ length: 24 }, (_, i) => ({
        catalog_id: `legacy:${i}`,
        title: `Legacy ${i}`,
        outcome: "below_bar",
        status: "catalog",
        generation: 1,
        evolution_mode: "mutation",
        parent_ids: ["strat-s1"],
        in_sample_dsr: 0.1,
      })),
    ];

    const chains = buildLineageLayout(seeds, entries, 640, 240, "chains");
    const byId = new Map(chains.nodes.map((n) => [n.id, n]));
    expect(chains.nodes).toHaveLength(4); // Legacy clutter filtered out
    expect(byId.get("strat-s1")!.x).toBeLessThan(byId.get("M02-G1")!.x);
    expect(byId.get("M02-G1")!.x).toBeLessThan(byId.get("M11-G2")!.x);
    expect(byId.get("M11-G2")!.x).toBeLessThan(byId.get("M16-G3")!.x);
    expect(chains.edges.some((e) => e.to === "M16-G3" && e.crossover)).toBe(true);

    const all = buildLineageLayout(seeds, entries, 640, 240, "all");
    const g1Labels = all.nodes.filter((n) => n.gen === 1 && n.showLabel);
    expect(g1Labels.length).toBeLessThan(15); // Overlapping labels suppressed cleanly
  });

  it("formats live reconciliation EUR benchmark verdicts", () => {
    expect(formatReconciliationVerdict("CORE_PASSIVE_ANCHOR")).toEqual({ label: "Passive Anchor", tone: "grey" });
    expect(formatReconciliationVerdict("RECOMMENDED_SHADOW_SLEEVE")).toEqual({
      label: "Recommended Shadow",
      tone: "green",
    });
    expect(formatReconciliationVerdict("TRAILS_PASSIVE_BENCHMARK")).toEqual({
      label: "Trails Benchmark",
      tone: "red",
    });
    expect(formatReconciliationVerdict("DOWNGRADE_WATCH")).toEqual({ label: "Watch", tone: "yellow" });
  });

  it("positions 5-column G0-G4 lineage DAG monotonically with >= 17 px label separation", () => {
    const seeds = [{ seed_id: "strat-macro", title: "Macro ETF", generation: 0, in_sample_dsr: 0.7 }];
    const entries = [
      {
        catalog_id: "M20-G1",
        title: "SS",
        outcome: "staged",
        status: "staged",
        generation: 1,
        evolution_mode: "mutation",
        operator_id: "OP_DSP_FILTER_SWAP",
        classification: "ORTHOGONAL_OFFSPRING",
        parent_ids: ["strat-macro"],
        in_sample_dsr: 0.75,
      },
      {
        catalog_id: "M22-G2",
        title: "Gate",
        outcome: "staged",
        status: "staged",
        generation: 2,
        evolution_mode: "mutation",
        operator_id: "OP_REGIME_GATE",
        classification: "CHAMPION_UPGRADE",
        parent_ids: ["M20-G1"],
        in_sample_dsr: 0.81,
      },
      {
        catalog_id: "M25-G3",
        title: "Tax",
        outcome: "staged",
        status: "staged",
        generation: 3,
        evolution_mode: "mutation",
        operator_id: "OP_FRICTION_TAX_HYSTERESIS",
        classification: "CHAMPION_UPGRADE",
        parent_ids: ["M22-G2"],
        in_sample_dsr: 0.85,
      },
      {
        catalog_id: "M26-G4",
        title: "Prune",
        outcome: "staged",
        status: "staged",
        generation: 4,
        evolution_mode: "mutation",
        operator_id: "OP_ABLATION_PRUNE",
        classification: "CHAMPION_UPGRADE",
        parent_ids: ["M25-G3"],
        in_sample_dsr: 0.86,
      },
    ];
    const layout = buildLineageLayout(seeds, entries, 700, 272, "chains");
    const byId = new Map(layout.nodes.map((n) => [n.id, n]));
    expect(byId.get("strat-macro")!.x).toBeLessThan(byId.get("M20-G1")!.x);
    expect(byId.get("M20-G1")!.x).toBeLessThan(byId.get("M22-G2")!.x);
    expect(byId.get("M22-G2")!.x).toBeLessThan(byId.get("M25-G3")!.x);
    expect(byId.get("M25-G3")!.x).toBeLessThan(byId.get("M26-G4")!.x);
    for (let g = 0; g <= 4; g++) {
      const ys = layout.nodes.filter((n) => n.gen === g && n.showLabel).map((n) => n.y).sort((a, b) => a - b);
      for (let i = 1; i < ys.length; i++) {
        expect(ys[i] - ys[i - 1]).toBeGreaterThanOrEqual(17);
      }
    }
  });
});
