import { describe, expect, it } from "vitest";
import { normalize, project, type StageScene } from "./stage3d";

describe("stage3d math", () => {
  it("normalizes values into [-1, 1] and maps constant series to 0", () => {
    expect(normalize([10, 20, 30])).toEqual([-1, 0, 1]);
    expect(normalize([5, 5, 5])).toEqual([0, 0, 0]);
    expect(normalize([])).toEqual([]);
  });

  it("projects origin to canvas center deterministically with finite outputs", () => {
    const a = project([0, 0, 0], 0.6, 0.35, 640, 320);
    const b = project([0, 0, 0], 0.6, 0.35, 640, 320);
    expect(a).toEqual(b);
    expect(a[0]).toBeCloseTo(320, 9);
    expect(a[1]).toBeCloseTo(160, 9);
    expect(a[2]).toBeCloseTo(0, 9);

    const c = project([1, -1, 1], 1.1, -0.4, 640, 320);
    expect(c.every((v) => Number.isFinite(v))).toBe(true);
  });

  it("accepts all 5 typed StageScene variants cleanly", () => {
    const scenes: StageScene[] = [
      {
        kind: "risk",
        axes: ["Vol", "CAGR", "BE"],
        tickLabels: { x: ["0%", "15%", "30%"], y: ["-10%", "20%", "50%"], z: ["0", "50", "100"] },
        points: [{ id: "a", label: "A", x: 0, y: 0.2, z: -0.1, size: 8, color: "#06b6d4", meta: "SR 1.2" }],
      },
      {
        kind: "radar",
        axes: ["DSR", "Sharpe", "1-|MDD|", "Cost BE", "1-PBO", "Sortino"],
        layers: [{ id: "l1", label: "S4", zLevel: 0.8, values: [0.6, 0.7, 0.8, 0.5, 0.9, 0.6], color: "#3b82f6" }],
      },
      {
        kind: "surface",
        axes: ["Time", "Amp", "Scale"],
        rowLabels: ["D1", "D2"],
        grid: [[0, 0.5], [-0.4, 0.8]],
        pins: [{ id: "MSFT", label: "MSFT", row: 1, col: 1, z: 0.8, color: "#10b981" }],
      },
      {
        kind: "graph3d",
        nodes: [
          { id: "SPY", label: "SPY", x: -0.3, y: 0.2, z: 0, size: 8, color: "#10b981" },
          { id: "QQQ", label: "QQQ", x: 0.4, y: -0.3, z: 0.2, size: 7, color: "#ef4444" },
        ],
        edges: [{ a: "SPY", b: "QQQ", weight: 0.85 }],
      },
      { kind: "vault", planes: [{ id: "e", label: "qsp_edge", level: 3, nodes: [{ id: "gw", label: "gw", ok: true }] }] },
    ];
    expect(scenes.map((s) => s.kind)).toEqual(["risk", "radar", "surface", "graph3d", "vault"]);
  });
});
