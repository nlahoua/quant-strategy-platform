import { describe, expect, it } from "vitest";
import type { DspIndexSeries } from "./api";
import { rebaseBenchmarkSeries } from "./charts";
import { layoutMstNodes, residualColor } from "./dsp-lab";

describe("M8.6 benchmark overlay re-basing & DSP Signal Lab helpers", () => {
  it("re-bases benchmark index equity curves to 1.0 within the visible window", () => {
    const idx: DspIndexSeries[] = [
      {
        id: "sp500",
        label: "S&P 500",
        color: "#60a5fa",
        proxy: "SIM200 EW proxy",
        n: 4,
        t: [100, 200, 300, 400],
        v: [2.0, 4.0, 3.0, 5.0],
        d: [0.0, 0.0, -0.25, 0.0],
      },
    ];
    const out = rebaseBenchmarkSeries(idx, ["sp500"], 200, 400);
    expect(out.length).toBe(1);
    expect(out[0].module_id).toBe("bench:sp500");
    expect(out[0].equity.t).toEqual([200, 300, 400]);
    expect(out[0].equity.v).toEqual([1.0, 0.75, 1.25]);
    expect(out[0].drawdown.v).toEqual([0.0, -0.25, 0.0]);
  });

  it("ignores unselected benchmarks and short windows", () => {
    const idx: DspIndexSeries[] = [
      { id: "btc", label: "BTC", color: "#f97316", proxy: "SIMBTC", n: 2, t: [10, 20], v: [1.0, 1.5], d: [0, 0] },
    ];
    expect(rebaseBenchmarkSeries(idx, ["sp500"])).toEqual([]);
    expect(rebaseBenchmarkSeries(idx, ["btc"], 20, 30)).toEqual([]);
  });

  it("lays out MST nodes deterministically with highest-degree hub centered", () => {
    const nodes = [
      { id: "A", signal: 0.2, laplacian_residual: 0.1, smoothed_signal: 0.1, degree: 0.5 },
      { id: "HUB", signal: 1.1, laplacian_residual: -0.2, smoothed_signal: 0.9, degree: 3.1 },
      { id: "B", signal: -0.5, laplacian_residual: -0.4, smoothed_signal: -0.1, degree: 0.8 },
    ];
    const p1 = layoutMstNodes(nodes, 520, 290);
    const p2 = layoutMstNodes(nodes, 520, 290);
    expect(p1).toEqual(p2);
    expect(p1.HUB).toEqual({ x: 260, y: 145 });
    expect(p1.A.x).toBeGreaterThan(0);
    expect(p1.B.y).toBeGreaterThan(0);
  });

  it("maps Laplacian residuals to valid rgb color strings", () => {
    expect(residualColor(1.5)).toMatch(/^rgb\(/);
    expect(residualColor(-1.5)).toMatch(/^rgb\(/);
  });
});
