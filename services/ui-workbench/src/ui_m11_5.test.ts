import { afterEach, describe, expect, it, vi } from "vitest";
import { api, invalidateApiCache, setAdminToken } from "./api";
import { placeScatterLabels } from "./overview";
import { returnColor, tileUsesDarkText } from "./terminal";

describe("placeScatterLabels (M11.5 institutional Scatter2D)", () => {
  it("keeps dense cluster labels pairwise non-overlapping and flips outlier labels inside bounds", () => {
    const items = [
      { id: "garch-bo", label: "GARCH Bkout · 2.08", x: 700, y: 42, r: 12 },
      { id: "attn", label: "Attention · 1.51", x: 240, y: 182, r: 10 },
      { id: "alloc", label: "Allocator S4 · 0.82", x: 230, y: 188, r: 8 },
      { id: "mom", label: "Cluster Mom · 1.17", x: 310, y: 178, r: 9 },
      { id: "dsp", label: "DSP Kalman · 0.60", x: 255, y: 204, r: 7 },
      { id: "trend", label: "Trend+Carry · 0.46", x: 268, y: 208, r: 7 },
      { id: "opt", label: "Port. Opt · 0.90", x: 315, y: 238, r: 8 },
      { id: "intra", label: "GARCH Intra · -2.71", x: 190, y: 250, r: 12 },
    ];
    const bounds = { left: 66, right: 750, top: 30, bottom: 262 };
    const placed = placeScatterLabels(items, bounds, 19);

    const garch = placed.find((p) => p.id === "garch-bo");
    expect(garch).toBeDefined();
    expect(garch!.side).toBe("left");
    expect(garch!.boxX + garch!.width).toBeLessThanOrEqual(bounds.right);

    for (const p of placed) {
      expect(p.boxX).toBeGreaterThanOrEqual(bounds.left);
      expect(p.boxX + p.width).toBeLessThanOrEqual(bounds.right);
      expect(p.boxY).toBeGreaterThanOrEqual(bounds.top);
      expect(p.boxY + p.height).toBeLessThanOrEqual(bounds.bottom);
    }

    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const overlapX = a.boxX < b.boxX + b.width + 2 && b.boxX < a.boxX + a.width + 2;
        const overlapY = a.boxY < b.boxY + b.height + 1 && b.boxY < a.boxY + a.height + 1;
        expect(overlapX && overlapY).toBe(false);
      }
    }
  });
});

describe("api.ts GET cache & Privacy Invariant 13 token boundary", () => {
  afterEach(() => {
    setAdminToken(null);
    invalidateApiCache();
    vi.restoreAllMocks();
  });

  it("deduplicates/caches identical GETs and wipes immediately on operator lock/unlock", async () => {
    const mockFetch = vi.fn(async () =>
      new Response(JSON.stringify({ mode: "simulated", rng_seed: 2026, active_snapshots: {}, replay_snapshot: null }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", mockFetch);

    await api.state();
    await api.state();
    expect(mockFetch).toHaveBeenCalledTimes(1);

    // Operator unlock wipes cached viewer responses immediately.
    setAdminToken("test-ram-token");
    await api.state();
    expect(mockFetch).toHaveBeenCalledTimes(2);

    // Operator lock wipes cached admin responses immediately.
    setAdminToken(null);
    await api.state();
    expect(mockFetch).toHaveBeenCalledTimes(3);
  });
});

describe("tileUsesDarkText (M11.5 Market Map WCAG AA contrast)", () => {
  it("picks dark ink on pale light-theme tiles and light ink on dark/saturated tiles", () => {
    expect(tileUsesDarkText(returnColor(0.0032, "light"))).toBe(true);
    expect(tileUsesDarkText(returnColor(0.038, "light"))).toBe(false);
    expect(tileUsesDarkText(returnColor(0.0032, "dark"))).toBe(false);
  });
});
