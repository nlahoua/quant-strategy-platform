import { describe, expect, it } from "vitest";
import {
  activeTicker,
  clampScrubberTs,
  formatNullableCount,
  formatNullableSharePct,
  methodBadgeMeta,
  sentimentMeta,
} from "./terminal";

describe("M10 Market Intelligence Terminal helpers", () => {
  it("keeps unknown trade counts rendered as dash, never zero", () => {
    expect(formatNullableCount(null)).toBe("—");
    expect(formatNullableCount(undefined)).toBe("—");
    expect(formatNullableCount(Number.NaN)).toBe("—");
    expect(formatNullableCount(1234)).toBe("1,234");
    expect(formatNullableSharePct(null)).toBe("—");
    expect(formatNullableSharePct(undefined)).toBe("—");
    expect(formatNullableSharePct(0.1234)).toBe("12.3%");
  });

  it("clamps intraday scrubber strictly to <= as_of", () => {
    expect(clampScrubberTs("2026-11-30T19:00:00Z", "2026-11-30T17:00:00Z")).toBe("2026-11-30T17:00:00Z");
    expect(clampScrubberTs("2026-11-30T15:00:00Z", "2026-11-30T17:00:00Z")).toBe("2026-11-30T15:00:00.000Z");
    expect(clampScrubberTs(null, "2026-11-30T17:00:00Z")).toBe("2026-11-30T17:00:00Z");
  });

  it("maps sentiment scores to accessible icon+text labels with custom thresholds", () => {
    expect(sentimentMeta(0.75)).toMatchObject({ label: "Bullish", icon: "▲" });
    expect(sentimentMeta(0.35)).toMatchObject({ label: "Slightly Bullish", icon: "↗" });
    expect(sentimentMeta(0.05)).toMatchObject({ label: "Neutral", icon: "●" });
    expect(sentimentMeta(-0.35)).toMatchObject({ label: "Slightly Bearish", icon: "↘" });
    expect(sentimentMeta(-0.8)).toMatchObject({ label: "Bearish", icon: "▼" });
    expect(sentimentMeta(0.35, 0.4, 0.7)).toMatchObject({ label: "Neutral", icon: "●" });
  });

  it("labels every flow estimation method explicitly with icon+text", () => {
    expect(methodBadgeMeta("measured").label).toBe("Measured");
    expect(methodBadgeMeta("estimated").label).toContain("BVC");
    expect(methodBadgeMeta("simulated").label).toBe("Simulated");
    expect(methodBadgeMeta("options_premium").label).toBe("Options");
    expect(methodBadgeMeta("portfolio_holding").label).toBe("Holding");
  });

  it("shares activeTicker signal cleanly", () => {
    activeTicker.value = "ASML.AS";
    expect(activeTicker.value).toBe("ASML.AS");
    activeTicker.value = "MSFT";
  });
});
