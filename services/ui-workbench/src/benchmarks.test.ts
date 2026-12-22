import { describe, expect, it } from "vitest";
import { budgetPct, fmtBytesKiB, fmtMs, fmtThroughput } from "./benchmarks";

describe("M11 System Performance Benchmarks helpers", () => {
  it("formats latency values cleanly across ms and s", () => {
    expect(fmtMs(null)).toBe("—");
    expect(fmtMs(42.34)).toBe("42.3 ms");
    expect(fmtMs(1420)).toBe("1.42 s");
  });

  it("formats bundle sizes in KiB and throughput strings", () => {
    expect(fmtBytesKiB(216_540)).toBe("211.5 KiB");
    expect(fmtBytesKiB(undefined)).toBe("—");
    expect(fmtThroughput(487_710, 31.7)).toBe("487,710 rows/s (31.7 MiB/s)");
    expect(fmtThroughput(null)).toBe("—");
  });

  it("clamps budget utilization safely to [0, 100]", () => {
    expect(budgetPct(100, 200)).toBe(50);
    expect(budgetPct(250, 200)).toBe(100);
    expect(budgetPct(-5, 200)).toBe(0);
    expect(budgetPct(null, 200)).toBe(0);
  });
});
