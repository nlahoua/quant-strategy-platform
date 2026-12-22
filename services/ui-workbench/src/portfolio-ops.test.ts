import { describe, expect, it } from "vitest";
import {
  executionVenueHint,
  formatOrderChecklistCsv,
  formatOrderChecklistMarkdown,
  parseBrokerCsvLocal,
  SYNTHETIC_DEMO_CSV,
  validateIsinLuhn,
} from "./portfolio-ops";

describe("portfolio-ops (client-side CSV validator & order ticket)", () => {
  it("validates ISO-6166 ISIN check digits identically to Python", () => {
    expect(validateIsinLuhn("US0378331005")).toBe(true);
    expect(validateIsinLuhn("IE00B4L5Y983")).toBe(true);
    expect(validateIsinLuhn("US0378331006")).toBe(false);
    expect(validateIsinLuhn("INVALID")).toBe(false);
  });

  it("parses German-formatted CSV locally with check-digit and duplicate warnings", () => {
    const res = parseBrokerCsvLocal(SYNTHETIC_DEMO_CSV + "\nApple Dup;US0378331005;AAPL;1;200,00;200,00;5,0;Equity", "demo_local");
    expect(res.broker).toBe("ing");
    expect(res.delimiter).toBe(";");
    expect(res.validIsinCount).toBe(3);
    expect(res.duplicateKeys).toEqual(["US0378331005"]);
    expect(res.totalEur).toBeCloseTo(5300, 2);
    expect(res.warnings.some((w) => w.includes("ISO-6166 check digit"))).toBe(true);
    expect(res.warnings.some((w) => w.includes("duplicate holding key"))).toBe(true);
    expect(res.toml).toContain('id               = "demo_local"');
    expect(res.toml).toContain('symbol                = "IWDA.AS"');
  });

  it("formats actionable markdown and CSV broker checklists", () => {
    const prop = {
      method: "erc",
      trade_count: 1,
      total_fees_eur: 1,
      estimated_tax_eur: 12.5,
      net_friction_eur: 13.5,
      positions: [
        {
          symbol: "IWDA.AS",
          isin: "IE00B4L5Y983",
          action: "buy",
          status: "tradable",
          current_eur: 1000,
          target_eur: 1500,
          delta_eur: 500,
          realized_gain_eur: 0,
          last_price_eur: 100,
          est_shares: 5,
          teilfreistellung_rate: 0.3,
          estimated_tax_eur: 0,
        },
        {
          symbol: "HOLD",
          action: "hold",
          status: "core_hold",
          current_eur: 500,
          target_eur: 500,
          delta_eur: 0,
          realized_gain_eur: 0,
        },
      ],
    };
    const md = formatOrderChecklistMarkdown(prop, "demo_main", "2026-12-22T00:00:00Z", true, false);
    expect(md).toContain("IE00B4L5Y983");
    expect(md).toContain("5.0000");
    expect(md).toContain("13.50 €");
    expect(md).not.toContain("| HOLD |");
    const csv = formatOrderChecklistCsv(prop);
    expect(csv.split("\n")).toHaveLength(2);
    expect(csv).toContain("BUY,IWDA.AS,IE00B4L5Y983");
  });

  it("maps venue and spread execution windows by market session", () => {
    expect(executionVenueHint("VWCE.DE").label).toContain("15:30–17:30 CET");
    expect(executionVenueHint("AAPL").label).toContain("15:30–17:30 CET");
    expect(executionVenueHint("XEON.DE").label).toContain("09:00–17:30 CET");
    expect(executionVenueHint("AZN.L").label).toContain("GBp/GBP");
    expect(executionVenueHint("BTCUSDT").label).toContain("24/7 Spot Limit");
  });

  it("rejects garbage pipe-delimited CSV and never synthesizes POS_1 rows", () => {
    expect(() => parseBrokerCsvLocal("foo|bar|baz\n1|2|3\nx|y|z")).toThrow(/Unrecognized CSV header/);
  });

  it("locks invalid ISIN checksums and zero-valuation rows as non_tradable", () => {
    const csv = [
      "Name;ISIN;Symbol;Stück;Kurs;Kurswert",
      "Bad Checksum;IE00BK5BQT89;BAD1;10;100,00;1000,00",
      "Zero Price;IE00B4L5Y983;ZERO;5;0,00;0,00",
    ].join("\n");
    const res = parseBrokerCsvLocal(csv, "torture_test");
    expect(res.positions[0].status).toBe("non_tradable");
    expect(res.positions[0].isinValid).toBe(false);
    expect(res.positions[1].status).toBe("non_tradable");
    expect(res.zeroLockedCount).toBe(1);
    expect(res.warnings.some((w) => w.includes("invalid ISO-6166"))).toBe(true);
    expect(res.warnings.some((w) => w.includes("zero price/valuation"))).toBe(true);
  });

  it("infers UCITS and money-market ETFs as etf when Asset Type is omitted", () => {
    const csv = [
      "Name;ISIN;Wert",
      "Xtrackers II EUR Overnight Rate Swap;LU0290358497;1500,00",
      "Unknown Instrument;DE0007164600;800,00",
    ].join("\n");
    const res = parseBrokerCsvLocal(csv, "etf_infer");
    expect(res.positions[0].assetClass).toBe("etf");
    expect(res.positions[1].assetClass).toBe("equity");
  });
});
