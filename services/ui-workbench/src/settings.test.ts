import { describe, expect, it } from "vitest";
import { buildSurvivalFunnel, buildTokenCostSeries, estimatePreflight } from "./settings";

describe("settings token economics", () => {
  it("computes PAYG USD and ECB EUR costs accurately", () => {
    const r = estimatePreflight({
      attempts: 10,
      avgTokensIn: 2000,
      avgTokensOut: 1000,
      avgTokensThinking: 500,
      price: { usd_per_1m_input: 1.0, usd_per_1m_output: 4.0, usd_per_1m_thinking: 4.0 },
      eurUsdRate: 1.08,
      billingMode: "payg",
      avgLatencyS: 2.0,
    });
    expect(r.tokensTotal).toBe(35_000);
    // (20_000 * 1 + 10_000 * 4 + 5_000 * 4) / 1_000_000 = 0.08 USD
    expect(r.actualUsd).toBeCloseTo(0.08, 10);
    expect(r.actualEur).toBeCloseTo(0.08 / 1.08, 10);
    expect(r.seconds).toBeCloseTo(20.0, 6);
  });

  it("reports 0.00 actual cost in free_tier mode while keeping list price shadow", () => {
    const r = estimatePreflight({
      attempts: 5,
      avgTokensIn: 1000,
      avgTokensOut: 1000,
      avgTokensThinking: 0,
      price: { usd_per_1m_input: 0.5, usd_per_1m_output: 1.5, usd_per_1m_thinking: 0.0 },
      eurUsdRate: 1.1,
      billingMode: "free_tier",
    });
    expect(r.actualUsd).toBe(0);
    expect(r.actualEur).toBe(0);
    expect(r.listUsd).toBeCloseTo(0.01, 10);
    expect(r.listEur).toBeCloseTo(0.01 / 1.1, 10);
  });

  it("builds cumulative token cost series and validation survival funnel percentages", () => {
    const history = [
      {
        experiment_id: "exp-002",
        llm_model: "gemini-3.8-flash",
        finished_at: "2026-12-21T01:00:00Z",
        attempts: 6,
        tokens_total: 18000,
        causal_candidates: 3,
        staged_winners: 1,
        list_cost_eur: 0.04,
        actual_cost_eur: 0.04,
        stopped_reason: null,
      },
      {
        experiment_id: "exp-001",
        llm_model: "gemini-3.8-flash",
        finished_at: "2026-12-21T00:00:00Z",
        attempts: 4,
        tokens_total: 12000,
        causal_candidates: 2,
        staged_winners: 0,
        list_cost_eur: 0.02,
        actual_cost_eur: 0.02,
        stopped_reason: null,
      },
    ];
    const series = buildTokenCostSeries(history, "payg");
    expect(series).toHaveLength(2);
    expect(series[1].cumActualEur).toBeCloseTo(0.06, 10);
    const funnel = buildSurvivalFunnel({
      catalog_version: "v1",
      billing_mode: "payg",
      eur_usd_rate: 1.08,
      tokens_in: 20000,
      tokens_out: 10000,
      tokens_thinking: 0,
      tokens_total: 30000,
      attempts: 10,
      causal_candidates: 5,
      staged_winners: 1,
      list_cost_usd: 0.06,
      list_cost_eur: 0.06,
      total_cost_usd: 0.06,
      total_cost_eur: 0.06,
      eur_per_attempt: 0.006,
      eur_per_causal_candidate: 0.012,
      eur_per_staged_winner: 0.06,
      history,
    });
    expect(funnel.stages[1].pct).toBeCloseTo(50, 6);
    expect(funnel.stages[2].pct).toBeCloseTo(10, 6);
    expect(funnel.models[0].yieldPct).toBeCloseTo(50, 6);
  });
});
