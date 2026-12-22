# Memo: `simulator`, synthetic market with known ground truth (v0.1.0)

**Purpose:** the simulator is a source whose truth is known, so every downstream claim can be checked.
If a strategy "finds" an edge on `SIMNOISE`, the pipeline is broken. If the DSR passes 20 % of
pure-noise strategies, the statistics are broken. The simulator makes both failures measurable.

## What it produces (seed 2026)

| Capability | Content |
|---|---|
| `crypto.spot.ohlcv` | 2024-12-01 → 2026-12-01: 5-minute bars for **SIMBTC**, **SIMETH** and **SIMNOISE**, GARCH-type volatility with calm and stress regimes (ω × 0.6 / × 2.5) |
| `crypto.perp.funding` | 8-hourly funding rates for SIMBTC and SIMETH |
| `macro.us.rates` | a DTB3-style risk-free rate from 2010 (anchored to the real path: near zero until 2015, 2.4 % at the end of 2018, near zero again in 2020–21, 5.3 % in 2023); `knowledge_time` = event time + 1 day, like a real publication lag |
| `equities.us.ohlcv` (M4) | 2010-01-04 → 2026-11-30: daily OHLCV bars of **260 names** (`EQ001`–`EQ260`, 11 sectors), bars at the 21:00 UTC close |
| `equities.us.universe` (M4) | membership events of the index **SIM200** (200 members): quarterly reviews on the third Friday of Mar/Jun/Sep/Dec, known 0–3 days later |
| `equities.us.factors` (M4) | daily MKT_RF, SMB, HML, RMW, CMA, MOM and RF, published with a **60-day lag** like the Kenneth French library |
| `alt.attention.pageviews` (M5) | 2015-07-01 → 2026-11-30: daily page views of the company articles (`Sim_Corp_001` …), stamped at 00:00 UTC and published **36 h** later, like the Wikimedia per-article API; 238 of 260 names have an article |

The equity market draws from its own seed stream (`SeedSequence([seed, 4242])`). The crypto partitions stay bit
for bit what they were in M3 (`verify_m4` EQ compares the partition digests). The rate series keeps its crypto-era
values and gains the 2010–2024 history in front.

The page views draw from a third stream (`SeedSequence([seed, 4343])`) and read the equity generator's hidden state
without drawing from its stream, so every M4 partition stays bit for bit identical (`verify_m5` AT compares the
digests of all six capabilities with the M4 snapshot).

## Planted ground truth

| Mechanism | Where | Detected by |
|---|---|---|
| Breakout continuation (κ = 0.20, decay 0.98, 2σ trigger) and a small trend drift | SIMBTC | `strat-garch-breakout` |
| Trend drift | SIMETH | `strat-trend-carry` |
| Nothing at all | SIMNOISE | negative control |
| One **revision**: 2026-03-12 14:05 printed × 1.08, corrected 48 h later | SIMBTC | gate G3 (bitemporal time travel) |
| Three malformed rows | various | data-hub quarantine (schema and bitemporal validation) |
| **Momentum**: a monthly AR(1) drift per name (φ = 0.92, σ = 10 % p.a.), so past winners keep winning for months | equities | `strat-cluster-momentum`, the MOM factor (≈ 5 % p.a.) |
| **Survivorship**: each review drops the weakest member by trailing 12-month return and adds the strongest non-member; half of the dropped names are delisted after a 15-session decline of −3 % a day and print no more bars (33 of 260) | equities | the tutorial → hardened waterfall of S1: today's list inflates the Sharpe |
| Factor structure: GARCH market factor, Student-t style factors, betas and loadings per name, idiosyncratic GARCH-t(5) noise | equities | FF5 + MOM attribution in every evaluation |
| **Abnormal attention**: each month a name's views shift by a component (σ = 0.20 log points) that loads 0.09 on the name's residual return of the **next** month and 0.045 on the month after, in cross-sectional z units (Da, Engelberg & Gao 2011, with a known strength and decay) | page views | `strat-sentiment`: research IC 0.036 (t 4.3), decaying to 0.015 and −0.008 at 2 and 3 months |
| **Size, not news, sets the level**: views scale with market cap (elasticity 0.7) plus a slowly wandering name level, so the raw count ranks big companies first and forecasts nothing | page views | the course step of S2's waterfall: IC 0.016 for the engagement level |
| **News reaction**: views jump after moves beyond 2σ and fade with a 1.5-day half-life; weekends −18 %, AR(1) daily noise, a platform decline of −3 % a year | page views | a confounder the abnormal signal has to survive |
| **Coverage gaps**: 6 % of names have no article, 10 % of articles start up to four years late, 0.4 % of days are missing, a delisted name's series ends a month after its last bar | page views | S2's coverage ratio (≈ 90 % of the point-in-time members carry a signal) |

## Isolation

The simulator sits on `qsp_ingest` only. It has no internet access and cannot reach any strategy, as
gate G1 checks. It writes through ingest sessions, and the data-hub turns those into a content-addressed
snapshot (SHA-256 per partition plus a Merkle root).

## Calibration (gate G5, n = 400 per experiment)

- **False positives on pure noise:** 5.25 % (3.5 % on heavy-tailed GARCH noise), inside the ±2σ band of 2.8–7.2 % around α = 5 %.
- **Best-of-20 noise strategies:** 66 % look "significant" by uncorrected PSR; after the Deflated
  Sharpe, **0.0 %**. The DSR is conservative here: it errs towards rejecting.
- **Power:** a planted Sharpe of 3 is detected in 100 % of runs.

## M10 Market Intelligence Ground Truth (`SeedSequence([seed, 10101])`)

Independent RNG stream `10101` ensures all M0–M8.6 partitions remain bit-identical. No faulty rows are injected
in the M10 stream so M2's `quarantined == 3` invariant stays untouched.

| Capability | Content |
|---|---|
| `market.intraday.ohlcv` | 1-minute bars (exchange hours per region, U-shaped intraday volume, GARCH volatility, `knowledge_time = event_time + 1s` strictly `> event_time`) for the public `demo_portfolio.toml` universe + `SIMBTC`/`SIMETH` |
| `market.flow.aggregates` | 1-minute order-flow aggregates (`method = "simulated"`, `trade_count` populated, `knowledge_time = event_time + 1s`) |
| `market.news.events` | Bitemporal news wire with deterministic `qsp-finlex-vader` sentiment scores and rule-based topic tags |

Planted M10 ground truths:
1. **Flow Lead Signals:** bullish burst on `AAPL` (`2026-11-30T16:00:00Z`, `flow_ratio ≈ 0.88`, followed by `+1.2%` 15m drift) and bearish burst on `SIMBTC` (`2026-11-30T15:00:00Z`, `flow_ratio ≈ 0.12`, followed by `-1.2%` 15m drift).
2. **News Catalysts:** positive `ASML.AS` catalyst (`news-sim-cat-pos-01`, `knowledge_time = 2026-11-30T14:15:00Z`, `+2.4%` 30m drift) and negative `LHA.DE` catalyst (`news-sim-cat-neg-01`, `knowledge_time = 2026-11-30T13:30:00Z`, `-2.2%` 30m drift).
3. **Noise News (Negative Control):** 12 neutral notices (`news-sim-noise-01..12`) with zero planted post-news drift.
4. **Backdated News (`G10` Causality):** `news-sim-backdated-01` (`MSFT`, `event_time = 2026-11-30T09:15:00Z`, `knowledge_time = 2026-11-30T16:45:00Z`) — invisible for any `as_of < 16:45:00Z`, visible at/after `16:45:00Z`.
