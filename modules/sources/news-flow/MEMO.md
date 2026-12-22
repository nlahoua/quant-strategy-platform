# Memo: `news-flow`, bitemporal public news & catalyst source (v0.1.0)

**Purpose:** Provides strictly causal, bitemporal news events (`market.news.events`) in `online` mode from
public RSS/Atom wires without requiring any API key or LLM endpoint.

## Feeds & Egress Allowlist (`Contract 1.3`)

| Feed | Host (`egress.allow`) | Gate |
|---|---|---|
| Yahoo Finance RSS | `feeds.finance.yahoo.com` | keyless |
| CoinDesk Crypto RSS | `www.coindesk.com` | keyless |
| SEC EDGAR 8-K Atom | `www.sec.gov` | requires `QSP_HTTP_CONTACT` (skipped cleanly when unset) |

## Bitemporal Timestamp Semantics
- `event_time`: publisher timestamp parsed to UTC (`pubDate` / `updated`).
- `knowledge_time`: platform first-seen UTC timestamp, clamped so `knowledge_time >= event_time`.
- Late-disclosed or backdated filings therefore remain **invisible** for any query with `as_of < knowledge_time`.

## Privacy Invariant 13
- Zero filesystem mounts and zero access to `config/portfolios/*`.
- Uses only a hardcoded public benchmark ticker dictionary (`AAPL`, `MSFT`, `NVDA`, `JPM`, `XOM`, `SPY`, `QQQ`, `BTCUSDT`, `ETHUSDT`).
- Zero symbol or headline labels in Prometheus metrics.

## Deterministic CPU Sentiment Scorer (`qsp-finlex-vader` `1.0.0`)
Scores headline and summary locally on CPU into `[-1.0, 1.0]` using a curated financial lexicon, domain
bigrams, 3-token negation reversal (`-0.74`), intensifier scaling, and `but`-clause weighting. Topic tags are
assigned rule-based into `{Crypto, Earnings, Guidance, Macro}`.

### In-Vocabulary Sanity Benchmark (`SENTIMENT_EVAL_FIXTURE`, `[CALC]`)
| Metric | Value | Notes |
|---|---|---|
| Samples (`n`) | 48 | Balanced: 16 positive / 16 neutral / 16 negative |
| Neutral base rate | `0.3333` | Majority-class baseline |
| Accuracy | `1.0000` | In-vocabulary sanity check (threshold `±0.20`) |
| Macro-F1 | `1.0000` | Lift `+0.6667` over base rate |

**Honest limit:** `SENTIMENT_EVAL_FIXTURE` verifies rule behavior (negation, bigrams, topic rules, neutral
control) on curated in-vocabulary financial headlines; it is **not** an out-of-sample production NLP
benchmark. Out-of-sample accuracy on sarcastic, hedged, or multi-company wire copy will be materially lower
and should be calibrated against human-labeled out-of-sample articles before trading on raw scores alone.
