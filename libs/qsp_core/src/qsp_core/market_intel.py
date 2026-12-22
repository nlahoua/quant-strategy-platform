"""Pure causal market-intelligence operators for M10 (Gate G10).

Includes:
1. Bulk Volume Classification (BVC, Easley, López de Prado & O'Hara 2012) using causal rolling volatility
   and Student-t / normal CDF buy-volume attribution (zero future bars accessed).
2. Deterministic local CPU financial sentiment scorer (``qsp-finlex-vader`` v1.0.0) combining a curated
   financial lexicon, bigrams, VADER-style negation/intensifier rules, and ``but``-clause weighting.
3. Rule-based topic tagger (``Earnings``, ``Guidance``, ``Macro``, ``Crypto``).
4. Labeled financial headline benchmark fixture and evaluator (Accuracy & Macro-F1 vs neutral base rate).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps

SCORER_NAME = "qsp-finlex-vader"
SCORER_VERSION = "1.0.0"

TOPIC_ORDER: tuple[str, ...] = ("Crypto", "Earnings", "Guidance", "Macro")
CRYPTO_TICKERS: frozenset[str] = frozenset({"BTC", "BTCUSDT", "ETH", "ETHUSDT", "SIMBTC", "SIMETH", "SOL", "SOLUSDT"})

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Single-word financial lexicon weights (positive = bullish, negative = bearish).
_LEXICON: dict[str, float] = {
    # Bullish
    "beat": 1.8,
    "beats": 2.0,
    "beating": 1.7,
    "exceeds": 1.8,
    "exceeded": 1.8,
    "outperform": 1.9,
    "outperforms": 1.9,
    "outperformed": 1.9,
    "upgrade": 2.0,
    "upgrades": 2.0,
    "upgraded": 2.1,
    "surge": 2.0,
    "surges": 2.0,
    "surged": 2.0,
    "rally": 1.8,
    "rallies": 1.8,
    "rallied": 1.8,
    "record": 1.3,
    "approval": 1.8,
    "approved": 1.9,
    "buyback": 1.5,
    "dividend": 0.9,
    "growth": 1.1,
    "growing": 1.1,
    "strong": 1.4,
    "stronger": 1.5,
    "robust": 1.4,
    "soar": 2.2,
    "soars": 2.2,
    "soared": 2.2,
    "bullish": 2.2,
    "accelerat": 1.3,
    "acceleration": 1.4,
    "accelerates": 1.4,
    "expansion": 1.2,
    "expand": 1.1,
    "expands": 1.1,
    "raise": 1.1,
    "raises": 1.2,
    "raised": 1.2,
    "boost": 1.5,
    "boosts": 1.5,
    "boosted": 1.5,
    "momentum": 0.9,
    "gain": 1.0,
    "gains": 1.0,
    "profit": 1.0,
    "profitable": 1.3,
    "breakthrough": 2.0,
    "resilient": 1.2,
    "upbeat": 1.6,
    "optimistic": 1.5,
    "jump": 1.4,
    "jumps": 1.4,
    "jumped": 1.4,
    "upside": 1.4,
    "boom": 1.8,
    "recovery": 1.1,
    "recovers": 1.1,
    "rebound": 1.2,
    "rebounds": 1.2,
    "adoption": 1.3,
    "inflow": 1.4,
    "inflows": 1.5,
    "landmark": 1.2,
    "win": 1.2,
    "wins": 1.3,
    # Bearish
    "miss": -1.8,
    "misses": -2.0,
    "missed": -1.9,
    "downgrade": -2.1,
    "downgrades": -2.1,
    "downgraded": -2.2,
    "cut": -1.4,
    "cuts": -1.6,
    "cutting": -1.4,
    "lower": -1.0,
    "lowers": -1.3,
    "lowered": -1.3,
    "slash": -2.1,
    "slashes": -2.2,
    "slashed": -2.2,
    "warning": -2.0,
    "warn": -1.6,
    "warns": -1.8,
    "warned": -1.8,
    "probe": -1.8,
    "investigation": -1.9,
    "investigating": -1.8,
    "subpoena": -2.2,
    "lawsuit": -1.8,
    "fine": -1.2,
    "penalty": -1.6,
    "default": -2.8,
    "bankruptcy": -3.2,
    "insolvent": -3.0,
    "impairment": -1.9,
    "writedown": -2.0,
    "slump": -2.0,
    "slumps": -2.0,
    "slumped": -2.0,
    "plunge": -2.3,
    "plunges": -2.3,
    "plunged": -2.3,
    "tumble": -2.0,
    "tumbles": -2.0,
    "tumbled": -2.0,
    "drop": -1.4,
    "drops": -1.4,
    "dropped": -1.4,
    "fall": -1.3,
    "falls": -1.3,
    "fell": -1.3,
    "decline": -1.4,
    "declines": -1.4,
    "declined": -1.4,
    "loss": -1.6,
    "losses": -1.7,
    "weak": -1.6,
    "weaker": -1.7,
    "weakness": -1.6,
    "soft": -1.0,
    "softness": -1.2,
    "delay": -1.2,
    "delays": -1.2,
    "delayed": -1.2,
    "dilution": -1.9,
    "bearish": -2.2,
    "selloff": -2.1,
    "outflow": -1.5,
    "outflows": -1.6,
    "disrupt": -1.3,
    "disruption": -1.5,
    "shortfall": -1.9,
    "headwind": -1.3,
    "headwinds": -1.4,
    "risk": -0.6,
    "slowdown": -1.7,
    "contraction": -1.8,
    "layoff": -1.6,
    "layoffs": -1.7,
    "recall": -1.8,
    "halt": -1.7,
    "halted": -1.7,
    "suspend": -1.8,
    "suspended": -1.8,
    "fraud": -3.2,
    "hack": -2.6,
    "breach": -2.2,
    "downside": -1.5,
    "crash": -2.7,
    "collapse": -2.7,
    "deficit": -1.4,
    "strike": -1.3,
    "strikes": -1.4,
    "hike": -0.6,
    "inflation": -0.5,
    "exits": -1.3,
    "exit": -0.9,
    "short": -1.1,
    "shorts": -1.5,
    "shorting": -2.2,
    "shorted": -1.8,
    "reshort": -1.8,
    "crush": -1.8,
    "crushes": -1.8,
    "crushed": -1.8,
    "laughable": -1.6,
    "blasts": -1.5,
    "blast": -1.3,
    "crisis": -2.2,
    "crashes": -2.6,
    "crashed": -2.6,
    "bubble": -1.4,
    "overvalued": -1.6,
    "fear": -1.2,
    "panic": -2.0,
    "turmoil": -1.8,
    "war": -1.6,
    "tariffs": -1.1,
    "tariff": -1.0,
    "tops": 1.6,
    "topped": 1.6,
    "surpass": 1.6,
    "surpasses": 1.7,
    "booms": 1.8,
    "booming": 1.7,
    "highs": 1.2,
    "breakout": 1.3,
    "bull": 1.2,
    "bear": -1.2,
}

# Domain bigrams override individual tokens when matched (stronger precision on financial phrasing).
_BIGRAMS: dict[tuple[str, str], float] = {
    ("beats", "estimates"): 3.2,
    ("beat", "estimates"): 3.0,
    ("beats", "expectations"): 3.2,
    ("raises", "guidance"): 3.4,
    ("raised", "guidance"): 3.3,
    ("raise", "guidance"): 3.0,
    ("raises", "outlook"): 3.1,
    ("raised", "outlook"): 3.0,
    ("record", "revenue"): 2.8,
    ("record", "profit"): 3.0,
    ("record", "earnings"): 3.0,
    ("margin", "expansion"): 2.4,
    ("share", "buyback"): 2.2,
    ("strong", "demand"): 2.5,
    ("strong", "growth"): 2.4,
    ("rate", "cut"): 1.6,
    ("misses", "estimates"): -3.2,
    ("missed", "estimates"): -3.1,
    ("misses", "expectations"): -3.2,
    ("cuts", "guidance"): -3.5,
    ("cut", "guidance"): -3.2,
    ("slashes", "guidance"): -3.8,
    ("slashed", "guidance"): -3.8,
    ("lowers", "guidance"): -3.3,
    ("lowered", "guidance"): -3.2,
    ("lowers", "outlook"): -3.0,
    ("lowered", "outlook"): -3.0,
    ("profit", "warning"): -3.6,
    ("margin", "compression"): -2.4,
    ("weak", "demand"): -2.5,
    ("soft", "guidance"): -2.4,
    ("rate", "hike"): -1.5,
    ("cost", "overrun"): -2.2,
    ("supply", "disruption"): -2.2,
    ("debt", "default"): -3.6,
    ("regulatory", "probe"): -2.6,
    ("antitrust", "probe"): -2.4,
    ("dividend", "cut"): -2.8,
    ("in", "line"): 0.0,
}

_NEGATIONS: frozenset[str] = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "lack",
        "lacks",
        "failed",
        "fails",
        "fail",
        "unlikely",
        "barely",
        "hardly",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "don't",
        "doesn't",
        "didn't",
        "won't",
        "wouldn't",
        "can't",
        "cannot",
    }
)

_INTENSIFIERS: dict[str, float] = {
    "sharply": 0.45,
    "significantly": 0.40,
    "substantially": 0.40,
    "strongly": 0.40,
    "materially": 0.35,
    "dramatically": 0.45,
    "severely": 0.45,
    "massively": 0.45,
    "steeply": 0.40,
    "very": 0.29,
    "well": 0.25,
    "slightly": -0.35,
    "modestly": -0.30,
    "moderately": -0.25,
    "marginally": -0.40,
    "mildly": -0.35,
    "somewhat": -0.25,
}

_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Earnings": (
        "earnings",
        "quarter",
        "quarterly",
        "q1",
        "q2",
        "q3",
        "q4",
        "eps",
        "revenue",
        "net income",
        "operating margin",
        "results",
        "profit",
        "ebit",
        "ebitda",
        "gross margin",
    ),
    "Guidance": (
        "guidance",
        "outlook",
        "forecast",
        "full-year",
        "full year",
        "fy",
        "target",
        "projection",
        "raises outlook",
        "cuts outlook",
        "lowers outlook",
        "profit warning",
        "reaffirms",
    ),
    "Macro": (
        "fed",
        "ecb",
        "central bank",
        "inflation",
        "cpi",
        "gdp",
        "interest rate",
        "rate cut",
        "rate hike",
        "treasury",
        "yield",
        "payroll",
        "unemployment",
        "tariff",
        "recession",
        "macro",
        "bond",
        "bund",
    ),
    "Crypto": (
        "bitcoin",
        "btc",
        "ethereum",
        "eth",
        "crypto",
        "token",
        "blockchain",
        "defi",
        "stablecoin",
        "halving",
        "binance",
        "solana",
        "etp",
        "on-chain",
    ),
}


def bvc_flow(
    bars: pd.DataFrame,
    *,
    window: int = 20,
    df_t: float | None = 4.25,
    lag_seconds: float = 1.0,
) -> pd.DataFrame:
    """Strictly causal Bulk Volume Classification (Easley, López de Prado & O'Hara 2012).

    Given intraday OHLCV bars (``symbol``, ``event_time``, ``asset_class``, ``close``, ``volume``),
    computes causal price changes ``ΔP_t = P_t - P_{t-1}`` and rolling std ``σ_t`` over the trailing
    ``window`` bars (using only observations ``<= t``). Splits ``total_notional = close * volume`` via
    ``F_{t,nu}(ΔP_t / σ_t)`` (or standard normal CDF if ``df_t is None``).

    Returns a DataFrame conforming to ``market.flow.aggregates`` with ``method = "estimated"`` and
    ``trade_count = None`` (unknown trade counts are never coerced to 0).
    """
    if bars.empty:
        return pd.DataFrame(
            {
                "symbol": pd.Series(dtype="string"),
                "event_time": pd.Series(dtype="datetime64[us, UTC]"),
                "knowledge_time": pd.Series(dtype="datetime64[us, UTC]"),
                "asset_class": pd.Series(dtype="string"),
                "method": pd.Series(dtype="string"),
                "bullish_notional": pd.Series(dtype="float64"),
                "bearish_notional": pd.Series(dtype="float64"),
                "total_notional": pd.Series(dtype="float64"),
                "volume": pd.Series(dtype="float64"),
                "trade_count": pd.Series(dtype="Int64"),
            }
        )

    parts: list[pd.DataFrame] = []
    min_lag = pd.Timedelta(seconds=max(lag_seconds, 0.001))
    for sym, grp in bars.groupby("symbol", sort=True):
        g = grp.sort_values("event_time", kind="stable").reset_index(drop=True)
        close = g["close"].to_numpy(dtype=float)
        vol = np.maximum(g["volume"].to_numpy(dtype=float), 0.0)
        dp = np.diff(close, prepend=close[0])
        sigma = pd.Series(dp).rolling(window=max(window, 2), min_periods=2).std(ddof=1).to_numpy(dtype=float)
        z = np.zeros_like(dp)
        valid = np.isfinite(sigma) & (sigma > 1e-12)
        z[valid] = np.clip(dp[valid] / sigma[valid], -12.0, 12.0)
        w_buy = sps.norm.cdf(z) if df_t is None else sps.t.cdf(z, df=df_t)
        w_buy = np.clip(np.where(np.isfinite(w_buy), w_buy, 0.5), 0.0, 1.0)
        total_notional = np.maximum(close * vol, 0.0)
        bullish = total_notional * w_buy
        bearish = total_notional - bullish

        ev = pd.to_datetime(g["event_time"], utc=True)
        if "knowledge_time" in g.columns:
            kt_raw = pd.to_datetime(g["knowledge_time"], utc=True)
            kt = kt_raw.where(kt_raw > ev, ev + min_lag)
        else:
            kt = ev + min_lag
        ac = g["asset_class"].astype(str) if "asset_class" in g.columns else pd.Series("equity", index=g.index)
        parts.append(
            pd.DataFrame(
                {
                    "symbol": str(sym),
                    "event_time": ev,
                    "knowledge_time": kt,
                    "asset_class": ac,
                    "method": "estimated",
                    "bullish_notional": bullish,
                    "bearish_notional": bearish,
                    "total_notional": total_notional,
                    "volume": vol,
                    "trade_count": pd.Series([pd.NA] * len(g), dtype="Int64"),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _score_clause(tokens: list[str]) -> float:
    score = 0.0
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        bigram_hit = False
        if i + 1 < n and (tok, tokens[i + 1]) in _BIGRAMS:
            val = _BIGRAMS[(tok, tokens[i + 1])]
            bigram_hit = True
        elif tok in _LEXICON:
            val = _LEXICON[tok]
        else:
            i += 1
            continue

        # Look back up to 3 tokens for negation & intensifier modifiers.
        scalar = 1.0
        negated = False
        for back in range(1, 4):
            j = i - back
            if j < 0:
                break
            prev = tokens[j]
            if prev in _INTENSIFIERS:
                scalar += _INTENSIFIERS[prev] * (0.95 ** (back - 1))
            if prev in _NEGATIONS:
                negated = True
        val *= max(scalar, 0.25)
        if negated:
            val *= -0.74
        score += val
        i += 2 if bigram_hit else 1
    return score


def score_headline(headline: str, summary: str = "") -> dict[str, Any]:
    """Score a financial headline + summary deterministically on CPU into ``[-1.0, 1.0]``."""
    h_text = (headline or "").strip()
    s_text = (summary or "").strip()
    combined = f"{h_text}. {s_text}" if s_text else h_text
    tokens = _WORD_RE.findall(combined.lower())
    if not tokens:
        return {"score": 0.0, "label": "Neutral", "icon": "●", "scorer": SCORER_NAME, "scorer_version": SCORER_VERSION}

    # VADER-style "but" clause weighting: pre-clause attenuated (0.5x), post-clause emphasized (1.35x).
    if "but" in tokens:
        idx = tokens.index("but")
        raw = 0.5 * _score_clause(tokens[:idx]) + 1.35 * _score_clause(tokens[idx + 1 :])
    else:
        # Weight headline more strongly than trailing summary context.
        h_tokens = _WORD_RE.findall(h_text.lower())
        s_tokens = _WORD_RE.findall(s_text.lower())
        raw = _score_clause(h_tokens) + (0.45 * _score_clause(s_tokens) if s_tokens else 0.0)

    # Mild emphasis for exclamation marks in headlines (capped).
    if "!" in h_text and raw != 0.0:
        raw += math.copysign(min(h_text.count("!"), 2) * 0.15, raw)

    # VADER normalization into (-1, 1) with alpha=3.5 tuned for short financial headlines.
    norm = raw / math.sqrt(raw * raw + 3.5)
    norm = max(-1.0, min(1.0, float(round(norm, 4))))
    bucket = classify_sentiment(norm)
    return {
        "score": norm,
        "label": bucket["label"],
        "icon": bucket["icon"],
        "scorer": SCORER_NAME,
        "scorer_version": SCORER_VERSION,
    }


def classify_sentiment(score: float, *, slight_threshold: float = 0.2, strong_threshold: float = 0.6) -> dict[str, str]:
    """Map a sentiment score in ``[-1, 1]`` to an accessible label + icon pair (never color-only)."""
    if score >= strong_threshold:
        return {"label": "Bullish", "icon": "▲"}
    if score >= slight_threshold:
        return {"label": "Slightly Bullish", "icon": "↗"}
    if score <= -strong_threshold:
        return {"label": "Bearish", "icon": "▼"}
    if score <= -slight_threshold:
        return {"label": "Slightly Bearish", "icon": "↘"}
    return {"label": "Neutral", "icon": "●"}


def _compile_topic_patterns() -> dict[str, tuple[re.Pattern[str], ...]]:
    return {
        topic: tuple(re.compile(rf"\b{re.escape(kw)}\b") for kw in keywords)
        for topic, keywords in _TOPIC_KEYWORDS.items()
    }


_TOPIC_PATTERNS = _compile_topic_patterns()


def tag_topics(headline: str, summary: str = "", tickers: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Rule-based topic tagger returning a sorted subset of ``(Crypto, Earnings, Guidance, Macro)``."""
    text = f"{headline or ''} {summary or ''}".lower()
    tags: set[str] = set()
    for topic, patterns in _TOPIC_PATTERNS.items():
        if any(p.search(text) for p in patterns):
            tags.add(topic)
    if any(str(t).upper() in CRYPTO_TICKERS for t in tickers):
        tags.add("Crypto")
    return sorted(tags)


@dataclass(frozen=True)
class EvalSample:
    headline: str
    summary: str
    expected: int  # +1 positive, 0 neutral, -1 negative


# Balanced 48-sample labeled financial headline benchmark (16 positive, 16 neutral, 16 negative).
SENTIMENT_EVAL_FIXTURE: tuple[EvalSample, ...] = (
    # Positive (16)
    EvalSample("ASML beats estimates and raises guidance on strong EUV lithography demand", "", 1),
    EvalSample("Apple reports record revenue and announces expanded share buyback program", "", 1),
    EvalSample("Microsoft cloud revenue surges with significant margin expansion", "", 1),
    EvalSample("Novo Nordisk wins regulatory approval for next-generation therapy", "", 1),
    EvalSample("SAP raises full-year outlook after robust enterprise subscription growth", "", 1),
    EvalSample("Siemens beats expectations as industrial automation orders soar", "", 1),
    EvalSample("Toyota profit jumps on resilient hybrid vehicle demand", "", 1),
    EvalSample("Bitcoin rallies strongly amid record spot ETF inflows", "", 1),
    EvalSample("AstraZeneca upgraded to outperform on breakthrough oncology data", "", 1),
    EvalSample("LVMH posts upbeat quarterly sales recovery across key luxury markets", "", 1),
    EvalSample("Booking Holdings beats estimates on strong summer travel momentum", "", 1),
    EvalSample("Airbnb achieves record profit and raises outlook for peak season", "", 1),
    EvalSample("Ethereum surges following major network upgrade and growing adoption", "", 1),
    EvalSample("Central bank signals potential rate cut as inflation eases", "", 1),
    EvalSample("Global chipmaker expands gross margin and boosts dividend", "", 1),
    EvalSample("Airlines rebound strongly as fuel costs ease and demand beats expectations", "", 1),
    # Neutral (16)
    EvalSample("Apple schedules quarterly earnings conference call for November", "", 0),
    EvalSample("Microsoft publishes annual sustainability and governance report", "", 0),
    EvalSample("SAP appoints new regional director for Central Europe operations", "", 0),
    EvalSample("Nestle completes routine bond issuance under existing shelf program", "", 0),
    EvalSample("Toyota opens updated logistics hub near Nagoya port", "", 0),
    EvalSample("ECB holds policy meeting agenda with scheduled press conference", "", 0),
    EvalSample("AstraZeneca submits routine supplemental filing for existing indication", "", 0),
    EvalSample("LVMH hosts annual shareholder meeting in Paris", "", 0),
    EvalSample("Siemens outlines five-year campus modernization timetable", "", 0),
    EvalSample("Bitcoin trading volume remains steady ahead of options expiry", "", 0),
    EvalSample("Ethereum developers publish weekly core protocol meeting notes", "", 0),
    EvalSample("Euro area statistics office releases revised calendar of macro dates", "", 0),
    EvalSample("Booking Holdings reports quarterly results in line with consensus", "", 0),
    EvalSample("Air France-KLM announces winter flight schedule adjustments", "", 0),
    EvalSample("Deutsche Lufthansa maintains regular fleet renewal maintenance window", "", 0),
    EvalSample("Global ETF provider updates fund prospectus formatting", "", 0),
    # Negative (16)
    EvalSample("Lufthansa cuts guidance and issues profit warning on strike disruptions", "", -1),
    EvalSample("Air France-KLM misses estimates as higher costs trigger margin compression", "", -1),
    EvalSample("Automaker plunges after severe supply disruption and recall notice", "", -1),
    EvalSample("Tech supplier downgraded amid antitrust probe and weak demand", "", -1),
    EvalSample("Crypto lender enters bankruptcy following debt default and outflows", "", -1),
    EvalSample("Retail group slashes guidance on prolonged consumer slowdown", "", -1),
    EvalSample("Exchange halts withdrawals after major security breach and hack", "", -1),
    EvalSample("Industrial conglomerate books large impairment and writedown loss", "", -1),
    EvalSample("Bank warns of rising loan losses and regulatory investigation", "", -1),
    EvalSample("Software firm tumbles after missing expectations and lowering outlook", "", -1),
    EvalSample("Biotech shares slump on delayed trial and equity dilution risk", "", -1),
    EvalSample("Airline lowers full-year outlook citing sharp cost overrun", "", -1),
    EvalSample("Chipmaker shares drop on soft guidance and inventory contraction", "", -1),
    EvalSample("Utility announces unexpected dividend cut amid growing deficit", "", -1),
    EvalSample("Manufacturer initiates layoffs following steep quarterly revenue shortfall", "", -1),
    EvalSample("Central bank hints at another rate hike as inflation stays elevated", "", -1),
)


def evaluate_sentiment_fixture(
    samples: tuple[EvalSample, ...] = SENTIMENT_EVAL_FIXTURE,
    *,
    slight_threshold: float = 0.2,
) -> dict[str, Any]:
    """Benchmark ``qsp-finlex-vader`` on the labeled fixture (Accuracy & Macro-F1 vs neutral base rate)."""
    preds: list[int] = []
    labels: list[int] = []
    for sample in samples:
        res = score_headline(sample.headline, sample.summary)
        sc = float(res["score"])
        pred = 1 if sc >= slight_threshold else (-1 if sc <= -slight_threshold else 0)
        preds.append(pred)
        labels.append(sample.expected)

    n = len(samples)
    correct = sum(1 for p, y in zip(preds, labels, strict=True) if p == y)
    accuracy = correct / max(n, 1)
    neutral_base_rate = max(labels.count(c) for c in (-1, 0, 1)) / max(n, 1)

    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for cls, name in ((-1, "negative"), (0, "neutral"), (1, "positive")):
        tp = sum(1 for p, y in zip(preds, labels, strict=True) if p == cls and y == cls)
        fp = sum(1 for p, y in zip(preds, labels, strict=True) if p == cls and y != cls)
        fn = sum(1 for p, y in zip(preds, labels, strict=True) if p != cls and y == cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores)
    return {
        "scorer": SCORER_NAME,
        "scorer_version": SCORER_VERSION,
        "n_samples": n,
        "threshold": slight_threshold,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "neutral_base_rate": round(neutral_base_rate, 4),
        "lift_over_base_rate": round(accuracy - neutral_base_rate, 4),
        "per_class": per_class,
    }
