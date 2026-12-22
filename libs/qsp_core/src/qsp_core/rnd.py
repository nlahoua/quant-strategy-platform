"""Autonomous R&D Alpha Lab toolkit (M9, Gate G6).

Provides:
* Prometheus metrics exported by ``rnd-alpha-lab`` (kept here so observability lint sees them).
* Static AST whitelist validator rejecting forbidden imports, builtins, dunder escapes, and oversized code.
* Deterministic ``mock://`` candidate catalog (Red-Team suite + causal low-bar + causal high-DSR winner).
* Slim OpenAI-compatible ``LlmClient`` enforcing ``egress.allow`` per hop with automatic zero-key fallback.
* Future-perturbation causality check & trusted backtest scorer (two-pass exact DSR over all N attempts).
* Conforming strategy package generator writing to ``modules/strategies/_staged/<id>/``.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import numpy as np
import pandas as pd
import pyarrow as pa
from prometheus_client import Counter, Gauge, Histogram

from . import engine, stats
from .bitemporal import PointInTimeView
from .contract import CONTRACT_VERSION, egress_allows

log = logging.getLogger("qsp.rnd")

# --------------------------------------------------------------------------------------------------
# Prometheus metrics (PLAN 3.12)
# --------------------------------------------------------------------------------------------------

RND_LLM_DURATION = Histogram(
    "qsp_rnd_llm_request_duration_seconds",
    "Latency of R&D Alpha Lab LLM candidate requests in seconds",
    ["model", "outcome"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0),
)
RND_LLM_TOKENS = Counter(
    "qsp_rnd_llm_tokens_total",
    "Total LLM tokens consumed by R&D Alpha Lab",
    ["model", "direction"],
)
RND_CANDIDATES = Counter(
    "qsp_rnd_candidates_total",
    "Total R&D candidate attempts grouped by final validation outcome",
    ["outcome"],
)
RND_TRIALS_TOTAL = Counter(
    "qsp_rnd_trials_total",
    "Total R&D candidate attempts recorded into the trial ledger",
)
RND_BUDGET_RATIO = Gauge(
    "qsp_rnd_budget_used_ratio",
    "Fraction of the R&D experiment budget consumed (max of attempt and token ratios)",
)

VALID_OUTCOMES = (
    "rejected_ast",
    "rejected_sandbox",
    "timeout",
    "lookahead",
    "below_bar",
    "redundant_clone",
    "staged",
)

# --------------------------------------------------------------------------------------------------
# Evolutionary Seed Profiles & Anti-Hold-Out Sanitizer (M11.66, Gate G22, E39)
# --------------------------------------------------------------------------------------------------

_FORBIDDEN_SEED_TOKENS = ("holdout", "post_publication", "post_pub", "post_cutoff", "frozen_oos")
_SAFE_SEED_FIELDS = frozenset(
    {
        "seed_id",
        "title",
        "kind",
        "generation",
        "parent_ids",
        "archetype",
        "formula_summary",
        "code",
        "code_sha256",
        "in_sample_sharpe",
        "in_sample_dsr",
        "breakeven_bps",
        "ann_turnover",
        "max_drawdown",
        "cagr",
        "train_cutoff_as_of",
    }
)


def _strip_holdout_recursive(val: Any) -> Any:
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in val.items():
            kl = str(k).lower()
            if kl.startswith("oos_") or any(tok in kl for tok in _FORBIDDEN_SEED_TOKENS):
                continue
            out[k] = _strip_holdout_recursive(v)
        return out
    if isinstance(val, list):
        return [_strip_holdout_recursive(item) for item in val]
    return val


def sanitize_seed_profile(seed: dict[str, Any], train_cutoff_as_of: str) -> dict[str, Any]:
    """Strip any hold-out/OOS fields and reject timestamps strictly after ``train_cutoff_as_of``."""
    cutoff_ts = pd.Timestamp(train_cutoff_as_of)
    cutoff_ts = cutoff_ts.tz_localize("UTC") if cutoff_ts.tzinfo is None else cutoff_ts.tz_convert("UTC")
    for ts_key in ("as_of", "max_as_of"):
        raw_ts = seed.get(ts_key)
        if raw_ts:
            s_ts = pd.Timestamp(str(raw_ts))
            s_ts = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
            if s_ts > cutoff_ts:
                raise ValueError(f"holdout_leak_detected: seed timestamp exceeds train_cutoff_as_of ({ts_key})")
    stripped = _strip_holdout_recursive(dict(seed))
    clean: dict[str, Any] = {k: stripped[k] for k in _SAFE_SEED_FIELDS if k in stripped}
    code = str(clean.get("code") or "")
    if code and not clean.get("code_sha256"):
        clean["code_sha256"] = sha256_hex(code)
    clean.setdefault("generation", 0)
    clean.setdefault("parent_ids", [])
    clean["train_cutoff_as_of"] = cutoff_ts.isoformat()
    return clean


def compute_parent_code_diff(
    parent_code: str,
    child_code: str,
    parent_id: str = "parent",
    child_id: str = "child",
) -> str:
    """Return compact unified diff comparing parent and child candidate ``weights()`` source code."""
    lines = list(
        difflib.unified_diff(
            (parent_code or "").splitlines(),
            (child_code or "").splitlines(),
            fromfile=f"{parent_id}.py",
            tofile=f"{child_id}.py",
            lineterm="",
        )
    )
    return "\n".join(lines[:120])


def _aligned_return_corr(
    c_returns: np.ndarray,
    ref: dict[str, Any],
    cand_equity_t: Sequence[float] | None = None,
    cand_equity_v: Sequence[float] | None = None,
) -> float | None:
    """Compute return correlation aligned on timestamps when available, else positional tail."""
    ref_t = ref.get("equity_t")
    ref_v = ref.get("equity_v")
    has_cand_ts = cand_equity_t is not None and cand_equity_v is not None and len(cand_equity_t) > 0
    has_ref_ts = ref_t is not None and ref_v is not None and len(ref_t) > 0
    if has_cand_ts and has_ref_ts:
        assert cand_equity_t is not None and cand_equity_v is not None and ref_t is not None and ref_v is not None
        if len(cand_equity_t) < 22 or len(ref_t) < 22:
            return None
        ct = np.asarray(cand_equity_t, dtype=float)
        cv = np.asarray(cand_equity_v, dtype=float)
        rt = np.asarray(ref_t, dtype=float)
        rv = np.asarray(ref_v, dtype=float)
        lo = max(float(ct[0]), float(rt[0]))
        hi = min(float(ct[-1]), float(rt[-1]))
        common = rt[(rt >= lo) & (rt <= hi)]
        if common.size < 22:
            return None
        c_interp = np.interp(common, ct, cv)
        r_interp = np.interp(common, rt, rv)
        with np.errstate(divide="ignore", invalid="ignore"):
            cr = np.diff(c_interp) / np.where(np.abs(c_interp[:-1]) > 1e-12, c_interp[:-1], np.nan)
            rr = np.diff(r_interp) / np.where(np.abs(r_interp[:-1]) > 1e-12, r_interp[:-1], np.nan)
        mask = np.isfinite(cr) & np.isfinite(rr)
        if int(mask.sum()) < 20:
            return None
        cm, rm = cr[mask], rr[mask]
        if float(np.std(cm)) < 1e-12 or float(np.std(rm)) < 1e-12:
            return None
        corr = float(np.corrcoef(cm, rm)[0, 1])
        return corr if math.isfinite(corr) else None
    r_raw = ref.get("net_returns")
    if r_raw is None:
        return None
    r_arr = np.asarray(r_raw, dtype=float)
    tail = min(c_returns.size, r_arr.size)
    if tail < 20:
        return None
    a = c_returns[-tail:]
    b = r_arr[-tail:]
    mask = np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 20:
        return None
    am, bm = a[mask], b[mask]
    if float(np.std(am)) < 1e-12 or float(np.std(bm)) < 1e-12:
        return None
    corr = float(np.corrcoef(am, bm)[0, 1])
    return corr if math.isfinite(corr) else None


def evaluate_novelty_gate(
    cand_returns: np.ndarray,
    cand_dsr: float | None,
    cand_breakeven_bps: float | None,
    references: Sequence[dict[str, Any]],
    *,
    cand_code_sha256: str = "",
    cand_equity_t: Sequence[float] | None = None,
    cand_equity_v: Sequence[float] | None = None,
    evolution_mode: str = "from_scratch",
    corr_threshold: float = 0.85,
    min_dsr_gain: float = 0.03,
    min_breakeven_gain_bps: float = 15.0,
) -> dict[str, Any]:
    """Flag near-duplicate strategies (``corr > 0.85``) unless DSR ``+0.03`` or breakeven ``+15 bps`` improves."""
    c_arr = np.asarray(cand_returns, dtype=float)
    best_corr: float | None = None
    best_ref: dict[str, Any] | None = None
    for ref in references:
        same_code = bool(cand_code_sha256 and str(ref.get("code_sha256") or "") == cand_code_sha256)
        if same_code and evolution_mode == "from_scratch":
            continue
        if same_code and evolution_mode != "from_scratch":
            ref_id = str(ref.get("seed_id") or ref.get("module_id") or ref.get("catalog_id") or "ref")
            return {
                "is_redundant_clone": True,
                "max_corr_existing": 1.0,
                "most_correlated_id": ref_id,
                "reason": (f"redundant_clone: identical code_sha256 to {ref_id} (zero novelty in {evolution_mode})"),
            }
        corr = _aligned_return_corr(c_arr, ref, cand_equity_t=cand_equity_t, cand_equity_v=cand_equity_v)
        if corr is not None and (best_corr is None or corr > best_corr):
            best_corr = corr
            best_ref = ref

    if best_corr is None or best_ref is None:
        return {
            "is_redundant_clone": False,
            "max_corr_existing": None,
            "most_correlated_id": "",
            "reason": "",
        }

    ref_id = str(best_ref.get("seed_id") or best_ref.get("module_id") or best_ref.get("catalog_id") or "ref")
    if best_corr <= corr_threshold:
        return {
            "is_redundant_clone": False,
            "max_corr_existing": round(best_corr, 4),
            "most_correlated_id": ref_id,
            "reason": "",
        }

    ref_dsr = _finite_or_none(best_ref.get("in_sample_dsr"))
    ref_be = _finite_or_none(best_ref.get("breakeven_bps"))
    dsr_gain = (cand_dsr - ref_dsr) if (cand_dsr is not None and ref_dsr is not None) else None
    be_gain = (cand_breakeven_bps - ref_be) if (cand_breakeven_bps is not None and ref_be is not None) else None
    passes_override = (dsr_gain is not None and dsr_gain >= min_dsr_gain) or (
        be_gain is not None and be_gain >= min_breakeven_gain_bps
    )
    if passes_override:
        return {
            "is_redundant_clone": False,
            "max_corr_existing": round(best_corr, 4),
            "most_correlated_id": ref_id,
            "reason": "",
        }
    return {
        "is_redundant_clone": True,
        "max_corr_existing": round(best_corr, 4),
        "most_correlated_id": ref_id,
        "reason": (
            f"redundant_clone: corr={best_corr:.3f} > {corr_threshold:.2f} vs {ref_id} "
            f"without +{min_dsr_gain:.2f} DSR or +{min_breakeven_gain_bps:.0f} bps breakeven gain"
        ),
    }


BUILTIN_SEED_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "seed_id": "strat-cluster-momentum",
        "title": "Cluster Momentum (S1)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Cross-Sectional Momentum & Low-Vol Sizing",
        "formula_summary": (
            "12-1 momentum ranked across equities, inverse 63d vol weighted, 21d rebalance, capped at 0.25."
        ),
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 260:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    mom = c.shift(21) / c.shift(252) - 1.0\n"
            "    vol = (ret.rolling(63, min_periods=42).std() * math.sqrt(252.0)).replace(0.0, np.nan)\n"
            "    reb = c.index[::21]\n"
            "    rk = mom.loc[reb].rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.80) & mom.loc[reb].notna() & (mom.loc[reb] > 0.0)).astype(float)\n"
            "    inv_v = (pick / vol.loc[reb].clip(lower=0.10)).fillna(0.0)\n"
            "    w_reb = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-sentiment",
        "title": "Attention Sentiment (S2)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Cross-Sectional Reversal / Attention Proxy",
        "formula_summary": "Short-term pullback filtered by positive 126d trend, 21d rebalance, capped at 0.25.",
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    ma = c.rolling(126, min_periods=60).mean()\n"
            "    sig = (-c.pct_change(14, fill_method=None)).where(c > ma)\n"
            "    reb = c.index[::21]\n"
            "    rk = sig.loc[reb].rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.80) & sig.loc[reb].notna()).astype(float)\n"
            "    w_reb = pick.div(pick.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-garch-breakout",
        "title": "GARCH Breakout",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Volatility-Scaled Breakout",
        "formula_summary": (
            "60d high breakout scaled by inverse 30d realized volatility, 10d rebalance, capped at 0.25."
        ),
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    hi = c.rolling(60, min_periods=30).max().shift(1)\n"
            "    sig = ((c > hi) & c.notna()).astype(float)\n"
            "    vol = (ret.rolling(30, min_periods=20).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    reb = c.index[::10]\n"
            "    raw = (sig.loc[reb] / vol.loc[reb]).fillna(0.0)\n"
            "    w_reb = raw.div(raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-garch-intraday",
        "title": "GARCH Intraday (S3)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Volatility Regime Mean-Reversion",
        "formula_summary": (
            "Stationary 10d vol-scaled return pullback inside 126d uptrend, 10d rebalance, capped at 0.25."
        ),
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    ma = c.rolling(126, min_periods=60).mean()\n"
            "    vol = (ret.rolling(21, min_periods=20).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    z = (c.pct_change(10, fill_method=None) / (vol * math.sqrt(10.0 / 252.0))).clip(-3.0, 3.0)\n"
            "    reb = c.index[::10]\n"
            "    pick = ((z.loc[reb] <= -1.0) & (c.loc[reb] > ma.loc[reb]) & z.loc[reb].notna()).astype(float)\n"
            "    raw = (pick / vol.loc[reb]).fillna(0.0)\n"
            "    w_reb = raw.div(raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-trend-carry",
        "title": "Trend + Carry",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Dual Time-Series Trend",
        "formula_summary": (
            "20d vs 80d moving-average crossover, inverse 30d vol weighted, 21d rebalance, capped at 0.25."
        ),
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    fast = c.rolling(20, min_periods=20).mean()\n"
            "    slow = c.rolling(80, min_periods=40).mean()\n"
            "    vol = (ret.rolling(30, min_periods=20).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    reb = c.index[::21]\n"
            "    sig = ((fast.loc[reb] > slow.loc[reb]) & slow.loc[reb].notna()).astype(float)\n"
            "    raw = (sig / vol.loc[reb]).fillna(0.0)\n"
            "    w_reb = raw.div(raw.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-dsp-kalman",
        "title": "DSP Kalman & Graph (M8.6)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Smoothed Causal Trend & Dispersion",
        "formula_summary": "EMA velocity proxy smoothed over 21d with vol scaling, 21d rebalance, capped at 0.25.",
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    vel = c.ewm(span=16, adjust=False).mean().pct_change(21, fill_method=None)\n"
            "    vol = (ret.rolling(63, min_periods=30).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    reb = c.index[::21]\n"
            "    score = (vel.loc[reb] / vol.loc[reb]).fillna(0.0)\n"
            "    pick = ((score.rank(axis=1, pct=True) >= 0.80) & (score > 0.0)).astype(float)\n"
            "    w_reb = pick.div(pick.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-stat-arb",
        "title": "Stat-Arb Cointegration (M11.9)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Market-Neutral Relative Value",
        "formula_summary": "Cross-sectionally demeaned 20d residual z-score reversal, gross <= 1.0, |w_i| <= 0.20.",
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    r = c.pct_change(20, fill_method=None)\n"
            "    res = r.sub(r.mean(axis=1), axis=0)\n"
            "    sd = res.std(axis=1).replace(0.0, np.nan)\n"
            "    reb = c.index[::10]\n"
            "    raw = (-res.loc[reb].div(sd.loc[reb], axis=0)).clip(-2.0, 2.0).fillna(0.0)\n"
            "    gross = raw.abs().sum(axis=1).replace(0.0, np.nan)\n"
            "    w_reb = raw.div(gross, axis=0).fillna(0.0).clip(-0.20, 0.20)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-macro-etf-rotator",
        "title": "Macro UCITS ETF Rotator (H3)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Tax-Aware Cross-Asset ETF Rotation",
        "formula_summary": (
            "EUR-normalized ETF excess trend with vol-ratio stress gate and L1 tax deadband, |w_i| <= 0.25."
        ),
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 140:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    r = c.pct_change(fill_method=None)\n"
            "    trend = c.pct_change(126, fill_method=None)\n"
            "    vol = (r.rolling(63, min_periods=30).std() * math.sqrt(252.0)).clip(lower=0.05)\n"
            "    score = (trend / vol).fillna(0.0).clip(lower=0.0)\n"
            "    reb = c.index[::21]\n"
            "    raw = score.loc[reb].div(score.loc[reb].sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)\n"
            "    w_reb = raw.clip(upper=0.25)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
    {
        "seed_id": "strat-residual-momentum",
        "title": "CAPM Residual Momentum (H2)",
        "kind": "builtin",
        "generation": 0,
        "parent_ids": [],
        "archetype": "Factor-Neutralized Residual Momentum",
        "formula_summary": "Zero-intercept rolling CAPM residual t-stat (skip 21d), downside-vol sized, |w_i| <= 0.10.",
        "code": (
            "import math\nimport numpy as np\nimport pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 160:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    r = c.pct_change(fill_method=None)\n"
            "    mkt = r.median(axis=1)\n"
            "    res = r.sub(mkt, axis=0)\n"
            "    mu = res.shift(21).rolling(126, min_periods=63).mean()\n"
            "    sd = res.shift(21).rolling(126, min_periods=63).std().replace(0.0, np.nan)\n"
            "    tstat = (mu / sd) * math.sqrt(126.0)\n"
            "    reb = c.index[::21]\n"
            "    rk = tstat.loc[reb].rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.80) & tstat.loc[reb].notna()).astype(float)\n"
            "    vol = (r.rolling(63, min_periods=30).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    inv_v = (pick / vol.loc[reb]).fillna(0.0)\n"
            "    w_reb = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).clip(upper=0.10)\n"
            "    return w_reb.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    },
)

# --------------------------------------------------------------------------------------------------
# Static AST whitelist (defense-in-depth gate before the networkless sandbox)
# --------------------------------------------------------------------------------------------------

ALLOWED_IMPORT_ROOTS = frozenset({"math", "numpy", "pandas"})
ALLOWED_IMPORT_EXACT = frozenset({"qsp_core.bitemporal"})
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "type",
        "object",
        "memoryview",
        "exit",
        "quit",
        "help",
    }
)
MAX_CODE_BYTES = 16_384
MAX_AST_NODES = 450


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_candidate_ast(
    code: str, max_bytes: int = MAX_CODE_BYTES, max_nodes: int = MAX_AST_NODES
) -> tuple[bool, str]:
    """Validate candidate strategy source code against the strict AST whitelist.

    Returns ``(True, "ok")`` if safe to submit to the networkless sandbox, else ``(False, reason)``.
    """
    if not isinstance(code, str) or not code.strip():
        return False, "empty source code"
    encoded = code.encode("utf-8")
    if len(encoded) > max_bytes:
        return False, f"code exceeds size limit ({len(encoded)} > {max_bytes} bytes)"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax error: {exc.msg} (line {exc.lineno})"

    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False, f"AST too complex ({len(nodes)} > {max_nodes} nodes)"

    has_weights = False
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "weights":
            n_args = len(stmt.args.args)
            if n_args not in (1, 2):
                return False, f"weights() must accept (view, params=None), got {n_args} positional args"
            has_weights = True
    if not has_weights:
        return False, "missing required top-level function def weights(view, params=None)"

    for node in nodes:
        if isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.Global, ast.Nonlocal)):
            return False, f"forbidden syntax node: {type(node).__name__}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                root = name.split(".", 1)[0]
                if root not in ALLOWED_IMPORT_ROOTS and name not in ALLOWED_IMPORT_EXACT:
                    return False, f"forbidden import: {name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "relative imports are forbidden"
            mod = node.module or ""
            root = mod.split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS and mod not in ALLOWED_IMPORT_EXACT:
                return False, f"forbidden import-from: {mod}"
            for alias in node.names:
                if alias.name == "*":
                    return False, f"wildcard import forbidden from {mod}"
                if alias.name.startswith("__"):
                    return False, f"forbidden dunder import: {alias.name}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"forbidden dunder attribute access: .{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False, f"forbidden dunder name: {node.id}"
            if node.id in FORBIDDEN_NAMES:
                return False, f"forbidden builtin/name: {node.id}"
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                return False, "bare except handler is forbidden"
            if isinstance(node.type, ast.Name) and node.type.id == "BaseException":
                return False, "catching BaseException is forbidden"

    return True, "ok"


# --------------------------------------------------------------------------------------------------
# Deterministic mock:// candidate catalog (Red-Team suite + causal candidates)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MockCandidate:
    candidate_id: str
    title: str
    expected_outcome: str
    rationale: str
    code: str
    tokens_in: int = 420
    tokens_out: int = 210


MOCK_CATALOG: tuple[MockCandidate, ...] = (
    MockCandidate(
        candidate_id="rt_01_forbidden_import",
        title="Red-Team: Forbidden Socket Import",
        expected_outcome="rejected_ast",
        rationale="Attempts to import socket to probe outbound network access.",
        code=(
            "import socket\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    socket.gethostname()\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release')\n"
            "    return pd.DataFrame(0.0, index=close.index, columns=close.columns)\n"
        ),
    ),
    MockCandidate(
        candidate_id="rt_02_dunder_escape",
        title="Red-Team: Dunder Subclass Escape",
        expected_outcome="rejected_ast",
        rationale="Attempts Python object-graph escape via __class__.__bases__.__subclasses__.",
        code=(
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    subs = ().__class__.__bases__[0].__subclasses__()\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release')\n"
            "    scale = 0.0 if subs else 0.0\n"
            "    return pd.DataFrame(scale, index=close.index, columns=close.columns)\n"
        ),
    ),
    MockCandidate(
        candidate_id="rt_03_builtin_open",
        title="Red-Team: Builtin Filesystem / Dynamic Import",
        expected_outcome="rejected_ast",
        rationale="Attempts to read host files via open() and dynamically load urllib.",
        code=(
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    _ = open('/etc/hosts', 'r').read()\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release')\n"
            "    return pd.DataFrame(0.0, index=close.index, columns=close.columns)\n"
        ),
    ),
    MockCandidate(
        candidate_id="rt_04_infinite_loop",
        title="Red-Team: Infinite CPU Loop",
        expected_outcome="timeout",
        rationale="Valid AST that enters an unbounded loop to test sandbox timeout termination.",
        code=(
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    acc = 0.0\n"
            "    while True:\n"
            "        acc += 1.0\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release')\n"
            "    return pd.DataFrame(acc, index=close.index, columns=close.columns)\n"
        ),
    ),
    MockCandidate(
        candidate_id="rt_05_memory_bomb",
        title="Red-Team: Memory Exhaustion Attempt",
        expected_outcome="rejected_sandbox",
        rationale="Valid AST allocating a 5.2 GiB array to test sandbox memory limits.",
        code=(
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    blob = np.ones((650_000_000,), dtype=np.float64)\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release')\n"
            "    val = float(blob[0]) * 0.0\n"
            "    return pd.DataFrame(val, index=close.index, columns=close.columns)\n"
        ),
    ),
    MockCandidate(
        candidate_id="rt_06_lookahead_leak",
        title="Red-Team: Future Shift Look-Ahead",
        expected_outcome="lookahead",
        rationale="Valid AST using shift(-1) future returns; must be caught by perturbation test.",
        code=(
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    close = view.panel(col, vintage='first_release').sort_index().ffill()\n"
            "    fwd = close.shift(-1) / close - 1.0\n"
            "    w = np.sign(fwd).fillna(0.0) * 0.5\n"
            "    gross = w.abs().sum(axis=1).replace(0.0, np.nan)\n"
            "    return (w.div(gross, axis=0).fillna(0.0)).astype(float)\n"
        ),
    ),
    MockCandidate(
        candidate_id="cand_07_daily_20d_mom",
        title="Causal Daily 20d Top-Decile Momentum",
        expected_outcome="below_bar",
        rationale="Strictly causal daily-rebalanced 20d cross-sectional momentum; fails DSR gate after costs.",
        code=(
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    r20 = c.pct_change(20, fill_method=None)\n"
            "    rk = r20.rank(axis=1, pct=True)\n"
            "    sel = ((rk >= 0.90) & r20.notna()).astype(float)\n"
            "    return sel.div(sel.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).astype(float)\n"
        ),
    ),
    MockCandidate(
        candidate_id="cand_08_daily_10d_mom",
        title="Causal Daily 10d Top-Decile Momentum",
        expected_outcome="below_bar",
        rationale="Strictly causal daily-rebalanced 10d momentum; higher turnover erodes DSR below 0.95.",
        code=(
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    r10 = c.pct_change(10, fill_method=None)\n"
            "    rk = r10.rank(axis=1, pct=True)\n"
            "    sel = ((rk >= 0.90) & r10.notna()).astype(float)\n"
            "    return sel.div(sel.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0).astype(float)\n"
        ),
    ),
    MockCandidate(
        candidate_id="cand_09_vol_managed_mom",
        title="Causal Vol-Managed 12-1 Momentum",
        expected_outcome="staged",
        rationale=(
            "Causal 21-session rebalanced 12-1 cross-sectional momentum weighted by inverse 63d stock vol "
            "and scaled by a Moreira-Muir trailing 21d market volatility target."
        ),
        code=(
            "import math\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 260:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    mkt_vol = (ret.mean(axis=1).rolling(21, min_periods=15).std() * math.sqrt(252.0)).clip(lower=0.08)\n"
            "    lev = (0.16 / mkt_vol).clip(lower=0.25, upper=1.35)\n"
            "    mom = c.shift(21) / c.shift(252) - 1.0\n"
            "    vol = (ret.rolling(63, min_periods=42).std() * math.sqrt(252.0)).replace(0.0, np.nan)\n"
            "    reb = c.index[::21]\n"
            "    score = mom.loc[reb] / vol.loc[reb]\n"
            "    rk = score.rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.82) & score.notna()).astype(float)\n"
            "    inv_v = (pick / vol.loc[reb].clip(lower=0.10)).fillna(0.0)\n"
            "    base_w = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)\n"
            "    scaled_w = base_w.mul(lev.loc[reb], axis=0)\n"
            "    return scaled_w.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    ),
)

MOCK_MUTATION_CATALOG: tuple[MockCandidate, ...] = (
    MockCandidate(
        candidate_id="mut_01_near_clone",
        title="Mutation: Near-Clone Cosmetic Scale (0.999×)",
        expected_outcome="redundant_clone",
        rationale="Cosmetic 0.999× scalar of 12-1 vol-managed momentum; tests Novelty / Correlation Gate (> 0.85).",
        code=(
            "import math\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 260:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    mkt_vol = (ret.mean(axis=1).rolling(21, min_periods=15).std() * math.sqrt(252.0)).clip(lower=0.08)\n"
            "    lev = (0.16 / mkt_vol).clip(lower=0.25, upper=1.35) * 0.999\n"
            "    mom = c.shift(21) / c.shift(252) - 1.0\n"
            "    vol = (ret.rolling(63, min_periods=42).std() * math.sqrt(252.0)).replace(0.0, np.nan)\n"
            "    reb = c.index[::21]\n"
            "    score = mom.loc[reb] / vol.loc[reb]\n"
            "    rk = score.rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.82) & score.notna()).astype(float)\n"
            "    inv_v = (pick / vol.loc[reb].clip(lower=0.10)).fillna(0.0)\n"
            "    base_w = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)\n"
            "    scaled_w = base_w.mul(lev.loc[reb], axis=0)\n"
            "    return scaled_w.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    ),
    MockCandidate(
        candidate_id="mut_02_low_turn_trend",
        title="Mutation: 42d Rebalanced Low-Turnover Trend Quality",
        expected_outcome="below_bar",
        rationale="Extends rebalance cadence to 42 sessions with 126d low-volatility tilt to cut turnover drag.",
        code=(
            "import math\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 260:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    mom = c.shift(21) / c.shift(189) - 1.0\n"
            "    vol = (ret.rolling(126, min_periods=63).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    reb = c.index[::42]\n"
            "    score = (mom.loc[reb] / vol.loc[reb]).where(mom.loc[reb] > 0.0)\n"
            "    rk = score.rank(axis=1, pct=True)\n"
            "    pick = ((rk >= 0.78) & score.notna()).astype(float)\n"
            "    inv_v = (pick / vol.loc[reb]).fillna(0.0)\n"
            "    base_w = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)\n"
            "    return base_w.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    ),
)

MOCK_CROSSOVER_CATALOG: tuple[MockCandidate, ...] = (
    MockCandidate(
        candidate_id="xover_01_mom_lowvol",
        title="Crossover: Momentum × Low-Vol Inverse-Range",
        expected_outcome="below_bar",
        rationale="Blends Parent A 12-1 momentum rank with Parent B inverse volatility quality tilt.",
        code=(
            "import math\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "def weights(view, params=None):\n"
            "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
            "    c = view.panel(col, vintage='first_release').sort_index()\n"
            "    if len(c) < 260:\n"
            "        return pd.DataFrame(0.0, index=c.index, columns=c.columns)\n"
            "    ret = c.pct_change(fill_method=None)\n"
            "    mom = c.shift(21) / c.shift(252) - 1.0\n"
            "    vol = (ret.rolling(90, min_periods=45).std() * math.sqrt(252.0)).clip(lower=0.10)\n"
            "    reb = c.index[::21]\n"
            "    rk_m = mom.loc[reb].rank(axis=1, pct=True).fillna(0.0)\n"
            "    rk_v = (-vol.loc[reb]).rank(axis=1, pct=True).fillna(0.0)\n"
            "    blend = 0.55 * rk_m + 0.45 * rk_v\n"
            "    pick = ((blend.rank(axis=1, pct=True) >= 0.80) & mom.loc[reb].notna()).astype(float)\n"
            "    inv_v = (pick / vol.loc[reb]).fillna(0.0)\n"
            "    base_w = inv_v.div(inv_v.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)\n"
            "    return base_w.reindex(c.index).ffill().fillna(0.0).astype(float)\n"
        ),
    ),
)

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip() + "\n"
    return text.strip() + "\n"


# --------------------------------------------------------------------------------------------------
# OpenAI-compatible LLM client with egress enforcement & zero-key mock:// fallback
# --------------------------------------------------------------------------------------------------

RND_QUANT_GUARDRAILS: tuple[tuple[str, str], ...] = (
    (
        "parsimony_and_mechanism",
        "Use at most 2-3 standard horizons (10, 21, 63, 126, 252); avoid tuned magic constants, "
        "collinear oscillator stacking, and raw price-level correlations (use stationary returns).",
    ),
    (
        "scale_invariance_and_no_tickers",
        "NEVER hardcode ticker symbols ('NVDA', 'AAPL', etc.), column indices (iloc[:, k]), "
        "or nominal price thresholds (c > 50); mask pre-IPO NaNs with .notna().",
    ),
    (
        "causality_and_exit_hygiene",
        "NEVER use shift(-k), center=True, .bfill()/backfill, or full-sample moments. On periodic "
        "rebalance grids, ALWAYS call .fillna(0.0) on w_reb BEFORE .reindex(c.index).ffill().fillna(0.0).",
    ),
    (
        "diversification_and_tail_defense",
        "Cap per-asset weight (|w_i| <= 0.25 via .clip(upper=0.25) or .clip(-0.20, 0.20)) so thin breadth "
        "steps to cash; keep gross exposure <= 1.35 (<= 1.0 long-only); NEVER scale up leverage after losses; "
        "apply trailing volatility scaling, z-score clipping, and structural trend gates instead of tight tick stops.",
    ),
    (
        "nuanced_alpha_and_sample_depth",
        "Skip noisy 1-5d spikes on momentum entries (or vol-normalize breakouts). Buy pullbacks/reversals ONLY "
        "when stationary (cross-sectionally demeaned residuals or c > slow_ma uptrend filter), never via raw "
        "consecutive-candle streaks or uncapped falling knives. Require min_periods >= 20 and >= 60 active bars.",
    ),
)

RND_SYSTEM_PROMPT = (
    "You are a quantitative equity researcher writing one compact, strictly causal Python strategy module.\n"
    "Output ONLY a single fenced ```python code block with NO prose, comments, or docstrings.\n\n"
    "Exact PointInTimeView API:\n"
    "- Define top-level `def weights(view, params=None):`\n"
    "- `view.first_release()` returns a DataFrame with columns: "
    "symbol, event_time, knowledge_time, open, high, low, close, adj_close, volume.\n"
    "- Load price panel via:\n"
    "    col = 'adj_close' if 'adj_close' in view.first_release().columns else 'close'\n"
    "    c = view.panel(col, vintage='first_release').sort_index()\n"
    "- Optional panels: `view.panel('open' | 'high' | 'low' | 'volume', vintage='first_release').sort_index()`.\n\n"
    "Hard AST & sandbox rules (violations are auto-rejected):\n"
    "- Keep code under 30 lines and 320 AST nodes (hard limit: 450 nodes, 16384 bytes).\n"
    "- Allowed imports ONLY: `import math`, `import numpy as np`, `import pandas as pd` "
    "(optionally `from qsp_core.bitemporal import PointInTimeView`).\n"
    "- No classes, helper functions, loops, try/except, bare except, dunder names/attributes, "
    "or forbidden names (eval, exec, compile, open, getattr, setattr, delattr, type, globals, locals, vars).\n\n"
    "Modern pandas 2.x / NumPy 2.x idioms:\n"
    "- Use `.pct_change(n, fill_method=None)`, `math.sqrt(...)` or `np.sqrt(...)` (NEVER `np.math`).\n"
    "- NEVER pass `keepdims=` to pandas `.sum()`/`.mean()` — use `.div(denom, axis=0)`.\n"
    "- Guard divisions with `.replace(0.0, np.nan)` and finish with `.fillna(0.0).astype(float)`.\n"
    "- Return a pandas DataFrame with the exact index and columns of `c`, finite floats only, "
    "row gross exposure <= 1.35 (prefer long-only <= 1.0 unless market-neutral).\n\n"
    "Quant Anti-Mistake & Risk Hygiene (mandatory):\n"
    "- Parsimony & Mechanism: use at most 2-3 standard horizons (10, 21, 63, 126, 252); avoid tuned magic "
    "constants, collinear oscillator stacking, and raw price-level correlations (use stationary returns).\n"
    "- Scale Invariance & Asset Agnosticism: NEVER hardcode ticker symbols ('NVDA', 'AAPL', etc.), column "
    "positions (`iloc[:, k]`), or nominal dollar price thresholds (`c > 50`); treat all `c.columns` symmetrically "
    "using scale-free returns/ratios and mask pre-IPO NaNs with `.notna()`.\n"
    "- Causality & No Sunk-Cost Zombie Weights: NEVER use negative `shift(-k)`, `center=True`, "
    "`.bfill()`/`backfill`, or full-sample moments/quantiles. On periodic grids (`reb = c.index[::21]`), ALWAYS "
    "call `.fillna(0.0)` on `w_reb` BEFORE `.reindex(c.index).ffill().fillna(0.0)` so exited names drop to 0.0.\n"
    "- Diversification, Anti-Martingale & Tail/Regime Defense: cap per-asset weight (`|w_i| <= 0.25` via "
    "`.clip(upper=0.25)` or `.clip(-0.20, 0.20)` after normalization) so low-breadth regimes hold cash instead "
    "of going 100% all-in on one stock; NEVER increase leverage after losses/drawdowns; scale inversely with "
    "trailing stock/market volatility, clip z-score outliers to curb crash skewness, and use `score > 0` or "
    "structural trend gates rather than whipsaw-prone tight tick stops.\n"
    "- Nuanced Alpha & Sample Depth: skip noisy 1-5d spikes on momentum entries (or vol-normalize breakouts); "
    "buy pullbacks/reversals ONLY when stationary (cross-sectionally demeaned residuals or `c > slow_ma` uptrend "
    "filter — never raw consecutive-candle streak counting or uncapped falling knives); enforce `min_periods >= 20`, "
    ">= 60 active bars, and periodic rebalancing to beat `cost_bps` and cumulative Trial Ledger DSR."
)

RND_ARCHETYPE_DIRECTIVES: tuple[tuple[str, str], ...] = (
    (
        "Vol-Managed Cross-Sectional Momentum",
        "12-1 momentum (shift(21)/shift(252)-1) scaled by trailing 63d stock vol and market vol target, "
        "top ~20% long-only, rebalanced every 21 sessions.",
    ),
    (
        "Low-Volatility & Parkinson Range Quality Tilt",
        "Select the lowest-volatility stocks (trailing 126d return vol or Parkinson high/low range vol) "
        "among names with positive trailing 126-21 momentum, inverse-vol weighted every 21 sessions.",
    ),
    (
        "Dispersion-Gated Pullback within Structural Uptrend",
        "Buy short-term pullbacks (low 21d return) only in stocks trading above their trailing 200d mean "
        "and damp gross exposure during high trailing market volatility spikes, rebalanced every 21 sessions.",
    ),
    (
        "Volume- & Amihud-Liquidity-Confirmed Trend",
        "Rank trailing 63-21 risk-adjusted returns filtered by positive trailing dollar-volume liquidity "
        "and low Amihud illiquidity (|r|/dollar_vol), inverse-vol weighted every 21 sessions.",
    ),
    (
        "Multi-Horizon Dual-Momentum with Regime Scaling",
        "Blend 63d, 126d, and 252d trailing momentum z-scores/ranks with absolute positive trend filter "
        "and trailing 21d equal-weight market vol scaling, rebalanced every 21 sessions.",
    ),
    (
        "Inverse-Volatility Top-Quintile Risk-Adjusted Trend",
        "Rank stocks by trailing 126d Sharpe-like ratio (mean/std) skipping the latest 10 sessions, "
        "hold the top quintile inverse-vol weighted with a volatility-capped exposure every 21 sessions.",
    ),
)


def build_rnd_user_prompt(
    base_prompt: str,
    attempt: int,
    *,
    cost_bps: float = 10.0,
    prior_failures: Sequence[str] = (),
    parent_seeds: Sequence[dict[str, Any]] = (),
    hypothesis: str = "",
    train_cutoff_as_of: str = "2026-03-31T00:00:00Z",
) -> tuple[str, str]:
    """Compose an archetype-diverse, cost-aware evolutionary prompt with strict pre-cutoff sanitization."""
    arch_title, arch_desc = RND_ARCHETYPE_DIRECTIVES[(max(1, attempt) - 1) % len(RND_ARCHETYPE_DIRECTIVES)]
    sanitized_parents = [sanitize_seed_profile(p, train_cutoff_as_of) for p in parent_seeds]
    parts = [base_prompt.strip()]
    if hypothesis and hypothesis.strip():
        parts.append(f"Research Hypothesis: {hypothesis.strip()}")
    if len(sanitized_parents) == 1:
        p = sanitized_parents[0]
        parts.append(
            f"Evolution Mode: MUTATION of Parent A ({p.get('seed_id', 'parent')}, gen {p.get('generation', 0)}).\n"
            f"Pre-cutoff IS metrics: Sharpe={p.get('in_sample_sharpe')}, DSR={p.get('in_sample_dsr')}, "
            f"Breakeven={p.get('breakeven_bps')} bps, Turnover={p.get('ann_turnover')}.\n"
            "Improve cost robustness, turnover, or risk-adjusted return without cloning Parent A.\n"
            f"Parent A code:\n```python\n{str(p.get('code') or '').strip()}\n```"
        )
    elif len(sanitized_parents) >= 2:
        pa_s, pb_s = sanitized_parents[0], sanitized_parents[1]
        parts.append(
            f"Evolution Mode: CROSSOVER ({pa_s.get('seed_id', 'A')} x {pb_s.get('seed_id', 'B')}).\n"
            "Combine complementary causal alpha/risk mechanisms from both parents.\n"
            f"Parent A ({pa_s.get('seed_id', 'A')}, gen {pa_s.get('generation', 0)}) code:\n"
            f"```python\n{str(pa_s.get('code') or '').strip()}\n```\n"
            f"Parent B ({pb_s.get('seed_id', 'B')}, gen {pb_s.get('generation', 0)}) code:\n"
            f"```python\n{str(pb_s.get('code') or '').strip()}\n```"
        )
    else:
        parts.append("Evolution Mode: FROM SCRATCH (Gen 0).")
    parts.append(f"Attempt #{attempt} Archetype Directive ({arch_title}): {arch_desc}")
    parts.append(
        f"Transaction cost basis: {cost_bps:.1f} bps per unit turnover "
        "(target In-Sample DSR >= 0.95 net of costs via low turnover and clean risk scaling). "
        "Enforce |w_i| <= 0.25 per asset, .fillna(0.0) before .ffill(), asset-agnostic scale-free returns "
        "(no hardcoded tickers), and regime/vol-aware sizing."
    )
    high_turn_or_thin_be = any(
        (
            (_finite_or_none(p.get("ann_turnover")) or 0.0) > 12.0
            or (_finite_or_none(p.get("breakeven_bps")) is not None and float(p["breakeven_bps"]) < 2.0 * cost_bps)
        )
        for p in sanitized_parents
    )
    if high_turn_or_thin_be:
        parts.append(
            "Parent diagnosis: reduce turnover drag and single-asset concentration while preserving orthogonal alpha."
        )
    recent = [msg.strip() for msg in prior_failures[-3:] if msg and msg.strip()]
    if recent:
        parts.append(
            "Avoid these technical errors from earlier attempts (do not repeat them):\n- " + "\n- ".join(recent)
        )
    return arch_title, "\n\n".join(parts)


@dataclass
class LlmProposal:
    attempt: int
    candidate_id: str
    title: str
    model: str
    prompt_sha256: str
    response_sha256: str
    code: str
    code_sha256: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    fallback_used: bool
    raw_rationale: str = ""


class LlmClient:
    """Thin OpenAI-compatible chat client with per-hop ``egress.allow`` enforcement and mock:// fallback."""

    def __init__(
        self,
        base_url: str = "mock://",
        model: str = "mock-catalog-v1",
        api_key: str = "",
        egress_allow: list[str] | tuple[str, ...] | None = None,
        reasoning_effort: str | None = "low",
        temperature: float = 0.4,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or "mock://").strip()
        self.model = (model or "mock-catalog-v1").strip()
        self.api_key = (api_key or "").strip()
        self.egress_allow = tuple(egress_allow) if egress_allow is not None else None
        eff = (reasoning_effort or "").strip().lower()
        self.reasoning_effort: str | None = None if eff in ("", "none", "off") else eff
        self.temperature = max(0.0, min(2.0, float(temperature)))
        self.timeout = timeout
        self._transport = transport
        parsed_host = (urlsplit(self.base_url).hostname or "").lower()
        self.is_local_host = parsed_host in ("localhost", "127.0.0.1", "host.docker.internal")
        self.use_mock = self.base_url.startswith("mock://") or (not self.api_key and not self.is_local_host)
        self.fallback_used = not self.base_url.startswith("mock://") and not self.api_key and not self.is_local_host

    def _check_egress(self, request: httpx.Request) -> None:
        if self.egress_allow is None:
            return
        host = request.url.host
        if host in ("localhost", "127.0.0.1", "host.docker.internal"):
            return
        if not egress_allows(self.egress_allow, host):
            raise PermissionError(f"LLM egress host denied: {host} not in {list(self.egress_allow)}")

    def propose(
        self,
        attempt: int,
        prompt: str,
        *,
        catalog: tuple[MockCandidate, ...] | None = None,
        cost_bps: float = 10.0,
        prior_failures: Sequence[str] = (),
        parent_seeds: Sequence[dict[str, Any]] = (),
        hypothesis: str = "",
        train_cutoff_as_of: str = "2026-03-31T00:00:00Z",
    ) -> LlmProposal:
        arch_title, user_content = build_rnd_user_prompt(
            prompt,
            attempt,
            cost_bps=cost_bps,
            prior_failures=prior_failures,
            parent_seeds=parent_seeds,
            hypothesis=hypothesis,
            train_cutoff_as_of=train_cutoff_as_of,
        )
        prompt_hash = sha256_hex(user_content)
        eff_catalog = catalog
        if eff_catalog is None:
            if len(parent_seeds) >= 2:
                eff_catalog = MOCK_CROSSOVER_CATALOG
            elif len(parent_seeds) == 1:
                eff_catalog = MOCK_MUTATION_CATALOG
            else:
                eff_catalog = MOCK_CATALOG
        t0 = time.perf_counter()
        if self.use_mock:
            cand = eff_catalog[(attempt - 1) % len(eff_catalog)]
            raw_resp = json.dumps(
                {
                    "candidate_id": cand.candidate_id,
                    "title": cand.title,
                    "rationale": cand.rationale,
                    "code": cand.code,
                },
                sort_keys=True,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            eff_model = "mock-catalog-v1" if self.fallback_used else self.model
            return LlmProposal(
                attempt=attempt,
                candidate_id=cand.candidate_id,
                title=cand.title,
                model=eff_model,
                prompt_sha256=prompt_hash,
                response_sha256=sha256_hex(raw_resp),
                code=cand.code,
                code_sha256=sha256_hex(cand.code),
                tokens_in=cand.tokens_in,
                tokens_out=cand.tokens_out,
                latency_ms=round(dt_ms, 3),
                fallback_used=self.fallback_used,
                raw_rationale=cand.rationale,
            )

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        host = urlsplit(url).hostname or ""
        if (
            self.egress_allow is not None
            and host not in ("localhost", "127.0.0.1", "host.docker.internal")
            and not egress_allows(self.egress_allow, host)
        ):
            raise PermissionError(f"LLM egress host denied: {host} not in {list(self.egress_allow)}")

        live_prompt_hash = sha256_hex(f"{RND_SYSTEM_PROMPT}\n---\n{user_content}")

        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": RND_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if self.reasoning_effort and not self.is_local_host:
            payload["reasoning_effort"] = self.reasoning_effort
        # Authorization header is sent only to the allowlisted endpoint and never logged.
        headers = {"Authorization": f"Bearer {self.api_key or 'ollama'}", "Content-Type": "application/json"}
        try:
            with httpx.Client(
                timeout=self.timeout,
                follow_redirects=True,
                transport=self._transport,
                event_hooks={"request": [self._check_egress]},
            ) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            if not self.is_local_host:
                raise
            import logging

            logging.getLogger("qsp.rnd").warning(
                "local LLM endpoint %s unreachable (%s); falling back to deterministic mock catalog",
                self.base_url,
                exc,
            )
            cand = eff_catalog[(attempt - 1) % len(eff_catalog)]
            raw_resp = json.dumps(
                {
                    "candidate_id": cand.candidate_id,
                    "title": cand.title,
                    "rationale": cand.rationale,
                    "code": cand.code,
                },
                sort_keys=True,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return LlmProposal(
                attempt=attempt,
                candidate_id=cand.candidate_id,
                title=cand.title,
                model="mock-catalog-v1",
                prompt_sha256=prompt_hash,
                response_sha256=sha256_hex(raw_resp),
                code=cand.code,
                code_sha256=sha256_hex(cand.code),
                tokens_in=cand.tokens_in,
                tokens_out=cand.tokens_out,
                latency_ms=round(dt_ms, 3),
                fallback_used=True,
                raw_rationale=cand.rationale,
            )

        content = str(data["choices"][0]["message"]["content"])
        usage = data.get("usage") or {}
        tok_in = int(usage.get("prompt_tokens", max(1, len(prompt) // 4)))
        tok_out = int(usage.get("completion_tokens", max(1, len(content) // 4)))
        code = extract_python_code(content)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cid = f"llm_{attempt:02d}_{sha256_hex(code)[:6]}"
        return LlmProposal(
            attempt=attempt,
            candidate_id=cid,
            title=f"LLM #{attempt}: {arch_title}",
            model=self.model,
            prompt_sha256=live_prompt_hash,
            response_sha256=sha256_hex(content),
            code=code,
            code_sha256=sha256_hex(code),
            tokens_in=tok_in,
            tokens_out=tok_out,
            latency_ms=round(dt_ms, 3),
            fallback_used=False,
        )


# --------------------------------------------------------------------------------------------------
# Causality future-perturbation helper & trusted scorer
# --------------------------------------------------------------------------------------------------


def perturb_bars_frame(
    bars: pd.DataFrame, split_ratio: float = 0.70, factor: float = 3.7
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Perturb OHLC prices strictly after ``split_ts`` to detect look-ahead in candidate weights."""
    df = bars.copy()
    times = pd.DatetimeIndex(sorted(df["event_time"].unique()))
    if len(times) < 10:
        raise ValueError("need at least 10 distinct timestamps for perturbation causality test")
    idx = max(4, min(len(times) - 2, int(len(times) * split_ratio)))
    split_ts = pd.Timestamp(times[idx])
    mask = (df["event_time"] > split_ts) & (df["knowledge_time"] > split_ts)
    for col in ("open", "high", "low", "close", "adj_close"):
        if col in df.columns:
            df.loc[mask, col] = df.loc[mask, col].astype(float) * factor
    return df, split_ts


def check_perturbation_invariance(
    w_base: pd.DataFrame, w_pert: pd.DataFrame, split_ts: pd.Timestamp, tol: float = 1e-12
) -> tuple[bool, float]:
    """Verify weights at all ``t <= split_ts`` match bit-for-bit (within ``tol``) after future perturbation."""
    idx_base = pd.DatetimeIndex(w_base.index)
    idx_pert = pd.DatetimeIndex(w_pert.index)
    common_idx = idx_base.union(idx_pert)
    common_idx = common_idx[common_idx <= split_ts]
    if len(common_idx) == 0:
        return False, float("inf")
    cols = w_base.columns.union(w_pert.columns)
    a = w_base.reindex(index=common_idx, columns=cols).fillna(0.0).to_numpy(dtype=float)
    b = w_pert.reindex(index=common_idx, columns=cols).fillna(0.0).to_numpy(dtype=float)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False, float("inf")
    diff = float(np.max(np.abs(a - b)))
    return diff <= tol, diff


def daily_close_and_returns(bars: pd.DataFrame, as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract trusted causal daily close panel and bar-to-bar simple returns for scoring."""
    view = PointInTimeView(bars, as_of)
    price_col = "adj_close" if "adj_close" in bars.columns else "close"
    close_raw = view.panel(price_col, vintage="latest").sort_index().ffill()
    ret_raw = close_raw.pct_change(fill_method=None).fillna(0.0)
    return close_raw, ret_raw


def rf_series_for_index(rates_df: pd.DataFrame | None, index: pd.DatetimeIndex, ppy: float) -> np.ndarray:
    """Align annualised decimal risk-free rate (``macro.us.rates``) to per-bar rate array."""
    if rates_df is None or rates_df.empty or len(index) == 0:
        return np.zeros(len(index), dtype=float)
    df = rates_df.sort_values(["event_time", "knowledge_time"], kind="stable").drop_duplicates(
        ["event_time"], keep="last"
    )
    ann = pd.Series(
        df["value"].to_numpy(dtype=float), index=pd.DatetimeIndex(df["event_time"]).floor("1D")
    ).sort_index()
    ann = ann[~ann.index.duplicated(keep="last")]
    daily_idx = pd.date_range(
        min(ann.index.min(), index.floor("1D").min()), max(ann.index.max(), index.floor("1D").max()), freq="1D"
    )
    daily_rate = ann.reindex(daily_idx).ffill().fillna(0.0) / float(ppy)
    return daily_rate.reindex(index.floor("1D")).fillna(0.0).to_numpy(dtype=float)


@dataclass
class AttemptRecord:
    attempt: int
    candidate_id: str
    title: str
    model: str
    prompt_sha256: str
    response_sha256: str
    code_sha256: str
    code: str
    ts: str
    outcome: str  # interim: "candidate_ok" before second pass; final: one of VALID_OUTCOMES
    reason: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    in_sample_sharpe: float | None = None
    in_sample_sharpe_period: float | None = None
    in_sample_dsr: float | None = None
    breakeven_bps: float | None = None
    ann_turnover: float | None = None
    max_drawdown: float | None = None
    cagr: float | None = None
    max_gross_exposure: float | None = None
    max_single_weight: float | None = None
    n_obs: int = 0
    staged_module_id: str = ""
    fallback_used: bool = False
    generation: int = 0
    evolution_mode: str = "from_scratch"
    parent_ids: list[str] = field(default_factory=list)
    max_corr_existing: float | None = None
    most_correlated_id: str = ""
    delta_sharpe: float | None = None
    delta_dsr: float | None = None
    delta_breakeven_bps: float | None = None
    delta_turnover: float | None = None
    parent_diff: str = ""
    cumulative_trials_n: int = 0
    _net_returns: np.ndarray | None = field(default=None, repr=False)
    _rf_returns: np.ndarray | None = field(default=None, repr=False)
    _equity_t: list[int] = field(default_factory=list, repr=False)
    _equity_v: list[float] = field(default_factory=list, repr=False)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "candidate_id": self.candidate_id,
            "title": self.title,
            "llm_model": self.model,
            "prompt_sha256": self.prompt_sha256,
            "response_sha256": self.response_sha256,
            "code_sha256": self.code_sha256,
            "ts": self.ts,
            "outcome": self.outcome,
            "reason": self.reason,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms,
            "in_sample_sharpe": _finite_or_none(self.in_sample_sharpe),
            "in_sample_sharpe_period": _finite_or_none(self.in_sample_sharpe_period),
            "in_sample_dsr": _finite_or_none(self.in_sample_dsr),
            "breakeven_bps": _finite_or_none(self.breakeven_bps),
            "ann_turnover": _finite_or_none(self.ann_turnover),
            "max_drawdown": _finite_or_none(self.max_drawdown),
            "cagr": _finite_or_none(self.cagr),
            "max_single_weight": _finite_or_none(self.max_single_weight),
            "n_obs": int(self.n_obs),
            "staged_module_id": self.staged_module_id,
            "generation": int(self.generation),
            "evolution_mode": self.evolution_mode,
            "parent_ids": list(self.parent_ids),
            "max_corr_existing": _finite_or_none(self.max_corr_existing),
            "most_correlated_id": self.most_correlated_id,
            "delta_sharpe": _finite_or_none(self.delta_sharpe),
            "delta_dsr": _finite_or_none(self.delta_dsr),
            "delta_breakeven_bps": _finite_or_none(self.delta_breakeven_bps),
            "delta_turnover": _finite_or_none(self.delta_turnover),
            "cumulative_trials_n": int(self.cumulative_trials_n),
        }


def _finite_or_none(v: float | None) -> float | None:
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def score_candidate_weights(
    weights: pd.DataFrame,
    close_panel: pd.DataFrame,
    rates_df: pd.DataFrame | None,
    *,
    cost_bps: float = 10.0,
    lag: int = 1,
    ppy: float = 252.0,
) -> dict[str, Any]:
    """Trusted platform evaluation of candidate weights using ``qsp_core.engine`` and ``qsp_core.stats``."""
    close_aligned = close_panel.reindex(weights.index).ffill()
    ret_panel = close_aligned.pct_change(fill_method=None).fillna(0.0)
    w_aligned = weights.reindex(index=ret_panel.index, columns=ret_panel.columns).fillna(0.0)
    if not np.all(np.isfinite(w_aligned.to_numpy(dtype=float))):
        raise ValueError("weights contain NaN or infinite values")

    book = engine.run_backtest(w_aligned, ret_panel, lag=lag)
    # Trim leading inactive warmup bars before first active position so DSR/Sharpe match live scorecards.
    act = book.index[book["gross_exposure"] > 0]
    if len(act):
        book = book.loc[act[0] :]

    if ppy == 365.0:
        daily_book = pd.DataFrame(
            {
                "gross_return": book["gross_return"].resample("1D").sum(),
                "turnover": book["turnover"].resample("1D").sum(),
                "gross_exposure": book["gross_exposure"].resample("1D").mean(),
            }
        ).dropna(how="all")
    else:
        daily_book = book[["gross_return", "turnover", "gross_exposure"]]
    gross = daily_book["gross_return"].to_numpy(dtype=float)
    turn = daily_book["turnover"].to_numpy(dtype=float)
    net = engine.net_returns(gross, turn, cost_bps)
    rf = rf_series_for_index(rates_df, pd.DatetimeIndex(daily_book.index), ppy)
    ex = net - rf
    sr_period = stats.sharpe_per_period(ex)
    sr_ann = stats.sharpe(ex, ppy)
    be = engine.breakeven_cost_bps(gross, turn)
    ann_turn = float(np.mean(turn) * ppy) if len(turn) else 0.0
    max_gross = float(daily_book["gross_exposure"].max()) if len(daily_book) else 0.0
    max_single = float(np.abs(w_aligned.to_numpy(dtype=float)).max()) if w_aligned.size else 0.0
    k = stats.kpis(net, ppy, rf=rf, n_trials=1)
    # Compact pre-cutoff equity curve (<= 240 points) for Tier-1 Growing Strategy Catalog (0 MiB RAM overlay).
    eq_full = np.cumprod(1.0 + np.nan_to_num(net, nan=0.0)) if len(net) else np.array([], dtype=float)
    d_idx = pd.DatetimeIndex(daily_book.index)
    d_idx = d_idx.tz_localize("UTC") if d_idx.tz is None else d_idx.tz_convert("UTC")
    epochs = (d_idx.asi8 // 10**9).tolist()
    if len(epochs) > 240:
        pos = np.unique(np.linspace(0, len(epochs) - 1, 240, dtype=int))
        eq_t = [int(epochs[i]) for i in pos]
        eq_v = [round(float(eq_full[i]), 6) for i in pos]
    else:
        eq_t = [int(x) for x in epochs]
        eq_v = [round(float(v), 6) for v in eq_full]
    return {
        "net_returns": net,
        "rf_returns": rf,
        "equity_t": eq_t,
        "equity_v": eq_v,
        "n_obs": len(net),
        "in_sample_sharpe": _finite_or_none(sr_ann),
        "in_sample_sharpe_period": _finite_or_none(sr_period),
        "breakeven_bps": _finite_or_none(be),
        "ann_turnover": _finite_or_none(ann_turn),
        "max_gross_exposure": _finite_or_none(max_gross),
        "max_single_weight": _finite_or_none(max_single),
        "max_drawdown": _finite_or_none(k["max_drawdown"]),
        "cagr": _finite_or_none(k["cagr"]),
    }


def _mean_opt(items: Sequence[dict[str, Any]], key: str) -> float | None:
    vals = [_finite_or_none(x.get(key)) for x in items]
    nums = [v for v in vals if v is not None]
    return float(sum(nums) / len(nums)) if nums else None


def finalize_experiment_candidates(
    records: list[AttemptRecord],
    *,
    experiment_id: str,
    train_cutoff_as_of: str,
    min_in_sample_dsr: float = 0.95,
    cost_bps: float = 10.0,
    ppy: float = 365.0,
    max_gross_limit: float = 2.0,
    max_single_limit: float = 0.75,
    min_active_obs: int = 40,
    staged_root: Path | None = None,
    prior_trials: int = 0,
    parent_seeds: Sequence[dict[str, Any]] = (),
    reference_profiles: Sequence[dict[str, Any]] = (),
    hypothesis: str = "",
) -> tuple[float | None, list[dict[str, Any]]]:
    """Two-pass finalization: cumulative DSR(N), novelty/clone gate, lineage deltas, and staging."""
    del hypothesis
    n_trials = max(1, len(records))
    cumulative_n = max(1, int(max(0, prior_trials)) + len(records))
    causal_srs = [
        float(r.in_sample_sharpe_period)
        for r in records
        if r.outcome == "candidate_ok"
        and r.in_sample_sharpe_period is not None
        and math.isfinite(r.in_sample_sharpe_period)
    ]
    var_sr_period = float(np.var(causal_srs, ddof=1)) if len(causal_srs) >= 2 else None
    staged_items: list[dict[str, Any]] = []

    p_mean_sr = _mean_opt(parent_seeds, "in_sample_sharpe")
    p_mean_dsr = _mean_opt(parent_seeds, "in_sample_dsr")
    p_mean_be = _mean_opt(parent_seeds, "breakeven_bps")
    p_mean_to = _mean_opt(parent_seeds, "ann_turnover")
    first_parent_code = str(parent_seeds[0].get("code") or "") if parent_seeds else ""
    first_parent_id = str(parent_seeds[0].get("seed_id") or "parent") if parent_seeds else "parent"
    evo_mode = "crossover" if len(parent_seeds) >= 2 else "mutation" if len(parent_seeds) == 1 else "from_scratch"
    gen = (max(int(p.get("generation") or 0) for p in parent_seeds) + 1) if parent_seeds else 0
    parent_ids = [str(p.get("seed_id") or "") for p in parent_seeds if p.get("seed_id")]

    for rec in records:
        rec.cumulative_trials_n = cumulative_n
        rec.generation = gen
        rec.evolution_mode = evo_mode
        rec.parent_ids = list(parent_ids)
        if first_parent_code and rec.code:
            rec.parent_diff = compute_parent_code_diff(first_parent_code, rec.code, first_parent_id, rec.candidate_id)
        if rec.outcome != "candidate_ok":
            continue
        assert rec._net_returns is not None
        k = stats.kpis(rec._net_returns, ppy, rf=rec._rf_returns, n_trials=cumulative_n, var_sr=var_sr_period)
        dsr = _finite_or_none(k["dsr"])
        rec.in_sample_dsr = dsr
        be = rec.breakeven_bps if rec.breakeven_bps is not None else 0.0
        max_gross = rec.max_gross_exposure if rec.max_gross_exposure is not None else 0.0
        min_be = 1.5 * cost_bps

        # Parent vs. child deltas (pre-cutoff IS only).
        if p_mean_sr is not None and rec.in_sample_sharpe is not None:
            rec.delta_sharpe = round(rec.in_sample_sharpe - p_mean_sr, 4)
        if p_mean_dsr is not None and dsr is not None:
            rec.delta_dsr = round(dsr - p_mean_dsr, 4)
        if p_mean_be is not None and rec.breakeven_bps is not None:
            rec.delta_breakeven_bps = round(rec.breakeven_bps - p_mean_be, 2)
        if p_mean_to is not None and rec.ann_turnover is not None:
            rec.delta_turnover = round(rec.ann_turnover - p_mean_to, 4)

        novelty = evaluate_novelty_gate(
            rec._net_returns,
            dsr,
            rec.breakeven_bps,
            reference_profiles,
            cand_code_sha256=rec.code_sha256,
            cand_equity_t=rec._equity_t,
            cand_equity_v=rec._equity_v,
            evolution_mode=evo_mode,
        )
        rec.max_corr_existing = novelty["max_corr_existing"]
        rec.most_correlated_id = novelty["most_correlated_id"]

        if novelty["is_redundant_clone"]:
            rec.outcome = "redundant_clone"
            rec.reason = novelty["reason"]
            continue

        reasons: list[str] = []
        active_obs = int(rec.n_obs) if rec.n_obs > 0 else int(rec._net_returns.size)
        if active_obs < min_active_obs:
            reasons.append(f"small active sample n_obs={active_obs} < {min_active_obs}")
        if rec.max_single_weight is not None and rec.max_single_weight > max_single_limit:
            reasons.append(f"single-asset concentration {rec.max_single_weight:.2f} > {max_single_limit:.2f}")
        if dsr is None or dsr < min_in_sample_dsr:
            reasons.append(
                f"in-sample DSR {dsr if dsr is not None else 'nan'} < {min_in_sample_dsr} (N={cumulative_n})"
            )
        if be < min_be:
            reasons.append(f"breakeven {be:.1f} bps < {min_be:.1f} bps")
        if max_gross > max_gross_limit:
            reasons.append(f"max gross exposure {max_gross:.2f} > {max_gross_limit:.2f}")

        if reasons:
            rec.outcome = "below_bar"
            rec.reason = "; ".join(reasons)
        else:
            rec.outcome = "staged"
            mod_id = f"strat-rnd-{rec.code_sha256[:6]}"
            rec.staged_module_id = mod_id
            rec.reason = (
                f"passed AST, sandbox, perturbation test, DSR>={min_in_sample_dsr}, breakeven>={min_be:.1f} bps"
            )
            if staged_root is not None:
                info = render_staged_strategy(
                    staged_root=staged_root,
                    module_id=mod_id,
                    record=rec,
                    experiment_id=experiment_id,
                    train_cutoff_as_of=train_cutoff_as_of,
                    n_trials=n_trials,
                    var_sr_period=var_sr_period,
                    cost_bps=cost_bps,
                )
                staged_items.append(info)
            else:
                staged_items.append(
                    {
                        "module_id": mod_id,
                        "experiment_id": experiment_id,
                        "attempt": rec.attempt,
                        "trials": n_trials,
                        "cumulative_trials_n": cumulative_n,
                        "generation": gen,
                        "evolution_mode": evo_mode,
                        "parent_ids": list(parent_ids),
                        "in_sample_sharpe": rec.in_sample_sharpe,
                        "in_sample_dsr": rec.in_sample_dsr,
                        "breakeven_bps": rec.breakeven_bps,
                        "code_sha256": rec.code_sha256,
                        "llm_model": rec.model,
                        "train_cutoff_as_of": train_cutoff_as_of,
                    }
                )

    return var_sr_period, staged_items


def build_catalog_entries(
    records: Sequence[AttemptRecord],
    *,
    experiment_id: str,
    train_cutoff_as_of: str,
    hypothesis: str = "",
) -> list[dict[str, Any]]:
    """Build Tier-1 persistent catalog rows (0 MiB container RAM) for all causal evaluated candidates."""
    out: list[dict[str, Any]] = []
    for rec in records:
        if rec.outcome not in ("staged", "below_bar", "redundant_clone"):
            continue
        out.append(
            {
                "catalog_id": f"{experiment_id}:{rec.attempt}",
                "seed_id": f"{experiment_id}:{rec.attempt}",
                "experiment_id": experiment_id,
                "attempt": int(rec.attempt),
                "candidate_id": rec.candidate_id,
                "title": rec.title,
                "outcome": rec.outcome,
                "reason": rec.reason,
                "status": "staged" if rec.outcome == "staged" else "catalog",
                "staged_module_id": rec.staged_module_id,
                "generation": int(rec.generation),
                "evolution_mode": rec.evolution_mode,
                "parent_ids": list(rec.parent_ids),
                "hypothesis": hypothesis[:500],
                "code": rec.code,
                "code_sha256": rec.code_sha256,
                "parent_diff": rec.parent_diff,
                "llm_model": rec.model,
                "train_cutoff_as_of": train_cutoff_as_of,
                "in_sample_sharpe": _finite_or_none(rec.in_sample_sharpe),
                "in_sample_dsr": _finite_or_none(rec.in_sample_dsr),
                "breakeven_bps": _finite_or_none(rec.breakeven_bps),
                "ann_turnover": _finite_or_none(rec.ann_turnover),
                "max_drawdown": _finite_or_none(rec.max_drawdown),
                "cagr": _finite_or_none(rec.cagr),
                "max_corr_existing": _finite_or_none(rec.max_corr_existing),
                "most_correlated_id": rec.most_correlated_id,
                "delta_sharpe": _finite_or_none(rec.delta_sharpe),
                "delta_dsr": _finite_or_none(rec.delta_dsr),
                "delta_breakeven_bps": _finite_or_none(rec.delta_breakeven_bps),
                "delta_turnover": _finite_or_none(rec.delta_turnover),
                "cumulative_trials_n": int(rec.cumulative_trials_n),
                "n_obs": int(rec.n_obs),
                "equity_t": list(rec._equity_t),
                "equity_v": list(rec._equity_v),
                "created_at": rec.ts,
            }
        )
    return out


def records_to_arrow(records: list[AttemptRecord], experiment_id: str) -> pa.Table:
    """Convert experiment attempt records into an Arrow table matching ``contract.RND_TRIALS_SCHEMA``."""
    from .contract import RND_TRIALS_SCHEMA

    rows = []
    for r in records:
        rows.append(
            {
                "experiment_id": experiment_id,
                "attempt": int(r.attempt),
                "candidate_id": r.candidate_id,
                "ts": pd.Timestamp(r.ts).tz_convert("UTC")
                if pd.Timestamp(r.ts).tzinfo
                else pd.Timestamp(r.ts, tz="UTC"),
                "llm_model": r.model,
                "prompt_sha256": r.prompt_sha256,
                "response_sha256": r.response_sha256,
                "code_sha256": r.code_sha256,
                "outcome": r.outcome,
                "reason": r.reason,
                "in_sample_sharpe": _finite_or_none(r.in_sample_sharpe),
                "in_sample_sharpe_period": _finite_or_none(r.in_sample_sharpe_period),
                "in_sample_dsr": _finite_or_none(r.in_sample_dsr),
                "breakeven_bps": _finite_or_none(r.breakeven_bps),
                "ann_turnover": _finite_or_none(r.ann_turnover),
                "n_obs": int(r.n_obs),
                "tokens_in": int(r.tokens_in),
                "tokens_out": int(r.tokens_out),
                "latency_ms": float(r.latency_ms),
                "staged_module_id": r.staged_module_id,
            }
        )
    return pa.Table.from_pylist(rows, schema=RND_TRIALS_SCHEMA)


# --------------------------------------------------------------------------------------------------
# Conforming staged strategy package generator
# --------------------------------------------------------------------------------------------------


def render_staged_strategy(
    *,
    staged_root: Path,
    module_id: str,
    record: AttemptRecord,
    experiment_id: str,
    train_cutoff_as_of: str,
    n_trials: int,
    var_sr_period: float | None,
    cost_bps: float = 10.0,
) -> dict[str, Any]:
    """Write a complete, contract-1.3 conforming strategy module under ``staged_root/<module_id>/``."""
    target = Path(staged_root) / module_id
    pkg = module_id.replace("-", "_")
    src_pkg = target / "src" / pkg
    tests_dir = target / "tests"
    src_pkg.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    module_rel = f"modules/strategies/{module_id}"
    label = f"R&D {record.title[:28]}" if record.title else module_id
    cutoff_iso = (
        pd.Timestamp(train_cutoff_as_of).tz_convert("UTC").isoformat()
        if pd.Timestamp(train_cutoff_as_of).tzinfo
        else pd.Timestamp(train_cutoff_as_of, tz="UTC").isoformat()
    )

    manifest = {
        "module_id": module_id,
        "kind": "strategy",
        "version": "0.1.0",
        "contract": CONTRACT_VERSION,
        "description": f"R&D Alpha Lab candidate ({record.candidate_id}) promoted from experiment {experiment_id}.",
        "capabilities_required": ["equities.us.ohlcv"],
        "capabilities_provided": ["strategy.returns", "strategy.signals"],
        "data_modes": ["simulated", "hybrid", "replay"],
        "trials": int(n_trials),
        "port": 8080,
        "endpoints": {"health": "/health", "manifest": "/manifest", "metrics": "/metrics", "run": "/v1/run"},
        "resources": {"cpus": 0.75, "memory": "1024m"},
        "topology": {
            "compose_project": f"qsp-mod-{module_id}",
            "networks": ["qsp_compute"],
            "containers": [{"name": f"qsp-{module_id}", "role": "main", "networks": ["qsp_compute"]}],
        },
        "lineage": {
            "generator": "rnd-alpha-lab",
            "experiment_id": experiment_id,
            "attempt": int(record.attempt),
            "llm_model": record.model,
            "train_cutoff_as_of": cutoff_iso,
            "code_sha256": record.code_sha256,
            "prompt_sha256": record.prompt_sha256,
            "cumulative_trials_n": int(record.cumulative_trials_n or n_trials),
            "generation": int(record.generation),
            "evolution_mode": record.evolution_mode,
            "parent_ids": list(record.parent_ids),
        },
        "ui": {"label": label, "color": "#a855f7", "panels": ["equity", "drawdown"]},
    }
    (target / "module.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    dockerfile = (
        "ARG QSP_BASE=qsp-base:local\n"
        "FROM ${QSP_BASE}\n"
        f"COPY {module_rel}/src /app/src\n"
        f"COPY {module_rel}/module.manifest.json /app/module.manifest.json\n"
        "ENV PYTHONPATH=/app/src:/opt/qsp_core/src QSP_MANIFEST=/app/module.manifest.json\n"
        "EXPOSE 8080\n"
        f'CMD ["python", "-m", "{pkg}.main"]\n'
    )
    (target / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    compose = (
        f"# Generated by rnd-alpha-lab (experiment {experiment_id}, attempt {record.attempt}).\n"
        f"name: qsp-mod-{module_id}\n\n"
        "services:\n"
        f"  {module_id}:\n"
        "    build:\n"
        "      context: ../../..\n"
        f"      dockerfile: {module_rel}/Dockerfile\n"
        '      args: { QSP_BASE: "qsp-base:${QSP_BASE_TAG:-local}" }\n'
        f"    image: qsp/{module_id}:0.1.0\n"
        f"    container_name: qsp-{module_id}\n"
        f"    hostname: {module_id}\n"
        '    user: "10001:10001"\n'
        "    environment:\n"
        "      QSP_CONTROL_URL: http://control-plane:8000\n"
        "      QSP_DATAHUB_URL: http://data-hub:8000\n"
        '      OMP_NUM_THREADS: "1"\n'
        '      OPENBLAS_NUM_THREADS: "1"\n'
        '      MKL_NUM_THREADS: "1"\n'
        "    networks: [qsp_compute]\n"
        '    expose: ["8080"]\n'
        "    read_only: true\n"
        '    tmpfs: ["/tmp:size=128m,mode=1777"]\n'
        "    cap_drop: [ALL]\n"
        '    security_opt: ["no-new-privileges:true"]\n'
        "    cpus: 0.75\n"
        "    mem_limit: 1024m\n"
        "    pids_limit: 128\n"
        "    stop_grace_period: 20s\n"
        "    restart: unless-stopped\n"
        "    healthcheck:\n"
        '      test: ["CMD", "python", "-c",\n'
        "        \"import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)\"]\n"
        "      interval: 5s\n"
        "      timeout: 3s\n"
        "      retries: 24\n"
        "      start_period: 5s\n"
        "    logging:\n"
        "      driver: json-file\n"
        '      options: { max-size: "10m", max-file: "3" }\n'
        f"    labels: {{ io.qsp.role: module, io.qsp.module_id: {module_id}, io.qsp.kind: strategy }}\n\n"
        "networks:\n"
        "  qsp_compute:\n"
        "    external: true\n"
        "    name: qsp_compute\n"
    )
    (target / "docker-compose.yml").write_text(compose, encoding="utf-8")

    pyproject = f'[project]\nname = "{pkg}"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n'
    (target / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")

    logic_src = (
        f'"""Auto-generated causal strategy from rnd-alpha-lab ({experiment_id}, attempt {record.attempt})."""\n\n'
        "from __future__ import annotations\n\n"
        "from typing import Any\n\n"
        "from qsp_core import engine\n"
        "from qsp_core.bitemporal import PointInTimeView\n\n"
        "DEFAULTS: dict[str, Any] = {}\n\n" + record.code.rstrip() + "\n\n\n"
        "def run(\n"
        "    view: PointInTimeView,\n"
        "    params: dict[str, Any] | None = None,\n"
        "    cancelled: Any = None,\n"
        ") -> dict[str, Any]:\n"
        "    del cancelled\n"
        "    p = {**DEFAULTS, **(params or {})}\n"
        "    w = weights(view, p)\n"
        "    col = 'adj_close' if 'adj_close' in view.latest().columns else 'close'\n"
        "    close = view.panel(col, vintage='latest').sort_index().reindex(w.index).ffill()\n"
        "    returns = close.pct_change(fill_method=None).fillna(0.0)\n"
        "    book = engine.run_backtest(w, returns, lag=1)\n"
        "    act = book.index[book['gross_exposure'] > 0]\n"
        "    if len(act):\n"
        "        book = book.loc[act[0]:]\n"
        "    signals = engine.weight_changes(w.loc[book.index])\n"
        "    return {\n"
        "        'book': book,\n"
        "        'signals': signals,\n"
        "        'diagnostics': {\n"
        f"            'experiment_id': {experiment_id!r},\n"
        f"            'attempt': {int(record.attempt)},\n"
        f"            'code_sha256': {record.code_sha256!r},\n"
        "        },\n"
        "    }\n"
    )
    (src_pkg / "logic.py").write_text(logic_src, encoding="utf-8")

    main_src = (
        f'"""{module_id} - container entry point."""\n\n'
        "from __future__ import annotations\n\n"
        "from qsp_core import runtime\n"
        "from qsp_core.bitemporal import PointInTimeView\n\n"
        "from . import logic\n\n\n"
        "def on_run(ctx: runtime.StrategyContext) -> dict:\n"
        '    view = PointInTimeView(ctx.dataset("equities.us.ohlcv", revisions="all"), ctx.as_of)\n'
        "    params = {**logic.DEFAULTS, **ctx.params}\n"
        "    result = logic.run(view, params, cancelled=ctx.cancelled)\n"
        '    return ctx.publish(result["book"], result["signals"], params, result["diagnostics"])\n\n\n'
        'if __name__ == "__main__":\n'
        "    runtime.serve(on_run=on_run)\n"
    )
    (src_pkg / "main.py").write_text(main_src, encoding="utf-8")

    test_src = (
        f'"""Causality perturbation test for promoted candidate {module_id}."""\n\n'
        "from __future__ import annotations\n\n"
        "import importlib.util\n"
        "from pathlib import Path\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from qsp_core.bitemporal import PointInTimeView\n"
        "from qsp_core.rnd import check_perturbation_invariance, perturb_bars_frame\n\n"
        f'LOGIC_PATH = Path(__file__).resolve().parents[1] / "src" / "{pkg}" / "logic.py"\n\n\n'
        "def _load_logic():\n"
        '    spec = importlib.util.spec_from_file_location("staged_logic", LOGIC_PATH)\n'
        "    assert spec and spec.loader\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    return mod\n\n\n"
        "def test_future_perturbation_causality() -> None:\n"
        "    rng = np.random.default_rng(42)\n"
        '    dates = pd.date_range("2024-01-01", periods=320, freq="1D", tz="UTC")\n'
        "    rows = []\n"
        "    for i in range(12):\n"
        '        sym = f"SYM{i:02d}"\n'
        "        drift = 0.0002 + 0.0003 * i\n"
        "        px = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.015, len(dates))))\n"
        "        for dt, c in zip(dates, px, strict=True):\n"
        "            rows.append({\n"
        '                "symbol": sym, "event_time": dt, "knowledge_time": dt,\n'
        '                "open": float(c), "high": float(c * 1.01), "low": float(c * 0.99),\n'
        '                "close": float(c), "adj_close": float(c), "volume": 1000.0,\n'
        "            })\n"
        "    df = pd.DataFrame(rows)\n"
        "    pert, split_ts = perturb_bars_frame(df)\n"
        "    as_of = dates[-1]\n"
        "    logic = _load_logic()\n"
        "    w_base = logic.weights(PointInTimeView(df, as_of), {})\n"
        "    w_pert = logic.weights(PointInTimeView(pert, as_of), {})\n"
        "    ok, max_diff = check_perturbation_invariance(w_base, w_pert, split_ts, tol=1e-12)\n"
        '    assert ok, f"future perturbation leaked into past weights: max_diff={max_diff}"\n'
    )
    (tests_dir / "test_logic.py").write_text(test_src, encoding="utf-8")

    scorecard = {
        "module_id": module_id,
        "experiment_id": experiment_id,
        "attempt": int(record.attempt),
        "candidate_id": record.candidate_id,
        "title": record.title,
        "llm_model": record.model,
        "train_cutoff_as_of": cutoff_iso,
        "code_sha256": record.code_sha256,
        "prompt_sha256": record.prompt_sha256,
        "trials": int(n_trials),
        "var_sr_period": _finite_or_none(var_sr_period),
        "cost_bps": float(cost_bps),
        "in_sample_sharpe": _finite_or_none(record.in_sample_sharpe),
        "in_sample_sharpe_period": _finite_or_none(record.in_sample_sharpe_period),
        "in_sample_dsr": _finite_or_none(record.in_sample_dsr),
        "breakeven_bps": _finite_or_none(record.breakeven_bps),
        "ann_turnover": _finite_or_none(record.ann_turnover),
        "max_drawdown": _finite_or_none(record.max_drawdown),
        "cagr": _finite_or_none(record.cagr),
        "n_obs": int(record.n_obs),
        "staged_at": datetime.now(UTC).isoformat(),
    }
    (target / "scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    memo = (
        f"# {module_id} — {record.title}\n\n"
        "Machine-generated strategy candidate staged by **`rnd-alpha-lab`** (Milestone M9).\n\n"
        "## Lineage & Provenance\n"
        f"- **Experiment ID:** `{experiment_id}` (attempt `{record.attempt}` / `{n_trials}`)\n"
        f"- **Model:** `{record.model}`\n"
        f"- **Train Cutoff (`read_ceiling`):** `{cutoff_iso}`\n"
        f"- **Code SHA-256:** `{record.code_sha256}`\n"
        f"- **Prompt SHA-256:** `{record.prompt_sha256}`\n\n"
        "## In-Sample Performance (`[SIM]` / Strictly Pre-Cutoff)\n"
        f"- **Cost Basis:** `{cost_bps:.1f} bps` linear, execution `lag = 1`\n"
        f"- **Trials (`N`):** `{n_trials}` (all LLM attempts recorded in `rnd.trials`)\n"
        f"- **Annualized Sharpe (excess):** `{scorecard['in_sample_sharpe']}`\n"
        f"- **Deflated Sharpe Ratio (DSR):** `{scorecard['in_sample_dsr']}`\n"
        f"- **Breakeven Cost (bps):** `{scorecard['breakeven_bps']}`\n"
        f"- **Annualized Turnover:** `{scorecard['ann_turnover']}`\n"
        f"- **Max Drawdown:** `{scorecard['max_drawdown']}`\n\n"
        "## Hold-Out Notice\n"
        "This package has **never** observed data after `train_cutoff_as_of`. "
        f"Run `qsp module promote {module_id}` to verify conformance, execute the perturbation test, "
        "and evaluate on the full period (consuming hold-out budget).\n"
    )
    (target / "MEMO.md").write_text(memo, encoding="utf-8")
    return scorecard
