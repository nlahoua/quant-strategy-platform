"""Backtest validation: walk-forward windows, purged k-fold, CSCV / Probability of Backtest Overfitting.

All functions work on a *trials matrix*: one column of per-period net returns for every parameter configuration
a strategy evaluated (its grid), aligned on one calendar. Because every configuration is computed causally (a
return at ``t`` only uses information known before ``t``), slicing the full path equals re-running the strategy
on the slice, apart from the warm-up at the very start, which every configuration shares.

References
----------
* Bailey, D. H., Borwein, J. M., López de Prado, M. & Zhu, Q. J. (2017). The Probability of Backtest
  Overfitting. Journal of Computational Finance 20(4). (CSCV, PBO, performance degradation)
* López de Prado, M. (2018). Advances in Financial Machine Learning, ch. 7 (purged k-fold with embargo) and
  ch. 12 (walk-forward).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# --------------------------------------------------------------------------------------------------
# Walk-forward windows
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Window:
    """One walk-forward step as positions on the calendar: in-sample [is_start, is_end), out-of-sample
    [oos_start, oos_end). ``purge`` periods between the two are dropped, so labels that look ahead into the
    test period cannot be fitted in-sample."""

    is_start: int
    is_end: int
    oos_start: int
    oos_end: int

    def to_dict(self, index: pd.Index | None = None) -> dict[str, Any]:
        d: dict[str, Any] = asdict(self)
        if index is not None:
            d.update(
                {
                    "is_from": str(index[self.is_start]),
                    "is_to": str(index[self.is_end - 1]),
                    "oos_from": str(index[self.oos_start]),
                    "oos_to": str(index[self.oos_end - 1]),
                }
            )
        return d


def walk_forward_windows(
    n: int, is_len: int, oos_len: int, step: int | None = None, anchored: bool = False, purge: int = 0
) -> list[Window]:
    """Rolling (or anchored, expanding) walk-forward windows over ``n`` periods. The out-of-sample blocks are
    disjoint and contiguous when ``step == oos_len`` (the default), so their concatenation is one honest path."""
    if min(is_len, oos_len) < 1 or purge < 0:
        raise ValueError("is_len and oos_len must be >= 1 and purge >= 0")
    step = step or oos_len
    out: list[Window] = []
    start = 0
    while True:
        is_start = 0 if anchored else start
        is_end = start + is_len
        oos_start = is_end + purge
        oos_end = oos_start + oos_len
        if oos_end > n:
            break
        out.append(Window(is_start, is_end, oos_start, oos_end))
        start += step
    return out


def default_windows(n: int, periods_per_year: float, purge: int = 1) -> list[Window]:
    """The platform default: one year in-sample, one quarter out-of-sample, rolling by a quarter. Shorter
    histories shrink both proportionally (IS = 4 x OOS), never below 20 / 5 periods."""
    is_len = int(periods_per_year)
    oos_len = max(int(periods_per_year / 4), 1)
    if is_len + purge + oos_len > n:
        oos_len = max(n // 6, 5)
        is_len = max(4 * oos_len, 20)
    return walk_forward_windows(n, is_len, oos_len, purge=purge)


def _sharpe_cols(m: np.ndarray, periods_per_year: float) -> np.ndarray:
    mu = np.nanmean(m, axis=0)
    sd = np.nanstd(m, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, mu / sd * math.sqrt(periods_per_year), np.nan)


def walk_forward(matrix: pd.DataFrame, windows: list[Window], periods_per_year: float) -> dict[str, Any]:
    """Select the configuration with the best in-sample Sharpe in every window and trade it out-of-sample.

    Returns the concatenated out-of-sample path, the chosen configuration per window, the mean in-sample Sharpe
    of the chosen configurations and the Sharpe of the out-of-sample path. Their ratio is the scorecard's
    "OOS / IS Sharpe": near 1 means the selection generalises, near 0 (or negative) means it was fitted to noise.
    """
    if not windows:
        return {"windows": [], "oos_sharpe": float("nan"), "is_sharpe": float("nan"), "oos_is_sharpe": float("nan")}
    values = matrix.to_numpy(dtype=float)
    cols = list(matrix.columns)
    steps = []
    oos_parts: list[np.ndarray] = []
    oos_index: list[Any] = []
    for w in windows:
        is_sr = _sharpe_cols(values[w.is_start : w.is_end], periods_per_year)
        if np.all(~np.isfinite(is_sr)):
            continue
        best = int(np.nanargmax(is_sr))
        oos = values[w.oos_start : w.oos_end, best]
        oos_parts.append(oos)
        oos_index.extend(matrix.index[w.oos_start : w.oos_end])
        oos_sr = _sharpe_cols(oos[:, None], periods_per_year)[0]
        steps.append(
            {
                **w.to_dict(matrix.index),
                "chosen": cols[best],
                "is_sharpe": float(is_sr[best]),
                "oos_sharpe": float(oos_sr),
            }
        )
    path = np.concatenate(oos_parts) if oos_parts else np.array([])
    oos_sharpe = float(_sharpe_cols(path[:, None], periods_per_year)[0]) if path.size > 2 else float("nan")
    is_sharpe = float(np.mean([s["is_sharpe"] for s in steps])) if steps else float("nan")
    ratio = oos_sharpe / is_sharpe if math.isfinite(is_sharpe) and is_sharpe > 0 else float("nan")
    return {
        "windows": steps,
        "oos_path": pd.Series(path, index=pd.Index(oos_index), dtype=float),
        "oos_sharpe": oos_sharpe,
        "is_sharpe": is_sharpe,
        "oos_is_sharpe": ratio,
        "n_switches": int(sum(1 for a, b in itertools.pairwise(steps) if a["chosen"] != b["chosen"])),
    }


# --------------------------------------------------------------------------------------------------
# Purged k-fold with embargo
# --------------------------------------------------------------------------------------------------


def purged_kfold(n: int, k: int = 5, purge: int = 0, embargo: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Contiguous k-fold splits of 0..n-1. Training drops ``purge`` periods before each test fold (labels that
    overlap it) and ``embargo`` periods after it (serial correlation leaking backwards)."""
    if k < 2 or k > n:
        raise ValueError("need 2 <= k <= n")
    bounds = np.linspace(0, n, k + 1).astype(int)
    all_idx = np.arange(n)
    for lo, hi in itertools.pairwise(bounds):
        test = all_idx[lo:hi]
        keep = (all_idx < lo - purge) | (all_idx >= hi + embargo)
        yield all_idx[keep], test


# --------------------------------------------------------------------------------------------------
# CSCV / PBO
# --------------------------------------------------------------------------------------------------


def cscv_pbo(matrix: pd.DataFrame | np.ndarray, n_splits: int = 16, periods_per_year: float = 365.0) -> dict[str, Any]:
    """Combinatorially symmetric cross-validation (Bailey et al. 2017).

    The T x N matrix is cut into ``n_splits`` (even) contiguous blocks. For every way of choosing half of them as
    in-sample, the configuration with the best in-sample Sharpe is located in the out-of-sample ranking. Its
    relative rank w in (0, 1) gives the logit l = ln(w / (1 - w)); PBO is the share of splits with l <= 0, i.e. the
    probability that the in-sample winner is at or below the out-of-sample median.

    Also returned: the probability of an out-of-sample loss of the winner and the slope of its out-of-sample
    Sharpe on its in-sample Sharpe (performance degradation; negative is typical for overfitted selections).
    """
    m = matrix.to_numpy(dtype=float) if isinstance(matrix, pd.DataFrame) else np.asarray(matrix, float)
    t, n_cfg = m.shape
    if n_splits % 2 or n_splits < 2:
        raise ValueError("n_splits must be even and >= 2")
    if n_cfg < 2 or t < 2 * n_splits:
        return {"pbo": float("nan"), "n_combinations": 0, "n_configs": n_cfg, "reason": "not enough data"}
    m = np.nan_to_num(m)
    # equal blocks; the remainder at the start is dropped (it would make one block longer than the others)
    blk = t // n_splits
    m = m[t - blk * n_splits :]
    blocks = m.reshape(n_splits, blk, n_cfg)
    s1 = blocks.sum(axis=1)  # (S, N)
    s2 = (blocks**2).sum(axis=1)
    combos = np.array(list(itertools.combinations(range(n_splits), n_splits // 2)))
    masks = np.zeros((len(combos), n_splits))
    np.put_along_axis(masks, combos, 1.0, axis=1)
    count = blk * n_splits // 2
    # all splits at once: block sums -> in-sample / out-of-sample sums per split and configuration
    sr_is = _sharpe_from_sums(masks @ s1, masks @ s2, count, periods_per_year)  # (C, N)
    sr_oos = _sharpe_from_sums((1 - masks) @ s1, (1 - masks) @ s2, count, periods_per_year)
    best = np.argmax(np.where(np.isfinite(sr_is), sr_is, -np.inf), axis=1)
    ranks = rankdata(np.where(np.isfinite(sr_oos), sr_oos, -np.inf), axis=1)  # 1 = worst, ties averaged
    rows = np.arange(len(combos))
    w = ranks[rows, best] / (n_cfg + 1.0)
    logits = np.log(w / (1.0 - w))
    is_best, oos_best = sr_is[rows, best], sr_oos[rows, best]
    finite = np.isfinite(is_best) & np.isfinite(oos_best)
    slope = (
        float(np.polyfit(is_best[finite], oos_best[finite], 1)[0])
        if finite.sum() > 2 and np.ptp(is_best[finite]) > 0
        else float("nan")
    )
    hist, edges = np.histogram(logits, bins=20)
    return {
        "pbo": float((logits <= 0).mean()),
        "prob_oos_loss": float((oos_best < 0).mean()),
        "degradation_slope": slope,
        "logit_median": float(np.median(logits)),
        "logit_hist": {"counts": hist.tolist(), "edges": edges.tolist()},
        "n_combinations": len(combos),
        "n_splits": n_splits,
        "n_configs": n_cfg,
        "block_len": blk,
    }


def _sharpe_from_sums(s1: np.ndarray, s2: np.ndarray, n: int, periods_per_year: float) -> np.ndarray:
    mu = s1 / n
    var = (s2 - n * mu * mu) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(var > 1e-24, mu / np.sqrt(np.maximum(var, 0.0)) * math.sqrt(periods_per_year), np.nan)
