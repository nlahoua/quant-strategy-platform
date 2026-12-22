"""Deep quant-research diagnostics: walk-forward fold stability, strictly causal F_{t-1}
regime decomposition, multi-strategy regime/tail correlation matrices, and paired Sharpe
difference hypothesis tests (Jobson-Korkie-Memmel 2003 & Ledoit-Wolf 2008 Bartlett-HAC).

All regime labels at bar ``t`` used for attribution depend strictly on information available
at ``t - 1`` (lag >= 1). Ex-post tail slices are explicitly flagged ``causal: False``.

References
----------
* Jobson, J. D. & Korkie, B. M. (1981). Performance Hypothesis Testing with the Sharpe and
  Treynor Measures. Journal of Finance 36(4).
* Memmel, C. (2003). Performance Hypothesis Testing with the Sharpe Ratio. Finance Letters 1.
* Ledoit, O. & Wolf, M. (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio.
  Journal of Empirical Finance 15(5), Section 3.1.
* Bailey, D. H., Borwein, J. M., Lopez de Prado, M. & Zhu, Q. J. (2017). The Probability of
  Backtest Overfitting. Journal of Computational Finance 20(4).
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.stats import rankdata

from . import dsp, metrics, stats

VOL_SHORT_WINDOW = 20
VOL_LONG_WINDOW = 252
VOL_MIN_BARS = 60
VOL_CALM_MAX = 0.80
VOL_NORMAL_MAX = 1.25

SPEC_ENTROPY_WINDOW = 64
SPEC_ENTROPY_NPERSEG = 32
SPEC_STRUCTURED_MAX = 0.72
SPEC_MIXED_MAX = 0.88

Z_95 = 1.959963984540054


def _clean_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sharpe_cols(m: np.ndarray, periods_per_year: float) -> np.ndarray:
    mu = np.nanmean(m, axis=0)
    sd = np.nanstd(m, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, mu / sd * math.sqrt(periods_per_year), np.nan)


# --------------------------------------------------------------------------------------------------
# 1. Walk-forward fold stability & parameter drift
# --------------------------------------------------------------------------------------------------


def fold_stability(
    walk_forward_doc: dict[str, Any] | None,
    trials_matrix: pd.DataFrame | None,
    param_grid: dict[str, dict[str, Any]] | None = None,
    periods_per_year: float = 252.0,
) -> dict[str, Any]:
    """Summarize walk-forward fold-level stability, OOS relative ranks, and parameter drift.

    Uses the same relative rank convention as ``validation.cscv_pbo``:
    ``rank_pct = rank / (n_configs + 1)`` where ``1`` is worst and ``n_configs`` is best.
    """
    windows = list((walk_forward_doc or {}).get("windows") or [])
    if not windows:
        return {
            "n_folds": 0,
            "n_switches": 0,
            "switch_rate": None,
            "parameter_stability": None,
            "positive_oos_fold_share": None,
            "median_oos_rank_pct": None,
            "dominant_config_id": None,
            "dominant_config_share": None,
            "folds": [],
            "param_drift": {},
        }

    values: np.ndarray | None = None
    col_pos: dict[str, int] = {}
    n_cfg = 0
    if trials_matrix is not None and not trials_matrix.empty:
        values = trials_matrix.to_numpy(dtype=float)
        cols = [str(c) for c in trials_matrix.columns]
        col_pos = {c: i for i, c in enumerate(cols)}
        n_cfg = len(cols)

    folds: list[dict[str, Any]] = []
    chosen_ids: list[str] = []
    oos_ranks: list[float] = []
    oos_pos_flags: list[bool] = []
    n_switches = 0
    prev_chosen: str | None = None

    for idx, w in enumerate(windows):
        chosen = str(w.get("chosen", ""))
        switched = bool(idx > 0 and prev_chosen is not None and chosen != prev_chosen)
        if switched:
            n_switches += 1
        prev_chosen = chosen
        chosen_ids.append(chosen)

        is_sr = _clean_float(w.get("is_sharpe"))
        oos_sr = _clean_float(w.get("oos_sharpe"))
        if oos_sr is not None:
            oos_pos_flags.append(oos_sr > 0.0)

        rank_val: float | None = None
        rank_pct: float | None = None
        o_start = w.get("oos_start")
        o_end = w.get("oos_end")
        if (
            values is not None
            and n_cfg >= 2
            and chosen in col_pos
            and isinstance(o_start, int)
            and isinstance(o_end, int)
            and 0 <= o_start < o_end <= values.shape[0]
        ):
            oos_slice = values[o_start:o_end]
            sr_oos = _sharpe_cols(oos_slice, periods_per_year)
            # Match validation.cscv_pbo: 1 = worst, ties averaged, non-finite -> -inf
            ranks = rankdata(np.where(np.isfinite(sr_oos), sr_oos, -np.inf))
            r_chosen = float(ranks[col_pos[chosen]])
            rank_val = r_chosen
            rank_pct = r_chosen / (n_cfg + 1.0)
            oos_ranks.append(rank_pct)

        folds.append(
            {
                "fold": idx + 1,
                "is_from": w.get("is_from"),
                "is_to": w.get("is_to"),
                "oos_from": w.get("oos_from"),
                "oos_to": w.get("oos_to"),
                "chosen": chosen,
                "is_sharpe": is_sr,
                "oos_sharpe": oos_sr,
                "oos_rank": rank_val,
                "oos_rank_pct": rank_pct,
                "n_configs": n_cfg if n_cfg > 0 else None,
                "switched": switched,
            }
        )

    n_folds = len(folds)
    switch_rate = float(n_switches / (n_folds - 1)) if n_folds > 1 else 0.0
    counts = Counter(chosen_ids)
    dominant_id, dominant_cnt = counts.most_common(1)[0]

    param_drift: dict[str, Any] = {}
    if param_grid:
        numeric_keys: list[str] = []
        seen: set[str] = set()
        for cid in chosen_ids:
            prm = param_grid.get(cid)
            if not isinstance(prm, dict):
                continue
            for k, v in prm.items():
                if k in seen:
                    continue
                if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v)):
                    numeric_keys.append(str(k))
                    seen.add(str(k))
        for k in sorted(numeric_keys):
            seq: list[float | None] = []
            finite_vals: list[float] = []
            for cid in chosen_ids:
                prm = param_grid.get(cid) or {}
                v = prm.get(k) if isinstance(prm, dict) else None
                if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v)):
                    fv = float(v)
                    seq.append(fv)
                    finite_vals.append(fv)
                else:
                    seq.append(None)
            if finite_vals:
                arr = np.asarray(finite_vals, dtype=float)
                param_drift[k] = {
                    "min": float(arr.min()),
                    "max": float(arr.max()),
                    "mean": float(arr.mean()),
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                    "changed": bool(arr.max() != arr.min()),
                    "values": seq,
                }

    return {
        "n_folds": n_folds,
        "n_switches": n_switches,
        "switch_rate": switch_rate,
        "parameter_stability": 1.0 - switch_rate,
        "positive_oos_fold_share": float(np.mean(oos_pos_flags)) if oos_pos_flags else None,
        "median_oos_rank_pct": float(np.median(oos_ranks)) if oos_ranks else None,
        "dominant_config_id": dominant_id,
        "dominant_config_share": float(dominant_cnt / n_folds),
        "folds": folds,
        "param_drift": param_drift,
    }


# --------------------------------------------------------------------------------------------------
# 2. Strictly causal F_{t-1} regime decomposition & tail contagion
# --------------------------------------------------------------------------------------------------


def _causal_vol_regimes(ref_r: np.ndarray) -> list[str | None]:
    """Assign vol regime label at bar ``t`` using strictly ``ref_r[:t]`` (lag >= 1).

    Matches ``qsp_core.regime._vol_pulse`` thresholds:
    ``calm`` (< 0.80), ``normal`` (<= 1.25), ``stressed`` (> 1.25).
    """
    n = ref_r.size
    labels: list[str | None] = [None] * n
    if n <= VOL_MIN_BARS:
        return labels
    for t in range(VOL_MIN_BARS, n):
        short_w = ref_r[max(0, t - VOL_SHORT_WINDOW) : t]
        long_w = ref_r[max(0, t - VOL_LONG_WINDOW) : t]
        s_short = float(np.std(short_w, ddof=1))
        s_long = float(np.std(long_w, ddof=1))
        if not (math.isfinite(s_short) and math.isfinite(s_long) and s_long > 1e-12):
            continue
        ratio = s_short / s_long
        if ratio < VOL_CALM_MAX:
            labels[t] = "calm"
        elif ratio <= VOL_NORMAL_MAX:
            labels[t] = "normal"
        else:
            labels[t] = "stressed"
    return labels


def _causal_spectral_regimes(ref_r: np.ndarray) -> list[str | None]:
    """Assign spectral entropy regime label at bar ``t`` using ``ent[t - 1]`` (lag >= 1).

    Matches ``qsp_core.regime._dsp_pulse`` thresholds:
    ``structured`` (< 0.72), ``mixed`` (<= 0.88), ``noisy`` (> 0.88).
    """
    n = ref_r.size
    labels: list[str | None] = [None] * n
    if n <= SPEC_ENTROPY_WINDOW:
        return labels
    ent = dsp.rolling_welch_entropy(ref_r, window=SPEC_ENTROPY_WINDOW, nperseg=SPEC_ENTROPY_NPERSEG)["spectral_entropy"]
    for t in range(SPEC_ENTROPY_WINDOW, n):
        h = float(ent[t - 1])
        if not math.isfinite(h):
            continue
        if h < SPEC_STRUCTURED_MAX:
            labels[t] = "structured"
        elif h <= SPEC_MIXED_MAX:
            labels[t] = "mixed"
        else:
            labels[t] = "noisy"
    return labels


def _bucket_metrics(
    net: np.ndarray,
    ex: np.ndarray,
    mask: np.ndarray,
    total_labeled: int,
    periods_per_year: float,
) -> dict[str, Any]:
    n_obs = int(np.sum(mask))
    if n_obs == 0:
        return {
            "n_obs": 0,
            "share": 0.0,
            "ann_return": None,
            "ann_vol": None,
            "sharpe": None,
            "hit_rate": None,
            "max_drawdown": None,
            "cvar_95": None,
            "mean_excess": None,
        }
    r_sub = net[mask]
    e_sub = ex[mask]
    return {
        "n_obs": n_obs,
        "share": float(n_obs / total_labeled) if total_labeled > 0 else 0.0,
        "ann_return": _clean_float(float(np.mean(r_sub) * periods_per_year)),
        "ann_vol": _clean_float(float(np.std(r_sub, ddof=1) * math.sqrt(periods_per_year))) if n_obs >= 2 else None,
        "sharpe": _clean_float(stats.sharpe(e_sub, periods_per_year)) if n_obs >= 2 else None,
        "hit_rate": _clean_float(float(np.mean(r_sub > 0.0))),
        "max_drawdown": _clean_float(stats.max_drawdown(r_sub)),
        "cvar_95": _clean_float(metrics.cvar_historical(r_sub, 0.95)),
        "mean_excess": _clean_float(float(np.mean(e_sub))),
    }


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or y.size < 3:
        return None
    sx = float(np.std(x, ddof=1))
    sy = float(np.std(y, ddof=1))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    c = float(np.corrcoef(x, y)[0, 1])
    return c if math.isfinite(c) else None


def regime_decomposition(
    net: np.ndarray,
    rf: np.ndarray | None = None,
    periods_per_year: float = 252.0,
    benchmark: np.ndarray | None = None,
    reference_source: str = "self",
) -> dict[str, Any]:
    """Decompose strategy returns across strictly causal ``F_{t-1}`` volatility and spectral regimes.

    Regime labels at bar ``t`` depend exclusively on reference returns ``0..t-1`` (lag = 1).
    Also reports ex-post tail correlation / contagion versus the reference series when available.
    """
    r = np.nan_to_num(np.asarray(net, dtype=float))
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else np.zeros_like(r)
    ex = r - f
    n = r.size

    use_bench = False
    if benchmark is not None:
        b = np.asarray(benchmark, dtype=float)
        if b.size == n and int(np.isfinite(b).sum()) >= VOL_MIN_BARS and float(np.nanstd(b, ddof=1)) > 1e-12:
            ref_r = np.nan_to_num(b)
            use_bench = True
            ref_src = "benchmark" if reference_source == "self" else reference_source
        else:
            ref_r = r
            ref_src = reference_source
    else:
        ref_r = r
        ref_src = reference_source

    vol_labels = _causal_vol_regimes(ref_r)
    vol_arr = np.array(vol_labels, dtype=object)
    vol_valid = sum(1 for x in vol_labels if x is not None)
    vol_buckets = {
        name: _bucket_metrics(r, ex, vol_arr == name, vol_valid, periods_per_year)
        for name in ("calm", "normal", "stressed")
    }

    spec_labels = _causal_spectral_regimes(ref_r)
    spec_arr = np.array(spec_labels, dtype=object)
    spec_valid = sum(1 for x in spec_labels if x is not None)
    spec_buckets = {
        name: _bucket_metrics(r, ex, spec_arr == name, spec_valid, periods_per_year)
        for name in ("structured", "mixed", "noisy")
    }

    tail_corr: dict[str, Any] | None = None
    if use_bench and n >= 20:
        q10 = float(np.quantile(ref_r, 0.10))
        q90 = float(np.quantile(ref_r, 0.90))
        left_mask = ref_r <= q10
        right_mask = ref_r >= q90
        full_c = _safe_corr(r, ref_r)
        left_c = _safe_corr(r[left_mask], ref_r[left_mask])
        right_c = _safe_corr(r[right_mask], ref_r[right_mask])
        delta = (left_c - full_c) if (left_c is not None and full_c is not None) else None
        tail_corr = {
            "causal": False,
            "full_corr": full_c,
            "left_tail_10pct_corr": left_c,
            "left_tail_n": int(np.sum(left_mask)),
            "right_tail_10pct_corr": right_c,
            "right_tail_n": int(np.sum(right_mask)),
            "tail_contagion_delta": delta,
        }

    return {
        "lag": 1,
        "causal": True,
        "reference_source": ref_src,
        "n_obs": n,
        "vol_labeled_obs": vol_valid,
        "vol_regimes": vol_buckets,
        "spectral_labeled_obs": spec_valid,
        "spectral_regimes": spec_buckets,
        "tail_correlation": tail_corr,
    }


# --------------------------------------------------------------------------------------------------
# 3. Multi-strategy regime & tail correlation matrices
# --------------------------------------------------------------------------------------------------


def _corr_payload(df: pd.DataFrame, mask: np.ndarray, causal: bool) -> dict[str, Any]:
    cols = [str(c) for c in df.columns]
    sub = df.iloc[mask]
    n_obs = len(sub)
    m = len(cols)
    if n_obs < 3 or m == 0:
        return {
            "modules": cols,
            "matrix": [[1.0 if i == j else None for j in range(m)] for i in range(m)],
            "n_obs": n_obs,
            "mean_offdiag_corr": None,
            "causal": causal,
        }
    corr = sub.corr().to_numpy(dtype=float)
    mat = [[_clean_float(corr[i, j]) for j in range(m)] for i in range(m)]
    offdiag = [corr[i, j] for i in range(m) for j in range(i + 1, m) if math.isfinite(corr[i, j])]
    return {
        "modules": cols,
        "matrix": mat,
        "n_obs": n_obs,
        "mean_offdiag_corr": float(np.mean(offdiag)) if offdiag else None,
        "causal": causal,
    }


def multi_strategy_regime_correlations(
    net_df: pd.DataFrame,
    reference_series: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Compute M x M strategy correlation matrices across causal vol regimes and left-tail 10%.

    ``full``, ``calm_normal``, and ``stressed`` use strictly causal ``F_{t-1}`` volatility
    regime labels. ``left_tail_10pct`` is an ex-post diagnostic slice (``causal: False``).
    """
    if net_df is None or net_df.empty:
        empty = {"modules": [], "matrix": [], "n_obs": 0, "mean_offdiag_corr": None, "causal": True}
        return {
            "reference_source": "equal_weight_mean",
            "lag": 1,
            "full": empty,
            "calm_normal": empty,
            "stressed": empty,
            "left_tail_10pct": {**empty, "causal": False},
        }
    df = net_df.fillna(0.0).astype(float)
    n = len(df)
    if reference_series is not None:
        ref_arr = (
            reference_series.reindex(df.index).fillna(0.0).to_numpy(dtype=float)
            if isinstance(reference_series, pd.Series)
            else np.nan_to_num(np.asarray(reference_series, dtype=float))
        )
        if ref_arr.size != n:
            ref_arr = df.mean(axis=1).to_numpy(dtype=float)
            ref_src = "equal_weight_mean"
        else:
            ref_src = "benchmark"
    else:
        ref_arr = df.mean(axis=1).to_numpy(dtype=float)
        ref_src = "equal_weight_mean"

    vol_labels = np.array(_causal_vol_regimes(ref_arr), dtype=object)
    calm_normal_mask = (vol_labels == "calm") | (vol_labels == "normal")
    stressed_mask = vol_labels == "stressed"
    full_mask = np.ones(n, dtype=bool)
    q10 = float(np.quantile(ref_arr, 0.10)) if n >= 10 else float("-inf")
    tail_mask = ref_arr <= q10 if n >= 10 else np.zeros(n, dtype=bool)

    return {
        "reference_source": ref_src,
        "lag": 1,
        "full": _corr_payload(df, full_mask, causal=True),
        "calm_normal": _corr_payload(df, calm_normal_mask, causal=True),
        "stressed": _corr_payload(df, stressed_mask, causal=True),
        "left_tail_10pct": _corr_payload(df, tail_mask, causal=False),
    }


# --------------------------------------------------------------------------------------------------
# 4. Paired Sharpe difference tests (JKM 2003 & Ledoit-Wolf 2008 Bartlett-HAC)
# --------------------------------------------------------------------------------------------------


def sharpe_diff_test(
    r_a: np.ndarray,
    r_b: np.ndarray,
    rf: np.ndarray | None = None,
    periods_per_year: float = 252.0,
    lags: int | None = None,
) -> dict[str, Any]:
    """Test H0: SR(a) == SR(b) using Jobson-Korkie-Memmel (2003) and Ledoit-Wolf (2008) HAC.

    Uses ``ddof=1`` sample standard deviations matching ``qsp_core.stats.sharpe_per_period``;
    the Ledoit-Wolf asymptotic variance of ``f(mu_x, mu_y, gamma_x, gamma_y)`` is scaled by
    ``(T - 1) / T`` so that SEs match the ``ddof=1`` sample Sharpe estimator.
    """
    a = np.asarray(r_a, dtype=float)
    b = np.asarray(r_b, dtype=float)
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else np.zeros_like(a)
    keep = np.isfinite(a) & np.isfinite(b) & np.isfinite(f)
    x = a[keep] - f[keep]
    y = b[keep] - f[keep]
    t = int(x.size)
    ann = math.sqrt(periods_per_year)

    if t < 4:
        return {
            "n_obs": t,
            "periods_per_year": float(periods_per_year),
            "sr_a_per": None,
            "sr_b_per": None,
            "delta_sr_per": None,
            "sr_a_ann": None,
            "sr_b_ann": None,
            "delta_sr_ann": None,
            "corr": None,
            "jkm_se_per": None,
            "jkm_se_ann": None,
            "jkm_z": None,
            "jkm_p_value": None,
            "lw_hac_lags": 0,
            "lw_hac_se_per": None,
            "lw_hac_se_ann": None,
            "lw_hac_z": None,
            "lw_hac_p_value": None,
            "ci95_ann": [None, None],
            "significant_5pct": False,
            "significant_1pct": False,
        }

    mu_x = float(x.mean())
    mu_y = float(y.mean())
    sd_x = float(x.std(ddof=1))
    sd_y = float(y.std(ddof=1))
    if sd_x <= 1e-12 or sd_y <= 1e-12:
        return {
            "n_obs": t,
            "periods_per_year": float(periods_per_year),
            "sr_a_per": None,
            "sr_b_per": None,
            "delta_sr_per": None,
            "sr_a_ann": None,
            "sr_b_ann": None,
            "delta_sr_ann": None,
            "corr": None,
            "jkm_se_per": None,
            "jkm_se_ann": None,
            "jkm_z": None,
            "jkm_p_value": None,
            "lw_hac_lags": 0,
            "lw_hac_se_per": None,
            "lw_hac_se_ann": None,
            "lw_hac_z": None,
            "lw_hac_p_value": None,
            "ci95_ann": [None, None],
            "significant_5pct": False,
            "significant_1pct": False,
        }

    sr_a = mu_x / sd_x
    sr_b = mu_y / sd_y
    delta = sr_a - sr_b
    rho = float(np.corrcoef(x, y)[0, 1])

    # Degenerate identical-series check: exact z = 0, p = 1
    if np.allclose(x, y, atol=0.0, rtol=0.0):
        lw_lags = metrics.newey_west_lags(t) if lags is None else max(int(lags), 0)
        return {
            "n_obs": t,
            "periods_per_year": float(periods_per_year),
            "sr_a_per": sr_a,
            "sr_b_per": sr_b,
            "delta_sr_per": 0.0,
            "sr_a_ann": sr_a * ann,
            "sr_b_ann": sr_b * ann,
            "delta_sr_ann": 0.0,
            "corr": 1.0,
            "jkm_se_per": 0.0,
            "jkm_se_ann": 0.0,
            "jkm_z": 0.0,
            "jkm_p_value": 1.0,
            "lw_hac_lags": lw_lags,
            "lw_hac_se_per": 0.0,
            "lw_hac_se_ann": 0.0,
            "lw_hac_z": 0.0,
            "lw_hac_p_value": 1.0,
            "ci95_ann": [0.0, 0.0],
            "significant_5pct": False,
            "significant_1pct": False,
        }

    # Jobson-Korkie (1981) with Memmel (2003) correction
    theta_jkm = (2.0 * (1.0 - rho) + 0.5 * (sr_a * sr_a + sr_b * sr_b - 2.0 * sr_a * sr_b * rho * rho)) / t
    jkm_se = math.sqrt(max(theta_jkm, 0.0))
    jkm_z: float | None
    jkm_p: float | None
    if jkm_se > 1e-15:
        jkm_z = delta / jkm_se
        jkm_p = float(2.0 * sps.norm.cdf(-abs(jkm_z)))
    else:
        jkm_z = 0.0 if abs(delta) <= 1e-15 else None
        jkm_p = 1.0 if abs(delta) <= 1e-15 else None

    # Ledoit-Wolf (2008) Section 3.1 Bartlett-HAC delta method
    lw_lags = metrics.newey_west_lags(t) if lags is None else max(int(lags), 0)
    lw_lags = min(lw_lags, t - 1)
    gamma_x = float(np.mean(x * x))
    gamma_y = float(np.mean(y * y))
    var_x_pop = max(gamma_x - mu_x * mu_x, 1e-24)
    var_y_pop = max(gamma_y - mu_y * mu_y, 1e-24)

    grad = np.array(
        [
            gamma_x / (var_x_pop**1.5),
            -gamma_y / (var_y_pop**1.5),
            -0.5 * mu_x / (var_x_pop**1.5),
            0.5 * mu_y / (var_y_pop**1.5),
        ],
        dtype=float,
    )
    v = np.column_stack([x - mu_x, y - mu_y, x * x - gamma_x, y * y - gamma_y])
    psi = (v.T @ v) / t
    for j in range(1, lw_lags + 1):
        weight = 1.0 - j / (lw_lags + 1.0)
        g_j = (v[j:].T @ v[:-j]) / t
        psi += weight * (g_j + g_j.T)

    var_f = float(grad @ psi @ grad) / t
    # Exact ddof=1 scaling: SR_ddof1 = sqrt((T-1)/T) * SR_pop
    lw_se = math.sqrt(max(var_f * ((t - 1.0) / t), 0.0))
    lw_z: float | None
    lw_p: float | None
    if lw_se > 1e-15:
        lw_z = delta / lw_se
        lw_p = float(2.0 * sps.norm.cdf(-abs(lw_z)))
    else:
        lw_z = 0.0 if abs(delta) <= 1e-15 else None
        lw_p = 1.0 if abs(delta) <= 1e-15 else None

    delta_ann = delta * ann
    lw_se_ann = lw_se * ann
    ci95 = [delta_ann - Z_95 * lw_se_ann, delta_ann + Z_95 * lw_se_ann]

    return {
        "n_obs": t,
        "periods_per_year": float(periods_per_year),
        "sr_a_per": sr_a,
        "sr_b_per": sr_b,
        "delta_sr_per": delta,
        "sr_a_ann": sr_a * ann,
        "sr_b_ann": sr_b * ann,
        "delta_sr_ann": delta_ann,
        "corr": rho,
        "jkm_se_per": jkm_se,
        "jkm_se_ann": jkm_se * ann,
        "jkm_z": jkm_z,
        "jkm_p_value": jkm_p,
        "lw_hac_lags": lw_lags,
        "lw_hac_se_per": lw_se,
        "lw_hac_se_ann": lw_se_ann,
        "lw_hac_z": lw_z,
        "lw_hac_p_value": lw_p,
        "ci95_ann": ci95,
        "significant_5pct": bool(lw_p is not None and lw_p < 0.05),
        "significant_1pct": bool(lw_p is not None and lw_p < 0.01),
    }


# --------------------------------------------------------------------------------------------------
# 5. Champion vs. Challenger full diff bundle
# --------------------------------------------------------------------------------------------------


def _paired_kpis(
    r: np.ndarray,
    rf: np.ndarray,
    periods_per_year: float,
    turnover: np.ndarray | None,
) -> dict[str, Any]:
    ex = r - rf
    years = max(r.size / periods_per_year, 1e-9)
    dd_vol = math.sqrt(float(np.mean(np.minimum(ex, 0.0) ** 2))) if ex.size else float("nan")
    growth = stats.cagr(r, periods_per_year)
    mdd = stats.max_drawdown(r)
    return {
        "sharpe": _clean_float(stats.sharpe(ex, periods_per_year)),
        "cagr": _clean_float(growth),
        "ann_vol": _clean_float(float(r.std(ddof=1) * math.sqrt(periods_per_year))) if r.size > 1 else None,
        "max_drawdown": _clean_float(mdd),
        "sortino": _clean_float(float(ex.mean() / dd_vol * math.sqrt(periods_per_year))) if dd_vol > 0 else None,
        "calmar": _clean_float(float(growth / abs(mdd))) if mdd < 0 else None,
        "cvar_95": _clean_float(metrics.cvar_historical(r, 0.95)),
        "hit_rate": _clean_float(float(np.mean(r > 0.0))) if r.size else None,
        "ann_turnover": _clean_float(float(np.nansum(turnover) / years)) if turnover is not None else None,
    }


def champion_challenger_diff(
    index: pd.DatetimeIndex,
    r_a: np.ndarray,
    r_b: np.ndarray,
    label_a: str,
    label_b: str,
    rf: np.ndarray | None = None,
    periods_per_year: float = 252.0,
    turnover_a: np.ndarray | None = None,
    turnover_b: np.ndarray | None = None,
    lags: int | None = None,
    max_points: int = 360,
) -> dict[str, Any]:
    """Compare two aligned strategy return series with JKM & LW-HAC tests and relative wealth curve."""
    a = np.nan_to_num(np.asarray(r_a, dtype=float))
    b = np.nan_to_num(np.asarray(r_b, dtype=float))
    f = np.nan_to_num(np.asarray(rf, dtype=float)) if rf is not None else np.zeros_like(a)

    test = sharpe_diff_test(a, b, rf=f, periods_per_year=periods_per_year, lags=lags)
    kpis_a = _paired_kpis(a, f, periods_per_year, turnover_a)
    kpis_b = _paired_kpis(b, f, periods_per_year, turnover_b)

    active = a - b
    te = float(active.std(ddof=1) * math.sqrt(periods_per_year)) if active.size > 1 else float("nan")
    active_ann = float(active.mean() * periods_per_year) if active.size else float("nan")
    ir = float(active_ann / te) if math.isfinite(te) and te > 1e-12 else float("nan")
    win_rate = float(np.mean(active > 0.0)) if active.size else float("nan")

    eq_a = stats.equity_curve(a)
    eq_b = stats.equity_curve(b)
    rel_wealth = np.where(eq_b > 1e-12, eq_a / eq_b, np.nan)
    rel_wealth = np.nan_to_num(rel_wealth, nan=1.0, posinf=1.0, neginf=1.0)

    x_epoch = ((index - pd.Timestamp(0)) / pd.Timedelta(seconds=1)).to_numpy(dtype=float)
    n_pts = min(max(int(max_points), 3), len(index)) if len(index) >= 3 else len(index)
    if len(index) > n_pts >= 3:
        rx, ry = stats.lttb(x_epoch, rel_wealth, n_pts)
        # Keep paired equity samples on nearest LTTB timestamps for synchronized hover/legend
        idx_pos = np.clip(np.searchsorted(x_epoch, rx), 0, len(index) - 1)
        ea_s = eq_a[idx_pos]
        eb_s = eq_b[idx_pos]
        t_out = [str(index[i])[:10] for i in idx_pos]
    else:
        rx, ry = x_epoch, rel_wealth
        ea_s, eb_s = eq_a, eq_b
        t_out = [str(ts)[:10] for ts in index]

    return {
        "champion_label": label_a,
        "challenger_label": label_b,
        "test": test,
        "kpis_champion": kpis_a,
        "kpis_challenger": kpis_b,
        "active": {
            "ann_return": _clean_float(active_ann),
            "tracking_error": _clean_float(te),
            "information_ratio": _clean_float(ir),
            "win_rate": _clean_float(win_rate),
            "correlation": _clean_float(_safe_corr(a, b)),
        },
        "relative_wealth": {
            "t": t_out,
            "epoch": [float(v) for v in rx.tolist()],
            "ratio": [_clean_float(v) for v in ry.tolist()],
            "champion_eq": [_clean_float(v) for v in ea_s.tolist()],
            "challenger_eq": [_clean_float(v) for v in eb_s.tolist()],
        },
    }
