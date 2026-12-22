"""Deterministic structural strategy mutation framework & plateau stress-testing (0 app-LLM calls).

Implements 6 strictly causal typed mutation operators, German after-cost/after-tax scoring,
mandatory ``±15–20%`` neighborhood plateau stability testing (anti point-overfitting), and the
two-path selection classifier resolving the clone-gate paradox:

* ``CHAMPION_UPGRADE``: ``corr_parent > 0.85`` with verified net/tax/DSR/turnover/ablation gain
  and passed plateau check (replaces/hardens parent; never double-counted in S4 allocator).
* ``ORTHOGONAL_OFFSPRING``: ``max_corr_all <= 0.75`` with positive cumulative DSR, low PBO,
  diversification/alpha gain, and passed plateau + perturbation checks (new standalone strategy).
* ``REJECTED_MUTANT``: discarded from live code while retained honestly in the SHA-256 ``TrialLedger``.

Zero calls to any LLM or zero-phase (``filtfilt``/``sosfiltfilt``) operator.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import dsp, engine, execution, rnd, stats
from .tax_de import ABGELTUNGSTEUER_SOLI, TEILFREISTELLUNG_RATES

# --------------------------------------------------------------------------------------------------
# 1. Typed Mutation Operator Catalog
# --------------------------------------------------------------------------------------------------

MUTATION_OPERATORS: tuple[dict[str, Any], ...] = (
    {
        "operator_id": "OP_DSP_FILTER_SWAP",
        "badge": "DSP Swap",
        "label": "Signal & Filter Substitution",
        "typical_path": "CHAMPION_UPGRADE",
        "structural_change": True,
        "summary": (
            "Replaces lagged SMA/EMA or raw return z-scores with causal low-phase DSP filters "
            "(SuperSmoother, Bessel, Butterworth, 2-state Kalman) plus robust cross-sectional rank/MAD scaling."
        ),
    },
    {
        "operator_id": "OP_ORTHOGONAL_DECOMP",
        "badge": "Residual/MODWT",
        "label": "Factor Residualization & Wavelet Split",
        "typical_path": "ORTHOGONAL_OFFSPRING",
        "structural_change": True,
        "summary": (
            "Removes market/factor beta via rolling zero-intercept residualization (preserving idiosyncratic "
            "drift) or isolates trend vs. reversion scales with causal MODWT wavelet decomposition."
        ),
    },
    {
        "operator_id": "OP_REGIME_GATE",
        "badge": "Regime Gate",
        "label": "Causal State & Regime Gating",
        "typical_path": "ORTHOGONAL_OFFSPRING",
        "structural_change": True,
        "summary": (
            "Applies a continuous causal multiplier g_t in [0, 1] driven by tabular CUSUM breaks, "
            "Welch spectral entropy, Mantegna-MST correlation compression, or macro rate shocks."
        ),
    },
    {
        "operator_id": "OP_CROSS_SOURCE_ETF_MAP",
        "badge": "Cross-Source/ETF",
        "label": "Cross-Source Confirmation & ETF Look-Through",
        "typical_path": "ORTHOGONAL_OFFSPRING",
        "structural_change": True,
        "summary": (
            "Confirms price signals with publication-delayed secondary sources (Wikipedia 36h lag / BVC news flow) "
            "or projects stock weights through etf.holdings onto liquid UCITS ETFs (30% German Teilfreistellung)."
        ),
    },
    {
        "operator_id": "OP_FRICTION_TAX_HYSTERESIS",
        "badge": "Friction & Tax",
        "label": "Execution, Turnover & Tax Hysteresis",
        "typical_path": "CHAMPION_UPGRADE",
        "structural_change": True,
        "summary": (
            "Applies convex cost-aware deadbands (execution.py), tanh |w_i|<=0.25 saturation, and asymmetric "
            "German tax-aware sell hysteresis to curb unnecessary 26.375% capital-gains realizations."
        ),
    },
    {
        "operator_id": "OP_ABLATION_PRUNE",
        "badge": "Ablation",
        "label": "Complexity Pruning & Branch Ablation",
        "typical_path": "CHAMPION_UPGRADE",
        "structural_change": True,
        "summary": (
            "Systematically removes a sub-filter, noisy branch, or free parameter (delta_k < 0); promoted only "
            "when net DSR holds or improves with lower complexity and lower overfitting risk."
        ),
    },
)

MAX_MUTATION_GENERATION = 4

CROSSOVER_OPERATOR: dict[str, Any] = {
    "operator_id": "OP_CROSSOVER_BLEND",
    "badge": "Crossover A×B",
    "label": "Causal Inverse-Vol Leg Crossover",
    "typical_path": "ORTHOGONAL_OFFSPRING",
    "structural_change": True,
    "summary": (
        "Combines two parent weight streams (Gk x Gm -> G_{max+1}) using strictly causal lag-1 "
        "rolling leg inverse-volatility weights with |w_i|<=0.25 cap."
    ),
}

ALL_EVOLUTION_OPERATORS: tuple[dict[str, Any], ...] = (*MUTATION_OPERATORS, CROSSOVER_OPERATOR)

OPERATOR_MAP: dict[str, dict[str, Any]] = {str(op["operator_id"]): op for op in MUTATION_OPERATORS}

CLASSIFICATION_VALUES = ("CHAMPION_UPGRADE", "ORTHOGONAL_OFFSPRING", "REJECTED_MUTANT")


def operator_meta(operator_id: str) -> dict[str, Any]:
    if operator_id in OPERATOR_MAP:
        return OPERATOR_MAP[operator_id]
    if operator_id == "OP_CROSSOVER_BLEND":
        return CROSSOVER_OPERATOR
    raise ValueError(f"Unknown mutation operator: {operator_id!r}")


def compute_lineage_generation(parent_generations: Sequence[int]) -> int:
    """Compute child generation ``max(parent_gens) + 1`` enforcing ``MAX_MUTATION_GENERATION``."""
    gen = (max(int(g) for g in parent_generations) + 1) if parent_generations else 1
    if gen > MAX_MUTATION_GENERATION:
        raise ValueError(f"max_mutation_generation_exceeded: {gen} > {MAX_MUTATION_GENERATION}")
    return max(1, gen)


def validate_operator_chain(chain: Sequence[str]) -> tuple[bool, str]:
    """Validate an evolutionary operator chain for depth cap, known IDs, and no duplicate consecutive unary ops."""
    if not chain:
        return False, "empty_operator_chain"
    if len(chain) > MAX_MUTATION_GENERATION:
        return False, "max_mutation_generation_exceeded"
    for i, op_id in enumerate(chain):
        try:
            operator_meta(str(op_id))
        except ValueError:
            return False, f"unknown_operator:{op_id}"
        if i > 0 and str(op_id) == str(chain[i - 1]) and str(op_id) != "OP_CROSSOVER_BLEND":
            return False, "duplicate_consecutive_operator"
    return True, "ok"


def _robust_cs_rank(row: np.ndarray) -> np.ndarray:
    """Cross-sectional centered rank scaled to [-1, 1] ignoring NaNs (strictly row-local)."""
    out = np.zeros_like(row, dtype=float)
    ok = np.isfinite(row)
    n = int(ok.sum())
    if n < 2:
        return out
    vals = row[ok]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(n, dtype=float)
    out[ok] = (ranks / max(1.0, float(n - 1))) * 2.0 - 1.0
    return out


def _cap_and_normalize(w: np.ndarray, max_weight: float, *, long_only: bool = True) -> np.ndarray:
    """Apply hard per-asset cap ``|w_i| <= min(0.25, max_weight)`` and gross <= 1.0."""
    cap = min(0.25, max(1e-4, float(max_weight)))
    out = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).copy()
    if long_only:
        out = np.maximum(out, 0.0)
    out = np.clip(out, -cap, cap)
    gross = float(np.sum(np.abs(out)))
    if gross > 1.0:
        out /= gross
    return out


# --------------------------------------------------------------------------------------------------
# 1b. Analytical DSR Trial Budgeting & Strictly Causal EUR Translation
# --------------------------------------------------------------------------------------------------

_EULER_MASCHERONI = 0.5772156649015329


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam rational approximation)."""
    x = min(1.0 - 1e-12, max(1e-12, float(p)))
    a = (
        -39.69683028665376,
        220.9460984245205,
        -275.9285104469687,
        138.357751867269,
        -30.66479806614716,
        2.506628277459239,
    )
    b = (
        -54.47609879822406,
        161.5858368580409,
        -155.6989798598866,
        66.80131188771972,
        -13.28068155288572,
    )
    c = (
        -0.007784894002430293,
        -0.3223964580411365,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    )
    d = (
        0.007784695709041462,
        0.3224671290700398,
        2.445134137142996,
        3.754408661907416,
    )
    plow = 0.02425
    if x < plow:
        q = math.sqrt(-2.0 * math.log(x))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if x > 1.0 - plow:
        q = math.sqrt(-2.0 * math.log(1.0 - x))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    q = x - 0.5
    r = q * q
    return ((((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q) / (
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
    )


def expected_max_sharpe(n_trials: int, sigma_sr: float = 0.25) -> float:
    """Expected maximum annualized Sharpe ratio under ``n_trials`` independent trials (Bailey & Lopez de Prado 2014)."""
    n = max(1, int(n_trials))
    if n <= 1:
        return 0.0
    z1 = _norm_ppf(1.0 - 1.0 / n)
    z2 = _norm_ppf(1.0 - 1.0 / (n * math.e))
    return max(0.0, float(sigma_sr) * ((1.0 - _EULER_MASCHERONI) * z1 + _EULER_MASCHERONI * z2))


def recommend_trial_budget(
    *,
    n_obs: int,
    n_assets: int,
    periods_per_year: float = 252.0,
    sigma_sr: float = 0.22,
    target_detectable_sr: float = 1.10,
    existing_ledger_trials: int = 1,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Analytically bound the trial budget per strategy family using DSR multiple-testing control."""
    ppy = max(1.0, float(periods_per_year))
    years = max(0.25, float(max(1, int(n_obs))) / ppy)
    se_sr = 1.0 / math.sqrt(years)
    z_conf = _norm_ppf(confidence)
    # Cross-sectional breadth grants modest effective independent bets without relaxing the DSR bound blindly.
    breadth_factor = min(1.35, 0.70 + 0.12 * math.log1p(max(1, int(n_assets))))
    max_sr0_allowance = max(0.15, (float(target_detectable_sr) - z_conf * se_sr) * breadth_factor)

    n_cap = 2
    for cand in range(2, 65):
        if expected_max_sharpe(cand, sigma_sr=sigma_sr) <= max_sr0_allowance:
            n_cap = cand
        else:
            break
    n_existing = max(0, int(existing_ledger_trials))
    rec_add = max(0, n_cap - n_existing)
    return {
        "n_family_max": n_cap,
        "existing_ledger_trials": n_existing,
        "recommended_additional_runs": rec_add,
        "sr0_hurdle_at_max": round(expected_max_sharpe(n_cap, sigma_sr=sigma_sr), 4),
        "max_sr0_allowance": round(max_sr0_allowance, 4),
        "se_sr_ann": round(se_sr, 4),
        "breadth_factor": round(breadth_factor, 4),
        "years_pre_cutoff": round(years, 2),
        "n_assets": int(max(0, n_assets)),
    }


def translate_prices_to_eur(
    prices: pd.DataFrame,
    instrument_currencies: dict[str, str],
    ecb_fx_per_eur: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal FX translation into EUR using ECB rates (``1 EUR = X CCY`` -> ``px_eur = px / fx``).

    Aligns FX strictly via forward-fill only (``ffill()``, never ``bfill()``) to guarantee zero look-ahead.
    """
    if prices.empty:
        return prices.copy()
    px = prices.astype(float).sort_index()
    if ecb_fx_per_eur.empty:
        out = pd.DataFrame(index=px.index, columns=px.columns, dtype=float)
        for col in px.columns:
            ccy = str(instrument_currencies.get(str(col), "EUR")).upper()
            out[col] = px[col] if ccy == "EUR" else np.nan
        return out

    fx = ecb_fx_per_eur.copy().astype(float)
    fx.columns = [str(c).upper() for c in fx.columns]
    fx = fx.sort_index()
    union_idx = fx.index.union(px.index).sort_values()
    fx_causal = fx.reindex(union_idx).ffill().reindex(px.index)

    out = pd.DataFrame(index=px.index, columns=px.columns, dtype=float)
    for col in px.columns:
        ccy = str(instrument_currencies.get(str(col), "EUR")).upper()
        if ccy == "EUR":
            out[col] = px[col]
        elif ccy in fx_causal.columns:
            rate = fx_causal[ccy].where(fx_causal[ccy] > 0.0)
            out[col] = px[col] / rate
        else:
            out[col] = np.nan
    return out


# --------------------------------------------------------------------------------------------------
# 2. Six Strictly Causal Structural Mutation Operators
# --------------------------------------------------------------------------------------------------


def op_dsp_filter_swap(
    close_sig: pd.DataFrame,
    *,
    filter_kind: str = "supersmoother",
    fast_period: float = 16.0,
    slow_period: float = 64.0,
    cross_sectional_rank: bool = True,
    vol_window: int = 30,
    target_vol: float = 0.15,
    max_weight: float = 0.25,
    long_only: bool = False,
    periods_per_year: float = 252.0,
    kalman_q: float = 1e-3,
    kalman_r: float = 1e-2,
) -> pd.DataFrame:
    """``OP_DSP_FILTER_SWAP``: causal low-phase DSP filter crossover + optional cross-sectional rank."""
    if close_sig.empty:
        return close_sig.copy()
    px = close_sig.astype(float).where(close_sig > 0.0)
    logp = np.log(px)
    rets = px.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    t_len, n_len = px.shape
    cols = list(px.columns)
    idx = px.index

    if filter_kind == "kalman":
        kf = dsp.kalman_trend(logp, q=kalman_q, r_obs=kalman_r)
        raw_sig = np.tanh(kf["velocity_z"].to_numpy(dtype=float) / 2.0)
    else:
        raw_sig = np.zeros((t_len, n_len), dtype=float)
        fp = max(4.0, float(fast_period))
        sp = max(fp + 4.0, float(slow_period))
        for j in range(n_len):
            col = logp.iloc[:, j].to_numpy(dtype=float)
            ok = np.isfinite(col)
            if int(ok.sum()) < int(sp):
                continue
            first_idx = int(np.argmax(ok))
            # Forward-fill ONLY inside causal history for filter state continuity; weights zeroed on missing bars!
            seg = pd.Series(col[first_idx:]).ffill().to_numpy(dtype=float)
            if filter_kind == "supersmoother":
                fast = np.asarray(dsp.ehlers_supersmoother(seg, period=fp), dtype=float)
                slow = np.asarray(dsp.ehlers_supersmoother(seg, period=sp), dtype=float)
            elif filter_kind in ("butterworth", "bessel"):
                fast = np.asarray(dsp.causal_iir_lowpass(seg, cutoff_period=fp, kind=filter_kind, order=2), dtype=float)
                slow = np.asarray(dsp.causal_iir_lowpass(seg, cutoff_period=sp, kind=filter_kind, order=2), dtype=float)
            else:
                raise ValueError(f"Unsupported causal DSP filter_kind: {filter_kind!r}")
            raw_sig[first_idx:, j] = fast - slow

    vw = max(10, int(vol_window))
    vol_arr = rets.rolling(vw, min_periods=max(5, vw // 2)).std(ddof=1).to_numpy(dtype=float)
    ann_vol = np.maximum(vol_arr * math.sqrt(periods_per_year), 1e-4)
    has_bar = np.isfinite(px.to_numpy(dtype=float)) & np.isfinite(rets.to_numpy(dtype=float))
    W = np.zeros((t_len, n_len), dtype=float)
    warmup = max(int(slow_period), vw)
    for t in range(warmup, t_len):
        s_row = np.where(has_bar[t], raw_sig[t], np.nan)
        if not np.isfinite(s_row).any():
            continue
        if cross_sectional_rank and n_len >= 3:
            score = _robust_cs_rank(s_row)
        else:
            # Robust MAD scale strictly on row t
            vals = s_row[np.isfinite(s_row)]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            denom = max(mad, float(np.nanstd(vals)), 1e-6)
            score = np.tanh(np.nan_to_num(s_row, nan=0.0) / denom)
        scale = np.where(has_bar[t], float(target_vol) / ann_vol[t], 0.0)
        raw_w = np.where(has_bar[t], score * scale / max(1.0, float(n_len) * 0.5), 0.0)
        W[t] = _cap_and_normalize(raw_w, max_weight=max_weight, long_only=long_only)
    return pd.DataFrame(W, index=idx, columns=cols)


def op_orthogonal_decomp(
    returns_sig: pd.DataFrame,
    factor_series: pd.Series | None = None,
    *,
    mode: str = "capm_residual",
    window: int = 126,
    skip: int = 10,
    modwt_level: int = 3,
    top_k: int = 15,
    max_weight: float = 0.10,
    long_only: bool = True,
    rebalance_every: int = 21,
) -> pd.DataFrame:
    """``OP_ORTHOGONAL_DECOMP``: zero-intercept CAPM residual momentum or causal MODWT scale split."""
    if returns_sig.empty:
        return returns_sig.copy()
    idx = returns_sig.index
    cols = list(returns_sig.columns)
    ret = returns_sig.astype(float).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    t_len, n_len = ret.shape
    W = np.zeros((t_len, n_len), dtype=float)
    win = max(30, int(window))
    sk = max(0, int(skip))
    reb = max(1, int(rebalance_every))
    prev_w = np.zeros(n_len, dtype=float)

    if mode in ("modwt_slow", "modwt_reversion"):
        lv = max(2, min(4, int(modwt_level)))
        sig_mat = np.full((t_len, n_len), np.nan, dtype=float)
        for j in range(n_len):
            col = ret[:, j]
            ok = np.isfinite(col)
            if int(ok.sum()) < max(40, win // 2):
                continue
            first_i = int(np.argmax(ok))
            clean = np.nan_to_num(col[first_i:], nan=0.0)
            mw = dsp.causal_modwt(clean, wavelet="db2", levels=lv, energy_span=32)
            if mode == "modwt_slow":
                sig_mat[first_i:, j] = np.asarray(mw["smooth"], dtype=float)
            else:
                details = np.asarray(mw["details"], dtype=float)
                # Contrarian to fast transient wavelet details (d_1 + d_2)
                fast_d = details[0] + (details[1] if details.shape[0] > 1 else 0.0)
                sig_mat[first_i:, j] = -fast_d
        start = max(win, 32)
        for t in range(start, t_len):
            if (t - start) % reb != 0:
                w_cur = np.where(np.isfinite(ret[t]), prev_w, 0.0)
                W[t] = w_cur
                prev_w = w_cur
                continue
            row = sig_mat[t]
            valid = np.isfinite(ret[t]) & np.isfinite(row)
            k_eff = min(max(2, int(top_k)), int(valid.sum()))
            if k_eff < 2:
                prev_w = np.zeros(n_len, dtype=float)
                continue
            idxs = np.where(valid)[0]
            order = np.argsort(row[idxs])[::-1][:k_eff]
            raw_w = np.zeros(n_len, dtype=float)
            raw_w[idxs[order]] = 1.0 / float(k_eff)
            new_w = _cap_and_normalize(raw_w, max_weight=max_weight, long_only=long_only)
            W[t] = new_w
            prev_w = new_w
        return pd.DataFrame(W, index=idx, columns=cols)

    if mode != "capm_residual":
        raise ValueError(f"Unsupported orthogonal decomposition mode: {mode!r}")

    if factor_series is not None:
        fac = factor_series.reindex(idx).to_numpy(dtype=float)
    else:
        fac = np.nan_to_num(np.nanmedian(ret, axis=1), nan=0.0)

    start = win + sk + 2
    for t in range(start, t_len):
        if (t - start) % reb != 0:
            w_cur = np.where(np.isfinite(ret[t]), prev_w, 0.0)
            W[t] = w_cur
            prev_w = w_cur
            continue
        lo = t - win - sk
        hi = t - sk
        x = fac[lo:hi]
        vx = np.isfinite(x)
        if int(vx.sum()) < max(20, win // 2):
            prev_w = np.zeros(n_len, dtype=float)
            continue
        x_m = float(x[vx].mean())
        xc = np.where(vx, x - x_m, 0.0)[:, None]
        var_x = float(np.dot(xc[:, 0], xc[:, 0]))
        if var_x <= 1e-12:
            continue
        Y_sub = ret[lo:hi]
        vy = np.isfinite(Y_sub) & vx[:, None]
        cnt = vy.sum(axis=0)
        elig = np.isfinite(ret[t]) & (cnt >= max(20, int(0.75 * vx.sum())))
        k_eff = min(max(2, int(top_k)), int(elig.sum()))
        if k_eff < 2:
            prev_w = np.zeros(n_len, dtype=float)
            continue
        idxs = np.where(elig)[0]
        Y = np.where(vy[:, idxs], Y_sub[:, idxs], 0.0)
        c_i = np.maximum(cnt[idxs], 1)
        ym = Y.sum(axis=0) / c_i
        yc = np.where(vy[:, idxs], Y - ym[None, :], 0.0)
        betas = (xc * yc).sum(axis=0) / var_x
        x_raw = np.where(vx, x, 0.0)[:, None]
        # Zero-intercept residual preserves idiosyncratic drift alpha_i
        resid = np.where(vy[:, idxs], Y - betas[None, :] * x_raw, 0.0)
        rm = resid.sum(axis=0) / c_i
        rc = np.where(vy[:, idxs], resid - rm[None, :], 0.0)
        rsd = np.sqrt(np.maximum((rc**2).sum(axis=0) / np.maximum(c_i - 1, 1), 1e-12))
        t_stat = (rm / rsd) * np.sqrt(c_i)
        order = np.argsort(np.where(np.isfinite(t_stat), t_stat, -1e9))[::-1][:k_eff]
        raw_w = np.zeros(n_len, dtype=float)
        raw_w[idxs[order]] = 1.0 / float(k_eff)
        new_w = _cap_and_normalize(raw_w, max_weight=max_weight, long_only=long_only)
        W[t] = new_w
        prev_w = new_w
    return pd.DataFrame(W, index=idx, columns=cols)


def op_regime_gate(
    parent_weights: pd.DataFrame,
    returns_sig: pd.DataFrame,
    *,
    gate_kind: str = "cusum_entropy",
    window: int = 60,
    cusum_h: float = 3.5,
    brake_bars: int = 5,
    floor_scale: float = 0.15,
    macro_rate_diff: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """``OP_REGIME_GATE``: continuous causal multiplier ``g_t in [floor_scale, 1.0]``."""
    idx = parent_weights.index
    t_len = len(idx)
    if t_len == 0:
        return parent_weights.copy(), pd.Series(dtype=float, index=idx)
    ret = returns_sig.reindex(index=idx).astype(float).replace([np.inf, -np.inf], np.nan)
    mkt = ret.mean(axis=1, skipna=True).fillna(0.0).to_numpy(dtype=float)
    fl = max(0.0, min(1.0, float(floor_scale)))
    win = max(24, int(window))
    g = np.ones(t_len, dtype=float)

    if gate_kind == "cusum_entropy":
        cs = dsp.causal_cusum(mkt, window=win, k=0.5, h=float(cusum_h), reset_on_alarm=True)
        alarms = np.asarray(cs["alarms"], dtype=bool)
        ent_win = max(32, min(64, win))
        ent_arr = dsp.rolling_welch_entropy(mkt, window=ent_win, nperseg=min(32, ent_win // 2))["spectral_entropy"]
        cool = 0
        for t in range(t_len):
            if alarms[t]:
                cool = max(1, int(brake_bars))
            ent = float(ent_arr[t]) if np.isfinite(ent_arr[t]) else 0.70
            # High spectral entropy (pure noise) scales smoothly down toward floor_scale
            g_ent = max(fl, min(1.0, 1.35 - 0.85 * ent))
            g_cus = fl if cool > 0 else 1.0
            if cool > 0:
                cool -= 1
            g[t] = max(fl, min(g_ent, g_cus))
    elif gate_kind == "mst_compression":
        r_arr = ret.to_numpy(dtype=float)
        n_assets = r_arr.shape[1]
        for t in range(win, t_len):
            if n_assets < 3:
                continue
            block = np.nan_to_num(r_arr[t - win : t], nan=0.0)
            stds = np.std(block, axis=0, ddof=1)
            ok = stds > 1e-10
            if int(ok.sum()) < 3:
                continue
            corr = np.corrcoef(block[:, ok].T)
            mst = dsp.correlation_mst(corr)
            d_mean = float(np.mean([e["distance"] for e in mst["edges"]])) if mst["edges"] else 1.0
            # Mantegna distance compresses toward 0 during panic correlation spikes
            # Typical calm mean distance ~1.0–1.3; compressed panic ~0.4–0.65
            g[t] = max(fl, min(1.0, (d_mean - 0.45) / 0.55))
    elif gate_kind == "macro_rate":
        s_mkt = pd.Series(mkt, index=idx)
        v_short = s_mkt.rolling(20, min_periods=10).std(ddof=1).fillna(0.01)
        v_long = s_mkt.rolling(max(60, win), min_periods=20).std(ddof=1).fillna(0.01)
        vr = (v_short / v_long.clip(lower=1e-6)).to_numpy(dtype=float)
        rd = (
            macro_rate_diff.reindex(idx).fillna(0.0).to_numpy(dtype=float)
            if macro_rate_diff is not None
            else np.zeros(t_len, dtype=float)
        )
        for t in range(t_len):
            stress = 0.0
            if vr[t] > 1.15:
                stress += min(1.0, (vr[t] - 1.15) / 0.60)
            if rd[t] > 0.0025:
                stress += min(1.0, (rd[t] - 0.0025) / 0.01)
            g[t] = max(fl, min(1.0, 1.0 - 0.70 * min(1.0, stress)))
    else:
        raise ValueError(f"Unsupported regime gate_kind: {gate_kind!r}")

    gate_s = pd.Series(g, index=idx, name="regime_gate")
    gated = parent_weights.mul(gate_s, axis=0)
    return gated, gate_s


def op_cross_source_etf_map(
    stock_weights: pd.DataFrame,
    *,
    etf_holdings_df: pd.DataFrame | None = None,
    etf_symbols: Sequence[str] | None = None,
    confirm_panel: pd.DataFrame | None = None,
    max_weight: float = 0.25,
    long_only: bool = True,
) -> pd.DataFrame:
    """``OP_CROSS_SOURCE_ETF_MAP``: causal secondary-source confirmation or ``etf.holdings`` look-through."""
    idx = stock_weights.index
    if stock_weights.empty:
        return stock_weights.copy()

    if etf_holdings_df is not None and not etf_holdings_df.empty:
        eh = etf_holdings_df.copy()
        for col in ("event_time", "knowledge_time"):
            if col in eh.columns:
                eh[col] = pd.to_datetime(eh[col], utc=True)
        if "event_time" in eh.columns and "knowledge_time" in eh.columns:
            ev_ns = eh["event_time"].dt.as_unit("ns").astype("int64")
            kn_ns = eh["knowledge_time"].dt.as_unit("ns").astype("int64")
            eh["eff_ns"] = np.maximum(ev_ns, kn_ns)
        else:
            eh["eff_ns"] = 0
        eh = eh.sort_values("eff_ns", kind="stable")
        if etf_symbols is not None:
            keep_e = {str(s) for s in etf_symbols}
            eh = eh[eh["symbol"].astype(str).isin(keep_e)]
        etfs = sorted(eh["symbol"].astype(str).unique().tolist())
        stocks = list(stock_weights.columns)
        if not etfs:
            return pd.DataFrame(0.0, index=idx, columns=stocks)
        s_map = {str(s): i for i, s in enumerate(stocks)}
        e_map = {e: i for i, e in enumerate(etfs)}
        w_in = stock_weights.fillna(0.0).to_numpy(dtype=float)
        W_out = np.zeros((len(idx), len(etfs)), dtype=float)
        H = np.zeros((len(etfs), len(stocks)), dtype=float)
        date_ns = pd.DatetimeIndex(pd.to_datetime(idx, utc=True)).as_unit("ns").asi8
        rows = list(
            zip(
                eh["eff_ns"].to_numpy(dtype=np.int64),
                eh["symbol"].astype(str).tolist(),
                eh["holding_symbol"].astype(str).tolist(),
                pd.to_numeric(eh["weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
                strict=True,
            )
        )
        ptr = 0
        m = len(rows)
        for t in range(len(idx)):
            t_ns = int(date_ns[t])
            while ptr < m and rows[ptr][0] <= t_ns:
                _, esym, hsym, hw = rows[ptr]
                si = s_map.get(hsym)
                ei = e_map.get(esym)
                if si is not None and ei is not None and math.isfinite(hw):
                    H[ei, si] = max(0.0, hw)
                ptr += 1
            if not np.any(H):
                continue
            proj = H @ w_in[t]
            W_out[t] = _cap_and_normalize(proj, max_weight=max_weight, long_only=long_only)
        return pd.DataFrame(W_out, index=idx, columns=etfs)

    if confirm_panel is not None and not confirm_panel.empty:
        conf = confirm_panel.reindex(index=idx, columns=stock_weights.columns).to_numpy(dtype=float)
        base = stock_weights.fillna(0.0).to_numpy(dtype=float)
        aligned = np.isfinite(conf) & (np.sign(base) == np.sign(conf)) & (np.abs(conf) > 1e-12)
        W_out = np.where(aligned, base, 0.0)
        for t in range(W_out.shape[0]):
            W_out[t] = _cap_and_normalize(W_out[t], max_weight=max_weight, long_only=long_only)
        return pd.DataFrame(W_out, index=idx, columns=stock_weights.columns)

    return pd.DataFrame(0.0, index=idx, columns=stock_weights.columns)


def op_friction_tax_hysteresis(
    parent_weights: pd.DataFrame,
    returns_sig: pd.DataFrame,
    *,
    adv_panel: pd.DataFrame | None = None,
    fee_bps: float = 10.0,
    risk_aversion: float = 3.0,
    impact_coeff: float = 0.08,
    sell_tax_deadband: float = 0.03,
    buy_deadband: float = 0.012,
    max_weight: float = 0.25,
    tanh_saturation: bool = True,
    long_only: bool = False,
) -> pd.DataFrame:
    """``OP_FRICTION_TAX_HYSTERESIS``: tanh cap + convex execution + asymmetric German tax sell deadband."""
    if parent_weights.empty:
        return parent_weights.copy()
    cap = min(0.25, max(1e-4, float(max_weight)))
    w_raw = parent_weights.fillna(0.0).to_numpy(dtype=float)
    w_sat = cap * np.tanh(w_raw / cap) if tanh_saturation else np.clip(w_raw, -cap, cap)
    if long_only:
        w_sat = np.maximum(w_sat, 0.0)
    w_df = pd.DataFrame(w_sat, index=parent_weights.index, columns=parent_weights.columns)

    # Strict causal convex Grinold-Kahn / Boyd no-trade step (lag = 1)
    ex = execution.apply_execution_layer(
        w_df,
        returns_sig,
        adv_panel=adv_panel,
        lag=1,
        risk_aversion=risk_aversion,
        fee_bps=fee_bps,
        impact_coeff=impact_coeff,
    )
    w_ex = ex["weights"].to_numpy(dtype=float)
    ret_arr = returns_sig.reindex(index=parent_weights.index, columns=parent_weights.columns).fillna(0.0).to_numpy()
    t_len, n_len = w_ex.shape
    W_out = np.zeros_like(w_ex)
    prev = np.zeros(n_len, dtype=float)
    cum_gain = np.zeros(n_len, dtype=float)
    s_db = max(0.0, float(sell_tax_deadband))
    b_db = max(0.0, float(buy_deadband))

    for t in range(t_len):
        # Track approximate causal unrealized gain sign on held positions
        cum_gain = np.where(np.abs(prev) > 1e-8, cum_gain + ret_arr[t], 0.0)
        tgt = w_ex[t]
        delta = tgt - prev
        is_taxed_trim = (prev > 1e-8) & (tgt < prev) & (cum_gain > 0.0) & (tgt > 1e-8)
        thresh = np.where(is_taxed_trim, s_db, b_db)
        move = (np.abs(delta) >= thresh) | (np.abs(tgt) <= 1e-9)
        prev = np.where(move, tgt, prev)
        W_out[t] = _cap_and_normalize(prev, max_weight=cap, long_only=long_only)
        prev = W_out[t]
    return pd.DataFrame(W_out, index=parent_weights.index, columns=parent_weights.columns)


def op_ablation_prune(
    weights_builder: Callable[[dict[str, Any]], pd.DataFrame],
    base_params: dict[str, Any],
    pruned_overrides: dict[str, Any],
    *,
    parent_param_count: int,
    child_param_count: int,
) -> tuple[pd.DataFrame, int]:
    """``OP_ABLATION_PRUNE``: verify complexity drop (``delta_k < 0``) and run pruned builder."""
    delta_k = int(child_param_count) - int(parent_param_count)
    if delta_k >= 0:
        raise ValueError(f"OP_ABLATION_PRUNE requires delta_k < 0 (got {delta_k})")
    merged = {**base_params, **pruned_overrides}
    return weights_builder(merged), delta_k


def op_crossover_blend(
    weights_a: pd.DataFrame,
    weights_b: pd.DataFrame,
    returns_sig: pd.DataFrame,
    *,
    vol_window: int = 60,
    blend_tilt: float = 0.50,
    max_weight: float = 0.25,
    long_only: bool = False,
) -> pd.DataFrame:
    """``OP_CROSSOVER_BLEND``: strictly causal lag-1 inverse-volatility crossover of two parent weight streams."""
    idx = weights_a.index.intersection(weights_b.index).sort_values()
    cols = sorted(set(weights_a.columns) | set(weights_b.columns))
    if len(idx) == 0 or not cols:
        return pd.DataFrame(0.0, index=idx, columns=cols)

    wa_df = weights_a.reindex(index=idx, columns=cols).fillna(0.0).astype(float)
    wb_df = weights_b.reindex(index=idx, columns=cols).fillna(0.0).astype(float)
    ret_df = returns_sig.reindex(index=idx, columns=cols).astype(float).replace([np.inf, -np.inf], np.nan)

    wa = wa_df.to_numpy(dtype=float)
    wb = wb_df.to_numpy(dtype=float)
    ret_raw = ret_df.to_numpy(dtype=float)
    has_bar = np.isfinite(ret_raw)
    ret_clean = np.nan_to_num(ret_raw, nan=0.0, posinf=0.0, neginf=0.0)

    t_len = len(idx)
    r_a = np.zeros(t_len, dtype=float)
    r_b = np.zeros(t_len, dtype=float)
    if t_len > 1:
        r_a[1:] = np.sum(wa[:-1] * ret_clean[1:], axis=1)
        r_b[1:] = np.sum(wb[:-1] * ret_clean[1:], axis=1)

    vw = max(15, int(vol_window))
    sig_a = pd.Series(r_a).rolling(vw, min_periods=10).std(ddof=1).fillna(1.0).to_numpy(dtype=float)
    sig_b = pd.Series(r_b).rolling(vw, min_periods=10).std(ddof=1).fillna(1.0).to_numpy(dtype=float)
    sig_a = np.maximum(np.where(np.isfinite(sig_a), sig_a, 1.0), 1e-4)
    sig_b = np.maximum(np.where(np.isfinite(sig_b), sig_b, 1.0), 1e-4)

    tilt = min(0.85, max(0.15, float(blend_tilt)))
    W_out = np.zeros((t_len, len(cols)), dtype=float)
    for t in range(t_len):
        num_a = tilt / sig_a[t]
        num_b = (1.0 - tilt) / sig_b[t]
        theta_a = num_a / (num_a + num_b)
        theta_b = 1.0 - theta_a
        raw_w = np.where(has_bar[t], theta_a * wa[t] + theta_b * wb[t], 0.0)
        W_out[t] = _cap_and_normalize(raw_w, max_weight=max_weight, long_only=long_only)
    return pd.DataFrame(W_out, index=idx, columns=cols)


# --------------------------------------------------------------------------------------------------
# 3. After-Cost & German Tax Evaluation
# --------------------------------------------------------------------------------------------------


def evaluate_after_cost_and_de_tax(
    weights: pd.DataFrame,
    returns_pnl: pd.DataFrame,
    *,
    periods_per_year: float = 252.0,
    cost_bps: float = 10.0,
    asset_class: str = "equity",
    carry: pd.DataFrame | None = None,
    lag: int = 1,
    n_trials: int = 1,
    var_sr: float | None = None,
    symbol_teilfreistellung: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate weights strictly with ``lag >= 1``, fees, and stylized German Abgeltungsteuer+Soli drag."""
    bt = engine.run_backtest(weights, returns_pnl, carry=carry, lag=lag)
    gross = bt["gross_return"].to_numpy(dtype=float)
    to = bt["turnover"].to_numpy(dtype=float)
    net = engine.net_returns(gross, to, cost_bps=float(cost_bps))

    gross_sr = stats.sharpe(gross, periods_per_year)
    net_sr = stats.sharpe(net, periods_per_year)
    gross_cagr = stats.cagr(gross, periods_per_year)
    net_cagr = stats.cagr(net, periods_per_year)
    mdd = stats.max_drawdown(net)
    ann_to = float(np.nanmean(to) * periods_per_year) if to.size else 0.0
    ann_vol = float(np.nanstd(net, ddof=1) * math.sqrt(periods_per_year)) if net.size > 1 else 0.0

    # German Abgeltungsteuer + Soli (26.375%) with InvStG §20 Teilfreistellung (30% equity ETF, 0% direct)
    default_tf = float(TEILFREISTELLUNG_RATES.get("equity_etf" if asset_class == "etf" else "direct", 0.0))
    w_arr = weights.to_numpy(dtype=float)
    if symbol_teilfreistellung is not None and w_arr.size:
        tf_vec = np.array(
            [max(0.0, min(0.30, float(symbol_teilfreistellung.get(str(c), default_tf)))) for c in weights.columns],
            dtype=float,
        )
        abs_w = np.abs(np.nan_to_num(w_arr, nan=0.0, posinf=0.0, neginf=0.0))
        tot_abs = float(abs_w.sum())
        tf = (
            float(np.clip(float((abs_w * tf_vec[None, :]).sum()) / tot_abs, 0.0, 0.30))
            if tot_abs > 1e-12
            else default_tf
        )
    else:
        tf = default_tf
    realize_frac = min(1.0, max(0.05, ann_to / 2.0))
    tax_drag = (
        float(net_cagr * realize_frac * (1.0 - tf) * ABGELTUNGSTEUER_SOLI)
        if (math.isfinite(net_cagr) and net_cagr > 0.0)
        else 0.0
    )
    after_tax_cagr = float(net_cagr - tax_drag) if math.isfinite(net_cagr) else 0.0
    after_tax_sr = float(after_tax_cagr / ann_vol) if ann_vol > 1e-12 else 0.0
    be_bps = float(np.nanmean(gross) / np.nanmean(to) * 1e4) if (to.size and float(np.nanmean(to)) > 1e-12) else None

    active_obs = int(np.sum(np.abs(w_arr).sum(axis=1) > 1e-8)) if w_arr.size else 0
    max_abs_w = float(np.nanmax(np.abs(w_arr))) if w_arr.size else 0.0
    psr = float(stats.probabilistic_sharpe(net, sr_benchmark=0.0))
    dsr = float(stats.deflated_sharpe(net, n_trials=max(1, int(n_trials)), var_sr=var_sr))

    def _r(v: float | None, d: int = 4) -> float | None:
        return round(float(v), d) if (v is not None and math.isfinite(float(v))) else None

    return {
        "n_obs": int(net.size),
        "active_obs": active_obs,
        "max_abs_weight": _r(max_abs_w, 5),
        "gross_sharpe": _r(gross_sr, 4),
        "net_sharpe": _r(net_sr, 4),
        "after_tax_sharpe": _r(after_tax_sr, 4),
        "gross_cagr": _r(gross_cagr, 5),
        "net_cagr": _r(net_cagr, 5),
        "after_tax_cagr": _r(after_tax_cagr, 5),
        "tax_drag_ann": _r(tax_drag, 5),
        "teilfreistellung_rate": tf,
        "max_drawdown": _r(mdd, 5),
        "ann_vol": _r(ann_vol, 5),
        "ann_turnover": _r(ann_to, 3),
        "breakeven_bps": _r(be_bps, 2),
        "psr": _r(psr, 4),
        "dsr": _r(dsr, 4),
        "net_returns": net,
        "index": bt.index,
    }


# --------------------------------------------------------------------------------------------------
# 4. Mandatory Parameter Plateau Check (anti point-overfitting)
# --------------------------------------------------------------------------------------------------


def parameter_plateau_check(
    eval_sr_fn: Callable[[dict[str, Any]], float],
    core_params: dict[str, int | float],
    *,
    structural_change: bool = True,
    multipliers: tuple[float, ...] = (0.80, 0.85, 1.15, 1.20),
) -> dict[str, Any]:
    """Stress-test a mutation across a ``±15–20%`` neighborhood of its core numeric parameters.

    Pure parameter shifts (``structural_change=False``) are rejected unconditionally.
    A sharp isolated spike (fragile peak) is rejected when neighboring Sharpe collapses.
    """
    if not structural_change:
        return {
            "passed": False,
            "is_fragile_peak": True,
            "reason": "pure_parameter_shift_forbidden",
            "center_sr": None,
            "min_neighbor_sr": None,
            "mean_neighbor_sr": None,
            "std_neighbor_sr": None,
            "plateau_stability_score": 0.0,
            "neighbors_tested": 0,
            "neighbors": [],
        }

    center_sr = float(eval_sr_fn(dict(core_params)))
    seen: set[tuple[tuple[str, int | float], ...]] = {tuple(sorted(core_params.items()))}
    neighbors: list[dict[str, Any]] = []
    neigh_srs: list[float] = []

    for key, val in core_params.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        is_int = isinstance(val, int)
        for mult in multipliers:
            if val == 0:
                continue
            cand_v: int | float = max(1, round(val * mult)) if is_int else round(float(val) * mult, 6)
            if cand_v == val:
                cand_v = val + (1 if (is_int and mult > 1.0) else (-1 if (is_int and val > 1) else 0))
            if cand_v == val:
                continue
            p_cand = {**core_params, key: cand_v}
            sig = tuple(sorted(p_cand.items()))
            if sig in seen:
                continue
            seen.add(sig)
            sr_val = float(eval_sr_fn(p_cand))
            if math.isfinite(sr_val):
                neigh_srs.append(sr_val)
                neighbors.append({"param": key, "multiplier": mult, "value": cand_v, "net_sharpe": round(sr_val, 4)})

    if not math.isfinite(center_sr) or not neigh_srs:
        return {
            "passed": False,
            "is_fragile_peak": True,
            "reason": "no_valid_neighbors",
            "center_sr": round(center_sr, 4) if math.isfinite(center_sr) else None,
            "min_neighbor_sr": None,
            "mean_neighbor_sr": None,
            "std_neighbor_sr": None,
            "plateau_stability_score": 0.0,
            "neighbors_tested": 0,
            "neighbors": [],
        }

    min_sr = float(min(neigh_srs))
    mean_sr = float(np.mean(neigh_srs))
    std_sr = float(np.std(neigh_srs, ddof=1)) if len(neigh_srs) > 1 else 0.0
    if center_sr <= 0.0:
        score = 0.0
        fragile = True
        reason = "non_positive_center_sharpe"
    else:
        ratio_min = max(0.0, min(1.0, min_sr / center_sr))
        ratio_mean = max(0.0, min(1.0, mean_sr / center_sr))
        disp_pen = min(0.5, std_sr / max(abs(center_sr), 0.10))
        score = max(0.0, min(1.0, 0.45 * ratio_mean + 0.55 * ratio_min - 0.25 * disp_pen))
        fragile = bool(min_sr < 0.0 or min_sr < 0.45 * center_sr or score < 0.55)
        reason = "fragile_peak" if fragile else "stable_plateau"

    return {
        "passed": bool(center_sr > 0.0 and not fragile and score >= 0.55),
        "is_fragile_peak": fragile,
        "reason": reason,
        "center_sr": round(center_sr, 4),
        "min_neighbor_sr": round(min_sr, 4),
        "mean_neighbor_sr": round(mean_sr, 4),
        "std_neighbor_sr": round(std_sr, 4),
        "plateau_stability_score": round(score, 4),
        "neighbors_tested": len(neigh_srs),
        "neighbors": neighbors,
    }


# --------------------------------------------------------------------------------------------------
# 5. Two-Path Selection Classifier (Champion Upgrade vs. Orthogonal Offspring vs. Rejected)
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MutationDecision:
    classification: str  # CHAMPION_UPGRADE | ORTHOGONAL_OFFSPRING | REJECTED_MUTANT
    reason: str
    passed_plateau: bool
    passed_causality: bool


def classify_mutation(
    *,
    parent_metrics: dict[str, Any],
    mutant_metrics: dict[str, Any],
    plateau: dict[str, Any],
    corr_parent: float | None,
    max_corr_others: float | None,
    perturbation_max_diff: float,
    delta_params: int = 0,
    pbo: float | None = None,
    ff5_alpha_t: float | None = None,
    alloc_delta_sr: float | None = None,
    jkm_p: float | None = None,
    lw_hac_p: float | None = None,
    root_metrics: dict[str, Any] | None = None,
) -> MutationDecision:
    """Resolve the clone-gate paradox by separating parent upgrades from orthogonal offspring."""
    if not math.isfinite(perturbation_max_diff) or perturbation_max_diff > 1e-12:
        return MutationDecision("REJECTED_MUTANT", "lookahead_perturbation", False, False)
    if float(mutant_metrics.get("max_abs_weight") or 0.0) > 0.25 + 1e-9:
        return MutationDecision("REJECTED_MUTANT", "position_cap_exceeded", bool(plateau.get("passed")), True)
    if int(mutant_metrics.get("active_obs") or 0) < 40:
        return MutationDecision("REJECTED_MUTANT", "insufficient_active_obs", bool(plateau.get("passed")), True)
    if not bool(plateau.get("passed")):
        return MutationDecision(
            "REJECTED_MUTANT",
            str(plateau.get("reason") or "fragile_peak"),
            False,
            True,
        )

    c_p = abs(float(corr_parent)) if corr_parent is not None and math.isfinite(corr_parent) else 0.0
    c_o = abs(float(max_corr_others)) if max_corr_others is not None and math.isfinite(max_corr_others) else 0.0
    max_corr_all = max(c_p, c_o)

    p_at_sr = float(parent_metrics.get("after_tax_sharpe") or -9.0)
    m_at_sr = float(mutant_metrics.get("after_tax_sharpe") or -9.0)
    m_net_sr = float(mutant_metrics.get("net_sharpe") or -9.0)
    p_dsr = float(parent_metrics.get("dsr") or 0.0)
    m_dsr = float(mutant_metrics.get("dsr") or 0.0)
    p_to = float(parent_metrics.get("ann_turnover") or 0.0)
    m_to = float(mutant_metrics.get("ann_turnover") or 0.0)
    p_mdd = float(parent_metrics.get("max_drawdown") or -1.0)
    m_mdd = float(mutant_metrics.get("max_drawdown") or -1.0)

    # Path 1: CHAMPION_UPGRADE (same economic bet, corr_parent > 0.85, strictly improves net/tax/simplicity)
    if c_p > 0.85:
        if root_metrics is not None and int(root_metrics.get("active_obs") or 0) >= 40:
            root_at_sr = float(root_metrics.get("after_tax_sharpe") or -9.0)
            if m_at_sr < root_at_sr - 0.01:
                return MutationDecision("REJECTED_MUTANT", "below_root_champion", True, True)
        gain_at_sr = m_at_sr > p_at_sr + 0.02
        gain_dsr = m_dsr >= p_dsr - 0.01 and (
            (p_to > 0.0 and m_to <= p_to * 0.85)
            or (m_mdd > p_mdd + 0.02)
            or (delta_params < 0 and (pbo is None or pbo <= 0.60))
        )
        sig_stat = (lw_hac_p is not None and lw_hac_p <= 0.10) or (jkm_p is not None and jkm_p <= 0.10)
        if m_net_sr > 0.0 and (gain_at_sr or gain_dsr or (sig_stat and m_at_sr >= p_at_sr)):
            reason = (
                "ablation_simpler_better"
                if delta_params < 0 and not gain_at_sr
                else "champion_after_tax_and_dsr_upgrade"
            )
            return MutationDecision("CHAMPION_UPGRADE", reason, True, True)
        return MutationDecision("REJECTED_MUTANT", "clone_without_upgrade_gain", True, True)

    # Path 2: ORTHOGONAL_OFFSPRING (genuinely diversified, max_corr_all <= 0.75)
    if max_corr_all <= 0.75:
        ok_sr = m_net_sr > 0.0 and m_at_sr > 0.0
        ok_dsr = m_dsr > 0.50
        ok_pbo = pbo is None or pbo <= 0.55
        ok_value = (ff5_alpha_t is not None and ff5_alpha_t >= 1.65) or (
            alloc_delta_sr is not None and alloc_delta_sr > 0.02
        )
        if ok_sr and ok_dsr and ok_pbo and ok_value:
            return MutationDecision("ORTHOGONAL_OFFSPRING", "orthogonal_positive_dsr_and_portfolio_gain", True, True)
        return MutationDecision("REJECTED_MUTANT", "orthogonal_below_bar", True, True)

    # Dead zone: 0.75 < max_corr_all <= 0.85 (too correlated to diversify, not identical enough to replace)
    return MutationDecision("REJECTED_MUTANT", "redundant_clone_deadzone", True, True)


# --------------------------------------------------------------------------------------------------
# 6. Deterministic Code Descriptor & Unified Diff (0 LLM calls)
# --------------------------------------------------------------------------------------------------


def render_mutation_code_and_diff(
    parent_id: str,
    mutant_id: str,
    operator_id: str,
    parent_params: dict[str, Any],
    mutant_params: dict[str, Any],
    *,
    operator_chain: Sequence[str] | None = None,
    parent_ids: Sequence[str] | None = None,
    generation: int = 1,
) -> tuple[str, str, bool]:
    """Emit AST-verified deterministic descriptor stubs and unified diff (zero LLM calls)."""
    operator_meta(operator_id)
    chain_list = [str(x) for x in operator_chain] if operator_chain else [operator_id]
    pids_list = [str(x) for x in parent_ids] if parent_ids else [parent_id]
    p_lines = [
        f'"""Parent strategy baseline: {parent_id}."""',
        "def weights(prices, params):",
        "    operator = 'BASELINE'",
        f"    cfg = {sorted(parent_params.items())!r}",
        "    return prices.fillna(0.0) * 0.0",
    ]
    m_lines = [
        f'"""Deterministic structural mutant: {mutant_id} ({operator_id}, G{int(generation)})."""',
        "def weights(prices, params):",
        f"    operator = {operator_id!r}",
        f"    generation = {int(generation)!r}",
        f"    parents = {pids_list!r}",
        f"    pipeline = {chain_list!r}",
        f"    cfg = {sorted(mutant_params.items())!r}",
        "    return prices.fillna(0.0) * 0.0",
    ]
    p_code = "\n".join(p_lines)
    m_code = "\n".join(m_lines)
    ast_ok, _ = rnd.validate_candidate_ast(m_code)
    diff = rnd.compute_parent_code_diff(p_code, m_code, parent_id=parent_id, child_id=mutant_id)
    return m_code, diff, ast_ok
