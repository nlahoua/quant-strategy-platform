"""Portfolio construction (PLAN section 5; started in M4, extended by the allocator in M7).

* :func:`ledoit_wolf`: shrinkage of the sample covariance towards a scaled identity (Ledoit & Wolf 2004), the
  same estimator as scikit-learn's ``ledoit_wolf`` (checked in the parity tests).
* :func:`max_sharpe`: tangency portfolio under weight bounds, long only. Reports whether the optimiser succeeded,
  so a strategy can count its fallbacks instead of hiding them.
* :func:`inverse_vol`, :func:`equal_risk_contribution` (Spinu 2013 log-barrier), :func:`hierarchical_risk_parity`
  (López de Prado 2016) and risk-contribution diagnostics for the M7 multi-strategy allocator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def sample_cov(x: np.ndarray) -> np.ndarray:
    """Maximum-likelihood covariance (divides by T) of a (T, N) matrix of returns."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean(axis=0)
    return xc.T @ xc / x.shape[0]


def ledoit_wolf(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf shrunk covariance of a (T, N) matrix of returns and the shrinkage intensity in [0, 1]."""
    x = np.asarray(x, dtype=float)
    t, n = x.shape
    xc = x - x.mean(axis=0)
    emp = xc.T @ xc / t
    x2 = xc**2
    trace = x2.sum(axis=0) / t
    mu = trace.sum() / n
    beta_ = float((x2.T @ x2).sum())
    delta_ = float(((xc.T @ xc) ** 2).sum()) / t**2
    beta = (beta_ / t - delta_) / (n * t)
    delta = (delta_ - 2.0 * mu * trace.sum() + n * mu**2) / n
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    return (1.0 - shrink) * emp + shrink * mu * np.eye(n), float(shrink)


def marchenko_pastur_cov(x: np.ndarray, min_eig: float = 1e-8) -> tuple[np.ndarray, dict[str, Any]]:
    """Marchenko-Pastur Random Matrix Theory (RMT) denoised covariance matrix.

    Denoises the empirical correlation matrix by replacing eigenvalues inside the noise bulk
    ``lambda_k <= lambda_+ = (1 + sqrt(N / T))^2`` with their constant trace-preserving mean,
    re-normalizes the correlation diagonal to 1, rescales back to sample ML standard deviations,
    symmetrizes, and enforces strict SPD ``min_eig > 0``.
    """
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 2:
        raise ValueError("marchenko_pastur_cov expects a 2D (T, N) array")
    t_len, n = arr.shape
    if n == 0 or t_len == 0:
        return np.zeros((n, n), dtype=float), {
            "q_mp": 0.0,
            "lambda_plus": 0.0,
            "n_signal_eigs": 0,
            "n_noise_eigs": 0,
            "denoised_pct": 0.0,
            "min_eig": 0.0,
            "raw_eigs": [],
            "denoised_eigs": [],
        }

    xc = arr - np.mean(arr, axis=0, keepdims=True)
    stds = np.std(xc, axis=0, ddof=0)
    active = np.isfinite(stds) & (stds > 1e-12)
    q_mp = float(n) / max(float(t_len), 1.0)
    lambda_plus = float((1.0 + np.sqrt(q_mp)) ** 2)

    if not np.any(active):
        cov = np.eye(n, dtype=float) * float(min_eig)
        return cov, {
            "q_mp": q_mp,
            "lambda_plus": lambda_plus,
            "n_signal_eigs": 0,
            "n_noise_eigs": n,
            "denoised_pct": 1.0,
            "min_eig": float(min_eig),
            "raw_eigs": [0.0] * n,
            "denoised_eigs": [float(min_eig)] * n,
        }

    # Build correlation matrix with 0 cross-corr on degenerate columns and 1 on diagonal
    corr = np.eye(n, dtype=float)
    idx_a = np.flatnonzero(active)
    z = xc[:, idx_a] / stds[idx_a]
    c_sub = (z.T @ z) / max(float(t_len), 1.0)
    c_sub = 0.5 * (c_sub + c_sub.T)
    c_sub = np.clip(c_sub, -1.0, 1.0)
    np.fill_diagonal(c_sub, 1.0)
    corr[np.ix_(idx_a, idx_a)] = c_sub

    eigvals, eigvecs = np.linalg.eigh(corr)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    noise_mask = eigvals <= lambda_plus
    n_noise = int(np.sum(noise_mask))
    n_signal = n - n_noise
    denoised_eigs = eigvals.copy()
    if n_noise > 0:
        bulk_mean = max(float(np.mean(eigvals[noise_mask])), float(min_eig))
        denoised_eigs[noise_mask] = bulk_mean

    c_clean = (eigvecs * denoised_eigs) @ eigvecs.T
    c_clean = 0.5 * (c_clean + c_clean.T)
    d_diag = np.sqrt(np.maximum(np.diag(c_clean), 1e-12))
    c_corr = c_clean / np.outer(d_diag, d_diag)
    c_corr = 0.5 * (c_corr + c_corr.T)
    np.fill_diagonal(c_corr, 1.0)

    safe_stds = np.where(active, stds, 0.0)
    cov = c_corr * np.outer(safe_stds, safe_stds)
    cov = _clean_psd_cov(cov, eps=float(min_eig))
    final_min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    meta: dict[str, Any] = {
        "q_mp": q_mp,
        "lambda_plus": lambda_plus,
        "n_signal_eigs": n_signal,
        "n_noise_eigs": n_noise,
        "denoised_pct": float(n_noise) / max(float(n), 1.0),
        "min_eig": final_min_eig,
        "raw_eigs": [float(v) for v in eigvals],
        "denoised_eigs": [float(v) for v in denoised_eigs],
    }
    return cov, meta


def estimate_cov(
    x: np.ndarray,
    method: str = "ledoit_wolf",
    min_eig: float = 1e-8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unified covariance estimator selector (default ``ledoit_wolf`` preserves M4/M7/M8 parity)."""
    m = method.lower()
    if m == "ledoit_wolf":
        cov, shrink = ledoit_wolf(x)
        return cov, {"method": "ledoit_wolf", "shrinkage": float(shrink)}
    if m == "rmt":
        cov, meta = marchenko_pastur_cov(x, min_eig=min_eig)
        return cov, {"method": "rmt", **meta}
    if m == "sample":
        return sample_cov(x), {"method": "sample"}
    raise ValueError(f"unknown covariance method: {method!r}")


@dataclass(frozen=True)
class Allocation:
    weights: np.ndarray
    ok: bool  # False: the optimiser failed or the problem was infeasible, weights fall back to 1/N
    reason: str = ""


def max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    rf: float = 0.0,
    class_constraints: list[tuple[list[int], float]] | None = None,
) -> Allocation:
    """Weights maximising ``(w·mu − rf) / sqrt(w' cov w)`` with ``sum(w) = 1`` and ``lower <= w <= upper``.

    Falls back to feasible equal-like weights (``ok=False``) when the bounds are infeasible, when no asset
    earns more than ``rf`` (the tangency portfolio does not exist) or when the optimiser does not converge.
    """
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n = mu.size
    equal = np.full(n, 1.0 / n) if n else np.zeros(0)
    if n == 0:
        return Allocation(equal, False, "empty")
    lo, hi = _bounds_arrays(n, lower, upper)
    if float(lo.sum()) > 1.0 + 1e-12 or float(hi.sum()) < 1.0 - 1e-12 or np.any(lo > hi + 1e-12):
        return Allocation(equal, False, "bounds infeasible")
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(cov)):
        return Allocation(equal, False, "non-finite inputs")
    if np.all(mu <= rf):
        return Allocation(_project_box_simplex(equal, lo, hi), False, "no asset above the risk-free rate")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)

    c_psd = _clean_psd_cov(cov, eps=1e-12 * max(float(np.mean(np.diag(cov))), 1e-12))
    scale = max(float(np.mean(np.diag(c_psd))), 1e-12)
    c_unit = c_psd / scale
    mu_unit = (mu - rf) / np.sqrt(scale)

    def neg_sharpe(w: np.ndarray) -> tuple[float, np.ndarray]:
        cw = c_unit @ w
        vol = float(np.sqrt(max(float(w @ cw), 1e-18)))
        ex = float(w @ mu_unit)
        return -ex / vol, -(mu_unit * vol - ex * cw / vol) / (vol**2)

    constraints: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: float(w.sum()) - 1.0}]
    for idxs, cap in class_constraints or []:
        if idxs and cap < 1.0 - 1e-12:
            arr = np.asarray(idxs, dtype=int)
            constraints.append({"type": "ineq", "fun": lambda w, a=arr, cp=float(cap): cp - float(w[a].sum())})

    w0 = _project_box_simplex(equal, lo, hi)
    res = minimize(
        neg_sharpe,
        w0,
        jac=True,
        method="SLSQP",
        bounds=list(zip(lo.tolist(), hi.tolist(), strict=True)),
        constraints=constraints,
        options={"maxiter": 600, "ftol": 1e-11},
    )
    w = np.clip(res.x, lo, hi)
    if not res.success or not np.all(np.isfinite(w)) or abs(float(w.sum()) - 1.0) > 1e-5:
        return Allocation(w0, False, f"optimiser: {res.message}")
    w = _project_box_simplex(w, lo, hi)
    return Allocation(w, True)


def effective_n(weights: np.ndarray) -> float:
    """Effective number of positions, 1 / HHI of the absolute weights."""
    w = np.abs(np.asarray(weights, dtype=float))
    s = w.sum()
    return float(s**2 / (w**2).sum()) if s > 0 else float("nan")


# --------------------------------------------------------------------------------------------------
# Risk-budgeting & hierarchical allocation (M7 allocator)
# --------------------------------------------------------------------------------------------------


def clip_simplex(weights: np.ndarray, upper: float = 1.0) -> np.ndarray:
    """Project non-negative weights onto ``{w >= 0, sum(w) = 1, w_i <= upper}`` via iterative water-filling."""
    w = np.maximum(np.asarray(weights, dtype=float), 0.0)
    n = w.size
    if n == 0:
        return np.zeros(0, dtype=float)
    w = np.full(n, 1.0 / n, dtype=float) if not np.all(np.isfinite(w)) or w.sum() <= 0.0 else w / w.sum()
    cap = float(upper)
    if cap >= 1.0 or cap * n < 1.0 - 1e-12:
        return w
    if cap * n <= 1.0 + 1e-12:
        return np.full(n, 1.0 / n, dtype=float)

    out = np.zeros(n, dtype=float)
    active = np.ones(n, dtype=bool)
    rem = 1.0
    for _ in range(n):
        if not np.any(active):
            break
        wa = w[active]
        s = float(wa.sum())
        scaled = (wa / s * rem) if s > 0.0 else np.full(wa.size, rem / wa.size)
        over = scaled > cap + 1e-15
        if not np.any(over):
            out[active] = scaled
            rem = 0.0
            break
        act_idx = np.flatnonzero(active)
        hit = act_idx[over]
        out[hit] = cap
        active[hit] = False
        rem -= cap * hit.size
    total = float(out.sum())
    return out / total if total > 0.0 else np.full(n, 1.0 / n, dtype=float)


def _clean_psd_cov(cov: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Symmetrize covariance and clip tiny/negative eigenvalues for numerical stability."""
    c = np.asarray(cov, dtype=float)
    c = 0.5 * (c + c.T)
    eigvals, eigvecs = np.linalg.eigh(c)
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * eigvals) @ eigvecs.T


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Fractional Euler risk contributions ``RC_i = w_i (Sigma w)_i / (w' Sigma w)`` (sum to 1)."""
    w = np.asarray(weights, dtype=float)
    c = np.asarray(cov, dtype=float)
    if w.size == 0:
        return np.zeros(0, dtype=float)
    cw = c @ w
    var = float(w @ cw)
    if not np.isfinite(var) or var <= 1e-18:
        return np.full(w.size, 1.0 / w.size, dtype=float)
    return (w * cw) / var


def rc_dispersion(weights: np.ndarray, cov: np.ndarray) -> float:
    """Standard deviation of fractional risk contributions (0 = exact Equal Risk Contribution)."""
    rc = risk_contributions(weights, cov)
    if rc.size == 0:
        return float("nan")
    return float(np.std(rc, ddof=0))


def diversification_ratio(weights: np.ndarray, cov: np.ndarray) -> float:
    """Choueifaty & Coignard (2008) diversification ratio ``(w · sigma) / sqrt(w' Sigma w)``."""
    w = np.asarray(weights, dtype=float)
    c = np.asarray(cov, dtype=float)
    if w.size == 0:
        return float("nan")
    vols = np.sqrt(np.maximum(np.diag(c), 0.0))
    port_vol = float(np.sqrt(max(float(w @ c @ w), 0.0)))
    if not np.isfinite(port_vol) or port_vol <= 1e-15:
        return float("nan")
    return float((np.abs(w) @ vols) / port_vol)


def inverse_vol(cov: np.ndarray, upper: float = 1.0) -> Allocation:
    """Inverse-volatility weights ``w_i ~ 1 / sigma_i`` projected onto ``[0, upper]`` simplex."""
    c = np.asarray(cov, dtype=float)
    n = c.shape[0]
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if not np.all(np.isfinite(c)):
        return Allocation(equal, False, "non-finite covariance")
    if upper * n < 1.0 - 1e-12:
        return Allocation(equal, False, "bounds infeasible")
    diag = np.diag(c)
    vols = np.sqrt(np.maximum(diag, 0.0))
    if np.any(vols <= 1e-15):
        return Allocation(equal, False, "zero variance asset")
    raw = 1.0 / vols
    raw /= raw.sum()
    return Allocation(clip_simplex(raw, upper=upper), True)


def equal_risk_contribution(cov: np.ndarray, upper: float = 1.0, budget: np.ndarray | None = None) -> Allocation:
    """Equal Risk Contribution (or custom risk budget ``b``) via Spinu (2013) convex log-barrier formulation.

    Minimizes ``0.5 * x' Sigma x - sum_i b_i ln(x_i)`` over ``x > 0`` using L-BFGS-B, then normalizes
    ``w = x / sum(x)``. If ``max(w) > upper`` (when ``upper < 1``), solves the bounded risk-budgeting
    problem directly with SLSQP and falls back to inverse-vol (``ok=False``) if optimization fails.
    """
    c_in = np.asarray(cov, dtype=float)
    n = c_in.shape[0]
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    if not np.all(np.isfinite(c_in)):
        return Allocation(equal, False, "non-finite covariance")
    if upper * n < 1.0 - 1e-12:
        return Allocation(equal, False, "bounds infeasible")

    b = np.full(n, 1.0 / n, dtype=float) if budget is None else np.asarray(budget, dtype=float)
    if b.size != n or not np.all(np.isfinite(b)) or np.any(b <= 0.0):
        return Allocation(equal, False, "invalid risk budget")
    b = b / b.sum()

    diag = np.diag(c_in)
    vols = np.sqrt(np.maximum(diag, 0.0))
    if np.any(vols <= 1e-15):
        return Allocation(equal, False, "zero variance asset")

    # Scale covariance to correlation-like magnitude for tight L-BFGS-B conditioning
    c = _clean_psd_cov(c_in, eps=1e-12 * float(np.mean(diag)))
    inv_vol = 1.0 / vols
    d_scale = np.outer(inv_vol, inv_vol)
    corr_psd = _clean_psd_cov(c * d_scale, eps=1e-10)

    def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        cx = corr_psd @ x
        val = 0.5 * float(x @ cx) - float(b @ np.log(x))
        grad = cx - b / x
        return val, grad

    x0 = np.full(n, 1.0 / np.sqrt(n), dtype=float)
    res = minimize(
        obj,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-12, None)] * n,
        options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 1000},
    )
    if res.success and np.all(np.isfinite(res.x)) and np.all(res.x > 0.0):
        x_orig = res.x * inv_vol
        w = x_orig / x_orig.sum()
        if w.max() <= upper + 1e-12:
            return Allocation(w, True)
        # Bound active: solve constrained SLSQP minimizing sum((RC_i - b_i)^2)
        c_unit = c / float(np.mean(diag))

        def rc_obj(w_vec: np.ndarray) -> float:
            cw = c_unit @ w_vec
            var = float(w_vec @ cw)
            if var <= 1e-18:
                return 1e6
            rc = (w_vec * cw) / var
            return float(np.sum((rc - b) ** 2))

        w_init = clip_simplex(w, upper=upper)
        res2 = minimize(
            rc_obj,
            w_init,
            method="SLSQP",
            bounds=[(0.0, float(upper))] * n,
            constraints=[{"type": "eq", "fun": lambda w_vec: float(w_vec.sum()) - 1.0}],
            options={"ftol": 1e-13, "maxiter": 500},
        )
        if res2.success and np.all(np.isfinite(res2.x)) and abs(float(res2.x.sum()) - 1.0) < 1e-6:
            w2 = clip_simplex(res2.x, upper=upper)
            return Allocation(w2, True)
        return Allocation(w_init, False, f"bounded ERC SLSQP failed: {res2.message}")

    fb = inverse_vol(c_in, upper=upper)
    return Allocation(fb.weights, False, f"ERC optimizer failed: {res.message}")


def _cluster_var(cov: np.ndarray, idx: list[int]) -> float:
    sub = cov[np.ix_(idx, idx)]
    ivp = 1.0 / np.maximum(np.diag(sub), 1e-18)
    ivp /= ivp.sum()
    return float(ivp @ sub @ ivp)


def hierarchical_risk_parity(cov: np.ndarray, upper: float = 1.0) -> Allocation:
    """Hierarchical Risk Parity (López de Prado 2016): single-linkage correlation distance,
    quasi-diagonalization, and recursive inverse-variance bisection."""
    c_in = np.asarray(cov, dtype=float)
    n = c_in.shape[0]
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    if not np.all(np.isfinite(c_in)):
        return Allocation(equal, False, "non-finite covariance")
    if upper * n < 1.0 - 1e-12:
        return Allocation(equal, False, "bounds infeasible")
    diag = np.diag(c_in)
    vols = np.sqrt(np.maximum(diag, 0.0))
    if np.any(vols <= 1e-15):
        return Allocation(equal, False, "zero variance asset")

    c = _clean_psd_cov(c_in, eps=1e-12 * float(np.mean(diag)))
    std = np.sqrt(np.maximum(np.diag(c), 1e-18))
    corr = np.clip(c / np.outer(std, std), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    if n == 2:
        order = [0, 1]
    else:
        dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
        np.fill_diagonal(dist, 0.0)
        dist = 0.5 * (dist + dist.T)
        link = linkage(squareform(dist, checks=False), method="single")
        order = [int(i) for i in leaves_list(link)]

    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [order]
    while clusters:
        next_clusters: list[list[int]] = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            left = cl[:mid]
            right = cl[mid:]
            vl = _cluster_var(c, left)
            vr = _cluster_var(c, right)
            denom = vl + vr
            alpha = 1.0 - (vl / denom) if denom > 0.0 else 0.5
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    w = weights / weights.sum()
    return Allocation(clip_simplex(w, upper=upper), True)


# --------------------------------------------------------------------------------------------------
# M8 security-level portfolio optimization, discrete trade filter, ETF overlap & cluster detection
# --------------------------------------------------------------------------------------------------

OPTIMIZER_METHODS: tuple[str, ...] = (
    "markowitz",
    "min_variance",
    "max_sharpe",
    "erc",
    "hrp",
    "black_litterman",
)


def _bounds_arrays(n: int, lower: float | np.ndarray, upper: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = np.full(n, float(lower), dtype=float) if np.ndim(lower) == 0 else np.asarray(lower, dtype=float).copy()
    hi = np.full(n, float(upper), dtype=float) if np.ndim(upper) == 0 else np.asarray(upper, dtype=float).copy()
    if lo.size != n or hi.size != n:
        raise ValueError("bound arrays must match asset count")
    return lo, np.maximum(hi, lo)


def _project_box_simplex(w: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Euclidean projection onto ``{w: sum(w) = 1, lower_i <= w_i <= upper_i}`` via bisection."""
    n = w.size
    if n == 0:
        return np.zeros(0, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.maximum(np.asarray(upper, dtype=float), lo)
    lo_sum, hi_sum = float(lo.sum()), float(hi.sum())
    if abs(hi_sum - lo_sum) <= 1e-15:
        return lo / max(lo_sum, 1e-15)
    if lo_sum >= 1.0 - 1e-12:
        return lo / lo_sum
    if hi_sum <= 1.0 + 1e-12:
        return hi / hi_sum
    w_in = np.asarray(w, dtype=float)
    w_in = np.where(np.isfinite(w_in), w_in, 1.0 / n)
    tau_lo = float(np.min(w_in - hi)) - 1.0
    tau_hi = float(np.max(w_in - lo)) + 1.0
    for _ in range(80):
        tau = 0.5 * (tau_lo + tau_hi)
        s = float(np.clip(w_in - tau, lo, hi).sum())
        if abs(s - 1.0) <= 1e-13:
            break
        if s > 1.0:
            tau_lo = tau
        else:
            tau_hi = tau
    return np.clip(w_in - 0.5 * (tau_lo + tau_hi), lo, hi)


def _class_constraints_list(
    class_constraints: list[tuple[list[int], float]] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"type": "eq", "fun": lambda w: float(w.sum()) - 1.0}]
    for idxs, cap in class_constraints or []:
        if idxs and cap < 1.0 - 1e-12:
            arr = np.asarray(idxs, dtype=int)
            out.append({"type": "ineq", "fun": lambda w, a=arr, cp=float(cap): cp - float(w[a].sum())})
    return out


def _constraints_ok(
    w: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    class_constraints: list[tuple[list[int], float]] | None,
    tol: float = 1e-5,
) -> bool:
    if not np.all(np.isfinite(w)):
        return False
    if abs(float(w.sum()) - 1.0) > tol:
        return False
    if np.any(w < lo - tol) or np.any(w > hi + tol):
        return False
    for idxs, cap in class_constraints or []:
        if idxs and float(w[np.asarray(idxs, dtype=int)].sum()) > cap + tol:
            return False
    return True


def shrink_means(mu: np.ndarray, shrinkage: float = 0.5, target: float | None = None) -> np.ndarray:
    """James-Stein-like linear shrinkage of sample expected returns toward their grand mean (or ``target``)."""
    m = np.asarray(mu, dtype=float)
    if m.size == 0:
        return np.zeros(0, dtype=float)
    alpha = float(np.clip(shrinkage, 0.0, 1.0))
    t = float(np.mean(m)) if target is None else float(target)
    return (1.0 - alpha) * m + alpha * t


def min_variance(
    cov: np.ndarray,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    class_constraints: list[tuple[list[int], float]] | None = None,
) -> Allocation:
    """Global Minimum-Variance portfolio ``min 0.5 * w' Sigma w`` subject to simplex, box, and class caps."""
    c_in = np.asarray(cov, dtype=float)
    n = c_in.shape[0]
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if not np.all(np.isfinite(c_in)):
        return Allocation(equal, False, "non-finite covariance")
    lo, hi = _bounds_arrays(n, lower, upper)
    if float(lo.sum()) > 1.0 + 1e-12 or float(hi.sum()) < 1.0 - 1e-12 or np.any(lo > hi + 1e-12):
        return Allocation(equal, False, "bounds infeasible")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    scale = max(float(np.mean(np.diag(c_in))), 1e-12)
    c = _clean_psd_cov(c_in, eps=1e-12 * scale) / scale

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        cw = c @ w
        return 0.5 * float(w @ cw), cw

    w0 = _project_box_simplex(equal, lo, hi)
    res = minimize(
        obj,
        w0,
        jac=True,
        method="SLSQP",
        bounds=list(zip(lo.tolist(), hi.tolist(), strict=True)),
        constraints=_class_constraints_list(class_constraints),
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.clip(res.x, lo, hi)
    if not res.success or not _constraints_ok(w, lo, hi, class_constraints):
        return Allocation(w0, False, f"min_variance optimiser: {res.message}")
    return Allocation(_project_box_simplex(w, lo, hi), True)


def markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 4.0,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    shrinkage: float = 0.0,
    class_constraints: list[tuple[list[int], float]] | None = None,
) -> Allocation:
    """Mean-Variance utility ``max mu' w - (lambda/2) w' Sigma w`` with optional mean shrinkage."""
    m_in = np.asarray(mu, dtype=float)
    c_in = np.asarray(cov, dtype=float)
    n = m_in.size
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if not np.all(np.isfinite(m_in)) or not np.all(np.isfinite(c_in)):
        return Allocation(equal, False, "non-finite inputs")
    lo, hi = _bounds_arrays(n, lower, upper)
    if float(lo.sum()) > 1.0 + 1e-12 or float(hi.sum()) < 1.0 - 1e-12 or np.any(lo > hi + 1e-12):
        return Allocation(equal, False, "bounds infeasible")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    mu_eff = shrink_means(m_in, shrinkage=shrinkage) if shrinkage > 0.0 else m_in
    lam = max(float(risk_aversion), 1e-6)
    c = _clean_psd_cov(c_in, eps=1e-12 * max(float(np.mean(np.diag(c_in))), 1e-12))

    # Scale objective so gradient magnitudes are O(1) for SLSQP stability.
    scale = max(float(np.max(np.abs(mu_eff))), float(lam * np.mean(np.diag(c))), 1e-12)

    def obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        cw = c @ w
        val = (0.5 * lam * float(w @ cw) - float(mu_eff @ w)) / scale
        grad = (lam * cw - mu_eff) / scale
        return val, grad

    w0 = _project_box_simplex(equal, lo, hi)
    res = minimize(
        obj,
        w0,
        jac=True,
        method="SLSQP",
        bounds=list(zip(lo.tolist(), hi.tolist(), strict=True)),
        constraints=_class_constraints_list(class_constraints),
        options={"ftol": 1e-12, "maxiter": 600},
    )
    w = np.clip(res.x, lo, hi)
    if not res.success or not _constraints_ok(w, lo, hi, class_constraints):
        return Allocation(w0, False, f"markowitz optimiser: {res.message}")
    return Allocation(_project_box_simplex(w, lo, hi), True)


def equal_risk_contribution_bounded(
    cov: np.ndarray,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    budget: np.ndarray | None = None,
    class_constraints: list[tuple[list[int], float]] | None = None,
) -> Allocation:
    """ERC supporting per-asset lower/upper bounds and class caps (reuses Spinu 2013 when unconstrained)."""
    c_in = np.asarray(cov, dtype=float)
    n = c_in.shape[0]
    equal = np.full(n, 1.0 / n, dtype=float) if n else np.zeros(0, dtype=float)
    if n == 0:
        return Allocation(equal, False, "empty")
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    lo, hi = _bounds_arrays(n, lower, upper)
    if float(lo.sum()) > 1.0 + 1e-12 or float(hi.sum()) < 1.0 - 1e-12 or np.any(lo > hi + 1e-12):
        return Allocation(equal, False, "bounds infeasible")
    if not class_constraints and np.all(lo <= 1e-12) and np.allclose(hi, hi[0]):
        return equal_risk_contribution(c_in, upper=float(hi[0]), budget=budget)

    b = np.full(n, 1.0 / n, dtype=float) if budget is None else np.asarray(budget, dtype=float)
    b = b / b.sum()
    base = equal_risk_contribution(c_in, upper=1.0, budget=b)
    w_init = _project_box_simplex(base.weights, lo, hi)
    if _constraints_ok(base.weights, lo, hi, class_constraints, tol=1e-9):
        return base

    diag = np.diag(c_in)
    scale = max(float(np.mean(diag)), 1e-12)
    c_unit = _clean_psd_cov(c_in, eps=1e-12 * scale) / scale

    def rc_obj(w_vec: np.ndarray) -> float:
        cw = c_unit @ w_vec
        var = float(w_vec @ cw)
        if var <= 1e-18:
            return 1e6
        rc = (w_vec * cw) / var
        return float(np.sum((rc - b) ** 2))

    res = minimize(
        rc_obj,
        w_init,
        method="SLSQP",
        bounds=list(zip(lo.tolist(), hi.tolist(), strict=True)),
        constraints=_class_constraints_list(class_constraints),
        options={"ftol": 1e-13, "maxiter": 600},
    )
    w = np.clip(res.x, lo, hi)
    if res.success and _constraints_ok(w, lo, hi, class_constraints):
        return Allocation(_project_box_simplex(w, lo, hi), True)
    return Allocation(w_init, False, f"bounded ERC SLSQP failed: {res.message}")


def black_litterman(
    cov: np.ndarray,
    w_mkt: np.ndarray,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    P: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    omega: np.ndarray | None = None,
    lower: float | np.ndarray = 0.0,
    upper: float | np.ndarray = 1.0,
    class_constraints: list[tuple[list[int], float]] | None = None,
) -> tuple[Allocation, np.ndarray, np.ndarray]:
    """Black-Litterman equilibrium prior ``Pi = delta * Sigma * w_mkt`` with optional views ``(P, Q, omega)``.

    Returns ``(allocation, mu_posterior, cov_posterior)``.
    """
    c_in = np.asarray(cov, dtype=float)
    n = c_in.shape[0]
    if n == 0:
        return Allocation(np.zeros(0, dtype=float), False, "empty"), np.zeros(0), np.zeros((0, 0))
    wm = np.maximum(np.asarray(w_mkt, dtype=float), 0.0)
    wm = np.full(n, 1.0 / n, dtype=float) if wm.sum() <= 0.0 else wm / wm.sum()
    scale = max(float(np.mean(np.diag(c_in))), 1e-12)
    sigma = _clean_psd_cov(c_in, eps=1e-12 * scale)
    delta = max(float(risk_aversion), 1e-6)
    tau_f = max(float(tau), 1e-6)
    pi = delta * (sigma @ wm)

    if P is not None and Q is not None and np.asarray(P).size > 0 and np.asarray(Q).size > 0:
        p_mat = np.atleast_2d(np.asarray(P, dtype=float))
        q_vec = np.asarray(Q, dtype=float).reshape(-1)
        tau_s = tau_f * sigma
        if omega is None:
            om = np.diag(np.maximum(np.diag(p_mat @ tau_s @ p_mat.T), 1e-12))
        else:
            om = np.atleast_2d(np.asarray(omega, dtype=float))
        ts_inv = np.linalg.pinv(tau_s)
        om_inv = np.linalg.pinv(om)
        m_inv = np.linalg.pinv(ts_inv + p_mat.T @ om_inv @ p_mat)
        mu_bl = m_inv @ (ts_inv @ pi + p_mat.T @ om_inv @ q_vec)
        cov_bl = _clean_psd_cov(sigma + m_inv, eps=1e-12 * scale)
    else:
        mu_bl = pi
        cov_bl = sigma

    # Without views and with unconstrained bounds, Markowitz(pi, sigma, delta) recovers w_mkt exactly.
    alloc = markowitz(
        mu_bl,
        cov_bl,
        risk_aversion=delta,
        lower=lower,
        upper=upper,
        class_constraints=class_constraints,
    )
    return alloc, mu_bl, cov_bl


def _continuous_target(
    method: str,
    mu: np.ndarray,
    cov: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rf: float,
    w_mkt: np.ndarray | None,
    views: dict[str, Any] | None,
    risk_aversion: float,
    mean_shrinkage: float,
    class_constraints: list[tuple[list[int], float]] | None,
) -> Allocation:
    n = mu.size
    if n == 0:
        return Allocation(np.zeros(0, dtype=float), True)
    if n == 1:
        return Allocation(np.array([1.0], dtype=float), True)
    if method == "equal_weight":
        return Allocation(_project_box_simplex(np.full(n, 1.0 / n, dtype=float), lo, hi), True)
    if method == "min_variance":
        return min_variance(cov, lower=lo, upper=hi, class_constraints=class_constraints)
    if method == "markowitz":
        return markowitz(
            mu,
            cov,
            risk_aversion=risk_aversion,
            lower=lo,
            upper=hi,
            shrinkage=mean_shrinkage,
            class_constraints=class_constraints,
        )
    if method == "max_sharpe":
        mu_eff = shrink_means(mu, shrinkage=mean_shrinkage) if mean_shrinkage > 0.0 else mu
        return max_sharpe(mu_eff, cov, lower=lo, upper=hi, rf=rf, class_constraints=class_constraints)
    if method == "erc":
        return equal_risk_contribution_bounded(cov, lower=lo, upper=hi, class_constraints=class_constraints)
    if method == "hrp":
        raw = hierarchical_risk_parity(cov, upper=1.0).weights
        return Allocation(_project_box_simplex(raw, lo, hi), True)
    if method == "black_litterman":
        wm = np.full(n, 1.0 / n, dtype=float) if w_mkt is None else w_mkt
        p_mat = (views or {}).get("P")
        q_vec = (views or {}).get("Q")
        omega = (views or {}).get("omega")
        alloc, _, _ = black_litterman(
            cov,
            wm,
            risk_aversion=risk_aversion,
            P=p_mat,
            Q=q_vec,
            omega=omega,
            lower=lo,
            upper=hi,
            class_constraints=class_constraints,
        )
        return alloc
    raise ValueError(f"unknown optimization method: {method!r}")


def _allocate_value_with_constraints(
    method: str,
    cur: np.ndarray,
    free_mask: np.ndarray,
    statuses: list[str],
    asset_classes: list[str],
    budget_eur: float,
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    w_mkt: np.ndarray | None,
    views: dict[str, Any] | None,
    max_weight: float,
    class_caps: dict[str, float] | None,
    risk_aversion: float,
    mean_shrinkage: float,
) -> tuple[np.ndarray, bool, str]:
    """Solve continuous target EUR allocation for free assets given frozen positions and investable budget."""
    n = cur.size
    target = cur.copy()
    free_idx = np.flatnonzero(free_mask)
    if free_idx.size == 0:
        return target, True, ""
    frozen_sum = float(cur[~free_mask].sum())
    rem_budget = budget_eur - frozen_sum
    if rem_budget <= 1e-9:
        target[free_idx] = 0.0
        return target, False, "frozen positions exceed budget"

    # Per-asset bounds inside the free sub-portfolio.
    lo = np.zeros(free_idx.size, dtype=float)
    hi = np.full(free_idx.size, max(float(max_weight) * budget_eur / rem_budget, 0.0), dtype=float)
    hi = np.minimum(hi, 1.0)
    for k, i in enumerate(free_idx):
        if statuses[i] == "core_hold":
            lo[k] = float(np.clip(cur[i] / rem_budget, 0.0, 1.0))
        if hi[k] < lo[k]:
            hi[k] = lo[k]

    # Ensure box feasibility sum(lo) <= 1 <= sum(hi).
    if float(lo.sum()) > 1.0 + 1e-12:
        lo = lo / float(lo.sum())
        hi = np.maximum(hi, lo)
    if float(hi.sum()) < 1.0 - 1e-12:
        hi = np.ones(free_idx.size, dtype=float)

    sub_class_constraints: list[tuple[list[int], float]] = []
    if class_caps:
        for cls_name, cap in class_caps.items():
            idxs_all = [int(i) for i in range(n) if asset_classes[i] == cls_name]
            frozen_cls = float(sum(cur[i] for i in idxs_all if not free_mask[i]))
            free_cls = [k for k, i in enumerate(free_idx) if asset_classes[i] == cls_name]
            if free_cls:
                rem_cap = (float(cap) * budget_eur - frozen_cls) / rem_budget
                min_cls = float(lo[np.asarray(free_cls, dtype=int)].sum())
                eff_cap = max(min(rem_cap, 1.0), min_cls)
                if eff_cap < 1.0 - 1e-12:
                    sub_class_constraints.append((free_cls, eff_cap))

    sub_mu = mu[free_idx]
    sub_cov = cov[np.ix_(free_idx, free_idx)]
    sub_mkt = None if w_mkt is None else w_mkt[free_idx]
    sub_views = None
    if views and views.get("P") is not None and views.get("Q") is not None:
        p_full = np.atleast_2d(np.asarray(views["P"], dtype=float))
        p_sub = p_full[:, free_idx]
        keep = np.any(np.abs(p_sub) > 1e-12, axis=1)
        if np.any(keep):
            sub_views = {
                "P": p_sub[keep],
                "Q": np.asarray(views["Q"], dtype=float).reshape(-1)[keep],
                "omega": (
                    np.atleast_2d(np.asarray(views["omega"], dtype=float))[np.ix_(keep, keep)]
                    if views.get("omega") is not None
                    else None
                ),
            }

    alloc = _continuous_target(
        method, sub_mu, sub_cov, lo, hi, rf, sub_mkt, sub_views, risk_aversion, mean_shrinkage, sub_class_constraints
    )
    target[free_idx] = alloc.weights * rem_budget
    return target, alloc.ok, alloc.reason


def solve_rebalance(
    symbols: list[str],
    current_eur: np.ndarray,
    statuses: list[str],
    asset_classes: list[str],
    unrealized_return_pct: np.ndarray,
    method: str,
    mu: np.ndarray,
    cov: np.ndarray,
    *,
    rf: float = 0.0,
    w_mkt: np.ndarray | None = None,
    views: dict[str, Any] | None = None,
    cash_inflow_eur: float = 0.0,
    fixed_fee_eur: float = 1.0,
    min_rebalance_delta_eur: float = 50.0,
    max_weight: float = 0.35,
    class_caps: dict[str, float] | None = None,
    risk_aversion: float = 4.0,
    mean_shrinkage: float = 0.5,
    periods_per_year: int = 252,
    cov_annualized: bool = False,
    buy_only: bool = False,
    tax_aware: bool = False,
    pauschbetrag_remaining_eur: float = 1000.0,
) -> dict[str, Any]:
    """Two-stage discrete EUR rebalance solver enforcing ``PLAN.md`` §3.13 rules exactly.

    Stage 1 solves the continuous problem over investable positions (``tradable`` and ``core_hold`` with
    ``Delta >= 0``; ``non_tradable`` locked at ``Delta = 0``). When ``buy_only=True``, all positions enforce
    ``Delta_i >= 0`` (zero sales, 0 EUR realized capital gains tax, allocating ``cash_inflow_eur`` net of
    ``fixed_fee_eur`` per executed buy trade). Stage 2 iteratively suppresses the smallest active trade with
    ``0 < |Delta_i| < min_rebalance_delta_eur``, deducts ``fixed_fee_eur`` per remaining active trade from
    the investable budget, and re-solves until the active trade set converges.
    """
    n = len(symbols)
    cur = np.maximum(np.asarray(current_eur, dtype=float), 0.0)
    ret_pct = np.asarray(unrealized_return_pct, dtype=float)
    mu_arr = np.asarray(mu, dtype=float)
    cov_arr = np.asarray(cov, dtype=float)
    inflow = max(float(cash_inflow_eur), 0.0)
    fee = max(float(fixed_fee_eur), 0.0)
    min_delta = max(float(min_rebalance_delta_eur), 0.0)
    total_start = float(cur.sum()) + inflow

    vol_scale = 1.0 if cov_annualized else float(np.sqrt(periods_per_year))
    if n == 0 or method == "hold_current":
        ex_vol = (
            float(np.sqrt(max(float((cur / cur.sum()) @ cov_arr @ (cur / cur.sum())), 0.0)) * vol_scale)
            if cur.sum() > 0 and n > 0
            else 0.0
        )
        w_cur = cur / cur.sum() if cur.sum() > 0 else np.zeros(n, dtype=float)
        return {
            "method": method,
            "buy_only": buy_only,
            "tax_aware": tax_aware,
            "ok": True,
            "reason": "",
            "positions": _format_positions(symbols, statuses, asset_classes, cur, cur, ret_pct, 0.0, inflow),
            "trade_count": 0,
            "trades_suppressed": 0,
            "total_fees_eur": 0.0,
            "cash_residual_eur": round(inflow, 6),
            "budget_in_eur": round(total_start, 6),
            "budget_out_eur": round(float(cur.sum()) + inflow, 6),
            "ex_ante_vol": ex_vol,
            "diversification_ratio": diversification_ratio(w_cur, cov_arr) if cur.sum() > 0 and n > 0 else 1.0,
            "effective_n": effective_n(w_cur) if cur.sum() > 0 and n > 0 else 0.0,
            "rc_dispersion": rc_dispersion(w_cur, cov_arr) if cur.sum() > 0 and n > 0 else 0.0,
            "target_weights": {s: float(w_cur[i]) for i, s in enumerate(symbols)},
        }

    eff_statuses = (
        ["non_tradable" if st == "non_tradable" else "core_hold" for st in statuses] if buy_only else list(statuses)
    )
    if tax_aware and not buy_only:
        # Promote high-gain tradable positions beyond remaining Sparerpauschbetrag to core_hold
        # so rebalancing uses inflows/low-tax lots instead of triggering avoidable 26.375% sell tax.
        cand_taxable: list[tuple[float, int, float]] = []
        for i in range(n):
            if eff_statuses[i] != "tradable" or ret_pct[i] <= 5.0 or cur[i] <= 0.0:
                continue
            denom = 1.0 + ret_pct[i] / 100.0
            if denom <= 1e-9:
                continue
            from qsp_core.tax_de import TEILFREISTELLUNG_RATES, _fund_category

            gain_eur = cur[i] * (ret_pct[i] / 100.0) / denom
            tf = TEILFREISTELLUNG_RATES.get(_fund_category(asset_classes[i], "", symbols[i]), 0.0)
            taxable_gain = max(0.0, gain_eur) * (1.0 - tf)
            cand_taxable.append(((1.0 - tf) * ret_pct[i], i, taxable_gain))
        # Preserve allowance for moderate gains; lock highest tax-drag positions first once allowance is saturated.
        cand_taxable.sort(key=lambda t: t[0])
        cum_taxable = 0.0
        allow_rem = max(0.0, float(pauschbetrag_remaining_eur))
        for _score, idx_p, tg in cand_taxable:
            if cum_taxable + tg <= allow_rem:
                cum_taxable += tg
            else:
                eff_statuses[idx_p] = "core_hold"
    investable = np.array([st != "non_tradable" for st in eff_statuses], dtype=bool)
    free_mask = investable.copy()
    suppressed = 0
    ok_flag = True
    reason = ""
    target = cur.copy()
    fees_eur = 0.0
    residual_cash = 0.0

    if buy_only:
        # Cashflow-only savings-plan router: allocate cash_inflow_eur strictly to underweight investable assets
        # (Delta_i >= 0, 0 EUR sales, 0 EUR realized tax, |Delta_i| >= min_delta, exact budget conservation).
        if inflow <= 1e-9 or not np.any(free_mask):
            target = cur.copy()
            fees_eur = 0.0
            residual_cash = inflow
            free_mask[:] = False
        else:
            cand_full, ok_c, rsn_c = _allocate_value_with_constraints(
                method,
                cur,
                free_mask,
                eff_statuses,
                asset_classes,
                total_start,
                mu_arr,
                cov_arr,
                rf,
                w_mkt,
                views,
                max_weight,
                class_caps,
                risk_aversion,
                mean_shrinkage,
            )
            ok_flag, reason = ok_c, rsn_c
            # Desired positive deficit for each investable asset (weight gap toward target allocation).
            raw_gap = np.where(free_mask, np.maximum(cand_full - cur, 0.0), 0.0)
            if float(raw_gap.sum()) <= 1e-9:
                # Fall back to equal buy weighting across non-quarantined positions.
                raw_gap = np.where(free_mask, 1.0, 0.0)
            active = raw_gap > 1e-9
            for _ in range(n + 2):
                k = int(np.sum(active))
                if k == 0:
                    target = cur.copy()
                    fees_eur = 0.0
                    residual_cash = inflow
                    free_mask[:] = False
                    break
                exact_fees = k * fee
                net_inflow = inflow - exact_fees
                if net_inflow <= 0.0 or (min_delta > 0.0 and net_inflow < k * min_delta - 1e-9):
                    worst = int(min(np.flatnonzero(active).tolist(), key=lambda idx: (raw_gap[idx], idx)))
                    active[worst] = False
                    suppressed += 1
                    continue
                g = raw_gap * active
                alloc_add = net_inflow * (g / float(g.sum()))
                small = [int(i) for i in np.flatnonzero(active) if alloc_add[i] < min_delta - 1e-9]
                if small:
                    worst = min(small, key=lambda idx: (alloc_add[idx], idx))
                    active[worst] = False
                    suppressed += 1
                    continue
                target = cur.copy()
                target[active] = cur[active] + alloc_add[active]
                fees_eur = exact_fees
                residual_cash = max(total_start - fees_eur - float(target.sum()), 0.0)
                free_mask = active.copy()
                break
    else:
        # Iterative discrete trade suppression loop (guaranteed to terminate in <= n + 1 iterations).
        for _ in range(n + 2):
            active_prev = int(np.sum(free_mask))
            # First pass estimates the active trade set without charging fees on zero-delta positions.
            est_fees = fees_eur if active_prev > 0 else 0.0
            budget_eff = max(total_start - est_fees, float(cur[~free_mask].sum()))
            cand, ok_c, rsn_c = _allocate_value_with_constraints(
                method,
                cur,
                free_mask,
                eff_statuses,
                asset_classes,
                budget_eff,
                mu_arr,
                cov_arr,
                rf,
                w_mkt,
                views,
                max_weight,
                class_caps,
                risk_aversion,
                mean_shrinkage,
            )
            ok_flag, reason = ok_c, rsn_c

            # Hard clamp status rules before checking active trades.
            for i in range(n):
                if not free_mask[i] or (eff_statuses[i] == "core_hold" and cand[i] < cur[i]):
                    cand[i] = cur[i]

            deltas = cand - cur
            small = [int(i) for i in np.flatnonzero(free_mask) if abs(deltas[i]) < min_delta - 1e-9]
            if small:
                # Freeze the smallest sub-threshold trade (ties broken deterministically by index).
                worst = int(min(small, key=lambda idx: (abs(deltas[idx]), idx)))
                free_mask[worst] = False
                if abs(deltas[worst]) > 1e-6:
                    suppressed += 1
                continue

            n_trades = int(np.sum(free_mask))
            exact_fees = n_trades * fee
            if abs(exact_fees - est_fees) > 1e-9 and n_trades > 0:
                fees_eur = exact_fees
                continue

            target = cand
            fees_eur = exact_fees
            break

    # Final exact budget reconciliation without violating |delta| >= min_delta or status constraints.
    active_idx = np.flatnonzero(free_mask)
    if active_idx.size == 0:
        target = cur.copy()
        fees_eur = 0.0
        residual_cash = inflow
    else:
        fees_eur = active_idx.size * fee
        diff = total_start - fees_eur - float(target.sum())
        if abs(diff) > 1e-12:
            # Absorb tiny rounding/fee drift into the largest buy (or tradable asset) that preserves constraints.
            placed = False
            order = sorted(active_idx.tolist(), key=lambda idx: -abs(target[idx] - cur[idx]))
            for idx in order:
                proposed = target[idx] + diff
                if proposed < -1e-9:
                    continue
                if eff_statuses[idx] == "core_hold" and proposed < cur[idx] - 1e-9:
                    continue
                if abs(proposed - cur[idx]) >= min_delta - 1e-9:
                    target[idx] = max(proposed, 0.0)
                    placed = True
                    break
            residual_cash = 0.0 if placed else max(total_start - fees_eur - float(target.sum()), 0.0)
        # Snap exact zero for non-active positions.
        target[~free_mask] = cur[~free_mask]

    total_target = float(target.sum())
    w_tgt = target / total_target if total_target > 0.0 else np.zeros(n, dtype=float)
    ex_vol = float(np.sqrt(max(float(w_tgt @ cov_arr @ w_tgt), 0.0)) * vol_scale) if total_target > 0 else 0.0
    trade_count = int(np.sum(np.abs(target - cur) > 1e-9))

    return {
        "method": method,
        "buy_only": buy_only,
        "tax_aware": tax_aware,
        "ok": ok_flag,
        "reason": reason,
        "positions": _format_positions(symbols, statuses, asset_classes, cur, target, ret_pct, fees_eur, residual_cash),
        "trade_count": trade_count,
        "trades_suppressed": suppressed,
        "total_fees_eur": round(fees_eur, 6),
        "cash_residual_eur": round(residual_cash, 6),
        "budget_in_eur": round(total_start, 6),
        "budget_out_eur": round(total_target + fees_eur + residual_cash, 6),
        "ex_ante_vol": ex_vol,
        "diversification_ratio": diversification_ratio(w_tgt, cov_arr) if total_target > 0 else 1.0,
        "effective_n": effective_n(w_tgt) if total_target > 0 else 0.0,
        "rc_dispersion": rc_dispersion(w_tgt, cov_arr) if total_target > 0 else 0.0,
        "target_weights": {s: float(w_tgt[i]) for i, s in enumerate(symbols)},
    }


def _format_positions(
    symbols: list[str],
    statuses: list[str],
    asset_classes: list[str],
    cur: np.ndarray,
    target: np.ndarray,
    ret_pct: np.ndarray,
    _fees: float,
    _residual: float,
) -> list[dict[str, Any]]:
    cur_sum = float(cur.sum())
    tgt_sum = float(target.sum())
    rows: list[dict[str, Any]] = []
    for i, sym in enumerate(symbols):
        delta = float(target[i] - cur[i])
        r_dec = float(ret_pct[i]) / 100.0 if np.isfinite(ret_pct[i]) else 0.0
        denom = 1.0 + r_dec
        pos_gain = float(cur[i] * r_dec / denom) if denom > 1e-9 else 0.0
        sell_amt = max(-delta, 0.0)
        realized_gain = float(sell_amt * r_dec / denom) if sell_amt > 0.0 and denom > 1e-9 else 0.0
        action = "buy" if delta > 1e-9 else "sell" if delta < -1e-9 else "hold"
        if statuses[i] == "non_tradable":
            action = "locked"
        rows.append(
            {
                "symbol": sym,
                "status": statuses[i],
                "asset_class": asset_classes[i],
                "current_eur": round(float(cur[i]), 2),
                "target_eur": round(float(target[i]), 2),
                "delta_eur": round(delta, 2),
                "current_weight": float(cur[i] / cur_sum) if cur_sum > 0 else 0.0,
                "target_weight": float(target[i] / tgt_sum) if tgt_sum > 0 else 0.0,
                "action": action,
                "unrealized_return_pct": round(float(ret_pct[i]), 2) if np.isfinite(ret_pct[i]) else 0.0,
                "position_gain_eur": round(pos_gain, 2),
                "realized_gain_eur": round(realized_gain, 2),
            }
        )
    return rows


def etf_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    """Compute exact ETF constituent overlap: ``sum(min(w_A, w_B))`` and shared holding counts."""
    if df_a.empty or df_b.empty:
        return {
            "weight_overlap": 0.0,
            "shared_count": 0,
            "count_a": len(df_a),
            "count_b": len(df_b),
            "count_overlap_min": 0.0,
            "jaccard_count": 0.0,
            "top_shared": [],
            "definition": "sum(min(w_A, w_B)) matched by holding_isin (fallback holding_symbol)",
        }

    def _agg(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, str]]:
        keys = (
            df["holding_isin"]
            .fillna("")
            .astype(str)
            .where(df["holding_isin"].fillna("").astype(str).str.len() > 0, df["holding_symbol"].astype(str))
        )
        w = df["weight"].astype(float).clip(lower=0.0)
        tot = float(w.sum())
        wn = (w / tot) if tot > 0 else w
        weights: dict[str, float] = {}
        names: dict[str, str] = {}
        for k, val, nm in zip(keys, wn, df["holding_name"].fillna(df["holding_symbol"]).astype(str), strict=True):
            weights[k] = weights.get(k, 0.0) + float(val)
            names.setdefault(k, nm)
        return weights, names

    wa, names_a = _agg(df_a)
    wb, names_b = _agg(df_b)
    shared = sorted(set(wa) & set(wb))
    union = set(wa) | set(wb)
    overlap_pairs = [(k, min(wa[k], wb[k]), wa[k], wb[k]) for k in shared]
    overlap_pairs.sort(key=lambda x: -x[1])
    weight_ov = float(sum(x[1] for x in overlap_pairs))
    min_cnt = min(len(wa), len(wb))
    return {
        "weight_overlap": weight_ov,
        "shared_count": len(shared),
        "count_a": len(wa),
        "count_b": len(wb),
        "count_overlap_min": float(len(shared) / min_cnt) if min_cnt else 0.0,
        "jaccard_count": float(len(shared) / len(union)) if union else 0.0,
        "top_shared": [
            {"key": k, "name": names_a.get(k, names_b.get(k, k)), "overlap_weight": ov, "w_a": a, "w_b": b}
            for k, ov, a, b in overlap_pairs[:10]
        ],
        "definition": "sum(min(w_A, w_B)) matched by holding_isin (fallback holding_symbol)",
    }


def lookthrough_breakdown(
    positions_df: pd.DataFrame,
    etf_holdings_df: pd.DataFrame,
    instruments_df: pd.DataFrame,
    sector_warn_threshold: float = 0.25,
) -> dict[str, Any]:
    """Direct and look-through sector, economic currency, region, and asset-class exposure breakdown."""
    if positions_df.empty:
        return {
            "total_eur": 0.0,
            "direct": {"sector": {}, "currency": {}, "region": {}, "asset_class": {}},
            "lookthrough": {"sector": {}, "currency": {}, "region": {}, "asset_class": {}},
            "sector_hhi": 0.0,
            "max_sector_weight": 0.0,
            "warnings": [],
        }
    pos = positions_df.copy()
    pos["value_eur"] = pos["value_eur"].astype(float).clip(lower=0.0)
    total = float(pos["value_eur"].sum())
    if total <= 0.0:
        return {
            "total_eur": 0.0,
            "direct": {"sector": {}, "currency": {}, "region": {}, "asset_class": {}},
            "lookthrough": {"sector": {}, "currency": {}, "region": {}, "asset_class": {}},
            "sector_hhi": 0.0,
            "max_sector_weight": 0.0,
            "warnings": [],
        }

    inst_map: dict[str, dict[str, str]] = {}
    if not instruments_df.empty:
        for row in instruments_df.to_dict(orient="records"):
            inst_map[str(row["symbol"])] = {
                "sector": str(row.get("sector") or "Other"),
                "currency": str(row.get("currency") or "EUR"),
                "region": str(row.get("region") or "Global"),
                "asset_class": str(row.get("asset_class") or "equity"),
            }

    etf_map: dict[str, pd.DataFrame] = {}
    if not etf_holdings_df.empty:
        for sym, grp in etf_holdings_df.groupby("symbol"):
            etf_map[str(sym)] = grp

    direct: dict[str, dict[str, float]] = {"sector": {}, "currency": {}, "region": {}, "asset_class": {}}
    lt: dict[str, dict[str, float]] = {"sector": {}, "currency": {}, "region": {}, "asset_class": {}}

    for row in pos.to_dict(orient="records"):
        w = float(row["value_eur"]) / total
        if w <= 0.0:
            continue
        sym = str(row["symbol"])
        meta = inst_map.get(sym, {})
        sec = str(row.get("sector") or meta.get("sector") or "Other")
        ccy = str(row.get("currency") or meta.get("currency") or "EUR")
        reg = str(row.get("region") or meta.get("region") or "Global")
        ac = str(row.get("asset_class") or meta.get("asset_class") or "equity")
        direct["sector"][sec] = direct["sector"].get(sec, 0.0) + w
        direct["currency"][ccy] = direct["currency"].get(ccy, 0.0) + w
        direct["region"][reg] = direct["region"].get(reg, 0.0) + w
        direct["asset_class"][ac] = direct["asset_class"].get(ac, 0.0) + w

        lt["asset_class"][ac] = lt["asset_class"].get(ac, 0.0) + w
        lt["region"][reg] = lt["region"].get(reg, 0.0) + w
        if ac == "etf" and sym in etf_map and not etf_map[sym].empty:
            hdf = etf_map[sym]
            hw = hdf["weight"].astype(float).clip(lower=0.0)
            hsum = float(hw.sum())
            if hsum > 0:
                etf_sec: dict[str, float] = {}
                for hrow, hw_val in zip(hdf.to_dict(orient="records"), hw / hsum, strict=True):
                    hsym = str(hrow.get("holding_symbol") or "")
                    hs = str(hrow.get("sector") or "Other")
                    if hs in ("Multi-Sector", "Other", "") and hsym in inst_map:
                        mapped_s = inst_map[hsym].get("sector") or ""
                        if mapped_s and mapped_s not in ("Multi-Sector", "Other"):
                            hs = mapped_s
                    hc = str(hrow.get("currency") or ccy)
                    etf_sec[hs] = etf_sec.get(hs, 0.0) + w * float(hw_val)
                    lt["currency"][hc] = lt["currency"].get(hc, 0.0) + w * float(hw_val)
                # Redistribute unexpanded "Multi-Sector" tail proportionally across resolved GICS sectors.
                generic_w = etf_sec.pop("Multi-Sector", 0.0)
                resolved_sum = sum(v for k, v in etf_sec.items() if k not in ("Other", "Cash & Rates"))
                if generic_w > 0.0 and resolved_sum > 0.0:
                    for k, v in list(etf_sec.items()):
                        if k not in ("Other", "Cash & Rates"):
                            etf_sec[k] = v + generic_w * (v / resolved_sum)
                elif generic_w > 0.0:
                    etf_sec["Multi-Sector"] = generic_w
                for k, v in etf_sec.items():
                    lt["sector"][k] = lt["sector"].get(k, 0.0) + v
                continue
        lt["sector"][sec] = lt["sector"].get(sec, 0.0) + w
        lt["currency"][ccy] = lt["currency"].get(ccy, 0.0) + w

    def _sort(d: dict[str, float]) -> dict[str, float]:
        return {k: round(v, 6) for k, v in sorted(d.items(), key=lambda kv: -kv[1])}

    lt_sec = _sort(lt["sector"])
    sector_hhi = float(sum(v * v for v in lt_sec.values()))
    max_sec = max(lt_sec.values()) if lt_sec else 0.0
    warnings = [
        {"kind": "sector_concentration", "sector": s, "weight": round(v, 4), "threshold": sector_warn_threshold}
        for s, v in lt_sec.items()
        if v >= sector_warn_threshold and s not in ("Multi-Sector", "Other", "Cash & Rates")
    ]
    return {
        "total_eur": round(total, 2),
        "direct": {k: _sort(v) for k, v in direct.items()},
        "lookthrough": {k: _sort(v) for k, v in lt.items()},
        "sector_hhi": round(sector_hhi, 6),
        "max_sector_weight": round(max_sec, 6),
        "warnings": warnings,
    }


def detect_correlation_clusters(
    returns_df: pd.DataFrame,
    weights_map: dict[str, float],
    corr_threshold: float = 0.70,
    min_cluster_weight: float = 0.10,
) -> list[dict[str, Any]]:
    """Detect thematic concentration clusters via average-linkage correlation distance across holdings."""
    cols = [c for c in returns_df.columns if weights_map.get(c, 0.0) > 0.0]
    if len(cols) < 2 or len(returns_df) < 20:
        return []
    sub = returns_df[cols].dropna(how="any")
    if len(sub) < 20:
        sub = returns_df[cols].fillna(0.0)
    stds = sub.std(axis=0, ddof=1)
    keep = [c for c in cols if float(stds[c]) > 1e-12]
    if len(keep) < 2:
        return []
    corr = np.clip(sub[keep].corr().to_numpy(dtype=float), -1.0, 1.0)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method="average")
    d_cut = float(np.sqrt(max(0.5 * (1.0 - corr_threshold), 0.0)))
    labels = fcluster(link, t=d_cut, criterion="distance")

    clusters: list[dict[str, Any]] = []
    for cid in sorted(set(int(x) for x in labels)):
        idxs = [i for i, lab in enumerate(labels) if int(lab) == cid]
        if len(idxs) < 2:
            continue
        syms = [keep[i] for i in idxs]
        w_sum = float(sum(weights_map.get(s, 0.0) for s in syms))
        if w_sum < min_cluster_weight:
            continue
        pair_vals = [float(corr[i, j]) for a, i in enumerate(idxs) for j in idxs[a + 1 :]]
        mean_corr = float(np.mean(pair_vals)) if pair_vals else 0.0
        if mean_corr >= corr_threshold - 0.05:
            clusters.append(
                {
                    "symbols": syms,
                    "weight": round(w_sum, 4),
                    "mean_corr": round(mean_corr, 4),
                    "min_corr": round(float(np.min(pair_vals)), 4),
                }
            )
    clusters.sort(key=lambda x: (-x["weight"], -x["mean_corr"]))
    return clusters


# ===================================================================================================
# M11.7 (Gate G17, E34): Causal Look-Through Macro & FX Stress Test
# ===================================================================================================

STRESS_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "covid_2020",
        "label": "2020 COVID Crash",
        "description": (
            "Broad equity liquidity shock (-34% global equities, -28% health care, "
            "-48% travel/industrials, -40% crypto)."
        ),
        "asset_class_shocks": {"equity": -0.34, "etf": -0.32, "crypto": -0.40, "bond": 0.03},
        "sector_overrides": {"Health Care": -0.18, "Consumer Staples": -0.16, "Industrials": -0.42},
        "fx_eur_usd_shock": 0.02,
    },
    {
        "id": "rate_shock_2022",
        "label": "2022 Rate Shock",
        "description": (
            "Sharp tightening cycle (-28% tech, -16% broad equity, -12% bonds, -60% crypto, USD strengthening)."
        ),
        "asset_class_shocks": {"equity": -0.16, "etf": -0.18, "crypto": -0.60, "bond": -0.12},
        "sector_overrides": {"Information Technology": -0.28, "Consumer Discretionary": -0.25, "Energy": 0.20},
        "fx_eur_usd_shock": -0.08,
    },
    {
        "id": "us_tech_minus_25",
        "label": "US-Tech -25%",
        "description": (
            "Concentrated sell-off in North American Information Technology (-25%) with -8% broad equity spillover."
        ),
        "asset_class_shocks": {"equity": -0.05, "etf": -0.08, "crypto": -0.18, "bond": 0.01},
        "sector_overrides": {"Information Technology": -0.25},
        "fx_eur_usd_shock": 0.0,
    },
    {
        "id": "eur_usd_plus_10",
        "label": "EUR/USD +10%",
        "description": (
            "Pure FX translation shock: stronger EUR reduces EUR value of unhedged USD holdings "
            "by 1/(1.10) - 1 = -9.09%."
        ),
        "asset_class_shocks": {"equity": 0.0, "etf": 0.0, "crypto": 0.0, "bond": 0.0},
        "sector_overrides": {},
        "fx_eur_usd_shock": 0.10,
    },
    {
        "id": "btc_minus_40",
        "label": "BTC -40%",
        "description": (
            "Digital-asset drawdown (-40% crypto) with mild risk-off (-4% high-beta tech, -2% global equities)."
        ),
        "asset_class_shocks": {"equity": -0.02, "etf": -0.02, "crypto": -0.40, "bond": 0.005},
        "sector_overrides": {"Information Technology": -0.04},
        "fx_eur_usd_shock": 0.0,
    },
)


def lookthrough_stress_test(
    holdings_df: pd.DataFrame,
    etf_holdings_df: pd.DataFrame | None = None,
    fx_df: pd.DataFrame | None = None,
    as_of: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    """Causal look-through macro & FX stress test over ETF holdings, sectors, and ECB FX weights.

    FX translation uses exact ratio ``1 / (1 + d_eur_usd) - 1`` for USD-denominated economic exposures
    (including look-through constituents inside world ETFs).
    """
    cutoff = pd.Timestamp(as_of) if as_of is not None else None
    if cutoff is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize("UTC")

    def _pit(df: pd.DataFrame | None) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        work = df.copy()
        if cutoff is not None and "event_time" in work.columns and "knowledge_time" in work.columns:
            ev = pd.to_datetime(work["event_time"], utc=True)
            kt = pd.to_datetime(work["knowledge_time"], utc=True)
            work = work[(ev <= cutoff) & (kt <= cutoff)]
        return work

    eh_pit = _pit(etf_holdings_df)
    if not eh_pit.empty and {"symbol", "holding_symbol", "knowledge_time"}.issubset(eh_pit.columns):
        eh_pit["knowledge_time"] = pd.to_datetime(eh_pit["knowledge_time"], utc=True)
        eh_pit = eh_pit.sort_values(["symbol", "holding_symbol", "knowledge_time"]).drop_duplicates(
            ["symbol", "holding_symbol"], keep="last"
        )

    fx_pit = _pit(fx_df)
    eur_usd_spot = 1.08
    ccy_col = "symbol" if "symbol" in fx_pit.columns else ("quote" if "quote" in fx_pit.columns else None)
    if not fx_pit.empty and ccy_col is not None and "rate" in fx_pit.columns:
        usd_rows = fx_pit[fx_pit[ccy_col].astype(str).str.upper() == "USD"]
        if not usd_rows.empty:
            r = float(usd_rows.sort_values("knowledge_time").iloc[-1]["rate"])
            if np.isfinite(r) and r > 0:
                eur_usd_spot = r

    if holdings_df is None or holdings_df.empty:
        return {
            "as_of": cutoff.isoformat() if cutoff is not None else None,
            "total_eur": 0.0,
            "eur_usd_spot": round(eur_usd_spot, 6),
            "scenarios": [],
            "disclaimer": "Model calculation, not investment advice.",
        }

    # Expand portfolio holdings into look-through slices (ETF -> underlying sector/currency when available).
    slices: list[dict[str, Any]] = []
    total_eur = 0.0
    for row in holdings_df.to_dict(orient="records"):
        val = max(0.0, float(row.get("value_eur") or 0.0))
        if val <= 0.0:
            continue
        total_eur += val
        sym = str(row.get("symbol") or "")
        ac = str(row.get("asset_class") or "equity").lower()
        sec = str(row.get("sector") or "Other")
        ccy = str(row.get("currency") or "EUR").upper()
        if ac == "etf" and not eh_pit.empty and "symbol" in eh_pit.columns:
            sub = eh_pit[eh_pit["symbol"].astype(str) == sym]
            if not sub.empty and "weight" in sub.columns:
                wsum = float(pd.to_numeric(sub["weight"], errors="coerce").fillna(0.0).sum())
                if wsum > 1e-6:
                    for h in sub.to_dict(orient="records"):
                        hw = max(0.0, float(h.get("weight") or 0.0)) / wsum
                        slices.append(
                            {
                                "parent": sym,
                                "asset_class": ac,
                                "sector": str(h.get("sector") or sec),
                                "currency": str(h.get("currency") or ccy).upper(),
                                "value_eur": val * hw,
                            }
                        )
                    continue
        slices.append({"parent": sym, "asset_class": ac, "sector": sec, "currency": ccy, "value_eur": val})

    scenarios_out: list[dict[str, Any]] = []
    for sc in STRESS_SCENARIOS:
        ac_shocks: dict[str, float] = sc["asset_class_shocks"]
        sec_ov: dict[str, float] = sc["sector_overrides"]
        fx_shock = float(sc["fx_eur_usd_shock"])
        usd_fx_mult = (1.0 / (1.0 + fx_shock)) if (1.0 + fx_shock) > 1e-9 else 1.0

        by_parent: dict[str, float] = {}
        total_pnl = 0.0
        for sl in slices:
            base_s = float(sec_ov.get(sl["sector"], ac_shocks.get(sl["asset_class"], 0.0)))
            fx_mult = usd_fx_mult if sl["currency"] == "USD" else 1.0
            pnl = sl["value_eur"] * ((1.0 + base_s) * fx_mult - 1.0)
            total_pnl += pnl
            by_parent[sl["parent"]] = by_parent.get(sl["parent"], 0.0) + pnl

        worst = sorted(by_parent.items(), key=lambda kv: kv[1])[:3]
        scenarios_out.append(
            {
                "id": sc["id"],
                "label": sc["label"],
                "description": sc["description"],
                "pnl_eur": round(total_pnl, 2),
                "impact_pct": round((total_pnl / total_eur), 6) if total_eur > 0 else 0.0,
                "post_stress_eur": round(total_eur + total_pnl, 2),
                "worst_drivers": [{"symbol": s, "pnl_eur": round(v, 2)} for s, v in worst],
            }
        )

    return {
        "as_of": cutoff.isoformat() if cutoff is not None else None,
        "total_eur": round(total_eur, 2),
        "eur_usd_spot": round(eur_usd_spot, 6),
        "scenarios": scenarios_out,
        "disclaimer": "Model calculation, not investment advice.",
    }
