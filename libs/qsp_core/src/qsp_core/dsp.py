"""Strictly causal Digital Signal Processing (DSP) and Graph-SP operators (M8.6, E31).

Every operator in this module except :func:`zero_phase_iir_diagnostic` is strictly causal:
output at index ``t`` depends only on inputs at indices ``<= t`` and satisfies the bit-identical
future-perturbation test.

Zero-phase two-sided filtering (``sosfiltfilt``) is **forbidden** in strategy, allocator,
portfolio-optimizer, and regime code paths. :func:`zero_phase_iir_diagnostic` exists solely to
produce an explicitly warning-tagged ex-post diagnostic contrast in the UI Signal Lab and the
``MEMO.md`` filter waterfall.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree

# --------------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------------


def _as_1d(x: np.ndarray | pd.Series) -> tuple[np.ndarray, pd.Index | None, str | None]:
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float, copy=True), x.index, str(x.name) if x.name is not None else None
    arr = np.asarray(x, dtype=float).ravel().copy()
    return arr, None, None


def _wrap_1d(arr: np.ndarray, index: pd.Index | None, name: str | None = None) -> np.ndarray | pd.Series:
    if index is not None:
        return pd.Series(arr, index=index, name=name, dtype=float)
    return arr


def _ffill_from(arr: np.ndarray, start: int) -> np.ndarray:
    """Strictly causal forward-fill starting at ``start`` (indices ``< start`` stay NaN)."""
    out = arr.copy()
    last = float(out[start])
    for t in range(start + 1, out.size):
        v = out[t]
        if math.isfinite(v):
            last = float(v)
        else:
            out[t] = last
    return out


# --------------------------------------------------------------------------------------------------
# 1. Causal 1D local-linear-trend (level + velocity) Kalman filter
# --------------------------------------------------------------------------------------------------


def kalman_trend_1d(
    y: np.ndarray | pd.Series,
    q: float = 1e-3,
    r_obs: float = 1e-2,
) -> dict[str, np.ndarray]:
    """Causal 2-state local-linear-trend Kalman filter (Joseph covariance form).

    State model::

        x_t = [level_t, velocity_t]'
        F   = [[1, 1], [0, 1]],   H = [1, 0]
        Q   = q * [[1/3, 1/2], [1/2, 1]],   R = [r_obs]

    Leading NaNs remain NaN until the first finite observation ``t_0``, where
    ``x_{t0|t0} = [y_{t0}, 0]'`` and ``P_{t0|t0} = diag(r_obs, q)``. Interior NaNs perform a
    strictly causal predict-only step without modifying the state with future data.
    """
    if q <= 0.0 or r_obs <= 0.0:
        raise ValueError("kalman_trend_1d requires q > 0 and r_obs > 0")
    arr, _, _ = _as_1d(y)
    n = arr.size
    level = np.full(n, np.nan, dtype=float)
    velocity = np.full(n, np.nan, dtype=float)
    vel_var = np.full(n, np.nan, dtype=float)
    vel_z = np.full(n, np.nan, dtype=float)

    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size == 0:
        return {"level": level, "velocity": velocity, "velocity_var": vel_var, "velocity_z": vel_z}

    t0 = int(finite[0])
    f_mat = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    h_row = np.array([[1.0, 0.0]], dtype=float)
    q_mat = float(q) * np.array([[1.0 / 3.0, 0.5], [0.5, 1.0]], dtype=float)
    eye2 = np.eye(2, dtype=float)
    r_val = float(r_obs)

    x = np.array([arr[t0], 0.0], dtype=float)
    p_mat = np.array([[r_val, 0.0], [0.0, float(q)]], dtype=float)

    level[t0] = x[0]
    velocity[t0] = x[1]
    vel_var[t0] = p_mat[1, 1]
    vel_z[t0] = 0.0

    for t in range(t0 + 1, n):
        # Predict
        x_pred = f_mat @ x
        p_pred = f_mat @ p_mat @ f_mat.T + q_mat
        yt = arr[t]
        if math.isfinite(yt):
            s = float(p_pred[0, 0] + r_val)
            k_vec = p_pred[:, 0:1] / s  # (2, 1)
            innov = yt - x_pred[0]
            x = x_pred + k_vec[:, 0] * innov
            # Joseph stabilized covariance update
            ikh = eye2 - k_vec @ h_row
            p_mat = ikh @ p_pred @ ikh.T + (k_vec @ k_vec.T) * r_val
            p_mat = 0.5 * (p_mat + p_mat.T)
        else:
            x = x_pred
            p_mat = 0.5 * (p_pred + p_pred.T)

        vv = max(float(p_mat[1, 1]), 1e-12)
        level[t] = x[0]
        velocity[t] = x[1]
        vel_var[t] = vv
        vel_z[t] = x[1] / math.sqrt(vv)

    return {"level": level, "velocity": velocity, "velocity_var": vel_var, "velocity_z": vel_z}


def kalman_trend(
    panel: pd.DataFrame,
    q: float = 1e-3,
    r_obs: float = 1e-2,
) -> dict[str, pd.DataFrame]:
    """Vectorized causal 2-state local-linear-trend Kalman filter over a ``(T, N)`` DataFrame."""
    if q <= 0.0 or r_obs <= 0.0:
        raise ValueError("kalman_trend requires q > 0 and r_obs > 0")
    vals = panel.to_numpy(dtype=float, copy=False)
    t_len, n_cols = vals.shape
    lvl = np.full((t_len, n_cols), np.nan, dtype=float)
    vel = np.full((t_len, n_cols), np.nan, dtype=float)
    vvar = np.full((t_len, n_cols), np.nan, dtype=float)
    vz = np.full((t_len, n_cols), np.nan, dtype=float)

    if t_len == 0 or n_cols == 0:
        idx, cols = panel.index, panel.columns
        return {
            "level": pd.DataFrame(lvl, index=idx, columns=cols),
            "velocity": pd.DataFrame(vel, index=idx, columns=cols),
            "velocity_var": pd.DataFrame(vvar, index=idx, columns=cols),
            "velocity_z": pd.DataFrame(vz, index=idx, columns=cols),
        }

    q_f = float(q)
    r_f = float(r_obs)
    q00 = q_f / 3.0
    q01 = q_f * 0.5
    q11 = q_f

    active = np.zeros(n_cols, dtype=bool)
    x0 = np.zeros(n_cols, dtype=float)
    x1 = np.zeros(n_cols, dtype=float)
    p00 = np.full(n_cols, r_f, dtype=float)
    p01 = np.zeros(n_cols, dtype=float)
    p11 = np.full(n_cols, q_f, dtype=float)

    for t in range(t_len):
        y_row = vals[t]
        fin = np.isfinite(y_row)
        start_now = (~active) & fin
        if np.any(start_now):
            active[start_now] = True
            x0[start_now] = y_row[start_now]
            x1[start_now] = 0.0
            p00[start_now] = r_f
            p01[start_now] = 0.0
            p11[start_now] = q_f

        upd_mask = active & (~start_now)
        if np.any(upd_mask):
            # Predict: F @ x, F @ P @ F' + Q
            px0 = x0[upd_mask] + x1[upd_mask]
            px1 = x1[upd_mask]
            c00 = p00[upd_mask]
            c01 = p01[upd_mask]
            c11 = p11[upd_mask]
            pp00 = c00 + 2.0 * c01 + c11 + q00
            pp01 = c01 + c11 + q01
            pp11 = c11 + q11

            has_obs = fin[upd_mask]
            if np.any(has_obs):
                s = pp00 + r_f
                k0 = np.where(has_obs, pp00 / s, 0.0)
                k1 = np.where(has_obs, pp01 / s, 0.0)
                innov = np.where(has_obs, y_row[upd_mask] - px0, 0.0)
                nx0 = px0 + k0 * innov
                nx1 = px1 + k1 * innov
                # Joseph form: (I - K H) P_pred (I - K H)' + K R K'
                a00 = 1.0 - k0
                a10 = -k1
                t00 = a00 * pp00
                t01 = a00 * pp01
                t10 = a10 * pp00 + pp01
                t11 = a10 * pp01 + pp11
                np00 = t00 * a00 + k0 * k0 * r_f
                np01 = t00 * a10 + t01 + k0 * k1 * r_f
                np11 = t10 * a10 + t11 + k1 * k1 * r_f
            else:
                nx0, nx1 = px0, px1
                np00, np01, np11 = pp00, pp01, pp11

            x0[upd_mask] = nx0
            x1[upd_mask] = nx1
            p00[upd_mask] = np00
            p01[upd_mask] = np01
            p11[upd_mask] = np11

        if np.any(active):
            vv = np.maximum(p11[active], 1e-12)
            lvl[t, active] = x0[active]
            vel[t, active] = x1[active]
            vvar[t, active] = vv
            vz[t, active] = x1[active] / np.sqrt(vv)

    idx, cols = panel.index, panel.columns
    return {
        "level": pd.DataFrame(lvl, index=idx, columns=cols),
        "velocity": pd.DataFrame(vel, index=idx, columns=cols),
        "velocity_var": pd.DataFrame(vvar, index=idx, columns=cols),
        "velocity_z": pd.DataFrame(vz, index=idx, columns=cols),
    }


# --------------------------------------------------------------------------------------------------
# 2. Causal one-sided IIR low-pass filters (Butterworth, Bessel, Ehlers SuperSmoother) & Bode
# --------------------------------------------------------------------------------------------------


def _iir_sos(cutoff_period: float, kind: str = "butterworth", order: int = 2) -> np.ndarray:
    wn = float(np.clip(2.0 / max(float(cutoff_period), 2.02), 1e-4, 0.99))
    k = kind.lower()
    if k in ("butter", "butterworth"):
        return np.asarray(signal.butter(order, wn, btype="low", output="sos"), dtype=float)
    if k == "bessel":
        return np.asarray(signal.bessel(order, wn, btype="low", norm="phase", output="sos"), dtype=float)
    if k in ("supersmoother", "ehlers"):
        return _supersmoother_sos(cutoff_period)
    raise ValueError(f"unsupported IIR filter kind: {kind!r}")


def _supersmoother_coeffs(period: float) -> tuple[float, float, float]:
    p = max(float(period), 2.02)
    a1 = math.exp(-math.sqrt(2.0) * math.pi / p)
    b1 = 2.0 * a1 * math.cos(math.sqrt(2.0) * math.pi / p)
    c2 = b1
    c3 = -(a1 * a1)
    c1 = 1.0 - c2 - c3
    return c1, c2, c3


def _supersmoother_sos(period: float) -> np.ndarray:
    c1, c2, c3 = _supersmoother_coeffs(period)
    return np.array([[0.5 * c1, 0.5 * c1, 0.0, 1.0, -c2, -c3]], dtype=float)


def causal_iir_lowpass(
    x: np.ndarray | pd.Series,
    cutoff_period: float = 20.0,
    kind: str = "butterworth",
    order: int = 2,
) -> np.ndarray | pd.Series:
    """Strictly causal one-sided IIR low-pass filter using ``scipy.signal.sosfilt``.

    Steady-state initialization ``sosfilt_zi(sos) * x[t_0]`` uses ONLY the first finite sample
    ``x[t_0]`` so no future observation can leak into the filtered output.
    """
    arr, index, name = _as_1d(x)
    out = np.full(arr.size, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size == 0:
        return _wrap_1d(out, index, name)
    t0 = int(finite[0])
    filled = _ffill_from(arr, t0)[t0:]
    sos = _iir_sos(cutoff_period, kind=kind, order=order)
    zi = signal.sosfilt_zi(sos) * filled[0]
    y, _ = signal.sosfilt(sos, filled, zi=zi)
    out[t0:] = y
    return _wrap_1d(out, index, name)


def ehlers_supersmoother(
    x: np.ndarray | pd.Series,
    period: float = 20.0,
) -> np.ndarray | pd.Series:
    """Causal Ehlers 2-pole SuperSmoother recursion."""
    arr, index, name = _as_1d(x)
    out = np.full(arr.size, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size == 0:
        return _wrap_1d(out, index, name)
    t0 = int(finite[0])
    filled = _ffill_from(arr, t0)[t0:]
    c1, c2, c3 = _supersmoother_coeffs(period)
    y = np.empty_like(filled)
    y[0] = filled[0]
    if filled.size > 1:
        y[1] = 0.5 * c1 * (filled[1] + filled[0]) + (c2 + c3) * filled[0]
    for t in range(2, filled.size):
        y[t] = 0.5 * c1 * (filled[t] + filled[t - 1]) + c2 * y[t - 1] + c3 * y[t - 2]
    out[t0:] = y
    return _wrap_1d(out, index, name)


def bode_group_delay(
    cutoff_period: float = 20.0,
    order: int = 2,
    n_freqs: int = 256,
) -> dict[str, np.ndarray]:
    """Frequency-response magnitude (dB) and group delay (bars) across causal filters."""
    p = max(float(cutoff_period), 2.02)
    w = np.linspace(math.pi / n_freqs, math.pi * (1.0 - 1.0 / n_freqs), n_freqs)
    freq_cpd = w / (2.0 * math.pi)
    period_bars = 1.0 / np.maximum(freq_cpd, 1e-12)

    out: dict[str, np.ndarray] = {
        "omega": w,
        "freq_cpd": freq_cpd,
        "period_bars": period_bars,
    }
    for key, kind in (("butterworth", "butterworth"), ("bessel", "bessel"), ("supersmoother", "supersmoother")):
        sos = _iir_sos(p, kind=kind, order=order)
        _, h = signal.sosfreqz(sos, worN=w)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        b, a = signal.sos2tf(sos)
        _, gd = signal.group_delay((b, a), w=w)
        out[f"{key}_mag_db"] = np.asarray(mag_db, dtype=float)
        out[f"{key}_gd"] = np.asarray(np.real(gd), dtype=float)

    # Analytical causal EMA(alpha = 2 / (P + 1))
    alpha = 2.0 / (p + 1.0)
    b_ema = np.array([alpha], dtype=float)
    a_ema = np.array([1.0, -(1.0 - alpha)], dtype=float)
    _, h_ema = signal.freqz(b_ema, a_ema, worN=w)
    _, gd_ema = signal.group_delay((b_ema, a_ema), w=w)
    out["ema_mag_db"] = 20.0 * np.log10(np.maximum(np.abs(h_ema), 1e-12))
    out["ema_gd"] = np.asarray(np.real(gd_ema), dtype=float)

    # Analytical causal SMA(P_int)
    p_int = max(2, round(p))
    b_sma = np.full(p_int, 1.0 / p_int, dtype=float)
    a_sma = np.array([1.0], dtype=float)
    _, h_sma = signal.freqz(b_sma, a_sma, worN=w)
    out["sma_mag_db"] = 20.0 * np.log10(np.maximum(np.abs(h_sma), 1e-12))
    out["sma_gd"] = np.full(n_freqs, 0.5 * (p_int - 1), dtype=float)
    return out


def zero_phase_iir_diagnostic(
    x: np.ndarray | pd.Series,
    cutoff_period: float = 20.0,
    kind: str = "butterworth",
    order: int = 2,
) -> dict[str, Any]:
    """EX-POST LOOK-AHEAD DIAGNOSTIC ONLY (two-sided ``sosfiltfilt``).

    Forbidden in strategies, allocators, optimizers, and regime estimators. Exists solely to
    visualize the zero-phase look-ahead illusion against causal filters in the UI Signal Lab and
    ``MEMO.md`` filter waterfall.
    """
    arr, index, name = _as_1d(x)
    out = np.full(arr.size, np.nan, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size == 0:
        return {
            "values": _wrap_1d(out, index, name),
            "lookahead_diagnostic_only": True,
            "warning": "EX-POST LOOK-AHEAD (two-sided sosfiltfilt) — diagnostic contrast only",
        }
    t0 = int(finite[0])
    filled = _ffill_from(arr, t0)[t0:]
    sos = _iir_sos(cutoff_period, kind=kind, order=order)
    padlen = 3 * (2 * sos.shape[0] + 1)
    if filled.size > padlen:
        y = signal.sosfiltfilt(sos, filled)
    else:
        zi = signal.sosfilt_zi(sos) * filled[0]
        y, _ = signal.sosfilt(sos, filled, zi=zi)
    out[t0:] = y
    return {
        "values": _wrap_1d(out, index, name),
        "lookahead_diagnostic_only": True,
        "warning": "EX-POST LOOK-AHEAD (two-sided sosfiltfilt) — diagnostic contrast only",
    }


# --------------------------------------------------------------------------------------------------
# 3. Causal one-sided MODWT (Haar & Daubechies-4 / db2)
# --------------------------------------------------------------------------------------------------


def _modwt_filters(wavelet: str) -> tuple[np.ndarray, np.ndarray]:
    w = wavelet.lower()
    if w == "haar":
        h = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)], dtype=float)
        g = np.array([1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)], dtype=float)
    elif w in ("db2", "daub4", "d4"):
        s3 = math.sqrt(3.0)
        denom = 4.0 * math.sqrt(2.0)
        h = np.array([(1.0 + s3) / denom, (3.0 + s3) / denom, (3.0 - s3) / denom, (1.0 - s3) / denom], dtype=float)
        g = np.array([((-1.0) ** l_idx) * h[3 - l_idx] for l_idx in range(4)], dtype=float)
    else:
        raise ValueError(f"unsupported wavelet: {wavelet!r}")
    # MODWT scaling divides orthonormal DWT filters by sqrt(2)
    return h / math.sqrt(2.0), g / math.sqrt(2.0)


def causal_modwt(
    x: np.ndarray | pd.Series,
    wavelet: str = "db2",
    levels: int = 4,
    energy_span: int = 32,
) -> dict[str, Any]:
    """Strictly causal one-sided à-trous MODWT pyramid with rolling band-energy shares."""
    if levels < 1:
        raise ValueError("levels must be >= 1")
    arr, _, _ = _as_1d(x)
    n = arr.size
    details = np.full((levels, n), np.nan, dtype=float)
    smooth = np.full(n, np.nan, dtype=float)
    energy_shares = np.full((levels, n), np.nan, dtype=float)

    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size == 0:
        return {
            "wavelet": wavelet,
            "levels": levels,
            "details": details,
            "smooth": smooth,
            "energy_shares": energy_shares,
        }

    t0 = int(finite[0])
    v_prev = _ffill_from(arr, t0)[t0:]
    m = v_prev.size
    h_tilde, g_tilde = _modwt_filters(wavelet)
    l_len = h_tilde.size
    idx_base = np.arange(m)

    for j in range(1, levels + 1):
        step = 1 << (j - 1)
        wj = np.zeros(m, dtype=float)
        vj = np.zeros(m, dtype=float)
        for l_idx in range(l_len):
            lag_idx = np.maximum(0, idx_base - step * l_idx)
            shifted = v_prev[lag_idx]
            wj += g_tilde[l_idx] * shifted
            vj += h_tilde[l_idx] * shifted
        details[j - 1, t0:] = wj
        v_prev = vj

    smooth[t0:] = v_prev

    # Causal rolling EWMA band-energy shares summing to 1.0
    raw_e = np.empty((levels, m), dtype=float)
    for j in range(levels):
        s_sq = pd.Series(details[j, t0:] ** 2)
        raw_e[j] = s_sq.ewm(span=max(2, int(energy_span)), adjust=False).mean().to_numpy(dtype=float)
    denom = np.sum(raw_e, axis=0)
    safe = denom > 1e-18
    shares_sub = np.full_like(raw_e, 1.0 / levels)
    shares_sub[:, safe] = raw_e[:, safe] / denom[safe]
    energy_shares[:, t0:] = shares_sub

    return {
        "wavelet": wavelet,
        "levels": levels,
        "details": details,
        "smooth": smooth,
        "energy_shares": energy_shares,
    }


# --------------------------------------------------------------------------------------------------
# 4. Welch PSD, normalized Shannon spectral entropy & Spectral SNR
# --------------------------------------------------------------------------------------------------


def _entropy_and_snr(freqs: np.ndarray, psd: np.ndarray, low_cutoff: float) -> tuple[float, float]:
    pos = freqs > 0.0
    f_pos = freqs[pos]
    p_pos = np.maximum(psd[pos], 0.0)
    total = float(np.sum(p_pos))
    k = int(f_pos.size)
    if k <= 1 or total <= 1e-24 or not math.isfinite(total):
        return float("nan"), float("nan")
    prob = p_pos / total
    h_spec = float(-np.sum(prob * np.log(np.maximum(prob, 1e-18))) / math.log(k))
    h_spec = float(np.clip(h_spec, 0.0, 1.0))
    low_power = float(np.sum(p_pos[f_pos <= low_cutoff]))
    high_power = float(np.sum(p_pos[f_pos > low_cutoff]))
    snr_db = float(10.0 * math.log10((low_power + 1e-18) / (high_power + 1e-18)))
    return h_spec, snr_db


def welch_psd_snapshot(
    r: np.ndarray | pd.Series,
    nperseg: int = 64,
    low_cutoff: float = 0.10,
) -> dict[str, Any]:
    """One-sided Welch PSD, normalized Shannon spectral entropy, and low/high-frequency SNR (dB)."""
    arr, _, _ = _as_1d(r)
    fin = arr[np.isfinite(arr)]
    if fin.size < 8:
        return {
            "freqs": np.zeros(0, dtype=float),
            "psd": np.zeros(0, dtype=float),
            "psd_db": np.zeros(0, dtype=float),
            "spectral_entropy": float("nan"),
            "snr_db": float("nan"),
        }
    seg = min(int(nperseg), int(fin.size))
    freqs, psd = signal.welch(fin, fs=1.0, window="hann", nperseg=seg, detrend="constant")
    h_spec, snr_db = _entropy_and_snr(freqs, psd, low_cutoff=low_cutoff)
    return {
        "freqs": np.asarray(freqs, dtype=float),
        "psd": np.asarray(psd, dtype=float),
        "psd_db": 10.0 * np.log10(np.maximum(psd, 1e-18)),
        "spectral_entropy": h_spec,
        "snr_db": snr_db,
    }


def rolling_welch_entropy(
    r: np.ndarray | pd.Series,
    window: int = 64,
    nperseg: int = 32,
    low_cutoff: float = 0.10,
) -> dict[str, np.ndarray]:
    """Strictly causal rolling Welch normalized Shannon spectral entropy & SNR (dB).

    Uses vectorized Hann-windowed 50%-overlap periodogram segments matching
    ``scipy.signal.welch(..., window='hann', detrend='constant')`` to floating-point precision.
    """
    arr, _, _ = _as_1d(r)
    n = arr.size
    entropy = np.full(n, np.nan, dtype=float)
    snr_arr = np.full(n, np.nan, dtype=float)
    w = max(8, int(window))
    seg = min(max(8, int(nperseg)), w)
    if n < w:
        return {"spectral_entropy": entropy, "snr_db": snr_arr}

    # Precompute Hann window and exact Welch scaling (matching scipy.signal.welch density scaling)
    step = seg - (seg // 2)
    win = signal.get_window("hann", seg, fftbins=True)
    scale = 1.0 / float(np.sum(win * win))
    freqs = np.fft.rfftfreq(seg, d=1.0)
    pos_mask = freqs > 0.0
    f_pos = freqs[pos_mask]
    k_bins = int(f_pos.size)
    if k_bins <= 1:
        return {"spectral_entropy": entropy, "snr_db": snr_arr}
    low_mask = f_pos <= low_cutoff
    high_mask = ~low_mask
    log_k = math.log(k_bins)
    even_seg = seg % 2 == 0

    for t in range(w - 1, n):
        chunk = arr[t - w + 1 : t + 1]
        if not np.all(np.isfinite(chunk)):
            fin = chunk[np.isfinite(chunk)]
            if fin.size < seg:
                continue
            chunk = fin
        # Build 50%-overlap segments matching scipy.signal.welch
        n_seg = 1 + (chunk.size - seg) // step
        if n_seg <= 0:
            continue
        segs = np.empty((n_seg, seg), dtype=float)
        for s_idx in range(n_seg):
            start = s_idx * step
            c = chunk[start : start + seg]
            segs[s_idx] = (c - np.mean(c)) * win
        fft = np.fft.rfft(segs, axis=1)
        pxx = (np.abs(fft) ** 2) * scale
        if even_seg:
            pxx[:, 1:-1] *= 2.0
        else:
            pxx[:, 1:] *= 2.0
        psd_mean = np.mean(pxx, axis=0)
        p_pos = np.maximum(psd_mean[pos_mask], 0.0)
        tot = float(np.sum(p_pos))
        if tot <= 1e-24 or not math.isfinite(tot):
            continue
        prob = p_pos / tot
        h_val = float(-np.sum(prob * np.log(np.maximum(prob, 1e-18))) / log_k)
        entropy[t] = float(np.clip(h_val, 0.0, 1.0))
        low_p = float(np.sum(p_pos[low_mask]))
        high_p = float(np.sum(p_pos[high_mask]))
        snr_arr[t] = float(10.0 * math.log10((low_p + 1e-18) / (high_p + 1e-18)))

    return {"spectral_entropy": entropy, "snr_db": snr_arr}


# --------------------------------------------------------------------------------------------------
# 5. Causal tabular CUSUM structural-break detector
# --------------------------------------------------------------------------------------------------


def causal_cusum(
    x: np.ndarray | pd.Series,
    window: int = 60,
    k: float = 0.5,
    h: float = 4.0,
    reset_on_alarm: bool = True,
) -> dict[str, np.ndarray]:
    """Strictly causal two-sided tabular CUSUM detector using lagged rolling z-scores.

    At bar ``t``, ``mu_{t-1}`` and ``sigma_{t-1}`` (``ddof=1``) are computed strictly on
    ``x[t-window : t]`` (never including ``x[t]``).
    """
    arr, _, _ = _as_1d(x)
    n = arr.size
    s_pos = np.zeros(n, dtype=float)
    s_neg = np.zeros(n, dtype=float)
    z_out = np.full(n, np.nan, dtype=float)
    alarms = np.zeros(n, dtype=int)
    w = max(5, int(window))

    acc_pos = 0.0
    acc_neg = 0.0
    for t in range(n):
        if t < w or not math.isfinite(arr[t]):
            s_pos[t] = acc_pos
            s_neg[t] = acc_neg
            continue
        hist = arr[t - w : t]
        hist_fin = hist[np.isfinite(hist)]
        if hist_fin.size < 5:
            s_pos[t] = acc_pos
            s_neg[t] = acc_neg
            continue
        mu = float(np.mean(hist_fin))
        sd = max(float(np.std(hist_fin, ddof=1)), 1e-8)
        z = float(np.clip((arr[t] - mu) / sd, -8.0, 8.0))
        z_out[t] = z
        acc_pos = max(0.0, acc_pos + z - float(k))
        acc_neg = max(0.0, acc_neg - z - float(k))
        s_pos[t] = acc_pos
        s_neg[t] = acc_neg
        if acc_pos > float(h) and acc_pos >= acc_neg:
            alarms[t] = 1
            if reset_on_alarm:
                acc_pos = 0.0
                acc_neg = 0.0
        elif acc_neg > float(h):
            alarms[t] = -1
            if reset_on_alarm:
                acc_pos = 0.0
                acc_neg = 0.0

    return {"s_pos": s_pos, "s_neg": s_neg, "z": z_out, "alarms": alarms}


# --------------------------------------------------------------------------------------------------
# 6. Correlation Minimum Spanning Tree (Mantegna) & Graph-Laplacian residuals
# --------------------------------------------------------------------------------------------------


def _clean_corr(corr: np.ndarray) -> np.ndarray:
    c = np.asarray(corr, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError("corr must be a square 2D matrix")
    c = np.where(np.isfinite(c), c, 0.0)
    c = 0.5 * (c + c.T)
    c = np.clip(c, -1.0, 1.0)
    np.fill_diagonal(c, 1.0)
    return c


def correlation_mst(corr: np.ndarray, labels: list[str] | None = None) -> dict[str, Any]:
    """Mantegna correlation distance ``D_ij = sqrt(2(1 - C_ij))`` and Minimum Spanning Tree."""
    c = _clean_corr(corr)
    n = c.shape[0]
    node_labels = labels if labels is not None else [str(i) for i in range(n)]
    if len(node_labels) != n:
        raise ValueError("labels length must match corr shape")
    dist = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - c)))
    np.fill_diagonal(dist, 0.0)

    if n < 2:
        return {
            "labels": list(node_labels),
            "distance": dist,
            "edges": [],
            "adjacency": np.zeros((n, n), dtype=float),
        }

    # Add tiny offset on upper triangle so zero-distance twin edges survive CSR sparse storage
    eps = 1e-12
    upper = np.triu(dist + eps, k=1)
    mst_sparse = minimum_spanning_tree(csr_matrix(upper)).tocoo()
    edges: list[dict[str, Any]] = []
    adj = np.zeros((n, n), dtype=float)
    for i_raw, j_raw in zip(mst_sparse.row, mst_sparse.col, strict=True):
        i, j = int(i_raw), int(j_raw)
        if i == j:
            continue
        d_ij = float(dist[i, j])
        w_ij = math.exp(-d_ij)
        adj[i, j] = w_ij
        adj[j, i] = w_ij
        edges.append(
            {
                "i": i,
                "j": j,
                "source": node_labels[i],
                "target": node_labels[j],
                "corr": float(c[i, j]),
                "distance": d_ij,
                "weight": w_ij,
            }
        )
    edges.sort(key=lambda e: (e["i"], e["j"]))
    return {"labels": list(node_labels), "distance": dist, "edges": edges, "adjacency": adj}


def graph_laplacian_residuals(
    signal_vec: np.ndarray,
    corr: np.ndarray,
    use_mst: bool = True,
) -> dict[str, Any]:
    """Graph-Laplacian residual ``(I - D^-1 A) s`` and symmetric Laplacian Fiedler ``lambda_2``."""
    s = np.asarray(signal_vec, dtype=float).ravel()
    c = _clean_corr(corr)
    n = c.shape[0]
    if s.size != n:
        raise ValueError("signal_vec length must match corr shape")
    s_clean = np.where(np.isfinite(s), s, 0.0)

    if n < 2:
        return {
            "residuals": np.zeros(n, dtype=float),
            "smoothed": s_clean.copy(),
            "l_rw": np.zeros((n, n), dtype=float),
            "l_sym": np.zeros((n, n), dtype=float),
            "eigs": np.zeros(n, dtype=float),
            "fiedler_lambda2": 0.0,
            "degree": np.zeros(n, dtype=float),
            "mst": correlation_mst(c),
        }

    mst = correlation_mst(c)
    if use_mst:
        adj = mst["adjacency"]
    else:
        dist = mst["distance"]
        adj = np.exp(-dist)
        np.fill_diagonal(adj, 0.0)

    deg = np.sum(adj, axis=1)
    safe_deg = np.where(deg > 1e-18, deg, 1.0)
    inv_deg = np.where(deg > 1e-18, 1.0 / safe_deg, 0.0)
    inv_sqrt_deg = np.where(deg > 1e-18, 1.0 / np.sqrt(safe_deg), 0.0)

    p_rw = inv_deg[:, None] * adj
    l_rw = np.eye(n, dtype=float) - p_rw
    residuals = l_rw @ s_clean
    smoothed = p_rw @ s_clean

    l_sym = np.eye(n, dtype=float) - (inv_sqrt_deg[:, None] * adj * inv_sqrt_deg[None, :])
    l_sym = 0.5 * (l_sym + l_sym.T)
    eigs = np.sort(np.linalg.eigvalsh(l_sym))
    eigs = np.maximum(eigs, 0.0)
    fiedler = float(eigs[1]) if n >= 2 else 0.0

    return {
        "residuals": residuals,
        "smoothed": smoothed,
        "l_rw": l_rw,
        "l_sym": l_sym,
        "eigs": eigs,
        "fiedler_lambda2": fiedler,
        "degree": deg,
        "mst": mst,
    }
