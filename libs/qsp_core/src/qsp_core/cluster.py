"""Unsupervised learning helpers without a heavy dependency: K-Means (Lloyd), silhouette, adjusted Rand index.

Checked against scikit-learn in ``tests/unit/test_m4_core.py`` (dependency group ``parity``).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


@dataclass(frozen=True)
class KMeansResult:
    labels: np.ndarray
    centers: np.ndarray
    inertia: float
    n_iter: int


def _sq_dist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return ((x[:, None, :] - c[None, :, :]) ** 2).sum(axis=2)


def kmeans(x: np.ndarray, init: np.ndarray, max_iter: int = 300, tol: float = 1e-4) -> KMeansResult:
    """Lloyd's algorithm from explicit initial centroids (deterministic, no random restarts).

    ``tol`` is relative to the mean feature variance, as in scikit-learn. An empty cluster keeps its centroid.
    """
    x = np.asarray(x, dtype=float)
    centers = np.array(init, dtype=float, copy=True)
    if x.ndim != 2 or centers.ndim != 2 or centers.shape[1] != x.shape[1]:
        raise ValueError("x is (n, d) and init is (k, d)")
    threshold = tol * float(np.mean(np.var(x, axis=0))) if x.shape[0] > 1 else 0.0
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        labels = _sq_dist(x, centers).argmin(axis=1)
        new = centers.copy()
        for j in range(centers.shape[0]):
            member = labels == j
            if member.any():
                new[j] = x[member].mean(axis=0)
        shift = float(((new - centers) ** 2).sum())
        centers = new
        if shift <= threshold:
            break
    d = _sq_dist(x, centers)
    labels = d.argmin(axis=1)
    return KMeansResult(labels, centers, float(d[np.arange(len(x)), labels].sum()), n_iter)


def silhouette(x: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient (Rousseeuw 1987); samples in singleton clusters count as 0."""
    x = np.asarray(x, dtype=float)
    labels = np.asarray(labels)
    uniq, inv = np.unique(labels, return_inverse=True)
    n, k = len(x), len(uniq)
    if k < 2 or k >= n:
        return float("nan")
    d = np.sqrt(np.maximum(_sq_dist(x, x), 0.0))
    onehot = np.zeros((n, k))
    onehot[np.arange(n), inv] = 1.0
    counts = onehot.sum(axis=0)
    sums = d @ onehot  # distance of each sample to all members of each cluster
    own = counts[inv]
    a = np.where(own > 1, sums[np.arange(n), inv] / np.maximum(own - 1, 1), 0.0)
    mean_other = sums / counts
    mean_other[np.arange(n), inv] = np.inf
    b = mean_other.min(axis=1)
    s = np.where(own > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-300), 0.0)
    return float(s.mean())


def adjusted_rand(a: np.ndarray, b: np.ndarray) -> float:
    """Adjusted Rand index (Hubert & Arabie 1985) of two labelings of the same samples; invariant to label names."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("labelings differ in length")
    n = len(a)
    if n < 2:
        return float("nan")
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1), dtype=np.int64)
    np.add.at(table, (ai, bi), 1)
    sum_ij = sum(comb(int(v), 2) for v in table.ravel())
    sum_a = sum(comb(int(v), 2) for v in table.sum(axis=1))
    sum_b = sum(comb(int(v), 2) for v in table.sum(axis=0))
    expected = sum_a * sum_b / comb(n, 2)
    top = 0.5 * (sum_a + sum_b)
    if top == expected:
        return 1.0
    return float((sum_ij - expected) / (top - expected))
