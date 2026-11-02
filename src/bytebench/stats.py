"""Paired statistics: bootstrap CIs, difference-in-differences, exact McNemar, Holm correction."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Estimate:
    value: float
    lo: float
    hi: float
    n: int
    p: float = 1.0  # two-sided bootstrap p-value for "mean = 0"

    def __str__(self) -> str:
        return f"{self.value:+.3f} [{self.lo:+.3f}, {self.hi:+.3f}] (n={self.n}, p={self.p:.3g})"


def paired_bootstrap(values: np.ndarray, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0) -> Estimate:
    """Mean of per-item values with a percentile bootstrap CI and a two-sided bootstrap p-value."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        raise ValueError("no items")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float((means <= 0).mean()), float((means >= 0).mean())))
    return Estimate(float(values.mean()), float(lo), float(hi), n, p)


def cluster_bootstrap(
    values: np.ndarray, clusters: list, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> Estimate:
    """Mean of per-item values with a bootstrap over clusters (e.g. carrier templates) instead of items.

    Items of one cluster are not independent: each resample draws whole clusters with replacement,
    and its mean is the mean over all items of the drawn clusters. With one item per cluster, in item
    order, the result is the same as paired_bootstrap.
    """
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("no items")
    names = sorted(set(clusters))
    code = {c: k for k, c in enumerate(names)}
    codes = np.array([code[c] for c in clusters])
    sums = np.bincount(codes, weights=values, minlength=len(names))
    counts = np.bincount(codes, minlength=len(names))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_resamples, len(names)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float((means <= 0).mean()), float((means >= 0).mean())))
    return Estimate(float(values.mean()), float(lo), float(hi), len(values), p)


def diff_in_diff(
    sub_clean: np.ndarray,
    sub_pert: np.ndarray,
    byte_clean: np.ndarray,
    byte_pert: np.ndarray,
    **kw,
) -> Estimate:
    """(subword drop) - (byte drop), per item. Positive = the byte model loses less under the perturbation.

    All four arrays must be aligned on the same items (same order).
    """
    arrays = [np.asarray(a, dtype=float) for a in (sub_clean, sub_pert, byte_clean, byte_pert)]
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("arrays must be aligned and of equal length")
    sc, sp, bc, bp = arrays
    return paired_bootstrap((sc - sp) - (bc - bp), **kw)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    """Two-sided exact McNemar test on paired 0/1 outcomes. Returns (p, a-only wins, b-only wins)."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    n10 = int((a & ~b).sum())
    n01 = int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail), n10, n01


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted
