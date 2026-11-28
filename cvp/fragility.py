"""Training-time structural fragility of Gaussians. CPU, numpy/scipy only.

For every Gaussian centre, PCA over its k nearest neighbouring centres (opacity-weighted) gives
eigenvalues l0 <= l1 <= l2 of the local covariance:
    surface variation  sv  = l0 / (l0 + l1 + l2)     high at corners, edges, curved parts
    linearity          lin = (l2 - l1) / l2           high on thin rod-like structure (legs, wires)
Both are turned into percentile ranks in [0, 1] within the current model, so the numbers mean the
same thing in every scene and at every iteration. fragility = max(rank(sv), rank(lin)).

Same definition (surface variation of a k-neighbourhood) as the curvature axis we use on the laser
scan (cvp/strata.py), so Stage 1 and Stage 2 talk about the same kind of structure. It uses only the
current reconstruction: no ground truth enters training.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata


def local_pca(means: np.ndarray, weights: np.ndarray, k: int = 16,
              chunk: int = 200_000) -> Tuple[np.ndarray, np.ndarray]:
    """(surface variation, linearity) for each point from its k nearest neighbours (self excluded)."""
    means = np.asarray(means, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).clip(1e-4, None)
    n = len(means)
    sv = np.zeros(n, dtype=np.float32)
    lin = np.zeros(n, dtype=np.float32)
    if n < k + 2:
        return sv, lin
    tree = cKDTree(means)
    for s in range(0, n, chunk):
        q = means[s:s + chunk]
        _, idx = tree.query(q, k=k + 1, workers=-1)
        idx = idx[:, 1:]
        nb = means[idx]                                    # (m,k,3)
        w = weights[idx]                                   # (m,k)
        ws = w.sum(1, keepdims=True)
        mu = (w[..., None] * nb).sum(1) / ws
        X = nb - mu[:, None]
        C = np.einsum("nk,nki,nkj->nij", w, X, X) / ws[:, :, None]
        lam = np.clip(np.linalg.eigvalsh(C), 0, None)      # ascending
        tot = np.maximum(lam.sum(1), 1e-18)
        sv[s:s + chunk] = lam[:, 0] / tot
        lin[s:s + chunk] = (lam[:, 2] - lam[:, 1]) / np.maximum(lam[:, 2], 1e-18)
    return sv, lin


def pct_rank(x: np.ndarray) -> np.ndarray:
    return (rankdata(x, method="average") / max(len(x), 1)).astype(np.float32)


def fragility(means: np.ndarray, opacity: np.ndarray, k: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (fragility in [0,1], surface-variation rank in [0,1]); flatness for rule B- = 1 - sv_rank."""
    sv, lin = local_pca(means, opacity, k=k)
    r_sv = pct_rank(sv)
    return np.maximum(r_sv, pct_rank(lin)), r_sv
