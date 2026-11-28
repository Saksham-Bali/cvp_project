"""nn_distance must equal the exact kd-tree distance below 25 cm and never be smaller above it."""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.geom import nn_distance  # noqa: E402


def test_nn_distance_exact_near_bounded_far():
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(0, 2, (100_000, 2)), 0.002 * rng.standard_normal(100_000)]
    T = cKDTree(P)
    Q = np.r_[P[:2000] + rng.normal(0, 0.03, (2000, 3)), P[:1000] + [0, 0, 0.4], P[:1000] + rng.normal(0, 0.15, (1000, 3))]
    d0, _ = T.query(Q)
    d1 = nn_distance(T, Q)
    near = d0 < 0.25
    assert np.allclose(d0[near], d1[near])
    assert np.all(d1[~near] >= d0[~near] - 1e-12) and np.all(d1[~near] - d0[~near] < 0.0174)
