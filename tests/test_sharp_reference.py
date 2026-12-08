"""Triangulation from known poses and the depth-agreement score used without a laser scan."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import Camera  # noqa: E402
from eval_sharp_ref import completeness, depth_agreement  # noqa: E402
from sharp_reference import build_tracks, triangulate_tracks  # noqa: E402


def _cams():
    K = np.array([[500.0, 0, 200], [0, 500, 150], [0, 0, 1]])
    cams = {}
    for i, x in enumerate((-0.3, 0.0, 0.3)):
        cams[f"{i}.png"] = Camera(f"{i}.png", K, 400, 300, np.eye(3), np.array([-x, 0.0, 0.0]))
    return cams


def test_triangulation_recovers_points():
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(-0.5, 0.5, (50, 2)), rng.uniform(1.5, 2.5, 50)]
    cams = _cams()
    kps = {n: np.stack(c.project(X)[:2], 1) for n, c in cams.items()}
    names = list(cams)
    pairs = [(a, b, np.c_[np.arange(50), np.arange(50)]) for i, a in enumerate(names) for b in names[i + 1:]]
    tracks = build_tracks(pairs)
    assert len(tracks) == 50 and all(len(t) == 3 for t in tracks)
    xyz, tl, err, obs = triangulate_tracks(tracks, kps, cams, max_err=1.0, min_angle=1.0)
    assert len(xyz) == 50 and (tl == 3).all() and len(obs["name"]) == 150
    d = np.linalg.norm(xyz[:, None] - X[None], axis=2).min(1)
    assert d.max() < 1e-6


def test_outlier_observation_is_dropped():
    X = np.array([[0.1, 0.0, 2.0]])
    cams = _cams()
    kps = {n: np.stack(c.project(X)[:2], 1) for n, c in cams.items()}
    kps["2.png"] = kps["2.png"] + 15.0                      # wrong match in one photo
    names = list(cams)
    pairs = [(a, b, np.array([[0, 0]])) for i, a in enumerate(names) for b in names[i + 1:]]
    xyz, tl, err, obs = triangulate_tracks(build_tracks(pairs), kps, cams, max_err=1.0, min_angle=1.0)
    assert len(xyz) == 1 and tl[0] == 2 and "2.png" not in set(obs["name"])
    assert np.linalg.norm(xyz[0] - X[0]) < 1e-6


def test_depth_agreement_and_completeness():
    cams = _cams()
    X = np.array([[0.0, 0.0, 2.0], [0.2, 0.1, 2.0]])
    cam = cams["1.png"]
    u, v, _ = cam.project(X)
    obs = {"name": np.array(["1.png", "1.png"]), "u": u, "v": v, "point": np.array([0, 1])}
    D = np.full((300, 400), 2.03, np.float32)               # 3 cm behind both points
    A = np.ones((300, 400), np.float32)
    A[int(v[1]), int(u[1])] = 0.0                           # second point not covered by the model
    r = depth_agreement(X, obs, {"1.png": cam}, {"1.png": D}, {"1.png": A})
    assert r["coverage"] == 0.5 and abs(r["median_abs_dz_cm"] - 3.0) < 1e-3
    assert r["agree@2cm"] == 0.0 and r["agree@5cm"] == 0.5
    c = completeness(X, X + np.array([0.0, 0.0, 0.03]))
    assert c["complete@2cm"] == 0.0 and c["complete@5cm"] == 1.0
