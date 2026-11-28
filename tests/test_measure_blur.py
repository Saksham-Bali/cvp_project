"""The blur-measurement diagnostic finds a known Gaussian blur and fits the thin-lens law (no dataset needed)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import measure_blur as mb  # noqa: E402


class _Sc:
    def __init__(self, sigma):
        rng = np.random.default_rng(0)
        self.S = mb.gblur(rng.random((192, 288, 3)).astype(np.float32), 1.0)
        self.B = np.stack([mb.gblur(self.S[..., c].copy(), sigma) for c in range(3)], -1)

    def load_image(self, name, kind):
        return self.S if kind == "sharp" else self.B

    def gt_depth(self, name):
        return np.full((192, 288), 1.5, np.float32)


def test_finds_a_known_blur():
    rows = mb.measure_view(_Sc(3.0), "0001.JPG")
    assert len(rows) == 6 and all(r["sigma_px"] == 3.0 for r in rows)


def test_lens_fit_recovers_A_and_focus():
    z = np.linspace(0.3, 3.0, 200)
    s = 4.0 * np.abs(1 / z - 1 / 0.8)
    f = mb.fit(z, s)
    assert abs(f["z_f"] - 0.8) < 0.02 and abs(f["A"] - 4.0) < 0.1 and f["lens_rms"] < f["const_rms"]
