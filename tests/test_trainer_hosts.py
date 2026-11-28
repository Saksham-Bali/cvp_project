"""End-to-end CPU check of the trainer with each blur-aware host on a tiny synthetic scene (no dataset needed)."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cvp.gs_train as gt  # noqa: E402


class _Cam:
    def __init__(self, x):
        self.viewmat = np.eye(4, dtype=np.float32)
        self.viewmat[0, 3] = -x
        self.K = np.array([[50.0, 0, 24], [0, 50.0, 16], [0, 0, 1]], np.float32)
        self.center = np.array([x, 0, 0], np.float32)


class FakeScene:
    def __init__(self, data, scene, condition):
        rng = np.random.default_rng(0)
        self.splits = {"train": [f"{i:04d}.JPG" for i in range(4)], "test": ["0090.JPG"]}
        self.sfm_points = (rng.random((300, 3)) * [1.2, 0.8, 1.0] + [-0.6, -0.4, 1.5]).astype(np.float32)
        self.sfm_colors = (rng.random((300, 3)) * 255).astype(np.uint8)
        self._img = rng.random((32, 48, 3)).astype(np.float32)

    def load_image(self, name, kind, ds):
        return self._img

    def camera(self, name, ds):
        return _Cam(0.1 * (int(name[:4]) % 7))


@pytest.mark.parametrize("model", ["none", "psf", "traj"])
def test_trainer_runs_and_exports(tmp_path, monkeypatch, model):
    monkeypatch.setattr(gt, "Scene", FakeScene)
    cfg = gt.TrainConfig(out=str(tmp_path), tag=model, steps=12, device="cpu", eval_lpips=False, blur_model=model,
                         psf_size=7, traj_k=3, seed=1, flat_seed_dir=True, log_every=6)
    tr = gt.GSTrainer(cfg)
    tr.train()
    tr.export(tr.evaluate())
    d = os.path.join(str(tmp_path), "Ujikintoki", "motion_strong", model, "s0")
    m = json.load(open(os.path.join(d, "metrics.json")))
    assert (m["blur_host"] is None) == (model == "none")
    if model == "traj":
        assert len(m["blur_host"]["path_cm_per_view"]) == 4 and m["blur_host"]["path_cm_max"] > 0
    assert os.path.exists(os.path.join(d, "depth", "train", "0000.npz"))


def _trainer(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(gt, "Scene", FakeScene)
    base = dict(out=str(tmp_path), steps=20, device="cpu", eval_lpips=False, traj_k=3, seed=1,
                flat_seed_dir=True, log_every=10, save_depth=False)
    base.update(kw)
    return gt.GSTrainer(gt.TrainConfig(**base))


def test_track_dirs_point_to_the_previous_camera(tmp_path, monkeypatch):
    tr = _trainer(tmp_path, monkeypatch, tag="tr", blur_model="none")
    assert np.allclose(tr.track_dirs[1], [-1, 0, 0], atol=1e-6)      # cameras at x = 0.1*k: previous is at -x
    assert np.allclose(tr.track_dirs[0], [-1, 0, 0], atol=1e-6)      # first photo: flipped step to the next one
    assert np.allclose(tr.track_step_cm, 10.0, atol=1e-4)


def test_oracle_path_is_frozen_and_reported(tmp_path, monkeypatch):
    tr = _trainer(tmp_path, monkeypatch, tag="oracle", blur_model="traj", traj_init="track", traj_len_cm=6,
                  traj_freeze=True, traj_no_rot=True)
    before = [t.detach().clone() for t in tr.host.trans]
    assert torch.allclose(before[1], torch.tensor([-0.06, 0.0, 0.0]), atol=1e-6)
    tr.train()
    assert all(torch.equal(a, b.detach()) for a, b in zip(before, tr.host.trans))
    tr.export(tr.evaluate())
    m = json.load(open(os.path.join(str(tmp_path), "Ujikintoki", "motion_strong", "oracle", "s0", "metrics.json")))
    h = m["blur_host"]
    for k in ("track_step_cm_median", "cos_to_track_median", "along_track_cm_median", "trans_m_per_view"):
        assert k in h
    assert abs(h["cos_to_track_median"] - 1) < 1e-5 and abs(h["along_track_cm_median"] - 6) < 1e-3


@pytest.mark.parametrize("kw", [dict(traj_polyline=True, traj_init="track", traj_len_cm=15, traj_freeze=True,
                                     traj_no_rot=True),
                                dict(traj_mode="shared", traj_len_cm=1.0),
                                dict(traj_init="track", traj_lr_t=2e-3, traj_gamma=2.2)])
def test_new_traj_options_run(tmp_path, monkeypatch, kw):
    tr = _trainer(tmp_path, monkeypatch, tag="opt", blur_model="traj", steps=8, **kw)
    tr.train()
    h = tr._host_summary()
    if kw.get("traj_polyline"):                     # 15 cm over 10 cm steps: bends at the previous camera
        assert abs(h["polyline_arc_cm_median"] - 15) < 1e-3
    if kw.get("traj_mode") == "shared":
        assert "shared_len_cm" in h


def test_psf_center_penalty_runs(tmp_path, monkeypatch):
    tr = _trainer(tmp_path, monkeypatch, tag="psfc", blur_model="psf", psf_size=7, psf_center_lambda=0.01, steps=6)
    tr.train()
    assert "centroid_px" in tr._host_summary()


def test_auto_exposure_side_only_for_oracles(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        _trainer(tmp_path, monkeypatch, tag="traj", blur_model="traj", traj_track_sign="auto")
    tr = _trainer(tmp_path, monkeypatch, tag="traj_oracle6", blur_model="traj", traj_init="track", traj_len_cm=6,
                  traj_freeze=True, traj_no_rot=True, traj_polyline=True, traj_track_sign="auto")
    assert tr.track_sign in ("prev", "next") and tr.track_sign_check["views"] >= 1
    tr2 = _trainer(tmp_path, monkeypatch, tag="o_next", blur_model="traj", traj_init="track", traj_len_cm=6,
                   traj_freeze=True, traj_no_rot=True, traj_track_sign="next")
    assert torch.allclose(tr2.host.trans[1].detach(), torch.tensor([0.06, 0.0, 0.0]), atol=1e-6)   # towards photo 2
    assert tr2._host_summary()["track_sign"] == "next"


@pytest.mark.parametrize("dx,expect", [(5.0, "prev"), (-5.0, "next")])
def test_auto_exposure_side_on_shifted_pairs(tmp_path, monkeypatch, dx, expect):
    from scipy.ndimage import gaussian_filter, shift as nd_shift

    class Shifted(FakeScene):
        def __init__(self, *a):
            super().__init__(*a)
            self._img = gaussian_filter(self._img, (1.2, 1.2, 0))
            self._blur = nd_shift(self._img, (0, dx, 0), order=1, mode="nearest")

        def load_image(self, name, kind, ds):
            return self._blur if kind == "blurred" else self._img

    monkeypatch.setattr(gt, "Scene", Shifted)
    cfg = gt.TrainConfig(out=str(tmp_path), tag="traj_oracle", steps=2, device="cpu", eval_lpips=False, save_depth=False,
                         blur_model="traj", traj_init="track", traj_len_cm=40, traj_freeze=True, traj_no_rot=True,
                         traj_polyline=True, traj_track_sign="auto", traj_k=3)
    tr = gt.GSTrainer(cfg)
    assert tr.track_sign == expect


def test_psf_oracle_trains_frozen_and_needs_oracle_tag(tmp_path, monkeypatch):
    tr = _trainer(tmp_path, monkeypatch, tag="psf_oracle", blur_model="psf", psf_fixed_sigma=1.5)
    tr.train()
    tr.export(tr.evaluate())
    m = json.load(open(os.path.join(str(tmp_path), "Ujikintoki", "motion_strong", "psf_oracle", "s0", "metrics.json")))
    assert m["blur_host"]["fixed"] and abs(m["blur_host"]["sigma_px"] - 1.5) < 1e-9
    with pytest.raises(ValueError):
        _trainer(tmp_path, monkeypatch, tag="psf_not_tagged", blur_model="psf", psf_fixed_sigma=1.5)
