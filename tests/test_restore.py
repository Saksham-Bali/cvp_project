import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cvp.gs_train as gt  # noqa: E402
from cvp.blur_host import TrajectoryHost  # noqa: E402
from cvp.data import restored_path  # noqa: E402
from cvp.restore import psnr, restormer_task, richardson_lucy_gaussian, tiled_inference  # noqa: E402


def smooth_image(h=96, w=128, seed=0, channels=3):
    rng = np.random.default_rng(seed)
    x = rng.random((h // 8, w // 8, channels)).astype(np.float32)
    x = cv2.GaussianBlur(cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)
    x = (x - x.min()) / (x.max() - x.min())
    return x.reshape(h, w, channels) if channels > 1 else x.reshape(h, w)


# ----------------------------------------------------------------------------- restoration
def test_restormer_task_by_condition():
    assert restormer_task("motion_strong") == "motion"
    assert restormer_task("motion_real") == "motion"
    assert restormer_task("free_real") == "motion"
    assert restormer_task("defocus_strong") == "defocus"
    assert restormer_task("defocus_real") == "defocus"


def test_richardson_lucy_recovers_known_gaussian_blur():
    rng = np.random.default_rng(1)
    sharp = np.zeros((128, 128, 3), np.float32)
    for _ in range(40):
        x, y = rng.integers(8, 120, 2)
        sharp[y - 4:y + 4, x - 4:x + 4] = rng.random(3)
    sharp = cv2.GaussianBlur(sharp, (0, 0), 0.7) * 0.8 + 0.1
    blurred = cv2.GaussianBlur(sharp, (0, 0), 3.0, borderType=cv2.BORDER_REFLECT)
    out = richardson_lucy_gaussian(torch.from_numpy(blurred), 3.0, 30).numpy()
    c = slice(12, -12)
    gain = psnr(out[c, c], sharp[c, c]) - psnr(blurred[c, c], sharp[c, c])
    assert gain > 3.0


def test_tiled_inference_is_exact_for_a_local_operator():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 5, padding=2), torch.nn.ReLU(), torch.nn.Conv2d(8, 3, 5, padding=2),
                              torch.nn.Sigmoid())          # receptive field radius 4 px
    x = torch.rand(1, 3, 150, 230)
    with torch.no_grad():
        full = tiled_inference(net, x, tile=0)
        tiled = tiled_inference(net, x, tile=64, overlap=16)
    assert tiled.shape == full.shape == x.shape
    c = (..., slice(4, -4), slice(4, -4))            # the image border depends on the padding, not on the tiling
    assert torch.allclose(tiled[c], full[c], atol=1e-6)


def test_restored_photos_are_read_by_the_trainer(tmp_path, monkeypatch):
    from test_trainer_hosts import FakeScene

    seen = []

    class Recording(FakeScene):
        def load_image(self, name, kind, ds):
            seen.append(kind)
            return self._img

    monkeypatch.setattr(gt, "Scene", Recording)
    cfg = gt.TrainConfig(out=str(tmp_path), tag="r", steps=2, device="cpu", eval_lpips=False, blur_model="none",
                         seed=1, flat_seed_dir=True, log_every=1, save_depth=False, images="restored:restormer")
    gt.GSTrainer(cfg)
    assert seen[:4] == ["restored:restormer"] * 4
    assert restored_path("D", "rl", "defocus_strong", "Lab", "0001.JPG") == os.path.join(
        "D", "restored", "rl", "defocus_strong", "Lab", "0001.JPG")


def test_mid_anchor_centres_the_exposure_path_on_the_pose():
    def centres(anchor):
        h = TrajectoryHost(1, k=4, jitter=False, init_trans=[[0.04, 0.0, 0.0]], anchor=anchor)
        V = h.viewmats(torch.eye(4), 0).detach()
        return sorted(float(-(T[:3, :3].T @ T[:3, 3])[0]) for T in V), h
    xe, _ = centres("end")
    xm, hm = centres("mid")
    assert np.allclose(xm, [-0.015, -0.005, 0.005, 0.015], atol=1e-6)
    assert np.allclose(np.array(xe) - np.array(xm), 0.02, atol=1e-6)
    assert hm.summary()["anchor"] == "mid"


# ----------------------------------------------------------------------------- PLY
def test_ply_round_trip(tmp_path, monkeypatch):
    from test_trainer_hosts import FakeScene
    from cvp.ply_io import load_splats

    monkeypatch.setattr(gt, "Scene", FakeScene)
    cfg = gt.TrainConfig(out=str(tmp_path), tag="p", steps=2, device="cpu", eval_lpips=False, blur_model="none",
                         seed=1, flat_seed_dir=True, log_every=1, save_depth=False)
    tr = gt.GSTrainer(cfg)
    tr.train()
    path = os.path.join(str(tmp_path), "model.ply")
    tr.save_ply(path)
    sp = load_splats(path, "cpu")
    ref = {k: v.detach().cpu() for k, v in tr.splats.items()}
    assert torch.allclose(sp["means"], ref["means"])
    assert torch.allclose(sp["quats"], ref["quats"])
    assert torch.allclose(sp["scales"], torch.exp(ref["scales"]), rtol=1e-5)
    assert torch.allclose(sp["opacities"], torch.sigmoid(ref["opacities"]), atol=1e-6)
    assert torch.allclose(sp["colors"], torch.cat([ref["sh0"], ref["shN"]], 1))
    assert sp["sh_degree"] == int(round(np.sqrt(sp["colors"].shape[1]))) - 1














