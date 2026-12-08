"""CPU tests for the blur-aware hosts (python -m pytest tests -q). Needs torch + gsplat (CPU is enough)."""
import os

import numpy as np
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cvp.blur_host import PSFHost, TrajectoryHost  # noqa: E402
from cvp.gs_cpu import cpu_rasterization  # noqa: E402


def test_psf_starts_normalised_and_recovers_a_known_blur():
    torch.manual_seed(0)
    sharp = torch.rand(48, 64, 3)
    true = PSFHost(size=9)
    with torch.no_grad():                                   # a horizontal 5 px box blur
        true.logits.fill_(-20.0)
        true.logits[4, 2:7] = 0.0
    target = true.apply(sharp).detach()
    h = PSFHost(size=9, lr=5e-2)
    assert abs(h.kernel().sum().item() - 1) < 1e-5
    for _ in range(600):
        loss = (h.apply(sharp) - target).abs().mean()
        loss.backward()
        h.step()
    assert loss.item() < 2e-3
    assert h.kernel()[4, 2:7].sum().item() > 0.9
    s = h.summary()
    assert abs(s["centroid_px"][0]) < 0.2 and abs(s["centroid_px"][1]) < 0.2


def _scene(n=60, seed=0):
    g = torch.Generator().manual_seed(seed)
    means = torch.rand(n, 3, generator=g) * torch.tensor([1.6, 1.0, 1.0]) + torch.tensor([-0.8, -0.5, 1.5])
    quats = torch.nn.functional.normalize(torch.randn(n, 4, generator=g), dim=-1)
    scales = torch.full((n, 3), 0.06)
    opac = torch.full((n,), 0.8)
    cols = torch.rand(n, 3, generator=g)
    K = torch.tensor([[60.0, 0, 32], [0, 60.0, 24], [0, 0, 1]])[None]
    return means, quats, scales, opac, cols, K


def test_trajectory_zero_is_the_given_pose_and_path_scales_with_s():
    h = TrajectoryHost(2, k=4, jitter=False)
    V = torch.eye(4)
    V[:3, 3] = torch.tensor([0.1, -0.2, 0.3])
    assert torch.allclose(h.viewmats(V, 0), V.expand(4, 4, 4), atol=1e-6)
    with torch.no_grad():
        h.trans[1].copy_(torch.tensor([0.06, 0.0, 0.0]))
    s = torch.tensor([0.0, 0.5, 1.0])
    Vk = h.viewmats(V, 1, s)
    centres = -(Vk[:, :3, :3].transpose(1, 2) @ Vk[:, :3, 3:]).squeeze(-1)
    c0 = -(V[:3, :3].T @ V[:3, 3])
    assert torch.allclose(centres - c0, s[:, None] * torch.tensor([0.06, 0.0, 0.0]), atol=1e-6)


def test_trajectory_recovers_a_known_exposure_path():
    """Scene fixed and known; the 'blurred photo' is the average along a 6 cm path. Only the host is trained."""
    means, quats, scales, opac, cols, K = _scene()
    V = torch.eye(4)
    true = TrajectoryHost(1, k=16, jitter=False)
    with torch.no_grad():
        true.trans[0].copy_(torch.tensor([0.06, 0.0, 0.0]))

    def blurred(host):
        Vk = host.viewmats(V, 0)
        img, _, _ = cpu_rasterization(means, quats, scales, opac, cols, Vk, K.expand(len(Vk), -1, -1), 64, 48)
        return img.mean(0)

    target = blurred(true).detach()
    torch.manual_seed(1)
    h = TrajectoryHost(1, k=6, lr_t=2e-3)
    first = None
    for _ in range(250):
        loss = (blurred(h) - target).abs().mean()
        first = first if first is not None else loss.item()
        loss.backward()
        h.step(0)
    t = h.trans[0].detach()
    assert loss.item() < 0.4 * first
    assert abs(t[0].item() - 0.06) < 0.015 and t[1:].abs().max().item() < 0.015
    assert 4.0 < h.summary()["path_cm_mean"] < 8.0


# ---------------------------------------------------------------- round 2: oracle path, shared length, colour space, kernel centre
def _centre(Vk):
    return -(Vk[:, :3, :3].transpose(1, 2) @ Vk[:, :3, 3:]).squeeze(-1)


def test_init_trans_puts_the_path_end_at_C_plus_init():
    V = torch.eye(4)
    V[:3, :3] = _so3(torch.tensor([0.1, -0.2, 0.3]))
    V[:3, 3] = torch.tensor([0.1, -0.2, 0.3])
    init = torch.tensor([[0.02, -0.01, 0.05], [0.0, 0.0, 0.0]])
    h = TrajectoryHost(2, k=4, init_trans=init, freeze=True, no_rot=True)
    c0 = -(V[:3, :3].T @ V[:3, 3])
    assert torch.allclose(_centre(h.viewmats(V, 0, torch.tensor([1.0])))[0], c0 + init[0], atol=1e-6)
    assert not any(p.requires_grad for p in h.trans + h.rot)


def _so3(w):
    from cvp.blur_host import _so3_exp
    return _so3_exp(w)


def test_polyline_walks_back_by_arc_length():
    from cvp.blur_host import track_polyline
    C = {"0000.JPG": [0.0, 0, 0], "0001.JPG": [0.03, 0, 0], "0002.JPG": [0.03, 0.04, 0], "0003.JPG": [0.03, 0.05, 0]}
    f = lambda n: np.array(C[n])  # noqa: E731
    P = track_polyline(list(C), f, "0002.JPG", 0.06)       # back 4 cm to 0001, then 2 cm towards 0000
    assert np.allclose(P[-1], [-0.02, -0.04, 0], atol=1e-6)
    h = TrajectoryHost(1, k=3, polyline=[P], freeze=True, no_rot=True)
    off = h._offsets(0, torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(off[1], torch.tensor([0.0, -0.03, 0.0]), atol=1e-6)
    assert torch.allclose(off[2], torch.tensor([-0.02, -0.04, 0.0]), atol=1e-6)
    # one long step: polyline = straight line of the requested length
    P1 = track_polyline(list(C), f, "0001.JPG", 0.01)
    assert np.allclose(P1[-1], [-0.01, 0, 0], atol=1e-6)


def test_camera_track_first_photo_uses_the_flipped_next_step():
    from cvp.blur_host import camera_track
    C = {"0000.JPG": [0.0, 0, 0], "0001.JPG": [0.1, 0, 0], "0002.JPG": [0.1, 0.2, 0]}
    d, step = camera_track(list(C), lambda n: np.array(C[n]), ["0000.JPG", "0002.JPG"])
    assert np.allclose(d, [[-1, 0, 0], [0, -1, 0]], atol=1e-6) and np.allclose(step, [10, 20], atol=1e-4)


def test_shared_mode_recovers_a_6cm_path_along_the_track():
    """One shared length along a known track direction; scene fixed and known; only the host is trained.
    The expected loss is minimal at the true 6 cm; 250 Adam steps from 1 cm must reach the 4.5-7.5 cm band
    (on this tiny 64x48 scene the optimiser stalls near 5.0-5.3 cm, the loss there is already ~0.003)."""
    means, quats, scales, opac, cols, K = _scene()
    V = torch.eye(4)
    true = TrajectoryHost(1, k=16, jitter=False)
    with torch.no_grad():
        true.trans[0].copy_(torch.tensor([0.06, 0.0, 0.0]))

    def blurred(host):
        Vk = host.viewmats(V, 0)
        img, _, _ = cpu_rasterization(means, quats, scales, opac, cols, Vk, K.expand(len(Vk), -1, -1), 64, 48)
        return img.mean(0)

    target = blurred(true).detach()
    with torch.no_grad():                               # the model's loss is minimal at the true length
        losses = [(blurred(TrajectoryHost(1, k=6, jitter=False, mode="shared", track_dirs=np.array([[1.0, 0, 0]]),
                                          init_len_m=L / 100, no_resid=True)) - target).abs().mean().item()
                  for L in (4.0, 5.0, 6.0, 7.0, 8.0)]
    assert int(np.argmin(losses)) == 2
    torch.manual_seed(1)
    h = TrajectoryHost(1, k=6, mode="shared", track_dirs=np.array([[1.0, 0, 0]]), init_len_m=0.01)
    assert h.log_len.requires_grad
    for it in range(250):
        loss = (blurred(h) - target).abs().mean()
        loss.backward()
        if it == 0:
            assert h.log_len.grad is not None and h.log_len.grad.abs().item() > 0
        h.step(0)
    along = float(h.trans_per_view()[0][0]) * 100
    assert 4.5 < along < 7.5 and h.summary()["shared_len_cm"] > 3.5


def test_gamma_one_is_the_plain_mean_and_gamma_22_is_a_mean():
    from cvp.blur_host import average_renders
    torch.manual_seed(0)
    x = torch.rand(5, 8, 9, 3)
    assert torch.equal(average_renders(x, 1.0), x.mean(0))
    y = average_renders(x, 2.2)
    assert (y <= x.max(0).values + 1e-6).all() and (y >= x.min(0).values - 1e-6).all()
    assert (y >= x.mean(0) - 1e-6).all()            # power mean with g > 1 is >= arithmetic mean


def test_psf_centroid_matches_summary_and_penalty_recentres():
    h = PSFHost(size=9, lr=5e-2)
    with torch.no_grad():
        h.logits[4, 6] += 3.0                         # push mass to the right
    c = h.centroid()
    s = h.summary()["centroid_px"]
    assert abs(c[0].item() - s[0]) < 1e-5 and abs(c[1].item() - s[1]) < 1e-5 and c[0].item() > 0.5
    for _ in range(100):
        (h.centroid() ** 2).sum().backward()
        h.step()
    assert h.centroid().abs().max().item() < 0.1


def test_exposure_side_check_finds_the_previous_photo():
    from scipy.ndimage import gaussian_filter, shift as nd_shift
    from cvp.blur_host import exposure_side_check
    rng = np.random.default_rng(0)
    S = gaussian_filter(rng.random((64, 96)).astype(np.float32), 1.5)
    K = np.array([[100.0, 0, 48], [0, 100.0, 32], [0, 0, 1]])
    pts = np.c_[rng.uniform(-0.8, 0.8, 500), rng.uniform(-0.5, 0.5, 500), np.full(500, 2.0)]
    B = nd_shift(S, (0, 5.0), order=1, mode="nearest")          # camera at -10 cm in the middle of the exposure
    ep, en, e0, f = exposure_side_check(S, B, np.eye(3), np.zeros(3), K, pts, np.array([-0.1, 0, 0]), np.array([0.1, 0, 0]))
    assert ep < 0.2 * en and ep < 0.2 * e0 and abs(f[0] - 5.0) < 1e-6
    ep2, en2, _, _ = exposure_side_check(S, B, np.eye(3), np.zeros(3), K, pts, np.array([0.1, 0, 0]), np.array([-0.1, 0, 0]))
    assert en2 < ep2


def test_polyline_with_rotation_reaches_the_previous_camera_pose():
    from cvp.blur_host import _rotvec_exp, track_polyline
    RA = _rotvec_exp([0.02, 0.1, -0.03])
    RB = _rotvec_exp([0.0, 0.0, 0.0])
    C = {"0000.JPG": np.array([0.0, 0, 0]), "0001.JPG": np.array([0.05, 0.01, 0])}
    R = {"0000.JPG": RA, "0001.JPG": RB}
    L = float(np.linalg.norm(C["0001.JPG"] - C["0000.JPG"]))
    P, W = track_polyline(list(C), C.get, "0001.JPG", L, rot_fn=R.get)
    h = TrajectoryHost(1, k=3, polyline=[P], polyline_rot=[W], freeze=True, no_rot=True)
    VB = torch.eye(4, dtype=torch.float32)
    VB[:3, :3] = torch.tensor(RB, dtype=torch.float32)
    VB[:3, 3] = -VB[:3, :3] @ torch.tensor(C["0001.JPG"], dtype=torch.float32)
    VA = torch.eye(4, dtype=torch.float32)
    VA[:3, :3] = torch.tensor(RA, dtype=torch.float32)
    VA[:3, 3] = -VA[:3, :3] @ torch.tensor(C["0000.JPG"], dtype=torch.float32)
    Vk = h.viewmats(VB, 0, torch.tensor([0.0, 1.0]))
    assert torch.allclose(Vk[0], VB, atol=1e-6) and torch.allclose(Vk[1], VA, atol=1e-5)
    assert abs(h.summary()["polyline_rot_deg_median"] - np.degrees(np.linalg.norm([0.02, 0.1, -0.03]))) < 1e-3


# ---------------------------------------------------------------- defocus oracle (frozen kernel) and kernel start width
def test_fixed_psf_matches_2d_convolution():
    import torch.nn.functional as F
    from cvp.blur_host import FixedGaussianPSF
    torch.manual_seed(0)
    img = torch.rand(40, 56, 3)
    h = FixedGaussianPSF(2.5)
    k = h.kernel()
    p = k.shape[0] // 2
    x = F.pad(img.permute(2, 0, 1)[None], (p, p, p, p), mode="replicate")
    ref = F.conv2d(x, k[None, None].expand(3, 1, -1, -1), groups=3)[0].permute(1, 2, 0)
    assert torch.allclose(h.apply(img), ref, atol=1e-5)
    assert abs(float(k.sum()) - 1.0) < 1e-5


def test_fixed_psf_has_no_trainable_parameters_and_reports_sigma():
    from cvp.blur_host import FixedGaussianPSF
    h = FixedGaussianPSF(7.12)
    assert not h.g.requires_grad
    s = h.summary()
    assert s["model"] == "psf" and s["fixed"] and abs(s["sigma_px"] - 7.12) < 1e-9 and s["size"] == 2 * 22 + 1


def test_learned_psf_default_start_is_unchanged():
    a = PSFHost(size=9)
    b = PSFHost(size=9, init_sigma=1.0)
    assert torch.equal(a.kernel(), b.kernel())
    c = PSFHost(size=49, init_sigma=4.0)
    assert float(c.summary()["rms_radius_px"]) > 4.0
