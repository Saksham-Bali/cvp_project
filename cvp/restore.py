"""2D restoration of blurred photos before 3D reconstruction (the deblur-then-reconstruct baseline).

* Restormer (Zamir et al., CVPR 2022) with its released weights: motion_deblurring.pth (GoPro) for camera-motion blur,
  single_image_defocus_deblurring.pth (DPDD) for defocus blur. The architecture file is taken from a checkout of the
  official repository (https://github.com/swz30/Restormer), so it is not copied here.
* Richardson-Lucy deconvolution with a known Gaussian kernel (classical, non-learned).

Large photos are processed in overlapping tiles; only the centre of each tile is kept, so no output pixel comes from
near a tile border.
"""
from __future__ import annotations

import math
import os
from runpy import run_path

import numpy as np
import torch
import torch.nn.functional as F

RESTORMER_ARGS = dict(inp_channels=3, out_channels=3, dim=48, num_blocks=[4, 6, 6, 8], num_refinement_blocks=4,
                      heads=[1, 2, 4, 8], ffn_expansion_factor=2.66, bias=False, LayerNorm_type="WithBias",
                      dual_pixel_task=False)
RESTORMER_WEIGHTS = {"motion": "motion_deblurring.pth", "defocus": "single_image_defocus_deblurring.pth"}


def restormer_task(condition: str) -> str:
    """Which released Restormer model fits a blur condition (motion_* -> motion, defocus_* -> defocus)."""
    if condition.startswith("motion") or condition.startswith("free"):
        return "motion"
    if condition.startswith("defocus"):
        return "defocus"
    raise ValueError(f"no Restormer model for condition {condition!r}")


def load_restormer(repo_dir: str, weights: str, device: str = "cuda"):
    arch = os.path.join(repo_dir, "basicsr", "models", "archs", "restormer_arch.py")
    net = run_path(arch)["Restormer"](**RESTORMER_ARGS)
    try:
        ck = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001  (checkpoints saved with extra pickled objects)
        ck = torch.load(weights, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["params"])
    return net.eval().to(device)


@torch.no_grad()
def tiled_inference(net, x: torch.Tensor, tile: int = 512, overlap: int = 64) -> torch.Tensor:
    """x [1,3,H,W] in [0,1] -> restored [1,3,H,W]. Reflect-pad by overlap//2 (and to a multiple of 8), run tiles with
    stride tile-overlap and keep only each tile's centre (margin overlap//2). tile <= 0: the whole image at once."""
    _, _, h0, w0 = x.shape
    m = overlap // 2 if tile > 0 else 0
    x = F.pad(x, (m, m, m, m), mode="reflect") if m else x
    h1, w1 = x.shape[-2:]
    H, W = ((h1 + 7) // 8) * 8, ((w1 + 7) // 8) * 8
    x = F.pad(x, (0, W - w1, 0, H - h1), mode="reflect")
    if tile <= 0:
        return net(x)[..., :h0, :w0].clamp(0, 1)
    t = min(tile, H, W)
    assert t % 8 == 0, "tile must be a multiple of 8"
    stride = t - overlap
    hs = list(range(0, H - t, stride)) + [H - t]
    ws = list(range(0, W - t, stride)) + [W - t]
    E = torch.zeros_like(x)
    Wt = torch.zeros_like(x[:, :1])
    for i in hs:
        for j in ws:
            y = net(x[..., i:i + t, j:j + t])
            E[..., i + m:i + t - m, j + m:j + t - m] += y[..., m:t - m, m:t - m]
            Wt[..., i + m:i + t - m, j + m:j + t - m] += 1
    assert bool((Wt[..., m:m + h0, m:m + w0] > 0).all()), "tiling left a gap"
    return (E / Wt.clamp_min(1))[..., m:m + h0, m:m + w0].clamp(0, 1)


def restore_uint8(net, img: np.ndarray, device: str = "cuda", tile: int = 512, overlap: int = 64) -> np.ndarray:
    """HxWx3 uint8 RGB -> restored HxWx3 uint8 RGB. tile <= 0 tries the whole image and falls back to tiles."""
    x = torch.from_numpy(img).float().div(255).permute(2, 0, 1)[None].to(device)
    if tile <= 0:
        try:
            y = tiled_inference(net, x, 0)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            y = tiled_inference(net, x, 512, overlap)
    else:
        y = tiled_inference(net, x, tile, overlap)
    return (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def gaussian_otf(h: int, w: int, sigma: float, device="cpu") -> torch.Tensor:
    """Fourier transform (rfft2 layout) of a unit-sum Gaussian of the given sigma (px)."""
    fy = torch.fft.fftfreq(h, device=device)[:, None]
    fx = torch.fft.rfftfreq(w, device=device)[None, :]
    return torch.exp(-2 * math.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))


@torch.no_grad()
def richardson_lucy_gaussian(img: torch.Tensor, sigma: float, iters: int, eps: float = 1e-4) -> torch.Tensor:
    """img [H,W,3] float in [0,1] (blurred by a Gaussian of the given sigma) -> deconvolved [H,W,3]."""
    p = int(math.ceil(4 * sigma))
    b = F.pad(img.permute(2, 0, 1)[None], (p, p, p, p), mode="reflect")[0]
    otf = gaussian_otf(b.shape[1], b.shape[2], sigma, b.device)

    def conv(y):
        return torch.fft.irfft2(torch.fft.rfft2(y) * otf, s=y.shape[-2:])

    u = b.clone()
    for _ in range(iters):
        u = (u * conv(b / conv(u).clamp_min(eps))).clamp(0, 1.5)      # the Gaussian is symmetric: K^T = K
    return u[:, p:-p, p:-p].permute(1, 2, 0).clamp(0, 1)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR (dB) of two images in [0,1]."""
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return 10 * math.log10(1.0 / max(mse, 1e-12))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM of two HxWx3 images in [0,1] (same window as the trainer's loss)."""
    from .gs_train import ssim as _ssim
    return float(_ssim(torch.from_numpy(np.ascontiguousarray(a, np.float32)),
                       torch.from_numpy(np.ascontiguousarray(b, np.float32))))
