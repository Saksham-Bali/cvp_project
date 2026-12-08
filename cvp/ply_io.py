"""Load a trained Gaussian model from its PLY file and render colour and depth from any camera.

The PLY layout is the one written by `GSTrainer.save_ply` (and the reference 3DGS code): position, unused normal,
f_dc_0..2, f_rest_* in channel-major order, opacity (logit), scale_0..2 (log), rot_0..3 (w, x, y, z).
"""
from __future__ import annotations

import numpy as np
import torch
from plyfile import PlyData


def load_splats(path: str, device="cpu") -> dict:
    """Activated Gaussian parameters as float32 tensors on `device`.

    Returns means [N,3], quats [N,4] (as stored), scales [N,3] (exp applied), opacities [N] (sigmoid applied),
    colors [N,K,3] (SH coefficients, DC first) and sh_degree = sqrt(K) - 1."""
    v = PlyData.read(path)["vertex"]
    names = [p.name for p in v.properties]
    a = np.stack([np.asarray(v[n], np.float32) for n in names], 1)
    col = {n: i for i, n in enumerate(names)}

    def g(keys):
        return torch.from_numpy(np.ascontiguousarray(a[:, [col[k] for k in keys]]))

    n_rest = sum(n.startswith("f_rest_") for n in names)
    K = n_rest // 3 + 1
    sh0 = g(["f_dc_0", "f_dc_1", "f_dc_2"]).reshape(-1, 1, 3)
    rest = g([f"f_rest_{i}" for i in range(n_rest)]).reshape(-1, 3, K - 1).transpose(1, 2)
    out = {"means": g(["x", "y", "z"]),
           "quats": g(["rot_0", "rot_1", "rot_2", "rot_3"]),
           "scales": torch.exp(g(["scale_0", "scale_1", "scale_2"])),
           "opacities": torch.sigmoid(g(["opacity"])[:, 0]),
           "colors": torch.cat([sh0, rest], 1)}
    out = {k: t.to(device=device, dtype=torch.float32).contiguous() for k, t in out.items()}
    out["sh_degree"] = int(round(np.sqrt(K))) - 1
    return out


def render(splats: dict, viewmat, K, W: int, H: int, rgb: bool = True):
    """Render one camera. viewmat: 4x4 world-to-camera, K: 3x3 (numpy or torch).

    Returns (rgb [H,W,3] or None, depth [H,W], depth std [H,W], alpha [H,W]); depth is the alpha-normalised
    expected z, as in `GSTrainer.render_depth_stats`."""
    dev = splats["means"].device
    if dev.type == "cpu":          # reference implementation, small images only (tests, smoke runs)
        from .gs_cpu import cpu_rasterization as rasterization
    else:
        from gsplat import rasterization
    V = torch.as_tensor(np.asarray(viewmat, np.float32), device=dev)[None]
    Ks = torch.as_tensor(np.asarray(K, np.float32), device=dev)[None]
    common = dict(means=splats["means"], quats=splats["quats"], scales=splats["scales"],
                  opacities=splats["opacities"], viewmats=V, Ks=Ks, width=int(W), height=int(H), packed=False)
    img = None
    with torch.no_grad():
        if rgb:
            out, _, _ = rasterization(colors=splats["colors"], sh_degree=splats["sh_degree"], **common)
            img = out[0].clamp(0, 1)
        z = (splats["means"] @ V[0, :3, :3].T + V[0, :3, 3])[:, 2]
        out, alpha, _ = rasterization(colors=torch.stack([z, z * z], -1), sh_degree=None, **common)
        a = alpha[0, ..., 0].clamp_min(1e-6)
        ez = out[0, ..., 0] / a
        ez2 = out[0, ..., 1] / a
        std = torch.sqrt(torch.clamp(ez2 - ez * ez, min=0))
    return img, ez, std, alpha[0, ..., 0]
