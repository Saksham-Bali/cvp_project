"""Blur-aware hosts: model how the blurred photo was formed, so the Gaussians can stay sharp.

Training then compares  blur_model(sharp renders)  with the blurred input; evaluation and the geometry
export always use the plain sharp render at the given pose.

* PSFHost (defocus): one learned, normalised 2D kernel per scene; the sharp render is convolved with it.
  RealX3D's defocus circle of confusion is nearly constant over a scene, so a global kernel is a fair model.
* TrajectoryHost (camera-motion blur): the blurred photo is the average of sharp views along a short camera
  path (Lee & Lee, CVPR 2013; BAD-Gaussians, ECCV 2024). RealX3D gives the pose at the END of the exposure,
  so per view we learn where the exposure STARTED (a small translation + rotation, 6 numbers) and average
  K renders along the straight path between the two. s = 0 is always the given pose, so the reconstruction
  stays in the laser frame. Motion blur length depends on depth (b = f L / Z), which a 2D kernel cannot model
  and this does.
"""
from __future__ import annotations

import os
from typing import List

import numpy as np
import torch
import torch.nn.functional as F


class PSFHost:
    def __init__(self, size: int = 21, device="cpu", lr: float = 2e-2, init_sigma: float = 1.0):
        assert size % 2 == 1
        r = torch.arange(size, dtype=torch.float32) - size // 2
        rr = r[:, None] ** 2 + r[None, :] ** 2
        # start as a narrow Gaussian (a delta start leaves the softmax saturated: almost no gradient)
        self.logits = torch.nn.Parameter((-rr / (2 * init_sigma ** 2)).to(device))
        self.opt = torch.optim.Adam([self.logits], lr=lr)

    def kernel(self) -> torch.Tensor:
        return torch.softmax(self.logits.flatten(), 0).reshape(self.logits.shape)

    def apply(self, img: torch.Tensor) -> torch.Tensor:
        """img [H,W,3] -> blurred [H,W,3]."""
        k = self.kernel()
        p = k.shape[0] // 2
        x = F.pad(img.permute(2, 0, 1)[None], (p, p, p, p), mode="replicate")
        return F.conv2d(x, k[None, None].expand(3, 1, -1, -1), groups=3)[0].permute(1, 2, 0)

    def centroid(self) -> torch.Tensor:
        """Kernel centre of mass (cx, cy) in px, differentiable. A drifting centre shifts every sharp render
        against the given poses, so --psf-center-lambda penalises cx^2 + cy^2."""
        k = self.kernel()
        r = torch.arange(k.shape[0], dtype=k.dtype, device=k.device) - k.shape[0] // 2
        return torch.stack([(k.sum(0) * r).sum(), (k.sum(1) * r).sum()])

    def step(self):
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

    def summary(self) -> dict:
        k = self.kernel().detach().cpu().numpy()
        n = k.shape[0]
        yy, xx = np.mgrid[0:n, 0:n] - n // 2
        cx, cy = float((k * xx).sum()), float((k * yy).sum())
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        edge = float(k[0].sum() + k[-1].sum() + k[1:-1, 0].sum() + k[1:-1, -1].sum())
        return {"model": "psf", "size": n, "center_weight": float(k[n // 2, n // 2]),
                "centroid_px": [cx, cy],                       # should stay near 0 (else renders shift)
                "rms_radius_px": float(np.sqrt((k * r ** 2).sum())),
                "edge_mass": edge,                             # large = kernel too small for the blur
                "kernel": k.round(5).tolist()}


class FixedGaussianPSF:
    """ORACLE defocus host: a FROZEN Gaussian kernel of a given sigma (px, data_4 resolution), e.g. the blur measured
    from the sharp/blurred pairs (scripts/measure_blur.py). Separable (two 1-D convolutions, replicate padding),
    no trainable parameters. Same interface as PSFHost (apply / centroid / step / summary)."""

    def __init__(self, sigma: float, device="cpu"):
        assert sigma > 0, "sigma must be > 0"
        self.sigma = float(sigma)
        self.r = int(np.ceil(3 * self.sigma))
        x = torch.arange(-self.r, self.r + 1, dtype=torch.float32, device=device)
        g = torch.exp(-x ** 2 / (2 * self.sigma ** 2))
        self.g = g / g.sum()

    def kernel(self) -> torch.Tensor:
        return self.g[:, None] * self.g[None, :]

    def apply(self, img: torch.Tensor) -> torch.Tensor:
        """img [H,W,3] -> blurred [H,W,3]."""
        r, g = self.r, self.g
        x = img.permute(2, 0, 1)[None]
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), g.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), g.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
        return x[0].permute(1, 2, 0)

    def centroid(self) -> torch.Tensor:
        return torch.zeros(2, device=self.g.device)

    def step(self):
        pass

    def summary(self) -> dict:
        return {"model": "psf", "fixed": True, "sigma_px": self.sigma, "size": 2 * self.r + 1,
                "rms_radius_px": float(np.sqrt(2.0) * self.sigma), "centroid_px": [0.0, 0.0]}


def _so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula, w [3] axis-angle -> R [3,3]; safe at w = 0 (also for gradients)."""
    th2 = (w * w).sum()
    th = torch.sqrt(th2 + 1e-12)
    a = torch.sin(th) / th
    b = (1 - torch.cos(th)) / (th2 + 1e-12)
    z = torch.zeros((), dtype=w.dtype, device=w.device)
    Kx = torch.stack([torch.stack([z, -w[2], w[1]]),
                      torch.stack([w[2], z, -w[0]]),
                      torch.stack([-w[1], w[0], z])])
    return torch.eye(3, dtype=w.dtype, device=w.device) + a * Kx + b * (Kx @ Kx)


class TrajectoryHost:
    """Exposure path per training view.

    mode "free"   (default, = v1): per view a translation t_i (3) and rotation w_i (3), each with its own Adam.
    mode "shared":          t_i = exp(log_len) * track_dir_i + resid_i. One scalar path length for the whole
                  scene (one shutter time, one dolly speed), updated on EVERY step; small per-view residuals.
    Options (all default to v1 behaviour):
      init_trans [n,3]  start the path here instead of at zero (e.g. along the camera track)
      freeze            path is fixed (oracle runs): no parameter is trained
      no_rot            rotation fixed at 0
      polyline          list of [m_i,3] tensors: per view the exposure path as camera-centre OFFSETS from the
                        given centre (first point 0), walked by arc length (oracle only; overrides trans).
      anchor            "end": the given pose is one end of the exposure (RealX3D gives the end);
                        "mid": the given pose is the middle (poses estimated by SfM on the blurred photos).
                        The path length (|translation|) is the full length in both cases.
    """

    def __init__(self, n_views: int, k: int = 6, device="cpu", lr_t: float = 5e-4, lr_r: float = 1e-4,
                 jitter: bool = True, init_trans=None, freeze: bool = False, no_rot: bool = False,
                 polyline=None, mode: str = "free", track_dirs=None, init_len_m: float = 0.01,
                 lr_len: float = 2e-2, lr_resid: float = 1e-4, no_resid: bool = False, polyline_rot=None,
                 anchor: str = "end"):
        assert mode in ("free", "shared")
        assert anchor in ("end", "mid")
        assert not (anchor == "mid" and polyline is not None), "a centred path is a straight path"
        self.anchor = anchor
        self.k, self.jitter, self.dev = k, jitter, device
        self.mode, self.freeze, self.no_rot = mode, freeze, no_rot
        self.polyline = None
        self.polyline_rot = None if polyline_rot is None else \
            [torch.as_tensor(w, dtype=torch.float32, device=device) for w in polyline_rot]
        if polyline is not None:
            self.polyline = [torch.as_tensor(p, dtype=torch.float32, device=device) for p in polyline]
            init_trans = torch.stack([p[-1] for p in self.polyline])
        train_t = not freeze and mode == "free"
        train_r = not freeze and not no_rot
        z3 = lambda: torch.zeros(3, device=device)  # noqa: E731
        self.trans: List[torch.nn.Parameter] = [torch.nn.Parameter(z3(), requires_grad=train_t) for _ in range(n_views)]
        self.rot: List[torch.nn.Parameter] = [torch.nn.Parameter(z3(), requires_grad=train_r) for _ in range(n_views)]
        if init_trans is not None and mode == "free":
            init_trans = torch.as_tensor(init_trans, dtype=torch.float32)
            with torch.no_grad():
                for i in range(n_views):
                    self.trans[i].copy_(init_trans[i].to(device))
        self.log_len = None
        self.shared_opt = None
        if mode == "shared":
            assert track_dirs is not None, "shared mode needs the camera-track directions"
            self.track_dirs = torch.as_tensor(track_dirs, dtype=torch.float32, device=device)
            self.log_len = torch.nn.Parameter(torch.tensor(float(np.log(init_len_m)), device=device),
                                              requires_grad=not freeze)
            # per-view residual lives in self.trans (so summaries/old code see one translation per view)
            for t in self.trans:
                t.requires_grad_(not freeze and not no_resid)
            if not freeze:
                self.shared_opt = torch.optim.Adam([self.log_len], lr=lr_len)
            lr_t = lr_resid
        self.opts = []
        for t, r in zip(self.trans, self.rot):
            groups = ([{"params": [t], "lr": lr_t}] if t.requires_grad else []) + \
                     ([{"params": [r], "lr": lr_r}] if r.requires_grad else [])
            self.opts.append(torch.optim.Adam(groups) if groups else None)

    def samples(self) -> torch.Tensor:
        """K positions along the exposure in [0,1] (0 = given pose = end of exposure; [-0.5,0.5] with anchor "mid");
        stratified jitter in
        training so a low K does not turn the blur into K ghost copies."""
        s = torch.arange(self.k, dtype=torch.float32, device=self.dev)
        u = torch.rand(self.k, device=self.dev) if self.jitter else torch.full((self.k,), 0.5, device=self.dev)
        s = (s + u) / self.k
        return s - 0.5 if self.anchor == "mid" else s

    def translation(self, i: int) -> torch.Tensor:
        """Full exposure-path offset of view i (world metres, s = 1)."""
        if self.mode == "shared":
            return torch.exp(self.log_len) * self.track_dirs[i] + self.trans[i]
        return self.trans[i]

    def _offsets(self, i: int, s: torch.Tensor, rot: bool = False):
        """[K,3] camera-centre offsets at path fractions s (and, with rot=True, [K,3] polyline rotation vectors)."""
        if self.polyline is None:
            off = s[:, None] * self.translation(i)[None]
            return (off, None) if rot else off
        P = self.polyline[i]
        Wr = self.polyline_rot[i] if self.polyline_rot is not None else None
        if len(P) < 2:
            z = torch.zeros(len(s), 3, device=self.dev)
            return (z, None if Wr is None else z) if rot else z
        seg = (P[1:] - P[:-1]).norm(dim=1)
        cum = torch.cat([torch.zeros(1, device=self.dev), torch.cumsum(seg, 0)])
        a = s.clamp(0, 1) * cum[-1]
        j = torch.searchsorted(cum, a, right=True).clamp(1, len(P) - 1)
        w = ((a - cum[j - 1]) / seg[j - 1].clamp_min(1e-12))[:, None]
        off = P[j - 1] + w * (P[j] - P[j - 1])
        if not rot:
            return off
        return off, (None if Wr is None else Wr[j - 1] + w * (Wr[j] - Wr[j - 1]))

    def viewmats(self, V: torch.Tensor, i: int, s: torch.Tensor = None) -> torch.Tensor:
        """V [4,4] world-to-camera of the given pose -> [K,4,4] virtual cameras along view i's path.
        Camera centre moves by offset(s) (world metres); orientation turns by s*w (camera frame)."""
        s = self.samples() if s is None else s
        Rv, tv = V[:3, :3], V[:3, 3]
        off, prot = self._offsets(i, s, rot=True)
        out = []
        for k, sk in enumerate(s):
            R = _so3_exp(sk * self.rot[i])
            if prot is not None:                     # oracle: the camera's own rotation along the track
                R = _so3_exp(prot[k]) @ R
            top = torch.cat([R @ Rv, (R @ (tv - Rv @ off[k]))[:, None]], 1)
            out.append(torch.cat([top, V[3:4]], 0))
        return torch.stack(out)

    def step(self, i: int):
        if self.opts[i] is not None:
            self.opts[i].step()
        if self.shared_opt is not None:          # shared length: every step (any view's gradient reaches it)
            self.shared_opt.step()
        for p in (self.trans[i], self.rot[i], self.log_len):
            if p is not None:
                p.grad = None

    def trans_per_view(self) -> np.ndarray:
        with torch.no_grad():
            return torch.stack([self.translation(i).detach() for i in range(len(self.trans))]).cpu().numpy()

    def summary(self) -> dict:
        t = self.trans_per_view()
        r = torch.stack([p.detach() for p in self.rot]).cpu().numpy()
        L = np.linalg.norm(t, axis=1) * 100
        out = {"model": "traj", "k": self.k, "mode": self.mode, "frozen": bool(self.freeze), "anchor": self.anchor,
               "polyline": self.polyline is not None,
               "path_cm_mean": float(L.mean()), "path_cm_median": float(np.median(L)),
               "path_cm_min": float(L.min()), "path_cm_max": float(L.max()),
               "rot_deg_mean": float(np.degrees(np.linalg.norm(r, axis=1)).mean()),
               "path_cm_per_view": L.round(3).tolist(),
               "trans_m_per_view": t.round(5).tolist()}
        if self.polyline_rot is not None:
            out["polyline_rot_deg_median"] = float(np.median(
                [float(np.degrees(np.linalg.norm(w[-1].cpu().numpy()))) for w in self.polyline_rot]))
        if self.polyline is not None:
            out["polyline_arc_cm_median"] = float(np.median(
                [100 * float((p[1:] - p[:-1]).norm(dim=1).sum()) if len(p) > 1 else 0.0 for p in self.polyline]))
        if self.log_len is not None:
            out["shared_len_cm"] = float(torch.exp(self.log_len).item() * 100)
        return out


def average_renders(img: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """[K,H,W,3] sharp renders along the exposure -> the blurred photo. gamma=1: plain mean (v1, bit-identical);
    gamma=2.2: approximately average in linear light, then back to display (sRGB-like) values."""
    if gamma == 1.0:
        return img.mean(0)
    return (img.clamp_min(1e-6) ** gamma).mean(0) ** (1.0 / gamma)


def _capture_order(names, reverse=False):
    """Image names sorted by integer stem (capture order); falls back to plain name order.
    reverse=True: the exposure is assumed to run from the NEXT photo instead of the previous one."""
    try:
        o = sorted(set(names), key=lambda n: int(os.path.splitext(n)[0]))
    except ValueError:
        o = sorted(set(names))
    return o[::-1] if reverse else o


def camera_track(names_all, center_fn, train_names, reverse=False):
    """Where the camera was just before each training photo (poses only, no images).

    names_all: every image name of the scene (any split); sorted by integer stem = capture order.
    Returns (track_dirs [n_train,3] unit vectors in world metres, track_step_cm [n_train]).
    For the first photo of the sequence the step to the NEXT photo is used with its sign flipped."""
    order = _capture_order(names_all, reverse)
    pos = {n: j for j, n in enumerate(order)}
    dirs, steps = [], []
    for n in train_names:
        j = pos[n]
        C = np.asarray(center_fn(n), dtype=np.float64)
        if j > 0:
            d = np.asarray(center_fn(order[j - 1]), dtype=np.float64) - C
        else:
            d = -(np.asarray(center_fn(order[j + 1]), dtype=np.float64) - C)
        L = float(np.linalg.norm(d))
        dirs.append(d / L if L > 1e-9 else np.zeros(3))
        steps.append(100 * L)
    return np.asarray(dirs, np.float32), np.asarray(steps, np.float32)


def _rotvec(R):
    """Rotation matrix -> axis-angle vector (numpy)."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if th < 1e-8:
        return w
    return w * th / np.sin(th)


def track_polyline(names_all, center_fn, name, length_m, reverse=False, rot_fn=None):
    """Exposure path of `name` as camera-centre offsets from its centre, walking back through the previous camera
    centres until `length_m` of arc length is covered (the oracle path; a straight line if one step is long enough).
    First photo of the sequence: extrapolate the first step backwards.
    rot_fn(name) -> world-to-camera R: also return, per vertex, the camera's rotation relative to `name`
    (axis-angle w with R_vertex = exp(w) R_name), interpolated on partial segments: the full camera pose along the track."""
    order = _capture_order(names_all, reverse)
    j = order.index(name)
    C = np.asarray(center_fn(name), dtype=np.float64)
    R0 = np.asarray(rot_fn(name), np.float64) if rot_fn else None
    rel = (lambda n: _rotvec(np.asarray(rot_fn(n), np.float64) @ R0.T)) if rot_fn else (lambda n: np.zeros(3))
    if j == 0:
        d = -(np.asarray(center_fn(order[1]), dtype=np.float64) - C)
        L = max(np.linalg.norm(d), 1e-12)
        P = np.stack([np.zeros(3), d / L * length_m]).astype(np.float32)
        W = np.stack([np.zeros(3), -rel(order[1]) * (length_m / L)]).astype(np.float32)
        return (P, W) if rot_fn else P
    pts, rots, left = [np.zeros(3)], [np.zeros(3)], float(length_m)
    k, cur, curw = j - 1, np.zeros(3), np.zeros(3)
    while left > 1e-9:
        if k >= 0:
            nxt = np.asarray(center_fn(order[k]), dtype=np.float64) - C
            nxtw = rel(order[k])
        else:                                        # ran out of earlier photos: continue straight
            d = cur - pts[-2] if len(pts) > 1 else np.array([1.0, 0, 0])
            nxt = cur + d / max(np.linalg.norm(d), 1e-12) * left
            nxtw = curw
        seg = np.linalg.norm(nxt - cur)
        if seg < 1e-12:
            k -= 1
            continue
        if seg >= left:
            f = left / seg
            cur, curw = cur + (nxt - cur) * f, curw + (nxtw - curw) * f
            pts.append(cur)
            rots.append(curw)
            break
        cur, curw = nxt, nxtw
        pts.append(cur)
        rots.append(curw)
        left -= seg
        k -= 1
    P = np.stack(pts).astype(np.float32)
    return (P, np.stack(rots).astype(np.float32)) if rot_fn else P


def _rotvec_exp(w):
    w = np.asarray(w, np.float64)
    th = np.linalg.norm(w)
    Kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + Kx
    return np.eye(3) + np.sin(th) / th * Kx + (1 - np.cos(th)) / th ** 2 * (Kx @ Kx)


def exposure_side_check(sharp, blurred, R, t, K, points, mid_prev, mid_next, rot_prev=None, rot_next=None):
    """Which side of the given pose did the exposure come from? (ORACLE / diagnostic only: uses the sharp reference.)

    The blurred photo is centred on the middle of the exposure path, so its content is displaced from the sharp
    reference (taken at the given pose = end of exposure) by the image motion of a camera moved to the path middle.
    sharp, blurred: [H,W] grey; R, t, K: given camera; points [N,3] world (SfM); mid_prev / mid_next: camera-centre
    offsets of the path middle if the exposure came from the previous / the next photo.
    Returns (err_prev, err_next, err_none, flow_prev_px): mean |blurred - sharp shifted by the predicted flow|."""
    from scipy.ndimage import shift as nd_shift
    H, W = sharp.shape
    Xc = points @ R.T + t
    ok = Xc[:, 2] > 1e-3
    u = K[0, 0] * Xc[ok, 0] / Xc[ok, 2] + K[0, 2]
    v = K[1, 1] * Xc[ok, 1] / Xc[ok, 2] + K[1, 2]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    X = points[ok][inside]
    errs, flows = [], []
    for mid, w in ((mid_prev, rot_prev), (mid_next, rot_next)):
        Rm = _rotvec_exp(w) @ R if w is not None else R
        C = -R.T @ t
        Xm = X @ Rm.T - Rm @ (C + mid)           # camera moved to C + mid (and turned by w)
        um = K[0, 0] * Xm[:, 0] / Xm[:, 2] + K[0, 2]
        vm = K[1, 1] * Xm[:, 1] / Xm[:, 2] + K[1, 2]
        Xc0 = X @ R.T + t
        u0 = K[0, 0] * Xc0[:, 0] / Xc0[:, 2] + K[0, 2]
        v0 = K[1, 1] * Xc0[:, 1] / Xc0[:, 2] + K[1, 2]
        f = np.array([np.median(um - u0), np.median(vm - v0)]) if len(X) else np.zeros(2)
        flows.append(f)
        m = 2 + int(np.ceil(np.abs(f).max()))
        pred = nd_shift(sharp, (f[1], f[0]), order=1, mode="nearest")
        errs.append(float(np.abs(blurred - pred)[m:H - m, m:W - m].mean()))
    m = 2 + int(np.ceil(max(np.abs(flows[0]).max(), np.abs(flows[1]).max())))
    err0 = float(np.abs(blurred - sharp)[m:H - m, m:W - m].mean())
    return errs[0], errs[1], err0, flows[0].tolist()
