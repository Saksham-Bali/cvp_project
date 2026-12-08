"""Structure from motion helpers (pycolmap 4.x, CPU): reconstruct a set of photos, align camera centres."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


def run_sfm(image_dir, out_dir, camera_model="SIMPLE_PINHOLE", max_size=1760, image_names=(), per_image=False):
    """pycolmap (4.x) incremental SfM on CPU with exhaustive matching; returns the largest reconstruction."""
    import pycolmap
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    db = out / "database.db"
    if db.exists():
        db.unlink()
    pycolmap.set_random_seed(0)
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = camera_model
    eo = pycolmap.FeatureExtractionOptions()
    eo.max_image_size = max_size
    eo.use_gpu = False
    mode = pycolmap.CameraMode.PER_IMAGE if per_image else pycolmap.CameraMode.SINGLE
    pycolmap.extract_features(db, image_dir, image_names=list(image_names), camera_mode=mode,
                              reader_options=ro, extraction_options=eo)
    pycolmap.match_exhaustive(db)
    recs = pycolmap.incremental_mapping(db, image_dir, out)
    return max(recs.values(), key=lambda r: r.num_reg_images()) if recs else None


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~= s R src + t (N x 3 point sets)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / ((xs ** 2).sum() / len(src))
    return s, R, mu_d - s * R @ mu_s


def rec_images(rec) -> Dict[str, dict]:
    """{name: {"R", "t", "center", "camera_id", "image_id"}} for every registered image of a pycolmap reconstruction."""
    out = {}
    for iid, im in rec.images.items():
        if hasattr(im, "has_pose") and not im.has_pose:
            continue
        T = im.cam_from_world()
        out[im.name] = {"R": np.asarray(T.rotation.matrix()), "t": np.asarray(T.translation),
                        "center": np.asarray(im.projection_center()), "camera_id": im.camera_id, "image_id": iid}
    return out


def rotmat2qvec(R) -> np.ndarray:
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, float).flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0],
                  [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                  [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


def write_colmap_text(out_dir: str, cameras: dict, images: list, points: list):
    """cameras: {id: (model, W, H, params)}; images: [(image_id, qvec, t, camera_id, name)];
    points: [(point_id, xyz, rgb, error)] (written without tracks)."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cameras.txt"), "w") as f:
        for cid in sorted(cameras):
            model, W, H, prm = cameras[cid]
            f.write(f"{cid} {model} {int(W)} {int(H)} " + " ".join(f"{float(x):.10g}" for x in prm) + "\n")
    with open(os.path.join(out_dir, "images.txt"), "w") as f:
        for iid, q, t, cid, name in images:
            f.write(f"{iid} " + " ".join(f"{float(x):.12g}" for x in list(q) + list(t)) + f" {cid} {name}\n\n")
    with open(os.path.join(out_dir, "points3D.txt"), "w") as f:
        for pid, xyz, rgb, err in points:
            f.write(f"{pid} " + " ".join(f"{float(x):.10g}" for x in xyz) + " " +
                    " ".join(str(int(c)) for c in rgb) + f" {float(err):.6g}\n")
