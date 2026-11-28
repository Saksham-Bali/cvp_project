"""Test: are RealX3D's published depth maps rendered with a CENTRED principal point?

The original 3DGS rasteriser (graphdeco-inria/diff-gaussian-rasterization), which the published
blur-aware methods build on, assumes the principal point is the image centre (it only takes the
field of view). RealX3D's COLMAP cameras have cx, cy several pixels off-centre (Ujikintoki:
+6.8 px, -13.1 px at data_4 resolution). A model trained with centred cameras is self-consistent in
image space (good PSNR), but its depth maps are offset from the true camera's pixels by
(cx - W/2, cy - H/2): back-projected with the true intrinsics, the 3D points land ~2-4 cm sideways
at 3-4 m, which costs a lot at a 5 cm F-score tolerance. That would explain why our own gsplat 3DGS
(true intrinsics) scores far better geometry than the published 3DGS at the same PSNR.

This script scores each published method twice: as released (true intrinsics) and with the depth
image translated by the principal-point offset (= back-projecting with centred intrinsics).
If the hypothesis is right, the shifted version fits the laser depth better (lower per-view fit
error) and its F@5cm rises, for all methods built on the original rasteriser.

Usage: python scripts/pp_shift_test.py --data data --scene Ujikintoki --conditions motion_strong
Writes outputs/<Scene>/pp_shift/pp_shift_<cond>.csv
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy.ndimage import shift as nd_shift

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import Scene  # noqa: E402
from cvp.published import DEPTH_UNRELIABLE, PRETTY, align_views, available_methods, method_dir  # noqa: E402
from cvp.stage1 import evaluate_depth_maps, prepare_gt  # noqa: E402


def load_norm_depths(sc, data, cond, m):
    d = os.path.join(method_dir(data, cond, sc.scene, m), "train", "depth")
    files = sorted(os.listdir(d))
    return {n: np.asarray(Image.open(os.path.join(d, f))).astype(np.float64) / 65535.0
            for f, n in zip(files, sc.splits["train"])}


def shift_to_true_pp(sc, xs, sign=1.0):
    out = {}
    for n, x in xs.items():
        cam = sc.camera(n).scaled(sc.camera(n).W / x.shape[1])
        H, W = x.shape
        dy, dx = cam.K[1, 2] - H / 2.0, cam.K[0, 2] - W / 2.0
        # nearest-neighbour shift (no blending of depths across edges); uncovered border = 0 (invalid)
        out[n] = nd_shift(x, (sign * dy, sign * dx), order=0, mode="constant", cval=np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--scene", default="Ujikintoki")
    ap.add_argument("--conditions", nargs="+", default=["motion_strong"])
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    od = os.path.join(a.out, a.scene, "pp_shift")
    os.makedirs(od, exist_ok=True)
    for cond in a.conditions:
        sc = Scene(a.data, a.scene, cond)
        gt = prepare_gt(sc, a.out)
        c0 = sc.camera(sc.splits["train"][0])
        print(f"{a.scene}: principal point offset (data_4 px) dx = {c0.K[0, 2] - c0.W / 2:+.1f}, "
              f"dy = {c0.K[1, 2] - c0.H / 2:+.1f}")
        rows = []
        for m in (a.methods or available_methods(a.data, cond, a.scene)):
            if m in DEPTH_UNRELIABLE:
                continue
            xs = load_norm_depths(sc, a.data, cond, m)
            for variant, x_in in (("as released", xs), ("shifted by pp offset", shift_to_true_pp(sc, xs)),
                                  ("shifted, opposite sign", shift_to_true_pp(sc, xs, -1.0))):
                t = time.time()
                x_clean = {n: np.nan_to_num(v, nan=0.0) for n, v in x_in.items()}
                valid = {n: np.isfinite(v) for n, v in x_in.items()}
                Z, fits = align_views(sc, x_clean, encoding="auto")
                Z = {n: np.where(valid[n], z, 0) for n, z in Z.items()}
                res, _ = evaluate_depth_maps(sc, gt, Z, stride=4)
                ferr = float(np.median([f["median_abs_err_cm"] for f in fits["views"].values()]))
                st = res["strata"]
                row = {"condition": cond, "method": PRETTY.get(m, m), "variant": variant,
                       "fit_err_cm": round(ferr, 2), "F5_overall": round(res["overall"]["F@5cm"], 4),
                       "P5": round(res["overall"]["P@5cm"], 4), "R5": round(res["overall"]["R@5cm"], 4),
                       "F5_curv_high": round(st["curvature"]["high"]["F@5cm"], 4),
                       "F5_prox_tight": round(st["proximity"]["tight"]["F@5cm"], 4),
                       "encoding": fits["choice"]["encoding"]}
                rows.append(row)
                print(f"[{cond}] {row['method']:16s} {variant:22s} fit err {ferr:5.1f} cm   F@5 {row['F5_overall']:.3f} "
                      f"(P {row['P5']:.3f} R {row['R5']:.3f})  ({time.time() - t:.0f}s)", flush=True)
        with open(os.path.join(od, f"pp_shift_{cond}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"saved to {od}")


if __name__ == "__main__":
    main()
