"""How well does structure from motion recover the cameras from blurred (or restored) photos?

  python scripts/sfm_blur_check.py --images DATA/data_4/motion_strong/Laboratory/train \
      --ref-sparse DATA/data_4/motion_strong/Laboratory/sparse/0 \
      --ref-c2w DATA/data_4/motion_strong/Laboratory/colmap2world.txt --out sfm/Laboratory_motion.json

Runs pycolmap (CPU, one shared camera, exhaustive matching, incremental mapping) on the photos in --images, keeps the
largest model, aligns its camera centres to the dataset's metric centres (similarity, Umeyama) and reports the number of
registered photos, points, mean track length, mean reprojection error and the absolute trajectory error (RMS and
median, cm).

--joint-sharp DIR: reconstruct the photos of --images together with the sharp photos of the same poses in DIR
(renamed B_<name> and S_<name>) and also report, per blurred photo, the distance from its camera to its sharp twin and
the cosine between that offset and the direction to the previous sharp camera.

All sets of one scene, e.g.:
  for c in sharp:val motion_strong:train defocus_strong:train restored/restormer/motion_strong; do ...; done
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import load_colmap2world, read_colmap_binary, read_colmap_text  # noqa: E402
from cvp.sfm import rec_images, run_sfm, umeyama  # noqa: E402


def reference_centres(sparse, c2w_file):
    if os.path.exists(os.path.join(sparse, "images.txt")):
        _, imgs, _, _ = read_colmap_text(sparse)
    else:
        _, imgs, _, _ = read_colmap_binary(sparse)
    A = load_colmap2world(c2w_file)
    return {n: A[:3, :3] @ (-R.T @ t) + A[:3, 3] for n, (R, t, _) in imgs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ref-sparse", required=True)
    ap.add_argument("--ref-c2w", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--camera", default="PINHOLE")
    ap.add_argument("--max-size", type=int, default=1760)
    ap.add_argument("--joint-sharp", default=None)
    ap.add_argument("--work", default=None, help="SfM work folder (default: a temporary folder)")
    a = ap.parse_args()
    ref = reference_centres(a.ref_sparse, a.ref_c2w)
    work = a.work or tempfile.mkdtemp(prefix="sfm_")
    t0 = time.time()
    if a.joint_sharp:
        img_dir = os.path.join(work, "images")
        os.makedirs(img_dir, exist_ok=True)
        for pre, src in (("B_", a.images), ("S_", a.joint_sharp)):
            for n in sorted(os.listdir(src)):
                if n.startswith("contact_") or not n.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                shutil.copy(os.path.join(src, n), os.path.join(img_dir, pre + n))
    else:
        img_dir = a.images
    names = sorted(n for n in os.listdir(img_dir)
                   if n.lower().endswith((".jpg", ".jpeg", ".png")) and not n.startswith("contact_"))
    rec = run_sfm(img_dir, os.path.join(work, "sfm"), camera_model=a.camera, max_size=a.max_size, image_names=names)
    out = {"images": a.images, "joint_sharp": a.joint_sharp, "total": len(names), "camera": a.camera,
           "seconds": None}
    if rec is None:
        out.update(registered=0, seconds=time.time() - t0)
        json.dump(out, open(a.out, "w"), indent=1)
        print("no model")
        return
    est = rec_images(rec)
    tl = [p.track.length() for p in rec.points3D.values()]
    out.update(registered=len(est), points=len(tl), mean_track=float(np.mean(tl)) if tl else 0.0,
               reproj_px=float(rec.compute_mean_reprojection_error()))
    key = (lambda n: n[2:]) if a.joint_sharp else (lambda n: n)
    pairs = [n for n in est if key(n) in ref and (n.startswith("S_") or not a.joint_sharp)]
    src = np.stack([est[n]["center"] for n in pairs])
    dst = np.stack([ref[key(n)] for n in pairs])
    s, R, t = umeyama(src, dst)
    to_world = lambda c: s * R @ c + t       # noqa: E731
    err = np.linalg.norm(np.stack([to_world(c) for c in src]) - dst, axis=1) * 100
    out.update(ate_rms_cm=float(np.sqrt((err ** 2).mean())), ate_median_cm=float(np.median(err)),
               ate_max_cm=float(err.max()), aligned_on=len(pairs))
    if a.joint_sharp:
        order = sorted(ref)
        offs, coss = [], []
        for i, n in enumerate(order):
            if f"B_{n}" not in est or f"S_{n}" not in est:
                continue
            cb, cs = to_world(est[f"B_{n}"]["center"]), to_world(est[f"S_{n}"]["center"])
            prev = ref[order[i - 1]] if i > 0 else 2 * ref[n] - ref[order[1]]
            d, g = cb - cs, prev - ref[n]
            offs.append(np.linalg.norm(d) * 100)
            coss.append(float(d @ g / max(np.linalg.norm(d) * np.linalg.norm(g), 1e-12)))
        out.update(blurred_registered=sum(n.startswith("B_") for n in est), offset_median_cm=float(np.median(offs)),
                   offset_cos_to_previous_median=float(np.median(coss)), offsets_cm=offs, cos_to_previous=coss)
    out["seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == "__main__":
    main()
