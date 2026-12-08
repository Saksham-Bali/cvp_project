"""Convert a Deblur-NeRF real scene (blurred training photos + sharp held-out photos, LLFF folder) into the layout the
trainer reads: <out>/data_4/<condition>/<scene>/{train,val,test,sparse/0,colmap2world.txt}.

  python scripts/prepare_llff_scene.py --src /path/to/real_camera_motion_blur/blurball --out DATA --condition motion_deblurnerf

* Photos: the first `images*` folder of the scene, resized to --width (default 800 px).
* Held-out sharp views: every --hold-th photo (index % hold == 0, the Deblur-NeRF convention). The script checks that
  these are indeed sharper than the rest (variance of the Laplacian) and otherwise takes the sharpest n/hold photos.
* Poses and points: pycolmap SfM on all photos (CPU, one shared SIMPLE_PINHOLE camera).
* Scale: the reconstruction is scaled so that the median camera-to-point depth is --median-depth metres (default 2.0),
  so that settings given in centimetres behave as on RealX3D. There is no metric ground truth: only image metrics.
* val/ holds a copy of the blurred training photo (no sharp reference exists for training views).
"""
import argparse
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.sfm import rec_images, rotmat2qvec, run_sfm, write_colmap_text  # noqa: E402


def lapvar(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--width", type=int, default=800)
    ap.add_argument("--hold", type=int, default=8)
    ap.add_argument("--median-depth", type=float, default=2.0)
    a = ap.parse_args()
    scene = a.scene or os.path.basename(os.path.normpath(a.src))
    dirs = sorted(d for d in glob.glob(os.path.join(a.src, "images*")) if os.path.isdir(d))
    if not dirs:
        raise SystemExit(f"no images* folder in {a.src}")
    src_dir = os.path.join(a.src, "images") if os.path.isdir(os.path.join(a.src, "images")) else dirs[0]
    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
    work = os.path.join(a.out, "work", a.condition, scene)
    img_dir = os.path.join(work, "images")
    os.makedirs(img_dir, exist_ok=True)
    names, sharp = [], []
    for f in files:
        im = ImageOps.exif_transpose(Image.open(os.path.join(src_dir, f))).convert("RGB")
        if im.width > a.width:
            im = im.resize((a.width, round(im.height * a.width / im.width)), Image.LANCZOS)
        n = os.path.splitext(f)[0] + ".png"
        im.save(os.path.join(img_dir, n))
        names.append(n)
        sharp.append(lapvar(np.asarray(im)))
    sharp = np.array(sharp)
    idx = np.arange(len(names))
    test = idx[idx % a.hold == 0]
    rest = np.setdiff1d(idx, test)
    rule = f"every {a.hold}th photo"
    if np.median(sharp[test]) < 1.3 * np.median(sharp[rest]):
        k = max(1, len(names) // a.hold)
        test = np.sort(np.argsort(-sharp)[:k])
        rest = np.setdiff1d(idx, test)
        rule = f"the {k} sharpest photos (every {a.hold}th photo was not sharper than the rest)"
    print(f"{scene}: {len(names)} photos from {src_dir}; held-out sharp views = {rule}: "
          f"{[names[i] for i in test]}", flush=True)
    print(f"  sharpness (Laplacian variance) median: held-out {np.median(sharp[test]):.1f}, "
          f"training {np.median(sharp[rest]):.1f}", flush=True)

    rec = run_sfm(img_dir, os.path.join(work, "sfm"), camera_model="SIMPLE_PINHOLE", max_size=a.width, image_names=names)
    if rec is None:
        raise SystemExit("SfM failed")
    imgs = rec_images(rec)
    print(f"  SfM: {len(imgs)}/{len(names)} photos registered, {len(rec.points3D)} points, "
          f"reprojection {rec.compute_mean_reprojection_error():.3f} px", flush=True)
    pts = [(p.xyz, p.color, p.error, p.track.length()) for p in rec.points3D.values()]
    P = np.array([p[0] for p in pts])
    depths = []
    for n, v in imgs.items():
        z = (P @ v["R"].T + v["t"])[:, 2]
        depths.append(np.median(z[z > 0]))
    k = a.median_depth / float(np.median(depths))

    d = os.path.join(a.out, "data_4", a.condition, scene)
    if os.path.isdir(d):
        shutil.rmtree(d)
    for sub in ("train", "val", "test", "sparse/0"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    cameras, images = {}, []
    for cid, cam in rec.cameras.items():
        cameras[cid] = ("SIMPLE_PINHOLE", cam.width, cam.height, list(np.asarray(cam.params, float)[:3]))
    n_train = n_test = 0
    for i, n in enumerate(names):
        if n not in imgs:
            continue
        v = imgs[n]
        images.append((len(images) + 1, rotmat2qvec(v["R"]), v["t"], v["camera_id"], n))
        if i in set(test.tolist()):
            shutil.copy(os.path.join(img_dir, n), os.path.join(d, "test", n))
            n_test += 1
        else:
            shutil.copy(os.path.join(img_dir, n), os.path.join(d, "train", n))
            shutil.copy(os.path.join(img_dir, n), os.path.join(d, "val", n))
            n_train += 1
    points = [(j + 1, p[0], p[1], p[2]) for j, p in enumerate(pts) if p[3] >= 2]
    write_colmap_text(os.path.join(d, "sparse", "0"), cameras, images, points)
    np.savetxt(os.path.join(d, "colmap2world.txt"), np.diag([k, k, k, 1.0]))
    info = {"scene": scene, "condition": a.condition, "source": src_dir, "photos": len(names), "registered": len(imgs),
            "train": n_train, "test": n_test, "held_out_rule": rule, "points": len(points), "scale": k,
            "sharpness_median_test": float(np.median(sharp[test])), "sharpness_median_train": float(np.median(sharp[rest]))}
    json.dump(info, open(os.path.join(d, "prepare.json"), "w"), indent=1)
    print(f"  wrote {d}: {n_train} training, {n_test} held-out views, {len(points)} points, scale {k:.4f}", flush=True)


if __name__ == "__main__":
    main()
