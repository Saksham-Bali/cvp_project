"""Restore the blurred training photos of a scene with a 2D method, for the deblur-then-reconstruct baseline.

Reads  <data>/data_4/<condition>/<Scene>/train/<name>  and writes  <data>/restored/<name of method run>/<condition>/<Scene>/<name>
(same file name and size, JPEG quality 97). Training on them: scripts/train_gsplat.py --images restored:<name>.
Per scene it also writes report.json (2D PSNR / SSIM of input and output against the sharp reference in val/) and a
contact sheet (input | restored | sharp reference). Photos already restored are skipped.

  # Restormer (released weights; the model is picked by condition: motion -> GoPro, defocus -> DPDD single image)
  python scripts/deblur_images.py --data DATA --conditions motion_strong --scenes ALL --method restormer --name restormer \
      --restormer-repo /tmp/Restormer --weights-dir /tmp/restormer_weights
  # Richardson-Lucy with each scene's measured Gaussian sigma; iterations chosen on two scenes first
  python scripts/deblur_images.py --data DATA --conditions defocus_strong --scenes ALL --method rl --name rl_oracle \
      --sigma-json manifests/measured_sigma_defocus_strong.json --tune-on Ujikintoki Laboratory --tune-iters 5 10 20 40
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.restore import (RESTORMER_WEIGHTS, load_restormer, psnr, restore_uint8,  # noqa: E402
                         restormer_task, richardson_lucy_gaussian, ssim)

BORDER = 12


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def scenes_of(data, cond, scenes):
    root = os.path.join(data, "data_4", cond)
    if scenes == ["ALL"]:
        return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d, "train")))
    return [s for s in scenes if os.path.isdir(os.path.join(root, s, "train"))]


def quality(out, ref):
    c = (slice(BORDER, -BORDER), slice(BORDER, -BORDER))
    o, r = out[c].astype(np.float32) / 255, ref[c].astype(np.float32) / 255
    return psnr(o, r), ssim(o, r)


def contact(paths, out_path, width=1600):
    ims = [Image.open(p).convert("RGB") for p in paths]
    w = width // len(ims)
    ims = [im.resize((w, round(im.height * w / im.width)), Image.LANCZOS) for im in ims]
    sheet = Image.new("RGB", (w * len(ims), ims[0].height), "white")
    for k, im in enumerate(ims):
        sheet.paste(im, (k * w, 0))
    sheet.save(out_path, quality=90)


def process_scene(a, cond, scene, fn, tag, extra):
    src = os.path.join(a.data, "data_4", cond, scene)
    dst = os.path.join(a.data, "restored", a.name, cond, scene)
    os.makedirs(dst, exist_ok=True)
    names = sorted(os.listdir(os.path.join(src, "train")))
    aligned = {"yes": True, "no": False}.get(a.ref_aligned, cond.startswith("defocus"))
    t0 = time.time()
    rows = []
    for n in names:
        out_path = os.path.join(dst, n)
        inp = load(os.path.join(src, "train", n))
        if os.path.exists(out_path):
            out = load(out_path)
        else:
            out = fn(inp, scene)
            Image.fromarray(out).save(out_path, quality=97)
        ref_path = os.path.join(src, "val", n)
        row = {"name": n}
        if os.path.exists(ref_path):
            ref = load(ref_path)
            if ref.shape == inp.shape:
                row["psnr_in"], row["ssim_in"] = quality(inp, ref)
                row["psnr_out"], row["ssim_out"] = quality(out, ref)
        rows.append(row)
    mean = {k: float(np.mean([r[k] for r in rows if k in r])) for k in ("psnr_in", "psnr_out", "ssim_in", "ssim_out")
            if any(k in r for r in rows)}
    rep = {"method": a.method, "name": a.name, "condition": cond, "scene": scene, "n": len(rows),
           "reference_aligned": aligned, "mean": mean, "seconds": time.time() - t0, "per_photo": rows, **tag, **extra}
    json.dump(rep, open(os.path.join(dst, "report.json"), "w"), indent=1)
    if names and os.path.exists(os.path.join(src, "val", names[0])):
        contact([os.path.join(src, "train", names[0]), os.path.join(dst, names[0]), os.path.join(src, "val", names[0])],
                os.path.join(dst, f"contact_{os.path.splitext(names[0])[0]}.jpg"))
    print(f"{a.method}/{a.name} {cond}/{scene}: {len(rows)} photos, " +
          ", ".join(f"{k} {v:.3f}" for k, v in mean.items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--scenes", nargs="+", default=["ALL"])
    ap.add_argument("--method", required=True, choices=["restormer", "rl"])
    ap.add_argument("--name", required=True, help="name of this restoration (folder under <data>/restored/)")
    ap.add_argument("--restormer-repo", default="/tmp/Restormer")
    ap.add_argument("--weights-dir", default="/tmp/restormer_weights")
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--sigma-json", default=None, help="rl: {scene: Gaussian sigma in px}")
    ap.add_argument("--rl-iters", type=int, default=10)
    ap.add_argument("--tune-on", nargs="*", default=None, help="rl: choose the iteration count on these scenes first")
    ap.add_argument("--tune-iters", nargs="*", type=int, default=[5, 10, 20, 40])
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th scene starting at k (one process per GPU)")
    ap.add_argument("--ref-aligned", default="auto", choices=["auto", "yes", "no"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    jobs = [(c, s) for c in a.conditions for s in scenes_of(a.data, c, a.scenes)][k::n]

    if a.method == "restormer":
        nets = {}

        def make_fn(cond):
            task = restormer_task(cond)
            if task not in nets:
                nets[task] = load_restormer(a.restormer_repo, os.path.join(a.weights_dir, RESTORMER_WEIGHTS[task]), a.device)
            return lambda img, scene: restore_uint8(nets[task], img, a.device, a.tile, a.overlap), \
                {"weights": RESTORMER_WEIGHTS[task], "tile": a.tile, "overlap": a.overlap}

        for cond, scene in jobs:
            fn, extra = make_fn(cond)
            process_scene(a, cond, scene, fn, {}, extra)
        return

    sig = json.load(open(a.sigma_json))

    def rl(iters):
        def fn(img, scene):
            x = torch.tensor(img).float().div(255).to(a.device)
            y = richardson_lucy_gaussian(x, float(sig[scene]), iters)
            return (y.cpu().numpy() * 255).round().astype(np.uint8)
        return fn

    iters = a.rl_iters
    if a.tune_on:
        base = a.name
        table = {}
        for it in a.tune_iters:
            a.name = f"{base}_tune{it}"
            vals = []
            for cond in a.conditions:
                for scene in scenes_of(a.data, cond, a.tune_on):
                    rep = process_scene(a, cond, scene, rl(it), {"sigma": sig[scene], "iters": it}, {})
                    vals += [r["psnr_out"] for r in rep["per_photo"] if "psnr_out" in r]
            table[it] = float(np.mean(vals))
        a.name = base
        best = max(table.values())
        iters = min(it for it, v in table.items() if v >= best - 1e-9)        # ties -> fewer iterations
        os.makedirs(os.path.join(a.data, "restored", base), exist_ok=True)
        json.dump({"psnr_by_iters": table, "chosen": iters, "tuned_on": a.tune_on},
                  open(os.path.join(a.data, "restored", base, "tuning.json"), "w"), indent=1)
        print("RL iterations by mean 2D PSNR on", a.tune_on, table, "-> chosen", iters, flush=True)
    for cond, scene in jobs:
        process_scene(a, cond, scene, rl(iters), {"sigma": sig[scene], "iters": iters}, {})


if __name__ == "__main__":
    main()
