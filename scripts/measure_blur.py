"""Measure the true blur of RealX3D from the sharp/blurred image pairs, against laser depth (diagnostic, CPU).

For each scene and every `--every`-th training view: sharp reference S (val/), blurred input B (train/), laser depth Z.
On a grid of 96x96 px patches with >= 60 % valid depth and sharp-image gradient energy above the scene median, find
    sigma* = argmin_sigma || G_sigma * S - B ||^2 ,  sigma in {0, 0.5, ..., 12} px  (data_4 resolution)
(Gaussian blur of the whole grey image per sigma, then the error per patch).  Records (scene, view, patch centre,
median depth, sigma*, error).  Then fits per scene
    thin lens:  sigma = A * |1/z - 1/z_f|   (grid over z_f in [0.2, 3] m, A in closed form)
    constant:   sigma = c
and reports both RMS errors.  Answers: how big is the true defocus blur (our learned kernel: ~3.7 px rms; note a
Gaussian's rms radius is sqrt(2)*sigma), and is it constant over depth or depth-dependent?

Uses the SHARP references, so it is a diagnostic only (never a training input).  For motion_strong the sharp
reference is offset by about half the blur length (pose = end of exposure), so sigma* there is only a rough
size measure; it should still fall with depth (about 1/z), which is the sanity check.

Usage: python scripts/measure_blur.py --data DATA --conditions defocus_strong motion_strong --out outputs/blur_measure
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import BLUR_SCENES, Scene  # noqa: E402

SIGMAS = np.arange(0, 12.01, 0.5)


def gblur(img, s):
    if s == 0:
        return img
    try:
        import cv2
        return cv2.GaussianBlur(img, (0, 0), sigmaX=float(s), sigmaY=float(s), borderType=cv2.BORDER_REFLECT)
    except ImportError:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(img, s, mode="reflect")


def grey(rgb):
    return (rgb @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.float32)


def measure_view(sc, name, patch=96):
    S = grey(sc.load_image(name, "sharp"))
    B = grey(sc.load_image(name, "blurred"))
    Z = sc.gt_depth(name)
    if Z is None:
        return []
    H, W = S.shape
    gy, gx = np.gradient(S)
    G = gx * gx + gy * gy
    ny, nx = H // patch, W // patch
    crop = lambda a: a[:ny * patch, :nx * patch].reshape(ny, patch, nx, patch)  # noqa: E731
    valid = (crop(Z) > 0).mean((1, 3))
    energy = crop(G).mean((1, 3))
    zmed = np.zeros((ny, nx), np.float32)
    Zc = crop(Z)
    for i in range(ny):
        for j in range(nx):
            v = Zc[i, :, j, :]
            v = v[v > 0]
            zmed[i, j] = np.median(v) if len(v) else 0
    errs = np.stack([crop((gblur(S, s) - B) ** 2).mean((1, 3)) for s in SIGMAS])     # [n_sigma, ny, nx]
    best = errs.argmin(0)
    rows = []
    for i in range(ny):
        for j in range(nx):
            if valid[i, j] < 0.6:
                continue
            rows.append({"view": name, "u": (j + 0.5) * patch, "v": (i + 0.5) * patch, "depth_m": float(zmed[i, j]),
                         "energy": float(energy[i, j]), "sigma_px": float(SIGMAS[best[i, j]]),
                         "err": float(errs[best[i, j], i, j]), "err_sigma0": float(errs[0, i, j])})
    return rows


def fit(z, s):
    """Thin-lens fit sigma = A |1/z - 1/z_f| (grid over z_f) and constant fit. Returns dict."""
    best = None
    for zf in np.linspace(0.2, 3.0, 281):
        x = np.abs(1 / z - 1 / zf)
        A = float((x * s).sum() / max((x * x).sum(), 1e-12))
        rms = float(np.sqrt(np.mean((A * x - s) ** 2)))
        if best is None or rms < best["lens_rms"]:
            best = {"A": A, "z_f": float(zf), "lens_rms": rms}
    c = float(s.mean())
    best.update({"const": c, "const_rms": float(np.sqrt(np.mean((s - c) ** 2))),
                 "sigma_p10": float(np.percentile(s, 10)), "sigma_p50": float(np.median(s)),
                 "sigma_p90": float(np.percentile(s, 90)),
                 "depth_p10": float(np.percentile(z, 10)), "depth_p90": float(np.percentile(z, 90)),
                 "spearman_sigma_vs_depth": float(_spearman(z, s))})
    for zq in (1.0, 2.0, 5.0):
        best[f"lens_sigma_at_{zq:g}m"] = best["A"] * abs(1 / zq - 1 / best["z_f"])
    return best


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1] if len(a) > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--scenes", nargs="+", default=BLUR_SCENES)
    ap.add_argument("--conditions", nargs="+", default=["defocus_strong", "motion_strong"])
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--out", default="outputs/blur_measure")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    md = ["# True blur measured from sharp/blurred pairs vs laser depth (diagnostic)", "",
          "sigma* = Gaussian sigma (px, data_4 resolution) that best maps the sharp reference onto the blurred input, per "
          "96 px patch with >= 60 % valid laser depth and above-median gradient energy. Gaussian rms radius = 1.41 sigma "
          "(our learned global kernel: ~3.7 px rms, i.e. sigma ~2.6 px).", "",
          "| condition | scene | patches | sigma p10 / p50 / p90 | depth p10-p90 (m) | Spearman(sigma, depth) | "
          "const fit: c, rms | lens fit: A, z_f, rms | lens sigma at 1 / 2 / 5 m | varies > 25 %? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for cond in a.conditions:
        for scene in a.scenes:
            t0 = time.time()
            try:
                sc = Scene(a.data, scene, cond)
            except FileNotFoundError as e:
                print("skip", scene, cond, e)
                continue
            names = sc.splits["train"][::a.every]
            rows = []
            for n in names:
                try:
                    rows += [dict(r, scene=scene) for r in measure_view(sc, n)]
                except Exception as e:  # noqa: BLE001
                    print("  view failed", scene, n, e)
            if not rows:
                continue
            med_e = np.median([r["energy"] for r in rows])
            rows = [r for r in rows if r["energy"] > med_e and r["depth_m"] > 0]
            with open(os.path.join(a.out, f"{scene}_{cond}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            z = np.array([r["depth_m"] for r in rows])
            s = np.array([r["sigma_px"] for r in rows])
            ft = fit(z, s)
            spread = (ft["sigma_p90"] - ft["sigma_p10"]) / max(2 * ft["sigma_p50"], 1e-6)
            md.append(f"| {cond} | {scene} | {len(rows)} | {ft['sigma_p10']:.1f} / {ft['sigma_p50']:.1f} / {ft['sigma_p90']:.1f} | "
                      f"{ft['depth_p10']:.2f}-{ft['depth_p90']:.2f} | {ft['spearman_sigma_vs_depth']:+.2f} | "
                      f"{ft['const']:.2f}, {ft['const_rms']:.2f} | {ft['A']:.2f}, {ft['z_f']:.2f}, {ft['lens_rms']:.2f} | "
                      f"{ft['lens_sigma_at_1m']:.1f} / {ft['lens_sigma_at_2m']:.1f} / {ft['lens_sigma_at_5m']:.1f} | "
                      f"{'yes' if spread > 0.25 else 'no'} ({100 * spread:.0f} %) |")
            fig, ax = plt.subplots(figsize=(5, 3.6))
            ax.scatter(z, s + np.random.default_rng(0).uniform(-0.15, 0.15, len(s)), s=5, alpha=0.4)
            zz = np.linspace(max(z.min(), 0.05), z.max(), 200)
            ax.plot(zz, ft["A"] * np.abs(1 / zz - 1 / ft["z_f"]), "r-", label=f"lens fit (z_f={ft['z_f']:.2f} m)")
            ax.axhline(ft["const"], color="k", ls="--", label="constant")
            ax.set_xlabel("laser depth (m)"); ax.set_ylabel("best Gaussian sigma (px)")
            ax.set_title(f"{scene} / {cond}"); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{scene}_{cond}.png"), dpi=110); plt.close(fig)
            print(md[-1], f"({time.time() - t0:.0f} s)", flush=True)
            with open(os.path.join(a.out, "summary.md"), "w") as f:
                f.write("\n".join(md) + "\n")
    md += ["", "Reading guide: 'varies > 25 %' compares (p90 - p10) / (2 * median) of sigma*. If defocus sigma is roughly "
           "constant, a global kernel is the right model (a depth-dependent lens model is not needed) and its failure is an optimisation problem. "
           "Motion rows: the sharp reference is shifted against the blurred input, so sigma* is only a rough size; it "
           "should fall with depth (negative Spearman)."]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
