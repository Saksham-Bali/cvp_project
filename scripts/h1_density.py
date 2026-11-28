"""H1 allocation diagnostic: where does 3DGS put its Gaussians, per structure stratum?

For each trained run (point_cloud.ply, metric laser frame), every Gaussian centre is assigned to the
nearest ground-truth evaluation point of the scene (1 cm voxel laser samples observed in >= 2
training views) if it lies within --assign cm of it. Per stratum we report
  density  = assigned Gaussians / GT eval points in that stratum   (Gaussians per cm^2 of surface, roughly)
  share    = fraction of all on-surface Gaussians that sit in that stratum
plus the fraction of Gaussians that are off-surface (no GT point within --assign cm: floaters or
unscanned regions) and the same counts restricted to opacity > 0.5.
Comparing a blurred run with the sharp control answers: does blur under-allocate Gaussians to
fragile (high-curvature / tight) structure? (H1; if not, Stage 2's fragile-first rule is demoted.)

Usage: python scripts/h1_density.py --data data --runs runs/Ujikintoki/motion_strong/vanilla/s0 runs/Ujikintoki/motion_strong/sharp_control/s0
Writes outputs/h1_density/<Scene>.csv and fig_<Scene>.png
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.stage1 import LABEL_NAMES, gt_cache_path  # noqa: E402


def read_gaussians(path):
    from plyfile import PlyData
    v = PlyData.read(path)["vertex"]
    P = np.stack([np.asarray(v[c]) for c in "xyz"], 1).astype(np.float64)
    opa = 1 / (1 + np.exp(-np.asarray(v["opacity"], dtype=np.float64)))
    return P, opa


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--assign", type=float, default=3.0, help="cm")
    ap.add_argument("--labels", nargs="*", default=None, help="legend labels, one per run")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    od = os.path.join(a.out, "h1_density")
    os.makedirs(od, exist_ok=True)
    by_scene = {}
    for i, run in enumerate(a.runs):
        meta = json.load(open(os.path.join(run, "metrics.json")))
        cfg = meta["config"]
        gt = dict(np.load(gt_cache_path(a.out, cfg["scene"])))
        E = gt["points"].astype(np.float64)
        P, opa = read_gaussians(os.path.join(run, "point_cloud.ply"))
        d, nn = cKDTree(E).query(P, k=1, workers=-1)
        on = d < a.assign / 100
        label = a.labels[i] if a.labels else f"{cfg['condition']}/{cfg['tag']}"
        row = {"run": run, "label": label, "n_gaussians": len(P), "off_surface_frac": float(1 - on.mean()),
               "off_surface_frac_opa>0.5": float(1 - on[opa > 0.5].mean()) if (opa > 0.5).any() else None}
        for axis, names in LABEL_NAMES.items():
            if axis not in gt:
                continue
            lab = gt[axis].astype(int)
            npts = np.bincount(lab, minlength=3)
            cnt = np.bincount(lab[nn[on]], minlength=3)
            cnt_o = np.bincount(lab[nn[on & (opa > 0.5)]], minlength=3)
            for k, nm in enumerate(names):
                row[f"density_{axis}_{nm}"] = float(cnt[k] / max(npts[k], 1))
                row[f"density_opa_{axis}_{nm}"] = float(cnt_o[k] / max(npts[k], 1))
                row[f"share_{axis}_{nm}"] = float(cnt[k] / max(cnt.sum(), 1))
        by_scene.setdefault(cfg["scene"], []).append(row)
        print(f"{label:34s} {len(P):8,d} Gaussians, off-surface {row['off_surface_frac']:.1%}; density per GT pt  "
              + "  ".join(f"{nm}:{row[f'density_curvature_{nm}']:.2f}" for nm in LABEL_NAMES["curvature"]) + " | "
              + "  ".join(f"{nm}:{row[f'density_proximity_{nm}']:.2f}" for nm in LABEL_NAMES["proximity"]))
    for scene, rows in by_scene.items():
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(od, f"{scene}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        axes_present = [ax_ for ax_ in LABEL_NAMES if f"density_{ax_}_{LABEL_NAMES[ax_][0]}" in rows[0]]
        fig, axes = plt.subplots(1, len(axes_present), figsize=(5 * len(axes_present), 3.6))
        for ax, axis in zip(np.atleast_1d(axes), axes_present):
            names = LABEL_NAMES[axis]
            x = np.arange(len(names))
            wdt = 0.8 / len(rows)
            for i, r in enumerate(rows):
                ax.bar(x + (i - (len(rows) - 1) / 2) * wdt, [r[f"density_{axis}_{n}"] for n in names], wdt,
                       label=f"{r['label']} ({r['n_gaussians'] / 1000:.0f}k)")
            ax.set_xticks(x)
            ax.set_xticklabels(names)
            ax.set_title(f"{axis}")
            ax.set_ylabel("Gaussians per GT surface sample (1 cm$^2$)")
        np.atleast_1d(axes)[-1].legend(fontsize=7)
        fig.suptitle(f"{scene}: where 3DGS puts its Gaussians (centres within {a.assign:.0f} cm of the laser surface)")
        fig.tight_layout()
        fig.savefig(os.path.join(od, f"fig_{scene}.png"), dpi=150)
        plt.close(fig)
    print(f"saved to {od}")


if __name__ == "__main__":
    main()
