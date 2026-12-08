"""Geometry scores without a laser scan: trained models against the points triangulated from the sharp photos.

  python scripts/eval_sharp_ref.py --data DATA --condition motion_deblurnerf --scene blurball \
      --runs runs/blurball/motion_deblurnerf/*/s0 --out outputs/deblurnerf/blurball

Needs <scene>/sharp_ref.npz from scripts/sharp_reference.py. For every model (point_cloud.ply in each run folder):

1. Depth agreement. The model is rendered at the sharp photos. At every pixel where a sharp-photo point was observed,
   the rendered depth is compared with the depth of that point. agree@T = share of observations whose rendered depth
   is within T of the point (pixels the model leaves empty, alpha <= 0.5, count as misses).
2. Completeness. The model is rendered at all photos (train + test), the depths are fused with the same multi-view
   check as for RealX3D (cvp.geom.fuse_depths) and complete@T = share of sharp-photo points with a fused model point
   within T.
3. If <scene>/blurred_sfm.npz exists, the points that SfM triangulates from the blurred photos get the same
   completeness score, as a non-learned reference.

Distances are in scene units: scripts/prepare_llff_scene.py scales every scene to a median depth of 2 m, so 2, 5 and
10 cm are 1 %, 2.5 % and 5 % of the median depth. Writes sharp_ref_geometry.json in each run folder and
<out>/geometry.md, <out>/geometry.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import Scene  # noqa: E402
from cvp.geom import fuse_depths  # noqa: E402

TAUS = (0.02, 0.05, 0.10)


def load_ref(scene_dir):
    z = np.load(os.path.join(scene_dir, "sharp_ref.npz"))
    return z["xyz"], {"name": z["obs_name"], "u": z["obs_u"], "v": z["obs_v"], "point": z["obs_point"]}


def depth_agreement(xyz, obs, cams, depths, alphas, taus=TAUS):
    dz = []
    for name in np.unique(obs["name"]):
        if name not in depths:
            continue
        sel = obs["name"] == name
        cam = cams[name]
        D, A = depths[name], alphas[name]
        H, W = D.shape
        u = np.floor(obs["u"][sel]).astype(int)
        v = np.floor(obs["v"][sel]).astype(int)
        z = cam.project(xyz[obs["point"][sel]])[2]
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        d = np.full(len(z), np.inf)
        idx = np.where(ok)[0]
        hit = A[v[idx], u[idx]] > 0.5
        d[idx[hit]] = np.abs(D[v[idx[hit]], u[idx[hit]]] - z[idx[hit]])
        dz.append(d)
    dz = np.concatenate(dz) if dz else np.zeros(0)
    if not len(dz):
        return {"n_obs": 0}
    fin = np.isfinite(dz)
    out = {"n_obs": int(len(dz)), "coverage": float(fin.mean()),
           "median_abs_dz_cm": float(np.median(dz[fin]) * 100) if fin.any() else None}
    for t in taus:
        out[f"agree@{int(round(t * 100))}cm"] = float((dz < t).mean())
    return out


def completeness(ref, P, taus=TAUS):
    if not len(P) or not len(ref):
        return {"n_points": int(len(P))}
    d, _ = cKDTree(P).query(ref, distance_upper_bound=1.0)
    out = {"n_points": int(len(P)), "median_ref_to_model_cm": float(np.median(np.minimum(d, 1.0)) * 100)}
    for t in taus:
        out[f"complete@{int(round(t * 100))}cm"] = float((d < t).mean())
    return out


def score_run(run, sc, xyz, obs, names_all, names_test, device, stride, max_rel_std, voxel, ds=1.0):
    from cvp.ply_io import load_splats, render
    import torch
    sp = load_splats(os.path.join(run, "point_cloud.ply"), device)
    depths, alphas, masks = {}, {}, {}
    for n in names_all:
        cam = sc.camera(n, ds)
        _, dep, std, al = render(sp, cam.viewmat, cam.K, cam.W, cam.H, rgb=False)
        dep, std, al = dep.cpu().numpy(), std.cpu().numpy(), al.cpu().numpy()
        depths[n], alphas[n] = dep, al
        masks[n] = (al > 0.5) & (std <= max_rel_std * np.maximum(dep, 1e-6))
    del sp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cams = {n: sc.camera(n, ds) for n in names_all}
    obs = dict(obs, u=obs["u"] / ds, v=obs["v"] / ds)
    res = {"depth": depth_agreement(xyz, obs, {n: cams[n] for n in names_test},
                                    {n: depths[n] for n in names_test}, {n: alphas[n] for n in names_test})}
    P = fuse_depths([cams[n] for n in names_all], [np.where(masks[n], depths[n], 0).astype(np.float32)
                                                   for n in names_all],
                    [masks[n] for n in names_all], stride=stride, min_consistent=2, tol_abs=0.02, tol_rel=0.02,
                    voxel=voxel)
    res["cloud"] = completeness(xyz, P)
    np.save(os.path.join(run, "fused_points.npy"), P.astype(np.float32))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders (with point_cloud.ply)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max-rel-std", type=float, default=0.05)
    ap.add_argument("--voxel", type=float, default=0.005)
    ap.add_argument("--downscale", type=float, default=1.0, help="render at 1/downscale of the training resolution")
    a = ap.parse_args()

    sc = Scene(a.data, a.scene, a.condition)
    xyz, obs = load_ref(sc.dir)
    names_test = [n for n in sc.splits["test"] if n in sc.cams]
    names_all = [n for n in sc.splits["train"] if n in sc.cams] + names_test
    print(f"reference: {len(xyz)} points, {len(obs['name'])} observations in {len(names_test)} sharp photos", flush=True)
    if len(xyz) < 200:
        print(f"WARNING: only {len(xyz)} reference points; the scores below are noisy", flush=True)
    os.makedirs(a.out, exist_ok=True)
    rows = {}
    for run in a.runs:
        if not os.path.exists(os.path.join(run, "point_cloud.ply")):
            print(f"skip {run}: no point_cloud.ply")
            continue
        t0 = time.time()
        tag = os.path.basename(os.path.dirname(os.path.normpath(run)))
        r = score_run(run, sc, xyz, obs, names_all, names_test, a.device, a.stride, a.max_rel_std, a.voxel, a.downscale)
        json.dump(r, open(os.path.join(run, "sharp_ref_geometry.json"), "w"), indent=1)
        rows[tag] = r
        print(f"{tag}: {r} ({time.time() - t0:.0f} s)", flush=True)
    bpath = os.path.join(sc.dir, "blurred_sfm.npz")
    if os.path.exists(bpath):
        rows["sfm_points_from_blurred_photos"] = {"cloud": completeness(xyz, np.load(bpath)["xyz"])}

    base = rows.get("vanilla", {}).get("depth", {}).get("agree@5cm")
    lines = [f"# Geometry against the sharp-photo points: {a.scene} ({a.condition})", "",
             f"Reference: {len(xyz)} points triangulated from {len(names_test)} sharp photos with the known poses "
             f"({len(obs['name'])} observations). Scene scaled to a median depth of 2 m.", "",
             "| model | agree@2cm | agree@5cm | agree@10cm | d agree@5 vs plain | median abs dz (cm) | coverage "
             "| complete@5cm |", "|---|---|---|---|---|---|---|---|"]

    def f(x, p=3):
        return "-" if x is None else f"{x:.{p}f}"

    for tag, r in rows.items():
        d, c = r.get("depth", {}), r.get("cloud", {})
        delta = (d["agree@5cm"] - base) if (base is not None and "agree@5cm" in d) else None
        lines.append(f"| {tag} | {f(d.get('agree@2cm'))} | {f(d.get('agree@5cm'))} | {f(d.get('agree@10cm'))} | "
                     f"{'-' if delta is None else f'{delta:+.3f}'} | {f(d.get('median_abs_dz_cm'), 2)} | "
                     f"{f(d.get('coverage'))} | {f(c.get('complete@5cm'))} |")
    open(os.path.join(a.out, "geometry.md"), "w").write("\n".join(lines) + "\n")
    json.dump({"n_ref_points": int(len(xyz)), "n_obs": int(len(obs["name"])), "runs": rows},
              open(os.path.join(a.out, "geometry.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
