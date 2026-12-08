"""Reference geometry for a scene without a laser scan: 3D points triangulated from its sharp photos only.

  python scripts/sharp_reference.py --data DATA --condition motion_deblurnerf --scene blurball

The held-out test photos of a Deblur-NeRF scene are sharp. Their camera poses are already known (they were solved
together with the blurred photos, so they live in the same frame as every trained model). SIFT features are matched
between the sharp photos only (pycolmap, CPU), matches are chained into tracks, and each track is triangulated with
the known poses (linear triangulation, then the worst observation is dropped while the reprojection error is above
--max-err px). A point is kept if it is seen in >= 2 photos, lies in front of them, has reprojection error
<= --max-err px and a triangulation angle >= --min-angle degrees.

The same procedure on the blurred training photos gives the cloud that plain SfM gets from the blurred photos;
it is compared with the sharp-photo cloud in the json.

Writes <data>/data_4/<condition>/<scene>/sharp_ref.npz (xyz, track length, error, and every observation:
photo name, u, v, point index), blurred_sfm.npz, and sharp_ref.json with the counts.
"""
import argparse
import json
import os
import sqlite3
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import Scene  # noqa: E402

PAIR_BASE = 2147483647


def match_photos(image_dir, names, work):
    """SIFT + exhaustive matching. Returns ({name: keypoints [N,2]}, [(name_a, name_b, matches [M,2])])."""
    import pycolmap
    db = os.path.join(work, "database.db")
    if os.path.exists(db):
        os.remove(db)
    eo = pycolmap.FeatureExtractionOptions()
    eo.use_gpu = False
    eo.max_image_size = 3200
    try:                                   # more (weaker) features: the sharp set has only a few photos
        eo.sift.peak_threshold = 0.6 * eo.sift.peak_threshold
        eo.sift.max_num_features = 16384
    except AttributeError:
        pass
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "SIMPLE_PINHOLE"
    pycolmap.extract_features(db, image_dir, image_names=list(names), camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=ro, extraction_options=eo)
    pycolmap.match_exhaustive(db)
    con = sqlite3.connect(db)
    id2name = dict(con.execute("SELECT image_id, name FROM images"))
    kps = {}
    for iid, rows, cols, data in con.execute("SELECT image_id, rows, cols, data FROM keypoints"):
        if rows:
            kps[id2name[iid]] = np.frombuffer(data, np.float32).reshape(rows, cols)[:, :2].astype(np.float64)
    pairs = []
    for pid, rows, cols, data in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries"):
        if not rows or data is None:
            continue
        b = pid % PAIR_BASE
        a = (pid - b) // PAIR_BASE
        pairs.append((id2name[a], id2name[b], np.frombuffer(data, np.uint32).reshape(rows, cols).astype(np.int64)))
    con.close()
    return kps, pairs


def build_tracks(pairs):
    """Union-find over (photo, keypoint) nodes; tracks that see one photo twice are dropped."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for na, nb, m in pairs:
        for i, j in m:
            ra, rb = find((na, int(i))), find((nb, int(j)))
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    tracks = []
    for g in groups.values():
        photos = [n for n, _ in g]
        if len(g) >= 2 and len(set(photos)) == len(photos):
            tracks.append(g)
    return tracks


def triangulate(Ps, uv):
    """Linear (DLT) triangulation of one point from 3x4 projection matrices and pixel coordinates."""
    A = []
    for P, (u, v) in zip(Ps, uv):
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    X = Vt[-1]
    return X[:3] / X[3] if abs(X[3]) > 1e-12 else None


def reproject(P, X):
    x = P @ np.append(X, 1.0)
    return x[:2] / x[2], x[2]


def triangulate_tracks(tracks, kps, cams, max_err=1.0, min_angle=2.0):
    """Returns xyz [N,3], track length [N], max reprojection error [N] and observations (name, u, v, point idx)."""
    # COLMAP keypoints and Camera.project share the convention that the centre of the top-left pixel is (0.5, 0.5)
    Pm = {n: c.K @ np.hstack([c.R, c.t[:, None]]) for n, c in cams.items()}
    xyz, tl, errs, on, ou, ov, oi = [], [], [], [], [], [], []
    for g in tracks:
        obs = [(n, kps[n][k]) for n, k in g if n in Pm]
        while len(obs) >= 2:
            X = triangulate([Pm[n] for n, _ in obs], [p for _, p in obs])
            if X is None:
                break
            e, z = [], []
            for n, p in obs:
                q, d = reproject(Pm[n], X)
                e.append(np.linalg.norm(q - p))
                z.append(d)
            if min(z) <= 0:
                break
            if max(e) <= max_err:
                C = [cams[n].center for n, _ in obs]
                rays = [(X - c) / np.linalg.norm(X - c) for c in C]
                ang = max(np.degrees(np.arccos(np.clip(r1 @ r2, -1, 1)))
                          for i, r1 in enumerate(rays) for r2 in rays[i + 1:])
                if ang >= min_angle:
                    k = len(xyz)
                    xyz.append(X)
                    tl.append(len(obs))
                    errs.append(max(e))
                    for n, p in obs:
                        on.append(n)
                        ou.append(p[0])
                        ov.append(p[1])
                        oi.append(k)
                break
            obs.pop(int(np.argmax(e)))
    return (np.asarray(xyz, np.float64).reshape(-1, 3), np.asarray(tl, np.int32), np.asarray(errs, np.float32),
            {"name": np.asarray(on), "u": np.asarray(ou, np.float64), "v": np.asarray(ov, np.float64),
             "point": np.asarray(oi, np.int64)})


def cloud_from(sc, split, work, max_err, min_angle):
    names = [n for n in sc.splits[split] if n in sc.cams]
    image_dir = os.path.join(sc.dir, split)
    kps, pairs = match_photos(image_dir, names, work)
    tracks = build_tracks(pairs)
    xyz, tl, err, obs = triangulate_tracks(tracks, kps, {n: sc.cams[n] for n in names}, max_err, min_angle)
    return names, xyz, tl, err, obs, len(tracks)


def compare(blur, ref, taus=(0.02, 0.05, 0.10)):
    """Distances between the blurred-photo cloud and the sharp-photo cloud, both ways."""
    if not len(blur) or not len(ref):
        return {}
    d_b, _ = cKDTree(ref).query(blur)
    d_r, _ = cKDTree(blur).query(ref)
    out = {"median_blur_to_sharp_cm": float(np.median(d_b) * 100), "median_sharp_to_blur_cm": float(np.median(d_r) * 100)}
    for t in taus:
        out[f"blur_within_{int(t * 100)}cm_of_sharp"] = float((d_b < t).mean())
        out[f"sharp_within_{int(t * 100)}cm_of_blur"] = float((d_r < t).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--max-err", type=float, default=1.0, help="max reprojection error (px)")
    ap.add_argument("--min-angle", type=float, default=2.0, help="min triangulation angle (degrees)")
    ap.add_argument("--no-blurred", action="store_true", help="skip the blurred-photo cloud")
    a = ap.parse_args()

    sc = Scene(a.data, a.scene, a.condition)
    info = {"scene": a.scene, "condition": a.condition, "max_err_px": a.max_err, "min_angle_deg": a.min_angle}
    with tempfile.TemporaryDirectory() as work:
        names, xyz, tl, err, obs, nt = cloud_from(sc, "test", work, a.max_err, a.min_angle)
        np.savez(os.path.join(sc.dir, "sharp_ref.npz"), xyz=xyz, track_len=tl, err=err,
                 obs_name=obs["name"], obs_u=obs["u"], obs_v=obs["v"], obs_point=obs["point"])
        depth = np.concatenate([sc.cams[n].project(xyz)[2] for n in names]) if len(xyz) else np.zeros(0)
        info["sharp"] = {"photos": len(names), "tracks": nt, "points": int(len(xyz)),
                         "points_seen_3plus": int((tl >= 3).sum()), "observations": int(len(obs["name"])),
                         "median_depth": float(np.median(depth)) if len(depth) else None}
        print(f"sharp photos: {len(names)}, {len(xyz)} points ({int((tl >= 3).sum())} seen in >= 3 photos)", flush=True)
        if not a.no_blurred:
            bn, bxyz, btl, berr, bobs, bnt = cloud_from(sc, "train", work, a.max_err, a.min_angle)
            np.savez(os.path.join(sc.dir, "blurred_sfm.npz"), xyz=bxyz, track_len=btl, err=berr)
            info["blurred"] = {"photos": len(bn), "tracks": bnt, "points": int(len(bxyz)),
                               "points_seen_3plus": int((btl >= 3).sum())}
            info["blurred_vs_sharp"] = compare(bxyz, xyz)
            print(f"blurred photos: {len(bn)}, {len(bxyz)} points; {info['blurred_vs_sharp']}", flush=True)
    json.dump(info, open(os.path.join(sc.dir, "sharp_ref.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
