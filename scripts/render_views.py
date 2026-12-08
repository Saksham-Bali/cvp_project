"""Render trained models side by side (colour and depth) from the cameras of a scene.

  python scripts/render_views.py --data DATA --scene Laboratory --cam-condition defocus_strong --views test \
      --runs runs/Laboratory/defocus_strong/vanilla/s0 runs/Laboratory/defocus_strong/psf_wide/s0 \
      --labels plain "blur kernel" --ref-run runs/Laboratory/sharp_control/vanilla/s0 --out outputs/views --photo

--views
  test                 the test split of --cam-condition
  names:0016,0004      these image names (extension optional)
  track:120            120 poses interpolated along the training cameras in capture order; writes orbit.mp4
                       (with --video) and three stills instead of per-view files

Each run directory must contain point_cloud.ply. Depth is coloured with turbo over the 2nd-98th percentile of the
reference run's depth (where its alpha > 0.5), one range per view and the same for every column; pixels with
alpha < 0.5 are black. Per view: <view>_<label>_rgb.png, <view>_<label>_depth.png and <view>_grid.jpg
(row 1 colour, row 2 depth, one column per run; --photo adds the real photo and the reference depth).
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.data import Camera, Scene  # noqa: E402
from cvp.ply_io import load_splats, render  # noqa: E402


def turbo(depth, alpha, lo, hi):
    import matplotlib
    cmap = matplotlib.colormaps["turbo"]
    x = np.clip((depth - lo) / max(hi - lo, 1e-9), 0, 1)
    rgb = (cmap(x)[..., :3] * 255).astype(np.uint8)
    rgb[alpha < 0.5] = 0
    return rgb


def font(size):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def grid(rows, labels, cell_w):
    """rows: list of lists of HxWx3 uint8 arrays (None = empty cell); labels on top of each column."""
    cells = [[None if c is None else Image.fromarray(c) for c in r] for r in rows]
    h0 = next(c for r in cells for c in r if c is not None)
    cell_h = round(h0.height * cell_w / h0.width)
    pad = max(28, cell_w // 14)
    ncol = max(len(r) for r in cells)
    sheet = Image.new("RGB", (ncol * cell_w, pad + len(cells) * cell_h), "white")
    d = ImageDraw.Draw(sheet)
    f = font(int(pad * 0.6))
    for j, lab in enumerate(labels):
        d.text((j * cell_w + 6, pad * 0.15), lab, fill="black", font=f)
    for i, r in enumerate(cells):
        for j, c in enumerate(r):
            if c is not None:
                sheet.paste(c.resize((cell_w, cell_h), Image.LANCZOS), (j * cell_w, pad + i * cell_h))
    return sheet


def track_cameras(sc, names, n):
    from scipy.spatial.transform import Rotation, Slerp
    cams = [sc.camera(x) for x in names]
    C = np.stack([c.center for c in cams])
    Rw = Rotation.from_matrix(np.stack([c.R.T for c in cams]))     # camera-to-world rotations
    s = np.linspace(0, len(cams) - 1, n)
    slerp = Slerp(np.arange(len(cams)), Rw)
    out = []
    for k, x in enumerate(s):
        i = min(int(np.floor(x)), len(cams) - 2)
        w = x - i
        c = (1 - w) * C[i] + w * C[i + 1]
        R = slerp([x]).as_matrix()[0].T
        ref = cams[0]
        out.append(Camera(f"track_{k:04d}", ref.K.copy(), ref.W, ref.H, R, -R @ c))
    return out


def view_list(sc, spec):
    if spec == "test":
        return [sc.camera(x) for x in sc.splits["test"]]
    if spec.startswith("names:"):
        want = spec.split(":", 1)[1].split(",")
        out = []
        for w in want:
            hit = [x for x in sc.cams if os.path.splitext(x)[0] == os.path.splitext(w)[0]]
            if not hit:
                raise SystemExit(f"view {w} not found in {sc.dir}")
            out.append(sc.camera(hit[0]))
        return out
    if spec.startswith("track:"):
        return track_cameras(sc, sc.splits["train"], int(spec.split(":")[1]))
    raise SystemExit(f"unknown --views {spec}")


def photo_of(sc, name):
    for sub in ("test", "val"):
        p = os.path.join(sc.dir, sub, name)
        if os.path.exists(p):
            return np.asarray(Image.open(p).convert("RGB"))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--cam-condition", required=True)
    ap.add_argument("--views", default="test")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--ref-run", default=None, help="depth colour range from this run (default: the first run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--photo", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--downscale", type=float, default=1.0)
    ap.add_argument("--cell-width", type=int, default=640)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    labels = a.labels or [os.path.basename(os.path.dirname(r.rstrip("/"))) for r in a.runs]
    assert len(labels) == len(a.runs), "one label per run"
    os.makedirs(a.out, exist_ok=True)

    sc = Scene(a.data, a.scene, a.cam_condition)
    cams = [c if a.downscale == 1 else c.scaled(a.downscale) for c in view_list(sc, a.views)]
    models = [load_splats(os.path.join(r, "point_cloud.ply"), a.device) for r in a.runs]
    ref_model = load_splats(os.path.join(a.ref_run, "point_cloud.ply"), a.device) if a.ref_run else models[0]
    track = a.views.startswith("track:")
    frames, stills = [], {}
    keep = {0, len(cams) // 2, len(cams) - 1}
    for k, cam in enumerate(cams):
        _, rd, _, ra = render(ref_model, cam.viewmat, cam.K, cam.W, cam.H, rgb=False)
        rd, ra = rd.cpu().numpy(), ra.cpu().numpy()
        sel = rd[ra > 0.5]
        lo, hi = (np.percentile(sel, 2), np.percentile(sel, 98)) if len(sel) else (0.0, 1.0)
        row_rgb, row_dep = [], []
        stem = os.path.splitext(cam.name)[0]
        for lab, m in zip(labels, models):
            img, dep, _, al = render(m, cam.viewmat, cam.K, cam.W, cam.H, rgb=True)
            rgb = (img.cpu().numpy() * 255).round().astype(np.uint8)
            dc = turbo(dep.cpu().numpy(), al.cpu().numpy(), lo, hi)
            row_rgb.append(rgb)
            row_dep.append(dc)
            if not track:
                safe = lab.replace(" ", "_").replace("/", "-")
                Image.fromarray(rgb).save(os.path.join(a.out, f"{stem}_{safe}_rgb.png"))
                Image.fromarray(dc).save(os.path.join(a.out, f"{stem}_{safe}_depth.png"))
        labs = list(labels)
        if a.photo and not track:
            ph = photo_of(sc, cam.name)
            if ph is not None and a.downscale != 1:
                ph = np.asarray(Image.fromarray(ph).resize((cam.W, cam.H), Image.LANCZOS))
            row_rgb.append(ph)
            row_dep.append(turbo(rd, ra, lo, hi))
            labs.append("photo / reference depth")
        if track:
            frames.append(np.concatenate(row_rgb, 1))
            if k in keep:
                stills[k] = grid([row_rgb, row_dep], labs, a.cell_width)
        else:
            grid([row_rgb, row_dep], labs, a.cell_width).save(os.path.join(a.out, f"{stem}_grid.jpg"), quality=92)
            print(f"{stem}: depth range {lo:.3f}-{hi:.3f} m", flush=True)
    if track:
        ks = sorted(stills)
        for nm, k in zip(("track_first", "track_middle", "track_last"), ks + ks[-1:] * (3 - len(ks))):
            stills[k].save(os.path.join(a.out, f"{nm}.jpg"), quality=92)
        if a.video:
            import imageio.v2 as imageio
            w = imageio.get_writer(os.path.join(a.out, "orbit.mp4"), fps=24, codec="libx264", quality=8,
                                   macro_block_size=16)
            for f in frames:          # pad to a multiple of 16 px (codec macro blocks)
                w.append_data(np.pad(f, ((0, -f.shape[0] % 16), (0, -f.shape[1] % 16), (0, 0))))
            w.close()
        print(f"track: {len(frames)} frames -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
