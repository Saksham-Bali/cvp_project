"""Qualitative figure from the preview strips that scripts/train_gsplat.py saves for every run.

A preview strip is previews/<view>_input-render-sharp-depth.jpg: four panels side by side (blurred input, render of the
trained model, sharp reference photo, rendered depth coloured per image). This script cuts the panels and lays out,
per scene and blur type, one row: input | plain 3DGS | blur-aware model | sharp-photo 3DGS | sharp photo, followed by
the depth of the three models.

  python scripts/figure_previews.py --root outputs/previews_sel --scenes Laboratory Cupcake --view 0001 \
      --results results_json/runs --out outputs/blur_types/fig_qualitative.png

--root holds either <scene>/<condition>/<tag>/<view>.jpg or the run folders <scene>/<condition>/<tag>/s0/previews/.
The plain model is vanilla_seed2 when its preview exists, else vanilla. Each panel is labelled with the F@5 of that
very run (from <results>/<scene>/<condition>/<tag>/s0/geometry.json).
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROWS = (("motion_strong", "strong motion", "traj_free_v2", "blur model (exposure path)"),
        ("defocus_strong", "strong defocus", "psf_wide", "blur model (defocus kernel)"))
SHARP = ("motion_strong", "sharp_control")


def strip(root, scene, cond, tag, view):
    for p in (os.path.join(root, scene, cond, tag, f"{view}.jpg"),
              *sorted(glob.glob(os.path.join(root, scene, cond, tag, "s0", "previews", f"{view}_*.jpg")))):
        if os.path.exists(p):
            im = np.asarray(Image.open(p).convert("RGB"))
            w = im.shape[1] // 4
            return [im[:, k * w:(k + 1) * w] for k in range(4)]
    return None


def f5(results, scene, cond, tag):
    p = os.path.join(results, scene, cond, tag, "s0", "geometry.json")
    return json.load(open(p))["overall"]["F@5cm"] if os.path.exists(p) else None


def font(size):
    for f in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--view", default="0001")
    ap.add_argument("--results", default="results_json/runs")
    ap.add_argument("--cell", type=int, default=360, help="panel width in px")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    heads = ["blurred input", "plain 3DGS", "blur-aware model", "sharp-photo 3DGS", "sharp photo",
             "depth: plain", "depth: blur-aware", "depth: sharp-photo"]
    rows, labels, side = [], [], []
    for scene in a.scenes:
        sh = strip(a.root, scene, *SHARP, a.view)
        for cond, cname, best, _ in ROWS:
            plain_tag = "vanilla_seed2" if strip(a.root, scene, cond, "vanilla_seed2", a.view) else "vanilla"
            pl, bm = strip(a.root, scene, cond, plain_tag, a.view), strip(a.root, scene, cond, best, a.view)
            if pl is None or bm is None or sh is None:
                print(f"missing preview for {scene} {cond}: plain {pl is not None}, {best} {bm is not None}, "
                      f"sharp {sh is not None}")
                continue
            rows.append([pl[0], pl[1], bm[1], sh[1], pl[2], pl[3], bm[3], sh[3]])
            fs = [f5(a.results, scene, cond, plain_tag), f5(a.results, scene, cond, best), f5(a.results, scene, *SHARP)]
            fmt = lambda x: "" if x is None else f"F@5 {x:.3f}"            # noqa: E731
            labels.append(["", f"{plain_tag}  {fmt(fs[0])}", f"{best}  {fmt(fs[1])}", f"sharp_control  {fmt(fs[2])}",
                           "", "", "", ""])
            side.append(f"{scene}\n{cname}")
    if not rows:
        raise SystemExit("no complete row")
    h0, w0 = rows[0][0].shape[:2]
    cw, ch = a.cell, round(h0 * a.cell / w0)
    head_h, lab_h, side_w, gap = 40, 26, 170, 6
    W = side_w + 8 * cw + gap
    H = head_h + len(rows) * (ch + lab_h)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    fh, fl = font(17), font(14)
    xs = [side_w + k * cw + (gap if k >= 5 else 0) for k in range(8)]
    for k, h in enumerate(heads):
        d.text((xs[k] + 4, 10), h, fill="black", font=fh)
    for i, (r, lab, s) in enumerate(zip(rows, labels, side)):
        y = head_h + i * (ch + lab_h)
        d.multiline_text((8, y + ch // 2 - 20), s, fill="black", font=fh, spacing=6)
        for k, p in enumerate(r):
            sheet.paste(Image.fromarray(p).resize((cw, ch), Image.LANCZOS), (xs[k], y))
            if lab[k]:
                d.text((xs[k] + 4, y + ch + 4), lab[k], fill="#333333", font=fl)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sheet.save(a.out, dpi=(300, 300))
    print(f"{a.out}: {len(rows)} rows; depth colours are scaled per image")


if __name__ == "__main__":
    main()
