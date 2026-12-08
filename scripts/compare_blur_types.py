"""Motion blur vs defocus blur, side by side: one table and three figures from the generated result files.

  python scripts/compare_blur_types.py [--final outputs/final/final_numbers.json] [--stage1 outputs/stage1/summary.md]
      [--blur-measure outputs/blur_measure] [--fx-json fx.json | --fx 1397] [--out outputs/blur_types]

Inputs: final_numbers.json (scripts/final_numbers.py: per-scene F@5 of every run group, damage split, Gaussian counts,
deblur-first comparison), the Stage 1 summary of the published methods, and the per-patch blur measurements
(scripts/measure_blur.py: Gaussian sigma that maps the sharp reference onto the blurred photo, with laser depth).
Writes summary.md and table_blur_types.csv (Table R1), fig_blur_vs_depth.png, fig_levers_by_blur.png and
fig_damage_split.png.
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

SCENES = ["Ujikintoki", "Laboratory", "Popcorn", "Cupcake", "GearWorks", "Chocolate", "MilkCookie", "Limon"]
NAVY, RED, GREY = "#1F3A5F", "#C0392B", "#8C8C8C"
DENSIFICATION = ["B_b0.5", "Bminus_b0.5", "Brand_b0.5", "absgs", "adc_g1.3e-4", "mcmc_capB"]
LEVERS = {   # label -> (motion tag, defocus tag); None = not applicable
    "best densification change": ("<densification>", "<densification>"),
    "learned blur model, first start": ("traj", "psf"),
    "learned blur model, better start": ("traj_free_v2", "psf_wide"),
    "deblur first: Restormer": ("deblur_restormer", "deblur_restormer"),
    "deblur first: Richardson-Lucy (oracle kernel)": (None, "deblur_rl_oracle"),
    "oracle blur model": ("traj_oracle5_norot", "psf_oracle"),
    "wrong blur model": ("psf", "traj"),
}
STATED_PATH_M = 0.06


def stage1_sections(path):
    """{condition: {"best_geometry": (method, F5), "psnr_not_best_geometry": "k/8", "spearman": float}}"""
    out, cur = {}, None
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        m = re.match(r"## (\w+_\w+)\s", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, {"rows": []})
            continue
        if cur and line.startswith("| ") and not line.startswith("| method") and "---" not in line:
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) > 2 and re.match(r"[\d.]+ \[", c[2]):
                out[cur]["rows"].append((c[0], float(c[2].split()[0])))
        m = re.search(r"in \*\*(\d+/\d+)\*\* scenes", line)
        if cur and m:
            out[cur]["psnr_not_best_geometry"] = m.group(1)
        m = re.match(r"- (\w+_\w+): Spearman ([+-][\d.]+)", line)
        if m:
            out.setdefault(m.group(1), {"rows": []})["spearman"] = float(m.group(2))
    for c, d in out.items():
        if d["rows"]:
            d["best_geometry"] = max(d["rows"], key=lambda r: r[1])
    return out


def load_patches(folder, cond):
    rows = []
    for s in SCENES:
        p = os.path.join(folder, f"{s}_{cond}.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                rows.append((s, float(r["depth_m"]), float(r["sigma_px"])))
    return rows


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).correlation)


def lever_values(J, blur, tag):
    """(gap closed mean, per-scene gap closed list, n, tag used, set) for one lever, or None."""
    V = J[blur]["variants"]
    if tag == "<densification>":
        cands = [t for t in DENSIFICATION if t in V and V[t]["dev"]]
        if not cands:
            return None
        tag = max(cands, key=lambda t: V[t]["dev"]["gap_closed_mean"])
    if tag is None or tag not in V:
        return None
    a = V[tag]["all"] if V[tag]["all"] and V[tag]["all"]["n"] >= 8 else V[tag]["dev"]
    if not a:
        return None
    per = [V[tag]["per_scene"][s]["gap_closed"] for s in a["scenes"]]
    return a["gap_closed_mean"], per, a["n"], tag, "8 scenes" if a["n"] >= 8 else f"{a['n']} dev scene(s)"


def fmt(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def pct(x):
    return "—" if x is None else f"{100 * x:.0f} %"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", default="outputs/final/final_numbers.json")
    ap.add_argument("--stage1", default="outputs/stage1/summary.md")
    ap.add_argument("--blur-measure", default="outputs/blur_measure")
    ap.add_argument("--fx-json", default=None, help="{scene: fx in px at the working resolution}")
    ap.add_argument("--fx", type=float, default=1397.0, help="fx for scenes missing from --fx-json")
    ap.add_argument("--sfm-check", default="outputs/sfm_check", help="scripts/sfm_blur_check.py results <Scene>_<set>.json")
    ap.add_argument("--out", default="outputs/blur_types")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    os.makedirs(a.out, exist_ok=True)
    J = json.load(open(a.final))
    st1 = stage1_sections(a.stage1)
    fx = {s: a.fx for s in SCENES}
    if a.fx_json:
        fx.update(json.load(open(a.fx_json)))
    M, D = J["motion"], J["defocus"]

    # ---------------------------------------------------------------- blur size vs depth
    dpat = load_patches(a.blur_measure, "defocus_strong")
    mpat = load_patches(a.blur_measure, "motion_strong")
    dsc = {}
    for s in SCENES:
        z = np.array([r[1] for r in dpat if r[0] == s])
        g = np.array([r[2] for r in dpat if r[0] == s])
        if len(z):
            dsc[s] = {"sigma_median": float(np.median(g)), "spearman": spearman(z, g), "depth_median": float(np.median(z))}
    sm_path = os.path.join(a.blur_measure, "summary.md")           # the measurement's own per-scene numbers win
    if os.path.exists(sm_path):
        for line in open(sm_path, encoding="utf-8"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) > 5 and c[0] == "defocus_strong" and c[1] in dsc:
                dsc[c[1]]["sigma_median"] = float(c[3].split("/")[1])
                dsc[c[1]]["spearman"] = float(c[5])
    mdepth = {s: float(np.median([r[1] for r in mpat if r[0] == s])) for s in SCENES if any(r[0] == s for r in mpat)}
    mb = {}
    for s in SCENES:
        L = M["per_scene"][s].get("v2_path_cm")
        if s in mdepth and L:
            mb[s] = {"v2_path_cm": L, "b_v2_px": fx[s] * L / 100 / mdepth[s],
                     "b_stated_px": fx[s] * STATED_PATH_M / mdepth[s], "depth_median": mdepth[s]}

    # ---------------------------------------------------------------- Table R1
    def rng(v):
        v = [x for x in v if x is not None]
        return f"{np.mean(v):.3f} ({min(v):.3f}–{max(v):.3f})" if v else "—"

    dd = [D["per_scene"][s]["damage"] for s in SCENES]
    rows = [("How the blur was made", "synthesised: camera dolly along the track during the exposure",
             "real optical misfocus", "RealX3D")]
    if dsc:
        sm = [d["sigma_median"] for d in dsc.values()]
        sp = [d["spearman"] for d in dsc.values()]
        dline = (f"Gaussian σ median {np.median(sm):.1f} px (scenes {min(sm):.1f}–{max(sm):.1f}); "
                 f"Spearman(σ, depth) {min(sp):+.2f} to {max(sp):+.2f}: nearly constant with depth")
    else:
        dline = "—"
    if mb:
        bv = [m["b_v2_px"] for m in mb.values()]
        bs = [m["b_stated_px"] for m in mb.values()]
        mline = (f"length b = fx·L/Z at each scene's median depth: {np.median(bs):.0f} px for the stated "
                 f"{STATED_PATH_M * 100:.0f} cm path ({min(bs):.0f}–{max(bs):.0f}), {np.median(bv):.0f} px for the learned "
                 f"path ({min(bv):.0f}–{max(bv):.0f}); falls as 1/Z")
    else:
        mline = "—"
    rows.append(("Blur size and its dependence on depth", mline, dline, "blur_measure CSVs; v2 path lengths; fx"))
    rows.append(("Damage: sharp − plain F@5, mean (range), 8 scenes",
                 f"{M['damage_mean_8']:.3f} ({M['damage_min']:.3f}–{M['damage_max']:.3f})", rng(dd), "final_numbers"))
    for lab, key in (("all surfaces", "all"), ("strong texture", "texture_high"), ("weak texture", "texture_low")):
        ms, ds = M["damage_split"][key], D.get("damage_split", {}).get(key)
        rows.append((f"Loss at 2 cm, {lab}: precision / recall",
                     f"{ms['P@2cm']:.3f} / {ms['R@2cm']:.3f}",
                     f"{ds['P@2cm']:.3f} / {ds['R@2cm']:.3f}" if ds else "—", "final_numbers damage split"))
    G = J.get("gaussians")
    if G:
        rows.append(("Gaussians: sharp / plain (mean of 8)", f"{G['ratio_sharp_to_plain']['motion']:.2f}×",
                     f"{G['ratio_sharp_to_plain']['defocus']:.2f}×", "final_numbers"))
    for cond_lab, key in (("Stage 1: PSNR–F@5 Spearman (scene-centred)", "spearman"),
                          ("Stage 1: best-PSNR method ≠ best-geometry method", "psnr_not_best_geometry")):
        rows.append((cond_lab, str(st1.get("motion_strong", {}).get(key, "—")),
                     str(st1.get("defocus_strong", {}).get(key, "—")), "stage1 summary"))
    bg = lambda c: (f"{st1[c]['best_geometry'][0]} {st1[c]['best_geometry'][1]:.3f}"   # noqa: E731
                    if c in st1 and "best_geometry" in st1[c] else "—")
    rows.append(("Stage 1: best published method by geometry (F@5)", bg("motion_strong"), bg("defocus_strong"),
                 "stage1 summary"))
    for lab, (tm, td) in LEVERS.items():
        cells = []
        for blur, t in (("motion", tm), ("defocus", td)):
            v = lever_values(J, blur, t)
            if v is None:
                cells.append("pending" if t and t.startswith("deblur_") else "—")
                continue
            g, _, n, tag, where = v
            agg = J[blur]["variants"][tag]["all" if n >= 8 else "dev"]
            ci = (f" [{agg['ci_lo']:+.3f}, {agg['ci_hi']:+.3f}]" if agg.get("ci_lo") is not None else "")
            cells.append(f"`{tag}`: ΔF@5 {agg['dF5_mean']:+.3f}{ci}, {agg['n_better']}/{n} better, {pct(g)} of the damage "
                         f"({where}), ΔPSNR {agg['dPSNR_mean']:+.2f} dB")
        rows.append((lab, cells[0], cells[1], "final_numbers"))
    sfm = {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.sfm_check, "*.json")))}

    def sfm_cell(cond):
        out = []
        for s in SCENES:
            sh, b = sfm.get(f"{s}_sharp"), sfm.get(f"{s}_{cond}")
            if not b:
                continue
            txt = (f"{s}: {b['registered']}/{b['total']} registered, {b['points']} points"
                   + (f" (sharp photos {sh['points']})" if sh else "") + f", ATE {b['ate_rms_cm']:.2f} cm"
                   + (f" (sharp {sh['ate_rms_cm']:.2f})" if sh else ""))
            for k, v in sfm.items():
                if k.startswith(f"{s}_{cond}_") and "ate_rms_cm" in v:
                    lab = k[len(f"{s}_{cond}_"):]
                    txt += (f"; {lab}: {v['points']} points, ATE {v['ate_rms_cm']:.2f} cm" if lab != "joint" else
                            f"; blurred camera {v['offset_median_cm']:.2f} cm from its sharp twin (median), "
                            f"cos to the previous camera {v['offset_cos_to_previous_median']:.2f}")
            out.append(txt)
        return "; ".join(out) if out else "pending"
    rows.append(("COLMAP (pycolmap, CPU) on the blurred photos", sfm_cell("motion_strong"), sfm_cell("defocus_strong"),
                 "scripts/sfm_blur_check.py"))
    with open(os.path.join(a.out, "table_blur_types.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "strong motion", "strong defocus", "source"])
        w.writerows(rows)

    # ---------------------------------------------------------------- Figure R1-b: blur vs depth
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.9), sharey=False)
    if dpat:
        z = np.array([r[1] for r in dpat])
        g = np.array([r[2] for r in dpat])
        jit = np.random.default_rng(0).uniform(-0.25, 0.25, len(g))      # sigma is measured on a 0.5 px grid
        ax1.scatter(z, g + jit, s=2, c=GREY, alpha=0.25, linewidths=0, rasterized=True)
        bins = np.arange(np.floor(z.min()), np.ceil(z.max()) + 0.5, 0.5)
        k = np.digitize(z, bins)
        cen = [(bins[i - 1] + 0.25, np.median(g[k == i])) for i in range(1, len(bins)) if (k == i).sum() >= 30]
        ax1.plot(*zip(*cen), c=RED, lw=2, label="median per 0.5 m")
        ax1.axhline(np.median(g), c=NAVY, lw=1, ls="--", label=f"constant {np.median(g):.1f} px")
        ax1.set_ylim(0, 14)
        ax1.legend(frameon=False, fontsize=8, loc="lower right")
    ax1.set_xlabel("laser depth (m)")
    ax1.set_ylabel("defocus σ (px)")
    ax1.set_title("Defocus: measured, 8 scenes", fontsize=10)
    Z = np.linspace(1, 6, 200)
    if mb:
        lo = np.percentile([r[1] for r in mpat], 10)
        hi = np.percentile([r[1] for r in mpat], 90)
        ax2.axvspan(lo, hi, color=GREY, alpha=0.15, lw=0)
        ax2.text((lo + hi) / 2, 0.02, "scene depths\n(p10–p90)", transform=ax2.get_xaxis_transform(), ha="center",
                 va="bottom", fontsize=7, color="#555555")
        for k, (s, m) in enumerate(mb.items()):
            ax2.plot(Z, fx[s] * m["v2_path_cm"] / 100 / Z, c=RED, lw=1, alpha=0.6,
                     label="learned path, one per scene" if k == 0 else None)
        f0 = float(np.median(list(fx.values())))
        ax2.plot(Z, f0 * STATED_PATH_M / Z, c=NAVY, lw=2, label=f"stated {STATED_PATH_M * 100:.0f} cm path")
        ax2.legend(frameon=False, fontsize=8, loc="upper right")
    ax2.set_xlabel("depth Z (m)")
    ax2.set_ylabel("blur length b = fx·L/Z (px)")
    ax2.set_title("Motion: predicted from path length", fontsize=10)
    ax2.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_blur_vs_depth.png"), dpi=300)
    plt.close(fig)

    # ---------------------------------------------------------------- Figure R1-c: levers
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharex=True)
    labs = list(LEVERS)
    for ax, blur, col in ((axes[0], "motion", NAVY), (axes[1], "defocus", RED)):
        for i, lab in enumerate(labs):
            v = lever_values(J, blur, LEVERS[lab][0 if blur == "motion" else 1])
            y = len(labs) - 1 - i
            if v is None:
                ax.text(2, y, "not run" if LEVERS[lab][0 if blur == "motion" else 1] else "n/a", va="center",
                        fontsize=7, color=GREY)
                continue
            g, per, n, tag, _ = v
            ax.barh(y, 100 * g, height=0.6, color=col, alpha=0.85, edgecolor="white",
                    hatch="///" if "oracle" in lab else None)
            ax.scatter(100 * np.array(per), np.full(len(per), y), s=9, c="black", zorder=3, linewidths=0)
            ax.text(1.0, y, f" n={n}", va="center", fontsize=7, color="#333333", transform=ax.get_yaxis_transform())
        ax.axvline(0, c="black", lw=0.8)
        ax.axvline(100, c=GREY, lw=1, ls="--")
        ax.set_title(f"strong {blur}", fontsize=10)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs[::-1] if ax is axes[0] else [], fontsize=8)
    axes[1].text(100, len(labs) - 0.4, "sharp photos", fontsize=7, color=GREY, ha="right")
    fig.supxlabel("share of the blur damage recovered (%); bar = mean, dots = scenes, hatched = oracle", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_levers_by_blur.png"), dpi=300)
    plt.close(fig)

    # ---------------------------------------------------------------- damage split
    if D.get("damage_split"):
        fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), sharey=True)
        for ax, (key, lab) in zip(axes, (("all", "all surfaces"), ("texture_high", "strong texture"),
                                         ("texture_low", "weak texture"))):
            xs = np.arange(6)
            ks = ["P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm"]
            ax.bar(xs - 0.2, [M["damage_split"][key][k] for k in ks], 0.38, color=NAVY, label="motion")
            ax.bar(xs + 0.2, [D["damage_split"][key][k] for k in ks], 0.38, color=RED, label="defocus")
            ax.set_xticks(xs)
            ax.set_xticklabels(["P2", "R2", "P5", "R5", "P10", "R10"], fontsize=8)
            ax.set_title(lab, fontsize=9)
        axes[0].set_ylabel("loss vs sharp photos")
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "fig_damage_split.png"), dpi=300)
        plt.close(fig)

    # ---------------------------------------------------------------- summary.md
    L = ["# Motion blur vs defocus blur (RealX3D, strong level, 8 scenes)", "",
         f"Generated by scripts/compare_blur_types.py from {a.final} ({J.get('n_runs')} runs), {a.stage1} and "
         f"{a.blur_measure}. Gap closed = (model − plain) / (sharp − plain), F@5 against the laser scan. Losses are "
         f"sharp-photo run minus plain blurred run. fx (px): " + ", ".join(f"{s} {fx[s]:.0f}" for s in SCENES) + ".", "",
         "## Table R1", "", "| item | strong motion | strong defocus |", "|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} |" for r in rows]
    L += ["", "## Per scene: blur size", "", "| scene | defocus σ median px | Spearman(σ, depth) | median depth m | "
          "v2 path cm | motion b (v2 path) px | motion b (6 cm) px |", "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        d, m = dsc.get(s, {}), mb.get(s, {})
        L.append(f"| {s} | {fmt(d.get('sigma_median'), 1)} | {fmt(d.get('spearman'), 2, True)} | "
                 f"{fmt(m.get('depth_median'), 2)} | {fmt(m.get('v2_path_cm'), 1)} | {fmt(m.get('b_v2_px'), 0)} | "
                 f"{fmt(m.get('b_stated_px'), 0)} |")
    L += ["", "## Figure captions", "",
          "- fig_blur_vs_depth.png: left, measured defocus σ of every 96 px patch against its laser depth (grey, 8 scenes; σ is searched up to 12 px, so the top row is capped; "
          "jittered by ±0.25 px because σ is measured on a 0.5 px grid), the median per 0.5 m depth bin and the constant "
          "fit. Right, the motion blur length predicted from the camera path, b = fx·L/Z, for the path stated by the "
          "dataset and for each scene's learned path; the shaded band is the depth range the scenes cover.",
          "- fig_levers_by_blur.png: share of the blur damage each change recovers (bar = mean over scenes, dots = "
          "scenes, n printed); hatched bars are oracles (they use the true blur); the dashed line is training on the "
          "sharp photos.",
          "- fig_damage_split.png: precision (P) and recall (R) lost to the blur at 2, 5 and 10 cm, mean of 8 scenes "
          "(plain blurred run minus the sharp-photo run)."]
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:len(rows) + 6]))


if __name__ == "__main__":
    main()
