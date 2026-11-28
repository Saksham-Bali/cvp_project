"""Stage 1 across scenes: per-stratum geometry of RealX3D's published methods, with statistics.

Reads outputs/<Scene>/published/summary.csv (written by eval_published.py) for every scene given
and, per blur condition, produces (outputs/stage1/):
  table_strata_<cond>.csv       mean F@5cm per method and stratum over scenes, 95% bootstrap CI, sign info
  fig_strata_<cond>.png         Fig 3: x = stratum, y = mean F@5cm (+-95% CI), one line per method
  fig_psnr_vs_f5.png            does image quality predict geometry? (scene-centred, all conditions)
  fig_rank_<cond>.png           per scene: rank by PSNR vs rank by F@5cm (overall and hardest strata)
  interaction.csv               Q1 interaction tests: is a method's gain over 3DGS different on hard vs
                                easy structure?  (paired over scenes: sign count, exact Wilcoxon, Holm)
  rank_agreement.csv            Kendall tau between the PSNR ranking and the F@5cm rankings, per scene
  summary.md                    the numbers above in words (for the report)

Statistics: unit = scene, effect sizes first (mean paired difference,
95% percentile bootstrap over scenes, 10 000 resamples), sign counts, exact two-sided Wilcoxon.
With n = 8 scenes the smallest possible exact p is 0.0078 (all 8 agree).

Usage: python scripts/stage1_analysis.py --scenes Ujikintoki Laboratory Popcorn Cupcake GearWorks Chocolate MilkCookie Limon
"""
import argparse
import csv
import os
from itertools import combinations

import numpy as np
from scipy.stats import kendalltau, spearmanr, wilcoxon

PRETTY = {"3dgs": "3DGS", "Deblurring3DGS": "Deblurring-3DGS", "BAGS": "BAGS", "Bad_gs": "BAD-Gaussians",
          "CoCoGS": "CoCoGaussian", "Deblur_GS": "Deblur-GS"}
STRATA = [("F5_overall", "overall"), ("F5_curv_low", "curv low"), ("F5_curv_mid", "curv mid"),
          ("F5_curv_high", "curv high"), ("F5_prox_open", "prox open"), ("F5_prox_near", "prox near"),
          ("F5_prox_tight", "prox tight"), ("F5_tex_high", "tex high"), ("F5_tex_mid", "tex mid"),
          ("F5_tex_low", "tex low")]
CONTRASTS = [("curv high - low", "F5_curv_high", "F5_curv_low"),
             ("prox tight - open", "F5_prox_tight", "F5_prox_open"),
             ("tex low - high", "F5_tex_low", "F5_tex_high")]
COLORS = {"3dgs": "#555555", "Deblurring3DGS": "#1f77b4", "BAGS": "#d62728", "CoCoGS": "#2ca02c",
          "Deblur_GS": "#9467bd", "Bad_gs": "#8c564b"}


def boot_ci(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def exact_wilcoxon(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) < 2:
        return float("nan")
    return float(wilcoxon(d, method="exact").pvalue)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def load(scenes, out):
    data = {}                       # cond -> method -> scene -> row
    for s in scenes:
        p = os.path.join(out, s, "published", "summary.csv")
        if not os.path.exists(p):
            print(f"  missing {p}")
            continue
        for r in csv.DictReader(open(p)):
            if not r.get("F5_overall"):
                continue
            row = {k: (float(v) if k not in ("condition", "method", "depth_encoding") and v not in ("", None) else v)
                   for k, v in r.items()}
            data.setdefault(r["condition"], {}).setdefault(r["method"], {})[s] = row
    return data


def write_csv(rows, path):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--psnr-key", default="PSNR_train", help="image score used for rankings (RealX3D's main one)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = load(a.scenes, a.out)
    od = os.path.join(a.out, "stage1")
    os.makedirs(od, exist_ok=True)
    md = ["# Stage 1: published methods, geometry by structure type, across scenes", ""]
    inter_rows, rank_rows = [], []
    conds = [c for c in ["motion_strong", "defocus_strong", "motion_mild", "defocus_mild"] if c in data]
    scat = {}
    for cond in conds:
        methods = [m for m in PRETTY if m in data[cond]]
        scenes = sorted({s for m in methods for s in data[cond][m]}, key=a.scenes.index)
        common = [s for s in scenes if all(s in data[cond][m] for m in methods)]
        STRATA_C = [(k, l) for k, l in STRATA if all(k in data[cond][m][s] for m in methods for s in common)]
        md += [f"## {cond}  ({len(common)} scenes with all {len(methods)} methods: {', '.join(common)})", ""]
        # ---------------- table + Fig 3
        rows = []
        fig, ax = plt.subplots(figsize=(11, 4.4))
        xs = np.arange(len(STRATA_C))
        for j, m in enumerate(methods):
            means, lo, hi = [], [], []
            row = {"method": PRETTY[m], "n_scenes": len(common),
                   "PSNR_mean": np.mean([data[cond][m][s][a.psnr_key] for s in common])}
            for key, lab in STRATA_C:
                v = [data[cond][m][s][key] for s in common]
                ci = boot_ci(v)
                means.append(np.mean(v))
                lo.append(ci[0])
                hi.append(ci[1])
                row[f"{lab} mean"] = round(float(np.mean(v)), 4)
                row[f"{lab} CI"] = f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            rows.append(row)
            off = (j - (len(methods) - 1) / 2) * 0.06
            ax.errorbar(xs + off, means, yerr=[np.array(means) - lo, np.array(hi) - means], marker="o",
                        ms=4, capsize=2, lw=1.4, label=PRETTY[m], color=COLORS.get(m))
        ax.axvline(0.5, color="k", lw=0.6)
        ax.axvline(3.5, color="k", lw=0.6, ls=":")
        ax.axvline(6.5, color="k", lw=0.6, ls=":")
        ax.set_xticks(xs)
        ax.set_xticklabels([lab for _, lab in STRATA_C], fontsize=8)
        ax.set_ylabel("F@5cm vs laser scan (mean over scenes)")
        ax.set_title(f"{cond}: geometry by structure type, {len(common)} scenes, 95% bootstrap CI")
        ax.legend(fontsize=8, ncol=3)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(od, f"fig_strata_{cond}.png"), dpi=150)
        plt.close(fig)
        write_csv(rows, os.path.join(od, f"table_strata_{cond}.csv"))
        md += ["| method | PSNR | F@5 overall | curv low | curv high | prox open | prox tight | tex low | tex high |",
               "|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append(f"| {r['method']} | {r['PSNR_mean']:.2f} | {r['overall mean']:.3f} {r['overall CI']} | "
                      f"{r['curv low mean']:.3f} | {r['curv high mean']:.3f} | {r['prox open mean']:.3f} | "
                      f"{r['prox tight mean']:.3f} | {r.get('tex low mean', float('nan')):.3f} | "
                      f"{r.get('tex high mean', float('nan')):.3f} |")
        md.append("")

        # ---------------- within-method structure gaps (is high curvature / tight space harder?)
        md.append("Within-method structure gap (hard minus easy stratum, mean over scenes; sign count = scenes where hard > easy):")
        md.append("")
        for lab, kh, ke in [c for c in CONTRASTS if c[1] in dict(STRATA_C)]:
            parts = []
            for m in methods:
                d = np.array([data[cond][m][s][kh] - data[cond][m][s][ke] for s in common])
                parts.append(f"{PRETTY[m]} {d.mean():+.3f} ({(d > 0).sum()}/{len(d)})")
            md.append(f"- {lab}: " + "; ".join(parts))
        md.append("")

        # ---------------- Q1 interaction: method minus 3DGS, hard vs easy stratum
        for m in methods:
            if m == "3dgs":
                continue
            for lab, kh, ke in [c for c in CONTRASTS if c[1] in dict(STRATA_C)]:
                dh = np.array([data[cond][m][s][kh] - data[cond]["3dgs"][s][kh] for s in common])
                de = np.array([data[cond][m][s][ke] - data[cond]["3dgs"][s][ke] for s in common])
                d = dh - de
                ci = boot_ci(d)
                inter_rows.append({"condition": cond, "method": PRETTY[m], "contrast": lab,
                                   "gain_over_3DGS_hard": round(dh.mean(), 4), "gain_over_3DGS_easy": round(de.mean(), 4),
                                   "interaction_mean": round(d.mean(), 4), "CI_lo": round(ci[0], 4), "CI_hi": round(ci[1], 4),
                                   "n_pos": int((d > 0).sum()), "n": len(d), "p_wilcoxon_exact": exact_wilcoxon(d),
                                   "overall_gain_over_3DGS": round(np.mean([data[cond][m][s]["F5_overall"] - data[cond]["3dgs"][s]["F5_overall"] for s in common]), 4)})

        # ---------------- rankings: PSNR vs geometry
        keys = [(a.psnr_key, "PSNR"), ("F5_overall", "F5 all"), ("F5_curv_high", "F5 curv-high"),
                ("F5_prox_tight", "F5 tight")]
        R = np.zeros((len(common), len(methods), len(keys)), int)
        n_best_differs = 0
        for si, s in enumerate(common):
            for kj, (k, _) in enumerate(keys):
                vals = np.array([data[cond][m][s][k] for m in methods])
                R[si, np.argsort(-vals), kj] = np.arange(1, len(methods) + 1)
            best_psnr = methods[int(np.argmin(R[si, :, 0]))]
            best_f5 = methods[int(np.argmin(R[si, :, 1]))]
            n_best_differs += best_psnr != best_f5
            row = {"condition": cond, "scene": s, "best_by_PSNR": PRETTY[best_psnr], "best_by_F5": PRETTY[best_f5]}
            for kj, (k, lab) in enumerate(keys[1:], 1):
                row[f"tau(PSNR, {lab})"] = round(float(kendalltau(R[si, :, 0], R[si, :, kj]).statistic), 3)
            row["tau(F5 all, F5 curv-high)"] = round(float(kendalltau(R[si, :, 1], R[si, :, 2]).statistic), 3)
            row["tau(F5 all, F5 tight)"] = round(float(kendalltau(R[si, :, 1], R[si, :, 3]).statistic), 3)
            rank_rows.append(row)
        taus = [r["tau(PSNR, F5 all)"] for r in rank_rows if r["condition"] == cond]
        md += [f"Ranking: the best method by PSNR is not the best by geometry (F@5cm) in **{n_best_differs}/{len(common)}** scenes; "
               f"Kendall tau(PSNR rank, F@5 rank) per scene: median {np.median(taus):+.2f} "
               f"(range {min(taus):+.2f} to {max(taus):+.2f}; 1 = identical ranking).", ""]
        fig, axes = plt.subplots(1, len(common), figsize=(1.9 * len(common) + 1.5, 3.2), sharey=True)
        for si, (s, axx) in enumerate(zip(common, np.atleast_1d(axes))):
            axx.imshow(R[si], cmap="RdYlGn_r", vmin=1, vmax=len(methods))
            for i in range(len(methods)):
                for j in range(len(keys)):
                    axx.text(j, i, R[si, i, j], ha="center", va="center", fontsize=8)
            axx.set_xticks(range(len(keys)))
            axx.set_xticklabels([lab for _, lab in keys], rotation=60, fontsize=7)
            axx.set_title(s, fontsize=8)
        np.atleast_1d(axes)[0].set_yticks(range(len(methods)))
        np.atleast_1d(axes)[0].set_yticklabels([PRETTY[m] for m in methods], fontsize=8)
        fig.suptitle(f"{cond}: rank of each method (1 = best) by image quality vs by geometry", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(od, f"fig_rank_{cond}.png"), dpi=150)
        plt.close(fig)
        # scene-centred PSNR vs F5 (removes "some scenes are easier" so only method differences remain)
        P = np.array([[data[cond][m][s][a.psnr_key] for m in methods] for s in common])
        F = np.array([[data[cond][m][s]["F5_overall"] for m in methods] for s in common])
        scat[cond] = (P - P.mean(1, keepdims=True), F - F.mean(1, keepdims=True), methods)

    # ---------------- interaction table with Holm over the primary family (strong conditions only)
    prim = [i for i, r in enumerate(inter_rows) if r["condition"].endswith("strong")
            and r["method"] in ("Deblurring-3DGS", "BAGS")]
    adj = holm([inter_rows[i]["p_wilcoxon_exact"] for i in prim]) if prim else []
    for i, p in zip(prim, adj):
        inter_rows[i]["p_holm_primary"] = round(float(p), 4)
    if inter_rows:
        write_csv(inter_rows, os.path.join(od, "interaction.csv"))
    if rank_rows:
        write_csv(rank_rows, os.path.join(od, "rank_agreement.csv"))
    md += ["## Q1 interaction: does a blur-aware method's gain over 3DGS differ between hard and easy structure?", "",
           "| condition | method | contrast | gain hard | gain easy | interaction [95% CI] | sign | p (exact) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in inter_rows:
        md.append(f"| {r['condition']} | {r['method']} | {r['contrast']} | {r['gain_over_3DGS_hard']:+.3f} | "
                  f"{r['gain_over_3DGS_easy']:+.3f} | {r['interaction_mean']:+.3f} [{r['CI_lo']:+.3f}, {r['CI_hi']:+.3f}] | "
                  f"{r['n_pos']}/{r['n']} | {r['p_wilcoxon_exact']:.3f}"
                  + (f" (Holm {r['p_holm_primary']:.3f})" if "p_holm_primary" in r else "") + " |")
    md.append("")

    if scat:
        fig, axes = plt.subplots(1, len(scat), figsize=(4.2 * len(scat), 3.8), squeeze=False)
        md += ["## Does image quality predict geometry?  (scene-centred Spearman over method x scene points)", ""]
        for axx, (cond, (P, F, methods)) in zip(axes[0], scat.items()):
            for j, m in enumerate(methods):
                axx.scatter(P[:, j], F[:, j], s=18, color=COLORS.get(m), label=PRETTY[m])
            r = spearmanr(P.ravel(), F.ravel()).statistic
            axx.set_title(f"{cond}\nSpearman {r:+.2f}", fontsize=9)
            axx.set_xlabel(f"{a.psnr_key} minus scene mean (dB)")
            axx.axhline(0, color="k", lw=0.5)
            axx.axvline(0, color="k", lw=0.5)
            axx.grid(alpha=0.3)
            md.append(f"- {cond}: Spearman {r:+.2f} over {P.size} points")
        axes[0][0].set_ylabel("F@5cm minus scene mean")
        axes[0][-1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(od, "fig_psnr_vs_f5.png"), dpi=150)
        plt.close(fig)
    md += ["", "Caveats: published depth maps are min-max normalised per image and were aligned to metric depth with a "
           "2-parameter fit per view (same for every method). BAD-Gaussians is excluded (its released depth is identical "
           "in all four conditions). Strata F-scores mix structure with texture and distance, so compare methods "
           "WITHIN a stratum (the interaction test), not strata with each other, unless a sharp control is used."]
    open(os.path.join(od, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nsaved to {od}")


if __name__ == "__main__":
    main()
