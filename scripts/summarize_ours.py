"""Summarise runs trained with scripts/train_gsplat.py across scenes: blur damage vs the sharp control (Stage 1, Fig 4) and the
Stage 2 densification rules vs plain ADC.

Expects runs/<Scene>/<condition>/<tag>/s0/{metrics.json, geometry.json}:
  sharp control: <Scene>/motion_strong/sharp_control  (the sharp references and poses are identical in
                 all four conditions, so one sharp run serves every condition of a scene)
  blurred:       <Scene>/<condition>/vanilla           (7k steps; other tags = Stage 2 variants)

Writes outputs/ours/:
  runs_table.csv       one row per run (photometric + geometric scores, #Gaussians)
  delta_vs_sharp.csv   per scene and condition: F@5 blurred - sharp, overall and per stratum
  fig_delta_heatmap.png  Fig 4: mean dF over scenes per condition x stratum, with sign counts
  stage2_table.csv     per scene/condition: each rule minus ADC (vanilla), overall and per stratum
  fig_stage2.png       Stage 2 comparison (mean over scene-conditions that have the rule)
  summary.md
Usage: python scripts/summarize_ours.py --runs runs [--extra-runs other_runs_dir ...]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

KEYS = [("overall", None, None), ("curv low", "curvature", "low"), ("curv mid", "curvature", "mid"),
        ("curv high", "curvature", "high"), ("prox open", "proximity", "open"), ("prox near", "proximity", "near"),
        ("prox tight", "proximity", "tight"), ("tex high", "texture", "high"), ("tex low", "texture", "low")]
STEP_TAGS = {"vanilla", "sharp_control"}


def f5(g, axis, s, metric="F@5cm"):
    if axis is None:
        return g["overall"][metric]
    if axis not in g["strata"]:                      # runs scored without the texture axis
        return float("nan")
    return g["strata"][axis][s][metric]


def boot_ci(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_runs(roots):
    runs = {}
    for root in roots:
        for p in glob.glob(os.path.join(root, "*", "*", "*", "s0", "geometry.json")):
            d = os.path.dirname(p)
            scene, cond, tag = d.split(os.sep)[-4:-1]
            try:
                g = json.load(open(p))
                m = json.load(open(os.path.join(d, "metrics.json")))
            except Exception as e:  # noqa: BLE001
                print("skip", d, e)
                continue
            runs[(scene, cond, tag)] = (g, m, d)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--extra-runs", nargs="*", default=[])
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = load_runs([a.runs] + a.extra_runs)
    od = os.path.join(a.out, "ours")
    os.makedirs(od, exist_ok=True)
    md = ["# Our runs (gsplat 3DGS) across scenes", ""]

    rows = []
    for (scene, cond, tag), (g, m, d) in sorted(runs.items()):
        st = m.get("strategy", {})
        r = {"scene": scene, "condition": cond, "tag": tag, "steps": m["config"]["steps"],
             "images": m["config"]["images"], "rule": st.get("rule", "adc"),
             "n_gaussians": m["n_gaussians"], "train_min": round(m.get("train_minutes", 0), 1),
             "PSNR_train_vs_sharp": round(m["train_vs_sharp_ref"]["psnr"], 3), "PSNR_test": round(m["test"]["psnr"], 3),
             "LPIPS_test": round(m["test"].get("lpips", float("nan")), 4)}
        for lab, ax_, s in KEYS:
            r[f"F5 {lab}"] = round(f5(g, ax_, s), 4)
        r["P5"] = round(g["overall"]["P@5cm"], 4)
        r["R5"] = round(g["overall"]["R@5cm"], 4)
        r["acc_median_cm"] = round(g["overall"]["acc_median_cm"], 2)
        if g.get("published_protocol"):
            r["F5 published protocol"] = round(g["published_protocol"]["overall"]["F@5cm"], 4)
        mg = st.get("mean_grad_by_view_kind") or {}
        for k, v in mg.items():
            r[f"mean_grad_{k}"] = v
        rows.append(r)
    if not rows:
        print("no finished runs found")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(od, "runs_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---------------- blur damage vs sharp control
    conds = ["motion_strong", "defocus_strong", "motion_mild", "defocus_mild"]
    drows, heat, counts, nsc = [], [], [], []
    for cond in conds:
        ds = []
        for scene in sorted({k[0] for k in runs}):
            sh = runs.get((scene, "motion_strong", "sharp_control")) or runs.get((scene, cond, "sharp_control"))
            bl = runs.get((scene, cond, "vanilla"))
            if not (sh and bl) or bl[1]["config"]["steps"] != sh[1]["config"]["steps"]:
                continue
            row = {"scene": scene, "condition": cond, "n_gauss_sharp": sh[1]["n_gaussians"],
                   "n_gauss_blurred": bl[1]["n_gaussians"]}
            for lab, ax_, s in KEYS:
                row[f"dF {lab}"] = round(f5(bl[0], ax_, s) - f5(sh[0], ax_, s), 4)
            ds.append(row)
        if not ds:
            continue
        drows += ds
        D = np.array([[r[f"dF {lab}"] for lab, _, _ in KEYS] for r in ds])
        heat.append(D.mean(0))
        counts.append((D < 0).sum(0))
        nsc.append((cond, len(ds)))
        md += [f"## {cond}: blurred minus sharp control, {len(ds)} scenes ({', '.join(r['scene'] for r in ds)})", "",
               "| stratum | mean dF@5 | 95% CI | scenes with a drop |", "|---|---|---|---|"]
        for j, (lab, _, _) in enumerate(KEYS):
            lo, hi = boot_ci(D[:, j])
            md.append(f"| {lab} | {D[:, j].mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {(D[:, j] < 0).sum()}/{len(ds)} |")
        hard_easy = [("curv high - low", 3, 1), ("prox tight - open", 6, 4), ("tex low - high", 8, 7)]
        for lab, h, e in hard_easy:
            diff = D[:, h] - D[:, e]
            lo, hi = boot_ci(diff)
            md.append(f"\n- damage difference {lab}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] "
                      f"(negative = hard structure damaged MORE; {(diff < 0).sum()}/{len(diff)} scenes negative)")
        ratio = np.array([r["n_gauss_blurred"] / r["n_gauss_sharp"] for r in ds])
        md += [f"- #Gaussians blurred / sharp: mean {ratio.mean():.2f} (range {ratio.min():.2f}-{ratio.max():.2f})", ""]
    if drows:
        keys = list(dict.fromkeys(k for r in drows for k in r))
        with open(os.path.join(od, "delta_vs_sharp.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(drows)
        H = np.array(heat)
        lim = max(np.abs(H).max(), 1e-3)
        fig, ax = plt.subplots(figsize=(9, 0.7 * len(H) + 1.6))
        ax.imshow(H, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f"{H[i, j]:+.3f}\n{counts[i][j]}/{nsc[i][1]}", ha="center", va="center", fontsize=8,
                        color="white" if abs(H[i, j]) > 0.55 * lim else "black")
        ax.set_xticks(range(len(KEYS)))
        ax.set_xticklabels([k for k, _, _ in KEYS])
        ax.set_yticks(range(len(H)))
        ax.set_yticklabels([f"{c} (n={n})" for c, n in nsc])
        ax.set_title("Blur damage to geometry: F@5cm(blurred) - F@5cm(sharp control), mean over scenes\n"
                     "(second line: scenes where blur lowered F)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(od, "fig_delta_heatmap.png"), dpi=150)
        plt.close(fig)

    # ---------------- Stage 2: rules vs ADC
    srows = []
    for (scene, cond, tag), (g, m, d) in sorted(runs.items()):
        if tag in STEP_TAGS or tag.endswith("_30k"):
            continue
        im = m["config"]["images"]
        btag = "vanilla" if im == "blurred" else im.replace(":", "")
        if tag == btag:
            continue
        base = runs.get((scene, cond, btag))
        if not base or base[1]["config"]["steps"] != m["config"]["steps"]:
            continue
        r = {"scene": scene, "condition": cond, "tag": tag, "n_gaussians": m["n_gaussians"],
             "n_ratio_vs_adc": round(m["n_gaussians"] / base[1]["n_gaussians"], 3),
             "dPSNR_test": round(m["test"]["psnr"] - base[1]["test"]["psnr"], 3)}
        for lab, ax_, s in KEYS:
            r[f"dF {lab}"] = round(f5(g, ax_, s) - f5(base[0], ax_, s), 4)
        srows.append(r)
    if srows:
        keys = list(dict.fromkeys(k for r in srows for k in r))
        with open(os.path.join(od, "stage2_table.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(srows)
        tags = sorted({r["tag"] for r in srows})
        md += ["## Stage 2: each densification variant minus plain ADC (same scene, condition, steps)", "",
               "| variant | n | #G vs ADC | dPSNR test | dF overall | dF curv high | dF curv low | dF prox tight | dF prox open |",
               "|---|---|---|---|---|---|---|---|---|"]
        M = []
        for t in tags:
            rs = [r for r in srows if r["tag"] == t]
            v = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
            md.append(f"| {t} | {len(rs)} | x{v('n_ratio_vs_adc'):.2f} | {v('dPSNR_test'):+.2f} | {v('dF overall'):+.3f} | "
                      f"{v('dF curv high'):+.3f} | {v('dF curv low'):+.3f} | {v('dF prox tight'):+.3f} | {v('dF prox open'):+.3f} |")
            M.append([v(f"dF {lab}") for lab, _, _ in KEYS])
        M = np.array(M)
        lim = max(np.abs(M).max(), 1e-3)
        fig, ax = plt.subplots(figsize=(9, 0.5 * len(tags) + 1.6))
        ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(len(KEYS)))
        ax.set_xticklabels([k for k, _, _ in KEYS])
        ax.set_yticks(range(len(tags)))
        ax.set_yticklabels([f"{t} (x{np.mean([r['n_ratio_vs_adc'] for r in srows if r['tag'] == t]):.2f} G)" for t in tags])
        ax.set_title("Stage 2: F@5cm(variant) - F@5cm(ADC), mean over the scene-conditions run (blue = better)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(od, "fig_stage2.png"), dpi=150)
        plt.close(fig)
    open(os.path.join(od, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved to {od}")


if __name__ == "__main__":
    main()
