"""Blur-aware hosts vs the plain baseline and the sharp control, across scenes.

For every run tag found next to a `vanilla` run of the same scene/condition (and that scene's sharp control):
change in F@5cm, precision and recall, the share of the blur damage recovered, test PSNR, #Gaussians,
texture-high / texture-low F, and what the host learned (kernel radius or exposure path length).
Seed repeats (`vanilla_seed*`) give the noise floor. Also writes the precision/recall split of the blur damage.

Usage: python scripts/host_summary.py --runs runs [more roots] --out outputs/hosts
"""
import argparse
import glob
import json
import os

import numpy as np


def load(roots):
    runs = {}
    for root in roots:
        for p in glob.glob(os.path.join(root, "*", "*", "*", "s0", "geometry.json")):
            d = os.path.dirname(p)
            try:
                runs[tuple(d.split(os.sep)[-4:-1])] = (json.load(open(p)), json.load(open(os.path.join(d, "metrics.json"))))
            except (OSError, ValueError) as e:
                print("skip", d, e)
    return runs


def ci(x, n=10000):
    x = np.asarray(x, float)
    if len(x) < 3:
        return float("nan"), float("nan")
    m = x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"])
    ap.add_argument("--out", default="outputs/hosts")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = load(a.runs)
    scenes = sorted({k[0] for k in runs})
    md = ["# Blur-aware hosts vs plain 3DGS (blurred) and the sharp control", ""]
    rows = []

    def sharp(s):
        return runs.get((s, "motion_strong", "sharp_control"))

    # ---- 1) where the blur damage is: precision vs recall, at 2 / 5 / 10 cm
    md += ["## Blur damage split into precision and recall (blurred vanilla minus sharp control, mean over scenes)", "",
           "| condition | n | surfaces | dP@2 | dR@2 | dP@5 | dR@5 | dP@10 | dR@10 |", "|---|---|---|---|---|---|---|---|---|"]
    for cond in ("motion_strong", "defocus_strong"):
        ss = [s for s in scenes if (s, cond, "vanilla") in runs and sharp(s)]
        for lab, pick in (("all", lambda g: g["overall"]), ("texture high", lambda g: g["strata"]["texture"]["high"]),
                          ("texture low", lambda g: g["strata"]["texture"]["low"])):
            try:
                v = [np.mean([pick(runs[(s, cond, "vanilla")][0])[k] - pick(sharp(s)[0])[k] for s in ss])
                     for k in ("P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm")]
            except KeyError:
                continue
            if ss:
                md.append(f"| {cond} | {len(ss)} | {lab} | " + " | ".join(f"{x:+.3f}" for x in v) + " |")
    md.append("")

    # ---- 2) every tag vs vanilla
    for cond in ("motion_strong", "defocus_strong"):
        tags = sorted({k[2] for k in runs if k[1] == cond and k[2] not in ("vanilla", "sharp_control")
                       and (k[0], cond, "vanilla") in runs and runs[k][1]["config"]["images"] == "blurred"
                       and runs[k][1]["config"]["steps"] == runs[(k[0], cond, "vanilla")][1]["config"]["steps"]})
        if not tags:
            continue
        md += [f"## {cond}: each variant minus vanilla (same scene, same steps)", "",
               "| variant | n | dF@5 [95% CI] | scenes better | dP@5 | dR@5 | dF@2 | damage recovered | dF tex high | dF tex low | "
               "dPSNR test | PSNR vs blurred input | #G vs vanilla | host learned |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in tags:
            dF, dP, dR, dF2, rec, dth, dtl, dps, ng, learned = [], [], [], [], [], [], [], [], [], []
            pbl, along, cosv, stepc = [], [], [], []
            for s in scenes:
                if (s, cond, t) not in runs or (s, cond, "vanilla") not in runs:
                    continue
                (g, m), (g0, m0) = runs[(s, cond, t)], runs[(s, cond, "vanilla")]
                o, o0 = g["overall"], g0["overall"]
                dF.append(o["F@5cm"] - o0["F@5cm"]); dP.append(o["P@5cm"] - o0["P@5cm"]); dR.append(o["R@5cm"] - o0["R@5cm"])
                dF2.append(o["F@2cm"] - o0["F@2cm"])
                tx, tx0 = g["strata"].get("texture"), g0["strata"].get("texture")
                if tx and tx0:
                    dth.append(tx["high"]["F@5cm"] - tx0["high"]["F@5cm"]); dtl.append(tx["low"]["F@5cm"] - tx0["low"]["F@5cm"])
                if sharp(s):
                    gap = sharp(s)[0]["overall"]["F@5cm"] - o0["F@5cm"]
                    if gap > 0.02:
                        rec.append((o["F@5cm"] - o0["F@5cm"]) / gap)
                dps.append(m["test"]["psnr"] - m0["test"]["psnr"]); ng.append(m["n_gaussians"] / m0["n_gaussians"])
                h = m.get("blur_host") or {}
                pbl.append(m.get("train_vs_blurred_input", {}).get("psnr", float("nan")))
                if h.get("model") == "traj":
                    learned.append(h["path_cm_median"])
                    if "along_track_cm_median" in h:
                        along.append(h["along_track_cm_median"]); cosv.append(h["cos_to_track_median"])
                        stepc.append(h["track_step_cm_median"])
                elif h.get("model") == "psf":
                    learned.append(h["rms_radius_px"])
                rows.append({"scene": s, "condition": cond, "tag": t, "F5": o["F@5cm"], "dF5": dF[-1], "dP5": dP[-1],
                             "dR5": dR[-1], "dPSNR_test": dps[-1], "n_ratio": ng[-1], "host": json.dumps({k: v for k, v in h.items()
                                                                                                          if not k.endswith("_per_view") and k != "kernel"})})
            if not dF:
                continue
            lo, hi = ci(dF)
            unit = "cm path" if "traj" in t else ("px rms" if "psf" in t else "")
            hl = (f"{np.mean(learned):.1f} {unit}" if learned else "")
            if along:
                hl += f"; along track {np.mean(along):.1f} cm, cos {np.mean(cosv):.2f}, photo step {np.mean(stepc):.1f} cm"
            mean = lambda x: f"{np.mean(x):+.3f}" if x else "n/a"  # noqa: E731
            md.append(f"| {t} | {len(dF)} | {np.mean(dF):+.3f}" + (f" [{lo:+.3f}, {hi:+.3f}]" if len(dF) >= 3 else "") + f" | {sum(x > 0 for x in dF)}/{len(dF)} | "
                      f"{mean(dP)} | {mean(dR)} | {mean(dF2)} | {(f'{100 * np.mean(rec):.0f}%' if rec else 'n/a')} | {mean(dth)} | {mean(dtl)} | "
                      f"{np.mean(dps):+.2f} | {np.nanmean(pbl):.2f} | x{np.mean(ng):.2f} | {hl} |")
        md.append("")
    # ---- 3) every variant relative to the oracle (same scene)
    for cond in ("motion_strong", "defocus_strong"):
        oracles = sorted({k[2] for k in runs if k[1] == cond and "oracle" in k[2]})
        for ot in oracles:
            ss = [s for s in scenes if (s, cond, ot) in runs]
            tags = sorted({k[2] for k in runs if k[1] == cond and k[0] in ss and k[2] != ot})
            if not ss or not tags:
                continue
            md += [f"## {cond}: relative to the oracle `{ot}` (variant F@5 minus oracle F@5, per scene)", "",
                   "| variant | " + " | ".join(ss) + " | mean |", "|---|" + "---|" * (len(ss) + 1)]
            for t in tags:
                v = [runs[(s, cond, t)][0]["overall"]["F@5cm"] - runs[(s, cond, ot)][0]["overall"]["F@5cm"]
                     if (s, cond, t) in runs else None for s in ss]
                vv = [x for x in v if x is not None]
                md.append(f"| {t} | " + " | ".join("" if x is None else f"{x:+.3f}" for x in v) + f" | {np.mean(vv):+.3f} |")
            md.append("")
    # ---- 4) seed spread: std of F@5 over the base tag and its *_seed* repeats, per scene
    md += ["## Seed spread (std of F@5 over seeds, per scene; base tag + its `_seedN` repeats)", "",
           "| condition | base tag | scene | n seeds | F@5 values | std |", "|---|---|---|---|---|---|"]
    for (s, cond, t) in sorted(runs):
        if "_seed" in t:
            continue
        reps = sorted(k for k in runs if k[0] == s and k[1] == cond and k[2].startswith(t + "_seed"))
        if not reps:
            continue
        F = [runs[(s, cond, t)][0]["overall"]["F@5cm"]] + [runs[k][0]["overall"]["F@5cm"] for k in reps]
        md.append(f"| {cond} | {t} | {s} | {len(F)} | " + ", ".join(f"{x:.3f}" for x in F) + f" | {np.std(F, ddof=1):.3f} |")
    md.append("")
    md += ["Reading guide: `vanilla_seed*` rows are the same baseline with another random seed: differences of that size are noise. "
           "'damage recovered' = (variant - vanilla) / (sharp control - vanilla) in F@5cm. A CI is printed only for 3+ scenes.", ""]
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(md))
    if rows:
        import csv
        with open(os.path.join(a.out, "host_table.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
