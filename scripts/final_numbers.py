"""Every summary number of the controlled experiments, from results_json/runs, in one place.

Run from the repo root (needs only python3 + numpy):
    python3 scripts/final_numbers.py
Writes:
    outputs/final/final_numbers.json   machine-readable (figures read this)
    outputs/final/final_tables.md      the same numbers as ready-to-paste tables
Rules used:
  * plain baseline per scene = mean F@5 over all its seeds (vanilla, vanilla_seed1, vanilla_seed2, as available)
  * v2 = mean over its seeds (traj_free_v2, traj_free_v2_seed1); psf_wide likewise (psf_wide, psf_wide_seed1);
    v1 and the oracles: one seed
  * damage (gap) = sharp control - plain; "gap closed" = (variant - plain) / gap
  * the sharp control is the run trained on the sharp images (stored under motion_strong; same images and laser scan
    for both conditions, so it is the ceiling for defocus too)
  * 95 % CI = bootstrap over scenes (20,000 resamples, seed 0)
  * an oracle is valid if its test PSNR >= plain + 1.0 dB on BOTH dev scenes; among valid oracles the ceiling is the
    one with the best PSNR against the blurred training photos
Re-run it after every merge of new results: tables and figures then stay consistent.
"""
import datetime
import json
import os

import numpy as np

R = "results_json/runs"
OUT = "outputs/final"
DEV = ["Ujikintoki", "Laboratory"]
HELD = ["Popcorn", "Cupcake", "GearWorks", "Chocolate", "MilkCookie", "Limon"]
ALL = DEV + HELD
PLAIN = ["vanilla", "vanilla_seed1", "vanilla_seed2"]
V2 = ["traj_free_v2", "traj_free_v2_seed1"]
WIDE = ["psf_wide", "psf_wide_seed1"]
RESTORMER = ["deblur_restormer", "deblur_restormer_seed1"]       # deblur first (2D restoration), then plain 3DGS
RLO = ["deblur_rl_oracle", "deblur_rl_oracle_seed1"]
GROUPED_SEEDS = {"deblur_restormer_seed1", "deblur_rl_oracle_seed1"}   # shown only through their group mean
SHARP = ("motion_strong", "sharp_control")
USES_SHARP_IMAGES = {"mixed0.25", "A_mixed0.25", "sharp_control"}   # not blur-only methods: left out of lever charts


def _json(s, c, t, f):
    p = f"{R}/{s}/{c}/{t}/s0/{f}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def geo(s, c, t, key="F@5cm", stratum=None):
    g = _json(s, c, t, "geometry")
    if g is None:
        return np.nan
    if stratum:
        st = g["strata"].get(stratum[0], {}).get(stratum[1])
        return st[key] if st and key in st else np.nan
    return g["overall"][key]


def met(s, c, t, what):
    m = _json(s, c, t, "metrics")
    if m is None:
        return np.nan
    if what == "psnr_test":
        return m["test"]["psnr"]
    if what == "psnr_blur":
        return m["train_vs_blurred_input"]["psnr"]
    if what == "lpips_test":
        return m["test"].get("lpips", np.nan)
    if what == "n_gaussians":
        return float(m.get("n_gaussians", np.nan))
    raise KeyError(what)


def host(s, c, t):
    m = _json(s, c, t, "metrics")
    return (m or {}).get("blur_host") or {}


def seeds(s, c, tags, fn):
    v = [fn(s, c, t) for t in tags]
    v = [x for x in v if not np.isnan(x)]
    return (float(np.mean(v)) if v else np.nan, float(np.std(v, ddof=1)) if len(v) > 1 else np.nan, len(v))


def boot(x, n=20000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    b = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def r3(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def tags_of(c, scenes):
    t = set()
    for s in scenes:
        d = f"{R}/{s}/{c}"
        if os.path.isdir(d):
            t |= {x for x in os.listdir(d) if os.path.exists(f"{d}/{x}/s0/geometry.json")}
    return sorted(t)


def variant_value(s, c, tag, fn):
    """v2 = mean over its seeds; plain = mean over its seeds; everything else = the run itself."""
    if tag == "traj_free_v2":
        return seeds(s, c, V2, fn)[0]
    if tag == "psf_wide":
        return seeds(s, c, WIDE, fn)[0]
    if tag == "deblur_restormer":
        return seeds(s, c, RESTORMER, fn)[0]
    if tag == "deblur_rl_oracle":
        return seeds(s, c, RLO, fn)[0]
    if tag == "vanilla":
        return seeds(s, c, PLAIN, fn)[0]
    return fn(s, c, tag)


def per_scene_variant(c, tag, scenes):
    rows = {}
    for s in scenes:
        f = variant_value(s, c, tag, geo)
        if np.isnan(f):
            continue
        pm = seeds(s, c, PLAIN, geo)[0]
        sh = geo(s, *SHARP)
        pp = seeds(s, c, PLAIN, lambda a, b, d: met(a, b, d, "psnr_test"))[0]
        rows[s] = {"F5": r3(f), "dF5": r3(f - pm), "gap_closed": r3((f - pm) / (sh - pm)),
                   "dPSNR_test": r3(variant_value(s, c, tag, lambda a, b, d: met(a, b, d, "psnr_test")) - pp),
                   "PSNR_vs_blurred_input": r3(variant_value(s, c, tag, lambda a, b, d: met(a, b, d, "psnr_blur"))),
                   "dF2": r3(variant_value(s, c, tag, lambda a, b, d: geo(a, b, d, "F@2cm"))
                             - seeds(s, c, PLAIN, lambda a, b, d: geo(a, b, d, "F@2cm"))[0]),
                   "dLPIPS_test": r3(variant_value(s, c, tag, lambda a, b, d: met(a, b, d, "lpips_test"))
                                     - seeds(s, c, PLAIN, lambda a, b, d: met(a, b, d, "lpips_test"))[0])}
    return rows


def aggregate(rows, scenes):
    sc = [s for s in scenes if s in rows]
    if not sc:
        return None
    d = [rows[s]["dF5"] for s in sc]
    mu, lo, hi = boot(d) if len(sc) >= 3 else (float(np.mean(d)), None, None)
    return {"n": len(sc), "scenes": sc, "dF5_mean": r3(mu), "ci_lo": r3(lo), "ci_hi": r3(hi),
            "n_better": int(sum(x > 0 for x in d)),
            "gap_closed_mean": r3(np.mean([rows[s]["gap_closed"] for s in sc])),
            "dPSNR_mean": r3(np.mean([rows[s]["dPSNR_test"] for s in sc])),
            "dPSNR_min": r3(min(rows[s]["dPSNR_test"] for s in sc)),
            "dLPIPS_mean": r3(np.nanmean([np.nan if rows[s]["dLPIPS_test"] is None else rows[s]["dLPIPS_test"] for s in sc])),
            "n_lpips_better": int(sum((rows[s]["dLPIPS_test"] or 0) < 0 for s in sc))}


def main():
    os.makedirs(OUT, exist_ok=True)
    J = {"generated": datetime.datetime.now().isoformat(timespec="minutes"),
         "n_runs": sum(1 for _ in __import__("glob").glob(f"{R}/*/*/*/s0/geometry.json")),
         "dev_scenes": DEV, "held_out_scenes": HELD}
    md = [f"# Final numbers (generated {J['generated']} from {J['n_runs']} runs by scripts/final_numbers.py)", ""]

    # ------------------------------------------------------------------ motion: baseline, damage, v1, v2 per scene
    c = "motion_strong"
    ps = {}
    for s in ALL:
        pm, psd, pn = seeds(s, c, PLAIN, geo)
        vm, vsd, vn = seeds(s, c, V2, geo)
        sh = geo(s, *SHARP)
        v1 = geo(s, c, "traj")
        pp = seeds(s, c, PLAIN, lambda a, b, d: met(a, b, d, "psnr_test"))[0]
        h = host(s, c, "traj_free_v2")
        ps[s] = {"plain": r3(pm), "plain_std": r3(psd), "plain_n": pn, "sharp": r3(sh), "damage": r3(sh - pm),
                 "v1": r3(v1), "v2": r3(vm), "v2_std": r3(vsd), "v2_n": vn,
                 "d_v1": r3(v1 - pm), "d_v2": r3(vm - pm),
                 "gap_closed_v1": r3((v1 - pm) / (sh - pm)), "gap_closed_v2": r3((vm - pm) / (sh - pm)),
                 "dPSNR_v1": r3(met(s, c, "traj", "psnr_test") - pp),
                 "dPSNR_v2": r3(seeds(s, c, V2, lambda a, b, d: met(a, b, d, "psnr_test"))[0] - pp),
                 "v2_path_cm": r3(h.get("path_cm_median", np.nan)), "v2_cos_to_track": r3(h.get("cos_to_track_median", np.nan)),
                 "v1_path_cm": r3(host(s, c, "traj").get("path_cm_median", np.nan))}
    agg = {}
    for name, sc in (("held_out", HELD), ("all8", ALL), ("dev", DEV)):
        a = {}
        for v in ("v1", "v2"):
            d = [ps[s][f"d_{v}"] for s in sc]
            mu, lo, hi = boot(d)
            a[v] = {"dF5_mean": r3(mu), "ci_lo": r3(lo), "ci_hi": r3(hi), "n_better": int(sum(x > 0 for x in d)),
                    "n": len(sc), "gap_closed_mean": r3(np.mean([ps[s][f"gap_closed_{v}"] for s in sc])),
                    "gap_closed_pooled": r3(sum(ps[s][f"d_{v}"] for s in sc) / sum(ps[s]["damage"] for s in sc)),
                    "dPSNR_mean": r3(np.mean([ps[s][f"dPSNR_{v}"] for s in sc])),
                    "dPSNR_min": r3(min(ps[s][f"dPSNR_{v}"] for s in sc))}
        dd = [ps[s]["d_v2"] - ps[s]["d_v1"] for s in sc]
        mu, lo, hi = boot(dd)
        a["v2_minus_v1"] = {"mean": r3(mu), "ci_lo": r3(lo), "ci_hi": r3(hi), "n_better": int(sum(x > 0 for x in dd)),
                            "n": len(sc)}
        agg[name] = a
    damage = [ps[s]["damage"] for s in ALL]
    J["motion"] = {"per_scene": ps, "aggregate": agg, "damage_mean_8": r3(np.mean(damage)),
                   "damage_min": r3(min(damage)), "damage_max": r3(max(damage))}

    # ------------------------------------------------------------------ motion: damage split into precision / recall
    split = {}
    for lab, strat in (("all", None), ("texture_high", ("texture", "high")), ("texture_low", ("texture", "low"))):
        row = {}
        for k in ("P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm"):
            row[k] = r3(np.mean([geo(s, *SHARP, key=k, stratum=strat)
                                 - seeds(s, c, PLAIN, lambda a, b, d: geo(a, b, d, k, strat))[0] for s in ALL]))
        split[lab] = row
    J["motion"]["damage_split"] = split

    # ------------------------------------------------------------------ motion: every variant on the dev scenes (+ wherever it ran)
    variants = {}
    for t in tags_of(c, ALL):
        if t in PLAIN or t in ("traj_free_v2_seed1", "psf_wide_seed1") or t.startswith("vanilla") or t in GROUPED_SEEDS:
            continue
        rows = per_scene_variant(c, t, ALL)
        if not rows:
            continue
        variants[t] = {"per_scene": rows, "dev": aggregate(rows, DEV), "held_out": aggregate(rows, HELD),
                       "all": aggregate(rows, ALL), "uses_sharp_images": t in USES_SHARP_IMAGES}
    J["motion"]["variants"] = variants

    # ------------------------------------------------------------------ oracles: validity and the ceiling
    orc = {}
    for t, v in variants.items():
        if "oracle" not in t:
            continue
        dev_rows = [v["per_scene"].get(s) for s in DEV]
        valid = all(r is not None and r["dPSNR_test"] >= 1.0 for r in dev_rows)
        orc[t] = {"valid": bool(valid), "rotated_q2_variant": "norot" not in t,
                  "gap_closed_dev_mean": r3(np.mean([r["gap_closed"] for r in dev_rows if r])) if any(dev_rows) else None,
                  "psnr_vs_blurred_dev_mean": r3(np.mean([r["PSNR_vs_blurred_input"] for r in dev_rows if r])) if any(dev_rows) else None,
                  "dPSNR_dev": [r["dPSNR_test"] if r else None for r in dev_rows]}
    valid = {t: o for t, o in orc.items() if o["valid"]}
    ceiling = max(valid, key=lambda t: valid[t]["psnr_vs_blurred_dev_mean"]) if valid else None
    J["motion"]["oracles"] = orc
    J["motion"]["ceiling"] = {"tag": ceiling, "rule": "valid (test PSNR >= plain + 1 dB on both dev scenes), then best "
                              "PSNR vs the blurred training photos",
                              "gap_closed_dev_mean": orc[ceiling]["gap_closed_dev_mean"] if ceiling else None}
    if ceiling:
        g = orc[ceiling]["gap_closed_dev_mean"]
        J["motion"]["headline_bracket"] = (">= 30 %" if g >= 0.30 else "15-30 %" if g >= 0.15 else "< 15 %")

    # ------------------------------------------------------------------ seed noise
    J["seed_std_F5"] = {"plain_motion": {s: ps[s]["plain_std"] for s in ALL}, "v2_motion": {s: ps[s]["v2_std"] for s in ALL},
                        "plain_defocus": {s: r3(seeds(s, "defocus_strong", PLAIN, geo)[1]) for s in ALL}}

    # ------------------------------------------------------------------ defocus
    cd = "defocus_strong"
    sig_meas = {}
    p = "outputs/blur_measure/summary.md"
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            cols = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(cols) > 6 and cols[0] == "defocus_strong":
                sig_meas[cols[1]] = float(cols[6].split(",")[0])
    dps = {}
    for s in ALL:
        pm, psd, pn = seeds(s, cd, PLAIN, geo)
        sh = geo(s, *SHARP)
        hk = host(s, cd, "psf")
        dps[s] = {"plain": r3(pm), "plain_n": pn, "sharp": r3(sh), "damage": r3(sh - pm),
                  "measured_sigma_px": sig_meas.get(s),
                  "learned_sigma_px_v1": r3(hk.get("rms_radius_px", np.nan) / np.sqrt(2)) if hk else None}
        hw = host(s, cd, "psf_wide")
        if hw:
            dps[s]["learned_sigma_px_wide"] = r3(hw.get("rms_radius_px", np.nan) / np.sqrt(2))
    dvar = {}
    for t in tags_of(cd, ALL):
        if t.startswith("vanilla") or t in GROUPED_SEEDS:
            continue
        rows = per_scene_variant(cd, t, ALL)
        if rows:
            dvar[t] = {"per_scene": rows, "dev": aggregate(rows, DEV), "held_out": aggregate(rows, HELD),
                       "all": aggregate(rows, ALL)}
    dorc = {}
    for t, v in dvar.items():
        if "oracle" in t:
            dev_rows = [v["per_scene"].get(s) for s in DEV]
            dorc[t] = {"valid": all(r is not None and r["dPSNR_test"] >= 1.0 for r in dev_rows),
                       "gap_closed_dev_mean": r3(np.mean([r["gap_closed"] for r in dev_rows if r])) if any(dev_rows) else None}
    J["defocus"] = {"per_scene": dps, "variants": dvar, "oracles": dorc,
                    "damage_mean_8": r3(np.mean([dps[s]["damage"] for s in ALL]))}

    dsplit = {}
    for lab, strat in (("all", None), ("texture_high", ("texture", "high")), ("texture_low", ("texture", "low"))):
        row = {}
        for k in ("P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm"):
            row[k] = r3(np.mean([geo(s, *SHARP, key=k, stratum=strat)
                                 - seeds(s, cd, PLAIN, lambda a, b, d: geo(a, b, d, k, strat))[0] for s in ALL]))
        dsplit[lab] = row
    J["defocus"]["damage_split"] = dsplit

    # ------------------------------------------------------------------ number of Gaussians
    ng = lambda a, b, d: met(a, b, d, "n_gaussians")          # noqa: E731
    gs = {}
    for s in ALL:
        gs[s] = {"plain_motion": r3(seeds(s, c, PLAIN, ng)[0]), "plain_defocus": r3(seeds(s, cd, PLAIN, ng)[0]),
                 "sharp": r3(ng(s, *SHARP)), "v2_motion": r3(seeds(s, c, V2, ng)[0]),
                 "psf_wide_defocus": r3(seeds(s, cd, WIDE, ng)[0])}
    gmean = {k: r3(np.nanmean([np.nan if gs[s][k] is None else gs[s][k] for s in ALL])) for k in gs[ALL[0]]}
    J["gaussians"] = {"per_scene": gs, "mean_8": gmean,
                      "ratio_sharp_to_plain": {"motion": r3(gmean["sharp"] / gmean["plain_motion"]),
                                               "defocus": r3(gmean["sharp"] / gmean["plain_defocus"])}}

    # ------------------------------------------------------------------ deblur first (A) vs blur-aware model (B)
    def ab_compare(cond, a_tag, b_tag):
        out = {}
        for key, fn, good in (("F5", geo, 1), ("PSNR", lambda a, b, d: met(a, b, d, "psnr_test"), 1),
                              ("LPIPS", lambda a, b, d: met(a, b, d, "lpips_test"), -1)):
            d = [variant_value(s, cond, a_tag, fn) - variant_value(s, cond, b_tag, fn) for s in ALL]
            d = [x for x in d if not np.isnan(x)]
            if len(d) < 3:
                out[key] = None
                continue
            mu, lo, hi = boot(d)
            verdict = ("A better" if good * lo > 0 and good * hi > 0 else
                       "B better" if good * lo < 0 and good * hi < 0 else "no clear difference")
            out[key] = {"mean": r3(mu), "ci_lo": r3(lo), "ci_hi": r3(hi), "n": len(d), "verdict": verdict}
        return out
    ab = {}
    for blur, cond, vs, b_tag in (("motion", c, variants, "traj_free_v2"), ("defocus", cd, dvar, "psf_wide")):
        oracle = "traj_oracle5_norot" if blur == "motion" else "psf_oracle"
        rows = {}
        for lab, t in (("A (Restormer)", "deblur_restormer"), ("A (RL, oracle kernel)", "deblur_rl_oracle"),
                       ("B (" + b_tag + ")", b_tag), ("oracle (" + oracle + ")", oracle)):
            if t in vs:
                rows[lab] = {"tag": t, "all": vs[t]["all"]}
        comp = {}
        for a_tag in ("deblur_restormer", "deblur_rl_oracle"):
            if a_tag in vs and b_tag in vs:
                comp[a_tag] = ab_compare(cond, a_tag, b_tag)
        ab[blur] = {"rows": rows, "A_minus_B": comp, "B": b_tag}
    J["a_vs_b"] = ab

    json.dump(J, open(f"{OUT}/final_numbers.json", "w"), indent=1)

    # ------------------------------------------------------------------ markdown tables
    def f(x, nd=3, sign=False):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "—"
        return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"

    def pct(x):
        return "—" if x is None else f"{100 * x:.0f} %"

    md += ["## Table 1. Strong motion blur, per scene (F@5; plain = mean over its seeds; v2 = mean of 2 seeds)", "",
           "| scene | set | plain (n) | sharp | damage | v1 | v2 | ΔF@5 v1 | ΔF@5 v2 | gap closed v1 | gap closed v2 | ΔPSNR v2 | v2 path cm |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ALL:
        r = ps[s]
        md.append(f"| {s} | {'dev' if s in DEV else 'held-out'} | {f(r['plain'])} ({r['plain_n']}) | {f(r['sharp'])} | "
                  f"{f(r['damage'])} | {f(r['v1'])} | {f(r['v2'])} | {f(r['d_v1'], sign=True)} | {f(r['d_v2'], sign=True)} | "
                  f"{pct(r['gap_closed_v1'])} | {pct(r['gap_closed_v2'])} | {f(r['dPSNR_v2'], 2, True)} dB | {f(r['v2_path_cm'], 1)} |")
    md += ["", "## Table 2. Aggregates (ΔF@5 vs plain, 95 % bootstrap CI over scenes)", "",
           "| scenes | model | ΔF@5 [95 % CI] | scenes better | gap closed (mean of scenes) | gap closed (pooled) | ΔPSNR test |",
           "|---|---|---|---|---|---|---|"]
    for name, lab in (("held_out", "6 held-out"), ("all8", "all 8"), ("dev", "2 dev")):
        for v in ("v1", "v2"):
            a = agg[name][v]
            md.append(f"| {lab} | {v} | {f(a['dF5_mean'], sign=True)} [{f(a['ci_lo'], sign=True)}, {f(a['ci_hi'], sign=True)}] | "
                      f"{a['n_better']}/{a['n']} | {pct(a['gap_closed_mean'])} | {pct(a['gap_closed_pooled'])} | "
                      f"{f(a['dPSNR_mean'], 2, True)} dB (min {f(a['dPSNR_min'], 2, True)}) |")
        d = agg[name]["v2_minus_v1"]
        md.append(f"| {lab} | v2 − v1 | {f(d['mean'], sign=True)} [{f(d['ci_lo'], sign=True)}, {f(d['ci_hi'], sign=True)}] | "
                  f"{d['n_better']}/{d['n']} | | | |")
    md += ["", f"Mean damage over 8 scenes (sharp − plain): {f(J['motion']['damage_mean_8'])} F@5 "
           f"(range {f(J['motion']['damage_min'])}–{f(J['motion']['damage_max'])}).", "",
           "## Table 3. Every variant, strong motion (ΔF@5 and ΔPSNR vs plain; dev = Ujikintoki + Laboratory)", "",
           "| variant | ΔF@5 dev | gap closed dev | ΔPSNR dev | n dev | ΔF@5 held-out | gap closed held-out | n held-out | note |",
           "|---|---|---|---|---|---|---|---|---|"]
    for t, v in sorted(variants.items()):
        de, ho = v["dev"], v["held_out"]
        note = "uses sharp images" if v["uses_sharp_images"] else ("oracle" if "oracle" in t else "")
        md.append(f"| {t} | {f(de['dF5_mean'], sign=True) if de else '—'} | {pct(de['gap_closed_mean']) if de else '—'} | "
                  f"{f(de['dPSNR_mean'], 2, True) if de else '—'} | {de['n'] if de else 0} | "
                  f"{f(ho['dF5_mean'], sign=True) if ho else '—'} | {pct(ho['gap_closed_mean']) if ho else '—'} | "
                  f"{ho['n'] if ho else 0} | {note} |")
    md += ["", "## Table 4. Oracles (dev scenes): validity and the ceiling", "",
           "| oracle | valid (ΔPSNR ≥ +1 dB on both dev scenes) | ΔPSNR Uji / Lab | gap closed (dev mean) | PSNR vs blurred input (dev mean) |",
           "|---|---|---|---|---|"]
    for t, o in sorted(orc.items()):
        dp = " / ".join(f(x, 2, True) for x in o["dPSNR_dev"])
        md.append(f"| {t} | {'yes' if o['valid'] else 'no'} | {dp} | {pct(o['gap_closed_dev_mean'])} | {f(o['psnr_vs_blurred_dev_mean'], 2)} |")
    md += ["", f"Ceiling (rule: valid, then best PSNR vs blurred input): **{ceiling}**, gap closed "
           f"{pct(J['motion']['ceiling']['gap_closed_dev_mean'])} on the dev scenes → headline bracket "
           f"**{J['motion'].get('headline_bracket', 'no valid oracle')}**.", "",
           "## Table 5. Blur damage split (plain blurred run − sharp control, mean of 8 scenes; negative = worse than sharp)", "",
           "| surfaces | ΔP@2 | ΔR@2 | ΔP@5 | ΔR@5 | ΔP@10 | ΔR@10 |", "|---|---|---|---|---|---|---|"]
    for lab, row in split.items():
        md.append(f"| {lab} | " + " | ".join(f(-row[k], sign=True) for k in ("P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm")) + " |")
    for lab, row in dsplit.items():
        md.append(f"| defocus: {lab} | " + " | ".join(f(-row[k], sign=True) for k in ("P@2cm", "R@2cm", "P@5cm", "R@5cm", "P@10cm", "R@10cm")) + " |")
    md += ["", "## Table 6. Strong defocus", "",
           "| scene | plain (n) | sharp | damage | measured σ px | learned σ px (v1) | " + " | ".join(f"Δ {t}" for t in sorted(dvar)) + " |",
           "|---|---|---|---|---|---|" + "---|" * len(dvar)]
    for s in ALL:
        r = dps[s]
        md.append(f"| {s} | {f(r['plain'])} ({r['plain_n']}) | {f(r['sharp'])} | {f(r['damage'])} | {f(r['measured_sigma_px'], 2)} | "
                  f"{f(r['learned_sigma_px_v1'], 2)} | " + " | ".join(
                      f(dvar[t]['per_scene'].get(s, {}).get('dF5'), sign=True) for t in sorted(dvar)) + " |")
    for t in sorted(dvar):
        a = dvar[t]["all"]
        md.append(f"\n- `{t}`: {a['n']} scenes, ΔF@5 {f(a['dF5_mean'], sign=True)}"
                  + (f" [{f(a['ci_lo'], sign=True)}, {f(a['ci_hi'], sign=True)}]" if a["ci_lo"] is not None else "")
                  + f", better {a['n_better']}/{a['n']}, gap closed {pct(a['gap_closed_mean'])}, ΔPSNR {f(a['dPSNR_mean'], 2, True)} dB")
    for t, o in dorc.items():
        md.append(f"- defocus oracle `{t}`: valid {o['valid']}, gap closed (dev) {pct(o['gap_closed_dev_mean'])}")
    md += ["", "## Table 7. Seed noise (std of F@5 over seeds, per scene)", "",
           "| scene | plain motion | v2 motion | plain defocus |", "|---|---|---|---|"]
    for s in ALL:
        md.append(f"| {s} | {f(J['seed_std_F5']['plain_motion'][s])} | {f(J['seed_std_F5']['v2_motion'][s])} | "
                  f"{f(J['seed_std_F5']['plain_defocus'][s])} |")
    md += ["", "## Table 8. Deblur first (A) vs blur-aware reconstruction (B), all scenes with both "
           "(Δ vs plain; A − B: 95 % bootstrap CI over scenes; LPIPS lower is better)", ""]
    for blur in ("motion", "defocus"):
        ab = J["a_vs_b"][blur]
        if not any(r["tag"].startswith("deblur_") for r in ab["rows"].values()):
            md.append(f"- {blur}: not run yet")
            continue
        md += [f"**{blur}**", "", "| model | tag | ΔF@5 [95 % CI] | scenes better | gap closed | ΔPSNR test | ΔLPIPS test | n |",
               "|---|---|---|---|---|---|---|---|"]
        for lab, r in ab["rows"].items():
            a = r["all"]
            ci = f" [{f(a['ci_lo'], sign=True)}, {f(a['ci_hi'], sign=True)}]" if a["ci_lo"] is not None else ""
            md.append(f"| {lab} | {r['tag']} | {f(a['dF5_mean'], sign=True)}{ci} | {a['n_better']}/{a['n']} | "
                      f"{pct(a['gap_closed_mean'])} | {f(a['dPSNR_mean'], 2, True)} dB | {f(a['dLPIPS_mean'], 3, True)} | {a['n']} |")
        for a_tag, comp in ab["A_minus_B"].items():
            parts = []
            for key, nd in (("F5", 3), ("PSNR", 2), ("LPIPS", 3)):
                x = comp.get(key)
                parts.append(f"{key}: —" if not x else f"{key} {f(x['mean'], nd, True)} [{f(x['ci_lo'], nd, True)}, "
                             f"{f(x['ci_hi'], nd, True)}] → {x['verdict']}")
            md.append(f"\n- {a_tag} − {ab['B']} (n = {next((x['n'] for x in comp.values() if x), 0)}): " + "; ".join(parts))
        md.append("")
    G = J["gaussians"]
    md += ["", "## Table 9. Number of Gaussians (thousands; plain, v2 and psf_wide = mean over their seeds)", "",
           "| scene | plain motion | plain defocus | sharp | v2 motion | psf_wide defocus |", "|---|---|---|---|---|---|"]
    k = lambda x: "—" if x is None else f"{x / 1000:.0f}"        # noqa: E731
    for s in ALL + ["mean of 8"]:
        g = G["per_scene"][s] if s in ALL else G["mean_8"]
        md.append(f"| {s} | {k(g['plain_motion'])} | {k(g['plain_defocus'])} | {k(g['sharp'])} | {k(g['v2_motion'])} | "
                  f"{k(g['psf_wide_defocus'])} |")
    md.append(f"\nSharp / plain: motion {f(G['ratio_sharp_to_plain']['motion'], 2)}×, defocus "
              f"{f(G['ratio_sharp_to_plain']['defocus'], 2)}×.")
    open(f"{OUT}/final_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print(f"wrote {OUT}/final_numbers.json and {OUT}/final_tables.md ({J['n_runs']} runs)")
    print("ceiling:", ceiling, "| headline bracket:", J["motion"].get("headline_bracket"))
    a = agg["all8"]["v2"]
    print(f"v2 all 8: dF5 {a['dF5_mean']:+.3f} [{a['ci_lo']:+.3f}, {a['ci_hi']:+.3f}], {a['n_better']}/8 better, "
          f"gap closed {100 * a['gap_closed_mean']:.0f} %")


if __name__ == "__main__":
    main()
