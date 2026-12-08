# Does blur-robust 3D Gaussian Splatting recover the right geometry?

**Motion vs defocus blur, and modelling the blur vs deblurring first, scored against laser scans on RealX3D.**

Computer Vision and Perception course project, Plaksha University.
Saksham Bali and Aditya Masutey.

Blur-aware 3D Gaussian Splatting (3DGS) methods are ranked by image quality (PSNR / SSIM / LPIPS), but a 3D
reconstruction is usually wanted for its **geometry**. This repository measures that geometry against the laser
scans of the [RealX3D](https://arxiv.org/abs/2512.23437) benchmark, then runs **180 controlled 3DGS trainings** to
find out what recovers the geometry that blur destroys.

## Key findings

| # | Question | Answer (8 RealX3D scenes, F@5 = F-score at 5 cm against the laser scan) |
|---|---|---|
| Q1 | Does image quality rank geometry? | **No.** Among 5 published methods, the best-PSNR method is not the best-geometry method in **6/8** scenes (strong motion), 5/8 (strong defocus), 8/8 (mild motion). Scene-centred Spearman(PSNR, F@5) is **+0.04** for strong motion. Low-texture surfaces are the hardest structure for every method. |
| Q2 | Which lever recovers the lost geometry? | **The blur model more than densification.** The densification rules we tested recover ≤ 10 % of the damage (2-scene pilot). Our learned exposure path (v2) recovers **24 %** of the motion damage (ΔF@5 +0.036 [+0.022, +0.052], 8/8 scenes); our wider defocus kernel (49 px window, σ₀ = 4 px) recovers **58 %** (+0.084 [+0.056, +0.120], 8/8); the kernel fixed at the blur size measured from sharp photo pairs (oracle) recovers 76 %. |
| Q3 | Motion vs defocus blur? | **Similar average damage, different fixes.** Blur removes 0.144 (motion) and 0.145 (defocus) F@5. Defocus blur is nearly constant with depth (σ ≈ 7.4 px), so one 2D kernel per scene is a useful approximation; motion blur length falls as 1/Z, which a per-view 3D camera path accounts for better. The wrong model hurts: a camera path on defocus blur loses 43 %. |
| Q4 | Deblur each photo first (Restormer → plain 3DGS) or model the blur? | **No clear geometric difference, opposite image verdicts.** Restormer-first recovers 22 % (motion) and 46 % (defocus); A − B in F@5 is −0.005 [−0.021, +0.010] and −0.018 [−0.050, +0.007] (no clear difference, though the intervals still allow real differences). Image metrics would pick the blur model for motion (+2.79 dB) but deblurring first for defocus (+3.34 dB). The same measured kernel recovers 44 % when deconvolved per photo and 76 % when modelled inside training. |
| Q5 | Does it hold on another dataset? (Deblur-NeRF real hand-held motion blur, `blurball`; no laser scan, so geometry is scored against points triangulated from the sharp held-out photos) | **Deblurring first, yes; our exposure path, no.** Restormer-first gives the best geometry at 7,000 steps (depth agreement @5 cm +0.059 over plain 3DGS, PSNR −0.36 dB) and keeps its lead at 12,000 steps (+0.040). Exposure path v1 is level with plain 3DGS (+0.005) and v2 is worse (−0.039): its RealX3D assumptions (pose at the end of a rail motion along the camera track) do not fit hand-held shake. One scene, one seed. |

## Visual results

**Novel views, Laboratory, strong motion blur.** Both models are trained on the same 30 motion-blurred photos; the camera
moves along the arc the photos covered. Top: render, bottom: rendered depth (blue near, red far). The learned exposure
path recovers thin structure (the robot arm, the stand, the cables) in both colour and depth.
([MP4 version](outputs/media/orbit_motion_laboratory.mp4))

![Orbit: plain 3DGS vs the learned exposure path](outputs/media/orbit_motion_laboratory.gif)

**Every pipeline on the same held-out test view** (Laboratory, view 0001; cycles through plain 3DGS → deblur first with
Restormer → our blur model → 3DGS on the sharp photos; each frame gives that run's F@5 against the laser scan):

| Strong motion blur | Strong defocus blur |
|---|---|
| ![motion cycle](outputs/media/cycle_motion_laboratory.gif) | ![defocus cycle](outputs/media/cycle_defocus_laboratory.gif) |

![Share of the blur damage recovered by each intervention](outputs/blur_types/fig_levers_by_blur.png)

*Share of the blur damage (F@5, sharp − plain) recovered by each intervention. Bar = mean over scenes, dots = scenes,
hatched = oracle (uses information not in the blurred photos), dashed line = 3DGS trained on the sharp photos.*

![Qualitative comparison](outputs/blur_types/fig_qualitative.png)

*Test view 0001 of two scenes: blurred input, renders of plain 3DGS, our blur-aware models and 3DGS on sharp photos,
the sharp photo, and the rendered depth of each model. Labels give each run's own F@5.*

## Contents

1. [Problem and evaluation protocol](#1-problem-and-evaluation-protocol)
2. [Methods](#2-methods)
3. [Results](#3-results)
4. [What is ours and what we build on](#4-what-is-ours-and-what-we-build-on)
5. [Reproducing everything](#5-reproducing-everything)
6. [Repository layout](#6-repository-layout)
7. [Limitations](#7-limitations)
8. [References](#8-references)

## 1. Problem and evaluation protocol

**Data.** RealX3D blur subset: 8 indoor scenes (Ujikintoki, Laboratory, Popcorn, Cupcake, GearWorks, Chocolate,
MilkCookie, Limon) × {motion, defocus} × {mild, strong}, quarter resolution (≈ 1760 × 1170 px), 23–31 blurred
training views and 4–6 sharp test views per scene, a sharp reference photo for every training pose, and a laser scan.
Motion blur in RealX3D is synthesised (64 frames averaged along a rail displacement); defocus blur is real.

**Geometry score.** Each model's depth is rendered at every training camera (cameras transformed into the metric
laser frame; they reproduce RealX3D's laser depth maps to ≈ 2 mm), fused with a multi-view consistency check, and
compared with the visible laser points:

- precision Pr_τ = share of reconstructed points within τ of the laser scan,
- recall Re_τ = share of laser points within τ of the reconstruction,
- F_τ = 2·Pr·Re / (Pr + Re), for τ = 2, 5, 10 cm (F@5 is the headline),
- per **stratum**: low/high tertiles of local curvature, proximity to the nearest other surface, and image texture.

**Normalising by the damage.** `damage = F@5(3DGS on sharp photos) − F@5(plain 3DGS on blurred photos)` and
`gap closed = (F@5(method) − F@5(plain)) / damage`: 0 % = plain 3DGS, 100 % = as good as having sharp photos.
Intervals are 95 % bootstrap intervals over scenes. Settings were developed on 2 dev scenes (Ujikintoki, Laboratory)
and confirmed on the 6 held-out scenes; how each comparison would be read was fixed before its runs.

## 2. Methods

| Component | What it does | Code |
|---|---|---|
| Stage 1: published methods | Scores the depth maps RealX3D releases for 3DGS, Deblurring-3DGS, BAGS, CoCoGaussian, Deblur-GS (min-max normalised per image → per-view affine fit to metric; same for every method) | `cvp/published.py`, `scripts/eval_published.py`, `scripts/stage1_analysis.py` |
| One controlled trainer | gsplat 1.5.3, 7,000 steps, SH degree 3, native quarter resolution, released poses; evaluation always uses the plain sharp render | `cvp/gs_train.py`, `scripts/train_gsplat.py` |
| Exposure path (motion) | Per view, learns where the exposure started (6-DoF offset from the given end pose) and averages K renders along the path: `B_i = 1/K Σ_k R(G; T_i·exp(s_k ξ_i))`. v1 starts at zero (K = 6); **v2 starts 1 cm along the camera track, with a higher translation learning rate (2e-3 vs 5e-4) and K = 10** (changed together, so the gain is not attributed to one of them) | `cvp/blur_host.py` (`TrajectoryHost`) |
| Defocus kernel | One learned, normalised 2D kernel per scene: `B_i = κ ∗ R(G; T_i)`. v1: 25 px, σ₀ = 1 px; **wide kernel: 49 px, σ₀ = 4 px** | `cvp/blur_host.py` (`PSFHost`) |
| Oracles and controls | Path fixed to a straight 5 cm translation; kernel fixed at the measured σ; wrong-model controls (kernel on motion, path on defocus) | same |
| Densification rules | Fragility-lowered threshold (B), its converse (B−), a random-placement control (Brand), lower global threshold, AbsGS, MCMC | `cvp/strategies.py`, `cvp/fragility.py` |
| Deblur first | Restormer (released GoPro / DPDD weights) on overlapping 512 px tiles (centre of each tile kept), or Richardson–Lucy with the measured Gaussian σ (iterations chosen on dev scenes), then the same plain 3DGS | `cvp/restore.py`, `scripts/deblur_images.py` |
| Blur measurement | Per 96 px patch, the Gaussian σ mapping the sharp reference onto the blurred photo, vs laser depth | `scripts/measure_blur.py` |
| Pose check | pycolmap SfM on sharp / blurred / restored photos, trajectory error vs metric poses | `scripts/sfm_blur_check.py` |
| Run queue | Resumable multi-GPU queue over a manifest (Kaggle 2 × T4), with a 150-step pre-flight per setting | `scripts/run_queue.py`, `manifests/`, `notebooks/` |

## 3. Results

All numbers below are copied from generated files: [`outputs/final/final_tables.md`](outputs/final/final_tables.md)
(180 controlled runs), [`outputs/stage1/summary.md`](outputs/stage1/summary.md) (published methods),
[`outputs/blur_types/summary.md`](outputs/blur_types/summary.md) (motion vs defocus),
[`outputs/deblur/summary.md`](outputs/deblur/summary.md) (2D restoration) and
[`outputs/sfm_check/`](outputs/sfm_check/) (COLMAP).

### 3.1 Published methods: image quality vs geometry (strong blur, mean of 8 scenes)

| Method | Motion PSNR | Motion F@5 [95 % CI] | Defocus PSNR | Defocus F@5 [95 % CI] |
|---|---|---|---|---|
| 3DGS | 20.33 | 0.389 [0.315, 0.463] | 20.83 | 0.386 [0.301, 0.469] |
| Deblurring-3DGS | **20.64** | 0.400 [0.323, 0.473] | 19.82 | **0.545** [0.439, 0.647] |
| BAGS | 18.75 | 0.498 [0.430, 0.561] | **21.01** | 0.502 [0.444, 0.556] |
| CoCoGaussian | 20.14 | **0.515** [0.430, 0.592] | 20.40 | 0.472 [0.384, 0.559] |
| Deblur-GS | 18.04 | 0.421 [0.366, 0.473] | 18.13 | 0.398 [0.348, 0.446] |

![PSNR vs F@5, scene-centred](outputs/stage1/fig_psnr_vs_f5.png)

### 3.2 Controlled runs: blur damage and what recovers it (8 scenes)

| | Strong motion | Strong defocus |
|---|---|---|
| Blur damage, sharp − plain F@5 | 0.144 (0.059–0.196) | 0.145 (0.089–0.189) |
| Learned blur model, first start | path v1: +0.018 [+0.001, +0.033], 8 % | kernel v1: +0.010 [−0.001, +0.020], 7 % |
| **Learned blur model, better start (ours)** | **path v2: +0.036 [+0.022, +0.052], 8/8, 24 %, +2.42 dB** | **wide kernel: +0.084 [+0.056, +0.120], 8/8, 58 %, −1.18 dB** |
| Oracle blur model | straight 5 cm path: 10 % (21 % on dev) | kernel at measured σ: +0.110 [+0.081, +0.143], 8/8, 76 %, −1.66 dB |
| Wrong blur model (2 dev scenes) | kernel on motion: 3 % | path on defocus: −43 % |
| Best densification change (2 dev scenes) | random-placement control: 9 % | lower threshold: 10 % |
| Deblur first, Restormer | +0.031 [+0.022, +0.043], 8/8, 22 % | +0.065 [+0.052, +0.076], 8/8, 46 % |
| Deblur first, Richardson–Lucy (measured σ) | — | +0.059 [+0.049, +0.068], 8/8, 44 % |
| Gaussians, sharp / plain | 2.72× | 5.78× |

Per-scene numbers, every variant, oracle validity and seed noise: [`outputs/final/final_tables.md`](outputs/final/final_tables.md).
The learned defocus kernel v1 converges to σ ≈ 2.3–2.8 px while the measured blur is 7.1–10.4 px: blurry Gaussians
explain the blur equally well, which is why the starting width matters.

### 3.3 Motion vs defocus blur

![Blur size vs depth](outputs/blur_types/fig_blur_vs_depth.png)

- Defocus σ is nearly constant with depth (median 7.4 px; per-scene Spearman with depth −0.05 to +0.43): a single 2D
  kernel per scene is a good model.
- Motion blur length is b = f·L/Z: it falls with depth, so no 2D kernel fits; learned paths are 3.0–5.7 cm.
- Both blur types cost ≈ 0.15 precision and 0.18 recall at 2 cm, most on high-texture surfaces
  ([`fig_damage_split.png`](outputs/blur_types/fig_damage_split.png)).
- COLMAP still registers 30/30 blurred photos (Laboratory) but finds 1,757 (motion) and 1,043 (defocus) points
  instead of 13,501, with trajectory error 0.51 / 0.69 cm instead of 0.31 cm. Richardson–Lucy restores the point count
  (2,268) but not the trajectory error.

Full side-by-side table: [`outputs/blur_types/summary.md`](outputs/blur_types/summary.md).

### 3.4 Deblur first (A) vs modelling the blur (B), 8 scenes

| Blur | Pipeline | ΔF@5 vs plain [95 % CI] | Gap closed | ΔPSNR test | ΔLPIPS test |
|---|---|---|---|---|---|
| Motion | A: Restormer → 3DGS | +0.031 [+0.022, +0.043] | 22 % | −0.37 dB | −0.051 |
| Motion | B: exposure path v2 | +0.036 [+0.022, +0.052] | 24 % | +2.42 dB | −0.142 |
| Defocus | A: Restormer → 3DGS | +0.065 [+0.052, +0.076] | 46 % | +2.16 dB | −0.260 |
| Defocus | A: Richardson–Lucy (measured σ) → 3DGS | +0.059 [+0.049, +0.068] | 44 % | +0.32 dB | −0.015 |
| Defocus | B: wide kernel | +0.084 [+0.056, +0.120] | 58 % | −1.18 dB | −0.163 |
| Defocus | B: kernel at measured σ (oracle) | +0.110 [+0.081, +0.143] | 76 % | −1.66 dB | −0.141 |

![Deblur first vs the blur model, Laboratory](outputs/media/fig_deblur_vs_model.png)

*Laboratory, test view 0001: the blurred photo, Restormer's restored photo, the renders and rendered depth of 3DGS trained
on the restored photos (deblur first) and of our blur-aware model, and the sharp photo. F@5 of each run below its render.*

Paired A − B over scenes: motion F@5 −0.005 [−0.021, +0.010], PSNR −2.79 [−3.22, −2.30] dB; defocus (Restormer) F@5
−0.018 [−0.050, +0.007], PSNR +3.34 [+2.61, +4.09] dB. 2D restoration quality per scene:
[`outputs/deblur/summary.md`](outputs/deblur/summary.md) (defocus: Restormer 20.79 → 23.05 dB, Richardson–Lucy
20.79 → 21.05 dB against the aligned sharp references).

### 3.5 Second dataset: Deblur-NeRF real motion blur (one scene, `blurball`)

Real hand-held camera-motion blur (27 photos; every 8th is sharp and held out, 4 test views). Poses come from our own
SfM on all photos, and the scene is scaled to a median depth of 2 m. There is no laser scan, so the geometry reference
is 793 points triangulated from the 4 sharp photos only, with the known poses
([`scripts/sharp_reference.py`](scripts/sharp_reference.py)); each model is scored by **agree@τ** (share of those points
whose rendered depth in the sharp views is within τ) and **complete@τ** (share with a point of the model's fused cloud
within τ) ([`scripts/eval_sharp_ref.py`](scripts/eval_sharp_ref.py)). We first ran four pipelines at 7,000 steps, then
trained the best one and plain 3DGS for 12,000 steps.

| Model | Steps | PSNR (dB) | SSIM | LPIPS | agree@2cm | agree@5cm | complete@5cm |
|---|---|---|---|---|---|---|---|
| Plain 3DGS | 7,000 | 25.80 | 0.748 | 0.346 | 0.199 | 0.483 | 0.793 |
| A: Restormer → 3DGS | 7,000 | 25.44 | 0.751 | 0.337 | **0.248** | **0.542** | 0.839 |
| B: exposure path v1 | 7,000 | 24.73 | 0.728 | 0.326 | 0.178 | 0.488 | 0.858 |
| B: exposure path v2 | 7,000 | 24.30 | 0.706 | 0.325 | 0.142 | 0.444 | 0.849 |
| Plain 3DGS | 12,000 | 25.24 | 0.733 | 0.340 | 0.252 | 0.558 | 0.897 |
| A: Restormer → 3DGS | 12,000 | 25.09 | 0.740 | 0.320 | **0.282** | **0.598** | **0.921** |

- Deblurring first improves geometry at both lengths at a small PSNR cost, the same pattern as on RealX3D motion blur.
- The exposure path does not carry over: both versions treat the pose as the end of the exposure and v2 starts along
  the camera track, which fits RealX3D's rail but likely not hand-held shake with SfM poses.
- Longer training raises geometry for both pipelines while plain-3DGS PSNR falls, so image and geometry metrics again
  move apart.
- One scene, one seed and a sparse reference: this indicates, rather than establishes, how the findings transfer.

![Deblur-NeRF blurball, held-out sharp view 008: renders (top) and rendered depth (bottom)](outputs/media/deblurnerf_blurball_view008.jpg)

*Held-out view 008 at 7,000 steps: plain 3DGS, deblur first, exposure path v1, v2, and the sharp photo; bottom row:
rendered depth, all on the colour scale of plain 3DGS.* Tables: [`outputs/deblurnerf/blurball/`](outputs/deblurnerf/blurball/); runs:
`results_json/runs/blurball/`; notebooks: [`notebooks/deblurnerf_motion.ipynb`](notebooks/deblurnerf_motion.ipynb)
(7,000 steps) and [`notebooks/deblurnerf_motion_long.ipynb`](notebooks/deblurnerf_motion_long.ipynb) (12,000 steps).

## 4. What is ours and what we build on

**Ours:** the geometry-by-structure evaluation of blur-aware 3DGS against laser scans (`cvp/geom.py`, `cvp/strata.py`,
`cvp/stage1.py`, `scripts/eval_run.py`); the controlled study of 180 runs separating densification, blur model,
oracle and wrong-model control; the improved starts of both blur models (exposure path v2, wide kernel); the
fragility-aware densification rules and their random control; the motion-vs-defocus diagnosis; the geometric
comparison of deblurring first with modelling the blur; the resumable Kaggle run queue and all analysis scripts.

**Existing work we build on:** the RealX3D data and released baseline outputs; gsplat (3DGS rasteriser); Restormer
with its released weights; COLMAP / pycolmap; the published methods scored in Stage 1.

## 5. Reproducing everything

**Regenerate every table and figure from the stored results (CPU, about a minute):**

```bash
pip install -r requirements-cpu.txt
python3 scripts/final_numbers.py          # outputs/final/final_tables.md + final_numbers.json  (from results_json/runs)
python3 scripts/compare_blur_types.py     # outputs/blur_types/  (motion vs defocus table and figures)
python3 -m pytest tests -q                # 51 unit tests
```

`results_json/runs/<Scene>/<condition>/<tag>/s0/` holds `metrics.json` (images, training config, Gaussian count) and
`geometry.json` (precision / recall / F per threshold and stratum) of each of the 180 runs.

**Re-run the experiments (GPU):**

```bash
pip install -r requirements-train.txt                                # needs PyTorch with CUDA
python3 scripts/download_realx3d.py --what quarter gt --conditions motion_strong defocus_strong --out data
# one run: plain 3DGS, then the learned exposure path v2, then score its geometry
python3 scripts/train_gsplat.py --data data --scene Laboratory --condition motion_strong --images blurred --steps 7000 --out runs
python3 scripts/train_gsplat.py --data data --scene Laboratory --condition motion_strong --images blurred --steps 7000 --out runs \
    --blur-model traj --traj-init track --traj-len-cm 1 --traj-lr-t 2e-3 --traj-k 10 --tag traj_free_v2
python3 scripts/eval_run.py --run runs/Laboratory/motion_strong/traj_free_v2/s0 --data data
# deblur first: restore the photos, then train on them
python3 scripts/deblur_images.py --data data --conditions defocus_strong --scenes ALL --method restormer --name restormer \
    --restormer-repo /path/to/Restormer --weights-dir /path/to/weights
python3 scripts/train_gsplat.py --data data --scene Laboratory --condition defocus_strong --images restored:restormer --steps 7000 --out runs
```

**Batches on Kaggle (2 × T4):** every `manifests/*.csv` lists runs in priority order (scene, condition, images, steps,
tag, extra arguments); `scripts/run_queue.py` runs one worker per GPU and skips finished runs. The notebook that ran each
manifest is in `notebooks/` (`baseline` = plain/sharp runs and densification, `hosts` = blur models, `q2`–`q5w` =
improved starts, oracles and seeds, `q6m` / `q6d` = deblur first).

**Published methods (Stage 1, CPU):** `scripts/eval_published.py` per scene, then `scripts/stage1_analysis.py`.

## 6. Repository layout

```
cvp/                       python package
  data.py                  RealX3D loader: cameras in the metric laser frame, images, laser depth
  geom.py                  depth fusion, visibility, precision / recall / F per stratum
  strata.py                curvature, proximity and texture strata on the laser scan
  stage1.py                ground-truth preparation (cached) + "evaluate these depth maps"
  published.py             RealX3D's published depth maps -> metric (per-view affine fit)
  gs_train.py              3DGS training with gsplat (GPU); gs_cpu.py = CPU stand-in for tests
  blur_host.py             blur models: learned defocus kernel, learned exposure path, oracle path
  strategies.py            densification rules (B, B-, Brand, A) on gsplat's DefaultStrategy
  fragility.py             per-Gaussian structural fragility
  restore.py               Restormer loading, tiled inference, Richardson-Lucy
  ply_io.py                load a trained model from .ply and render colour / depth
  sfm.py                   pycolmap reconstruction and similarity alignment of camera centres
scripts/
  download_realx3d.py      data from Hugging Face
  train_gsplat.py          train one scene / condition (GPU)
  eval_run.py              score one run against the laser scan
  run_queue.py             resumable multi-GPU queue over a manifest
  deblur_images.py         2D restoration of training photos (Restormer / Richardson-Lucy)
  final_numbers.py         all tables of the controlled study (outputs/final/)
  compare_blur_types.py    motion vs defocus table and figures (outputs/blur_types/)
  figure_previews.py       qualitative grid from run previews
  eval_published.py, stage1_analysis.py, compare_scenes.py   Stage 1 (published methods)
  measure_blur.py, blur_maps.py, sfm_blur_check.py           blur size vs depth, poses under blur
  host_summary.py, summarize_ours.py, h1_density.py          per-batch summaries and diagnostics
  make_strata.py, inspect_scene.py, validate_harness.py, pp_shift_test.py, gsplat_smoke.py
  render_views.py          render trained models side by side (colour and depth) from any camera
  prepare_llff_scene.py    Deblur-NeRF / LLFF scene -> our layout (SfM poses, sharp held-out views)
  sharp_reference.py       reference points triangulated from the sharp photos (no laser scan)
  eval_sharp_ref.py        depth agreement / completeness against those points
manifests/                 every batch of runs that was executed (+ measured defocus sigma per scene)
notebooks/                 the Kaggle notebook that ran each manifest
tests/                     unit tests (python3 -m pytest tests -q)
results_json/runs/         metrics.json + geometry.json of all 180 RealX3D runs (+ blurball/: Deblur-NeRF runs)
outputs/
  final/                   final_tables.md (Tables 1-9), final_numbers.json
  stage1/                  published methods: summary, rankings, per-stratum figures
  blur_types/              motion vs defocus: summary, figures
  blur_measure/            measured defocus / motion blur per patch, per scene
  deblur/                  2D restoration reports per scene, Richardson-Lucy tuning, contact sheets
  sfm_check/               COLMAP on sharp / blurred / restored photos
  deblurnerf/blurball/     second dataset: image metrics and geometry tables (7k and 12k steps)
  media/                   GIFs, video and comparison figure shown in this README
```

## 7. Limitations

- RealX3D's motion blur is synthesised along a straight rail; real handheld blur may differ (and Restormer's GoPro
  training data are synthesised in a similar way).
- 7,000 training steps for every run; most held-out results rest on one seed per scene (2–3 seeds on the dev scenes;
  seed noise of F@5 is 0.002–0.025).
- Published-method geometry comes from normalised depth maps via a per-view affine fit, which is generous to them, so
  Stage 1 numbers are compared with each other, not with our own runs.
- The densification and wrong-model results are two-scene pilots. The defocus oracle uses sharp photo pairs and assumes
  a Gaussian kernel; the stated motion path may differ from the effective one.
- The COLMAP check covers one scene (Laboratory).

## 8. References

1. H. S. Lee and K. M. Lee, Dense 3D reconstruction from severely blurred images using a single moving camera, CVPR 2013.
2. B. Kerbl et al., 3D Gaussian splatting for real-time radiance field rendering, ACM TOG 2023.
3. S. Liu et al., RealX3D: a physically-degraded 3D benchmark for multi-view visual restoration and reconstruction, arXiv:2512.23437.
4. L. Ma et al., Deblur-NeRF, CVPR 2022. B. Lee et al., Deblurring 3D Gaussian splatting, ECCV 2024. L. Zhao et al., BAD-Gaussians, ECCV 2024. C. Peng et al., BAGS, ECCV 2024. J. Lee et al., CoCoGaussian, CVPR 2025. W. Chen and L. Liu, Deblur-GS, 2024.
5. S. W. Zamir et al., Restormer: efficient transformer for high-resolution image restoration, CVPR 2022.
6. V. Ye et al., gsplat: an open-source library for Gaussian splatting, arXiv:2409.06765.
7. J. L. Schönberger and J.-M. Frahm, Structure-from-motion revisited, CVPR 2016.
8. A. Knapitsch et al., Tanks and Temples, ACM TOG 2017.
