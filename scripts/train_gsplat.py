"""Train vanilla 3D Gaussian Splatting (gsplat) on one RealX3D scene + condition.

GPU (Colab / Kaggle):
  python scripts/train_gsplat.py --data data --scene Ujikintoki --condition motion_strong
  python scripts/train_gsplat.py --condition defocus_strong --steps 7000          # quick run
  python scripts/train_gsplat.py --condition motion_strong --images sharp --tag sharp_control
CPU smoke test only (tiny, minutes; checks the pipeline, not a real result):
  python scripts/train_gsplat.py --device cpu --steps 30 --downscale 8 --no-lpips

Output: runs/<Scene>/<condition>/<tag>/s<seed>/{metrics.json, point_cloud.ply, depth/, previews/}
Then score the geometry:  python scripts/eval_run.py --run <that folder>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvp.gs_train import GSTrainer, TrainConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--scene", default="Ujikintoki")
    ap.add_argument("--condition", default="motion_strong",
                    help="RealX3D: motion_mild | motion_strong | defocus_mild | defocus_strong; "
                         "other datasets: any folder name under <data>/data_4/")
    ap.add_argument("--images", default="blurred",
                    help="blurred | sharp | mixed:0.25 | restored:<method> (photos restored by scripts/deblur_images.py)")
    ap.add_argument("--tag", default=None, help="run name (default: vanilla, or sharp_control / mixed0.25)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--downscale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--absgrad", action="store_true")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--device", default="cuda")
    # Stage 2 (cvp/strategies.py)
    ap.add_argument("--strategy", default="default", choices=["default", "mcmc"])
    ap.add_argument("--rule", default="adc", choices=["adc", "A", "B", "Bminus", "Brand", "AB"])
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--q-gate", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--grow-grad2d", type=float, default=None, help="global densification threshold (budget matching)")
    ap.add_argument("--cap-max", type=int, default=1_000_000, help="mcmc: max #Gaussians")
    ap.add_argument("--frag-every", type=int, default=500)
    ap.add_argument("--max-init", type=int, default=None, help="subsample the SfM init (CPU smoke tests)")
    ap.add_argument("--blur-model", default="none", choices=["none", "psf", "traj"],
                    help="blur-aware host: psf = learned global kernel (defocus), traj = learned exposure path (motion)")
    ap.add_argument("--traj-k", type=int, default=6, help="traj host: sharp renders averaged per step")
    ap.add_argument("--flat-seed-dir", action="store_true", help="write to <tag>/s0 whatever the seed")
    ap.add_argument("--psf-size", type=int, default=21)
    ap.add_argument("--psf-center-lambda", type=float, default=0.0, help="psf: penalise the kernel centre of mass (px^2)")
    ap.add_argument("--psf-fixed-sigma", type=float, default=0.0,
                    help="psf ORACLE: frozen Gaussian kernel of this sigma in px (tag must contain 'oracle')")
    ap.add_argument("--psf-init-sigma", type=float, default=1.0, help="psf: start width of the learned kernel (px)")
    ap.add_argument("--traj-init", default="zero", choices=["zero", "track"], help="traj: start path at 0 or along the camera track")
    ap.add_argument("--traj-len-cm", type=float, default=1.0, help="traj: initial (or oracle) path length")
    ap.add_argument("--traj-freeze", action="store_true", help="traj: do not train the path (oracle)")
    ap.add_argument("--traj-no-rot", action="store_true", help="traj: rotation fixed at 0")
    ap.add_argument("--traj-polyline", action="store_true", help="traj oracle: follow previous camera centres along the track")
    ap.add_argument("--traj-polyline-rot", action="store_true",
                    help="traj oracle: the path also follows the cameras' own rotation (full pose interpolation along the track)")
    ap.add_argument("--traj-track-sign", default="prev", choices=["prev", "next", "auto"],
                    help="traj: exposure came from the previous/next photo; auto (oracle only) decides from the sharp/blurred pairs")
    ap.add_argument("--traj-mode", default="free", choices=["free", "shared"], help="traj: per-view paths or one shared length")
    ap.add_argument("--traj-no-resid", action="store_true", help="traj shared: no per-view residual")
    ap.add_argument("--traj-lr-t", type=float, default=5e-4, help="traj free: translation learning rate")
    ap.add_argument("--traj-gamma", type=float, default=1.0, help="traj: average the K renders in x^g space")
    ap.add_argument("--traj-anchor", default="end", choices=["end", "mid"],
                    help="traj: the given pose is the end (RealX3D) or the middle (SfM on blurred photos) of the exposure")
    a = ap.parse_args()
    tag = a.tag or {"blurred": "vanilla", "sharp": "sharp_control"}.get(
        a.images, "deblur_" + a.images.split(":", 1)[1] if a.images.startswith("restored:") else a.images.replace(":", ""))
    if a.absgrad and a.tag is None:
        tag += "_absgrad"
    if a.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            sys.exit("No CUDA GPU found. On Colab: Runtime > Change runtime type > T4 GPU. "
                     "For a CPU smoke test use --device cpu --steps 30 --downscale 8 --no-lpips")
    cfg = TrainConfig(data=a.data, scene=a.scene, condition=a.condition, images=a.images, out=a.out,
                      tag=tag, steps=a.steps, downscale=a.downscale, seed=a.seed, absgrad=a.absgrad,
                      eval_lpips=not a.no_lpips, device=a.device, save_depth=not a.no_depth,
                      log_every=max(1, min(500, a.steps // 10)),
                      max_init=a.max_init or (2000 if a.device == "cpu" else None),
                      strategy=a.strategy, rule=a.rule, beta=a.beta, q_gate=a.q_gate, gamma=a.gamma,
                      grow_grad2d=a.grow_grad2d, cap_max=a.cap_max, frag_every=a.frag_every,
                      blur_model=a.blur_model, psf_size=a.psf_size, traj_k=a.traj_k,
                      flat_seed_dir=a.flat_seed_dir, psf_center_lambda=a.psf_center_lambda,
                      psf_fixed_sigma=a.psf_fixed_sigma, psf_init_sigma=a.psf_init_sigma,
                      traj_init=a.traj_init, traj_len_cm=a.traj_len_cm, traj_freeze=a.traj_freeze,
                      traj_no_rot=a.traj_no_rot, traj_polyline=a.traj_polyline, traj_mode=a.traj_mode,
                      traj_track_sign=a.traj_track_sign, traj_polyline_rot=a.traj_polyline_rot,
                      traj_no_resid=a.traj_no_resid, traj_lr_t=a.traj_lr_t, traj_gamma=a.traj_gamma,
                      traj_anchor=a.traj_anchor)
    tr = GSTrainer(cfg)
    print(f"Scene {a.scene} / {a.condition} / images={a.images}: {len(tr.train_names)} train views, "
          f"{len(tr.test_names)} test views, {tr.W}x{tr.H}, {len(tr.splats['means']):,} initial Gaussians, "
          f"scene scale {tr.scene_scale:.2f} m")
    tr.train()
    m = tr.evaluate()
    tr.export(m)


if __name__ == "__main__":
    main()
