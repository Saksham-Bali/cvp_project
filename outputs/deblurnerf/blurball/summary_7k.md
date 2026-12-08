# Deblur-NeRF real scene blurball (motion_deblurnerf), 7000 steps

Image metrics on the sharp held-out photos; geometry against the points triangulated from those sharp photos (scene scaled to a median depth of 2 m).

| model | PSNR | dPSNR vs plain | SSIM | LPIPS | agree@2cm | agree@5cm | d agree@5 vs plain | complete@5cm | Gaussians |
|---|---|---|---|---|---|---|---|---|---|
| vanilla | 25.80 | +0.00 | 0.748 | 0.346 | 0.199 | 0.483 | +0.000 | 0.793 | 187953 |
| deblur_restormer | 25.44 | -0.36 | 0.751 | 0.337 | 0.248 | 0.542 | +0.059 | 0.839 | 246237 |
| traj | 24.73 | -1.07 | 0.728 | 0.326 | 0.178 | 0.488 | +0.005 | 0.858 | 316467 |
| traj_free_v2 | 24.30 | -1.50 | 0.706 | 0.325 | 0.142 | 0.444 | -0.039 | 0.849 | 397721 |
| SfM points from the blurred photos | - | - | - | - | - | - | - | 0.939 | - |
