# Deblur-NeRF real scene blurball (motion_deblurnerf), 12000 steps

Image metrics on the sharp held-out photos; geometry against the points triangulated from those sharp photos (scene scaled to a median depth of 2 m).

| model | PSNR | dPSNR vs plain | SSIM | LPIPS | agree@2cm | agree@5cm | d agree@5 vs plain | complete@5cm | Gaussians |
|---|---|---|---|---|---|---|---|---|---|
| vanilla_12k | 25.24 | +0.00 | 0.733 | 0.340 | 0.252 | 0.558 | +0.000 | 0.897 | 252445 |
| deblur_restormer_12k | 25.09 | -0.15 | 0.740 | 0.320 | 0.282 | 0.598 | +0.040 | 0.921 | 346500 |
