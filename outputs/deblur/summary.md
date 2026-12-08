# 2D restoration of the blurred training photos

Generated from the per-scene `report.json` files written by `scripts/deblur_images.py` (Kaggle, T4). PSNR / SSIM of the input and of the restored photo against the sharp reference photo of the same pose (border of 12 px excluded). For motion blur the reference is **not pixel-aligned** (RealX3D gives the pose at the end of the exposure), so those 2D numbers are not a measure of restoration quality.

| method | condition | scene | photos | PSNR in | PSNR out | SSIM in | SSIM out | seconds |
|---|---|---|---|---|---|---|---|---|
| restormer | motion_strong | Chocolate | 31 | 19.92 | 19.89 | 0.624 | 0.609 | 506 |
| restormer | motion_strong | Cupcake | 30 | 20.37 | 19.40 | 0.737 | 0.689 | 440 |
| restormer | motion_strong | GearWorks | 27 | 20.03 | 19.88 | 0.695 | 0.680 | 431 |
| restormer | motion_strong | Laboratory | 30 | 19.07 | 19.12 | 0.656 | 0.644 | 440 |
| restormer | motion_strong | Limon | 19 | 19.91 | 19.25 | 0.652 | 0.612 | 301 |
| restormer | motion_strong | MilkCookie | 27 | 21.74 | 21.24 | 0.773 | 0.750 | 396 |
| restormer | motion_strong | Popcorn | 30 | 19.55 | 18.42 | 0.650 | 0.601 | 475 |
| restormer | motion_strong | Ujikintoki | 30 | 21.94 | 21.60 | 0.737 | 0.717 | 440 |
| **restormer** | **motion_strong** | **mean of 8** | | **20.32** | **19.85** | **0.690** | **0.663** | |
| restormer | defocus_strong | Chocolate | 31 | 21.33 | 22.35 | 0.615 | 0.671 | 489 |
| restormer | defocus_strong | Cupcake | 30 | 21.12 | 23.78 | 0.696 | 0.799 | 443 |
| restormer | defocus_strong | GearWorks | 27 | 18.92 | 20.78 | 0.653 | 0.703 | 411 |
| restormer | defocus_strong | Laboratory | 30 | 19.74 | 22.67 | 0.626 | 0.725 | 446 |
| restormer | defocus_strong | Limon | 19 | 20.30 | 22.55 | 0.587 | 0.681 | 288 |
| restormer | defocus_strong | MilkCookie | 27 | 22.09 | 24.42 | 0.742 | 0.799 | 399 |
| restormer | defocus_strong | Popcorn | 30 | 19.78 | 21.74 | 0.620 | 0.712 | 455 |
| restormer | defocus_strong | Ujikintoki | 30 | 23.03 | 26.14 | 0.706 | 0.795 | 437 |
| **restormer** | **defocus_strong** | **mean of 8** | | **20.79** | **23.05** | **0.656** | **0.736** | |
| rl_oracle | defocus_strong | Chocolate | 31 | 21.33 | 21.44 | 0.615 | 0.619 | 61 |
| rl_oracle | defocus_strong | Cupcake | 30 | 21.12 | 21.44 | 0.696 | 0.697 | 57 |
| rl_oracle | defocus_strong | GearWorks | 27 | 18.92 | 19.11 | 0.653 | 0.651 | 50 |
| rl_oracle | defocus_strong | Laboratory | 30 | 19.74 | 20.03 | 0.626 | 0.627 | 58 |
| rl_oracle | defocus_strong | Limon | 19 | 20.30 | 20.74 | 0.587 | 0.589 | 36 |
| rl_oracle | defocus_strong | MilkCookie | 27 | 22.09 | 22.18 | 0.742 | 0.738 | 49 |
| rl_oracle | defocus_strong | Popcorn | 30 | 19.78 | 19.90 | 0.620 | 0.621 | 56 |
| rl_oracle | defocus_strong | Ujikintoki | 30 | 23.03 | 23.58 | 0.706 | 0.703 | 54 |
| **rl_oracle** | **defocus_strong** | **mean of 8** | | **20.79** | **21.05** | **0.656** | **0.656** | |

Richardson-Lucy iterations, chosen by mean 2D PSNR on the dev scenes (Ujikintoki, Laboratory) only: 5: 21.77 dB, 10: 21.80 dB, 20: 21.77 dB, 40: 21.62 dB → **10**.
