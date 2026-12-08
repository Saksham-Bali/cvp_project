# Final numbers (generated 2026-12-08T19:11 from 180 runs by scripts/final_numbers.py)

## Table 1. Strong motion blur, per scene (F@5; plain = mean over its seeds; v2 = mean of 2 seeds)

| scene | set | plain (n) | sharp | damage | v1 | v2 | ΔF@5 v1 | ΔF@5 v2 | gap closed v1 | gap closed v2 | ΔPSNR v2 | v2 path cm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ujikintoki | dev | 0.623 (3) | 0.789 | 0.166 | 0.655 | 0.668 | +0.032 | +0.045 | 19 % | 27 % | +2.36 dB | 4.4 |
| Laboratory | dev | 0.440 (3) | 0.636 | 0.196 | 0.488 | 0.509 | +0.047 | +0.069 | 24 % | 35 % | +2.85 dB | 4.2 |
| Popcorn | held-out | 0.696 (2) | 0.836 | 0.139 | 0.714 | 0.719 | +0.018 | +0.022 | 13 % | 16 % | +2.50 dB | 4.0 |
| Cupcake | held-out | 0.365 (2) | 0.556 | 0.191 | 0.376 | 0.404 | +0.011 | +0.039 | 6 % | 20 % | +2.76 dB | 4.0 |
| GearWorks | held-out | 0.661 (2) | 0.806 | 0.146 | 0.680 | 0.679 | +0.020 | +0.019 | 14 % | 13 % | +1.12 dB | 5.7 |
| Chocolate | held-out | 0.702 (2) | 0.830 | 0.128 | 0.702 | 0.724 | +0.001 | +0.022 | 0 % | 17 % | +3.02 dB | 3.0 |
| MilkCookie | held-out | 0.377 (2) | 0.502 | 0.125 | 0.422 | 0.446 | +0.045 | +0.069 | 36 % | 55 % | +2.00 dB | 4.9 |
| Limon | held-out | 0.664 (2) | 0.723 | 0.059 | 0.635 | 0.670 | -0.030 | +0.006 | -50 % | 10 % | +2.77 dB | 3.2 |

## Table 2. Aggregates (ΔF@5 vs plain, 95 % bootstrap CI over scenes)

| scenes | model | ΔF@5 [95 % CI] | scenes better | gap closed (mean of scenes) | gap closed (pooled) | ΔPSNR test |
|---|---|---|---|---|---|---|
| 6 held-out | v1 | +0.011 [-0.008, +0.028] | 5/6 | 3 % | 8 % | +1.98 dB (min +0.93) |
| 6 held-out | v2 | +0.029 [+0.016, +0.048] | 6/6 | 22 % | 22 % | +2.36 dB (min +1.12) |
| 6 held-out | v2 − v1 | +0.019 [+0.008, +0.029] | 5/6 | | | |
| all 8 | v1 | +0.018 [+0.001, +0.033] | 7/8 | 8 % | 12 % | +2.01 dB (min +0.93) |
| all 8 | v2 | +0.036 [+0.022, +0.052] | 8/8 | 24 % | 25 % | +2.42 dB (min +1.12) |
| all 8 | v2 − v1 | +0.018 [+0.010, +0.026] | 7/8 | | | |
| 2 dev | v1 | +0.039 [+0.032, +0.047] | 2/2 | 22 % | 22 % | +2.08 dB (min +1.90) |
| 2 dev | v2 | +0.057 [+0.045, +0.069] | 2/2 | 31 % | 32 % | +2.60 dB (min +2.36) |
| 2 dev | v2 − v1 | +0.018 [+0.013, +0.022] | 2/2 | | | |

Mean damage over 8 scenes (sharp − plain): 0.144 F@5 (range 0.059–0.196).

## Table 3. Every variant, strong motion (ΔF@5 and ΔPSNR vs plain; dev = Ujikintoki + Laboratory)

| variant | ΔF@5 dev | gap closed dev | ΔPSNR dev | n dev | ΔF@5 held-out | gap closed held-out | n held-out | note |
|---|---|---|---|---|---|---|---|---|
| A_mixed0.25 | +0.008 | 4 % | +0.96 | 2 | — | — | 0 | uses sharp images |
| B_b0.5 | +0.006 | 3 % | -0.13 | 2 | — | — | 0 |  |
| Bminus_b0.5 | +0.001 | -0 % | -0.01 | 2 | — | — | 0 |  |
| Brand_b0.5 | +0.018 | 9 % | -0.01 | 2 | — | — | 0 |  |
| absgs | +0.009 | 6 % | -0.02 | 1 | — | — | 0 |  |
| adc_g1.3e-4 | +0.009 | 5 % | -0.01 | 2 | — | — | 0 |  |
| deblur_restormer | +0.028 | 15 % | -0.06 | 2 | +0.032 | 24 % | 6 |  |
| mcmc_capB | -0.017 | -10 % | -0.02 | 1 | — | — | 0 |  |
| mixed0.25 | +0.022 | 12 % | +0.91 | 2 | — | — | 0 | uses sharp images |
| psf | +0.006 | 3 % | +0.11 | 2 | — | — | 0 |  |
| sharp_control | +0.180 | 100 % | +12.39 | 2 | +0.131 | 100 % | 6 | uses sharp images |
| traj | +0.039 | 22 % | +2.08 | 2 | +0.011 | 3 % | 6 |  |
| traj_free_v2 | +0.057 | 31 % | +2.60 | 2 | +0.029 | 22 % | 6 |  |
| traj_g1.3e-4 | +0.062 | 34 % | +2.10 | 2 | — | — | 0 |  |
| traj_oracle5 | -0.042 | -25 % | -0.18 | 2 | — | — | 0 | oracle |
| traj_oracle5_norot | +0.040 | 21 % | +1.60 | 2 | +0.018 | 7 % | 6 | oracle |
| traj_oracle6 | -0.038 | -23 % | -0.23 | 2 | — | — | 0 | oracle |
| traj_oracle6_g22 | -0.026 | -15 % | -0.23 | 2 | — | — | 0 | oracle |
| traj_oracle6_norot | +0.050 | 26 % | +1.65 | 2 | +0.013 | -1 % | 6 | oracle |
| traj_oracle6_norot_g22 | +0.055 | 29 % | +1.58 | 2 | — | — | 0 | oracle |
| traj_seed1 | +0.045 | 27 % | +1.83 | 1 | — | — | 0 |  |
| traj_shared | +0.041 | 22 % | +1.90 | 2 | — | — | 0 |  |
| traj_shared_strict | +0.011 | 5 % | +0.03 | 2 | — | — | 0 |  |

## Table 4. Oracles (dev scenes): validity and the ceiling

| oracle | valid (ΔPSNR ≥ +1 dB on both dev scenes) | ΔPSNR Uji / Lab | gap closed (dev mean) | PSNR vs blurred input (dev mean) |
|---|---|---|---|---|
| traj_oracle5 | no | -0.10 / -0.25 | -25 % | 31.57 |
| traj_oracle5_norot | yes | +1.49 / +1.71 | 21 % | 27.37 |
| traj_oracle6 | no | -0.14 / -0.32 | -23 % | 30.87 |
| traj_oracle6_g22 | no | -0.13 / -0.33 | -15 % | 30.89 |
| traj_oracle6_norot | yes | +1.56 / +1.73 | 26 % | 26.14 |
| traj_oracle6_norot_g22 | yes | +1.52 / +1.64 | 29 % | 26.14 |

Ceiling (rule: valid, then best PSNR vs blurred input): **traj_oracle5_norot**, gap closed 21 % on the dev scenes → headline bracket **15-30 %**.

## Table 5. Blur damage split (plain blurred run − sharp control, mean of 8 scenes; negative = worse than sharp)

| surfaces | ΔP@2 | ΔR@2 | ΔP@5 | ΔR@5 | ΔP@10 | ΔR@10 |
|---|---|---|---|---|---|---|
| all | -0.155 | -0.186 | -0.128 | -0.157 | -0.079 | -0.119 |
| texture_high | -0.196 | -0.254 | -0.131 | -0.178 | -0.055 | -0.115 |
| texture_low | -0.073 | -0.103 | -0.061 | -0.121 | -0.032 | -0.117 |
| defocus: all | -0.154 | -0.182 | -0.139 | -0.151 | -0.091 | -0.104 |
| defocus: texture_high | -0.190 | -0.264 | -0.133 | -0.181 | -0.067 | -0.108 |
| defocus: texture_low | -0.064 | -0.090 | -0.058 | -0.104 | -0.028 | -0.100 |

## Table 6. Strong defocus

| scene | plain (n) | sharp | damage | measured σ px | learned σ px (v1) | Δ B_b0.5 | Δ Bminus_b0.5 | Δ Brand_b0.5 | Δ adc_g1.3e-4 | Δ deblur_restormer | Δ deblur_rl_oracle | Δ psf | Δ psf_c | Δ psf_g1.3e-4 | Δ psf_oracle | Δ psf_seed1 | Δ psf_wide | Δ psf_wide_seed1 | Δ traj |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ujikintoki | 0.676 (3) | 0.789 | 0.113 | 7.92 | 2.58 | +0.010 | +0.006 | +0.004 | +0.015 | +0.048 | +0.052 | +0.001 | -0.004 | +0.011 | +0.045 | +0.011 | +0.042 | +0.045 | -0.064 |
| Laboratory | 0.464 (3) | 0.636 | 0.172 | 7.12 | 2.58 | -0.007 | -0.001 | -0.008 | +0.009 | +0.070 | +0.064 | +0.032 | +0.024 | +0.045 | +0.163 | — | +0.128 | +0.128 | -0.049 |
| Popcorn | 0.729 (1) | 0.836 | 0.106 | 7.42 | 2.46 | — | — | — | — | +0.028 | +0.033 | +0.012 | — | — | +0.080 | — | +0.052 | — | — |
| Cupcake | 0.367 (1) | 0.556 | 0.189 | 7.30 | 2.60 | — | — | — | — | +0.083 | +0.073 | -0.016 | — | — | +0.106 | — | +0.057 | — | — |
| GearWorks | 0.624 (1) | 0.806 | 0.182 | 8.42 | 2.34 | — | — | — | — | +0.077 | +0.049 | +0.010 | — | — | +0.111 | — | +0.072 | — | — |
| Chocolate | 0.741 (1) | 0.830 | 0.089 | 7.20 | 2.63 | — | — | — | — | +0.065 | +0.076 | +0.013 | — | — | +0.082 | — | +0.068 | — | — |
| MilkCookie | 0.322 (1) | 0.502 | 0.181 | 8.23 | 2.84 | — | — | — | — | +0.083 | +0.058 | +0.030 | — | — | +0.197 | — | +0.193 | — | — |
| Limon | 0.599 (1) | 0.723 | 0.124 | 10.44 | 2.80 | — | — | — | — | +0.068 | +0.066 | -0.001 | — | — | +0.099 | — | +0.059 | — | — |

- `B_b0.5`: 2 scenes, ΔF@5 +0.001, better 1/2, gap closed 2 %, ΔPSNR -0.03 dB

- `Bminus_b0.5`: 2 scenes, ΔF@5 +0.003, better 1/2, gap closed 3 %, ΔPSNR -0.02 dB

- `Brand_b0.5`: 2 scenes, ΔF@5 -0.002, better 1/2, gap closed -1 %, ΔPSNR -0.03 dB

- `adc_g1.3e-4`: 2 scenes, ΔF@5 +0.012, better 2/2, gap closed 10 %, ΔPSNR -0.03 dB

- `deblur_restormer`: 8 scenes, ΔF@5 +0.065 [+0.052, +0.076], better 8/8, gap closed 46 %, ΔPSNR +2.16 dB

- `deblur_rl_oracle`: 8 scenes, ΔF@5 +0.059 [+0.049, +0.068], better 8/8, gap closed 44 %, ΔPSNR +0.32 dB

- `psf`: 8 scenes, ΔF@5 +0.010 [-0.001, +0.020], better 6/8, gap closed 7 %, ΔPSNR -0.11 dB

- `psf_c`: 2 scenes, ΔF@5 +0.010, better 1/2, gap closed 5 %, ΔPSNR -0.14 dB

- `psf_g1.3e-4`: 2 scenes, ΔF@5 +0.028, better 2/2, gap closed 18 %, ΔPSNR -0.19 dB

- `psf_oracle`: 8 scenes, ΔF@5 +0.110 [+0.081, +0.143], better 8/8, gap closed 76 %, ΔPSNR -1.66 dB

- `psf_seed1`: 1 scenes, ΔF@5 +0.011, better 1/1, gap closed 10 %, ΔPSNR -0.05 dB

- `psf_wide`: 8 scenes, ΔF@5 +0.084 [+0.056, +0.120], better 8/8, gap closed 58 %, ΔPSNR -1.18 dB

- `psf_wide_seed1`: 2 scenes, ΔF@5 +0.086, better 2/2, gap closed 57 %, ΔPSNR -0.91 dB

- `traj`: 2 scenes, ΔF@5 -0.057, better 0/2, gap closed -43 %, ΔPSNR -0.29 dB
- defocus oracle `deblur_rl_oracle`: valid False, gap closed (dev) 41 %
- defocus oracle `psf_oracle`: valid False, gap closed (dev) 67 %

## Table 7. Seed noise (std of F@5 over seeds, per scene)

| scene | plain motion | v2 motion | plain defocus |
|---|---|---|---|
| Ujikintoki | 0.006 | 0.014 | 0.004 |
| Laboratory | 0.014 | 0.017 | 0.025 |
| Popcorn | 0.019 | 0.028 | — |
| Cupcake | 0.002 | 0.007 | — |
| GearWorks | 0.003 | 0.004 | — |
| Chocolate | 0.010 | 0.011 | — |
| MilkCookie | 0.013 | 0.013 | — |
| Limon | 0.004 | 0.013 | — |

## Table 8. Deblur first (A) vs blur-aware reconstruction (B), all scenes with both (Δ vs plain; A − B: 95 % bootstrap CI over scenes; LPIPS lower is better)

**motion**

| model | tag | ΔF@5 [95 % CI] | scenes better | gap closed | ΔPSNR test | ΔLPIPS test | n |
|---|---|---|---|---|---|---|---|
| A (Restormer) | deblur_restormer | +0.031 [+0.022, +0.043] | 8/8 | 22 % | -0.37 dB | -0.051 | 8 |
| B (traj_free_v2) | traj_free_v2 | +0.036 [+0.022, +0.052] | 8/8 | 24 % | +2.42 dB | -0.142 | 8 |
| oracle (traj_oracle5_norot) | traj_oracle5_norot | +0.024 [-0.003, +0.048] | 7/8 | 10 % | +0.23 dB | -0.050 | 8 |

- deblur_restormer − traj_free_v2 (n = 8): F5 -0.005 [-0.021, +0.010] → no clear difference; PSNR -2.79 [-3.22, -2.30] → B better; LPIPS +0.091 [+0.079, +0.102] → B better

**defocus**

| model | tag | ΔF@5 [95 % CI] | scenes better | gap closed | ΔPSNR test | ΔLPIPS test | n |
|---|---|---|---|---|---|---|---|
| A (Restormer) | deblur_restormer | +0.065 [+0.052, +0.076] | 8/8 | 46 % | +2.16 dB | -0.260 | 8 |
| A (RL, oracle kernel) | deblur_rl_oracle | +0.059 [+0.049, +0.068] | 8/8 | 44 % | +0.32 dB | -0.015 | 8 |
| B (psf_wide) | psf_wide | +0.084 [+0.056, +0.120] | 8/8 | 58 % | -1.18 dB | -0.163 | 8 |
| oracle (psf_oracle) | psf_oracle | +0.110 [+0.081, +0.143] | 8/8 | 76 % | -1.66 dB | -0.141 | 8 |

- deblur_restormer − psf_wide (n = 8): F5 -0.018 [-0.050, +0.007] → no clear difference; PSNR +3.34 [+2.61, +4.09] → A better; LPIPS -0.097 [-0.133, -0.072] → A better

- deblur_rl_oracle − psf_wide (n = 8): F5 -0.025 [-0.062, +0.003] → no clear difference; PSNR +1.50 [+1.14, +2.05] → A better; LPIPS +0.147 [+0.117, +0.171] → B better


## Table 9. Number of Gaussians (thousands; plain, v2 and psf_wide = mean over their seeds)

| scene | plain motion | plain defocus | sharp | v2 motion | psf_wide defocus |
|---|---|---|---|---|---|
| Ujikintoki | 167 | 60 | 327 | 185 | 62 |
| Laboratory | 183 | 120 | 652 | 280 | 126 |
| Popcorn | 150 | 74 | 575 | 208 | 86 |
| Cupcake | 187 | 75 | 409 | 224 | 77 |
| GearWorks | 223 | 128 | 478 | 337 | 187 |
| Chocolate | 153 | 78 | 696 | 216 | 74 |
| MilkCookie | 127 | 78 | 285 | 191 | 133 |
| Limon | 222 | 53 | 422 | 302 | 57 |
| mean of 8 | 176 | 83 | 480 | 243 | 100 |

Sharp / plain: motion 2.72×, defocus 5.78×.
