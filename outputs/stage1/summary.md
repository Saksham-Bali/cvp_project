# Stage 1: published methods, geometry by structure type, across scenes

## motion_strong  (8 scenes with all 5 methods: Ujikintoki, Laboratory, Popcorn, Cupcake, GearWorks, Chocolate, MilkCookie, Limon)

| method | PSNR | F@5 overall | curv low | curv high | prox open | prox tight | tex low | tex high |
|---|---|---|---|---|---|---|---|---|
| 3DGS | 20.33 | 0.389 [0.315, 0.463] | 0.423 | 0.489 | 0.430 | 0.496 | 0.414 | 0.495 |
| Deblurring-3DGS | 20.64 | 0.400 [0.323, 0.473] | 0.444 | 0.519 | 0.450 | 0.528 | 0.426 | 0.522 |
| BAGS | 18.75 | 0.498 [0.430, 0.561] | 0.521 | 0.585 | 0.517 | 0.602 | 0.498 | 0.596 |
| CoCoGaussian | 20.14 | 0.515 [0.430, 0.592] | 0.541 | 0.611 | 0.542 | 0.622 | 0.513 | 0.622 |
| Deblur-GS | 18.04 | 0.421 [0.366, 0.473] | 0.449 | 0.537 | 0.457 | 0.548 | 0.435 | 0.541 |

Within-method structure gap (hard minus easy stratum, mean over scenes; sign count = scenes where hard > easy):

- curv high - low: 3DGS +0.066 (6/8); Deblurring-3DGS +0.075 (6/8); BAGS +0.064 (7/8); CoCoGaussian +0.070 (8/8); Deblur-GS +0.088 (7/8)
- prox tight - open: 3DGS +0.066 (7/8); Deblurring-3DGS +0.078 (7/8); BAGS +0.085 (7/8); CoCoGaussian +0.080 (8/8); Deblur-GS +0.091 (8/8)
- tex low - high: 3DGS -0.081 (0/8); Deblurring-3DGS -0.096 (0/8); BAGS -0.098 (1/8); CoCoGaussian -0.108 (1/8); Deblur-GS -0.105 (0/8)

Ranking: the best method by PSNR is not the best by geometry (F@5cm) in **6/8** scenes; Kendall tau(PSNR rank, F@5 rank) per scene: median +0.20 (range -0.60 to +0.80; 1 = identical ranking).

## defocus_strong  (8 scenes with all 5 methods: Ujikintoki, Laboratory, Popcorn, Cupcake, GearWorks, Chocolate, MilkCookie, Limon)

| method | PSNR | F@5 overall | curv low | curv high | prox open | prox tight | tex low | tex high |
|---|---|---|---|---|---|---|---|---|
| 3DGS | 20.83 | 0.386 [0.301, 0.469] | 0.414 | 0.478 | 0.417 | 0.503 | 0.403 | 0.489 |
| Deblurring-3DGS | 19.82 | 0.545 [0.439, 0.647] | 0.581 | 0.620 | 0.574 | 0.641 | 0.561 | 0.622 |
| BAGS | 21.01 | 0.502 [0.444, 0.556] | 0.524 | 0.596 | 0.523 | 0.620 | 0.493 | 0.611 |
| CoCoGaussian | 20.40 | 0.472 [0.384, 0.559] | 0.490 | 0.566 | 0.492 | 0.586 | 0.482 | 0.575 |
| Deblur-GS | 18.13 | 0.398 [0.348, 0.446] | 0.427 | 0.531 | 0.441 | 0.539 | 0.413 | 0.530 |

Within-method structure gap (hard minus easy stratum, mean over scenes; sign count = scenes where hard > easy):

- curv high - low: 3DGS +0.064 (7/8); Deblurring-3DGS +0.039 (6/8); BAGS +0.072 (8/8); CoCoGaussian +0.076 (7/8); Deblur-GS +0.103 (8/8)
- prox tight - open: 3DGS +0.085 (8/8); Deblurring-3DGS +0.067 (8/8); BAGS +0.097 (8/8); CoCoGaussian +0.093 (8/8); Deblur-GS +0.098 (8/8)
- tex low - high: 3DGS -0.085 (0/8); Deblurring-3DGS -0.061 (1/8); BAGS -0.118 (0/8); CoCoGaussian -0.092 (0/8); Deblur-GS -0.117 (0/8)

Ranking: the best method by PSNR is not the best by geometry (F@5cm) in **5/8** scenes; Kendall tau(PSNR rank, F@5 rank) per scene: median +0.40 (range +0.00 to +1.00; 1 = identical ranking).

## motion_mild  (8 scenes with all 5 methods: Ujikintoki, Laboratory, Popcorn, Cupcake, GearWorks, Chocolate, MilkCookie, Limon)

| method | PSNR | F@5 overall | curv low | curv high | prox open | prox tight | tex low | tex high |
|---|---|---|---|---|---|---|---|---|
| 3DGS | 23.15 | 0.431 [0.345, 0.509] | 0.439 | 0.533 | 0.456 | 0.544 | 0.437 | 0.541 |
| Deblurring-3DGS | 21.64 | 0.476 [0.352, 0.580] | 0.487 | 0.573 | 0.495 | 0.589 | 0.469 | 0.578 |
| BAGS | 20.19 | 0.536 [0.486, 0.581] | 0.549 | 0.635 | 0.546 | 0.658 | 0.513 | 0.644 |
| CoCoGaussian | 20.71 | 0.559 [0.464, 0.646] | 0.568 | 0.656 | 0.577 | 0.671 | 0.549 | 0.665 |
| Deblur-GS | 18.63 | 0.425 [0.366, 0.479] | 0.448 | 0.540 | 0.459 | 0.544 | 0.430 | 0.549 |

Within-method structure gap (hard minus easy stratum, mean over scenes; sign count = scenes where hard > easy):

- curv high - low: 3DGS +0.094 (7/8); Deblurring-3DGS +0.086 (7/8); BAGS +0.086 (8/8); CoCoGaussian +0.088 (8/8); Deblur-GS +0.092 (8/8)
- prox tight - open: 3DGS +0.088 (7/8); Deblurring-3DGS +0.094 (8/8); BAGS +0.112 (8/8); CoCoGaussian +0.094 (8/8); Deblur-GS +0.085 (8/8)
- tex low - high: 3DGS -0.104 (0/8); Deblurring-3DGS -0.109 (0/8); BAGS -0.131 (0/8); CoCoGaussian -0.117 (0/8); Deblur-GS -0.119 (0/8)

Ranking: the best method by PSNR is not the best by geometry (F@5cm) in **8/8** scenes; Kendall tau(PSNR rank, F@5 rank) per scene: median +0.30 (range -0.40 to +0.40; 1 = identical ranking).

## defocus_mild  (8 scenes with all 5 methods: Ujikintoki, Laboratory, Popcorn, Cupcake, GearWorks, Chocolate, MilkCookie, Limon)

| method | PSNR | F@5 overall | curv low | curv high | prox open | prox tight | tex low | tex high |
|---|---|---|---|---|---|---|---|---|
| 3DGS | 23.06 | 0.408 [0.328, 0.485] | 0.426 | 0.511 | 0.438 | 0.528 | 0.430 | 0.515 |
| Deblurring-3DGS | 21.63 | 0.570 [0.461, 0.672] | 0.592 | 0.651 | 0.593 | 0.675 | 0.580 | 0.655 |
| BAGS | 22.35 | 0.513 [0.451, 0.578] | 0.535 | 0.616 | 0.534 | 0.627 | 0.502 | 0.626 |
| CoCoGaussian | 21.82 | 0.488 [0.376, 0.598] | 0.499 | 0.585 | 0.507 | 0.609 | 0.480 | 0.600 |
| Deblur-GS | 18.61 | 0.394 [0.323, 0.457] | 0.422 | 0.512 | 0.431 | 0.520 | 0.402 | 0.520 |

Within-method structure gap (hard minus easy stratum, mean over scenes; sign count = scenes where hard > easy):

- curv high - low: 3DGS +0.085 (8/8); Deblurring-3DGS +0.059 (6/8); BAGS +0.081 (8/8); CoCoGaussian +0.086 (7/8); Deblur-GS +0.090 (8/8)
- prox tight - open: 3DGS +0.090 (7/8); Deblurring-3DGS +0.082 (8/8); BAGS +0.094 (7/8); CoCoGaussian +0.102 (7/8); Deblur-GS +0.089 (8/8)
- tex low - high: 3DGS -0.086 (0/8); Deblurring-3DGS -0.075 (1/8); BAGS -0.125 (0/8); CoCoGaussian -0.120 (0/8); Deblur-GS -0.118 (0/8)

Ranking: the best method by PSNR is not the best by geometry (F@5cm) in **3/8** scenes; Kendall tau(PSNR rank, F@5 rank) per scene: median +0.40 (range +0.00 to +0.60; 1 = identical ranking).

## Q1 interaction: does a blur-aware method's gain over 3DGS differ between hard and easy structure?

| condition | method | contrast | gain hard | gain easy | interaction [95% CI] | sign | p (exact) |
|---|---|---|---|---|---|---|---|
| motion_strong | Deblurring-3DGS | curv high - low | +0.030 | +0.021 | +0.009 [-0.035, +0.047] | 4/8 | 0.641 (Holm 1.000) |
| motion_strong | Deblurring-3DGS | prox tight - open | +0.031 | +0.020 | +0.012 [-0.025, +0.043] | 5/8 | 0.945 (Holm 1.000) |
| motion_strong | Deblurring-3DGS | tex low - high | +0.012 | +0.027 | -0.015 [-0.045, +0.010] | 3/8 | 0.547 (Holm 1.000) |
| motion_strong | BAGS | curv high - low | +0.096 | +0.098 | -0.002 [-0.025, +0.020] | 5/8 | 0.945 (Holm 1.000) |
| motion_strong | BAGS | prox tight - open | +0.105 | +0.087 | +0.018 [-0.007, +0.043] | 5/8 | 0.250 (Holm 1.000) |
| motion_strong | BAGS | tex low - high | +0.084 | +0.101 | -0.017 [-0.049, +0.011] | 4/8 | 0.547 (Holm 1.000) |
| motion_strong | CoCoGaussian | curv high - low | +0.122 | +0.118 | +0.004 [-0.018, +0.024] | 5/8 | 0.742 |
| motion_strong | CoCoGaussian | prox tight - open | +0.126 | +0.112 | +0.014 [-0.004, +0.031] | 5/8 | 0.195 |
| motion_strong | CoCoGaussian | tex low - high | +0.100 | +0.127 | -0.027 [-0.059, +0.001] | 2/8 | 0.195 |
| motion_strong | Deblur-GS | curv high - low | +0.048 | +0.026 | +0.023 [+0.004, +0.044] | 6/8 | 0.078 |
| motion_strong | Deblur-GS | prox tight - open | +0.052 | +0.027 | +0.024 [+0.004, +0.044] | 6/8 | 0.078 |
| motion_strong | Deblur-GS | tex low - high | +0.022 | +0.046 | -0.024 [-0.052, +0.003] | 3/8 | 0.195 |
| defocus_strong | Deblurring-3DGS | curv high - low | +0.142 | +0.167 | -0.025 [-0.062, +0.009] | 3/8 | 0.312 (Holm 1.000) |
| defocus_strong | Deblurring-3DGS | prox tight - open | +0.138 | +0.156 | -0.018 [-0.059, +0.025] | 3/8 | 0.547 (Holm 1.000) |
| defocus_strong | Deblurring-3DGS | tex low - high | +0.158 | +0.133 | +0.025 [-0.010, +0.059] | 5/8 | 0.250 (Holm 1.000) |
| defocus_strong | BAGS | curv high - low | +0.117 | +0.110 | +0.007 [-0.016, +0.029] | 5/8 | 0.547 (Holm 1.000) |
| defocus_strong | BAGS | prox tight - open | +0.117 | +0.105 | +0.012 [-0.015, +0.041] | 3/8 | 0.844 (Holm 1.000) |
| defocus_strong | BAGS | tex low - high | +0.090 | +0.122 | -0.032 [-0.050, -0.012] | 1/8 | 0.039 (Holm 0.469) |
| defocus_strong | CoCoGaussian | curv high - low | +0.088 | +0.076 | +0.012 [-0.010, +0.035] | 5/8 | 0.547 |
| defocus_strong | CoCoGaussian | prox tight - open | +0.083 | +0.075 | +0.008 [-0.010, +0.026] | 4/8 | 0.461 |
| defocus_strong | CoCoGaussian | tex low - high | +0.079 | +0.086 | -0.007 [-0.031, +0.016] | 3/8 | 0.742 |
| defocus_strong | Deblur-GS | curv high - low | +0.052 | +0.013 | +0.039 [+0.009, +0.068] | 7/8 | 0.055 |
| defocus_strong | Deblur-GS | prox tight - open | +0.036 | +0.024 | +0.013 [-0.016, +0.038] | 5/8 | 0.383 |
| defocus_strong | Deblur-GS | tex low - high | +0.009 | +0.041 | -0.032 [-0.059, -0.010] | 1/8 | 0.023 |
| motion_mild | Deblurring-3DGS | curv high - low | +0.040 | +0.048 | -0.008 [-0.039, +0.015] | 4/8 | 1.000 |
| motion_mild | Deblurring-3DGS | prox tight - open | +0.045 | +0.040 | +0.005 [-0.014, +0.023] | 5/8 | 0.641 |
| motion_mild | Deblurring-3DGS | tex low - high | +0.032 | +0.037 | -0.005 [-0.043, +0.028] | 4/8 | 0.945 |
| motion_mild | BAGS | curv high - low | +0.102 | +0.110 | -0.008 [-0.040, +0.028] | 3/8 | 0.742 |
| motion_mild | BAGS | prox tight - open | +0.115 | +0.091 | +0.024 [-0.007, +0.058] | 5/8 | 0.312 |
| motion_mild | BAGS | tex low - high | +0.076 | +0.103 | -0.027 [-0.069, +0.003] | 2/8 | 0.195 |
| motion_mild | CoCoGaussian | curv high - low | +0.123 | +0.128 | -0.005 [-0.039, +0.028] | 3/8 | 0.742 |
| motion_mild | CoCoGaussian | prox tight - open | +0.127 | +0.121 | +0.006 [-0.017, +0.026] | 4/8 | 0.742 |
| motion_mild | CoCoGaussian | tex low - high | +0.112 | +0.124 | -0.013 [-0.048, +0.017] | 5/8 | 0.844 |
| motion_mild | Deblur-GS | curv high - low | +0.007 | +0.008 | -0.001 [-0.028, +0.025] | 5/8 | 0.641 |
| motion_mild | Deblur-GS | prox tight - open | +0.000 | +0.004 | -0.003 [-0.025, +0.020] | 3/8 | 0.742 |
| motion_mild | Deblur-GS | tex low - high | -0.006 | +0.008 | -0.015 [-0.032, +0.004] | 3/8 | 0.250 |
| defocus_mild | Deblurring-3DGS | curv high - low | +0.141 | +0.166 | -0.026 [-0.082, +0.028] | 3/8 | 0.461 |
| defocus_mild | Deblurring-3DGS | prox tight - open | +0.146 | +0.154 | -0.008 [-0.063, +0.047] | 3/8 | 0.844 |
| defocus_mild | Deblurring-3DGS | tex low - high | +0.150 | +0.140 | +0.011 [-0.026, +0.051] | 4/8 | 0.844 |
| defocus_mild | BAGS | curv high - low | +0.106 | +0.109 | -0.003 [-0.029, +0.024] | 3/8 | 0.742 |
| defocus_mild | BAGS | prox tight - open | +0.099 | +0.095 | +0.004 [-0.021, +0.028] | 4/8 | 0.844 |
| defocus_mild | BAGS | tex low - high | +0.072 | +0.111 | -0.039 [-0.067, -0.011] | 1/8 | 0.055 |
| defocus_mild | CoCoGaussian | curv high - low | +0.074 | +0.073 | +0.001 [-0.018, +0.017] | 4/8 | 0.945 |
| defocus_mild | CoCoGaussian | prox tight - open | +0.081 | +0.069 | +0.012 [-0.002, +0.025] | 5/8 | 0.312 |
| defocus_mild | CoCoGaussian | tex low - high | +0.050 | +0.085 | -0.034 [-0.077, -0.002] | 2/8 | 0.148 |
| defocus_mild | Deblur-GS | curv high - low | +0.002 | -0.004 | +0.005 [-0.020, +0.030] | 6/8 | 0.547 |
| defocus_mild | Deblur-GS | prox tight - open | -0.008 | -0.007 | -0.001 [-0.019, +0.019] | 3/8 | 0.844 |
| defocus_mild | Deblur-GS | tex low - high | -0.028 | +0.004 | -0.033 [-0.056, -0.010] | 1/8 | 0.039 |

## Does image quality predict geometry?  (scene-centred Spearman over method x scene points)

- motion_strong: Spearman +0.04 over 40 points
- defocus_strong: Spearman +0.41 over 40 points
- motion_mild: Spearman +0.19 over 40 points
- defocus_mild: Spearman +0.45 over 40 points

Caveats: published depth maps are min-max normalised per image and were aligned to metric depth with a 2-parameter fit per view (same for every method). BAD-Gaussians is excluded (its released depth is identical in all four conditions). Strata F-scores mix structure with texture and distance, so compare methods WITHIN a stratum (the interaction test), not strata with each other, unless a sharp control is used.
