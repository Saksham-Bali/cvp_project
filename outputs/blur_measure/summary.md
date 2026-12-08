# True blur measured from sharp/blurred pairs vs laser depth (diagnostic)

sigma* = Gaussian sigma (px, data_4 resolution) that best maps the sharp reference onto the blurred input, per 96 px patch with >= 60 % valid laser depth and above-median gradient energy. Gaussian rms radius = 1.41 sigma (our learned global kernel: ~3.7 px rms, i.e. sigma ~2.6 px).

| condition | scene | patches | sigma p10 / p50 / p90 | depth p10-p90 (m) | Spearman(sigma, depth) | const fit: c, rms | lens fit: A, z_f, rms | lens sigma at 1 / 2 / 5 m | varies > 25 %? |
|---|---|---|---|---|---|---|---|---|---|
| defocus_strong | Ujikintoki | 1080 | 6.5 / 7.8 / 9.5 | 3.11-5.31 | +0.10 | 7.92, 1.22 | 2.85, 0.33, 1.21 | 5.8 / 7.2 / 8.1 | no (19 %) |
| defocus_strong | Laboratory | 1079 | 6.0 / 7.0 / 8.5 | 2.66-5.62 | +0.09 | 7.12, 1.31 | 2.07, 0.27, 1.30 | 5.6 / 6.6 / 7.3 | no (18 %) |
| defocus_strong | Popcorn | 1076 | 6.0 / 7.0 / 9.0 | 2.79-4.90 | +0.03 | 7.42, 1.47 | 1.56, 0.20, 1.47 | 6.3 / 7.0 / 7.5 | no (21 %) |
| defocus_strong | Cupcake | 1080 | 6.0 / 7.0 / 8.5 | 2.83-6.43 | -0.05 | 7.30, 1.12 | 1.54, 0.20, 1.12 | 6.1 / 6.9 / 7.4 | no (18 %) |
| defocus_strong | GearWorks | 972 | 6.0 / 8.0 / 12.0 | 3.25-5.13 | +0.35 | 8.42, 2.17 | 13.60, 1.16, 2.08 | 1.9 / 4.9 / 9.0 | yes (38 %) |
| defocus_strong | Chocolate | 1185 | 6.0 / 7.0 / 9.0 | 2.03-3.37 | +0.22 | 7.20, 1.29 | 1.56, 0.20, 1.28 | 6.3 / 7.0 / 7.5 | no (21 %) |
| defocus_strong | MilkCookie | 971 | 7.0 / 8.0 / 11.0 | 3.02-5.38 | -0.00 | 8.23, 1.59 | 1.74, 0.20, 1.59 | 6.9 / 7.8 / 8.3 | no (25 %) |
| defocus_strong | Limon | 751 | 9.0 / 10.5 / 12.0 | 2.39-4.83 | +0.43 | 10.44, 1.14 | 5.54, 0.46, 1.04 | 6.5 / 9.3 / 10.9 | no (14 %) |
| motion_strong | Ujikintoki | 1080 | 3.5 / 11.0 / 12.0 | 3.11-5.31 | +0.04 | 9.12, 3.42 | 1.92, 0.20, 3.42 | 7.7 / 8.6 / 9.2 | yes (39 %) |
| motion_strong | Laboratory | 1079 | 5.5 / 12.0 / 12.0 | 2.66-5.62 | +0.15 | 9.86, 2.86 | 6.61, 0.57, 2.81 | 5.0 / 8.3 / 10.3 | yes (27 %) |
| motion_strong | Popcorn | 1076 | 7.0 / 12.0 / 12.0 | 2.79-4.90 | +0.15 | 10.73, 2.11 | 2.75, 0.24, 2.10 | 8.7 / 10.1 / 10.9 | no (21 %) |
| motion_strong | Cupcake | 1080 | 4.5 / 9.5 / 12.0 | 2.83-6.43 | +0.02 | 8.98, 3.07 | 1.89, 0.20, 3.07 | 7.6 / 8.5 / 9.1 | yes (39 %) |
| motion_strong | GearWorks | 972 | 3.0 / 10.0 / 12.0 | 3.25-5.13 | -0.12 | 8.66, 3.70 | 1.82, 0.20, 3.72 | 7.3 / 8.2 / 8.7 | yes (45 %) |
| motion_strong | Chocolate | 1186 | 6.0 / 11.0 / 12.0 | 2.03-3.36 | +0.21 | 9.83, 2.54 | 3.73, 0.33, 2.52 | 7.6 / 9.4 / 10.5 | yes (27 %) |
| motion_strong | MilkCookie | 971 | 5.5 / 12.0 / 12.0 | 3.02-5.38 | +0.03 | 10.20, 2.90 | 5.59, 0.48, 2.88 | 6.1 / 8.8 / 10.5 | yes (27 %) |
| motion_strong | Limon | 751 | 3.5 / 10.5 / 12.0 | 2.39-4.83 | -0.01 | 8.90, 3.48 | 1.89, 0.20, 3.49 | 7.6 / 8.5 / 9.1 | yes (40 %) |

Reading guide: 'varies > 25 %' compares (p90 - p10) / (2 * median) of sigma*. If defocus sigma is roughly constant, a global kernel is the right model (Task 5d not needed) and its failure is an optimisation problem. Motion rows: the sharp reference is shifted against the blurred input, so sigma* is only a rough size; it should fall with depth (negative Spearman).
