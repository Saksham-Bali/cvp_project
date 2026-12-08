# Geometry against the sharp-photo points: blurball (motion_deblurnerf)

Reference: 793 points triangulated from 4 sharp photos with the known poses (1623 observations). Scene scaled to a median depth of 2 m.

| model | agree@2cm | agree@5cm | agree@10cm | d agree@5 vs plain | median abs dz (cm) | coverage | complete@5cm |
|---|---|---|---|---|---|---|---|
| vanilla | 0.199 | 0.483 | 0.736 | +0.000 | 5.20 | 0.999 | 0.793 |
| deblur_restormer | 0.248 | 0.542 | 0.758 | +0.059 | 4.43 | 0.999 | 0.839 |
| traj | 0.178 | 0.488 | 0.748 | +0.005 | 5.11 | 0.998 | 0.858 |
| traj_free_v2 | 0.142 | 0.444 | 0.730 | -0.039 | 5.67 | 0.996 | 0.849 |
| sfm_points_from_blurred_photos | - | - | - | - | - | - | 0.939 |
