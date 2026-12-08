# Geometry against the sharp-photo points: blurball (motion_deblurnerf)

Reference: 793 points triangulated from 4 sharp photos with the known poses (1623 observations). Scene scaled to a median depth of 2 m.

| model | agree@2cm | agree@5cm | agree@10cm | d agree@5 vs plain | median abs dz (cm) | coverage | complete@5cm |
|---|---|---|---|---|---|---|---|
| vanilla_12k | 0.252 | 0.558 | 0.801 | - | 4.25 | 0.999 | 0.897 |
| deblur_restormer_12k | 0.282 | 0.598 | 0.808 | - | 3.81 | 0.998 | 0.921 |
