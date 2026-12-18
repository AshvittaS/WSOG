# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.333 | 0.560 | 0.093 | 0.381 | 0.162 | 0.419 |
| varifold_kmeans_raw | 0.444 | 0.667 | 0.240 | 0.500 | 0.125 | 0.389 |
| varifold_kmeans_gauge | 0.508 | 0.726 | 0.312 | 0.603 | 0.231 | 0.539 |
| OT-WG full | 0.714 | 0.841 | 0.564 | 0.754 | 0.073 | 0.174 |
| OT-WG no_logdet | 0.738 | 0.838 | 0.579 | 0.762 | 0.071 | 0.172 |
| OT-WG no_shared_prior | 0.659 | 0.790 | 0.450 | 0.698 | 0.087 | 0.342 |
| OT-WG no_writer_offsets | 0.667 | 0.802 | 0.471 | 0.698 | 0.108 | 0.280 |
| OT-WG untempered | 0.651 | 0.779 | 0.440 | 0.667 | 0.115 | 0.343 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -9808.7 | -9725.5 | 7.21e-05 |
| em | 1 | 39 | -10169.9 | -10106.1 | 6.59e-05 |
| em | 2 | 39 | -10301.3 | -10248.6 | 5.96e-05 |
| em | 3 | 39 | -10387.2 | -10344.6 | 5.54e-05 |
| em | 4 | 39 | -10449.1 | -10409.1 | 5.25e-05 |
| em | 5 | 39 | -10494.0 | -10459.8 | 5.06e-05 |
| post-merge | 0 | 26 | -10445.7 | -10429.4 | 4.95e-05 |
| post-merge | 1 | 26 | -10504.6 | -10491.4 | 5.22e-05 |
| post-merge | 2 | 26 | -10537.0 | -10523.8 | 5.32e-05 |
| final | 9 | 26 | -10560.9 | -10547.3 | 5.35e-05 |
