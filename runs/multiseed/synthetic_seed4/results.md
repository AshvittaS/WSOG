# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.326 | 0.576 | 0.116 | 0.383 | 0.062 | 0.374 |
| varifold_kmeans_raw | 0.426 | 0.674 | 0.244 | 0.518 | 0.107 | 0.474 |
| varifold_kmeans_gauge | 0.660 | 0.814 | 0.509 | 0.723 | 0.082 | 0.303 |
| OT-WG full | 0.638 | 0.793 | 0.412 | 0.652 | 0.054 | 0.196 |
| OT-WG no_logdet | 0.674 | 0.822 | 0.517 | 0.688 | 0.038 | 0.150 |
| OT-WG no_shared_prior | 0.596 | 0.788 | 0.442 | 0.617 | 0.031 | 0.216 |
| OT-WG no_writer_offsets | 0.610 | 0.780 | 0.389 | 0.624 | 0.047 | 0.205 |
| OT-WG untempered | 0.574 | 0.741 | 0.363 | 0.596 | 0.053 | 0.297 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -9314.4 | -9247.6 | 7.82e-05 |
| em | 1 | 39 | -9805.7 | -9756.8 | 7.13e-05 |
| em | 2 | 39 | -9958.4 | -9919.2 | 6.33e-05 |
| em | 3 | 39 | -10051.7 | -10016.6 | 5.78e-05 |
| em | 4 | 39 | -10115.2 | -10083.9 | 5.42e-05 |
| em | 5 | 39 | -10165.5 | -10135.8 | 5.18e-05 |
| post-merge | 0 | 26 | -10053.2 | -10033.8 | 5e-05 |
| post-merge | 1 | 26 | -10127.1 | -10106.9 | 5.45e-05 |
| post-merge | 2 | 26 | -10164.1 | -10143.7 | 5.57e-05 |
| final | 9 | 26 | -10188.7 | -10167.6 | 5.57e-05 |
