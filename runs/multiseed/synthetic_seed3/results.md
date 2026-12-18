# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.341 | 0.581 | 0.113 | 0.394 | 0.057 | 0.343 |
| varifold_kmeans_raw | 0.500 | 0.687 | 0.287 | 0.561 | 0.073 | 0.301 |
| varifold_kmeans_gauge | 0.750 | 0.851 | 0.585 | 0.780 | 0.079 | 0.120 |
| OT-WG full | 0.750 | 0.872 | 0.596 | 0.765 | 0.066 | 0.099 |
| OT-WG no_logdet | 0.811 | 0.907 | 0.698 | 0.826 | 0.074 | 0.070 |
| OT-WG no_shared_prior | 0.720 | 0.856 | 0.589 | 0.742 | 0.064 | 0.129 |
| OT-WG no_writer_offsets | 0.750 | 0.853 | 0.587 | 0.758 | 0.055 | 0.075 |
| OT-WG untempered | 0.682 | 0.817 | 0.472 | 0.727 | 0.057 | 0.169 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -9608.0 | -9526.5 | 6.99e-05 |
| em | 1 | 39 | -10094.0 | -10024.6 | 6.44e-05 |
| em | 2 | 39 | -10236.9 | -10177.5 | 5.79e-05 |
| em | 3 | 39 | -10323.2 | -10273.2 | 5.37e-05 |
| em | 4 | 39 | -10391.5 | -10346.7 | 5.09e-05 |
| em | 5 | 39 | -10443.0 | -10404.2 | 4.89e-05 |
| post-merge | 0 | 26 | -10392.2 | -10371.3 | 4.73e-05 |
| post-merge | 1 | 26 | -10445.0 | -10425.8 | 5e-05 |
| post-merge | 2 | 26 | -10474.7 | -10456.0 | 5.08e-05 |
| final | 9 | 26 | -10496.1 | -10478.1 | 5.09e-05 |
