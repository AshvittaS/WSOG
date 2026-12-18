# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.365 | 0.590 | 0.158 | 0.397 | 0.199 | n/a |
| varifold_kmeans_raw | 0.596 | 0.774 | 0.427 | 0.635 | 0.110 | n/a |
| varifold_kmeans_gauge | 0.782 | 0.907 | 0.720 | 0.821 | 0.051 | n/a |
| OT-WG full | 0.750 | 0.888 | 0.648 | 0.769 | 0.044 | n/a |
| OT-WG no_logdet | 0.801 | 0.903 | 0.702 | 0.808 | 0.043 | n/a |
| OT-WG no_shared_prior | 0.782 | 0.890 | 0.669 | 0.795 | 0.068 | n/a |
| OT-WG no_writer_offsets | 0.744 | 0.871 | 0.623 | 0.756 | 0.053 | n/a |
| OT-WG untempered | 0.750 | 0.861 | 0.610 | 0.763 | 0.062 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -8955.7 | -8907.6 | 6.73e-05 |
| em | 1 | 39 | -9505.0 | -9469.6 | 6.23e-05 |
| em | 2 | 39 | -9662.5 | -9634.4 | 5.65e-05 |
| em | 3 | 39 | -9762.7 | -9739.6 | 5.27e-05 |
| em | 4 | 39 | -9838.6 | -9818.6 | 5.02e-05 |
| em | 5 | 39 | -9898.2 | -9879.0 | 4.84e-05 |
| post-merge | 0 | 26 | -9740.7 | -9725.7 | 4.72e-05 |
| post-merge | 1 | 26 | -9834.9 | -9819.0 | 5.28e-05 |
| post-merge | 2 | 26 | -9880.4 | -9866.3 | 5.46e-05 |
| final | 9 | 26 | -9913.3 | -9900.8 | 5.49e-05 |
