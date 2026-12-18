# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.359 | 0.560 | 0.103 | 0.385 | 0.178 | n/a |
| varifold_kmeans_raw | 0.468 | 0.688 | 0.261 | 0.513 | 0.172 | n/a |
| varifold_kmeans_gauge | 0.801 | 0.876 | 0.660 | 0.814 | 0.083 | n/a |
| OT-WG full | 0.821 | 0.896 | 0.715 | 0.840 | 0.050 | n/a |
| OT-WG no_logdet | 0.827 | 0.904 | 0.735 | 0.853 | 0.055 | n/a |
| OT-WG no_shared_prior | 0.795 | 0.886 | 0.666 | 0.808 | 0.052 | n/a |
| OT-WG no_writer_offsets | 0.782 | 0.880 | 0.650 | 0.801 | 0.056 | n/a |
| OT-WG untempered | 0.724 | 0.851 | 0.603 | 0.763 | 0.074 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -8999.9 | -8950.3 | 6.37e-05 |
| em | 1 | 39 | -9569.7 | -9531.6 | 5.87e-05 |
| em | 2 | 39 | -9723.0 | -9688.9 | 5.31e-05 |
| em | 3 | 39 | -9822.6 | -9793.4 | 4.96e-05 |
| em | 4 | 39 | -9896.4 | -9869.8 | 4.73e-05 |
| em | 5 | 39 | -9952.0 | -9926.9 | 4.57e-05 |
| post-merge | 0 | 26 | -9864.8 | -9850.3 | 4.47e-05 |
| post-merge | 1 | 26 | -9926.8 | -9911.5 | 4.82e-05 |
| post-merge | 2 | 26 | -9964.5 | -9948.7 | 4.94e-05 |
| final | 9 | 26 | -9994.9 | -9978.7 | 4.98e-05 |
