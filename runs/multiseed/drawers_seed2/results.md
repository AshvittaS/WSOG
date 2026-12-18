# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.378 | 0.587 | 0.143 | 0.417 | 0.163 | n/a |
| varifold_kmeans_raw | 0.622 | 0.757 | 0.418 | 0.641 | 0.137 | n/a |
| varifold_kmeans_gauge | 0.814 | 0.904 | 0.731 | 0.846 | 0.059 | n/a |
| OT-WG full | 0.776 | 0.902 | 0.685 | 0.795 | 0.044 | n/a |
| OT-WG no_logdet | 0.821 | 0.919 | 0.744 | 0.833 | 0.038 | n/a |
| OT-WG no_shared_prior | 0.776 | 0.897 | 0.680 | 0.801 | 0.052 | n/a |
| OT-WG no_writer_offsets | 0.782 | 0.906 | 0.687 | 0.801 | 0.047 | n/a |
| OT-WG untempered | 0.763 | 0.881 | 0.655 | 0.782 | 0.054 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -8877.4 | -8822.1 | 6.69e-05 |
| em | 1 | 39 | -9451.6 | -9405.0 | 6.13e-05 |
| em | 2 | 39 | -9592.0 | -9554.8 | 5.59e-05 |
| em | 3 | 39 | -9680.7 | -9649.6 | 5.23e-05 |
| em | 4 | 39 | -9749.3 | -9721.0 | 5.01e-05 |
| em | 5 | 39 | -9804.4 | -9778.8 | 4.87e-05 |
| post-merge | 0 | 26 | -9773.1 | -9765.4 | 4.77e-05 |
| post-merge | 1 | 26 | -9828.0 | -9820.4 | 5.01e-05 |
| post-merge | 2 | 26 | -9862.9 | -9855.0 | 5.09e-05 |
| final | 9 | 26 | -9892.3 | -9883.9 | 5.09e-05 |
