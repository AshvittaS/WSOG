# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.327 | 0.530 | 0.083 | 0.353 | 0.186 | n/a |
| varifold_kmeans_raw | 0.410 | 0.668 | 0.240 | 0.442 | 0.184 | n/a |
| varifold_kmeans_gauge | 0.679 | 0.831 | 0.545 | 0.712 | 0.098 | n/a |
| OT-WG full | 0.763 | 0.881 | 0.636 | 0.763 | 0.038 | n/a |
| OT-WG no_logdet | 0.769 | 0.895 | 0.671 | 0.788 | 0.047 | n/a |
| OT-WG no_shared_prior | 0.750 | 0.868 | 0.607 | 0.763 | 0.063 | n/a |
| OT-WG no_writer_offsets | 0.731 | 0.874 | 0.605 | 0.737 | 0.052 | n/a |
| OT-WG untempered | 0.737 | 0.874 | 0.625 | 0.763 | 0.074 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -8954.7 | -8900.8 | 6.24e-05 |
| em | 1 | 39 | -9525.1 | -9485.3 | 5.82e-05 |
| em | 2 | 39 | -9679.5 | -9646.6 | 5.29e-05 |
| em | 3 | 39 | -9772.4 | -9744.1 | 4.94e-05 |
| em | 4 | 39 | -9840.8 | -9816.9 | 4.71e-05 |
| em | 5 | 39 | -9897.1 | -9876.8 | 4.56e-05 |
| post-merge | 0 | 26 | -9782.1 | -9770.4 | 4.46e-05 |
| post-merge | 1 | 26 | -9866.6 | -9855.2 | 4.86e-05 |
| post-merge | 2 | 26 | -9911.1 | -9900.3 | 4.97e-05 |
| final | 9 | 26 | -9944.8 | -9934.6 | 4.97e-05 |
