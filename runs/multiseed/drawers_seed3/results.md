# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.391 | 0.617 | 0.169 | 0.423 | 0.211 | n/a |
| varifold_kmeans_raw | 0.487 | 0.721 | 0.339 | 0.538 | 0.155 | n/a |
| varifold_kmeans_gauge | 0.782 | 0.905 | 0.705 | 0.821 | 0.058 | n/a |
| OT-WG full | 0.763 | 0.891 | 0.654 | 0.782 | 0.053 | n/a |
| OT-WG no_logdet | 0.782 | 0.892 | 0.680 | 0.801 | 0.062 | n/a |
| OT-WG no_shared_prior | 0.763 | 0.888 | 0.654 | 0.776 | 0.055 | n/a |
| OT-WG no_writer_offsets | 0.756 | 0.891 | 0.645 | 0.782 | 0.062 | n/a |
| OT-WG untempered | 0.750 | 0.874 | 0.624 | 0.776 | 0.062 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -8836.1 | -8788.3 | 6.89e-05 |
| em | 1 | 39 | -9398.3 | -9361.5 | 6.32e-05 |
| em | 2 | 39 | -9549.5 | -9522.4 | 5.71e-05 |
| em | 3 | 39 | -9642.8 | -9621.3 | 5.3e-05 |
| em | 4 | 39 | -9712.8 | -9694.0 | 5.02e-05 |
| em | 5 | 39 | -9768.7 | -9751.6 | 4.84e-05 |
| post-merge | 0 | 26 | -9629.4 | -9616.1 | 4.71e-05 |
| post-merge | 1 | 26 | -9738.5 | -9725.6 | 5.22e-05 |
| post-merge | 2 | 26 | -9788.2 | -9776.0 | 5.35e-05 |
| final | 9 | 26 | -9827.8 | -9815.1 | 5.35e-05 |
