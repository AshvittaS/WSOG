# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.296 | 0.529 | 0.065 | 0.366 | 0.056 | 0.421 |
| varifold_kmeans_raw | 0.408 | 0.617 | 0.172 | 0.451 | 0.066 | 0.374 |
| varifold_kmeans_gauge | 0.613 | 0.788 | 0.445 | 0.662 | 0.052 | 0.255 |
| OT-WG full | 0.739 | 0.836 | 0.566 | 0.739 | 0.056 | 0.191 |
| OT-WG no_logdet | 0.761 | 0.864 | 0.626 | 0.775 | 0.057 | 0.178 |
| OT-WG no_shared_prior | 0.746 | 0.843 | 0.584 | 0.761 | 0.062 | 0.210 |
| OT-WG no_writer_offsets | 0.725 | 0.844 | 0.570 | 0.739 | 0.051 | 0.121 |
| OT-WG untempered | 0.648 | 0.769 | 0.421 | 0.662 | 0.062 | 0.211 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -9275.8 | -9197.8 | 6.92e-05 |
| em | 1 | 39 | -9835.8 | -9773.9 | 6.28e-05 |
| em | 2 | 39 | -9999.8 | -9946.7 | 5.58e-05 |
| em | 3 | 39 | -10110.1 | -10063.1 | 5.11e-05 |
| em | 4 | 39 | -10189.6 | -10148.0 | 4.79e-05 |
| em | 5 | 39 | -10252.8 | -10215.5 | 4.57e-05 |
| post-merge | 0 | 26 | -10202.4 | -10183.9 | 4.41e-05 |
| post-merge | 1 | 26 | -10262.7 | -10245.1 | 4.6e-05 |
| post-merge | 2 | 26 | -10300.2 | -10284.1 | 4.65e-05 |
| final | 9 | 26 | -10332.3 | -10317.1 | 4.64e-05 |
