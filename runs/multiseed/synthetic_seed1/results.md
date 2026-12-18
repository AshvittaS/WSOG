# OT-WG run (520 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| pixel_kmeans | 0.310 | 0.526 | 0.057 | 0.364 | 0.123 | 0.501 |
| varifold_kmeans_raw | 0.512 | 0.709 | 0.304 | 0.589 | 0.113 | 0.364 |
| varifold_kmeans_gauge | 0.574 | 0.804 | 0.454 | 0.682 | 0.115 | 0.371 |
| OT-WG full | 0.721 | 0.839 | 0.590 | 0.744 | 0.061 | 0.233 |
| OT-WG no_logdet | 0.760 | 0.861 | 0.642 | 0.775 | 0.045 | 0.216 |
| OT-WG no_shared_prior | 0.659 | 0.807 | 0.471 | 0.667 | 0.061 | 0.216 |
| OT-WG no_writer_offsets | 0.705 | 0.828 | 0.568 | 0.729 | 0.064 | 0.246 |
| OT-WG untempered | 0.705 | 0.826 | 0.562 | 0.736 | 0.074 | 0.292 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -9649.6 | -9580.9 | 7.49e-05 |
| em | 1 | 39 | -10131.9 | -10080.4 | 6.72e-05 |
| em | 2 | 39 | -10294.6 | -10251.4 | 5.94e-05 |
| em | 3 | 39 | -10401.9 | -10362.8 | 5.41e-05 |
| em | 4 | 39 | -10485.2 | -10450.7 | 5.05e-05 |
| em | 5 | 39 | -10547.8 | -10517.7 | 4.78e-05 |
| post-merge | 0 | 26 | -10464.8 | -10440.2 | 4.58e-05 |
| post-merge | 1 | 26 | -10541.9 | -10518.6 | 4.85e-05 |
| post-merge | 2 | 26 | -10585.9 | -10562.5 | 4.91e-05 |
| final | 9 | 26 | -10624.8 | -10603.3 | 4.89e-05 |
