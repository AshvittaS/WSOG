# OT-WG run (780 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.265 | 0.457 | 0.070 | 0.299 | 0.149 | n/a |
| OT-WG no_logdet | 0.333 | 0.521 | 0.113 | 0.363 | 0.149 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -11061.0 | -10911.3 | 9.58e-05 |
| em | 1 | 39 | -14405.5 | -14235.6 | 8.72e-05 |
| em | 2 | 39 | -15027.4 | -14880.0 | 7.04e-05 |
| em | 3 | 39 | -15470.3 | -15347.6 | 5.82e-05 |
| em | 4 | 39 | -15820.7 | -15711.8 | 4.94e-05 |
| em | 5 | 39 | -16110.6 | -16009.6 | 4.3e-05 |
| post-merge | 0 | 26 | -16338.5 | -16241.6 | 3.82e-05 |
| post-merge | 1 | 26 | -16621.8 | -16531.5 | 3.52e-05 |
| post-merge | 2 | 26 | -16860.5 | -16770.9 | 3.17e-05 |
| final | 9 | 26 | -17091.9 | -17005.6 | 2.85e-05 |
