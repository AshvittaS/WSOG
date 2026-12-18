# OT-WG run (780 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.252 | 0.412 | 0.059 | 0.278 | 0.128 | n/a |
| OT-WG no_logdet | 0.333 | 0.502 | 0.113 | 0.368 | 0.145 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -10316.2 | -10153.3 | 0.000102 |
| em | 1 | 39 | -14280.7 | -14082.8 | 9.39e-05 |
| em | 2 | 39 | -15040.0 | -14864.9 | 7.59e-05 |
| em | 3 | 39 | -15586.8 | -15430.6 | 6.21e-05 |
| em | 4 | 39 | -16012.4 | -15864.2 | 5.18e-05 |
| em | 5 | 39 | -16345.4 | -16213.0 | 4.39e-05 |
| post-merge | 0 | 26 | -16628.5 | -16514.6 | 3.78e-05 |
| post-merge | 1 | 26 | -16905.5 | -16804.1 | 3.33e-05 |
| post-merge | 2 | 26 | -17156.1 | -17063.6 | 2.92e-05 |
| final | 9 | 26 | -17376.1 | -17294.7 | 2.55e-05 |
