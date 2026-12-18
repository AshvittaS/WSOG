# OT-WG run (780 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.265 | 0.436 | 0.053 | 0.291 | 0.127 | n/a |
| OT-WG no_logdet | 0.385 | 0.606 | 0.188 | 0.436 | 0.116 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -10790.2 | -10635.7 | 0.000103 |
| em | 1 | 39 | -14147.0 | -13989.3 | 9.5e-05 |
| em | 2 | 39 | -14784.8 | -14655.0 | 7.82e-05 |
| em | 3 | 39 | -15216.6 | -15103.0 | 6.55e-05 |
| em | 4 | 39 | -15555.6 | -15457.3 | 5.6e-05 |
| em | 5 | 39 | -15794.4 | -15706.4 | 4.87e-05 |
| post-merge | 0 | 26 | -15971.0 | -15888.4 | 4.33e-05 |
| post-merge | 1 | 26 | -16193.8 | -16118.0 | 4.03e-05 |
| post-merge | 2 | 26 | -16381.5 | -16307.4 | 3.69e-05 |
| final | 9 | 26 | -16558.4 | -16483.3 | 3.37e-05 |
