# OT-WG run (780 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.325 | 0.487 | 0.094 | 0.350 | 0.134 | n/a |
| OT-WG no_logdet | 0.449 | 0.627 | 0.238 | 0.457 | 0.117 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -10138.0 | -9991.1 | 0.0001 |
| em | 1 | 39 | -13888.0 | -13718.7 | 9.77e-05 |
| em | 2 | 39 | -14467.5 | -14313.8 | 8.19e-05 |
| em | 3 | 39 | -14872.0 | -14731.2 | 6.97e-05 |
| em | 4 | 39 | -15191.5 | -15061.6 | 6.03e-05 |
| em | 5 | 39 | -15460.4 | -15340.3 | 5.31e-05 |
| post-merge | 0 | 26 | -15725.4 | -15617.6 | 4.73e-05 |
| post-merge | 1 | 26 | -15967.6 | -15868.3 | 4.33e-05 |
| post-merge | 2 | 26 | -16158.4 | -16071.0 | 3.93e-05 |
| final | 9 | 26 | -16328.3 | -16247.3 | 3.57e-05 |
