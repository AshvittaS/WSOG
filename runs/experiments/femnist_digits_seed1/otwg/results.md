# OT-WG run (600 glyphs, K=10)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.344 | 0.351 | 0.128 | 0.378 | 0.156 | 0.444 |
| OT-WG no_logdet | 0.372 | 0.402 | 0.150 | 0.439 | 0.137 | 0.416 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 15 | -8926.4 | -8804.9 | 0.00012 |
| em | 1 | 15 | -11556.4 | -11401.6 | 0.000104 |
| em | 2 | 15 | -12129.5 | -11995.2 | 8.07e-05 |
| em | 3 | 15 | -12532.4 | -12423.2 | 6.43e-05 |
| em | 4 | 15 | -12859.3 | -12762.3 | 5.25e-05 |
| em | 5 | 15 | -13142.0 | -13055.1 | 4.33e-05 |
| post-merge | 0 | 10 | -13376.9 | -13292.5 | 3.61e-05 |
| post-merge | 1 | 10 | -13631.8 | -13558.5 | 3.08e-05 |
| post-merge | 2 | 10 | -13872.6 | -13812.0 | 2.59e-05 |
| final | 9 | 10 | -14001.6 | -13947.5 | 2.15e-05 |
