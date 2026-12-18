# OT-WG run (600 glyphs, K=10)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.322 | 0.299 | 0.094 | 0.333 | 0.088 | 0.336 |
| OT-WG no_logdet | 0.461 | 0.452 | 0.186 | 0.472 | 0.103 | 0.365 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 15 | -8606.5 | -8478.7 | 0.00012 |
| em | 1 | 15 | -11570.9 | -11429.2 | 0.000105 |
| em | 2 | 15 | -12208.8 | -12086.1 | 8.15e-05 |
| em | 3 | 15 | -12633.9 | -12533.5 | 6.51e-05 |
| em | 4 | 15 | -12940.9 | -12855.3 | 5.3e-05 |
| em | 5 | 15 | -13189.6 | -13117.2 | 4.39e-05 |
| post-merge | 0 | 10 | -13395.9 | -13333.6 | 3.67e-05 |
| post-merge | 1 | 10 | -13590.7 | -13533.6 | 3.13e-05 |
| post-merge | 2 | 10 | -13699.3 | -13642.4 | 2.66e-05 |
| final | 9 | 10 | -13773.0 | -13720.5 | 2.28e-05 |
