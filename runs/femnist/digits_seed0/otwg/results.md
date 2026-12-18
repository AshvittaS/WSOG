# OT-WG run (600 glyphs, K=10)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.261 | 0.247 | 0.057 | 0.278 | 0.150 | 0.414 |
| OT-WG no_logdet | 0.422 | 0.400 | 0.152 | 0.450 | 0.139 | 0.425 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 15 | -8620.7 | -8495.2 | 0.000119 |
| em | 1 | 15 | -11513.4 | -11355.9 | 0.000106 |
| em | 2 | 15 | -12090.9 | -11943.1 | 8.3e-05 |
| em | 3 | 15 | -12470.9 | -12339.9 | 6.75e-05 |
| em | 4 | 15 | -12766.9 | -12647.0 | 5.66e-05 |
| em | 5 | 15 | -13012.0 | -12903.8 | 4.83e-05 |
| post-merge | 0 | 10 | -13221.6 | -13129.3 | 4.14e-05 |
| post-merge | 1 | 10 | -13431.7 | -13351.9 | 3.6e-05 |
| post-merge | 2 | 10 | -13637.2 | -13565.9 | 3.13e-05 |
| final | 9 | 10 | -13816.2 | -13748.5 | 2.7e-05 |
