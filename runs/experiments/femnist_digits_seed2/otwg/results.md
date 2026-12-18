# OT-WG run (600 glyphs, K=10)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.256 | 0.189 | 0.041 | 0.267 | 0.140 | 0.400 |
| OT-WG no_logdet | 0.461 | 0.416 | 0.180 | 0.467 | 0.089 | 0.405 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 15 | -8352.4 | -8242.4 | 0.000118 |
| em | 1 | 15 | -11352.8 | -11222.0 | 0.000106 |
| em | 2 | 15 | -11940.7 | -11814.7 | 8.35e-05 |
| em | 3 | 15 | -12347.3 | -12228.3 | 6.73e-05 |
| em | 4 | 15 | -12660.3 | -12547.0 | 5.53e-05 |
| em | 5 | 15 | -12896.1 | -12789.2 | 4.62e-05 |
| post-merge | 0 | 10 | -13060.8 | -12967.6 | 3.95e-05 |
| post-merge | 1 | 10 | -13217.1 | -13133.2 | 3.51e-05 |
| post-merge | 2 | 10 | -13358.4 | -13271.3 | 3.12e-05 |
| final | 9 | 10 | -13461.0 | -13366.5 | 2.77e-05 |
