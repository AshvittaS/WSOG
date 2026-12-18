# OT-WG run (780 glyphs, K=26)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.303 | 0.466 | 0.061 | 0.342 | 0.176 | n/a |
| OT-WG no_logdet | 0.359 | 0.564 | 0.159 | 0.397 | 0.137 | n/a |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 39 | -11197.1 | -11047.8 | 0.000103 |
| em | 1 | 39 | -14136.6 | -13979.0 | 9.52e-05 |
| em | 2 | 39 | -14729.7 | -14592.3 | 7.85e-05 |
| em | 3 | 39 | -15136.7 | -15019.7 | 6.55e-05 |
| em | 4 | 39 | -15429.2 | -15334.3 | 5.64e-05 |
| em | 5 | 39 | -15627.0 | -15550.4 | 4.99e-05 |
| post-merge | 0 | 26 | -15783.2 | -15728.1 | 4.52e-05 |
| post-merge | 1 | 26 | -15958.2 | -15907.9 | 4.27e-05 |
| post-merge | 2 | 26 | -16092.1 | -16046.0 | 3.99e-05 |
| final | 9 | 26 | -16216.4 | -16173.1 | 3.74e-05 |
