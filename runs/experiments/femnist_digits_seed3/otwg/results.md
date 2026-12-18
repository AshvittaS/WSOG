# OT-WG run (600 glyphs, K=10)

Test split = writers never seen while fitting.

| method | acc | nmi | ari | purity | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| OT-WG full | 0.300 | 0.284 | 0.093 | 0.339 | 0.145 | 0.457 |
| OT-WG no_logdet | 0.456 | 0.442 | 0.206 | 0.483 | 0.118 | 0.385 |

## Objective trace (full model)

| phase | it | K | F | F_hard | sigma2 |
|---|---|---|---|---|---|
| em | 0 | 15 | -8569.0 | -8461.5 | 0.000112 |
| em | 1 | 15 | -11634.5 | -11506.2 | 9.42e-05 |
| em | 2 | 15 | -12214.5 | -12103.1 | 7.22e-05 |
| em | 3 | 15 | -12624.0 | -12526.3 | 5.73e-05 |
| em | 4 | 15 | -12938.8 | -12850.9 | 4.65e-05 |
| em | 5 | 15 | -13214.6 | -13133.7 | 3.84e-05 |
| post-merge | 0 | 10 | -13470.6 | -13390.8 | 3.21e-05 |
| post-merge | 1 | 10 | -13728.9 | -13659.3 | 2.7e-05 |
| post-merge | 2 | 10 | -13925.7 | -13868.9 | 2.23e-05 |
| final | 9 | 10 | -13985.8 | -13927.3 | 1.83e-05 |
