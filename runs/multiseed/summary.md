# Multi-seed OT-WG ablations (runs/multiseed)

## drawers (5 seeds; test = unseen writers)

| config | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|
| pixel_kmeans | 0.364 ± 0.024 | 0.577 ± 0.033 | 0.131 ± 0.037 | 0.187 ± 0.018 | n/a |
| varifold_kmeans_raw | 0.517 ± 0.089 | 0.721 ± 0.045 | 0.337 ± 0.086 | 0.152 ± 0.029 | n/a |
| varifold_kmeans_gauge | 0.772 ± 0.053 | 0.884 ± 0.033 | 0.672 ± 0.076 | 0.070 ± 0.020 | n/a |
| full | 0.774 ± 0.027 | 0.892 ± 0.008 | 0.668 ± 0.032 | 0.046 ± 0.006 | n/a |
| no_logdet | 0.800 ± 0.025 | 0.903 ± 0.010 | 0.707 ± 0.033 | 0.049 ± 0.010 | n/a |
| no_shared_prior | 0.773 ± 0.017 | 0.886 ± 0.011 | 0.655 ± 0.028 | 0.058 ± 0.007 | n/a |
| no_writer_offsets | 0.759 ± 0.023 | 0.884 ± 0.014 | 0.642 ± 0.031 | 0.054 ± 0.006 | n/a |
| untempered | 0.745 ± 0.015 | 0.868 ± 0.012 | 0.623 ± 0.020 | 0.065 ± 0.008 | n/a |

Paired difference full − ablation on ACC (positive = the removed component helps):

| removed | mean Δacc | sd | seeds where full wins / ties / loses | mean ΔNMI |
|---|---|---|---|---|
| no_logdet | -0.026 | 0.021 | 0 / 0 / 5 | -0.011 |
| no_shared_prior | +0.001 | 0.021 | 2 / 2 / 1 | +0.006 |
| no_writer_offsets | +0.015 | 0.019 | 4 / 0 / 1 | +0.008 |
| untempered | +0.029 | 0.038 | 4 / 1 / 0 | +0.023 |

## synthetic (5 seeds; test = unseen writers)

| config | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|
| pixel_kmeans | 0.321 ± 0.018 | 0.555 ± 0.026 | 0.089 ± 0.027 | 0.092 ± 0.048 | 0.412 ± 0.060 |
| varifold_kmeans_raw | 0.458 ± 0.046 | 0.671 ± 0.034 | 0.249 ± 0.051 | 0.097 ± 0.026 | 0.380 ± 0.062 |
| varifold_kmeans_gauge | 0.621 ± 0.091 | 0.796 ± 0.046 | 0.461 ± 0.100 | 0.112 ± 0.071 | 0.318 ± 0.154 |
| full | 0.713 ± 0.044 | 0.836 ± 0.028 | 0.546 ± 0.076 | 0.062 ± 0.008 | 0.178 ± 0.050 |
| no_logdet | 0.749 ± 0.050 | 0.858 ± 0.032 | 0.612 ± 0.068 | 0.057 ± 0.016 | 0.157 ± 0.055 |
| no_shared_prior | 0.676 ± 0.059 | 0.817 ± 0.031 | 0.507 ± 0.073 | 0.061 ± 0.020 | 0.223 ± 0.076 |
| no_writer_offsets | 0.691 ± 0.055 | 0.821 ± 0.030 | 0.517 ± 0.085 | 0.065 ± 0.025 | 0.185 ± 0.086 |
| untempered | 0.652 ± 0.049 | 0.786 ± 0.035 | 0.452 ± 0.073 | 0.072 ± 0.025 | 0.262 ± 0.071 |

Paired difference full − ablation on ACC (positive = the removed component helps):

| removed | mean Δacc | sd | seeds where full wins / ties / loses | mean ΔNMI |
|---|---|---|---|---|
| no_logdet | -0.036 | 0.016 | 0 / 0 / 5 | -0.022 |
| no_shared_prior | +0.037 | 0.027 | 4 / 0 / 1 | +0.019 |
| no_writer_offsets | +0.021 | 0.018 | 4 / 1 / 0 | +0.015 |
| untempered | +0.061 | 0.028 | 5 / 0 / 0 | +0.050 |

