## digits

| method | n seeds | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| ogsc_transductive | 5 | 0.833 ± 0.080 | 0.831 ± 0.073 | 0.738 ± 0.109 | 0.041 ± 0.020 | 0.187 ± 0.082 |
| wsog_transductive | 5 | 0.830 ± 0.049 | 0.825 ± 0.048 | 0.734 ± 0.059 | 0.041 ± 0.012 | 0.196 ± 0.065 |
| wsog | 5 | 0.797 ± 0.084 | 0.772 ± 0.076 | 0.657 ± 0.111 | 0.064 ± 0.039 | 0.259 ± 0.096 |
| ogsc | 5 | 0.773 ± 0.096 | 0.753 ± 0.091 | 0.633 ± 0.132 | 0.070 ± 0.044 | 0.274 ± 0.113 |
| simclr_spectral | 5 | 0.772 ± 0.045 | 0.763 ± 0.031 | 0.635 ± 0.045 | 0.075 ± 0.028 | 0.264 ± 0.048 |
| simclr_kmeans | 5 | 0.732 ± 0.062 | 0.718 ± 0.069 | 0.585 ± 0.094 | 0.096 ± 0.031 | 0.303 ± 0.076 |
| ogsc_euclid_graph | 5 | 0.657 ± 0.059 | 0.689 ± 0.075 | 0.506 ± 0.092 | 0.107 ± 0.032 | 0.337 ± 0.086 |
| varifold_kmeans_gauge | 5 | 0.606 ± 0.103 | 0.625 ± 0.111 | 0.414 ± 0.140 | 0.118 ± 0.037 | 0.374 ± 0.108 |
| otwg_no_logdet | 5 | 0.434 ± 0.038 | 0.422 ± 0.024 | 0.175 ± 0.024 | 0.117 ± 0.022 | 0.399 ± 0.024 |
| pixel_kmeans | 5 | 0.387 ± 0.054 | 0.352 ± 0.028 | 0.155 ± 0.037 | 0.252 ± 0.052 | 0.603 ± 0.038 |
| otwg_full | 5 | 0.297 ± 0.038 | 0.274 ± 0.061 | 0.083 ± 0.034 | 0.136 ± 0.027 | 0.410 ± 0.047 |

Paired ACC difference wsog − method (positive = wsog better):

| method | mean Δacc | wins / ties / losses |
|---|---|---|
| ogsc_transductive | -0.037 | 1 / 0 / 4 |
| wsog_transductive | -0.033 | 1 / 0 / 4 |
| ogsc | +0.023 | 4 / 1 / 0 |
| simclr_spectral | +0.024 | 3 / 0 / 2 |
| simclr_kmeans | +0.064 | 4 / 1 / 0 |
| ogsc_euclid_graph | +0.140 | 5 / 0 / 0 |
| varifold_kmeans_gauge | +0.191 | 5 / 0 / 0 |
| otwg_no_logdet | +0.362 | 5 / 0 / 0 |
| pixel_kmeans | +0.410 | 5 / 0 / 0 |
| otwg_full | +0.500 | 5 / 0 / 0 |

## upper

| method | n seeds | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| wsog_transductive | 5 | 0.724 ± 0.039 | 0.813 ± 0.032 | 0.570 ± 0.060 | 0.088 ± 0.013 | n/a |
| ogsc_transductive | 5 | 0.693 ± 0.058 | 0.803 ± 0.040 | 0.544 ± 0.081 | 0.097 ± 0.018 | n/a |
| wsog | 5 | 0.691 ± 0.066 | 0.778 ± 0.043 | 0.528 ± 0.076 | 0.114 ± 0.029 | n/a |
| ogsc | 5 | 0.673 ± 0.062 | 0.770 ± 0.041 | 0.505 ± 0.076 | 0.114 ± 0.030 | n/a |
| simclr_spectral | 5 | 0.608 ± 0.051 | 0.744 ± 0.032 | 0.446 ± 0.060 | 0.146 ± 0.024 | n/a |
| ogsc_euclid_graph | 5 | 0.590 ± 0.057 | 0.708 ± 0.041 | 0.392 ± 0.068 | 0.145 ± 0.028 | n/a |
| simclr_kmeans | 5 | 0.589 ± 0.061 | 0.738 ± 0.038 | 0.429 ± 0.069 | 0.143 ± 0.024 | n/a |
| varifold_kmeans_gauge | 5 | 0.510 ± 0.044 | 0.677 ± 0.029 | 0.328 ± 0.041 | 0.145 ± 0.017 | n/a |
| otwg_no_logdet | 5 | 0.372 ± 0.048 | 0.564 ± 0.053 | 0.162 ± 0.053 | 0.133 ± 0.016 | n/a |
| pixel_kmeans | 5 | 0.310 ± 0.021 | 0.493 ± 0.029 | 0.111 ± 0.023 | 0.246 ± 0.015 | n/a |
| otwg_full | 5 | 0.282 ± 0.031 | 0.452 ± 0.029 | 0.068 ± 0.016 | 0.143 ± 0.021 | n/a |

Paired ACC difference wsog − method (positive = wsog better):

| method | mean Δacc | wins / ties / losses |
|---|---|---|
| wsog_transductive | -0.033 | 2 / 0 / 3 |
| ogsc_transductive | -0.003 | 3 / 0 / 2 |
| ogsc | +0.018 | 4 / 0 / 1 |
| simclr_spectral | +0.083 | 5 / 0 / 0 |
| ogsc_euclid_graph | +0.101 | 5 / 0 / 0 |
| simclr_kmeans | +0.102 | 5 / 0 / 0 |
| varifold_kmeans_gauge | +0.180 | 5 / 0 / 0 |
| otwg_no_logdet | +0.319 | 5 / 0 / 0 |
| pixel_kmeans | +0.380 | 5 / 0 / 0 |
| otwg_full | +0.409 | 5 / 0 / 0 |

