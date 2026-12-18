## femnist_upper_w100

| method | n seeds | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| wsog | 3 | 0.746 ± 0.028 | 0.788 ± 0.020 | 0.617 ± 0.037 | 0.068 ± 0.006 | n/a |
| wsog_transductive | 3 | 0.739 ± 0.039 | 0.811 ± 0.018 | 0.646 ± 0.031 | 0.064 ± 0.006 | n/a |
| ogsc_transductive | 3 | 0.717 ± 0.036 | 0.803 ± 0.021 | 0.625 ± 0.034 | 0.068 ± 0.004 | n/a |
| ogsc | 3 | 0.709 ± 0.021 | 0.772 ± 0.008 | 0.581 ± 0.012 | 0.077 ± 0.004 | n/a |
| ogsc_euclid_graph | 3 | 0.624 ± 0.032 | 0.706 ± 0.026 | 0.469 ± 0.036 | 0.102 ± 0.008 | n/a |
| dino_spectral_transductive | 3 | 0.555 ± 0.030 | 0.682 ± 0.024 | 0.419 ± 0.039 | 0.110 ± 0.006 | n/a |
| dino_spectral | 3 | 0.509 ± 0.034 | 0.618 ± 0.025 | 0.343 ± 0.028 | 0.143 ± 0.007 | n/a |
| dino_spectral_cl | 3 | 0.508 ± 0.045 | 0.618 ± 0.034 | 0.345 ± 0.038 | 0.140 ± 0.008 | n/a |
| varifold_kmeans_gauge | 3 | 0.488 ± 0.020 | 0.625 ± 0.021 | 0.348 ± 0.023 | 0.136 ± 0.004 | n/a |
| tangent_spectral_cl | 3 | 0.474 ± 0.062 | 0.565 ± 0.044 | 0.292 ± 0.052 | 0.150 ± 0.013 | n/a |
| tangent_spectral | 3 | 0.467 ± 0.048 | 0.559 ± 0.044 | 0.286 ± 0.042 | 0.155 ± 0.012 | n/a |
| hog_spectral | 3 | 0.462 ± 0.040 | 0.557 ± 0.036 | 0.293 ± 0.037 | 0.165 ± 0.009 | n/a |
| hog_kmeans | 3 | 0.432 ± 0.046 | 0.534 ± 0.040 | 0.264 ± 0.041 | 0.179 ± 0.014 | n/a |
| dino_kmeans | 3 | 0.432 ± 0.036 | 0.547 ± 0.020 | 0.268 ± 0.034 | 0.153 ± 0.013 | n/a |
| pixel_spectral | 3 | 0.338 ± 0.034 | 0.441 ± 0.014 | 0.166 ± 0.017 | 0.221 ± 0.012 | n/a |
| pixel_kmeans | 3 | 0.336 ± 0.041 | 0.433 ± 0.027 | 0.163 ± 0.035 | 0.199 ± 0.016 | n/a |

Paired per-seed differences, wsog_transductive − method (positive = wsog_transductive better). p-values: paired t-test and Wilcoxon signed-rank on NMI.

| method | n | mean Δacc | mean Δnmi | wins / ties / losses (nmi) | t-test p | Wilcoxon p |
|---|---|---|---|---|---|---|
| wsog | 3 | -0.007 | +0.023 | 2 / 0 / 1 | 0.219 | 0.5 |
| ogsc_transductive | 3 | +0.022 | +0.008 | 3 / 0 / 0 | 0.0695 | 0.25 |
| ogsc | 3 | +0.030 | +0.039 | 3 / 0 / 0 | 0.0493 | 0.25 |
| ogsc_euclid_graph | 3 | +0.116 | +0.104 | 3 / 0 / 0 | 0.00465 | 0.25 |
| dino_spectral_transductive | 3 | +0.185 | +0.129 | 3 / 0 / 0 | 0.00282 | 0.25 |
| dino_spectral | 3 | +0.230 | +0.193 | 3 / 0 / 0 | 0.00281 | 0.25 |
| dino_spectral_cl | 3 | +0.232 | +0.192 | 3 / 0 / 0 | 0.0033 | 0.25 |
| varifold_kmeans_gauge | 3 | +0.251 | +0.186 | 3 / 0 / 0 | 0.000206 | 0.25 |
| tangent_spectral_cl | 3 | +0.265 | +0.246 | 3 / 0 / 0 | 0.00519 | 0.25 |
| tangent_spectral | 3 | +0.273 | +0.252 | 3 / 0 / 0 | 0.005 | 0.25 |
| hog_spectral | 3 | +0.277 | +0.254 | 3 / 0 / 0 | 0.00528 | 0.25 |
| hog_kmeans | 3 | +0.307 | +0.277 | 3 / 0 / 0 | 0.00456 | 0.25 |
| dino_kmeans | 3 | +0.307 | +0.264 | 3 / 0 / 0 | 0.00118 | 0.25 |
| pixel_spectral | 3 | +0.401 | +0.370 | 3 / 0 / 0 | 0.000271 | 0.25 |
| pixel_kmeans | 3 | +0.403 | +0.378 | 3 / 0 / 0 | 0.000213 | 0.25 |

