## drawers

| method | n seeds | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| wsog | 5 | 0.912 ± 0.048 | 0.940 ± 0.019 | 0.838 ± 0.058 | 0.034 ± 0.015 | n/a |
| wsog_transductive | 5 | 0.905 ± 0.017 | 0.947 ± 0.014 | 0.845 ± 0.033 | 0.030 ± 0.006 | n/a |
| ogsc | 5 | 0.892 ± 0.051 | 0.936 ± 0.020 | 0.824 ± 0.060 | 0.037 ± 0.017 | n/a |
| ogsc_transductive | 5 | 0.881 ± 0.004 | 0.948 ± 0.009 | 0.833 ± 0.018 | 0.030 ± 0.002 | n/a |
| ogsc_euclid_graph | 5 | 0.841 ± 0.030 | 0.903 ± 0.027 | 0.743 ± 0.063 | 0.059 ± 0.022 | n/a |
| otwg_no_logdet | 5 | 0.800 ± 0.025 | 0.903 ± 0.010 | 0.707 ± 0.033 | 0.049 ± 0.010 | n/a |
| simclr_spectral | 5 | 0.795 ± 0.054 | 0.885 ± 0.025 | 0.697 ± 0.061 | 0.078 ± 0.019 | n/a |
| simclr_kmeans | 5 | 0.788 ± 0.050 | 0.896 ± 0.025 | 0.697 ± 0.068 | 0.063 ± 0.015 | n/a |
| otwg_full | 5 | 0.774 ± 0.027 | 0.892 ± 0.008 | 0.668 ± 0.032 | 0.046 ± 0.006 | n/a |
| otwg_no_shared_prior | 5 | 0.773 ± 0.017 | 0.886 ± 0.011 | 0.655 ± 0.028 | 0.058 ± 0.007 | n/a |
| varifold_kmeans_gauge | 5 | 0.772 ± 0.053 | 0.884 ± 0.033 | 0.672 ± 0.076 | 0.070 ± 0.020 | n/a |
| otwg_no_writer_offsets | 5 | 0.759 ± 0.023 | 0.884 ± 0.014 | 0.642 ± 0.031 | 0.054 ± 0.006 | n/a |
| otwg_untempered | 5 | 0.745 ± 0.015 | 0.868 ± 0.012 | 0.623 ± 0.020 | 0.065 ± 0.008 | n/a |
| pixel_kmeans | 5 | 0.364 ± 0.024 | 0.577 ± 0.033 | 0.131 ± 0.037 | 0.187 ± 0.018 | n/a |

Paired ACC difference wsog − method (positive = wsog better):

| method | mean Δacc | wins / ties / losses |
|---|---|---|
| wsog_transductive | +0.006 | 4 / 0 / 1 |
| ogsc | +0.019 | 3 / 0 / 2 |
| ogsc_transductive | +0.031 | 4 / 0 / 1 |
| ogsc_euclid_graph | +0.071 | 5 / 0 / 0 |
| otwg_no_logdet | +0.112 | 5 / 0 / 0 |
| simclr_spectral | +0.117 | 5 / 0 / 0 |
| simclr_kmeans | +0.123 | 5 / 0 / 0 |
| otwg_full | +0.137 | 5 / 0 / 0 |
| otwg_no_shared_prior | +0.138 | 5 / 0 / 0 |
| varifold_kmeans_gauge | +0.140 | 5 / 0 / 0 |
| otwg_no_writer_offsets | +0.153 | 5 / 0 / 0 |
| otwg_untempered | +0.167 | 5 / 0 / 0 |
| pixel_kmeans | +0.547 | 5 / 0 / 0 |

## synthetic

| method | n seeds | acc | nmi | ari | writer_leak_nmi | writer_leak_within_class |
|---|---|---|---|---|---|---|
| wsog_transductive | 5 | 0.843 ± 0.019 | 0.916 ± 0.010 | 0.767 ± 0.024 | 0.064 ± 0.018 | 0.121 ± 0.050 |
| ogsc_transductive | 5 | 0.842 ± 0.032 | 0.912 ± 0.016 | 0.753 ± 0.038 | 0.077 ± 0.034 | 0.141 ± 0.089 |
| simclr_kmeans | 5 | 0.770 ± 0.036 | 0.877 ± 0.016 | 0.682 ± 0.044 | 0.068 ± 0.016 | 0.160 ± 0.031 |
| wsog | 5 | 0.766 ± 0.043 | 0.879 ± 0.017 | 0.675 ± 0.045 | 0.080 ± 0.026 | 0.194 ± 0.097 |
| otwg_no_logdet | 5 | 0.749 ± 0.050 | 0.858 ± 0.032 | 0.612 ± 0.068 | 0.057 ± 0.016 | 0.157 ± 0.055 |
| ogsc | 5 | 0.745 ± 0.037 | 0.857 ± 0.018 | 0.620 ± 0.046 | 0.092 ± 0.048 | 0.247 ± 0.131 |
| simclr_spectral | 5 | 0.742 ± 0.015 | 0.857 ± 0.007 | 0.639 ± 0.020 | 0.066 ± 0.010 | 0.187 ± 0.031 |
| otwg_full | 5 | 0.713 ± 0.044 | 0.836 ± 0.028 | 0.546 ± 0.076 | 0.062 ± 0.008 | 0.178 ± 0.050 |
| otwg_no_writer_offsets | 5 | 0.691 ± 0.055 | 0.821 ± 0.030 | 0.517 ± 0.085 | 0.065 ± 0.025 | 0.185 ± 0.086 |
| otwg_no_shared_prior | 5 | 0.676 ± 0.059 | 0.817 ± 0.031 | 0.507 ± 0.073 | 0.061 ± 0.020 | 0.223 ± 0.076 |
| ogsc_euclid_graph | 5 | 0.662 ± 0.056 | 0.814 ± 0.028 | 0.512 ± 0.068 | 0.113 ± 0.059 | 0.313 ± 0.125 |
| otwg_untempered | 5 | 0.652 ± 0.049 | 0.786 ± 0.035 | 0.452 ± 0.073 | 0.072 ± 0.025 | 0.262 ± 0.071 |
| varifold_kmeans_gauge | 5 | 0.621 ± 0.091 | 0.796 ± 0.046 | 0.461 ± 0.100 | 0.112 ± 0.071 | 0.318 ± 0.154 |
| pixel_kmeans | 5 | 0.321 ± 0.018 | 0.555 ± 0.026 | 0.089 ± 0.027 | 0.092 ± 0.048 | 0.412 ± 0.060 |

Paired ACC difference wsog − method (positive = wsog better):

| method | mean Δacc | wins / ties / losses |
|---|---|---|
| wsog_transductive | -0.076 | 0 / 0 / 5 |
| ogsc_transductive | -0.076 | 0 / 0 / 5 |
| simclr_kmeans | -0.004 | 2 / 1 / 2 |
| otwg_no_logdet | +0.018 | 1 / 1 / 3 |
| ogsc | +0.022 | 4 / 1 / 0 |
| simclr_spectral | +0.025 | 4 / 0 / 1 |
| otwg_full | +0.054 | 3 / 2 / 0 |
| otwg_no_writer_offsets | +0.075 | 5 / 0 / 0 |
| otwg_no_shared_prior | +0.090 | 4 / 0 / 1 |
| ogsc_euclid_graph | +0.104 | 5 / 0 / 0 |
| otwg_untempered | +0.114 | 5 / 0 / 0 |
| varifold_kmeans_gauge | +0.146 | 5 / 0 / 0 |
| pixel_kmeans | +0.445 | 5 / 0 / 0 |

