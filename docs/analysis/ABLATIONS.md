# Paired component ablations (FEMNIST real writers, 5 seeds, test writers unseen)

Delta = first minus second. t-test is paired over 5 seeds; with n=5 treat p<0.05 as suggestive only.

## upper

| component (A vs B) | dNMI mean | SE | dACC mean | W/T/L (NMI) | paired t p |
|---|---|---|---|---|---|
| orbit alignment (graph, no writers) (ogsc vs ogsc_euclid_graph) | +0.062 | 0.004 | +0.083 | 5/0/0 | 0.000 |
| writer sync, inductive (wsog vs ogsc) | +0.008 | 0.004 | +0.018 | 4/0/1 | 0.102 |
| writer sync, transductive (wsog_transductive vs ogsc_transductive) | +0.010 | 0.005 | +0.031 | 5/0/0 | 0.100 |
| transduction (with writer sync) (wsog_transductive vs wsog) | +0.034 | 0.009 | +0.033 | 5/0/0 | 0.020 |
| orbit graph vs flat pixel k-means (ogsc vs pixel_kmeans) | +0.276 | 0.011 | +0.362 | 5/0/0 | 0.000 |
| writer-synced orbit graph vs SimCLR spectral (wsog vs simclr_spectral) | +0.035 | 0.007 | +0.083 | 5/0/0 | 0.010 |
| wsog_transductive vs SimCLR spectral (wsog_transductive vs simclr_spectral) | +0.069 | 0.008 | +0.116 | 5/0/0 | 0.001 |

## digits

| component (A vs B) | dNMI mean | SE | dACC mean | W/T/L (NMI) | paired t p |
|---|---|---|---|---|---|
| orbit alignment (graph, no writers) (ogsc vs ogsc_euclid_graph) | +0.064 | 0.010 | +0.117 | 5/0/0 | 0.003 |
| writer sync, inductive (wsog vs ogsc) | +0.019 | 0.009 | +0.023 | 4/1/0 | 0.110 |
| writer sync, transductive (wsog_transductive vs ogsc_transductive) | -0.005 | 0.013 | -0.003 | 3/0/2 | 0.695 |
| transduction (with writer sync) (wsog_transductive vs wsog) | +0.053 | 0.017 | +0.033 | 4/0/1 | 0.033 |
| orbit graph vs flat pixel k-means (ogsc vs pixel_kmeans) | +0.402 | 0.033 | +0.387 | 5/0/0 | 0.000 |
| writer-synced orbit graph vs SimCLR spectral (wsog vs simclr_spectral) | +0.009 | 0.024 | +0.024 | 3/0/2 | 0.738 |
| wsog_transductive vs SimCLR spectral (wsog_transductive vs simclr_spectral) | +0.062 | 0.009 | +0.058 | 5/0/0 | 0.002 |
