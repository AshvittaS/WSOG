"""Cheap baselines from Section 6 that need no deep-learning stack.

Deep baselines (DEC, IIC, SCAN, SimCLR+k-means, style-VAE) need PyTorch and a GPU and are
left as hooks in run_experiment.py.
"""
from __future__ import annotations

import numpy as np
from skimage.transform import resize
from sklearn.cluster import KMeans

from .group import moment_gauge
from .represent import doubled_angle


def pixel_kmeans(imgs, k, seed=0, size=28, ink_dark=True):
    X = []
    for im in imgs:
        im = np.asarray(im, float)
        im = (im - im.min()) / (np.ptp(im) + 1e-9)
        if ink_dark:
            im = 1 - im
        X.append(resize(im, (size, size), anti_aliasing=True).ravel())
    return KMeans(k, n_init=4, random_state=seed).fit_predict(np.array(X))


def varifold_kmeans(feat, P, T, Wt, k, aligned=True, seed=0, m=6):
    """k-means on raw varifold features (aligned=False) or on translation/scale
    gauge-aligned features (aligned=True, which is also the OT-WG initialisation)."""
    from .group import align

    if aligned:
        xi = moment_gauge(P, Wt, m)
        Qp, Qu = align(P, T, xi)
    else:
        Qp, Qu = P, doubled_angle(T)
    f = feat.features(Qp, Qu, Wt)
    return KMeans(k, n_init=4, random_state=seed).fit_predict(f)
