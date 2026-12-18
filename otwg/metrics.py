"""Section 6 metrics: Hungarian ACC, NMI, ARI, purity and writer leakage."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


def hungarian_acc(y, z):
    y, z = np.asarray(y), np.asarray(z)
    yl, zl = np.unique(y), np.unique(z)
    M = np.zeros((len(zl), len(yl)))
    yi = np.searchsorted(yl, y)
    zi = np.searchsorted(zl, z)
    np.add.at(M, (zi, yi), 1)
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / len(y)


def purity(y, z):
    y, z = np.asarray(y), np.asarray(z)
    tot = 0
    for c in np.unique(z):
        tot += np.bincount(np.unique(y, return_inverse=True)[1][z == c]).max()
    return tot / len(y)


def conditional_writer_nmi(z, writers, y):
    """Mean over classes of NMI(cluster, writer) within the class.

    Plain NMI(cluster, writer) is ~0 already when every writer writes every class, so it
    cannot detect a cluster that splits one letter by writer. Inside a class it can:
    if clusters track writers rather than letters, this goes up.
    """
    # needs repeated glyphs per (writer, class); with one glyph each, any split of a class
    # is "explained" by writer and the score is meaningless
    pairs = len(set(zip(writers.tolist(), y.tolist())))
    if len(y) / max(pairs, 1) < 2:
        return float("nan")
    vals = []
    for c in np.unique(y):
        s = y == c
        if len(np.unique(z[s])) > 1 and len(np.unique(writers[s])) > 1:
            vals.append(normalized_mutual_info_score(writers[s], z[s]))
        else:
            vals.append(0.0)
    return float(np.mean(vals))


def evaluate(y, z, writers=None):
    out = dict(
        acc=hungarian_acc(y, z),
        nmi=normalized_mutual_info_score(y, z),
        ari=adjusted_rand_score(y, z),
        purity=purity(y, z),
        k=len(np.unique(z)),
    )
    if writers is not None:
        out["writer_leak_nmi"] = normalized_mutual_info_score(writers, z)
        out["writer_leak_within_class"] = conditional_writer_nmi(np.asarray(z), np.asarray(writers), np.asarray(y))
    return {k: float(v) for k, v in out.items()}
