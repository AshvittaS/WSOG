"""OGSC: Orbit-Graph Spectral Clustering.

A non-parametric successor to the OT-WG prototype mixture. Instead of comparing every
glyph with K prototypes (which forces each letter to be one Gaussian tube around one
canonical shape), it compares glyphs with each other along the style group and clusters
the resulting graph spectrally, so a letter may be any connected, non-convex set of
glyphs (allographs, gradual style drift) as long as neighbours are close along the orbit.

Pipeline (all steps are deterministic given the seed):

  0. Gauge normalisation. Each glyph is pulled back by its moment gauge g_i (centroid,
     RMS radius): nu_i = rho(g_i)^{-1} mu_i. nu_i is exactly invariant to translation and
     isotropic scaling of the input (Proposition A in ORBIT_GRAPH.md).
  1. Candidate pairs. Euclidean kNN on phi(nu_i) (M_cand neighbours, both directions).
  2. Orbit distance on each candidate pair (i -> j):
        d(i->j) = min_delta |phi(rho(delta)^{-1} nu_i) - phi(nu_j)|^2 + s2 * delta^T Sigma^{-1} delta
     by damped Gauss-Newton (monotone: accepted steps only), delta in the full style
     group (affine + warps) with the group budget Sigma. Symmetrised D_ij = min(d(i->j), d(j->i)).
     d(i->j) <= |phi(nu_i) - phi(nu_j)|^2 always (delta = 0 is feasible), Proposition B.
  3. Writer gauge (optional). With writer ids, delta is centred at m_{w_i} - m_{w_j}
     style offsets, estimated from the aligned pairs (Proposition D).
  4. Self-tuning kNN affinity A_ij = exp(-D_ij / (s_i s_j)), s_i = distance to the
     k_scale-th neighbour; symmetrised; normalised-Laplacian spectral embedding into K
     dimensions; row normalisation; k-means (Ng-Jordan-Weiss). Exact recovery when the
     graph has no between-class edges and every class is connected (Proposition C).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.linalg import eigh
from sklearn.cluster import KMeans

from .group import DEFAULT_BOX, DEFAULT_STD_CAP, align, align_with_jac, moment_gauge, param_names
from .represent import VarifoldFeatures, doubled_angle


def gauge_normalise(P, T, Wt, m=10):
    """Pull every glyph back by its moment gauge (translation + isotropic scale).
    Returns canonical points/tangents (tangents are unchanged by these two)."""
    xi0 = moment_gauge(P, Wt, m)
    xi0[:, 3:] = 0.0
    Ai = np.exp(-xi0[:, 2])[:, None, None]
    Pn = Ai * (P - xi0[:, None, :2])
    return Pn, T.copy()


class OrbitGraph:
    def __init__(self, n_clusters=26, features=None, m=10, n_cand=15, knn=10, k_scale=7,
                 gn_iters=6, s2_rule=0.5, prior_scale=1.0, writer_offsets=False, writer_iters=2,
                 n_init=100, batch=512, seed=0, verbose=False, monitor=None):
        self.K = n_clusters
        self.feat = features or VarifoldFeatures()
        self.m = m
        self.n_cand = n_cand
        self.knn = knn
        self.k_scale = k_scale
        self.gn_iters = gn_iters
        self.s2_rule = s2_rule
        self.prior_scale = prior_scale
        self.writer_offsets = writer_offsets
        self.writer_iters = writer_iters
        self.n_init = n_init
        self.batch = batch
        self.seed = seed
        self.verbose = verbose
        self.monitor = monitor  # optional callable(labels) -> dict, logged after every spectral pass
        names = param_names(m)
        std = np.array([DEFAULT_STD_CAP[n] for n in names]) * prior_scale
        self.Sinv = np.diag(1.0 / std ** 2)
        self.box = np.array([DEFAULT_BOX[n] for n in names])
        self.history = {}

    # -------------------------------------------------------------- pairwise orbit distance
    def _gn_pairs(self, P, T, Wt, F, src, dst, mu):
        """Batched damped Gauss-Newton for pairs src -> dst; prior mean mu (B,m).
        Returns d(src->dst) = |r|^2 + s2 (delta-mu)^T Sinv (delta-mu) and delta."""
        s2, Sinv, I = self.s2, self.Sinv, np.eye(self.m)
        Ps, Ts, Ws, C = P[src], T[src], Wt[src], F[dst]
        xi = np.clip(mu.copy(), -self.box, self.box)
        lam = np.full(len(src), 1e-2)

        def energy(f, x):
            r = f - C
            d = x - mu
            return (r * r).sum(1) + s2 * np.einsum("bi,ij,bj->b", d, Sinv, d)

        Qp, Qu, dQ = align_with_jac(Ps, Ts, xi)
        f, J = self.feat.features_and_jac(Qp, Qu, Ws, dQ)
        E = energy(f, xi)
        E_start = E.copy()
        for _ in range(self.gn_iters):
            g = np.einsum("bdm,bd->bm", J, f - C) + s2 * (xi - mu) @ Sinv
            H = np.einsum("bdm,bdn->bmn", J, J) + s2 * Sinv
            step = -np.linalg.solve(H + lam[:, None, None] * (I * s2), g[..., None])[..., 0]
            xn = np.clip(xi + step, -self.box, self.box)
            Qp, Qu = align(Ps, Ts, xn)
            fn = self.feat.features(Qp, Qu, Ws)
            En = energy(fn, xn)
            ok = En < E
            xi = np.where(ok[:, None], xn, xi)
            E = np.where(ok, En, E)
            lam = np.where(ok, lam / 3, lam * 4)
            if ok.any():
                Qp, Qu, dQ = align_with_jac(Ps[ok], Ts[ok], xi[ok])
                f[ok], J[ok] = self.feat.features_and_jac(Qp, Qu, Ws[ok], dQ)
        assert np.all(E <= E_start + 1e-12)  # Proposition B(ii): monotone
        return E, xi

    def _orbit_distances(self, P, T, Wt, F, src, dst, M):
        mu = M[src] - M[dst] if M is not None else np.zeros((len(src), self.m))
        E = np.empty(len(src))
        X = np.empty((len(src), self.m))
        for s in range(0, len(src), self.batch):
            sl = slice(s, s + self.batch)
            E[sl], X[sl] = self._gn_pairs(P, T, Wt, F, src[sl], dst[sl], mu[sl])
        return E, X

    # -------------------------------------------------------------- graph + spectral
    def _spectral(self, N, src, dst, d):
        Dm = np.full((N, N), np.inf)
        np.minimum.at(Dm, (src, dst), d)
        Dm = np.minimum(Dm, Dm.T)  # symmetrise: D_ij = min(d(i->j), d(j->i))
        np.fill_diagonal(Dm, np.inf)
        order = np.argsort(Dm, 1)
        k = min(self.knn, N - 1)
        nbr = order[:, :k]
        ks = min(self.k_scale, k) - 1
        scale = np.sqrt(np.maximum(Dm[np.arange(N), order[:, ks]], 1e-12))
        A = np.zeros((N, N))
        rows = np.repeat(np.arange(N), k)
        cols = nbr.ravel()
        dv = Dm[rows, cols]
        fin = np.isfinite(dv)
        A[rows[fin], cols[fin]] = np.exp(-dv[fin] / (scale[rows[fin]] * scale[cols[fin]]))
        A = np.maximum(A, A.T)
        deg = A.sum(1)
        dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        Lsym = np.eye(N) - dinv[:, None] * A * dinv[None]
        w, V = eigh(Lsym, subset_by_index=[0, min(self.K + 1, N) - 1])
        U = V[:, : self.K]
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        km = KMeans(self.K, n_init=self.n_init, random_state=self.seed).fit(U)
        ncomp = connected_components(csr_matrix(A > 0), directed=False)[0]
        self.history.setdefault("eig", []).append(w.tolist())
        self.history.setdefault("components", []).append(int(ncomp))
        self.A_, self.Dm_, self.U_, self.eigvals_ = A, Dm, U, w
        return km.labels_

    # -------------------------------------------------------------- fit
    def fit_predict(self, P, T, Wt, writers=None):
        N = len(P)
        Pn, Tn = gauge_normalise(P, T, Wt, self.m)
        F = self.feat.features(Pn, doubled_angle(Tn), Wt)
        # candidate pairs from Euclidean kNN in the gauge frame
        sq = (F ** 2).sum(1)
        E2 = np.maximum(sq[:, None] + sq[None] - 2 * F @ F.T, 0.0)
        np.fill_diagonal(E2, np.inf)
        nn = np.argsort(E2, 1)[:, : min(self.n_cand, N - 1)]
        pairs = set()
        for i in range(N):
            for j in nn[i]:
                pairs.add((i, int(j)))
                pairs.add((int(j), i))
        pairs = np.array(sorted(pairs))
        src, dst = pairs[:, 0], pairs[:, 1]
        # data-noise scale fixed by a rule (no labels): s2 = s2_rule * median NN squared distance
        self.s2 = self.s2_rule * float(np.median(E2[np.arange(N), nn[:, 0]]))
        self.euclid_ = E2[src, dst]
        M = None
        if self.writer_offsets and writers is not None:
            wid = np.unique(writers, return_inverse=True)[1]
            M = np.zeros((wid.max() + 1, self.m))
        else:
            wid = None
        d, X = self._orbit_distances(Pn, Tn, Wt, F, src, dst, None if M is None else M[wid])
        self.d0_ = d.copy()
        labels = self._spectral(N, src, dst, d)
        self._log_round(labels, 0)
        if wid is not None:
            for r in range(self.writer_iters):
                M = self._update_writers(X, src, dst, wid, labels, M)
                d, X = self._orbit_distances(Pn, Tn, Wt, F, src, dst, M[wid])
                labels = self._spectral(N, src, dst, d)
                self._log_round(labels, r + 1)
            self.M_ = M
        self.src_, self.dst_, self.d_, self.delta_ = src, dst, d, X
        self.labels_ = labels
        return labels

    def _log_round(self, labels, r):
        """Per-round diagnostics (round 0 = before any writer offsets); used for the convergence check."""
        if self.monitor is not None:
            self.history.setdefault("round_metrics", []).append({"round": r, **self.monitor(labels)})

    def _update_writers(self, X, src, dst, wid, labels, M):
        """Least-squares writer offsets from same-cluster, cross-writer pairs:
        delta_ij ~ m_{w_i} - m_{w_j}, with the gauge sum_w n_w m_w = 0 (Proposition D)."""
        nW = M.shape[0]
        keep = (labels[src] == labels[dst]) & (wid[src] != wid[dst])
        if keep.sum() < nW:
            return M
        a, b = wid[src[keep]], wid[dst[keep]]
        Bm = np.zeros((keep.sum() + 1, nW))
        Bm[np.arange(keep.sum()), a] += 1
        Bm[np.arange(keep.sum()), b] -= 1
        nw = np.bincount(wid, minlength=nW).astype(float)
        Bm[-1] = nw / nw.sum()  # gauge row
        Y = np.vstack([X[keep], np.zeros((1, self.m))])
        Mn, *_ = np.linalg.lstsq(Bm, Y, rcond=None)
        return Mn
