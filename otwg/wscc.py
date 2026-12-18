"""WSCC: Writer-Synchronized Correlation Clustering (see docs/DESIGN.md).

Block-coordinate ascent of the profile composite likelihood
    J(z, m, theta, dS, dH) = - sum_{(i,j) in E} [z_i = z_j] E^S_ij + [z_i != z_j] E^H_ij
with
    E^S = |r(d)|^2 / (2 T sS2) + 1/2 |d - (m_wi - m_wj)|^2_{Psi^-1} + D/(2T) log(2 pi sS2) + 1/2 logdet(2 pi Psi)
    E^H = |r(d)|^2 / (2 T sH2) + 1/2 |d|^2_{Omega^-1}             + D/(2T) log(2 pi sH2) + 1/2 logdet(2 pi Omega)
r(d) = phi(rho(d)^-1 nu_i) - phi(nu_j), nu = gauge-normalised glyph.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.special import expit
from sklearn.cluster import KMeans

from .group import DEFAULT_BOX, DEFAULT_STD_CAP, align, align_with_jac, param_names
from .orbitgraph import gauge_normalise
from .represent import VarifoldFeatures, doubled_angle

LOG2PI = np.log(2 * np.pi)


def gn_solve(feat, Ps, Ts, Ws, C, mu, s2, Pinv, box, xi0, iters):
    """min_d |phi(rho(d)^-1 nu) - C|^2 + s2 (d-mu)^T Pinv (d-mu), damped GN, accept-only-if-decrease.
    Returns (min value, d, residual squared norm)."""
    m = mu.shape[1]
    I = np.eye(m)
    xi = np.clip(xi0.copy(), -box, box)
    lam = np.full(len(xi), 1e-2)

    def parts(f, x):
        r = f - C
        d = x - mu
        rr = (r * r).sum(1)
        return rr + s2 * np.einsum("bi,ij,bj->b", d, Pinv, d), rr

    Qp, Qu, dQ = align_with_jac(Ps, Ts, xi)
    f, J = feat.features_and_jac(Qp, Qu, Ws, dQ)
    E, rr = parts(f, xi)
    E0 = E.copy()
    reg = s2 * np.maximum(np.diag(Pinv), 1e-6)
    for _ in range(iters):
        g = np.einsum("bdm,bd->bm", J, f - C) + s2 * (xi - mu) @ Pinv
        H = np.einsum("bdm,bdn->bmn", J, J) + s2 * Pinv
        step = -np.linalg.solve(H + lam[:, None, None] * (I * reg + 1e-9 * I), g[..., None])[..., 0]
        xn = np.clip(xi + step, -box, box)
        Qp, Qu = align(Ps, Ts, xn)
        fn = feat.features(Qp, Qu, Ws)
        En, rrn = parts(fn, xn)
        ok = En < E
        xi = np.where(ok[:, None], xn, xi)
        E = np.where(ok, En, E)
        rr = np.where(ok, rrn, rr)
        lam = np.where(ok, lam / 3, lam * 4)
        if ok.any():
            Qp, Qu, dQ = align_with_jac(Ps[ok], Ts[ok], xi[ok])
            f[ok], J[ok] = feat.features_and_jac(Qp, Qu, Ws[ok], dQ)
    assert np.all(E <= E0 + 1e-9 * np.abs(E0) + 1e-12), "GN must not increase the energy"
    return E, xi, rr, np.einsum("bdm,bdn->bmn", J, J)


class WSCC:
    def __init__(self, n_clusters=26, features=None, m=10, n_cand=15, gn_iters=6, n_outer=5,
                 temperature="auto", sync=True, occam=True, use_delta=True, icm=True,
                 psi_min=1e-4, s2_floor=1e-8, eps=1e-6, n_init=100, batch=512, seed=0, verbose=False):
        self.K = n_clusters
        self.feat = features or VarifoldFeatures()
        self.D = self.feat.D
        self.m = m
        self.n_cand = n_cand
        self.gn_iters = gn_iters
        self.n_outer = n_outer
        self.T = self.D / m if temperature == "auto" else float(temperature)
        self.sync, self.occam, self.use_delta, self.icm = sync, occam, use_delta, icm
        self.psi_min, self.s2_floor, self.eps = psi_min, s2_floor, eps
        self.n_init, self.batch, self.seed, self.verbose = n_init, batch, seed, verbose
        names = param_names(m)
        cap = np.array([DEFAULT_STD_CAP[n] for n in names]) ** 2
        self.box = np.array([DEFAULT_BOX[n] for n in names])
        # Omega: group budget; translation gets a flat prior (W4), it is removed by the gauge anyway
        self.Omega = cap.copy()
        self.Omega[:2] = self.box[:2] ** 2  # wide translation prior under H (translation is removed by the gauge)
        self.Omega_prec = 1.0 / self.Omega
        self.psi_cap = np.where(np.arange(m) < 2, self.box ** 2, cap)
        self.trace = []

    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ------------------------------------------------------------------ energies
    def _logdet_terms(self):
        if not self.occam:
            # ablation: same normaliser for both hypotheses (log-volume ratio removed)
            ld = 0.5 * np.sum(np.log(2 * np.pi * self.psi_cap))
            return ld, ld
        ldS = 0.5 * np.sum(np.log(2 * np.pi * self.Psi))
        # flat translation prior under H contributes a constant; use the box volume for it
        omH = np.where(self.Omega_prec > 0, self.Omega, self.box ** 2)
        ldH = 0.5 * np.sum(np.log(2 * np.pi * omH))
        return ldS, ldH

    def _edge_energy(self, r, d, JtJ, s2, prior_var):
        """Laplace marginal energy of one hypothesis:
        |r|^2/(2 T s2) + 1/2 |d - mu|^2_{V^-1} + 1/2 logdet(I + V^1/2 JtJ V^1/2 / (T s2)) + D/(2T) log(2 pi s2).
        `d` is already centred at the prior mean. The logdet is the Occam factor (prior volume / posterior volume)."""
        T, D = self.T, self.D
        q = np.einsum("bi,i,bi->b", d, 1.0 / prior_var, d) if self.use_delta else 0.0
        e = r / (2 * T * s2) + 0.5 * q + D / (2 * T) * (LOG2PI + np.log(s2))
        if self.occam:
            sv = np.sqrt(prior_var)
            Mx = np.eye(self.m) + sv[None, :, None] * JtJ * sv[None, None, :] / (T * s2)
            e = e + 0.5 * np.linalg.slogdet(Mx)[1]
        return e

    def _energies(self):
        ES = self._edge_energy(self.rS, self.dS - self.Dm, self.JS, self.sS2, self.Psi)
        EH = self._edge_energy(self.rH, self.dH, self.JH, self.sH2, self.Omega)
        return ES, EH

    def J(self, z=None):
        """Variational lower bound of the composite edge-mixture log-likelihood
        sum_e log(pi e^-ES + (1-pi) e^-EH) at the current responsibilities q (tight after the q-step)."""
        ES, EH = self._energies()
        q = np.clip(self.q, 1e-300, 1 - 1e-16)
        lp, lq = np.log(self.pi), np.log1p(-self.pi)
        ent = -(q * np.log(q) + (1 - q) * np.log1p(-q))
        return float((q * (lp - ES) + (1 - q) * (lq - EH) + ent).sum())

    def _q_step(self):
        ES, EH = self._energies()
        self.q = expit(EH - ES + np.log(self.pi) - np.log1p(-self.pi))
        self.pi = float(np.clip(self.q.mean(), 1e-6, 1 - 1e-6))

    # ------------------------------------------------------------------ steps
    def _delta_step(self):
        """GN on E^S (prior centred at m_wi - m_wj, precision Psi^-1) and on E^H (prior Omega)."""
        T = self.T
        P, Tn, W, F = self.Pn, self.Tn, self.Wt, self.F
        n = len(self.ei)
        newS, newH = np.empty((n, self.m)), np.empty((n, self.m))
        rS, rH = np.empty(n), np.empty(n)
        JS, JH = np.empty((n, self.m, self.m)), np.empty((n, self.m, self.m))
        PsiP = np.diag(1.0 / self.Psi) if self.use_delta else np.zeros((self.m, self.m))
        OmP = np.diag(self.Omega_prec) if self.use_delta else np.zeros((self.m, self.m))
        for s in range(0, n, self.batch):
            sl = slice(s, s + self.batch)
            i, j = self.ei[sl], self.ej[sl]
            # value scaled by 1/(2 T s2) is E minus constants, so the GN objective is exactly E^S (resp. E^H)
            _, newS[sl], rS[sl], JS[sl] = gn_solve(self.feat, P[i], Tn[i], W[i], F[j], self.Dm[sl],
                                                   T * self.sS2, PsiP, self.box, self.dS[sl], self.gn_iters)
            _, newH[sl], rH[sl], JH[sl] = gn_solve(self.feat, P[i], Tn[i], W[i], F[j], np.zeros((len(i), self.m)),
                                                   T * self.sH2, OmP, self.box, self.dH[sl], self.gn_iters)
        if self.JS is None:
            self.dS, self.dH, self.rS, self.rH, self.JS, self.JH = newS, newH, rS, rH, JS, JH
            return
        # safeguard: GN descends the profile part; keep the new solution only where the full Laplace energy drops
        oldS = self._edge_energy(self.rS, self.dS - self.Dm, self.JS, self.sS2, self.Psi)
        oldH = self._edge_energy(self.rH, self.dH, self.JH, self.sH2, self.Omega)
        nS = self._edge_energy(rS, newS - self.Dm, JS, self.sS2, self.Psi)
        nH = self._edge_energy(rH, newH, JH, self.sH2, self.Omega)
        kS, kH = nS <= oldS, nH <= oldH
        self.dS[kS], self.rS[kS], self.JS[kS] = newS[kS], rS[kS], JS[kS]
        self.dH[kH], self.rH[kH], self.JH[kH] = newH[kH], rH[kH], JH[kH]

    def _m_step(self, z=None, weights=None):
        """Weighted Laplacian least squares: max_m -1/2 sum_e q_e |dS_e - (m_wi - m_wj)|^2_Psi^-1,
        gauge sum_w n_w m_w = 0. Exact maximiser (Theorem 3); q_e = P(same | edge)."""
        if not self.sync or self.wid is None:
            return
        if weights is not None:
            q = weights
        elif z is not None and not hasattr(self, "q"):
            q = (z[self.ei] == z[self.ej]).astype(float)
        else:
            q = self.q
        same = (q > 1e-12) & (self.wid[self.ei] != self.wid[self.ej])
        nW = self.nW
        if same.sum() == 0:
            return
        a, b = self.wid[self.ei[same]], self.wid[self.ej[same]]
        sw = np.sqrt(q[same])
        B = np.zeros((same.sum() + 1, nW))
        B[np.arange(same.sum()), a] += sw
        B[np.arange(same.sum()), b] -= sw
        Y = np.vstack([self.dS[same] * sw[:, None], np.zeros((1, self.m))])
        # gauge row: the exact constrained solution is the min-norm LS solution projected onto n^T M = 0
        B[-1] = 0.0
        M, *_ = np.linalg.lstsq(B[:-1], Y[:-1], rcond=None)
        M -= (self.nw[:, None] * M).sum(0) / self.nw.sum()
        # report connectivity of the writer co-membership graph (Theorem 3)
        L = B[:-1].T @ B[:-1]
        self.H_rank = int(np.linalg.matrix_rank(L))
        self.M = M
        self.Dm = self.M[self.wid[self.ei]] - self.M[self.wid[self.ej]]

    def _theta_step(self, z=None):
        """EM candidates for the linearised latent-deformation model (posterior covariance Lam included),
        each accepted only if J increases, so the step is monotone by construction."""
        q = self.q
        nS, nH = q.sum(), (1 - q).sum()
        T = self.T

        def post_cov(JtJ, s2, V):
            return np.linalg.inv(JtJ / (T * s2) + np.diag(1.0 / V)[None])

        def try_set(name, val):
            old = getattr(self, name)
            j0 = self.J()
            setattr(self, name, val)
            if self.J() < j0:
                setattr(self, name, old)

        if nS > 1e-9:
            L = post_cov(self.JS, self.sS2, self.Psi)
            tr = np.einsum("bmn,bnm->b", self.JS, L)
            try_set("sS2", max((q * (self.rS + tr)).sum() / (nS * self.D), self.s2_floor))
            if self.occam and self.use_delta:
                L = post_cov(self.JS, self.sS2, self.Psi)
                d = self.dS - self.Dm
                cand = (q[:, None] * (d * d + np.einsum("bii->bi", L))).sum(0) / nS
                try_set("Psi", np.clip(cand, self.psi_min, self.psi_cap))
        if nH > 1e-9:
            L = post_cov(self.JH, self.sH2, self.Omega)
            tr = np.einsum("bmn,bnm->b", self.JH, L)
            try_set("sH2", max(((1 - q) * (self.rH + tr)).sum() / (nH * self.D), self.s2_floor))

    def _lambda(self):
        """Posterior log-odds that an edge joins two glyphs of the same letter."""
        ES, EH = self._energies()
        return EH - ES + np.log(self.pi) - np.log1p(-self.pi)

    def _Lambda(self, z, lam):
        return float(lam[z[self.ei] == z[self.ej]].sum())

    def _spectral(self, lam):
        N = self.N
        A = np.zeros((N, N))
        w = expit(lam)  # posterior P(same | edge) at prior odds 1
        A[self.ei, self.ej] = w
        A = np.maximum(A, A.T)
        d = 1.0 / np.sqrt(np.maximum(A.sum(1), 1e-12))
        L = np.eye(N) - d[:, None] * A * d[None]
        _, V = eigh(L, subset_by_index=[0, self.K - 1])
        U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        self.A_ = A
        return KMeans(self.K, n_init=self.n_init, random_state=self.seed).fit_predict(U)

    def _icm(self, z, lam, max_sweeps=50):
        N, K = self.N, self.K
        nbrs = [[] for _ in range(N)]
        for e, (i, j) in enumerate(zip(self.ei, self.ej)):
            nbrs[i].append((j, lam[e]))
            nbrs[j].append((i, lam[e]))
        z = z.copy()
        moves = 0
        for _ in range(max_sweeps):
            changed = False
            for i in range(N):
                if not nbrs[i]:
                    continue
                gain = np.zeros(K)
                for j, l in nbrs[i]:
                    gain[z[j]] += l
                cur = z[i]
                best = int(np.argmax(gain))
                if gain[best] - gain[cur] > self.eps:
                    z[i] = best
                    changed = True
                    moves += 1
            if not changed:
                break
        return z, moves

    def _z_step(self, z):
        lam = self._lambda()
        cand = self._spectral(lam)
        if z is None or self._Lambda(cand, lam) > self._Lambda(z, lam):
            z = cand
        if self.icm:
            z, _ = self._icm(z, lam)
        return z

    # ------------------------------------------------------------------ fit
    def fit_predict(self, P, T, Wt, writers=None):
        N = len(P)
        self.N = N
        self.Pn, self.Tn = gauge_normalise(P, T, Wt, self.m)
        self.Wt = Wt
        self.F = self.feat.features(self.Pn, doubled_angle(self.Tn), Wt)
        sq = (self.F ** 2).sum(1)
        E2 = np.maximum(sq[:, None] + sq[None] - 2 * self.F @ self.F.T, 0.0)
        np.fill_diagonal(E2, np.inf)
        nn = np.argsort(E2, 1)[:, : min(self.n_cand, N - 1)]
        pairs = {(min(i, int(j)), max(i, int(j))) for i in range(N) for j in nn[i]}
        pairs = np.array(sorted(pairs))
        self.ei, self.ej = pairs[:, 0], pairs[:, 1]
        n = len(self.ei)
        if writers is not None:
            uw, self.wid = np.unique(writers, return_inverse=True)
            self.nW = len(uw)
            self.nw = np.bincount(self.wid, minlength=self.nW).astype(float)
        else:
            self.wid = None
        self.M = np.zeros((self.nW if writers is not None else 1, self.m))
        self.Dm = np.zeros((n, self.m))
        self.dS = np.zeros((n, self.m))
        self.dH = np.zeros((n, self.m))
        self.Psi = np.minimum(self.psi_cap, (0.5 * np.sqrt(self.Omega)) ** 2)
        self.Psi[:2] = (0.5 * np.sqrt(np.array([DEFAULT_STD_CAP["tx"], DEFAULT_STD_CAP["ty"]]) ** 2)) ** 2
        e0 = E2[self.ei, self.ej]
        self.sS2 = max(np.quantile(e0, 0.25) / self.D, self.s2_floor)
        self.sH2 = max(np.quantile(e0, 0.75) / self.D, self.s2_floor)
        self.pi = 0.3
        self.JS = self.JH = None
        self._delta_step()
        self._q_step()
        self._rec("init", None)
        for it in range(self.n_outer):
            self._theta_step()
            self._rec(f"{it}:theta", None)
            self._m_step()
            self._rec(f"{it}:m", None)
            self._delta_step()
            self._rec(f"{it}:delta", None)
            self._q_step()
            self._rec(f"{it}:q", None)
        z = self._z_step(None)
        self.z = z
        self.labels_ = z
        self.lam_ = self._lambda()
        return z

    def _rec(self, tag, z):
        j = self.J()
        self.trace.append((tag, j))
        self._log(f"[{tag}] J={j:.2f} sS2={self.sS2:.3g} sH2={self.sH2:.3g}")
