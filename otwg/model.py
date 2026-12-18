"""Sections 3-4: the OT-WG mixture, Laplace E-step and M-step.

Per pair (sample i, character a, writer w), with f_i(xi) = phi(rho(xi)^{-1} mu_i):

  E_i(a,w;xi) = |f_i(xi) - c_a|^2 / 2 sigma^2 + 1/2 (xi - m_w)^T Sigma^{-1} (xi - m_w)
  l_i(a,w)    = min_xi E + 1/2 logdet(I + Sigma^{1/2} J^T J Sigma^{1/2} / sigma^2)
                + D/2 log(2 pi sigma^2)                       <- needed once sigma^2 is learned
  F           = -sum_i log sum_{a,w} pi_a rho_w exp(-l_i(a,w))

Because the fit is done in the aligned form (pull the sample back, compare in feature space),
J depends only on the sample, and the prototype update c_a = weighted mean of aligned
features is the exact M-step (Section 4, "exact when rho is isometric").
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp
from sklearn.cluster import KMeans

from .group import DEFAULT_BOX, DEFAULT_STD_CAP, align, align_with_jac, moment_gauge, param_names
from .represent import VarifoldFeatures

LOG2PI = np.log(2 * np.pi)


class OTWG:
    def __init__(
        self,
        n_clusters=26,
        overcomplete=1.5,
        m=10,
        top_k=3,
        gn_iters=4,
        n_iter=12,
        merge_iters=3,
        use_logdet=True,
        writer_offsets=True,
        shared_prior=True,
        budget=True,
        n_latent_writers=1,
        temperature=1.0,
        sigma2_floor=1e-5,
        batch=256,
        features=None,
        seed=0,
        verbose=True,
    ):
        self.K_target = n_clusters
        self.overcomplete = overcomplete
        self.m = m
        self.top_k = top_k
        self.gn_iters = gn_iters
        self.n_iter = n_iter
        self.merge_iters = merge_iters
        self.use_logdet = use_logdet
        self.writer_offsets = writer_offsets
        self.shared_prior = shared_prior
        self.budget = budget
        self.n_latent = n_latent_writers
        self.T = float(temperature)  # tempered likelihood: data term divided by T
        self.sigma2_floor = sigma2_floor
        self.batch = batch
        self.feat = features or VarifoldFeatures()
        self.D = self.feat.D
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.verbose = verbose
        names = param_names(m)
        big = 10.0
        self.std_cap = np.array([DEFAULT_STD_CAP[n] if budget else big for n in names])
        self.box = np.array([DEFAULT_BOX[n] if budget else (np.pi if n == "rotation" else big) for n in names])
        self.history = []

    # ------------------------------------------------------------------ helpers
    def _log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    def _prior_mean(self, a, w):
        mu = self.M[w]
        if not self.shared_prior:
            mu = mu + self.Bc[a]
        return mu

    def _clip(self, xi):
        return np.clip(xi, -self.box, self.box)

    def aligned_features(self, P, T, Wt, xi):
        out = np.empty((len(P), self.D))
        for s in range(0, len(P), self.batch):
            sl = slice(s, s + self.batch)
            Qp, Qu = align(P[sl], T[sl], xi[sl])
            out[sl] = self.feat.features(Qp, Qu, Wt[sl])
        return out

    # ------------------------------------------------------------------ E-step core
    def _gn(self, P, T, Wt, a, w, xi):
        """Damped Gauss-Newton for a batch of pairs. Returns dict of per-pair results."""
        Sinv = self.Sinv
        s2 = self.sigma2 * self.T  # tempering = inflating the data-term variance
        C = self.C[a]
        mu = self._prior_mean(a, w)
        lam = np.full(len(a), 1e-2)

        def energy(f, xi_):
            r = f - C
            d = xi_ - mu
            return (r * r).sum(1) / (2 * s2) + 0.5 * np.einsum("bi,ij,bj->b", d, Sinv, d)

        Qp, Qu, dQ = align_with_jac(P, T, xi)
        f, J = self.feat.features_and_jac(Qp, Qu, Wt, dQ)
        E = energy(f, xi)
        I = np.eye(self.m)
        for _ in range(self.gn_iters):
            r = f - C
            d = xi - mu
            g = np.einsum("bdm,bd->bm", J, r) / s2 + d @ Sinv
            H = np.einsum("bdm,bdn->bmn", J, J) / s2 + Sinv
            step = -np.linalg.solve(H + lam[:, None, None] * I, g[..., None])[..., 0]
            xi_new = self._clip(xi + step)
            Qp, Qu = align(P, T, xi_new)
            f_new = self.feat.features(Qp, Qu, Wt)
            E_new = energy(f_new, xi_new)
            ok = E_new < E
            xi = np.where(ok[:, None], xi_new, xi)
            E = np.where(ok, E_new, E)
            lam = np.where(ok, lam / 3, lam * 4)
            if ok.any():
                Qp, Qu, dQ = align_with_jac(P[ok], T[ok], xi[ok])
                f_ok, J_ok = self.feat.features_and_jac(Qp, Qu, Wt[ok], dQ)
                f[ok], J[ok] = f_ok, J_ok
        JtJ = np.einsum("bdm,bdn->bmn", J, J)
        L = self.Lchol
        Mx = I + np.einsum("ij,bjk,kl->bil", L.T, JtJ, L) / s2
        logdet = np.linalg.slogdet(Mx)[1]
        Lam = np.linalg.inv(JtJ / s2 + Sinv)
        trJLJ = np.einsum("bmn,bnm->b", JtJ, Lam)
        ell = E + 0.5 * self.D * (LOG2PI + np.log(self.sigma2)) / self.T
        if self.use_logdet:
            ell = ell + 0.5 * logdet
        return dict(xi=xi, f=f, E=E, logdet=logdet, ell=ell, Lam=Lam, tr=trJLJ)

    def _estep(self, P, T, Wt, writers, xi_start, prev_best=None):
        """Builds N x (k * nW) candidate pairs, runs GN, returns flat results + responsibilities."""
        N = len(P)
        f0 = self.aligned_features(P, T, Wt, xi_start)
        d2 = ((f0 ** 2).sum(1)[:, None] - 2 * f0 @ self.C.T + (self.C ** 2).sum(1)[None])
        d2 = d2 / (2 * self.sigma2 * self.T) - self.logpi[None]
        k = min(self.top_k, self.K)
        cand = np.argsort(d2, 1)[:, :k]
        if prev_best is not None:
            miss = ~(cand == prev_best[:, None]).any(1) & (prev_best < self.K)
            cand[miss, -1] = prev_best[miss]
        if writers is None:
            wc = np.tile(np.arange(self.nW), (N, 1))
        else:
            wc = writers[:, None]
        nw = wc.shape[1]
        ii = np.repeat(np.arange(N), k * nw)
        aa = np.repeat(cand, nw, 1).ravel()
        ww = np.tile(wc, (1, k)).ravel()
        res = {key: [] for key in ["xi", "f", "E", "logdet", "ell", "Lam", "tr"]}
        for s in range(0, len(ii), self.batch):
            sl = slice(s, s + self.batch)
            i = ii[sl]
            out = self._gn(P[i], T[i], Wt[i], aa[sl], ww[sl], xi_start[i].copy())
            for key in res:
                res[key].append(out[key])
        res = {key: np.concatenate(v) for key, v in res.items()}
        logits = -res["ell"] + self.logpi[aa] + self.logrho[ww]
        lg = logits.reshape(N, k * nw)
        lse = logsumexp(lg, 1)
        R = np.exp(lg - lse[:, None]).ravel()
        res.update(ii=ii, aa=aa, ww=ww, R=R, F=-lse.sum(), npair=k * nw)
        # hard objective F_h (Proposition 1): best pair per sample
        best = lg.argmax(1)
        res["F_hard"] = -lg[np.arange(N), best].sum()
        flat_best = np.arange(N) * (k * nw) + best
        res["best_flat"] = flat_best
        res["labels"] = aa[flat_best]
        res["xi_best"] = res["xi"][flat_best]
        return res

    # ------------------------------------------------------------------ M-step
    def _mstep(self, res, N, update_proto=True, update_prior=True, writer_mask=None):
        R, aa, ww, xi = res["R"], res["aa"], res["ww"], res["xi"]
        if update_proto:
            Na = np.bincount(aa, R, minlength=self.K)
            self.logpi = np.log(np.maximum(Na / N, 1e-12))
            num = np.zeros((self.K, self.D))
            np.add.at(num, aa, R[:, None] * res["f"])
            alive = Na > 1e-6
            self.C[alive] = num[alive] / Na[alive, None]
        # writer offsets m_w (weighted moments) with the global gauge constraint sum_w n_w m_w = 0
        base = xi - (self.Bc[aa] if not self.shared_prior else 0.0)
        Nw = np.bincount(ww, R, minlength=self.nW)
        if self.writer_offsets and update_prior is not False:
            numw = np.zeros((self.nW, self.m))
            np.add.at(numw, ww, R[:, None] * base)
            Mnew = numw / np.maximum(Nw, 1e-9)[:, None]
            if writer_mask is None:
                Mnew -= (Nw[:, None] * Mnew).sum(0) / Nw.sum()  # gauge fixing (see docs/IMPLEMENTATION_NOTES.md)
                self.M = Mnew
            else:  # transductive: only adapt the new writers, keep the learned gauge
                self.M[writer_mask] = Mnew[writer_mask]
        if self.n_latent > 1 and update_proto:
            self.logrho = np.log(np.maximum(Nw / N, 1e-12))
        if not self.shared_prior and update_proto:
            Na = np.bincount(aa, R, minlength=self.K)
            numb = np.zeros((self.K, self.m))
            np.add.at(numb, aa, R[:, None] * (xi - self.M[ww]))
            self.Bc = numb / np.maximum(Na, 1e-9)[:, None]
        if update_proto:
            d = xi - self._prior_mean(aa, ww)
            S = np.einsum("b,bi,bj->ij", R, d, d) + np.einsum("b,bij->ij", R, res["Lam"])
            S = S / N
            S = 0.5 * (S + S.T) + 1e-6 * np.eye(self.m)
            std = np.sqrt(np.diag(S))
            g = np.minimum(1.0, self.std_cap / std)  # group budget: soft cap on prior spread
            self._set_sigma(g[:, None] * S * g[None])
            r = res["f"] - self.C[aa]
            s2 = (R * ((r * r).sum(1) + res["tr"])).sum() / (N * self.D)
            self.sigma2 = max(s2, self.sigma2_floor)

    def _set_sigma(self, S):
        self.Sigma = S
        self.Sinv = np.linalg.inv(S)
        self.Lchol = np.linalg.cholesky(S)

    # ------------------------------------------------------------------ init
    def _init(self, P, T, Wt, writers):
        N = len(P)
        self.xi0 = moment_gauge(P, Wt, self.m)
        f = self.aligned_features(P, T, Wt, self.xi0)
        K0 = max(self.K_target, int(round(self.overcomplete * self.K_target)))
        km = KMeans(K0, n_init=4, random_state=self.seed).fit(f)  # k-means++ on gauge-aligned features
        self.K = K0
        self.C = km.cluster_centers_.copy()
        self.logpi = np.log(np.bincount(km.labels_, minlength=K0) / N + 1e-12)
        if writers is None:
            self.nW = self.n_latent
            self.writer_index = None
        else:
            uniq = np.unique(writers)
            self.writer_index = {w: j for j, w in enumerate(uniq)}
            self.nW = len(uniq) if self.writer_offsets else 1
        self.logrho = np.full(self.nW, -np.log(self.nW)) if writers is None else np.zeros(self.nW)
        self.M = np.zeros((self.nW, self.m))
        if writers is None and self.nW > 1:  # break symmetry for latent writers
            self.M = 0.05 * self.rng.standard_normal((self.nW, self.m))
        self.Bc = np.zeros((self.K, self.m))
        self.Sigma = np.diag(np.minimum(self.std_cap, 0.15) ** 2)
        self._set_sigma(self.Sigma)
        resid = f - self.C[km.labels_]
        self.sigma2 = max((resid ** 2).mean(), self.sigma2_floor)
        self.labels_ = km.labels_.copy()
        self.xi_best = self.xi0.copy()
        return km.labels_

    def _map_writers(self, writers, N):
        if writers is None:
            return None
        if not self.writer_offsets:
            return np.zeros(N, dtype=int)
        return np.array([self.writer_index[w] for w in writers])

    # ------------------------------------------------------------------ fit
    def fit(self, P, T, Wt, writers=None):
        N = len(P)
        self._init(P, T, Wt, writers)
        wi = self._map_writers(writers, N)
        self._log(f"init: K={self.K} N={N} D={self.D} m={self.m} writers={self.nW} sigma2={self.sigma2:.3g}")
        for it in range(self.n_iter):
            res = self._estep(P, T, Wt, wi, self.xi_best, self.labels_)
            self._record(res, it, "em")
            self._mstep(res, N)
            self.labels_, self.xi_best = res["labels"], res["xi_best"]
        self._merge(P, T, Wt, wi)
        res = self._estep(P, T, Wt, wi, self.xi_best, self.labels_)
        self._record(res, len(self.history), "final")
        self.labels_, self.xi_best = res["labels"], res["xi_best"]
        self.last_res_ = res
        return self

    def _record(self, res, it, phase):
        h = dict(it=it, phase=phase, K=self.K, F=float(res["F"]), F_hard=float(res["F_hard"]),
                 sigma2=float(self.sigma2), mean_logdet=float(res["logdet"].mean()))
        self.history.append(h)
        self._log(f"[{phase} {it:02d}] K={self.K} F={h['F']:.1f} F_hard={h['F_hard']:.1f} "
                  f"sigma2={self.sigma2:.3g} logdet={h['mean_logdet']:.2f}")

    # ------------------------------------------------------------------ allograph merge
    def _merge(self, P, T, Wt, wi):
        """Greedy merge of over-complete clusters by the marginal-likelihood bound.

        For hard assignments, merging a and b changes the negative log-likelihood by
          dNLL = n_a n_b/(n_a+n_b) |c_a - c_b|^2 / 2 sigma^2 - [n log pi_ab - n_a log pi_a - n_b log pi_b]
        (Ward's identity; an upper bound because the xi are not refitted). The merge is
        accepted while K > target, or, with no target, while dNLL < (D+1)/2 log N (BIC).
        """
        N = len(P)
        target = self.K_target
        merged_any = False
        while self.K > 1:
            n = np.bincount(self.labels_, minlength=self.K).astype(float)
            pi = np.exp(self.logpi)
            best = (np.inf, None)
            for a in range(self.K):
                for b in range(a + 1, self.K):
                    na, nb = n[a], n[b]
                    if na + nb == 0:
                        cost = -np.inf
                    else:
                        ward = (na * nb / max(na + nb, 1e-9)) * ((self.C[a] - self.C[b]) ** 2).sum()
                        mix = (na + nb) * np.log(pi[a] + pi[b]) - na * np.log(pi[a] + 1e-12) - nb * np.log(pi[b] + 1e-12)
                        cost = ward / (2 * self.sigma2 * self.T) - mix
                    if cost < best[0]:
                        best = (cost, (a, b))
            cost, (a, b) = best
            bic = 0.5 * (self.D + 1) * np.log(N)
            if target is not None and self.K <= target:
                break
            if target is None and cost > bic:
                break
            na, nb = n[a], n[b]
            self.C[a] = (na * self.C[a] + nb * self.C[b]) / max(na + nb, 1e-9)
            self.logpi[a] = np.logaddexp(self.logpi[a], self.logpi[b])
            keep = np.arange(self.K) != b
            self.C, self.logpi, self.Bc = self.C[keep], self.logpi[keep], self.Bc[keep]
            self.labels_ = np.where(self.labels_ == b, a, self.labels_)
            self.labels_ = self.labels_ - (self.labels_ > b)
            self.K -= 1
            merged_any = True
        if merged_any:
            self._log(f"merged to K={self.K}")
            for it in range(self.merge_iters):
                res = self._estep(P, T, Wt, wi, self.xi_best, self.labels_)
                self._record(res, it, "post-merge")
                self._mstep(res, N)
                self.labels_, self.xi_best = res["labels"], res["xi_best"]

    # ------------------------------------------------------------------ predict
    def predict(self, P, T, Wt, writers=None, adapt_iters=3):
        """Assign new glyphs. Unseen writers get m_w estimated transductively
        (prototypes, pi, Sigma, sigma^2 frozen), which is how a new writer's style is absorbed."""
        N = len(P)
        xi = moment_gauge(P, Wt, self.m)
        if writers is not None and self.writer_offsets:
            new = [w for w in np.unique(writers) if w not in self.writer_index]
            for w in new:
                self.writer_index[w] = len(self.writer_index)
            if new:
                self.M = np.vstack([self.M, np.zeros((len(new), self.m))])
                self.logrho = np.concatenate([self.logrho, np.zeros(len(new))])
                self.nW = len(self.M)
            mask = np.zeros(self.nW, bool)
            mask[[self.writer_index[w] for w in new]] = True
            wi = self._map_writers(writers, N)
        else:
            wi = self._map_writers(writers, N)
            mask = None
        labels = None
        for it in range(adapt_iters if mask is not None and mask.any() else 1):
            res = self._estep(P, T, Wt, wi, xi, labels)
            if mask is not None and mask.any():
                self._mstep(res, N, update_proto=False, writer_mask=mask)
            labels, xi = res["labels"], res["xi_best"]
        res = self._estep(P, T, Wt, wi, xi, labels)
        self.predict_res_ = res
        return res["labels"]
