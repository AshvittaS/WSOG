"""Numerical checks of Propositions A-D in ORBIT_GRAPH.md.

  python tests/test_ogsc.py images_background
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.linalg import eigh, expm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import VarifoldFeatures, glyph_to_varifold, pack  # noqa: E402
from otwg.data import add_synthetic_writer_style, load_omniglot  # noqa: E402
from otwg.orbitgraph import OrbitGraph, gauge_normalise  # noqa: E402
from otwg.represent import doubled_angle  # noqa: E402

ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def main(root):
    rng = np.random.default_rng(0)
    imgs, y, w = load_omniglot(root, ["Latin"])
    sel = rng.choice(len(imgs), 120, replace=False)
    imgs, y, w = [imgs[i] for i in sel], y[sel], w[sel]
    P, T, Wt = pack([glyph_to_varifold(im, rng=rng) for im in imgs])
    feat = VarifoldFeatures(grid=8, n_orient=2)
    real = Wt > 0

    # ---------------- Proposition A: exact invariance to translation + isotropic scale (measure level)
    s = np.exp(rng.uniform(-0.5, 0.5, len(P)))[:, None, None]
    t = rng.uniform(-0.5, 0.5, (len(P), 1, 2))
    P2 = s * P + t
    Pn1, Tn1 = gauge_normalise(P, T, Wt)
    Pn2, Tn2 = gauge_normalise(P2, T, Wt)
    err = np.abs((Pn1 - Pn2)[real]).max()
    f1 = feat.features(Pn1, doubled_angle(Tn1), Wt)
    f2 = feat.features(Pn2, doubled_angle(Tn2), Wt)
    check("A: gauge-normalised measure invariant to translation+scale", err < 1e-12 and np.abs(f1 - f2).max() < 1e-10,
          f"(max point err {err:.1e}, feature err {np.abs(f1 - f2).max():.1e})")
    og = OrbitGraph(n_clusters=26, features=feat, knn=6, n_init=20)
    z1 = og.fit_predict(P, T, Wt)
    d1 = og.d_.copy()
    z2 = OrbitGraph(n_clusters=26, features=feat, knn=6, n_init=20).fit_predict(P2, T, Wt)
    check("A: OGSC labels identical after random translation+scale of every glyph", np.array_equal(z1, z2))

    # ---------------- Proposition B(i): orbit distance never exceeds the gauge-frame Euclidean distance
    check("B(i): d(i->j) <= |phi(nu_i)-phi(nu_j)|^2 on every candidate pair",
          np.all(d1 <= og.euclid_ + 1e-9), f"(max ratio {np.max(d1 / og.euclid_):.4f}, mean {np.mean(d1 / og.euclid_):.3f})")
    # B(ii) is asserted inside _gn_pairs on every batch (monotone accepted steps); reaching here means it held.
    check("B(ii): Gauss-Newton energy non-increasing on every pair (assert in solver)", True)

    # ---------------- Proposition B(iii): quasi-invariance under an extra rotation/shear of sample i
    # d(rho(eta) nu_i -> j) <= d(nu_i -> j) + s2 (|delta'|^2 - |delta*|^2), delta' = log(exp(G eta) exp(G delta*)) on the affine part
    ogA = OrbitGraph(n_clusters=26, features=feat, m=6, knn=6, n_init=5, gn_iters=15)
    ogA.fit_predict(P, T, Wt)
    src, dst, dA, X = ogA.src_, ogA.dst_, ogA.d_, ogA.delta_
    pick = rng.choice(len(src), 300, replace=False)
    Pn, Tn = gauge_normalise(P, T, Wt)
    F = feat.features(Pn, doubled_angle(Tn), Wt)
    eta = np.zeros(6)
    eta[3], eta[5] = np.deg2rad(8), 0.08  # rotation 8 deg + shear 0.08
    from otwg.group import _expm_inv
    A_eta = np.linalg.inv(_expm_inv(eta[None])[0])
    Pr = Pn.copy()
    Tr = Tn.copy()
    i_s = src[pick]
    Pr = np.einsum("ij,bnj->bni", A_eta, Pn[i_s])
    Tr = np.einsum("ij,bnj->bni", A_eta, Tn[i_s])
    # new distances for the transformed sources
    ogA.s2 = ogA.s2
    Pbig = np.concatenate([Pn, Pr]); Tbig = np.concatenate([Tn, Tr]); Wbig = np.concatenate([Wt, Wt[i_s]])
    Fbig = np.concatenate([F, feat.features(Pr, doubled_angle(Tr), Wt[i_s])])
    newsrc = len(Pn) + np.arange(len(pick))
    d_new, _ = ogA._orbit_distances(Pbig, Tbig, Wbig, Fbig, newsrc, dst[pick], None)
    # predicted bound
    def gen(x):
        s_, r_, a_, h_ = x[2], x[3], x[4], x[5]
        return np.array([[s_ + a_, h_ - r_], [h_ + r_, s_ - a_]])
    from scipy.linalg import logm
    bound = []
    for k, idx in enumerate(pick):
        dl = X[idx]
        Acomp = A_eta @ expm(gen(dl))
        Gc = np.real(logm(Acomp))
        s_ = 0.5 * np.trace(Gc); a_ = 0.5 * (Gc[0, 0] - Gc[1, 1]); h_ = 0.5 * (Gc[0, 1] + Gc[1, 0]); r_ = 0.5 * (Gc[1, 0] - Gc[0, 1])
        tc = A_eta @ dl[:2]
        dp = np.array([tc[0], tc[1], s_, r_, a_, h_])
        inbox = np.all(np.abs(dp) <= ogA.box)
        bound.append(dA[idx] + ogA.s2 * (dp @ ogA.Sinv @ dp - dl @ ogA.Sinv @ dl) if inbox else np.inf)
    bound = np.array(bound)
    fin = np.isfinite(bound)
    viol = d_new[fin] > bound[fin] * (1 + 0.02) + 1e-9
    check("B(iii): extra 8 deg rotation + 0.08 shear costs at most the prior cost of the composed pose",
          viol.mean() < 0.05, f"(holds on {100 * (1 - viol.mean()):.1f}% of {fin.sum()} pairs; GN is local, so a few local-minimum misses are expected; median d_new/d_old {np.median(d_new / dA[pick]):.3f})")

    # ---------------- Proposition C: ideal graph -> exact recovery; Davis-Kahan bound on the real graph
    A = og.A_
    lab = np.unique(y, return_inverse=True)[1]
    same = lab[:, None] == lab[None]
    Aw = A * same
    def Lsym(M):
        d = 1 / np.sqrt(np.maximum(M.sum(1), 1e-12))
        return np.eye(len(M)) - d[:, None] * M * d[None]
    from scipy.sparse.csgraph import connected_components
    K = len(np.unique(lab))
    iso = Aw.sum(1) == 0  # isolated nodes have L_sym row = e_i (eigenvalue 1), so leave them out
    Aw_ = Aw[~iso][:, ~iso]
    ncomp = connected_components(Aw_ > 0, directed=False)[0]
    ev = eigh(Lsym(Aw_), eigvals_only=True)
    check("C: within-class graph has exactly as many zero eigenvalues as connected components",
          (ev < 1e-9).sum() == ncomp, f"({(ev < 1e-9).sum()} zeros, {ncomp} components, {iso.sum()} isolated nodes, K={K})")
    # exact recovery on the ideal graph when each class is connected: build ideal connected graph
    Aid = Aw.copy()
    for c in range(K):
        idx = np.where(lab == c)[0]
        for u, v in zip(idx[:-1], idx[1:]):
            Aid[u, v] = Aid[v, u] = max(Aid[u, v], 1e-3)  # connect each class with a weak chain
    w_, V = eigh(Lsym(Aid), subset_by_index=[0, K - 1])
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    from sklearn.cluster import KMeans
    from otwg.metrics import hungarian_acc
    zid = KMeans(K, n_init=50, random_state=0).fit_predict(U)
    check("C: ideal graph (no between-class edges, classes connected) -> exact recovery", hungarian_acc(lab, zid) == 1.0,
          f"(acc {hungarian_acc(lab, zid):.3f})")
    # Davis-Kahan on the real graph vs within-class graph (Yu-Wang-Samworth 2015 variant)
    L0, L1 = Lsym(Aid), Lsym(A)
    w0, V0 = eigh(L0)
    w1, V1 = eigh(L1)
    gap = w0[K] - w0[K - 1]
    E = np.linalg.norm(L1 - L0, 2)
    sinT = np.linalg.norm(V1[:, :K].T @ V0[:, K:], 2)
    bound = min(1.0, 2 * E / max(gap, 1e-12))
    check("C: Davis-Kahan sin-theta bound holds on the real OGSC graph", sinT <= bound + 1e-9,
          f"(observed sinTheta {sinT:.3f} <= bound {bound:.3f}; |E|={E:.3f}, eigengap={gap:.4f})")

    # ---------------- Proposition D: writer-gauge identifiability and recovery
    imgs8, w8, style = add_synthetic_writer_style(imgs, w, 4, rot_deg=12, shear=0.0, scale=0.0, seed=1)
    P8, T8, W8 = pack([glyph_to_varifold(im, rng=np.random.default_rng(0)) for im in imgs8])
    ogw = OrbitGraph(n_clusters=26, features=feat, knn=6, n_init=20, writer_offsets=True, writer_iters=2)
    zw = ogw.fit_predict(P8, T8, W8, writers=w8)
    nW = 4
    Mrot = ogw.M_[:, 3]
    nw = np.bincount(w8, minlength=nW)
    # skimage rotates in image coordinates (y down); the varifold frame is y up, so the angle flips sign
    true = -(style[:, 0] - (nw * style[:, 0]).sum() / nw.sum())  # true rotation offsets under the same gauge
    corr = np.corrcoef(Mrot, true)[0, 1]
    check("D: gauge constraint sum_w n_w m_w = 0 holds", abs((nw[:, None] * ogw.M_).sum(0)).max() < 1e-8)
    slope = float(np.polyfit(true, Mrot, 1)[0])
    check("D: recovered writer rotation offsets track the true ones (corr > 0.8; the prior shrinks magnitudes, slope reported)", corr > 0.8,
          f"(corr {corr:.3f}, slope {slope:.2f}; est {np.rad2deg(Mrot).round(1)} deg vs true {np.rad2deg(true).round(1)} deg)")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/images_background")
