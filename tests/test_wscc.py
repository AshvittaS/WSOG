"""Numerical checks T1-T5 of docs/DESIGN.md on synthetic stroke glyphs (CPU, ~1-2 min each).

  python tests/test_wscc.py
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from scipy.linalg import expm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otwg import VarifoldFeatures  # noqa: E402
from otwg.metrics import hungarian_acc  # noqa: E402
from otwg.wscc import WSCC  # noqa: E402

ok_all = True


def check(name, cond, detail=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def bezier_template(rng, n_strokes=2, n_pts=24):
    pts, tans = [], []
    for _ in range(n_strokes):
        c = rng.uniform(-0.7, 0.7, (4, 2))
        t = np.linspace(0, 1, n_pts)[:, None]
        b = (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]
        db = 3 * (1 - t) ** 2 * (c[1] - c[0]) + 6 * (1 - t) * t * (c[2] - c[1]) + 3 * t ** 2 * (c[3] - c[2])
        pts.append(b)
        tans.append(db / np.linalg.norm(db, axis=1, keepdims=True))
    return np.concatenate(pts), np.concatenate(tans)


def G(g):  # g = (tx, ty, s, r, a, h)
    s, r, a, h = g[2:6]
    return np.array([[s + a, h - r], [h + r, s - a]])


def make_data(seed=0, K=6, nW=8, per=3, style=(0.0, 0.0, 0.0, 12.0, 0.0, 0.15), jitter=(0.02, 0.02, 0.03, 3.0, 0.03, 0.03), similar=0.0):
    """Planted writer offsets m_w (Lie coords, rotation in degrees in `style`) + per-glyph jitter.
    similar > 0: templates are small perturbations (size `similar`) of one base shape -> hard, near-confusable letters."""
    rng = np.random.default_rng(seed)
    if similar > 0:
        bp, bt = bezier_template(rng)
        temps = []
        for _ in range(K):
            d = rng.normal(0, similar, (2, 2))
            temps.append((bp + bp @ d.T * 0 + similar * np.sin(3 * bp[:, ::-1] + rng.uniform(0, 6, 2)), bt))
    else:
        temps = [bezier_template(rng) for _ in range(K)]
    sc = np.array(style, float); sc[3] = np.deg2rad(sc[3])
    jt = np.array(jitter, float); jt[3] = np.deg2rad(jt[3])
    M = rng.uniform(-1, 1, (nW, 6)) * sc
    P, T, y, w = [], [], [], []
    for wi in range(nW):
        for a in range(K):
            for _ in range(per):
                g = M[wi] + rng.normal(0, 1, 6) * jt
                A = expm(G(g))
                p, t = temps[a]
                P.append(p @ A.T + g[:2] + rng.normal(0, 0.01, p.shape))
                T.append(t @ A.T)
                y.append(a); w.append(wi)
    P, T = np.array(P), np.array(T)
    Wt = np.full(P.shape[:2], 1.0 / P.shape[1])
    return P, T, Wt, np.array(y), np.array(w), M


def main(only=None):
    feat = VarifoldFeatures(grid=8, n_orient=2)
    P, T, Wt, y, w, Mtrue = make_data()
    K = len(np.unique(y))

    # ---------------- T1: monotone ascent of J
    t0 = time.time()
    mdl = WSCC(n_clusters=K, features=feat, m=6, n_outer=4, n_init=20)
    z = mdl.fit_predict(P, T, Wt, writers=w)
    Js = np.array([j for _, j in mdl.trace])
    dJ = np.diff(Js)
    check("T1: J non-decreasing over every block step", np.all(dJ >= -1e-9 * np.abs(Js[1:]).max()),
          f"(min step {dJ.min():.3g}, J {Js[0]:.1f} -> {Js[-1]:.1f}, {len(Js)} steps, acc {hungarian_acc(y, z):.3f}, {time.time()-t0:.0f}s)")

    # ---------------- T2: Theorem 2
    lam = mdl.lam_
    same = y[mdl.ei] == y[mdl.ej]
    sign_ok = np.mean(np.where(same, lam > 0, lam < 0))
    auc = roc_auc_score(same, lam)
    check("T2a: truth scores at least as high as the algorithm's partition, Lambda(z*) >= Lambda(z_hat)",
          mdl._Lambda(y, lam) >= mdl._Lambda(z, lam) - 1e-9 or hungarian_acc(y, z) == 1.0,
          f"(Lambda truth {mdl._Lambda(y, lam):.1f}, found {mdl._Lambda(z, lam):.1f}; edges correctly signed {100*sign_ok:.1f}%, AUC {auc:.3f})")
    # planted sign-separable instance: S1-S3 hold by construction -> truth must be the unique maximiser
    rng = np.random.default_rng(1)
    lam_p = np.where(same, rng.uniform(0.1, 3, len(same)), -rng.uniform(0.1, 3, len(same)))
    Lt = mdl._Lambda(y, lam_p)
    worse = []
    for _ in range(2000):
        zz = y.copy()
        k = rng.integers(1, 6)
        idx = rng.choice(len(y), k, replace=False)
        zz[idx] = rng.integers(K, size=k)
        if hungarian_acc(y, zz) < 1.0:
            worse.append(mdl._Lambda(zz, lam_p) < Lt)
    zi, _ = mdl._icm(rng.integers(K, size=len(y)), lam_p)
    zs = mdl._z_step.__func__  # noqa
    mdl_lam_backup = mdl._lambda
    mdl._lambda = lambda: lam_p
    zr = mdl._z_step(None)
    mdl._lambda = mdl_lam_backup
    check("T2b: sign-separable planted lambda -> every perturbation of truth scores strictly lower",
          all(worse), f"({len(worse)} perturbations)")
    check("T2c: sign-separable planted lambda -> spectral + ICM z-step recovers truth exactly",
          hungarian_acc(y, zr) == 1.0, f"(acc {hungarian_acc(y, zr):.3f}; ICM from random start alone: {hungarian_acc(y, zi):.3f})")

    # ---------------- T3: Theorem 3, identifiability of writer offsets
    m = 6
    nW = 8
    rng = np.random.default_rng(2)
    Mt = rng.normal(0, 0.3, (nW, m))
    nw = np.bincount(w, minlength=nW).astype(float)
    Mt -= (nw[:, None] * Mt).sum(0) / nw.sum()
    probe = WSCC(n_clusters=K, features=feat, m=m)
    probe.ei, probe.ej, probe.wid, probe.nW, probe.nw = mdl.ei, mdl.ej, w, nW, nw
    probe.dS = Mt[w[mdl.ei]] - Mt[w[mdl.ej]]
    probe._m_step(y)
    err = np.abs(probe.M - Mt).max()
    check("T3a: noiseless delta = m_wi - m_wj -> m recovered exactly under the gauge", err < 1e-8 and probe.H_rank == nW - 1,
          f"(max err {err:.1e}; rank L_H = {probe.H_rank} = n_W - 1)")
    # disconnected writer graph: drop all edges touching writers {0,1} except between them
    keep = np.isin(w[mdl.ei], [0, 1]) == np.isin(w[mdl.ej], [0, 1])
    probe2 = WSCC(n_clusters=K, features=feat, m=m)
    probe2.ei, probe2.ej, probe2.wid, probe2.nW, probe2.nw = mdl.ei[keep], mdl.ej[keep], w, nW, nw
    probe2.dS = probe.dS[keep]
    probe2._m_step(y)
    check("T3b: writer graph with 2 components -> L_H rank n_W - 2 (offsets not identifiable, as Theorem 3 says)",
          probe2.H_rank == nW - 2, f"(rank {probe2.H_rank})")
    # first-order (BCH) error of delta_ij = g_i - g_j for rotation+shear poses at our scale
    g = rng.uniform(-1, 1, (2000, 2, 6)) * np.array([0, 0, 0.1, np.deg2rad(15), 0.1, 0.2])
    from scipy.linalg import logm
    errs = []
    for gi, gj in g[:300]:
        Lg = np.real(logm(expm(G(gi)) @ expm(-G(gj))))
        errs.append(np.abs(Lg - G(gi - gj)).max())
    print(f"       BCH first-order error of delta_ij = g_i - g_j (rot<=15deg, shear<=0.2): median {np.median(errs):.4f}, max {np.max(errs):.4f}")
    # estimated offsets from the actual fit vs planted rotation offsets
    est = mdl.M[:, 3]
    tru = Mtrue[:, 3] - (nw * Mtrue[:, 3]).sum() / nw.sum()
    c = np.corrcoef(est, tru)[0, 1]
    check("T3c: fitted rotation offsets correlate with planted ones", c > 0.9,
          f"(corr {c:.3f}; est {np.rad2deg(est).round(1)} vs true {np.rad2deg(tru).round(1)} deg)")

    # ---------------- T4: Theorem 4, writer invariance
    P2 = P.copy()
    sel = w == 3
    P2[sel] = P2[sel] + np.array([0.3, -0.2])
    m2 = WSCC(n_clusters=K, features=feat, m=6, n_outer=4, n_init=20)
    z2 = m2.fit_predict(P2, T, Wt, writers=w)
    check("T4a: translating one writer's glyphs leaves labels and lambda unchanged",
          np.array_equal(z, z2) and np.allclose(m2.lam_, mdl.lam_, rtol=0, atol=1e-6), f"(max |dlambda| {np.abs(m2.lam_ - mdl.lam_).max():.1e})")
    R = expm(G(np.array([0, 0, 0, np.deg2rad(10), 0, 0])))
    P3, T3 = P.copy(), T.copy()
    P3[sel] = P3[sel] @ R.T
    T3[sel] = T3[sel] @ R.T
    m3 = WSCC(n_clusters=K, features=feat, m=6, n_outer=4, n_init=20)
    z3 = m3.fit_predict(P3, T3, Wt, writers=w)
    shift = np.rad2deg((m3.M[3, 3] - mdl.M[3, 3]))
    agree = hungarian_acc(z, z3)
    check("T4b: rotating one writer by 10 deg: offset absorbs it, labels essentially unchanged (first-order claim)",
          agree >= 0.95, f"(label agreement {agree:.3f}; writer-3 rotation offset moved by {shift:.1f} deg, expected ~{10*(1-nw[3]/nw.sum()):.1f})")

    # ---------------- T5: Theorem 5, synchronization sharpens the deformation part of the edge test
    # delta-factor statistic with sync, -|dS - (m_wi - m_wj)|^2_Psi, vs without, -|dS|^2_Psi0 (Psi0 = same-class spread of dS)
    sameE = y[mdl.ei] == y[mdl.ej]
    cross_w = w[mdl.ei] != w[mdl.ej]
    dS = mdl.dS
    q_sync = (((dS - mdl.Dm) ** 2) / mdl.Psi).sum(1)
    Psi0 = np.maximum((dS[sameE] ** 2).mean(0), 1e-4)
    q_none = ((dS ** 2) / Psi0).sum(1)
    sel = cross_w
    auc_s = roc_auc_score(sameE[sel], -q_sync[sel])
    auc_n = roc_auc_score(sameE[sel], -q_none[sel])
    check("T5: deformation evidence separates same/different-letter edges better with writer synchronization",
          auc_s > auc_n, f"(cross-writer edges: AUC sync {auc_s:.3f} vs no-sync {auc_n:.3f})")
    print("ALL PASS" if ok_all else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
